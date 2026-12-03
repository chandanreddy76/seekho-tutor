"""Tests run WITHOUT an API key: the LLM is replaced by a deterministic fake.
They prove the parts that must be reliable: SymPy verification, the ladder logic,
leak protection and both student journeys through the same engine."""
import pytest
from fastapi.testclient import TestClient

from backend import llm, tutor
from backend import mathcheck as mc
from backend.main import app

client = TestClient(app)


# ------------------------------------------------------------ SymPy layer
def chain(setup, lines, conf=1.0):
    return mc.verify_chain(setup, [{"id": i + 1, "expr": l, "confidence": conf} for i, l in enumerate(lines)])


def test_distribution_error_found_on_first_line():
    r = chain("2(x+3)=12", ["2x+3=12", "2x=9", "x=9/2"])
    assert r["verdict"] == "error" and r["error_index"] == 0


def test_correct_solution_passes():
    assert chain("2(x+3)=12", ["2x+6=12", "2x=6", "x=3"])["verdict"] == "all_correct"


def test_quadratic_sign_error_found_on_second_line():
    r = chain("x^2-5x+6=0", ["(x-2)(x-3)=0", "x=2 or x=-3"])
    assert r["verdict"] == "error" and r["error_index"] == 1


def test_only_first_break_is_reported():
    r = chain("3x+5=20", ["3x=20+5", "x=25/3"])      # 2nd line is consistent with the 1st
    assert r["error_index"] == 0


def test_unclear_handwriting_is_never_called_an_error():
    r = chain("3x+5=20", ["3x=25"], conf=0.4)
    assert r["verdict"] == "needs_confirmation" and r["error_index"] is None


def test_incomplete_solution():
    assert chain("3x+5=20", ["3x=15"])["verdict"] == "incomplete"


@pytest.mark.parametrize("bad", ["__import__('os')", "breakpoint()", "9^9^9^9", "x<3", "open(1)"])
def test_hostile_input_rejected(bad):
    with pytest.raises(mc.MathParseError):
        mc.parse_step(bad)


def test_next_rung_goes_down_only_when_confused():
    assert tutor.next_rung(1, "confused") == 2
    assert tutor.next_rung(1, "wrong") == 2
    assert tutor.next_rung(1, "partial") == 1
    assert tutor.next_rung(5, "confused") == 5


def test_leak_detector():
    assert tutor.leaks("so you get 2x + 6 = 12!", ["2*x+6=12"])
    assert not tutor.leaks("what happens to the 3?", ["2*x+6=12"])


# ------------------------------------------------------------ fake LLM
LADDER = ["Look at line 1 and compare it with the line above.",
          "When you multiply the bracket by 2, what happens to the 3 inside it?",
          "Try just 2 times (1+3). Now do 2 times 1 and 2 times 3 separately. What do you notice?",
          "Picture a box 2 tall and (x+3) wide: the area has an x part and a 3 part.",
          "Example: 3(x+2)=15 -> 3x+6=15. Now try your own line again.",
          ""]


def fake_ask_json(system, content, max_tokens=1500, retries=1):
    text = content if isinstance(content, str) else ""
    if system.startswith("You are an expert"):
        return {"error_type": "distribution_error", "concept": "distributive property",
                "misconception": "multiplied only the first term", "correct_step": "2*x+6=12",
                "ladder": LADDER[:1] + ["Hmm, so 2x+6=12 is what happens"] + LADDER[2:]}   # rung 1 LEAKS on purpose
    if system.startswith("You judge"):
        reply = text.split("STUDENT REPLIED:")[-1].lower()
        if "also" in reply or "multipl" in reply:
            return {"state": "understood"}
        if "idea" in reply or "don't" in reply or "example" in reply:
            return {"state": "confused"}
        return {"state": "partial"}
    if system.startswith("You are a warm"):
        intent = text.split("INTENT:")[1].split("\n")[0].strip()
        mode = text.split("MODE:")[1].split("\n")[0].strip()
        seed = text.split("SEED HINT:")[1].split("\n")[0].strip()
        return {"message": f"[{intent}|{mode}] {seed}"}
    return {"message": content}


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    monkeypatch.setattr(llm, "ask_json", fake_ask_json)
    tutor.SESSIONS.clear()


def start(lines=("2x+3=12", "2x=9", "x=9/2")):
    r = client.post("/api/session/start", json={
        "question": "Solve 2(x+3)=12", "setup": "2(x+3)=12", "language": "English",
        "steps": [{"id": i + 1, "expr": l, "confidence": 1} for i, l in enumerate(lines)]})
    assert r.status_code == 200, r.text
    return r.json()


def say(sid, text):
    r = client.post(f"/api/session/{sid}/reply", json={"message": text})
    assert r.status_code == 200, r.text
    return r.json()


# ------------------------------------------------------------ Student 1: quick learner
def test_quick_learner_journey():
    st = start()
    assert st["line_no"] == 1 and st["rung"] == 0 and "correct_step" not in str(st)
    st = say(st["session_id"], "oh I also have to multiply the 3 by 2")
    assert st["rung"] == 0 and st["mode"] == "standard" and "ask_rewrite" in st["message"]
    st = say(st["session_id"], "2x + 6 = 12")                       # SymPy accepts it
    assert st["phase"] == "continuing" and st["stage"] == 3
    st = say(st["session_id"], "2x = 6")
    assert st["phase"] == "continuing"
    st = say(st["session_id"], "x = 3")
    assert st["phase"] == "done" and st["stage"] == 4
    assert st["summary"]["independence"] == "high" and st["summary"]["revealed"] is False


# ------------------------------------------------------------ Student 2: confused learner
def test_confused_learner_journey_same_engine():
    st = start()
    sid = st["session_id"]
    st = say(sid, "I don't get it")
    assert st["rung"] == 1 and st["mode"] == "simple"
    st = say(sid, "no idea, can you show an example")
    assert st["rung"] == 2
    st = say(sid, "give me the answer")                               # asked_for_answer -> partial in fake
    st = say(sid, "I don't understand the picture")
    assert st["rung"] == 3
    st = say(sid, "2x + 5 = 12")                                     # wrong attempt -> SymPy says no
    assert st["rung"] == 4 and "attempt_failed" in st["message"]
    st = say(sid, "2x + 6 = 12")                                     # now correct
    assert st["phase"] == "continuing"
    st = say(sid, "x = 3")
    assert st["phase"] == "done"
    assert st["summary"]["independence"] == "building"


def test_leaky_hint_is_replaced_before_it_reaches_the_student():
    st = start()
    s = tutor.SESSIONS[st["session_id"]]
    assert "2x+6" not in s.diagnosis["ladder"][1].replace(" ", "")


def test_answer_only_appears_at_guided_reveal():
    st = start()
    sid = st["session_id"]
    msgs = [say(sid, "I don't understand")["message"] for _ in range(4)]
    assert all("2x+6=12" not in m.replace(" ", "") for m in msgs[:3])
    last = say(sid, "I don't understand")
    assert last["rung"] == 5 and "2x+6=12" in last["message"].replace(" ", "").replace("·", "")


def test_later_slip_triggers_a_fresh_diagnosis():
    st = start()
    sid = st["session_id"]
    say(sid, "2x+6=12")
    st = say(sid, "2x=18")                                           # new mistake (added instead of subtracted)
    assert st["phase"] == "fixing" and st["rung"] == 0 and "another slip" in st["message"]


# ------------------------------------------------------------ API guards
def test_start_refuses_when_no_confirmed_mistake():
    r = client.post("/api/session/start", json={"setup": "2(x+3)=12", "steps": [
        {"id": 1, "expr": "2x+6=12", "confidence": 1}]})
    assert r.status_code == 409


def test_unknown_session_gives_404():
    assert client.post("/api/session/nope/reply", json={"message": "hi"}).status_code == 404


def test_extract_rejects_non_image(monkeypatch):
    r = client.post("/api/extract", files={"question_image": ("q.txt", b"hello", "text/plain"),
                                           "solution_image": ("s.txt", b"hello", "text/plain")})
    assert r.status_code == 422


def test_missing_api_key_gives_clear_503(monkeypatch):
    monkeypatch.undo()                       # remove the fake
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm._client = None
    r = client.post("/api/extract", data={"question_text": "Solve 2(x+3)=12", "solution_text": "2x+3=12"})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]
