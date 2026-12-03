"""The adaptive tutoring engine ("Hint Ladder").

One engine serves every student. What differs between a quick learner and a
confused learner is only the student's replies - the engine reacts to them:

    rung 0  Nudge               "Look again at line 2 - compare it with line 1"
    rung 1  Guiding question    Socratic question about the idea
    rung 2  Smaller question    a tiny, concrete sub-question
    rung 3  Analogy / visual    area model, number substitution, picture
    rung 4  Worked mini-example same idea, DIFFERENT numbers
    rung 5  Guided reveal       shows only the one corrected line (last resort)

Who decides what:
  * SymPy decides whether a line the student types is correct (mathcheck.py)
  * a small LLM call classifies a free-text reply (understood/partial/confused/...)
  * plain Python (next_rung) decides how the ladder moves  <- deterministic, testable
  * a second LLM call words the next message, constrained to the chosen rung
  * a leak check blocks any message that contains the answer before rung 5
"""
import re
import uuid
from dataclasses import dataclass, field

from . import llm
from . import mathcheck as mc

MAX_RUNG = 5
RUNG_NAMES = ["Nudge", "Guiding question", "Smaller question",
              "Analogy or picture", "Worked mini-example", "Guided reveal"]
ERROR_TYPES = ["arithmetic_slip", "sign_error", "distribution_error",
               "algebraic_transformation", "conceptual_misunderstanding",
               "missing_step", "copying_error"]
STATES = ["understood", "partial", "confused", "wrong", "asked_for_answer", "off_topic"]

SESSIONS: dict[str, "Session"] = {}
MAX_SESSIONS = 500          # prototype: in-memory store, oldest evicted first


@dataclass
class Session:
    id: str
    language: str
    question: str
    setup: str
    baseline: str                 # last line known to be correct
    wrong: str                    # the line that broke
    line_no: int                  # 1-based number of the wrong line (as the student sees it)
    diagnosis: dict = field(default_factory=dict)
    rung: int = 0
    mode: str = "standard"        # becomes "simple" once the student is confused
    confusion: int = 0
    wrong_attempts: int = 0
    max_rung: int = 0
    phase: str = "fixing"         # fixing | continuing | done
    understood: bool = False
    revealed: bool = False
    errors_fixed: int = 0
    history: list = field(default_factory=list)   # {"role": "tutor"|"student", "text": str}
    corrected_lines: list = field(default_factory=list)


# ---------------------------------------------------------------- prompts
DIAG_SYSTEM = """You are an expert, patient Class 10 maths teacher (India, CBSE/NCERT level).
A student's line broke. Verified facts: the BASELINE line is correct; the STUDENT LINE is not
equivalent to it (checked with SymPy). Work out why the student made the mistake.

Return ONE JSON object:
{
 "error_type": one of %(types)s,
 "concept": "<the idea they need, 2-5 words, e.g. 'distributive property'>",
 "misconception": "<one sentence: what the student probably thought>",
 "correct_step": "<ASCII: what the next line after BASELINE should have been>",
 "ladder": [6 strings, rung 0..5 as defined below]
}
LADDER (student-facing; write in the requested language; maths in normal notation):
0 Nudge: point at the line, ask them to compare it with the line above. Do not name the error.
1 Guiding question: ONE Socratic question about the underlying idea.
2 Smaller question: a much smaller concrete question (tiny numbers or one term).
3 Analogy or picture: an everyday analogy or a small drawing in text (e.g. an area box).
4 Worked mini-example: the SAME idea fully worked on DIFFERENT numbers, then ask them to try their line.
5 Guided reveal: show the corrected line (correct_step) and ask what changed.
RULES: rungs 0-4 must NEVER contain the corrected line or the final answer of the student's
problem. Each rung is 1-3 short sentences (rung 4 may be a few lines). Warm, never judgemental.
ASCII rules for correct_step: * for multiply, ^ for powers, one '='.""" % {"types": ERROR_TYPES}

CLASSIFY_SYSTEM = """You judge a student's reply in a maths tutoring chat. Return JSON:
{"state": one of %(states)s}
understood = reply shows the key idea (in words or numbers). partial = on the right track but
incomplete. confused = says they don't get it, asks for help/example, or guesses randomly.
wrong = confidently states something mathematically incorrect about the idea.
asked_for_answer = asks to be told the answer/solution. off_topic = unrelated.
The reply can be in any language.""" % {"states": STATES}

MESSAGE_SYSTEM = """You are a warm, patient Class 10 maths tutor speaking to ONE student.
You never give the final answer or the corrected line (unless intent is 'reveal').
Return JSON: {"message": "<what you say to the student>"}

Style: in the language requested; maths in normal notation. Short. End with exactly one
question or one small task. If MODE is "simple": 1-2 very short sentences, plain words, tiny
numbers, or a small picture in text. Never scold; if the student is confused, say that is
normal and try a different angle. If you receive a SEED hint, keep its idea and rephrase it
using the student's own words where possible.
Intents:
 hint        -> deliver the SEED hint (adapted to what the student just said)
 ask_rewrite -> the student has the idea; ask them to rewrite the broken line themselves
 redirect    -> kindly decline to give the answer / get back on track, repeat one small question
 attempt_failed -> their rewritten line was checked by a calculator and doesn't match; say so
                   without saying what is wrong with it, then give the SEED hint
 free        -> answer the student's question briefly without solving their problem"""


# ---------------------------------------------------------------- helpers
def _norm(s: str) -> str:
    s = mc.normalize(s).lower()
    return re.sub(r"[\s*·]", "", s)


def leaks(text: str, secrets: list[str]) -> bool:
    """True if `text` contains a protected string (corrected line / final answer)."""
    t = _norm(text)
    return any(sec and len(sec) >= 3 and sec in t for sec in map(_norm, secrets))


def next_rung(rung: int, state: str) -> int:
    """Deterministic ladder movement. Confused/wrong replies step DOWN to easier help."""
    if state in ("confused", "wrong"):
        return min(rung + 1, MAX_RUNG)
    return rung       # understood / partial / asked_for_answer / off_topic: stay


def fallback_ladder(line_no: int) -> list[str]:
    return [
        f"Look closely at line {line_no} and compare it with the line above. Is every part of the line above still there, handled correctly?",
        f"Which operation did you do to get from the line above to line {line_no}? Does that operation apply to every term it should?",
        "Let's try a tiny version. Pick one small piece of your line and do just that piece slowly. What do you get?",
        "Try replacing x with a simple number (like 1) in the line above and in your line. Do both sides give the same result?",
        "Here is a similar problem with other numbers: 3(x+2)=15. Work it with the same idea, then try your own line again.",
        "I'll show you this one line. Compare it with yours and tell me what changed.",
    ]


def _local(s: Session, text: str) -> str:
    """Template strings are English; translate best-effort for other languages."""
    if s.language.lower().startswith("en"):
        return text
    try:
        out = llm.ask_json("Translate the student-facing text into %s. Keep maths notation "
                           'unchanged. Return JSON {"message": "..."}' % s.language, text, 400)
        return out.get("message") or text
    except Exception:
        return text


def _secrets(s: Session) -> list[str]:
    out = []
    if s.diagnosis.get("correct_step"):
        out.append(s.diagnosis["correct_step"])
    try:                                  # also protect the final answer, e.g. "x=3"
        sol = mc.solutions(mc.parse_step(s.setup))
        if sol is not None and getattr(sol, "is_FiniteSet", False):
            sym = next(iter(mc.parse_step(s.setup).symbols))
            out += [f"{sym}={v}" for v in sol]
    except Exception:
        pass
    return out


# ---------------------------------------------------------------- diagnosis
def diagnose(question: str, setup: str, baseline: str, wrong: str, line_no: int,
             language: str) -> dict:
    prompt = (f"LANGUAGE: {language}\nQUESTION: {question}\nEQUATION: {setup}\n"
              f"BASELINE (correct): {baseline}\nSTUDENT LINE {line_no} (not equivalent): {wrong}")
    d = llm.ask_json(DIAG_SYSTEM, prompt, max_tokens=1600)
    fb = fallback_ladder(line_no)
    ladder = [str(x) for x in (d.get("ladder") or [])][:6]
    ladder += fb[len(ladder):]
    etype = d.get("error_type") if d.get("error_type") in ERROR_TYPES else "conceptual_misunderstanding"

    # Never trust the model's "correct step": verify it with SymPy against the baseline.
    correct = None
    try:
        cs = str(d.get("correct_step", ""))
        if mc.check_step(mc.parse_step(baseline), mc.parse_step(cs)).status == "ok":
            correct = cs
    except mc.MathParseError:
        pass
    diag = {"error_type": etype, "concept": str(d.get("concept", "the idea behind this step"))[:60],
            "misconception": str(d.get("misconception", ""))[:300], "correct_step": correct,
            "ladder": ladder}
    return diag


def _sanitise_ladder(s: Session):
    """Rungs 0-4 must not leak. Replace any that do with the safe fallback."""
    fb = fallback_ladder(s.line_no)
    secrets = _secrets(s)
    for i in range(5):
        if leaks(s.diagnosis["ladder"][i], secrets):
            s.diagnosis["ladder"][i] = fb[i]
    if s.diagnosis["correct_step"]:
        s.diagnosis["ladder"][5] = (f"Here is the line that should follow: "
                                    f"{mc.pretty(s.diagnosis['correct_step'])}. "
                                    f"Compare it with yours - what changed?")
    else:
        s.diagnosis["ladder"][5] = fb[4]       # no verified answer to show; stay at the example


def start_session(question: str, setup: str, steps: list[dict], error_index: int,
                  language: str = "English") -> dict:
    baseline = steps[error_index - 1]["expr"] if error_index > 0 else setup
    wrong = steps[error_index]["expr"]
    s = Session(id=uuid.uuid4().hex[:12], language=language, question=question, setup=setup,
                baseline=baseline, wrong=wrong, line_no=error_index + 1)
    s.diagnosis = diagnose(question, setup, baseline, wrong, s.line_no, language)
    _sanitise_ladder(s)
    if len(SESSIONS) >= MAX_SESSIONS:
        SESSIONS.pop(next(iter(SESSIONS)))
    SESSIONS[s.id] = s
    first = s.diagnosis["ladder"][0]
    s.history.append({"role": "tutor", "text": first})
    return public_state(s, first)


# ---------------------------------------------------------------- one tutor turn
def _classify(s: Session, reply: str) -> str:
    last_tutor = next((h["text"] for h in reversed(s.history[:-1]) if h["role"] == "tutor"), "")
    prompt = (f"CONCEPT: {s.diagnosis['concept']}\nCORRECT IDEA (hidden from student): "
              f"{s.diagnosis.get('misconception', '')} / correct line: {s.diagnosis.get('correct_step')}\n"
              f"TUTOR SAID: {last_tutor}\nSTUDENT REPLIED: {reply}")
    try:
        st = llm.ask_json(CLASSIFY_SYSTEM, prompt, max_tokens=60).get("state")
        return st if st in STATES else "partial"
    except llm.LLMFormatError:
        return "partial"


def _say(s: Session, intent: str, reply: str, seed: str = "", extra: str = "") -> str:
    recent = "\n".join(f"{h['role'].upper()}: {h['text']}" for h in s.history[-6:])
    prompt = (f"LANGUAGE: {s.language}\nMODE: {s.mode}\nINTENT: {intent}\nCONCEPT: {s.diagnosis['concept']}\n"
              f"STUDENT'S BROKEN LINE: {mc.pretty(s.wrong)}\nSEED HINT: {seed}\nEXTRA: {extra}\n"
              f"CONVERSATION:\n{recent}\nSTUDENT JUST SAID: {reply}")
    try:
        msg = str(llm.ask_json(MESSAGE_SYSTEM, prompt, max_tokens=500).get("message", "")).strip()
    except llm.LLMFormatError:
        msg = ""
    if not msg or (s.rung < 5 and leaks(msg, _secrets(s))):
        msg = seed or fallback_ladder(s.line_no)[min(s.rung, 4)]   # safe, pre-checked text
    return msg


def _try_math(reply: str):
    if "=" not in reply:
        return None
    try:
        return mc.parse_step(reply)
    except mc.MathParseError:
        return None


def handle_reply(sid: str, reply: str) -> dict:
    s = SESSIONS.get(sid)
    if not s:
        raise KeyError("session not found")
    reply = reply.strip()[:600]
    if not reply:
        raise ValueError("Please type a reply.")
    s.history.append({"role": "student", "text": reply})
    if s.phase == "done":
        return public_state(s, _local(s, "We're finished - well done! Start a new problem whenever you like."))

    attempt = _try_math(reply)
    baseline = mc.parse_step(s.baseline)
    setup = mc.parse_step(s.setup)
    ladder = s.diagnosis["ladder"]

    # ---- the student typed a maths line: SymPy is the judge --------------
    if attempt is not None:
        if _norm(reply) == _norm(s.baseline):
            msg = _local(s, "That's the line we already have. What's the NEXT line after it?")
            return _finish_turn(s, msg)
        chk = mc.check_step(baseline, attempt)
        if chk.status == "ok":
            s.understood = True
            s.baseline = reply
            s.corrected_lines.append(reply)
            if s.phase == "fixing":
                s.errors_fixed += 1
            s.phase = "continuing"
            if mc.is_final(attempt, setup):
                s.phase = "done"
                return _finish_turn(s, _local(s, "That line is correct AND it solves the problem. "
                                              "You found it yourself."), done=True)
            tail = ("You fixed the broken line yourself. " if s.errors_fixed and len(s.corrected_lines) == 1
                    else "That line is correct. ")
            msg = _local(s, tail + "Now carry on from there: what is your next line?")
            return _finish_turn(s, msg)
        if chk.status == "error":
            if s.phase == "continuing":      # a new mistake later in the solution
                return _new_error(s, reply)
            s.wrong_attempts += 1
            s.confusion += 1
            s.mode = "simple"
            s.rung = next_rung(s.rung, "wrong")
            s.max_rung = max(s.max_rung, s.rung)
            return _finish_turn(s, _hint_message(s, "attempt_failed", reply))
        msg = _local(s, "I couldn't check that line. Please write it with one unknown and one '=' sign, "
                     "for example 2x+6=12.")
        return _finish_turn(s, msg)

    # ---- free-text reply while fixing ------------------------------------
    if s.phase == "continuing":
        msg = _say(s, "free", reply, extra="The student is solving on their own. Answer briefly; ask for their next line.")
        return _finish_turn(s, msg)

    state = _classify(s, reply)
    if state in ("confused", "wrong"):
        s.confusion += 1
        s.mode = "simple"
    s.rung = next_rung(s.rung, state)
    s.max_rung = max(s.max_rung, s.rung)
    if state == "understood":
        s.understood = True
        msg = _say(s, "ask_rewrite", reply, seed=f"You have the idea. Now rewrite line {s.line_no} so it is correct.")
    elif state in ("asked_for_answer", "off_topic"):
        msg = _say(s, "redirect", reply, seed=ladder[s.rung])
    else:
        msg = _hint_message(s, "hint", reply)
    return _finish_turn(s, msg)


def _hint_message(s: Session, intent: str, reply: str) -> str:
    if s.rung == 5:                           # the one place the answer may appear
        s.revealed = True
        return _local(s, s.diagnosis["ladder"][5])
    return _say(s, intent, reply, seed=s.diagnosis["ladder"][s.rung])


def _new_error(s: Session, wrong_line: str) -> dict:
    """The student fixed one line but made a different mistake later - re-diagnose."""
    s.line_no += 1
    s.wrong = wrong_line
    s.rung, s.mode, s.phase, s.understood = 0, "standard", "fixing", False
    s.diagnosis = diagnose(s.question, s.setup, s.baseline, wrong_line, s.line_no, s.language)
    _sanitise_ladder(s)
    intro = _local(s, "Careful - there's another slip in that line. ")
    return _finish_turn(s, intro + s.diagnosis["ladder"][0])


def _finish_turn(s: Session, msg: str, done: bool = False) -> dict:
    s.history.append({"role": "tutor", "text": msg})
    return public_state(s, msg)


# ---------------------------------------------------------------- what the browser sees
STAGES = ["Mistake found", "Idea understood", "Line fixed", "Solved"]


def public_state(s: Session, message: str) -> dict:
    """Never includes correct_step or the hidden ladder."""
    stage = 1
    if s.understood:
        stage = 2
    if s.errors_fixed:
        stage = 3
    if s.phase == "done":
        stage = 4
    out = {"session_id": s.id, "message": message, "phase": s.phase,
           "mode": s.mode, "rung": s.rung, "rung_name": RUNG_NAMES[s.rung],
           "stage": stage, "stages": STAGES, "line_no": s.line_no,
           "error_type": s.diagnosis["error_type"], "concept": s.diagnosis["concept"],
           "confusions": s.confusion}
    if s.phase == "done":
        ind = ("high" if s.max_rung <= 1 and not s.revealed else
               "medium" if s.max_rung <= 3 else "building")
        out["summary"] = {"concept": s.diagnosis["concept"], "error_type": s.diagnosis["error_type"],
                          "hint_level_reached": RUNG_NAMES[s.max_rung], "independence": ind,
                          "revealed": s.revealed, "your_lines": s.corrected_lines}
    return out
