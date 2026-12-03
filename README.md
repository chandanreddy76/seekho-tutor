# Red Pen – an AI maths tutor that marks your thinking, not your answer

Seekho AI Intern – Stage 1. A Class 10 student uploads a photo of a question and a photo of their
handwritten attempt. Red Pen finds the **first line where their reasoning broke**, circles it like a
teacher would, and then guides the student to fix it themselves. It never prints the full solution.

**Demo video (max 5 min):** <ADD LINK HERE>

## The idea in one sentence
**The LLM reads and talks. SymPy judges.** A language model can misread handwriting or hallucinate a
mistake, so every claim "line 3 is wrong" is decided by a deterministic maths check, and the tutor only
accuses the student when the handwriting was read with high confidence.

## What makes it different
- **Red-pen view** – the broken line is marked on the notebook page *and* as a red box over the student's photo.
- **Hint Ladder** – six rungs: nudge → guiding question → smaller question → analogy/picture → worked
  mini-example (different numbers) → guided reveal of just that one line. The ladder only moves down when
  the student is confused or wrong, so a quick learner gets one nudge and a confused learner gets
  simpler wording, smaller questions and examples. **Same engine, different path.**
- **Student writes the fix** – the student types the corrected line; SymPy checks it. Then they continue
  line by line until `x = value` is reached. Each new slip is re-diagnosed.
- **Answer-leak guard** – every tutor message is checked; if it contains the corrected line or final answer
  before the last rung, it is replaced by a safe pre-checked hint.
- **Handwriting honesty** – lines read with confidence < 0.7 are never called errors; the student is asked
  to confirm or edit the transcription first.
- **Multilingual tutor** – choose English, Hindi, Kannada, Tamil or Telugu for the tutor's wording.

## How it works
```
photos / typed text
      │  POST /api/extract      Gemini vision model transcribes question + each line (+ confidence, line position)
      ▼
confirm / edit transcription (student)
      │  POST /api/verify       SymPy: does line N have the same solutions as line N-1?  → first broken line
      ▼
      │  POST /api/session/start  LLM diagnoses the mistake type + writes the 6-rung ladder;
      │                           the "correct step" it proposes is itself verified by SymPy
      ▼
      │  POST /api/session/{id}/reply   student reply →
      │        typed maths line?  → SymPy decides (correct / wrong / can't check)
      │        free text?         → LLM classifies (understood/partial/confused/wrong/…)
      │        next_rung()        → plain Python moves the ladder
      │        LLM words the message for that rung → leak check → student
      ▼
solved: summary (idea to remember, help level reached)
```

Files: `backend/mathcheck.py` (SymPy), `backend/extract.py` (vision), `backend/tutor.py` (ladder +
sessions), `backend/llm.py` (API wrapper), `backend/main.py` (routes), `frontend/index.html` (UI).

## Setup
Requires Python 3.10+ and a free Google Gemini API key (get one at https://aistudio.google.com/apikey).
```bash
git clone <this repo> && cd seekho-tutor
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then put your key in .env
uvicorn backend.main:app --reload
```
Open http://localhost:8000. Run the tests (no API key needed): `pytest`.

## Testing
`tests/test_flow.py` (22 tests) replaces the LLM with a deterministic fake and checks: SymPy finds the first
broken line on two different problems, unclear handwriting is never accused, hostile input is rejected,
rung movement, answer-leak protection, and both student journeys (quick and confused) through the same engine.
The vision step and the real model wording must be tested by hand with real photos (see `docs/DEMO_SCRIPT.md`).

## Limitations (honest list)
- Works on questions that reduce to **one equation in one unknown** (linear, quadratic, simple rational).
  Systems, inequalities, geometry and word-problem diagrams are not supported yet.
- Sessions are kept in memory (lost on restart). Fine for a prototype.
- The red box over the photo uses the model's estimate of where the line is, so it is approximate.
- Non-English tutor wording depends on the model and has had little testing.

## Technologies
FastAPI, Uvicorn, SymPy, Pillow, Google Gemini API (vision + text), vanilla HTML/CSS/JS, pytest.

## Credits
Open-source libraries: FastAPI, Uvicorn, SymPy, Pillow, python-dotenv, pytest, httpx, the Google Gemini API. Fonts: Kalam and Atkinson Hyperlegible (Google Fonts, OFL). The code was written with help
from an AI assistant (Claude) and reviewed by the author.
