"""FastAPI app: four small endpoints + static frontend.

  POST /api/extract              photos/typed text -> question + the student's lines   (LLM vision)
  POST /api/verify               lines -> first broken line                            (SymPy only)
  POST /api/session/start        start tutoring on the broken line                     (LLM + SymPy)
  POST /api/session/{id}/reply   one tutoring turn                                     (LLM + SymPy)
"""
import logging
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()                      # reads .env (never committed)

from . import extract as ex          # noqa: E402  (after load_dotenv so env vars are set)
from . import llm, tutor              # noqa: E402
from . import mathcheck as mc        # noqa: E402

log = logging.getLogger("seekho")
app = FastAPI(title="Seekho Mistake Detective")


@app.exception_handler(llm.LLMUnavailable)
async def _unavailable(_, e):
    return JSONResponse({"detail": str(e)}, status_code=503)


@app.exception_handler(llm.LLMFormatError)
async def _format(_, e):
    log.warning("bad model output: %s", e)
    return JSONResponse({"detail": "The AI gave an unusable answer. Please try again."}, status_code=502)


class StepIn(BaseModel):
    id: int
    expr: str = Field(max_length=200)
    confidence: float = 1.0


class VerifyIn(BaseModel):
    setup: str = Field(max_length=200)
    steps: list[StepIn] = Field(max_length=25)


class StartIn(VerifyIn):
    question: str = Field(default="", max_length=600)
    language: str = Field(default="English", max_length=20)


class ReplyIn(BaseModel):
    message: str = Field(max_length=600)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/extract")
async def extract_endpoint(question_image: UploadFile | None = File(None),
                           solution_image: UploadFile | None = File(None),
                           question_text: str = Form(""), solution_text: str = Form("")):
    try:
        q = await question_image.read() if question_image else None
        s = await solution_image.read() if solution_image else None
        return ex.extract(q, s, question_text, solution_text)
    except ValueError as e:
        raise HTTPException(422, str(e))


def _verify(body: VerifyIn) -> dict:
    try:
        return mc.verify_chain(body.setup, [s.model_dump() for s in body.steps])
    except mc.MathParseError as e:
        raise HTTPException(422, str(e))


@app.post("/api/verify")
def verify_endpoint(body: VerifyIn):
    return _verify(body)


@app.post("/api/session/start")
def start_endpoint(body: StartIn):
    # Re-verify on the server: never trust the browser about which line is wrong.
    result = _verify(body)
    if result["verdict"] != "error":
        raise HTTPException(409, "There is no confirmed mistake to work on yet.")
    return tutor.start_session(body.question, body.setup, [s.model_dump() for s in body.steps],
                               result["error_index"], body.language)


@app.post("/api/session/{sid}/reply")
def reply_endpoint(sid: str, body: ReplyIn):
    try:
        return tutor.handle_reply(sid, body.message)
    except KeyError:
        raise HTTPException(404, "This session has expired. Please start again.")
    except ValueError as e:
        raise HTTPException(422, str(e))


app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "frontend", html=True), name="ui")
