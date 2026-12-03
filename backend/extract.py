"""Step 1 of the pipeline: read the question + the student's handwritten lines.

The vision model only TRANSCRIBES. It is told never to fix the student's
mistakes (models love to "helpfully" correct what they read), and to report a
confidence per line so low-confidence handwriting is confirmed by the student
instead of being turned into a wrong accusation.
"""
import io

from PIL import Image, UnidentifiedImageError

from . import llm

MAX_BYTES = 8 * 1024 * 1024
ALLOWED = {"JPEG", "PNG", "WEBP"}

SYSTEM = """You transcribe a Class 10 maths question and a student's handwritten attempt.
You do NOT solve, grade or correct anything.

Return ONE JSON object, nothing else:
{
 "question": {"text": "<question in words, as printed>",
              "setup": "<the single equation the student must solve, in plain ASCII, or null>"},
 "steps": [ {"id": 1, "expr": "<the student's line in plain ASCII>", "confidence": 0.0-1.0,
             "y_top": 0.0-1.0, "y_bottom": 0.0-1.0, "note": "<only if unclear, else empty>"} ],
 "problems": ["<anything that makes reading unreliable: blur, cut-off, glare...>"]
}

ASCII rules for "setup" and every "expr": use * for multiply, ^ for powers, / for division,
sqrt(...) for roots, one '=' per line, and 'x=2 or x=3' when the student lists two answers.
Example: 2(x+3)=12  ->  2*(x+3)=12.

CRITICAL RULES
- Copy exactly what the student WROTE, including wrong lines. Never repair a mistake. If the
  student wrote 2x+3=12 under 2(x+3)=12, output "2*x+3=12".
- Only maths lines become steps. Skip words like "Let the number be x" or "Therefore".
- If a symbol is ambiguous (is it 6 or b? + or t?), still give your best reading but lower
  the confidence below 0.7 and say what is unclear in "note".
- y_top / y_bottom: where that line sits in the SOLUTION photo, as a fraction of image height
  (0 = top). Estimate carefully; they are used to draw a marker over the photo.
- If the question image has no clear single equation, set "setup" to null.
- Typed text (no photo) is perfectly legible: use confidence 1.0 and y_top = y_bottom = 0."""


def prepare_image(data: bytes) -> tuple[bytes, str]:
    """Validate it is a real image, normalise orientation, downscale, return JPEG."""
    if len(data) > MAX_BYTES:
        raise ValueError("That image is larger than 8 MB. Please upload a smaller photo.")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED:
            raise ValueError("Please upload a JPG, PNG or WEBP photo.")
        img.load()
    except UnidentifiedImageError as e:
        raise ValueError("That file is not a readable image.") from e
    from PIL import ImageOps
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((1600, 1600))           # keeps handwriting readable, keeps tokens low
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue(), "image/jpeg"


def _clean(data: dict) -> dict:
    steps = []
    for i, s in enumerate(data.get("steps") or []):
        expr = str(s.get("expr", "")).strip()
        if not expr:
            continue
        try:
            conf = max(0.0, min(1.0, float(s.get("confidence", 0.5))))
            yt = max(0.0, min(1.0, float(s.get("y_top", 0))))
            yb = max(0.0, min(1.0, float(s.get("y_bottom", 0))))
        except (TypeError, ValueError):
            conf, yt, yb = 0.5, 0.0, 0.0
        steps.append({"id": len(steps) + 1, "expr": expr, "confidence": conf,
                      "y_top": min(yt, yb), "y_bottom": max(yt, yb),
                      "note": str(s.get("note", ""))[:200]})
    q = data.get("question") or {}
    return {"question": {"text": str(q.get("text", ""))[:600], "setup": q.get("setup")},
            "steps": steps, "problems": [str(p)[:200] for p in (data.get("problems") or [])][:5]}


def extract(question_img: bytes | None, solution_img: bytes | None,
            question_text: str = "", solution_text: str = "") -> dict:
    blocks = []
    if question_img:
        blocks += [{"type": "text", "text": "QUESTION PHOTO:"}, llm.image_block(*prepare_image(question_img))]
    elif question_text.strip():
        blocks.append({"type": "text", "text": f"QUESTION (typed): {question_text.strip()[:600]}"})
    if solution_img:
        blocks += [{"type": "text", "text": "STUDENT SOLUTION PHOTO:"}, llm.image_block(*prepare_image(solution_img))]
    elif solution_text.strip():
        blocks.append({"type": "text", "text": f"STUDENT SOLUTION (typed, one line per step):\n{solution_text.strip()[:1500]}"})
    if len(blocks) < 2:
        raise ValueError("Please provide both the question and the student's working.")
    data = _clean(llm.ask_json(SYSTEM, blocks, max_tokens=1800))
    if not data["steps"]:
        raise ValueError("I could not find any maths lines in the working. Try a clearer, "
                         "well-lit photo with the page filling the frame.")
    return data
