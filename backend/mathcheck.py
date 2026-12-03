"""Deterministic maths verification (SymPy).

Design rule: the LLM never decides whether a step is right or wrong.
It only *reads* handwriting and *talks*. Whether line N follows from line N-1
is decided here, with SymPy, so a hallucinating model cannot accuse a student
of a mistake they did not make.

Scope (on purpose): equations in ONE unknown (linear, quadratic, rational...).
Anything we cannot decide is reported as "unverified" - never as an error.
"""
import random
import re
from dataclasses import dataclass, field
from typing import Optional

from sympy import (Abs, EmptySet, FiniteSet, Float, Integer, Rational, S, Symbol,
                   expand, nsimplify, pi, simplify, solveset, sqrt)
from sympy.parsing.sympy_parser import (convert_xor, parse_expr,
                                        standard_transformations)

# --- safe parsing ---------------------------------------------------------
# parse_expr() uses eval(). Student text is untrusted, so we (1) whitelist
# characters, (2) give eval an empty __builtins__, (3) cap sizes/exponents.
_TRANSFORMS = standard_transformations + (convert_xor,)
_GLOBALS = {"Symbol": Symbol, "Integer": Integer, "Float": Float,
            "Rational": Rational, "__builtins__": {}}
_LOCALS = {"sqrt": sqrt, "pi": pi, "abs": Abs}
_ALLOWED = re.compile(r"^[0-9a-zA-Z+\-*/^().=\s,;]+$")


class MathParseError(ValueError):
    """Raised when a line cannot be understood as supported maths."""


def normalize(text: str) -> str:
    t = text.strip()
    for a, b in {"×": "*", "·": "*", "÷": "/", "−": "-", "–": "-", "²": "^2",
                 "³": "^3", "√": "sqrt", "\\cdot": "*", "\\times": "*"}.items():
        t = t.replace(a, b)
    t = t.replace("**", "^")
    t = re.sub(r"\\(?:left|right)", "", t)
    return t


def _insert_mult(s: str) -> str:
    """Make implicit multiplication explicit: 2x -> 2*x, 2(x+1) -> 2*(x+1)."""
    s = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", s)          # 2x, 2(, 2sqrt
    s = re.sub(r"\)\s*([a-zA-Z0-9(])", r")*\1", s)           # )(  )x  )2
    s = re.sub(r"(?<![a-zA-Z])([a-zA-Z])\s*(?=\()", r"\1*", s)  # x( -> x*(  (not sqrt()
    return s


def _to_expr(text: str):
    t = _insert_mult(text.strip())
    if not t:
        raise MathParseError("empty expression")
    if len(t) > 120 or re.search(r"\d{7,}", t) or re.search(r"\^\s*\(?\s*\d{3,}", t) or t.count("^") > 4 \
            or re.search(r"\^\s*\(?\s*[0-9a-zA-Z.]+\s*\)?\s*\^", t):  # stacked powers like 9^9^9
        raise MathParseError("expression too large")
    try:
        e = parse_expr(t, transformations=_TRANSFORMS, global_dict=dict(_GLOBALS),
                       local_dict=dict(_LOCALS), evaluate=True)
        # decimals -> exact rationals so 0.5 == 1/2
        return nsimplify(e, rational=True)
    except Exception as exc:  # SyntaxError, NameError, TypeError ...
        raise MathParseError(f"cannot read '{text.strip()}'") from exc


@dataclass
class Parsed:
    kind: str                      # 'eq' | 'expr' | 'set'
    raw: str
    lhs: object = None
    rhs: object = None
    expr: object = None
    symbol: Optional[Symbol] = None
    values: Optional[FiniteSet] = None

    @property
    def symbols(self) -> set:
        if self.kind == "set":
            return {self.symbol}
        if self.kind == "eq":
            return set((self.lhs - self.rhs).free_symbols)
        return set(self.expr.free_symbols)


def parse_step(text: str) -> Parsed:
    t = normalize(text)
    if not t:
        raise MathParseError("empty line")
    if not _ALLOWED.match(t):
        raise MathParseError("contains characters I cannot read")
    if re.search(r"[<>]|!=", t):
        raise MathParseError("inequalities are not supported yet")

    parts = [p.strip() for p in re.split(r"\bor\b|;|,", t, flags=re.I) if p.strip()]
    if len(parts) > 1:                       # "x=2 or x=3"  /  "x = 2, 3"
        sym, vals = None, []
        for i, p in enumerate(parts):
            if p.count("=") == 1:
                l, r = (_to_expr(x) for x in p.split("="))
                if not isinstance(l, Symbol) or r.free_symbols:
                    raise MathParseError("a list of answers must look like x=2 or x=3")
                if sym is not None and l != sym:
                    raise MathParseError("a list of answers must use one unknown")
                sym = l
                vals.append(r)
            elif i > 0 and sym is not None and p.count("=") == 0:
                v = _to_expr(p)
                if v.free_symbols:
                    raise MathParseError("a list of answers must be numbers")
                vals.append(v)
            else:
                raise MathParseError("a list of answers must look like x=2 or x=3")
        return Parsed("set", text, symbol=sym, values=FiniteSet(*vals))

    n_eq = t.count("=")
    if n_eq == 1:
        l, r = t.split("=")
        return Parsed("eq", text, lhs=_to_expr(l), rhs=_to_expr(r))
    if n_eq > 1:
        raise MathParseError("one '=' per line please")
    return Parsed("expr", text, expr=_to_expr(t))


def solutions(p: Parsed):
    """Real solution set of a one-unknown equation (None if not decidable)."""
    if p.kind == "set":
        return p.values
    if p.kind != "eq":
        return None
    d = p.lhs - p.rhs
    syms = d.free_symbols
    if len(syms) != 1:
        return None
    try:
        return solveset(d, next(iter(syms)), S.Reals)
    except Exception:
        return None


def _numerically_equal(a, b) -> Optional[bool]:
    """Spot-check two expressions at random points. False is conclusive."""
    syms = list((a.free_symbols | b.free_symbols))
    rnd = random.Random(7)
    checked = 0
    for _ in range(6):
        pt = {s: Rational(rnd.randint(2, 19), rnd.randint(1, 5)) for s in syms}
        try:
            va, vb = complex((a).subs(pt)), complex((b).subs(pt))
        except Exception:
            continue
        checked += 1
        if abs(va - vb) > 1e-9 * max(1, abs(va)):
            return False
    return True if checked >= 3 else None


@dataclass
class StepCheck:
    status: str          # 'ok' | 'error' | 'unverified'
    reason: str = ""


def check_step(prev: Parsed, cur: Parsed) -> StepCheck:
    """Does `cur` follow from `prev`? (same solutions / same value)"""
    # numeric statements such as 6 = 7
    if cur.kind == "eq" and not cur.symbols:
        if simplify(cur.lhs - cur.rhs) != 0:
            return StepCheck("error", "this line says something that is not true")
    try:
        if prev.kind in ("eq", "set") and cur.kind in ("eq", "set"):
            if prev.symbols != cur.symbols and prev.symbols and cur.symbols:
                return StepCheck("unverified", "different unknowns on these lines")
            A, B = solutions(prev), solutions(cur)
            if A is not None and B is not None:
                if A == B:
                    return StepCheck("ok")
                return StepCheck("error", "the values of the unknown that work here "
                                          "are not the same as on the line above")
            # fallback: one equation is a constant multiple of the other
            d1, d2 = prev.lhs - prev.rhs, cur.lhs - cur.rhs
            ratio = simplify(d1 / d2) if d2 != 0 else None
            if ratio is not None and not ratio.free_symbols and ratio != 0:
                return StepCheck("ok")
            return StepCheck("unverified", "too many unknowns for me to check")
        if prev.kind == "expr" and cur.kind == "expr":
            diff = simplify(expand(prev.expr - cur.expr))
            if diff == 0:
                return StepCheck("ok")
            num = _numerically_equal(prev.expr, cur.expr)
            if num is True:
                return StepCheck("ok")
            if num is False:
                return StepCheck("error", "this expression has a different value from the line above")
            return StepCheck("unverified", "could not compare")
    except Exception:
        return StepCheck("unverified", "could not compare")
    return StepCheck("unverified", "these two lines are different kinds of statement")


def is_final(cur: Parsed, setup: Parsed) -> bool:
    """Is `cur` the fully solved form (x = value) of the original equation?"""
    if setup.kind != "eq":
        return False
    solved_form = cur.kind == "set" or (
        cur.kind == "eq" and isinstance(cur.lhs, Symbol) and not cur.rhs.free_symbols)
    if not solved_form:
        return False
    S0 = solutions(setup)
    return S0 is not None and S0 != EmptySet and solutions(cur) == S0


def pretty(text: str) -> str:
    """Human-readable form for display (2*x -> 2x, ^ kept)."""
    t = normalize(text)
    t = re.sub(r"(?<=[\dA-Za-z)])\*(?=[A-Za-z(])", "", t)
    return t.replace("*", "·")


# --- whole-solution verification -----------------------------------------
CONF_THRESHOLD = 0.7


def verify_chain(setup_text: str, steps: list[dict]) -> dict:
    """Walk the student's lines in order and find the FIRST broken one.

    Rule: we only accuse the student of an error if every line up to and
    including it was read confidently and parsed cleanly. Otherwise we ask the
    student to confirm the transcription first (handwriting-uncertainty rule).
    """
    try:
        setup = parse_step(setup_text)
    except MathParseError as e:
        raise MathParseError(f"I could not read the problem as an equation ({e}). "
                             "Please edit the equation above.") from e
    if setup.kind != "eq":
        raise MathParseError("This prototype works on questions that can be written as one "
                             "equation, e.g. 2(x+3)=12. Please edit the equation above.")

    results, needs_confirm = [], []
    prev, first_error, last_ok_final = setup, None, False
    for i, st in enumerate(steps):
        sid, text = st.get("id", i + 1), st.get("expr", "")
        conf = float(st.get("confidence", 1.0))
        try:
            cur = parse_step(text)
        except MathParseError as e:
            results.append({"id": sid, "status": "unreadable", "reason": str(e)})
            needs_confirm.append(sid)
            break
        if conf < CONF_THRESHOLD:
            results.append({"id": sid, "status": "uncertain",
                            "reason": "I am not sure I read this line correctly"})
            needs_confirm.append(sid)
            break
        chk = check_step(prev, cur)
        results.append({"id": sid, "status": chk.status, "reason": chk.reason})
        if chk.status == "error":
            first_error = i
            break
        prev = cur
        last_ok_final = is_final(cur, setup)

    if first_error is not None:
        verdict = "error"
    elif needs_confirm:
        verdict = "needs_confirmation"
    elif last_ok_final:
        verdict = "all_correct"
    else:
        verdict = "incomplete"
    # lines after the stopping point are not judged
    for st in steps[len(results):]:
        results.append({"id": st.get("id"), "status": "unchecked", "reason": ""})
    return {"verdict": verdict, "error_index": first_error,
            "needs_confirmation": needs_confirm, "results": results}
