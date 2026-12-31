"""Stored textbook answers -> parts and quantities (value, unit, SI value, dimension).

The localwiki export gives answers as text with inline LaTeX, e.g.
  "a. 571 W; b. \\(1.70 \\times {10}^4{ \\text{W/m}}^2\\); c. ..."
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .units import Dim, unit_from_text

_GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π",
          "omega": "ω", "Omega": "Ω", "Delta": "Δ", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ"}


def flatten_latex(s: str) -> str:
    """Inline-LaTeX text -> plain text that keeps numbers, units and words."""
    t = s or ""
    t = t.replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ").replace("$", " ")
    t = re.sub(r"\\(?:text|mathrm|textrm|mbox|operatorname|textit|mathit|textbf|mathbf)\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", t)
    t = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", t)
    for a, b in (("\\times", "×"), ("\\cdot", "·"), ("\\,", " "), ("\\;", " "), ("\\ ", " "), ("\\%", "%"),
                 ("\\circ", "°"), ("^\\circ", "°"), ("−", "-"), ("–", "-"), ("\\left", ""), ("\\right", ""),
                 ("\\approx", "≈"), ("\\pm", "±"), ("\\infty", "∞")):
        t = t.replace(a, b)
    t = re.sub(r"\\([A-Za-z]+)", lambda m: _GREEK.get(m.group(1), " "), t)
    t = t.replace("{", "").replace("}", "").replace("^°", "°")
    return " ".join(t.split())


@dataclass
class Quantity:
    value: float                 # as written
    unit: str | None
    si: float
    dims: Dim | None
    text: str

    def __repr__(self) -> str:   # answers are reference material: keep them out of casual output
        return "Quantity(<hidden>)"


@dataclass
class AnswerPart:
    label: str | None
    text: str
    quantities: list = field(default_factory=list)

    def __repr__(self) -> str:
        return f"AnswerPart(label={self.label!r}, n={len(self.quantities)})"


_PART_SPLIT = re.compile(r"(?:^|(?<=[;.\s]))\(?([a-h])[.)]\s+")
_NUM_UNIT = re.compile(
    r"(?<![\w.^])(-?\d+(?:\.\d+)?)(?:\s*(?:×|x|\*)\s*10\s*\^\s*\(?\s*([-+]?\d+)\s*\)?)?"
    r"(?:\s*(?P<unit>(?:°\s*[CF]|[A-Za-zΩμµ°%][A-Za-zΩμµ°]*(?:\s*\^\s*-?\d)?)"
    r"(?:\s*[·*/]\s*\(?[A-Za-zΩμµ°][A-Za-zΩμµ°]*(?:\s*\^\s*-?\d)?\)?|\s+(?:[A-Za-zΩμµ][A-Za-zΩμµ]?)(?:\s*\^\s*-?\d)?(?=\s*(?:$|[;,.)])))*))?")


def _unit(text: str | None):
    if not text:
        return None, None
    t = text.strip().rstrip(".,;")
    t = t.replace("·", "*").replace("°C", "degC").replace("° C", "degC").replace("°F", "degF")
    t = t.replace("°", "deg")
    if t == "%":
        return "%", None
    words = t.split()
    # try the longest prefix that parses as a unit ("m/s to the left" -> "m/s")
    for n in range(len(words), 0, -1):
        cand = " ".join(words[:n])
        info = unit_from_text(cand)
        if info is not None:
            return cand, info
    return None, None


def quantities(text: str) -> list[Quantity]:
    flat = flatten_latex(text)
    out = []
    for m in _NUM_UNIT.finditer(flat):
        try:
            v = float(m.group(1))
        except ValueError:
            continue
        if m.group(2):
            e = int(m.group(2))
            if abs(e) > 300:
                continue
            v *= 10.0 ** e
        unit_text, info = _unit(m.group("unit"))
        if unit_text == "%":
            out.append(Quantity(v, "%", v / 100.0, Dim(), m.group(0)))
            continue
        if info is None:
            out.append(Quantity(v, None, v, None, m.group(0)))
        else:
            out.append(Quantity(v, unit_text, v * info.factor + info.offset, info.dims, m.group(0)))
    return out


def parse_answer(text: str) -> list[AnswerPart]:
    flat = flatten_latex(text)
    marks = list(_PART_SPLIT.finditer(flat))
    labels = [m.group(1) for m in marks]
    # only treat as parts if labels run a, b, c ... from the start
    if marks and labels == [chr(97 + i) for i in range(len(labels))] and len(labels) >= 2:
        parts = []
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(flat)
            seg = flat[m.end():end].strip(" ;")
            parts.append(AnswerPart(m.group(1), seg, quantities(seg)))
        return parts
    return [AnswerPart(None, flat, quantities(flat))]


def numbers_in(text: str) -> list[float]:
    """All numbers written in a problem statement (scientific notation combined)."""
    return [q.value for q in quantities(text)]
