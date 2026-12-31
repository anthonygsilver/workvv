"""Confirmed problem setup and the (internal-only) reference."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import sympy as sp

from .units import Dim, to_si, unit_from_text


@dataclass
class Given:
    symbol: str                   # LaTeX as confirmed by the user, e.g. "v_0", "\\mu_k", "f(x)"
    value: str | float | None = None   # number, LaTeX expression, or None (symbolic)
    unit: str | None = None


@dataclass
class Problem:
    statement: str = ""
    givens: list = field(default_factory=list)       # list[Given]
    target: str | None = None
    domain: str = "math"
    relations: list = field(default_factory=list)    # LaTeX equations stated by the problem
    start: str | None = None                         # expression the work starts from (simplify / d/dx ...)
    free: list = field(default_factory=list)         # LaTeX symbols that are free variables

    @staticmethod
    def from_dict(d: dict) -> "Problem":
        givens = [Given(g.get("symbol", ""), g.get("value"), g.get("unit")) for g in d.get("givens", [])]
        return Problem(d.get("statement", ""), givens, d.get("target"), d.get("domain", "math") or "math",
                       list(d.get("relations", [])), d.get("start"), list(d.get("free", [])))

    @staticmethod
    def load(path: str | Path) -> "Problem":
        return Problem.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def value_text_sig(value) -> tuple[float | None, bool]:
    """(numeric value, is_approximate) for a given's value; non-numbers -> (None, False)."""
    if value is None:
        return None, False
    if isinstance(value, bool):
        return None, False
    if isinstance(value, (int, float)):
        return float(value), isinstance(value, float) and not float(value).is_integer()
    t = str(value).strip().replace("{", "").replace("}", "").replace("−", "-").replace("\\(", "").replace("\\)", "")
    t2 = re.sub(r"\s*(?:\\times|×|\*|x)\s*10\s*\^\s*([+-]?\d+)", r"e\1", t)
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*\\?%\s*", t2)
    if m:  # "40.0%"
        return float(m.group(1)) / 100.0, True
    try:
        return float(t2), ("." in t) or ("e" in t2.lower())
    except ValueError:
        return None, False


# --------------------------------------------------------------------------- reference
@dataclass
class Milestone:
    value: float                  # SI magnitude
    dims: Dim | None = None
    name: str = ""                # internal only, never rendered

    def __repr__(self) -> str:
        return "Milestone(<hidden>)"


@dataclass
class Reference:
    """Built internally (step 2) or loaded for tests. Never rendered, never logged."""
    trust: str = "single"                       # wiki > consensus > single
    milestones: list = field(default_factory=list)
    final_value: float | None = None            # SI
    final_dims: Dim | None = None
    final_expr: object = None                   # LaTeX string, or a SymPy expression in the problem's symbols
    final_tol: float = 0.0                      # extra relative tolerance (rounding of a stored textbook answer)
    final_fp: tuple | None = None               # final value in each of the session's sample worlds

    def __repr__(self) -> str:
        return f"Reference(trust={self.trust!r}, <contents hidden>)"

    __str__ = __repr__

    @staticmethod
    def from_dict(d: dict) -> "Reference":
        ms = []
        for m in d.get("milestones", []):
            v, dims = _si(m.get("numeric_value"), m.get("unit"))
            if v is not None:
                ms.append(Milestone(v, dims, m.get("name", "")))
        f = d.get("final") or {}
        fv, fd = _si(f.get("numeric_value"), f.get("unit"))
        if fd is None and f.get("unit"):
            info = unit_from_text(f["unit"])
            fd = info.dims if info else None
        return Reference(d.get("trust", "single"), ms, fv, fd, f.get("sympy_expr") or f.get("latex"))

    @staticmethod
    def load(path: str | Path) -> "Reference":
        return Reference.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _si(value, unit) -> tuple[float | None, Dim | None]:
    if value is None:
        return None, None
    v, _ = value_text_sig(value)
    if v is None:
        return None, None
    si, dims = to_si(v, unit)
    return si, dims


TRUST_WEIGHT = {"wiki": 1.0, "consensus": 0.8, "single": 0.4}
