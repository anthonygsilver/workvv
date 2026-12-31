"""Problem setup: typed text (or camera text, later) -> givens / target / domain for the user to confirm.

The model extracts; deterministic checks flag anything it may have invented: every given value
must literally appear among the numbers in the problem text.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .answers import numbers_in
from .latex import ParseContext, parse_line
from .llm import DEFAULT_MODEL, LLMError, OllamaClient, brace_subscripts, parse_json
from .model import Given, Problem, value_text_sig
from .units import unit_from_text

DOMAINS = ["algebra", "trig", "calculus", "linear algebra", "ode", "probability", "statistics", "math",
           "mechanics", "waves", "thermo", "em", "optics", "modern", "physics"]

SETUP_SCHEMA = {
    "type": "object",
    "properties": {
        "statement": {"type": "string"},
        "givens": {"type": "array", "items": {"type": "object", "properties": {
            "symbol": {"type": "string"}, "value": {"type": ["string", "null"]},
            "unit": {"type": ["string", "null"]}, "meaning": {"type": "string"}},
            "required": ["symbol", "value", "unit"]}},
        "target": {"type": "string"},
        "domain": {"type": "string", "enum": DOMAINS},
        "relations": {"type": "array", "items": {"type": "string"}},
        "start": {"type": ["string", "null"]},
    },
    "required": ["statement", "givens", "target", "domain"],
}

SETUP_SYSTEM = """You extract the setup of a math or physics problem. You do NOT solve it.
Return JSON with:
- statement: the problem text, tidied, keeping every number and unit exactly as written.
- givens: every quantity the problem states, as {symbol, value, unit, meaning}.
  symbol: the short LaTeX symbol a student would write (m, v_0, \\theta, \\mu_k, R_1, \\Delta T).
  value: the number exactly as written in the problem (a string), or null if the quantity is symbolic.
  unit: the unit as written (kg, m/s^2, N, cm, deg, degC, ohm), or null for a pure number.
- target: the LaTeX symbol for the quantity asked for. If several parts are asked, the first one.
- domain: the closest of the allowed values.
- relations: equations the problem itself states (e.g. a system to solve), in LaTeX. Never formulas you know.
- start: for simplify / differentiate / integrate tasks, the expression to work on in LaTeX
  (e.g. \\frac{d}{dx}(x^2 \\sin x)); otherwise null.
Never include intermediate results, methods, formulas, or the answer."""


@dataclass
class SetupDraft:
    problem: Problem
    warnings: list = field(default_factory=list)   # (given index or None, message) for the confirm dialog


def extract(text: str, client: OllamaClient | None = None, model: str = DEFAULT_MODEL) -> SetupDraft:
    client = client or OllamaClient()
    raw = client.chat(model, [{"role": "system", "content": SETUP_SYSTEM},
                              {"role": "user", "content": text}], schema=SETUP_SCHEMA, temperature=0.0)
    d = parse_json(raw)
    if d is None:
        raise LLMError("setup extraction returned no JSON")
    return validate(d, text)


def validate(d: dict, text: str) -> SetupDraft:
    domain = (d.get("domain") or "math").strip().lower()
    if domain not in DOMAINS:
        domain = "math"
    givens, warnings = [], []
    written = numbers_in(text)
    ctx = ParseContext(domain)
    for i, g in enumerate(d.get("givens") or []):
        sym = brace_subscripts((g.get("symbol") or "").strip())
        val = g.get("value")
        unit = (g.get("unit") or None)
        if not sym:
            continue
        pl = parse_line(sym, ctx)
        if not pl.has_math or len(pl.chains[0].sides) != 1:
            warnings.append((len(givens), f"symbol {sym!r} is not a single symbol"))
        if val is not None and str(val).strip() != "":
            v, _ = value_text_sig(val)
            if v is None:
                warnings.append((len(givens), f"value {val!r} is not a number"))
            elif not any(abs(v - w) <= 1e-9 * max(1.0, abs(w)) for w in written):
                warnings.append((len(givens), f"value {val!r} does not appear in the problem text"))
        else:
            val = None
        if unit and unit_from_text(unit) is None:
            warnings.append((len(givens), f"unit {unit!r} not recognized"))
        givens.append(Given(sym, val, unit))
    # givens with physical units mean physics, whatever label the model picked (constants depend on it)
    from .units import PHYSICS_DOMAINS
    if domain not in PHYSICS_DOMAINS and any(
            g.unit and (info := unit_from_text(g.unit)) is not None and not info.dims.dimensionless for g in givens):
        domain = "physics"
    target = (d.get("target") or "").strip() or None
    prob = Problem(statement=(d.get("statement") or text).strip(), givens=givens, target=target, domain=domain,
                   relations=[r for r in (d.get("relations") or []) if isinstance(r, str) and r.strip()],
                   start=d.get("start") or None)
    return SetupDraft(prob, warnings)
