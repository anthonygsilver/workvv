"""Reference builder (internal only). Runs after the user confirms the setup.

1. localwiki match: a confident match with a stored numeric answer is authoritative for the
   final-answer check (trust 'wiki').
2. Local LLM solve, 3-5 samples. The model writes each step as a *definition in symbols*
   (symbol = LaTeX in the givens / constants / earlier steps). We evaluate every step ourselves,
   in the session's own numeric worlds, so the model's arithmetic is never trusted and symbolic
   problems get numeric fingerprints from the session's random values.
3. Samples agree when their fingerprints agree. Milestones = step values most samples share.
   Trust: wiki > consensus > single. If the wiki answer disagrees with the LLM's final answer,
   the LLM milestones are dropped and only the final-answer check is kept.

The resulting Reference lives in memory only. Nothing in this module prints or logs it.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import sympy as sp

from .answers import parse_answer
from .latex import ParseContext, parse_line, user_symbols
from .library import Library
from .llm import DEFAULT_MODEL, LLMError, OllamaClient, brace_subscripts, parse_json
from .model import Milestone, Reference, value_text_sig
from .numeric import EvalError, ev, solve_univariate
from .units import constants_for, to_si, unit_from_text
from .world import rand_value

SOLVE_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "items": {"type": "object", "properties": {
            "symbol": {"type": "string"}, "latex": {"type": "string"}, "unit": {"type": ["string", "null"]}},
            "required": ["symbol", "latex"]}},
        "final": {"type": "object", "properties": {"latex": {"type": "string"}, "unit": {"type": ["string", "null"]}},
                  "required": ["latex"]},
        "data": {"type": "array", "items": {"type": "object", "properties": {
            "symbol": {"type": "string"}, "value": {"type": ["number", "string"]}, "unit": {"type": ["string", "null"]}},
            "required": ["symbol", "value"]}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["steps", "final"],
}

SOLVE_SYSTEM = """You are an expert math and physics solver. Solve the problem completely and carefully.
Write the solution as a list of steps. Each step DEFINES one new symbol:
  {"symbol": "<new LaTeX symbol>", "latex": "<LaTeX expression>", "unit": "<SI unit or null>"}
The expression may use ONLY: the given symbols, the listed constants, symbols you declare in "data",
and symbols defined in earlier steps.
If the problem needs a value that is not given (a physical constant or a table value such as the density
of air, a specific heat, the mass of an atom, a resistivity), declare it in "data":
  {"symbol": "<LaTeX symbol>", "value": <number>, "unit": "<unit>"} and use that symbol.
Keep expressions symbolic: do not plug in numbers for given symbols (they are evaluated for you).
If the answer must be in a particular unit (ns, eV, ft^2, GHz), still give the final in SI and its SI unit.
Angles are used directly in \\sin, \\cos (their units are handled for you).
Use plain LaTeX: \\frac{a}{b}, \\sqrt{x}, x^{2}, \\sin, \\cos, \\ln, subscripts like v_{0}.
Then give "final": {"latex": expression for the target in the same symbols, "unit": its SI unit or null}.
Return only the JSON."""


@dataclass
class SampleResult:
    ok: bool
    steps: list = field(default_factory=list)   # [(fingerprint tuple, dims|None)]
    final_fp: tuple | None = None
    final_expr: sp.Expr | None = None
    final_dims: object = None
    error: str = ""
    cancelled: set = field(default_factory=set)   # undefined symbols that had to cancel out


@dataclass
class BuildReport:
    """Counts only (safe to show in dev tools). No values."""
    trust: str | None = None
    wiki_match: bool = False
    wiki_used: bool = False
    samples: int = 0
    valid: int = 0
    agreeing: int = 0
    milestones: int = 0
    seconds: float = 0.0
    error: str = ""


def _fp_close(a: tuple, b: tuple, rel: float) -> bool:
    return all(abs(x - y) <= rel * max(abs(x), abs(y), 1e-300) for x, y in zip(a, b))


class ReferenceBuilder:
    def __init__(self, client: OllamaClient | None = None, library: Library | None = None, *,
                 model: str = DEFAULT_MODEL, samples: int = 3, max_samples: int = 5, temperature: float = 0.7,
                 unload_after: bool = False, think: bool | None = None, num_ctx: int | None = None,
                 before_call=None, num_predict: int | None = None):
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.before_call = before_call   # app hook: lets pending transcriptions go first
        self.truncated = 0
        self.client = client
        self.library = library
        self.model = model
        self.samples = samples
        self.max_samples = max_samples
        self.temperature = temperature
        self.unload_after = unload_after
        self.think = think
        self.report = BuildReport()

    # ------------------------------------------------------------------ public
    def build(self, session) -> Reference | None:
        t0 = time.time()
        rep = self.report = BuildReport()
        prob = session.problem
        rel = 5e-3 if session.is_physics else 1e-6

        wiki_alts, wiki_tol, match = [], 0.0, None
        if self.library is not None and self.library.available() and prob.statement:
            try:
                match = self.library.best(prob.statement)
            except Exception:
                match = None
            if match is not None:
                rep.wiki_match = True
                for part in parse_answer(match.exercise.answer_text):
                    wiki_alts.extend(part.quantities)

        results: list[SampleResult] = []
        if self.client is not None:
            shots = []
            if self.library is not None and self.library.available() and prob.statement:
                try:
                    shots = self.library.similar(prob.statement, k=2, exclude=match.exercise.id if match else None,
                                                 domain=prob.domain)
                except Exception:
                    shots = []
            messages = self._messages(session, shots)
            n = 0
            while n < self.max_samples:
                n += 1
                try:
                    if self.before_call is not None:
                        self.before_call()
                    raw = self.client.chat(self.model, messages, schema=SOLVE_SCHEMA, temperature=self.temperature,
                                           seed=1000 + n, think=self.think, num_ctx=self.num_ctx,
                                           num_predict=self.num_predict)
                    self.truncated += getattr(self.client, "last_done_reason", None) == "length"
                    results.append(self._evaluate(parse_json(raw), session))
                except LLMError as e:
                    rep.error = str(e)
                    break
                if n >= self.samples:
                    clusters = self._clusters(results, rel)
                    if clusters and len(clusters[0]) * 2 > n:
                        break
            if self.unload_after:
                self.client.unload(self.model)
        rep.samples = len(results)
        valid = [r for r in results if r.ok]
        rep.valid = len(valid)
        clusters = self._clusters(results, rel)
        best = clusters[0] if clusters else []
        rep.agreeing = len(best)
        llm_final = best[0] if best else None

        # ---- wiki authority
        wiki_q = None
        if wiki_alts:
            numeric = [q for q in wiki_alts if math.isfinite(q.si)]
            if llm_final is not None and llm_final.final_fp is not None:
                for q in numeric:
                    if _close_written(q, llm_final.final_fp[0]):
                        wiki_q = q
                        break
            if wiki_q is None and len(numeric) == 1 and not session._free:
                wiki_q = numeric[0]
        ref = Reference()
        if wiki_q is not None:
            rep.wiki_used = True
            ref.trust = "wiki"
            ref.final_value = wiki_q.si
            ref.final_dims = wiki_q.dims
            ref.final_tol = _written_tol(wiki_q)
            agrees = llm_final is not None and llm_final.final_fp is not None and _close_written(wiki_q, llm_final.final_fp[0])
            if agrees:
                # the book confirms the model; the model's exact value is sharper than the book's rounding
                ref.milestones = self._milestones(best, rel)
                ref.final_value = llm_final.final_fp[0]
                ref.final_fp = llm_final.final_fp
                ref.final_expr = llm_final.final_expr
                ref.final_tol = 0.0
        elif llm_final is not None:
            ref.trust = "consensus" if len(best) >= 2 and len(best) * 2 > len(results) else "single"
            ref.final_expr = llm_final.final_expr
            ref.final_value = llm_final.final_fp[0]
            ref.final_fp = llm_final.final_fp
            ref.final_dims = llm_final.final_dims
            ref.milestones = self._milestones(best, rel)
        else:
            rep.seconds = time.time() - t0
            return None
        rep.trust = ref.trust
        rep.milestones = len(ref.milestones)
        rep.seconds = time.time() - t0
        return ref

    # ------------------------------------------------------------------ prompting
    def _messages(self, session, shots) -> list[dict]:
        prob = session.problem
        lines = [f"Problem ({prob.domain}): {prob.statement}", "", "Given symbols:"]
        for g in prob.givens:
            val = "symbolic (no value)" if g.value in (None, "") else f"{g.value} {g.unit or ''}".strip()
            lines.append(f"  {g.symbol}: {val}")
        consts = [c for c in constants_for(prob.domain)]
        if consts:
            lines.append("Constants you may use: " + ", ".join(sorted(consts)))
        if prob.relations:
            lines.append("Stated relations: " + "; ".join(prob.relations))
        if prob.start:
            lines.append(f"Work on: {prob.start}")
        lines.append(f"Target: {prob.target or 'the quantity asked for'}")
        user = "\n".join(lines)
        msgs = [{"role": "system", "content": SOLVE_SYSTEM}]
        for ex in shots:
            msgs.append({"role": "user", "content": f"Example problem: {ex.problem}"})
            msgs.append({"role": "assistant", "content": f"(worked answer from a textbook) {ex.answer_text}"})
        msgs.append({"role": "user", "content": user})
        return msgs

    # ------------------------------------------------------------------ evaluation
    def _parse(self, latex: str, ctx: ParseContext):
        pl = parse_line(brace_subscripts(latex), ctx)
        if not pl.has_math or not pl.chains or pl.chains[0].relation:
            return None
        return pl.chains[-1].sides[-1].expr

    def _evaluate(self, d: dict | None, session) -> SampleResult:
        if not d or "final" not in d:
            return SampleResult(False, error="no JSON")
        a = self._evaluate_once(d, session, "A")
        if not a.ok or not a.cancelled:
            return a
        # undefined symbols were given random values: the answer must not depend on them
        b = self._evaluate_once(d, session, "B")
        if not b.ok or not _fp_close(a.final_fp, b.final_fp, 1e-6):
            return SampleResult(False, error=f"answer depends on undefined symbols: {sorted(s.name for s in a.cancelled)}")
        a.steps = [sa for sa, sb in zip(a.steps, b.steps) if _fp_close(sa[0], sb[0], 1e-6)]
        a.final_expr = None
        return a

    def _sides(self, latex: str, ctx: ParseContext) -> list:
        pl = parse_line(brace_subscripts(latex), ctx)
        if not pl.has_math or not pl.chains or pl.chains[0].relation:
            return []
        return [s.expr for s in pl.chains[0].sides]

    def _evaluate_once(self, d: dict, session, salt: str) -> SampleResult:
        ctx = session.ctx
        envs = session.seed_envs()
        known = set(session.known_symbols())
        physics = session.is_physics
        # declared data (table values / constants the problem relies on), this sample only
        for item in d.get("data") or []:
            sym = self._parse(str(item.get("symbol", "")), ctx)
            if not isinstance(sym, sp.Symbol) or sym in known:
                continue
            v, _ = value_text_sig(item.get("value"))
            if v is None:
                continue
            si, _dims = to_si(v, item.get("unit") or None)
            envs = [e.bind(sym, complex(si)) for e in envs]
            known.add(sym)
        subs: dict = {}
        steps = []
        cancelled: set = set()
        implicit = False

        def bind_unknowns(expr, exclude=()):
            nonlocal envs
            for s in sorted(user_symbols(expr) - known - set(exclude), key=lambda x: x.name):
                envs = [e.bind(s, complex(rand_value(s.name, k, f"cancel{salt}"))) for k, e in enumerate(envs)]
                known.add(s)
                cancelled.add(s)

        for st in d.get("steps") or []:
            sym_e = self._parse(str(st.get("symbol", "")), ctx)
            sides = self._sides(str(st.get("latex", "")), ctx)
            if not isinstance(sym_e, sp.Symbol) or not sides:
                continue
            info = unit_from_text(st["unit"]) if st.get("unit") else None
            explicit = [x for x in sides if not x.has(sym_e)]
            if len(sides) == 1 or (sym_e in sides and explicit):
                if not explicit:
                    continue
                expr = explicit[-1].xreplace(subs)
                bind_unknowns(expr)
                fp = _fingerprint(expr, envs)
                if fp is None:
                    continue
                subs[sym_e] = expr
                steps.append((fp, info.dims if info else None))
                continue
            # an equation the step's symbol appears in: solve it numerically in each world
            eq = (sides[0] - sides[-1]).xreplace(subs)
            bind_unknowns(eq, exclude=(sym_e,))
            roots = []
            for env in envs:
                try:
                    rs = solve_univariate(eq, sym_e, env, allow_complex=not physics)
                except EvalError:
                    rs = []
                if physics:
                    rs = sorted([r for r in rs if r.real > 0], key=lambda z: z.real) or rs
                roots.append(rs[0] if rs else None)
            if any(r is None for r in roots):
                continue
            envs = [e.bind(sym_e, r) for e, r in zip(envs, roots)]
            known.add(sym_e)
            implicit = True
            steps.append((tuple(r.real for r in roots), info.dims if info else None))
        fin = d.get("final") or {}
        sides = self._sides(str(fin.get("latex", "")), ctx)
        if not sides:
            return SampleResult(False, error="final not parseable")
        fexpr = sides[-1].xreplace(subs)
        bind_unknowns(fexpr)
        ffp = _fingerprint(fexpr, envs)
        if ffp is None:
            return SampleResult(False, error="final not evaluable")
        info = unit_from_text(fin["unit"]) if fin.get("unit") else None
        res = SampleResult(True, steps, ffp, None if implicit else fexpr, info.dims if info else None)
        res.cancelled = cancelled
        return res

    @staticmethod
    def _clusters(results: list, rel: float) -> list[list]:
        clusters: list[list] = []
        for r in results:
            if not r.ok:
                continue
            for c in clusters:
                if _fp_close(c[0].final_fp, r.final_fp, rel):
                    c.append(r)
                    break
            else:
                clusters.append([r])
        clusters.sort(key=len, reverse=True)
        return clusters

    @staticmethod
    def _milestones(cluster: list, rel: float) -> list:
        if not cluster:
            return []
        need = max(2, len(cluster) // 2 + 1) if len(cluster) >= 2 else 1
        cands: list = []
        for r in cluster:
            for fp, dims in r.steps:
                if any(_fp_close(fp, c[0], rel) for c in cands):
                    continue
                count = sum(1 for o in cluster if any(_fp_close(fp, f2, rel) for f2, _ in o.steps))
                if count >= need and not _fp_close(fp, r.final_fp, rel):
                    cands.append((fp, dims))
        return [Milestone(fp[0], dims) for fp, dims in cands]


def _fingerprint(expr, envs) -> tuple | None:
    vals = []
    for env in envs:
        try:
            z = ev(expr, env)
        except EvalError:
            return None
        if not math.isfinite(z.real) or abs(z.imag) > 1e-9 * max(1.0, abs(z.real)):
            return None
        vals.append(z.real)
    return tuple(vals)


def _written_tol(q) -> float:
    """Relative rounding of a stored answer as written (textbook answers are usually 3 s.f.)."""
    import re
    m = re.match(r"\s*-?(\d+)(?:\.(\d+))?", q.text)
    if not m:
        return 0.01
    mant = float(m.group(0))
    if mant == 0:
        return 0.01
    half = 0.5 * 10 ** (-len(m.group(2))) if m.group(2) else (0.05 if abs(mant) < 10 else 0.5)
    return min(0.05, 1.5 * half / abs(mant))


def _close_written(q, value: float) -> bool:
    tol = _written_tol(q) + 2e-3
    return abs(q.si - value) <= tol * max(abs(q.si), abs(value), 1e-300)
