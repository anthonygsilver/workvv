"""Session: the user's lines in, a readout out.

Every change (new line, re-transcription, user correction, scribble-delete, ignore) triggers a
recompute in reading order. Worlds over the knowledge set are cached by their fact sequence,
so unchanged prefixes cost nothing.

Leak policy: the Reference is held here and only ever produces booleans / counts
(milestone hit, final verdict, drift). Nothing from it is put into a Readout.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import re
import threading
from dataclasses import dataclass, field
from functools import wraps

import sympy as sp
from sympy.core.function import AppliedUndef

from .dimcheck import DimContext, check_sides, infer_from_line, side_dims
from .latex import CONST_VALUES, PM, ParseContext, ParsedLine, _half_ulp_rel, is_special, parse_line, user_symbols
from .model import TRUST_WEIGHT, Problem, Reference, value_text_sig
from .numeric import Env, EvalError, close, ev, is_real
from .render import Flag, Readout, Transcript, watch_text
from .slips import diagnose
from .units import SPEED_OF_LIGHT, Dim, constants_for, domain_kind, fmt_dims, to_si, unit_from_text
from .world import (CONST, GIVEN, N_SAMPLES, Closure, Fact, Pair, WorldSpec, check_pairs, eval_pair,
                    extend, seed)

READ_THRESHOLD = 0.6
MISMATCH_TRUST = {"wiki"}   # references trusted enough to say "answer doesn't match"


def _locked(fn):
    """Public Session methods are serialized: the reference builder runs on a background thread."""
    @wraps(fn)
    def wrapper(self, *a, **kw):
        with self._lock:
            return fn(self, *a, **kw)
    return wrapper

DRIFT_LINES = 5
_RANK = {"pass": 4, "identity": 4, "def": 3, "undecided": 2, "fail": 1}


# --------------------------------------------------------------------------- data
@dataclass
class Line:
    id: str
    latex: str
    pos: tuple                     # (page, column, y) reading order
    confidence: float = 1.0
    source: str = "model"          # model | user (hand-corrected: locked, confidence 1)
    kind_hint: str | None = None   # prose | diagram | answer | equation | expression
    deleted: bool = False
    ignored: bool = False
    seq: int = 0                   # creation order
    alternatives: list = field(default_factory=list)


@dataclass
class LineResult:
    line: Line
    order: int
    no: int
    parsed: ParsedLine | None = None
    verdict: str = "neutral"       # pass | break | def | neutral | unreadable | skip
    via_ecf: bool = False
    slip: str | None = None
    k: int | None = None           # display number of the line it doesn't follow from (None: givens)
    units: tuple | None = None     # (Dim, Dim)
    unphysical: tuple | None = None  # (quantity, reason)
    answer: str | None = None      # ok | bad
    milestones: set = field(default_factory=set)
    repaired: bool = False
    pairs: list = field(default_factory=list)
    defined: set = field(default_factory=set)


@dataclass
class _Break:
    order: int
    fact: Fact
    superseded: int | None
    syms: frozenset


# --------------------------------------------------------------------------- session
class Session:
    def __init__(self, problem: Problem, reference: Reference | None = None, *,
                 reference_state: str | None = None, salt: str | None = None):
        self._lock = threading.RLock()
        self.problem = problem
        self._reference = reference
        self.reference_state = reference_state or ("ready" if reference is not None else "none")
        self.salt = salt or hashlib.blake2b(problem.statement.encode(), digest_size=6).hexdigest()
        self.lines: dict[str, Line] = {}
        self._seq = itertools.count(1)
        self._parse_cache: dict = {}
        self._closure_cache: dict = {}
        self.results: list[LineResult] = []
        self.show_watch = True
        self._units, self._calc_vars, self._line_funcs, self._dropped_consts = {}, set(), {}, set()
        self._setup()
        self._readout = self._make_readout()

    # ------------------------------------------------------------------ public API
    @_locked
    def set_reference(self, ref: Reference | None, state: str = "ready") -> Readout:
        self._reference = ref
        self.reference_state = state if ref is not None else ("preparing" if state == "preparing" else "none")
        return self.recompute()

    @_locked
    def upsert_line(self, line_id: str, latex: str, pos: tuple | None = None, *, confidence: float = 1.0,
                    kind_hint: str | None = None, alternatives: list | None = None) -> Readout:
        """A (re-)transcription from the model. Ignored for lines the user corrected, unless ink changed
        (the capture layer signals new ink by calling `ink_changed` first)."""
        ln = self.lines.get(line_id)
        if ln is None:
            ln = Line(line_id, latex, pos if pos is not None else (0, 0, len(self.lines)), confidence,
                      kind_hint=kind_hint, seq=next(self._seq), alternatives=alternatives or [])
            self.lines[line_id] = ln
        elif ln.source == "user":
            return self._readout
        else:
            ln.latex, ln.confidence, ln.kind_hint = latex, confidence, kind_hint
            ln.alternatives = alternatives or []
            if pos is not None:
                ln.pos = pos
            ln.deleted = False
        return self.recompute()

    @_locked
    def correct_line(self, line_id: str, latex: str) -> Readout:
        """User picked an alternative / edited the transcription: authoritative and locked."""
        ln = self.lines[line_id]
        ln.latex, ln.confidence, ln.source = latex, 1.0, "user"
        return self.recompute()

    def ink_changed(self, line_id: str) -> None:
        ln = self.lines.get(line_id)
        if ln is not None:
            ln.source = "model"

    @_locked
    def delete_line(self, line_id: str) -> Readout:
        if line_id in self.lines:
            self.lines[line_id].deleted = True
        return self.recompute()

    @_locked
    def ignore_line(self, line_id: str, ignored: bool = True) -> Readout:
        if line_id in self.lines:
            self.lines[line_id].ignored = ignored
        return self.recompute()

    @_locked
    def readout(self) -> Readout:
        return self._readout

    def free_values(self, sample: int = 0) -> dict:
        """Random values used for symbolic givens (for the reference builder's numeric fingerprints)."""
        cl = seed(self._spec("si"), sample)
        return {s: cl.branches[0][s].real for s in self._free}

    @_locked
    def seed_envs(self) -> list:
        """One SI evaluation environment per sample: givens, constants, random values for symbolic
        givens, and anything the problem's own relations determine. The reference builder evaluates
        its steps here, so reference values line up with the worlds the checker uses."""
        self._ensure_specs()
        spec = self._specs["si"]
        return [Env(dict(self._closure("si", s, []).branches[0]), spec.consts, spec.funcs) for s in range(N_SAMPLES)]

    @_locked
    def known_symbols(self) -> set:
        self._ensure_specs()
        return set(self._closure("si", 0, []).known)

    def _ensure_specs(self) -> None:
        if not hasattr(self, "_specs"):
            self._specs = {v: self._spec(v) for v in ("si", "raw")}
            self._spec_key = (frozenset(self._units), frozenset(self._calc_vars), frozenset(self._dropped_consts),
                              tuple(sorted((k, str(v)) for k, v in self._line_funcs.items())))

    # ------------------------------------------------------------------ setup
    def _setup(self) -> None:
        p = self.problem
        self.domain = p.domain
        self.is_physics = domain_kind(p.domain) == "physics"
        self.approx_ctx = self.is_physics
        given_names, func_names = set(), set()
        self._given_vals_si, self._given_vals_raw, self._given_dims = {}, {}, {}
        self._free: set = set()
        self._given_funcs: dict = {}
        self._given_facts: list = []
        bare = ParseContext(p.domain)
        pending_exprs = []
        for g in p.givens:
            m = re.match(r"^\s*([A-Za-z])\s*\(", g.symbol or "")
            ctx_sym = ParseContext(p.domain, function_names=frozenset({m.group(1)}) if m else frozenset())
            pl = parse_line(g.symbol, ctx_sym)
            if not pl.has_math or len(pl.chains[0].sides) != 1:
                continue
            expr = pl.chains[0].sides[0].expr
            if isinstance(expr, AppliedUndef) and all(isinstance(a, sp.Symbol) for a in expr.args):
                func_names.add(expr.func.__name__)
                pending_exprs.append(("func", expr, g))
                continue
            if not isinstance(expr, sp.Symbol):
                continue
            given_names.add(expr.name)
            v, approx = value_text_sig(g.value)
            if v is not None:
                si, dims = to_si(v, g.unit)
                self._given_vals_si[expr] = si
                self._given_vals_raw[expr] = v
                self.approx_ctx = self.approx_ctx or approx
                if dims is not None:
                    self._given_dims[expr] = dims
                elif self.is_physics and not g.unit:
                    self._given_dims[expr] = Dim()  # e.g. a friction coefficient
            elif g.value is None or str(g.value).strip() == "":
                self._free.add(expr)
                if g.unit and (info := unit_from_text(g.unit)):
                    self._given_dims[expr] = info.dims
            else:
                pending_exprs.append(("rel", expr, g))
        self.ctx = ParseContext(p.domain, frozenset(given_names), frozenset(func_names))
        for kind, expr, g in pending_exprs:
            vp = parse_line(str(g.value), self.ctx)
            if not vp.has_math:
                continue
            body = vp.chains[0].sides[-1].expr
            if kind == "func":
                self._given_funcs[expr.func.__name__] = (tuple(expr.args), body)
            else:
                self._given_facts.append(Fact(GIVEN, [(expr, body)]))
        for rel in p.relations:
            rl = parse_line(rel, self.ctx)
            for ch in rl.chains if rl.has_math else []:
                if not ch.relation and len(ch.sides) >= 2:
                    self._given_facts.append(Fact(GIVEN, [(a.expr, b.expr) for a, b in zip(ch.sides, ch.sides[1:])]))
        self._start = None
        self._decl_free: set = set()
        if p.start:
            sl = parse_line(p.start, self.ctx)
            if sl.has_math:
                self._start = sl.chains[0].sides[-1].expr
                self._decl_free |= sl.calc_vars
                self._decl_free |= user_symbols(self._start) - set(self._given_vals_si) - self._free
        for fname in p.free:
            fl = parse_line(fname, self.ctx)
            if fl.has_math and isinstance(fl.chains[0].sides[0].expr, sp.Symbol):
                self._decl_free.add(fl.chains[0].sides[0].expr)
        self._consts = {s: (v, d) for s, (v, d) in
                        ((sp.Symbol(n), vd) for n, vd in constants_for(p.domain).items())
                        if s.name not in given_names}
        self._target = None
        if p.target:
            tl = parse_line(p.target, self.ctx)
            if tl.has_math and isinstance(tl.chains[0].sides[0].expr, sp.Symbol):
                self._target = tl.chains[0].sides[0].expr
        self._exact_literals = {abs(v) for v in self._given_vals_raw.values()}
        self._raw_differs = any(abs(self._given_vals_si[s] - self._given_vals_raw[s]) >
                                1e-12 * max(1.0, abs(self._given_vals_si[s])) for s in self._given_vals_si)

    # ------------------------------------------------------------------ worlds
    def _spec(self, variant: str) -> WorldSpec:
        vals = dict(self._given_vals_si if variant == "si" else self._given_vals_raw)
        prov = {s: GIVEN for s in vals}
        for s, (v, _) in self._consts.items():
            if s not in self._dropped_consts:
                vals[s] = v
                prov[s] = CONST
        consts = dict(CONST_VALUES)
        for usym, info in self._units.items():
            consts[usym] = info.factor if variant == "si" else 1.0
            consts[sp.Symbol("unitoff:" + info.text)] = info.offset if variant == "si" else 0.0
        funcs = dict(self._given_funcs)
        funcs.update(self._line_funcs)
        return WorldSpec(vals, prov, set(self._free), consts, funcs, self.salt,
                         allow_complex=not self.is_physics,
                         identity_vars=frozenset(self._decl_free | self._calc_vars))

    def _closure(self, variant: str, sample: int, facts: list) -> Closure:
        spec = self._specs[variant]
        key_base = (variant, sample, self._spec_key)
        keys = [(f.key, tuple((str(a), str(b)) for a, b in f.pairs)) for f in facts]
        # longest cached prefix
        n = len(keys)
        while n > 0 and (key_base, tuple(keys[:n])) not in self._closure_cache:
            n -= 1
        cl = self._closure_cache.get((key_base, tuple(keys[:n]))) if n else None
        if cl is None:
            cl = self._closure_cache.get((key_base, ()))
            if cl is None:
                cl = extend(seed(spec, sample), self._given_facts, spec)
                self._closure_cache[(key_base, ())] = cl
        for i in range(n, len(keys)):
            cl = extend(cl, [facts[i]], spec)
            self._closure_cache[(key_base, tuple(keys[: i + 1]))] = cl
        return cl

    def _variants(self) -> list[str]:
        return ["si", "raw"] if self._raw_differs else ["si"]

    # ------------------------------------------------------------------ recompute
    def _parse(self, ln: Line) -> ParsedLine:
        key = ln.latex
        pl = self._parse_cache.get(key)
        if pl is None:
            pl = parse_line(ln.latex, self.ctx)
            self._parse_cache[key] = pl
        return pl

    @_locked
    def recompute(self) -> Readout:
        live = sorted((l for l in self.lines.values() if not l.deleted), key=lambda l: l.pos)
        # first pass: parse, collect units, calculus variables, user functions, overridden constants
        self._units, self._calc_vars, self._line_funcs, self._dropped_consts = {}, set(), {}, set()
        parsed = []
        for ln in live:
            pl = None
            if not ln.ignored and (ln.confidence >= READ_THRESHOLD or ln.source == "user") \
                    and ln.kind_hint not in ("prose", "diagram"):
                pl = self._parse(ln)
                self._units.update(pl.units)
                self._calc_vars |= pl.calc_vars
                for ch in pl.chains if pl.has_math else []:
                    if ch.relation or len(ch.sides) < 2:
                        continue
                    lhs = ch.sides[0].expr
                    if isinstance(lhs, AppliedUndef) and all(isinstance(a, sp.Symbol) for a in lhs.args) \
                            and lhs.func.__name__ not in self._given_funcs:
                        self._line_funcs.setdefault(lhs.func.__name__, (tuple(lhs.args), ch.sides[1].expr))
                    for side, other in ((ch.sides[0], ch.sides[1]), (ch.sides[1], ch.sides[0])):
                        s = side.lone_symbol
                        if s is not None and s in self._consts and other.lone_number:
                            self._dropped_consts.add(s)
            parsed.append(pl)
        self._specs = {v: self._spec(v) for v in ("si", "raw")}
        self._spec_key = (frozenset(self._units), frozenset(self._calc_vars), frozenset(self._dropped_consts),
                          tuple(sorted((k, str(v)) for k, v in self._line_funcs.items())))
        dim_known = dict(self._given_dims)
        for s, (_, d) in self._consts.items():
            if s not in self._dropped_consts:
                dim_known[s] = d
        self._dimctx = DimContext(self.domain, dim_known, dict(self._units))

        facts: list[Fact] = []
        breaks: list[_Break] = []
        sym_tol: dict = {}
        results: list[LineResult] = []
        prev: dict | None = None        # {"side": Side, "order": int, "expression": bool}
        hit: dict = {}                  # milestone index -> order
        for order, (ln, pl) in enumerate(zip(live, parsed)):
            r = LineResult(ln, order, order + 1, pl)
            results.append(r)
            if ln.ignored:
                r.verdict = "skip"
                continue
            if ln.confidence < READ_THRESHOLD and ln.source != "user":
                r.verdict = "unreadable"
                continue
            if pl is None or not pl.has_math or pl.kind == "list":
                r.verdict = "neutral"
                continue
            pairs = self._build_pairs(pl, prev, order, sym_tol)
            r.pairs = pairs
            self._units_check(r, results)
            if pl.chains and not pl.chains[-1].relation:
                last_side = pl.chains[-1].sides[-1]
                prev = {"side": last_side, "order": order, "expression": pl.is_expression}
            if not pairs:
                r.verdict = "neutral"
                self._post_checks(r, None, sym_tol, hit, results, breaks)
                continue
            # a line with units written on it is read literally (SI); otherwise the user may be
            # working in the givens' own units ("raw" world) without writing them
            variants = ["si"] if any(sd.has_unit for sd in pl.all_sides()) else self._variants()
            strict = self._check(pairs, facts, variants)
            ecf = None
            open_breaks = [b for b in breaks if not results[b.order].repaired]
            if open_breaks:
                ecf_facts = self._ecf_facts(facts, open_breaks)
                ecf = self._check(pairs, ecf_facts, variants)
            s_verdict, s_fail = strict["verdict"], strict["fail_index"]
            e_verdict = ecf["verdict"] if ecf else None
            use = strict
            if s_verdict == "break" and ecf is not None and e_verdict != "break":
                r.verdict, r.via_ecf, use = e_verdict, True, ecf
            elif s_verdict == "break":
                r.verdict = "break"
                self._diagnose(r, strict, pairs, results, facts)
                fp = pairs[s_fail]
                breaks.append(_Break(order, Fact(order, [(p.A, p.B) for p in pairs if not p.soft]),
                                     strict["superseded"], fp.syms))
            else:
                r.verdict = s_verdict
                if ecf is not None and e_verdict == "break" and s_verdict == "pass":
                    # back on the correct track: repair the most recent open break
                    for b in reversed(open_breaks):
                        results[b.order].repaired = True
                        break
            if r.verdict != "break" and r.units is None:
                # a line that doesn't follow, or is dimensionally inconsistent, is known to be wrong:
                # it never becomes a fact that later lines are checked against.
                # identities (true for every value) carry no constraint and are not facts either.
                fact_pairs = [(p.A, p.B) for p, st in zip(pairs, use["statuses"])
                              if not p.soft and not p.identity and st != "identity"]
                if fact_pairs:
                    facts.append(Fact(order, fact_pairs))
                for s in use["defined"]:
                    sym_tol[s] = max(sym_tol.get(s, 0.0), use["def_tol"].get(s, 0.0))
                r.defined = set(use["defined"])
            self._post_checks(r, use, sym_tol, hit, results, breaks)
        self.results = results
        self._hit = hit
        self._readout = self._make_readout()
        return self._readout

    # ------------------------------------------------------------------ pairs
    def _side_tol(self, side) -> float:
        """Rounding slack for a side: the largest half-ulp among rounded decimals the user wrote
        (copies of given values are exact), or the side's own value if it is a lone result."""
        t = 0.0
        for lit in side.lits:
            if "." not in lit:
                continue
            v = float(lit)
            if any(abs(v - g) <= 1e-12 * max(1.0, abs(g)) for g in self._exact_literals):
                continue
            t = max(t, _half_ulp_rel(lit))
        if side.lone_number and (self.approx_ctx or "." in "".join(side.lits)):
            t = max(t, side.lone_tol)
        return 1.5 * t

    def _build_pairs(self, pl: ParsedLine, prev: dict | None, order: int, sym_tol: dict) -> list[Pair]:
        base = 2e-3 if self.approx_ctx else 1e-7
        pairs: list[Pair] = []

        def mk(a, b, approx, **kw):
            A, B = self._prep(a.expr), self._prep(b.expr)
            A, B = self._indef(A, B)
            tol = base + (self._side_tol(a) if a is not None else 0) + self._side_tol(b)
            for s in pair_syms(A, B):
                tol += sym_tol.get(s, 0.0)
            if approx:
                tol = max(2 * tol, 1e-2)
            return Pair(A, B, min(tol, 0.1), **kw)

        for ci, ch in enumerate(pl.chains):
            if ch.relation:
                continue
            sides = ch.sides
            if len(sides) == 1 and not ch.leading_eq:
                if prev is not None:
                    pairs.append(mk(prev["side"], sides[0], ch.approx, soft=not prev["expression"], identity=True,
                                    prev_line=prev["order"], chain=ci))
                elif self._start is not None:
                    pairs.append(_start_pair(self, sides[0], base, ci))
                continue
            if ch.leading_eq:
                if prev is None:
                    if self._start is None:
                        continue
                    pairs.append(_start_pair(self, sides[0], base, ci))
                else:
                    pairs.append(mk(prev["side"], sides[0], ch.approx, identity=True, prev_line=prev["order"], chain=ci))
            for i, (a, b) in enumerate(zip(sides, sides[1:])):
                lhs = a.expr
                if isinstance(lhs, AppliedUndef) and lhs.func.__name__ in self._line_funcs \
                        and self._line_funcs[lhs.func.__name__][0] == tuple(lhs.args):
                    continue  # function definition f(x) = ...
                identity = len(sides) >= 3 and i >= 1
                pairs.append(mk(a, b, ch.approx, identity=identity, chain=ci, index=i))
        return pairs

    def _prep(self, expr):
        """Opaque-ify applications of undefined functions."""
        known = set(self._given_funcs) | set(self._line_funcs)

        def opaque(e):
            if e.func.__name__ in known:
                return e
            return sp.Symbol(str(e))
        if expr.has(AppliedUndef):
            expr = expr.replace(lambda e: isinstance(e, AppliedUndef), opaque)
        return expr

    @staticmethod
    def _indef(A, B):
        """An indefinite integral is checked by differentiating both sides (constant C drops out)."""
        for side in (A, B):
            for node in sp.preorder_traversal(side):
                if isinstance(node, sp.Integral) and any(len(l) == 1 for l in node.limits):
                    x = next(l[0] for l in node.limits if len(l) == 1)
                    try:
                        return sp.diff(A, x).doit(), sp.diff(B, x).doit()
                    except Exception:
                        return A, B
        return A, B

    # ------------------------------------------------------------------ checking
    def _ecf_facts(self, facts: list, open_breaks: list) -> list:
        superseded = {b.superseded for b in open_breaks if b.superseded is not None}
        out = [f for f in facts if f.key not in superseded] + [b.fact for b in open_breaks]
        out.sort(key=lambda f: f.key)
        return out

    def _check(self, pairs: list, facts: list, variants: list) -> dict:
        """Run pairs against every variant x sample. Returns verdict and supporting worlds."""
        per_pair = [[] for _ in pairs]            # list of (variant, sample, outcome)
        for variant in variants:
            spec = self._specs[variant]
            for sample in range(N_SAMPLES):
                base = self._closure(variant, sample, facts)
                outs = check_pairs(pairs, base, sample, spec)
                for i, o in enumerate(outs):
                    per_pair[i].append((variant, sample, o))
        statuses = []
        for i, lst in enumerate(per_pair):
            best = None
            for variant in variants:
                outs = [o for (v, _, o) in lst if v == variant]
                counts = {}
                for o in outs:
                    counts[o.status] = counts.get(o.status, 0) + 1
                maj = max(counts.items(), key=lambda kv: (kv[1], _RANK[kv[0]]))[0]
                if counts.get("fail", 0) * 2 <= len(outs) and maj == "fail":
                    maj = "undecided"
                if best is None or _RANK[maj] > _RANK[best]:
                    best = maj
            statuses.append(best)
        fail_index = next((i for i, s in enumerate(statuses) if s == "fail"), None)
        if fail_index is not None:
            verdict = "break"
        elif any(s in ("pass", "identity") for s in statuses):
            verdict = "pass"
        elif any(s == "def" for s in statuses):
            verdict = "def"
        else:
            verdict = "neutral"
        defined, def_tol = set(), {}
        for i, lst in enumerate(per_pair):
            for (v, smp, o) in lst:
                if v == "si" and smp == 0 and o.status == "def" and o.defined is not None:
                    defined.add(o.defined)
                    def_tol[o.defined] = max(def_tol.get(o.defined, 0.0), pairs[i].tol - (2e-3 if self.approx_ctx else 1e-7))
        superseded = None
        k = None
        if fail_index is not None:
            si0 = [o for (v, smp, o) in per_pair[fail_index] if v == "si"]
            ks = [o.k for o in si0 if o.k is not None]
            k = max(ks) if ks else None
            o0 = si0[0]
            if o0.world is not None:
                provs = [o0.world.prov.get(s) for s in pairs[fail_index].syms]
                provs = [x for x in provs if isinstance(x, int) and x >= 0]
                superseded = max(provs) if provs else None
        return {"verdict": verdict, "statuses": statuses, "per_pair": per_pair, "fail_index": fail_index,
                "defined": defined, "def_tol": def_tol, "superseded": superseded, "k": k}

    def _diagnose(self, r: LineResult, strict: dict, pairs: list, results: list, facts: list) -> None:
        i = strict["fail_index"]
        p = pairs[i]
        k = strict["k"]
        if k is None and p.prev_line is not None:
            k = p.prev_line
        if k is None:
            k = _prev_math(results, r.order)
        r.k = results[k].no if k is not None else None
        worlds = [(o.world, self._specs["si"]) for (v, _, o) in strict["per_pair"][i]
                  if v == "si" and o.world is not None and o.status == "fail"]
        if not worlds:
            return
        prior_sides = []
        if k is not None and results[k].parsed is not None and results[k].parsed.has_math:
            prior_sides = [self._prep(s.expr) for s in results[k].parsed.all_sides()]
        line_sides = [self._prep(s.expr) for s in r.parsed.all_sides()]
        side_info = (_is_lone_number(p.A, r.parsed), _is_lone_number(p.B, r.parsed))
        r.slip = diagnose(p, worlds, prior_sides, line_sides, self._specs["si"].consts, side_info,
                          physics=self.is_physics)

    # ------------------------------------------------------------------ post checks
    def _units_check(self, r: LineResult, results: list) -> None:
        if not self.is_physics:
            return
        prev = _prev_math(results, r.order)
        for ch in r.parsed.chains:
            if ch.relation:
                continue
            exprs = ([results[prev].parsed.chains[-1].sides[-1].expr] if ch.leading_eq and prev is not None else []) + \
                [s.expr for s in ch.sides]
            mm = check_sides(exprs, self._dimctx)
            if mm is not None:
                r.units = mm
                return

    def _post_checks(self, r: LineResult, use: dict | None, sym_tol, hit, results, breaks) -> None:
        pl = r.parsed
        if self.is_physics and r.units is None:  # never learn dimensions from an inconsistent line
            infer_from_line(pl, self._dimctx)
            for ch in pl.chains:  # explicit units written on a lone definition
                for a, b in zip(ch.sides, ch.sides[1:]):
                    for side, other in ((a, b), (b, a)):
                        s = side.lone_symbol
                        if s is not None and other.has_unit and s not in self._dimctx.known:
                            di = side_dims(other.expr, self._dimctx)
                            if di is not None and di.src:
                                self._dimctx.known[s] = di.dim
        if use is None or r.verdict == "break":
            if pl.answer:
                self._answer(r, None)
            return
        world0 = self._world0(use)
        if self.is_physics or (self.domain or "").lower() in ("probability", "statistics", "stats"):
            self._sanity(r, world0)
        if r.units is None:
            self._milestones(r, use, hit)
        if pl.answer:
            self._answer(r, use)

    def _world0(self, use: dict) -> list:
        """Worlds (SI, per sample) the line's pairs were evaluated in."""
        out = []
        for lst in use["per_pair"]:
            for (v, smp, o) in lst:
                if v == "si" and o.world is not None:
                    out.append((smp, o.world))
        return out

    def _values(self, expr, world: Closure) -> list[float]:
        spec = self._specs["si"]
        vals = []
        for br in world.branches:
            env = Env(br, spec.consts, spec.funcs)
            for e in ([expr.xreplace({PM: 1}), expr.xreplace({PM: -1})] if expr.has(PM) else [expr]):
                try:
                    z = ev(e, env)
                except EvalError:
                    continue
                if is_real(z, 1e-9) and math.isfinite(z.real):
                    vals.append(z.real)
        return vals

    def _sanity(self, r: LineResult, worlds: list) -> None:
        w = next((w for smp, w in worlds if smp == 0), None)
        if w is None:
            return
        prob_domain = (self.domain or "").lower() in ("probability", "statistics", "stats")
        for ch in r.parsed.chains:
            if ch.relation:
                continue
            for a, b in zip(ch.sides, ch.sides[1:]):
                for side, other in ((a, b), (b, a)):
                    s = side.lone_symbol
                    if s is None:
                        continue
                    vals = self._values(self._prep(other.expr), w)
                    if not vals:
                        continue
                    reason = _unphysical(s, vals, self._dimctx.lookup(s), prob_domain, self.is_physics)
                    if reason:
                        r.unphysical = (r.parsed.names.get(s, s.name), reason)
                        return

    def _milestones(self, r: LineResult, use: dict, hit: dict) -> None:
        ref = self._reference
        if ref is None or not ref.milestones:
            return
        worlds = self._world0(use)
        w = next((w for smp, w in worlds if smp == 0), None)
        if w is None:
            return
        tol = 2e-3 if self.approx_ctx else 1e-6
        for side in r.parsed.all_sides():
            tol_side = tol + self._side_tol(side)
            for v in self._values(self._prep(side.expr), w):
                for mi, m in enumerate(ref.milestones):
                    if mi in hit:
                        continue
                    if close(complex(v), complex(m.value), tol_side):
                        hit[mi] = r.order
                        r.milestones.add(mi)

    def _answer(self, r: LineResult, use: dict | None) -> None:
        ref = self._reference
        if ref is None or (ref.final_value is None and ref.final_expr is None):
            return
        if r.via_ecf:
            # the answer only follows from work with an open break: it disagrees with the correct
            # chain, whatever a rounded stored answer would tolerate
            r.answer = "bad"
            return
        side = r.parsed.chains[-1].sides[-1]
        expr = self._prep(side.expr)
        ok_samples = []
        tol = max((2e-3 if self.approx_ctx else 1e-6) + self._side_tol(side), 2e-3 if self.approx_ctx else 1e-6)
        worlds = self._world0(use) if use else []
        if not worlds:
            worlds = [(smp, self._closure("si", smp, [])) for smp in range(N_SAMPLES)]
        seen = set()
        tol += ref.final_tol
        ref_expr = None
        if isinstance(ref.final_expr, sp.Basic):
            ref_expr = ref.final_expr
        elif ref.final_expr:
            rp = parse_line(ref.final_expr, self.ctx)
            if rp.has_math:
                ref_expr = rp.chains[0].sides[-1].expr
        for smp, w in worlds:
            if smp in seen:
                continue
            seen.add(smp)
            vals = self._values(expr, w)
            if ref_expr is not None:
                targets = self._values(ref_expr, w)
            elif ref.final_fp is not None and smp < len(ref.final_fp):
                targets = [ref.final_fp[smp]]
            elif ref.final_value is not None:
                targets = [ref.final_value]
            else:
                targets = []
            ok_samples.append(any(close(complex(v), complex(t), tol) for v in vals for t in targets))
        ok = sum(ok_samples) * 2 > len(ok_samples) if ok_samples else False
        if ok and self.is_physics and ref.final_dims is not None and not ref.final_dims.dimensionless:
            di = side_dims(side.expr, self._dimctx)
            if di is None or not di.src or di.dim != ref.final_dims:
                ok = False
        if not ok and ref.trust not in MISMATCH_TRUST:
            # A local model's consensus is wrong often enough (eval: ~40%) that disagreeing with it
            # is weak evidence: no verdict. Agreeing with it is strong evidence, so "verified" stays.
            r.answer = None
            return
        r.answer = "ok" if ok else "bad"

    # ------------------------------------------------------------------ readout
    def _make_readout(self) -> Readout:
        results = self.results
        flags: list[Flag] = []
        for r in results:
            seq = r.line.seq * 10
            if r.verdict == "unreadable":
                flags.append(Flag(r.no, "unreadable", seq=seq))
                continue
            if r.answer == "ok":
                flags.append(Flag(r.no, "answer_ok", seq=seq + 4))
            elif r.answer == "bad":
                flags.append(Flag(r.no, "answer_bad", seq=seq + 4))
            if r.verdict == "break" and not r.repaired:
                flags.append(Flag(r.no, "break", k=r.k, slip=r.slip, seq=seq + 3))
            if r.units is not None:
                flags.append(Flag(r.no, "units", dims=(fmt_dims(r.units[0]), fmt_dims(r.units[1])), seq=seq + 2))
            if r.unphysical is not None:
                flags.append(Flag(r.no, "unphysical", quantity=r.unphysical[0], reason=r.unphysical[1], seq=seq + 1))
        drift = self._drift()
        if drift is not None:
            flags.append(drift)
        flags.sort(key=lambda f: -f.seq)
        open_breaks = sum(1 for r in results if r.verdict == "break" and not r.repaired)
        n_units = sum(1 for r in results if r.units is not None)
        n_unphys = sum(1 for r in results if r.unphysical is not None)
        n_pass = sum(1 for r in results if r.verdict == "pass")
        ref = self._reference
        trust_w = TRUST_WEIGHT.get(ref.trust, 0.4) if ref is not None else 0.0
        hit = getattr(self, "_hit", {})
        frac = (len(hit) / len(ref.milestones)) if ref is not None and ref.milestones else 0.0
        latest_answer = next((r.answer for r in reversed(results) if r.answer), None)
        z = (0.2 + 0.25 * min(n_pass, 6) - 2.6 * open_breaks - 1.4 * n_units - 1.2 * n_unphys
             + 1.2 * trust_w * frac - 1.3 * (drift is not None)
             + 3.0 * (latest_answer == "ok") * max(trust_w, 0.5) - 3.0 * (latest_answer == "bad") * max(trust_w, 0.5))
        conf = 1.0 / (1.0 + math.exp(-z))
        latest_line = max((r for r in results), key=lambda r: r.line.seq, default=None)
        gray = self.reference_state == "preparing" or (latest_line is not None and latest_line.verdict == "unreadable")
        if ref is None or self.reference_state != "ready":
            completion = None
        elif latest_answer == "ok":
            completion = 1.0
        elif ref.milestones:
            completion = min(frac, 0.95)
        else:
            completion = 0.0
        transcripts = [Transcript(r.no, r.line.latex, r.line.confidence, r.line.source, r.line.alternatives)
                       for r in results]
        latest = next((t for t, r in zip(transcripts, results) if latest_line is not None and r is latest_line), None)
        watch = None
        if self.show_watch:
            counts: dict = {}
            for r in results:
                if r.verdict == "break" and r.slip:
                    counts[r.slip] = counts.get(r.slip, 0) + 1
            if counts:
                slip, n = max(counts.items(), key=lambda kv: kv[1])
                if n >= 2:
                    watch = watch_text(slip)
        return Readout(conf, gray, completion, flags[:3], watch, transcripts, latest)

    def _drift(self) -> Flag | None:
        ref = self._reference
        if ref is None or not ref.milestones or ref.trust not in ("wiki", "consensus") or not self.results:
            return None
        if any(r.verdict == "break" and not r.repaired for r in self.results):
            return None
        hit_orders = sorted(getattr(self, "_hit", {}).values())
        last_hit = hit_orders[-1] if hit_orders else -1
        since = [r for r in self.results if r.order > last_hit and r.verdict in ("pass", "def")]
        if len(since) >= DRIFT_LINES:
            latest = max(self.results, key=lambda r: r.line.seq)
            return Flag(latest.no, "drift", k=since[0].no, seq=latest.line.seq * 10 + 5)
        return None


# --------------------------------------------------------------------------- helpers
def pair_syms(A, B):
    return user_symbols(A) | user_symbols(B)


def _start_pair(sess: Session, side, base: float, ci: int) -> Pair:
    A, B = sess._prep(sess._start), sess._prep(side.expr)
    A, B = sess._indef(A, B)
    return Pair(A, B, min(base + sess._side_tol(side), 0.1), identity=True, chain=ci)


def _prev_math(results: list, order: int) -> int | None:
    for j in range(order - 1, -1, -1):
        r = results[j]
        if r.parsed is not None and r.parsed.has_math and r.verdict not in ("skip", "unreadable"):
            return j
    return None


def _is_lone_number(expr, pl: ParsedLine) -> bool:
    for s in pl.all_sides():
        if s.lone_number and (s.expr == expr or str(s.expr) == str(expr)):
            return True
    return not user_symbols(expr) and not expr.has(sp.Integral, sp.Derivative, sp.Sum, sp.Limit) and \
        len([a for a in sp.preorder_traversal(expr) if a.is_Number and a not in (sp.S.One, sp.S.NegativeOne)]) <= 1


def _base_name(s: sp.Symbol) -> str:
    n = s.name
    if n.startswith("Δ"):
        n = n[1:]
    return n.split("_{")[0]


_MASS = Dim.of({"[mass]": 1})
_TIME = Dim.of({"[time]": 1})
_LENGTH = Dim.of({"[length]": 1})
_SPEED = Dim.of({"[length]": 1, "[time]": -1})
_TEMP = Dim.of({"[temperature]": 1})


def _unphysical(s, vals, dims, prob_domain, physics) -> str | None:
    base = _base_name(s)
    is_prob = s.name.startswith(("P(", "Pr(")) or (prob_domain and base in ("p", "P"))
    if is_prob:
        if all(v < -1e-12 for v in vals):
            return "negative"
        if all(v > 1 + 1e-9 for v in vals):
            return "> 1"
        return None
    if not physics or dims is None:
        return None
    neg = all(v < 0 for v in vals)
    if dims == _MASS and neg:
        return "negative"
    if dims == _TIME and base in ("t", "T", "tau") and neg:
        return "negative"
    if dims == _LENGTH and base in ("L", "l", "ell", "d", "r", "R", "lambda", "D") and neg:
        return "negative"
    if dims == _TEMP and base == "T" and neg:
        return "negative"
    if dims == _SPEED and all(abs(v) > SPEED_OF_LIGHT * (1 + 1e-6) for v in vals):
        return "> c"
    return None
