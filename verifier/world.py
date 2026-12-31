"""Numeric worlds over the knowledge set, and the continuity check.

A *world* (Closure) holds numeric values for symbols, in one or more branches (roots of
non-linear equations, +- choices). It starts from the confirmed givens (numeric values,
random values for symbolic givens, physical constants) and is extended by solving each
prior line ("fact") for its single unknown whenever exactly one symbol is undetermined.

Checking a new line:
  * every symbol known                 -> evaluate residual -> pass / fail
  * >=2 unknowns                       -> randomize free symbols of unresolved facts until
                                          the line is determined (algebra on unresolved relations)
  * exactly one unknown                -> identity test (holds for random values?) -> pass,
                                          otherwise it *defines* that symbol -> 'def' (neutral)
Nothing here ever asks a model whether a step is correct.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field

import sympy as sp

from .latex import PM, user_symbols
from .numeric import Env, EvalError, close, ev, solve_univariate, term_scale

GIVEN, CONST, FREE = -1, -2, -3
MAX_BRANCHES = 6
N_SAMPLES = 3


def rand_value(name: str, sample: int, salt: str = "") -> float:
    h = hashlib.blake2b(f"{salt}|{name}|{sample}".encode(), digest_size=8).digest()
    u = int.from_bytes(h, "big") / 2 ** 64
    return 0.6 + 1.8 * u


def pair_symbols(A, B) -> frozenset:
    return frozenset(user_symbols(A) | user_symbols(B))


@dataclass
class Pair:
    A: sp.Expr
    B: sp.Expr
    tol: float
    soft: bool = False          # failing a soft pair is neutral (e.g. expression after an equation)
    identity: bool = False      # expression == expression: must hold for all values of unknowns
    prev_line: int | None = None  # set when the left side comes from the previous line
    chain: int = 0
    index: int = 0

    @property
    def syms(self) -> frozenset:
        return pair_symbols(self.A, self.B)


@dataclass
class Fact:
    key: int                    # line order index (>=0) or GIVEN for problem relations
    pairs: list                 # list[tuple[Expr, Expr]]


@dataclass
class Closure:
    branches: list
    known: set
    prov: dict
    pending: list = field(default_factory=list)   # [(key, A, B)] unresolved

    def copy(self) -> "Closure":
        return Closure([dict(b) for b in self.branches], set(self.known), dict(self.prov), list(self.pending))


@dataclass
class WorldSpec:
    """Everything needed to seed a world for one variant ('si' or 'raw')."""
    values: dict                # Symbol -> float (givens with values, constants)
    prov: dict                  # Symbol -> GIVEN / CONST
    free: set                   # Symbols randomized at seed
    consts: dict                # unit / const symbols -> value
    funcs: dict                 # name -> (params, body)
    salt: str = ""
    allow_complex: bool = False
    identity_vars: frozenset = frozenset()  # free variables (declared, or d/dx / integration vars)


def seed(spec: WorldSpec, sample: int) -> Closure:
    vals = {s: complex(v) for s, v in spec.values.items()}
    prov = dict(spec.prov)
    for s in spec.free:
        if s not in vals:
            vals[s] = complex(rand_value(s.name, sample, spec.salt))
            prov[s] = FREE
    return Closure([vals], set(vals), prov)


def _pm_variants(expr):
    if expr.has(PM):
        return [expr.xreplace({PM: sp.Integer(1)}), expr.xreplace({PM: sp.Integer(-1)})]
    return [expr]


def _dedupe(branches: list) -> list:
    out = []
    for b in branches:
        dup = False
        for o in out:
            if o.keys() == b.keys() and all(abs(o[k] - b[k]) <= 1e-9 * max(1.0, abs(o[k])) for k in b):
                dup = True
                break
        if not dup:
            out.append(b)
        if len(out) >= MAX_BRANCHES:
            break
    return out


def solve_into(cl: Closure, s, A, B, spec: WorldSpec) -> bool:
    """Extend every branch with the root(s) of A == B for symbol s. False if no branch solves."""
    new = []
    for br in cl.branches:
        env = Env(br, spec.consts, spec.funcs)
        for expr in _pm_variants(A - B):
            # fast path: lone-symbol definition
            if (A == s and not B.has(s)) or (B == s and not A.has(s)):
                other = B if A == s else A
                for o in _pm_variants(other):
                    try:
                        v = ev(o, env)
                    except EvalError:
                        continue
                    nb = dict(br)
                    nb[s] = v
                    new.append(nb)
                break
            try:
                roots = solve_univariate(expr, s, env, allow_complex=spec.allow_complex)
            except EvalError:
                roots = []
            for r in roots:
                nb = dict(br)
                nb[s] = r
                new.append(nb)
    new = _dedupe(new)
    if not new:
        return False
    cl.branches = new
    cl.known.add(s)
    return True


def extend(cl: Closure, facts: list, spec: WorldSpec) -> Closure:
    cl = cl.copy()
    for f in facts:
        for A, B in f.pairs:
            cl.pending.append((f.key, A, B))
    _propagate(cl, spec)
    return cl


def _propagate(cl: Closure, spec: WorldSpec) -> None:
    progress = True
    while progress:
        progress = False
        still = []
        for item in cl.pending:
            key, A, B = item
            unk = pair_symbols(A, B) - cl.known
            if not unk:
                continue
            if len(unk) == 1:
                s = next(iter(unk))
                if solve_into(cl, s, A, B, spec):
                    cl.prov[s] = key
                    progress = True
                continue
            still.append(item)
        cl.pending = still
        if not progress and _joint(cl, spec):
            progress = True


def _sym_value(v: complex):
    return sp.Float(v.real) if v.imag == 0 else sp.Float(v.real) + sp.I * sp.Float(v.imag)


def _joint(cl: Closure, spec: WorldSpec) -> bool:
    """Solve a small square system (2-3 pending equations in exactly as many unknowns) jointly,
    e.g. x + y = 10, x - y = 2."""
    items = [it for it in cl.pending if not (it[1].has(PM) or it[2].has(PM))][:12]
    for k in (2, 3):
        for combo in itertools.combinations(range(len(items)), k):
            unk = set()
            for i in combo:
                unk |= pair_symbols(items[i][1], items[i][2]) - cl.known
            if len(unk) != k:
                continue
            unk = sorted(unk, key=lambda s: s.name)
            new = []
            for br in cl.branches:
                sub = {s: _sym_value(v) for s, v in br.items()}
                sub.update({s: sp.Float(v) for s, v in spec.consts.items()})
                eqs = [(items[i][1] - items[i][2]).xreplace(sub) for i in combo]
                try:
                    sols = sp.solve(eqs, unk, dict=True, rational=False)
                except Exception:
                    sols = []
                for sol in sols[:MAX_BRANCHES]:
                    try:
                        vals = {s: complex(sp.N(sol[s])) for s in unk}
                    except (KeyError, TypeError):
                        continue
                    if not spec.allow_complex and any(abs(v.imag) > 1e-9 * max(1.0, abs(v.real)) for v in vals.values()):
                        continue
                    nb = dict(br)
                    nb.update({s: complex(v.real, 0) if not spec.allow_complex else v for s, v in vals.items()})
                    new.append(nb)
            new = _dedupe(new)
            if not new:
                continue
            cl.branches = new
            key = max(items[i][0] for i in combo)
            for s in unk:
                cl.known.add(s)
                cl.prov[s] = key
            used = {id(items[i]) for i in combo}
            cl.pending = [it for it in cl.pending if id(it) not in used]
            return True
    return False


def randomize(cl: Closure, s, sample: int, spec: WorldSpec) -> None:
    v = complex(rand_value(s.name, sample, spec.salt + "|r"))
    for br in cl.branches:
        br[s] = v
    cl.known.add(s)
    cl.prov[s] = FREE
    _propagate(cl, spec)


def _lone_defined(cl: Closure) -> set:
    out = set()
    for _, A, B in cl.pending:
        for side in (A, B):
            if isinstance(side, sp.Symbol):
                out.add(side)
    return out


def _random_candidate(cl: Closure, want: frozenset):
    """Pick a symbol to randomize so that unresolved facts determine the wanted unknowns."""
    cands = []
    lone = _lone_defined(cl)
    for _, A, B in cl.pending:
        for s in pair_symbols(A, B) - cl.known:
            cands.append(s)
    if not cands:
        return None
    uniq = list(dict.fromkeys(cands))
    uniq.sort(key=lambda s: (s in lone, s not in want, s.name))
    return uniq[0]


# --------------------------------------------------------------------------- evaluation
def eval_pair(A, B, tol: float, cl: Closure, spec: WorldSpec) -> bool | None:
    """True if A == B (within tol) in at least one branch / +- choice; None if not evaluable."""
    any_eval = False
    for br in cl.branches:
        env = Env(br, spec.consts, spec.funcs)
        for a_expr, b_expr in zip(_pm_variants(A), _pm_variants(B)) if (A.has(PM) and B.has(PM)) else \
                [(a, b) for a in _pm_variants(A) for b in _pm_variants(B)]:
            try:
                a = ev(a_expr, env)
                b = ev(b_expr, env)
            except EvalError:
                continue
            any_eval = True
            scale = max(term_scale(a_expr, env), term_scale(b_expr, env))
            if close(a, b, tol, scale):
                return True
    return False if any_eval else None


def _identity(A, B, unk, tol, cl: Closure, sample: int, spec: WorldSpec) -> tuple[bool | None, Closure]:
    """Does A == B hold for random values of the unknowns? Returns (result, first trial world)."""
    first = None
    for trial in range(2):
        w = cl.copy()
        for s in sorted(unk, key=lambda x: x.name):
            v = complex(rand_value(s.name, sample * 7 + trial, spec.salt + "|id"))
            for br in w.branches:
                br[s] = v
            w.known.add(s)
            w.prov[s] = FREE
        if first is None:
            first = w
        r = eval_pair(A, B, tol, w, spec)
        if r is not True:
            return r, first
    return True, first


@dataclass
class PairOutcome:
    status: str                 # pass | identity | fail | def | undecided
    world: Closure | None = None  # the world the pair was evaluated in (for slip diagnosis)
    defined: object = None      # symbol defined by a 'def' pair
    k: int | None = None        # most recent fact this pair's symbols depend on


def check_pairs(pairs: list, base: Closure, sample: int, spec: WorldSpec) -> list:
    """Check a line's pairs in order against a world. Definitions extend the working world."""
    W = base.copy()
    out = []
    for p in pairs:
        unk = p.syms - W.known
        if p.identity and unk:
            r, Wt = _identity(p.A, p.B, unk, p.tol, W, sample, spec)
            status = "identity" if r else ("undecided" if (r is None or p.soft) else "fail")
            out.append(PairOutcome(status, Wt, k=_k_of(p, W)))
            continue
        if len(unk) >= 2:
            while len(unk) >= 2:
                c = _random_candidate(W, unk)
                if c is None:
                    break
                randomize(W, c, sample, spec)
                unk = p.syms - W.known
        k = _k_of(p, W)
        if not unk:
            r = eval_pair(p.A, p.B, p.tol, W, spec)
            if r is None:
                out.append(PairOutcome("undecided", W.copy(), k=k))
            elif r:
                out.append(PairOutcome("pass", W.copy(), k=k))
            else:
                out.append(PairOutcome("undecided" if p.soft else "fail", W.copy(), k=k))
            continue
        r, Wt = _identity(p.A, p.B, unk, p.tol, W, sample, spec)
        if r:
            out.append(PairOutcome("identity", Wt, k=k))
            continue
        if len(unk) == 1:
            s = next(iter(unk))
            if (r is False and s in spec.identity_vars and p.A.has(s) and p.B.has(s)
                    and p.A != s and p.B != s):
                # both sides are expressions in a free variable: an identity claim that fails
                out.append(PairOutcome("undecided" if p.soft else "fail", Wt, k=k))
                continue
            if solve_into(W, s, p.A, p.B, spec):
                W.prov[s] = -10  # defined by the line being checked
                _propagate(W, spec)
                out.append(PairOutcome("def", W.copy(), defined=s, k=k))
                continue
        out.append(PairOutcome("undecided", W.copy(), k=k))
    return out


def _k_of(p: Pair, W: Closure) -> int | None:
    keys = [W.prov.get(s) for s in p.syms]
    keys = [x for x in keys if isinstance(x, int) and x >= 0]
    k = max(keys) if keys else None
    if p.prev_line is not None:
        k = p.prev_line if k is None else max(k, p.prev_line)
    return k
