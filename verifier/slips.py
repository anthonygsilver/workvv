"""Single-slip diagnosis on a continuity break.

Only the user's own lines are used: the failing pair is perturbed one edit at a time, and
each perturbation is re-checked against the same world built from the givens and the
user's earlier lines. If exactly one category repairs the break, that category is reported.
The category names are the only output; nothing about *what* the right value is leaves here.
"""
from __future__ import annotations

import sympy as sp

from .latex import is_special, user_symbols
from .numeric import Env, EvalError, ev
from .world import eval_pair

SLIP_CATEGORIES = ("sign", "factor", "dropped term", "trig swap", "exponent", "arithmetic", "units conversion")
_STRUCTURAL = ("sign", "factor", "dropped term", "trig swap", "exponent", "units conversion")
_CONV_FACTORS = (10.0, 0.1, 100.0, 0.01, 1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9, 60.0, 1 / 60, 3600.0, 1 / 3600)
_TRIG_SWAP = {sp.sin: sp.cos, sp.cos: sp.sin, sp.tan: sp.cot, sp.cot: sp.tan, sp.sec: sp.csc, sp.csc: sp.sec}
_WALK = (sp.Add, sp.Mul, sp.Pow)
MAX_CANDIDATES = 600
DEBUG: list | None = None   # tests/dev: set to [] to collect repairing candidates


def _paths(e, path=(), in_exp=False):
    yield path, e, in_exp
    if isinstance(e, _WALK) or (isinstance(e, sp.Function) and not isinstance(e, sp.core.function.AppliedUndef)):
        for i, a in enumerate(e.args):
            yield from _paths(a, path + (i,), in_exp or (isinstance(e, sp.Pow) and i == 1))


def _replace_at(e, path, new):
    if not path:
        return new
    args = list(e.args)
    args[path[0]] = _replace_at(args[path[0]], path[1:], new)
    return e.func(*args)


def _numeric_subresults(exprs, consts: dict) -> list[float]:
    """Values of operation subtrees with no user symbols (e.g. 12/4, 2.0*3.0) in the given sides."""
    out = []
    env = Env({}, consts)
    for expr in exprs:
        for _, node, in_exp in _paths(expr):
            if in_exp or node.is_Number or node.is_Symbol or user_symbols(node):
                continue
            if not isinstance(node, (sp.Add, sp.Mul, sp.Pow, sp.Function)):
                continue
            try:
                v = ev(node, env)
            except EvalError:
                continue
            if abs(v.imag) < 1e-12 and v.real != 0:
                out.append(v.real)
    return out


def _side_candidates(X, other, prior_terms, physics=True):
    """Yield (category, X') single perturbations of side X. A 'units conversion' candidate on a
    number is preceded by a ('_zero', X') probe: if zeroing that number already repairs the line,
    the conversion only 'worked' by making a term negligible and is discarded."""
    # whole-side edits
    yield "sign", -X
    yield "factor", 2 * X
    yield "factor", X / 2
    if physics:
        for f in _CONV_FACTORS:
            yield "units conversion", X * sp.Float(f)
    # top-level terms ×2 / ÷2 (expressions, not bare numbers: halving "20" in "20 + 5" is not a factor slip)
    terms = sp.Add.make_args(X)
    if len(terms) > 1:
        for t in terms:
            if user_symbols(t) or sum(1 for a in sp.preorder_traversal(t) if a.is_Number and abs(a) != 1) >= 2:
                yield "factor", X + t
                yield "factor", X - t / 2
    # prior-line terms that may have been dropped -- not onto a lone label ("x" in "x = ...")
    # and not onto a lone numeric result (a wrong result is arithmetic, not a dropped term)
    if not (X.is_Symbol and not is_special(X)) and (user_symbols(X) or _nonnumeric(X)):
        for t in prior_terms:
            yield "dropped term", X + t
    for path, node, in_exp in _paths(X):
        if isinstance(node, sp.Add):
            for j, t in enumerate(node.args):
                rest = [a for i, a in enumerate(node.args) if i != j]
                yield "sign", _replace_at(X, path, sp.Add(*rest) - t)
                yield "dropped term", _replace_at(X, path, sp.Add(*rest))
        elif isinstance(node, sp.Mul) and path:
            yield "sign", _replace_at(X, path, -node)
        if isinstance(node, sp.Function) and node.func in _TRIG_SWAP:
            yield "trig swap", _replace_at(X, path, _TRIG_SWAP[node.func](*node.args))
        if isinstance(node, sp.Pow) and node.exp.is_Number and not (node.base.is_Number and abs(node.base) in (2, 0.5)):
            n = node.exp
            for m in (n + 1, n - 1, -n):
                if m != n:
                    yield "exponent", _replace_at(X, path, sp.Pow(node.base, m))
        if node.is_Symbol and not is_special(node) and not in_exp:
            parent_is_pow = bool(path) and isinstance(_get(X, path[:-1]), sp.Pow)
            if not parent_is_pow:
                yield "exponent", _replace_at(X, path, node ** 2)
        if node.is_Number and not in_exp and abs(float(node)) not in (0.0, 1.0, 2.0) and not _is_coeff_half(X, path) \
                and path and isinstance(_get(X, path[:-1]), sp.Mul):
            yield "exponent", _replace_at(X, path, sp.Float(float(node) ** 2))  # forgot to square a factor
        if physics and node.is_Number and not in_exp and node not in (sp.S.One, sp.S.NegativeOne) and node != 0 \
                and not _inside_function(X, path):
            yield "_zero", _replace_at(X, path, sp.Integer(0))
            for f in _CONV_FACTORS:
                yield "units conversion", _replace_at(X, path, sp.Float(float(node) * f))
            yield "_end", None


def _nonnumeric(X) -> set:
    """Non-empty when X is more than one written number (possibly with a unit)."""
    nums = [a for a in sp.preorder_traversal(X) if a.is_Number]
    return {True} if len(nums) > 1 or isinstance(X, sp.Add) else set()


def _inside_function(X, path) -> bool:
    """True if the node at path sits inside a function argument (angles, exponents of e, logs)."""
    e = X
    for i in path:
        if isinstance(e, sp.Function):
            return True
        e = e.args[i]
    return False


def _is_coeff_half(X, path) -> bool:
    """The 1/2 in (1/2) m v^2 is a coefficient, not a quantity someone forgot to square."""
    node = _get(X, path)
    return node.is_Rational and not node.is_Integer


def _get(e, path):
    for i in path:
        e = e.args[i]
    return e


def _number_paths(X):
    for path, node, in_exp in _paths(X):
        if node.is_Number and not in_exp and node not in (sp.S.One, sp.S.NegativeOne):
            yield path, node


def _ratio(Xp, X, worlds) -> complex | None:
    """How the repair rescaled the side (repaired / original) in the first world."""
    if not worlds:
        return None
    cl, spec = worlds[0]
    env = Env(cl.branches[0], spec.consts, spec.funcs)
    try:
        a, b = ev(Xp, env), ev(X, env)
    except EvalError:
        return None
    if abs(b) < 1e-300:
        return None
    return a / b


def _same_scaling(ratios: list, physics: bool) -> str | None:
    """Several categories repaired the line, but if every repair rescales a side by the same
    factor, the simplest description wins: -1 -> sign, 2 or 1/2 -> factor, 10^k/60/3600 -> units."""
    if not ratios or any(r is None for r in ratios):
        return None

    def near(r, v):
        return abs(r - v) <= 1e-6 * max(1.0, abs(v))
    if all(near(r, -1) for r in ratios):
        return "sign"
    if all(near(r, 2) or near(r, 0.5) for r in ratios):
        return "factor"
    if physics and all(any(near(r, f) for f in _CONV_FACTORS) for r in ratios):
        return "units conversion"
    return None


def _repairs(A, B, pair_tol, worlds) -> bool:
    """True if A == B holds in a majority of the sample worlds."""
    ok = 0
    for cl, spec in worlds:
        r = eval_pair(A, B, pair_tol, cl, spec)
        if r:
            ok += 1
    return ok * 2 > len(worlds)


def diagnose(pair, worlds: list, prior_sides: list, line_sides: list, consts: dict, side_info=None,
             physics: bool = True) -> str | None:
    """Return the single slip category that repairs `pair`, or None.

    worlds: [(Closure, WorldSpec)] the failing evaluation worlds (one per sample).
    prior_sides: SymPy sides of the line it should follow from (user's own earlier line).
    line_sides: all sides of the current line (for same-line arithmetic sub-results).
    side_info: (A_is_lone_number, B_is_lone_number).
    """
    A, B, tol = pair.A, pair.B, pair.tol
    prior_terms = []
    for s in prior_sides:
        parts = sp.Add.make_args(s)
        if len(parts) < 2:
            continue  # the only term of a side can't be "the dropped one"
        for t in parts:
            if t not in prior_terms:
                prior_terms.append(t)
    found = set()
    ratios: list = []
    n = 0
    for which in ("A", "B"):
        X, other = (A, B) if which == "A" else (B, A)
        skip_conv = False
        for cat, Xp in _side_candidates(X, other, prior_terms, physics):
            if cat == "_end":
                skip_conv = False
                continue
            if cat in found and cat != "_zero":
                continue
            if cat == "units conversion" and skip_conv:
                continue
            n += 1
            if n > MAX_CANDIDATES:
                break
            try:
                cand = (Xp, other) if which == "A" else (other, Xp)
                ok = _repairs(cand[0], cand[1], tol, worlds)
            except (EvalError, TypeError, ValueError, ZeroDivisionError):
                continue
            if cat == "_zero":
                skip_conv = ok
            elif ok:
                found.add(cat)
                ratios.append(_ratio(Xp, X, worlds))
                if DEBUG is not None:
                    DEBUG.append((cat, str(cand[0]), str(cand[1])))
    if len(found) == 1:
        return next(iter(found))
    if found:
        return _same_scaling(ratios, physics)
    # arithmetic: a recomputed numeric sub-result repairs the line
    a_lone, b_lone = side_info or (False, False)
    if (a_lone and not b_lone) or (b_lone and not a_lone):
        other = B if a_lone else A
        if user_symbols(other) or isinstance(other, (sp.Add, sp.Mul, sp.Pow, sp.Function)):
            return "arithmetic"
    subs = _numeric_subresults(list(prior_sides) + list(line_sides), consts)
    for which in ("A", "B"):
        X, other = (A, B) if which == "A" else (B, A)
        for path, node in _number_paths(X):
            for v in subs:
                Xp = _replace_at(X, path, sp.Float(v))
                cand = (Xp, other) if which == "A" else (other, Xp)
                try:
                    if _repairs(cand[0], cand[1], tol, worlds):
                        return "arithmetic"
                except (EvalError, TypeError, ValueError, ZeroDivisionError):
                    continue
    return None
