"""Fast numeric evaluation of SymPy trees and a univariate root finder.

Evaluation walks the expression tree with cmath (no lambdify compile cost), so the
continuity checker and slip diagnosis can test hundreds of candidate expressions per line.
"""
from __future__ import annotations

import cmath
import math
from functools import lru_cache

import mpmath
import numpy as np
import sympy as sp
from sympy.core.function import AppliedUndef


class EvalError(Exception):
    pass


class Env:
    """Values for symbols. `vals` (per-branch) shadow `consts` (units, constants)."""
    __slots__ = ("vals", "consts", "funcs")

    def __init__(self, vals: dict, consts: dict, funcs: dict | None = None):
        self.vals = vals
        self.consts = consts
        self.funcs = funcs or {}

    def get(self, s):
        v = self.vals.get(s)
        if v is None:
            v = self.consts.get(s)
            if v is None:
                raise EvalError(f"unknown {s}")
        return v

    def bind(self, s, v) -> "Env":
        d = dict(self.vals)
        d[s] = v
        return Env(d, self.consts, self.funcs)


def _c(x) -> complex:
    return complex(x)


_UNARY = {
    sp.sin: cmath.sin, sp.cos: cmath.cos, sp.tan: cmath.tan,
    sp.asin: cmath.asin, sp.acos: cmath.acos, sp.atan: cmath.atan,
    sp.sinh: cmath.sinh, sp.cosh: cmath.cosh, sp.tanh: cmath.tanh,
    sp.asinh: cmath.asinh, sp.acosh: cmath.acosh, sp.atanh: cmath.atanh,
    sp.exp: cmath.exp,
    sp.cot: lambda z: 1 / cmath.tan(z), sp.sec: lambda z: 1 / cmath.cos(z), sp.csc: lambda z: 1 / cmath.sin(z),
    sp.acot: lambda z: cmath.atan(1 / z),
    sp.Abs: lambda z: complex(abs(z)), sp.sign: lambda z: complex((z.real > 0) - (z.real < 0)),
    sp.floor: lambda z: complex(math.floor(z.real)), sp.ceiling: lambda z: complex(math.ceil(z.real)),
    sp.re: lambda z: complex(z.real), sp.im: lambda z: complex(z.imag), sp.conjugate: lambda z: z.conjugate(),
    sp.factorial: lambda z: complex(math.gamma(z.real + 1)),
    sp.gamma: lambda z: complex(math.gamma(z.real)),
}


def _pow(b: complex, e: complex) -> complex:
    if b.imag == 0 and e.imag == 0:
        br, er = b.real, e.real
        if br >= 0 or float(er).is_integer():
            try:
                return complex(br ** er)
            except ZeroDivisionError:
                raise EvalError("0 to negative power") from None
            except OverflowError:
                raise EvalError("overflow") from None
    if b == 0:
        if e.real > 0:
            return 0j
        raise EvalError("0 to non-positive power")
    return cmath.exp(e * cmath.log(b))


def ev(expr, env: Env) -> complex:
    try:
        return _ev(expr, env)
    except EvalError:
        raise
    except (ZeroDivisionError, OverflowError, ValueError, TypeError) as e:
        raise EvalError(str(e)) from None


def _ev(e, env: Env) -> complex:
    if e.is_Number:
        if e is sp.oo:
            return complex(math.inf)
        if e is sp.zoo or e is sp.nan:
            raise EvalError("undefined")
        if e is sp.S.NegativeInfinity:
            return complex(-math.inf)
        return _c(e)
    if e.is_Symbol:
        return env.get(e)
    if e.is_NumberSymbol or e is sp.I or isinstance(e, sp.core.numbers.ImaginaryUnit):
        return _c(sp.N(e))
    if e.is_Add:
        return sum((_ev(a, env) for a in e.args), 0j)
    if e.is_Mul:
        out = 1 + 0j
        for a in e.args:
            out *= _ev(a, env)
        return out
    if e.is_Pow:
        return _pow(_ev(e.base, env), _ev(e.exp, env))
    f = _UNARY.get(e.func)
    if f is not None:
        return f(_ev(e.args[0], env))
    if e.func is sp.log:
        x = cmath.log(_ev(e.args[0], env))
        if len(e.args) == 2:
            x /= cmath.log(_ev(e.args[1], env))
        return x
    if e.func is sp.atan2:
        return complex(math.atan2(_ev(e.args[0], env).real, _ev(e.args[1], env).real))
    if e.func is sp.binomial:
        n, k = _ev(e.args[0], env).real, _ev(e.args[1], env).real
        return complex(math.gamma(n + 1) / (math.gamma(k + 1) * math.gamma(n - k + 1)))
    if e.func in (sp.Min, sp.Max):
        vals = [_ev(a, env).real for a in e.args]
        return complex(min(vals) if e.func is sp.Min else max(vals))
    if isinstance(e, sp.Integral):
        return _integral(e, env)
    if isinstance(e, sp.Limit):
        return _limit(e, env)
    if isinstance(e, sp.Sum):
        return _sum(e, env)
    if isinstance(e, sp.Derivative):
        d = e.doit()
        if isinstance(d, sp.Derivative):
            raise EvalError("unevaluated derivative")
        return _ev(d, env)
    if isinstance(e, AppliedUndef):
        fd = env.funcs.get(e.func.__name__)
        if fd is None:
            raise EvalError("undefined function")
        params, body = fd
        if len(params) != len(e.args):
            raise EvalError("arity")
        sub = env
        for p, a in zip(params, e.args):
            sub = sub.bind(p, _ev(a, env))
        return _ev(body, sub)
    if isinstance(e, sp.Piecewise):
        for expr_i, cond in e.args:
            if cond is sp.true or bool(cond.xreplace({s: sp.Float(env.get(s).real) for s in cond.free_symbols})):
                return _ev(expr_i, env)
        raise EvalError("piecewise")
    raise EvalError(f"cannot evaluate {e.func}")


def _real_fn(body, var, env):
    def f(t):
        z = _ev(body, env.bind(var, complex(t)))
        return z.real if abs(z.imag) <= 1e-12 * max(1.0, abs(z.real)) else mpmath.mpc(z.real, z.imag)
    return f


def _integral(e: sp.Integral, env: Env) -> complex:
    body = e.function
    limits = list(e.limits)
    if any(len(l) != 3 for l in limits):
        raise EvalError("indefinite integral")
    # innermost first
    var, a, b = limits[0]
    rest = sp.Integral(body, *limits[1:]) if len(limits) > 1 else body
    lo, hi = _ev(a, env), _ev(b, env)
    lo_r = mpmath.inf if lo.real == math.inf else (-mpmath.inf if lo.real == -math.inf else lo.real)
    hi_r = mpmath.inf if hi.real == math.inf else (-mpmath.inf if hi.real == -math.inf else hi.real)
    try:
        val = mpmath.quad(_real_fn(rest, var, env), [lo_r, hi_r])
    except Exception as ex:
        raise EvalError(f"quad: {ex}") from None
    return complex(val)


def _limit(e: sp.Limit, env: Env) -> complex:
    body, var, x0 = e.args[0], e.args[1], e.args[2]
    d = str(e.args[3]) if len(e.args) > 3 else "+-"
    p = _ev(x0, env)
    if p.real in (math.inf, -math.inf):
        sgn = 1 if p.real > 0 else -1
        return _ev(body, env.bind(var, complex(sgn * 1e8)))
    vals = []
    for h in (1e-6, 1e-7):
        hh = h * max(1.0, abs(p))
        if d in ("+", "+-"):
            vals.append(_ev(body, env.bind(var, p + hh)))
        if d in ("-", "+-"):
            vals.append(_ev(body, env.bind(var, p - hh)))
    return sum(vals) / len(vals)


def _sum(e: sp.Sum, env: Env) -> complex:
    body = e.function
    if len(e.limits) != 1:
        raise EvalError("multi-sum")
    var, a, b = e.limits[0]
    lo, hi = _ev(a, env).real, _ev(b, env).real
    if not (float(lo).is_integer() and float(hi).is_integer()) or hi - lo > 100000:
        d = e.doit()
        if isinstance(d, sp.Sum):
            raise EvalError("sum")
        return _ev(d, env)
    tot = 0j
    for k in range(int(lo), int(hi) + 1):
        tot += _ev(body, env.bind(var, complex(k)))
    return tot


# --------------------------------------------------------------------------- comparison
_BOUNDED = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)


def magnitude(e, env: Env) -> float:
    """Size of the numbers that went into e, ignoring cancellation: a residual this small
    relative to it is zero. (x-2)(x-3) at x=2 has value 0 but magnitude ~6."""
    if e.is_Add:
        return max((magnitude(t, env) for t in e.args), default=0.0)
    if e.is_Mul:
        out = 1.0
        for f in e.args:
            out *= magnitude(f, env)
        return out
    if e.is_Pow and e.exp.is_Number:
        b = magnitude(e.base, env)
        try:
            return b ** float(e.exp) if b > 0 else abs(ev(e, env))
        except (OverflowError, ZeroDivisionError):
            return abs(ev(e, env))
    v = abs(ev(e, env))
    if isinstance(e, sp.Function) and e.func in _BOUNDED:
        return max(v, 1.0)
    return v


def term_scale(expr, env: Env) -> float:
    try:
        return magnitude(expr, env)
    except (EvalError, ZeroDivisionError, OverflowError, ValueError, TypeError):
        try:
            return abs(ev(expr, env))
        except EvalError:
            return 0.0


def close(a: complex, b: complex, rel: float, scale: float = 0.0) -> bool:
    if not (cmath.isfinite(a) and cmath.isfinite(b)):
        return a == b
    s = max(abs(a), abs(b), scale, 1e-300)
    return abs(a - b) <= rel * s


def is_real(z: complex, tol: float = 1e-9) -> bool:
    return abs(z.imag) <= tol * max(1.0, abs(z.real))


# --------------------------------------------------------------------------- root finding
@lru_cache(maxsize=4096)
def _plan(expr, s):
    """Classify (expr == 0) as a polynomial in s (after clearing denominators) or 'scan'."""
    try:
        if not expr.has(s):
            return ("const",)
        num, den = sp.together(expr).as_numer_denom()
        p = num.as_poly(s)
        if p is not None and 1 <= p.degree() <= 6:
            return ("poly", num, den, p.degree())
    except Exception:
        pass
    return ("scan",)


def solve_univariate(expr, s, env: Env, *, max_roots: int = 6, allow_complex: bool = False) -> list[complex]:
    """Roots of expr(s) == 0 with every other symbol taken from env. Real roots preferred."""
    plan = _plan(expr, s)
    if plan[0] == "const":
        return []
    roots: list[complex] = []
    if plan[0] == "poly":
        _, num, den, deg = plan
        # sample the polynomial numerically at deg+1 points and fit coefficients exactly
        xs = np.array([0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0][: deg + 1], dtype=complex)
        try:
            ys = np.array([ev(num, env.bind(s, complex(x))) for x in xs])
            coeffs = np.linalg.solve(np.vander(xs, deg + 1), ys)
            # strip leading ~0 coefficients
            scale = max(abs(coeffs).max(), 1e-300)
            while len(coeffs) > 1 and abs(coeffs[0]) <= 1e-12 * scale:
                coeffs = coeffs[1:]
            cand = list(np.roots(coeffs)) if len(coeffs) > 1 else []
        except (EvalError, np.linalg.LinAlgError, ValueError):
            cand = []
        for r in cand:
            r = complex(r)
            try:
                if den.has(s) and abs(ev(den, env.bind(s, r))) < 1e-12:
                    continue
            except EvalError:
                continue
            roots.append(r)
    else:
        roots = _scan(expr, s, env, max_roots)
    real = [complex(r.real, 0) for r in roots if is_real(r, 1e-7)]
    out = real if real or not allow_complex else roots
    # dedupe
    uniq: list[complex] = []
    for r in out:
        if all(abs(r - u) > 1e-9 * max(1.0, abs(u)) for u in uniq):
            uniq.append(r)
    uniq.sort(key=lambda z: abs(z))
    return uniq[:max_roots]


_GRID = np.concatenate([-np.logspace(6, -4, 140), [0.0], np.logspace(-4, 6, 140), np.linspace(-12, 12, 97)])
_GRID.sort()


def _scan(expr, s, env: Env, max_roots: int) -> list[complex]:
    def f(x):
        z = ev(expr, env.bind(s, complex(x)))
        return z.real if is_real(z, 1e-9) else float("nan")
    xs, ys = [], []
    for x in _GRID:
        try:
            y = f(x)
        except EvalError:
            y = float("nan")
        xs.append(x)
        ys.append(y)
    finite = [abs(y) for y in ys if math.isfinite(y)]
    if finite and sum(1 for y in finite if y <= 1e-12) > 0.3 * len(finite):
        return []  # identically zero: an identity, not an equation in s
    roots = []
    for i in range(len(xs) - 1):
        a, b, fa, fb = xs[i], xs[i + 1], ys[i], ys[i + 1]
        if not (math.isfinite(fa) and math.isfinite(fb)):
            continue
        if fa == 0:
            roots.append(complex(a))
            continue
        if fa * fb < 0:
            lo, hi, flo = a, b, fa
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                try:
                    fm = f(mid)
                except EvalError:
                    break
                if not math.isfinite(fm):
                    break
                if fm == 0 or (hi - lo) <= 1e-15 * max(1.0, abs(mid)):
                    lo = hi = mid
                    break
                if flo * fm < 0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            r = 0.5 * (lo + hi)
            try:
                # reject sign changes through a pole
                fr = abs(f(r))
                mag = max(abs(fa), abs(fb))
                if fr <= 1e-6 * max(1.0, mag):
                    roots.append(complex(r))
            except EvalError:
                pass
        if len(roots) >= 4 * max_roots:
            break
    return roots
