"""Dimensional analysis of the user's own lines.

Terms whose dimension comes only from bare numbers are wildcards: people routinely drop
units on intermediate numbers, so `F = 6` is never a units flag. A flag needs two terms
whose dimensions are both actually known (from units written on the page, confirmed
givens, inference from first use, or the default physics table) and disagree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import sympy as sp
from sympy.core.function import AppliedUndef

from .latex import DEG, PCT, PM, is_special
from .units import DIMLESS, Dim, default_dims


@dataclass
class DimInfo:
    dim: Dim
    src: bool  # True if the dimension comes from something dimensional (not just numbers)


@dataclass
class DimContext:
    domain: str | None
    known: dict = field(default_factory=dict)     # Symbol -> Dim (givens, explicit, inferred)
    units: dict = field(default_factory=dict)     # unit Symbol -> UnitInfo

    def lookup(self, s: sp.Symbol) -> Dim | None:
        d = self.known.get(s)
        if d is not None:
            return d
        name = s.name
        if name.startswith("Δ"):
            name = name[1:]
        if "/" in name:  # opaque derivative symbol dy/dx
            return None
        base = name.split("_{")[0].rstrip("'")
        return default_dims(base, self.domain)


class _Mismatch(Exception):
    def __init__(self, a: Dim, b: Dim):
        self.a, self.b = a, b


def dims_of(expr, ctx: DimContext) -> DimInfo | None:
    """Dimension of expr, or None if unknown. Raises _Mismatch on an internal mismatch."""
    e = expr
    if e.is_Number or e.is_NumberSymbol or e is sp.I:
        return DimInfo(DIMLESS, False)
    if e.is_Symbol:
        if e in (PM, DEG, PCT) or e.name.startswith("const:"):
            return DimInfo(DIMLESS, False)
        if e.name.startswith(("unit:", "unitoff:")):
            info = ctx.units.get(sp.Symbol("unit:" + e.name.split(":", 1)[1]))
            return DimInfo(info.dims, True) if info else None
        d = ctx.lookup(e)
        return DimInfo(d, True) if d is not None else None
    if e.is_Add:
        known, unknown = [], False
        for t in e.args:
            di = dims_of(t, ctx)
            if di is None:
                unknown = True
            elif di.src:
                known.append(di.dim)
        for d in known[1:]:
            if d != known[0]:
                raise _Mismatch(known[0], d)
        if known:
            return DimInfo(known[0], True)
        return None if unknown else DimInfo(DIMLESS, False)
    if e.is_Mul:
        dim, src = DIMLESS, False
        for t in e.args:
            di = dims_of(t, ctx)
            if di is None:
                return None
            dim, src = dim * di.dim, src or di.src
        return DimInfo(dim, src)
    if e.is_Pow:
        b = dims_of(e.base, ctx)
        x = dims_of(e.exp, ctx)
        if x is not None and x.src and not x.dim.dimensionless:
            raise _Mismatch(x.dim, DIMLESS)
        if b is None:
            return None
        if b.dim.dimensionless:
            return DimInfo(DIMLESS, b.src)
        if e.exp.is_Number:
            r = sp.Rational(e.exp).limit_denominator(12)
            return DimInfo(b.dim ** Fraction(int(r.p), int(r.q)), b.src)
        return None
    if isinstance(e, sp.Derivative):
        f = dims_of(e.expr, ctx)
        if f is None:
            return None
        d = f.dim
        for v, n in e.variable_count:
            dv = dims_of(v, ctx)
            if dv is None:
                return None
            d = d / dv.dim ** int(n)
        return DimInfo(d, True)
    if isinstance(e, sp.Integral):
        f = dims_of(e.function, ctx)
        if f is None:
            return None
        d = f.dim
        for lim in e.limits:
            dv = dims_of(lim[0], ctx)
            if dv is None:
                return None
            d = d * dv.dim
        return DimInfo(d, True)
    if isinstance(e, (sp.Sum, sp.Limit)):
        return dims_of(e.args[0], ctx)
    if e.func in (sp.Abs, sp.re, sp.im, sp.conjugate, sp.floor, sp.ceiling, sp.sign):
        return dims_of(e.args[0], ctx)
    if isinstance(e, AppliedUndef):
        return None
    if isinstance(e, sp.Function):  # sin, cos, exp, log, ...: argument must be dimensionless
        for a in e.args:
            di = dims_of(a, ctx)
            if di is not None and di.src and not di.dim.dimensionless:
                raise _Mismatch(di.dim, DIMLESS)
        return DimInfo(DIMLESS, False)
    return None


def side_dims(expr, ctx: DimContext) -> DimInfo | None:
    try:
        return dims_of(expr, ctx)
    except _Mismatch:
        return None


def check_sides(sides: list, ctx: DimContext) -> tuple[Dim, Dim] | None:
    """First dimensional mismatch among the terms / sides of one chain, or None."""
    known: list[Dim] = []
    for expr in sides:
        try:
            di = dims_of(expr, ctx)
        except _Mismatch as m:
            return (m.a, m.b)
        if di is not None and di.src:
            known.append(di.dim)
    for d in known[1:]:
        if d != known[0]:
            return (known[0], d)
    return None


def infer_from_line(line, ctx: DimContext) -> None:
    """Assign dimensions to lone symbols defined by a line (first use)."""
    for ch in line.chains:
        if ch.relation or len(ch.sides) < 2:
            continue
        for i, side in enumerate(ch.sides):
            s = side.lone_symbol
            if s is None or s in ctx.known or ctx.lookup(s) is not None:
                continue
            for j, other in enumerate(ch.sides):
                if j == i:
                    continue
                di = side_dims(other.expr, ctx)
                if di is not None and di.src:
                    ctx.known[s] = di.dim
                    break
