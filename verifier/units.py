"""Units and dimensions: pint-backed unit parsing, a small exact dimension type,
default physics symbol dimensions, physical constants, and display formatting.

Dimension strings produced here (fmt_dims) are the only unit text that reaches the UI,
and they always describe terms the user wrote themselves.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import pint

ureg = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
Q_ = ureg.Quantity

BASES = ("[mass]", "[length]", "[time]", "[current]", "[temperature]", "[substance]", "[luminosity]")
_BASE_SYMBOL = {"[mass]": "kg", "[length]": "m", "[time]": "s", "[current]": "A",
                "[temperature]": "K", "[substance]": "mol", "[luminosity]": "cd"}


# --------------------------------------------------------------------------- dimensions
@dataclass(frozen=True)
class Dim:
    """Exact dimension: tuple of (base, exponent) with Fraction exponents, sorted, zeros dropped."""
    items: tuple = ()

    @staticmethod
    def of(mapping) -> "Dim":
        out = {}
        for k, v in dict(mapping).items():
            f = Fraction(v).limit_denominator(12)
            if f:
                out[k] = f
        return Dim(tuple(sorted(out.items())))

    def __mul__(self, other: "Dim") -> "Dim":
        d = dict(self.items)
        for k, v in other.items:
            d[k] = d.get(k, 0) + v
        return Dim.of(d)

    def __truediv__(self, other: "Dim") -> "Dim":
        return self * other ** -1

    def __pow__(self, p) -> "Dim":
        p = Fraction(p).limit_denominator(12)
        return Dim.of({k: v * p for k, v in self.items})

    @property
    def dimensionless(self) -> bool:
        return not self.items


DIMLESS = Dim()


def dim_of_unit(text: str) -> Dim:
    return Dim.of(Q_(1, text).dimensionality)


# --------------------------------------------------------------------------- unit parsing
@dataclass(frozen=True)
class UnitInfo:
    text: str          # canonical text as given to pint
    factor: float      # multiply a magnitude by this to get SI (for offset units: the delta factor)
    dims: Dim
    offset: float = 0.0  # absolute-temperature offset (SI = v*factor + offset)

    @property
    def is_offset(self) -> bool:
        return self.offset != 0.0


# Words that are never units even though pint knows some of them.
CONNECTOR_WORDS = {
    "so", "thus", "then", "and", "or", "at", "in", "if", "where", "since", "hence", "therefore",
    "let", "for", "when", "with", "is", "of", "the", "a", "an", "to", "by", "as", "but", "because",
    "given", "using", "from", "into", "on", "we", "get", "gives", "which", "find", "solve", "plug",
    "sub", "substitute", "ans", "answer", "note", "check", "per", "each", "total", "net",
}

# Bare tokens accepted as units when written right after a number (no \text{} wrapper).
BARE_UNITS = {
    "m", "cm", "mm", "km", "um", "μm", "µm", "nm", "pm",
    "g", "kg", "mg",
    "s", "ms", "us", "μs", "µs", "ns", "min", "hr", "h",
    "N", "kN", "mN", "J", "kJ", "MJ", "eV", "keV", "MeV", "GeV", "W", "kW", "MW", "kWh",
    "Pa", "kPa", "MPa", "atm", "bar",
    "C", "mC", "uC", "μC", "µC", "nC", "pC", "V", "kV", "mV", "A", "mA", "uA", "μA",
    "ohm", "Ω", "kΩ", "MΩ", "F", "uF", "μF", "µF", "nF", "pF", "T", "mT", "uT", "μT", "Wb", "H", "mH",
    "Hz", "kHz", "MHz", "GHz", "rpm",
    "K", "mol", "L", "mL",
    "rad", "deg", "cal", "kcal", "lb", "ft", "mi", "mph",
}


_EXP_RE = re.compile(r"\^\s*\{?\s*(-?\d+)\s*\}?")
_EXP_RE2 = re.compile(r"\*\*\s*-?\d+")


def _clean_unit_text(text: str) -> str:
    t = text.strip()
    for a, b in (("\\cdot", "*"), ("\\times", "*"), ("·", "*"), ("\\,", " "), ("\\ ", " "), ("~", " "),
                 ("\\Omega", "Ω"), ("\\mu", "μ"), ("{", ""), ("}", ""), ("²", "^2"), ("³", "^3"),
                 ("\\circ", "deg"), ("°", "deg")):
        t = t.replace(a, b)
    t = " ".join(t.split())
    if t in ("degC", "degreeC", "degC", "deg C", "degree C"):
        return "degC"
    if t in ("degF", "deg F", "degree F"):
        return "degF"
    if t in ("Ω",):
        return "ohm"
    return t


@lru_cache(maxsize=2048)
def unit_from_text(text: str, *, bare: bool = False) -> UnitInfo | None:
    """Parse a unit string. `bare` restricts to the BARE_UNITS vocabulary (for unwrapped tokens)."""
    t = _clean_unit_text(text)
    t = _EXP_RE.sub(lambda m: "**" + m.group(1), t)
    if not t or any(ch.isdigit() for ch in _EXP_RE2.sub("", t)):
        return None
    words = [w for w in _EXP_RE2.sub("", t).replace("*", " ").replace("/", " ").replace("(", " ")
             .replace(")", " ").split() if w]
    if not words:
        return None
    for w in words:
        stem = w.split("^")[0].split("**")[0]
        if stem.lower() in CONNECTOR_WORDS and stem not in BARE_UNITS:
            return None
        if bare and stem not in BARE_UNITS:
            return None
    try:
        q = Q_(1, t)
    except Exception:
        return None
    dims = Dim.of(q.dimensionality)
    if t in ("degC", "degF"):
        delta = Q_(1, "delta_" + t).to_base_units().magnitude
        zero = Q_(0, t).to("K").magnitude
        return UnitInfo(t, float(delta), dims, float(zero))
    try:
        factor = float(q.to_base_units().magnitude)
    except Exception:
        return None
    if not math.isfinite(factor) or factor == 0:
        return None
    return UnitInfo(t, factor, dims)


def to_si(value: float, unit: str | None) -> tuple[float, Dim | None]:
    """Convert a given value with unit text to SI magnitude; returns (si_value, dims)."""
    if not unit:
        return float(value), None
    info = unit_from_text(unit)
    if info is None:
        return float(value), None
    return float(value) * info.factor + info.offset, info.dims


# --------------------------------------------------------------------------- display
_NAMED = [
    ("N", "N"), ("J", "J"), ("W", "W"), ("Pa", "Pa"), ("C", "C"), ("V", "V"), ("ohm", "Ω"), ("F", "F"),
    ("T", "T"), ("Wb", "Wb"), ("H", "H"), ("A", "A"), ("K", "K"), ("mol", "mol"), ("kg", "kg"),
    ("m", "m"), ("s", "s"), ("m/s", "m/s"), ("m/s^2", "m/s²"), ("kg*m/s", "kg·m/s"), ("1/s", "1/s"),
    ("m^2", "m²"), ("m^3", "m³"), ("kg/m^3", "kg/m³"), ("N/m", "N/m"), ("J/K", "J/K"), ("V/m", "V/m"),
    ("W/m^2", "W/m²"), ("kg*m^2", "kg·m²"), ("N*s", "N·s"), ("J/(kg*K)", "J/(kg·K)"), ("C/m^2", "C/m²"),
]


@lru_cache(maxsize=None)
def _named_table() -> dict:
    out = {}
    for text, label in _NAMED:
        d = dim_of_unit(text)
        out.setdefault(d, label)
    return out


_SUP = {"2": "²", "3": "³"}


def fmt_dims(d: Dim) -> str:
    """Human-readable SI unit for a dimension, e.g. [N], [m/s²], [kg·m²/s³]."""
    if d.dimensionless:
        return "1"
    named = _named_table().get(d)
    if named:
        return named
    num, den = [], []
    for base in BASES:
        e = dict(d.items).get(base)
        if not e:
            continue
        sym = _BASE_SYMBOL[base]
        a = abs(e)
        p = "" if a == 1 else _SUP.get(str(a), "^" + str(a))
        (num if e > 0 else den).append(sym + p)
    top = "·".join(num) or "1"
    return top if not den else top + "/" + "·".join(den)


# --------------------------------------------------------------------------- domains
MATH_DOMAINS = {"math", "algebra", "trig", "trigonometry", "calculus", "linear algebra", "linear_algebra",
                "differential equations", "ode", "probability", "statistics", "stats", "precalculus"}
PHYSICS_DOMAINS = {"physics", "mechanics", "em", "e&m", "electromagnetism", "thermo", "thermodynamics",
                   "waves", "optics", "modern", "modern physics"}


def domain_kind(domain: str | None) -> str:
    d = (domain or "").strip().lower()
    if d in PHYSICS_DOMAINS:
        return "physics"
    return "math"


def physics_subdomain(domain: str | None) -> str:
    d = (domain or "").strip().lower()
    return {"e&m": "em", "electromagnetism": "em", "thermodynamics": "thermo",
            "modern physics": "modern"}.get(d, d)


# Default dimensions by symbol base letter (physics only; givens and inference override).
_DEFAULT_DIMS = {"F": "N", "m": "kg", "M": "kg", "a": "m/s^2", "v": "m/s", "u": "m/s", "t": "s",
                 "g": "m/s^2", "q": "C"}


def default_dims(base: str, domain: str | None) -> Dim | None:
    if domain_kind(domain) != "physics":
        return None
    sub = physics_subdomain(domain)
    if sub == "optics" and base in ("m", "M"):
        return None  # magnification
    u = _DEFAULT_DIMS.get(base)
    return dim_of_unit(u) if u else None


# Physical constants by sympy symbol name: (value SI, unit text, subdomains or None=all physics)
_CONSTANTS = {
    "g": (9.81, "m/s^2", None),
    "c": (2.99792458e8, "m/s", {"em", "optics", "modern", "waves", "mechanics"}),  # not thermo: specific heat
    "G": (6.674e-11, "N*m^2/kg^2", {"mechanics", "physics"}),
    "h": (6.62607015e-34, "J*s", {"modern", "optics"}),
    "hbar": (1.054571817e-34, "J*s", None),
    "k_{B}": (1.380649e-23, "J/K", {"thermo", "modern", "physics"}),
    "e": (1.602176634e-19, "C", {"em", "modern"}),
    "epsilon_{0}": (8.8541878128e-12, "F/m", {"em", "optics", "physics"}),
    "varepsilon_{0}": (8.8541878128e-12, "F/m", {"em", "optics", "physics"}),
    "mu_{0}": (1.25663706212e-6, "N/A^2", {"em", "optics", "physics"}),
    "N_{A}": (6.02214076e23, "1/mol", {"thermo", "modern", "physics"}),
    "R": (8.314, "J/(mol*K)", {"thermo"}),
    "m_{e}": (9.1093837015e-31, "kg", {"em", "modern"}),
    "m_{p}": (1.67262192369e-27, "kg", {"em", "modern"}),
    "k_{e}": (8.9875517923e9, "N*m^2/C^2", {"em", "physics"}),
}


def constants_for(domain: str | None) -> dict[str, tuple[float, Dim]]:
    if domain_kind(domain) != "physics":
        return {}
    sub = physics_subdomain(domain)
    out = {}
    for name, (val, unit, subs) in _CONSTANTS.items():
        if subs is None or sub in subs or sub == "physics":
            out[name] = (val, dim_of_unit(unit))
    return out


SPEED_OF_LIGHT = 2.99792458e8
