"""Handwriting-tolerant LaTeX -> structured SymPy line.

Pipeline: normalize (unicode, spacing, answer markers, units, degrees, +-, subscripted /
decorated / Delta symbols -> placeholder commands) -> split into chains on top-level
separators and relations -> parse each side with sympy's ANTLR LaTeX parser -> post-process
(placeholders back to symbols, implicit-multiplication fixes, e/pi, d/dx of bare symbols).

A line that fails to parse is reported as kind 'error' and is neutral downstream.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.parsing.latex import parse_latex

from .units import CONNECTOR_WORDS, UnitInfo, domain_kind, unit_from_text

# --------------------------------------------------------------------------- special symbols
PM = sp.Symbol("pm:")                # \pm branch variable, takes +1 / -1
DEG = sp.Symbol("const:deg")         # degree -> radians
PCT = sp.Symbol("const:pct")         # percent
SPECIAL_PREFIXES = ("pm:", "const:", "unit:", "unitoff:")
CONST_VALUES = {DEG: 3.141592653589793 / 180.0, PCT: 0.01}


def unit_symbol(info: UnitInfo) -> sp.Symbol:
    return sp.Symbol("unit:" + info.text)


def unit_offset_symbol(info: UnitInfo) -> sp.Symbol:
    return sp.Symbol("unitoff:" + info.text)


def is_special(sym) -> bool:
    return isinstance(sym, sp.Symbol) and sym.name.startswith(SPECIAL_PREFIXES)


def user_symbols(expr) -> set:
    return {s for s in expr.free_symbols if not is_special(s)}


GREEK = {
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta",
    "iota", "kappa", "lambda", "mu", "nu", "xi", "rho", "varrho", "sigma", "tau", "upsilon", "phi",
    "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma",
    "Upsilon", "Phi", "Psi", "Omega", "ell", "hbar", "pi",
}
_GREEK_CANON = {"varepsilon": "epsilon", "vartheta": "theta", "varphi": "phi", "varrho": "rho"}
GREEK_GLYPH = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω", "ell": "ℓ", "hbar": "ħ",
}
_TEXTLIKE = {"text", "mathrm", "textrm", "mbox", "textit", "mathit", "operatorname", "textbf", "rm", "textnormal"}
_BOLD = {"vec", "mathbf", "boldsymbol", "bm", "overrightarrow"}
_DECOR = {"hat": "hat", "bar": "bar", "overline": "bar", "tilde": "tilde", "dot": "dot", "ddot": "ddot"}
_FUNC_WORDS = ("arcsin|arccos|arctan|sinh|cosh|tanh|asin|acos|atan|sin|cos|tan|cot|sec|csc|ln|log|exp|sqrt|lim|int|sum|"
               "infty|alpha|beta|gamma|Delta|delta|theta|lambda|omega|Omega|sigma|rho|tau|phi|epsilon|mu|pi")
_PLAIN_FUNC_RE = re.compile(r"(?<![\\A-Za-z])(" + _FUNC_WORDS + r")(?![A-Za-z])")
_LEAD_WORDS = {"so", "thus", "then", "hence", "therefore", "now", "let", "and", "since", "where", "also"}
_MID_WORDS = {"and", "then", "thus", "hence", "where", "since", "therefore", "so", "or"}
_OPAQUE_CALLS = ("P", "Pr", "Var", "Cov", "SD", "sd", "E")


# --------------------------------------------------------------------------- data
@dataclass
class Side:
    expr: sp.Expr
    tex: str
    lit_tol: float = 0.0       # relative rounding tolerance from decimal literals in the side
    lone_tol: float = 0.0      # if the side is a lone written number: that number's rounding tolerance
    lone_number: bool = False
    has_unit: bool = False
    lits: tuple = ()           # numeric literals as written (for rounding tolerance)

    @property
    def lone_symbol(self):
        return self.expr if isinstance(self.expr, sp.Symbol) and not is_special(self.expr) else None


@dataclass
class Chain:
    sides: list
    leading_eq: bool = False
    approx: bool = False
    relation: bool = False     # inequality / not-equal: neutral


@dataclass
class ParsedLine:
    src: str
    kind: str                  # 'math' | 'prose' | 'empty' | 'error' | 'unsupported' | 'list'
    answer: bool = False
    chains: list = field(default_factory=list)
    units: dict = field(default_factory=dict)      # unit Symbol -> UnitInfo
    names: dict = field(default_factory=dict)      # user Symbol -> display text
    calc_vars: set = field(default_factory=set)    # d/dx and indefinite-integration variables (free)
    error: str = ""

    @property
    def is_expression(self) -> bool:
        return (len(self.chains) == 1 and len(self.chains[0].sides) == 1
                and not self.chains[0].leading_eq and not self.chains[0].relation)

    @property
    def has_math(self) -> bool:
        return self.kind == "math" and bool(self.chains)

    def all_sides(self):
        for c in self.chains:
            yield from c.sides


@dataclass
class ParseContext:
    domain: str | None = None
    given_names: frozenset = frozenset()       # canonical sympy names of given symbols
    function_names: frozenset = frozenset()    # names treated as function application

    @property
    def physics(self) -> bool:
        return domain_kind(self.domain) == "physics"

    @property
    def euler_e(self) -> bool:
        from .units import physics_subdomain
        if "e" in self.given_names:
            return False
        return not (self.physics and physics_subdomain(self.domain) in ("em", "modern"))

    def functions(self) -> frozenset:
        if self.physics:
            return self.function_names
        return self.function_names | {"f", "g", "h"}


# --------------------------------------------------------------------------- scanning helpers
def _read_group(s: str, i: int) -> tuple[str, int]:
    """s[i] == '{' -> (content, index after matching '}')."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces")


def _read_paren(s: str, i: int, open_ch="(", close_ch=")") -> tuple[str, int]:
    depth = 0
    for j in range(i, len(s)):
        if s[j] == open_ch:
            depth += 1
        elif s[j] == close_ch:
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced parentheses")


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] == " ":
        i += 1
    return i


def _read_command(s: str, i: int) -> tuple[str, int]:
    """s[i] == '\\' -> (name, index after name). Single non-letter commands return that char."""
    j = i + 1
    while j < len(s) and s[j].isalpha():
        j += 1
    if j == i + 1 and j < len(s):
        return s[j], j + 1
    return s[i + 1:j], j


def _letters(n: int) -> str:
    out = ""
    n += 26  # always at least two letters
    while n:
        n, r = divmod(n, 26)
        out = chr(97 + r) + out
    return out


class _Ph:
    def __init__(self):
        self.map: dict[str, object] = {}
        self.n = 0

    def new(self, target) -> str:
        name = "wvz" + _letters(self.n)
        self.n += 1
        self.map[name] = target
        return f" \\{name} "


def _canon_sub(raw: str) -> str:
    t = raw
    t = re.sub(r"\\(?:text|mathrm|textrm|rm|mathit|textit|mbox)\s*", "", t)
    t = re.sub(r"\\([A-Za-z]+)", lambda m: _GREEK_CANON.get(m.group(1), m.group(1)), t)
    return t.replace("{", "").replace("}", "").replace(" ", "")


def display_name(name: str) -> str:
    """Canonical sympy symbol name -> compact display text (user's own symbol)."""
    def glyph(part: str) -> str:
        return GREEK_GLYPH.get(part, part)
    m = re.fullmatch(r"(.*?)_\{(.*)\}", name)
    if m:
        base, sub = m.groups()
        sub = re.sub(r"[A-Za-z]+", lambda x: glyph(x.group(0)) if x.group(0) in GREEK_GLYPH else x.group(0), sub)
        return f"{display_name(base)}_{sub}"
    if name.startswith("Δ"):
        return "Δ" + display_name(name[1:])
    return glyph(name)


# --------------------------------------------------------------------------- normalize
@dataclass
class _Norm:
    text: str
    ph: _Ph
    answer: bool = False
    prose_words: bool = False
    unsupported: bool = False


def _pre_clean(s: str) -> str:
    s = s.strip().strip("$").strip()
    reps = [
        ("−", "-"), ("–", "-"), ("×", "\\times "), ("·", "\\cdot "), ("÷", "/"), ("≈", "\\approx "),
        ("≤", "\\le "), ("≥", "\\ge "), ("≠", "\\neq "), ("→", "\\to "), ("⇒", "\\Rightarrow "),
        ("π", "\\pi "), ("θ", "\\theta "), ("Δ", "\\Delta "), ("μ", "\\mu "), ("µ", "\\mu "),
        ("ω", "\\omega "), ("λ", "\\lambda "), ("α", "\\alpha "), ("β", "\\beta "), ("ρ", "\\rho "),
        ("σ", "\\sigma "), ("τ", "\\tau "), ("φ", "\\phi "), ("ε", "\\epsilon "), ("Ω", "\\Omega "),
        ("²", "^2"), ("³", "^3"), ("°", "^\\circ "), ("∫", "\\int "), ("∞", "\\infty "), ("√", "\\sqrt "),
        ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\cdotp", "\\cdot"), ("\\lvert", "|"), ("\\rvert", "|"),
        ("\\leq", "\\le"), ("\\geq", "\\ge"), ("\\ne ", "\\neq "), ("\\left", ""), ("\\right", ""),
        ("\\displaystyle", ""), ("\\textstyle", ""), ("\\Bigg", ""), ("\\bigg", ""), ("\\Big", ""),
        ("\\big", ""), ("\\qquad", " ; "), ("\\quad", " ; "), ("\\,", " "), ("\\;", " "), ("\\:", " "),
        ("\\!", ""), ("\\ ", " "), ("~", " "), ("\\Rightarrow", " ; "), ("\\Longrightarrow", " ; "),
        ("\\implies", " ; "), ("\\therefore", " ; "), ("\\iff", " ; "), ("\\because", " ; "),
        ("\\equiv", "="), ("\\colon", ":"), ("\\lt", "<"), ("\\gt", ">"), ("\\mathrm{d}", "d"),
        ("\\operatorname{d}", "d"), ("\\ast", "*"),
    ]
    for a, b in reps:
        s = s.replace(a, b)
    # typed plain function / greek names -> commands ("sin(x)" -> "\sin(x)")
    s = _PLAIN_FUNC_RE.sub(lambda m: "\\" + {"asin": "arcsin", "acos": "arccos", "atan": "arctan"}.get(m.group(1), m.group(1)), s)
    # e-notation and thousands separators
    s = re.sub(r"(?<![A-Za-z\\])(\d+(?:\.\d+)?)[eE]([+-]?\d+)(?![A-Za-z0-9])",
               lambda m: f"{m.group(1)}\\times 10^{{{int(m.group(2))}}}", s)
    s = re.sub(r"(?<![\d.])(\d{1,3}),(\d{3})(?![\d])", r"\1\2", s)
    return " ".join(s.split())


def _strip_answer(s: str) -> tuple[str, bool]:
    ans = False
    m = re.match(r"^\s*(?:\\text\{\s*)?(ans(?:wer)?)\s*(?:\})?\s*[:=]?\s*", s, re.IGNORECASE)
    if m and m.group(0).strip():
        s, ans = s[m.end():], True
    while True:
        m = re.search(r"\\(boxed|fbox|framebox)\s*\{", s)
        if not m:
            break
        content, end = _read_group(s, m.end() - 1)
        s = s[:m.start()] + " " + content + " " + s[end:]
        ans = True
    return s, ans


def _plain_words(s: str) -> tuple[str, bool]:
    """Strip leading connector words; turn mid-line connector words into separators; detect prose."""
    prose = False
    while True:
        m = re.match(r"^\s*([A-Za-z]{2,})\b[,:]?\s*", s)
        if m and m.group(1).lower() in _LEAD_WORDS and not s[:m.start(1)].endswith("\\"):
            s = s[m.end():]
            continue
        break

    def mid(m):
        return " ; " if m.group(1).lower() in _MID_WORDS else m.group(0)
    s = re.sub(r"(?<![\\A-Za-z{])\b([A-Za-z]{2,})\b(?![A-Za-z(_{^])", mid, s)
    if re.search(r"(?<![\\A-Za-z])[A-Za-z]{3,}\s+[A-Za-z]{3,}(?![A-Za-z])", s):
        prose = True
    return s, prose


def _degrees_percent_pm(s: str, ph: _Ph) -> str:
    def temp(m):
        info = unit_from_text("degC" if m.group(1) == "C" else "degF")
        return ph.new(("unit", info))
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?\s*(?:\\(?:text|mathrm)\s*\{\s*)?([CF])(?![A-Za-z])\s*\}?", temp, s)
    # bind the degree to the number / symbol it follows: "\cos 30^\circ" -> "\cos (30 \cdot DEG)"
    s = re.sub(r"(\d+(?:\.\d+)?|\.\d+|[A-Za-z]|\\[A-Za-z]+)\s*(?:\^\s*\{\s*\\circ\s*\}|\^\s*\\circ)",
               lambda m: f" ({m.group(1)} \\cdot " + ph.new(("const", DEG)) + ") ", s)
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ", lambda m: " \\cdot " + ph.new(("const", DEG)), s)
    if "\\%" in s:
        s = s.replace("\\%", " \\cdot " + ph.new(("const", PCT)))
    if "\\pm" in s:
        s = s.replace("\\pm", " + " + ph.new(("const", PM)) + " \\cdot ")
    if "\\mp" in s:
        s = s.replace("\\mp", " - " + ph.new(("const", PM)) + " \\cdot ")
    return s


def _second_derivs(s: str, ph: _Ph) -> str:
    pat = re.compile(r"\\frac\s*\{\s*d\s*\^\s*\{?\s*2\s*\}?\s*([A-Za-z]|\\[A-Za-z]+)\s*\}\s*\{\s*d\s*"
                     r"([A-Za-z]|\\[A-Za-z]+)\s*\^\s*\{?\s*2\s*\}?\s*\}")

    def rep(m):
        y, x = (g.lstrip("\\") for g in m.groups())
        return ph.new(("sym", f"d2{y}/d{x}2"))
    s = pat.sub(rep, s)
    pat2 = re.compile(r"\\frac\s*\{\s*\\partial\s*([A-Za-z]|\\[A-Za-z]+)\s*\}\s*\{\s*\\partial\s*([A-Za-z]|\\[A-Za-z]+)\s*\}")
    return pat2.sub(lambda m: ph.new(("sym", f"∂{m.group(1).lstrip(chr(92))}/∂{m.group(2).lstrip(chr(92))}")), s)


def _opaque_calls(s: str, ph: _Ph, ctx: ParseContext) -> str:
    """P(A|B), Var(X), E[X] ... -> opaque symbols (probability notation)."""
    prob_domain = (ctx.domain or "").lower() in ("probability", "statistics", "stats")
    out, i = [], 0
    while i < len(s):
        m = re.compile(r"(?<![A-Za-z\\])(?:\\operatorname\s*\{\s*)?(\\?)(P|Pr|Var|Cov|SD|sd|E)\s*\}?\s*([(\[])").match(s, i) \
            if (i == 0 or not (s[i - 1].isalpha() or s[i - 1] == "\\")) else None
        if m:
            name = m.group(2)
            open_ch = m.group(3)
            close_ch = ")" if open_ch == "(" else "]"
            try:
                inner, end = _read_paren(s, m.end() - 1, open_ch, close_ch)
            except ValueError:
                inner, end = None, i
            looks_prob = bool(re.search(r"\||\\cap|\\cup|\\mid|[<>=]|\\le|\\ge|\^c|'", inner or "")) or \
                bool(re.fullmatch(r"\s*[A-Z](?:\s*,\s*[A-Z])*\s*", inner or ""))
            if inner is not None and (prob_domain or looks_prob or name in ("Var", "Cov", "Pr")) and \
                    not (name == "E" and open_ch == "(" and not prob_domain):
                label = re.sub(r"\s+", "", inner).replace("\\mid", "|").replace("\\cap", "∩").replace("\\cup", "∪")
                out.append(ph.new(("sym", f"{name}({label})")))
                i = end
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _symbols_pass(s: str, ph: _Ph, ctx: ParseContext) -> str:
    """Replace subscripted / primed / decorated / Delta-prefixed / greek symbols by placeholders."""
    out = []
    i = 0
    n = len(s)

    def read_primes(j):
        k = j
        while k < n and s[k] == "'":
            k += 1
        return s[j:k], k

    def read_sub(j):
        k = _skip_ws(s, j)
        if k < n and s[k] == "_":
            k = _skip_ws(s, k + 1)
            if k < n and s[k] == "{":
                raw, k2 = _read_group(s, k)
                return _canon_sub(raw), k2
            if k < n and s[k] == "\\":
                name, k2 = _read_command(s, k)
                return _GREEK_CANON.get(name, name), k2
            if k < n:
                return s[k], k + 1
        return None, j

    def read_base(j):
        """Try to read a symbol base at j: letter, greek command, or decoration. -> (name, end) or None."""
        if j >= n:
            return None
        if s[j].isalpha() and (j == 0 or s[j - 1] != "\\"):
            return s[j], j + 1
        if s[j] == "\\":
            name, k = _read_command(s, j)
            if name in GREEK:
                return _GREEK_CANON.get(name, name), k
            if name in _BOLD or name in _DECOR:
                k2 = _skip_ws(s, k)
                if k2 < n and s[k2] == "{":
                    raw, k3 = _read_group(s, k2)
                else:
                    raw, k3 = (s[k2], k2 + 1) if k2 < n else ("", k2)
                inner = _canon_sub(raw)
                if not inner:
                    return None
                if name in _BOLD:
                    return inner, k3
                kind = _DECOR[name]
                if kind == "dot":
                    return f"d{inner}/dt", k3
                if kind == "ddot":
                    return f"d2{inner}/dt2", k3
                return f"{inner}{kind}", k3
        return None

    while i < n:
        c = s[i]
        if c == "\\":
            name, k = _read_command(s, i)
            if name in _TEXTLIKE or name in ("begin", "end"):
                k2 = _skip_ws(s, k)
                if k2 < n and s[k2] == "{":
                    _, k3 = _read_group(s, k2)
                    out.append(s[i:k3])
                    i = k3
                    continue
                out.append(s[i:k])
                i = k
                continue
            if name in ("Delta", "delta"):
                k2 = _skip_ws(s, k)
                b = read_base(k2)
                if b and not (b[0] in ("frac", "sqrt")):
                    bname, k3 = b
                    primes, k4 = read_primes(k3)
                    sub, k5 = read_sub(k4)
                    full = "Δ" + bname + primes + (f"_{{{sub}}}" if sub else "") if name == "Delta" else \
                        "δ" + bname + primes + (f"_{{{sub}}}" if sub else "")
                    out.append(ph.new(("sym", full)))
                    i = k5
                    continue
            b = read_base(i)
            if b is None:
                out.append(s[i:k])
                i = k
                continue
        else:
            b = read_base(i) if c.isalpha() else None
            if b is None:
                out.append(c)
                i += 1
                continue
        bname, k = b
        primes, k2 = read_primes(k)
        sub, k3 = read_sub(k2)
        is_cmd = s[i] == "\\"
        if bname == "pi" and not sub and not primes and "pi" not in ctx.given_names:
            out.append(ph.new(("const", sp.pi)))
        elif is_cmd or sub or primes:
            full = bname + primes + (f"_{{{sub}}}" if sub else "")
            out.append(ph.new(("sym", full)))
        else:
            out.append(s[i:k])
        i = k3
    return "".join(out)


def _text_pass(s: str, ph: _Ph, ctx: ParseContext) -> tuple[str, bool]:
    prose = False
    while True:
        m = re.search(r"\\(text|mathrm|textrm|mbox|textit|mathit|operatorname|textbf|textnormal|rm)\s*\{", s)
        if not m:
            break
        content, end = _read_group(s, m.end() - 1)
        c = content.strip()
        rep = " "
        if c in ("d",):
            rep = " d "
        elif c == "e":
            rep = " e "
        elif c and (info := unit_from_text(c)) and c not in ctx.given_names:
            # sloppy "\text{m/s}^2": the exponent belongs to the last unit token
            m2 = re.match(r"\s*\^\s*\{?\s*(-?\d+)\s*\}?", s[end:])
            if m2 and "/" in c:
                merged = unit_from_text(f"{c}^{m2.group(1)}")
                if merged:
                    info, end = merged, end + m2.end()
            rep = ph.new(("unit", info))
        elif c and all(w.lower() in CONNECTOR_WORDS for w in re.findall(r"[A-Za-z]+", c)):
            rep = " ; "
        elif c:
            prose = True
            rep = " ; "
        s = s[:m.start()] + rep + s[end:]
    return s, prose


_NUM = r"(?:\d+\.\d*|\.\d+|\d+)"
_UNIT_TOKEN = r"[A-Za-zΩμµ]+(?:\s*\^\s*\{?\s*-?\d\s*\}?)?"
_BARE_UNIT_RE = re.compile(
    r"(?P<num>(?<![A-Za-z_\\.\d])" + _NUM + r"(?:\s*(?:\\times|\\cdot)\s*10\s*\^\s*\{?\s*[+-]?\d+\s*\}?)?)"
    r"\s*(?P<unit>" + _UNIT_TOKEN + r"(?:\s*(?:/|\\cdot|\*)\s*" + _UNIT_TOKEN + r"|\s+" + _UNIT_TOKEN + r")*)"
    r"(?=\s*(?:$|[+\-=,;)\]}<>]|\\(?:approx|le|ge|neq|cdot|times|to)\b))")


def _bare_units(s: str, ph: _Ph, ctx: ParseContext) -> str:
    if not ctx.physics:
        return s

    def rep(m):
        unit = m.group("unit").strip()
        tokens = re.findall(r"[A-Za-zΩμµ]+", unit)
        if len(tokens) == 1 and tokens[0] in ctx.given_names and "^" not in unit:
            return m.group(0)
        spaced_only = re.fullmatch(r"[A-Za-zΩμµ]+(?:\s+[A-Za-zΩμµ]+)+", unit) is not None
        if spaced_only and all(len(t) == 1 for t in tokens):
            return m.group(0)
        if len(tokens) == 1 and tokens[0] == "g" and "^" not in unit:
            return m.group(0)  # 'g' after a number is far more often gravity than grams
        info = unit_from_text(unit.replace("\\cdot", "*"), bare=True)
        if info is None:
            return m.group(0)
        return m.group("num") + " \\cdot " + ph.new(("unit", info))
    return _BARE_UNIT_RE.sub(rep, s)


def normalize(src: str, ctx: ParseContext) -> _Norm:
    ph = _Ph()
    s = _pre_clean(src)
    s, ans = _strip_answer(s)
    if ctx.physics:  # "5 \mu C" -> micro-coulomb
        s = re.sub(r"(\d)\s*\\mu\s*(?:\\(?:text|mathrm)\s*\{\s*)?(C|m|F|s|A|T|g|L|J|V)\s*\}?"
                   r"(?=\s*(?:$|[+\-=,;)\]}/]|\\(?:approx|cdot|times)\b))", r"\1 \\text{u\2}", s)
    if re.search(r"\\begin\s*\{", s):
        return _Norm(s, ph, ans, unsupported=True)
    s, prose1 = _plain_words(s)
    s = _degrees_percent_pm(s, ph)
    s = _second_derivs(s, ph)
    # SymPy's LaTeX lexer reads "d\cdot" / "d\times" as a differential; before an operator a lone
    # d is the variable d (a distance, a diameter)
    s = re.sub(r"(?<![A-Za-z\\])d(?=\s*\\(?:cdot|times|div)(?![A-Za-z]))", lambda m: ph.new(("sym", "d")), s)
    s = _opaque_calls(s, ph, ctx)
    s = _symbols_pass(s, ph, ctx)
    s, prose2 = _text_pass(s, ph, ctx)
    s = _bare_units(s, ph, ctx)
    return _Norm(" ".join(s.split()), ph, ans, prose1 or prose2)


# --------------------------------------------------------------------------- splitting
_REL_RE = re.compile(r"\\approx|\\neq|\\le|\\ge|\\sim|\\to|<|>|=")


def _split_top(s: str, seps: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        if depth == 0 and ch in seps:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _split_relations(s: str) -> tuple[list[str], list[str]]:
    sides, ops, depth, start, i = [], [], 0, 0, 0
    while i < len(s):
        ch = s[i]
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        elif depth == 0:
            m = _REL_RE.match(s, i)
            if m and not (m.group(0) in ("\\le", "\\ge", "\\to", "\\sim") and i + len(m.group(0)) < len(s)
                          and s[i + len(m.group(0))].isalpha()):
                sides.append(s[start:i])
                ops.append(m.group(0))
                i = m.end()
                start = i
                continue
        i += 1
    sides.append(s[start:])
    return sides, ops


# --------------------------------------------------------------------------- literals / tolerance
_LIT_RE = re.compile(r"(?<![\w.^_\\])(?<!\^\{)(\d+\.\d*|\.\d+|\d+)")


def _half_ulp_rel(lit: str) -> float:
    try:
        v = abs(float(lit))
    except ValueError:
        return 0.0
    if v == 0:
        return 0.0
    if "." in lit:
        decimals = len(lit.split(".")[1])
        return 0.5 * 10 ** (-decimals) / v
    # integers: at least two significant figures ("2" is read as 2.0, not 2 +- 0.5)
    return (0.05 if v < 10 else 0.5) / v


_POW10_RE = re.compile(r"(?:\\times|\\cdot|\*)\s*10\s*\^\s*\{?\s*[+-]?\d+\s*\}?")


def _literal_info(tex: str) -> tuple[float, list[str]]:
    # the "x 10^{n}" of scientific notation is exact and not a separate literal
    lits = [m.group(1) for m in _LIT_RE.finditer(_POW10_RE.sub(" ", tex))]
    dec_tol = sum(_half_ulp_rel(l) for l in lits if "." in l)
    return dec_tol, lits


# --------------------------------------------------------------------------- parse
class LineParseError(Exception):
    pass


def _parse_side(tex: str, norm: _Norm, ctx: ParseContext, units: dict, names: dict, calc_vars: set) -> Side:
    t = tex.strip()
    if not t:
        raise LineParseError("empty side")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            expr = parse_latex(t)
        except Exception as e:  # sympy raises several types
            raise LineParseError(str(e)[:80]) from None
    if not isinstance(expr, sp.Expr):
        raise LineParseError("not an expression")
    expr = _post(expr, norm, ctx, units, names, calc_vars)
    dec_tol, lits = _literal_info(t)
    nonspecial = user_symbols(expr)
    has_unit = any(str(s).startswith("unit:") for s in expr.free_symbols)
    lone_number = (not nonspecial and len(lits) == 1 and not expr.has(PM)
                   and not any(isinstance(a, (sp.Integral, sp.Derivative, sp.Sum, sp.Limit)) for a in sp.preorder_traversal(expr)))
    lone_tol = _half_ulp_rel(lits[0]) if lone_number else 0.0
    if lone_number:
        for s in list(expr.free_symbols):
            info = units.get(s)
            if info is not None and info.is_offset:
                expr = expr + unit_offset_symbol(info)
    return Side(expr, t, dec_tol, lone_tol, lone_number, has_unit, tuple(lits))


def _post(expr, norm: _Norm, ctx: ParseContext, units: dict, names: dict, calc_vars: set):
    ph = norm.ph
    funcs = ctx.functions()
    targets = {}
    for pname, (kind, val) in ph.map.items():
        if kind == "sym":
            sym = sp.Symbol(val)
            targets[pname] = sym
            names[sym] = display_name(val)
        elif kind == "unit":
            sym = unit_symbol(val)
            units[sym] = val
            targets[pname] = sym
        else:  # const
            targets[pname] = val

    def fix_applied(e):
        fname = e.func.__name__
        base = targets.get(fname, sp.Symbol(fname))
        if isinstance(base, sp.Symbol) and base.name in funcs and not is_special(base):
            return sp.Function(base.name)(*e.args)
        if isinstance(base, sp.Symbol) and not is_special(base) and fname not in targets:
            names.setdefault(base, display_name(base.name))
        return sp.Mul(base, *e.args)

    expr = expr.replace(lambda e: isinstance(e, AppliedUndef), fix_applied)
    sub = {sp.Symbol(k): v for k, v in targets.items()}
    expr = expr.xreplace(sub)
    if "pi" not in ctx.given_names:
        expr = expr.xreplace({sp.Symbol("pi"): sp.pi})
    e_sym = sp.Symbol("e")
    if "e" not in ctx.given_names:
        expr = expr.replace(lambda x: isinstance(x, sp.Pow) and x.base == e_sym, lambda x: sp.exp(x.exp))
        if ctx.euler_e:
            expr = expr.xreplace({e_sym: sp.E})

    def bare_deriv(d):
        f = d.expr
        if isinstance(f, sp.Symbol) and len(d.variable_count) == 1:
            v, cnt = d.variable_count[0]
            if f != v:
                n = int(cnt)
                fn, vn = f.name, v.name
                sym = sp.Symbol(f"d{fn}/d{vn}" if n == 1 else f"d{n}{fn}/d{vn}{n}")
                names[sym] = f"d{display_name(fn)}/d{display_name(vn)}"
                return sym
        return d
    expr = expr.replace(lambda x: isinstance(x, sp.Derivative), bare_deriv)
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Derivative):
            calc_vars.update(v for v, _ in node.variable_count if isinstance(v, sp.Symbol))
        elif isinstance(node, sp.Integral):
            calc_vars.update(l[0] for l in node.limits if len(l) == 1)
    if expr.has(sp.Derivative):
        try:
            expr = expr.replace(lambda x: isinstance(x, sp.Derivative) and not x.expr.has(AppliedUndef),
                                lambda x: x.doit())
        except Exception:
            pass
    for s in user_symbols(expr):
        names.setdefault(s, display_name(s.name))
    return expr


def parse_line(src: str, ctx: ParseContext | None = None) -> ParsedLine:
    ctx = ctx or ParseContext()
    try:
        norm = normalize(src, ctx)
    except ValueError as e:
        return ParsedLine(src, "error", error=str(e))
    if norm.unsupported:
        return ParsedLine(src, "unsupported", answer=norm.answer)
    line = ParsedLine(src, "math", answer=norm.answer)
    chunks = [c.strip() for c in _split_top(norm.text, ";,")]
    chunks = [c for c in chunks if c and c not in (".",)]
    if not chunks:
        line.kind = "prose" if norm.prose_words else "empty"
        return line
    if norm.prose_words and not any(_REL_RE.search(c) for c in chunks):
        line.kind = "prose"
        return line
    last_eq_chain: Chain | None = None
    try:
        for chunk in chunks:
            parts, ops = _split_relations(chunk)
            if not ops:
                side = _parse_side(parts[0], norm, ctx, line.units, line.names, line.calc_vars)
                if last_eq_chain is not None and not last_eq_chain.relation:
                    # "x = 2, -3" -> second root shares the left side
                    line.chains.append(Chain([last_eq_chain.sides[0], side], approx=last_eq_chain.approx))
                else:
                    line.chains.append(Chain([side]))
                continue
            relation = any(o not in ("=", "\\approx") for o in ops)
            approx = "\\approx" in ops
            leading = parts[0].strip() == ""
            if leading:
                parts = parts[1:]
            sides = [_parse_side(p, norm, ctx, line.units, line.names, line.calc_vars) for p in parts if p.strip()]
            if len(sides) != len(parts):
                raise LineParseError("empty side")
            ch = Chain(sides, leading_eq=leading, approx=approx, relation=relation)
            line.chains.append(ch)
            if len(sides) >= 2 or leading:
                last_eq_chain = ch
    except LineParseError as e:
        return ParsedLine(src, "error", answer=norm.answer, error=str(e))
    if len(line.chains) > 1 and all(len(c.sides) == 1 and not c.leading_eq for c in line.chains):
        line.kind = "list"
    return line
