"""Transcription of one handwritten line (build step 3).

One greedy decode with per-token logprobs gives everything the UI needs:
- the LaTeX of the line,
- a read confidence (the least certain token, counting only alternatives that would change the math),
- alternatives per region for hover-to-correct (the runner-up tokens at uncertain positions,
  expanded to whole LaTeX tokens and turned into replacement strings for that span).

The output is the user's own work read back, so it may be shown (hard rule 2, exception b).
"""
from __future__ import annotations

import base64
import math
import re
import time
from dataclasses import dataclass, field

from .llm import DEFAULT_MODEL, OllamaClient

SYSTEM = (
    "You transcribe ONE line of handwritten math or physics into LaTeX, exactly as written.\n"
    "Rules:\n"
    "- Output only the LaTeX of that line, on one line. No $ signs, no words of your own, no explanation.\n"
    "- Copy it exactly, including mistakes. Never fix, simplify, finish or reorder what is written.\n"
    "- Stacked fractions: \\frac{..}{..}. Powers ^, subscripts _ (use braces for more than one character).\n"
    "- Units: plain letters after the number as written, e.g. 9.8 m/s^2, 12 N, 3.0 kg.\n"
    "- Greek letters as commands (\\mu, \\theta, \\Delta). Degrees as ^\\circ.\n"
    "- If the line is boxed or circled, wrap it in \\boxed{...}.\n"
    "- If the line is words rather than math, output \\text{the words}.\n"
    "- If you cannot read part of it, still output your best reading."
)

KNOWN_CMDS = set("""
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi varpi rho
varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi
Psi Omega frac dfrac tfrac sqrt cdot times div pm mp sin cos tan sec csc cot arcsin arccos arctan sinh cosh
tanh ln log exp lim int iint oint sum prod infty partial nabla circ approx neq ne leq le geq ge to
rightarrow Rightarrow implies vec hat bar dot ddot overline prime quad qquad text mathrm boxed left right
cdots ldots dots propto sim equiv degree hbar ell
""".split())

_TOKEN_RE = re.compile(r"\\[A-Za-z]+|\\.|\d|[A-Za-z]|\s+|.", re.S)
_EQUIV = [(re.compile(r"\\[dt]frac"), r"\\frac"), (re.compile(r"\\left|\\right"), ""),
          (re.compile(r"\\[,;:! ]|\s+"), ""), (re.compile(r"\\le\b"), r"\\leq"), (re.compile(r"\\ge\b"), r"\\geq")]


@dataclass
class Reading:
    latex: str
    kind: str                     # equation | expression | prose | answer
    confidence: float
    alternatives: list = field(default_factory=list)   # [{start, end, options: [{latex, p}]}]
    seconds: float = 0.0


def _norm(s: str) -> str:
    for rx, rep in _EQUIV:
        s = rx.sub(rep, s)
    return s


def _clean(text: str) -> tuple[str, int]:
    """Strip delimiters the model may add anyway. Returns (latex, offset of latex in text)."""
    t = text.split("\n", 1)[0] if text.strip() else text
    lead = len(t) - len(t.lstrip())
    t = t.strip()
    for a, b in (("```latex", "```"), ("```", "```"), ("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if t.startswith(a) and t.endswith(b) and len(t) >= len(a) + len(b):
            inner = t[len(a):len(t) - len(b)]
            lead += len(a) + (len(inner) - len(inner.lstrip()))
            t = inner.strip()
            break
    return t, lead


def kind_of(latex: str) -> str:
    s = latex.strip()
    if "\\boxed" in s or re.match(r"(?i)^\s*(\\text\{\s*)?ans\b", s):
        return "answer"
    bare = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    words = re.findall(r"[A-Za-z]{3,}", re.sub(r"\\[A-Za-z]+", " ", bare))
    if s.startswith("\\text{") and s.endswith("}") and s.count("\\text{") == 1:
        return "prose"
    if len(words) >= 3 and not re.search(r"[=+\-*/^_<>]", bare):
        return "prose"
    return "equation" if re.search(r"(?<![<>!])=|\\approx|<|>|\\leq|\\geq", s) else "expression"


def _balanced(s: str) -> bool:
    d = 0
    for ch in re.sub(r"\\[{}]", "", s):
        d += ch == "{"
        d -= ch == "}"
        if d < 0:
            return False
    return d == 0


def _cmds_ok(s: str) -> bool:
    return all(c in KNOWN_CMDS for c in re.findall(r"\\([A-Za-z]+)", s)) and "\\ " not in s


def _spans(latex: str) -> list[tuple[int, int]]:
    out, i = [], 0
    for m in _TOKEN_RE.finditer(latex):
        out.append((m.start(), m.end()))
        i = m.end()
    return out


def analyse(text: str, logprobs: list | None, *, unsure: float = 0.9, min_alt: float = 0.03, max_opts: int = 3):
    """(latex, confidence, alternatives) from the raw response and its per-token logprobs."""
    latex, off = _clean(text)
    if not logprobs:
        return latex, (0.75 if latex else 0.0), []
    # character offsets of each generated token in `text`
    pos, toks = 0, []
    for lp in logprobs:
        tok = lp.get("token", "")
        toks.append((pos, pos + len(tok), lp))
        pos += len(tok)
    lspans = _spans(latex)
    conf = 1.0
    regions: dict[tuple[int, int], dict] = {}
    for a, b, lp in toks:
        a2, b2 = a - off, b - off
        if b2 <= 0 or a2 >= len(latex) or not lp.get("token", "").strip():
            continue
        chosen = lp.get("token", "")
        p_chosen = math.exp(lp.get("logprob", 0.0))
        alts = [(t.get("token", ""), math.exp(t.get("logprob", -99))) for t in lp.get("top_logprobs") or []]
        # region = whole LaTeX tokens overlapping this generated token
        rs = min((s for s, e in lspans if e > a2), default=max(a2, 0))
        re_ = max((e for s, e in lspans if s < b2), default=min(b2, len(latex)))
        rs, re_ = max(rs, 0), min(re_, len(latex))
        region = latex[rs:re_]
        head = latex[rs:max(a2, rs)]
        tail = latex[min(b2, re_):re_]
        p_same = p_chosen
        opts = []
        for alt, p in alts:
            if alt == chosen:
                continue
            t2 = tail
            if re.search(r"\\[A-Za-z]*$", head + chosen) and t2[:1].isalpha():
                t2 = re.sub(r"^[A-Za-z]+", "", t2)   # chosen token was the start of a command
            repl = head + alt + t2
            if _norm(repl) == _norm(region):
                p_same += p                          # same math, e.g. a space or \dfrac
                continue
            new = latex[:rs] + repl + latex[re_:]
            if p >= min_alt and alt.strip() and _balanced(new) and _cmds_ok(repl) and "$" not in alt:
                opts.append({"latex": repl, "p": round(p, 3)})
        conf = min(conf, min(1.0, p_same))
        if opts and p_chosen < unsure:
            key = (rs, re_)
            prev = regions.get(key)
            if prev is None or prev["_p"] > p_chosen:
                regions[key] = {"start": rs, "end": re_, "options": opts[:max_opts], "_p": p_chosen}
    alts = []
    for k in sorted(regions):
        r = regions[k]
        r.pop("_p")
        alts.append(r)
    return latex, conf, alts


def png_bytes(img) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("could not encode line image")
    return buf.tobytes()


class Transcriber:
    def __init__(self, client: OllamaClient, model: str = DEFAULT_MODEL, keep_alive: str = "30m"):
        self.client, self.model, self.keep_alive = client, model, keep_alive

    def read(self, image_png: bytes, context: list[str] | None = None, symbols: list[str] | None = None) -> Reading:
        t0 = time.perf_counter()
        parts = []
        if context:
            parts.append("Earlier lines on this page (context only, do not output them):\n" +
                         "\n".join(context[-3:]))
        if symbols:
            parts.append("Symbols used in this problem: " + ", ".join(symbols))
        parts.append("Transcribe the handwritten line in the image.")
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "\n\n".join(parts), "images": [base64.b64encode(image_png).decode()]}]
        out = self.client.chat_full(self.model, msgs, options={"temperature": 0, "num_predict": 200, "stop": ["\n"]},
                                    top_logprobs=5, keep_alive=self.keep_alive)
        text = (out.get("message") or {}).get("content", "")
        latex, conf, alts = analyse(text, out.get("logprobs"))
        return Reading(latex, kind_of(latex) if latex else "expression", conf if latex else 0.0, alts,
                       time.perf_counter() - t0)


def apply_alternative(latex: str, start: int, end: int, replacement: str) -> str:
    return latex[:start] + replacement + latex[end:]
