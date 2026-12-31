"""Seeded-error evaluation for the checker core (build step 1).

Correct worked solutions get exactly one injected mistake per variant, by plain-text edits on
the LaTeX (independent of the slip-diagnosis code). Lines are fed one at a time, as in live
use, and we record when a break is first flagged.

Metrics: catch rate per slip category (flagged at the mistaken line), category accuracy,
first-detection offset, and the false-flag rate on the clean solutions.

  python -m eval.seeded            # summary table
  python -m eval.seeded --verbose  # every variant
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict

from verifier.engine import Session
from verifier.model import Problem

SOLUTIONS = [
    ("friction", {"statement": "2.0 kg block, 10 N push, mu_k 0.20", "domain": "mechanics",
                  "givens": [{"symbol": "m", "value": "2.0", "unit": "kg"}, {"symbol": "F", "value": "10", "unit": "N"},
                             {"symbol": "\\mu_k", "value": "0.20"}]},
     [r"f = \mu_k m g", r"f = 0.20 \cdot 2.0 \cdot 9.81 = 3.92 N", r"F_{net} = F - f = 10 - 3.92 = 6.08 N",
      r"a = \frac{F_{net}}{m} = \frac{6.08}{2.0} = 3.04 m/s^2"]),
    ("kinematics", {"statement": "x after 3.0 s from 4.0 m/s at 2.0 m/s^2", "domain": "mechanics",
                    "givens": [{"symbol": "v_0", "value": "4.0", "unit": "m/s"}, {"symbol": "a", "value": "2.0", "unit": "m/s^2"},
                               {"symbol": "t", "value": "3.0", "unit": "s"}]},
     [r"x = v_0 t + \frac{1}{2} a t^2", r"x = 4.0 \cdot 3.0 + \frac{1}{2} \cdot 2.0 \cdot 3.0^2", r"x = 12 + 9 = 21 m"]),
    ("energy", {"statement": "drop from 2.0 m", "domain": "mechanics",
                "givens": [{"symbol": "h", "value": "2.0", "unit": "m"}, {"symbol": "m", "value": None, "unit": "kg"}]},
     [r"m g h = \frac{1}{2} m v^2", r"v^2 = 2 g h", r"v^2 = 2 \cdot 9.81 \cdot 2.0 = 39.24", r"v = \sqrt{39.24} = 6.26 m/s"]),
    ("linear", {"statement": "solve 3x + 5 = 20", "domain": "algebra", "relations": ["3x + 5 = 20"]},
     [r"3x + 5 = 20", r"3x = 20 - 5", r"3x = 15", r"x = 5"]),
    ("quadratic", {"statement": "solve x^2 - 5x + 6 = 0", "domain": "algebra", "relations": ["x^2 - 5x + 6 = 0"]},
     [r"x^2 - 5x + 6 = 0", r"(x - 2)(x - 3) = 0", r"x = 2, 3"]),
    ("product_rule", {"statement": "differentiate x^3 cos x", "domain": "calculus", "start": r"\frac{d}{dx}(x^3\cos x)"},
     [r"\frac{d}{dx}(x^3\cos x) = 3x^2\cos x + x^3 \cdot (-\sin x)", r"= 3x^2\cos x - x^3\sin x"]),
    ("circuit", {"statement": "12 V across 4.0 and 2.0 ohm in series", "domain": "em",
                 "givens": [{"symbol": "V", "value": "12", "unit": "V"}, {"symbol": "R_1", "value": "4.0", "unit": "ohm"},
                            {"symbol": "R_2", "value": "2.0", "unit": "ohm"}]},
     [r"R = R_1 + R_2 = 4.0 + 2.0 = 6.0", r"I = \frac{V}{R} = \frac{12}{6.0} = 2.0 A", r"P = I^2 R = 2.0^2 \cdot 6.0 = 24 W"]),
    ("projectile", {"statement": "launch at 20 m/s, 30 degrees", "domain": "mechanics",
                    "givens": [{"symbol": "v_0", "value": "20", "unit": "m/s"}, {"symbol": "\\theta", "value": "30", "unit": "deg"}]},
     [r"v_x = v_0 \cos\theta = 20 \cos 30^\circ = 17.3 m/s", r"v_y = v_0 \sin\theta = 20 \sin 30^\circ = 10 m/s",
      r"T = \frac{2 v_y}{g} = \frac{2 \cdot 10}{9.81} = 2.04 s", r"R = v_x T = 17.3 \cdot 2.04 = 35.3 m"]),
    ("simplify", {"statement": "simplify (x+2)^2 - (x-2)^2", "domain": "algebra", "start": "(x+2)^2 - (x-2)^2"},
     [r"(x+2)^2 - (x-2)^2", r"= x^2 + 4x + 4 - (x^2 - 4x + 4)", r"= x^2 + 4x + 4 - x^2 + 4x - 4", r"= 8x"]),
    ("heat", {"statement": "heat 0.50 kg water by 20 K", "domain": "thermo",
              "givens": [{"symbol": "m", "value": "0.50", "unit": "kg"}, {"symbol": "c", "value": "4186", "unit": "J/(kg*K)"},
                         {"symbol": "\\Delta T", "value": "20", "unit": "K"}]},
     [r"Q = m c \Delta T", r"Q = 0.50 \cdot 4186 \cdot 20 = 41860 J"]),
]


# --------------------------------------------------------------------------- text mutators
def _last_side_span(line: str) -> tuple[int, int]:
    i = line.rfind("=")
    return (i + 1, len(line)) if i >= 0 else (0, len(line))


_LONE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)(\s*(?:[A-Za-z/^{}\d\\]+)?)\s*$")


def m_sign(line):
    a, b = _last_side_span(line)
    side = line[a:b]
    m = re.search(r"(?<=\S)\s([+-])\s", side)
    if m:
        flip = "-" if m.group(1) == "+" else "+"
        return line[:a] + side[:m.start(1)] + flip + side[m.end(1):]
    lm = _LONE.match(side)
    if lm and float(lm.group(1)) != 0:
        return line[:a] + " -" + side.lstrip()
    return None


def m_factor(line):
    a, b = _last_side_span(line)
    side = line[a:b]
    if "," in side:
        return None
    if r"\frac{1}{2}" in side:
        return line[:a] + re.sub(r"\\frac\{1\}\{2\}\s*(?:\\cdot\s*)?", "", side, count=1)
    lm = _LONE.match(side)
    if lm:
        v = float(lm.group(1)) * 2
        return line[:a] + " " + (f"{v:g}" if "." not in lm.group(1) else f"{v:.{len(lm.group(1).split('.')[1])}f}") + lm.group(2)
    return line[:a] + r" 2 \cdot (" + side.strip() + ")"


def _split_terms(side: str):
    depth, cuts = 0, []
    for i, ch in enumerate(side):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch in "+-" and depth == 0 and i > 0 and side[:i].strip():
            cuts.append(i)
    parts, prev = [], 0
    for c in cuts:
        parts.append(side[prev:c])
        prev = c
    parts.append(side[prev:])
    return parts


def m_dropped(line):
    a, b = _last_side_span(line)
    terms = _split_terms(line[a:b])
    if len(terms) < 2:
        return None
    drop = len(terms) - 1
    rest = "".join(t for i, t in enumerate(terms) if i != drop)
    return line[:a] + rest


def m_trig(line):
    a, b = _last_side_span(line)
    side = line[a:b]
    if r"\sin" in side:
        return line[:a] + side.replace(r"\sin", r"\cos", 1)
    if r"\cos" in side:
        return line[:a] + side.replace(r"\cos", r"\sin", 1)
    return None


def m_exponent(line):
    a, b = _last_side_span(line)
    side = line[a:b]
    m = re.search(r"\^(\{?)(\d)(\}?)", side)
    if m and re.search(r"\d\s*[A-Za-z]+/[A-Za-z]+$", side[:m.start()]):
        m = None  # exponent of a unit (m/s^2), not of the math
    if m:
        n = int(m.group(2))
        return line[:a] + side[:m.start()] + f"^{m.group(1)}{n + 1}{m.group(3)}" + side[m.end():]
    return None


def m_arith(line):
    a, b = _last_side_span(line)
    side = line[a:b]
    lm = _LONE.match(side)
    if not lm or "=" not in line[:a - 1] and not re.search(r"[\\+*/^-]", line[:a]):
        return None
    num = lm.group(1)
    digits = [i for i, ch in enumerate(num) if ch.isdigit() and ch != "0"]
    if not digits:
        return None
    i = digits[0]
    new = num[:i] + str((int(num[i]) + 2) % 10 or 1) + num[i + 1:]
    return line[:a] + " " + new + lm.group(2)


def m_units(line):
    a, b = _last_side_span(line)
    side = line[a:b]
    lm = _LONE.match(side)
    if not lm or not lm.group(2).strip():
        return None
    v = float(lm.group(1)) * 100
    return line[:a] + " " + (f"{v:.0f}" if v >= 1 else f"{v:g}") + lm.group(2)


MUTATORS = {"sign": m_sign, "factor": m_factor, "dropped term": m_dropped, "trig swap": m_trig,
            "exponent": m_exponent, "arithmetic": m_arith, "units conversion": m_units}


# --------------------------------------------------------------------------- runner
def feed(problem, lines):
    """Feed lines one at a time. Returns per-line (open break lines with slips) after each line."""
    s = Session(Problem.from_dict(problem))
    timeline = []
    for i, l in enumerate(lines):
        s.upsert_line(f"l{i}", l, (0, 0, float(i)))
        timeline.append([(r.no, r.slip) for r in s.results if r.verdict == "break" and not r.repaired])
        timeline[-1] += [(r.no, "units!") for r in s.results if r.units is not None]
    return s, timeline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # false flags on clean work
    clean_lines = clean_flags = 0
    for name, prob, lines in SOLUTIONS:
        s, tl = feed(prob, lines)
        flagged = {no for no, _ in tl[-1]}
        flagged |= {r.no for r in s.results if r.unphysical}
        clean_lines += len(lines)
        clean_flags += len(flagged)
        if flagged or args.verbose:
            print(f"[clean] {name}: flagged lines {sorted(flagged)}")

    stats = defaultdict(lambda: {"n": 0, "at_line": 0, "later": 0, "missed": 0, "cat_ok": 0, "cat_none": 0,
                                 "cat_wrong": 0, "units_flag": 0})
    for name, prob, lines in SOLUTIONS:
        for cat, mut in MUTATORS.items():
            if cat == "units conversion" and prob.get("domain") in ("algebra", "calculus"):
                continue
            for i, line in enumerate(lines):
                new = mut(line)
                if new is None or new.strip() == line.strip():
                    continue
                variant = lines[:i] + [new] + lines[i + 1:]
                _, tl = feed(prob, variant)
                st = stats[cat]
                st["n"] += 1
                at = [slip for no, slip in tl[i] if no == i + 1]
                first = next((j for j in range(i, len(tl)) if tl[j]), None)
                if at:
                    st["at_line"] += 1
                    slip = at[0]
                    if slip == "units!":
                        st["units_flag"] += 1
                    elif slip == cat:
                        st["cat_ok"] += 1
                    elif slip is None:
                        st["cat_none"] += 1
                    else:
                        st["cat_wrong"] += 1
                elif first is not None:
                    st["later"] += 1
                else:
                    st["missed"] += 1
                if args.verbose:
                    print(f"  {name:12} L{i + 1} {cat:16} -> {at or ('later' if first is not None else 'MISSED')}   {new}")

    print()
    print(f"{'category':18}{'n':>4}{'caught@line':>13}{'later':>7}{'missed':>8}{'cat ok':>8}{'no cat':>8}"
          f"{'wrong cat':>10}{'units flag':>11}")
    tot = defaultdict(int)

    def row(label, st):
        n = max(st["n"], 1)
        caught = max(st["at_line"], 1)
        print(f"{label:18}{st['n']:>4}{st['at_line'] / n:>12.0%} {st['later']:>6}{st['missed']:>8}"
              f"{st['cat_ok'] / caught:>8.0%}{st['cat_none'] / caught:>8.0%}{st['cat_wrong'] / caught:>10.0%}"
              f"{st['units_flag'] / caught:>11.0%}")
    for cat in MUTATORS:
        st = stats[cat]
        for k, v in st.items():
            tot[k] += v
        row(cat, st)
    row("ALL", tot)
    print(f"\nfalse flags on clean work: {clean_flags} of {clean_lines} lines ({clean_flags / max(clean_lines, 1):.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
