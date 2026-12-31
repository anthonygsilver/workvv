"""Step-2 evaluation: localwiki matching, stored-answer parsing, and (if a local model server is
running) LLM reference accuracy against stored textbook answers.

  python -m eval.reference_eval            # matcher + answer parsing (no model needed)
  python -m eval.reference_eval --llm 40   # + LLM solver on 40 exercises (needs Ollama)

Prints aggregate numbers only. Never prints answers.
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import time

from verifier.answers import flatten_latex, numbers_in, parse_answer
from verifier.library import Library

INVENTED = [
    "A 2.0 kg block is pushed across a floor with a 10 N horizontal force. The coefficient of kinetic friction is 0.20. Find the block's acceleration.",
    "A car starts at 4.0 m/s and accelerates at 2.0 m/s^2 for 3.0 s. How far does it go?",
    "A 12 V battery is connected across 4.0 ohm and 2.0 ohm resistors in series. Find the power dissipated.",
    "Heat 0.50 kg of water by 20 K. How much heat is needed? The specific heat is 4186 J/(kg K).",
    "A ball is launched at 20 m/s at 30 degrees above the horizontal. Find its range.",
    "Solve 3x + 5 = 20 for x.",
    "Differentiate x^3 cos x.",
    "A 0.25 kg mass on a spring of constant 40 N/m oscillates. Find its period.",
    "A 1500 kg car rounds a curve of radius 45 m at 18 m/s. Find the required centripetal force.",
    "Find the electric field 0.30 m from a point charge of 4.0 microcoulombs.",
]


def retype(problem: str, rng: random.Random) -> str:
    """Simulate a user typing the problem: plain text, lowercase, hyphens dropped, ~15% of words omitted."""
    t = flatten_latex(problem).lower()
    t = re.sub(r"(\d)-([a-z])", r"\1 \2", t)
    out = []
    for w in t.split():
        if re.fullmatch(r"[a-z]{3,}[,.?]?", w) and rng.random() < 0.15:
            continue  # drop some plain words; keep every number and symbol
        out.append(w)
    return " ".join(out)


def perturb_number(problem: str, rng: random.Random) -> str | None:
    nums = list(re.finditer(r"(?<![\w.])(\d+\.\d+|\d{2,})(?![\w.])", problem))
    if not nums:
        return None
    m = rng.choice(nums)
    s = m.group(1)
    if "." in s:
        dec = len(s.split(".")[1])
        new = f"{float(s) * 1.2:.{dec}f}"
        if float(new) == float(s):
            new = f"{float(s) + 10 ** -dec:.{dec}f}"
    else:
        new = str(int(int(s) * 1.2) + 1)
    if re.search(r"_\{?\s*$", problem[:m.start(1)]):
        return None  # a subscript label (S_{22}), not a quantity
    return problem[:m.start(1)] + new + problem[m.end(1):]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--llm", type=int, default=0, help="also run the LLM solver on this many exercises")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--solver", default=None, help="model for the reference solve (default: same as setup)")
    ap.add_argument("--num-ctx", type=int, default=None)
    ap.add_argument("--num-predict", type=int, default=None, help="cap on generated tokens per sample")
    ap.add_argument("--limit", type=int, default=None, help="only the first K of the --llm sample")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(args.seed)
    lib = Library()
    if not lib.available():
        print("no localwiki export in data/localwiki — run `localwiki-cli library export ...` first")
        return 2
    lib.ensure_index()
    ids = lib.all_ids()
    exs = [lib.by_id(i) for i in ids]

    # ---- stored-answer parsing coverage (physics, where units matter)
    phys = [e for e in exs if e.book_id.startswith("physics")]
    with_q = with_unit = single = 0
    for e in phys:
        qs = [q for p in parse_answer(e.answer_text) for q in p.quantities]
        with_q += bool(qs)
        with_unit += any(q.unit for q in qs)
        single += len(qs) == 1
    print(f"answer parsing (physics, {len(phys)} solved): ≥1 quantity {with_q / len(phys):.0%}, "
          f"with unit {with_unit / len(phys):.0%}, exactly one quantity {single / len(phys):.0%}")

    # ---- matching
    pool = [e for e in exs if numbers_in(e.problem) and any(p.quantities for p in parse_answer(e.answer_text))]
    sample = rng.sample(pool, min(args.n, len(pool)))
    stats = {"verbatim": [0, 0], "retyped": [0, 0], "perturbed_conf": [0, 0], "invented_conf": [0, 0]}
    t0 = time.time()
    from verifier.library import _same_problem

    def hit(m, e):  # a verbatim duplicate of the same exercise (with the same answers) counts as correct
        return bool(m and (m.exercise.id == e.id or _same_problem(m.exercise, e)))
    for e in sample:
        m = lib.best(e.problem)
        stats["verbatim"][0] += hit(m, e)
        stats["verbatim"][1] += 1
        m = lib.best(retype(e.problem, rng))
        stats["retyped"][0] += hit(m, e)
        stats["retyped"][1] += 1
        p = perturb_number(e.problem, rng)
        if p:
            m = lib.best(p)
            stats["perturbed_conf"][0] += bool(m)
            stats["perturbed_conf"][1] += 1
    for t in INVENTED:
        stats["invented_conf"][0] += bool(lib.best(t))
        stats["invented_conf"][1] += 1
    per = (time.time() - t0) / max(1, 3 * len(sample) + len(INVENTED)) * 1000
    print(f"matching on {len(sample)} solved exercises with numbers ({per:.1f} ms/query):")
    print(f"  verbatim  -> confident & correct  {stats['verbatim'][0] / stats['verbatim'][1]:.1%}")
    print(f"  retyped   -> confident & correct  {stats['retyped'][0] / stats['retyped'][1]:.1%}")
    print(f"  one number changed -> confident (must be 0)  {stats['perturbed_conf'][0]} of {stats['perturbed_conf'][1]}")
    print(f"  invented problems  -> confident (must be 0)  {stats['invented_conf'][0]} of {stats['invented_conf'][1]}")

    if args.llm:
        return _llm_eval(lib, phys, args.llm, rng, args.solver, args.num_ctx, args.num_predict, args.limit)
    return 0


def _llm_eval(lib: Library, phys: list, n: int, rng: random.Random, solver=None, num_ctx=None,
              num_predict=None, limit=None) -> int:
    from verifier.engine import Session
    from verifier.llm import DEFAULT_MODEL, OllamaClient
    from verifier.reference import ReferenceBuilder, _close_written
    from verifier.setup import extract

    client = OllamaClient()
    if not client.available():
        print("LLM eval skipped: no local model server on 127.0.0.1:11434")
        return 0
    pool = []
    for e in phys:
        qs = [q for p in parse_answer(e.answer_text) for q in p.quantities if q.unit]
        if len(qs) == 1 and len(e.problem) < 500 and "(b)" not in e.problem:
            pool.append((e, qs[0]))
    sample = rng.sample(pool, min(n, len(pool)))
    if limit:
        sample = sample[:limit]
    solver = solver or DEFAULT_MODEL
    ok = consensus = built = extracted = truncated = 0
    cons_ok = 0
    secs = []
    for e, q in sample:
        try:
            draft = extract(e.problem, client, DEFAULT_MODEL)
        except Exception:
            continue
        extracted += 1
        sess = Session(draft.problem)
        b = ReferenceBuilder(client, None, model=solver, num_ctx=num_ctx,   # library off: the model on its own
                             num_predict=num_predict)
        t = time.time()
        ref = b.build(sess)
        secs.append(time.time() - t)
        truncated += b.truncated
        if ref is None:
            print(f"  [{len(secs)}/{len(sample)}] {secs[-1]:.0f}s no reference", file=sys.stderr, flush=True)
            continue
        print(f"  [{len(secs)}/{len(sample)}] {secs[-1]:.0f}s {ref.trust} "
              f"{'right' if ref.final_value is not None and _close_written(q, ref.final_value) else 'wrong'}",
              file=sys.stderr, flush=True)
        built += 1
        consensus += ref.trust == "consensus"
        good = ref.final_value is not None and _close_written(q, ref.final_value)
        ok += good
        cons_ok += good and ref.trust == "consensus"
    print(f"LLM reference on {len(sample)} single-answer physics exercises (setup {DEFAULT_MODEL}, solver {solver}):")
    print(f"  setup extracted {extracted}, reference built {built}, consensus {consensus} ({cons_ok} of them right)")
    print(f"  final matches stored answer: {ok} of {len(sample)} ({ok / max(1, len(sample)):.0%})")
    print(f"  samples cut off at the token limit: {truncated}")
    if secs:
        secs.sort()
        print(f"  build time p50 {secs[len(secs) // 2]:.1f}s  p95 {secs[int(len(secs) * 0.95) - 1]:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
