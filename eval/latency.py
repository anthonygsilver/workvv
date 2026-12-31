"""Step 6 latency pass on synthetic frames (the real camera/handwriting numbers need the user's page).

  python -m eval.latency [--lines 8]

Reports: capture ms/frame (hand in view / clear), line transcription s (warm model), checker ms/line,
and hand-out -> readout for a line that was (a) pre-processed while the hand was in view and
(b) never seen before the hand left.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from synth import Scene  # noqa: E402

from verifier.capture import LineEvent, PageTracker  # noqa: E402
from verifier.engine import Session  # noqa: E402
from verifier.llm import OllamaClient  # noqa: E402
from verifier.model import Problem  # noqa: E402
from verifier.transcribe import Transcriber, png_bytes  # noqa: E402

LINES = ["x^2 - 5x + 6 = 0", "(x - 2)(x - 3) = 0", "x = 2", "y = 3x + 4", "2y = 6x + 8", "y - 4 = 3x",
         "F = m a", "a = F / m"]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", type=int, default=8)
    args = ap.parse_args(argv)
    client = OllamaClient()
    tr = Transcriber(client)
    sess = Session(Problem())
    sc, pt = Scene(), PageTracker()
    for _ in range(3):
        pt.process(sc.frame())
    tr.read(png_bytes(sc.page[:80, :400]))                     # warm the model
    Session(Problem()).upsert_line("warm", "x = 1", (0, 0, 0.0))  # warm the parser, as the app's Reader does

    cap_hand, cap_clear, reads, checks, pre_path, cold_path = [], [], [], [], [], []
    for i, text in enumerate(LINES[:args.lines]):
        b = sc.write(text, 1 + i)
        sc.hand = (b[0] + b[2], b[1] + 20)
        evs = []
        for _ in range(4):
            f = sc.frame()
            t = time.perf_counter()
            evs += pt.process(f)
            cap_hand.append(time.perf_counter() - t)
        if i % 2 == 0:
            # (a) the hand moves on to the next line: this line gets pre-processed while in view
            sc.hand = (60, 90 + 42 * (i + 3))
            for _ in range(9):
                f = sc.frame()
                t = time.perf_counter()
                evs += pt.process(f)
                cap_hand.append(time.perf_counter() - t)
            ready = [e for e in evs if isinstance(e, LineEvent) and e.kind == "ready"]
            for e in ready:
                rd = tr.read(png_bytes(e.image))
                reads.append(rd.seconds)
                t = time.perf_counter()
                sess.upsert_line(e.line_id, rd.latex, e.pos, confidence=rd.confidence, kind_hint=rd.kind)
                checks.append(time.perf_counter() - t)
            # hand leaves: the readout is already current, the snapshot only confirms
            sc.hand = None
            evs2, t_frames = [], 0.0          # time our code takes; frame synthesis is not part of the app
            for _ in range(2):
                f = sc.frame()
                t = time.perf_counter()
                evs2 += pt.process(f)
                dt = time.perf_counter() - t
                cap_clear.append(dt)
                t_frames += dt
            new = [e for e in evs2 if isinstance(e, LineEvent) and e.kind == "ready"]
            pre_path.append(2 / 30 + t_frames if not new else float("nan"))
        else:
            # (b) the hand leaves straight from the line it is writing: nothing was pre-processed
            sc.hand = None
            evs2, t_frames = [], 0.0
            for _ in range(2):
                f = sc.frame()
                t = time.perf_counter()
                evs2 += pt.process(f)
                dt = time.perf_counter() - t
                cap_clear.append(dt)
                t_frames += dt
            new = [e for e in evs2 if isinstance(e, LineEvent) and e.kind == "ready"]
            t_model = 0.0
            for e in new:
                rd = tr.read(png_bytes(e.image))
                reads.append(rd.seconds)
                t = time.perf_counter()
                sess.upsert_line(e.line_id, rd.latex, e.pos, confidence=rd.confidence, kind_hint=rd.kind)
                checks.append(time.perf_counter() - t)
                t_model += rd.seconds + checks[-1]
            if new:
                cold_path.append(2 / 30 + t_frames + t_model)
    ms = lambda xs: f"p50 {1000 * pct(xs, .5):.0f} ms  p95 {1000 * pct(xs, .95):.0f} ms"
    print(f"capture, hand in view:  {ms(cap_hand)}   (budget 33 ms)")
    print(f"capture, page clear:    {ms(cap_clear)}")
    print(f"transcription per line: p50 {pct(reads, .5):.2f} s  p95 {pct(reads, .95):.2f} s  (n={len(reads)})")
    print(f"checker per line:       {ms(checks)}   (target < 100 ms)")
    pre = [x for x in pre_path if x == x]
    if pre:
        print(f"hand out -> readout, line pre-processed: p50 {1000 * statistics.median(pre):.0f} ms  (target <= 300 ms)")
    if cold_path:
        print(f"hand out -> readout, line never seen:    p50 {pct(cold_path, .5):.2f} s  p95 {pct(cold_path, .95):.2f} s"
              "  (target p50 <= 2.5 s, p95 <= 4 s)")


if __name__ == "__main__":
    main()
