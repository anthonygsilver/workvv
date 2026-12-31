"""Step 3 gate: transcription exact-match rate on photos of the user's handwriting.

  python -m eval.handwriting PHOTO_DIR [--save-crops]

PHOTO_DIR holds photos (jpg/png) and, for each photo, a .txt with the same name: the LaTeX of each
written line, one per line, top to bottom (blank lines in the .txt are skipped). The goal
is an exact-match rate of at least 85% on clean lines.
"""
import argparse
import sys
from pathlib import Path

import cv2

from verifier.capture import still_lines
from verifier.latex import ParseContext, parse_line
from verifier.llm import OllamaClient
from verifier.transcribe import Transcriber, _norm, png_bytes


def same_math(a: str, b: str) -> bool:
    """Looser than exact: both parse and are the same expression tree."""
    try:
        ctx = ParseContext(domain="math")
        pa, pb = parse_line(a, ctx), parse_line(b, ctx)
        return pa.has_math and pb.has_math and [[s.expr for s in c.sides] for c in pa.chains] == \
            [[s.expr for s in c.sides] for c in pb.chains]
    except Exception:
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("photos")
    ap.add_argument("--save-crops", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tr = Transcriber(OllamaClient())
    d = Path(args.photos)
    n = exact = matheq = seg_bad = 0
    secs, low_conf_wrong, low_conf = [], 0, 0
    for img_path in sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        truth_path = img_path.with_suffix(".txt")
        if not truth_path.exists():
            print(f"skip {img_path.name}: no {truth_path.name}")
            continue
        truth = [t.strip() for t in truth_path.read_text(encoding="utf-8").splitlines() if t.strip()]
        lines = still_lines(cv2.imread(str(img_path)))
        if len(lines) != len(truth):
            seg_bad += 1
            print(f"{img_path.name}: found {len(lines)} lines, expected {len(truth)} (segmentation)")
        for i, ((bbox, crop), t) in enumerate(zip(lines, truth)):
            if args.save_crops:
                cv2.imwrite(str(d / f"_{img_path.stem}_L{i + 1}.png"), crop)
            rd = tr.read(png_bytes(crop))
            secs.append(rd.seconds)
            n += 1
            ok = _norm(rd.latex) == _norm(t)
            eq = ok or same_math(rd.latex, t)
            exact += ok
            matheq += eq
            low = rd.confidence < 0.6
            low_conf += low
            low_conf_wrong += low and not eq
            if not ok:
                print(f"{img_path.name} L{i + 1}: read {rd.latex!r}  truth {t!r}"
                      f"  conf {rd.confidence:.2f}{'  (same math)' if eq else ''}")
    if not n:
        print("no photo/.txt pairs found")
        return 2
    secs.sort()
    print(f"\nlines {n}: exact match {exact / n:.0%}, same math {matheq / n:.0%}   (gate: >= ~85% on clean lines)")
    print(f"photos with a line-count mismatch: {seg_bad}")
    print(f"flagged unsure (conf < 0.6): {low_conf}, of which actually wrong: {low_conf_wrong}")
    print(f"read time p50 {secs[len(secs) // 2]:.2f}s  p95 {secs[int(len(secs) * 0.95) - 1 if len(secs) > 1 else 0]:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
