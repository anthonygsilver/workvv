"""Write a synthetic webcam video for smoke-testing the app without a camera (WV_CAMERA=<file>)."""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from synth import Scene  # noqa: E402


def main(out: str, lines=("x^2 - 5x + 6 = 0", "(x - 2)(x - 3) = 0", "x = 2, x = 4")) -> None:
    sc = Scene()
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080))
    for _ in range(30):
        vw.write(sc.frame())
    for i, text in enumerate(lines):
        b = sc.write(text, 1 + 2 * i)
        sc.hand = (b[0] + b[2], b[1] + 20)          # writing: hand on the line
        for _ in range(20):
            vw.write(sc.frame())
        sc.hand = None                               # pull the hand out for a moment
        for _ in range(8):
            vw.write(sc.frame())
    for _ in range(900):                             # then a clear page for 30 s
        vw.write(sc.frame())
    vw.release()


if __name__ == "__main__":
    main(sys.argv[1])
