"""Synthetic webcam frames for capture tests: a ruled page on a desk, script 'handwriting', a hand."""
from __future__ import annotations

import cv2
import numpy as np

FRAME = (1080, 1920)
PAGE = (1100, 850)          # page canvas h, w
CORNERS = np.float32([[560, 50], [1320, 70], [1312, 1040], [546, 1026]])  # TL TR BR BL in the frame
INK = (140, 50, 25)         # dark blue pen (BGR)
SKIN = (125, 165, 225)


class Scene:
    def __init__(self, ruled: bool = True, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.page = np.full((*PAGE, 3), 238, np.uint8)
        if ruled:
            for y in range(90, PAGE[0], 42):
                cv2.line(self.page, (0, y), (PAGE[1], y), (235, 205, 175), 1)
        self.H = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [PAGE[1] - 1, 0], [PAGE[1] - 1, PAGE[0] - 1], [0, PAGE[0] - 1]]), CORNERS)
        self.hand = None    # (x, y) of the pen tip in page coords

    def write(self, text: str, row: int, x: int = 60) -> tuple:
        y = 90 + 42 * row - 8
        cv2.putText(self.page, text, (x, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.1, INK, 2, cv2.LINE_AA)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.1, 2)
        return (x, y - h, w, h)

    def scribble(self, bbox) -> None:
        x, y, w, h = bbox
        for i in range(0, w, 5):
            cv2.line(self.page, (x + i, y - 4), (x + i + 9, y + h + 6), INK, 3)
            cv2.line(self.page, (x + i + 9, y - 4), (x + i, y + h + 6), INK, 3)

    def frame(self) -> np.ndarray:
        f = np.empty((*FRAME, 3), np.uint8)
        f[:] = (70, 105, 145)                        # desk
        yy = np.linspace(0.85, 1.05, FRAME[1], dtype=np.float32)[None, :, None]
        warped = cv2.warpPerspective(self.page, self.H, (FRAME[1], FRAME[0]), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full(PAGE, 255, np.uint8), self.H, (FRAME[1], FRAME[0])) > 0
        f[mask] = warped[mask]
        f = np.clip(f.astype(np.float32) * yy, 0, 255).astype(np.uint8)   # lighting gradient
        if self.hand is not None:
            px, py = self.hand
            tip = cv2.perspectiveTransform(np.float32([[[px, py]]]), self.H)[0, 0]
            tx, ty = int(tip[0]), int(tip[1])
            cv2.line(f, (tx, ty), (tx + 60, ty + 70), (30, 30, 30), 7)            # pen
            cv2.ellipse(f, (tx + 110, ty + 130), (85, 60), 35, 0, 360, SKIN, -1)  # hand
            cv2.line(f, (tx + 150, ty + 160), (tx + 420, FRAME[0] + 50), SKIN, 120)  # arm
        noise = self.rng.normal(0, 2.0, f.shape).astype(np.float32)
        return np.clip(f.astype(np.float32) + noise, 0, 255).astype(np.uint8)
