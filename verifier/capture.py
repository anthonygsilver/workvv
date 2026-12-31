"""Live capture (build step 4): page warp, baseline, ink, hand mask, clean snapshots, lines.

Pure image processing on BGR camera frames: no camera, no Qt, so it runs on synthetic frames
in tests. Call `PageTracker.process(frame)` once per frame; it returns a list of events.

- Page: the largest bright quadrilateral, warped flat to PAGE_W px wide. Re-detected while the
  page is clear of the hand; the warp only changes when the page really moved.
- Ink: pixels darker than the page baseline (illumination-normalized) AND dark in absolute terms,
  which drops printed worksheet content (it is in the baseline) and light ruled/grid lines.
- Hand: skin colour + frame-to-frame motion + large dark blobs (arm, sleeve, shadow), dilated.
- Clean snapshot: >= 2 consecutive hand-free frames -> per-pixel median -> lines whose ink changed.
- Pre-processing: while the hand is in view, a line clear of the hand mask whose ink is the same
  on two passes in a row is sent right away, so the snapshot usually only confirms it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

PAGE_W = 1200          # warped page width in px (height follows the page's aspect)
LOW_W = 240            # low-res page width for the per-frame hand mask
INK_DIFF = 0.14        # ink: at least this much darker than the baseline (ratio of local paper brightness)
INK_ABS = 0.80         # ... and darker than this in absolute terms (drops light rules / grid lines)
HAND_FRAC = 0.002      # hand-mask page fraction below which the page counts as clear
PRE_EVERY = 3          # pre-process every Nth frame while the hand is in view (~10 Hz at 30 fps)
SCRIBBLE_DENSITY = 0.42


@dataclass
class LineEvent:
    kind: str                       # ready | deleted | diagram
    line_id: str
    bbox: tuple                     # x, y, w, h in warped-page px
    image: np.ndarray | None = None  # clean crop (white paper, dark ink) for transcription
    pos: tuple = (0, 0, 0.0)        # (page, column, y) reading order for the engine
    source: str = "snapshot"        # snapshot | preprocess


@dataclass
class TrackerEvent:
    kind: str                       # baseline | new_page
    image: np.ndarray | None = None  # warped colour page (baseline) for camera problem input


@dataclass
class _Line:
    id: str
    bbox: tuple
    sent_sig: np.ndarray | None = None
    prev_sig: np.ndarray | None = None   # signature at the previous pre-processing pass
    frozen: bool = False                 # belongs to an earlier problem: never sent again
    deleted: bool = False
    kind: str = "text"
    rescan: bool = False                 # re-read requested with R: ink did not change


# --------------------------------------------------------------------------- geometry
def order_corners(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, np.float32).reshape(4, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)


def find_page(frame: np.ndarray) -> np.ndarray | None:
    """Corners (TL, TR, BR, BL) of the page in frame coordinates, or None."""
    h, w = frame.shape[:2]
    s = 640.0 / w
    small = cv2.resize(frame, (640, int(round(h * s))), interpolation=cv2.INTER_AREA)
    area_min = 0.12 * small.shape[0] * small.shape[1]
    for th in _paper_masks(small):
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
            if cv2.contourArea(c) < area_min:
                break
            hull = cv2.convexHull(c)
            per, hull_area = cv2.arcLength(hull, True), cv2.contourArea(hull)
            ap = cv2.approxPolyDP(hull, 0.02 * per, True)
            if len(ap) == 4 and cv2.contourArea(ap) >= 0.9 * hull_area:
                return order_corners(ap.reshape(4, 2) / s)
    return None     # not confident (offset stack, dog-ear, glare): the user can click the corners instead


def _paper_masks(small: np.ndarray):
    """Candidate page masks, best first. Paper is bright and colourless; a desk under a lamp can be as
    bright (a global brightness threshold then merges the two) but it is coloured, so the colourless-bright
    mask goes first and the plain brightness threshold is the fallback."""
    k = np.ones((15, 15), np.uint8)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    v = cv2.GaussianBlur(hsv[..., 2], (5, 5), 0)
    vmax = float(np.percentile(v, 99))
    white = ((hsv[..., 1] < 60) & (v > max(90.0, 0.6 * vmax))).astype(np.uint8) * 255
    white = cv2.morphologyEx(cv2.morphologyEx(white, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    yield white
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield cv2.morphologyEx(th, cv2.MORPH_CLOSE, k)


PREVIEW_W = 960
PAGE_FOUND, PAGE_ASSUMED = (90, 200, 60), (40, 170, 230)   # BGR: green outline / amber whole-frame
# (exposure log2 s, gain), darkest first. Exposure is the sensor time: -5 = 1/32 s (still 30 fps),
# -7 = 1/128 s ≈ one 120 Hz flicker period. Shorter than that, LED/mains lighting paints moving dark bands
# across the frame (measured on the user's lamp: 2% at -7, 9% at -8, 16% at -10), so -8/-9 are last resorts
# for a page that is still clipped at -7 with no gain. Brighter than -5 the frame rate would drop, so gain.
RUNGS = [(-9, 0), (-8, 0), (-7, 0), (-6, 0), (-5, 0), (-5, 48), (-5, 96), (-5, 160)]
FLICKER_SAFE = 2             # index of (-7, 0): where metering starts
METER_WAIT = 6               # frames before a new setting shows up in the image
WHITE_LO, WHITE_HI, CLIP_MAX = 150, 248, 0.02


def meter(frame: np.ndarray, corners: np.ndarray | None) -> tuple[float, float]:
    """(paper white level, clipped fraction) measured on the page only; the desk around it doesn't count."""
    h, w = frame.shape[:2]
    s = 320.0 / w
    small = cv2.resize(frame, (320, max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    if corners is not None:
        mask = np.zeros(small.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(np.asarray(corners, np.float32) * s).astype(np.int32), 1)
        vals = small[mask > 0]
    else:
        sh, sw = small.shape
        vals = small[sh // 4:3 * sh // 4, sw // 4:3 * sw // 4].ravel()
    if vals.size < 50:
        vals = small.ravel()
    return float(np.percentile(vals, 97)), float((vals >= 250).mean())


class ExposureControl:
    """Manual exposure and gain set so the paper is bright but not clipped, without flicker bands.

    A webcam's auto exposure meters the whole frame; looking down at a white page on a darker desk it
    blows the page out (the user's camera ran gain 255 and clipped 86% of the page), and faint pencil
    disappears. This walks RUNGS from the flicker-safe one until the page's white level is in
    [WHITE_LO, WHITE_HI) with almost nothing clipped, then holds it and locks focus. If the camera ignores
    the settings it hands control back to auto. Cameras often report stale values through cap.get, so the
    current setting is tracked here, never read back.
    """

    def __init__(self, cap):
        self.cap = cap
        self.state = "auto"          # auto | adjusting | locked
        self.idx: int | None = None

    @property
    def value(self) -> int | None:
        return None if self.idx is None else RUNGS[self.idx][0]

    @property
    def gain(self) -> int | None:
        return None if self.idx is None else RUNGS[self.idx][1]

    def _apply(self) -> bool:
        e, g = RUNGS[self.idx]
        ok = self.cap.set(cv2.CAP_PROP_EXPOSURE, e)
        self.cap.set(cv2.CAP_PROP_GAIN, g)
        return bool(ok)

    def begin(self) -> None:
        if self.idx is None:
            self.idx = FLICKER_SAFE
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)        # let focus settle on the page while exposure adjusts
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        if not self._apply():
            self._auto()
            return
        self.state = "adjusting"
        self._wait, self._prev, self._steps, self._white, self._stuck = METER_WAIT, 0, 0, None, 0

    def feed(self, frame: np.ndarray, corners: np.ndarray | None) -> bool:
        """Call once per frame while adjusting. True on the frame it finishes."""
        if self.state != "adjusting":
            return False
        self._wait -= 1
        if self._wait > 0:
            return False
        white, clipped = meter(frame, corners)
        if self._prev and self._white is not None and self._white < WHITE_HI - 3 and abs(white - self._white) < 4:
            self._stuck += 1
            if self._stuck >= 2:             # two steps changed nothing: the camera ignores manual settings
                self._auto()
                return True
        step = -1 if clipped > CLIP_MAX or white >= WHITE_HI else 1 if white < WHITE_LO else 0
        if step == 0 or self._steps >= 10 or (step == 1 and self._prev == -1) \
                or not 0 <= self.idx + step < len(RUNGS):
            return self._lock()              # in range, or the darker side of a boundary (never clipped)
        self.idx += step
        self._apply()
        if step == -1 and self._prev == 1:   # brightening went into clipping: one back down, and stay
            return self._lock()
        self._prev, self._white, self._steps, self._wait = step, white, self._steps + 1, METER_WAIT
        return False

    def _lock(self) -> bool:
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.state = "locked"
        return True

    def _auto(self) -> None:
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        self.state, self.idx = "auto", None


def preview(frame: np.ndarray, corners: np.ndarray | None, width: int = PREVIEW_W, clicks=(),
            rotation: int = 0) -> np.ndarray:
    """Downscaled camera frame with the tracked page outline, for lining up the page.

    Green: the page edges were found (or clicked). Amber: no edge found, the whole frame is taken as the
    page. The page's top edge (after `rotation` quarter turns) is drawn thick, so which way is up shows.
    `clicks`: corners clicked so far (frame coordinates), drawn as dots until the fourth arrives.
    """
    h, w = frame.shape[:2]
    s = width / w
    img = cv2.resize(frame, (width, max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    for x, y in clicks:
        cv2.circle(img, (int(round(x * s)), int(round(y * s))), 6, PAGE_FOUND, -1, cv2.LINE_AA)
    if corners is not None:
        whole = np.allclose(corners, [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], atol=1)
        pts = np.round(np.asarray(corners, np.float32) * s).astype(np.int32)
        colour = PAGE_ASSUMED if whole else PAGE_FOUND
        cv2.polylines(img, [pts], True, colour, 3 if whole else 2, cv2.LINE_AA)
        k = rotation % 4
        cv2.line(img, tuple(int(v) for v in pts[k]), tuple(int(v) for v in pts[(k + 1) % 4]), colour, 7, cv2.LINE_AA)
    return img


def page_size(corners: np.ndarray) -> tuple[int, int]:
    tl, tr, br, bl = corners
    wd = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    ht = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    return PAGE_W, int(round(PAGE_W * ht / max(wd, 1.0)))


def homography(corners: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)


# --------------------------------------------------------------------------- photometry
def normalize(bgr_or_gray: np.ndarray) -> np.ndarray:
    """Brightness relative to the local paper colour (1.0 = paper). Divides by a heavily blurred,
    max-filtered copy, so lighting gradients and slow lighting changes cancel out."""
    g = bgr_or_gray if bgr_or_gray.ndim == 2 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    h, w = g.shape
    sw, sh = max(8, w // 8), max(8, h // 8)
    bg = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
    bg = cv2.dilate(bg, np.ones((5, 5), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), 2.5)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(g / np.maximum(bg, 1.0), 0.0, 1.5)


def ink_mask(cur: np.ndarray, base: np.ndarray, border: int = 8) -> np.ndarray:
    m = ((base - cur) > INK_DIFF) & (cur < INK_ABS)
    m = m.astype(np.uint8)
    if border:   # desk showing at the page edge after the warp is not ink
        m[:border], m[-border:], m[:, :border], m[:, -border:] = 0, 0, 0, 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = np.where(stats[:, cv2.CC_STAT_AREA] < 10)[0]
    if len(small):
        m[np.isin(lab, small)] = 0
    return m


def clean_crop(cur: np.ndarray, base: np.ndarray, ink: np.ndarray, bbox: tuple, pad: int = 10) -> np.ndarray:
    """White paper, dark strokes: only the user's ink, no rules, no printed content."""
    x, y, w, h = bbox
    H, W = cur.shape
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    dark = np.clip((base[y0:y1, x0:x1] - cur[y0:y1, x0:x1]) * 2.2, 0, 1)
    keep = cv2.dilate(ink[y0:y1, x0:x1], np.ones((3, 3), np.uint8)) > 0
    img = (255 * (1.0 - dark * keep)).astype(np.uint8)
    img = cv2.copyMakeBorder(img, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    if img.shape[0] < 56:
        f = 56.0 / img.shape[0]
        img = cv2.resize(img, (int(img.shape[1] * f), 56), interpolation=cv2.INTER_CUBIC)
    return img


# --------------------------------------------------------------------------- segmentation
def segment(ink: np.ndarray) -> list[tuple]:
    """Text-line boxes (x, y, w, h) from an ink mask, top to bottom."""
    if not ink.any():
        return []
    smear = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 5)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(smear, connectivity=8)
    boxes = [tuple(int(v) for v in stats[i, :4]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 60]
    if not boxes:
        return []
    med_h = float(np.median([b[3] for b in boxes]))

    def vo(a, b):
        return min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])

    def ho(a, b):
        return min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])

    def merge(a, b):
        x0, y0 = min(a[0], b[0]), min(a[1], b[1])
        x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
        return (x0, y0, x1 - x0, y1 - y0)

    changed = True
    while changed:
        changed = False
        boxes.sort(key=lambda b: (b[1], b[0]))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                same_row = vo(a, b) >= 0.45 * min(a[3], b[3])
                gap = max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3])
                barlike = min(a[3], b[3]) <= 0.45 * med_h
                stacked = ho(a, b) >= 0.6 * min(a[2], b[2]) and gap <= 0.3 * med_h and \
                    (barlike or min(a[3], b[3]) <= 0.75 * med_h)
                if same_row or stacked:
                    boxes[i] = merge(a, b)
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    # shrink the smear padding back to the ink
    out = []
    for x, y, w, h in boxes:
        ys, xs = np.nonzero(ink[y:y + h, x:x + w])
        if len(xs) < 40:
            continue
        out.append((x + int(xs.min()), y + int(ys.min()), int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1))
    return sorted(out, key=lambda b: (b[1], b[0]))


def signature(ink: np.ndarray, bbox: tuple) -> np.ndarray:
    x, y, w, h = bbox
    crop = ink[y:y + h, x:x + w].astype(np.float32)
    return cv2.resize(crop, (max(4, w // 4), max(4, h // 4)), interpolation=cv2.INTER_AREA) > 0.15


def same_ink(a: np.ndarray | None, b: np.ndarray | None, iou: float = 0.88) -> bool:
    if a is None or b is None:
        return False
    if a.shape != b.shape:
        if abs(a.shape[0] - b.shape[0]) > 1 or abs(a.shape[1] - b.shape[1]) > 1:
            return False
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        a, b = a[:h, :w], b[:h, :w]
    u = np.logical_or(a, b).sum()
    return u == 0 or np.logical_and(a, b).sum() / u >= iou


def still_lines(bgr: np.ndarray) -> list[tuple[tuple, np.ndarray]]:
    """Lines of a still photo (no blank-page baseline): the paper estimate is a closing of the image,
    which removes thin dark strokes. Returns [(bbox, clean crop)] top to bottom."""
    c = find_page(bgr)
    if c is not None:
        size = page_size(c)
        bgr = cv2.warpPerspective(bgr, homography(c, size), size, flags=cv2.INTER_LINEAR)
    else:
        h, w = bgr.shape[:2]
        bgr = cv2.resize(bgr, (PAGE_W, int(round(h * PAGE_W / w))), interpolation=cv2.INTER_AREA)
    cur = normalize(bgr)
    base = cv2.morphologyEx(cur, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    ink = ink_mask(cur, base)
    return [(b, clean_crop(cur, base, ink, b)) for b in segment(ink)]


# --------------------------------------------------------------------------- tracker
class PageTracker:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.corners = None
        self.size = None
        self.H = None
        self.H_low = None
        self.base = None            # normalized baseline (full res)
        self.base_low = None
        self.skin_base = None
        self.prev_low = None
        self.clear_run: list = []   # warped normalized frames of the current hand-free run
        self.snap_done = False
        self.frame_no = 0
        self.page_no = getattr(self, "page_no", 0)   # ids and page numbers keep counting across resets, so
        self.lines: dict[str, _Line] = {}
        self._next = getattr(self, "_next", 1)       # a new geometry never reuses a line id the session has
        self.paused = False
        self.hand_present = True
        self._pending_detect = 0
        self.manual = False     # corners clicked by the user
        self.whole = False      # no page edge found: the whole frame is the page
        self.rotation = getattr(self, "rotation", 0)   # quarter turns from camera-up to page-up (a setting)

    # ------------------------------------------------------------------ controls
    def rescan(self) -> None:
        """Re-read every line of the current problem on the next clean snapshot."""
        for ln in self.lines.values():
            ln.sent_sig = None
            ln.rescan = True
        self.snap_done = False

    def relight(self) -> None:
        """The camera's exposure changed. Before anything is written, take a fresh baseline (the old one may
        have been blown out); once there are lines, keep the baseline and re-read them all."""
        if self.lines:
            self.rescan()
            return
        self.base = self.base_low = self.skin_base = self.prev_low = None
        self.clear_run.clear()
        self.snap_done = False

    def new_problem(self) -> None:
        """Lines already on the page belong to the previous problem."""
        for ln in self.lines.values():
            ln.frozen = True

    # ------------------------------------------------------------------ per frame
    def process(self, frame: np.ndarray) -> list:
        self.frame_no += 1
        if self.paused:
            return []
        events: list = []
        if self.H is None or ((not self.hand_present or self.whole) and self.frame_no % 15 == 0):
            self._detect(frame, events)   # whole-frame mode keeps looking for the page, hand or not
        if self.H is None:
            return events
        low = cv2.warpPerspective(frame, self.H_low, self._low_size, flags=cv2.INTER_AREA)
        cur_low = normalize(low)
        hand = self._hand(low, cur_low)
        self.prev_low = cur_low
        self.hand_present = bool(hand.mean() > HAND_FRAC)
        if self.hand_present:
            self.clear_run.clear()
            self.snap_done = False
            if self.base is not None and self.frame_no % PRE_EVERY == 0:
                self._preprocess(frame, hand, events)
            return events
        self.clear_run.append(normalize(cv2.warpPerspective(frame, self.H, self.size, flags=cv2.INTER_LINEAR)))
        if len(self.clear_run) > 3:
            self.clear_run.pop(0)
        if len(self.clear_run) >= 2 and not self.snap_done:
            snap = np.median(np.stack(self.clear_run), axis=0) if len(self.clear_run) >= 3 else \
                (self.clear_run[0] + self.clear_run[1]) / 2
            self.snap_done = True
            if self.base is None:
                self._set_baseline(snap, frame, events)
            else:
                self._snapshot(snap, frame, events)
        return events

    # ------------------------------------------------------------------ internals
    def set_corners(self, corners) -> None:
        """The user clicked the page's corners: use them, and stop auto-detection, until new ones come."""
        paused = self.paused
        self.reset()
        self.paused, self.manual = paused, True
        self._set_geometry(order_corners(corners), new_size=True)

    def _detect(self, frame, events) -> None:
        if self.manual:
            return
        c = find_page(frame)
        if c is None:
            if self.H is None:   # no page edge visible: the page fills the frame
                h, w = frame.shape[:2]
                self.whole = True
                self._set_geometry(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32))
            return
        if self.corners is not None:
            diag = float(np.linalg.norm(self.corners[2] - self.corners[0]))
            moved = float(np.abs(c - self.corners).max())
            if moved < 0.015 * diag:
                return
            if moved > 0.25 * diag:
                self._pending_detect += 1
                if self._pending_detect < 3:   # needs 3 detections in a row before re-warping
                    return
        self._pending_detect = 0
        if self.whole:          # the real page turned up: everything so far was in whole-frame geometry
            paused = self.paused
            self.reset()
            self.paused = paused
            self._set_geometry(c, new_size=True)
            return
        self._set_geometry(c)

    def _set_geometry(self, c: np.ndarray, new_size: bool = False) -> None:
        """`c`: page corners in camera order (TL, TR, BR, BL of the frame). The page itself may sit turned
        relative to the camera (the writer facing it from another side): `rotation` quarter turns pick which
        camera corner is the page's top-left, so lines come out upright for reading."""
        self.corners = c
        pc = np.roll(np.asarray(c, np.float32), -(self.rotation % 4), axis=0)
        if self.size is None or new_size:
            self.size = page_size(pc)
        self.H = homography(pc, self.size)
        lw, lh = LOW_W, max(8, int(round(LOW_W * self.size[1] / self.size[0])))
        self._low_size = (lw, lh)
        self.H_low = homography(pc, self._low_size)

    def rotate(self, quarter_turns: int = 1) -> None:
        """Turn which side of the page is up. The page geometry changes, so start over on it (lines
        already read keep their ids; nothing on the page is lost, it is read again upright)."""
        corners, manual, whole, paused = self.corners, self.manual, self.whole, self.paused
        self.rotation = (self.rotation + quarter_turns) % 4
        self.reset()
        self.manual, self.whole, self.paused = manual, whole, paused
        if corners is not None:
            self._set_geometry(corners, new_size=True)

    def _hand(self, low_bgr, cur_low) -> np.ndarray:
        ycc = cv2.cvtColor(low_bgr, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycc, (40, 136, 80), (255, 180, 130)) > 0
        if self.skin_base is not None and self.skin_base.shape == skin.shape:
            skin &= ~self.skin_base
        elif skin.mean() > 0.3:   # no baseline yet and "skin" everywhere: a wooden desk, not a hand
            skin[:] = False
        m = skin
        if self.prev_low is not None and self.prev_low.shape == cur_low.shape:
            motion = np.abs(cur_low - self.prev_low) > 0.12
            if self.base_low is not None and self.base_low.shape == cur_low.shape:
                motion &= np.abs(cur_low - self.base_low) > 0.08   # not the hand *leaving* (page is back to paper)
            m = m | motion
        if self.base_low is not None and self.base_low.shape == cur_low.shape:
            dark = ((self.base_low - cur_low) > 0.22).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
            big = np.where(st[:, cv2.CC_STAT_AREA] > 0.015 * dark.size)[0]   # arm/sleeve, not a scribble
            # the pen and the hand's shadow: dark shapes touching the hand. Under a point lamp they reach far
            # past the dilated hand mask and look exactly like a stroke.
            near = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            touching = np.unique(lab[near & (dark > 0)])
            big = np.union1d(big, touching)
            big = big[big > 0]
            if len(big):
                m = m | np.isin(lab, big)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return m

    def _hand_full(self, hand_low) -> np.ndarray:
        k = max(3, int(0.06 * LOW_W)) | 1
        d = cv2.dilate(hand_low, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return cv2.resize(d, self.size, interpolation=cv2.INTER_NEAREST)

    def _set_baseline(self, snap, frame, events) -> None:
        self.base = snap
        self.base_low = cv2.resize(snap, self._low_size, interpolation=cv2.INTER_AREA)
        low = cv2.warpPerspective(frame, self.H_low, self._low_size, flags=cv2.INTER_AREA)
        ycc = cv2.cvtColor(low, cv2.COLOR_BGR2YCrCb)
        self.skin_base = cv2.inRange(ycc, (40, 136, 80), (255, 180, 130)) > 0
        self.page_no += 1
        colour = cv2.warpPerspective(frame, self.H, self.size, flags=cv2.INTER_LINEAR)
        events.append(TrackerEvent("baseline", colour))

    def _match(self, bbox) -> _Line | None:
        x, y, w, h = bbox
        best, score = None, 0.0
        for ln in self.lines.values():
            if ln.deleted:
                continue
            X, Y, W, Hh = ln.bbox
            v = min(y + h, Y + Hh) - max(y, Y)
            hz = min(x + w, X + W) - max(x, X)
            if v <= 0 or hz <= -40:
                continue
            s = v / min(h, Hh)
            if s >= 0.5 and s > score:
                best, score = ln, s
        return best

    def _line_for(self, bbox) -> _Line:
        ln = self._match(bbox)
        if ln is None:
            ln = _Line(f"c{self._next}", bbox)
            self._next += 1
            self.lines[ln.id] = ln
        return ln

    def _emit(self, ln, bbox, cur, ink, events, source) -> None:
        x, y, w, h = bbox
        dens = ink[y:y + h, x:x + w].mean()
        if ln.sent_sig is not None and dens > SCRIBBLE_DENSITY:
            ln.deleted = True
            events.append(LineEvent("deleted", ln.id, bbox, source=source))
            return
        med_h = np.median([l.bbox[3] for l in self.lines.values()]) if self.lines else h
        if h > 3.0 * max(med_h, 30) and w > 0.15 * self.size[0] and dens < 0.06:
            ln.kind = "diagram"
            ln.sent_sig = signature(ink, bbox)
            events.append(LineEvent("diagram", ln.id, bbox, pos=self._pos(bbox), source=source))
            return
        ln.bbox = bbox
        ln.sent_sig = signature(ink, bbox)
        if ln.rescan:
            source, ln.rescan = "rescan", False
        events.append(LineEvent("ready", ln.id, bbox, clean_crop(cur, self.base, ink, bbox), self._pos(bbox), source))

    def page_colour(self, frame: np.ndarray) -> np.ndarray | None:
        """The warped colour page of a frame (camera problem input)."""
        if self.H is None:
            return None
        return cv2.warpPerspective(frame, self.H, self.size, flags=cv2.INTER_LINEAR)

    def _pos(self, bbox) -> tuple:
        return (self.page_no, 0, (bbox[1] + bbox[3] / 2) / self.size[1])

    def _preprocess(self, frame, hand_low, events) -> None:
        cur = normalize(cv2.warpPerspective(frame, self.H, self.size, flags=cv2.INTER_LINEAR))
        hand = self._hand_full(hand_low)
        ink = ink_mask(cur, self.base)
        ink[hand > 0] = 0
        for bbox in segment(ink):
            x, y, w, h = bbox
            pad = 16
            if hand[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad].any():
                continue
            ln = self._line_for(bbox)
            if ln.frozen or ln.deleted:
                continue
            sig = signature(ink, bbox)
            stable = same_ink(sig, ln.prev_sig, 0.9)
            ln.prev_sig = sig
            if stable and not same_ink(sig, ln.sent_sig):
                self._emit(ln, bbox, cur, ink, events, "preprocess")

    def _snapshot(self, snap, frame, events) -> None:
        # a different page: strokes that were on the baseline are gone. Only thin dark features count; a
        # shadow that was on the page when the baseline was taken leaving is not a page change.
        strokes = (cv2.morphologyEx(self.base, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) - self.base) > 0.15
        lighter = (strokes & ((snap - self.base) > 0.25)).mean()
        if lighter > 0.004 and self.manual:   # clicked corners stay: only the baseline is retaken
            self.lines.clear()
            self._set_baseline(snap, frame, events)
            events.append(TrackerEvent("new_page"))
            return
        if lighter > 0.004:   # ink disappeared: a different page
            self.lines.clear()
            self.base = None
            self.size = None
            self.corners = None
            self.H = None
            self._detect(frame, events)
            if self.H is not None:
                snap = normalize(cv2.warpPerspective(frame, self.H, self.size, flags=cv2.INTER_LINEAR))
                self._set_baseline(snap, frame, events)
            events.append(TrackerEvent("new_page"))
            return
        ink = ink_mask(snap, self.base)
        seen = set()
        for bbox in segment(ink):
            ln = self._line_for(bbox)
            seen.add(ln.id)
            if ln.frozen or ln.deleted:
                continue
            sig = signature(ink, bbox)
            ln.prev_sig = sig
            if not same_ink(sig, ln.sent_sig):
                self._emit(ln, bbox, snap, ink, events, "snapshot")
        for ln in self.lines.values():
            if ln.id not in seen and not ln.deleted and not ln.frozen and ln.sent_sig is not None:
                ln.deleted = True
                events.append(LineEvent("deleted", ln.id, ln.bbox))
