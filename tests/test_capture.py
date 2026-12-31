import time

import numpy as np

import cv2

from verifier.capture import (PAGE_ASSUMED, PAGE_FOUND, PREVIEW_W, ExposureControl, LineEvent, PageTracker,
                              TrackerEvent, meter, preview)

from synth import Scene


def _run(tr, scene, n):
    out = []
    for _ in range(n):
        out += tr.process(scene.frame())
    return out


def _ready(evs):
    return [e for e in evs if isinstance(e, LineEvent) and e.kind == "ready"]


def test_baseline_then_lines_with_hand():
    sc, tr = Scene(), PageTracker()
    evs = _run(tr, sc, 3)
    assert any(isinstance(e, TrackerEvent) and e.kind == "baseline" for e in evs)
    assert tr.size is not None and abs(tr.size[1] / tr.size[0] - 1100 / 850) < 0.05

    # write line 1 with the hand on it, then move the hand down to line 2: line 1 is
    # pre-processed while the hand is still in view
    b1 = sc.write("F = m a", 1)
    sc.hand = (b1[0] + b1[2], b1[1] + 20)
    assert not _ready(_run(tr, sc, 4))
    sc.hand = (80, 90 + 42 * 4)
    got = _ready(_run(tr, sc, 9))
    assert len(got) == 1 and got[0].source == "preprocess"
    l1 = got[0].line_id
    crop = got[0].image
    assert crop.min() < 120                                  # strokes are there
    assert (crop.mean(axis=1) < 200).sum() < 0.6 * crop.shape[0]   # no ruled lines across the crop

    # write line 2, pull the hand out for 2 frames: snapshot sends line 2 only
    sc.write("a = F / m", 3)
    sc.hand = (400, 90 + 42 * 3)
    _run(tr, sc, 2)
    sc.hand = None
    got = _ready(_run(tr, sc, 2))
    assert [e.source for e in got] == ["snapshot"] and got[0].line_id != l1

    # nothing new while the page stays clear
    assert not _ready(_run(tr, sc, 4))

    # scribble over line 1 -> deleted
    sc.hand = (300, 300)
    _run(tr, sc, 2)
    sc.scribble(b1)
    sc.hand = None
    evs = _run(tr, sc, 3)
    assert any(e.kind == "deleted" and e.line_id == l1 for e in evs if isinstance(e, LineEvent))


def test_rescan_resends_and_new_problem_freezes():
    sc, tr = Scene(), PageTracker()
    _run(tr, sc, 3)
    sc.write("x^2 + 1 = 5", 2)
    sc.hand = (500, 400)
    _run(tr, sc, 2)
    sc.hand = None
    assert len(_ready(_run(tr, sc, 3))) == 1
    tr.rescan()
    assert len(_ready(_run(tr, sc, 1))) == 1
    tr.new_problem()
    tr.rescan()
    assert not _ready(_run(tr, sc, 3))


def _has(img, bgr):
    return bool((np.abs(img.astype(int) - bgr).max(axis=2) < 25).sum() > 50)


def test_camera_view_outline():
    sc, pt = Scene(), PageTracker()
    for _ in range(3):
        pt.process(sc.frame())
    f = sc.frame()
    img = preview(f, pt.corners)
    assert img.shape[1] == PREVIEW_W and abs(img.shape[0] - PREVIEW_W * f.shape[0] / f.shape[1]) <= 1
    assert _has(img, PAGE_FOUND) and not _has(img, PAGE_ASSUMED)     # page edges found: green
    h, w = f.shape[:2]
    whole = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    img = preview(f, whole)
    assert _has(img, PAGE_ASSUMED) and not _has(img, PAGE_FOUND)     # no edge, whole frame used: amber
    assert not _has(preview(f, None), PAGE_FOUND)                    # nothing tracked yet: no outline


class FakeCap:
    """DirectShow-like: exposure in log2 s; a camera that ignores manual exposure keeps its own."""

    def __init__(self, own, honours=True):
        self.props = {cv2.CAP_PROP_EXPOSURE: -5.0}      # what it reports is stale, as on the user's camera
        self.exp, self.gain, self.honours = float(own), 0.0, honours

    def get(self, p):
        return self.props.get(p, 0.0)

    def set(self, p, v):
        if p != cv2.CAP_PROP_EXPOSURE:
            self.props[p] = v
        if self.honours and p == cv2.CAP_PROP_EXPOSURE:
            self.exp = float(v)
        if self.honours and p == cv2.CAP_PROP_GAIN:
            self.gain = float(v)
        return True


PAGE = np.float32([[150, 60], [329, 60], [329, 209], [150, 209]])


def shot(cap, e_ok):
    """Paper is 220 at exposure e_ok and gain 0, doubling per step, x1.5 at gain 48; desk 1/4; one stroke."""
    g = 220 * 2 ** (cap.exp - e_ok) * (1 + cap.gain / 96)
    img = np.full((270, 480), 0.25 * g)
    img[60:210, 150:330] = g
    img[100:104, 170:300] = 0.2 * g
    return np.repeat(np.clip(img, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def run_exposure(cap, e_ok, corners=PAGE):
    ec = ExposureControl(cap)
    ec.begin()
    for _ in range(200):
        if ec.feed(shot(cap, e_ok), corners):
            return ec
    raise AssertionError("exposure never settled")


def test_meter_reads_the_page_not_the_desk():
    cap = FakeCap(-8)
    white, clipped = meter(shot(cap, -8), PAGE)
    assert 215 <= white <= 225 and clipped == 0


def test_exposure_starts_flicker_safe_and_stays_there_when_fine():
    cap = FakeCap(-5)                     # paper 191 at -7: no reason to go shorter (bands) or longer
    ec = run_exposure(cap, e_ok=-6.8)
    assert ec.state == "locked" and (ec.value, ec.gain) == (-7, 0) and cap.exp == -7
    assert cap.get(cv2.CAP_PROP_AUTOFOCUS) == 0


def test_exposure_goes_below_flicker_floor_only_if_still_clipped():
    cap = FakeCap(-5)                     # blown out at -7 and -8 with no gain; fine at -9
    ec = run_exposure(cap, e_ok=-9)
    assert ec.state == "locked" and (ec.value, ec.gain) == (-9, 0) and cap.exp == -9


def test_exposure_prefers_dim_over_clipped_at_a_band_edge():
    cap = FakeCap(-5)                     # paper 130 at -7 (too dim), 260 at -6 (clipped)
    ec = run_exposure(cap, e_ok=-6.241)
    assert ec.state == "locked" and ec.value == -7 and cap.exp == -7


def test_exposure_uses_gain_when_the_page_is_dim_at_the_longest_exposure():
    cap = FakeCap(-5)                     # paper 110 at -5 with no gain (longer would drop below 30 fps)
    ec = run_exposure(cap, e_ok=-4)
    assert ec.state == "locked" and (ec.value, ec.gain) == (-5, 48) and cap.gain == 48


def test_exposure_hands_back_to_auto_when_ignored():
    cap = FakeCap(-9, honours=False)      # stays at its own exposure whatever we set: paper ~120
    ec = run_exposure(cap, e_ok=-8.126)
    assert ec.state == "auto" and cap.get(cv2.CAP_PROP_AUTO_EXPOSURE) == 0.75


def test_clicked_corners_set_the_page_and_stop_auto_detection():
    from synth import CORNERS
    sc, pt = Scene(), PageTracker()
    clicked = CORNERS[[2, 0, 3, 1]] + 3                       # any click order, a few px off
    pt.set_corners(clicked)
    assert pt.manual and not pt.whole and np.allclose(pt.corners, CORNERS + 3)
    for _ in range(20):
        pt.process(sc.frame())
    assert pt.base is not None and np.allclose(pt.corners, CORNERS + 3)   # auto-detect didn't override
    b = sc.write("F = m a", 1)
    sc.hand = (b[0] + b[2], b[1] + 20)
    for _ in range(3):
        pt.process(sc.frame())
    sc.hand = None
    evs = []
    for _ in range(4):
        evs += pt.process(sc.frame())
    assert [e for e in evs if isinstance(e, LineEvent) and e.kind == "ready"]


def test_rotation_turns_the_page_upright():
    from synth import CORNERS
    pt = PageTracker()
    pt.set_corners(CORNERS)
    w0, h0 = pt.size
    pt.rotate(2)                                              # writer sits at the camera's top edge
    assert pt.manual and np.allclose(pt.corners, CORNERS) and pt.rotation == 2
    to_page = lambda p: cv2.perspectiveTransform(np.float32([[p]]), pt.H)[0, 0]
    assert np.allclose(to_page(CORNERS[2]), (0, 0), atol=1)  # camera bottom-right is the page's top-left
    assert np.allclose(to_page(CORNERS[0]), (w0 - 1, h0 - 1), atol=1)
    pt.rotate(1)                                              # a quarter turn: page width and height swap
    assert pt.size[0] == 1200 and pt.size[1] < h0
    img = preview(Scene().frame(), pt.corners, rotation=pt.rotation)
    assert _has(img, PAGE_FOUND)


def test_whole_frame_switches_to_the_page_when_it_turns_up():
    from synth import CORNERS
    sc, pt = Scene(), PageTracker()
    blank = np.full_like(sc.frame(), 30)                      # dark desk, only a small bright patch: no page
    blank[100:250, 100:300] = 230
    pt.process(blank)
    assert pt.whole and pt.size == (1200, 675)
    for _ in range(60):                                       # re-detection runs every 15 clear frames
        pt.process(sc.frame())
    assert not pt.whole and np.abs(pt.corners - CORNERS).max() < 15
    assert pt.size[1] > pt.size[0]                            # the page's portrait shape, not the frame's


def test_relight_rebases_only_an_empty_page():
    sc, pt = Scene(), PageTracker()
    for _ in range(4):
        pt.process(sc.frame())
    assert pt.base is not None and not pt.lines
    corners = pt.corners
    pt.relight()
    assert pt.base is None and pt.corners is corners          # geometry kept, baseline retaken
    for _ in range(3):
        pt.process(sc.frame())
    assert pt.base is not None
    b = sc.write("F = m a", 1)
    sc.hand = (b[0] + b[2], b[1] + 20)
    for _ in range(3):
        pt.process(sc.frame())
    sc.hand = None
    for _ in range(4):
        pt.process(sc.frame())
    assert pt.lines
    base = pt.base
    pt.relight()
    assert pt.base is base and all(ln.rescan for ln in pt.lines.values())


def test_still_photo_lines():
    from verifier.capture import still_lines
    sc = Scene()
    for r, t in enumerate(["F = m a", "a = F / m", "x^2 + 1 = 5"]):
        sc.write(t, 1 + 2 * r)
    lines = still_lines(sc.frame())
    assert len(lines) == 3
    assert [b[1] for b, _ in lines] == sorted(b[1] for b, _ in lines)
    assert all(c.min() < 120 for _, c in lines)


def test_frame_budget():
    sc, tr = Scene(), PageTracker()
    _run(tr, sc, 3)
    for r in range(6):
        sc.write("v = v_0 + a t", r + 1)
    sc.hand = (300, 600)
    frames = [sc.frame() for _ in range(30)]
    t = time.perf_counter()
    for f in frames:
        tr.process(f)
    per = (time.perf_counter() - t) / len(frames)
    assert per < 0.033, f"{per * 1000:.1f} ms per frame"
