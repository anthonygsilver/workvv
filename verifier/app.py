"""Work Verifier window (build step 5): camera -> capture -> transcription -> checker -> readout.

  python -m verifier.app            (or WorkVerifier.exe)

Environment: WV_CAMERA (index, or a video file for testing), WV_MODEL (transcription/setup model),
WV_SOLVER (reference-solve model), WV_DATA_DIR, WV_LOCALWIKI_EXPORT.
Network: only the local Ollama server; the web view blocks every non-local request.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # Media Foundation opens in ~1 s, not ~10
import cv2
from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineUrlRequestInterceptor
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import numpy as np

from .capture import ExposureControl, LineEvent, PageTracker, TrackerEvent, preview
from .engine import Session
from .library import Library
from .llm import DEFAULT_MODEL, OllamaClient
from .log import SessionLog
from .model import Given, Problem
from .reference import ReferenceBuilder
from .setup import DOMAINS
from .transcribe import Transcriber, apply_alternative, png_bytes
from .ui_model import payload

ASSETS = Path(__file__).resolve().with_name("assets")
SOLVER = os.environ.get("WV_SOLVER", DEFAULT_MODEL)
PREVIEW_FPS = 8   # camera view refresh while it is open; capture itself runs at the camera's rate


def data_dir() -> Path:
    d = Path(os.environ.get("WV_DATA_DIR") or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "WorkVerifier")
    d.mkdir(parents=True, exist_ok=True)
    return d


def library_dir() -> Path | None:
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else None
    for c in (os.environ.get("WV_LOCALWIKI_EXPORT"), exe_dir and exe_dir / "data" / "localwiki",
              Path(__file__).resolve().parent.parent / "data" / "localwiki"):
        if c and (Path(c) / "manifest.json").exists():
            return Path(c)
    return None


def ensure_server(client: OllamaClient) -> bool:
    """Start the local Ollama server if it is installed but not running."""
    if client.available():
        return True
    exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if not exe.exists():
        return False
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    try:
        subprocess.Popen([str(exe), "serve"], creationflags=flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    for _ in range(40):
        time.sleep(0.25)
        if client.available():
            return True
    return False


class LocalOnly(QWebEngineUrlRequestInterceptor):
    def interceptRequest(self, info):
        if info.requestUrl().scheme() not in ("file", "qrc", "data", "blob"):
            info.block(True)


# --------------------------------------------------------------------------- workers
def load_settings() -> dict:
    try:
        return json.loads((data_dir() / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(**kw) -> None:
    s = load_settings()
    s.update(kw)
    try:
        (data_dir() / "settings.json").write_text(json.dumps(s), encoding="utf-8")
    except OSError:
        pass


def cam_log(msg: str) -> None:
    """Camera facts (resolution, exposure steps) for diagnosing a real setup; numbers only."""
    try:
        with open(data_dir() / "camera.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    except OSError:
        pass


class Camera(threading.Thread):
    def __init__(self, ctrl: "Controller", source):
        super().__init__(daemon=True)
        self.ctrl, self.source = ctrl, source
        self.stop = threading.Event()
        self.last_frame = None
        self.fps = 0.0
        self.size = None                 # (w, h) actually delivered
        self.live = False
        self.exposure: ExposureControl | None = None
        self._meter_req = threading.Event()
        self._metered_for = None

    def remeter(self):
        self._meter_req.set()

    def _page_moved(self, corners) -> bool:
        """Re-meter when the page is first found or moves a lot (not on detection jitter)."""
        if corners is None:
            return False
        old = self._metered_for
        if old is None:
            return True
        diag = float(np.linalg.norm(corners[2] - corners[0])) or 1.0
        return float(np.abs(corners - old).max()) > 0.05 * diag

    @staticmethod
    def open_live(index: int):
        """Media Foundation first: on the user's webcam DirectShow can't get MJPEG, so 1080p arrives as raw
        YUY2 at 5 fps, while Media Foundation gives 1080p at 30. DirectShow only if MSMF won't open."""
        for api in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
            cap = cv2.VideoCapture(index, api)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            cap.set(cv2.CAP_PROP_FPS, 30)
            ok, _ = cap.read()
            if ok:
                return cap
            cap.release()
        return None

    def run(self):
        src = self.source
        if isinstance(src, str) and not src.isdigit():
            cap = cv2.VideoCapture(src)
            live = False
        else:
            cap = self.open_live(int(src))
            live = True
        self.live = live
        if cap is None or not cap.isOpened():
            self.ctrl.camera_state.emit("no_camera")
            return
        if live:
            self.exposure = ExposureControl(cap)
        self.ctrl.camera_state.emit("ok")
        settle_at, fails, n, t0 = time.time() + 3.0, 0, 0, time.time()
        while not self.stop.is_set():
            ok, frame = cap.read()
            if not ok:
                if not live:   # test video: loop it
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                fails += 1
                if fails > 60:
                    self.ctrl.camera_state.emit("no_camera")
                    break
                continue
            fails = 0
            if not live:
                time.sleep(1 / 30)
            self.last_frame = frame
            if self.size is None:
                self.size = (frame.shape[1], frame.shape[0])
                cam_log(f"camera {self.source}: {self.size[0]}x{self.size[1]} "
                        f"(asked 1920x1080), backend {cap.getBackendName() if live else 'file'}")
            ec = self.exposure
            if ec is not None and time.time() > settle_at:
                corners = self.ctrl.tracker.corners
                try:
                    if ec.state != "adjusting" and (self._meter_req.is_set() or self._page_moved(corners)):
                        self._meter_req.clear()
                        self._metered_for = corners
                        ec.begin()
                        cam_log(f"exposure: adjusting from {ec.value} gain {ec.gain}" if ec.state == "adjusting"
                                else "exposure: camera refused manual exposure, staying on auto")
                    elif ec.feed(frame, corners):
                        cam_log(f"exposure: {ec.state} at {ec.value} gain {ec.gain}")
                        with self.ctrl.tracker_lock:
                            self.ctrl.tracker.relight()
                except cv2.error:
                    self.exposure = None
            with self.ctrl.tracker_lock:
                evs = self.ctrl.tracker.process(frame)
            if evs:
                self.ctrl.capture_events.emit(evs)
            n += 1
            if n % 30 == 0:
                self.fps = 30 / max(1e-6, time.time() - t0)
                t0 = time.time()
        cap.release()


class Reader(threading.Thread):
    """Transcribes line crops in arrival order; a newer crop of the same line replaces a queued one."""

    def __init__(self, ctrl: "Controller"):
        super().__init__(daemon=True)
        self.ctrl = ctrl
        self.cv = threading.Condition()
        self.pending: dict[str, LineEvent] = {}
        self.busy = False

    def submit(self, ev: LineEvent):
        with self.cv:
            self.pending.pop(ev.line_id, None)
            self.pending[ev.line_id] = ev
            self.cv.notify()

    def idle(self) -> bool:
        with self.cv:
            return not self.pending and not self.busy

    def run(self):
        try:    # the LaTeX parser builds itself on first use (~190 ms); do it before the first real line
            Session(Problem()).upsert_line("warm", "x = 1", (0, 0, 0.0))
        except Exception:
            pass
        while True:
            with self.cv:
                while not self.pending:
                    self.cv.wait()
                lid = next(iter(self.pending))
                ev = self.pending.pop(lid)
                self.busy = True
            try:
                self.ctrl.read_line(ev)
            except Exception:
                c = self.ctrl.client
                self.ctrl.server_state.emit(
                    "no_server" if not c.available() else
                    "no_model" if self.ctrl.transcriber.model not in c.models() else "ok")
            finally:
                with self.cv:
                    self.busy = False


# --------------------------------------------------------------------------- bridge + controller
class Bridge(QObject):
    def __init__(self, ctrl):
        super().__init__()
        self.ctrl = ctrl

    @Slot()
    def ready(self):
        self.ctrl.view_ready()

    @Slot(int, int, int, str)
    def pick(self, line_no, start, end, latex):
        self.ctrl.pick(line_no, start, end, latex)

    @Slot(int)
    def select(self, line_no):
        self.ctrl.selected = line_no or None

    @Slot()
    def toggle_camera(self):
        self.ctrl.toggle_camera()

    @Slot(float, float)
    def corner(self, fx, fy):
        self.ctrl.add_corner(fx, fy)


class Controller(QObject):
    capture_events = Signal(object)
    camera_state = Signal(str)
    server_state = Signal(str)
    readout_changed = Signal()
    run_main = Signal(object)

    def __init__(self, window: "Window"):
        super().__init__()
        self.win = window
        self.client = OllamaClient()
        self.transcriber = Transcriber(self.client)
        lib = library_dir()
        self.library = Library(lib) if lib else None
        self.tracker = PageTracker()
        st = load_settings()
        self.tracker.rotation = int(st.get("rotation", 0)) % 4   # how the camera sits vs the writer
        if st.get("corners") and len(st["corners"]) == 4:        # clicked last time; click again if moved
            self.tracker.set_corners(np.array(st["corners"], np.float32))
        self.tracker_lock = threading.RLock()
        self.flags = {"camera": "starting", "server": "ok", "paused": False}
        self.show_watch = True
        self.show_strip = True
        self.show_cam = False
        self.clicks: list[tuple[float, float]] = []   # page corners clicked so far in the camera view
        self._cam_timer = QTimer(self)
        self._cam_timer.timeout.connect(self.push_frame)
        self.selected = None
        self.crops: dict[str, object] = {}
        self.session = Session(Problem())   # checks run even before a problem is set up
        self.log = SessionLog(self.session)
        self.has_problem = False
        self._ready = False
        self._logged = None
        self.capture_events.connect(self.on_capture)
        self.camera_state.connect(self.on_camera_state)
        self.server_state.connect(self.on_server_state)
        self.readout_changed.connect(self.push)
        self.run_main.connect(lambda fn: fn())
        self.reader = Reader(self)
        self.reader.start()
        self.camera = Camera(self, os.environ.get("WV_CAMERA", "0"))
        self.camera.start()
        threading.Thread(target=self._check_server, daemon=True).start()

    # ------------------------------------------------------------------ status
    def _check_server(self):
        if not ensure_server(self.client):
            self.server_state.emit("no_server")
            return
        have = self.client.models()
        self.server_state.emit("ok" if self.transcriber.model in have else "no_model")

    def on_camera_state(self, s):
        self.flags["camera"] = s
        self.push()

    def on_server_state(self, s):
        self.flags["server"] = s
        self.push()

    def status(self) -> list:
        st = []
        if self.flags["camera"] == "no_camera":
            st.append("no_camera")
        elif self.flags["camera"] == "ok" and self.tracker.H is None:
            st.append("no_page")
        if self.flags["server"] in ("no_server", "no_model"):
            st.append(self.flags["server"])
        if self.flags["paused"]:
            st.append("paused")
        if self.session.reference_state == "preparing":
            st.append("preparing")
        if not self.has_problem:
            st.append("setup")
        if not self.reader.idle():
            st.append("reading")
        return st

    # ------------------------------------------------------------------ view
    def view_ready(self):
        self._ready = True
        self.push()

    def push(self):
        if not self._ready:
            return
        ro = self.session.readout()
        data = payload(ro, show_watch=self.show_watch, show_strip=self.show_strip, status=self.status())
        data["cam"] = self.show_cam
        data["cam_info"] = self.camera_info() if self.show_cam else ""
        self.win.view.page().runJavaScript(f"update({json.dumps(data)})")
        if ro is not self._logged:
            self._logged = ro
            try:
                self.log.update()
            except Exception:
                pass

    # ------------------------------------------------------------------ capture -> reader -> session
    def on_capture(self, evs):
        for ev in evs:
            if isinstance(ev, TrackerEvent):
                dbg = os.environ.get("WV_DEBUG_DIR")
                if dbg and ev.image is not None:
                    Path(dbg).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(Path(dbg) / f"{time.strftime('%H%M%S')}-{ev.kind}.jpg"), ev.image)
                continue
            if ev.kind == "ready":
                if ev.source != "rescan":
                    self.session.ink_changed(ev.line_id)
                self.reader.submit(ev)
            elif ev.kind == "deleted":
                self.session.delete_line(ev.line_id)
            elif ev.kind == "diagram":
                self.session.upsert_line(ev.line_id, "", ev.pos, confidence=1.0, kind_hint="diagram")
        self.push()

    def read_line(self, ev: LineEvent):
        sess = self.session
        with sess._lock:
            lines = sorted((l for l in sess.lines.values() if not l.deleted and l.pos < ev.pos), key=lambda l: l.pos)
            ctx = [l.latex for l in lines if l.latex][-3:]
        syms = [g.symbol for g in sess.problem.givens if g.symbol]
        rd = self.transcriber.read(png_bytes(ev.image), ctx, syms)
        self.crops[ev.line_id] = ev.image
        dbg = os.environ.get("WV_DEBUG_DIR")   # development: keep every crop sent for reading, and its read
        if dbg:
            try:
                Path(dbg).mkdir(parents=True, exist_ok=True)
                stem = f"{time.strftime('%H%M%S')}-{ev.line_id}-{ev.source}"
                cv2.imwrite(str(Path(dbg) / f"{stem}.png"), ev.image)
                with open(Path(dbg) / "reads.tsv", "a", encoding="utf-8") as f:
                    f.write(f"{stem}\t{ev.bbox}\t{rd.confidence:.2f}\t{rd.latex}\n")
            except OSError:
                pass
        if sess is self.session:
            sess.upsert_line(ev.line_id, rd.latex, ev.pos, confidence=rd.confidence, kind_hint=rd.kind,
                             alternatives=rd.alternatives)
        self.readout_changed.emit()

    def _line_id(self, line_no: int) -> str | None:
        for r in self.session.results:
            if r.no == line_no:
                return r.line.id
        return None

    def pick(self, line_no, start, end, latex):
        lid = self._line_id(line_no)
        if lid is None:
            return
        before = self.session.lines[lid].latex
        after = apply_alternative(before, start, end, latex)
        self.session.correct_line(lid, after)
        crop_path = self._save_correction(lid, before, after)
        try:
            self.log.correction(lid, before, after, crop_path)
        except Exception:
            pass
        self.push()

    def _save_correction(self, lid, before, after) -> str | None:
        img = self.crops.get(lid)
        if img is None:
            return None
        d = data_dir() / "corpus"
        d.mkdir(exist_ok=True)
        stem = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{lid}"
        cv2.imwrite(str(stem) + ".png", img)
        Path(str(stem) + ".json").write_text(json.dumps({"read": before, "corrected": after}), encoding="utf-8")
        return str(stem) + ".png"

    # ------------------------------------------------------------------ hotkeys
    def new_problem(self):
        dlg = SetupDialog(self, self.win)
        if dlg.exec() != QDialog.Accepted or dlg.problem is None:
            return
        with self.tracker_lock:
            self.tracker.new_problem()
        try:
            self.log.close()
        except Exception:
            pass
        self.session = Session(dlg.problem)
        self.log = SessionLog(self.session)
        self.has_problem = True
        self.crops.clear()
        self._start_reference(self.session)
        self.push()

    def _start_reference(self, sess):
        client = self.client if self.flags["server"] == "ok" else None
        if client is None and self.library is None:
            return
        sess.set_reference(None, state="preparing")

        def wait_for_reads():   # transcription has priority over the background solve
            t = time.time()
            while not self.reader.idle() and time.time() - t < 30:
                time.sleep(0.2)

        b = ReferenceBuilder(client, self.library, model=SOLVER, unload_after=SOLVER != self.transcriber.model,
                             num_ctx=16384 if SOLVER != self.transcriber.model else None, before_call=wait_for_reads)

        def run():
            try:
                ref = b.build(sess)
            except Exception:
                ref = None
            sess.set_reference(ref)
            self.readout_changed.emit()
        threading.Thread(target=run, daemon=True).start()

    def rescan(self):
        with self.tracker_lock:
            self.tracker.rescan()
        self.camera.remeter()
        self.push()

    def pause(self):
        with self.tracker_lock:
            self.tracker.paused = not self.tracker.paused
            self.flags["paused"] = self.tracker.paused
        self.push()

    def ignore(self):
        no = self.selected or (self.session.readout().latest.line_no if self.session.readout().latest else None)
        lid = self._line_id(no) if no else None
        if lid:
            self.session.ignore_line(lid, not self.session.lines[lid].ignored)
            self.push()

    def toggle_watch(self):
        self.show_watch = not self.show_watch
        self.push()

    def toggle_strip(self):
        self.show_strip = not self.show_strip
        self.push()

    def camera_info(self) -> str:
        """Fixed template: what the camera actually delivers, so a bad setup is visible at a glance."""
        cam = self.camera
        if cam.size is None:
            return ""
        ec = cam.exposure
        exp = "test video" if not cam.live else ("exposure auto" if ec is None or ec.state == "auto" else
                                                 "exposure adjusting" if ec.state == "adjusting" else
                                                 "exposure locked")
        info = f"{cam.size[0]}×{cam.size[1]} · {cam.fps:.0f} fps · {exp}"
        if self.clicks:
            return info + f" · corner {len(self.clicks) + 1} of 4"
        if self.tracker.whole and not self.tracker.manual:
            return info + " · page edges not found: click its 4 corners"
        return info

    def add_corner(self, fx: float, fy: float):
        """A click on the camera view, as a fraction of the image. Four make the page outline."""
        size = self.camera.size
        if size is None or not (0 <= fx <= 1 and 0 <= fy <= 1):
            return
        self.clicks.append((fx * (size[0] - 1), fy * (size[1] - 1)))
        if len(self.clicks) == 4:
            with self.tracker_lock:
                self.tracker.set_corners(np.array(self.clicks, np.float32))
                saved = self.tracker.corners.tolist()
            save_settings(corners=saved, corners_size=list(size))
            self.clicks = []
            self.camera.remeter()   # meter on the page now that it is known
        self.push()
        self.push_frame()

    def rotate_page(self):
        """O: turn which side of the page is up (the camera may face the writer from any side). Saved."""
        with self.tracker_lock:
            self.tracker.rotate(1)
            rot = self.tracker.rotation
        save_settings(rotation=rot)
        for lid in [l.id for l in self.session.lines.values() if not l.deleted]:
            self.session.delete_line(lid)    # read the wrong way up; the page is read again upright
        self.push()
        self.push_frame()

    def toggle_camera(self):
        self.show_cam = not self.show_cam
        if self.show_cam:
            self._cam_timer.start(1000 // PREVIEW_FPS)
        else:
            self._cam_timer.stop()
        self.win.fit_camera(self.show_cam, self.camera.last_frame)
        self.push()
        self.push_frame()

    def push_frame(self):
        if self.show_cam and self.camera.exposure is not None and self.camera.exposure.state == "adjusting":
            self.push()   # keep the info line live while the exposure settles
        frame = self.camera.last_frame
        if not (self._ready and self.show_cam) or frame is None:
            return
        ok, jpg = cv2.imencode(".jpg", preview(frame, self.tracker.corners, clicks=self.clicks,
                                               rotation=self.tracker.rotation), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            import base64
            self.win.view.page().runJavaScript(f"camFrame('{base64.b64encode(jpg.tobytes()).decode()}')")

    def read_problem_from_camera(self) -> str:
        frame = self.camera.last_frame
        if frame is None:
            return ""
        with self.tracker_lock:
            page = self.tracker.page_colour(frame)
        img = page if page is not None else frame
        h, w = img.shape[:2]
        if w > 1280:
            img = cv2.resize(img, (1280, int(h * 1280 / w)), interpolation=cv2.INTER_AREA)
        import base64
        msgs = [{"role": "user", "content": "Transcribe the problem statement on this page exactly as written "
                 "(text and math, LaTeX for math). Output only the problem text.",
                 "images": [base64.b64encode(png_bytes(img)).decode()]}]
        return self.client.chat(self.transcriber.model, msgs, temperature=0, num_predict=600).strip()

    def shutdown(self):
        self.camera.stop.set()
        try:
            self.log.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- setup dialog
class SetupDialog(QDialog):
    done_sig = Signal(object)

    def __init__(self, ctrl: Controller, parent=None):
        super().__init__(parent)
        self.ctrl, self.problem = ctrl, None
        self.setWindowTitle("New problem")
        self.resize(560, 520)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Problem text (type or paste, or read it from the camera):"))
        self.text = QPlainTextEdit()
        lay.addWidget(self.text, 2)
        row = QHBoxLayout()
        self.cam_btn = QPushButton("Read from camera")
        self.ext_btn = QPushButton("Extract setup")
        row.addWidget(self.cam_btn)
        row.addWidget(self.ext_btn)
        row.addStretch()
        self.msg = QLabel("")
        row.addWidget(self.msg)
        lay.addLayout(row)
        lay.addWidget(QLabel("Givens (check and edit them; nothing is checked until you confirm):"))
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["symbol (LaTeX)", "value (blank = symbolic)", "unit"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        lay.addWidget(self.table, 2)
        row2 = QHBoxLayout()
        add = QPushButton("+ given")
        rem = QPushButton("− given")
        row2.addWidget(add)
        row2.addWidget(rem)
        row2.addStretch()
        lay.addLayout(row2)
        form = QHBoxLayout()
        form.addWidget(QLabel("target"))
        self.target = QLineEdit()
        form.addWidget(self.target)
        form.addWidget(QLabel("domain"))
        self.domain = QComboBox()
        self.domain.addItems(DOMAINS)
        self.domain.setEditable(True)
        form.addWidget(self.domain)
        lay.addLayout(form)
        btns = QHBoxLayout()
        btns.addStretch()
        cancel = QPushButton("Cancel")
        ok = QPushButton("Confirm")
        ok.setDefault(True)
        btns.addWidget(cancel)
        btns.addWidget(ok)
        lay.addLayout(btns)
        self.relations, self.start = [], None
        add.clicked.connect(lambda: self.table.insertRow(self.table.rowCount()))
        rem.clicked.connect(lambda: self.table.removeRow(max(0, self.table.currentRow())))
        cancel.clicked.connect(self.reject)
        ok.clicked.connect(self.confirm)
        self.cam_btn.clicked.connect(self.from_camera)
        self.ext_btn.clicked.connect(self.extract)
        self.done_sig.connect(lambda fn: fn())

    def _bg(self, work, then):
        def run():
            try:
                res = work()
            except Exception:
                res = None
            self.done_sig.emit(lambda: then(res))
        threading.Thread(target=run, daemon=True).start()

    def from_camera(self):
        self.msg.setText("reading…")
        self.cam_btn.setEnabled(False)

        def then(text):
            self.cam_btn.setEnabled(True)
            self.msg.setText("" if text else "nothing read")
            if text:
                self.text.setPlainText(text)
        self._bg(self.ctrl.read_problem_from_camera, then)

    def extract(self):
        text = self.text.toPlainText().strip()
        if not text:
            return
        self.msg.setText("extracting…")
        self.ext_btn.setEnabled(False)
        from .setup import extract

        def then(draft):
            self.ext_btn.setEnabled(True)
            if draft is None:
                self.msg.setText("model server: not running")
                return
            p = draft.problem
            warn = {}
            for i, m in draft.warnings:
                warn.setdefault(i, []).append(m)
            self.msg.setText(f"{len(draft.warnings)} to check" if draft.warnings else "")
            self.table.setRowCount(0)
            for i, g in enumerate(p.givens):
                self.table.insertRow(i)
                for j, v in enumerate((g.symbol, "" if g.value is None else str(g.value), g.unit or "")):
                    it = QTableWidgetItem(v)
                    if i in warn:
                        it.setToolTip("; ".join(warn[i]))
                        it.setBackground(QColor("#5a4a10"))
                    self.table.setItem(i, j, it)
            self.target.setText(p.target or "")
            self.domain.setCurrentText(p.domain or "math")
            self.relations, self.start = p.relations, p.start
            if p.statement:
                self.text.setPlainText(p.statement)
        self._bg(lambda: extract(text, self.ctrl.client, self.ctrl.transcriber.model), then)

    def confirm(self):
        givens = []
        for r in range(self.table.rowCount()):
            cell = [self.table.item(r, j).text().strip() if self.table.item(r, j) else "" for j in range(3)]
            if cell[0]:
                givens.append(Given(cell[0], cell[1] or None, cell[2] or None))
        self.problem = Problem(self.text.toPlainText().strip(), givens, self.target.text().strip() or None,
                               self.domain.currentText().strip() or "math", self.relations, self.start)
        self.accept()


# --------------------------------------------------------------------------- window
class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Work Verifier")
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.resize(360, 230)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.view = QWebEngineView(self)
        prof = QWebEngineProfile.defaultProfile()
        self._guard = LocalOnly()
        prof.setUrlRequestInterceptor(self._guard)
        lay.addWidget(self.view)
        self.ctrl = Controller(self)
        self.channel = QWebChannel(self.view.page())
        self.bridge = Bridge(self.ctrl)
        self.channel.registerObject("bridge", self.bridge)
        self.view.page().setWebChannel(self.channel)
        self.view.setUrl(QUrl.fromLocalFile(str(ASSETS / "window.html")))
        for key, fn in (("N", self.ctrl.new_problem), ("R", self.ctrl.rescan), ("P", self.ctrl.pause),
                        ("I", self.ctrl.ignore), ("W", self.ctrl.toggle_watch), ("T", self.ctrl.toggle_strip),
                        ("C", self.ctrl.toggle_camera), ("O", self.ctrl.rotate_page), ("Esc", self.showMinimized)):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(fn)
        self._tick = QTimer(self)
        self._tick.timeout.connect(self.ctrl.push)
        self._tick.start(1000)

    def fit_camera(self, open_: bool, frame) -> None:
        """Grow the window by the camera view's height when it opens; give it back when it closes."""
        if open_:
            h, w = frame.shape[:2] if frame is not None else (9, 16)
            self._cam_extra = int(round((self.width() - 20) * h / w)) + 22  # 20 = page padding; gap + info line
            self.resize(self.width(), self.height() + self._cam_extra)
        else:
            self.resize(self.width(), max(120, self.height() - getattr(self, "_cam_extra", 0)))
            self._cam_extra = 0

    def closeEvent(self, e):
        self.ctrl.shutdown()
        super().closeEvent(e)


def main() -> int:
    os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu-compositing")
    app = QApplication(sys.argv)
    app.setApplicationName("Work Verifier")
    w = Window()
    w.show()
    shot = os.environ.get("WV_SCREENSHOT")   # testing: save a screenshot after N seconds and quit
    if shot:
        path, _, secs = shot.partition("@")
        QTimer.singleShot(int(float(secs or 8) * 1000), lambda: (w.grab().save(path), app.quit()))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
