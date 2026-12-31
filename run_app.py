"""Entry point for the packaged app (PyInstaller) and `python run_app.py`."""
import multiprocessing
import os
import traceback
from pathlib import Path


def _crash_log(exc: BaseException) -> None:
    d = Path(os.environ.get("WV_DATA_DIR") or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "WorkVerifier")
    d.mkdir(parents=True, exist_ok=True)
    (d / "crash.log").write_text("".join(traceback.format_exception(exc)), encoding="utf-8")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    # before anything imports cv2: without it Media Foundation takes ~50 s to deliver the first frame
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
    try:
        from verifier.app import main
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as e:
        _crash_log(e)
        raise
