"""What the window shows, as plain data.

Built only from a Readout (fixed flag templates + the user's own transcriptions) and the fixed
status strings below. There is no parameter through which reference content could arrive.
"""
from __future__ import annotations

from .engine import READ_THRESHOLD
from .render import Readout, flag_text

STATUS = {
    "setup": "press N to set up a problem",
    "preparing": "preparing",
    "no_camera": "camera: not found",
    "no_page": "no page in view",
    "no_server": "model server: not running",
    "no_model": "model not installed",
    "paused": "paused",
    "reading": "reading…",
}

FLAG_TONE = {"break": "bad", "units": "bad", "unphysical": "bad", "answer_bad": "bad", "drift": "warn",
             "unreadable": "gray", "answer_ok": "good"}


def payload(ro: Readout | None, *, show_watch: bool = True, show_strip: bool = True,
            status: tuple | list = ()) -> dict:
    out = {"status": [STATUS[s] for s in status if s in STATUS], "strip": show_strip}
    if ro is None:
        out.update(conf=None, gray=True, comp="—", flags=[], watch=None, transcripts={}, latest=None)
        return out
    out.update(
        conf=round(float(ro.confidence), 2),
        gray=bool(ro.gray),
        comp="—" if ro.completion is None else f"{round(ro.completion * 100)}%",
        flags=[{"text": flag_text(f), "line": f.line_no, "tone": FLAG_TONE.get(f.kind, "bad")} for f in ro.flags],
        watch=ro.watch if show_watch else None,
        transcripts={str(t.line_no): {"latex": t.latex, "user": t.source == "user",
                                      "unsure": t.source != "user" and t.confidence < READ_THRESHOLD,
                                      "alts": [{"start": a["start"], "end": a["end"],
                                                "options": [{"latex": o["latex"]} for o in a["options"]]}
                                               for a in (t.alternatives or [])]}
                     for t in ro.transcripts},
        latest=ro.latest.line_no if ro.latest is not None else None,
    )
    return out
