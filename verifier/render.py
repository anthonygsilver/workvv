"""Fixed UI templates. Every string the UI shows is built here, from typed fields only.

Allowed inputs: line numbers, a slip category from a fixed list, dimension labels of the
user's own terms, a symbol name the user wrote, a fixed reason, and the user's own
transcription. Nothing from the reference can be passed in: there is no parameter for it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .slips import SLIP_CATEGORIES

UNPHYSICAL_REASONS = ("negative", "> 1", "> c")


@dataclass(frozen=True)
class Flag:
    line_no: int                 # display number of the flagged line
    kind: str                    # break | units | unphysical | drift | unreadable | answer_ok | answer_bad
    k: int | None = None         # line it doesn't follow from (None -> the givens)
    slip: str | None = None
    dims: tuple | None = None    # (label_a, label_b)
    quantity: str | None = None
    reason: str | None = None
    seq: int = 0                 # creation order (newest first)

    @property
    def gray(self) -> bool:
        return self.kind == "unreadable"


def template(f: Flag) -> str:
    if f.kind == "break":
        src = f"L{f.k}" if f.k is not None else "givens"
        if f.slip:
            assert f.slip in SLIP_CATEGORIES
            return f"doesn't follow from {src} — {f.slip}"
        return f"doesn't follow from {src}"
    if f.kind == "units":
        a, b = f.dims
        return f"units: [{a}] vs [{b}]"
    if f.kind == "unphysical":
        assert f.reason in UNPHYSICAL_REASONS
        return f"unphysical: {f.quantity} {f.reason}"
    if f.kind == "drift":
        return f"self-consistent but drifting since ~L{f.k}"
    if f.kind == "unreadable":
        return f"can't read L{f.line_no}"
    if f.kind == "answer_ok":
        return "answer verified"
    if f.kind == "answer_bad":
        return "answer doesn't match"
    raise ValueError(f.kind)


def flag_text(f: Flag) -> str:
    return f"L{f.line_no}  {template(f)}"


def watch_text(slip: str) -> str:
    assert slip in SLIP_CATEGORIES
    return f"watch: {slip}"


@dataclass
class Transcript:
    line_no: int
    latex: str                   # the user's own line as read (or as corrected by the user)
    confidence: float
    source: str = "model"        # model | user
    alternatives: list = field(default_factory=list)  # [{start, end, options:[{latex, p}]}]


@dataclass
class Readout:
    confidence: float
    gray: bool
    completion: float | None     # None -> "—"
    flags: list                  # list[Flag], newest first, at most 3
    watch: str | None
    transcripts: list            # list[Transcript], reading order
    latest: Transcript | None    # most recently written line

    def flag_lines(self) -> list[str]:
        return [flag_text(f) for f in self.flags]


def bar(conf: float, width: int = 10) -> str:
    n = max(0, min(width, round(conf * width)))
    return "█" * n + "░" * (width - n)


def render_text(r: Readout, *, show_watch: bool = True, show_transcript: bool = True) -> str:
    comp = "—" if r.completion is None else f"{round(r.completion * 100)}%"
    conf_label = f"{r.confidence:.2f}" + (" (gray)" if r.gray else "")
    lines = [f"CONFIDENCE  {bar(r.confidence)}  {conf_label:<12}COMPLETE  {comp}"]
    lines += r.flag_lines()
    if show_watch and r.watch:
        lines.append(r.watch)
    if show_transcript and r.latest is not None:
        t = r.latest
        tag = "  (unsure)" if t.source != "user" and t.confidence < 0.6 else ""
        lines.append(f"read L{t.line_no}: {t.latex}{tag}")
    return "\n".join(lines)
