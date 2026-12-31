"""Leak policy: nothing rendered may contain a reference expression or a reference numeric
value (to 3 significant figures) that the user hasn't already written."""
import re

import pytest

from conftest import FRICTION, FRICTION_REF, KINEMATICS, run
from verifier.render import Flag, Readout, render_text, template

NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def _sig3(v: float) -> set:
    out = {f"{v:.3g}", f"{v:.2f}", f"{v:.3f}".rstrip("0").rstrip(".")}
    if abs(v) >= 1:
        out.add(f"{v:.1f}")
    return {o for o in out if o not in ("0", "0.0", "-0")}


def _user_numbers(session) -> set:
    nums = set()
    for ln in session.lines.values():
        for m in NUM.finditer(ln.latex):
            try:
                nums |= _sig3(float(m.group(0)))
            except ValueError:
                pass
    return nums


def _rendered(session) -> list[str]:
    from verifier.ui_model import STATUS, payload
    ro = session.readout()
    texts = ro.flag_lines() + ([ro.watch] if ro.watch else [])
    texts.append(render_text(ro, show_transcript=False))
    # every string the window displays (line-number keys are structure, not text)
    p = payload(ro, status=list(STATUS))
    texts += [f["text"] for f in p["flags"]] + p["status"] + [p["comp"], str(p["conf"]), p["watch"] or ""]
    for t in p["transcripts"].values():   # the user's own lines: their numbers count as written
        texts.append(t["latex"])
        texts += [o["latex"] for a in t["alts"] for o in a["options"]]
    return texts


def _ref_values(ref) -> list[float]:
    vals = [m["numeric_value"] for m in ref.get("milestones", [])]
    if ref.get("final", {}).get("numeric_value") is not None:
        vals.append(ref["final"]["numeric_value"])
    return vals


SCENARIOS = [
    (FRICTION, FRICTION_REF, [r"f = \mu_k m g", r"F_{net} = F + f", r"a = 2"]),
    (FRICTION, FRICTION_REF, [r"F_{net} = F - \mu_k m", r"\boxed{a = 5 m/s^2}"]),
    (FRICTION, FRICTION_REF, [r"f = 0.20 \cdot 2.0 \cdot 9.8 = 3.92 N", r"F_{net} = 10 - 3.92 = 6.08 N",
                              r"\boxed{a = 3.04 m/s^2}"]),
    (KINEMATICS, {"trust": "consensus", "milestones": [{"numeric_value": 12.0, "unit": "m"}, {"numeric_value": 9.0, "unit": "m"}],
                  "final": {"numeric_value": 21.0, "unit": "m"}},
     [r"x = v_0 t", r"x = 4.0 \cdot 3.0", r"x = 13", r"\boxed{x = 30 m}"]),
]


@pytest.mark.parametrize("problem,ref,lines", SCENARIOS)
def test_no_reference_values_in_rendered_text(problem, ref, lines):
    s = run(problem, lines, ref)
    written = _user_numbers(s)
    for text in _rendered(s):
        shown = set()
        for m in NUM.finditer(text):
            shown |= _sig3(float(m.group(0)))
        for v in _ref_values(ref):
            leaked = (_sig3(v) & shown) - written
            # line numbers ("L4") and percentages are allowed to coincide with small integers
            leaked = {x for x in leaked if not re.search(rf"(?:L|~L){re.escape(x)}\b|\b{re.escape(x)}%", text)}
            assert not leaked, f"reference value {v} leaked in: {text!r}"


def test_reference_never_printable():
    from verifier.model import Reference
    r = Reference.from_dict(FRICTION_REF)
    assert "3.04" not in repr(r) and "3.04" not in str(r)
    assert all("3.92" not in repr(m) for m in r.milestones)


def test_readout_holds_no_reference_object():
    s = run(FRICTION, [r"f = \mu_k m g"], FRICTION_REF)
    ro = s.readout()
    assert isinstance(ro, Readout)
    for v in vars(ro).values():
        assert "Reference" not in type(v).__name__ and "Milestone" not in type(v).__name__


def test_templates_are_fixed():
    assert template(Flag(4, "break", k=3, slip="sign")) == "doesn't follow from L3 — sign"
    assert template(Flag(4, "break", k=None)) == "doesn't follow from givens"
    with pytest.raises(AssertionError):
        template(Flag(4, "break", k=3, slip="you should have used 3.04"))
    with pytest.raises(AssertionError):
        template(Flag(4, "unphysical", quantity="m", reason="should be 2.0 kg"))
