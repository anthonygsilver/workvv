import pytest

from verifier.engine import Session
from verifier.model import Problem, Reference


def run(problem: dict, lines: list, reference: dict | None = None, **kw):
    s = Session(Problem.from_dict(problem), Reference.from_dict(reference) if reference else None, **kw)
    for i, l in enumerate(lines):
        if isinstance(l, tuple):  # (latex, confidence)
            s.upsert_line(f"l{i}", l[0], (0, 0, float(i)), confidence=l[1])
        else:
            s.upsert_line(f"l{i}", l, (0, 0, float(i)))
    return s


def verdicts(s):
    return [r.verdict for r in s.results]


def breaks(s):
    return [(r.no, r.slip) for r in s.results if r.verdict == "break" and not r.repaired]


FRICTION = {
    "statement": "A 2.0 kg block is pushed with 10 N across a floor (mu_k = 0.20). Find its acceleration.",
    "domain": "mechanics", "target": "a",
    "givens": [{"symbol": "m", "value": "2.0", "unit": "kg"}, {"symbol": "F", "value": "10", "unit": "N"},
               {"symbol": "\\mu_k", "value": "0.20"}],
}
FRICTION_REF = {"trust": "consensus",
                "milestones": [{"name": "friction", "numeric_value": 3.92, "unit": "N"},
                               {"name": "net force", "numeric_value": 6.08, "unit": "N"}],
                "final": {"numeric_value": 3.04, "unit": "m/s^2"}}

KINEMATICS = {
    "statement": "A car starts at 4.0 m/s and accelerates at 2.0 m/s^2 for 3.0 s. How far does it go?",
    "domain": "mechanics", "target": "x",
    "givens": [{"symbol": "v_0", "value": "4.0", "unit": "m/s"}, {"symbol": "a", "value": "2.0", "unit": "m/s^2"},
               {"symbol": "t", "value": "3.0", "unit": "s"}],
}


@pytest.fixture
def friction():
    return FRICTION, FRICTION_REF
