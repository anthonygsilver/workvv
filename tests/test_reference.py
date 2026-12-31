"""Step 2: localwiki matching, stored-answer parsing, LLM reference building (fake client)."""
import json

import pytest

from conftest import FRICTION
from verifier.answers import parse_answer, quantities
from verifier.engine import Session
from verifier.library import Library
from verifier.llm import OllamaClient
from verifier.model import Problem
from verifier.reference import ReferenceBuilder
from verifier.setup import validate


class FakeLLM:
    """Returns canned responses in order (cycling)."""
    def __init__(self, responses):
        self.responses = [json.dumps(r) if isinstance(r, dict) else r for r in responses]
        self.calls = 0

    def chat(self, model, messages, **kw):
        r = self.responses[self.calls % len(self.responses)]
        self.calls += 1
        return r

    def unload(self, model):
        pass


GOOD = {"steps": [{"symbol": "f", "latex": r"\mu_k m g", "unit": "N"},
                  {"symbol": "F_{net}", "latex": "F - f", "unit": "N"}],
        "final": {"latex": r"\frac{F_{net}}{m}", "unit": "m/s^2"}}
WRONG = {"steps": [{"symbol": "f", "latex": r"\mu_k m g", "unit": "N"},
                   {"symbol": "F_{net}", "latex": "F + f", "unit": "N"}],
         "final": {"latex": r"\frac{F_{net}}{m}", "unit": "m/s^2"}}
CORRECT_LINES = [r"f = \mu_k m g", r"f = 0.20 \cdot 2.0 \cdot 9.81 = 3.92 N",
                 r"F_{net} = F - f = 10 - 3.92 = 6.08 N", r"a = \frac{F_{net}}{m} = 3.04 m/s^2",
                 r"\boxed{a = 3.04 m/s^2}"]


def _library(tmp_path, records):
    d = tmp_path / "lw"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"what": "exercises"}), encoding="utf-8")
    with open(d / "train.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(records):
            base = {"id": f"ex{i}", "book_id": "physics-1", "number": f"Exercise {i}", "section": "6.2 Friction",
                    "answer": "", "solution": "", "license": "CC BY"}
            base.update(r)
            f.write(json.dumps(base) + "\n")
    return Library(d)


FRICTION_TEXT = ("A 2.0 kg block is pushed across a floor with a 10 N horizontal force. The coefficient of "
                 "kinetic friction is 0.20. Find the block's acceleration.")
DISTRACTORS = [
    {"problem": "A 5.0 kg crate slides down a 30 degree incline with friction coefficient 0.15. Find its speed after 2.0 s.",
     "solution": "6.3 m/s"},
    {"problem": "A car of mass 1200 kg accelerates from rest to 25 m/s in 8.0 s. What is the net force?",
     "solution": "3750 N"},
]


def _session(prob=FRICTION):
    p = dict(prob)
    p["statement"] = FRICTION_TEXT
    return Session(Problem.from_dict(p))


# --------------------------------------------------------------------------- answers
def test_parse_multipart_answer():
    parts = parse_answer(r"a. 571 W; b. \(1.70 \times {10}^4{ \text{W/m}}^2\); c. \(3.68 \times {10}^3 \text{V/m}\)")
    assert [p.label for p in parts] == ["a", "b", "c"]
    assert abs(parts[0].quantities[0].si - 571) < 1e-9
    q = parts[1].quantities[0]
    assert abs(q.si - 1.7e4) < 1e-6 and q.unit == "W/m^2"
    assert abs(parts[2].quantities[0].si - 3680) < 1e-6


def test_answer_units_convert_to_si():
    (q,) = quantities("12.5 cm")
    assert abs(q.si - 0.125) < 1e-12
    (q,) = quantities(r"\(45.0 \text{°}\text{C}\)")
    assert abs(q.si - 318.15) < 1e-9


def test_quantities_hidden_from_repr():
    (q,) = quantities("3.04 m/s^2")
    assert "3.04" not in repr(q)


# --------------------------------------------------------------------------- library
def test_library_confident_match_requires_same_numbers(tmp_path):
    lib = _library(tmp_path, [{"problem": FRICTION_TEXT, "solution": r"\(3.04 \text{m/s}^2\)"}] + DISTRACTORS)
    m = lib.best(FRICTION_TEXT)
    assert m is not None and m.exercise.id == "ex0"
    typed = "a 2.0 kg block is pushed across a floor with a 10 N horizontal force, coefficient of kinetic friction 0.20. find the acceleration"
    assert lib.best(typed) is not None
    assert lib.best(FRICTION_TEXT.replace("2.0 kg", "3.0 kg")) is None


def test_library_similar_excludes_match(tmp_path):
    lib = _library(tmp_path, [{"problem": FRICTION_TEXT, "solution": r"\(3.04 \text{m/s}^2\)"}] + DISTRACTORS)
    sims = lib.similar(FRICTION_TEXT, k=2, exclude="ex0")
    assert all(e.id != "ex0" for e in sims) and sims


# --------------------------------------------------------------------------- reference builder
def test_consensus_reference_drives_completion():
    s = _session()
    b = ReferenceBuilder(FakeLLM([GOOD]), None)
    ref = b.build(s)
    assert ref.trust == "consensus" and b.report.agreeing == 3 and len(ref.milestones) == 2
    s.set_reference(ref)
    for i, l in enumerate(CORRECT_LINES):
        s.upsert_line(f"l{i}", l, (0, 0, float(i)))
    ro = s.readout()
    assert s.results[-1].answer == "ok" and ro.completion == 1.0


def test_no_mismatch_verdict_against_model_reference():
    s = _session()
    s.set_reference(ReferenceBuilder(FakeLLM([GOOD]), None).build(s))
    s.upsert_line("l0", r"\boxed{a = 6.96 m/s^2}", (0, 0, 0.0))
    assert s.results[0].answer is None            # disagreeing with the model alone: no verdict
    assert not any(f.kind == "answer_bad" for f in s.readout().flags)


def test_disagreeing_samples_are_single_trust():
    b = ReferenceBuilder(FakeLLM([GOOD, WRONG, {"steps": [], "final": {"latex": r"\frac{F}{m}", "unit": "m/s^2"}}]), None,
                         samples=3, max_samples=3)
    ref = b.build(_session())
    assert ref.trust == "single" and b.report.agreeing == 1


def test_majority_wins_and_extra_samples_drawn():
    third = {"steps": [], "final": {"latex": r"\frac{F}{m}", "unit": "m/s^2"}}
    llm = FakeLLM([GOOD, WRONG, third, GOOD, GOOD])   # no majority after 3 draws -> draw up to 5
    b = ReferenceBuilder(llm, None, samples=3, max_samples=5)
    ref = b.build(_session())
    assert llm.calls == 5 and ref.trust == "consensus" and b.report.agreeing == 3
    assert abs(ref.final_value - 6.076 / 2.0) < 1e-3


def test_unknown_symbols_invalidate_a_sample():
    bad = {"steps": [], "final": {"latex": r"\frac{F - \mu m g}{M}", "unit": "m/s^2"}}
    b = ReferenceBuilder(FakeLLM([bad]), None, samples=3, max_samples=3)
    assert b.build(_session()) is None and b.report.valid == 0


def test_model_arithmetic_is_never_used():
    # the model writes a wrong *number*, but only its symbolic steps are evaluated
    sloppy = {"steps": [{"symbol": "f", "latex": r"\mu_k m g", "unit": "N"}],
              "final": {"latex": r"\frac{F - f}{m}", "unit": "m/s^2"}, "numeric": 9.99}
    ref = ReferenceBuilder(FakeLLM([sloppy]), None).build(_session())
    assert abs(ref.final_value - (10 - 0.2 * 2.0 * 9.81) / 2.0) < 1e-9


def test_wiki_answer_is_authoritative(tmp_path):
    lib = _library(tmp_path, [{"problem": FRICTION_TEXT, "solution": r"\(3.04 \text{m/s}^2\)"}] + DISTRACTORS)
    b = ReferenceBuilder(FakeLLM([GOOD]), lib)
    ref = b.build(_session())
    assert ref.trust == "wiki" and b.report.wiki_used and len(ref.milestones) == 2


def test_wiki_disagreement_drops_llm_milestones(tmp_path):
    lib = _library(tmp_path, [{"problem": FRICTION_TEXT, "solution": r"\(3.04 \text{m/s}^2\)"}] + DISTRACTORS)
    ref = ReferenceBuilder(FakeLLM([WRONG]), lib).build(_session())
    assert ref.trust == "wiki" and ref.milestones == []
    assert abs(ref.final_value - 3.04) < 1e-9


def test_wiki_only_without_llm(tmp_path):
    lib = _library(tmp_path, [{"problem": FRICTION_TEXT, "solution": r"\(3.04 \text{m/s}^2\)"}] + DISTRACTORS)
    s = _session()
    ref = ReferenceBuilder(None, lib).build(s)
    assert ref.trust == "wiki"
    s.set_reference(ref)
    s.upsert_line("l0", r"\boxed{a = 3.04 m/s^2}", (0, 0, 0.0))
    assert s.results[0].answer == "ok"
    s.upsert_line("l0", r"\boxed{a = 3.05 m/s^2}", (0, 0, 0.0))
    assert s.results[0].answer == "ok"  # within the textbook answer's own rounding
    s.upsert_line("l0", r"\boxed{a = 3.2 m/s^2}", (0, 0, 0.0))
    assert s.results[0].answer == "bad"


def test_wiki_confirmed_llm_value_is_sharper(tmp_path):
    lib = _library(tmp_path, [{"problem": FRICTION_TEXT, "solution": r"\(3.0 \text{m/s}^2\)"}] + DISTRACTORS)
    s = _session()
    ref = ReferenceBuilder(FakeLLM([GOOD]), lib).build(s)
    assert ref.trust == "wiki" and ref.final_tol == 0.0
    s.set_reference(ref)
    s.upsert_line("l0", r"\boxed{a = 3.04 m/s^2}", (0, 0, 0.0))
    assert s.results[0].answer == "ok"
    s.upsert_line("l0", r"\boxed{a = 2.96 m/s^2}", (0, 0, 0.0))   # inside the book's 2 s.f., still wrong
    assert s.results[0].answer == "bad"


def test_answer_resting_on_a_break_is_not_verified(tmp_path):
    lib = _library(tmp_path, [{"problem": FRICTION_TEXT, "solution": r"\(3.0 \text{m/s}^2\)"}] + DISTRACTORS)
    s = _session()
    s.set_reference(ReferenceBuilder(None, lib).build(s))     # book only: 2 s.f.
    lines = [r"f = \mu_k m g", r"F_{net} = F - f", r"F_{net} = 10 - 2.80", r"a = \frac{F_{net}}{m}", r"\boxed{a = 3.6 m/s^2}"]
    for i, l in enumerate(lines):
        s.upsert_line(f"l{i}", l, (0, 0, float(i)))
    assert [r.no for r in s.results if r.verdict == "break"] == [3]
    assert s.results[-1].via_ecf and s.results[-1].answer == "bad"


def test_multipart_wiki_answer_resolved_by_llm(tmp_path):
    text = FRICTION_TEXT + " Also find the friction force."
    lib = _library(tmp_path, [{"problem": text, "solution": r"a. 3.04 m/s^2; b. 3.92 N"}] + DISTRACTORS)
    p = dict(FRICTION)
    p["statement"] = text
    s = Session(Problem.from_dict(p))
    ref = ReferenceBuilder(FakeLLM([GOOD]), lib).build(s)
    assert ref.trust == "wiki" and abs(ref.final_value - (10 - 0.2 * 2.0 * 9.81) / 2.0) < 1e-9


def test_symbolic_problem_reference():
    prob = {"statement": "Find the speed after falling a height h from rest.", "domain": "mechanics", "target": "v",
            "givens": [{"symbol": "h", "value": None, "unit": "m"}]}
    s = Session(Problem.from_dict(prob))
    resp = {"steps": [], "final": {"latex": r"\sqrt{2 g h}", "unit": "m/s"}}
    ref = ReferenceBuilder(FakeLLM([resp]), None).build(s)
    s.set_reference(ref)
    s.upsert_line("l0", r"\boxed{v = \sqrt{2gh}}", (0, 0, 0.0))
    assert s.results[0].answer == "ok"
    s.upsert_line("l0", r"\boxed{v = \sqrt{gh}}", (0, 0, 0.0))
    assert s.results[0].answer is None


def test_reference_contents_never_rendered():
    s = _session()
    b = ReferenceBuilder(FakeLLM([GOOD]), None)
    ref = b.build(s)
    s.set_reference(ref)
    s.upsert_line("l0", r"f = \mu_k m g", (0, 0, 0.0))
    text = " ".join(s.readout().flag_lines())
    for v in ("3.92", "6.08", "3.04", "3.038"):
        assert v not in text and v not in repr(ref) and v not in repr(b.report)


def test_preparing_state_is_gray():
    s = _session()
    s.set_reference(None, state="preparing")
    assert s.readout().gray and s.readout().completion is None


# --------------------------------------------------------------------------- failure causes found live
def test_parse_json_repairs_single_backslash_latex():
    from verifier.llm import parse_json
    raw = r'{"final": {"latex": "\frac{d \cdot n}{c} \times \theta \beta \nu \rho", "unit": "s"}, "deg": "°"}'
    d = parse_json(raw)
    assert d["final"]["latex"] == r"\frac{d \cdot n}{c} \times \theta \beta \nu \rho"
    assert d["deg"] == "°"
    assert parse_json(r'{"a": "\\frac{1}{2}"}')["a"] == r"\frac{1}{2}"


def test_d_before_operator_is_a_variable():
    from verifier.latex import ParseContext, parse_line
    import sympy as sp
    (side,) = parse_line(r"\frac{d \cdot n}{c}", ParseContext("optics")).chains[0].sides
    assert side.expr.free_symbols == {sp.Symbol("d"), sp.Symbol("n"), sp.Symbol("c")}
    (side,) = parse_line(r"\int x dx", ParseContext("calculus")).chains[0].sides
    assert isinstance(side.expr, sp.Integral)


def test_chained_subscripts_are_one_name():
    from verifier.llm import brace_subscripts
    assert brace_subscripts("T_h_K - F_friction + v_0") == "T_{hK} - F_{friction} + v_0"


def test_declared_data_is_used_per_sample():
    prob = {"statement": "Mass of a 2.00 L breath of air.", "domain": "mechanics", "target": "m",
            "givens": [{"symbol": "V", "value": "2.00", "unit": "L"}]}
    s = Session(Problem.from_dict(prob))
    resp = {"data": [{"symbol": r"\rho_{air}", "value": 1.29, "unit": "kg/m^3"}], "steps": [],
            "final": {"latex": r"\rho_{air} V", "unit": "kg"}}
    ref = ReferenceBuilder(FakeLLM([resp]), None).build(s)
    assert ref is not None and abs(ref.final_value - 1.29 * 0.002) < 1e-12


def test_implicit_equation_step_is_solved():
    prob = {"statement": "Point charge potential", "domain": "em", "target": "Q",
            "givens": [{"symbol": "V", "value": "9.0", "unit": "V"}, {"symbol": "r", "value": "2.0", "unit": "m"}]}
    s = Session(Problem.from_dict(prob))
    resp = {"steps": [{"symbol": "Q", "latex": r"V = \frac{k_e Q}{r}", "unit": "C"}], "final": {"latex": "Q", "unit": "C"}}
    ref = ReferenceBuilder(FakeLLM([resp]), None).build(s)
    assert ref is not None and abs(ref.final_value - 9.0 * 2.0 / 8.9875517923e9) < 1e-18
    s.set_reference(ref)
    s.upsert_line("l0", r"\boxed{Q = 2.0 \times 10^{-9} C}", (0, 0, 0.0))
    assert s.results[0].answer == "ok"


def test_symbols_that_cancel_are_allowed_but_must_cancel():
    prob = {"statement": "Block slides down a frictionless 30 degree incline", "domain": "mechanics", "target": "a",
            "givens": [{"symbol": r"\theta", "value": "30", "unit": "deg"}]}
    s = Session(Problem.from_dict(prob))
    cancels = {"steps": [{"symbol": "F", "latex": r"m g \sin\theta", "unit": "N"}],
               "final": {"latex": r"\frac{F}{m}", "unit": "m/s^2"}}
    ref = ReferenceBuilder(FakeLLM([cancels]), None).build(s)
    assert ref is not None and abs(ref.final_value - 9.81 * 0.5) < 1e-9
    assert ref.milestones == []          # F depends on the undefined m: not a milestone
    leaks = {"steps": [], "final": {"latex": r"g \sin\theta + m", "unit": "m/s^2"}}
    assert ReferenceBuilder(FakeLLM([leaks]), None, samples=3, max_samples=3).build(s) is None


def test_physical_units_force_a_physics_domain():
    d = {"statement": "Light travels 1.496e11 m from the Sun. How long does it take?", "domain": "math", "target": "t",
         "givens": [{"symbol": "d", "value": "1.496e11", "unit": "m"}]}
    assert validate(d, d["statement"]).problem.domain == "physics"


def test_percent_given_value():
    from verifier.model import value_text_sig
    assert value_text_sig("40.0%") == (0.4, True)
    assert abs(value_text_sig(r"1.496 \times {10}^{11}")[0] - 1.496e11) < 1


# --------------------------------------------------------------------------- setup + client
def test_setup_flags_invented_values():
    d = {"statement": FRICTION_TEXT, "domain": "mechanics", "target": "a",
         "givens": [{"symbol": "m", "value": "2.0", "unit": "kg"}, {"symbol": "F", "value": "10", "unit": "N"},
                    {"symbol": "\\mu_k", "value": "0.20", "unit": None}, {"symbol": "g", "value": "9.8", "unit": "m/s^2"}]}
    draft = validate(d, FRICTION_TEXT)
    assert len(draft.problem.givens) == 4
    assert [i for i, _ in draft.warnings] == [3]


def test_client_refuses_non_local_hosts():
    with pytest.raises(ValueError):
        OllamaClient("http://example.com:11434")
    OllamaClient("http://127.0.0.1:11434")
    OllamaClient("http://localhost:11434")
