"""Seeded-mistake tests: one of each slip category, unit errors, unphysical values,
error-carried-forward, repair, drift, neutral lines, and a correct-but-unusual route."""
import pytest

from conftest import FRICTION, FRICTION_REF, KINEMATICS, breaks, run, verdicts

CORRECT_FRICTION = [
    r"f = \mu_k m g",
    r"f = 0.20 \cdot 2.0 \cdot 9.8 = 3.92 N",
    r"F_{net} = F - f = 10 - 3.92 = 6.08 N",
    r"a = \frac{F_{net}}{m} = \frac{6.08}{2.0} = 3.04 m/s^2",
    r"\boxed{a = 3.04 m/s^2}",
]


# --------------------------------------------------------------------------- correct work
def test_correct_work_no_flags_full_completion():
    s = run(FRICTION, CORRECT_FRICTION, FRICTION_REF)
    ro = s.readout()
    assert breaks(s) == []
    assert all(r.units is None and r.unphysical is None for r in s.results)
    assert s.results[-1].answer == "ok"
    assert [f.kind for f in ro.flags] == ["answer_ok"]
    assert ro.completion == 1.0
    assert ro.confidence > 0.9


def test_confidence_starts_near_neutral_prior():
    s = run(FRICTION, [], FRICTION_REF)
    assert 0.5 <= s.readout().confidence <= 0.6
    s = run(FRICTION, ["the block is pushed to the right"], FRICTION_REF)
    assert 0.5 <= s.readout().confidence <= 0.6


def test_correct_but_unusual_route():
    """Incline speed via kinematics on the slope instead of energy conservation."""
    prob = {"statement": "A block slides from rest down a frictionless 30 degree incline from height 2.0 m. Find v.",
            "domain": "mechanics", "target": "v",
            "givens": [{"symbol": "h", "value": "2.0", "unit": "m"}, {"symbol": "\\theta", "value": "30", "unit": "deg"}]}
    ref = {"trust": "consensus", "milestones": [{"numeric_value": 39.24, "unit": "m^2/s^2"}],
           "final": {"numeric_value": 6.26, "unit": "m/s"}}
    lines = [r"a = g \sin\theta", r"d = \frac{h}{\sin\theta}", r"v^2 = 2 a d", r"v^2 = 2 g h",
             r"v = \sqrt{2 \cdot 9.81 \cdot 2.0} = 6.26 m/s", r"\boxed{v = 6.26 m/s}"]
    s = run(prob, lines, ref)
    assert breaks(s) == []
    assert all(r.units is None for r in s.results)
    assert s.results[-1].answer == "ok"
    assert s.readout().confidence > 0.8


# --------------------------------------------------------------------------- one of each slip
def test_slip_sign():
    lines = [r"f = \mu_k m g", r"f = 3.92", r"F_{net} = F - f", r"F_{net} = 10 + 3.92"]
    s = run(FRICTION, lines, FRICTION_REF)
    assert breaks(s) == [(4, "sign")]
    assert s.readout().flag_lines()[0] == "L4  doesn't follow from L3 — sign"


def test_slip_factor():
    lines = [r"x = v_0 t + \frac{1}{2} a t^2", r"x = 4.0 \cdot 3.0 + 2.0 \cdot 3.0^2"]
    s = run(KINEMATICS, lines)
    assert breaks(s) == [(2, "factor")]


def test_slip_dropped_term():
    lines = [r"x = v_0 t + \frac{1}{2} a t^2", r"x = \frac{1}{2} a t^2"]
    s = run(KINEMATICS, lines)
    assert breaks(s) == [(2, "dropped term")]


def test_slip_dropped_term_algebra_chain():
    prob = {"statement": "Simplify (x+1)^2 - x^2", "domain": "algebra", "start": "(x+1)^2 - x^2"}
    s = run(prob, [r"(x+1)^2 - x^2", r"= x^2 + 2x + 1 - x^2", r"= x^2 + 1 - x^2"])
    assert breaks(s) == [(3, "dropped term")]


def test_slip_trig_swap_physics():
    prob = {"statement": "Gravity component along a 30 degree incline for a 2.0 kg block.", "domain": "mechanics",
            "givens": [{"symbol": "m", "value": "2.0", "unit": "kg"}, {"symbol": "\\theta", "value": "30", "unit": "deg"}]}
    s = run(prob, [r"F_{\parallel} = m g \sin\theta", r"F_{\parallel} = 2.0 \cdot 9.8 \cdot \cos 30^\circ"])
    assert breaks(s) == [(2, "trig swap")]


def test_slip_trig_swap_calculus():
    prob = {"statement": "Differentiate x^2 sin x", "domain": "calculus"}
    s = run(prob, [r"\frac{d}{dx}(x^2\sin x) = 2x\sin x + x^2\sin x"])
    assert breaks(s) == [(1, "trig swap")]
    assert s.readout().flag_lines()[0] == "L1  doesn't follow from givens — trig swap"


def test_slip_exponent_symbolic():
    prob = {"statement": "Kinetic energy of a 2.0 kg mass at 3.0 m/s", "domain": "mechanics",
            "givens": [{"symbol": "m", "value": "2.0", "unit": "kg"}, {"symbol": "v", "value": "3.0", "unit": "m/s"}]}
    s = run(prob, [r"K = \frac{1}{2} m v^2", r"K = \frac{1}{2} m v"])
    assert breaks(s) == [(2, "exponent")]


def test_slip_exponent_numeric():
    prob = {"statement": "Kinetic energy of a 2.0 kg mass at 3.0 m/s", "domain": "mechanics",
            "givens": [{"symbol": "m", "value": "2.0", "unit": "kg"}, {"symbol": "v", "value": "3.0", "unit": "m/s"}]}
    s = run(prob, [r"K = \frac{1}{2} m v^2", r"K = \frac{1}{2} \cdot 2.0 \cdot 3.0"])
    assert breaks(s) == [(2, "exponent")]


def test_slip_arithmetic():
    s = run(FRICTION, [r"f = \mu_k m g", r"f = 0.20 \cdot 2.0 \cdot 9.8 = 3.42 N"], FRICTION_REF)
    assert breaks(s) == [(2, "arithmetic")]


def test_slip_arithmetic_from_previous_subresult():
    prob = {"statement": "Solve 4a = 12", "domain": "algebra", "relations": ["4a = 12"]}
    s = run(prob, [r"a = \frac{12}{4}", r"a = 4"])
    assert breaks(s) == [(2, "arithmetic")]


def test_slip_units_conversion():
    prob = {"statement": "A cart rolls 50 cm in 2.0 s. Find its speed.", "domain": "mechanics", "target": "v",
            "givens": [{"symbol": "d", "value": "50", "unit": "cm"}, {"symbol": "t", "value": "2.0", "unit": "s"}]}
    s = run(prob, [r"v = \frac{d}{t}", r"v = \frac{50}{2.0} = 25 m/s"])
    assert breaks(s) == [(2, "units conversion")]


def test_working_in_given_units_without_writing_them_is_allowed():
    prob = {"statement": "A cart rolls 50 cm in 2.0 s. Find its speed.", "domain": "mechanics", "target": "v",
            "givens": [{"symbol": "d", "value": "50", "unit": "cm"}, {"symbol": "t", "value": "2.0", "unit": "s"}]}
    s = run(prob, [r"v = \frac{d}{t}", r"v = \frac{50}{2.0} = 25"])
    assert breaks(s) == []


def test_break_without_single_slip_has_no_category():
    s = run(FRICTION, [r"f = \mu_k m g", r"f = 3.92", r"F_{net} = F - f", r"F_{net} = 7.31"], FRICTION_REF)
    assert [b[0] for b in breaks(s)] == [4]


# --------------------------------------------------------------------------- units / sanity
def test_units_mismatch_flag():
    s = run(FRICTION, [r"F_{net} = F - \mu_k m"], FRICTION_REF)
    assert s.readout().flag_lines() == ["L1  units: [N] vs [kg]"]


def test_units_flagged_line_is_not_a_fact():
    """A dimensionally wrong line must not become knowledge that later correct lines fail against."""
    lines = [r"F_{net} = F - \mu_k m", r"f = \mu_k m g", r"f = 3.92 N", r"F_{net} = F - f = 6.08 N",
             r"a = \frac{F_{net}}{m} = 3.04 m/s^2", r"\boxed{a = 3.04 m/s^2}"]
    s = run(FRICTION, lines, FRICTION_REF)
    assert breaks(s) == []
    assert s.results[0].units is not None and all(r.units is None for r in s.results[1:])
    ro = s.readout()
    assert ro.flag_lines() == ["L6  answer verified", "L1  units: [N] vs [kg]"]
    assert ro.completion == 1.0
    assert ro.confidence > 0.6


def test_units_missing_numbers_are_not_flagged():
    s = run(FRICTION, [r"F_{net} = F - 3.92"], FRICTION_REF)
    assert s.results[0].units is None


def test_units_inferred_from_first_use():
    prob = {"statement": "speeds", "domain": "mechanics",
            "givens": [{"symbol": "d", "value": "10", "unit": "m"}, {"symbol": "\\Delta t", "value": "2.0", "unit": "s"}]}
    s = run(prob, [r"w = \frac{d}{\Delta t}", r"y = w \cdot \Delta t + w"])
    assert s.results[1].units is not None


def test_unphysical_negative_mass():
    prob = {"statement": "mass from force", "domain": "mechanics",
            "givens": [{"symbol": "F", "value": "10", "unit": "N"}, {"symbol": "a", "value": "-2.0", "unit": "m/s^2"}]}
    s = run(prob, [r"m = \frac{F}{a}"])
    assert s.readout().flag_lines() == ["L1  unphysical: m negative"]


def test_unphysical_probability_and_speed():
    s = run({"statement": "p", "domain": "statistics"}, [r"P(A) = 1.2"])
    assert s.readout().flag_lines() == ["L1  unphysical: P(A) > 1"]
    s = run({"statement": "fast", "domain": "modern"}, [r"v = 4.0 \times 10^8 m/s"])
    assert s.readout().flag_lines() == ["L1  unphysical: v > c"]


# --------------------------------------------------------------------------- flow
def test_error_carried_forward_flags_only_once():
    lines = [r"f = \mu_k m g", r"f = 3.92", r"F_{net} = F - f", r"F_{net} = 10 + 3.92",
             r"a = \frac{F_{net}}{m} = 6.96", r"\boxed{a = 6.96 m/s^2}"]
    s = run(FRICTION, lines, FRICTION_REF)
    assert breaks(s) == [(4, "sign")]
    assert s.results[4].via_ecf and s.results[4].verdict == "pass"
    assert s.results[5].answer == "bad"
    assert s.readout().confidence < 0.1


def test_repair_restores_confidence():
    base = [r"f = \mu_k m g", r"f = 3.92", r"F_{net} = F - f", r"F_{net} = 10 + 3.92"]
    s = run(FRICTION, base, FRICTION_REF)
    low = s.readout().confidence
    s.upsert_line("fix", r"F_{net} = 10 - 3.92 = 6.08", (0, 0, 10.0))
    assert breaks(s) == []
    assert s.readout().confidence > low + 0.4


def test_scribbled_line_is_removed():
    s = run(FRICTION, [r"f = \mu_k m g", r"f = 3.92", r"F_{net} = F - f", r"F_{net} = 10 + 3.92"], FRICTION_REF)
    s.delete_line("l3")
    assert breaks(s) == []


def test_ignored_line_is_skipped():
    s = run(FRICTION, [r"f = \mu_k m g", r"f = 5.0"], FRICTION_REF)
    assert breaks(s)
    s.ignore_line("l1")
    assert breaks(s) == []


def test_inserted_line_renumbers_display():
    s = run(FRICTION, [r"f = \mu_k m g", r"F_{net} = F - f", r"F_{net} = 10 + 3.92"], FRICTION_REF)
    assert breaks(s) == [(3, "sign")]
    s.upsert_line("ins", r"f = 3.92", (0, 0, 0.5))
    assert breaks(s) == [(4, "sign")]
    assert s.results[3].line.id == "l2"


def test_answer_without_units_does_not_match():
    s = run(FRICTION, CORRECT_FRICTION[:-1] + [r"\boxed{a = 3.04}"], {**FRICTION_REF, "trust": "wiki"})
    assert s.results[-1].answer == "bad"


def test_symbolic_answer():
    prob = {"statement": "Find the speed after falling height h from rest.", "domain": "mechanics",
            "givens": [{"symbol": "h", "value": None, "unit": "m"}]}
    ref = {"trust": "consensus", "final": {"sympy_expr": r"\sqrt{2 g h}"}}
    s = run(prob, [r"m g h = \frac{1}{2} m v^2", r"\boxed{v = \sqrt{2gh}}"], ref)
    assert s.results[-1].answer == "ok"
    s = run(prob, [r"m g h = \frac{1}{2} m v^2", r"\boxed{v = \sqrt{gh}}"], ref)
    assert s.results[-1].answer is None          # a model consensus can't call an answer wrong
    s = run(prob, [r"m g h = \frac{1}{2} m v^2", r"\boxed{v = \sqrt{gh}}"], {**ref, "trust": "wiki"})
    assert s.results[-1].answer == "bad"


def test_cant_read_is_gray_and_unchecked():
    s = run(FRICTION, [r"f = \mu_k m g", (r"f = 9.99", 0.3)], FRICTION_REF)
    ro = s.readout()
    assert ro.flag_lines() == ["L2  can't read L2"]
    assert ro.gray and ro.flags[0].gray
    assert breaks(s) == []


def test_user_correction_is_locked():
    s = run(FRICTION, [r"f = \mu_k m g", r"f = 3.42"], FRICTION_REF)
    assert breaks(s)
    s.correct_line("l1", r"f = 3.92")
    assert breaks(s) == []
    s.upsert_line("l1", r"f = 3.42")           # stale model re-read: ignored
    assert breaks(s) == []
    s.ink_changed("l1")
    s.upsert_line("l1", r"f = 3.42")           # the ink really changed
    assert breaks(s)


def test_drift_flag():
    prob = {"statement": "drift", "domain": "algebra", "relations": ["x + y = 10", "x - y = 2"]}
    ref = {"trust": "consensus", "milestones": [{"numeric_value": 6}, {"numeric_value": 4}],
           "final": {"numeric_value": 6}}
    lines = [r"x + y = 10", r"x - y = 2", r"2x + 2y = 20", r"3x + 3y = 30", r"4x + 4y = 40", r"5x - 5y = 10"]
    s = run(prob, lines, ref)
    assert breaks(s) == []
    assert any(f.kind == "drift" for f in s.readout().flags)
    s.upsert_line("hit", "x = 6", (0, 0, 99.0))
    assert not any(f.kind == "drift" for f in s.readout().flags)


@pytest.mark.parametrize("line", ["the normal force balances gravity", r"x < 3", r"\frac{", r"\begin{bmatrix}1\end{bmatrix}"])
def test_neutral_lines(line):
    s = run(FRICTION, [line], FRICTION_REF)
    assert verdicts(s) == ["neutral"]
    assert s.readout().flags == []


def test_diagram_hint_neutral():
    from verifier.engine import Session
    from verifier.model import Problem
    s = Session(Problem.from_dict(FRICTION))
    s.upsert_line("d", "F N mg f", (0, 0, 0), kind_hint="diagram")
    assert verdicts(s) == ["neutral"]


# --------------------------------------------------------------------------- math
def test_quadratic_roots():
    prob = {"statement": "Solve x^2 - 5x + 6 = 0", "domain": "algebra", "relations": ["x^2 - 5x + 6 = 0"]}
    s = run(prob, [r"x^2 - 5x + 6 = 0", r"(x-2)(x-3) = 0", r"x = 2, 3"])
    assert breaks(s) == []
    s = run(prob, [r"x^2 - 5x + 6 = 0", r"(x+2)(x+3) = 0"])
    assert [b[0] for b in breaks(s)] == [2]


def test_quadratic_formula_pm():
    prob = {"statement": "Solve x^2 - 5x + 6 = 0", "domain": "algebra", "relations": ["x^2 - 5x + 6 = 0"]}
    s = run(prob, [r"x = \frac{5 \pm \sqrt{25 - 24}}{2}", r"x = \frac{5 \pm 1}{2}"])
    assert breaks(s) == []


def test_symbolic_algebra_chain():
    prob = {"statement": "Solve for v", "domain": "mechanics",
            "givens": [{"symbol": "m", "value": None}, {"symbol": "h", "value": None}]}
    s = run(prob, [r"m g h = \frac{1}{2} m v^2", r"v^2 = 2 g h", r"v = \sqrt{2 g h}"])
    assert breaks(s) == []
    s = run(prob, [r"m g h = \frac{1}{2} m v^2", r"v^2 = g h"])
    assert breaks(s) == [(2, "factor")]


def test_indefinite_integral_constant():
    prob = {"statement": "Integrate x^2", "domain": "calculus"}
    s = run(prob, [r"\int x^2 dx = \frac{x^3}{3} + C"])
    assert verdicts(s) == ["pass"]
    s = run(prob, [r"\int x^2 dx = \frac{x^3}{2} + C"])
    assert [b[0] for b in breaks(s)] == [1]


def test_definite_integral():
    prob = {"statement": "Integrate x^2 from 0 to 3", "domain": "calculus"}
    s = run(prob, [r"\int_0^3 x^2 dx = \left[\frac{x^3}{3}\right]_0^3", r"= 9"])
    assert breaks(s) == []
    s = run(prob, [r"\int_0^3 x^2 dx = 27"])
    assert breaks(s)


def test_function_definition_and_use():
    prob = {"statement": "f(x) = x^2 + 1, find f(2)", "domain": "algebra",
            "givens": [{"symbol": "f(x)", "value": "x^2 + 1"}]}
    s = run(prob, [r"f(2) = 2^2 + 1 = 5"])
    assert verdicts(s) == ["pass"]
    s = run(prob, [r"f(2) = 4"])
    assert breaks(s)


def test_checker_latency():
    import time
    s = run(FRICTION, CORRECT_FRICTION[:3], FRICTION_REF)
    t = time.perf_counter()
    s.upsert_line("new", CORRECT_FRICTION[3], (0, 0, 10.0))
    assert (time.perf_counter() - t) < 0.25  # target < 100 ms per line; generous for CI noise
