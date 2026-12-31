import sympy as sp

from verifier.latex import DEG, PM, ParseContext, parse_line

PHYS = ParseContext("mechanics", frozenset({"m", "F"}))
MATH = ParseContext("algebra")


def sides(src, ctx=MATH):
    L = parse_line(src, ctx)
    assert L.kind == "math", (src, L.kind, L.error)
    return [[s.expr for s in c.sides] for c in L.chains]


def test_subscripts_and_greek():
    (lhs, rhs), = sides(r"F_{net} = \mu_k m g", PHYS)
    assert lhs == sp.Symbol("F_{net}")
    assert sp.Symbol("mu_{k}") in rhs.free_symbols


def test_text_subscript_and_vector():
    (lhs, rhs), = sides(r"\vec{F}_{\text{net}} = m\vec{a}", PHYS)
    assert lhs == sp.Symbol("F_{net}") and rhs == sp.Symbol("m") * sp.Symbol("a")


def test_units_text_and_bare():
    L = parse_line(r"F = 2.0 \text{ kg} \cdot 3.0 \text{ m/s}^2 = 6.0 N", PHYS)
    names = {i.text for i in L.units.values()}
    assert {"kg", "m/s**2", "N"} <= names


def test_compound_unit_with_given_letter():
    L = parse_line(r"a = 3.04 m/s^2", PHYS)
    assert L.units and not ({sp.Symbol("s")} & L.chains[0].sides[1].expr.free_symbols)


def test_g_after_number_is_gravity():
    (lhs, rhs), = sides(r"a = 2 g", PHYS)
    assert rhs == 2 * sp.Symbol("g")


def test_degrees_bind_to_number():
    (lhs, rhs), = sides(r"F_g = m g \cos 30^\circ", PHYS)
    assert rhs.has(sp.cos(30 * DEG))


def test_pm_and_root_lists():
    (lhs, rhs), = sides(r"x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}")
    assert rhs.has(PM)
    chains = sides(r"x = 2, -3")
    assert chains == [[sp.Symbol("x"), 2], [sp.Symbol("x"), -3]]


def test_leading_equals_and_answer():
    L = parse_line(r"= x^2 + 2x + 1")
    assert L.chains[0].leading_eq
    L = parse_line(r"\boxed{x = 3}")
    assert L.answer
    L = parse_line(r"ans: x = 3")
    assert L.answer


def test_implicit_multiplication_not_function():
    (lhs, rhs), = sides(r"F = m(g - a)", PHYS)
    assert rhs == sp.Symbol("m") * (sp.Symbol("g") - sp.Symbol("a"))


def test_function_definition_in_math():
    (lhs, rhs), = sides(r"f(x) = x^2")
    assert isinstance(lhs, sp.core.function.AppliedUndef)


def test_derivative_and_integral():
    (lhs, rhs), = sides(r"\frac{d}{dx}(x^2 \sin x) = 2x\sin x + x^2\cos x")
    assert sp.simplify(lhs - rhs) == 0
    L = parse_line(r"\int x^2 dx = \frac{x^3}{3} + C")
    assert sp.Symbol("x") in L.calc_vars


def test_bare_derivative_symbol():
    (lhs, rhs), = sides(r"\frac{dv}{dt} = -kv", PHYS)
    assert lhs == sp.Symbol("dv/dt")


def test_neutral_kinds():
    assert parse_line("the block slides down the ramp").kind == "prose"
    assert parse_line(r"\begin{bmatrix}1&2\end{bmatrix}").kind == "unsupported"
    assert parse_line(r"\frac{").kind == "error"
    L = parse_line(r"x \le 3")
    assert L.chains[0].relation


def test_rounding_tolerance():
    L = parse_line(r"F = 6.08", PHYS)
    side = L.chains[0].sides[1]
    assert side.lone_number and abs(side.lone_tol - 0.005 / 6.08) < 1e-12
