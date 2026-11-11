"""
Composition and powers, following ADR 0001: each Map operand brings its own open arguments in order, except for add and sub between two Maps, which share them.

Many mistakes already raise TypeError before Maps exist, so every test first builds its Map with `f(Vector)`, which only works once they do.
"""
import operator

import numpy as np
import pytest
import sympy

from kingdon import Algebra, Bivector, MultiVector, Point, Vector

from .maps_helpers import fails_loudly, same, sample


def contract(B, a):
    return B | a


PARTIAL_APPLICATIONS = {
    'symbolic=False': lambda alg: alg.add_operator(contract, symbolic=False),
    'custom codegen_symbolcls': lambda alg: alg.add_operator(contract, symbolic=True, codegen_symbolcls=sympy.Symbol),
    'large built-in': lambda alg: alg.ip,
}


@pytest.fixture
def kind():
    return 'symbolic'


@pytest.fixture
def alg(kind):
    return Algebra(3, large=kind == 'large built-in')


@pytest.fixture
def f(alg, kind):
    if kind in PARTIAL_APPLICATIONS:
        return PARTIAL_APPLICATIONS[kind](alg)(alg.blades.e12)

    @alg.add_operator(symbolic=True)
    def f(a):
        return a + (alg.blades.e12 | a)

    return f(Vector)


@pytest.fixture
def g(alg):
    @alg.add_operator(symbolic=True)
    def g(a):
        return a - (alg.blades.e23 | a)

    return g(Vector)


@pytest.fixture
def h(alg):
    @alg.add_operator(symbolic=True)
    def h(c, d):
        return c * d

    return h


@pytest.fixture
def a(alg):
    return sample(alg.vector)


@pytest.fixture
def b(alg):
    return sample(alg.vector)


@pytest.fixture
def x(alg):
    return sample(alg.vector)


def test_every_binary_operator_acts_on_the_output_of_a_map(f, a, x):
    for op in (operator.mul, operator.rshift, operator.matmul, operator.or_, operator.xor, operator.and_, operator.add, operator.sub, operator.truediv):
        assert same(op(x, f)(a), op(x, f(a)))
        assert same(op(f, x)(a), op(f(a), x))


@pytest.mark.parametrize('kind', ['symbolic', *PARTIAL_APPLICATIONS])
def test_every_binary_method_acts_on_the_output_of_a_map(alg, f, a, x):
    for name in ('gp', 'sw', 'proj', 'cp', 'acp', 'ip', 'lc', 'rc', 'sp', 'op', 'rp', 'add', 'sub', 'div'):
        assert same(getattr(x, name)(f)(a), getattr(x, name)(f(a)))  # e.g. x.gp(f)(a) == x.gp(f(a))
        assert same(getattr(f, name)(x)(a), getattr(f(a), name)(x))  # e.g. f.gp(x)(a) == f(a).gp(x)
        assert same(getattr(alg, name)(f, x)(a), getattr(alg, name)(f(a), x))  # e.g. alg.gp(f, x)(a) == alg.gp(f(a), x)


def test_number_as_an_operand_acts_on_the_output_of_a_map(f, a):
    assert same((2 * f)(a), 2 * f(a))
    assert same((f - 2)(a), f(a) - 2)


def test_composing_a_scaled_map_with_an_operand_gives_the_direct_result(alg, a, x):
    @alg.add_operator(symbolic=True)
    def double(c):
        return 2 * c

    assert same((double @ x)(a), (2 * a) @ x)


def test_multivector_acting_on_a_type_is_a_curried_specialization(alg, a):
    R, e12 = sample(alg.bireflection), alg.blades.e12
    assert same((R >> Vector)(a), R >> a)
    m = e12 | Vector
    assert same(m(a), e12 | a)
    with pytest.raises(TypeError):
        m(sample(alg.bivector))


def test_product_of_maps_gives_each_its_own_argument(f, g, a, b):
    m = f * g
    assert same(m(a, b), f(a) * g(b))
    assert m.ismultilinear is True


def test_sum_and_difference_of_maps_share_their_arguments(f, g, a):
    m = f + g
    assert same(m(a), f(a) + g(a))
    assert same((f - g)(a), f(a) - g(a))
    assert np.allclose(m.kernel.values(), f.kernel.values() + g.kernel.values())


def test_sum_of_maps_needs_equal_arity_and_intersects_the_input_types(alg, f, h, a):
    @alg.add_operator(symbolic=True)
    def scale(c):
        return 2 * c

    two_arguments, on_bivectors, m = h(Vector, Vector), scale(Bivector), f + scale
    with pytest.raises(TypeError):
        f + two_arguments
    with pytest.raises(TypeError):
        f + on_bivectors
    assert same(m(a), f(a) + 2 * a)
    with pytest.raises(TypeError):
        m(sample(alg.bivector))


def test_multilinearity_of_a_composition_with_a_multivector_operand(f, x):
    assert (x * f).ismultilinear is True
    assert (f + x).ismultilinear is False


def test_map_as_an_argument_of_a_map_brings_its_own_open_arguments(alg, f, g, h, a, b, x):
    @alg.add_operator(symbolic=True)
    def negate(c):
        return -c

    assert same(negate(f)(a), -f(a))
    assert same(h(f)(a, b), h(f(a), b))
    assert same(h(f, g)(a, b), h(f(a), g(b)))
    assert same(h(f, x)(a), h(f(a), x))
    assert same(h(None, f)(a, b), h(a, f(b)))
    assert same(h(h)(a, b, x), h(h(a, b), x))
    m = h(f, Vector)
    assert same(m(a, b), h(f(a), b))
    with pytest.raises(TypeError):
        m(a, sample(alg.bivector))


def test_composition_rejects_the_output_of_an_operand_that_the_outer_map_rejects():
    alg = Algebra(2)
    n = alg.bivector(np.array([[[0., 1.], [-1., 0.]]]), Vector, Vector)  # (Vector, Vector) -> Bivector
    S = alg.vector(np.array([[2., 1.], [0., 3.]]), Vector)  # Vector -> Vector
    R, a, b = sample(alg.bireflection), sample(alg.vector), sample(alg.vector)
    assert same(S(R >> Vector)(a), S((R >> Vector)(a)))
    assert same(S(R >> Vector)(a), S(R >> a))
    for operand, output in ((n, n(a, b)), (alg.gp(Vector, Vector), a * b)):
        with pytest.raises(TypeError):
            S(output)
        with pytest.raises(TypeError):
            S(operand)(a, b)
        # with pytest.raises(TypeError):  # TODO: should this also fail directly, since tries to generalize from Vector to Bivector?
        #     S(operand)


def test_composition_checks_the_declared_output_type_of_each_operand():
    alg = Algebra(2)

    @alg.add_operator(symbolic=True)
    def wrong(a: Vector) -> Vector:
        return a * a

    S, v = alg.vector(np.eye(2), Vector), sample(alg.vector)
    with pytest.raises(TypeError):
        wrong(v)
    with pytest.raises(TypeError):
        S(wrong)(v)
    with pytest.raises(TypeError):
        (2 * wrong)(v)


def test_composition_keeps_fixed_components():
    alg = Algebra.fromname('3DPGA')

    @alg.add_operator(symbolic=True)
    def ident(p: Point):
        return p

    p = sample(alg.point)
    assert same(ident(ident)(p), ident(ident(p)))
    assert same((ident ** 2)(p), p)


def test_composition_prints_the_outer_map_around_the_inner_one(alg, h):
    assert repr(sample(alg.bireflection) >> h) == 'sw(a, h(MultiVector, MultiVector))'


def test_composition_can_be_curried(f, g, a, b):
    m = f * g
    assert same(m(a)(b), f(a) * g(b))
    assert same(m(None, b)(a), f(a) * g(b))


def test_composition_with_a_batch_gives_a_batched_map(alg, h, a, b):
    R = sample(alg.bireflection, 5)
    m = R >> h
    assert m.shape == (5,)
    assert same(m(a, b), R >> h(a, b))


def test_composition_keeps_the_value_of_a_multivector_operand(alg, f, a):
    x = alg.vector([1., 2., 3.])
    m = x * f
    expected = x * f(a)
    x.values()[:] = [5., 6., 7.]
    assert same(m(a), expected)


def test_composition_runs_a_symbolic_false_operand_symbolically(alg, a, b, x):
    @alg.add_operator(symbolic=False)
    def recorded(c):
        return 2 * c

    m = recorded(Vector)
    assert same((x * m)(a), x * m(a))
    assert (x * m).ismultilinear is True
    assert same((m * m)(a)(b), m(a) * m(b))


@pytest.mark.parametrize('symbolic', [True, False], ids=['symbolic', 'recorded'])
def test_operator_that_calls_an_operator_not_yet_compiled_works(alg, a, symbolic):
    @alg.add_operator(symbolic=symbolic)
    def plain(c):
        return 2 * c

    @alg.add_operator(symbolic=symbolic)
    def uses(c):
        return plain(c) + c

    assert same(uses(a), 3 * a)


def test_compositions_of_one_map_in_different_places_give_their_own_values_in_a_symbolic_false_operator(alg, f, a, b):
    left, right = alg.gp(f, Vector), alg.gp(Vector, f)

    @alg.add_operator(symbolic=False)
    def both(c, d):
        return left(c, d) + right(c, d)

    assert same(both(a, b), left(a, b) + right(a, b))


def test_different_maps_give_their_own_values_in_a_symbolic_false_operator():
    """ `f_g(a)` and `f(g(a))` differ only in punctuation, and two lambdas print the same. """
    alg = Algebra(2)

    @alg.add_operator(symbolic=True)
    def f(a):
        return 2 * a

    @alg.add_operator(symbolic=True)
    def g(a):
        return 3 * a

    @alg.add_operator(symbolic=True)
    def f_g(a):
        return 5 * a

    left, right = alg.gp(f_g, Vector), alg.gp(f(g), Vector)
    double, triple = alg.add_operator(lambda a: 2 * a, symbolic=True), alg.add_operator(lambda a: 3 * a, symbolic=True)

    @alg.add_operator(symbolic=False)
    def compositions(c, d):
        return left(c, d) + right(c, d)

    @alg.add_operator(symbolic=False)
    def lambdas(c):
        return double(c) + triple(c)

    a, b = sample(alg.vector), sample(alg.vector)
    assert same(compositions(a, b), left(a, b) + right(a, b))
    assert same(lambdas(a), double(a) + triple(a))


def test_operands_whose_symbol_names_collide_stay_separate():
    """ `a` on e12 and `a1` on e2 would both give the symbol `a12`. """
    alg = Algebra(2)

    @alg.add_operator(symbolic=True)
    def first(a):
        return a

    @alg.add_operator(symbolic=True)
    def second(a1):
        return a1

    m, n = first(Bivector), second(Vector)
    p, q = alg.bivector(e12=2.), alg.vector(e2=3.)
    assert same((m * n)(p, q), p * q)


def test_power_is_repeated_application(f, h, a, b, x):
    assert same((f ** 2)(a), f(f(a)))
    assert same((f ** 3)(a), f(f(f(a))))
    assert same((h ** 2)(a, b, x), h(h(a, b), x))
    K = f.kernel.values()
    assert np.allclose((f ** 2).kernel.values(), K @ K)


def test_power_zero_is_the_identity_whatever_the_map(alg, f, h, a):
    B = sample(alg.bivector)
    assert same((f ** 0)(B), B)
    assert same((h(Vector, Vector) ** 0)(a), a)


def test_negative_or_fractional_power_raises_value_error(f):
    for n in (-1, 0.5):
        with pytest.raises(ValueError):
            f ** n


def test_unary_operations_raise_on_a_map(alg, f):
    for unary in (operator.neg, operator.invert, abs, alg.neg, alg.reverse, alg.square, alg.inv):
        with pytest.raises(TypeError):
            unary(f)
    assert not any(hasattr(f, name) for name in ('neg', 'reverse', 'square', 'inv', 'dual', 'exp', 'map', 'filter'))


def test_list_returning_operators_raise_in_composition(alg, f, h, a, b, x):
    @alg.add_operator(symbolic=True)
    def list_gp(c, d) -> list[MultiVector]:
        return [c * d, d * c]

    assert same((x * f)(a), x * f(a))
    lists = list_gp(Vector, Vector)
    for use in (lambda: (x * lists)(a, b), lambda: h(lists)(a, b, x)):
        with fails_loudly():
            use()


@pytest.fixture
def alg7():
    return Algebra(7)


@pytest.fixture
def product7(alg7):
    @alg7.add_operator(symbolic=True)
    def product(a, b):
        return a * b

    return product


def test_large_unary_builtin_given_a_map_fails_loudly(alg7, product7):
    m = product7(sample(alg7.vector))
    for name in ('reverse', 'neg', 'involute', 'conjugate', 'square', 'inv', 'normsq', 'polarity', 'unpolarity', 'hodge', 'unhodge'):
        with fails_loudly():
            getattr(alg7, name)(m)


def test_symbolic_maps_in_a_large_algebra_compose(alg7, product7):
    @alg7.add_operator(symbolic=True)
    def wedge(c):
        return c ^ alg7.blades.e1

    a, b = sample(alg7.vector), sample(alg7.vector)
    assert same(wedge(product7)(a, b), (a * b) ^ alg7.blades.e1)
