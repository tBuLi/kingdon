"""
Composition: every operator and multivector method acts on the output
of a geometric function. A unary one keeps its arguments. For a binary
one, each geometric function operand brings its own open arguments in
order, except in a sum or difference of two geometric functions, which
share them.

Many mistakes already raise TypeError before `GeometricFunction`
exists, so every test first builds its geometric function with
`f(Vector)`, which only works once it does.
"""
import operator

import numpy as np
import pytest
import sympy

from kingdon import Algebra, Bivector, Direction, MultiVector, Point, Vector
from kingdon.linalg import matrix_power

from .geom_funcs_helpers import fails_loudly, isextensor, same, sample


def contract(B, a):
    return B | a


PARTIAL_APPLICATIONS = {
    'symbolic=False': lambda alg: alg.add_operator(contract, symbolic=False),
    'custom codegen_symbolcls': lambda alg: alg.geometric_function(contract, symbolic=True, codegen_symbolcls=sympy.Symbol),
    'large built-in': lambda alg: alg.ip,
}


@pytest.fixture
def kind():
    return 'symbolic'


@pytest.fixture
def values_asarray():
    return list


@pytest.fixture
def alg(kind, values_asarray):
    return Algebra(3, large=kind == 'large built-in', values_asarray=values_asarray)


@pytest.fixture
def f(alg, kind):
    if kind in PARTIAL_APPLICATIONS:
        return PARTIAL_APPLICATIONS[kind](alg)(alg.blades.e12)

    @alg.geometric_function
    def f(a):
        return a + (alg.blades.e12 | a)

    return f(Vector)


@pytest.fixture
def g(alg):
    @alg.geometric_function
    def g(a):
        return a - (alg.blades.e23 | a)

    return g(Vector)


@pytest.fixture
def h(alg):
    @alg.geometric_function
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


def test_every_binary_operator_acts_on_the_output_of_a_geom_func(f, a, x):
    for op in (operator.mul, operator.rshift, operator.matmul, operator.or_, operator.xor, operator.and_, operator.add, operator.sub, operator.truediv):
        assert same(op(x, f)(a), op(x, f(a)))
        assert same(op(f, x)(a), op(f(a), x))


@pytest.mark.parametrize('kind', ['symbolic', *PARTIAL_APPLICATIONS])
def test_every_binary_method_acts_on_the_output_of_a_geom_func(alg, f, a, x):
    for name in ('gp', 'sw', 'proj', 'cp', 'acp', 'ip', 'lc', 'rc', 'sp', 'op', 'rp', 'add', 'sub', 'div'):
        assert same(getattr(x, name)(f)(a), getattr(x, name)(f(a)))  # e.g. x.gp(f)(a) == x.gp(f(a))
        assert same(getattr(f, name)(x)(a), getattr(f(a), name)(x))  # e.g. f.gp(x)(a) == f(a).gp(x)
        assert same(getattr(alg, name)(f, x)(a), getattr(alg, name)(f(a), x))  # e.g. alg.gp(f, x)(a) == alg.gp(f(a), x)


@pytest.mark.parametrize('kind', ['symbolic', *PARTIAL_APPLICATIONS])
def test_every_unary_method_acts_on_the_output_of_a_geom_func(alg, f, a):
    methods = [(name, ()) for name in ('neg', '__neg__', 'reverse', '__invert__', 'involute', 'conjugate', 'square', 'normsq', 'norm', 'normalized', 'inv', 'outerexp', 'polarity', 'unpolarity', 'hodge', 'unhodge', 'dual', 'undual')]
    for name, args in [*methods, ('grade', (1,)), *(('__pow__', (n,)) for n in (0, 2, 3, -1))]:
        m = getattr(f, name)(*args)
        assert m.arguments == f.arguments
        assert same(m(a), getattr(f(a), name)(*args))  # e.g. (f ** 3)(a) == f(a) ** 3
    for name in ('reverse', 'inv', 'polarity'):
        assert same(getattr(alg, name)(f)(a), getattr(alg, name)(f(a)))  # e.g. alg.reverse(f)(a) == alg.reverse(f(a))


def test_number_as_an_operand_acts_on_the_output_of_a_geom_func(f, a):
    assert same((2 * f)(a), 2 * f(a))
    assert same((f - 2)(a), f(a) - 2)


def test_composing_a_scaled_geom_func_with_an_operand_gives_the_direct_result(alg, a, x):
    @alg.geometric_function
    def double(c):
        return 2 * c

    assert same((double @ x)(a), (2 * a) @ x)


def test_multivector_acting_on_a_type_is_a_curried_specialization(alg, a):
    R, e12 = sample(alg.bireflection), alg.blades.e12
    assert same((R >> Vector)(a), R >> a)
    m = e12 | Vector
    assert same(m(a), e12 | a)


def test_product_of_geom_funcs_gives_each_its_own_argument(f, g, a, b):
    m = f * g
    assert same(m(a, b), f(a) * g(b))
    assert isextensor(m) is True


@pytest.mark.parametrize('values_asarray', [np.asarray], ids=['numpy'])
def test_sum_and_difference_of_geom_funcs_share_their_arguments(f, g, a):
    m = f + g
    assert same(m(a), f(a) + g(a))
    assert same((f - g)(a), f(a) - g(a))
    assert np.allclose(m.kernel.values(), f.kernel.values() + g.kernel.values())


def test_sum_of_geom_funcs_needs_equal_degree(alg, f, h, a):
    @alg.geometric_function
    def scale(c):
        return 2 * c

    two_arguments, on_bivectors, m = h(Vector, Vector), scale(Bivector), f + scale
    with pytest.raises(TypeError):
        f + two_arguments
    assert same((f + on_bivectors)(a), f(a) + 2 * a)
    assert same(m(a), f(a) + 2 * a)


def test_multilinearity_of_a_composition_with_a_multivector_operand(f, x):
    assert isextensor(x * f) is True
    assert isextensor(f + x) is False


def test_geom_func_as_an_argument_of_a_geom_func_brings_its_own_open_arguments(alg, f, g, h, a, b, x):
    @alg.geometric_function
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


def test_extensor_from_a_kernel_composes_with_a_geom_func():
    alg = Algebra(2)
    S = alg.vector(np.array([[2., 1.], [0., 3.]]))(Vector)  # Vector -> Vector
    R, a = sample(alg.bireflection), sample(alg.vector)
    assert same(S(R >> Vector)(a), S((R >> Vector)(a)))
    assert same(S(R >> Vector)(a), S(R >> a))


def test_composition_keeps_fixed_components():
    alg = Algebra.fromname('3DPGA')

    @alg.geometric_function
    def ident(p: Point):
        return p

    p = sample(alg.point)
    assert same(ident(ident)(p), ident(ident(p)))
    assert same(ident.kernel(p), p)
    assert same(matrix_power(ident, 2)(p), p)


def test_composition_passes_the_fixed_weight_of_an_intermediate_point():
    alg = Algebra.fromname('3DPGA')
    origin = alg.point([0., 0., 0.])

    @alg.geometric_function
    def position(d: Direction):
        return d + origin

    translate = alg.sw(sample(alg.translation), Point)
    d = sample(alg.direction)
    assert same(translate(position)(d), translate(position(d)))


def test_composition_prints_the_outer_geom_func_around_the_inner_one(alg, h):
    assert repr(sample(alg.bireflection) >> h) == 'sw(<curried Bireflection>, h(MultiVector, MultiVector))'


def test_composition_can_be_curried(f, g, a, b):
    m = f * g
    assert same(m(a)(b), f(a) * g(b))
    assert same(m(None, b)(a), f(a) * g(b))


def test_composition_with_a_batch_gives_a_batched_geom_func(alg, h, a, b):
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


@pytest.mark.parametrize('symbolic', [False, True], ids=['recorded', 'symbolic'])
@pytest.mark.parametrize('values', [[1., 2., 3.], np.arange(6.).reshape(3, 2), sympy.symbols('c1:4')], ids=['float', 'batch', 'sympy'])
def test_composition_keeps_a_captured_constant_of_any_coefficient_type(symbolic, values):
    alg = Algebra(3)
    c, x = alg.vector(values), alg.vector([1., 2., 3.])
    constant = alg.geometric_function(lambda x: c, symbolic=symbolic)
    product = alg.geometric_function(lambda x: c * x, symbolic=symbolic)
    assert same((x * constant)(x), x * c)
    assert same((x * product)(x), x * c * x)


def test_composition_runs_a_symbolic_false_operand_symbolically(alg, a, b, x):
    @alg.add_operator(symbolic=False)
    def recorded(c):
        return 2 * c

    m = recorded(Vector)
    assert same((x * m)(a), x * m(a))
    assert isextensor(x * m) is True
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


def test_compositions_of_one_geom_func_in_different_places_give_their_own_values_in_a_symbolic_false_operator(alg, f, a, b):
    left, right = alg.gp(f, Vector), alg.gp(Vector, f)

    @alg.add_operator(symbolic=False)
    def both(c, d):
        return left(c, d) + right(c, d)

    assert same(both(a, b), left(a, b) + right(a, b))


def test_different_geom_funcs_give_their_own_values_in_a_symbolic_false_operator():
    """ `f_g(a)` and `f(g(a))` differ only in punctuation, and two lambdas print the same. """
    alg = Algebra(2)

    @alg.geometric_function
    def f(a):
        return 2 * a

    @alg.geometric_function
    def g(a):
        return 3 * a

    @alg.geometric_function
    def f_g(a):
        return 5 * a

    left, right = alg.gp(f_g, Vector), alg.gp(f(g), Vector)
    double, triple = alg.geometric_function(lambda a: 2 * a), alg.geometric_function(lambda a: 3 * a)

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

    @alg.geometric_function
    def first(a):
        return a

    @alg.geometric_function
    def second(a1):
        return a1

    m, n = first(Bivector), second(Vector)
    p, q = alg.bivector(e12=2.), alg.vector(e2=3.)
    assert same((m * n)(p, q), p * q)


@pytest.mark.parametrize('values_asarray', [np.asarray], ids=['numpy'])
def test_matrix_power_is_repeated_composition(f, a):
    assert same(matrix_power(f, 3)(a), f(f(f(a))))
    K = f.kernel.values()
    assert np.allclose(matrix_power(f, 2).kernel.values(), K @ K)
    identity = matrix_power(f, 0)
    assert same(identity(a), a)
    assert np.array_equal(identity.kernel.values(), np.eye(K.shape[0]))


def test_list_returning_operators_raise_in_composition(alg, f, h, a, b, x):
    @alg.geometric_function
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
    @alg7.geometric_function(symbolic=True)
    def product(a, b):
        return a * b

    return product


def test_symbolic_geom_funcs_in_a_large_algebra_compose(alg7, product7):
    @alg7.geometric_function(symbolic=True)
    def wedge(c):
        return c ^ alg7.blades.e1

    a, b = sample(alg7.vector), sample(alg7.vector)
    assert same(wedge(product7)(a, b), (a * b) ^ alg7.blades.e1)
