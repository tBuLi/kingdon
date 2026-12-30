""" Partial application: geometric functions without a symbolic compile remember an argument until the call. """
import pytest
import sympy

from kingdon import Algebra, Vector

from .geom_funcs_helpers import same, sample


def product(a, b):
    return a * b


GEOMETRIC_FUNCTIONS = {
    'symbolic=False': lambda: (alg := Algebra(2), alg.add_operator(product, symbolic=False)),
    'custom codegen_symbolcls': lambda: (alg := Algebra(2), alg.geometric_function(product, symbolic=True, codegen_symbolcls=sympy.Symbol)),
    'large built-in': lambda: (alg := Algebra(7), alg.gp),
}


@pytest.fixture(params=GEOMETRIC_FUNCTIONS)
def alg_and_geometric_function(request):
    return GEOMETRIC_FUNCTIONS[request.param]()


def test_partial_application_remembers_an_argument_until_the_call(alg_and_geometric_function):
    alg, f = alg_and_geometric_function
    x, y = sample(alg.vector), sample(alg.vector)
    assert same(f(x)(y), x * y)
    assert same(f(None, y)(x), x * y)


def test_partial_application_keeps_the_other_arguments_open_in_order():
    alg = Algebra(2)

    @alg.add_operator(symbolic=False)
    def f(a, b, c):
        return a * b * c

    x, y, z = sample(alg.vector), sample(alg.vector), sample(alg.bivector)
    assert same(f(x, None, z)(y), x * y * z)
    assert same(f(Vector, y)(x, z), x * y * z)


def test_a_symbolic_false_operator_can_curry_its_own_argument():
    alg = Algebra(2)
    x = sample(alg.vector)

    @alg.add_operator(symbolic=False)
    def rotated(R):
        return alg.sw(R, None)(x)

    R = sample(alg.evenmv)
    assert same(rotated(R), R >> x)
