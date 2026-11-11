""" Partial application: Maps without a symbolic compile remember an argument until the call. """
import pytest
import sympy

from kingdon import Algebra, Vector

from .maps_helpers import same, sample, fails_loudly


def product(a, b):
    return a * b


MAPS = {
    'symbolic=False': lambda: (alg := Algebra(2), alg.add_operator(product, symbolic=False)),
    'custom codegen_symbolcls': lambda: (alg := Algebra(2), alg.add_operator(product, symbolic=True, codegen_symbolcls=sympy.Symbol)),
    'large built-in': lambda: (alg := Algebra(7), alg.gp),
}


@pytest.fixture(params=MAPS)
def alg_and_map(request):
    return MAPS[request.param]()


def test_partial_application_remembers_an_argument_until_the_call(alg_and_map):
    alg, f = alg_and_map
    x, y = sample(alg.vector), sample(alg.vector)
    assert same(f(x)(y), x * y)
    assert same(f(None, y)(x), x * y)


def test_partial_application_as_an_operand_fails_loudly(alg_and_map):
    alg, f = alg_and_map
    x, y = sample(alg.vector), sample(alg.vector)
    p = f(x)
    for use in (lambda: alg.gp(p, y), lambda: y * p, lambda: p * y):
        with fails_loudly():
            use()


def test_partial_application_keeps_the_other_arguments_open_in_order():
    alg = Algebra(2)

    @alg.add_operator(symbolic=False)
    def f(a, b, c):
        return a * b * c

    x, y, z = sample(alg.vector), sample(alg.vector), sample(alg.bivector)
    assert same(f(x, None, z)(y), x * y * z)
    assert same(f(Vector, y)(x, z), x * y * z)
