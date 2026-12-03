""" Polynomial CSE, which runs by default, gives the same result as evaluating the expression directly. """
from kingdon import Algebra

from .geom_funcs_helpers import same, sample


def test_temporaries_do_not_change_the_result():
    alg2, alg3 = Algebra(2), Algebra(3)
    e12 = alg3.blades.e12

    @alg2.geometric_function(symbolic=True)
    def p(a, b):
        return (a + b) * a

    @alg3.geometric_function(symbolic=True)
    def q(a, b):
        return a | (a + b)

    @alg3.geometric_function(symbolic=True)
    def r(x, a):
        return x / (2 * a + (e12 | a))

    a, b = sample(alg2.multivector), sample(alg2.multivector)
    assert same(p(a, b), (a + b) * a)
    a, b = sample(alg3.multivector), sample(alg3.multivector)
    assert same(q(a, b), a | (a + b))
    x, a = sample(alg3.vector), sample(alg3.vector)
    assert same(r(x, a), x / (2 * a + (e12 | a)))


def test_an_argument_named_t_does_not_collide_with_temporaries():
    alg = Algebra(3)

    @alg.geometric_function(symbolic=True)
    def op(a, t):
        return (a + t) * (a + t)

    a, t = sample(alg.multivector), sample(alg.multivector)
    assert same(op(a, t), (a + t) * (a + t))


def test_joined_argument_names_that_spell_a_keyword_compile():
    alg = Algebra(2)

    @alg.geometric_function(symbolic=True)
    def op(a, s):
        return (a * s) * ~a + (s * a * s)

    a, s = sample(alg.multivector), sample(alg.multivector)
    assert same(op(a, s), (a * s) * ~a + (s * a * s))


def test_float_coefficients_smaller_than_one_compile():
    alg = Algebra(2)

    @alg.geometric_function(symbolic=True)
    def op(a, b):
        return 0.3 * (a + b) * (a + b) + 0.3 * a

    a, b = sample(alg.multivector), sample(alg.multivector)
    assert same(op(a, b), 0.3 * (a + b) * (a + b) + 0.3 * a)
