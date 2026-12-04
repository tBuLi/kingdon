"""Tests for the LaTeX representation of a multivector (issue #183)."""
import sympy as sp

from kingdon import Algebra


def test_a_vector_typesets_its_whole_expression():
    alg = Algebra(3)
    x = alg.vector(name='x')
    assert x._repr_latex_() == '$x_{1} e_{1} + x_{2} e_{2} + x_{3} e_{3}$'


def test_a_multi_digit_blade_keeps_its_digits_in_a_subscript():
    alg = Algebra(3)
    B = alg.bivector(name='B')
    assert B._repr_latex_() == '$B_{12} e_{12} + B_{13} e_{13} + B_{23} e_{23}$'


def test_a_coefficient_goes_through_sympy_latex():
    alg = Algebra(3)
    x = alg.vector(name='x')
    assert (x / 2)._repr_latex_() == r'$\frac{x_{1}}{2} e_{1} + \frac{x_{2}}{2} e_{2} + \frac{x_{3}}{2} e_{3}$'


def test_a_sum_coefficient_keeps_its_brackets():
    alg = Algebra(3)
    a, b = sp.symbols('a b')
    v = alg.multivector({1: a + b})
    assert v._repr_latex_() == r'$\left(a + b\right) e_{1}$'


def test_a_scalar_is_its_value_alone():
    alg = Algebra(3)
    assert alg.scalar(e=3)._repr_latex_() == '$3$'


def test_zero_is_zero():
    alg = Algebra(3)
    x = alg.vector(name='x')
    assert (x - x)._repr_latex_() == '$0$'


def test_the_plain_string_is_unchanged():
    # The unicode form stays what print() gives; only the notebook display is LaTeX.
    alg = Algebra(3)
    x = alg.vector(name='x')
    assert str(x) == 'x1 𝐞₁ + x2 𝐞₂ + x3 𝐞₃'
