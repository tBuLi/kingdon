import numpy as np
import pytest
import sympy

from kingdon import Algebra, Direction, Point, Scalar, Vector, linalg

from .geom_funcs_helpers import same


@pytest.mark.parametrize('value', [2., np.array([1., 2., 3.]), sympy.Symbol('b')], ids=['float', 'batch', 'sympy'])
def test_solve_sparse_right_hand_side(value):
    alg = Algebra(2)
    f = alg.vector([[1., 1.], [1., -1.]])(Vector)
    b = alg.vector(e1=value)
    x = linalg.solve(f, b)
    assert isinstance(x, Vector)
    assert same(f(x), b)


def test_solve_for_a_point_given_a_bilinear_direction():
    alg = Algebra.fromname('3DPGA', namespace=np)
    origin = alg.point([1., 2., 3.])

    @alg.geometric_function
    def offset(p: Point):
        return p - origin

    g = alg.gp(Scalar, Direction)
    h = linalg.solve(offset, g)  # offset(h) = g
    s, d = alg.scalar([2.]), alg.direction([1., -2., 3.])
    p = h(s, d)
    assert isinstance(p, Point)
    assert same(offset(p), g(s, d))
