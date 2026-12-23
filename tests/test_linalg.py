import numpy as np
import pytest
import sympy
from array_api_compat import array_namespace

from kingdon import Algebra, Direction, Point, Scalar, Vector, linalg

from .conftest import ARRAY_LIBS
from .geom_funcs_helpers import same


@pytest.mark.parametrize(('xp', 'value'), [
    pytest.param(None, 2., id='float'),
    pytest.param(None, np.array([1., 2., 3.]), id='batch'),
    pytest.param(None, sympy.Symbol('b'), id='sympy'),
    *(pytest.param(lib, 2., id=f'{lib}-scalar') for lib in ARRAY_LIBS),
    *(pytest.param(lib, [1., 2., 3.], id=f'{lib}-batch') for lib in ARRAY_LIBS),
], indirect=['xp'])
def test_solve_sparse_right_hand_side(xp, value):
    alg = Algebra(2, namespace=xp)
    f = alg.vector([[1., 1.], [1., -1.]])(Vector)
    b = alg.vector(e1=value if xp is None else xp.asarray(value))
    if xp is not None:
        assert array_namespace(f.kernel.values(), b.values()) is xp
    x = linalg.solve(f, b)
    assert isinstance(x, Vector)
    assert x.shape == b.shape
    assert same(x, alg.vector(e1=b.e1 / 2, e2=b.e1 / 2))
    if xp is not None:
        assert array_namespace(x.values()) is xp
    assert same(f(x), b)


def test_solve_between_unary_extensors():
    alg = Algebra(2, namespace=np)
    f = alg.vector([[2., 1.], [0., 1.]])(Vector)
    g = alg.vector([[1., 0.], [1., 3.]])(Vector)
    h = linalg.solve(f, g)
    for v in alg.frame:
        assert isinstance(h(v), Vector)
        assert same(f(h(v)), g(v))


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
