import numpy as np
import pytest
import sympy
from array_api_compat import array_namespace

from kingdon import Algebra, Direction, Point, Scalar, Vector, linalg

from .conftest import ARRAY_LIBS
from .geom_funcs_helpers import rng, same, sample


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


@pytest.mark.parametrize('namespace, F, G', [
    pytest.param(np, [[2., 1.], [0., 1.]], [[1., 0.], [1., 3.]], id='numpy'),
    pytest.param(None, [sympy.symbols('a:2'), sympy.symbols('b:2')], [sympy.symbols('c:2'), sympy.symbols('d:2')], id='sympy'),
])
def test_solve_between_unary_extensors(namespace, F, G):
    alg = Algebra(2, namespace=namespace)
    f, g = alg.vector(F)(Vector), alg.vector(G)(Vector)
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


@pytest.mark.parametrize('f_batch, b_batch', [((2,), ()), ((2,), (2,)), ((4, 3), (3,)), ((3,), (4, 3))])
@pytest.mark.parametrize('inputs', [(), (Vector,), (Vector, Vector)])
def test_solve_broadcasts_a_batch_of_extensors(f_batch, b_batch, inputs):
    alg = Algebra(2, namespace=np)
    f = alg.vector(rng.normal(size=(2, 2, *f_batch)))(Vector)
    b = alg.vector(rng.normal(size=(2, *(2 for _ in inputs), *b_batch)))
    if not inputs:
        assert same(f(linalg.solve(f, b)), b)
        return
    g = b(*inputs)
    vs = [sample(alg.vector) for _ in inputs]
    assert same(f(linalg.solve(f, g)(*vs)), g(*vs))


@pytest.mark.parametrize('F', [
    pytest.param(np.array([[2., 1.], [1., 1.]]), id='numpy'),
    pytest.param(np.stack([np.eye(2), 2 * np.eye(2), 3 * np.eye(2)], axis=-1), id='batch'),
    pytest.param([sympy.symbols('a:2'), sympy.symbols('b:2')], id='sympy'),
])
def test_solve_for_a_right_hand_side_without_coefficients(F):
    alg = Algebra(2)
    f = alg.vector(F)(Vector)
    x = linalg.solve(f, alg.vector([], keys=()))
    assert isinstance(x, Vector)
    assert x.shape == f.shape
    assert same(x, alg.vector([0, 0]))


def test_solve_rejects_an_extensor_of_two_arguments():
    alg = Algebra(2, namespace=np)
    with pytest.raises(TypeError):
        linalg.solve(alg.gp(Vector, Vector), alg.bireflection([3., 4.]))
