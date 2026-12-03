"""Public geometric calculus identities from docs/calculus.md."""
import numpy as np
import pytest

from kingdon import Algebra, EVector, Vector

from .geom_funcs_helpers import same


alg = Algebra(3)


@alg.geometric_function
def product(x, y):
    return x * y


@alg.geometric_function
def sandwich(x, y):
    return x * y * x


@alg.geometric_function
def square(x):
    return x * x


@alg.geometric_function
def identity(x):
    return x


def test_geometric_function_preserves_registered_operator():
    algebra = Algebra(2)

    @algebra.add_operator
    def field(x):
        return x * x

    @algebra.geometric_function(name='field')
    def local(x):
        return x + x

    x = algebra.frame[0]
    assert algebra.registry['field'] is field
    assert field(x) == x * x
    assert local(x) == x + x


@pytest.fixture(params=['float', 'sympy', 'numpy'])
def vectors(request):
    if request.param == 'sympy':
        return [alg.vector(name=name) for name in ('x', 'y', 'a', 'b')]
    rows = ([1.5, 2., -1.], [2., -1., 3.], [-1., 3., 0.5], [2.5, 1., -2.])
    if request.param == 'numpy':
        return [alg.vector(np.stack([v, np.roll(v, 1)], axis=1)) for v in rows]
    return [alg.vector(v) for v in rows]


def test_square_differential(vectors):
    x, _, a, _ = vectors
    df = square.differential(x)
    assert df.arity == 1
    assert same(df(a), a * x + x * a)


def test_partial_differentials(vectors):
    x, y, a, b = vectors
    # Differentials admit variations of mixed grade.
    x, a = x + 2, a + 1
    dx = product.differential(x)
    dy = product.differential(None, y)
    assert dx.arity == dy.arity == 2
    assert same(dx(a, y), a * y)
    assert same(dy(x, b), x * b)
    assert same(dx(a, y) + dy(x, b), a * y + x * b)


def test_mixed_differential(vectors):
    x, y, a, b = vectors
    dxy = product.differential(x, y)
    assert dxy.arity == 2
    assert same(dxy(a, b), a * b)


def test_vector_derivatives_of_product(vectors):
    x, y, _, _ = vectors
    dx = alg.derivative(Vector)
    dy = alg.derivative(None, Vector)
    assert same((dx * product)(x, y), 3 * y)
    assert same((product * dx)(x, y), -y)
    assert same((dy * product)(x, y), -x)
    assert same((product * dy)(x, y), 3 * x)
    # The same product as an extensor from its kernel.
    k = product(Vector, Vector).kernel(Vector, Vector)
    assert same((dx * k)(x, y), (dx * product)(x, y))
    assert same((k * dx)(x, y), (product * dx)(x, y))
    assert same((dy * k)(x, y), (dy * product)(x, y))
    assert same((k * dy)(x, y), (product * dy)(x, y))


def test_derivative_of_curried_product(vectors):
    x, y, *_ = vectors
    d = alg.derivative(Vector)
    assert d.algebra is alg
    assert same((d * product(x, None))(y), -x)


def test_derivative_on_selected_vector_space(pga3d):
    @pga3d.geometric_function
    def identity(v):
        return v

    x = pga3d.evector([1, 2, 3])
    d = pga3d.derivative(Vector)
    dimension = pga3d.scalar([3])
    assert same((pga3d.derivative(EVector) * identity)(x), dimension)
    assert same((d * identity(EVector))(x), dimension)
    full_contraction = sum(dual * basis for dual, basis in zip(pga3d.reciprocal_frame, pga3d.frame))
    assert same((d * identity)(x), full_contraction)


def test_identity_field(vectors):
    x, *_ = vectors
    d = alg.derivative(Vector)
    assert same((d * identity)(x), alg.scalar([3]))
    assert same((d | identity)(x), alg.scalar([3]))
    assert same((identity | d)(x), alg.scalar([3]))
    assert same((d ^ identity)(x), alg.scalar([0]))


def test_outer_derivative_operand_order(vectors):
    x, *_ = vectors
    d = alg.derivative(Vector)
    e1, e2 = alg.blades.e1, alg.blades.e2

    @alg.geometric_function
    def shear(x):
        return (x | e1) * e2

    assert same((d ^ shear)(x), e1 ^ e2)
    assert same((shear ^ d)(x), e2 ^ e1)


def test_square_derivative(vectors):
    x, *_ = vectors
    dq = alg.derivative(Vector) * square
    assert dq.arity == 1
    assert same(dq(x), 2 * x)


def test_derivative_at_value(vectors):
    x, y, _, _ = vectors
    assert same(alg.derivative(x) * square, 2 * x)
    bound = product * alg.derivative(x)
    assert bound.arity == 1
    assert same(bound(y), (product * alg.derivative(Vector))(x, y))
    assert same((alg.derivative(None, y) * product)(x), -x)


def test_laplacian(vectors):
    x, *_ = vectors
    d = alg.derivative(Vector)
    laplacian = ((d * d) * square)(x)
    assert same(laplacian, alg.scalar([6]))
    assert same((d * (d * square))(x), laplacian)
    assert same(((d | d) * square)(x), laplacian)
    assert same(((d ^ d) * square)(x), alg.scalar([0]))


def test_ordered_derivatives(vectors):
    x, y, _, _ = vectors
    dx = alg.derivative(Vector)
    dy = alg.derivative(None, Vector)
    xy = ((dx * dy) * product)(x, y)
    yx = ((dy * dx) * product)(x, y)
    assert same(xy, alg.scalar([-3]))
    assert same(yx, alg.scalar([9]))
    assert same(xy, (dx * (dy * product))(x, y))
    assert same(yx, (dy * (dx * product))(x, y))


def test_partial_differentials_of_sandwich(vectors):
    x, y, a, b = vectors
    assert same(sandwich.differential(x)(a, y), a * y * x + x * y * a)
    assert same(sandwich.differential(None, y)(x, b), x * b * x)


def test_mixed_differential_of_sandwich(vectors):
    x, y, a, b = vectors
    assert same(sandwich.differential(x, y)(a, b), a * b * x + x * b * a)


def test_vector_derivatives_of_sandwich(vectors):
    x, y, *_ = vectors
    dx = alg.derivative(Vector)
    dy = alg.derivative(None, Vector)
    assert same((dx * sandwich)(x, y), 4 * y * x + 2 * (x | y))
    assert same((sandwich * dx)(x, y), 4 * x * y + 2 * (x | y))
    assert same((dy * sandwich)(x, y), -x * x)
    assert same((sandwich * dy)(x, y), -x * x)
    assert same((dx | sandwich)(x, y), 6 * (x | y))
    assert same((sandwich | dx)(x, y), 6 * (x | y))
    assert same((dx ^ sandwich)(x, y), 4 * (y ^ x))
    assert same((sandwich ^ dx)(x, y), 4 * (x ^ y))


def test_sandwich_derivatives_at_values(vectors):
    x, y, *_ = vectors
    dx = alg.derivative(x)
    dy = alg.derivative(None, y)
    assert same((dx * sandwich)(y), 4 * y * x + 2 * (x | y))
    assert same((sandwich * dx)(y), 4 * x * y + 2 * (x | y))
    assert same((dy * sandwich)(x), -x * x)
    assert same((sandwich * dy)(x), -x * x)


def test_composed_derivatives_of_sandwich(vectors):
    x, y, *_ = vectors
    dx = alg.derivative(Vector)
    dy = alg.derivative(None, Vector)
    assert same(((dx * dy) * sandwich)(x, y), -2 * x)
    assert same(((dy * dx) * sandwich)(x, y), 14 * x)
    assert same(((dx | dx) * sandwich)(x, y), -2 * y)
    assert same(((dy | dy) * sandwich)(x, y), alg.scalar([0]))


@alg.geometric_function
def area(a, b):
    return a ^ b


def test_raw_simplicial_wedges(vectors):
    x, y, *_ = vectors
    da = alg.derivative(Vector)
    db = alg.derivative(None, Vector)
    assert same(((da ^ da) * area)(x, y), alg.scalar([0]))
    assert same(((db ^ da) * area)(x, y), alg.scalar([6]))
    assert same(((da ^ db) * area)(x, y), alg.scalar([-6]))


def test_normalized_simplicial_operator(vectors):
    x, y, *_ = vectors
    da = alg.derivative(Vector)
    db = alg.derivative(None, Vector)
    raw = db ^ da
    s = raw / 2
    assert same((s * area)(x, y), alg.scalar([3]))
    assert same((s * sandwich)(x, y), 4 * x)
    expected = (raw * area)(x, y)
    assert same(((2 * s) * area)(x, y), expected)
    assert same(((s * 2) * area)(x, y), expected)


def test_scaling_operator_by_scalar_coefficient(vectors):
    x, *_ = vectors
    c = x.e1
    d = alg.derivative(Vector)
    assert same(((c * d) * square)(x), (2 * x) * c)
    assert same(((d * c) * square)(x), (2 * x) * c)


def test_vector_coefficient_operand_order(vectors):
    x, _, a, _ = vectors
    d = alg.derivative(Vector)
    assert same(((a * d) * identity)(x), 3 * a)
    assert same(((d * a) * identity)(x), -a)


def test_directional_operator_on_square(vectors):
    x, _, a, _ = vectors
    d = alg.derivative(Vector)
    result = ((a | d) * square)(x)
    assert same(result, square.differential(x)(a))
    assert same(result, a * x + x * a)
