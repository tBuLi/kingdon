"""Public geometric calculus identities from docs/calculus.md."""
import gc
import weakref
from functools import partial

import numpy as np
import pytest

from kingdon import Algebra, Bireflection, Bivector, EVector, MultiVector, Scalar, Vector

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


@pytest.fixture(params=[False, True], ids=['recorded', 'symbolic'])
def symbolic(request):
    return request.param


@pytest.fixture
def gf(symbolic):
    """ Makes geometric functions of `alg`, recorded or symbolically optimized. """
    return partial(alg.geometric_function, symbolic=symbolic)


def test_directional_derivative_releases_curried_array():
    f = alg.geometric_function(lambda x: x * x)
    d = alg.derivative(Vector)
    a = alg.vector(np.ones((3, 4)))
    derivative = (a | d) * f
    # Currying copies the array, so track the copy held by the derivative.
    coefficient = weakref.ref(derivative.arguments[-1].e1)
    del derivative
    gc.collect()
    assert coefficient() is None


def test_mixed_directional_derivative(vectors, gf):
    x, y, a, b = vectors
    sandwich = gf(lambda x, y: x * y * x)
    dx, dy = alg.derivative(Vector), alg.derivative(None, Vector)
    assert same(((b | dy) * ((a | dx) * sandwich))(x, y), a * b * x + x * b * a)


def test_derivative_over_user_defined_type(symbolic):
    class Paravector(MultiVector):
        layout = {'e': ..., 'e1': ..., 'e2': ..., 'e3': ...}

    algebra = Algebra(3, extra_types=[Paravector])
    sandwich = algebra.geometric_function(lambda x, y: x * y * x, symbolic=symbolic)
    x, a, y = algebra.paravector([2., 1.5, 2., -1.]), algebra.paravector([1., -1., 3., 0.5]), algebra.vector([2., -1., 3.])
    d = algebra.derivative(Paravector)
    assert same((a.sp(d) * sandwich)(x, y), a * y * x + x * y * a)


def test_vector_derivatives(vectors, gf):
    x, y, *_ = vectors
    product, sandwich = gf(lambda x, y: x * y), gf(lambda x, y: x * y * x)
    dx = alg.derivative(Vector)
    dy = alg.derivative(None, Vector)
    assert same((dx * product)(x, y), 3 * y)
    assert same((product * dx)(x, y), -y)
    assert same((dy * product)(x, y), -x)
    assert same((product * dy)(x, y), 3 * x)
    assert same((dx * sandwich)(x, y), 4 * y * x + 2 * (x | y))
    assert same((sandwich * dx)(x, y), 4 * x * y + 2 * (x | y))
    assert same((dy * sandwich)(x, y), -x * x)
    assert same((dx | sandwich)(x, y), 6 * (x | y))
    assert same((dx ^ sandwich)(x, y), 4 * (y ^ x))
    assert same((sandwich ^ dx)(x, y), 4 * (x ^ y))


def test_vector_derivatives_of_kernel(vectors):
    x, y, *_ = vectors
    dx = alg.derivative(Vector)
    dy = alg.derivative(None, Vector)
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


def test_multivector_derivative_of_square(gf):
    """ For an even X = x + B in 3D, ∂_X X² = 4X + Σ_K e^K X e_K = 8x + 4B. """
    X = alg.bireflection(name='X')
    assert same((alg.derivative(Bireflection) * gf(lambda x: x * x))(X), 4 * X + 4 * X.grade(0))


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


def test_derivative_at_value(vectors):
    x, y, _, _ = vectors
    dq = alg.derivative(Vector) * square
    assert dq.degree == 1
    assert same(dq(x), 2 * x)
    assert same(alg.derivative(x) * square, 2 * x)
    bound = product * alg.derivative(x)
    assert bound.degree == 1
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


def test_composed_derivatives(vectors, gf):
    x, y, *_ = vectors
    sandwich = gf(lambda x, y: x * y * x)
    dx = alg.derivative(Vector)
    dy = alg.derivative(None, Vector)
    assert same(((dx * dy) * sandwich)(x, y), -2 * x)
    assert same((dx * (dy * sandwich))(x, y), -2 * x)
    assert same(((dy * dx) * sandwich)(x, y), 14 * x)
    assert same((dy * (dx * sandwich))(x, y), 14 * x)
    assert same(((dx | dx) * sandwich)(x, y), -2 * y)
    assert same(((dy | dy) * sandwich)(x, y), alg.scalar([0]))


@alg.geometric_function
def area(a, b):
    return a ^ b


def test_simplicial_operator(vectors):
    x, y, *_ = vectors
    da = alg.derivative(Vector)
    db = alg.derivative(None, Vector)
    assert same(((da ^ da) * area)(x, y), alg.scalar([0]))
    assert same(((da ^ db) * area)(x, y), alg.scalar([-6]))
    s = (db ^ da) / 2
    assert same((s * area)(x, y), alg.scalar([3]))
    assert same((s * sandwich)(x, y), 4 * x)


def test_constant_coefficients(vectors):
    x, _, a, _ = vectors
    c = x.e1
    d = alg.derivative(Vector)
    assert same(((c * d) * square)(x), (2 * x) * c)
    assert same(((d * c) * square)(x), (2 * x) * c)
    assert same(((a * d) * identity)(x), 3 * a)
    assert same(((d * a) * identity)(x), -a)
    assert same(((d / a) * identity)(x), ((d * a.inv()) * identity)(x))


def test_directional_operator_on_square(vectors):
    x, _, a, _ = vectors
    d = alg.derivative(Vector)
    assert same(((a | d) * square)(x), a * x + x * a)


def test_operator_grades():
    dx, dy = alg.derivative(Vector), alg.derivative(None, Vector)
    a = alg.blades.e1
    assert dx.grades == (1,)
    assert (a | dx).grades == (0,)
    assert (dx * dx).grades == (0,)
    assert (dx ^ dx).grades == ()
    assert (dx * dy).grades == (0, 2)
    assert ((dy ^ dx) / 2).grades == (2,)
    assert (a + dx).grades == (1,)


def test_specialized_field_grades_and_degree():
    e1 = alg.blades.e1
    f = product(Vector, Vector)
    assert same(f(e1, e1), alg.scalar([1]))
    assert f.grades == (0, 2)
    d = alg.derivative(Vector)
    field = identity(Vector)
    assert (field * field).degree == 2
    assert (d * field).degree == 1
    assert ((e1 | d) * field).grades == (1,)
    assert identity.grades == tuple(range(alg.d + 1))

    a = Algebra(2, full_layout=True, extra_types=[{'name': 'Offset', 'layout': {'e': 1, 'e1': ...}}])
    offset = a.geometric_function(lambda x: a.multivector([1, x.e1, 0, 0]), symbolic=True)
    zero = a.geometric_function(lambda x: x.grade(2), symbolic=True)
    assert offset(Vector).grades == (0, 1)
    assert zero(Vector).grades == zero(a.vector([1, 2])).grades == (0,)


def test_operator_grade_projection():
    dx, dy = alg.derivative(Vector), alg.derivative(None, Vector)
    x, y = alg.vector(name='x'), alg.vector(name='y')
    projected = ((dx * dy).grade(2) * area)(x, y)
    assert same(projected, ((dx ^ dy) * area)(x, y))


def test_rotation_of_vector_derivative(vga2d):
    e1, e2 = vga2d.frame
    e12 = e1 ^ e2
    R = (1 - e12) / np.sqrt(2)
    d = vga2d.derivative(Vector)
    x, a = vga2d.vector(name='x'), vga2d.vector(name='a')

    @vga2d.geometric_function
    def coordinate(x):
        return e1 | x

    @vga2d.geometric_function
    def position(x):
        return x

    assert same(R >> e1, e2)
    assert same((d * coordinate)(x), e1)
    assert same(((R >> d) * coordinate)(x), e2)
    assert same(((R >> d) * position)(x), -2 * e12)
    assert same(((R >> d) * (R >> position))(x), vga2d.scalar([2]))
    for field in (coordinate, position):
        rotated = (((R >> a) | (R >> d)) * field)(x)
        invariant = ((R >> (a | d)) * field)(x)
        assert same(rotated, invariant)
        assert same(invariant, ((a | d) * field)(x))

    @vga2d.geometric_function
    def quadratic(x):
        return x * x

    assert same(((d ^ (R >> d)) * quadratic)(x), 4 * e12)


@pytest.mark.parametrize('name', ['gp', 'ip', 'op', 'cp', 'acp', 'lc', 'rc', 'sp', 'rp'])
def test_bilinear_derivative_on_either_side(name, gf):
    e1, e2, e3 = alg.frame
    x = alg.vector(name='x')
    image = 1 + e1 + e2 + (e2 ^ e3) + alg.pss
    field = gf(lambda x: (x | x) * image)
    d = alg.derivative(Vector)
    operation = getattr(alg, name)
    assert same(operation(d, field)(x), operation(2 * x, image))
    assert same(operation(field, d)(x), operation(image, 2 * x))
    assert same(getattr(d, name)(field)(x), operation(d, field)(x))


def test_operator_sum_has_order_zero_term():
    a, x = alg.vector(name='a'), alg.vector(name='x')
    d = alg.derivative(Vector)
    assert same(((a + d) * identity)(x), a * x + (d * identity)(x))
    assert same((identity * (a + d))(x), x * a + (identity * d)(x))

    @alg.geometric_function
    def constant(x):
        return a

    assert same(((a + d) * constant)(x), a * a)


def test_absent_independent_argument():
    x, y = alg.vector(name='x'), alg.vector(name='y')
    dx, dy = alg.derivative(Vector), alg.derivative(None, Vector)
    zero = alg.scalar([0])
    for derivative in (dy, dx * dy, dy ^ dy, alg.derivative(None, y)):
        field = derivative * square
        assert field.degree == 1
        assert same(field(x), zero)
    assert same(((dx + dy) * square)(x), (dx * square)(x))


def test_derivative_of_plane_specialization():
    class Vector2D(Vector):
        layout = {'e1': ..., 'e2': ...}

    algebra = Algebra(3, extra_types=[Vector2D])
    e1, _, e3 = algebra.frame
    x = algebra.vector2d(name='x')
    d = algebra.derivative(Vector)

    @algebra.geometric_function
    def position(x):
        return x

    plane = position(Vector2D)
    assert same((d * plane)(x), algebra.scalar([2]))
    assert same(((e1 | d) * plane)(x), e1)
    assert same(((e3 | d) * plane)(x), algebra.scalar([0]))
    full_x = algebra.vector([x.e1, x.e2, 0])
    assert same((d * position(Vector))(full_x), algebra.scalar([3]))


@pytest.mark.parametrize('symbolic', [True, False], ids=['symbolic', 'recorded'])
def test_torus_knot_velocity_is_directional_derivative(symbolic):
    """
    In Look Ma, No Trigonometry the torus knot is K(t) = T(tp, tq). At
    x = ta in parameter space, with a = p e1 + q e2, its velocity is the
    directional derivative (a·∂)T.
    """
    class Parameters(Vector):
        layout = {'e1': ..., 'e2': ...}

    pga = Algebra(3, 0, 1, extra_types=[Parameters])
    e1, e2, e01, e12, e13 = pga.blades.e1, pga.blades.e2, pga.blades.e01, pga.blades.e12, pga.blades.e13

    def circle(u: float, axis: Bivector, radius: float) -> Bireflection:
        return (np.pi * u * axis).exp() * (radius / 2 * e01).exp()

    @pga.geometric_function(symbolic=True)
    def torus(x: Parameters):
        return circle(x | e1, e12, 1) * circle(x | e2, e13, 0.25)

    p, q, t = 2, 3, 0.3
    a = pga.parameters([p, q])
    grad = pga.derivative(Vector)
    # A circle C(u) = exp(πu axis) T_r has derivative π axis C(u).
    knot_velocity = p * np.pi * e12 * torus(t * a) + q * circle(t * p, e12, 1) * np.pi * e13 * circle(t * q, e13, 0.25)
    assert same(((a | grad) * torus)(t * a), knot_velocity)

    @pga.geometric_function(symbolic=symbolic)
    def knot(t: Scalar):
        return torus(t * a)

    dt = pga.derivative(Scalar)
    assert same((dt * knot)(t), knot_velocity)


@pytest.mark.parametrize("namespace, cos", [({}, np.cos), (np, np.cos), ({'cos': np.sin}, np.sin)])
def test_namespace_overrides_only_supplied_functions(namespace, cos):
    alg = Algebra(1, namespace=namespace)

    @alg.geometric_function(symbolic=True)
    def f(x: Scalar):
        return alg.scalar([alg.codegen.cos(x.e) + alg.codegen.sin(x.e)])

    assert np.isclose(f(0.5).e, cos(0.5) + np.sin(0.5))


def test_array_namespace_keeps_kingdon_functions():
    alg = Algebra(2, namespace=np)
    assert alg.runtime['cos'] is np.cos
    assert alg.runtime['linalg'] is np.linalg

    @alg.geometric_function(symbolic=True)
    def rotor(b: Bivector):
        return b.exp()

    b = alg.bivector(e12=0.5)
    assert same(rotor(b), b.exp())


def test_elementary_function_uses_the_current_runtime_implementation():
    alg = Algebra(1)

    @alg.geometric_function(symbolic=True)
    def f(x: Scalar):
        return alg.scalar([alg.codegen.my_function(x.e)])

    with pytest.raises(NameError):
        f(2)
    alg.runtime['my_function'] = lambda x: x + 1
    assert f(2).e == 3
    alg.runtime['my_function'] = lambda x: x * 2
    assert f(2).e == 4


def test_elementary_function_without_cse():
    alg = Algebra(1, cse=False, namespace={'my_function': lambda x: x + 1})

    @alg.geometric_function(symbolic=True)
    def f(x: Scalar):
        return alg.scalar([alg.codegen.my_function(x.e)])

    assert f(2).e == 3


@pytest.mark.parametrize('register_derivative', [False, True])
def test_elementary_function_only_needs_a_derivative_for_differentiation(register_derivative):
    alg = Algebra(1, namespace={'my_cube': lambda x: x ** 3})
    if register_derivative:
        alg.codegen.register_derivative('my_cube', lambda x: 3 * x ** 2)

    @alg.geometric_function(symbolic=True)
    def f(x: Scalar):
        return alg.scalar([alg.codegen.my_cube(x.e)])

    assert f(2).e == 8
    if register_derivative:
        assert (alg.derivative(Scalar) * f)(2).e == 12
    else:
        with pytest.raises(TypeError):
            (alg.derivative(Scalar) * f)(2)


@alg.geometric_function(symbolic=True)
def rotor(x: Vector):
    """ A rotation in the e12 plane by the angle x · e1, which is zero at e2. """
    return ((x | alg.blades.e1) * alg.blades.e12).exp()


def test_symbolic_exp_at_zero_angle():
    assert same(rotor(alg.blades.e2), alg.scalar([1]))


def test_exp_differentiates_at_zero_angle():
    e1, e2, _ = alg.frame
    d = alg.derivative(Vector)
    assert same(((e1 | d) * rotor)(e2), alg.blades.e12)
    # Only x · e1 varies, so twice the vector derivative is e1 e1 e12 e12 R = -R.
    assert same((d * (d * rotor))(e2), alg.scalar([-1]))


def test_nested_directional_derivatives_give_mixed_partials(symbolic):
    e1, e2, _ = alg.frame

    @alg.geometric_function(symbolic=symbolic)
    def f(x: Vector):
        return alg.scalar([alg.codegen.cos((x | e1).e) * (x | e2).e ** 2])

    d1, d2 = e1 | alg.derivative(Vector), e2 | alg.derivative(Vector)
    x = alg.vector([0.3, 1, 0])
    assert same((d2 * (d1 * f))(x), alg.scalar([-2 * np.sin(0.3)]))
    assert same((d1 * (d1 * f))(x), alg.scalar([-np.cos(0.3)]))


def test_chain_rule_through_norm(symbolic):
    vga2d = Algebra(2)
    x = vga2d.vector([3, 4])
    magnitude = vga2d.geometric_function(lambda x: x.norm(), symbolic=symbolic)
    assert same((vga2d.derivative(Vector) * magnitude)(x), x / 5)


def test_variation_along_coordinate_the_point_does_not_store():
    e1, e2, _ = alg.frame
    d = alg.derivative(Vector)
    assert same((d * identity(Vector))(alg.vector({'e1': 1})), alg.scalar([3]))
    assert same(((e2 | d) * identity)(e1), e2)


def test_derivative_space_survives_caching():
    class Vector2D(Vector):
        layout = {'e1': ..., 'e2': ...}

    for order in ((Vector2D, Vector), (Vector, Vector2D)):
        algebra = Algebra(3, extra_types=[Vector2D])

        @algebra.geometric_function
        def position(x):
            return x

        x = algebra.vector([1, 2, 3])
        for space in order:
            assert same((algebra.derivative(space) * position)(x), algebra.scalar([{Vector2D: 2, Vector: 3}[space]]))


def test_grades_of_vector_product_in_large_algebra():
    assert Algebra(7).gp(Vector, Vector).grades == (0, 2)


def test_division_must_give_finite_order():
    x = alg.vector(name='x')
    d = alg.derivative(Vector)
    assert same(((d / (1 + (d ^ d))) * square)(x), (d * square)(x))
    with pytest.raises(TypeError):
        alg.blades.e1 / d


def test_log_differentiates(gf):
    """ log(c + s e12) is atan2(s, c) e12, which differentiates at the identity and past a quarter turn, also twice. """
    e1, e2, _ = alg.frame

    @gf
    def f(x: Vector):
        return ((x | e2) + (x | e1) * alg.blades.e12).log()

    d1, d2 = e1 | alg.derivative(Vector), e2 | alg.derivative(Vector)
    for s, c in ((0., 1.), (0.3, 1.), (0.3, -0.8)):
        x, n = alg.vector([s, c, 0]), s * s + c * c
        assert same((d1 * f)(x), alg.bivector(e12=c / n))
        assert same((d2 * f)(x), alg.bivector(e12=-s / n))
        assert same((d2 * (d1 * f))(x), alg.bivector(e12=(s * s - c * c) / n ** 2))
