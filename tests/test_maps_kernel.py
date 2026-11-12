"""
Multilinearity, the kernel and the shape of a Map.

The kernel's values have shape (n_out, *inputs, *batch) and its multivector shape is (*inputs, *batch).
Input axes follow the layout of the input type, fixed components included, while the output axis covers only free components.
"""
import numpy as np
import pytest
from array_api_compat import array_namespace

from kingdon import Algebra, Bireflection, Bivector, MultiVector, Point, Vector

from . import test_array
from .maps_helpers import fails_loudly, same, sample

xp = test_array.xp


@pytest.fixture
def alg():
    return Algebra(2)


@pytest.fixture
def vga3d():
    return Algebra(3)


@pytest.fixture
def pga3d():
    return Algebra.fromname('3DPGA')


@pytest.fixture
def symbolic():
    return True


@pytest.fixture
def f(alg, symbolic):
    @alg.add_operator(symbolic=symbolic)
    def f(a, b, c):
        return a * b * c

    return f


def basis(alg, constructor):
    """ The basis blades of a layout in layout order, fixed components included, as untyped multivectors. """
    x = constructor(name='x')
    return [alg.multivector(keys=(k,), values=[1.]) for k in (x.type_layout or x.keys())]


def coefficients(mv, keys):
    return [getattr(mv, mv.algebra.bin2canon[key]) for key in keys]


def test_ismultilinear_reports_linearity_in_each_open_argument(alg, f):
    """ The constant term keeps every degree below two, and a kernel would silently lose it. """
    @alg.add_operator(symbolic=True)
    def affine(a, b):
        return a * b + 1

    assert f.ismultilinear is True
    for m in (alg.add, alg.square, alg.inv, affine):
        assert m.ismultilinear is False


def test_curried_arguments_do_not_count_towards_multilinearity(vga3d):
    x = sample(vga3d.vector)
    assert vga3d.sw(sample(vga3d.bireflection)).ismultilinear is True
    assert vga3d.sw(Bireflection, Vector).ismultilinear is False
    assert vga3d.div(None, x).ismultilinear is True
    assert vga3d.div(x).ismultilinear is False


def test_errors_from_the_symbolic_pass_propagate(alg):
    with pytest.raises(TypeError, match='versor'):
        alg.sw.ismultilinear


def test_ismultilinear_is_checked_only_when_asked(alg):
    """ The check is a symbolic pass through the operator, so a second pass before asking would be the check. """
    calls = []

    @alg.add_operator(symbolic=True)
    def nonlinear(a):
        calls.append(1)
        return a * a

    m = nonlinear(Vector)
    m(sample(alg.vector))
    assert len(calls) == 1
    assert m.ismultilinear is False


def test_kernel_is_a_multivector_of_the_output_type_with_one_axis_per_input(f):
    k = f(Vector, Vector, Bivector).kernel
    assert type(k) is Bireflection
    assert k.shape == (2, 2, 1)


def test_kernel_entries_equal_the_map_on_basis_blades(vga3d):
    m = vga3d.gp(Vector, Bivector)
    k = m.kernel
    for i, e_i in enumerate(basis(vga3d, vga3d.vector)):
        for j, e_j in enumerate(basis(vga3d, vga3d.bivector)):
            assert same(k[i, j], m(e_i, e_j))


def test_rotation_kernel_matches_a_hand_calculation(alg):
    r, s = 0.6, 0.8
    K0, K1 = r * r - s * s, 2 * r * s
    assert np.allclose(alg.sw(alg.bireflection(e=r, e12=s), Vector).kernel.values(), [[K0, K1], [-K1, K0]])


def test_kernel_with_a_curried_denominator_equals_the_map_on_basis_blades(vga3d):
    x = sample(vga3d.vector)
    k = vga3d.div(None, x).kernel
    for i, e_i in enumerate(basis(vga3d, vga3d.multivector)):
        assert same(k[i], e_i / x)


@pytest.mark.parametrize('symbolic', [True, False], ids=['curried', 'partial application'])
def test_kernel_of_a_curried_batch_keeps_its_batch(alg, f):
    g = f(sample(alg.vector, 10))
    k = g.kernel
    blades = basis(alg, alg.multivector)
    assert repr(k.shape) == 'MultiVector[(4, 4, 10)]'
    assert k[1, 2].shape == (10,)
    assert same(k[1, 2], g(blades[1], blades[2]))


def test_kernel_of_a_zero_map_is_an_array_with_the_shape_of_its_inputs():
    k = Algebra(4).sp(Vector, Bivector).kernel
    assert k.shape == (4, 6)
    assert isinstance(k.values(), np.ndarray)


def test_kernel_of_a_curried_array_stays_in_the_library_of_that_array(alg, xp):
    R = sample(alg.bireflection, 5, xp=xp)
    k = alg.sw(R, Vector).kernel
    assert array_namespace(k.values()) == array_namespace(R.values())
    assert k.shape == (2, 5)
    for i, e_i in enumerate(basis(alg, alg.vector)):
        assert same(k[i], R >> e_i)


def test_kernel_input_axes_include_fixed_components(pga3d):
    p, q = sample(pga3d.point), sample(pga3d.point)
    m = pga3d.rp(Point, Point)
    k = m.kernel
    assert same(m(p, q), p & q)
    assert k.shape == (4, 4)
    assert np.allclose(np.einsum('oij,i,j->o', k.values(), coefficients(p, p.type_layout), coefficients(q, q.type_layout)), coefficients(p & q, k.keys()))


def test_kernel_output_axis_covers_only_free_components(pga3d):
    T, p = sample(pga3d.translation), sample(pga3d.point)
    k = pga3d.sw(T, Point).kernel
    assert type(k) is Point
    assert k.shape == (4,)
    assert k.values().shape == (3, 4)
    assert np.allclose(k.values() @ coefficients(p, p.type_layout), coefficients(T >> p, k.keys()))


def test_kernel_of_a_map_that_is_not_multilinear_raises_type_error(alg):
    assert alg.add.ismultilinear is False
    with pytest.raises(TypeError):
        alg.add.kernel


def test_list_returning_operators_raise_on_ismultilinear_and_kernel(alg, f):
    @alg.add_operator(symbolic=True)
    def list_gp(a, b) -> list[MultiVector]:
        return [a * b, b * a]

    assert f.ismultilinear is True
    m = list_gp(Vector, Vector)
    with fails_loudly():
        m.ismultilinear
    with fails_loudly():
        m.kernel


@pytest.mark.parametrize('symbolic', [True, False], ids=['curried', 'partial application'])
def test_shape_is_the_broadcast_of_the_curried_shapes_with_the_output_type(alg, f):
    assert f(sample(alg.vector, 3, 1), sample(alg.vector, 4)).shape == (3, 4)
    assert repr(alg.sw(sample(alg.bireflection, 10), Vector).shape) == 'Vector[(10,)]'


def test_non_broadcastable_curried_arguments_raise_at_currying(alg, f):
    x, y = sample(alg.vector, 5), sample(alg.vector, 3)
    f(x)
    with fails_loudly():
        f(x, y)


def test_curried_map_in_a_large_algebra_keeps_its_kernel():
    alg = Algebra(7)

    @alg.add_operator(symbolic=True)
    def product(a, b):
        return a * b

    x = sample(alg.vector)
    k = product(x).kernel
    assert k.shape == (128,)
    assert same(k[3], x * basis(alg, alg.multivector)[3])


def test_ismultilinear_is_in_homogeneous_coordinates_for_types_with_a_fixed_component():
    """ A fixed component counts as the one factor of its argument, so what is affine in the free components of a Point is linear in its layout. """
    pga2d = Algebra.fromname('2DPGA')
    for m in (pga2d.gp, pga2d.div, pga2d.add, pga2d.sub):
        assert m(Point, Point).ismultilinear is True
    assert pga2d.add.ismultilinear is False
    assert pga2d.add(Vector, Vector).ismultilinear is False
