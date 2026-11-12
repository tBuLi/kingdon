"""
Maps from a kernel: `alg.bivector(K, Vector, Vector)`. K has shape (n_free_out, *n_layout_in, *batch), with input axes in layout order.
Expected results are hand calculations with numpy on the kernel, or the Map the kernel came from.
"""
import numpy as np
import pytest
import sympy

from kingdon import Algebra, Bivector, MultiVector, Point, Translation, Vector

from .maps_helpers import same, sample

K2 = np.array([[[1., 2.], [3., 4.]]])
M3 = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 10.]])


@pytest.fixture
def alg():
    return Algebra(2)


@pytest.fixture
def vga3d():
    return Algebra(3)


@pytest.fixture
def pga3d():
    return Algebra.fromname('3DPGA')


def test_kernel_with_input_types_creates_a_map_of_the_output_type(alg, vga3d):
    a, b = sample(alg.vector), sample(alg.vector)
    out = alg.bivector(K2, Vector, Vector)(a, b)
    assert isinstance(out, Bivector)
    assert np.allclose(out.e12, np.einsum('oij,i,j->o', K2, a.values(), b.values())[0])
    n, c = vga3d.vector(M3, Vector), sample(vga3d.vector)
    assert same(n(c), vga3d.vector(M3 @ c.values()))


def test_map_from_a_kernel_behaves_like_any_other_map(alg):
    n = alg.bivector(K2, Vector, Vector)
    a, b = sample(alg.vector), sample(alg.vector)
    assert type(n(a)) is type(n)
    assert same(n(a)(b), n(a, b))
    assert same(n(None, b)(a), n(a, b))
    assert n.ismultilinear is True
    assert np.allclose(n.kernel.values(), K2)
    with pytest.raises(TypeError):
        n(sample(alg.bivector), b)


def test_input_axes_follow_the_layout_order_and_include_fixed_components(pga3d):
    K = np.arange(1., 17.).reshape(4, 4)
    p = sample(pga3d.point)
    out = pga3d.vector(K, Point)(p)
    coefficients = [getattr(p, pga3d.bin2canon[key]) for key in p.type_layout]
    assert np.allclose([getattr(out, blade) for blade in ('e1', 'e2', 'e3', 'e0')], K @ coefficients)


def test_map_from_a_kernel_prints_its_name_or_that_of_the_constructor(alg):
    assert repr(alg.bivector(K2, Vector, Vector, name='n')) == 'n(Vector, Vector) -> Bivector'
    assert repr(alg.bivector(K2, Vector, Vector)) == 'bivector(Vector, Vector) -> Bivector'
    assert repr(alg.evenmv(np.ones((2, 2)), Vector)).startswith('evenmv(')
    assert repr(alg.pseudoscalar(np.ones((1, 2)), Vector)).startswith('pseudoscalar(')


def test_kernel_with_the_wrong_shape_raises_value_error(alg, vga3d, pga3d):
    alg.bivector(K2, Vector, Vector)
    for shape in ((2, 2, 2), (1, 2), (1, 3, 2)):
        with pytest.raises(ValueError):
            alg.bivector(np.ones(shape), Vector, Vector)
    with pytest.raises(ValueError):
        pga3d.vector(np.ones((4, 3)), Point)
    with pytest.raises(ValueError):
        vga3d.vector(np.ones((3, 3)), Vector, keys=('e1', 'e2'))


def test_batched_kernel_gives_a_batched_map(alg):
    K = np.random.default_rng(0).normal(size=(1, 2, 2, 5))
    n = alg.bivector(K, Vector, Vector)
    a, b = sample(alg.vector), sample(alg.vector)
    out = n(a, b)
    assert n.shape == (5,)
    assert out.shape == (5,)
    assert np.allclose(out.e12, np.einsum('oijn,i,j->n', K, a.values(), b.values()))
    assert np.allclose(n.kernel.values(), K)


def test_kernel_with_sympy_entries_gives_a_symbolic_map(alg):
    s, t = sympy.symbols('s t')
    n = alg.bivector(np.array([[[s, 0], [0, t]]], dtype=object), Vector, Vector)
    out = n(alg.vector([2., 3.]), alg.vector([5., 7.]))
    assert out.issymbolic
    assert sympy.simplify(out.e12 - (10 * s + 21 * t)) == 0
    assert n.kernel.values().dtype == object


def test_sparse_input_to_a_map_from_a_kernel_uses_the_columns_of_its_keys(vga3d):
    a = vga3d.vector(e2=2., e3=3.)
    assert same(vga3d.vector(M3, Vector)(a), vga3d.vector(M3[:, 1] * 2. + M3[:, 2] * 3.))


def test_keys_select_sparse_output_blades(vga3d):
    a = sample(vga3d.vector)
    out = vga3d.vector(M3[[0, 2]], Vector, keys=('e1', 'e3'))(a)
    assert out.e2 == 0
    assert np.allclose([out.e1, out.e3], M3[[0, 2]] @ a.values())


def test_output_type_with_a_fixed_component_raises_type_error(pga3d):
    pga3d.vector(np.ones((4, 4)), Vector)
    with pytest.raises(TypeError):
        pga3d.point(np.ones((3, 4)), Vector)


def test_round_trip_reproduces_the_map(alg, pga3d):
    @alg.add_operator(symbolic=True)
    def f(a, b):
        return a * b

    a, b = sample(alg.multivector), sample(alg.multivector)
    assert same(alg.multivector(f.kernel.values(), MultiVector, MultiVector)(a, b), f(a, b))
    k = alg.sp.kernel
    assert same(alg.multivector(k.values(), MultiVector, MultiVector, keys=k.keys())(a, b), alg.sp(a, b))
    p, q = sample(pga3d.point), sample(pga3d.point)
    assert same(pga3d.bivector(pga3d.rp(Point, Point).kernel.values(), Point, Point)(p, q), p & q)


def test_values_with_positional_keys_keep_working(vga3d):
    """ No existing test passes `keys` positionally, and the kernel constructor changes that slot. """
    a = vga3d.multivector([1., 2.], ('e1', 'e23'))
    assert a.e1 == 1. and a.e23 == 2.


def test_calling_a_kernel_with_multivectors_contracts_them(alg):
    K = alg.bivector(K2)
    a, b = sample(alg.vector), sample(alg.vector)
    assert same(K(a, b), K(type(a), type(b))(a, b))
    assert np.allclose(K(a, b).e12, np.einsum('oij,i,j->o', K2, a.values(), b.values())[0])
    assert same(K(Vector, b)(a), K(a, b))
    assert same(K(a)(b), K(a, b))


def test_kernel_of_a_quotient_of_points_contracts_to_a_translation():
    """ A Point has a fixed component, so `p / q` has no denominator and is linear in both. """
    pga2d = Algebra.fromname('2DPGA')
    m = pga2d.div(Point, Point)
    K = m.kernel
    p, q = sample(pga2d.point), sample(pga2d.point)
    assert m.ismultilinear is True
    assert type(K) is Translation
    assert type(K(p, q)) is Translation
    assert same(K(p, q), p / q)
    assert same(K(p, q), K(type(p), type(q))(p, q))
