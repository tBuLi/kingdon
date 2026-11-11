"""
The outermorphism: a linear Map from vectors to vectors extended to all grades, such that f(a ^ b) == f(a) ^ f(b).

`f.outermorphism` only exists when `f` has one open argument, declared Vector, is linear and returns a Vector.
"""
import numpy as np
import pytest

from kingdon import Algebra, Bivector, Vector

from .maps_helpers import rng, same, sample


@pytest.fixture
def alg():
    return Algebra.fromname('3DPGA')


@pytest.fixture
def symbolic():
    return True


@pytest.fixture
def curried():
    return False


@pytest.fixture
def f(alg, symbolic, curried):
    @alg.add_operator(symbolic=symbolic)
    def f(a: Vector) -> Vector:
        return a + (alg.blades.e12 | a)

    @alg.add_operator(symbolic=symbolic)
    def g(a: Vector, B) -> Vector:
        return a + (B | a)

    return g(None, alg.blades.e12) if curried else f


def vectors(alg, n):
    return [sample(alg.vector) for _ in range(n)]


@pytest.mark.parametrize('symbolic, curried', [(True, False), (False, False), (False, True)], ids=['symbolic', 'recorded', 'partial application'])
def test_wedge_maps_to_the_wedge_of_the_images(alg, f):
    a, b, c = vectors(alg, 3)
    assert same(f.outermorphism(a ^ b), f(a) ^ f(b))
    assert same(f.outermorphism(a ^ b ^ c), f(a) ^ f(b) ^ f(c))
    with pytest.raises(TypeError):
        f(a ^ b)


def test_pseudoscalar_scales_by_the_determinant_of_the_kernel(alg):
    M = rng.uniform(0.5, 2, (4, 4))
    assert same(alg.vector(M, Vector).outermorphism(alg.pss), float(np.linalg.det(M)) * alg.pss)


def test_scalars_map_to_themselves_and_mixed_grades_distribute(alg, f):
    a, b, c = vectors(alg, 3)
    s = alg.scalar([3.])
    assert same(f.outermorphism(a), f(a))
    assert same(f.outermorphism(s), s)
    assert same(f.outermorphism(s + a + (b ^ c)), s + f(a) + (f(b) ^ f(c)))


def test_blade_with_a_named_order_gets_its_sign_right(alg, f):
    e0, e1, e2, e3 = (f(alg.vector(**{blade: 1.})) for blade in ('e0', 'e1', 'e2', 'e3'))
    assert same(f.outermorphism(alg.blades.e31), e3 ^ e1)
    assert same(f.outermorphism(alg.blades.e021), e0 ^ e2 ^ e1)


def test_outermorphism_of_curried_and_composed_builtins(alg):
    a, b = vectors(alg, 2)
    R, x, p = (a * b).normalized(), sample(alg.multivector), sample(alg.point)
    rotate = R >> Vector
    assert same(rotate.outermorphism(a ^ b), R >> (a ^ b))
    assert same(rotate.outermorphism(alg.blades.e31), R >> alg.blades.e31)
    assert same(rotate.outermorphism(p), R >> p)
    assert same(rotate.outermorphism(x), R >> x)
    assert same((2 * rotate).outermorphism(a ^ b), 4 * (R >> (a ^ b)))
    assert same(alg.involute(Vector).outermorphism(x), x.involute())


def test_kernel_on_bivectors_is_the_second_compound_of_the_kernel():
    """ Each entry is the minor of the rows and columns that the output and input blade name. """
    alg = Algebra(3)

    @alg.add_operator(symbolic=True)
    def f(a: Vector) -> Vector:
        return a + (alg.blades.e12 | a)

    M = f.kernel.values()
    k = f.outermorphism(Bivector).kernel
    pairs = {3: (0, 1), 5: (0, 2), 6: (1, 2)}
    for row, key in enumerate(k.keys()):
        for column, blade in enumerate(alg.bivector(name='x').keys()):
            r1, r2 = pairs[key]
            c1, c2 = pairs[blade]
            assert np.isclose(k.values()[row, column], M[r1, c1] * M[r2, c2] - M[r1, c2] * M[r2, c1])


def test_not_outermorphisms(alg):
    @alg.add_operator(symbolic=True)
    def too_many_arguments(a: Vector, b: Vector):
        return a

    @alg.add_operator(symbolic=True)
    def wrong_argument_type(a: Bivector):
        return a

    @alg.add_operator(symbolic=True)
    def not_linear(a: Vector):
        return a ** 2

    @alg.add_operator(symbolic=True)
    def wrong_output(a: Vector) -> Bivector:
        return alg.blades.e12

    @alg.add_operator(symbolic=True)
    def other_output(a: Vector):
        return a ^ alg.blades.e3

    assert not_linear.ismultilinear == False
    for m in [too_many_arguments, wrong_argument_type, not_linear, wrong_output, other_output, alg.involute]:
        with pytest.raises(TypeError):
            m.outermorphism


def test_add_operator_has_no_outermorphism_keyword(alg):
    def identity(a):
        return a

    alg.add_operator(identity)
    with pytest.raises(TypeError):
        alg.add_operator(identity, outermorphism=True)
