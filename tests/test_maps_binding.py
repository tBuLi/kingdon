"""
Binding types and None to a Map: specialization, hints that narrow, return hints and acceptance.

`f(Vector)` raises TypeError before specialization exists, because it calls `Vector()`. So every `pytest.raises(TypeError)` here has a line before it that only works once specialization does.
"""
import pytest

from kingdon import Algebra, Bireflection, Bivector, EVector, MultiVector, Point, Trivector, Vector

from .maps_helpers import same, sample


def add_f(alg, symbolic=True, calls=None):
    calls = [] if calls is None else calls

    @alg.add_operator(symbolic=symbolic)
    def f(a, b, c):
        calls.append(1)
        return a * b * c

    return f


@pytest.fixture
def alg():
    return Algebra(2)


@pytest.fixture
def pga3d():
    return Algebra.fromname('3DPGA')


@pytest.fixture
def x(alg):
    return sample(alg.vector)


@pytest.fixture
def y(alg):
    return sample(alg.vector)


@pytest.fixture
def z(alg):
    return sample(alg.bivector)


@pytest.mark.parametrize('symbolic', [True, False], ids=['symbolic', 'recorded'])
def test_type_narrows_an_argument_without_consuming_it(alg, x, y, z, symbolic):
    m = add_f(alg, symbolic)(Vector, Vector, Bivector)
    assert same(m(x, y, z), x * y * z)
    with pytest.raises(TypeError):
        m(z, y, z)


def test_builtin_operators_specialize(alg, x, y, z):
    R = x * y
    assert same(alg.sw(Bireflection, Vector)(R, x), R >> x)
    m = alg.reverse(Bivector)
    assert same(m(z), ~z)
    with pytest.raises(TypeError):
        m(x)


def test_none_and_multivector_skip_an_unhinted_argument(alg):
    f = add_f(alg)
    assert repr(f(None, Vector)) == repr(f(MultiVector, Vector)) == 'f(MultiVector, Vector, MultiVector)'


def test_map_prints_its_arguments_and_only_a_declared_output_type(alg, x, y, z):
    f = add_f(alg)
    f(x, y, z)
    assert repr(f) == 'f(MultiVector, MultiVector, MultiVector)'

    @alg.add_operator(symbolic=True)
    def g(a: Vector, b: Bivector) -> Vector:
        return a | b

    assert repr(g) == 'g(Vector, Bivector) -> Vector'


def test_repr_of_a_map_never_compiles(alg):
    calls = []
    m = add_f(alg, calls=calls)(Vector, Vector, Bivector)
    compiled = len(calls)
    repr(m)
    assert len(calls) == compiled


def test_empty_call_returns_the_map(alg):
    for f in (add_f(alg), alg.gp, alg.neg):
        assert f() is f


def test_too_many_arguments_raise_type_error_and_only_required_parameters_count_as_arguments(alg):
    """ `ops.ip` also has `diff_func`, which has a default. """
    alg.ip(Vector, Bivector)
    with pytest.raises(TypeError):
        alg.ip(Vector, Bivector, Vector)


def test_specialization_only_narrows(pga3d):
    m = add_f(pga3d)(Vector)
    assert repr(m(EVector)) == 'f(EVector, MultiVector, MultiVector)'
    for not_narrower in (Bivector, MultiVector):
        with pytest.raises(TypeError):
            m(not_narrower)


def test_string_hint_is_the_starting_specialization(alg, x, z):
    @alg.add_operator(symbolic=True)
    def g(a: 'Vector', b):
        return a * b

    assert same(g(x, z), x * z)
    with pytest.raises(TypeError):
        g(z, x)


def test_return_hint_is_checked_at_first_compile(alg, x, y):
    @alg.add_operator(symbolic=True)
    def right(a, b) -> Bireflection:
        return a * b

    @alg.add_operator(symbolic=True)
    def wrong(a, b) -> Vector:
        return a * b

    sparse = alg.vector(e1=2.)
    assert same(right(sparse, sparse), alg.scalar([4.]))
    with pytest.raises(TypeError):
        wrong(x, y)


def test_return_hint_is_still_checked_after_the_kernel(pga3d):
    @pga3d.add_operator(symbolic=True)
    def h(a) -> Point:
        return a

    t = sample(pga3d.trivector)
    m = pga3d.multivector(t.values(), keys=t.keys())
    h(Point).kernel
    with pytest.raises(TypeError):
        h(m)


def test_specialization_accepts_inputs_by_layout_without_casting_them(pga3d):
    @pga3d.add_operator(symbolic=True)
    def identity(a):
        return a

    for declared, a in ((Vector, pga3d.blades.e1 + pga3d.blades.e2), (Vector, pga3d.vector(e1=2.)), (Trivector, sample(pga3d.point))):
        out = identity(declared)(a)
        assert same(out, a)
        assert type(out) is type(identity(a))
        assert out.keys() == identity(a).keys()
    m = identity(Point)
    with pytest.raises(TypeError):
        m(sample(pga3d.trivector))


def test_specialization_is_memoized(alg):
    f = add_f(alg)
    assert f(Vector) is f(Vector)


def test_specialization_shares_the_compile_cache_of_the_map_it_narrows(alg, x, y, z):
    calls = []
    f = add_f(alg, calls=calls)
    f(Vector, Vector, Bivector)(x, y, z)
    f(x, y, z)
    assert len(calls) == 1


def test_specialization_on_a_type_not_declared_on_the_algebra_raises_type_error(alg):
    alg7 = Algebra(7)
    f, large, y = add_f(alg), add_f(alg7), sample(alg7.vector)
    f(Vector)
    large(MultiVector)
    with pytest.raises(TypeError):
        f(Point)
    with pytest.raises(TypeError):
        large(Vector)
    with pytest.raises(TypeError):
        alg7.reverse(Vector)
    with pytest.raises(TypeError):
        alg7.add(y, Vector)

