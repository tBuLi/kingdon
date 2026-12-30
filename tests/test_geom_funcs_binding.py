"""
Binding types and None to a geometric function: specialization and
hints, which enforce the types of the arguments of a geometric function.
"""
import pytest

from kingdon import Algebra, Bireflection, Bivector, EVector, MultiVector, Point, Trivector, Vector

from .geom_funcs_helpers import same, sample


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


def test_builtin_operators_specialize(alg, x, y, z):
    R = x * y
    assert same(alg.sw(Bireflection, Vector)(R, x), R >> x)
    m = alg.reverse(Bivector)
    assert same(m(z), ~z)


def test_none_and_multivector_skip_an_unhinted_argument(alg):
    f = add_f(alg)
    assert repr(f(None, Vector)) == repr(f(MultiVector, Vector)) == 'f(MultiVector, Vector, MultiVector)'


def test_geom_func_prints_its_arguments_and_only_a_declared_output_type(alg, x, y, z):
    f = add_f(alg)
    f(x, y, z)
    assert repr(f) == 'f(MultiVector, MultiVector, MultiVector)'

    @alg.geometric_function
    def g(a: Vector, b: Bivector) -> Vector:
        return a | b

    assert repr(g) == 'g(Vector, Bivector) -> Vector'


def test_repr_of_a_geom_func_never_compiles(alg):
    calls = []
    m = add_f(alg, calls=calls)(Vector, Vector, Bivector)
    compiled = len(calls)
    repr(m)
    assert len(calls) == compiled


def test_empty_call_returns_the_geom_func(alg):
    for f in (add_f(alg), alg.gp, alg.neg):
        assert f() is f


def test_too_many_arguments_raise_type_error_and_only_required_parameters_count_as_arguments(alg):
    """ `ops.ip` also has `diff_func`, which has a default. """
    alg.ip(Vector, Bivector)
    with pytest.raises(TypeError):
        alg.ip(Vector, Bivector, Vector)


def test_specialization_only_narrows_the_declared_type(pga3d):
    m = add_f(pga3d)(Vector)
    assert repr(m(EVector)) == 'f(EVector, MultiVector, MultiVector)'
    with pytest.raises(TypeError):
        m(Bivector)


@pytest.mark.parametrize('symbolic', [True, False], ids=['symbolic', 'recorded'])
def test_specialization_accepts_its_type_inside_another_geom_func(pga3d, symbolic):
    point = sample(pga3d.point)
    f = pga3d.geometric_function(lambda x: pga3d.reverse(Point)(x), symbolic=symbolic)
    assert same(f(point), ~point)


def test_string_hint_is_the_starting_specialization(alg, x, z):
    @alg.geometric_function
    def g(a: 'Vector', b):
        return a * b

    assert same(g(x, z), x * z)
    with pytest.raises(TypeError):
        g(z, x)


def test_specialization_does_not_cast_its_inputs(pga3d):
    @pga3d.geometric_function
    def identity(a):
        return a

    for declared, a in ((Vector, pga3d.blades.e1 + pga3d.blades.e2), (Vector, pga3d.vector(e1=2.)), (Trivector, sample(pga3d.point))):
        out = identity(declared)(a)
        assert same(out, a)
        assert type(out) is type(identity(a))
        assert out.keys() == identity(a).keys()


def test_specialization_is_memoized(alg):
    f = add_f(alg)
    assert f(Vector) is f(Vector)


def test_specialization_shares_the_compile_cache_of_the_geom_func_it_narrows(alg, x, y, z):
    calls = []
    f = add_f(alg, calls=calls)
    f(Vector, Vector, Bivector)(x, y, z)
    f(x, y, z)
    assert len(calls) == 1


def test_specialization_on_a_type_not_declared_on_the_algebra_is_not_checked(alg):
    alg7 = Algebra(7)
    f, large, y = add_f(alg), add_f(alg7), sample(alg7.vector)
    assert repr(f(Point)) == 'f(Point, MultiVector, MultiVector)'
    assert repr(large(Vector)) == 'f(Vector, MultiVector, MultiVector)'
    assert repr(alg7.reverse(Vector)) == 'reverse(Vector)'
    assert repr(alg7.add(y, Vector)) == 'add(<curried MultiVector>, Vector)'
