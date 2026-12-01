""" Currying with numbers and arrays. Results are compared with the full call, which evaluates the same expression directly. """
import operator
from functools import partial

import pytest
import sympy

from kingdon import Algebra, Bivector, MultiVector, Vector
from kingdon.operator_dict import AlgebraError

from .geom_funcs_helpers import same, sample
from .test_cse import get_op_counts


def add_f(alg, calls=None):
    calls = [] if calls is None else calls

    @alg.add_operator(symbolic=True)
    def f(u, v, w):
        calls.append(1)
        return u * v * w

    return f


@pytest.fixture
def alg():
    return Algebra(3)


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


BINDINGS = {
    'first': lambda f, x, y, z: f(x)(y, z),
    'skip': lambda f, x, y, z: f(None, y)(x, z),
    'gap': lambda f, x, y, z: f(x, None, z)(y),
    'chain': lambda f, x, y, z: f(x)(y)(z),
    'chain with skip': lambda f, x, y, z: f(x)(None, z)(y),
    'chain from the back': lambda f, x, y, z: f(None, None, z)(None, y)(x),
    'multivector type': lambda f, x, y, z: f(MultiVector, y)(x, z),
    'type and value': lambda f, x, y, z: f(Vector, y)(x, z),
    'type then value': lambda f, x, y, z: f(Vector)(x)(y, z),
    'value then type': lambda f, x, y, z: f(x)(Vector, Bivector)(y, z),
}


@pytest.mark.parametrize('symbolcls', [None, sympy.Symbol])
def test_curried_set_preserves_the_destination(alg, symbolcls):
    @alg.add_operator(symbolic=True, codegen_symbolcls=symbolcls)
    def put(x, dst, y):
        dst.set(x * y)

    x, y = sample(alg.multivector), sample(alg.multivector)
    expected = x * y
    for run in (lambda dst: put(x)(dst, y), lambda dst: put(None, None, y)(x, dst),
                lambda dst: put(x)(None, y)(dst)):
        dst = sample(alg.multivector)
        assert run(dst) is None
        assert same(dst, expected)

    dst = sample(alg.multivector)
    with pytest.raises(TypeError, match='Cannot curry the destination'):
        put(None, dst)(x, y)


def test_every_order_of_binding_agrees_with_the_full_call():
    """ One `f` per case, so that code cached per keys alone gives the wrong position. """
    plain, full = Algebra(3), Algebra(3, full_layout=True)
    for alg, x, y in ((plain, sample(plain.vector), sample(plain.vector)), (plain, plain.vector(e1=2.), plain.vector(e2=3.)), (full, sample(full.vector), sample(full.vector))):
        f, z = add_f(alg), sample(alg.bivector)
        for name, bind in BINDINGS.items():
            out, full = bind(f, x, y, z), x * y * z
            assert same(out, full), name
            assert type(out) is type(full), name


def test_currying_an_operator_made_from_a_lambda_or_a_partial(alg, x, y):
    for f in (alg.add_operator(lambda a, b: a * b, symbolic=True), alg.add_operator(partial(operator.mul), name='mul', symbolic=True)):
        assert same(f(x)(y), x * y)


def test_curried_geom_func_is_the_same_type_as_the_geom_func(alg, x):
    assert type(alg.gp(x)) is type(alg.gp)


def test_specializations_and_curried_geom_funcs_stay_out_of_the_registry(alg, x):
    f = add_f(alg)
    names = set(alg.registry)
    f(Vector)
    f(x)
    assert set(alg.registry) == names
    assert alg.registry['f'] is f


def test_currying_a_number_treats_it_as_a_scalar(alg, y):
    assert same(alg.gp(2)(y), 2 * y)


def test_sandwich_with_fixed_components_in_both_arguments(pga3d):
    T, p = sample(pga3d.translation), sample(pga3d.point)
    assert same(pga3d.sw(T)(p), T >> p)


def test_curried_batch_of_rotations_broadcasts_like_the_full_call(alg):
    R, y = sample(alg.bireflection, 3, 1), sample(alg.vector, 4)
    out = alg.sw(R)(y)
    assert out.shape == (3, 4)
    assert same(out, R >> y)


def test_curried_numerator_and_denominator_agree_with_the_direct_division(alg):
    x, y = sample(alg.bireflection), sample(alg.bireflection)
    assert same(alg.div(x)(y), x / y)
    assert same(alg.div(None, x)(y), y / x)


def test_skipping_an_argument_of_a_scaled_product_gives_the_direct_result(alg, x, y):
    @alg.add_operator(symbolic=True)
    def q(a, b):
        return (2 * a) @ b

    assert same(q(None, y)(x), q(x, y))


def test_two_curried_geom_funcs_with_the_same_keys_keep_their_own_values(alg, x, y):
    x2 = sample(alg.vector)
    g, g2 = alg.gp(x), alg.gp(x2)
    assert same(g2(y), x2 * y)
    assert same(g(y), x * y)


def test_currying_a_new_value_with_the_same_keys_compiles_nothing(alg, x, y, z):
    calls = []
    f = add_f(alg, calls)
    f(x, y, z)
    f(x)(y, z)
    assert f(x, Vector, Bivector).kernel is not None
    assert len(calls) == 1
    names, compiled = set(alg.numspace), len(calls)
    f(sample(alg.vector))(y, z)
    assert set(alg.numspace) == names
    assert len(calls) == compiled


@pytest.mark.parametrize('wrapped', [False, True], ids=['python', 'numba'])
def test_empty_curried_coefficients_without_cse(wrapped):
    alg = Algebra(2, cse=False, wrapper=pytest.importorskip('numba').njit if wrapped else None)

    @alg.add_operator(symbolic=True)
    def second(a, b):
        return b

    x, y = sample(alg.vector), sample(alg.vector)
    assert same(second(x)(y), y)


def test_remaining_arguments_of_a_curried_geom_func_get_code_per_keys(alg, x, y):
    g = alg.gp(x)
    assert get_op_counts(g[(alg.vector(e1=2.),)].func)[0] < get_op_counts(g[(y,)].func)[0]


def test_curried_sandwich_takes_fewer_operations_per_call_than_the_full_call(pga3d):
    R, y = sample(pga3d.bireflection), sample(pga3d.vector)
    muls, _, adds = get_op_counts(pga3d.sw[R, y].func)
    curried_muls, _, curried_adds = get_op_counts(pga3d.sw(R)[(y,)].func)
    assert curried_muls < muls
    assert curried_adds <= adds


def test_each_call_of_a_curried_geom_func_runs_one_generated_function():
    """ Anything more would mean that the curried coefficients are calculated again. """
    runs = []

    def counting(func):
        def counted(*values):
            runs.append(1)
            return func(*values)
        return counted

    alg = Algebra(3, wrapper=counting)
    g = alg.sw(sample(alg.bireflection))
    y = sample(alg.vector)
    g(y)
    runs.clear()
    g(y)
    g(sample(alg.vector))
    assert len(runs) == 2


def test_currying_under_numba():
    alg = Algebra(3, wrapper=pytest.importorskip('numba').njit)
    R, batch, y = sample(alg.bireflection), sample(alg.bireflection, 5), sample(alg.vector)
    assert same(alg.sw(R)(y), R >> y)
    assert same(alg.sw(batch)(y), batch >> y)


def test_symbolic_geom_func_in_a_large_algebra_curries():
    alg = Algebra(7)

    @alg.add_operator(symbolic=True)
    def product(a, b):
        return a * b

    x, y = sample(alg.vector), sample(alg.vector)
    assert type(product(x)) is type(product)
    assert same(product(x)(y), x * y)


def test_curried_argument_from_another_algebra_raises_algebra_error(alg):
    with pytest.raises(AlgebraError):
        alg.gp(sample(Algebra(4).vector))


def test_curried_geom_func_checks_the_open_arguments_algebra():
    alg = Algebra(2)
    a = alg.vector([1, 2])
    product = alg.gp(a)
    assert same(product(Algebra(2).vector([1, 2])), a * a)
    with pytest.raises(AlgebraError):
        product(Algebra(0, 2).vector([1, 2]))


def test_curried_geom_func_prints_each_argument_in_its_position(alg, x):
    f = add_f(alg)
    assert repr(f(x)) == 'f(<curried Vector>, MultiVector, MultiVector)'
    assert repr(f(None, x)) == 'f(MultiVector, <curried Vector>, MultiVector)'


def test_curried_geom_func_rejects_more_arguments_than_it_has_open(alg, x, y, z):
    g = add_f(alg)(x)
    assert same(g(y, z), x * y * z)
    with pytest.raises(TypeError):
        g(y, z, y)
