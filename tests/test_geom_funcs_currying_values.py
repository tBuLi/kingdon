""" The values Currying has to handle beyond numbers and arrays: symbols, torch tensors and frozen values. """
import numpy as np
import pytest
import sympy as sp

from kingdon import Algebra, Vector

from .geom_funcs_helpers import same, sample
from .test_kingdon import _Interval


@pytest.fixture
def alg():
    return Algebra(2)


def test_symbolic_curried_value_gives_a_symbolic_result(alg):
    x, y = alg.vector(name='x'), sample(alg.vector)
    out = alg.gp(x)(y)
    assert out.issymbolic
    assert same(out, x * y)
    R, y = alg.bireflection(name='R'), alg.vector(name='y')
    assert same(alg.sw(R)(y), R >> y)


def test_symbolic_curried_rotation_has_a_symbolic_kernel(alg):
    theta = sp.symbols('theta', real=True)
    R = alg.bireflection([sp.cos(theta / 2), -sp.sin(theta / 2)])
    M = R >> Vector
    K = M.kernel

    assert repr(M.shape) == 'Vector[()]'
    assert K.shape == (2,)

    for i, blade in enumerate(('e1', 'e2')):
        v = alg.vector(**{blade: 1})
        assert same(K[i], R >> v)


@pytest.mark.parametrize('kind', ['float', 'sympy', 'numpy', 'interval'])
def test_curried_rotation_kernel_is_coefficient_type_agnostic(alg, kind):
    theta = sp.symbols('theta', real=True)
    coefficients = {
        'float': [0.6, -0.8],
        'sympy': [sp.cos(theta / 2), -sp.sin(theta / 2)],
        'numpy': np.array([[1., 0.6, 0.], [0., -0.8, -1.]]),
        # Singleton intervals keep the rotor normalized while exercising a custom scalar type.
        'interval': [_Interval(0.6), _Interval(-0.8)],
    }[kind]
    R = alg.bireflection(coefficients)
    M = R >> Vector
    K = M.kernel
    batch = (3,) if kind == 'numpy' else ()

    assert repr(M.shape) == f'Vector[{batch}]'
    assert K.shape == (2, *batch)
    for i, blade in enumerate(('e1', 'e2')):
        v = alg.vector(**{blade: 1})
        expected = R >> v
        for actual in (M(v), K[i]):
            if kind == 'interval':
                for component in ('e1', 'e2'):
                    value = getattr(actual, component)
                    assert isinstance(value, _Interval)
                    assert value == getattr(expected, component)
            else:
                assert same(actual, expected)


def test_recorded_operator_preserves_a_custom_scalar(alg):
    scale = _Interval(2, 3)

    @alg.add_operator(symbolic=False)
    def scaled(constant0):
        return constant0 * scale

    assert scaled(alg.vector(e1=4)).e1 == _Interval(8, 12)


def test_curried_tensor_is_frozen_and_stays_in_the_autograd_graph(alg):
    """ The tensor is not a leaf, which torch refuses to deepcopy. """
    torch = pytest.importorskip('torch')
    t = torch.tensor([1., 2.], dtype=torch.float64, requires_grad=True)
    x, y = alg.vector(2 * t), alg.vector([3., 4.])
    g = alg.gp(x)
    with torch.no_grad():
        x.values()[:] = 0.
    out = g(y).e
    assert np.isclose(out.item(), 22.)
    grad, = torch.autograd.grad(out, t)
    assert np.allclose(grad.numpy(), [6., 8.])


def test_reading_the_shape_does_not_change_later_results(alg):
    torch = pytest.importorskip('torch')
    t = torch.tensor([1., 2.], dtype=torch.float64, requires_grad=True)
    R, v = alg.bireflection(t), alg.vector([3., 4.])
    g = alg.sw(R, Vector)
    with torch.no_grad():
        g.shape
    grad, = torch.autograd.grad(g(v).e1, t)
    expected, = torch.autograd.grad((R >> v).e1, t)
    assert np.allclose(grad.numpy(), expected.numpy())


def test_curried_geom_func_keeps_the_value_its_argument_had_at_currying(alg):
    y = sample(alg.vector)
    x, arrays = alg.vector([1., 2.]), alg.vector([np.ones(3), 2 * np.ones(3)])
    g, expected = alg.gp(x), x * y
    g_arrays, expected_arrays = alg.gp(arrays), arrays * y
    x.values()[:] = [5., 6.]
    arrays.values()[0][:] = 5.
    assert same(g(y), expected)
    assert same(g_arrays(y), expected_arrays)
