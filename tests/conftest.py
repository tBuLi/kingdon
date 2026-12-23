import pytest
from array_api_compat import array_namespace

from kingdon import Algebra
from kingdon.elementary_function import NAMESPACE


# The array libraries these tests run against: those that einops has a backend for and that
# array-api-compat can wrap into an array API namespace. Any that is not installed is skipped.
ARRAY_LIBS = {'numpy': 'numpy', 'torch': 'torch', 'jax': 'jax.numpy', 'cupy': 'cupy'}


@pytest.fixture(params=list(ARRAY_LIBS))
def xp(request):
    """ The array API namespace to run a test with, skipped when its library is not installed. """
    if request.param is None:
        return None
    lib = pytest.importorskip(ARRAY_LIBS[request.param])
    if request.param == 'jax':
        # Without x64 mode jax silently turns float64 into float32, which is too coarse for the tests that ask for float64.
        import jax
        jax.config.update('jax_enable_x64', True)
    return array_namespace(lib.empty(0))


@pytest.fixture(params=[None, 'njit'])
def wrapper(request):
    """
    Algebra fixtures that take this run once as plain python and once compiled with numba.
    Tests that cannot run under numba opt out with :code:`@pytest.mark.parametrize('wrapper', [None])`.
    """
    return request.param and pytest.importorskip('numba').njit


def compiled(wrapper):
    """
    The algebra options for :code:`wrapper`. Under numba they include
    a namespace of elementary functions that compiled code can call.
    """
    if wrapper is None:
        return {}
    from numba.extending import register_jitable
    # Passing asarray overrides how coefficients are collected, and linalg is a namespace.
    return {'wrapper': wrapper, 'namespace': {name: register_jitable(f) for name, f in NAMESPACE.items() if name not in ("asarray", "linalg")}}


@pytest.fixture
def ga101(wrapper):
    return Algebra(signature=[1, 0], start_index=1, **compiled(wrapper))


@pytest.fixture
def ga201(wrapper):
    return Algebra(signature=[1, 1, 0], start_index=1, **compiled(wrapper))


@pytest.fixture
def ga301(wrapper):
    return Algebra(signature=[1, 1, 1, 0], start_index=1, **compiled(wrapper))


@pytest.fixture
def alg201(wrapper):
    return Algebra(2, 0, 1, **compiled(wrapper))


@pytest.fixture
def alg301(wrapper):
    return Algebra(3, 0, 1, **compiled(wrapper))


@pytest.fixture
def alg211(wrapper):
    return Algebra(2, 1, 1, **compiled(wrapper))


@pytest.fixture
def pga2d(wrapper):
    return Algebra.fromname('2DPGA', **compiled(wrapper))


@pytest.fixture
def pga3d(wrapper):
    return Algebra.fromname('3DPGA', **compiled(wrapper))


@pytest.fixture
def vga2d(wrapper):
    return Algebra(2, **compiled(wrapper))


@pytest.fixture
def vga3d(wrapper):
    return Algebra(3, **compiled(wrapper))


@pytest.fixture
def vga11(wrapper):
    return Algebra(1, 1, **compiled(wrapper))


@pytest.fixture
def R4(wrapper):
    return Algebra(4, **compiled(wrapper))


@pytest.fixture
def R6(wrapper):
    return Algebra(6, **compiled(wrapper))


@pytest.fixture
def sta(wrapper):
    return Algebra(3, 1, **compiled(wrapper))
