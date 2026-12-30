"""
The default runtime implementations of the elementary functions,
which generated code looks up by name in :code:`Algebra.runtime`.

The names must mirror the `python array API <https://data-apis.org/array-api/latest/index.html>`__ whenever applicable,
such that users can do :code:`Algebra(..., namespace=numpy)` and that should just work as expected.
"""
import math
from collections.abc import Mapping
from functools import partial
from numbers import Number
from types import SimpleNamespace

import numpy as np
import sympy


def _namespace(x, *others):
    """Choose the default implementation for `x` and `others`."""
    # Either operand of a linear solve may be symbolic.
    if any(isinstance(v, (sympy.Expr, sympy.NDimArray)) for v in (x, *others)):
        return _SYMPY_NAMESPACE
    if isinstance(x, Number):
        return _NUMBER_NAMESPACE
    if hasattr(x, '__array_namespace__'):
        return x.__array_namespace__()
    raise TypeError(f'{type(x).__name__} does not implement __array_namespace__ of the array API standard, so its functions are unknown. Register implementations for it with Algebra(namespace=...).')


def _promote_coefficients(*coefficients):
    """Give `coefficients` a common type, shape, dtype and device."""
    return tuple(x + sum(0 * y for j, y in enumerate(coefficients) if j != i) for i, x in enumerate(coefficients))


def _branches(xp, square):
    r"""
    Where `square` is zero, where it is a positive real number, and
    its real length :math:`\sqrt{\pm s}` for real inputs.
    """
    # Both branches of where and their gradients must stay finite.
    zero = square == 0
    # Comparing to the absolute value rather than ordering also finds the positive reals among complex numbers.
    hyperbolic = (square != 0) & (square == xp.abs(square))
    length = xp.sqrt(xp.where(zero, 1, xp.where(hyperbolic, square, -square)))
    return zero, hyperbolic, length


def cos(x, /):
    """ The cosine of `x`. """
    return _namespace(x).cos(x)


def sin(x, /):
    """ The sine of `x`. """
    return _namespace(x).sin(x)


def stumpff(z, /, k: int):
    r""" The Stumpff function :math:`c_k(z) = \sum_n (-z)^n / (2n+k)!`. """
    xp = _namespace(z)
    if hasattr(xp, 'stumpff'):
        return xp.stumpff(z, k)
    # Close to zero the closed forms lose all precision, so there the series takes over.
    far = xp.abs(z) > k + 1
    # Each branch sees only values it is finite for, since where evaluates, and differentiates, both.
    zf, zn = xp.where(far, z, 2), xp.where(far, 0, z)
    if k > 1:
        # The recursion c_{k+2} = (1/k! - c_k) / z, which loses precision with every order, so the series reaches further out for higher k.
        closed = (1 / math.factorial(k - 2) - stumpff(zf, k - 2)) / zf
    else:
        _, hyperbolic, length = _branches(xp, -zf)
        # Zero for rotations, whose cosh would overflow for large angles.
        hyperbolic_length = xp.where(hyperbolic, length, 0)
        closed = xp.where(hyperbolic, xp.cosh(hyperbolic_length), xp.cos(length)) if k == 0 else xp.where(hyperbolic, xp.sinh(hyperbolic_length), xp.sin(length)) / length
    return xp.where(far, closed, sum((-zn) ** n / float(math.factorial(2 * n + k)) for n in range(12)))


def atan2c(z, c, /, k: int):
    r"""
    The `k`-th derivative to `z` of
    :math:`f(z, c) = \operatorname{atan2}(\sqrt{z}, c)/\sqrt{z}`.
    """
    z, c = _promote_coefficients(z, c)
    xp = _namespace(z)
    if hasattr(xp, 'atan2c'):
        return xp.atan2c(z, c, k)
    zero, hyperbolic, length = _branches(xp, -z)
    positive = c == xp.abs(c)
    if k == 0:
        ratio = xp.where(hyperbolic, length, 0) / xp.where(hyperbolic, c, 1)
        # atan2(l, c) as 2 atan(l / (r + c)) with r the norm, since atan2 does not take complex numbers.
        # For a negative c the equal 2 atan((r - c) / l) avoids the cancellation in r + c.
        norm = xp.sqrt(c * c + length * length)
        half_angle = xp.where(positive, length / (norm + xp.where(positive, c, norm)), (norm - c) / length)
        angle = xp.where(hyperbolic, xp.atanh(ratio), 2 * xp.atan(half_angle))
        return xp.where(zero, 1, angle / length) / xp.where(zero, c, 1)
    # The recursion 2z f_{k+1} = (-1)^k k! c/(z+c^2)^{k+1} - (2k+1) f_k, and near zero the series in w = z/c^2 instead.
    near = positive & (xp.abs(z) < xp.abs(c * c) / 4)
    # Each branch sees only values it is finite for, since where evaluates, and differentiates, both.
    zf, zn, cn = xp.where(near, c * c, z), xp.where(near, z, 0), xp.where(near, c, 1)
    closed = ((-1) ** (k - 1) * math.factorial(k - 1) * c / (zf + c * c) ** k - (2 * k - 1) * atan2c(zf, c, k - 1)) / (2 * zf)
    w = zn / (cn * cn)
    series = (-1) ** k / cn ** (2 * k + 1) * sum(math.perm(n, k) * (-w) ** (n - k) / (2 * n + 1) for n in range(k, k + 30))
    return xp.where(near, series, closed)


def _sympy_stumpff(z: sympy.Expr, /, k):
    r""" The Stumpff function :math:`c_k(z)` of a SymPy expression `z`. """
    if k == 0:
        return sympy.cos(sympy.sqrt(z))
    # sin(x)/x rather than sinc, which SymPy can not simplify away when taking the logarithm of the result.
    closed = sympy.sin(sympy.sqrt(z)) / sympy.sqrt(z) if k == 1 else (1 / sympy.factorial(k - 2) - _sympy_stumpff(z, k - 2)) / z
    return sympy.Piecewise((1 / sympy.factorial(k), sympy.Eq(z, 0)), (closed, True))


def _sympy_atan2c(z: sympy.Expr, c, /, k):
    """ The function :func:`atan2c` of SymPy expressions `z` and `c`. """
    if k > 0:
        closed = ((-1) ** (k - 1) * sympy.factorial(k - 1) * c / (z + c * c) ** k - (2 * k - 1) * _sympy_atan2c(z, c, k - 1)) / (2 * z)
        return sympy.Piecewise(((-1) ** k * sympy.factorial(k) / (2 * k + 1) / c ** (2 * k + 1), sympy.Eq(z, 0)), (closed, True))
    square = -z
    length = abs(square) ** sympy.S.Half
    # Written as a logarithm of exponentials atanh simplifies, such that the logarithm of a symbolic boost gives back its bivector.
    return sympy.Piecewise((1 / c, sympy.Eq(square, 0)), (sympy.atanh(length / c).rewrite(sympy.log).rewrite(sympy.exp).simplify() / length, square > 0), (sympy.atan2(length, c) / length, True))


def sqrt(x):
    """ The square root, as a power, which every number, array and symbolic expression takes. """
    return x ** 0.5


def asarray(x, /):
    value = sum(0 * v for v in sympy.flatten(x, cls=(list, tuple))) if isinstance(x, (list, tuple)) else x
    return _namespace(value).asarray(x)


def zeros(x, shape: tuple[int, ...]):
    """Make zeros of `shape` with the array type, dtype and device of `x`."""
    # Summing an empty axis never reads x, even if it contains NaNs.
    return x[None][:0].reshape((0, *shape)).sum(axis=0, dtype=x.dtype)


def zeros_like(x):
    """Make zeros with the shape of coefficient x."""
    if isinstance(x, (list, tuple)):
        return type(x)(zeros_like(v) for v in x)
    return zeros(x, x.shape) if hasattr(x, 'shape') else 0


def values_asarray(values, /, *, xp):
    """Collect coefficients in `values` using array namespace `xp`."""
    if not isinstance(values, (list, tuple)):
        return values if hasattr(values, 'shape') else xp['asarray'](values)
    if not values:
        return xp['asarray'](values)
    arrays = [values_asarray(v, xp=xp) for v in values]
    if any(v.shape != arrays[0].shape for v in arrays):
        arrays = xp['broadcast_arrays'](*arrays)
    return xp['stack'](arrays)


def moveaxis(x, source, destination, /):
    """Move the axes `source` of `x` to `destination`."""
    return _namespace(x).moveaxis(x, source, destination)


def solve(a, b, /):
    """Solve `a @ x = b`."""
    return _namespace(a, b).linalg.solve(a, b)


def _sympy_solve(a, b, /):
    return sympy.Array(sympy.Matrix(a).solve(sympy.Matrix(b)))


_SYMPY_NAMESPACE = SimpleNamespace(
    cos=sympy.cos, sin=sympy.sin, stumpff=_sympy_stumpff, atan2c=_sympy_atan2c,
    asarray=sympy.Array, linalg=SimpleNamespace(solve=_sympy_solve),
    moveaxis=lambda x, source, destination: sympy.Array(np.moveaxis(np.asarray(x), source, destination)),
)

# Powers and numpy functions keep Fraction and complex working, and unlike the numpy namespace they do not turn numbers into arrays.
_NUMBER_NAMESPACE = SimpleNamespace(
    where=lambda condition, a, b: a if condition else b, abs=abs, sqrt=sqrt, asarray=np.asarray,
    cos=np.cos, sin=np.sin, cosh=np.cosh, sinh=np.sinh, atanh=np.arctanh, atan=np.arctan,
)

NAMESPACE = {'cos': cos, 'sin': sin, 'sqrt': sqrt, 'stumpff': stumpff, 'atan2c': atan2c,
             'asarray': asarray, 'moveaxis': moveaxis, 'linalg': SimpleNamespace(solve=solve)}


def runtime_namespace(namespace):
    """Override the runtime defaults with names from `namespace`."""
    if namespace is not None and not isinstance(namespace, Mapping):
        namespace = {name: value for name, value in vars(namespace).items() if not name.startswith('_')}
    return {**NAMESPACE, **(namespace or {})}


def default_values_asarray(runtime):
    """Choose how to store multivector coefficients using `runtime`."""
    if 'stack' in runtime:
        return partial(values_asarray, xp=runtime)
    return list if runtime['asarray'] is asarray else runtime['asarray']
