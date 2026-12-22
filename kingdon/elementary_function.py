"""
The default runtime implementations of the elementary functions,
which generated code looks up by name in :code:`Algebra.namespace`.

The names must mirror the `python array API <https://data-apis.org/array-api/latest/index.html>`__ whenever applicable,
such that users can do :code:`Algebra(..., namespace=numpy)` and that should just work as expected.
"""
import inspect
import math
from functools import singledispatch, wraps
from numbers import Number
from types import SimpleNamespace

import numpy as np
import sympy


@singledispatch
def _registered_namespace(x):
    return None


@_registered_namespace.register(sympy.Expr)
@_registered_namespace.register(sympy.MatrixBase)
def _(x):
    return _SYMPY_NAMESPACE


def _namespace(x, *others):
    """Use the first registered namespace among `x` and `others`,
    falling back to the native namespace of `x`.
    """
    for operand in (x, *others):
        if (xp := _registered_namespace(operand)) is not None:
            return xp
    if isinstance(x, Number):
        return _NUMBER_NAMESPACE
    if hasattr(x, '__array_namespace__'):
        return x.__array_namespace__()
    raise TypeError(f'{type(x).__name__} does not implement __array_namespace__ of the array API standard, so its functions are unknown. Register implementations for it with Algebra(namespace=...).')


def _promote_coefficients(dispatcher):
    """
    Promote the coefficients of `dispatcher`, its positional-only
    parameters, to one type before it dispatches on them.
    """
    count = sum(p.kind is inspect.Parameter.POSITIONAL_ONLY for p in inspect.signature(dispatcher).parameters.values())

    # Keyword arguments are passed on, since a parameter after the coefficients may be given by name.
    @wraps(dispatcher)
    def promoted(*args, **kwargs):
        coefficients, parameters = args[:count], args[count:]
        if count > 1:
            # Zero times the others gives a coefficient their type, shape, dtype and device, without changing its value.
            coefficients = [x + sum(0 * y for j, y in enumerate(coefficients) if j != i) for i, x in enumerate(coefficients)]
        return dispatcher(*coefficients, *parameters, **kwargs)
    return promoted


def _branches(square):
    r"""
    The array namespace of `square`, where it is zero, where it is a positive real number, and the length :math:`\sqrt{\pm s}`, which is real for a real `square`.
    Zeros are replaced by one before taking the root, so that no element gives a nan or inf in a branch of :code:`where` that is not selected,
    since the backend evaluates both branches, and so does its gradient.
    """
    xp = _namespace(square)
    zero = square == 0
    # Comparing to the absolute value rather than ordering also finds the positive reals among complex numbers.
    hyperbolic = (square != 0) & (square == xp.abs(square))
    length = xp.sqrt(xp.where(zero, 1, xp.where(hyperbolic, square, -square)))
    return xp, zero, hyperbolic, length


@_promote_coefficients
@singledispatch
def cos(x, /):
    """ The cosine of `x`. """
    return _namespace(x).cos(x)


@_promote_coefficients
@singledispatch
def sin(x, /):
    """ The sine of `x`. """
    return _namespace(x).sin(x)


@_promote_coefficients
@singledispatch
def stumpff(z, /, k: int):
    r""" The Stumpff function :math:`c_k(z) = \sum_n (-z)^n / (2n+k)!`. """
    xp = _namespace(z)
    # Close to zero the closed forms lose all precision, so there the series takes over.
    far = xp.abs(z) > k + 1
    # Each branch sees only values it is finite for, since where evaluates, and differentiates, both.
    zf, zn = xp.where(far, z, 2), xp.where(far, 0, z)
    if k > 1:
        # The recursion c_{k+2} = (1/k! - c_k) / z, which loses precision with every order, so the series reaches further out for higher k.
        closed = (1 / math.factorial(k - 2) - stumpff(zf, k - 2)) / zf
    else:
        _, _, hyperbolic, length = _branches(-zf)
        # Zero for rotations, whose cosh would overflow for large angles.
        hyperbolic_length = xp.where(hyperbolic, length, 0)
        closed = xp.where(hyperbolic, xp.cosh(hyperbolic_length), xp.cos(length)) if k == 0 else xp.where(hyperbolic, xp.sinh(hyperbolic_length), xp.sin(length)) / length
    return xp.where(far, closed, sum((-zn) ** n / float(math.factorial(2 * n + k)) for n in range(12)))


@_promote_coefficients
@singledispatch
def atan2c(z, c, /, k: int):
    r"""
    The `k`-th derivative to `z` of
    :math:`f(z, c) = \operatorname{atan2}(\sqrt{z}, c)/\sqrt{z}`.
    """
    xp, zero, hyperbolic, length = _branches(-z)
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


@stumpff.register
def _(z: sympy.Expr, /, k):
    r""" The Stumpff function :math:`c_k(z)` of a SymPy expression `z`. """
    if k == 0:
        return sympy.cos(sympy.sqrt(z))
    # sin(x)/x rather than sinc, which SymPy can not simplify away when taking the logarithm of the result.
    closed = sympy.sin(sympy.sqrt(z)) / sympy.sqrt(z) if k == 1 else (1 / sympy.factorial(k - 2) - stumpff(z, k - 2)) / z
    return sympy.Piecewise((1 / sympy.factorial(k), sympy.Eq(z, 0)), (closed, True))


@atan2c.register
def _(z: sympy.Expr, c, /, k):
    """ The function :func:`atan2c` of SymPy expressions `z` and `c`. """
    if k > 0:
        closed = ((-1) ** (k - 1) * sympy.factorial(k - 1) * c / (z + c * c) ** k - (2 * k - 1) * atan2c(z, c, k - 1)) / (2 * z)
        return sympy.Piecewise(((-1) ** k * sympy.factorial(k) / (2 * k + 1) / c ** (2 * k + 1), sympy.Eq(z, 0)), (closed, True))
    square = -z
    length = abs(square) ** sympy.S.Half
    # Written as a logarithm of exponentials atanh simplifies, such that the logarithm of a symbolic boost gives back its bivector.
    return sympy.Piecewise((1 / c, sympy.Eq(square, 0)), (sympy.atanh(length / c).rewrite(sympy.log).rewrite(sympy.exp).simplify() / length, square > 0), (sympy.atan2(length, c) / length, True))


@cos.register
def _(x: sympy.Expr, /):
    """ The cosine of a SymPy expression `x`. """
    return sympy.cos(x)


@sin.register
def _(x: sympy.Expr, /):
    """ The sine of a SymPy expression `x`. """
    return sympy.sin(x)


def sqrt(x):
    """ The square root, as a power, which every number, array and symbolic expression takes. """
    return x ** 0.5


@singledispatch
def asarray(x, /):
    return _namespace(x).asarray(x)


@asarray.register(list)
@asarray.register(tuple)
def _(x, /):
    zero = sum(0 * v for v in sympy.flatten(x, cls=(list, tuple)))
    return _namespace(zero).asarray(x)


@singledispatch
def values_asarray(values, /, *, xp):
    """Collect coefficients in `values` using array namespace `xp`."""
    return values if hasattr(values, 'shape') else xp['asarray'](values)


@values_asarray.register(list)
@values_asarray.register(tuple)
def _(values, /, *, xp):
    if not values:
        return xp['asarray'](values)
    arrays = [values_asarray(v, xp=xp) for v in values]
    if any(v.shape != arrays[0].shape for v in arrays):
        arrays = xp['broadcast_arrays'](*arrays)
    return xp['stack'](arrays)


def solve(a, b, /):
    """Solve `a @ x = b`."""
    return _namespace(a, b).linalg.solve(a, b)


def _sympy_solve(a, b, /):
    return sympy.Matrix(a).solve(sympy.Matrix(b))


_SYMPY_NAMESPACE = SimpleNamespace(asarray=sympy.Matrix, linalg=SimpleNamespace(solve=_sympy_solve))

# Powers and numpy functions keep Fraction and complex working, and unlike the numpy namespace they do not turn numbers into arrays.
_NUMBER_NAMESPACE = SimpleNamespace(
    where=lambda condition, a, b: a if condition else b, abs=abs, sqrt=sqrt, asarray=np.asarray,
    cos=np.cos, sin=np.sin, cosh=np.cosh, sinh=np.sinh, atanh=np.arctanh, atan=np.arctan,
)

NAMESPACE = {'cos': cos, 'sin': sin, 'sqrt': sqrt, 'stumpff': stumpff, 'atan2c': atan2c,
             'asarray': asarray, 'linalg': SimpleNamespace(solve=solve)}
