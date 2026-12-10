""" The default runtime implementations of the elementary functions, which generated code looks up by name in :code:`Algebra.namespace`. """
import math
from numbers import Number
from types import SimpleNamespace

import numpy as np


def _namespace(x):
    """ The namespace with the array API functions for `x`. """
    if isinstance(x, Number):
        # Powers and numpy functions keep Fraction and complex working, and unlike the numpy namespace they do not turn numbers into arrays.
        return SimpleNamespace(
            where=lambda condition, a, b: a if condition else b, abs=abs, sqrt=sqrt,
            cos=np.cos, sin=np.sin, cosh=np.cosh, sinh=np.sinh, atanh=np.arctanh, atan=np.arctan,
        )
    if hasattr(x, '__array_namespace__'):
        return x.__array_namespace__()
    raise TypeError(f'{type(x).__name__} does not implement __array_namespace__ of the array API standard, so its functions are unknown. Register implementations for it with Algebra(namespace=...).')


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


def stumpff(z, k: int):
    r"""The Stumpff function
    :math:`c_k(z) = \sum_n (-z)^n / (2n+k)!`, so :math:`c_0(z) = \cos\sqrt{z}`
    and :math:`c_1(z) = \sin\sqrt{z}/\sqrt{z}`, or cosh and sinh for
    negative :math:`z`, for python numbers and for arrays of the array
    API. Further orders follow from the recursion
    :math:`c_{k+2} = (1/k! - c_k) / z`. Close to zero these closed forms
    lose all precision, so there it sums the series, out to where the
    recursion, which loses precision with every order, is accurate again.
    """
    xp = _namespace(z)
    far = xp.abs(z) > k + 1
    # Each branch sees only values it is finite for, since where evaluates, and differentiates, both.
    zf, zn = xp.where(far, z, 2), xp.where(far, 0, z)
    if k > 1:
        closed = (1 / math.factorial(k - 2) - stumpff(zf, k - 2)) / zf
    else:
        _, _, hyperbolic, length = _branches(-zf)
        # Zero for rotations, whose cosh would overflow for large angles.
        hyperbolic_length = xp.where(hyperbolic, length, 0)
        closed = xp.where(hyperbolic, xp.cosh(hyperbolic_length), xp.cos(length)) if k == 0 else xp.where(hyperbolic, xp.sinh(hyperbolic_length), xp.sin(length)) / length
    return xp.where(far, closed, sum((-zn) ** n / float(math.factorial(2 * n + k)) for n in range(12)))


def atan2c(z, c, k: int):
    r"""The k-th derivative to :math:`z` of
    :math:`f(z, c) = \operatorname{atan2}(\sqrt{z}, c)/\sqrt{z}`, or
    :math:`\operatorname{atanh}(\sqrt{-z}/c)/\sqrt{-z}` for negative
    :math:`z` and :math:`1/c` at zero, for python numbers and for arrays
    of the array API. Further orders follow from the recursion
    :math:`2z f_{k+1} = (-1)^k k!\,c/(z+c^2)^{k+1} - (2k+1) f_k`. For a
    positive :math:`c` and a small :math:`z` this loses all precision,
    so there it sums the series in :math:`w = z/c^2`,
    :math:`f_k = (-1)^k c^{-2k-1} \sum_{n \ge k} n!/(n-k)!\,(-w)^{n-k}/(2n+1)`.
    """
    # Adding zero times the other gives a python number the shape, dtype and device of an array next to it.
    z, c = z + 0 * c, c + 0 * z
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
    near = positive & (xp.abs(z) < xp.abs(c * c) / 4)
    # Each branch sees only values it is finite for, since where evaluates, and differentiates, both.
    zf, zn, cn = xp.where(near, c * c, z), xp.where(near, z, 0), xp.where(near, c, 1)
    closed = ((-1) ** (k - 1) * math.factorial(k - 1) * c / (zf + c * c) ** k - (2 * k - 1) * atan2c(zf, c, k - 1)) / (2 * zf)
    w = zn / (cn * cn)
    series = (-1) ** k / cn ** (2 * k + 1) * sum(math.perm(n, k) * (-w) ** (n - k) / (2 * n + 1) for n in range(k, k + 30))
    return xp.where(near, series, closed)


def _array_api(name):
    """ The array API function `name`, from the namespace of its argument. """
    return lambda x: getattr(_namespace(x), name)(x)


def sqrt(x):
    """ The square root, as a power, which every number, array and symbolic expression takes. """
    return x ** 0.5


NAMESPACE = {**{name: _array_api(name) for name in ('cos', 'sin')}, 'sqrt': sqrt, 'stumpff': stumpff, 'atan2c': atan2c}
