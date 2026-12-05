""" Numerical implementations of the elementary functions, which generated code looks up by name in :code:`Algebra.namespace`. """
import math
from collections.abc import Callable
from functools import cache

import numpy as np

from kingdon.multivector import _branches, _namespace


@cache
def stumpff(k: int) -> Callable:
    r"""The numerical Stumpff function
    :math:`c_k(z) = \sum_n (-z)^n / (2n+k)!`, so :math:`c_0(z) = \cos\sqrt{z}`
    and :math:`c_1(z) = \sin\sqrt{z}/\sqrt{z}`, or cosh and sinh for
    negative :math:`z`, for python numbers and for arrays of the array
    API. Further orders follow from the recursion
    :math:`c_{k+2} = (1/k! - c_k) / z`. Close to zero these closed forms
    lose all precision, so there it sums the series, out to where the
    recursion, which loses precision with every order, is accurate again.
    """
    def c(z):
        xp = _namespace(z)
        far = xp.abs(z) > k + 1
        # Each branch sees only values it is finite for, since where evaluates, and differentiates, both.
        zf, zn = xp.where(far, z, 2), xp.where(far, 0, z)
        if k > 1:
            closed = (1 / math.factorial(k - 2) - stumpff(k - 2)(zf)) / zf
        else:
            _, _, hyperbolic, length = _branches(-zf)
            closed = xp.where(hyperbolic, xp.cosh(length), xp.cos(length)) if k == 0 else xp.where(hyperbolic, xp.sinh(length), xp.sin(length)) / length
        return xp.where(far, closed, sum((-zn) ** n / float(math.factorial(2 * n + k)) for n in range(12)))
    return c


NAMESPACE = {'cos': np.cos, 'sin': np.sin, 'sinc': lambda x: np.sinc(x / np.pi), 'sqrt': np.sqrt, **{f'stumpff{k}': stumpff(k) for k in range(6)}}
