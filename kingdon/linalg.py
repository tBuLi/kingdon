"""
Operations on a geometric function as a whole rather than on its
output, under the names numpy gives them for matrices. Each raises for
a geometric function that is not an extensor, because only an extensor
has a matrix, its kernel, for the operation to mirror.
"""
from __future__ import annotations

from functools import reduce

from kingdon.multivector import MultiVector
from kingdon.operator_dict import GeometricFunction, _geometric_function_of, _kernel_factors_and_entries


def matrix_power(f: GeometricFunction, n: int) -> GeometricFunction:
    """
    Compose the geometric function :code:`f` with itself :code:`n`
    times, so that :code:`matrix_power(f, 2)(x) == f(f(x))`. For an
    extensor from vectors to vectors its kernel is the :code:`n`-th
    power of the kernel of :code:`f` as a matrix, and :code:`n == 0`
    gives the identity. This is not :code:`f ** n`, which raises the
    output of :code:`f` to a power.

    :raises ValueError: If :code:`n` is not a non-negative integer.
    :raises TypeError: If :code:`f` is not an extensor.
    """
    if n != int(n) or n < 0:
        raise ValueError(f'A geometric function can only be composed with itself a non-negative integer number of times, not {n}.')
    _kernel_factors_and_entries(f)  # A geometric function that is not an extensor raises here.
    if n == 0:
        return _geometric_function_of(f.algebra, 'identity({0})', lambda a: a, [f.algebra.mvtype])
    return reduce(lambda composition, _: f(composition), range(n - 1), f)


def solve(f: GeometricFunction, b: MultiVector) -> MultiVector:
    """
    Solve :code:`f(x) = b` for a unary extensor `f` and multivector `b`.
    Return the unique solution `x` of the declared input type of `f`.
    """
    items = dict(b.asmvtype(type(f.kernel)).items())
    namespace = f.algebra.namespace
    augmented_matrix = namespace['asarray']([[*row, items.get(k, 0)] for k, row in f.kernel.items()])
    x = namespace['linalg'].solve(augmented_matrix[:, :-1], augmented_matrix[:, -1:])
    return f.arguments[f._open_positions[0]](f.algebra, f.algebra.values_asarray(x))
