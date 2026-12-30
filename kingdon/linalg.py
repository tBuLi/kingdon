"""
Operations on a geometric function as a whole rather than on its
output, under the names numpy gives them for matrices. Each raises for
a geometric function that is not an extensor, because only an extensor
has a matrix, its kernel, for the operation to mirror.
"""
from __future__ import annotations

from functools import reduce
from math import prod

from kingdon.multivector import MultiVector, MultiVectorType, _coefficients
from kingdon.operator_dict import GeometricFunction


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
    f.kernel  # noqa: B018 - a geometric function that is not an extensor raises here.
    if n == 0:
        return f.algebra.geometric_function(lambda a: a)(next(arg for arg in f.arguments if isinstance(arg, MultiVectorType)))
    return reduce(lambda composition, _: f(composition), range(n - 1), f)


def solve(f: GeometricFunction, b: MultiVector | GeometricFunction) -> MultiVector | GeometricFunction:
    """
    Solve :code:`f(x) = b` for the free components of `x`.
    For an extensor `b` of any degree, :code:`h = solve(f, b)` gives
    :code:`f(h(*v)) == b(*v)`.

    :raises TypeError: If `f` is not an extensor of one argument.
    """
    if f.degree != 1:
        raise TypeError(f'Can only solve for the input of a geometric function of one argument, but {f!r} takes {f.degree}.')
    namespace = f.algebra.namespace
    moveaxis = namespace['moveaxis']
    kernel = f.kernel
    input_type = next(arg for arg in f.arguments if isinstance(arg, MultiVectorType))
    # In free coordinates, f(x) = A x + c. The free input columns form A,
    # and evaluating the kernel on the fixed components alone gives c.
    fixed_part = input_type.fromkeysvalues(f.algebra, (), [], raw=True)
    fixed = {i for i, value in enumerate(fixed_part.type_layout.values()) if value is not ...}
    a = namespace['asarray'](f.algebra.values_asarray([[c for i, c in enumerate(row) if i not in fixed] for row in kernel.values()]))

    def solve_linear(target, degree=0):
        """
        Solve A x = b for the free input components x, where A is the
        linear part of `f` and b holds the free components of `target`.
        """
        target = target.asmvtype(type(kernel))
        # Without coefficients in b, only A can give the zeros a type and shape.
        coefficients = _coefficients(target, kernel.keys()) if target.keys() else [0 * a[0, 0]] * len(kernel.keys())
        rhs = namespace['asarray'](f.algebra.values_asarray(coefficients))
        # Each combination of input blades is one right-hand side, and so is each batch element if they all share one matrix.
        columns = rhs.shape[1:1 + degree] if a.shape[2:] else rhs.shape[1:]
        rhs = rhs.reshape(rhs.shape[0], prod(columns), *rhs.shape[1 + len(columns):])
        # The array API expects matrices in the last two axes, while a kernel ends with its batch.
        x = moveaxis(namespace['linalg'].solve(*(moveaxis(m, (0, 1), (-2, -1)) for m in (a, rhs))), (-2, -1), (0, 1))
        return input_type(f.algebra, f.algebra.values_asarray(x.reshape(x.shape[0], *columns, *x.shape[2:])))

    if isinstance(b, GeometricFunction):
        x = solve_linear(b.kernel, b.degree)(*(arg for arg in b.arguments if isinstance(arg, MultiVectorType)))
    else:
        x = solve_linear(b)
    # Subtract A⁻¹c once, since a correction inside b's kernel would scale with its arguments.
    # Removing fixed_part from the correction preserves the fixed components of x.
    return x - (solve_linear(kernel(fixed_part)) - fixed_part) if fixed_part else x
