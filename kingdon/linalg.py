"""
Operations on a geometric function as a whole rather than on its
output, under the names numpy gives them for matrices. Each raises for
a geometric function that is not an extensor, because only an extensor
has a matrix, its kernel, for the operation to mirror.
"""
from __future__ import annotations

from functools import reduce

from kingdon.multivector import MultiVector, MultiVectorType, _coefficients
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


def solve(f: GeometricFunction, b: MultiVector | GeometricFunction) -> MultiVector | GeometricFunction:
    """
    Solve :code:`f(x) = b` for the free components of `x`.
    For an extensor `b` of any arity, :code:`h = solve(f, b)` gives
    :code:`f(h(*v)) == b(*v)`.
    """
    namespace = f.algebra.namespace
    kernel = f.kernel
    a = namespace['asarray'](kernel.values())
    input_type = next(arg for arg in f.arguments if isinstance(arg, MultiVectorType))
    # In free coordinates, f(x) = A x + c. The free input columns form A,
    # and evaluating the kernel on the fixed components alone gives c.
    fixed_part = input_type.fromkeysvalues(f.algebra, (), [], raw=True)
    free = [i for i, value in enumerate(fixed_part.type_layout.values()) if value is ...]
    if len(free) < len(fixed_part.type_layout):
        a = a[:, free]

    def solve_linear(target):
        """
        Solve A x = b for the free input components x, where A is the
        linear part of `f` and b holds the free components of `target`.
        """
        coefficients = _coefficients(target.asmvtype(type(kernel)), kernel.keys())
        rhs = namespace['asarray'](f.algebra.values_asarray(coefficients))
        # Each combination of input blades is one right-hand side.
        if len(rhs.shape) > 2:
            x = namespace['linalg'].solve(a, rhs.reshape(rhs.shape[0], -1)).reshape(rhs.shape)
        else:
            x = namespace['linalg'].solve(a, rhs)
        return input_type(f.algebra, f.algebra.values_asarray(x))

    if isinstance(b, GeometricFunction):
        x = solve_linear(b.kernel)(*(arg for arg in b.arguments if isinstance(arg, MultiVectorType)))
    else:
        x = solve_linear(b)
    # Subtract A⁻¹c once, since a correction inside b's kernel would scale with its arguments.
    # Removing fixed_part from the correction preserves the fixed components of x.
    return x - (solve_linear(kernel(fixed_part)) - fixed_part) if fixed_part else x
