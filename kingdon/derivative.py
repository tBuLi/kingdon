""" Differential operators, which act on geometric functions by a bilinear product, and the hyper-dual differentiation behind them. """
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache, cached_property, reduce

import kingdon.operators as ops
from kingdon.multivector import MultiVector, MultiVectorType
from kingdon.operator_dict import AlgebraError, GeometricFunction
from kingdon.polynomial import RationalPolynomial
from kingdon.taperecorder import TapeRecorder


# Every partial symbol is named with this prefix, so its name tells it apart from other symbols.
_PARTIAL = '∂'


@dataclass(frozen=True)
class DifferentialOperator:
    """
    A linear operator in multivector derivatives. Its :attr:`function`
    is linear in one open placeholder per derivative, which
    differentiates the open argument of the operand at the same index
    of :attr:`positions`. With a :attr:`value`, the first of those
    arguments is then curried to it.

    For example, the simplicial derivative of two vector arguments::

        >>> Dx = alg.derivative(Vector)
        >>> Dy = alg.derivative(None, Vector)
        >>> S = (Dy ^ Dx) / 2
        >>> S.function
        div(op(∂(Vector), ∂(Vector)), <curried Scalar>)
        >>> S.positions
        (1, 0)

    Its first placeholder differentiates the second open argument of
    the operand, and its second placeholder the first.
    """
    function: GeometricFunction
    positions: tuple[int, ...]
    value: MultiVector | TapeRecorder | None = None

    __array_priority__ = MultiVector.__array_priority__
    gp = __mul__ = MultiVector.gp
    __rmul__ = MultiVector.__rmul__
    ip = __or__ = MultiVector.ip
    op = __xor__ = MultiVector.op
    cp = MultiVector.cp
    acp = MultiVector.acp
    lc = MultiVector.lc
    rc = MultiVector.rc
    sp = MultiVector.sp
    rp = MultiVector.rp
    add = __add__ = __radd__ = MultiVector.add
    div = __truediv__ = MultiVector.div

    @property
    def algebra(self):
        return self.function.algebra

    @cached_property
    def mv(self) -> MultiVector:
        """
        The symbolic multivector of this operator, which determines its
        algebraic action. Curried arguments are symbols, as in a symbolic
        pass. Each placeholder is the multivector derivative
        :math:`\\sum_K e^K \\partial_{p,K}`, where the commuting symbol
        :math:`\\partial_{p,K}` is the partial along blade :math:`K` of
        open argument :math:`p`.
        """
        types = tuple(a for a in self.function.arguments if isinstance(a, MultiVectorType))
        return self.function._symbolic(_placeholders(self.algebra, self.positions, types)[0])

    @property
    def grades(self) -> tuple[int]:
        return self.mv.grades

    def grade(self, *grades) -> DifferentialOperator:
        return replace(self, function=self.function.grade(*grades))

    def _bind(self, compose: Callable[[list], GeometricFunction], product: Callable, args):
        """ Compose operator arguments or apply product to a field. """
        if len(args) != 2:
            raise TypeError('A differential operator takes part in binary operations.')
        right = args[0] is not self
        other = args[0] if right else args[1]
        if getattr(other, 'algebra', self.algebra) != self.algebra:
            raise AlgebraError('Differential operator operands belong to different algebras.')
        if isinstance(other, GeometricFunction):
            if not _acts_on_geometric_function(product):
                raise TypeError('A differential operator acts on a geometric function by a bilinear product.')
            return self._apply(other, product, right)
        positions = self.positions
        if isinstance(other, DifferentialOperator):
            if self.value is not None or other.value is not None:
                raise TypeError('Compose derivatives on open arguments before supplying values.')
            positions += other.positions
            other = other.function
        function = compose([other, self.function] if right else [self.function, other])
        if function.degree != len(positions):
            raise TypeError('A differential operator only combines with multivectors and other differential operators.')
        d = DifferentialOperator(function, positions, self.value)
        if product is ops.div and any(name.startswith(_PARTIAL) for v in d.mv.values() for _, *names in RationalPolynomial(v).denom.args for name in names):
            raise TypeError('Dividing by a differential operator does not give one of finite order.')
        return d

    def _apply(self, f: GeometricFunction, product, right):
        if self.value is not None:
            applied = replace(self, value=None)._apply(f, product, right)
            # A field is constant in an absent argument, so its value leaves the open arguments intact.
            return applied if self.positions[0] >= f.degree else applied(*(None,) * self.positions[0], self.value)
        algebra = self.algebra
        # A field is constant in an absent argument and along a blade its declared type does not have.
        free = {(p, key) for p, mvtype in enumerate(a for a in f.arguments if isinstance(a, MultiVectorType)) for key in mvtype.sanitize_keys_grades(algebra, full_layout=False)}
        differentiated = self.positions
        types = tuple(a for a in self.function.arguments if isinstance(a, MultiVectorType))
        name = ''.join(f'{_PARTIAL}{p}' for p in reversed(differentiated))

        def derivative(field, inputs, evaluate):
            placeholders, partials = _placeholders(algebra, differentiated, types)
            terms = []
            for monomial, coefficient in _terms(evaluate(*placeholders), partials).items():
                if set(monomial) <= free:
                    variation = _differentiate(field, inputs, [(p, ops.dict_to_multivector({key: 1}, algebra)) for p, key in monomial])
                    terms.append(product(variation, coefficient) if right else product(coefficient, variation))
            return reduce(ops.add, terms, ops.dict_to_multivector({}, algebra))

        return f._derivative(self.function, name, product, right, derivative)


def _placeholders(algebra, positions: tuple[int, ...], types: tuple[type, ...]) -> tuple[list[MultiVector], dict[str, tuple[int, int]]]:
    """
    Write the multivector derivative with respect to each argument in
    positions as a multivector whose coefficients are symbols for the
    partial derivatives. The matching entry of types says which blades
    to differentiate along. Also return which argument and blade each
    symbol stands for.
    """
    placeholders, partials = [], {}
    for p, mvtype in zip(positions, types):
        placeholder = ops.dict_to_multivector({}, algebra)
        for key in mvtype.sanitize_keys_grades(algebra, full_layout=False):
            blade = algebra.bin2canon[key]
            name = f'{_PARTIAL}{p}_{blade[1:]}'
            partials[name] = p, key
            placeholder += algebra.blades[blade].inv() * RationalPolynomial.fromname(name)
        placeholders.append(placeholder)
    return placeholders, partials


def _terms(mv: MultiVector, partials: dict[str, tuple[int, int]]) -> dict[tuple[tuple[int, int], ...], MultiVector]:
    """
    Split mv, a multivector with partial derivative symbols in its
    coefficients, into the partial derivatives to take and the
    multivector that multiplies each of them. The names of the symbols
    are the keys of partials, and its values identify them in the
    result.
    """
    terms = {}
    for k, v in mv.items():
        v = RationalPolynomial(v)
        for monomial, c in v.numer.collect(partials).items():
            terms.setdefault(tuple(partials[name] for name in monomial), {})[k] = RationalPolynomial(c, v.denom)
    return {monomial: ops.dict_to_multivector(c, mv.algebra) for monomial, c in terms.items()}


def _acts_on_geometric_function(product) -> bool:
    """
    Whether a differential operator acts on a geometric function by
    :code:`product`: every product it delegates to :class:`MultiVector`
    does, except the sum and quotient, which only compose operators.
    """
    method = getattr(DifferentialOperator, product.__name__, None)
    return product not in (ops.add, ops.div) and method is not None and method is getattr(MultiVector, product.__name__, None)


def _differentiate(function, mvs, directions):
    """
    The mixed differential of :code:`function(*mvs)` along each
    (position, direction) pair, from one evaluation on hyper-dual
    coefficients: the bivectors :math:`e_{2j} e_{2j+1}` of a null
    algebra commute and square to zero, so the coefficient of their
    product is the mixed derivative.
    """
    if not directions:
        return function(*mvs)
    dual = _dual_algebra(type(directions[0][1].algebra), len(directions))

    def lift(mv, key=0):
        return type(mv).fromkeysvalues(mv.algebra, mv.keys(), [dual.mvtype.fromkeysvalues(dual, (key,), [v], raw=True) for v in mv.values()], raw=True)

    # Curried inputs stay as they are, since one may be the direction of a nested derivative, which builds a polynomial from it.
    inputs = [lift(mv) for mv in mvs]
    for j, (position, direction) in enumerate(directions):
        inputs[position] = ops.add(inputs[position], lift(direction, 3 << 2 * j))
    result, top = function(*inputs).asmvtype(), (1 << 2 * len(directions)) - 1
    return ops.dict_to_multivector({k: dict(v.items()).get(top, 0) if isinstance(v, MultiVector) else 0 for k, v in result.items()}, result.algebra)


@cache
def _dual_algebra(algebra_class, count):
    # Built from the class of the differentiated algebra, because importing Algebra here would be an import cycle.
    return type(algebra_class.__name__, (algebra_class,), {'_apply_elementary_function': _apply_elementary_function})(r=2 * count)


def _apply_elementary_function(dual, function, partials, args, params):
    """
    Return the elementary function :code:`function` of the arguments
    :code:`args` and the constants :code:`params`, where some of
    :code:`args` are hyper-dual numbers of the algebra :code:`dual`:
    multivectors whose non-scalar parts carry derivatives.
    :code:`partials` holds the partial derivative of :code:`function`
    by each of :code:`args`. The result is the hyper-dual number
    holding the value of :code:`function` and its derivatives.
    """
    # A hyper-dual number is p + q ε for a nilpotent unit ε of which p and q are free, so f(p + q ε) = f(p) + Σ ∂f(p) q ε.
    values = [dict(x.items()) if isinstance(x, MultiVector) else {0: x} for x in args]
    key = next((k for v in values for k in v if k), None)
    if key is None:
        # Kept a multivector, since nested derivatives use the same algebra one level down, where it would be read as its dual part.
        return ops.dict_to_multivector({0: function(*(v.get(0, 0) for v in values), *params)}, dual)
    unit = 3 * (key & -key)
    p = [ops.dict_to_multivector({k: x for k, x in v.items() if not k & unit}, dual) for v in values]
    q = [{k ^ unit: x for k, x in v.items() if k & unit} for v in values]
    variation = sum(partial(*p, *params) * ops.dict_to_multivector(qi, dual) for partial, qi in zip(partials, q) if qi)
    return ops.dict_to_multivector({k | unit: x for k, x in variation.items()}, dual) + function(*p, *params)
