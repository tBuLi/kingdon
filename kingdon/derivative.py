""" Differential operators, which act on geometric functions by a bilinear product, and the hyper-dual differentiation behind them. """
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache, cached_property, reduce

import kingdon.operators as ops
from kingdon.multivector import MultiVector, MultiVectorType
from kingdon.operator_dict import AlgebraError, GeometricFunction, _cached_geometric_function, _compose, _declared_inputs, _geometric_function_of, _print_template, _symbolic_mvs, _with_curried
from kingdon.polynomial import RationalPolynomial
from kingdon.taperecorder import TapeRecorder


# Every partial symbol is named with this prefix, so its name tells it apart from other symbols.
_PARTIAL = '∂'


@dataclass(frozen=True)
class DifferentialOperator:
    """
    A linear operator in vector derivatives. Its :attr:`function` is
    linear in one open vector placeholder per derivative, which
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
    positions: tuple[int]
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
        pass. Each placeholder is the vector derivative
        :math:`\\sum_k e^k \\partial_{p,k}`, where the commuting symbol
        :math:`\\partial_{p,k}` is the partial along coordinate :math:`k`
        of open argument :math:`p`.
        """
        mvs = _symbolic_mvs(self.function.operator_dict, *_declared_inputs(self.function), RationalPolynomial.fromname)
        return self._symbolic(mvs[i] for i in self.function._curried_arguments)

    @property
    def grades(self) -> tuple[int]:
        return self.mv.grades

    def grade(self, *grades) -> DifferentialOperator:
        projection = _geometric_function_of(self.algebra, f'grade({{0}}, {grades})', lambda mv: mv.grade(*grades), [self.algebra.mvtype])
        return replace(self, function=projection(self.function))

    def _symbolic(self, curried):
        """ :attr:`mv` for these values of the curried arguments of :attr:`function`. """
        algebra, curried, placeholders = self.algebra, iter(curried), []
        for p, mvtype in zip(self.positions, (a for a in self.function.arguments if isinstance(a, MultiVectorType))):
            terms = (ops.dict_to_multivector({k: v * RationalPolynomial.fromname(self._partial(p, key)) for k, v in algebra.blades[algebra.bin2canon[key]].inv().items()}, algebra)
                     for key in mvtype.sanitize_keys_grades(algebra, full_layout=False))
            placeholders.append(reduce(ops.add, terms, ops.dict_to_multivector({}, algebra)))
        return self.function.operator_dict.codegen(*_with_curried(self.function, placeholders, lambda _: next(curried)))

    def _partial(self, p, key) -> str:
        """ The name of the partial symbol along vector :code:`key` of open argument :code:`p`. """
        return f'{_PARTIAL}{p}_{self.algebra.bin2canon[key][1:]}'

    def _terms(self, curried) -> dict[tuple[tuple[int, int], ...], MultiVector]:
        """
        :meth:`_symbolic` as a coefficient multivector per monomial in
        partial symbols, keyed by the open argument and vector key of
        each of its partials.
        """
        algebra = self.algebra
        partials = {self._partial(p, key): (p, key) for p in self.positions for key in algebra.mvtype.sanitize_keys_grades(algebra, full_layout=False)}
        terms = {}
        for k, v in self._symbolic(curried).items():
            v = RationalPolynomial(v)
            for monomial, c in v.numer.collect(partials).items():
                terms.setdefault(tuple(partials[name] for name in monomial), {})[k] = RationalPolynomial(c, v.denom)
        return {monomial: ops.dict_to_multivector(c, algebra) for monomial, c in terms.items()}

    def _bind(self, f: GeometricFunction, args):
        """ The call of :code:`f` with :code:`args`, which include this differential operator. """
        return _bind_differential_operator(f, args)

    def _apply(self, f: GeometricFunction, product, right):
        if self.value is not None:
            applied = replace(self, value=None)._apply(f, product, right)
            # A field is constant in an absent argument, so its value leaves the open arguments intact.
            return applied if self.positions[0] >= f.arity else applied(*(None,) * self.positions[0], self.value)
        algebra, operator, count, function = f.algebra, f.operator_dict, len(f.arguments), self.function
        # A field is constant in an absent argument and along a vector its declared type does not have.
        free = {(p, key) for p, i in enumerate(f._open_positions) for key in f.arguments[i].sanitize_keys_grades(algebra, full_layout=False)}
        operands = _print_template(operator), ''.join(f'{_PARTIAL}{p}' for p in reversed(self.positions))
        template = f"{product.__name__}({', '.join(operands if right else reversed(operands))})"
        hints = [*operator.codegen_input_types.values(), *(h for h, a in zip(function.codegen_input_types.values(), function.arguments) if not isinstance(a, MultiVectorType))]
        key = 'derivative', id(function.operator_dict), tuple(a if isinstance(a, MultiVectorType) else None for a in function.arguments), self.positions, product, right, tuple((p, f.arguments[p]) for p in f._open_positions)

        @_cached_geometric_function(f, key, template, hints, (*f.arguments, *function._curried_arguments.values()))
        def derivative(*mvs):
            """ Each coefficient of the operator times the mixed differential of the field along the vectors of its partials. """
            terms = []
            for partials, coefficient in self._terms(mvs[count:]).items():
                if set(partials) <= free:
                    variation = _differentiate(operator.codegen, mvs[:count], f._open_positions, [(f._open_positions[p], ops.dict_to_multivector({key: 1}, algebra)) for p, key in partials])
                    terms.append(product(variation, coefficient) if right else product(coefficient, variation))
            return reduce(ops.add, terms, ops.dict_to_multivector({}, algebra))

        return derivative


def _bind_differential_operator(f: GeometricFunction, args):
    """
    A binary operation of a differential operator with a multivector or
    another differential operator composes their functions. A bilinear
    product with a geometric function applies the operator to it.
    """
    product = f.operator_dict.codegen
    i = next(i for i, arg in enumerate(args) if isinstance(arg, DifferentialOperator))
    if len(args) != 2:
        raise TypeError('A differential operator takes part in binary operations.')
    d, other = args[i], args[1 - i]
    if getattr(other, 'algebra', d.algebra) != d.algebra:
        raise AlgebraError('Differential operator operands belong to different algebras.')
    if isinstance(other, GeometricFunction):
        if not _acts_on_geometric_function(product):
            raise TypeError('A differential operator acts on a geometric function by a bilinear product.')
        return d._apply(other, product, right=i == 1)
    if isinstance(other, DifferentialOperator) and (d.value is not None or other.value is not None):
        raise TypeError('Compose derivatives on open arguments before supplying values.')
    operators = [arg for arg in args if isinstance(arg, DifferentialOperator)]
    function = _compose(f, [arg.function if isinstance(arg, DifferentialOperator) else arg for arg in args], sum_shares=False)
    positions = sum((o.positions for o in operators), ())
    if function.arity != len(positions):
        raise TypeError('A differential operator only combines with multivectors and other differential operators.')
    d = DifferentialOperator(function, positions, d.value)
    if product is ops.div and any(name.startswith(_PARTIAL) for v in d.mv.values() for _, *names in RationalPolynomial(v).denom.args for name in names):
        raise TypeError('Dividing by a differential operator does not give one of finite order.')
    return d


def _acts_on_geometric_function(product) -> bool:
    """
    Whether a differential operator acts on a geometric function by
    :code:`product`: every product it delegates to :class:`MultiVector`
    does, except the sum and quotient, which only compose operators.
    """
    method = getattr(DifferentialOperator, product.__name__, None)
    return product not in (ops.add, ops.div) and method is not None and method is getattr(MultiVector, product.__name__, None)


def _differentiate(function, mvs, varying, directions):
    """
    The mixed differential of :code:`function(*mvs)` along each
    (position, direction) pair, from one evaluation on hyper-dual
    coefficients: the bivectors :math:`e_{2j} e_{2j+1}` of a null
    algebra commute and square to zero, so the coefficient of their
    product is the mixed derivative. The inputs at the positions in
    :code:`varying` get hyper-dual coefficients, the others are kept.
    """
    directions = list(directions)
    if not directions:
        return function(*mvs)
    dual = _dual_algebra(type(directions[0][1].algebra), len(directions))

    def lift(mv, key=0):
        return type(mv).fromkeysvalues(mv.algebra, mv.keys(), [dual.mvtype.fromkeysvalues(dual, (key,), [v], raw=True) for v in mv.values()], raw=True)

    # Curried inputs stay as they are, since one may be the direction of a nested derivative, which builds a polynomial from it.
    inputs = [lift(mv) if i in varying else mv for i, mv in enumerate(mvs)]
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
