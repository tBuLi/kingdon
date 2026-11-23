"""
Every operator of an algebra is a :class:`Map`, and every Map has an
:class:`OperatorDict` that makes and caches its code.

What a call :code:`f(*args)` does:

1. With a multivector for every open argument, the OperatorDict of the
   Map looks up the code for their types and keys, makes it with its
   :code:`code_generator` if it has none yet, and runs it.
   :code:`code_generator` is :func:`compile_symbolic`,
   :func:`compile_recorded`, or in a large algebra
   :func:`call_directly`.
2. Anything else goes to :func:`_bind_arguments`. Tapes record the Map,
   Maps compose with it, and types and values give a new Map with those
   arguments: a specialization or a curried Map.
3. The code of a curried Map comes from :func:`_curried_code`. It
   factors a symbolic pass of the function into the code of the curried
   coefficients and the code that takes them, and the
   :class:`CurryingCache` of the operator keeps both, so currying a new
   value compiles nothing.
4. :attr:`Map.kernel` and :attr:`Map.outermorphism` read the same cache,
   for the whole layout of the declared types.
"""
from __future__ import annotations

from typing import TYPE_CHECKING
from types import NoneType
from dataclasses import dataclass, field, replace, InitVar
from collections.abc import Mapping, Callable, Iterable
from functools import wraps, cached_property, partial, reduce
import inspect
import string

import numpy as np

import kingdon.operators as ops
from kingdon.codegen import CompiledExpression, CurriedCode, DirectExpression, SymbolicPass, do_compile, do_compile_curried, do_compile_symbolic, kernel_entries, open_output_index, resolve_layout, symbolic_pass
from kingdon.multivector import MultiVector, MultiVectorType, Scalar, Shape, Vector, stack
from kingdon.polynomial import RationalPolynomial
from kingdon.taperecorder import TapeRecorder
if TYPE_CHECKING:
    from kingdon.algebra import Algebra


class AlgebraError(Exception):
    """ Raised when an operation is not defined for its inputs. """


def resolve_and_expand(func):
    """
    Decorator which makes :code:`func` compatible function over MVs compatible with the broader ganja.js style
    broadcasting rules:
    - binary and unary operators can be applied to lists & tuples, e.g. :code:`x * [y, z]` or :code:`alg.gp([y, z], x)`.
    - binary and unary operators can be applied to functions without any arguments, e.g. :code:`x * lambda: y * z` or
    :code:`alg.gp(lambda: y * z, x)`.
    """
    @wraps(func)
    def wrapper(*mvs):
        mvs = list(mvs)
        for i, mv in enumerate(mvs):
            # Multivector types and Maps are callable too, but are Map arguments as they are.
            while not isinstance(mv, (MultiVector, MultiVectorType, Map)) and isinstance(mv, Callable):
                mv = mv()
            mvs[i] = mv

        for i, mv in enumerate(mvs):
            if isinstance(mv, (tuple, list)):
                return type(mv)(wrapper(*mvs[:i], x, *mvs[i + 1:]) for x in mv)

        return func(*mvs)

    return wrapper


def _type_and_keys(mv: MultiVector) -> tuple[type, tuple[int]]:
    """
    What the code for a multivector depends on, and so the key of the
    code caches.
    """
    return type(mv), mv.keys()


def _layout_keys(algebra, mvtype: type) -> tuple[int]:
    """ The keys of the whole layout of :code:`mvtype`, fixed components included, which is what an axis of a kernel follows. """
    return tuple(algebra._type_layouts.get(mvtype) or mvtype.sanitize_keys_grades(algebra, full_layout=False))


def _cached(cache: dict, key, make):
    """
    :code:`cache[key]`, made by calling :code:`make` the first time.
    """
    if key not in cache:
        cache[key] = make()
    return cache[key]


def _resolved_signature(codegen) -> inspect.Signature:
    """
    The signature of the function of an operator, from which its type
    hints and output type are read.
    """
    # A hint written as a string is the type it names in the module of the function. The built-ins only import MultiVector for type checkers.
    return inspect.signature(codegen, eval_str=True, locals={'MultiVector': MultiVector})


def _codegen_options(operator: OperatorDict) -> dict:
    """
    The options of an operator that every compile of its code is given.
    """
    return dict(lambdifier=operator.lambdifier, lambdifier_kwargs=operator.lambdifier_kwargs, wrapper=operator.wrapper, values_asarray=operator.values_asarray)


def _unrolled_shape(hint, shape):
    if not isinstance(hint, Shape):
        return ()
    return (shape[0],) if hint == (None,) else tuple(hint)


def _symbolic_mvs(operator: OperatorDict, types_in: tuple[tuple[type, tuple[int]]], shapes_in: tuple[tuple[int]], symbolcls) -> tuple[MultiVector]:
    """
    A multivector of symbols for each argument of an operator, on which
    its function runs to generate its code or to curry it.
    """
    algebra = operator.algebra

    def symbolic_mv(name, hint, mvtype, keys, shape):
        lengths = _unrolled_shape(hint, shape)
        # During codegen we need to ignore full_layout
        if not lengths:
            return mvtype.fromname(algebra, name, keys, symbolcls=symbolcls, full_layout=False)
        if len(lengths) > 1 or lengths[0] == 0:  # One axis per length, as a kernel has.
            symbols = lambda name, lengths: [symbols(f'{name}_{k}', lengths[1:]) for k in range(lengths[0])] if lengths else symbolcls(name)
            return mvtype.fromkeysvalues(algebra, keys, [symbols(f'{name}{key}', lengths) for key in keys], raw=True)
        return stack([mvtype.fromname(algebra, f'{name}_{k}', keys, symbolcls=symbolcls, full_layout=False) for k in range(lengths[0])])

    return tuple(symbolic_mv(name, hint, mvtype, keys, shape) for (name, hint), (mvtype, keys), shape in zip(operator.codegen_input_types.items(), types_in, shapes_in))


def compile_symbolic(operator: OperatorDict, types_in, shapes_in) -> CompiledExpression:
    """
    The default :code:`code_generator` of an :class:`OperatorDict`:
    compile a symbolic pass of its function. This is the only one with
    which a curried Map factors, see :class:`CurryingCache`.
    """
    mvs = _symbolic_mvs(operator, types_in, shapes_in, operator.codegen_symbolcls)
    return do_compile_symbolic(operator.codegen, *mvs, name=operator.name, **_codegen_options(operator))._replace(simplify=True)


def compile_recorded(operator: OperatorDict, types_in, shapes_in) -> CompiledExpression:
    """
    The :code:`code_generator` of an operator added with
    :code:`symbolic=False`: run its function on tapes, which record the
    operators it calls, and compile that recording. It is cheaper than
    :func:`compile_symbolic` for a large function, but the code is not
    optimized across those operators.
    """
    tapes = []
    for (name, hint), (mvtype, keys), shape in zip(operator.codegen_input_types.items(), types_in, shapes_in):
        tapes.append(TapeRecorder.fromname(operator.algebra, name, keys, mvtype=mvtype, shape=_unrolled_shape(hint, shape)))
    return do_compile(operator.codegen, *tapes, name=operator.name, wrapper=operator.wrapper, values_asarray=operator.values_asarray)


def call_directly(operator: OperatorDict, types_in, shapes_in) -> DirectExpression:
    """
    The :code:`code_generator` of the operators of a large algebra,
    where generating code is too costly. Nothing is compiled: the code
    calls the function of the operator on the multivectors themselves.
    The keys of the output are not known in advance, so they are all
    those of the algebra.
    """
    algebra, func = operator.algebra, operator.codegen
    return DirectExpression(algebra, tuple(algebra.canon2bin.values()), func, algebra.mvtype, wrapped_func=operator.wrapper(func) if operator.wrapper else func)


@dataclass
class OperatorDict(Mapping):
    """
    A dict-like object which performs codegen of a particular operator,
    and caches the result for future use. For example, to generate the geometric product,
    we create an OperatorDict as follows::

        import kingdon.operators as ops
        alg = Algebra(3, 0, 1)
        gp = OperatorDict('gp', codegen=ops.gp, algebra=alg)

    Here, :code:`ops.gp` is a function that takes two symbolic
    :class:`~kingdon.multivector.MultiVector` as input and outputs a
    single :class:`~kingdon.multivector.MultiVector`. Every :class:`Map`
    has one, which is shared by its specializations.

    :param name: The name of the operator. The operator of a Map without
        a name of its own has how that Map prints here instead, with a
        placeholder for each argument.
    :param code_generator: The function that makes the code for the
        types and keys of the inputs, and for their shapes:
        :func:`compile_symbolic`, :func:`compile_recorded` or
        :func:`call_directly`.
    """
    name: str
    codegen: Callable
    algebra: Algebra
    operator_dict: dict = field(default_factory=dict, init=False)
    codegen_symbolcls: Callable = field(default=None, repr=False)
    lambdifier: Callable = field(default=None, repr=False)
    lambdifier_kwargs: dict = field(default_factory=dict, repr=False)
    wrapper: Callable = field(default=None, repr=False)
    values_asarray: Callable = field(default=None, repr=False)
    code_generator: Callable = field(default=compile_symbolic, repr=False)
    _currying_caches: dict = field(default_factory=dict, init=False, repr=False, compare=False)  # The :class:`CurryingCache` for each set of types and keys.

    def __post_init__(self):
         # If the user forces a different codegen settings for this operator then give them what they want.
        if not self.codegen_symbolcls:
            self.codegen_symbolcls = self.algebra.codegen_symbolcls
        if not self.lambdifier and self.algebra.lambdifier:
            self.lambdifier = self.algebra.lambdifier
        if not self.wrapper and self.algebra.wrapper:
            self.wrapper = self.algebra.wrapper
        if not self.values_asarray:
            self.values_asarray = self.algebra.values_asarray

    def __len__(self):
        return len(self.operator_dict)

    def __getitem__(self, mvs: tuple[MultiVector]) -> CompiledExpression:
        return _code_for(self, tuple(map(_type_and_keys, mvs)), [mv.shape for mv in mvs])

    def __contains__(self, mvs: tuple[MultiVector]):
        return self._cache_key(tuple(map(_type_and_keys, mvs)), [mv.shape for mv in mvs]) in self.operator_dict

    def __iter__(self):
        return iter(self.operator_dict)

    def __call__(self, *mvs):
        """
        The operator on multivectors. Anything else is taken to be a
        scalar.
        """
        # List comprehensions, because they are inlined and this is the hot path.
        mvs = [mv if isinstance(mv, MultiVector) else Scalar.fromkeysvalues(self.algebra, (0,), [mv]) for mv in mvs]
        for mv in mvs:
            if self.algebra != mv.algebra:
                raise AlgebraError("Cannot multiply elements of different algebra's.")
        types_in = tuple([(type(mv), mv.keys()) for mv in mvs])
        if not self._dynamic_positions and (code := self.operator_dict.get(types_in)) is not None:
            return code(*mvs)
        return _code_for(self, types_in, [mv.shape for mv in mvs])(*mvs)

    @cached_property
    def _dynamic_positions(self):
        """Locate arguments whose first axis determines how many entries the symbolic pass unrolls."""
        return tuple(i for i, hint in enumerate(self.codegen_input_types.values()) if isinstance(hint, Shape) and hint == (None,))

    def _cache_key(self, types, shapes):
        """Key generated work by blade layout and the lengths of dynamically unrolled axes."""
        if not self._dynamic_positions:
            return types
        return types, tuple(shapes[i][0] for i in self._dynamic_positions)

    @cached_property
    def codegen_input_types(self) -> dict:
        """
        The type hint of each argument of :code:`codegen` by its name,
        which is the multivector type of the algebra for an argument
        without one.
        """
        return {name: self.algebra.mvtype if p.annotation is p.empty else p.annotation
                for name, p in _resolved_signature(self.codegen).parameters.items() if p.default is p.empty}


class UnaryOperatorDict(OperatorDict):
    """
    The OperatorDict of a unary operator of the algebra, which takes a
    multivector where an OperatorDict takes a tuple of them.
    """
    def __contains__(self, mv: MultiVector):
        return super().__contains__((mv,))

    def __getitem__(self, mv: MultiVector):
        return super().__getitem__((mv,))


def _code_for(operator: OperatorDict, types_in, shapes_in) -> CompiledExpression:
    """
    The code of an operator for these types and keys, made by its
    :code:`code_generator` the first time.
    """
    def generate():
        alg = operator.algebra
        if operator.code_generator is compile_symbolic and alg._type_shape_siblings and not any(isinstance(h, Shape) for h in operator.codegen_input_types.values()):
            plain = tuple((next((c for c in alg._type_shape_siblings.get(cls, ()) if not c._type_shape), cls), keys) for cls, keys in types_in)
            if plain != types_in:
                code = _code_for(operator, plain, shapes_in)
                if code.res_layout is not None:
                    shape = max((cls._type_shape for cls, _ in types_in), key=len)
                    mvtype, layout = resolve_layout(alg._type_layouts, code.res_layout, default=alg.mvtype, shape=shape)
                    if list(layout.items()) == list(alg._type_layouts.get(code.mvtype, {}).items()):
                        return code._replace(mvtype=mvtype)
        return operator.code_generator(operator, types_in, shapes_in)

    return _cached(operator.operator_dict, operator._cache_key(types_in, shapes_in), generate)


def _factors_when_curried(operator: OperatorDict) -> bool:
    """
    Whether currying factors the symbolic result of an operator, see
    :class:`CurryingCache`. Otherwise it is a partial application, which
    only remembers the value.
    """
    return operator.code_generator is compile_symbolic and operator.codegen_symbolcls == RationalPolynomial.fromname


@dataclass
class CurryingCache:
    """
    The symbolic pass of the function of an operator on kingdon's own
    symbols, for one set of types and keys, with the code that currying
    makes from it. Every way to curry these types and their kernel come
    from this one pass, whatever the :code:`code_generator` of the
    operator is. The operator keeps one per set of types and keys, so a
    curried Map only calculates its coefficients, and currying a new
    value compiles nothing.
    """
    operator: OperatorDict
    types: tuple
    shapes: InitVar[tuple]
    symbolic: SymbolicPass = field(init=False)
    factors: dict = field(default_factory=dict, init=False)  # The :class:`~kingdon.codegen.CurriedCode` for each set of curried positions.
    entries: dict = field(default_factory=dict, init=False)  # The kernel entries for each set of curried positions.

    def __post_init__(self, shapes):
        self.symbolic = symbolic_pass(self.operator.codegen, *_symbolic_mvs(self.operator, self.types, shapes, RationalPolynomial.fromname), name=self.operator.name)

    def factor(self, positions: tuple[int, ...]) -> CurriedCode:
        """
        The code that calculates the curried coefficients of the
        arguments at :code:`positions`, and the code that takes them.
        """
        return _cached(self.factors, positions, lambda: do_compile_curried(self.symbolic, self.operator.algebra, positions, **_codegen_options(self.operator)))

    def kernel_entries(self, positions: tuple[int, ...]) -> dict | None:
        """
        The entries of the kernel on the arguments that are not at
        :code:`positions`, see :func:`~kingdon.codegen.kernel_entries`.
        They follow the whole layout of a type, so the pass has to be
        for the keys of that layout.
        """
        def entries():
            factors, algebra = self.factor(positions), self.operator.algebra
            types = [t for i, t in enumerate(self.types) if i not in positions]
            axes = [{symbol: _layout_keys(algebra, mvtype).index(key) for symbol, key in zip(symbols, keys)} for symbols, (mvtype, keys) in zip(factors.symbols, types)]
            fixed = [next(((i, v) for i, v in enumerate(algebra._type_layouts.get(mvtype, {}).values()) if v != ...), None) for mvtype, _ in types]
            return kernel_entries(factors.exprs, factors.names, axes, fixed)

        return _cached(self.entries, positions, entries)


@dataclass(eq=False)
class Map:
    """
    A function from multivectors to a multivector that an algebra can
    generate code for. It is an operator with the declared type of each
    of its open arguments and the value of each curried one. Calling it
    with multivectors evaluates it, with a type specializes it, with a
    value curries it, and with a Map composes it.

    :param operator: The :class:`OperatorDict` of the function of this
        Map.
    :param _arguments: The :attr:`arguments` of this Map, which default
        to the type hints of the function.
    """
    operator: OperatorDict
    _arguments: tuple = None
    accepts_maps: bool = field(default=True, repr=False)
    # replace() passes the root's map cache to every specialized or curried view.
    _maps: dict = field(default_factory=dict, repr=False)
    algebra: Algebra = field(init=False, repr=False)

    neg = __neg__ = MultiVector.neg
    gp = __mul__ = MultiVector.gp
    __rmul__ = MultiVector.__rmul__
    sw = __rshift__ = MultiVector.sw
    __rrshift__ = MultiVector.__rrshift__
    proj = __matmul__ = MultiVector.proj
    __rmatmul__ = MultiVector.__rmatmul__
    cp = MultiVector.cp
    acp = MultiVector.acp
    ip = __or__ = MultiVector.ip
    __ror__ = MultiVector.__ror__
    op = __xor__ = __rxor__ = MultiVector.op
    lc = MultiVector.lc
    rc = MultiVector.rc
    sp = MultiVector.sp
    rp = __and__ = MultiVector.rp
    __rand__ = MultiVector.__rand__
    add = __add__ = __radd__ = MultiVector.add
    sub = __sub__ = MultiVector.sub
    __rsub__ = MultiVector.__rsub__
    div = __truediv__ = MultiVector.div
    __rtruediv__ = MultiVector.__rtruediv__

    def __post_init__(self):
        self.algebra = self.operator.algebra

    @property
    def codegen_input_types(self):
        return self.operator.codegen_input_types

    @property
    def codegen_output_type(self):
        hint = _resolved_signature(self.operator.codegen).return_annotation
        return self.algebra.mvtype if hint is inspect.Signature.empty else hint

    @cached_property
    def arguments(self) -> tuple:
        """
        What this Map has for each argument of its function: the
        declared type of an open argument, or the value of a curried
        one.
        """
        # Read from the hints at first use, so a hint that does not resolve raises there and not when the operator is added.
        if self._arguments is not None:
            return self._arguments
        return tuple(hint.mvtype if isinstance(hint, Shape) else hint for hint in self.operator.codegen_input_types.values())

    @cached_property
    def arity(self) -> int:
        """ The number of open arguments. """
        return len(_open_types(self))

    @cached_property
    def codes(self) -> OperatorDict:
        """
        The code of this Map for each set of types and keys of its open
        arguments. That of a curried Map holds what it needs of the
        curried arguments, so it has an OperatorDict of its own.
        """
        if not _curried_values(self):
            return self.operator
        codes = replace(self.operator, code_generator=lambda _, types_in, shapes_in: _curried_code(self, types_in, shapes_in))
        codes.codegen_input_types = {name: hint for (name, hint), arg in zip(self.operator.codegen_input_types.items(), self.arguments) if isinstance(arg, MultiVectorType)}
        return codes

    def __getitem__(self, mvs) -> CompiledExpression:
        return self.codes[mvs]

    def __repr__(self):
        output = _resolved_signature(self.operator.codegen).return_annotation
        arguments = (a.__name__ if isinstance(a, MultiVectorType) else string.ascii_lowercase[i] for i, a in enumerate(self.arguments))
        return _print_template(self.operator).format(*arguments) + (f' -> {output.__name__}' if output not in (inspect.Signature.empty, self.algebra.mvtype) else '')

    def __call__(self, *args):
        # Multivectors and plain numbers first and a list comprehension, which is inlined, because this is the hot path.
        if len(args) == self.arity and all([isinstance(arg, (MultiVector, int, float)) for arg in args]):
            return self.codes(*args)
        return _bind_arguments(self, *args)

    def __pow__(self, power):
        """ This Map applied :code:`power` times to its own output. """
        if power != int(power) or power < 0:
            raise ValueError(f'A Map can only be raised to a non-negative integer, not {power}.')
        if power == 0:
            return _map_of_function(self.algebra, 'identity({0})', lambda a: a, [self.algebra.mvtype])
        return reduce(lambda composition, _: self(composition), range(power - 1), self)

    @cached_property
    def kernel(self) -> MultiVector:
        """
        The coefficients of this Map on the basis blades of its inputs, as a multivector of its output type with one axis per input, followed by those of its :attr:`shape`.
        An input axis covers the whole layout of that input, fixed components included, while the multivector holds the free components of the output.
        Its entries are the curried coefficients of this Map, so they are whatever the coefficients of the curried arguments are.

        :raises TypeError: If this Map is not linear in each open
            argument. Curried arguments are symbols in this check, so it
            does not depend on their value. A fixed component of a
            declared type counts as the one factor of its argument, so
            for such a type this means multilinear in homogeneous
            coordinates.
        """
        factors, entries = _kernel_factors_and_entries(self)
        coefficients = _curried_coefficients(self, factors)
        # An entry that is zero or a number still has the shape of the others.
        zero = sum(0 * c for c in coefficients)
        batch = _batch_shape(self)
        if batch and getattr(zero, 'shape', ())[-len(batch):] != batch:
            # An empty slice can take any batch shape, even when all its argument's
            # coefficients were discarded. Its sum does not read their values.
            template = zero if getattr(zero, 'shape', ()) else next(
                (c for mv in _curried_values(self).values() for c in mv.values() if getattr(c, 'shape', ())),
                np.empty(0, dtype=int),
            )
            zero = zero + template[:0].reshape((0, *batch)).sum(axis=0)
        mvtype, out = factors.code.mvtype, {key: i for i, key in enumerate(factors.code.keys_out)}

        def axis(position, lengths):
            if lengths:
                return [axis((*position, i), lengths[1:]) for i in range(lengths[0])]
            number, i = entries.get(position, (0, None))
            return zero + (number if i is None else number * coefficients[i])

        lengths = [len(_layout_keys(self.algebra, mvtype)) for mvtype in _open_types(self)]
        keys = mvtype.sanitize_keys_grades(self.algebra, full_layout=False) if mvtype in self.algebra._type_layouts else factors.code.keys_out
        return mvtype.fromkeysvalues(self.algebra, keys, [axis((out.get(key),), lengths) for key in keys], values_asarray=self.operator.values_asarray)

    @property
    def shape(self) -> Shape:
        """ The broadcast of the shapes of the curried arguments, which is the shape of the output for inputs without a shape. """
        return Shape(_batch_shape(self), _code_for_declared_types(self).mvtype)

    @cached_property
    def outermorphism(self) -> Map:
        """ The extension of this linear Map from vectors to vectors to all grades, such that :code:`f.outermorphism(a ^ b) == f(a) ^ f(b)`. """
        if _open_types(self) != (Vector,) or not set(_code_for_declared_types(self).keys_out) <= set(_layout_keys(self.algebra, Vector)):
            raise TypeError(f'{self!r} is not a Map from vectors to vectors, so it has no outermorphism.')
        _kernel_factors_and_entries(self)  # A Map that is not linear raises here.
        algebra, operator, position = self.algebra, self.operator, self.arguments.index(Vector)

        def outermorphism(*mvs):
            images = {}

            def image(blade: str):
                """ The wedge of the images of the basis vectors of a blade, in the order of its name, in which its coefficient is given. """
                for digit in blade[1:]:
                    if digit not in images:
                        images[digit] = operator.codegen(*mvs[:position], algebra.blades[f'e{digit}'].asmvtype(), *mvs[position + 1:])
                return reduce(ops.op, (images[digit] for digit in blade[1:]), ops.scalar(algebra, 1))

            blades = (ops.gp(ops.scalar(algebra, coefficient), image(algebra.bin2canon[key])) for key, coefficient in mvs[position].items())
            return reduce(ops.add, blades, ops.dict_to_multivector({}, algebra))

        root = _cached(self._maps, ('outermorphism', position), lambda: _map_of_function(algebra, f'outermorphism({_print_template(operator)})', outermorphism, operator.codegen_input_types.values(), **_codegen_options(operator)))
        return _with_arguments(root, tuple(algebra.mvtype if a is Vector else a for a in self.arguments))


def _print_template(operator: OperatorDict) -> str:
    """
    How the Map of an operator prints, with a placeholder for each
    argument. A composition nests the templates of its operands in it.
    """
    return operator.name if '{' in operator.name else f"{operator.name}({', '.join('{%d}' % i for i in range(len(operator.codegen_input_types)))})"


def _open_types(f: Map) -> tuple[type]:
    """ The declared types of the open arguments. """
    return tuple(a for a in f.arguments if isinstance(a, MultiVectorType))


def _curried_values(f: Map) -> dict[int, MultiVector]:
    """ The values of the curried arguments by their position. """
    return {i: a for i, a in enumerate(f.arguments) if not isinstance(a, MultiVectorType)}


def _with_curried(f: Map, given, of=lambda mv: mv) -> tuple:
    """
    One item per argument of the operator of :code:`f`: those in
    :code:`given` for the open arguments, and :code:`of` its value for a
    curried one.
    """
    given = iter(given)
    return tuple(next(given) if isinstance(a, MultiVectorType) else of(a) for a in f.arguments)


def _currying_cache_for(f: Map, types_in, shapes_in) -> CurryingCache:
    """
    The :class:`CurryingCache` of the operator of a Map for these types
    and keys of its open arguments and those of its curried ones.
    """
    types = _with_curried(f, types_in, _type_and_keys)
    shapes = _with_curried(f, shapes_in, lambda mv: mv.shape)
    return _cached(f.operator._currying_caches, f.operator._cache_key(types, shapes), lambda: CurryingCache(f.operator, types, shapes))


def _curried_code(f: Map, types_in, shapes_in) -> CompiledExpression:
    """
    The :code:`code_generator` of a curried Map: its code for these
    types and keys of the open arguments, which holds what it needs of
    the curried ones. For an operator that factors those are the curried
    coefficients, calculated here, and otherwise their values, placed
    between the open arguments.
    """
    if _factors_when_curried(f.operator):
        factors = _currying_cache_for(f, types_in, shapes_in).factor(tuple(_curried_values(f)))
        code, coefficients = factors.code, _curried_coefficients(f, factors)
        held = lambda func: partial(func, coefficients)
    else:
        code = _code_for(f.operator, _with_curried(f, types_in, _type_and_keys), _with_curried(f, shapes_in, lambda mv: mv.shape))
        if code.output_mv_idx is not None:
            code = code._replace(output_mv_idx=open_output_index(code.output_mv_idx, _curried_values(f)))
        of = (lambda mv: mv) if isinstance(code, DirectExpression) else (lambda mv: mv.values())
        held = lambda func: lambda *given: func(*_with_curried(f, given, of))
    return code._replace(func=wraps(code.func)(held(code.func)), wrapped_func=held(getattr(code, _curried_func_name(f))))


def _curried_coefficients(f: Map, factors: CurriedCode) -> list:
    """
    The curried coefficients of the values of the curried arguments of
    :code:`f`, which its code and its kernel take.
    """
    return getattr(factors.coefficients, _curried_func_name(f))(*(mv.values() for mv in _curried_values(f).values()))


def _curried_func_name(f: Map) -> str:
    """ Which function of its code a curried Map runs: symbols do not go through the wrapper, as in :class:`~kingdon.codegen.CompiledExpression`. """
    return 'func' if any(mv.issymbolic for mv in _curried_values(f).values()) else 'wrapped_func'


@resolve_and_expand
def _bind_arguments(f: Map, *args):
    """
    A call of a Map that is not on multivectors alone: tapes record the
    Map, a Map composes with it, a type specializes it and a value
    curries it, while :code:`None` skips an argument. With a number for
    every open argument it is evaluated.
    """
    if len(args) > f.arity:
        raise TypeError(f'{f!r} takes {f.arity} arguments, but was given {len(args)}.')
    if any(isinstance(arg, TapeRecorder) for arg in args):
        return _record_on_tape(f, args)
    if any(isinstance(arg, Map) for arg in args):
        return _compose(f, args)
    if len(args) == f.arity and not any(isinstance(arg, (NoneType, MultiVectorType)) for arg in args):
        return f.codes(*args)
    args = iter(args)
    return _with_arguments(f, tuple(_bind_argument(f.algebra, a, next(args, None)) if isinstance(a, MultiVectorType) else a for a in f.arguments))


def _bind_argument(algebra, declared: type, arg):
    """
    What an open argument of the :code:`declared` type becomes when it
    is given :code:`arg`: still open for a type or :code:`None`, curried
    for a value.
    """
    if arg is None:
        return declared
    if isinstance(arg, MultiVectorType):
        return arg
    mv = arg if isinstance(arg, MultiVector) else Scalar.fromkeysvalues(algebra, (0,), [arg])
    if mv.algebra != algebra:
        raise AlgebraError("Cannot multiply elements of different algebra's.")
    # Times one copies an array, keeps a tensor in its autograd graph and is the same number or symbol, so the Map keeps the value it was given.
    return mv.map(lambda v: v * 1)


def _with_arguments(f: Map, arguments: tuple) -> Map:
    """
    The Map of the operator of :code:`f` with these arguments. Without
    curried arguments it is a specialization, which is the same Map
    every time.
    """
    if all(new is old for new, old in zip(arguments, f.arguments)):
        return f
    if all(isinstance(a, MultiVectorType) for a in arguments):
        if f._arguments is None:
            f._maps[f.arguments] = f
        return _cached(f._maps, arguments, lambda: replace(f, _arguments=arguments))
    new = replace(f, _arguments=arguments)
    _batch_shape(new)  # Curried arguments that do not broadcast raise here.
    return new


def _record_on_tape(f: Map, args) -> TapeRecorder:
    """
    The tape of a Map on tapes, for a function added with
    :code:`symbolic=False` that calls it. It calls the code of the Map
    by a name of its own in the namespace of the algebra. Any other
    argument is a value that the recorded function uses: a number is
    written into the code, and the values of a multivector are kept in
    the namespace of the algebra.
    """
    algebra, tapes = f.algebra, []
    for arg in args:
        if isinstance(arg, MultiVector):
            algebra.numspace[constant := f'constant{len(algebra.numspace)}'] = arg.values()
            arg = TapeRecorder(algebra, constant, arg.keys(), type(arg), shape=arg.shape)
        tapes.append(arg if isinstance(arg, TapeRecorder) else TapeRecorder(algebra, f'({arg},)', (0,), Scalar))
    code = _code_for(f.codes, tuple((tape.mvtype, tape.keys()) for tape in tapes), [tape.shape for tape in tapes])
    name = code.func.__name__
    while algebra.numspace.setdefault(name, code.wrapped_func) is not code.wrapped_func:
        name += '_'
    return TapeRecorder(algebra, f"{name}({', '.join(tape.expr for tape in tapes)})", code.keys_out, code.mvtype)


def _compose(f: Map, args) -> Map:
    """
    :code:`f` on the outputs of the Maps in :code:`args`, as the Map of
    a new function, which generates code for the whole composition at
    once. Its arguments are those of the Map operands, in order, in
    place of the argument they are given for. In a sum or
    difference the second Map operand takes the open arguments of the first.
    """
    operator = f.operator
    if not f.accepts_maps:
        raise TypeError(f'{operator.name} of a Map means that operation on the Map itself, which does not exist yet.')
    # The plan says where each argument of f comes from: an argument of the new function, or the operator of a Map operand on several of them.
    args, hints, arguments, plan, shared = iter(args), [], [], [], None
    for declared, hint in zip(f.arguments, operator.codegen_input_types.values()):
        arg = next(args, None) if isinstance(declared, MultiVectorType) else declared
        if not isinstance(arg, Map):
            plan.append((None, (len(arguments),)))
            hints.append(hint)
            arguments.append(_bind_argument(f.algebra, declared, arg) if isinstance(declared, MultiVectorType) else arg)
            continue
        if shared is not None and len(shared) != arg.arity:
            raise TypeError(f'{arg!r} needs {len(shared)} open arguments to share them in a sum.')
        share, indices = iter(shared or ()), []
        for a, hint in zip(arg.arguments, arg.operator.codegen_input_types.values()):
            i = next(share, None) if isinstance(a, MultiVectorType) else None
            if i is None:
                i = len(arguments)
                hints.append(hint)
                arguments.append(a)
            indices.append(i)
        if shared is None and (operator is f.algebra.add.operator or operator is f.algebra.sub.operator):
            shared = [i for i in indices if isinstance(arguments[i], MultiVectorType)]
        plan.append((arg.operator, tuple(indices)))

    def composition(*mvs):
        return operator.codegen(*(mvs[indices[0]] if operand is None else operand.codegen(*(mvs[i] for i in indices)) for operand, indices in plan))

    placeholders = lambda indices: ('{%d}' % i for i in indices)
    template = lambda: _print_template(operator).format(*(next(placeholders(indices)) if operand is None else _print_template(operand).format(*placeholders(indices)) for operand, indices in plan))
    # An OperatorDict is not hashable, and the plan keeps the operands alive.
    key = 'composition', *((id(operand), indices) for operand, indices in plan)
    return _with_arguments(_cached(f._maps, key, lambda: _map_of_function(f.algebra, template(), composition, hints, **_codegen_options(operator))), tuple(arguments))


def _declared_types_and_keys(f: Map) -> tuple:
    """
    The declared types of the open arguments with the keys of their
    whole layout, for which the output type, the shape and the kernel of
    a Map are found.
    """
    return tuple((mvtype, mvtype.sanitize_keys_grades(f.algebra, full_layout=False)) for mvtype in _open_types(f))


def _code_for_declared_types(f: Map) -> CompiledExpression:
    """ The code for the whole layout of the declared types, which says what a Map returns. No curried coefficients are calculated for it. """
    types_in, shapes_in = _declared_types_and_keys(f), ((),) * f.arity
    if _factors_when_curried(f.operator) and _curried_values(f):
        return _currying_cache_for(f, types_in, shapes_in).factor(tuple(_curried_values(f))).code
    return _code_for(f.operator, _with_curried(f, types_in, _type_and_keys), _with_curried(f, shapes_in, lambda mv: mv.shape))


def _kernel_factors_and_entries(f: Map) -> tuple[CurriedCode, dict]:
    """
    For :attr:`Map.kernel`: the factors for the whole layout of the
    declared types of the open arguments, fixed components included, and
    the entries of the kernel that they give.
    """
    cache, positions = _currying_cache_for(f, _declared_types_and_keys(f), ((),) * f.arity), tuple(_curried_values(f))
    if (entries := cache.kernel_entries(positions)) is None:
        raise TypeError(f'{f!r} is not multilinear, so it has no kernel.')
    return cache.factor(positions), entries


def _batch_shape(f: Map) -> tuple[int]:
    """ The broadcast of the shapes of the curried arguments, without the axes that their hints declare. """
    # A hint such as MultiVector[2] or MultiVector[(2, 3)] puts its axes before those of a batch.
    axes = [len(hint) if isinstance(hint, Shape) else 0 for hint in f.operator.codegen_input_types.values()]
    return np.broadcast_shapes(*(mv.shape[axes[i]:] for i, mv in _curried_values(f).items()))


def _map_of_function(algebra, template: str, function, hints, output=inspect.Signature.empty, **options) -> Map:
    """
    The Map of a Python function on symbolic multivectors, one for each
    of :code:`hints`, which prints as :code:`template`. Compositions,
    outermorphisms and kernels are Maps of such functions.
    """
    # A name with a separator, so no two arguments can give the same symbol.
    parameters = [inspect.Parameter(f'x{i}_', inspect.Parameter.POSITIONAL_ONLY, annotation=hint) for i, hint in enumerate(hints)]
    function.__signature__ = inspect.Signature(parameters, return_annotation=output)
    return Map(OperatorDict(template, function, algebra, codegen_symbolcls=RationalPolynomial.fromname, **options))


def _evaluation_map(algebra, output: type, inputs: tuple[type]) -> Map:
    """
    The evaluation map behind calling a multivector as a kernel, see
    :meth:`~kingdon.multivector.MultiVector.__call__`: it contracts its
    first argument, a kernel of the :code:`output` type, with
    multivectors of the :code:`inputs` types. An axis of the kernel
    follows the layout of its input type, fixed components included.
    With fewer inputs than the kernel has axes, the other axes stay on
    the result.
    """
    layouts = [[algebra.bin2canon[key] for key in _layout_keys(algebra, mvtype)] for mvtype in inputs]

    def kernel(k, *mvs):
        def contract(entries, axes):
            # A fixed component of the kernel is a number without axes.
            if not axes or not isinstance(entries, Iterable):
                return entries
            return sum(contract(entry, axes[1:]) * coefficient for entry, coefficient in zip(entries, axes[0]))

        axes = [[getattr(mv, blade) for blade in layout] for mv, layout in zip(mvs, layouts)]
        return k.fromkeysvalues(algebra, k.keys(), [contract(entries, axes) for entries in k.values()], raw=True)

    template = f"kernel({', '.join('{%d}' % (i + 1) for i in range(len(inputs)))})"
    return _map_of_function(algebra, template, kernel, [MultiVector[tuple(map(len, layouts))], *inputs], output)
