"""
Every operator of an algebra is a :class:`GeometricFunction`, and every
geometric function has an :class:`OperatorDict` that makes and caches
its code.

What a call :code:`f(*args)` does:

1. With a multivector for every open argument, the OperatorDict of the
   geometric function looks up the code for their types and keys, makes
   it with its :code:`code_generator` if it has none yet, and runs it.
   :code:`code_generator` is :func:`compile_symbolic`,
   :func:`compile_recorded`, or in a large algebra
   :func:`call_directly`.
2. Anything else goes to :func:`_bind_arguments`. Tapes record the
   geometric function, geometric functions compose with it, and types
   and values give a new geometric function with those arguments: a
   specialization or a curried geometric function.
3. The code of a curried geometric function comes from
   :func:`_curried_code`. It factors a symbolic pass of the function
   into the code of the curried coefficients and the code that takes
   them, and the operator keeps both, so currying a new value compiles
   nothing.
4. :attr:`GeometricFunction.kernel` and
   :attr:`GeometricFunction.outermorphism` read the same cache, for the
   whole layout of the declared types.
"""
from __future__ import annotations

from typing import TYPE_CHECKING
from types import NoneType
from dataclasses import dataclass, field, replace
from collections.abc import Mapping, Callable, Iterable
from functools import wraps, cache, cached_property, partial, reduce
import inspect

import numpy as np

import kingdon.operators as ops
from sympy.utilities.iterables import flatten

from kingdon.codegen import (CompiledExpression, DirectExpression, SymbolicPass, _rp_var_name,
                             compile_symbolic_pass, do_compile, do_symbolic_pass,
                             kernel_entries, open_output_index, resolve_layout)
from kingdon.multivector import MultiVector, MultiVectorType, Scalar, Shape, Vector, stack
from kingdon.polynomial import RationalPolynomial, extract_coefficients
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
            # Multivector types and geometric functions are callable too, but are arguments of a geometric function as they are.
            while not isinstance(mv, (MultiVector, MultiVectorType, GeometricFunction)) and isinstance(mv, Callable):
                mv = mv()
            mvs[i] = mv

        for i, mv in enumerate(mvs):
            if isinstance(mv, (tuple, list)):
                return type(mv)(wrapper(*mvs[:i], x, *mvs[i + 1:]) for x in mv)

        return func(*mvs)

    return wrapper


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
    return {'lambdifier': operator.lambdifier, 'lambdifier_kwargs': operator.lambdifier_kwargs, 'wrapper': operator.wrapper, 'values_asarray': operator.values_asarray}


def _unrolled_shape(hint, shape):
    if not isinstance(hint, Shape):
        return ()
    return (shape[0],) if hint == (None,) else tuple(hint)


def _shaped_symbols(algebra, name, hint, keys, symbolcls):
    def symbols(prefix, axes):
        if not axes:
            return symbolcls(prefix)
        return [symbols(f'{prefix}_{i}', axes[1:]) for i in range(axes[0])]

    values = [symbols(name + algebra.bin2canon[key][1:], hint) for key in keys]
    return hint.mvtype.fromkeysvalues(algebra, keys, values, raw=True)


def _symbolic_mvs(operator: OperatorDict, types_in: tuple[tuple[type, tuple[int]]], shapes_in: tuple[tuple[int]], symbolcls) -> tuple[MultiVector]:
    """Make symbolic arguments with their declared axes unrolled."""
    algebra = operator.algebra

    def symbolic_mv(name, hint, mvtype, keys, shape):
        lengths = _unrolled_shape(hint, shape)
        if not lengths:
            return mvtype.fromname(algebra, name, keys, symbolcls=symbolcls, full_layout=False)
        if len(lengths) > 1 or lengths[0] == 0:
            return _shaped_symbols(algebra, name, mvtype[lengths], keys, symbolcls)
        return stack([mvtype.fromname(algebra, f'{name}_{k}', keys, symbolcls=symbolcls, full_layout=False) for k in range(lengths[0])])

    return tuple(symbolic_mv(name, hint, mvtype, keys, shape) for (name, hint), (mvtype, keys), shape in zip(operator.codegen_input_types.items(), types_in, shapes_in))


def compile_symbolic(operator: OperatorDict, types_in, shapes_in) -> CompiledExpression:
    """
    The default :code:`code_generator` of an :class:`OperatorDict`:
    compile a symbolic pass of its function. This is the only one with
    which a curried geometric function factors.
    """
    if _factors_when_curried(operator):
        symbolic_pass = operator.symbolic_pass(types_in, shapes_in)
    else:
        symbolic_pass = do_symbolic_pass(operator.codegen, *_symbolic_mvs(operator, types_in, shapes_in, operator.codegen_symbolcls), name=operator.name)
    return compile_symbolic_pass(symbolic_pass, operator.algebra, **_codegen_options(operator))._replace(simplify=True)


def compile_recorded(operator: OperatorDict, types_in, shapes_in) -> CompiledExpression:
    """
    The :code:`code_generator` of an operator added with
    :code:`symbolic=False`: run its function on tapes, which record the
    operators it calls, and compile that recording. It is cheaper than
    :func:`compile_symbolic` for a large function, but the code is not
    optimized across those operators.
    """
    tapes = []
    inputs = zip(operator.codegen_input_types.values(), types_in, shapes_in)
    for i, (hint, (mvtype, keys), shape) in enumerate(inputs):
        tapes.append(TapeRecorder.fromname(operator.algebra, f'arg{i}', keys, mvtype=mvtype, shape=_unrolled_shape(hint, shape)))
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
    single :class:`~kingdon.multivector.MultiVector`. Every
    :class:`GeometricFunction` has one, which is shared by its
    specializations.

    :param name: The name of the operator. The operator of a geometric
        function without a name of its own has how that geometric
        function prints here instead, with a placeholder for each
        argument.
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
    _passes: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _factors: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def symbolic_pass(self, types, shapes):
        def generate():
            mvs = _symbolic_mvs(self, types, shapes, RationalPolynomial.fromname)
            return do_symbolic_pass(self.codegen, *mvs, name=self.name)

        return _cached(self._passes, self._cache_key(types, shapes), generate)

    def factors(self, types, shapes, positions):
        key = self._cache_key(types, shapes), positions
        return _cached(self._factors, key, lambda: _factor_code(self, types, shapes, positions))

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
        return _code_for(self, tuple((type(mv), mv.keys()) for mv in mvs), [mv.shape for mv in mvs])

    def __contains__(self, mvs: tuple[MultiVector]):
        return self._cache_key(tuple((type(mv), mv.keys()) for mv in mvs), [mv.shape for mv in mvs]) in self.operator_dict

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
    Whether currying factors the symbolic result of an operator. Otherwise it is a partial application, which
    only remembers the value.
    """
    return operator.code_generator is compile_symbolic and operator.codegen_symbolcls == RationalPolynomial.fromname


def _factor_code(operator, types, shapes, positions):
    """Compile the two factors using the output layout of the original symbolic pass."""
    source = operator.symbolic_pass(types, shapes)
    held = {arg: v for i, (arg, v) in enumerate(source.args.items()) if i in positions}
    remaining = {arg: v for i, (arg, v) in enumerate(source.args.items()) if i not in positions}
    symbols = [[_rp_var_name(v) for v in flatten(values)] for values in remaining.values()]
    name = 'K'
    while name in remaining or any(_rp_var_name(v).startswith(name) for v in flatten(list(source.args.values()))):
        name += '_'
    coefficients, exprs = extract_coefficients(source.exprs, set().union(*symbols), name + '_')
    k = _shaped_symbols(operator.algebra, name, Scalar[len(coefficients)], (0,), RationalPolynomial.fromname)
    output = open_output_index(source.output_mv_idx, positions)
    # Tuples keep heterogeneous coefficients and an empty Scalar[0] usable by numerical wrappers.
    calculate = SymbolicPass(source.name + '_coefficients', held, (0,), (tuple(coefficients),), Scalar, None, None)
    apply = replace(source, name=source.name + '_curried', args={name: k.values(), **remaining},
                    exprs=exprs, output_mv_idx=None if output is None else output + 1)

    @cache
    def entries():
        algebra = operator.algebra
        inputs = [t for i, t in enumerate(types) if i not in positions]
        axes = [{symbol: _layout_keys(algebra, mvtype).index(key) for symbol, key in zip(names, keys)}
                for names, (mvtype, keys) in zip(symbols, inputs)]
        fixed = [next(((i, v) for i, v in enumerate(algebra._type_layouts.get(mvtype, {}).values()) if v != ...), None)
                 for mvtype, _ in inputs]
        return kernel_entries(exprs, [_rp_var_name(v) for v in flatten(k.values())], axes, fixed)

    options = _codegen_options(operator)
    return (compile_symbolic_pass(calculate, operator.algebra, **options),
            compile_symbolic_pass(apply, operator.algebra, **options)._replace(output_mv_idx=output, simplify=True),
            entries)


@dataclass(eq=False)
class GeometricFunction:
    """
    A function from multivectors to a multivector that an algebra can
    generate code for. It is an operator with the declared type of each
    of its open arguments and the value of each curried one. Calling it
    with multivectors evaluates it, with a type specializes it, with a
    value curries it, and with a geometric function composes it.

    :param operator: The :class:`OperatorDict` of its function.
    :param _arguments: The :attr:`arguments` of this geometric function,
        which default to the type hints of the function.
    """
    operator: OperatorDict
    _arguments: tuple = None
    # replace() passes the root's cache of geometric functions to every specialized or curried view.
    _geometric_functions: dict = field(default_factory=dict, repr=False)
    algebra: Algebra = field(init=False, repr=False)

    neg = __neg__ = MultiVector.neg
    reverse = __invert__ = MultiVector.reverse
    involute = MultiVector.involute
    conjugate = MultiVector.conjugate
    sqrt = MultiVector.sqrt
    square = MultiVector.square
    normsq = MultiVector.normsq
    norm = MultiVector.norm
    normalized = MultiVector.normalized
    inv = MultiVector.inv
    grade = MultiVector.grade
    __pow__ = MultiVector.__pow__
    outerexp = MultiVector.outerexp
    outersin = MultiVector.outersin
    outercos = MultiVector.outercos
    outertan = MultiVector.outertan
    exp = MultiVector.exp
    log = MultiVector.log
    polarity = MultiVector.polarity
    unpolarity = MultiVector.unpolarity
    hodge = MultiVector.hodge
    unhodge = MultiVector.unhodge
    dual = MultiVector.dual
    undual = MultiVector.undual
    gp = __mul__ = MultiVector.gp
    __rmul__ = MultiVector.__rmul__
    sw = __rshift__ = MultiVector.sw
    __rrshift__ = MultiVector.__rrshift__
    __lshift__ = MultiVector.__lshift__
    __rlshift__ = MultiVector.__rlshift__
    proj = __matmul__ = MultiVector.proj
    __rmatmul__ = MultiVector.__rmatmul__
    cp = MultiVector.cp
    acp = MultiVector.acp
    ip = __or__ = MultiVector.ip
    __ror__ = MultiVector.__ror__
    op = __xor__ = MultiVector.op

    def __rxor__(self, other):
        return self.algebra.op(other, self)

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

    def _on_output(self, unary_operator, *args, **kwargs):
        """
        Apply :code:`unary_operator`, given its other arguments
        :code:`args` and :code:`kwargs`, to the output of this geometric
        function. It composes this geometric function with one that calls
        :code:`unary_operator` on its single argument, so the result
        keeps the arguments of this geometric function. The
        :func:`~kingdon.multivector.composite` decorator calls this.
        """
        template = f"{unary_operator.__name__}({', '.join(['{0}', *map(repr, args), *(f'{k}={v!r}' for k, v in kwargs.items())])})"
        apply = _cached(self._geometric_functions, (unary_operator, args, tuple(kwargs.items())), lambda: _geometric_function_of(self.algebra, template, lambda x: unary_operator(x, *args, **kwargs), [self.algebra.mvtype], **_codegen_options(self.operator)))
        return apply(self)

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
        What this geometric function has for each argument of its
        function: the declared type of an open argument, or the value of
        a curried one.
        """
        # Read from the hints at first use, so a hint that does not resolve raises there and not when the operator is added.
        if self._arguments is not None:
            return self._arguments
        return tuple(hint.mvtype if isinstance(hint, Shape) else hint for hint in self.operator.codegen_input_types.values())

    @cached_property
    def _curried_arguments(self) -> dict[int, MultiVector | TapeRecorder]:
        """The values of this geometric function’s curried arguments, keyed by their positions in the original operator."""
        return {i: arg for i, arg in enumerate(self.arguments) if isinstance(arg, (MultiVector, TapeRecorder))}

    @cached_property
    def _has_curried_tape(self):
        return any(isinstance(arg, TapeRecorder) for arg in self.arguments)

    def _calculate_coefficients(self, code):
        """Calculate the coefficients of this geometric function in its open arguments from the values of its curried arguments."""
        curried = self._curried_arguments.values()
        calculate = code.func if any(mv.issymbolic for mv in curried) else code.wrapped_func
        return calculate(*(mv.values() for mv in curried))

    @cached_property
    def _open_positions(self):
        return tuple(i for i, arg in enumerate(self.arguments) if isinstance(arg, MultiVectorType))

    @cached_property
    def arity(self) -> int:
        """ The number of open arguments. """
        return len(self._open_positions)

    @cached_property
    def codes(self) -> OperatorDict:
        """
        The code of this geometric function for each set of types and
        keys of its open arguments. That of a curried geometric function
        holds what it needs of the curried arguments, so it has an
        OperatorDict of its own.
        """
        if self.arity == len(self.arguments):
            return self.operator
        codes = replace(self.operator, code_generator=lambda _, types_in, shapes_in: _curried_code(self, types_in, shapes_in))
        codes.codegen_input_types = {name: hint for (name, hint), arg in zip(self.operator.codegen_input_types.items(), self.arguments) if isinstance(arg, MultiVectorType)}
        return codes

    def __getitem__(self, mvs) -> CompiledExpression:
        return self.codes[mvs if isinstance(mvs, tuple) else (mvs,)]

    def __repr__(self):
        output = _resolved_signature(self.operator.codegen).return_annotation
        arguments = (a.__name__ if isinstance(a, MultiVectorType) else f'<curried {type(a).__name__}>' for a in self.arguments)
        return _print_template(self.operator).format(*arguments) + (f' -> {output.__name__}' if output not in (inspect.Signature.empty, self.algebra.mvtype) else '')

    def __call__(self, *args):
        if self._has_curried_tape:
            return _bind_arguments(self, *args)
        # Multivectors and plain numbers first and a list comprehension, which is inlined, because this is the hot path.
        if len(args) == self.arity and all([isinstance(arg, (MultiVector, int, float)) for arg in args]):  # noqa: C419
            return self.codes(*args)
        return _bind_arguments(self, *args)

    @cached_property
    def kernel(self) -> MultiVector:
        """
        The coefficients of this extensor on the basis blades of its inputs, as a multivector of its output type with one axis per input, followed by those of its :attr:`shape`.
        An input axis covers the whole layout of that input, fixed components included, while the multivector holds the free components of the output.
        Its entries are the curried coefficients of this extensor, so they are whatever the coefficients of the curried arguments are.

        :raises TypeError: If this geometric function is not an
            extensor. Curried arguments are symbols in this check, so it
            does not depend on their value. A fixed component of a
            declared type counts as the one factor of its argument, so
            for such a type this means multilinear in homogeneous
            coordinates.
        """
        calculate, code, entries = _kernel_factors_and_entries(self)
        coefficients, = self._calculate_coefficients(calculate)
        # An entry that is zero or a number still has the shape of the others.
        zero = sum(0 * c for c in coefficients)
        batch = _batch_shape(self)
        if batch and getattr(zero, 'shape', ())[-len(batch):] != batch:
            # An empty slice can take any batch shape, even when all its argument's
            # coefficients were discarded. Its sum does not read their values.
            template = zero if getattr(zero, 'shape', ()) else next(
                (c for mv in self._curried_arguments.values() for c in mv.values() if getattr(c, 'shape', ())),
                np.empty(0, dtype=int),
            )
            zero = zero + template[:0].reshape((0, *batch)).sum(axis=0)
        mvtype, out = code.mvtype, {key: i for i, key in enumerate(code.keys_out)}

        def axis(position, lengths):
            if lengths:
                return [axis((*position, i), lengths[1:]) for i in range(lengths[0])]
            number, i = entries.get(position, (0, None))
            return zero + (number if i is None else number * coefficients[i])

        lengths = [len(_layout_keys(self.algebra, mvtype)) for mvtype in self.arguments if isinstance(mvtype, MultiVectorType)]
        keys = mvtype.sanitize_keys_grades(self.algebra, full_layout=False) if mvtype in self.algebra._type_layouts else code.keys_out
        return mvtype.fromkeysvalues(self.algebra, keys, [axis((out.get(key),), lengths) for key in keys], values_asarray=self.operator.values_asarray)

    @property
    def grades(self) -> tuple[int]:
        """ The grades of the output of a symbolic pass on the whole layouts of the declared types of the open arguments, fixed components included. """
        return self.operator.codegen(*_symbolic_mvs(self.operator, *_declared_inputs(self), RationalPolynomial.fromname)).grades

    @property
    def shape(self) -> Shape:
        """ The broadcast of the shapes of the curried arguments, which is the shape of the output for inputs without a shape. """
        return Shape(_batch_shape(self), _code_for_declared_types(self).mvtype)

    def differential(self, *values) -> GeometricFunction:
        """Differentiate once at each supplied value, leaving its position open for a variation."""
        if len(values) > self.arity:
            raise TypeError(f'{self!r} has only {self.arity} open arguments.')
        supplied = {p: v for p, v in zip(self._open_positions, values) if v is not None}
        if not supplied:
            raise TypeError('Supply a value in at least one argument to differentiate.')
        positions, operator, count = tuple(supplied), self.operator, len(self.arguments)

        def differential(*mvs):
            inputs = list(mvs[:count])
            for p, base in zip(positions, mvs[count:]):
                inputs[p] = base
            return _differentiate(operator.codegen, inputs, self._open_positions, [(p, mvs[p]) for p in positions])

        hints = list(operator.codegen_input_types.values())
        template = f"differential({_print_template(operator)}, {', '.join('{%d}' % (count + i) for i in range(len(positions)))})"
        root = _cached(self._geometric_functions, ('differential', positions), lambda: _geometric_function_of(self.algebra, template, differential, [*hints, *(hints[p] for p in positions)], **_codegen_options(operator)))
        return _with_arguments(root, (*self.arguments, *(_bind_argument(self.algebra, self.arguments[p], v) for p, v in supplied.items())))

    @cached_property
    def outermorphism(self) -> GeometricFunction:
        """ The extension of this extensor from vectors to vectors to all grades, such that :code:`f.outermorphism(a ^ b) == f(a) ^ f(b)`. """
        open_types = [arg for arg in self.arguments if isinstance(arg, MultiVectorType)]
        if open_types != [Vector] or not set(_code_for_declared_types(self).keys_out) <= set(_layout_keys(self.algebra, Vector)):
            raise TypeError(f'{self!r} is not a geometric function from vectors to vectors, so it has no outermorphism.')
        _kernel_factors_and_entries(self)  # A geometric function that is not an extensor raises here.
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

        root = _cached(self._geometric_functions, ('outermorphism', position), lambda: _geometric_function_of(algebra, f'outermorphism({_print_template(operator)})', outermorphism, operator.codegen_input_types.values(), **_codegen_options(operator)))
        return _with_arguments(root, tuple(algebra.mvtype if a is Vector else a for a in self.arguments))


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
        mvs = _symbolic_mvs(self.function.operator, *_declared_inputs(self.function), RationalPolynomial.fromname)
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
        return self.function.operator.codegen(*_with_curried(self.function, placeholders, lambda _: next(curried)))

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

    def _apply(self, f: GeometricFunction, product, right):
        if self.value is not None:
            applied = replace(self, value=None)._apply(f, product, right)
            # A field is constant in an absent argument, so its value leaves the open arguments intact.
            return applied if self.positions[0] >= f.arity else applied(*(None,) * self.positions[0], self.value)
        algebra, operator, count, function = f.algebra, f.operator, len(f.arguments), self.function
        # A field is constant in an absent argument and along a vector its declared type does not have.
        free = {(p, key) for p, i in enumerate(f._open_positions) for key in f.arguments[i].sanitize_keys_grades(algebra, full_layout=False)}

        def derivative(*mvs):
            """ Each coefficient of the operator times the mixed differential of the field along the vectors of its partials. """
            terms = []
            for partials, coefficient in self._terms(mvs[count:]).items():
                if set(partials) <= free:
                    variation = _differentiate(operator.codegen, mvs[:count], f._open_positions, [(f._open_positions[p], ops.dict_to_multivector({key: 1}, algebra)) for p, key in partials])
                    terms.append(product(variation, coefficient) if right else product(coefficient, variation))
            return reduce(ops.add, terms, ops.dict_to_multivector({}, algebra))

        operands = _print_template(operator), ''.join(f'{_PARTIAL}{p}' for p in reversed(self.positions))
        template = f"{product.__name__}({', '.join(operands if right else reversed(operands))})"
        hints = [*operator.codegen_input_types.values(), *(h for h, a in zip(function.codegen_input_types.values(), function.arguments) if not isinstance(a, MultiVectorType))]
        key = 'derivative', id(function.operator), tuple(a if isinstance(a, MultiVectorType) else None for a in function.arguments), self.positions, product, right, tuple((p, f.arguments[p]) for p in f._open_positions)
        root = _cached(f._geometric_functions, key, lambda: _geometric_function_of(algebra, template, derivative, hints, **_codegen_options(operator)))
        return _with_arguments(root, (*f.arguments, *function._curried_arguments.values()))


def _bind_differential_operator(f: GeometricFunction, args):
    """
    A binary operation of a differential operator with a multivector or
    another differential operator composes their functions. A bilinear
    product with a geometric function applies the operator to it.
    """
    product = f.operator.codegen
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
    dual = _dual_algebra(len(directions))

    def lift(mv, key=0):
        return type(mv).fromkeysvalues(mv.algebra, mv.keys(), [dual.mvtype.fromkeysvalues(dual, (key,), [v], raw=True) for v in mv.values()], raw=True)

    # Curried inputs stay as they are, since one may be the direction of a nested derivative, which builds a polynomial from it.
    inputs = [lift(mv) if i in varying else mv for i, mv in enumerate(mvs)]
    for j, (position, direction) in enumerate(directions):
        inputs[position] = ops.add(inputs[position], lift(direction, 3 << 2 * j))
    result, top = function(*inputs).asmvtype(), (1 << 2 * len(directions)) - 1
    return ops.dict_to_multivector({k: dict(v.items()).get(top, 0) if isinstance(v, MultiVector) else 0 for k, v in result.items()}, result.algebra)


@cache
def _dual_algebra(count):
    from kingdon.algebra import Algebra
    return Algebra(r=2 * count)


def _print_template(operator: OperatorDict) -> str:
    """
    How the geometric function of an operator prints, with a placeholder
    for each argument. A composition nests the templates of its operands
    in it.
    """
    return operator.name if '{' in operator.name else f"{operator.name}({', '.join(f'{{{i}}}' for i in range(len(operator.codegen_input_types)))})"


def _with_curried(f: GeometricFunction, given, of=lambda mv: mv) -> tuple:
    """
    One item per argument of the operator of :code:`f`: those in
    :code:`given` for the open arguments, and :code:`of` its value for a
    curried one.
    """
    given = iter(given)
    return tuple(next(given) if isinstance(a, MultiVectorType) else of(a) for a in f.arguments)


def _curried_code(f: GeometricFunction, types_in, shapes_in) -> CompiledExpression:
    """
    The :code:`code_generator` of a curried geometric function: its code
    for these types and keys of the open arguments, which holds what it
    needs of the curried ones. For an operator that factors those are
    the curried coefficients, calculated here, and otherwise their
    values, placed between the open arguments.
    """
    types = _with_curried(f, types_in, lambda mv: (type(mv), mv.keys()))
    shapes = _with_curried(f, shapes_in, lambda mv: mv.shape)
    if _factors_when_curried(f.operator):
        calculate, code, _ = f.operator.factors(types, shapes, tuple(f._curried_arguments))
        coefficients = f._calculate_coefficients(calculate)
        held = lambda func: partial(func, coefficients)
    else:
        code = _code_for(f.operator, types, shapes)
        if code.output_mv_idx is not None:
            code = code._replace(output_mv_idx=open_output_index(code.output_mv_idx, f._curried_arguments))
        of = (lambda mv: mv) if isinstance(code, DirectExpression) else (lambda mv: mv.values())
        held = lambda func: lambda *given: func(*_with_curried(f, given, of))
    wrapped = code.func if any(mv.issymbolic for mv in f._curried_arguments.values()) else code.wrapped_func
    return code._replace(func=wraps(code.func)(held(code.func)), wrapped_func=held(wrapped))


@resolve_and_expand
def _bind_arguments(f: GeometricFunction, *args):
    """
    A call of a geometric function that is not on multivectors alone:
    tapes record it, a geometric function composes with it, a type
    specializes it and a value curries it, while :code:`None` skips an
    argument. With a number for every open argument it is evaluated.
    """
    if len(args) > f.arity:
        raise TypeError(f'{f!r} takes {f.arity} arguments, but was given {len(args)}.')
    if any(isinstance(arg, DifferentialOperator) for arg in args):
        return _bind_differential_operator(f, args)
    if any(isinstance(arg, GeometricFunction) for arg in args):
        return _compose(f, args)
    if len(args) == f.arity and not any(isinstance(arg, (NoneType, MultiVectorType)) for arg in args):
        if f._has_curried_tape:
            return _record_on_tape(f.operator, _with_curried(f, args))
        if any(isinstance(arg, TapeRecorder) for arg in args):
            return _record_on_tape(f.codes, args)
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
    mv = arg if isinstance(arg, (MultiVector, TapeRecorder)) else Scalar.fromkeysvalues(algebra, (0,), [arg])
    if mv.algebra != algebra:
        raise AlgebraError("Cannot multiply elements of different algebra's.")
    # Times one copies an array, keeps a tensor in its autograd graph and is the same number or symbol, so the geometric function keeps the value it was given.
    return mv if isinstance(mv, TapeRecorder) else mv.map(lambda v: v * 1)


def _with_arguments(f: GeometricFunction, arguments: tuple) -> GeometricFunction:
    """
    The geometric function of the operator of :code:`f` with these
    arguments. Without curried arguments it is a specialization, which
    is the same geometric function every time.
    """
    if all(new is old for new, old in zip(arguments, f.arguments)):
        return f
    if all(isinstance(a, MultiVectorType) for a in arguments):
        if f._arguments is None:
            f._geometric_functions[f.arguments] = f
        return _cached(f._geometric_functions, arguments, lambda: replace(f, _arguments=arguments))
    new = replace(f, _arguments=arguments)
    _batch_shape(new)  # Curried arguments that do not broadcast raise here.
    return new


def _record_on_tape(operator: OperatorDict, args) -> TapeRecorder:
    """
    The tape of a geometric function on tapes, for a function added with
    :code:`symbolic=False` that calls it. It calls the code of the
    geometric function by a name the algebra defines for it, which
    means its compiled code at runtime and its symbolic code during
    codegen. Captured coefficients get names there too so they retain
    their type.
    """
    algebra = operator.algebra
    tapes = [arg if isinstance(arg, TapeRecorder) else TapeRecorder.from_constant(algebra, arg) for arg in args]
    code = _code_for(operator, tuple((tape.mvtype, tape.keys()) for tape in tapes), [tape.shape for tape in tapes])
    name = algebra._define(code.func.__name__, code.wrapped_func, code.func)
    return TapeRecorder(algebra, f"{name}({', '.join(tape.expr for tape in tapes)})", code.keys_out, code.mvtype)


def _compose(f: GeometricFunction, args, sum_shares=True) -> GeometricFunction:
    """
    :code:`f` on the outputs of the geometric functions in :code:`args`,
    as a geometric function with a new defining function, which
    generates code for the whole composition at once. Its arguments are
    those of the geometric function operands, in order, in place of the
    argument they are given for. In a sum or difference the second
    geometric function operand takes the open arguments of the first.
    """
    operator = f.operator
    # The plan says where each argument of f comes from: an argument of the new function, or the operator of a geometric function operand on several of them.
    args, hints, arguments, plan, shared = iter(args), [], [], [], None
    for declared, hint in zip(f.arguments, operator.codegen_input_types.values()):
        arg = next(args, None) if isinstance(declared, MultiVectorType) else declared
        if not isinstance(arg, GeometricFunction):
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
        if sum_shares and shared is None and (operator is f.algebra.add.operator or operator is f.algebra.sub.operator):
            shared = [i for i in indices if isinstance(arguments[i], MultiVectorType)]
        plan.append((arg.operator, tuple(indices)))

    def apply(inputs, call):
        operands = []
        for operand, indices in plan:
            values = [inputs[i] for i in indices]
            operands.append(values[0] if operand is None else call(operand, values))
        return call(operator, operands)

    def make_geometric_function():
        placeholders = [f'{{{i}}}' for i in range(len(arguments))]
        template = apply(placeholders, lambda op, args: _print_template(op).format(*args))

        def composition(*mvs):
            return apply(mvs, lambda op, args: op.codegen(*args))

        return _geometric_function_of(f.algebra, template, composition, hints, **_codegen_options(operator))

    # An OperatorDict is not hashable, and the plan keeps the operands alive.
    key = 'composition', *((id(operand), indices) for operand, indices in plan)
    return _with_arguments(_cached(f._geometric_functions, key, make_geometric_function), tuple(arguments))


def _declared_inputs(f: GeometricFunction):
    """
    Return the input types, keys and shapes used to find a geometric function’s output type, shape and kernel.
    Open arguments use the whole layout of their declared type and an empty batch shape.
    Curried arguments supply their actual keys and shapes.
    """
    types = []
    shapes = []
    for arg in f.arguments:
        if isinstance(arg, MultiVectorType):
            types.append((arg, arg.sanitize_keys_grades(f.algebra, grades=getattr(arg, 'layout_grades', None), full_layout=False)))
            shapes.append(())
        else:
            types.append((type(arg), arg.keys()))
            shapes.append(arg.shape)
    return tuple(types), tuple(shapes)


def _code_for_declared_types(f: GeometricFunction) -> CompiledExpression:
    """ The code for the whole layout of the declared types, which says what a geometric function returns. No curried coefficients are calculated for it. """
    inputs = _declared_inputs(f)
    if _factors_when_curried(f.operator) and f.arity < len(f.arguments):
        return f.operator.factors(*inputs, tuple(f._curried_arguments))[1]
    return _code_for(f.operator, *inputs)


def _kernel_factors_and_entries(f: GeometricFunction):
    """
    For :attr:`GeometricFunction.kernel`: the factors for the whole
    layout of the declared types of the open arguments, fixed components
    included, and the entries of the kernel that they give.
    """
    calculate, code, kernel = f.operator.factors(*_declared_inputs(f), tuple(f._curried_arguments))
    if (entries := kernel()) is None:
        raise TypeError(f'{f!r} is not an extensor, so it has no kernel.')
    return calculate, code, entries


def _batch_shape(f: GeometricFunction) -> tuple[int]:
    """ The broadcast of the shapes of the curried arguments, without the axes that their hints declare. """
    # A hint such as MultiVector[2] or MultiVector[(2, 3)] puts its axes before those of a batch.
    axes = [len(hint) if isinstance(hint, Shape) else 0 for hint in f.operator.codegen_input_types.values()]
    return np.broadcast_shapes(*(mv.shape[axes[i]:] for i, mv in f._curried_arguments.items()))


def _geometric_function_of(algebra, template: str, function, hints, output=inspect.Signature.empty, **options) -> GeometricFunction:
    """
    The geometric function defined by a Python function on symbolic
    multivectors, one for each of :code:`hints`, which prints as
    :code:`template`. Compositions, outermorphisms and evaluation
    extensors are defined by such functions.
    """
    # A name with a separator, so no two arguments can give the same symbol.
    parameters = [inspect.Parameter(f'x{i}_', inspect.Parameter.POSITIONAL_ONLY, annotation=hint) for i, hint in enumerate(hints)]
    function.__signature__ = inspect.Signature(parameters, return_annotation=output)
    return GeometricFunction(OperatorDict(template, function, algebra, codegen_symbolcls=RationalPolynomial.fromname, **options))


def _evaluation_extensor(algebra, output: type, inputs: tuple[type]) -> GeometricFunction:
    """
    The evaluation extensor behind calling a multivector as a kernel,
    see :meth:`~kingdon.multivector.MultiVector.__call__`: it contracts
    its first argument, a kernel of the :code:`output` type, with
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

    template = f"kernel({', '.join(f'{{{i}}}' for i in range(1, len(inputs) + 1))})"
    return _geometric_function_of(algebra, template, kernel, [MultiVector[tuple(map(len, layouts))], *inputs], output)
