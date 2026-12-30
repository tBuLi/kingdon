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
from kingdon.codegen import (CompiledExpression, DirectExpression, SymbolicPass,
                             compile_symbolic_pass, do_compile, do_symbolic_pass,
                             kernel_entries, open_output_index, resolve_layout)
from kingdon.elementary_function import zeros
from kingdon.multivector import MultiVector, MultiVectorType, Scalar, Shape, Vector
from kingdon.polynomial import RationalPolynomial, extract_coefficients, rat_poly_names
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
    mv = hint.mvtype.fromkeysvalues(algebra, keys, values, raw=True)
    mv.issymbolic = True  # The symbols are nested in lists, out of sight of the coefficient check.
    return mv


def _symbolic_mvs(operator: OperatorDict, types_in: tuple[tuple[type, tuple[int]]], shapes_in: tuple[tuple[int]], symbolcls) -> tuple[MultiVector]:
    """Make symbolic arguments with their declared axes unrolled."""
    algebra = operator.algebra

    def symbolic_mv(name, hint, mvtype, keys, shape):
        lengths = _unrolled_shape(hint, shape)
        if not lengths:
            return mvtype.fromname(algebra, name, keys, symbolcls=symbolcls, full_layout=False)
        return _shaped_symbols(algebra, name, mvtype[lengths], keys, symbolcls)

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
    return compile_symbolic_pass(symbolic_pass, **_codegen_options(operator))._replace(simplify=True)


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

    def factors(self, types, shapes, arguments):
        positions = tuple(i for i, a in enumerate(arguments) if not isinstance(a, MultiVectorType))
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
    held = {arg: v for i, (arg, v) in enumerate(source.inputs.items()) if i in positions}
    remaining = {arg: v for i, (arg, v) in enumerate(source.inputs.items()) if i not in positions}
    symbols = [rat_poly_names(mv.values()) for mv in remaining.values()]
    taken = set().union(*symbols)
    name = 'K'
    while any(symbol.startswith(name) for symbol in taken | remaining.keys()):
        name += '_'
    coefficients, exprs = extract_coefficients(source.output.values(), taken, name + '_')
    k = _shaped_symbols(operator.algebra, name, Scalar[len(coefficients)], (0,), RationalPolynomial.fromname)
    destination = open_output_index(source.output_mv_idx, positions)
    # Tuples keep heterogeneous coefficients and an empty Scalar[0] usable by numerical wrappers.
    scalar = Scalar.fromkeysvalues(operator.algebra, (0,), (tuple(coefficients),), raw=True)
    calculate = SymbolicPass(source.name + '_coefficients', held, scalar)
    output = source.output.fromkeysvalues(operator.algebra, source.output.keys(), exprs, raw=True)
    apply = replace(source, name=source.name + '_curried', inputs={name: k, **remaining},
                    output=output, output_mv_idx=None if destination is None else destination + 1)

    @cache
    def entries():
        def fixed_component(mv):
            return next(((i, v) for i, v in enumerate(mv.type_layout.values()) if v is not ... and v), None)

        fixed = [fixed_component(mv) for mv in remaining.values()]
        # A nonzero fixed output needs a homogeneous coordinate in every input.
        if None in fixed and fixed_component(source.output):
            return None
        axes = []
        for mv, names in zip(remaining.values(), symbols):
            keys = _layout_keys(mv.algebra, type(mv))
            axes.append({symbol: keys.index(key) for symbol, key in zip(names, mv.keys())})
        return kernel_entries(exprs, rat_poly_names(k.values()), axes, fixed)

    options = _codegen_options(operator)
    return (compile_symbolic_pass(calculate, **options),
            compile_symbolic_pass(apply, **options)._replace(output_mv_idx=destination, simplify=True),
            entries)


@dataclass(eq=False)
class GeometricFunction:
    """
    A function from multivectors to a multivector that an algebra can
    generate code for. Calling it with multivectors evaluates it, with
    a type specializes it, with a value curries it, and with a geometric
    function composes it.

    :param operator_dict: The operator dict of the defining function.
    :param _arguments: Explicit arguments for specialization or currying.
        Otherwise :attr:`arguments` reads the defining function's type
        hints on first use.
    :param _geometric_functions: Specializations and curried functions
        share this cache so they can reuse generated code when only
        the curried values differ.
    """
    operator_dict: OperatorDict
    _arguments: tuple[MultiVectorType | MultiVector | TapeRecorder, ...] | None = None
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
        apply = _cached(self._geometric_functions, (unary_operator, args, tuple(kwargs.items())), lambda: _geometric_function_of(self.algebra, template, lambda x: unary_operator(x, *args, **kwargs), [self.algebra.mvtype], **_codegen_options(self.operator_dict)))
        return apply(self)

    def __post_init__(self):
        self.algebra = self.operator_dict.algebra
        self._batch_shape: tuple[int, ...] = ()
        if self._arguments is not None:
            # A hint such as MultiVector[2] puts its axes before those of a batch.
            shapes = (a.shape[len(hint):] if isinstance(hint, Shape) else a.shape
                      for a, hint in zip(self.arguments, self.codegen_input_types.values()) if not isinstance(a, MultiVectorType))
            self._batch_shape = np.broadcast_shapes(*shapes)

    @property
    def codegen_input_types(self):
        return self.operator_dict.codegen_input_types

    @property
    def codegen_output_type(self):
        hint = _resolved_signature(self.operator_dict.codegen).return_annotation
        return self.algebra.mvtype if hint is inspect.Signature.empty else hint

    @cached_property
    def arguments(self) -> tuple[MultiVectorType | MultiVector | TapeRecorder, ...]:
        """The declared type of each open argument or its curried value."""
        if self._arguments is not None:
            return self._arguments
        return tuple(hint.mvtype if isinstance(hint, Shape) else hint for hint in self.codegen_input_types.values())

    def _calculate_coefficients(self, code):
        """Calculate the coefficients of this geometric function in its open arguments from the values of its curried arguments."""
        curried = [a for a in self.arguments if not isinstance(a, MultiVectorType)]
        calculate = code.func if any(mv.issymbolic for mv in curried) else code.wrapped_func
        return calculate(*(mv.values() for mv in curried))

    @cached_property
    def degree(self) -> int:
        """ The number of open arguments. """
        return sum(isinstance(a, MultiVectorType) for a in self.arguments)

    @cached_property
    def _open_operator_dict(self) -> OperatorDict:
        """
        The operator dict that takes only the open arguments of this
        geometric function. Without curried arguments it is
        :attr:`operator_dict`.
        """
        if self.degree == len(self.arguments):
            return self.operator_dict
        open_operator_dict = replace(self.operator_dict, code_generator=lambda _, types_in, shapes_in: _curried_code(self, types_in, shapes_in))
        open_operator_dict.codegen_input_types = {name: hint for (name, hint), arg in zip(self.codegen_input_types.items(), self.arguments) if isinstance(arg, MultiVectorType)}
        return open_operator_dict

    def __getitem__(self, mvs) -> CompiledExpression:
        return self._open_operator_dict[mvs if isinstance(mvs, tuple) else (mvs,)]

    def __repr__(self):
        output = _resolved_signature(self.operator_dict.codegen).return_annotation
        arguments = (a.__name__ if isinstance(a, MultiVectorType) else f'<curried {type(a).__name__}>' for a in self.arguments)
        return _print_template(self.operator_dict).format(*arguments) + (f' -> {output.__name__}' if output not in (inspect.Signature.empty, self.algebra.mvtype) else '')

    def __call__(self, *args):
        # List comprehensions are inlined on this hot path.
        if len(args) == self.degree and all([isinstance(arg, a) for arg, a in zip(args, [a for a in self.arguments if isinstance(a, MultiVectorType)])]) and not any([isinstance(a, TapeRecorder) for a in (*args, *self.arguments)]):  # noqa: C419
            return self._open_operator_dict(*args)
        return _bind_arguments(self, *args)

    def _symbolic(self, inputs):
        """ Evaluate on open inputs with curried symbols for differentiation. """
        mvs = _symbolic_mvs(self.operator_dict, *_declared_inputs(self), RationalPolynomial.fromname)
        inputs = iter(inputs)
        return self.operator_dict.codegen(*(next(inputs) if isinstance(a, MultiVectorType) else mv for a, mv in zip(self.arguments, mvs)))

    def _derivative(self, function: GeometricFunction, name: str, product: Callable, right: bool, action: Callable) -> GeometricFunction:
        """
        Apply action to this field, its open inputs and the differential
        operator defined by function. Both functions take only open
        arguments. Print name on the right of product when right is true.
        """
        differential = function.operator_dict
        # An OperatorDict is not hashable, and derivative keeps differential alive.
        key = ('derivative', id(differential), name, product, right,
               tuple(a if isinstance(a, MultiVectorType) else None for a in function.arguments),
               tuple(a if isinstance(a, MultiVectorType) else None for a in self.arguments))
        arguments = (*self.arguments, *(a for a in function.arguments if not isinstance(a, MultiVectorType)))

        operator, count = self.operator_dict, len(self.arguments)
        operands = _print_template(operator), name
        template = f"{product.__name__}({', '.join(operands if right else reversed(operands))})"
        field_positions = tuple(i for i, a in enumerate(self.arguments) if not isinstance(a, MultiVectorType))
        differential_positions = tuple(i for i, a in enumerate(function.arguments) if not isinstance(a, MultiVectorType))
        hints = [*operator.codegen_input_types.values(), *(h for i, h in enumerate(differential.codegen_input_types.values()) if i in differential_positions)]

        def derivative(*mvs):
            field_values = {i: mvs[i] for i in field_positions}
            inputs = tuple(mv for i, mv in enumerate(mvs[:count]) if i not in field_values)
            return action(_curry_codegen(operator.codegen, field_values), inputs, _curry_codegen(differential.codegen, dict(zip(differential_positions, mvs[count:]))))

        return _cached_geometric_function(self, key, template, derivative, hints, arguments)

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
        if batch := self._batch_shape:
            candidates = (zero, *(c for mv in self.arguments if not isinstance(mv, MultiVectorType) for c in mv.values()))
            x = next((c for c in candidates if getattr(c, 'shape', ())), self.algebra.namespace['asarray'](0))
            zero = zero + zeros(x, batch)
        mvtype, out = code.mvtype, {key: i for i, key in enumerate(code.keys_out)}

        def axis(position, lengths):
            if lengths:
                return [axis((*position, i), lengths[1:]) for i in range(lengths[0])]
            number, i = entries.get(position, (0, None))
            return zero + (number if i is None else number * coefficients[i])

        lengths = [len(_layout_keys(self.algebra, mvtype)) for mvtype in self.arguments if isinstance(mvtype, MultiVectorType)]
        keys = mvtype.sanitize_keys_grades(self.algebra, full_layout=False) if mvtype in self.algebra._type_layouts else code.keys_out
        return mvtype.fromkeysvalues(self.algebra, keys, [axis((out.get(key),), lengths) for key in keys], values_asarray=self.operator_dict.values_asarray)

    @property
    def grades(self) -> tuple[int]:
        """Output grades for the declared layouts, fixed components included."""
        return self.operator_dict.symbolic_pass(*_declared_inputs(self)).output.grades

    @property
    def shape(self) -> Shape:
        """ The broadcast of the shapes of the curried arguments, which is the shape of the output for inputs without a shape. """
        return Shape(self._batch_shape, _code_for_declared_types(self).mvtype)

    @cached_property
    def outermorphism(self) -> GeometricFunction:
        """ The extension of this extensor from vectors to vectors to all grades, such that :code:`f.outermorphism(a ^ b) == f(a) ^ f(b)`. """
        if tuple(a for a in self.arguments if isinstance(a, MultiVectorType)) != (Vector,) or not set(_code_for_declared_types(self).keys_out) <= set(_layout_keys(self.algebra, Vector)):
            raise TypeError(f'{self!r} is not a geometric function from vectors to vectors, so it has no outermorphism.')
        _kernel_factors_and_entries(self)  # A geometric function that is not an extensor raises here.
        algebra, operator, position = self.algebra, self.operator_dict, self.arguments.index(Vector)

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

        return _cached_geometric_function(self, ('outermorphism', position), f'outermorphism({_print_template(operator)})', outermorphism, operator.codegen_input_types.values(), tuple(algebra.mvtype if a is Vector else a for a in self.arguments))


def _print_template(operator: OperatorDict) -> str:
    """
    How the geometric function of an operator prints, with a placeholder
    for each argument. A composition nests the templates of its operands
    in it.
    """
    return operator.name if '{' in operator.name else f"{operator.name}({', '.join(f'{{{i}}}' for i in range(len(operator.codegen_input_types)))})"


def _curry_codegen(func: Callable, curried: Mapping[int, object]) -> Callable:
    """Bind the values in curried at their original positions in func."""
    def call(*given):
        inputs = iter(given)
        return func(*(curried[i] if i in curried else next(inputs) for i in range(len(given) + len(curried))))
    return call


def _curried_code(f: GeometricFunction, types_in, shapes_in) -> CompiledExpression:
    """
    The :code:`code_generator` of a curried geometric function: its code
    for these types and keys of the open arguments, which holds what it
    needs of the curried ones. For an operator that factors those are
    the curried coefficients, calculated here, and otherwise their
    values, placed between the open arguments.
    """
    types, shapes = _declared_inputs(f, types_in, shapes_in)
    if _factors_when_curried(f.operator_dict):
        calculate, code, _ = f.operator_dict.factors(types, shapes, f.arguments)
        coefficients = f._calculate_coefficients(calculate)
        held = lambda func: partial(func, coefficients)
    else:
        code = _code_for(f.operator_dict, types, shapes)
        curried = {i: a for i, a in enumerate(f.arguments) if not isinstance(a, MultiVectorType)}
        if code.output_mv_idx is not None:
            code = code._replace(output_mv_idx=open_output_index(code.output_mv_idx, curried))
        values = curried if isinstance(code, DirectExpression) else {i: mv.values() for i, mv in curried.items()}
        held = lambda func: _curry_codegen(func, values)
    wrapped = code.func if any(mv.issymbolic for mv in f.arguments if not isinstance(mv, MultiVectorType)) else code.wrapped_func
    return code._replace(func=wraps(code.func)(held(code.func)), wrapped_func=held(wrapped))


@resolve_and_expand
def _bind_arguments(f: GeometricFunction, *args):
    """
    A call of a geometric function that is not on multivectors alone:
    tapes record it, a geometric function composes with it, a type
    specializes it and a value curries it, while :code:`None` skips an
    argument. With a number for every open argument it is evaluated.
    """
    if len(args) > f.degree:
        raise TypeError(f'{f!r} takes {f.degree} arguments, but was given {len(args)}.')
    for declared, arg in zip([a for a in f.arguments if isinstance(a, MultiVectorType)], args):
        if declared in f.algebra._type_layouts:
            mv = arg.fromname(f.algebra, 'x', full_layout=False) if isinstance(arg, MultiVectorType) else arg
            if isinstance(mv, (MultiVector, TapeRecorder)) and not isinstance(mv, declared):
                raise TypeError(f'{f!r} takes type {declared.__name__}, but was given type {getattr(mv, "mvtype", type(mv)).__name__}.')
    # An operand that binds itself, such as a differential operator, which this module cannot import without an import cycle.
    if (operand := next((arg for arg in args if hasattr(arg, '_bind')), None)) is not None:
        return operand._bind(partial(_compose, f, sum_shares=False), f.operator_dict.codegen, args)
    if any(isinstance(arg, GeometricFunction) for arg in args):
        return _compose(f, args)
    if len(args) == f.degree and not any(isinstance(arg, (NoneType, MultiVectorType)) for arg in args):
        given = iter(args)
        arguments = [next(given) if isinstance(a, MultiVectorType) else a for a in f.arguments]
        if any(isinstance(a, TapeRecorder) for a in arguments):
            return _record_on_tape(f.operator_dict, arguments)
        return f._open_operator_dict(*args)
    args = iter(args)
    return _with_arguments(f, tuple(_bind_argument(f.algebra, a, next(args, None)) if isinstance(a, MultiVectorType) else a for a in f.arguments))


def _bind_argument(algebra, declared: type, arg):
    """
    What an open argument of the :code:`declared` type becomes when it
    is given :code:`arg`: still open for a type or :code:`None`, curried
    for a value or composed with a geometric function.
    """
    if arg is None:
        return declared
    if isinstance(arg, MultiVectorType):
        return arg
    if not isinstance(arg, (GeometricFunction, TapeRecorder, MultiVector)):
        arg = Scalar.fromkeysvalues(algebra, (0,), [arg])
    if arg.algebra != algebra:
        raise AlgebraError('The arguments belong to different algebras.')
    # Times one copies an array, keeps a tensor in its autograd graph and is the same number or symbol, so the geometric function keeps the value it was given.
    return arg if isinstance(arg, (GeometricFunction, TapeRecorder)) else arg.map(lambda v: v * 1)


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
    return replace(f, _arguments=arguments)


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
    operator = f.operator_dict
    # The plan says where each argument of f comes from: an argument of the new function, or the operator of a geometric function operand on several of them.
    args, hints, arguments, plan, shared = iter(args), [], [], [], None
    for declared, hint in zip(f.arguments, operator.codegen_input_types.values()):
        arg = _bind_argument(f.algebra, declared, next(args, None)) if isinstance(declared, MultiVectorType) else declared
        if not isinstance(arg, GeometricFunction):
            plan.append((None, (len(arguments),)))
            hints.append(hint)
            arguments.append(arg)
            continue
        if shared is not None and len(shared) != arg.degree:
            raise TypeError(f'{arg!r} needs {len(shared)} open arguments to share them in a sum.')
        share, indices = iter(shared or ()), []
        for a, hint in zip(arg.arguments, arg.codegen_input_types.values()):
            i = next(share, None) if isinstance(a, MultiVectorType) else None
            if i is None:
                i = len(arguments)
                hints.append(hint)
                arguments.append(a)
            indices.append(i)
        if sum_shares and shared is None and (operator is f.algebra.add.operator_dict or operator is f.algebra.sub.operator_dict):
            shared = [i for i in indices if isinstance(arguments[i], MultiVectorType)]
        plan.append((arg.operator_dict, tuple(indices)))

    def apply(inputs, call):
        operands = []
        for operand, indices in plan:
            values = [inputs[i] for i in indices]
            operands.append(values[0] if operand is None else call(operand, values))
        return call(operator, operands)

    placeholders = [f'{{{i}}}' for i in range(len(arguments))]
    template = apply(placeholders, lambda op, args: _print_template(op).format(*args))
    # An OperatorDict is not hashable, and the plan keeps the operands alive.
    key = 'composition', *((id(operand), indices) for operand, indices in plan)

    def composition(*mvs):
        return apply(mvs, lambda op, args: op.codegen(*args).asmvtype())

    return _cached_geometric_function(f, key, template, composition, hints, tuple(arguments))


def _declared_inputs(f: GeometricFunction, types=None, shapes=None):
    """
    Include the curried inputs of f in types and shapes. By default
    use the whole declared layout of each open argument without a batch.
    """
    if types is None:
        types = tuple((t, t.sanitize_keys_grades(f.algebra, grades=getattr(t, 'layout_grades', None), full_layout=False)) for t in f.arguments if isinstance(t, MultiVectorType))
        shapes = ((),) * f.degree
    types, shapes = iter(types), iter(shapes)
    return (tuple(next(types) if isinstance(a, MultiVectorType) else (type(a), a.keys()) for a in f.arguments),
            tuple(next(shapes) if isinstance(a, MultiVectorType) else a.shape for a in f.arguments))


def _code_for_declared_types(f: GeometricFunction) -> CompiledExpression:
    """ The code for the whole layout of the declared types, which says what a geometric function returns. No curried coefficients are calculated for it. """
    inputs = _declared_inputs(f)
    if _factors_when_curried(f.operator_dict) and f.degree < len(f.arguments):
        return f.operator_dict.factors(*inputs, f.arguments)[1]
    return _code_for(f.operator_dict, *inputs)


def _kernel_factors_and_entries(f: GeometricFunction):
    """
    For :attr:`GeometricFunction.kernel`: the factors for the whole
    layout of the declared types of the open arguments, fixed components
    included, and their entries.
    """
    calculate, code, kernel = f.operator_dict.factors(*_declared_inputs(f), f.arguments)
    if (entries := kernel()) is None:
        raise TypeError(f'{f!r} is not an extensor, so it has no kernel.')
    return calculate, code, entries


def _geometric_function_of(algebra, template: str, function, hints, output=inspect.Signature.empty, **options) -> GeometricFunction:
    """
    The geometric function defined by a Python function on symbolic
    multivectors, one for each of :code:`hints`, which prints as
    :code:`template`. Compositions, outermorphisms and evaluation
    extensors use this factory.
    """
    # A name with a separator, so no two arguments can give the same symbol.
    parameters = [inspect.Parameter(f'x{i}_', inspect.Parameter.POSITIONAL_ONLY, annotation=hint) for i, hint in enumerate(hints)]
    function.__signature__ = inspect.Signature(parameters, return_annotation=output)
    return GeometricFunction(OperatorDict(template, function, algebra, codegen_symbolcls=RationalPolynomial.fromname, **options))


def _cached_geometric_function(f: GeometricFunction, key, template: str, function: Callable, hints, arguments: tuple) -> GeometricFunction:
    """ Share the code of function across arguments with the same key on f. """
    root = _cached(f._geometric_functions, key, lambda: _geometric_function_of(f.algebra, template, function, hints, **_codegen_options(f.operator_dict)))
    return _with_arguments(root, arguments)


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
