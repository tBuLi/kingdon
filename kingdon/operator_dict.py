""" Operator dicts, which generate, cache and call the code for an operation on each combination of input types. """
from __future__ import annotations

from typing import TYPE_CHECKING
from types import NoneType
from dataclasses import dataclass, field, replace
from collections.abc import Mapping, Callable, Iterable
from functools import wraps, cached_property, partial, reduce
import inspect
import string

import numpy as np

import kingdon.operators as ops
from kingdon.codegen import CompiledExpression, Curried, do_compile, do_compile_curried, do_compile_symbolic, kernel_entries
from kingdon.multivector import BinaryOperators, MultiVector, MultiVectorType, Scalar, Shape, Vector, stack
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
            while not isinstance(mv, (MultiVector, MultiVectorType, OperatorDict)) and isinstance(mv, Callable):
                mv = mv()
            mvs[i] = mv

        for i, mv in enumerate(mvs):
            if isinstance(mv, (tuple, list)):
                return type(mv)(wrapper(*mvs[:i], x, *mvs[i + 1:]) for x in mv)

        return func(*mvs)

    return wrapper


def typekeys(mv: MultiVector) -> tuple[type, tuple[int]]:
    """ What the code for a multivector depends on. """
    return type(mv), mv.keys()


def layout_keys(algebra, mvtype: type) -> tuple[int]:
    """ The keys of the whole layout of :code:`mvtype`, fixed components included, which is what an axis of a kernel follows. """
    return tuple(algebra._type_layouts.get(mvtype) or mvtype.sanitize_keys_grades(algebra, full_layout=False))


def hinted_axes(hint) -> int:
    """ The number of axes that a hint such as :code:`MultiVector[2]` or :code:`MultiVector[(2, 3)]` puts before those of a batch. """
    return 0 if not isinstance(hint, tuple) else len(hint[1]) if isinstance(hint[1], tuple) else 1


@dataclass
class OperatorDict(BinaryOperators, Mapping):
    """
    A dict-like object which performs codegen of a particular operator,
    and caches the result for future use. For example, to generate the geometric product,
    we create an OperatorDict as follows::

        import kingdon.operators as ops
        alg = Algebra(3, 0, 1)
        gp = OperatorDict('gp', codegen=ops.gp, algebra=alg)

    Here, :code:`ops.gp` is a function that takes two symbolic :class:`~kingdon.multivector.MultiVector` as input
    and outputs a single :class:`~kingdon.multivector.MultiVector`.

    An OperatorDict is a Map: calling it with a type specializes it, with a value curries it and with a Map composes it.
    All of these give an OperatorDict with the same :code:`codegen`.

    :param name: The name of the operator. A Map without a name of its own has how it prints here instead, with a placeholder for each argument.
    :param shares: Whether two Map operands of this operator share their open arguments, as the terms of a sum do.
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
    shares: bool = field(default=False, repr=False)
    _root: OperatorDict = field(default=None, repr=False, compare=False)  # The Map this one was specialized or curried from.
    _given: tuple = field(default=None, repr=False, compare=False)  # The :attr:`_arguments` of a specialized or curried Map.
    _made: dict = field(default_factory=dict, init=False, repr=False, compare=False)  # What a root makes once for all Maps derived from it, see :func:`once`.

    _scalar_type = Scalar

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
        if self._root is None:
            self._root = self

    def __repr__(self):
        output = self.codegen_output_type
        arguments = (a.__name__ if isinstance(a, MultiVectorType) else string.ascii_lowercase[i] for i, a in enumerate(self._arguments))
        return pattern(self).format(*arguments) + (f' -> {output.__name__}' if output is not self.algebra.mvtype else '')

    def __len__(self):
        return len(self.operator_dict)

    def _make_symbolic_mv(self, name, keys, shape, mvtype, mvtypehint) -> MultiVector:
        depth, = mvtypehint if isinstance(mvtypehint, tuple) else (0,)  # Codegen unpacks one dimension only.
        if depth is None: depth = shape[0]  # If the type hint was MultiVector[None] than the depth should be taken from the input
        # During codegen we need to ignore full_layout
        if not depth:
            return mvtype.fromname(self.algebra, name, keys, symbolcls=self.codegen_symbolcls, full_layout=False)
        if isinstance(depth, tuple):  # One axis per length, as a kernel has.
            symbols = lambda name, lengths: [symbols(f'{name}_{k}', lengths[1:]) for k in range(lengths[0])] if lengths else self.codegen_symbolcls(name)
            return mvtype.fromkeysvalues(self.algebra, keys, [symbols(f'{name}{key}', depth) for key in keys], raw=True)
        return stack([mvtype.fromname(self.algebra, f'{name}_{k}', keys, symbolcls=self.codegen_symbolcls, full_layout=False)
                      for k in range(depth)])

    def make_symbolic_mvs(self, types_in: tuple[tuple[type, tuple[int]]], shapes_in: tuple[tuple[int]]) -> tuple[MultiVector]:
        return tuple(
            self._make_symbolic_mv(name, keys, shape, MVtype, MVTypeHint)
            for (name, MVTypeHint), (MVtype, keys), shape in zip(self.codegen_input_types.items(), types_in, shapes_in)
        )

    def _generate(self, types_in, shapes_in) -> CompiledExpression:
        return do_compile_symbolic(self.codegen, *self.make_symbolic_mvs(types_in, shapes_in), **options(self))

    def __getitem__(self, mvs: tuple[MultiVector]):
        return code_of(self, tuple(map(typekeys, mvs)), [mv.shape for mv in mvs])

    def __contains__(self, mvs: tuple[MultiVector]):
        return tuple(map(typekeys, mvs)) in self.operator_dict

    def __iter__(self):
        return iter(self.operator_dict)

    @cached_property
    def codegen_input_types(self):
        return {name: self.algebra.mvtype if p.annotation is p.empty else p.annotation
                for name, p in signature(self.codegen).parameters.items() if p.default is p.empty}

    @cached_property
    def codegen_output_type(self):
        return_annotation = signature(self.codegen).return_annotation
        return self.algebra.mvtype if return_annotation is inspect.Signature.empty else return_annotation

    @cached_property
    def _arguments(self) -> tuple:
        """ What this Map has for each argument of :code:`codegen`: the declared type of an open argument, or the value of a curried one. """
        return self._given or tuple(hint[0] if isinstance(hint, tuple) else hint for hint in self.codegen_input_types.values())

    @cached_property
    def _arity(self) -> int:
        return len(open_types(self))

    @property
    def _splits(self) -> bool:
        """ Whether currying splits the symbolic result of this Map. Otherwise it is a partial application, which only remembers the value. """
        return self.codegen_symbolcls == RationalPolynomial.fromname

    @resolve_and_expand
    def __call__(self, *args):
        # Multivectors first and list comprehensions, which are inlined, because this is the hot path.
        if len(args) == self._arity and (all([isinstance(arg, MultiVector) for arg in args]) or not any([isinstance(arg, (NoneType, MultiVectorType, OperatorDict, TapeRecorder)) for arg in args])):
            return self._evaluate(sanitized(self, args))
        return bind(self, args)

    def _evaluate(self, mvs):
        # List comprehensions, because they are inlined and this is the hot path.
        types_in = tuple([(type(mv), mv.keys()) for mv in mvs])
        compiled_expr = self.operator_dict.get(types_in) or code_of(self, types_in, [mv.shape for mv in mvs])
        mv_out = compiled_expr(*mvs)

        if any([mv.issymbolic for mv in mvs]) and self.algebra.simp_func:
            if (output_mv_idx := compiled_expr.output_mv_idx) is not None:  # A function that contains .set
                mvs[output_mv_idx].set(simplified(mvs[output_mv_idx]))
            else:
                mv_out = simplified(mv_out)
        return mv_out

    def __pow__(self, power):
        """ This Map applied :code:`power` times to its own output. """
        if power != int(power) or power < 0:
            raise ValueError(f'A Map can only be raised to a non-negative integer, not {power}.')
        if power == 0:
            return symbolic_map(self.algebra, 'identity({0})', lambda a: a, [self.algebra.mvtype])
        return reduce(lambda composition, _: self(composition), range(power - 1), self)

    @cached_property
    def ismultilinear(self) -> bool:
        """
        Whether this Map is linear in each open argument. Curried arguments are symbols here, so the answer does not depend on their value.
        A fixed component of a declared type counts as the one factor of its argument, so for such a type this means multilinear in homogeneous coordinates.
        """
        return kernel_entries_of(self)[1] is not None if self._splits else symbolic(self).ismultilinear

    @cached_property
    def kernel(self) -> MultiVector:
        """
        The coefficients of this Map on the basis blades of its inputs, as a multivector of its output type with one axis per input, followed by those of its :attr:`shape`.
        An input axis covers the whole layout of that input, fixed components included, while the multivector holds the free components of the output.
        Its entries are the curried coefficients of this Map, so they are whatever the coefficients of the curried arguments are.
        """
        if not self._splits:
            return symbolic(self).kernel
        split, entries = kernel_entries_of(self)
        if entries is None:
            raise TypeError(f'{self!r} is not multilinear, so it has no kernel.')
        coefficients = curried_coefficients(self, split)
        # An entry that is zero or a number still has the shape of the others.
        zero = sum(0 * c for c in coefficients)
        mvtype, out = split.code.mvtype, {key: i for i, key in enumerate(split.code.keys_out)}

        def axis(position, lengths):
            if lengths:
                return [axis((*position, i), lengths[1:]) for i in range(lengths[0])]
            number, i = entries.get(position, (0, None))
            return zero + (number if i is None else number * coefficients[i])

        lengths = [len(layout_keys(self.algebra, mvtype)) for mvtype in open_types(self)]
        keys = mvtype.sanitize_keys_grades(self.algebra, full_layout=False) if mvtype in self.algebra._type_layouts else split.code.keys_out
        return mvtype.fromkeysvalues(self.algebra, keys, [axis((out.get(key),), lengths) for key in keys], values_asarray=self.values_asarray)

    @property
    def shape(self) -> Shape:
        """ The broadcast of the shapes of the curried arguments, which is the shape of the output for inputs without a shape. """
        return Shape(batch(self), declared_code(self).mvtype)

    @cached_property
    def outermorphism(self) -> OperatorDict:
        """ The extension of this linear Map from vectors to vectors to all grades, such that :code:`f.outermorphism(a ^ b) == f(a) ^ f(b)`. """
        if open_types(self) != (Vector,) or not self.ismultilinear or not set(declared_code(self).keys_out) <= set(layout_keys(self.algebra, Vector)):
            raise TypeError(f'{self!r} is not a linear Map from vectors to vectors, so it has no outermorphism.')
        algebra, position = self.algebra, self._arguments.index(Vector)

        def outermorphism(*mvs):
            images = {}

            def image(blade: str):
                """ The wedge of the images of the basis vectors of a blade, in the order of its name, in which its coefficient is given. """
                for digit in blade[1:]:
                    if digit not in images:
                        images[digit] = self.codegen(*mvs[:position], algebra.blades[f'e{digit}'].asmvtype(), *mvs[position + 1:])
                return reduce(ops.op, (images[digit] for digit in blade[1:]), ops.scalar(algebra, 1))

            blades = (ops.gp(ops.scalar(algebra, coefficient), image(algebra.bin2canon[key])) for key, coefficient in mvs[position].items())
            return reduce(ops.add, blades, ops.dict_to_multivector({}, algebra))

        root = once(self, ('outermorphism', position), lambda: symbolic_map(algebra, f'outermorphism({pattern(self)})', outermorphism, self.codegen_input_types.values(), **options(self)))
        return derive(root, tuple(algebra.mvtype if a is Vector else a for a in self._arguments))


class UnaryOperatorDict(OperatorDict):
    """ An OperatorDict of one argument, which takes a multivector where an OperatorDict takes a tuple of them. """
    def __contains__(self, mv: MultiVector):
        return super().__contains__((mv,))

    def __getitem__(self, mv: MultiVector):
        return super().__getitem__((mv,))

    def __call__(self, mv=None):
        # A plain call on one numeric multivector, without what a call does for several arguments, because every operator call counts.
        if not isinstance(mv, MultiVector) or mv.issymbolic:
            return super().__call__(mv)
        types_in = ((type(mv), mv.keys()),)
        return (self.operator_dict.get(types_in) or code_of(self, types_in, [mv.shape]))(mv)


class Registry(OperatorDict):
    """ An OperatorDict that records the operators its function calls instead of running it symbolically. """
    _splits = False

    def _generate(self, types_in, shapes_in) -> CompiledExpression:
        return do_compile(self.codegen, *self.make_symbolic_mvs(types_in, shapes_in), name=self.name, wrapper=self.wrapper, values_asarray=self.values_asarray)

    def _evaluate(self, mvs):
        return self[mvs](*mvs)

    def _make_symbolic_mv(self, name, keys, shape, mvtype, mvtypehint) -> TapeRecorder:
        depth, = mvtypehint if isinstance(mvtypehint, tuple) else (0,)  # Codegen unpacks one dimension only.
        if depth is None: depth = shape[1]  # If the type hint was MultiVector[None] than the depth should be taken from the input
        if not depth:
            return TapeRecorder.fromname(self.algebra, name, keys, mvtype=mvtype)
        return TapeRecorder.fromname(self.algebra, name, keys, mvtype=mvtype, shape=(depth,))


class Direct(OperatorDict):
    """ An OperatorDict of a large algebra, which runs its function directly on the multivectors, because generating code is too costly there. """
    _splits = False
    _scalar_type = MultiVector

    @cached_property
    def _wrapped(self) -> Callable:
        return self.wrapper(self.codegen) if self.wrapper else self.codegen

    def _evaluate(self, mvs):
        res = self._wrapped(*merged(self, mvs))
        return res.asmvtype(self.algebra.mvtype) if isinstance(res, MultiVector) else res

    def _generate(self, types_in, shapes_in) -> CompiledExpression:
        """ The function as code on values, which gives every component of the algebra because the keys of the output are not known in advance. Only the shape of a Map uses it. """
        keys_out = tuple(self.algebra.canon2bin.values())

        def func(*values_in):
            res = dict(self.codegen(*(mvtype.fromkeysvalues(self.algebra, keys, values, raw=True) for (mvtype, keys), values in zip(types_in, values_in))).items())
            return [res.get(key, 0) for key in keys_out]

        return CompiledExpression(self.algebra, keys_out, func, self.algebra.mvtype, wrapped_func=func)


def signature(codegen) -> inspect.Signature:
    # A hint written as a string is the type it names in the module of the function. The built-ins only import MultiVector for type checkers.
    return inspect.signature(codegen, eval_str=True, locals={'MultiVector': MultiVector})


def options(f: OperatorDict) -> dict:
    return dict(name=f.name, lambdifier=f.lambdifier, lambdifier_kwargs=f.lambdifier_kwargs, wrapper=f.wrapper, values_asarray=f.values_asarray)


def pattern(f: OperatorDict) -> str:
    """ How a Map prints, with a placeholder for each argument. """
    return f.name if '{' in f.name else f"{f.name}({', '.join('{%d}' % i for i in range(len(f._arguments)))})"


def open_types(f: OperatorDict) -> tuple[type]:
    """ The declared types of the open arguments. """
    return tuple(a for a in f._arguments if isinstance(a, MultiVectorType))


def curried(f: OperatorDict) -> dict[int, MultiVector]:
    """ The values of the curried arguments by their position. """
    return {i: a for i, a in enumerate(f._arguments) if not isinstance(a, MultiVectorType)}


def merged(f: OperatorDict, given, of=lambda mv: mv) -> tuple:
    """ One item per argument: those in :code:`given` for the open arguments, and :code:`of` its value for a curried one. """
    given = iter(given)
    return tuple(next(given) if isinstance(a, MultiVectorType) else of(a) for a in f._arguments)


def once(f: OperatorDict, key, make):
    """ What :code:`make` gives, made once per root. It may only depend on :code:`key` and on what a Map shares with its root. """
    made = f._root._made
    if key not in made:
        made[key] = make()
    return made[key]


def simplified(mv: MultiVector) -> MultiVector:
    """ :code:`mv` with the :code:`simp_func` of its algebra applied to its coefficients. Those that simplify to zero are dropped, unless we are in full_layout mode. """
    if mv.algebra.full_layout:
        return mv.map(mv.algebra.simp_func)
    return mv.filter(mv.algebra.simp_func, map=True)


def sanitized(f: OperatorDict, mvs) -> list[MultiVector]:
    """ If an input is expected to be a MultiVector but is not, cast it to a scalar. """
    mvs = [mv if isinstance(mv, MultiVector) else f._scalar_type.fromkeysvalues(f.algebra, (0,), [mv]) for mv in mvs]
    for mv in mvs[1:]:
        if mvs[0].algebra != mv.algebra:
            raise AlgebraError("Cannot multiply elements of different algebra's.")
    return mvs


def code_of(f: OperatorDict, types_in, shapes_in) -> CompiledExpression:
    if types_in not in f.operator_dict:
        f.operator_dict[types_in] = curried_code(f, types_in, shapes_in) if curried(f) else f._generate(types_in, shapes_in)
    return f.operator_dict[types_in]


def curried_code(f: OperatorDict, types_in, shapes_in) -> CompiledExpression:
    """
    The code of a curried Map for these types and keys of the open arguments, which holds what it needs of the curried ones.
    For a Map that splits those are the curried coefficients, calculated here, and otherwise their values, placed between the open arguments.
    """
    if f._splits:
        split = curried_split(f, types_in, shapes_in)
        code, coefficients = split.code, curried_coefficients(f, split)
        held = lambda func: partial(func, coefficients)
    else:
        code = code_of(f._root, merged(f, types_in, typekeys), merged(f, shapes_in, lambda mv: mv.shape))
        held = lambda func: lambda *values_in: func(*merged(f, values_in, lambda mv: mv.values()))
    return code._replace(func=wraps(code.func)(held(code.func)), wrapped_func=held(getattr(code, callee(f))))


def curried_split(f: OperatorDict, types_in, shapes_in) -> Curried:
    """ The code that calculates the curried coefficients and the code that takes them, for these open arguments. The root keeps both, so currying a new value with the same keys generates nothing. """
    types = merged(f, types_in, typekeys)
    mvs = lambda: f.make_symbolic_mvs(types, merged(f, shapes_in, lambda mv: mv.shape))
    return once(f, ('curried', tuple(curried(f)), types), lambda: do_compile_curried(f.codegen, *mvs(), curried=tuple(curried(f)), **options(f)))


def curried_coefficients(f: OperatorDict, split: Curried) -> list:
    return getattr(split.coefficients, callee(f))(*(mv.values() for mv in curried(f).values()))


def callee(f: OperatorDict) -> str:
    """ Which function of its code a curried Map runs: symbols do not go through the wrapper, as in :class:`~kingdon.codegen.CompiledExpression`. """
    return 'func' if any(mv.issymbolic for mv in curried(f).values()) else 'wrapped_func'


def bind(f: OperatorDict, args):
    """ What a call gives that does not evaluate a Map: tapes record it, a Map composes with it, a type specializes it and a value curries it, while :code:`None` skips an argument. """
    if len(args) > f._arity:
        raise TypeError(f'{f!r} takes {f._arity} arguments, but was given {len(args)}.')
    if any(isinstance(arg, TapeRecorder) for arg in args):
        return record(f, args)
    if any(isinstance(arg, OperatorDict) for arg in args):
        return compose(f, args)
    args = iter(args)
    return derive(f, tuple(bound(f, a, next(args, None)) if isinstance(a, MultiVectorType) else a for a in f._arguments))


def bound(f: OperatorDict, declared: type, arg):
    """ What an open argument of the :code:`declared` type becomes when it is given :code:`arg`. """
    if arg is None:
        return declared
    if isinstance(arg, MultiVectorType):
        return arg
    mv, = sanitized(f, [arg])
    if mv.algebra != f.algebra:
        raise AlgebraError("Cannot multiply elements of different algebra's.")
    # Times one copies an array, keeps a tensor in its autograd graph and is the same number or symbol, so the Map keeps the value it was given.
    return mv.map(lambda v: v * 1)


def derive(f: OperatorDict, arguments: tuple) -> OperatorDict:
    """ The Map with the code of :code:`f` and these :attr:`_arguments`. Without curried arguments it is a specialization, which shares the compile cache of the root and is the same Map every time. """
    if all(new is old for new, old in zip(arguments, f._arguments)):
        return f
    new = replace(f, _given=arguments)
    if curried(new):
        batch(new)  # Curried arguments that do not broadcast raise here.
        return new
    new.operator_dict = f.operator_dict
    return once(f, ('specialization', arguments), lambda: new)


def record(f: OperatorDict, args) -> TapeRecorder:
    """ The tape of a Map on tapes, which calls its code by a name of its own in the namespace of the algebra. """
    tapes = [arg if isinstance(arg, TapeRecorder) else constant(f.algebra, arg) for arg in args]
    code = code_of(f, tuple((tape.mvtype, tape.keys()) for tape in tapes), [tape.shape for tape in tapes])
    name = code.func.__name__
    while f.algebra.numspace.setdefault(name, code.wrapped_func) is not code.wrapped_func:
        name += '_'
    return TapeRecorder(f.algebra, f"{name}({', '.join(tape.expr for tape in tapes)})", code.keys_out, code.mvtype)


def constant(algebra, value) -> TapeRecorder:
    """ A value that a recorded function uses, as a tape. A number is written into the code, and the values of a multivector are kept in the namespace of the algebra. """
    if not isinstance(value, MultiVector):
        return TapeRecorder(algebra, f'({value},)', (0,), Scalar)
    name = f'constant{len(algebra.numspace)}'
    algebra.numspace[name] = value.values()
    return TapeRecorder(algebra, name, value.keys(), type(value))


def compose(f: OperatorDict, args) -> OperatorDict:
    """
    :code:`f` on the outputs of the Maps in :code:`args`, as the Map of a new function.
    Its arguments are those of the Map operands, in order, in place of the argument they are given for.
    The exception is a Map that :attr:`shares`, in which the second Map operand takes the open arguments of the first.
    """
    if isinstance(f, UnaryOperatorDict) or isinstance(f, Direct) and len(f._arguments) == 1:
        raise TypeError(f'{f.name} of a Map means that operation on the Map itself, which does not exist yet.')
    # The plan says where each argument of f comes from: an argument of the new function, or a Map operand on several of them.
    args, hints, arguments, plan, shared = iter(args), [], [], [], None
    for declared, hint in zip(f._arguments, f.codegen_input_types.values()):
        arg = next(args, None) if isinstance(declared, MultiVectorType) else declared
        if not isinstance(arg, OperatorDict):
            plan.append((None, (len(arguments),)))
            hints.append(hint)
            arguments.append(bound(f, declared, arg) if isinstance(declared, MultiVectorType) else arg)
            continue
        if shared is not None and len(shared) != arg._arity:
            raise TypeError(f'{arg!r} needs {len(shared)} open arguments to share them in a sum.')
        share, indices = iter(shared or ()), []
        for a, hint in zip(arg._arguments, arg.codegen_input_types.values()):
            i = next(share, None) if isinstance(a, MultiVectorType) else None
            if i is None:
                i = len(arguments)
                hints.append(hint)
                arguments.append(a)
            indices.append(i)
        if f.shares and shared is None:
            shared = [i for i in indices if isinstance(arguments[i], MultiVectorType)]
        plan.append((arg._root, tuple(indices)))

    def composition(*mvs):
        return f.codegen(*(mvs[indices[0]] if operand is None else operand.codegen(*(mvs[i] for i in indices)) for operand, indices in plan))

    placeholders = lambda indices: ('{%d}' % i for i in indices)
    template = lambda: pattern(f).format(*(next(placeholders(indices)) if operand is None else pattern(operand).format(*placeholders(indices)) for operand, indices in plan))
    # A Map is not hashable, and the plan keeps its operands alive.
    key = 'composition', *((id(operand), indices) for operand, indices in plan)
    return derive(once(f, key, lambda: symbolic_map(f.algebra, template(), composition, hints, **options(f))), tuple(arguments))


def symbolic(f: OperatorDict) -> OperatorDict:
    """ The Map of the function of :code:`f` on symbols, which is what tells whether a Map that does not split is multilinear and gives its kernel. """
    return derive(once(f, 'symbolic', lambda: OperatorDict(codegen=f.codegen, algebra=f.algebra, codegen_symbolcls=RationalPolynomial.fromname, **options(f))), f._arguments)


def declared_types(f: OperatorDict) -> tuple:
    return tuple((mvtype, mvtype.sanitize_keys_grades(f.algebra, full_layout=False)) for mvtype in open_types(f))


def declared_code(f: OperatorDict) -> CompiledExpression:
    """ The code for the whole layout of the declared types, which says what a Map returns. No curried coefficients are calculated for it. """
    types_in, shapes_in = declared_types(f), ((),) * f._arity
    if f._splits and curried(f):
        return curried_split(f, types_in, shapes_in).code
    return code_of(f._root, merged(f, types_in, typekeys), merged(f, shapes_in, lambda mv: ()))


def kernel_entries_of(f: OperatorDict) -> tuple[Curried, dict | None]:
    """ The split for the declared types of the open arguments, fixed components included, and the entries of the kernel that it gives, see :func:`~kingdon.codegen.kernel_entries`. """
    types, algebra = declared_types(f), f.algebra
    split = curried_split(f, types, ((),) * f._arity)

    def entries():
        layouts = [layout_keys(algebra, mvtype) for mvtype in open_types(f)]
        axes = [{symbol: layout.index(key) for symbol, key in zip(symbols, keys)} for symbols, layout, (_, keys) in zip(split.symbols, layouts, types)]
        fixed = [next(((i, v) for i, v in enumerate(algebra._type_layouts.get(mvtype, {}).values()) if v != ...), None) for mvtype in open_types(f)]
        return kernel_entries(split.exprs, split.names, axes, fixed)

    return split, once(f, ('kernel', tuple(curried(f)), types), entries)


def batch(f: OperatorDict) -> tuple[int]:
    """ The broadcast of the shapes of the curried arguments, without the axes that their hints declare. """
    axes = [hinted_axes(hint) for hint in f.codegen_input_types.values()]
    return np.broadcast_shapes(*(mv.shape[axes[i]:] for i, mv in curried(f).items()))


def symbolic_map(algebra, template: str, function, hints, output=inspect.Signature.empty, **options) -> OperatorDict:
    """ The Map of a Python function on symbolic multivectors, one for each of :code:`hints`. """
    # A name with a separator, so no two arguments can give the same symbol.
    parameters = [inspect.Parameter(f'x{i}_', inspect.Parameter.POSITIONAL_ONLY, annotation=hint) for i, hint in enumerate(hints)]
    function.__signature__ = inspect.Signature(parameters, return_annotation=output)
    return OperatorDict(**{**options, 'name': template}, codegen=function, algebra=algebra, codegen_symbolcls=RationalPolynomial.fromname)


def contraction(algebra, output: type, inputs: tuple[type]) -> OperatorDict:
    """
    The Map that contracts its first argument, a kernel of the :code:`output` type, with multivectors of the :code:`inputs` types.
    An axis of the kernel follows the layout of its input type, fixed components included. With fewer inputs than the kernel has axes, the other axes stay on the result.
    """
    layouts = [[algebra.bin2canon[key] for key in layout_keys(algebra, mvtype)] for mvtype in inputs]

    def kernel(k, *mvs):
        def contract(entries, axes):
            # A fixed component of the kernel is a number without axes.
            if not axes or not isinstance(entries, Iterable):
                return entries
            return sum(contract(entry, axes[1:]) * coefficient for entry, coefficient in zip(entries, axes[0]))

        axes = [[getattr(mv, blade) for blade in layout] for mv, layout in zip(mvs, layouts)]
        return k.fromkeysvalues(algebra, k.keys(), [contract(entries, axes) for entries in k.values()], raw=True)

    template = f"kernel({', '.join('{%d}' % (i + 1) for i in range(len(inputs)))})"
    return symbolic_map(algebra, template, kernel, [MultiVector[tuple(map(len, layouts))], *inputs], output)

