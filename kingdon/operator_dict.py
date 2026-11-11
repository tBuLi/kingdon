""" Operator dicts, which generate, cache and call the code for an operation on each combination of input types. """
from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import dataclass, field, replace
from collections.abc import Mapping, Callable
from functools import wraps, cached_property, partial, reduce
from itertools import product
import inspect
import math
import string
import sys

import numpy as np

import kingdon.operators as ops
from kingdon.codegen import CompiledExpression, do_compile, do_compile_curried, do_compile_symbolic, symbolic_layout
from kingdon.multivector import BinaryOperators, MultiVector, Scalar, Shape, Vector, stack
from kingdon.polynomial import Polynomial, RationalPolynomial
from kingdon.taperecorder import TapeRecorder
if TYPE_CHECKING:
    from kingdon.algebra import Algebra


class AlgebraError(Exception):
    """ Raised when an operation is not defined for its inputs. """


class _Unevaluated(Exception):
    """ An argument that is not a value, so the call does not evaluate. """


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
            # Types and Maps are callable too, but they are arguments of a Map as they are.
            while not isinstance(mv, (MultiVector, type, OperatorDict)) and isinstance(mv, Callable):
                mv = mv()
            mvs[i] = mv

        for i, mv in enumerate(mvs):
            if isinstance(mv, (tuple, list)):
                return type(mv)(wrapper(*mvs[:i], x, *mvs[i + 1:]) for x in mv)

        return func(*mvs)

    return wrapper


def fits(algebra, mvtype: type, layout: dict) -> bool:
    """ Whether a multivector with this layout is a :code:`mvtype`: all its components are components of the type, and it has the fixed components of the type. """
    declared = algebra._type_layouts.get(mvtype)
    if declared is None:
        return mvtype is algebra.mvtype
    return (all(k in declared and declared[k] in (..., v) for k, v in layout.items())
            and all(layout.get(k) == v for k, v in declared.items() if v != ...))


def layout_of(algebra, mvtype: type, keys: tuple[int]) -> dict:
    """ The layout of a multivector of this type that holds these keys. """
    return {**dict.fromkeys(keys, ...), **{k: v for k, v in algebra._type_layouts.get(mvtype, {}).items() if v != ...}}


def free_layout(algebra, mvtype: type) -> tuple[type, tuple[int]]:
    """ The type and keys of a multivector with the whole layout of :code:`mvtype` in which fixed components are free, which is therefore no longer a :code:`mvtype`. """
    layout = algebra._type_layouts.get(mvtype, {})
    if any(v != ... for v in layout.values()):
        return algebra.mvtype, tuple(layout)
    return mvtype, mvtype.sanitize_keys_grades(algebra, full_layout=False)


def is_multilinear(expr, arguments: list[set[str]]) -> bool:
    """ Whether :code:`expr` is linear in the symbols of each of :code:`arguments` while the others are held fixed. """
    expr = expr if isinstance(expr, RationalPolynomial) else RationalPolynomial(Polynomial(expr))
    symbols = set().union(*arguments)
    return (expr.denom.collect(symbols).keys() <= {()}
            and all([sum(factor in argument for factor in monomial) for argument in arguments] == [1] * len(arguments)
                    for monomial, coefficient in expr.numer.collect(symbols).items() if coefficient))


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
    All of these give an OperatorDict with the same :code:`codegen` and other :attr:`arguments`.
    """
    name: str
    codegen: Callable
    algebra: Algebra
    operator_dict: dict = field(default_factory=dict)
    codegen_symbolcls: Callable = field(default=None, repr=False)
    lambdifier: Callable = field(default=None, repr=False)
    lambdifier_kwargs: dict = field(default_factory=dict, repr=False)
    wrapper: Callable = field(default=None, repr=False)
    values_asarray: Callable = field(default=None, repr=False)
    template: str = field(default=None, repr=False)  # How this Map prints, with a placeholder for each argument.
    root: OperatorDict = field(default=None, repr=False, compare=False)  # The Map this one was specialized or curried from.
    made: dict = field(default_factory=dict, init=False, repr=False, compare=False)  # What a root makes once for all Maps derived from it, see :meth:`_once`.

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
        if self.root is None:
            self.root = self

    def __repr__(self):
        output = self.codegen_output_type
        arguments = (a.__name__ if isinstance(a, type) else string.ascii_lowercase[i] for i, a in enumerate(self.arguments))
        return self._template.format(*arguments) + (f' -> {output.__name__}' if output is not self.algebra.mvtype else '')

    def __len__(self):
        return len(self.operator_dict)

    def _make_symbolic_mv(self, name, keys, shape, mvtype, mvtypehint) -> MultiVector:
        depth, = mvtypehint if isinstance(mvtypehint, tuple) else (0,)  # Codegen unpacks one dimension only.
        if depth is None: depth = shape[0]  # If the type hint was MultiVector[None] than the depth should be taken from the input
        # During codegen we need to ignore full_layout
        if not depth:
            return mvtype.fromname(self.algebra, name, keys, symbolcls=self.codegen_symbolcls, full_layout=False)
        return stack([mvtype.fromname(self.algebra, f'{name}_{k}', keys, symbolcls=self.codegen_symbolcls, full_layout=False)
                      for k in range(depth)])

    def make_symbolic_mvs(self, types_in: tuple[tuple[type, tuple[int]]], shapes_in: tuple[tuple[int]]) -> tuple[MultiVector]:
        return tuple(
            self._make_symbolic_mv(name, keys, shape, MVtype, MVTypeHint)
            for (name, MVTypeHint), (MVtype, keys), shape in zip(self.codegen_input_types.items(), types_in, shapes_in)
        )

    def _from_unshaped(self, mvs: tuple[MultiVector]):
        """
        A line segment and a point run the same generated code, only the type of the output differs.
        So take the code that was compiled for the plain types of `mvs`, and give it the output type that fits `mvs`.
        Returns :code:`None` if `mvs` needs code of its own.
        """
        alg = self.algebra
        types = [next((c for c in alg._type_shape_siblings.get(type(mv), ()) if not c._type_shape), type(mv)) for mv in mvs]
        if all(cls is type(mv) for cls, mv in zip(types, mvs)) or any(isinstance(hint, tuple) for hint in self.codegen_input_types.values()):
            return None
        unshaped = tuple(cls.fromkeysvalues(alg, mv._keys, mv._values, raw=True) for cls, mv in zip(types, mvs))
        compiled = self[unshaped[0] if isinstance(self, UnaryOperatorDict) else unshaped]
        if compiled.res_layout is None:
            return None
        shape = max((type(mv)._type_shape for mv in mvs), key=len)
        MVType, layout = resolve_layout(alg._type_layouts, compiled.res_layout, default=alg.mvtype, shape=shape)
        if list(layout.items()) != list(alg._type_layouts.get(compiled.mvtype, {}).items()):
            return None  # The code orders its output by the layout of its output type.
        return compiled._replace(mvtype=MVType)

    def __getitem__(self, mvs: tuple[MultiVector]):
        return self._code(tuple((type(mv), mv.keys()) for mv in mvs), [mv.shape for mv in mvs])

    def _code(self, types_in, shapes_in) -> CompiledExpression:
        if types_in not in self.operator_dict:
            code = self._compile(types_in, shapes_in)
            output = self.codegen_output_type
            if isinstance(output, type) and not fits(self.algebra, output, layout_of(self.algebra, code.mvtype, code.keys_out)):
                raise TypeError(f'{self.name} declares that it returns a {output.__name__}, but for these arguments it returns a {code.mvtype.__name__} with keys {code.keys_out}.')
            self.operator_dict[types_in] = code
        return self.operator_dict[types_in]

    def _compile(self, types_in, shapes_in, asarray=None) -> CompiledExpression:
        """
        The code for these types and keys of the open arguments, which holds what it needs of the curried ones.
        For a Map that splits those are the curried coefficients, calculated here, and otherwise their values, placed between the open arguments.
        With :code:`asarray`, each of them is what it makes of it.
        """
        if not self.curried:
            return self._generate(types_in, shapes_in)
        which = 'func' if any(mv.issymbolic for mv in self.curried.values()) else 'wrapped_func'
        held = (lambda values: [asarray(value) for value in values]) if asarray else (lambda values: values)
        if self.splits:
            coefficients, code = self._split(types_in, shapes_in)
            values = held(getattr(coefficients, which)(*(mv.values() for mv in self.curried.values())))
            bind = lambda func: partial(func, values)
        else:
            code = self.root._code(self._merged(types_in, lambda mv: (type(mv), mv.keys())), self._merged(shapes_in, lambda mv: mv.shape))
            bind = lambda func: lambda *values_in: func(*self._merged(values_in, lambda mv: held(mv.values())))
        return code._replace(func=wraps(code.func)(bind(code.func)), wrapped_func=bind(getattr(code, which)))

    def _generate(self, types_in, shapes_in) -> CompiledExpression:
        return do_compile_symbolic(self.codegen, *self.make_symbolic_mvs(types_in, shapes_in), **self._options)

    def _split(self, types_in, shapes_in) -> tuple[CompiledExpression, CompiledExpression]:
        """ The code that calculates the curried coefficients and the code that takes them, for these open arguments. The root keeps both, so currying a new value with the same keys generates nothing. """
        types = self._merged(types_in, lambda mv: (type(mv), mv.keys()))
        mvs = lambda: self.make_symbolic_mvs(types, self._merged(shapes_in, lambda mv: mv.shape))
        return self._once(('curried', tuple(self.curried), types), lambda: do_compile_curried(self.codegen, *mvs(), curried=tuple(self.curried), **self._options))

    def _once(self, key, make):
        """ What :code:`make` gives, made once per root. It may only depend on :code:`key` and on what a Map shares with its root. """
        if key not in self.root.made:
            self.root.made[key] = make()
        return self.root.made[key]

    @property
    def _options(self) -> dict:
        return dict(name=self.name, lambdifier=self.lambdifier, lambdifier_kwargs=self.lambdifier_kwargs, wrapper=self.wrapper, values_asarray=self.values_asarray)

    def __contains__(self, mvs: tuple[MultiVector]):
        types_in = tuple((type(mv), mv.keys()) for mv in mvs)
        return types_in in self.operator_dict

    def __iter__(self):
        return iter(self.operator_dict)

    @cached_property
    def codegen_signature(self) -> inspect.Signature:
        # A hint written as a string is the type it names in the module of the function. The built-ins only import MultiVector for type checkers.
        return inspect.signature(self.codegen, eval_str=True, locals={'MultiVector': MultiVector})

    @cached_property
    def codegen_input_types(self):
        return {name: self.algebra.mvtype if p.annotation is p.empty else p.annotation
                for name, p in self.codegen_signature.parameters.items() if p.default is p.empty}

    @cached_property
    def codegen_output_type(self):
        return_annotation = self.codegen_signature.return_annotation
        return self.algebra.mvtype if return_annotation is inspect.Signature.empty else return_annotation

    @cached_property
    def arguments(self) -> tuple:
        """ What this Map has for each argument of :code:`codegen`: the declared type of an open argument, or the value of a curried one. """
        return tuple(hint[0] if isinstance(hint, tuple) else hint for hint in self.codegen_input_types.values())

    @cached_property
    def open(self) -> tuple[type]:
        """ The declared types of the open arguments. """
        return tuple(a for a in self.arguments if isinstance(a, type))

    @cached_property
    def curried(self) -> dict[int, MultiVector]:
        """ The values of the curried arguments by their position. """
        return {i: a for i, a in enumerate(self.arguments) if not isinstance(a, type)}

    @cached_property
    def _arity(self) -> int:
        return len(self.open)

    @cached_property
    def _checked(self) -> bool:
        """ Whether a call has more to do than evaluate the code for its arguments. """
        return bool(self.curried) or any(mvtype is not self.algebra.mvtype for mvtype in self.open)

    @property
    def splits(self) -> bool:
        """ Whether currying splits the symbolic result of this Map. Otherwise it is a partial application, which only remembers the value. """
        return self.codegen_symbolcls == RationalPolynomial.fromname

    @cached_property
    def _template(self) -> str:
        return self.template or f"{self.name}({', '.join('{%d}' % i for i in range(len(self.arguments)))})"

    def _merged(self, given, of=lambda mv: mv) -> tuple:
        """ One item per argument: those in :code:`given` for the open arguments, and :code:`of` its value for a curried one. """
        given = iter(given)
        return tuple(next(given) if isinstance(a, type) else of(a) for a in self.arguments)

    def _simplify(self, mv: MultiVector) -> MultiVector:
        """
        Apply the algebra's :code:`simp_func` to the coefficients of `mv`. Coefficients that simplify
        to zero are dropped, unless we are in full_layout mode.
        """
        if self.algebra.full_layout:
            return mv.map(self.algebra.simp_func)
        return mv.filter(self.algebra.simp_func, map=True)

    def _scalar(self, value) -> MultiVector:
        if value is None or isinstance(value, (type, OperatorDict, TapeRecorder)):
            raise _Unevaluated
        return self._scalar_type.fromkeysvalues(self.algebra, (0,), [value])

    def _sanitize_mvs(self, mvs: tuple[MultiVector]):
        """ If an input is expected to be a MultiVector but is not, cast it to a scalar. """
        mvs = [mv if isinstance(mv, MultiVector) else self._scalar(mv) for mv in mvs]
        for mv in mvs[1:]:
            if mvs[0].algebra != mv.algebra:
                raise AlgebraError("Cannot multiply elements of different algebra's.")
        return mvs

    @resolve_and_expand
    def __call__(self, *args):
        if len(args) == self._arity:
            try:
                mvs = self._sanitize_mvs(args)
            except _Unevaluated:
                pass
            else:
                return self._call_checked(mvs) if self._checked else self._evaluate(mvs)
        return self._bind(args)

    def _evaluate(self, mvs):
        # List comprehensions, because they are inlined and this is the hot path.
        types_in = tuple([(type(mv), mv.keys()) for mv in mvs])
        compiled_expr = self.operator_dict.get(types_in) or self._code(types_in, [mv.shape for mv in mvs])
        mv_out = compiled_expr(*mvs)

        if any([mv.issymbolic for mv in mvs]) and self.algebra.simp_func:
            if (output_mv_idx := compiled_expr.output_mv_idx) is not None:  # A function that contains .set
                mvs[output_mv_idx].set(self._simplify(mvs[output_mv_idx]))
            else:
                mv_out = self._simplify(mv_out)
        return mv_out

    def _call_checked(self, mvs):
        """ Evaluate a Map that has declared types or curried arguments. """
        for declared, mv in zip(self.open, mvs):
            self._accept(declared, mv)
        return self._evaluate(mvs)

    def _accept(self, declared: type, mv: MultiVector):
        if mv.algebra != self.algebra:
            raise AlgebraError("Cannot multiply elements of different algebra's.")
        if not isinstance(mv, declared) and not fits(self.algebra, declared, layout_of(self.algebra, type(mv), mv.keys())):
            raise TypeError(f'{self!r} takes a {declared.__name__} where it was given a {type(mv).__name__} with keys {mv.keys()}.')

    def _bind(self, args):
        """ What a call gives that does not evaluate this Map: tapes record it, a Map composes with it, a type specializes it and a value curries it, while :code:`None` skips an argument. """
        if len(args) > self._arity:
            raise TypeError(f'{self!r} takes {self._arity} arguments, but was given {len(args)}.')
        if any(isinstance(arg, TapeRecorder) for arg in args):
            return self._record(args)
        if any(isinstance(arg, OperatorDict) for arg in args):
            return self._compose(args)
        args = iter(args)
        return self._derive(tuple(self._narrow(a, next(args, None)) if isinstance(a, type) else a for a in self.arguments))

    def _narrow(self, declared: type, arg):
        """ What an open argument of the :code:`declared` type becomes when it is given :code:`arg`. """
        if arg is None:
            return declared
        if isinstance(arg, type):
            if not issubclass(arg, declared) or arg is not self.algebra.mvtype and arg not in self.algebra._type_layouts:
                raise TypeError(f'{self!r} takes a {declared.__name__}, which cannot be specialized to {arg.__name__} in this algebra.')
            return arg
        mv = arg if isinstance(arg, MultiVector) else self._scalar(arg)
        self._accept(declared, mv)
        # Times one copies an array, keeps a tensor in its autograd graph and is the same number or symbol, so the Map keeps the value it was given.
        return mv.map(lambda v: v * 1)

    def _derive(self, arguments: tuple) -> OperatorDict:
        """ The Map with the code of this one and these :attr:`arguments`. Without curried arguments it is a specialization, which shares the compile cache of the root and is the same Map every time. """
        if all(new is old for new, old in zip(arguments, self.arguments)):
            return self
        curried = [a for a in arguments if not isinstance(a, type)]
        if curried:
            np.broadcast_shapes(*(mv.shape for mv in curried))
        new = replace(self, operator_dict={}) if curried else self._once(('specialization', arguments), lambda: replace(self))
        new.arguments = arguments
        return new

    def _record(self, args) -> TapeRecorder:
        """ The tape of this Map on tapes, which calls its code by a name of its own in the namespace of the algebra. """
        tapes = [arg if isinstance(arg, TapeRecorder) else self._constant(arg) for arg in args]
        code = self._code(tuple((tape.mvtype, tape.keys()) for tape in tapes), [tape.shape for tape in tapes])
        name = code.func.__name__
        while self.algebra.numspace.setdefault(name, code.wrapped_func) is not code.wrapped_func:
            name += '_'
        return TapeRecorder(self.algebra, f"{name}({', '.join(tape.expr for tape in tapes)})", code.keys_out, code.mvtype)

    def _constant(self, value) -> TapeRecorder:
        """ A value that a recorded function uses, as a tape. A number is written into the code, and the values of a multivector are kept in the namespace of the algebra. """
        if not isinstance(value, MultiVector):
            return TapeRecorder(self.algebra, f'({value},)', (0,), Scalar)
        name = f'constant{len(self.algebra.numspace)}'
        self.algebra.numspace[name] = value.values()
        return TapeRecorder(self.algebra, name, value.keys(), type(value))

    def _compose(self, args) -> OperatorDict:
        """
        This Map on the outputs of the Maps in :code:`args`, as the Map of a new function.
        Its arguments are those of the Map operands, in order, in place of the argument they are given for.
        The exception is a sum or difference of two Maps, in which the second takes the open arguments of the first.
        """
        shares = self.codegen in (ops.add, ops.sub) and sum(isinstance(arg, OperatorDict) for arg in args) == 2
        args, arguments, plan, shared = iter(args), [], [], None
        for declared in self.arguments:
            arg = next(args, None) if isinstance(declared, type) else declared
            if not isinstance(arg, OperatorDict):
                plan.append(len(arguments))
                arguments.append(self._narrow(declared, arg) if isinstance(declared, type) else arg)
                continue
            if shared is not None and len(shared) != arg._arity:
                raise TypeError(f'{arg!r} needs {len(shared)} open arguments to share them in a sum.')
            share, indices = iter(shared or ()), []
            for a in arg.arguments:
                if isinstance(a, type) and (i := next(share, None)) is not None:
                    arguments[i] = a if issubclass(a, arguments[i]) else self._narrow(a, arguments[i])
                else:
                    i = len(arguments)
                    arguments.append(a)
                indices.append(i)
            if shares and shared is None:
                shared = [i for i in indices if isinstance(arguments[i], type)]
            plan.append((arg.root, declared, tuple(indices)))

        def composition(*mvs):
            return self.codegen(*(mvs[p] if isinstance(p, int) else p[0]._output([mvs[i] for i in p[2]], p[1]) for p in plan))

        template = lambda: self._template.format(*('{%d}' % p if isinstance(p, int) else p[0]._template.format(*('{%d}' % i for i in p[2])) for p in plan))
        # A Map is not hashable, and the plan keeps its operands alive.
        key = 'composition', *(p if isinstance(p, int) else (id(p[0]), *p[1:]) for p in plan)
        return self._once(key, lambda: symbolic_map(self.algebra, template(), composition, len(arguments), **self._options))._derive(tuple(arguments))

    def _output(self, mvs, accepted: type) -> MultiVector:
        """ The output of :code:`codegen` as an operand of a composition, which has to be what this Map declares and what the Map it is given to accepts. """
        output = self.codegen(*mvs)
        for mvtype in (self.codegen_output_type, accepted):
            if not fits(self.algebra, mvtype, symbolic_layout(output)):
                raise TypeError(f'The output of {self!r} with keys {output.keys()} is not a {getattr(mvtype, "__name__", mvtype)}.')
        return output

    def __pow__(self, power):
        """ This Map applied :code:`power` times to its own output. """
        if power != int(power) or power < 0:
            raise ValueError(f'A Map can only be raised to a non-negative integer, not {power}.')
        if power == 0:
            return symbolic_map(self.algebra, 'identity({0})', lambda a: a, 1)
        return reduce(lambda composition, _: self(composition), range(power - 1), self)

    @cached_property
    def ismultilinear(self) -> bool:
        """ Whether this Map is linear in each open argument. Curried arguments are symbols here, so the answer does not depend on their value, and fixed components are free, as they are in the :attr:`kernel`. """
        types = self._merged((free_layout(self.algebra, mvtype) for mvtype in self.open), lambda mv: (type(mv), mv.keys()))

        def check():
            mvs = [mvtype.fromname(self.algebra, name, keys, symbolcls=RationalPolynomial.fromname, full_layout=False) for name, (mvtype, keys) in zip(self.codegen_input_types, types)]
            symbols = [set(map(str, mv.values())) for mv, a in zip(mvs, self.arguments) if isinstance(a, type)]
            return all(is_multilinear(value, symbols) for value in self.codegen(*(mv.asmvtype() for mv in mvs)).values())

        return self._once(('ismultilinear', tuple(self.curried), types), check)

    @cached_property
    def kernel(self) -> MultiVector:
        """
        The coefficients of this Map on the basis blades of its inputs, as a multivector of its output type with one axis per input, followed by those of its :attr:`shape`.
        An input axis covers the whole layout of that input, fixed components included, while the multivector only holds the free components of the output.
        """
        if not self.ismultilinear:
            raise TypeError(f'{self!r} is not multilinear, so it has no kernel.')
        xp, like = self._array_library()
        batch, arity = self.shape, self._arity
        # The identity on each input, on an axis of its own, makes the code calculate every entry at once. Curried coefficients are arrays too, because a coefficient need not know how to multiply with one.
        mvs = []
        for i, (mvtype, keys) in enumerate(free_layout(self.algebra, mvtype) for mvtype in self.open):
            identity = xp.eye(len(keys), **like).reshape(len(keys), *(1,) * i, len(keys), *(1,) * (arity - i - 1 + len(batch)))
            mvs.append(mvtype.fromkeysvalues(self.algebra, keys, identity, raw=True))
        code = self._compile(tuple((type(mv), mv.keys()) for mv in mvs), ((),) * arity, partial(xp.asarray, **like))
        entries = dict(zip(code.keys_out, code.wrapped_func(*(mv.values() for mv in mvs))))
        zeros = xp.zeros((*(len(mv.keys()) for mv in mvs), *batch), **like)
        keys = self._declared.keys_out
        values = xp.stack([zeros + entries.get(key, 0) for key in keys]) if keys else zeros[None][:0]
        return self._declared.mvtype.fromkeysvalues(self.algebra, keys, values, raw=True)

    def _array_library(self) -> tuple:
        """ The module that makes arrays like the curried ones, and the keywords with which it does. Without curried arrays that is numpy, with objects unless all curried values are numbers. """
        values = [v for mv in self.curried.values() for v in (mv.values() if isinstance(mv.values(), (list, tuple)) else mv.values()[:1])]
        array = next((v for v in values if hasattr(v, 'dtype') and hasattr(v, 'shape')), None)
        if array is None:
            return np, {'dtype': float if all(isinstance(v, (int, float)) for v in values) else object}
        # Not every array library has __array_namespace__, and torch has to be told the device.
        xp = array.__array_namespace__() if hasattr(array, '__array_namespace__') else sys.modules[type(array).__module__.partition('.')[0]]
        return xp, {'dtype': array.dtype, **({'device': array.device} if xp.__name__ == 'torch' else {})}

    @cached_property
    def _declared(self) -> CompiledExpression:
        """ The code for the whole layout of the declared types, which says what this Map returns. No curried coefficients are calculated for it. """
        types_in = tuple((mvtype, mvtype.sanitize_keys_grades(self.algebra, full_layout=False)) for mvtype in self.open)
        if self.curried and self.splits:
            return self._split(types_in, ((),) * self._arity)[1]
        return self.root._code(self._merged(types_in, lambda mv: (type(mv), mv.keys())), self._merged(((),) * self._arity, lambda mv: ()))

    @property
    def shape(self) -> Shape:
        """ The broadcast of the shapes of the curried arguments, which is the shape of the output for inputs without a shape. """
        return Shape(np.broadcast_shapes(*(mv.shape for mv in self.curried.values())), self._declared.mvtype)

    @cached_property
    def outermorphism(self) -> OperatorDict:
        """ The extension of this linear Map from vectors to vectors to all grades, such that :code:`f.outermorphism(a ^ b) == f(a) ^ f(b)`. """
        if self.open != (Vector,) or not self.ismultilinear or not fits(self.algebra, Vector, layout_of(self.algebra, self._declared.mvtype, self._declared.keys_out)):
            raise TypeError(f'{self!r} is not a linear Map from vectors to vectors, so it has no outermorphism.')
        algebra, position = self.algebra, self.arguments.index(Vector)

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

        root = self._once(('outermorphism', position), lambda: symbolic_map(algebra, f'outermorphism({self._template})', outermorphism, len(self.arguments), **self._options))
        return root._derive(tuple(algebra.mvtype if a is Vector else a for a in self.arguments))


class UnaryOperatorDict(OperatorDict):
    """ An OperatorDict of one argument, which takes a multivector where an OperatorDict takes a tuple of them. """
    def __contains__(self, mv: MultiVector):
        return super().__contains__((mv,))

    def __getitem__(self, mv: MultiVector):
        return super().__getitem__((mv,))

    def __call__(self, mv=None):
        # A plain call on one numeric multivector, without what a call does for several arguments, because every operator call counts.
        if self._checked or not isinstance(mv, MultiVector) or mv.issymbolic:
            return super().__call__(mv)
        types_in = ((type(mv), mv.keys()),)
        return (self.operator_dict.get(types_in) or self._code(types_in, [mv.shape]))(mv)

    def _compose(self, args):
        raise TypeError(f'{self.name} of a Map means that operation on the Map itself, which does not exist yet.')


class Registry(OperatorDict):
    """ An OperatorDict that records the operators its function calls instead of running it symbolically. """
    splits = False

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
    splits = False
    _scalar_type = MultiVector

    @cached_property
    def _function(self) -> Callable:
        return self.wrapper(self.codegen) if self.wrapper else self.codegen

    def _evaluate(self, mvs):
        res = self._function(*(self._merged(mvs) if self.curried else mvs))
        return res.asmvtype(self.algebra.mvtype) if isinstance(res, MultiVector) else res

    def _generate(self, types_in, shapes_in) -> CompiledExpression:
        """ The function as code on values, which gives every component of the algebra because the keys of the output are not known in advance. Only the kernel and shape of a Map use it. """
        keys_out = tuple(self.algebra.canon2bin.values())

        def func(*values_in):
            res = dict(self.codegen(*(mvtype.fromkeysvalues(self.algebra, keys, values, raw=True) for (mvtype, keys), values in zip(types_in, values_in))).items())
            return [res.get(key, 0) for key in keys_out]

        return CompiledExpression(self.algebra, keys_out, func, self.algebra.mvtype, wrapped_func=func)

    def _compose(self, args):
        return UnaryOperatorDict._compose(self, args) if len(self.arguments) == 1 else super()._compose(args)


def symbolic_map(algebra, template: str, function, arity: int, output=inspect.Signature.empty, **options) -> OperatorDict:
    """ The Map of a Python function on :code:`arity` symbolic multivectors. """
    # A name with a separator, so no two arguments can give the same symbol.
    parameters = [inspect.Parameter(f'x{i}_', inspect.Parameter.POSITIONAL_ONLY) for i in range(arity)]
    function.__signature__ = inspect.Signature(parameters, return_annotation=output)
    return OperatorDict(**{**options, 'name': template}, codegen=function, algebra=algebra, codegen_symbolcls=RationalPolynomial.fromname, template=template)


class Entries(MultiVector):
    """ The entries of a kernel as the argument of a Map, with a key for each entry instead of each basis blade. """
    @classmethod
    def fromname(cls, algebra, name, keys, symbolcls, **_):
        return cls.fromkeysvalues(algebra, keys, [symbolcls(f'{name}{key}') for key in keys], raw=True)


def map_from_kernel(algebra, name: str, output: type, kernel, inputs: tuple[type], keys=None, grades=None) -> OperatorDict:
    """ The Map from :code:`inputs` to :code:`output` with this kernel, of shape :code:`(free components of the output, *layouts of the inputs, *batch)`. """
    if any(v != ... for v in algebra._type_layouts.get(output, {}).values()):
        raise TypeError(f'A linear Map cannot give the fixed component of a {output.__name__}.')
    keys = output.sanitize_keys_grades(algebra, keys, grades, full_layout=False)
    layouts = [[algebra.bin2canon[key] for key in free_layout(algebra, mvtype)[1]] for mvtype in inputs]
    kernel = kernel if hasattr(kernel, 'shape') else np.asarray(kernel)
    shape = len(keys), *map(len, layouts)
    if tuple(kernel.shape[:len(shape)]) != shape:
        raise ValueError(f'The kernel of {name} needs the shape {shape}, followed by that of a batch, not {tuple(kernel.shape)}.')

    def from_kernel(entries, *mvs):
        values = {}
        for entry, (key, *coefficients) in zip(entries.values(), product(keys, *([getattr(mv, blade) for blade in layout] for mv, layout in zip(mvs, layouts)))):
            values[key] = values.get(key, 0) + math.prod(coefficients, start=entry)
        return ops.dict_to_multivector(values, algebra)

    entries = Entries.fromkeysvalues(algebra, tuple(range(math.prod(shape))), kernel.reshape(-1, *kernel.shape[len(shape):]), raw=True)
    template = f"{name}({', '.join('{%d}' % (i + 1) for i in range(len(inputs)))})"
    return symbolic_map(algebra, template, from_kernel, len(inputs) + 1, output=output)._derive((entries, *inputs))
