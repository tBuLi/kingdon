""" The :class:`MultiVector` and its predefined types, such as the k-vectors and the PGA types. """
import operator
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import reduce, cached_property, wraps
from numbers import Number
from typing import ClassVar, TYPE_CHECKING
from types import EllipsisType, SimpleNamespace
import re

import numpy as np
import sympy as sp
from sympy.utilities.iterables import iterable

import kingdon.operators as ops
import kingdon.polynomial as polynomial
from kingdon.polynomial import RationalPolynomial
if TYPE_CHECKING:
    from typing import Self
    from kingdon.algebra import Algebra


class MultiVectorType(type):
    """
    MultiVector type allows typehinting for MultiVectors of a given shape.
    For example, :code:`MultiVector[3]` is interpreted as a MultiVector of shape (N, 3) by :code:`Algebra.compile`,
    where N is the number of blades in the multivector.
    An empty subscript adds no dimensions, so :code:`MultiVector[()] is MultiVector`.

    A subscripted type can also be used as a base class, to make a type out of several multivectors.
    For example, a line segment is two points: :code:`class LineSegment(Point[2]): pass`.
    The two points are not part of the shape of a line segment, so a single line segment has shape :code:`()`.
    To get at the points, cast the segment with :code:`segment.asmvtype(Point)`, which has shape :code:`(2,)`.
    Use :code:`Point[None]` when the number of points is not fixed to represent an arbitrary polyline.
    """
    def __new__(mcs, name, bases, namespace, **kwargs):
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)
        for base in namespace.get('__orig_bases__', ()):
            if isinstance(base, Shape): cls._type_shape = tuple(base)
        return cls


class Shape(tuple):
    """
    The shape of a multivector: the plain tuple of its array dimensions, which additionally knows
    the multivector type it describes so that it can say so when printed::

        >>> alg = Algebra(2)
        >>> alg.vector([1, 2]).shape
        Vector[()]
        >>> alg.vector(numpy.ones((2, 5))).shape
        Vector[(5,)]

    Since this is a :class:`tuple` subclass a shape still compares equal to the plain tuple with
    the same entries.

    Subscripting a type also makes a shape, e.g. :code:`Vector[5]`. It can be used as a typehint
    or as a base class, see :class:`MultiVectorType`.
    """
    def __new__(cls, shape=(), mvtype=None):
        self = super().__new__(cls, shape)
        self.mvtype = mvtype
        return self

    def __repr__(self):
        return f'{self.mvtype.__name__}[{tuple.__repr__(self)}]' if self.mvtype else tuple.__repr__(self)

    def __reduce__(self):
        return tuple, (tuple(self),)

    def __mro_entries__(self, bases):
        return (self.mvtype,)


def fits_type_shape(type_shape: tuple, shape: tuple) -> bool:
    """ Does `shape` start with `type_shape`? A :code:`None` in `type_shape` matches any size. """
    return len(shape) >= len(type_shape) and all(t in (None, s) for t, s in zip(type_shape, shape))


def to_shape_tuple(func):
    """
    Decorator for a method that returns a shape, wrapping it in a :class:`Shape` that knows which
    multivector type it describes.
    """
    @wraps(func)
    def wrapper(self):
        return Shape(func(self), type(self))
    return wrapper


@dataclass(init=False)
class MultiVector(metaclass=MultiVectorType):
    algebra: "Algebra"
    _values: list = field(default_factory=list)
    _keys: tuple[int] = field(default_factory=tuple)

    # Keep SymPy's implicit coercion from routing multivector arithmetic through float().
    __sympy__: ClassVar[bool] = False

    # Make MultiVector "primary" operand in operations involving ndarray.
    # (forces reflected (swapped) operands operations, like __radd__)
    __array_priority__: ClassVar[int] = 1

    _type_shape: ClassVar[tuple] = ()

    # Type checkers accept a subscript on a class with __class_getitem__, but not one that comes from the metaclass.
    def __class_getitem__(cls, item):
        return cls if item == () else Shape(item if isinstance(item, tuple) else (item,), cls)

    def __eq__(self, other):
        """
        Exact equality of the coefficients, reducing array coefficients to a single boolean.
        A blade missing on one side is zero there, and the fixed values of a type count as coefficients, so multivectors of different types can be equal.
        Anything that is not a multivector is a scalar, as in the binary operators.
        """
        if isinstance(other, type):
            return NotImplemented  # An instance can never be equal to a type.
        if not isinstance(other, MultiVector):
            other = Scalar.fromkeysvalues(self.algebra, (0,), [other])
        if self.algebra != other.algebra or self._values_shape() != other._values_shape():
            return False

        def equal(a, b):
            a, b = (np.asarray(v) if isinstance(v, (list, tuple)) else v for v in (a, b))
            result = a == b
            return bool(result.all()) if hasattr(result, 'all') else bool(result)

        if type(self) is type(other) and self._keys == other._keys:
            return all(map(equal, self._values, other._values))
        mine, theirs = (dict(mv.asmvtype().items()) for mv in (self, other))
        return all(equal(mine.get(k, 0), theirs.get(k, 0)) for k in mine.keys() | theirs.keys())

    def __hash__(self):
        """
        Hash a mutlivector. The hash of an object is assumed to never 
        change over the lifetime of the object. But multivectors are mutable, 
        so be careful not to modify one that is in a set, a key of a dictionary, 
        or an argument of a cached function, as that would change the hash 
        of the instance.

        The hash is computed from the shape and the nonzero coefficients, 
        where an array is represented by its first element. 
        (Collisions are resolved by :code:`__eq__`.)
        """
        def first(v):
            if isinstance(v, (list, tuple)): return first(v[0])
            if hasattr(v, 'ndim'): v = v[(0,) * v.ndim]
            return v.item() if hasattr(v, 'item') else v

        shape = self._values_shape()
        if 0 in shape: return hash(shape)
        coefficients = ((k, first(v)) for k, v in self.asmvtype().items())
        return hash((shape, frozenset((k, v) for k, v in coefficients if v != 0)))

    def __copy__(self):
        return self.fromkeysvalues(self.algebra, self._keys, self._values, raw=True)

    def __deepcopy__(self, memo):
        return self.fromkeysvalues(self.algebra, self._keys, deepcopy(self._values), raw=True)

    def __new__(cls, algebra: "Algebra", values=None, keys=None, *, name=None, grades=None, symbolcls=None, **items):
        """
        :param algebra: Instance of :class:`~kingdon.algebra.Algebra`.
        :param keys: Keys corresponding to the basis blades in either binary rep or as strings, e.g. :code:'"e12"'.
        :param values: Values of the multivector. If keys are provided, then keys and values should
            satisfy :code:`len(keys) == len(values)`. If no keys nor grades are provided, :code:`len(values)`
            should equal :code:`len(algebra)`, i.e. a full multivector. If grades is provided,
            then :code:`len(values)` should be identical to the number of values in a multivector
            of that grade.
        :param name: Base string to be used as the name for symbolic values.
        :param grades: Optional, :class:`tuple` of grades in this multivector.
            If present, :code:`keys` is checked against these grades.
        :param symbolcls: Optional, class to be used for symbol creation. This is a :class:`sympy.Symbol` by default,
            but could be e.g. :class:`symfit.Variable` or :class:`symfit.Parameter` when the goal is to use this
            multivector in a fitting problem.
        :param items: keyword arguments can be used to initiate multivectors as well, e.g.
            :code:`MultiVector(alg, e12=1)`. Mutually exclusive with `values` and `keys`.
        """
        if name is not None:
            if values is not None or items:
                raise ValueError('Cannot provide both name and values.')
            return cls.fromname(algebra, name, keys=keys, grades=grades, symbolcls=symbolcls)

        if isinstance(values, Mapping):
            items = values; values = None
        if items:
            if keys is not None or values is not None:
                raise ValueError('Cannot provide both items and keys or values.')
            for key in list(items.keys()):
                if isinstance(key, str):
                    if not re.match(r'^e[0-9a-fA-Z]*$', key):
                        raise KeyError(f'The key {key} does not refer to a valid basis blade.')
                    target, swaps = algebra._blade2canon(key)
                    if target not in algebra.canon2bin:
                        items.pop(key)
                        continue
                    items[target] = - items.pop(key) if swaps % 2 else items.pop(key); key = target
                    items[algebra.canon2bin[key]] = items.pop(key)  # Switch to binary key

            keys, values = zip(*((key, items[key]) for key in algebra.canon2bin.values() if key in items))
            values = list(values)

        keys = keys if keys is not None else () if values is None else None
        values = values if values is not None else []
        if isinstance(values, tuple):  # Values are always a list, e.g. so they can be updated inplace.
            values = list(values)
        if any(isinstance(v, str) for v in values):
            converter = symbolcls or sp.sympify
            values = [val if not isinstance(val, str) else converter(val) for val in values]
        if grades and not all(0 <= grade <= algebra.d for grade in grades):
            raise ValueError(f'Each grade in `grades` needs to be a value between 0 and {algebra.d}.')
        keys = cls.sanitize_keys_grades(algebra, keys, grades)
        if len(keys) != len(values):
            raise TypeError('Length of `keys` and `values` have to match.')
        inst = cls.fromkeysvalues(algebra, keys, values, raw=cls._issymbolic(algebra, values))
        if not fits_type_shape(cls._type_shape, shape := inst._values_shape()):
            raise ValueError(f'The values of a {cls.__name__} need a shape that starts with {cls._type_shape}, but got {shape}.')
        return inst

    @classmethod
    def fromkeysvalues(cls, algebra: "Algebra", keys: tuple, values: Sequence, values_asarray=None, raw=False):
        """
        Initiate a multivector from a sequence of keys and a sequence of values.
        All array construction ultimately funnels through this function.

        :param algebra: :class:`~kingdon.algebra.Algebra`
        :param keys: Keys corresponding to the basis blades in binary rep.
        :param values: Values of the multivector.
        :param values_asarray: asarray function to be applied to values. E.g. numpy.asarray or torch.asarray. Defaults to :code:`Algebra.values_asarray`.
        :param raw: values_asarray application is skipped.
        """
        if not raw and isinstance(values, (list, tuple)):
            values_asarray = values_asarray or algebra.values_asarray
            if type(values) is not values_asarray:
                values = values_asarray(values)
        obj = object.__new__(cls)
        obj.algebra = algebra
        obj._values = values
        obj._keys = keys
        return obj

    @classmethod
    def frommatrix(cls, algebra, matrix):
        """
        Initiate a multivector from a matrix. This matrix is assumed to be
        generated by :class:`~kingdon.multivector.MultiVector.asmatrix`, and
        thus we only read the first column of the input matrix.
        """
        obj = cls(algebra=algebra, values=matrix[..., 0])
        return obj

    @classmethod
    def sanitize_keys_grades(cls, algebra, keys=None, grades=None, full_layout=None) -> tuple[int, tuple[int]]:
        """
        Ensure that keys and grades are in agreement with the layout for ``cls``.
        If no keys or grades are provided, they are created.

        :param full_layout: whether `keys` has to make up the full layout of ``cls``.
            Defaults to :code:`algebra.full_layout`. Codegen passes :code:`False`, because the
            symbolic multivectors it works with have been stripped of their type by
            :class:`~kingdon.multivector.MultiVector.asmvtype` and therefore carry the keys of
            the layout they came from, not those of the type they now have.
        """
        if full_layout is None:
            full_layout = algebra.full_layout
        layout = algebra._type_layouts.get(cls, {})
        if keys is None:
            # Generate keys from layout. Since they are generated from layout, we don't need to validate them against layout.
            if layout:
                if grades is None:
                    keys = tuple(k for k, v in layout.items() if v == ...)
                else:
                    keys = tuple(k for k, v in layout.items() if v == ... and k.bit_count() in grades)
                return keys

            if grades is None:
                grades = getattr(cls, 'layout_grades', None) or tuple(range(algebra.d + 1))
            keys = tuple(algebra.indices_for_grades(grades))
        else:
            if not all(isinstance(k, int) for k in keys):  # Not done in one loop because then we would always create a new keys tuple even if it is already all ints.
                keys = tuple(key if isinstance(key, int) else algebra.canon2bin[key] for key in keys)

        # Validate keys against layout if one is provided.
        if layout:
            if not all(layout.get(k) == ... for k in keys):
                raise TypeError(f'The provided keys {keys} are not free variables for {cls.__name__} with layout {layout}.')
            if grades is None:
                grades = tuple(sorted({k.bit_count() for k in keys + tuple(k for k, v in layout.items() if v != ...)}))

        if full_layout and algebra._type_layouts:  # The second condition is false before layouts have been bound.
            if layout and len(keys) != len([v for v in layout.values() if v == ...]):
                raise ValueError(f"In full_layout mode, the number of keys should be equal to "
                                 f"those expected for a {cls} with layout {layout=}.")
            elif not layout and len(keys) != len(algebra):
                raise ValueError(f"In full_layout mode, the number of keys for {cls} should be equal to {len(algebra)}.")

        return keys

    @classmethod
    def fromname(cls, algebra, name: str, keys=None, grades=None, symbolcls=None, full_layout=None):
        """
        Initiate a symbolic multivector.

        :param full_layout: see :class:`~kingdon.multivector.MultiVector.sanitize_keys_grades`.
        """
        if symbolcls is None:
            symbolcls = algebra.symbolcls or sp.Symbol
        keys = cls.sanitize_keys_grades(algebra, keys, grades, full_layout)
        values = [symbolcls(f'{name}{algebra.bin2canon[k][1:]}') for k in keys]
        instance = cls.fromkeysvalues(algebra, keys, values, raw=True)
        return instance

    def keys(self) -> tuple:
        """ Binary keys of the basis blades present in this multivector. """
        return self._keys

    def values(self) -> list:
        """ Coefficients of the basis blades, in the order of :meth:`keys`. """
        return self._values

    def items(self):
        """ Pairs of :meth:`keys` and :meth:`values`. """
        return zip(self._keys, self._values)

    def __len__(self):
        if not self.shape:
            raise TypeError('len() of unsized 0-dimensional multivector')
        return self.shape[0]

    def __iter__(self):
        """
        Iterate over the multivector along the first axis of :attr:`shape`. E.g. iterating
        over a pointcloud with shape :code:`(N,)` yields those N points one at a time.
        """
        if not self.shape:
            raise TypeError(f'0-dimensional {self.__class__.__name__} is not iterable')
        return (self[i] for i in range(self.shape[0]))

    @property
    def pss(self):
        """
        The coefficient of the pseudoscalar, whatever the dimension of the
        algebra. E.g. :code:`x.pss` is :code:`x.e123` in 3DPGA.
        """
        return getattr(self, self.algebra.bin2canon[2 ** self.algebra.d - 1])

    @property
    def ndim(self):
        """ Number of array dimensions of this multivector. """
        return len(self.shape)

    @cached_property
    def type_number(self) -> int:
        """ Integer whose bits mark which basis blades are present, in canonical order. """
        return int(''.join('1' if i in self.keys() else '0' for i in reversed(self.algebra.canon2bin.values())), 2)

    @cached_property
    @to_shape_tuple
    def shape(self) -> tuple:
        """ The shape of this multivector. This is the shape of its .values() without the blade axis, and without the dimensions that the type itself is made of. """
        return self._values_shape()[len(self._type_shape):]

    def _values_shape(self) -> tuple:
        """ The shape of the .values() attribute of this multivector without the blade axis. Coefficients of different shapes broadcast, so a python number next to arrays takes their shape. """
        def shape(values):
            if not isinstance(values, (list, tuple)):
                return getattr(values, 'shape', ())
            if not values:
                return (0,)
            shapes = {shape(v) for v in values}
            # Only broadcast when needed, since broadcast_shapes is slow compared to the common case of equal shapes.
            return (len(values), *(shapes.pop() if len(shapes) == 1 else np.broadcast_shapes(*shapes)))

        return shape(self._values)[1:]

    @property
    def type_layout(self) -> dict[int, float | EllipsisType]:
        r"""
        Layout of :code:`type(self)`: a mapping from blade binary key (int) to either
        :code:`...` for a free component or to the numerical value of a structural constant.
        For example, a point in :code:`Algebra.fromname("2DPGA")` has layout
        :code:`{'e20': ..., 'e01': ..., 'e21': 1.0}`.
        E.g. the :code:`1.0` a normalized point has on :math:`\mathbf{e}_0^*`.
        Types without a layout return an empty dict.
        """
        return self.algebra._type_layouts.get(type(self), {})

    @cached_property
    def grades(self):
        """ Tuple of the grades present in `self`. """
        grades_in_keys = {k.bit_count() for k in self.keys()}
        grades_in_fixed_layout = {k.bit_count() for k, v in self.type_layout.items() if v != ...}
        return tuple(sorted(grades_in_keys | grades_in_fixed_layout))

    def grade(self, *grades):
        """
        Returns a new  :class:`~kingdon.multivector.MultiVector` instance with
        only the selected `grades` from `self`.

        :param grades: tuple or ints, grades to select.
        """
        if len(grades) == 1 and isinstance(grades[0], tuple):
            grades = grades[0]

        items = {k: v for k, v in self.items() if k.bit_count() in grades}
        res_layout = {k: v for k, v in self.type_layout.items() if k.bit_count() in grades}
        res_layout.update({k: ... for k in items})
        if res_layout:
            from .codegen import resolve_layout
            MVType, _ = resolve_layout(self.algebra._type_layouts, res_layout, default=self.algebra.mvtype, shape=self._type_shape)
        else:
            MVType = self.algebra.mvtype
        return MVType.fromkeysvalues(self.algebra, tuple(items.keys()), list(items.values()), raw=self.issymbolic)

    @staticmethod
    def _issymbolic(algebra, values) -> bool:
        """ True if any of the `values` is a Symbol, False otherwise. """
        symbol_classes = (sp.Expr, RationalPolynomial)
        if algebra.codegen_symbolcls:
            # Allowed symbol classes. codegen_symbolcls might refer to a constructor (method): get the class instead.
            symbolcls = algebra.codegen_symbolcls
            symbol_classes = (*symbol_classes, symbolcls.__self__ if hasattr(symbolcls, '__self__') else symbolcls)
        # A multivector coefficient, such as a dual number, is symbolic when its own coefficients are.
        return any(isinstance(v, symbol_classes) or isinstance(v, MultiVector) and v.issymbolic for v in values)

    @cached_property
    def issymbolic(self):
        """ True if this mv contains Symbols, False otherwise. """
        return self._issymbolic(self.algebra, self.values())

    def neg(self):
        """ Negation: :code:`-x`. """
        return self.algebra.neg(self)

    __neg__ = neg

    def __invert__(self):
        """ Reversion """
        return self.algebra.reverse(self)

    def reverse(self):
        """ Reversion """
        return self.algebra.reverse(self)

    def involute(self):
        """ Main grade involution. """
        return self.algebra.involute(self)

    def conjugate(self):
        """ Clifford conjugation: involution and reversion combined. """
        return self.algebra.conjugate(self)

    def sqrt(self):
        """ Square root. """
        return self.algebra.sqrt(self)

    def square(self):
        """Return the square of the multivector."""
        return self.algebra.square(self)

    def normsq(self):
        r""" Squared norm: :math:`x \widetilde{x}`. """
        return self.algebra.normsq(self)

    def norm(self):
        r""" Norm: :math:`\sqrt{x \widetilde{x}}`. """
        normsq = self.normsq()
        return normsq.sqrt()

    def __abs__(self):
        """Absolute (positive scalar) magnitude of this multivector.

        Returns ``abs(self.norm().e)`` so the result is a non-negative scalar
        coefficient rather than a (possibly signed or study) multivector.
        This matches the expectation of ``abs()`` and allows numeric
        comparisons such as ``points[abs(lines) < 1]``.
        """
        return abs(self.norm().e)

    def normalized(self):
        """ Normalized version of this multivector. """
        return self / self.norm()

    def inv(self):
        """ Inverse of this multivector. """
        return self.algebra.inv(self)

    def add(self, other):
        """ Sum: :code:`x + y`. """
        return self.algebra.add(self, other)

    __radd__ = __add__ = add

    def sub(self, other):
        """ Difference: :code:`x - y`. """
        return self.algebra.sub(self, other)

    __sub__ = sub

    def __rsub__(self, other):
        return self.algebra.sub(other, self)

    def div(self, other):
        """ Division: :code:`x / y`, i.e. :code:`x` times the inverse of :code:`y`. """
        return self.algebra.div(self, other)

    __truediv__ = div

    def __rtruediv__(self, other):
        return self.algebra.div(other, self)

    def __str__(self):
        layout = self.type_layout

        if not len(self.values()) and not layout:
            return '0'

        def print_value(val):
            s = str(val)
            if isinstance(val, sp.Expr):
                if val.is_Symbol:
                    return s
                return f"({s})"
            if isinstance(val, float):
                return f'{val:.3}'
            if isinstance(val, int):
                return s
            if bool(re.search(r'[\(\[\{].*[\)\]\}]$', s)):
                # If the expression already has brackets, like numpy arrays
                return s
            return f'({s})'

        def print_key(blade):
            if blade == 'e':
                return '1'
            return self.algebra.pretty_blade + ''.join(self.algebra.pretty_digits[num] for num in blade[1:])

        canon_sorted_vals = {print_key(blade): val for blade, val in self._canonical_terms().items()}
        str_repr = ' + '.join(
            [f'{print_value(val)} {blade}' if blade != '1' else f'{print_value(val)}'
             for blade, val in canon_sorted_vals.items() if (val.any() if hasattr(val, 'any') else val)]
        )
        return str_repr or '0'

    def _canonical_terms(self):
        """ Map the canonical name of each blade of this multivector to its coefficient. """
        layout = self.type_layout
        if layout:
            self_dict = dict(self.items())
            keysvals = [(k, self_dict[k] if v is ... else v)
                        for k, v in layout.items()
                        if v is not ... or k in self_dict]
        else:
            keysvals = list(self.items())
        return {self.algebra.bin2canon[key]: val for key, val in keysvals}

    def _repr_latex_(self):
        """ LaTeX representation used by IPython/Jupyter, or None if not all coefficients are scalars. """
        terms = []
        for blade, val in self._canonical_terms().items():
            # Sympy cannot multiply a bool with the blade, and a nan would absorb it.
            if not isinstance(val, (sp.Expr, Number)) or isinstance(val, bool) or str(val) == 'nan':
                return None
            if isinstance(val, float):
                val = float(f'{val:.3}')
            if val:
                # Noncommutative, so that sympy prints the blade after its coefficient.
                terms.append(val if blade == 'e' else val * sp.Symbol(f'{self.algebra.pretty_blade}_{{{blade[1:]}}}', commutative=False))
        return rf"$\displaystyle {sp.latex(sp.Add(*terms, evaluate=False), order='none')}$"

    def _repr_pretty_(self, p, cycle):
        if cycle:
            p.text(f'{self.__class__.__name__}(...)')
        else:
            p.text(str(self))

    def __format__(self, format_spec):
        if format_spec == 'keys_binary':
            return bin(self.type_number)[2:].zfill(len(self.algebra))
        return str(self)

    def __getitem__(self, item):
        values = self.values()
        type_dims = (slice(None),) * len(self._type_shape)
        if type_dims and not isinstance(item, tuple):
            item = (item,)
        if not isinstance(values, (tuple, list)):  # Assume it obeys the python array API
            if not isinstance(item, tuple):
                item = (item,)
            return_values = values[(slice(None), *type_dims, *item)]
        elif values and all(iterable(value) for value in values):
            if type_dims:
                item = (*type_dims, *item)
            if isinstance(values[0], (list, tuple)) and isinstance(item, tuple):  # These can only be sliced with one integer at a time.
                return_values = values.__class__(reduce(operator.getitem, item, value) for value in values)
            else:
                return_values = values.__class__(value[item] for value in values)
        else:
            raise IndexError("Cannot index a multivector with a non-iterable value.")
        return self.__class__.fromkeysvalues(self.algebra, keys=self.keys(), values=return_values, raw=self.issymbolic)

    def __setitem__(self, indices, values: 'MultiVector'):
        if isinstance(values, MultiVector):
            if self.keys() != values.keys():
                raise ValueError('setitem with a multivector is only possible for equivalent MVs.')
            values = values.values()

        if not isinstance(indices, tuple):
            indices = (indices,)
        indices = (*(slice(None),) * len(self._type_shape), *indices)

        if isinstance(self.values(), (tuple, list)):
            for self_values, other_value in zip(self.values(), values):
                self_values[indices] = other_value
        else:
            self.values()[(slice(None), *indices)] = values

    def set(self, other: 'MultiVector') -> "Self":
        """Overwrite the values of this MV with the values of another MV."""
        if self.keys() != other.keys():
            raise ValueError('set is only possible for MVs with the same keys.')
        self._values[:] = other._values[:]
        return self

    def __getattr__(self, basis_blade):
        # TODO: if this first check is not true, raise hell instead?
        if not re.match(r'^e[0-9a-fA-Z]*$', basis_blade):
            raise AttributeError(f'{self.__class__.__name__} object has no attribute or basis blade {basis_blade}')
        basis_blade, swaps = self.algebra._blade2canon(basis_blade)
        if basis_blade not in self.algebra.canon2bin:
            return 0
        k, val = self.algebra.canon2bin[basis_blade], 0
        try:
            idx = self.keys().index(k)
            val = self._values[idx]
        except ValueError:
            if layout := self.type_layout:
                val = layout.get(k, 0)
                val = 0 if val == ... else val
        return val if swaps % 2 == 0 else - val

    def __setattr__(self, basis_blade, value):
        if not re.match(r'^e[0-9a-fA-Z]*$', basis_blade):
            return super().__setattr__(basis_blade, value)
        basis_blade, swaps = self.algebra._blade2canon(basis_blade)
        key = self.algebra.canon2bin.get(basis_blade)
        if key not in self.keys():
            raise TypeError("The keys of a MultiVector are immutable, please create a new MultiVector.")
        self._values[self.keys().index(key)] = -value if swaps % 2 else value

    def __delattr__(self, basis_blade, value):
        if not re.match(r'^e[0-9a-fA-Z]*$', basis_blade):
            return super().__setattr__(basis_blade, value)
        raise TypeError("The keys of a MultiVector are immutable, please create a new MultiVector.")

    def __call__(self, *args):
        """
        This multivector as a kernel: its values have an axis for each
        of :code:`args`, which follows the layout of the type of that
        argument, fixed components included. A multivector is contracted
        with its axis, and a type leaves its axis open, which gives the
        extensor with what is left as its kernel. So
        :code:`K(a, b) == K(type(a), type(b))(a, b)`. Nothing looks at
        the shape of the values.
        """
        return self.algebra._evaluation_extensor(type(self), tuple(arg if isinstance(arg, MultiVectorType) else type(arg) for arg in args))(self, *args)

    def __contains__(self, item):
        item = item if isinstance(item, int) else self.algebra.canon2bin[item]
        return item in self._keys

    def __bool__(self):
        return bool(self._keys) or any(v != ... and v for v in self.type_layout.values())

    def __float__(self):
        """ The scalar coefficient as a float. Raises a :class:`TypeError` if any other coefficient is non-zero. """
        if any(self.grades) and self != self.grade(0):
            raise TypeError('Only a scalar multivector can be converted to float.')
        return float(self.e)

    @cached_property
    def free_symbols(self) -> set:
        """ Union of the free symbols in the coefficients. """
        return reduce(operator.or_, (v.free_symbols for v in self.values() if hasattr(v, "free_symbols")), set())

    def map(self, func) -> "MultiVector":
        """
        Returns a new multivector where `func` has been applied to all the values.
        If `func` has one argument, it is called on each entry of self.values().
        If `func` has two arguments, the function is called with the key, value pairs as per
        self.items() instead.
        """
        if hasattr(func, '__code__') and func.__code__.co_argcount == 2:
            vals = [func(k, v) for k, v in self.items()]
        else:
            vals = [func(v) for v in self.values()]
        return self.fromkeysvalues(self.algebra, keys=self.keys(), values=vals, raw=self.issymbolic)

    def filter(self, func=None, map=False) -> "MultiVector":
        """
        Returns a new multivector containing only those elements for which `func` was true-ish.
        If no function was provided, use the simp_func of the Algebra.
        If `func` has one argument, it is called on each entry of self.values().
        If `func` has two arguments, the function is called with the key, value pairs as per
        self.items() instead.
        If :code:`map` is true, the func is also applied as a map function at the same time.
        """
        if func is None:
            func = self.algebra.simp_func
        if hasattr(func, '__code__') and func.__code__.co_argcount == 2:
            if map: keysvalues = tuple((k, fv) for k, v in self.items() if (fv := func(k, v)))
            else:   keysvalues = tuple((k, v) for k, v in self.items() if func(k, v))
        else:
            if map: keysvalues = tuple((k, fv) for k, v in self.items() if (fv := func(v)))
            else:   keysvalues = tuple((k, v) for k, v in self.items() if func(v))
        if not keysvalues:
            return self.fromkeysvalues(self.algebra, keys=(), values=[], raw=self.issymbolic)
        keys, values = zip(*keysvalues)
        return self.fromkeysvalues(self.algebra, keys=keys, values=list(values), raw=self.issymbolic)

    def asmatrix(self):
        """ Returns a matrix representation of this multivector. """
        bin2index = {k: i for i, k in enumerate(self.algebra.canon2bin.values())}
        return sum(v * self.algebra.matrix_basis[bin2index[k]] for k, v in self.items())

    def asfullmv(self, canonical=True):
        """
        Returns a full version of the same multivector.
        Preserves the type of the multivector.

        :param canonical: If True (default) the values are in canonical order,
          even if the mutivector was already dense.
        """
        if canonical:
            keys = tuple(self.algebra.indices_for_grades(tuple(range(self.algebra.d + 1))))
        else:
            keys = tuple(range(len(self.algebra)))
        values = [getattr(self, self.algebra.bin2canon[k]) for k in keys]
        return self.fromkeysvalues(self.algebra, keys=keys, values=values)

    def asmvtype(self, MVType=None):
        """ Cast to a specific multivector type. If no type is provided, use the algebra's own. """
        MVType = MVType or self.algebra.mvtype
        if type(self) == MVType:
            return self
        if (layout := self.type_layout) and layout != self.algebra._type_layouts.get(MVType):  # Types with the same layout hold the same values.
            # Sort the layout to canonical order, since a layout may be in whatever order its type likes.
            layout = {k: layout[k] for k in self.algebra.canon2bin.values() if k in layout}
            keysvalues = tuple((k, v if v != ... else getattr(self, self.algebra.bin2canon[k]))
                               for k, v in layout.items() if k in self.keys() or v != ...)
            keys, values = zip(*keysvalues) if keysvalues else ((), [])
            values = list(values)  # Values are always a list, e.g. so they can be updated inplace.
        else:
            keys, values = self.keys(), self.values()
        if MVType == self.algebra.mvtype:
            return MVType.fromkeysvalues(self.algebra, keys, values, raw=self.issymbolic)  # Faster than the generic constructor because it doesn't validate the input.
        return MVType(self.algebra, keys=keys, values=values)

    def gp(self, other):
        """ Geometric product: :code:`x * y`. """
        return self.algebra.gp(self, other)

    __mul__ = gp

    def __rmul__(self, other):
        return self.algebra.gp(other, self)

    def sw(self, other):
        r"""
        Apply the normalized versor (k-reflection) :code:`x := self` to the :math:`\ell`-blade:code:`y := other` under conjugation:
        :math:`x[y] = (-1)^{k \ell} x y x^{-1}`.
        If :code:`y` is a multivector instead of a blade, the formula is applied to each pure
        grade component of :code:`y` separately to ensure a consistent result.
        **Important**: note that :code:`x` is assumed to be normalized such that :math:`x \widetilde{x} = 1`
        (i.e. :code:`x.normsq() == 1`). Moreover, grade preservation is enforced by the code.
        Expect unexpected results if this operator is used with non-versors.
        """
        return self.algebra.sw(self, other)

    __rshift__ = sw

    def __rrshift__(self, other):
        return self.algebra.sw(other, self)

    def __lshift__(self, other):
        """Apply the inverse action of a normalized versor ``R`` to ``x``.

        ``x << R`` is equivalent to ``(~R) >> x``. See :meth:`sw` (``>>``)
        for the normalization requirement and grade-dependent sign convention.
        """
        return self.algebra.sw(self.algebra.reverse(other), self)

    def __rlshift__(self, other):
        return self.algebra.sw(self.algebra.reverse(self), other)

    def proj(self, other):
        """
        Project :code:`x := self` onto :code:`y := other`: :code:`x @ y = (x | y) * ~y`.
        For correct behavior, :code:`x` and :code:`y` should be normalized (k-reflections).
        """
        return self.algebra.proj(self, other)

    __matmul__ = proj

    def __rmatmul__(self, other):
        return self.algebra.proj(other, self)

    def cp(self, other):
        """
        Calculate the commutator product of :code:`x := self` and :code:`y := other`:
        :code:`x.cp(y) = 0.5*(x*y-y*x)`.
        """
        return self.algebra.cp(self, other)

    def acp(self, other):
        """
        Calculate the anti-commutator product of :code:`x := self` and :code:`y := other`:
        :code:`x.cp(y) = 0.5*(x*y+y*x)`.
        """
        return self.algebra.acp(self, other)

    def ip(self, other):
        """ Inner product: :code:`x | y`. """
        return self.algebra.ip(self, other)

    __or__ = ip

    def __ror__(self, other):
        return self.algebra.ip(other, self)

    def op(self, other):
        """ Outer (exterior) product: :code:`x ^ y`. """
        return self.algebra.op(self, other)

    __xor__ = __rxor__ = op

    def lc(self, other):
        r""" Left-contraction: :math:`x \rfloor y`. """
        return self.algebra.lc(self, other)

    def rc(self, other):
        r""" Right-contraction: :math:`x \lfloor y`. """
        return self.algebra.rc(self, other)

    def sp(self, other):
        r""" Scalar product: :math:`\langle x \cdot y \rangle`. """
        return self.algebra.sp(self, other)

    def rp(self, other):
        """ Regressive product: :code:`x & y`. """
        return self.algebra.rp(self, other)

    __and__ = rp

    def __rand__(self, other):
        return self.algebra.rp(other, self)

    def __pow__(self, power, modulo=None):
        # TODO: this should also be taken care of via codegen, but for now this workaround is ok.
        if power == 0:
            return self.algebra.scalar((1,))
        elif power < 0:
            res = x = self.inv()
            power *= -1
        else:
            res = x = self

        if power == 0.5:
            return res.sqrt()

        if power == 1:
            return x

        # Exponentiation by squaring treats both factors as one symbol, which lets codegen simplify x*x.
        half, odd = divmod(power, 2)
        res = (x ** half).square()
        return res * x if odd else res

    def outerexp(self):
        """ Outer exponential, see :func:`~kingdon.operators.outerexp`. """
        return self.algebra.outerexp(self)

    def outersin(self):
        """ Outer sine, see :func:`~kingdon.operators.outersin`. """
        return self.algebra.outersin(self)

    def outercos(self):
        """ Outer cosine, see :func:`~kingdon.operators.outercos`. """
        return self.algebra.outercos(self)

    def outertan(self):
        """ Outer tangent, see :func:`~kingdon.operators.outertan`. """
        return self.algebra.outertan(self)

    # TODO: perhaps exp should a function not a method?
    def exp(self: "Bivector", cosh=None, sinhc=None, sqrt=None) -> "Bireflection":
        r"""
        Calculate the exponential of simple bivectors, meaning a bivector that squares to a scalar.
        Works for python numbers, for symbolic expressions using sympy, and for arrays that implement :code:`__array_namespace__` of the array API standard, such as numpy and jax arrays.
        For other coefficients, or for more control, it is possible to explicitly provide a `cosh`, `sinhc`, and `sqrt` function.
        If you provide one, you must provide all.

        Each element of an array gets the formula that fits its square, and the coefficients keep their dtype, be it real or complex.
        A :code:`NotImplementedError` is raised for a bivector that is not simple.

        The argument to `sqrt` is the scalar :math:`s = \langle x^2 \rangle_0`, while the input to the
        `cosh` and `sinhc` functions is the output of the sqrt function applied to :math:`s`.

        For example, for a simple rotation `kingdon`'s implementation is equivalent to

        .. code-block ::

            alg = Algebra(2)
            x = alg.bivector(e12=1)
            x.exp(
                cosh=np.cos,
                sinhc=lambda l: np.sinc(l / np.pi),
                sqrt=lambda s: (-s)**0.5,
            )
        """
        square = _simple_square(self)
        if all(f is not None for f in (cosh, sinhc, sqrt)):
            length = sqrt(square)
            return self * sinhc(length) + cosh(length)

        if isinstance(square, Number) and square == 0:
            # Adding the blade rather than the number 1 lets the algebra find the type of the result, e.g. a Translation.
            return self + self.algebra.blades.e

        # Our own symbols, or the hyper-dual numbers of a derivative, which multiply each coefficient as a scalar.
        if isinstance(square, (RationalPolynomial, MultiVector)):
            # shortcut: assumes a rotation, and its derivative divides by zero at angle zero through the square root; upgrade to functions of the square for boosts and derivatives at zero angle.
            length = polynomial.sqrt(-square)
            s = polynomial.sinc(length)
            return self.map(lambda v: v * s) + self.algebra.scalar([polynomial.cos(length)])

        if self.issymbolic:
            # sin(x)/x rather than sinc, which sympy can not simplify away when taking the logarithm of the result.
            length = (-square) ** sp.S.Half
            return self * sp.Piecewise((1, sp.Eq(square, 0)), (sp.sin(length) / length, True)) + sp.cos(length)

        xp, zero, hyperbolic, length = _branches(square)
        # Zero for rotations, whose cosh would overflow for large angles.
        hyperbolic_length = xp.where(hyperbolic, length, 0)
        c = xp.where(hyperbolic, xp.cosh(hyperbolic_length), xp.cos(length))
        s = xp.where(hyperbolic, xp.sinh(hyperbolic_length), xp.sin(length)) / length
        return self * xp.where(zero, 1, s) + xp.where(zero, 1, c)

    def log(self: "Bireflection", atanh=None, sqrt=None) -> "Bivector":
        r"""
        Calculate the principal logarithm of a simple rotor.

        For :math:`R = c + V`, where :math:`V^2` is scalar, rotations use :math:`V\,\operatorname{atan2}(\sqrt{-V^2}, c)/\sqrt{-V^2}`.
        Boosts and dilations use :math:`V\,\operatorname{atanh}(\sqrt{V^2}/c)/\sqrt{V^2}`, and translations give :math:`V/c`.
        Positive scalar rescaling leaves the result unchanged.

        Rotation logarithms have magnitude at most :math:`\pi`; whole windings cannot be recovered.
        For boosts, dilations and translations :math:`R` and :math:`-R` have the same logarithm, and where :math:`V^2 > c^2` the result is :code:`nan`.
        As for :meth:`exp`, a :code:`NotImplementedError` is raised when :math:`V` is not simple, or when :math:`R` has grades other than 0 and 2.

        It is possible to explicitly provide an `atanh` and `sqrt` function.
        If you provide one, you must provide both.
        The argument to `sqrt` is the scalar :math:`s = \langle V^2 \rangle_0`. With :code:`l = sqrt(s)` and the norm :code:`r = (c*c - s) ** 0.5`,
        the logarithm is the half-angle formula :code:`V * 2 * atanh(l / (r + c)) / l`, which covers rotations up to :math:`\pi` without a two-argument inverse.
        Just as :meth:`exp` takes `cos` as `cosh` for a rotation, `log` takes `atan` as `atanh`.
        Since :code:`l` is zero for a translation, the provided functions can not give its logarithm.

        For example, for a simple rotation `kingdon`'s implementation is equivalent to

        .. code-block ::

            alg = Algebra(2)
            R = alg.bivector(e12=1).exp()
            R.log(
                atanh=np.arctan,
                sqrt=lambda s: (-s)**0.5,
            )

        See Graded Symmetry Groups: Plane and Simple, section 9.3:
        https://arxiv.org/html/2107.03771v1#S9.SS3
        """
        if any(grade not in (0, 2) for grade in self.grades) and self != self.grade(0, 2):
            raise NotImplementedError('Only the logarithm of an element with just a scalar and a bivector part is supported.')
        bivector = self.grade(2)
        square, scalar = _simple_square(bivector), self.e
        if atanh is not None and sqrt is not None:
            length = sqrt(square)
            # Not the given sqrt, which can flip the sign of its argument.
            norm = (scalar * scalar - square) ** 0.5
            return bivector * (2 * atanh(length / (norm + scalar)) / length)

        if self.issymbolic:
            square = sp.sympify(square)
            if square == 0:
                return bivector / scalar
            length = abs(square) ** sp.S.Half
            # Written as a logarithm of exponentials atanh simplifies, such that the logarithm of a symbolic boost gives back its bivector.
            return bivector * sp.Piecewise((1 / scalar, sp.Eq(square, 0)),
                                           (sp.atanh(length / scalar).rewrite(sp.log).rewrite(sp.exp).simplify() / length, square > 0),
                                           (sp.atan2(length, scalar) / length, True))

        # Adding zero times the other gives a python number the shape, dtype and device of an array next to it.
        square, scalar = square + 0 * scalar, scalar + 0 * square
        xp, zero, hyperbolic, length = _branches(square)
        ratio = xp.where(hyperbolic, length, 0) / xp.where(hyperbolic, scalar, 1)
        # atan2(l, c) as 2 atan(l / (r + c)) with r the norm, since atan2 does not take complex numbers.
        # For a negative c the equal 2 atan((r - c) / l) avoids the cancellation in r + c.
        norm = xp.sqrt(scalar * scalar + length * length)
        positive = scalar == xp.abs(scalar)
        half_angle = xp.where(positive, length / (norm + xp.where(positive, scalar, norm)), (norm - scalar) / length)
        angle = xp.where(hyperbolic, xp.atanh(ratio), 2 * xp.atan(half_angle))
        return bivector * (xp.where(zero, 1, angle / length) / xp.where(zero, scalar, 1))

    def polarity(self):
        """ Polarity dual, see :meth:`dual`. """
        return self.algebra.polarity(self)

    def unpolarity(self):
        """ Inverse of :meth:`polarity`. """
        return self.algebra.unpolarity(self)

    def hodge(self):
        """ Hodge dual, see :meth:`dual`. """
        return self.algebra.hodge(self)

    def unhodge(self):
        """ Inverse of :meth:`hodge`. """
        return self.algebra.unhodge(self)

    def dual(self, kind='auto'):
        """
        Compute the dual of `self`. There are three different kinds of duality in common usage.
        The first is polarity, which is simply multiplying by the inverse PSS from the right. This is the only game in
        town for non-degenerate metrics (Algebra.r = 0). However, for degenerate spaces this no longer works, and we
        have two popular options: Poincaré and Hodge duality.

        By default, :code:`kingdon` will use polarity in non-degenerate spaces, and Hodge duality for spaces with
        `Algebra.r = 1`. For spaces with `r > 2`, little to no literature exists, and you are on your own.

        :param kind: if 'auto' (default), :code:`kingdon` will try to determine the best dual on the
            basis of the signature of the space. See explenation above.
            To ensure polarity, use :code:`kind='polarity'`, and to ensure Hodge duality,
            use :code:`kind='hodge'`.
        """
        if kind == 'polarity' or kind == 'auto' and self.algebra.r == 0:
            return self.polarity()
        elif kind == 'hodge' or kind == 'auto' and self.algebra.r == 1:
            return self.hodge()
        elif kind == 'auto':
            raise ValueError('Cannot select a suitable dual in auto mode for this algebra.')
        else:
            raise ValueError(f'No dual found for kind={kind}.')

    def undual(self, kind='auto'):
        """
        Compute the undual of `self`. See :class:`~kingdon.multivector.MultiVector.dual` for more information.
        """
        if kind == 'polarity' or kind == 'auto' and self.algebra.r == 0:
            return self.unpolarity()
        elif kind == 'hodge' or kind == 'auto' and self.algebra.r == 1:
            return self.unhodge()
        elif kind == 'auto':
            raise ValueError('Cannot select a suitable undual in auto mode for this algebra.')
        else:
            raise ValueError(f'No undual found for kind={kind}.')

    @classmethod
    def layout(cls, algebra, name):
        return algebra.mvtype.fromname(algebra, name, symbolcls=algebra.codegen_symbolcls or RationalPolynomial.fromname)


### Below are common multivector types.
class KVector(MultiVector):
    """ Baseclass for k-vectors. """
    layout_grades: ClassVar[tuple[int] | None] = None

    @classmethod
    def layout(cls, algebra, name):
        return algebra.mvtype.fromname(algebra, name, grades=cls.layout_grades,
                                       symbolcls=algebra.codegen_symbolcls or RationalPolynomial.fromname)


class Scalar(KVector):
    """ Type of scalars (grade 0). """
    layout_grades = (0,)


class Vector(KVector):
    """ Type of vectors (grade 1). """
    layout_grades = (1,)


class Bivector(KVector):
    """ Type of bivectors (grade 2). """
    layout_grades = (2,)


class Trivector(KVector):
    """ Type of trivectors (grade 3). """
    layout_grades = (3,)


class Quadvector(KVector):
    """ Type of quadvectors (grade 4). """
    layout_grades = (4,)


class Pentavector(KVector):
    """ Type of pentavectors (grade 5). """
    layout_grades = (5,)


class Hexavector(KVector):
    """ Type of hexavectors (grade 6). """
    layout_grades = (6,)


class Heptavector(KVector):
    """ Type of heptavectors (grade 7). """
    layout_grades = (7,)


class Octovector(KVector):
    """ Type of octovectors (grade 8). """
    layout_grades = (8,)


# k-reflections
class Bireflection(MultiVector):
    r"""
    A bireflection :math:`R` is assumed to be identical to :math:`\mathbf{R} = p \widetilde{q}`
    with :math:`p` and :math:`q` normalized vectors, such that :math:`R \widetilde{R} = 1`.
    """
    @classmethod
    def layout(cls, algebra, name):
        p = Vector.layout(algebra, f'{name}_1')
        q = Vector.layout(algebra, f'{name}_2')
        qr = ops.reverse(q)
        return ops.gp(p, qr)


### PGA types
class Direction(MultiVector):
    r"""
    PGA type. A direction is the dual of a Euclidean vector, i.e. :math:`d = d^i \mathbf{e}_i^*`.
    As such it is an ideal point and a pseudovector.
    """
    @classmethod
    def layout(cls, algebra, name):
        return ops.polarity(Vector.layout(algebra, name))


class EVector(Vector):
    r"""
    PGA type. A Euclidean vector, i.e. :math:`v = v^i \mathbf{e}_i`.
    Its dual is a direction.
    """
    @classmethod
    def layout(cls, algebra, name):
        return ops.unhodge(Direction.layout(algebra, name))


class UPoint(Vector):
    r"""
    PGA type. Undual of a point, i.e. :math:`x = \mathbf{e}_0 + x^i \mathbf{e}_i`.
    Defined such that the hodge dual of this type is of type :class:`Point`.
    """
    @classmethod
    def layout(cls, algebra, name):
        ev = EVector.layout(algebra, name)
        idx = algebra.signature.index(0) + algebra.start_index  # Find the correct index of 'e0'
        key = algebra.canon2bin[f'e{idx}']
        origin = algebra.mvtype.fromkeysvalues(algebra, (key,), [algebra.codegen_symbolcls('x') * 0 + 1], raw=True)
        return ops.add(ev, origin)


class Point(MultiVector):
    r"""
    PGA type. A point, i.e. :math:`p = \mathbf{e}_0^* + x^i \mathbf{e}_i^*`.
    Defined as the hodge dual of :class:`UPoint`, such that points can be created in a dimension agnostic way as

    .. code-block:: python

        p = alg.upoint(e1='x').dual()
    """
    @classmethod
    def layout(cls, algebra, name):
        return ops.hodge(UPoint.layout(algebra, name))


class Translation(Bireflection):
    r"""
    PGA type. A translation :math:`R` is assumed to be identical to :math:`\mathbf{R} = p \widetilde{q}`
    with :math:`p` and :math:`q` points, such that :math:`\langle R \widetilde{R} \rangle_0 = 1`.
    """
    @classmethod
    def layout(cls, algebra, name):
        p = Point.layout(algebra, f'{name}_1')
        q = Point.layout(algebra, f'{name}_2')
        qr = ops.reverse(q)
        return ops.gp(p, qr)


def _zeros_like(x):
    """
    Zeros with the same shape, dtype and device as the coefficient `x`.

    Array types offer no common constructor, so we make one out of `x` itself: give it an
    axis of length zero and then sum over that axis. Summing nothing is exactly zero, and
    since the values of `x` are never read this holds even if they are :code:`NaN`.
    :class:`~kingdon.einops_backend.KingdonBackend` does the same through the einops
    primitives, which reach the array types that do not expose the python array API.
    """
    if isinstance(x, (list, tuple)):
        return type(x)(_zeros_like(v) for v in x)  # Coefficients kept as nested python sequences.
    if not hasattr(x, 'shape'):
        return 0  # A python number or a symbol has no shape to match.
    return x[None][:0].sum(axis=0)


def _simple_square(x):
    """ The scalar that the simple element `x` squares to, raising a NotImplementedError when its square has other grades. """
    square = x.square()
    if square.grades not in ((), (0,)) and square != square.grade(0):
        raise NotImplementedError('Only simple elements, meaning elements that square to a scalar, are supported.')
    return square.e


def _branches(square):
    r"""
    The array namespace of `square`, where it is zero, where it is a positive real number, and the length :math:`\sqrt{\pm s}`, which is real for a real `square`.
    Zeros are replaced by one before taking the root, so that no element gives a nan or inf in a branch of :code:`where` that is not selected,
    since the backend evaluates both branches, and so does its gradient.
    """
    xp = _namespace(square)
    zero = square == 0
    # Comparing to the absolute value rather than ordering also finds the positive reals among complex numbers.
    hyperbolic = (square != 0) & (square == xp.abs(square))
    length = xp.sqrt(xp.where(zero, 1, xp.where(hyperbolic, square, -square)))
    return xp, zero, hyperbolic, length


def _namespace(x):
    """ The namespace with the array API functions for `x`. """
    if isinstance(x, Number):
        # Powers and numpy functions keep Fraction and complex working, and unlike the numpy namespace they do not turn numbers into arrays.
        return SimpleNamespace(
            where=lambda condition, a, b: a if condition else b, abs=abs, sqrt=lambda x: x ** 0.5,
            cos=np.cos, sin=np.sin, cosh=np.cosh, sinh=np.sinh, atanh=np.arctanh, atan=np.arctan,
        )
    if hasattr(x, '__array_namespace__'):
        return x.__array_namespace__()
    raise TypeError(f'{type(x).__name__} does not implement __array_namespace__ of the array API standard, so its functions are unknown. Provide them instead, see the docstring.')


def _union_keys(mvs: list[MultiVector]) -> tuple[int, ...]:
    """
    The keys of a multivector able to hold all of `mvs`: the union of their keys, ordered
    like the layout of their common type, or canonically for types without a layout.

    :param mvs: multivectors, all of the same type.
    """
    keys = mvs[0].keys()
    if all(mv.keys() == keys for mv in mvs[1:]):
        return keys
    union = set().union(*(mv.keys() for mv in mvs))
    # A layout is already in the order that its type uses.
    order = list(mvs[0].type_layout) or mvs[0].algebra.canon2bin.values()
    return tuple(k for k in order if k in union)


def _coefficients(mv: MultiVector, keys: tuple[int, ...], zeros_like=_zeros_like) -> list:
    """
    The coefficients of `mv` for each of `keys`, one per key. The blades that `mv` lacks
    contribute zeros, shaped like the coefficients that it does have.

    :param zeros_like: how to make those zeros from a coefficient of `mv`.
    """
    if mv.keys() == keys:
        return list(mv.values())
    coefficients = dict(mv.items())
    if not coefficients:
        raise TypeError(f'Cannot give a {type(mv).__name__} without coefficients the keys {keys}, '
                        'since there is nothing to infer the shape of its zeros from.')
    template = next(iter(coefficients.values()))
    return [coefficients[k] if k in coefficients else zeros_like(template) for k in keys]


def stack(mvs: list[MultiVector], stack_func=None) -> MultiVector[None]:
    """
    Stack a list of multivectors along a new "first" dimension.
    All multivectors must have the same type and shape. Their keys may differ: the result
    gets the union of the keys of `mvs`, and a blade an input does not have contributes zeros.
    Remember that the first dimension of the values of a multivector is always reserved for kingdon's multivector
    coefficients, so the new dimension will be the one after that. Since :attr:`~kingdon.multivector.MultiVector.shape`
    does not expose that blade axis, the result has shape :code:`(len(mvs), *mvs[0].shape)`.
    To be compatible with :code:`numpy` or :code:`torch` you can provide a custom `stack_func` that will be used to
    stack the values of the multivectors. By default this is :code:`values_asarray` of the algebra.

    For example, to stack using torch you can use::

        >>> import torch
        >>> alg = Algebra(2)
        >>> mvs = [alg.vector(torch.randn(2)) for _ in range(3)]
        >>> x = stack(mvs, stack_func=torch.stack)
        >>> x.shape
        Vector[(3,)]

    In order to have more control over the stacking dimensions, use :code:`einops.pack` instead, like::

        >>> import einops
        >>> import kingdon.einops_backend
        >>> alg = Algebra(2)
        >>> mvs = [alg.vector(torch.randn(2, 4)) for _ in range(3)]
        >>> x, _ = einops.pack(mvs, '* n')  # n matches 4, insert new dimension to the left
        >>> x.shape
        Vector[(3, 4)]
        >>> y, _ = einops.pack(mvs, 'n *')  # n matches 4, insert new dimension to the right
        >>> y.shape
        Vector[(4, 3)]

    :param mvs: List of multivectors to stack.
    :param stack_func: Function to stack the values of the multivectors, like :code:`numpy.stack` or :code:`torch.stack`. Defaults to :code:`list`.
    :return: A new multivector with shape :code:`(len(mvs), *mvs[0].shape)`.
    """
    if not all(mv.shape == mvs[0].shape for mv in mvs[1:]):
        raise TypeError('All multivectors must have the same shape.')
    if not len({type(mv) for mv in mvs}) == 1:
        raise TypeError('All multivectors must have the same type.')
    if stack_func is None:
        stack_func = mvs[0].algebra.values_asarray
    keys = _union_keys(mvs)
    per_key = zip(*(_coefficients(mv, keys) for mv in mvs))

    def stack_after(vals, type_ndim):
        """ Stack `vals` such that the new dimension comes after the first `type_ndim` dimensions. """
        if not type_ndim:
            return stack_func(vals)
        return stack_func([stack_after([v[i] for v in vals], type_ndim - 1) for i in range(len(vals[0]))])

    type_ndim = len(mvs[0]._type_shape)
    return type(mvs[0]).fromkeysvalues(mvs[0].algebra, keys, stack_func([stack_after(vals, type_ndim) for vals in per_key]))
