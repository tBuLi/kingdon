""" Used by :meth:`Algebra.add_operator <kingdon.algebra.Algebra.add_operator>` to generate code without symbolic optimization. """
from typing import TYPE_CHECKING
from dataclasses import dataclass, field
from functools import cached_property, partialmethod
import re
from kingdon.multivector import Scalar, MultiVector, MultiVectorType
if TYPE_CHECKING:
    from kingdon.algebra import Algebra


def name_constant(algebra: "Algebra", value) -> str:
    """
    Store `value` in `algebra` under a new name and return the name,
    so generated code can look `value` up by it.
    """
    name = f'constant{len(algebra._numeric_internals)}'
    while name in algebra._numeric_internals:
        name += '_'
    algebra._numeric_internals[name] = algebra._symbolic_internals[name] = value
    return name


@dataclass(init=False)
class TapeRecorder:
    algebra: "Algebra"
    expr: str
    _keys: tuple = field(default_factory=tuple)
    mvtype: MultiVectorType = None  # Defaults to algebra.mvtype, see __new__.
    _shape: tuple = ()

    neg = __neg__ = MultiVector.neg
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

    def __new__(cls, algebra, expr, keys, mvtype=None, shape=()):
        obj = object.__new__(cls)
        obj.algebra = algebra
        obj.expr = expr
        obj._keys = keys
        obj.mvtype = mvtype if mvtype is not None else algebra.mvtype
        obj._shape = shape
        return obj

    @classmethod
    def fromname(cls, algebra, name, keys, mvtype=None, shape=()):
        return cls(algebra, name, keys, mvtype, shape=shape)

    @classmethod
    def from_constant(cls, algebra, value):
        if not isinstance(value, MultiVector):
            value = Scalar.fromkeysvalues(algebra, (0,), (value,), raw=True)
        return cls(algebra, name_constant(algebra, value.values()), value.keys(), type(value), shape=value.shape)

    @property
    def type_layout(self):
        return self.algebra._type_layouts.get(self.mvtype, {})

    grades = MultiVector.grades

    def keys(self):
        return self._keys

    @cached_property
    def type_number(self) -> int:
        return int(''.join('1' if i in self.keys() else '0' for i in reversed(self.algebra.canon2bin.values())), 2)

    def __len__(self):
        return self.shape[0] if len(self.shape) else 0

    @property
    def shape(self):
        """ Return the shape of the .values() attribute of this multivector. """
        return self._shape

    def __getattr__(self, basis_blade):
        if not re.match(r'^e[0-9a-fA-Z]*$', basis_blade):
            raise AttributeError(f'{self.__class__.__name__} object has no attribute or basis blade {basis_blade}')
        if basis_blade not in self.algebra.canon2bin:
            return self.__class__(
                algebra=self.algebra,
                expr="(0,)",
                mvtype=Scalar,
                keys=(0,),
                shape=self.shape,
            )
        try:
            idx = self.keys().index(self.algebra.canon2bin[basis_blade])
        except ValueError:
            return self.__class__(
                algebra=self.algebra,
                expr="(0,)",
                mvtype=Scalar,
                keys=(0,),
                shape=self.shape,
            )
        else:
            return self.__class__(
                algebra=self.algebra,
                expr=f"({self.expr}[{idx}],)",
                mvtype=Scalar,
                keys=(self.keys()[idx],),
                shape=self.shape,
            )

    def __getitem__(self, item):
        if not len(self.shape):
            raise IndexError(f'Cannot index a multivector with shape={self.shape}')
        elif item >= self.shape[0]:
            raise IndexError(f'Index {item} out of range for a multivector with shape={self.shape}')
        return self.__class__(
            algebra=self.algebra,
            expr=f"[coefficient[{item}] for coefficient in {self.expr}]",
            keys=self.keys(),
            mvtype=self.mvtype,
            shape=self.shape[1:],
        )

    def grade(self, *grades):
        if len(grades) == 1 and isinstance(grades[0], tuple):
            grades = grades[0]

        basis_blades = tuple(self.algebra.indices_for_grades(grades))
        indices_keys = [(idx, k) for idx, k in enumerate(self.keys()) if k in basis_blades]
        indices, keys = zip(*indices_keys) if indices_keys else ((), ())
        expr = f"[{self.expr}[idx] for idx in {indices}]"
        kvectors = self.algebra._kvectors
        return self.__class__(
            algebra=self.algebra,
            expr=expr,
            mvtype=kvectors[grades[0]] if len(grades) == 1 and grades[0] < len(kvectors) else MultiVector,
            keys=keys,
        )

    def __str__(self):
        return self.expr

    def unary_operator(self, operator: str):
        return getattr(self.algebra, operator)(self)

    def __pow__(self, power, modulo=None):
        if power == 0:
            return self.__class__(self.algebra, expr='(1,)', keys=(0,))

        if power < 0:
            return self.inv() ** -power
        if power == 1:
            return self

        half, odd = divmod(power, 2)
        res = (self ** half).square()
        return res * self if odd else res

    # Unary operators
    inv = partialmethod(unary_operator, operator='inv')
    reverse = __invert__ = partialmethod(unary_operator, operator='reverse')
    involute = partialmethod(unary_operator, operator='involute')
    conjugate = partialmethod(unary_operator, operator='conjugate')
    square = partialmethod(unary_operator, operator='square')
    sqrt = partialmethod(unary_operator, operator='sqrt')
    polarity = partialmethod(unary_operator, operator='polarity')
    unpolarity = partialmethod(unary_operator, operator='unpolarity')
    hodge = partialmethod(unary_operator, operator='hodge')
    unhodge = partialmethod(unary_operator, operator='unhodge')
    normsq = partialmethod(unary_operator, operator='normsq')
    outerexp = partialmethod(unary_operator, operator='outerexp')
    outersin = partialmethod(unary_operator, operator='outersin')
    outercos = partialmethod(unary_operator, operator='outercos')
    outertan = partialmethod(unary_operator, operator='outertan')

    def dual(self, kind='auto'):
        if kind == 'polarity' or kind == 'auto' and self.algebra.r == 0:
            return self.polarity()
        elif kind == 'hodge' or kind == 'auto' and self.algebra.r == 1:
            return self.hodge()
        elif kind == 'auto':
            raise ValueError('Cannot select a suitable dual in auto mode for this algebra.')
        else:
            raise ValueError(f'No dual found for kind={kind}.')

    def undual(self, kind='auto'):
        if kind == 'polarity' or kind == 'auto' and self.algebra.r == 0:
            return self.unpolarity()
        elif kind == 'hodge' or kind == 'auto' and self.algebra.r == 1:
            return self.unhodge()
        elif kind == 'auto':
            raise ValueError('Cannot select a suitable undual in auto mode for this algebra.')
        else:
            raise ValueError(f'No undual found for kind={kind}.')

    def norm(self):
        normsq = self.normsq()
        return normsq.sqrt()

    def normalized(self):
        """ Normalized version of this multivector. """
        return self / self.norm()
