""" The :class:`Algebra`, which holds the signature, basis and blades of a geometric algebra, and the operators acting on its multivectors. """
import inspect
import operator
import re
from itertools import product
from functools import partial, reduce, cached_property
from collections import ChainMap, Counter
from dataclasses import dataclass, field, fields, InitVar
from collections.abc import Mapping, Callable
from types import ModuleType, new_class
import warnings

import sympy

from kingdon.codegen import (
    do_compile_symbolic,
    do_compile,
)
import kingdon.operators as ops
from kingdon.derivative import DifferentialOperator
from kingdon.operator_dict import AlgebraError, GeometricFunction, OperatorDict, call_directly, compile_recorded, _evaluation_extensor, _geometric_function_of
from kingdon.taperecorder import TapeRecorder
from kingdon.polynomial import RationalPolynomial, elementary_function, cos, sin, sqrt, stumpff, atan2c
from kingdon.elementary_function import NAMESPACE, values_asarray
from kingdon.matrixreps import matrix_rep
from kingdon.multivector import (
    MultiVector, MultiVectorType,
    Scalar, Vector, Bivector, Trivector, Quadvector, Pentavector, Hexavector, Heptavector, Octovector, # k-vectors
    Bireflection, # compositions
    Direction, EVector, UPoint, Point, Translation,  # PGA Types.
)
from kingdon.codegen import resolve_layout, CompiledExpression, lambdify, returning_constants_by_name

operation_field = partial(field, default_factory=dict, init=False, repr=False, compare=False)

KVECTORS = [Scalar, Vector, Bivector, Trivector, Quadvector, Pentavector, Hexavector, Heptavector, Octovector]


class ElementaryFunctions(dict):
    """The elementary functions of an algebra, by name, for use inside
    geometric functions. Calling it registers one, as in
    alg.elementary('cos', lambda x: -alg.elementary.sin(x)) with one partial
    derivative for each variable argument, and
    attribute access looks one up, as in alg.elementary.cos.
    """
    def __call__(self, name: str, *partials: Callable) -> Callable:
        self[name] = elementary_function(name, *partials)
        return self[name]

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f'No elementary function {name} is registered.') from None


@dataclass
class Algebra:
    """
    A Geometric (Clifford) algebra with :code:`p` positive dimensions,
    :code:`q` negative dimensions, and :code:`r` null dimensions.

    The default settings of :code:`cse = simplify = True` usually strike a good balance between
    initiation times and subsequent code execution times.

    :param p:  number of positive dimensions.
    :param q:  number of negative dimensions.
    :param r:  number of null dimensions.
    :param signature: Optional signature of the algebra, e.g. [0, 1, 1] for 2DPGA.
        Mutually exclusive with `p`, `q`, `r`.
    :param start_index: Optionally set the start index of the dimensions. For PGA this defaults to `0`, otherwise `1`.
    :param basis: Custom basis order, e.g. `["e", "e1", "e2", "e0", "e20", "e01", "e12", "e012"]` for 2DPGA.
    :param cse: If :code:`True` (default), attempt Common Subexpression Elimination (CSE)
        on symbolically optimized expressions.
    :param full_layout: If :code:`True` (default is :code:`False`), every multivector carries the full layout of its
        type, so binary and unary operations are performed per type rather than per set of basis blades.
        This will still be more sparse than computing with a full multivector, but not as sparse as possible.
        It does however, vastly reduce the number of possible expressions that have to be symbolically optimized.
    :param graded: Deprecated alias for :code:`full_layout`, which raises a :class:`FutureWarning` when given.
    :param extra_types: multivector types to use in addition to the standard ones already provided by kingdon. See :ref:`multivector types <usage:Multivector Types>`.
    :param types: Complete list of multivector types to use. This will replace the standard ones. See :ref:`multivector types <usage:Multivector Types>`.
    :param simplify: If :code:`True` (default), we attempt to simplify as much as possible. Setting this to
        :code:`False` will reduce the number of calls to simplify. However, it seems that :code:`True` is still faster,
        because it keeps sympy expressions from growing too large, which makes both symbolic computations and
        printing into a python function slower.
    :param wrapper: A function that is always applied to the generated functions as a decorator. For example,
        using :code:`numba.njit` as a wrapper will ensure that all kingdon code is jitted using numba.
    :param values_asarray: How to collect multivector coefficients.
        Defaults to stacking them with the supplied array namespace,
        or :code:`list` without one.
    :param symbolcls: The symbol class used for symbolic multivectors. By default, this :class:`sympy.core.symbol.Symbol`.
    :param codegen_symbolcls: The symbol class used during codegen. By default, this is our own fast
        :class:`~kingdon.polynomial.RationalPolynomial` class.
    :param lambdifier: The function that turns the symbolic expressions of an operation into a python function.
        Defaults to :func:`~kingdon.codegen.lambdify`; provide your own to take over code generation entirely.
    :param namespace: An array library or a mapping of names to runtime
        implementations of :ref:`elementary functions <geom_funcs:Elementary functions>`.
        Supplied names override Kingdon's defaults.
    :param simp_func: This function is applied as a filter function to every multivector coefficient.
    :param pretty_blade: character to use for basis blades when pretty printing to string. Default is 𝐞.
    :param large: if true this is considered a large algebra. This means various cashing options are removed to save
        memory, and codegen is replaced by direct computation since codegen is very resource intensive for big
        expressions. By default, algebras of :math:`d > 6` are considered large, but the user can override this setting
        because also in large algebras it is still true that the generated code will perform order(s) of magnitude
        better than direct computation. A large algebra has no multivector types: every multivector is a
        :class:`~kingdon.multivector.MultiVector`, and :code:`types`, :code:`extra_types` and :code:`full_layout`
        are therefore not available.
    """
    p: int = field(default=0, repr=False, compare=False)
    q: int = field(default=0, repr=False, compare=False)
    r: int = field(default=0, repr=False, compare=False)
    d: int = field(init=False, repr=False, compare=False)  # Total number of dimensions
    signature: list[int] = field(default=None)
    start_index: int = field(default=None, repr=False, compare=False)
    basis: list[str] = field(default_factory=list)

    # Clever dictionaries that cache previously symbolically optimized lambda functions between elements.
    gp: GeometricFunction = operation_field(metadata={'codegen': ops.gp,})  # geometric product
    square: GeometricFunction = operation_field(metadata={'codegen': ops.square})
    sw: GeometricFunction = operation_field(metadata={'codegen': ops.sw})  # conjugation
    cp: GeometricFunction = operation_field(metadata={'codegen': ops.cp,})  # commutator product
    acp: GeometricFunction = operation_field(metadata={'codegen': ops.acp,})  # anti-commutator product
    ip: GeometricFunction = operation_field(metadata={'codegen': ops.ip,})  # inner product
    sp: GeometricFunction = operation_field(metadata={'codegen': ops.sp,})  # Scalar product
    lc: GeometricFunction = operation_field(metadata={'codegen': ops.lc,})  # left-contraction
    rc: GeometricFunction = operation_field(metadata={'codegen': ops.rc,})  # right-contraction
    op: GeometricFunction = operation_field(metadata={'codegen': ops.op,})  # exterior product
    rp: GeometricFunction = operation_field(metadata={'codegen': ops.rp,})  # regressive product
    proj: GeometricFunction = operation_field(metadata={'codegen': ops.proj})  # projection
    add: GeometricFunction = operation_field(metadata={'codegen': ops.add})  # add
    sub: GeometricFunction = operation_field(metadata={'codegen': ops.sub})  # sub
    div: GeometricFunction = operation_field(metadata={'codegen': ops.div})  # division
    # Unary operators
    inv: GeometricFunction = operation_field(metadata={'codegen': ops.inv})  # inverse
    neg: GeometricFunction = operation_field(metadata={'codegen': ops.neg})  # negate
    reverse: GeometricFunction = operation_field(metadata={'codegen': ops.reverse})  # reverse
    involute: GeometricFunction = operation_field(metadata={'codegen': ops.involute})  # grade involution
    conjugate: GeometricFunction = operation_field(metadata={'codegen': ops.conjugate})  # clifford conjugate
    sqrt: GeometricFunction = operation_field(metadata={'codegen': ops.sqrt})  # Square root
    polarity: GeometricFunction = operation_field(metadata={'codegen': ops.polarity})
    unpolarity: GeometricFunction = operation_field(metadata={'codegen': ops.unpolarity})
    hodge: GeometricFunction = operation_field(metadata={'codegen': ops.hodge})
    unhodge: GeometricFunction = operation_field(metadata={'codegen': ops.unhodge})
    normsq: GeometricFunction = operation_field(metadata={'codegen': ops.normsq})  # norm squared
    outerexp: GeometricFunction = operation_field(metadata={'codegen': ops.outerexp})
    outersin: GeometricFunction = operation_field(metadata={'codegen': ops.outersin})
    outercos: GeometricFunction = operation_field(metadata={'codegen': ops.outercos})
    outertan: GeometricFunction = operation_field(metadata={'codegen': ops.outertan})
    registry: dict = field(default_factory=dict, repr=False, compare=False)  # Dict of all operators, which are geometric functions. Should be extended using Algebra.add_operator
    namespace: Mapping | ModuleType | None = field(default=None, repr=False, compare=False)
    elementary: ElementaryFunctions = field(init=False, repr=False, compare=False)  # The elementary functions for use inside geometric functions, see __post_init__.
    # The names generated code sees when it runs on coefficients, and during the symbolic pass of another geometric function, see :meth:`_define`.
    _runtime_names: ChainMap = field(init=False, repr=False, compare=False)
    _codegen_names: ChainMap = field(init=False, repr=False, compare=False)
    _evaluation_extensors: dict = field(default_factory=dict, init=False, repr=False, compare=False)  # The evaluation extensors, one per output and input types, see :meth:`_evaluation_extensor`.

    # Mappings from binary to canonical reps. e.g. 0b01 = 1 <-> 'e1', 0b11 = 3 <-> 'e12'.
    canon2bin: dict = field(init=False, repr=False, compare=False)
    bin2canon: dict = field(init=False, repr=False, compare=False)

    # Options for the algebra
    cse: bool = field(default=True, repr=False, compare=False)  # Common Subexpression Elimination (CSE)
    full_layout: bool = field(default=False, repr=False)  # If true, every mv carries the full layout of its type.
    graded: InitVar[bool | None] = None  # Deprecated alias for full_layout.
    pretty_blade: str = field(default='𝐞', repr=False, compare=False)
    pretty_digits: dict = field(default_factory=dict, init=False, repr=False, compare=False)  # TODO: this can be defined outside Algebra
    large: bool = field(default=None, repr=False, compare=False)
    extra_types: InitVar[list | None] = None
    types: list = field(default_factory=list, repr=False, compare=False)
    _type_layouts: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _type_shape_siblings: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    mvtype: MultiVectorType = field(default=MultiVector, init=False, repr=False, compare=False)  # Multivector baseclass

    # Codegen & call customization.
    symbolcls: object = field(default=None, repr=False, compare=False)
    # The symbol class used in codegen. By default, use our own fast RationalPolynomial class.
    codegen_symbolcls: object = field(default=RationalPolynomial.fromname, repr=False, compare=False)
    # The function used to generate the code. Defaults to kingdon.codegen.lambdify, see __post_init__.
    lambdifier: Callable = field(default=None, repr=False, compare=False)
    # Wrapper function applied to the codegen generated functions.
    wrapper: Callable = field(default=None, repr=False, compare=False)
    # Constructor to be called on the values upon mv creation.
    values_asarray: Callable | None = field(default=None, repr=False, compare=False)

    # This simplify func is applied to every component after a symbolic expression is called, to simplify and filter by.
    simp_func: Callable = field(default=lambda v: v if not isinstance(v, sympy.Expr) else sympy.simplify(sympy.expand(v)), repr=False, compare=False)

    signs: dict = field(init=False, repr=False, compare=False)
    blades: "BladeDict" = field(init=False, repr=False, compare=False)
    pss: object = field(init=False, repr=False, compare=False)

    def __post_init__(self, graded, extra_types):
        if graded is not None:
            warnings.warn("The graded argument has been renamed to full_layout.", FutureWarning, stacklevel=2)
            self.full_layout = graded

        overrides = self.namespace
        if overrides is not None and not isinstance(overrides, Mapping):
            overrides = {name: value for name, value in vars(overrides).items() if not name.startswith('_')}
        self.namespace = {**NAMESPACE, **(overrides or {})}
        if self.values_asarray is None:
            self.values_asarray = partial(values_asarray, xp=self.namespace) if 'stack' in self.namespace else (overrides or {}).get('asarray', list)
        self.elementary = ElementaryFunctions(cos=cos, sin=sin, sqrt=sqrt, stumpff=stumpff, atan2c=atan2c)
        self._runtime_names, self._codegen_names = ChainMap({}, self.namespace), ChainMap({}, self.elementary)
        if self.lambdifier is None:
            self.lambdifier = partial(lambdify, namespace=self._runtime_names)

        if self.signature is not None:
            counts = Counter(self.signature)
            self.p, self.q, self.r = counts[1], counts[-1], counts[0]
            if self.p + self.q + self.r != len(self.signature):
                raise TypeError('Unsupported signature.')
        else:
            if self.r == 1:  # PGA, so put r first.
                self.signature = [0] * self.r + [1] * self.p + [-1] * self.q
            else:
                self.signature = [1] * self.p + [-1] * self.q + [0] * self.r

        if self.start_index is None:
            self.start_index = 0 if self.r == 1 else 1

        self.d = self.p + self.q + self.r

        if self.d + self.start_index <= 10:
            self.pretty_digits = {'0': '₀', '1': '₁', '2': '₂', '3': '₃', '4': '₄', '5': '₅', '6': '₆', '7': '₇', '8': '₈', '9': '₉',}
        else:
            # Use superscript above 10 because that is almost the entire alphabet.
            self.pretty_digits = {
                '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
                '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
                'A': 'ᴬ', 'B': 'ᴮ', 'C': 'ᶜ', 'D': 'ᴰ', 'E': 'ᴱ',
                'F': 'ᶠ', 'G': 'ᴳ', 'H': 'ᴴ', 'I': 'ᴵ', 'J': 'ᴶ',
                'K': 'ᴷ', 'L': 'ᴸ', 'M': 'ᴹ', 'N': 'ᴺ', 'O': 'ᴼ',
                'P': 'ᴾ', 'R': 'ᴿ', 'Q': 'Q', 'S': 'ˢ', 'T': 'ᵀ', 'U': 'ᵁ',
                'V': 'ⱽ', 'W': 'ᵂ', 'X': 'ˣ', 'Y': 'ʸ', 'Z': 'ᶻ'
            }

        # Setup mapping from binary to canonical string rep and vise versa
        if self.basis:
            assert len(self.basis) == len(self)
            assert self.basis == sorted(self.basis, key=len)  # The basis has to be ordered by grade.
            assert all(eJ[0] == 'e' for eJ in self.basis)
            vecs = [eJ[1:] for eJ in self.basis if len(eJ) == 2]
            self.start_index = int(min(vecs))
            vec2bin = {vec: 2 ** j for j, vec in enumerate(vecs)}
            self.canon2bin = {eJ: reduce(operator.xor, (vec2bin[v] for v in eJ[1:]), 0)
                              for eJ in self.basis}
            self.bin2canon = {J: eJ for eJ, J in sorted(self.canon2bin.items(), key=lambda x: x[1])}
        else:
            digits = list(self.pretty_digits)
            self.bin2canon = {
                eJ: 'e' + ''.join(digits[ei + self.start_index] for ei in range(self.d) if eJ & 2**ei)
                for eJ in range(2 ** self.d)
            }
            self.canon2bin = dict(sorted({c: b for b, c in self.bin2canon.items()}.items(), key=lambda x: (len(x[0]), x[0])))

        self.signs = DefaultKeyDict(self._compute_sign)

        if self.large is None:
            self.large = self.d > 6

        # A large algebra does direct computation instead of codegen.
        code_generator = {'code_generator': call_directly} if self.large else {}
        self.registry = {}
        for f in fields(self):
            if 'codegen' in f.metadata:
                op_dict = OperatorDict(name=f.name, algebra=self, codegen=f.metadata['codegen'], **code_generator)
                op = GeometricFunction(op_dict)
                self.registry[f.name] = op
                setattr(self, f.name, op)

        self._kvectors = []
        if self.large:
            if self.types or extra_types or self.full_layout:
                raise TypeError('A large algebra has no multivector types, so `types`, `extra_types` and '
                                '`full_layout` require `large=False`.')
            for k, cls in enumerate(KVECTORS[:self.d + 1]):
                name = cls.__name__.lower()
                setattr(self, name, partial(self.mvtype, self, grades=(k,)))
                setattr(self, f'pseudo{name}', partial(self.mvtype, self, grades=(self.d - k,)))
        else:
            if not self.types:
                self._kvectors = KVECTORS[:self.d+1]
                self.types = [*self._kvectors]
                if self.d >= 2: self.types.extend([Bireflection])
                if extra_types: self.types.extend(extra_types)
            # Dynamically generate classes for types if they are not already.
            self.types = [new_class(t['name'], (self.mvtype[t.get('shape', ())],), exec_body=lambda ns, t=t: ns.update(layout=t['layout'])) if isinstance(t, dict) else t
                          for t in self.types]
            self._type_layouts = {cls: layout for cls in self.types
                                  if (layout := self._bind_layout(cls, name='x'))}  # an empty layout matches an empty result at zero cost in resolve_layout, and would beat every other type.
            siblings = {cls: [c for c, L in self._type_layouts.items() if L == layout] for cls, layout in self._type_layouts.items()}
            self._type_shape_siblings = {cls: sibs for cls, sibs in siblings.items() if any(c._type_shape for c in sibs)}

            # Add mv constructors to the algebra
            for cls in self._type_layouts: setattr(self, cls.__name__.lower(), partial(cls, self))
            for k, cls in enumerate(self._kvectors):
                if self.d - k < len(self._kvectors):
                    setattr(self, f"pseudo{cls.__name__.lower()}", partial(self._kvectors[self.d - k], self))

        # Blades are not precomputed for large algebras, except for basis vectors.
        self.blades = BladeDict(algebra=self, lazy=self.large)
        self.pss = self.blades[self.bin2canon[2 ** self.d - 1]]

    @classmethod
    def fromname(cls, name: str, extra_types=None, **kwargs):
        """
        Initialize a well known algebra by its name. Options are 2DPGA, 3DPGA, and STAP.
        This uses sensible ordering of the basis vectors in the basis blades to avoid minus superfluous signs.
        """
        extra_pga_types = [] if kwargs.get('large') else [Direction, EVector, UPoint, Point, Translation]
        if extra_types: extra_pga_types.extend(extra_types)
        if name == '2DPGA':
            basis = ["e", "e1", "e2", "e0", "e20", "e01", "e12", "e012"]
            return cls(2, 0, 1, basis=basis, extra_types=extra_pga_types, **kwargs)
        elif name == '3DPGA':
            basis = ["e", "e1", "e2", "e3", "e0",
                     "e01", "e02", "e03", "e12", "e31", "e23",
                     "e032", "e013", "e021", "e123", "e0123"]
            return cls(3, 0, 1, basis=basis, extra_types=extra_pga_types, **kwargs)
        elif name == 'STAP':
            basis = ["e", "e0", "e1", "e2", "e3", "e4",
                     "e01", "e02", "e03", "e40", "e12", "e31", "e23", "e41", "e42", "e43",
                     "e234", "e314", "e124", "e123", "e014", "e024", "e034", "e032", "e013", "e021",
                     "e0324", "e0134", "e0214", "e0123", "e1234", "e01234"]
            return cls(3, 1, 1, basis=basis, extra_types=extra_pga_types, **kwargs)
        else:
            raise ValueError("No algebra by this name is known.")

    def __len__(self):
        return 2 ** self.d

    def indices_for_grade(self, grade: int):
        """
        Function that returns a generator for all the indices for a given grade. E.g. in 2D VGA, this returns

        .. code-block ::

            >>> alg = Algebra(2)
            >>> tuple(alg.indices_for_grade(1))
            (1, 2)

        The indices are returned in the same order as the basis blades.
        """
        return (k for k in self.canon2bin.values() if k.bit_count() == grade)

    def indices_for_grades(self, grades: tuple[int, ...]):
        """
        Function that returns a generator for all the indices from a sequence of grades.
        E.g. in 2D VGA, this returns

        .. code-block ::

            >>> alg = Algebra(2)
            >>> tuple(alg.indices_for_grades((1, 2)))
            (1, 2, 3)

        The indices are returned in the same order as the basis blades.
        """
        grades = tuple(sorted(grades))
        return (k for k in self.canon2bin.values() if k.bit_count() in grades)

    @cached_property
    def matrix_basis(self):
        return matrix_rep(self.p, self.q, self.r, signature=self.signature)

    @cached_property
    def frame(self) -> list:
        r"""
        The set of orthogonal basis vectors, :math:`\{ e_i \}`. Note that for a frame linear independence suffices,
        but we already have orthogonal basis vectors so why not use those?
        """
        return [self.blades[self.bin2canon[2**j]] for j in range(self.d)]

    @cached_property
    def reciprocal_frame(self) -> list:
        r"""
        The reciprocal frame is a set of vectors :math:`\{ e^i \}` that satisfies
        :math:`e^i \cdot e_j = \delta^i_j` with the frame vectors :math:`\{ e_i \}`.
        """
        return [v.inv() for v in self.frame]

    def derivative(self, *arguments) -> DifferentialOperator:
        """
        The derivative with respect to one open argument of a geometric
        function. Pass a multivector type in the position of that
        argument, :code:`None` in the positions before it. The type sets
        the derivative: :code:`Vector` gives the vector derivative,
        :code:`Scalar` the ordinary derivative, and any other type the
        multivector derivative :math:`\\sum_K e^K \\partial_K` over its
        blades. Blades without an inverse, those of a degenerate metric,
        have no reciprocal and are not differentiated along.

        The result is a :class:`~kingdon.derivative.DifferentialOperator`,
        which acts on a geometric function by a bilinear product::

            >>> alg = Algebra(3)
            >>> @alg.geometric_function
            ... def square(x: Vector):
            ...     return x * x
            >>> x, a = alg.vector(name='x'), alg.vector(name='a')
            >>> d = alg.derivative(Vector)
            >>> print((d * square)(x))
            (2*x1) 𝐞₁ + (2*x2) 𝐞₂ + (2*x3) 𝐞₃
            >>> print(((a | d) * square)(x))  # directional derivative
            (2*a1*x1 + 2*a2*x2 + 2*a3*x3)

        A scalar derivative differentiates a curve::

            >>> @alg.geometric_function
            ... def curve(t: Scalar):
            ...     return t * t * alg.blades.e1
            >>> print((alg.derivative(Scalar) * curve)(3))
            6 𝐞₁

        To differentiate a later argument, select it by position::

            >>> @alg.geometric_function
            ... def product(x: Vector, y: Vector):
            ...     return x * y
            >>> print((alg.derivative(None, Vector) * product)(x, a))
            (-x1) 𝐞₁ + (-x2) 𝐞₂ + (-x3) 𝐞₃

        Passing a value instead of a type differentiates its type and
        evaluates at that value::

            >>> print(alg.derivative(x) * square)
            (2*x1) 𝐞₁ + (2*x2) 𝐞₂ + (2*x3) 𝐞₃
        """
        selected = [(i, arg) for i, arg in enumerate(arguments) if arg is not None]
        if len(selected) != 1:
            raise TypeError('Select one argument to differentiate.')
        (position, argument), = selected
        value = argument if isinstance(argument, (MultiVector, TapeRecorder)) else None
        if value is not None:
            if value.algebra != self:
                raise AlgebraError('The derivative and its argument belong to different algebras.')
            argument = value.mvtype if isinstance(value, TapeRecorder) else type(value)
        if not isinstance(argument, MultiVectorType):
            raise TypeError('The selected derivative argument must be a multivector or a multivector type.')
        return DifferentialOperator(self._derivative(argument), (position,), value)

    @cached_property
    def _derivative(self) -> GeometricFunction:
        """ The function of a derivative: its placeholder, which a type hint selects the blades of. """
        return _geometric_function_of(self, '∂', lambda v: v, [self.mvtype])

    def _compute_sign(self, bin_pair: tuple[int, int]):
        """ Computes the sign between two basis blades in binary rep. """
        I, J = bin_pair
        eI, eJ = self.bin2canon[I], self.bin2canon[J]
        # Compute the number of swaps of orthogonal vectors needed to order the basis vectors.
        swaps, _prod, eliminated = _swap_blades(eI[1:], eJ[1:], self.bin2canon[I ^ J][1:])

        # Remove even powers of basis-vectors.
        sign = -1 if swaps % 2 else 1
        for key in eliminated:
            sign *= self.signature[int(key, base=len(self.pretty_digits)) - self.start_index]
        return sign

    @cached_property
    def cayley(self):
        """ Cayley table of the algebra. """
        cayley = {}
        for (eI, I), (eJ, J) in product(self.canon2bin.items(), repeat=2):
            if sign := self.signs[I, J]:
                sign = '-' if sign == -1 else ''
                cayley[eI, eJ] = f'{sign}{self.bin2canon[I ^ J]}'
            else:
                cayley[eI, eJ] = '0'
        return cayley

    def _define(self, name: str, runtime, codegen) -> str:
        """
        Make `runtime` the value of `name` in generated code that runs
        on coefficients, of any type, and `codegen` its value during the
        symbolic pass of another geometric function, and return the
        name used. If `name` already means something else, a number is
        appended to it. Defining the same `runtime` under the same
        `name` again returns that name, so recording a geometric
        function twice does not store it twice. This is the internal
        interface through which other kingdon modules add names.
        """
        new, i = name, len(self._runtime_names.maps[0])
        while self._runtime_names.setdefault(new, runtime) is not runtime:
            new, i = f'{name}{i}', i + 1
        self._codegen_names[new] = codegen
        return new

    def _evaluation_extensor(self, output: type, inputs: tuple[type]) -> GeometricFunction:
        """
        The evaluation extensor for kernels of the :code:`output` type
        on multivectors of the :code:`inputs` types, behind calling a
        multivector. There is one per types, so kernels share its code.
        """
        if (output, inputs) not in self._evaluation_extensors:
            self._evaluation_extensors[output, inputs] = _evaluation_extensor(self, output, inputs)
        return self._evaluation_extensors[output, inputs]

    def register(self, expr=None, /, *, name=None, symbolic=False):
        """
        Register a function with the algebra to optimize its execution times. Deprecated in favor of :meth:`~kingdon.algebra.Algebra.add_operator`.
        """
        warnings.warn("Use @alg.add_operator instead of @alg.register", FutureWarning)
        return self.add_operator(expr, name=name, symbolic=symbolic)

    def add_operator(self, expr=None, /, **kwargs):
        """
        Create a geometric function from :code:`expr` with
        :meth:`geometric_function` and its :code:`kwargs`, and add it to the
        algebra's operator registry under its name.
        """
        def wrap(expr):
            function = self.geometric_function(expr, **kwargs)
            self.registry[function.operator_dict.name] = function
            return function

        return wrap if expr is None else wrap(expr)

    def geometric_function(self, expr=None, /, *, name=None, symbolic=False, codegen_symbolcls=None, lambdifier=None, wrapper=None, values_asarray=None, **lambdifier_kwargs):
        """
        Create a geometric function, compiled to optimize its execution times.
        The function must accept multivectors as input arguments and is assumed to either
        return a single multivector or to :code:`set` one of the input multivectors.

        Examples:

        .. code-block ::

            @alg.geometric_function(symbolic=True)
            def proj(a, b):
                return (a | b) / b

            @alg.geometric_function(symbolic=True)
            def proj_allocated(a, b, c):
                c.set((a | b) / b)

            @alg.geometric_function(symbolic=True)
            def proj(mvs: MultiVector[2]):
                a, b = mvs
                return (a | b) / b

        The examples above show three different ways to compile a function.
        Firstly and most straightforwardly, simply decorate a function that takes MultiVectors as input and a single MultiVector as output.
        Secondly, rather than returning a MultiVector, one can modify one existing MultiVector in place using the `set` method.
        This is useful in combination with e.g. pre-allocated memory like is sometimes the case with PyTorch tensors.
        Thirdly, using the type annotation `MultiVector[N]` we can signal to compile that the function takes a multivector of shape (:, N).

        With default settings (symbolic=False), the decorator will ensure that every GA unary or binary
        operator is replaced by the code compiled for it, and produces
        much more performant code.
        However, when `symbolic=True` the expression is symbolically optimized before being compiled.
        This typically results in even more performant code, at the expense of extra cost for the first execution.

        :param expr: Python function of a valid kingdon GA expression.
        :param name: (optional) name by which the function will be known to the algebra.
            By default, this is the `expr.__name__`.
        :param symbolic: (optional) If true, the expression is symbolically optimized.
            By default this is False, given the cost of optimizing large expressions.
        :param codegen_symbolcls: (optional) The class to use for symbolic multivectors.
            By default the codegen_symbolcls from Algebra is used.
        :param lambdifier: (optional) The function that turns the symbolic expressions into a python function.
            By default the lambdifier from Algebra is used.
        :param wrapper: (optional) The wrapper function used to wrap the compiled function.
            By default the wrapper from Algebra is used.
        :param values_asarray: (optional) The values_asarray function used to cast the values to the correct array type.
            By default values_asarray from Algebra is used.
        :param lambdifier_kwargs: Any remaining keyword arguments are passed on to the `lambdifier`.
            For the default :func:`~kingdon.codegen.lambdify` these are :code:`printer` and
            :code:`func_printer`, the sympy style printers used to print the expressions.
        """
        inspect.signature(lambdifier or self.lambdifier).bind_partial(**lambdifier_kwargs)

        def wrap(expr):
            op_name = expr.__name__ if name is None else name
            codegen = returning_constants_by_name(self, expr)

            if not symbolic:
                if self.large:
                    raise TypeError('A large algebra has no compiled operators to record, use `symbolic=True`.')
                function = GeometricFunction(OperatorDict(op_name, codegen=codegen, algebra=self, wrapper=wrapper, values_asarray=values_asarray, code_generator=compile_recorded))
            else:
                function = GeometricFunction(OperatorDict(
                    op_name, codegen=codegen, algebra=self,
                    codegen_symbolcls=codegen_symbolcls or self.codegen_symbolcls,
                    lambdifier=lambdifier, wrapper=wrapper, values_asarray=values_asarray, lambdifier_kwargs=lambdifier_kwargs))
            return function

        return wrap if expr is None else wrap(expr)

    def compile(self, expr=None, /, *mvs, symbolic=True, lambdifier=None, wrapper=None, values_asarray=None, **lambdifier_kwargs) -> CompiledExpression:
        """
        Compile a GA :code:`expr` with specific symbolic multivectors.
        For typical use cases you'll probably want to use :code:`Algebra.add_operator` instead, since that does not require you
        to provide the symbolical multivectors yourself, and it caches the resulting compiled functions so you don't have to track them yourself.
        However, the finer level of control of :code:`compile` is extremely powerful in certain use cases.
        For example, consider that we need to repeatedly rotate the unit vectors of our algebra in order to compute the evolution of the frame vectors::

            def rotate_blade(R, blade):
                return R >> blade

            alg = Algebra(3)
            R = alg.bireflection(...)  # Either a symbolic or a numeric rotation
            e1 = alg.vector(e1=1)
            e1_prime = rotate_blade(R, e1)

        By inspecting the code generated in :code:`alg.sw[R, e1].func` or by looking at its docstring
        :code:`alg.sw[R, e1].func.__doc__`, we find that the generated code uses 14 muls and 5 adds.
        (Mind you that the built-in :code:`sw` operator already benefits from CSE; without it the same
        expression needs 18 muls and 7 adds.)
        However :code:`Algebra.add_operator` can never use the runtime values of the multivector coefficients,
        whereas we know that we only want to rotate unit vectors.
        So we can use :code:`Algebra.compile` to generate an even more specialized function::

            rotation = alg.bireflection(name='R', symbolcls=alg.codegen_symbolcls)
            e1 = alg.vector(e1=1)
            rotate_e1 = alg.compile(rotate_blade, rotation, e1)  # compile the function for these specific mvs.
            e1_prime = rotate_e1(R, e1)

        If we look at :code:`rotate_e1` we find that it has only 9 muls and 5 adds!
        Compiling common operations involving constant multivectors such as frames can therefore be highly beneficial.

        Beware that :code:`rotate_e1` should not be used on non-unit vectors, so the onus falls on you to enure you only call it with appropriate vectors.

        :param expr: Python function of a valid kingdon GA expression.
        :param mvs: The symbolic multivectors to compile `expr` for.
        :param symbolic: (optional) If true (default), the expression is symbolically optimized.
        :param lambdifier: (optional) The function that turns the symbolic expressions into a python function.
            By default the lambdifier from Algebra is used.
        :param wrapper: (optional) The wrapper function used to wrap the compiled function.
            By default the wrapper from Algebra is used.
        :param values_asarray: (optional) The values_asarray function used to cast the values to the correct array type.
            By default values_asarray from Algebra is used.
        :param lambdifier_kwargs: Any remaining keyword arguments are passed on to the `lambdifier`.
            For the default :func:`~kingdon.codegen.lambdify` these are :code:`printer` and
            :code:`func_printer`, the sympy style printers used to print the expressions.
        :return: Instance of :class:`~kingdon.codegen.CompiledExpression`.
        """
        wrapper = wrapper or self.wrapper
        lambdifier = lambdifier or self.lambdifier
        values_asarray = values_asarray or self.values_asarray
        if symbolic:
            compiled_expr = do_compile_symbolic(expr, *mvs, lambdifier=lambdifier, wrapper=wrapper, values_asarray=values_asarray, lambdifier_kwargs=lambdifier_kwargs)
        else:
            compiled_expr = do_compile(expr, *mvs, wrapper=wrapper, values_asarray=values_asarray)
        return compiled_expr

    def multivector(self, *args, **kwargs) -> MultiVector:
        """ Create a new :class:`~kingdon.multivector.MultiVector`. """
        return self.mvtype(self, *args, **kwargs)

    def evenmv(self, *args, **kwargs) -> MultiVector:
        """ Create a new :class:`~kingdon.multivector.MultiVector` in the even subalgebra. """
        grades = tuple(filter(lambda x: x % 2 == 0, range(self.d + 1)))
        return self.mvtype(self, *args, grades=grades, **kwargs)

    def oddmv(self, *args, **kwargs) -> MultiVector:
        """
        Create a new :class:`~kingdon.multivector.MultiVector` of odd grades.
        """
        grades = tuple(filter(lambda x: x % 2 == 1, range(self.d + 1)))
        return self.mvtype(self, *args, grades=grades, **kwargs)

    def purevector(self, *args, grade, **kwargs) -> MultiVector:
        """
        Create a new k-vector of the desired grade.

        :param grade: Grade of the multivector to create.
        """
        if grade >= len(self._kvectors):
            return self.mvtype(self, *args, grades=(grade,), **kwargs)
        return self._kvectors[grade](self, *args, **kwargs)

    def graph(self, *subjects, graph_widget=None, **options):
        """
        The graph function outputs :code:`ganja.js` renders and is meant
        for use in jupyter notebooks. The syntax of the graph function will feel
        familiar to users of :code:`ganja.js`: all position arguments are considered
        as subjects to graph, while all keyword arguments are interpreted as options
        to :code:`ganja.js`'s :code:`Algebra.graph` method.

        Example usage:

        .. code-block ::

            alg.graph(
                0xD0FFE1, [A,B,C],
                0x224488, A, "A", B, "B", C, "C",
                lineWidth=3, grid=1, labels=1
            )

        Will create

        .. image :: /_static/graph_triangle.png
            :scale: 50%
            :align: center

        If a function is given to :code:`Algebra.graph` then it is called without arguments:

        .. code-block ::

            def graph_func():
                return [
                    0xD0FFE1, [A,B,C],
                    0x224488, A, "A", B, "B", C, "C"
                ]

            alg.graph(
                graph_func,
                lineWidth=3, grid=1, labels=1
            )

        This can be used to make animations in a manner identical to :code:`ganja.js` by making
        :code:`graph_func` depend on time and setting :code:`animate=True`.

        .. rubric:: Subjects

        The following types are accepted as positional arguments:

        - :class:`~kingdon.multivector.MultiVector`: rendered according to its grade and the
          algebra's signature, e.g. as a point, line, plane, circle, sphere, etc.
          A multivector with array-valued coefficients (e.g. :code:`numpy` arrays) is unpacked
          into the individual multivectors it represents, see :ref:`usage:Meshes and point clouds`.
        - :code:`int`: a hexadecimal color such as :code:`0x224488`, which sets the color of all
          subsequent subjects until the next color.
        - :code:`str`: a label, drawn at the position of the last drawn subject. Strings starting
          with :code:`"<"` are inserted verbatim as SVG, strings enclosed in :code:`$` are typeset
          as TeX (when a TeX renderer is loaded on the page), and strings starting with :code:`"_"` are not drawn but
          do advance the text cursor.
        - :code:`list` or :code:`tuple`: two multivectors are drawn as a line segment, three or more
          as a filled polygon. Lists may be nested, and may contain any of the types above.
        - :code:`Callable`: called without arguments, and the result is graphed. A single callable
          returning a list of subjects is typically used for animations; callables
          nested deeper in the input are re-evaluated in the same way.

        Multivectors passed directly as positional arguments (i.e. not nested inside a list) may be
        draggable: dragging them in the canvas writes the new coefficients back into the Python
        object in-place. In PGA only points (grade :math:`d-1`) are draggable, in conformal
        algebras (:code:`conformal=True`) only grade 1 elements are draggable. Shaped multivectors
        are never draggable.

        .. rubric:: Meshes and point clouds

        A multivector of shape :code:`(N, ...)` is spliced into the list of subjects instead of
        being drawn as a single element, so a mesh or point cloud is a single subject rather than
        thousands. Just like a python list, the trailing axis decides what is drawn: shape
        :code:`(N,)` gives :math:`N` separate elements (a point cloud), :code:`(N, 2)` gives
        :math:`N` line segments (edges), and :code:`(N, 3)` gives :math:`N` filled triangles (faces).
        Given a :code:`vertices` array of shape :math:`(N, 3)` and an integer :code:`faces` array
        of shape :math:`(M, 3)` indexing into it:

        .. code-block ::

            v = alg.upoint(vertices.T).dual()  # Point[(N,)]
            triangles = v[faces]               # Point[(M, 3)]
            alg.graph(0xEE8888, triangles, 0x000000, v, pointRadius=0.2)

        Build the points as :code:`upoint(...).dual()` rather than :code:`point(vertices.T)`: the
        positional values of a type are its free coefficients in layout order, which for a
        :class:`~kingdon.multivector.Point` in :code:`Algebra(3, 0, 1)` is :math:`(-z, y, -x)`, not
        :math:`(x, y, z)`. Note also that :code:`ganja.js` only renders the lexicographical basis,
        so use :code:`Algebra(3, 0, 1, extra_types=[...])` and not :code:`Algebra.fromname('3DPGA')`.

        .. rubric:: Options

        All keyword arguments are passed on to :code:`ganja.js`'s :code:`Algebra.graph` directly,
        with the exception of :code:`camera`, :code:`up`, :code:`width`, :code:`height` and :code:`style`,
        which are (also) interpreted by :code:`kingdon`.
        As such, :code:`kingdon` automatically inherits all the options from :code:`ganja.js`.
        The most useful ones are mentioned in the list below.

        :param `*subjects`: The subjects to be graphed, see above.
        :param camera: A motor which places the camera at the desired viewpoint. Defaults to the
            identity motor.
        :param width: CSS width of the canvas, e.g. :code:`'600px'` or :code:`'100%'`.
            Defaults to :code:`'min( 100%, 1024px )'`.
        :param height: CSS height of the canvas, e.g. :code:`'400px'`. Defaults to :code:`'auto'`,
            in which case the aspect ratio of 16 / 6 determines the height.
        :param style: Dictionary of additional CSS properties (camelCased, as in JS) applied to the
            canvas, e.g. :code:`{'background': 'black', 'aspectRatio': '1 / 1'}`.
        :param animate: If truthy, the scene is redrawn every frame and all callables are
            re-evaluated, which is what drives animations. Defaults to :code:`False`, in which case
            the scene is only redrawn when a subject changes or the user interacts with it.
        :param grid: Draw a grid.
        :param labels: Label the grid lines.
        :param gridSize: Size of the grid in world units.
        :param gridFontSize: Scale of the grid labels.
        :param scale: Zoom level of the scene (2D/SVG rendering), default 1.
        :param lineWidth: Line width multiplier.
        :param pointRadius: Point radius multiplier.
        :param fontSize: Label size multiplier.
        :param conformal: Use the conformal renderer, needed for CGA.
        :param up: The 'up' (:math:`C`) function, a callable taking Euclidean coordinates and
            returning the corresponding element of the (larger) embedding space. Providing an `up` function
            invokes ganja's OPNS renderer, which can render any algebra, e.g. CGA, 2D CSGA, 3D CCGA,
            3D Mother Algebra. The function is traced symbolically and compiled to GLSL, so it must
            consist of algebraic operations only. See the teahouse for examples.
        :param ipns: Interpret the subjects as IPNS (dual) elements instead of OPNS.
        :param gl: Force the WebGL renderer (the default in 3D), which supports raytraced surfaces.
        :param spin: Rotate the camera continuously at the given rate (WebGL only).
        :param thresh: Threshold used by the raymarcher to decide when a surface is hit.
        :param graph_widget: The graph widget to use. Defaults to :class:`kingdon.graph.GraphWidget`.`
        :param `**options`: Any other option supported by :code:`ganja.js`'s
            :code:`Algebra.graph`, such as :code:`alpha`, :code:`cull`, :code:`noZ`,
            :code:`htmlText`, :code:`devicePixelRatio`, :code:`clip`, :code:`still`.

        :return: A :class:`~kingdon.graph.GraphWidget` displaying the scene with :code:`ganja.js`.
            The :meth:`~kingdon.graph.GraphWidget.update` method can be used to redraw an existing figure.
        """
        from kingdon.graph import GraphWidget  # Local import to keep import kingdon faster for users who do not intend to use graph
        return (graph_widget or GraphWidget)(
            algebra=self,
            raw_subjects=subjects,
            options=options,
        )

    def _blade2canon(self, basis_blade: str):
        """ Retrieve the canonical blade for a given blade, and the number of sign swaps required. """
        if basis_blade in self.canon2bin:
            return basis_blade, 0
        # if a generator isn't found, return a generator outside of the current space.
        bin = reduce(operator.or_, (self.canon2bin.get(f'e{i}', 2 ** self.d) for i in basis_blade[1:]))
        canon_blade = self.bin2canon.get(bin, False)
        if canon_blade:
            swaps, *_ = _swap_blades(basis_blade, '', target=canon_blade)
            return canon_blade, swaps
        return f'e{2 ** self.d}', 0

    def _swap_blades_bin(self, A: int, B: int):
        """
        Swap basis blades binary style. Not currently used because (surprisingly) this does not
        seem to be faster than the string manipulation version.
        """
        ab = A & B
        res = A ^ B
        if ab & ((1 << self.r) - 1):
            return [0, 0]

        t = A >> 1
        t ^= t >> 1
        t ^= t >> 2
        t ^= t >> 4
        t ^= t >> 8

        t &= B
        t ^= ab >> (self.p + self.r)
        t ^= t >> 16
        t ^= t >> 8
        t ^= t >> 4
        return [res, 1 - 2 * (27030 >> (t & 15) & 1)]

    def _bind_layout(self, MVType: type[MultiVector], name: str) -> dict:
        r"""
        Bind a layout to this algebra. If MVType defines its layout as a dict then this is
        straightforward, otherwise the layout is a classmethod and has to be evaluated.

        Evaluating the layout gives a symbolic multivector, obtained by running the GA expression
        that defines the type. Its coefficients are what we are after: a coefficient that
        came out numerical is a structural constant of the type, e.g. the :code:`1.0` a
        normalized point has on :math:`\mathbf{e}_0^*`, while anything else is a free component.
        """
        if hasattr(MVType, 'layout') and isinstance(MVType.layout, dict):
            layout = {}
            for blade, val in MVType.layout.items():
                if isinstance(blade, int):
                    if blade < 0:
                        raise ValueError(f'The layout of {MVType.__name__} uses the key {blade}, but the keys of a '
                                         f'multivector are the binary reps of the basis blades, and thus positive.')
                    layout[blade] = val
                else:
                    canon, swaps = self._blade2canon(blade)
                    if swaps % 2 and val == ...:
                        suggestion = [blade if eJ == canon else eJ for eJ in self.basis]
                        raise ValueError(
                            f"The layout of {MVType.__name__} declares the free component {blade!r}, but the basis "
                            f"of this algebra has {canon!r}. A layout can only use the basis blades of its algebra. "
                            f"To work in your own convention, give the algebra that basis:\n"
                            f"    Algebra({self.p}, {self.q}, {self.r}, basis={suggestion})"
                        )
                    # A fixed value is a constant of the type, so there the sign of the swap goes into the value.
                    layout[self.canon2bin[canon]] = val if not swaps % 2 else - val
            return layout

        symbolic_mv = MVType.layout(self, name)
        def is_number(x):
            try:
                float(x); return True
            except (ValueError, TypeError):
                return False
        return {k: float(f) if is_number(f := str(v)) else ...
                for k, v in symbolic_mv.items()}

def _swap_blades(blade1: str, blade2: str, target: str = '') -> (int, str, str):
    """
    Compute the number of swaps of orthogonal vectors needed to pair the basis vectors. E.g. in
    ['1', '2', '3', '1', '2'] we need 3 swaps to get to ['1', '1', '2', '2', '3']. Pairs are also removed,
    in order to find the resulting blade; in the above example the result is ['3'].

    The output of the function is the number of swaps, the resulting blade indices, and the eliminated indices. E.g.

    .. code-block ::

            >>> _swap_blades('123', '12')
            3, '3', '12'
    """
    blade1 = list(blade1)
    swaps = 0
    eliminated = []
    for char in blade2:
        if char not in blade1:  # Move char from blade2 to blade1
            blade1.append(char)
            continue

        idx = blade1.index(char)
        swaps += len(blade1) - idx - 1
        blade1.remove(char)
        eliminated.append(char)

    if target:
        # Find the number of additional swaps needed to match the target.
        for i, char in enumerate(target):
            idx = blade1.index(char)
            blade1.insert(i, blade1.pop(idx))
            swaps += idx - i

    return swaps, ''.join(blade1), ''.join(eliminated)


class DefaultKeyDict(dict):
    """
    A lightweight dict subclass that behaves like a defaultdict
    but calls the factory function with the key as argument.
    """
    def __init__(self, factory):
        self.factory = factory

    def __missing__(self, key):
        res = self[key] = self.factory(key)
        return res


@dataclass
class BladeDict(Mapping):
    """
    Dictionary of basis blades. Use getitem or getattr to retrieve a basis blade from this dict, e.g.::

        alg = Algebra(3, 0, 1)
        blade_dict = BladeDict(alg, lazy=True)
        blade_dict['e03']
        blade_dict.e03

    When `lazy=True`, the basis blade is only initiated when requested.
    This is done for performance in higher dimensional algebras.
    """
    algebra: Algebra
    lazy: bool = field(default=False)
    blades: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not self.lazy:
            # If not lazy, retrieve all blades once to force initiation.
            for blade in self.algebra.canon2bin: self[blade]
        else:
            self.grade(1)  # Initiate basis vectors only.

    def __getitem__(self, basis_blade):
        """ Blade must be in canonical form, e.g. 'e12'. """
        if not re.match(r'^e[0-9a-fA-Z]*$', basis_blade):
            raise AttributeError(f'{basis_blade} is not a valid basis blade.')
        basis_blade, swaps = self.algebra._blade2canon(basis_blade)
        if basis_blade not in self.blades:
            bin_blade = self.algebra.canon2bin[basis_blade]
            MVType, layout = resolve_layout(self.algebra._type_layouts, {bin_blade: 1}, default=self.algebra.mvtype)
            if self.algebra.full_layout:
                keysvalues = tuple((idx, int(bin_blade == idx))
                                     for idx, value in layout.items() if value == ...)
                keys, values = zip(*keysvalues) if keysvalues else ((), [])
                values = list(values)
            else:
                if not layout or layout.get(bin_blade) == ...: keys, values = ((bin_blade,), [1])
                else:                                          keys, values = ((), [])
            self.blades[basis_blade] = MVType.fromkeysvalues(self.algebra, keys=keys, values=values)
        return self.blades[basis_blade] if swaps % 2 == 0 else - self.blades[basis_blade]

    def __getattr__(self, blade):
        return self[blade]

    def __len__(self):
        return len(self.blades)

    def __iter__(self):
        return iter(self.blades)

    def grade(self, *grades) -> dict:
        """
        Return blades of grade `grades`.

        :param grades: tuple or ints, grades to select.
        """
        if len(grades) == 1 and isinstance(grades[0], tuple):
            grades = grades[0]

        return {(blade := self.algebra.bin2canon[k]): self[blade]
                for k in self.algebra.indices_for_grades(grades)}
