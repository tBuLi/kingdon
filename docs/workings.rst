===============
Developer Guide
===============
This chapter will explain how :code:`kingdon` works internally to make it easier to start contributing to kingdon.
(Under construction.)


Type system internals
---------------------

For how to *use* the type system, see :doc:`types`. What follows is how it works.

Binding layouts
~~~~~~~~~~~~~~~

The single representation of a type is its *layout*: a dict from blade key (the binary rep of a basis
blade) to either :code:`...` for a free component, or a number for a structural constant. Every
registered type is bound to a layout once, when the algebra is created, by
:code:`Algebra._bind_layout`, and the result is cached on
:code:`Algebra._type_layouts`.

A type that defines :code:`layout` as a dict needs no more than a translation from canonical blade names
to (binary) keys. A type that defines :code:`layout` as a classmethod gets it evaluated: the expression is run
with symbolic coefficients and the result is read off blade by blade. A coefficient that came out
numerical is a structural constant of the type, anything still symbolic is a free component. This is
also why such layouts must be written with :mod:`kingdon.operators` directly: they run during
:code:`Algebra.__post_init__`, before the operators have been registered on
:class:`~kingdon.multivector.MultiVector`.

Instances expose their bound layout as :attr:`~kingdon.multivector.MultiVector.type_layout`, and only
the free components are actually stored:

.. code-block::

    >>> pga = Algebra.fromname('3DPGA')
    >>> p = pga.point(name='p')
    >>> p.type_layout
    {14: Ellipsis, 13: Ellipsis, 11: Ellipsis, 7: 1.0}
    >>> p.keys()
    (14, 13, 11)

:math:`\mathbf{e}_{123}` (key :code:`7`) is in the layout but not in :code:`keys()`:
codegen substitutes it as a constant when compiling functions involving points,
but it never becomes an argument or a value in memory.

Resolving types
~~~~~~~~~~~~~~~

Codegen produces the layout of a result, and :func:`~kingdon.codegen.resolve_layout` decides which
type that is by comparing it against every entry of :code:`_type_layouts`. A registered type matches
when
- its fixed values agree with the result
- it does not fix anything the result leaves free
- it knows about every fixed blade the result carries.
Of the matching types the most specific wins:
first minimising free slots that coincide with fixed values of the result, then free slots outside
the result altogether, with ties broken by registration order. So in 3DPGA a :code:`Point` beats
:code:`Trivector` for a trivector with a :code:`1` on :math:`\mathbf{e}_{123}`, and
:class:`~kingdon.multivector.MultiVector` is the fall-back when nothing matches.

Since matching is purely structural, an operation is typed by what it produces:

.. code-block::

    >>> alg = Algebra(2)
    >>> type(alg.vector(name='u') * alg.vector(name='v'))
    <class 'kingdon.multivector.Bireflection'>

Types made of several multivectors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A line segment is two points, and a polyline is any number of them. Such a type has the same layout
as a :code:`Point`, so the layout alone cannot tell them apart. It is declared by subscripting the type
it is made of, with :code:`None` for a number that is not fixed:

.. code-block::

    >>> class LineSegment(Point[2]): pass
    >>> class PolyLine(Point[None]): pass
    >>> alg = Algebra(3, 0, 1, extra_types=[Point, LineSegment, PolyLine])
    >>> segment = alg.linesegment(np.random.rand(3, 2))
    >>> segment.shape
    LineSegment[()]
    >>> segment.asmvtype(Point).shape
    Point[(2,)]

The values of a line segment have a dimension of length two right after the blade axis, but that
dimension is private to the type: a single line segment has shape :code:`()`, and indexing, stacking and
einops only see the dimensions after it. Casting to :code:`Point` is the way to get at the two points.

Generated code treats both points alike, so a :code:`LineSegment` runs the code that was compiled for a
:code:`Point`, and only the type of the output differs. To choose that type,
:func:`~kingdon.codegen.resolve_layout` only looks at types that are made of the same shape as the input
or of the first dimensions of it. Of those it prefers the one made of the longest shape, and then the one
that names its sizes. So a transformed line segment is a line segment, and a polyline stays a polyline:

.. code-block::

    >>> motor = alg.evenmv(np.random.rand(8))
    >>> type(motor >> segment)
    <class '__main__.LineSegment'>
    >>> type(motor >> alg.polyline(np.random.rand(3, 7)))
    <class '__main__.PolyLine'>

Blade orientation
~~~~~~~~~~~~~~~~~

A layout may order its blades freely, but the indivdual blades in the layout have to correspond
to (an even permutation of) a basis blade of the algebra.
Orientation is a property of the *basis*, set with the :code:`basis` argument of
:class:`~kingdon.algebra.Algebra`, not of an individual type.

Map internals
-------------

Every operator is an :class:`~kingdon.operator_dict.OperatorDict`, which the user docs call a Map, see :doc:`maps`.
Two design decisions are not obvious from the code.

Currying calculates coefficients, not literals
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:code:`g = f(x)` does not write the values of :code:`x` into the generated code.
Arrays and symbols cannot be literals, and every new :code:`x` would need a new compile.
Instead, code generation keeps :code:`x` symbolic and :func:`~kingdon.codegen.split` divides the result in two functions:
one calculates the curried coefficients :code:`K0, K1, ...` from :code:`x`, the other takes them and the open arguments.
Both are compiled once per set of types and keys and kept on the Map that :code:`g` was derived from, so :code:`f(x)` in a loop only calculates coefficients.
The same holds for everything else that does not depend on the curried values, such as compositions and :code:`ismultilinear`.

The consequence is that only structural zeros fold away, which follow from the algebra and the types or keys.
A curried value that happens to be zero does not make the code sparser.

A Map without a symbolic compile has nothing to split.
It binds the curried values themselves onto its code, and is otherwise the same Map.

Map operands bring their own arguments, except in a sum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a composition each Map operand brings its own open arguments, so :code:`f * g` is :code:`(a, b) -> f(a) * g(b)`.
The exception is :code:`add` and :code:`sub` of two Maps, which share them, so :code:`f + g` is :code:`(a) -> f(a) + g(a)`.
This asymmetry keeps multilinear maps multilinear: a shared :code:`f * g` would be quadratic and a separate :code:`f + g` would behave like :code:`a + b`, and neither has a kernel.

A unary operation on a Map, such as :code:`-f` or :code:`f.inv()`, is reserved for that operation on the Map itself, as in linear algebra.
It raises until it is implemented, so adding it later breaks nothing.
