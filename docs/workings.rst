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

Geometric function internals
----------------------------

Every operator is a :class:`~kingdon.operator_dict.GeometricFunction`, see :doc:`geom_funcs`.
A root geometric function and its specializations share a cache, so specialization, composition and outermorphism give the same geometric function object each time.
The compiled code and symbolic factors belong to its operator dict, :class:`~kingdon.operator_dict.OperatorDict`.
A geometric function also has one entry for each argument of the Python function that defines it: the declared type of an open argument, or the value of a curried argument.

The operator dict holds the defining Python function and keeps the generated code for each set of input types and keys.
The code generator of the operator dict, :code:`code_generator`, makes the code.
There are three code generators:

- :func:`~kingdon.operator_dict.compile_symbolic` compiles a symbolic pass. This is the default code generator.
- :func:`~kingdon.operator_dict.compile_recorded` compiles a record of the operators that the defining Python function calls.
- :func:`~kingdon.operator_dict.call_directly` is for a large algebra. This code generator calls the defining Python function on the multivectors, and compiles nothing.

.. currentmodule:: kingdon.operator_dict

.. autosummary::
   :toctree: api/generated/
   :nosignatures:

   OperatorDict
   compile_symbolic
   compile_recorded
   call_directly
   resolve_and_expand

Two design decisions are not clear from the code.

Currying calculates coefficients, not literals
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Currying :code:`g = f(x)` does not write the values of :code:`x` into the generated code, for two reasons:

- Arrays and symbols cannot be literals in code.
- Each new :code:`x` would need a new compile.

Kingdon keeps :code:`x` symbolic instead.
:func:`~kingdon.polynomial.extract_coefficients` names the coefficients that depend only on the held arguments.
The operator uses those coefficients and the rewritten expressions to build two functions.

- The first function calculates the curried coefficients :code:`K_0, K_1, ...` from the values of :code:`x`.
- The second function takes the curried coefficients and the open arguments, and calculates the output.

The operator dict shares the symbolic pass for each combination of input types, blade keys and dynamically unrolled lengths.
For each choice of curried positions it compiles both factors with the ordinary symbolic printer.
The second factor takes the distinct curried coefficients as a shaped scalar, :code:`Scalar[n]`.
Thus, :code:`f(x)` in a loop only calculates the curried coefficients, and compiles nothing.

The kernel uses the same symbolic pass, for the whole layout of the declared types.
:func:`~kingdon.codegen.kernel_entries` finds the position of each curried coefficient in the kernel from the symbols that the curried coefficient multiplies.
This symbolic pass always uses kingdon's own symbols.
Thus, every extensor has a kernel, with each of the three code generators.

Only zeros that follow from the algebra and from the input types and keys disappear from the generated code.
A curried value that is zero by chance does not make the generated code shorter.

With the recording code generator or the direct code generator, currying does not factor the symbolic pass.
Currying is then a partial application: the geometric function keeps the curried values, and gives the curried values to the generated code at each call.
In all other respects, the geometric function is the same.

Geometric function operands bring their own arguments, except in a sum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a composition, each operand that is a geometric function brings its own open arguments.
Thus, :code:`f * g` is :code:`(a, b) -> f(a) * g(b)`.

The exception is :code:`add` and :code:`sub` of two geometric functions.
In a sum or a difference, the two operands share their open arguments.
Thus, :code:`f + g` is :code:`(a) -> f(a) + g(a)`.
Only the built-in addition and subtraction operators bind their operands this way.

This asymmetry makes a product or sum of extensors an extensor:

- If :code:`f * g` shared the open arguments, :code:`f * g` would be quadratic.
- If :code:`f + g` did not share the open arguments, :code:`f + g` would be like :code:`a + b`, which is not an extensor.

In both cases, the result would have no kernel.

A unary operation on a geometric function, such as :code:`-f` or :code:`f.inv()`,
acts on its output and keeps its open arguments.
A multivector method that makes more than one call to an operator of the algebra, such as :code:`normalized`,
is marked :func:`~kingdon.multivector.composite`.
On a geometric function, such a method runs on the output as a single step, so it keeps the open arguments.
Run step by step, each binary operation inside it would give its operands their own arguments.
Operations on the geometric function itself, such as :func:`kingdon.linalg.matrix_power`,
are free functions in :mod:`kingdon.linalg`.
