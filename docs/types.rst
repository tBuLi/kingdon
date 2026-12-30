===========
Type system
===========

Starting from kingdon v3, kingdon has a type system. The idea is simple: most multivectors we
compute with are not arbitrary. A normalized point in 3DPGA always has :code:`1` on
:math:`\mathbf{e}_{123}`, a translation always has :code:`1` on the scalar. Kingdon does not store
those values, and does not multiply, add or carry them around either, which is part of where the
shorter code in :ref:`the CSE table <usage:Performance Tips>` comes from.

Every algebra comes with a sensible set of :ref:`types <usage:Multivector Types>` already. To add your
own, pass them to :class:`~kingdon.algebra.Algebra` as :code:`extra_types` (added to the standard
list) or :code:`types` (replaces it). Each type gets a lowercase constructor on the algebra, and
there are three ways to define one.

A layout dict
~~~~~~~~~~~~~

A type is fundamentally described by its *layout*: a mapping from basis blade to either :code:`...` for a free
component, or a number for a value that is fixed by the type. The quickest way is to
hand one over directly:

.. code-block::

    >>> alg = Algebra(3, 0, 1, extra_types=[
    ...     {'name': 'MyPoint', 'layout': {'e023': ..., 'e013': ..., 'e012': ..., 'e123': 1}}])
    >>> alg.mypoint(name='p')
    p023 𝐞₀₂₃ + p013 𝐞₀₁₃ + p012 𝐞₀₁₂ + 1 𝐞₁₂₃

Only three values are stored here; the :math:`\mathbf{e}_{123}` comes with the type.

A layout dict on a class
~~~~~~~~~~~~~~~~~~~~~~~~

Give the layout as a class attribute instead when the type needs methods of its own. A layout may
list the blades in whatever order the type likes, the basis blades have to agree with the basis of
the algebra. E.g. for quaternions on :math:`\mathbf{e}_{23}, \mathbf{e}_{31}, \mathbf{e}_{12}`:

.. code-block::

    >>> class Quat(MultiVector):
    ...     layout = {'e': ..., 'e23': ..., 'e31': ..., 'e12': ...}
    >>> alg = Algebra(3, basis=["e", "e1", "e2", "e3", "e12", "e31", "e23", "e123"],
    ...               types=[Quat])
    >>> q = alg.quat([1., 2., 3., 4.])
    >>> q.e31
    3.0

The benefit of defining the class directly is that you can also add custom methods and attributes
while the kingdon type-system ensures that your types will be used whenever possible.
For example, the product of two :code:`Quat` will be a :code:`Quat`, not a generic multivector.

A layout classmethod
~~~~~~~~~~~~~~~~~~~~

A layout dict is tied to one algebra. To avoid having to define a type for every individual algebra you might use it in,
give your type a :code:`layout` classmethod instead: a GA expression that builds a fully symbolic example of
the type as a function of the algebra. Kingdon reads the layout off of that example.

.. code-block::

    import kingdon.operators as ops

    class Direction(MultiVector):
        @classmethod
        def layout(cls, algebra, name):
            return ops.polarity(Vector.layout(algebra, name))

    class Motor(MultiVector):
        @classmethod
        def layout(cls, algebra, name):
            return ops.gp(Bireflection.layout(algebra, f'{name}_1'),
                          Bireflection.layout(algebra, f'{name}_2'))

    alg = Algebra(3, 0, 1, extra_types=[Motor])
    m = alg.motor(name='m')

As shown, types can be built out of each other. Use the functions from :mod:`kingdon.operators`
rather than the usual :code:`p * ~q`, because these layouts are evaluated while the algebra is still
being created and so this syntactic sugar does not exist yet at that point.

Algebraic typing
~~~~~~~~~~~~~~~~

Registering a type is all it takes for kingdon to find it, since results are matched to types
structurally. If nothing matches, you get a plain :class:`~kingdon.multivector.MultiVector`, so an
unregistered layout is never an error. See :doc:`workings` for how the matching works.

:code:`isinstance` is structural too. A normalized point in 3DPGA is a trivector, but not every trivector
is a normalized point:

.. code-block::

    >>> pga = Algebra.fromname('3DPGA')
    >>> isinstance(pga.point(name='p'), Trivector)
    True
    >>> isinstance(pga.trivector(name='t'), Point)
    False

This also works inside a :doc:`geometric function <geom_funcs>`. For example, a direction is an ideal point, so it has
no Euclidean norm. Its length is the norm of its dual:

.. code-block::

    >>> @pga.geometric_function
    ... def length(x):
    ...     return x.dual().norm() if isinstance(x, Direction) else x.norm()
    >>> p, q = pga.point([1, 2, 3]), pga.point([4, 6, 3])

The difference of two normalized points is a direction and their join is a line, so both give the distance:

.. code-block::

    >>> print(length(q - p))
    5.0
    >>> print(length(p & q))
    5.0

The choice is made when the code is generated, so it does not slow down later calls.
