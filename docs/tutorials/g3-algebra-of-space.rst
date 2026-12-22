=========================
The Algebra Of Space (ℝ₃)
=========================

On this page, we give a more detailed look at how to use :code:`kingdon`, using the algebra of three-dimensional space as a context.

Setup
-----

First, we import :class:`~kingdon.algebra.Algebra` and instantiate the three-dimensional geometric algebra :math:`\mathbb{R}_3`.

.. code-block:: python

    >>> from kingdon import Algebra
    >>> alg = Algebra(3)  # creates a 3-dimensional geometric algebra

Given a three-dimensional GA with the orthonormal basis,

.. math::

    e_{i} \cdot e_{j} = \delta_{ij}

the basis consists of scalars, three vectors, three bivectors, and a trivector.

.. math::

    \{\;
    \underbrace{\;\alpha,\;}_{\text{scalar}}\;
    \underbrace{\;e_{1},\quad e_{2},\quad e_{3},\;}_{\text{vectors}}\;
    \underbrace{\;e_{12},\quad e_{13},\quad e_{23},\;}_{\text{bivectors}}\;
    \underbrace{\;e_{123}\;}_{\text{trivector}}
    \;\}

The :code:`Algebra` holds the information and functions related to this instance of :math:`\mathbb{R}_3`, and :code:`alg.blades`
is a dictionary which contains the basis blades, indexed by their string representations,

.. code-block:: python

    >>> list(alg.blades)
    ['e', 'e1', 'e2', 'e3', 'e12', 'e13', 'e23', 'e123']

You may wish to explicitly assign the blades to variables like so,

.. code-block:: python

    >>> e1 = alg.blades['e1']
    >>> e2 = alg.blades.e2  # attribute access works too
    >>> # etc ...

Or, if you're lazy and just working in an interactive session, you can use :code:`globals()` to update your namespace with all of the blades at once.

.. code-block:: python

    >>> globals().update(alg.blades)

Now, all the blades have been defined in the global namespace

.. code-block:: python

    >>> e3
    1 𝐞₃
    >>> e123
    1 𝐞₁₂₃

Basics
------

Products
~~~~~~~~

The basic products are available

.. code-block:: python

    >>> e1 * e2  # geometric product
    1 𝐞₁₂
    >>> e1 | e2  # inner product
    0
    >>> e1 ^ e2  # outer product
    1 𝐞₁₂
    >>> e1 ^ e2 ^ e3  # even more outer products
    1 𝐞₁₂₃

See :doc:`../operators` for all the others.

Defects in Precedence
~~~~~~~~~~~~~~~~~~~~~

Python's operator precedence makes the outer product evaluate after addition. This requires the use of parentheses when using outer products. For example

.. code-block:: python

    >>> e1 ^ e2 + e2 ^ e3  # fail, evaluates as e1 ^ (e2 + e2) ^ e3
    2 𝐞₁₂₃
    >>> (e1 ^ e2) + (e2 ^ e3)  # correct
    1 𝐞₁₂ + 1 𝐞₂₃

The same holds for the inner product :code:`|`, the regressive product :code:`&` and the conjugation :code:`>>`.

The inner product of a scalar and a multivector is the same as their geometric product. This is a matter of convention, and other libraries may return 0 instead.
We choose this convention because the inner product of blades of grade :math:`r` and :math:`s` is then always the grade :math:`|r - s|` part of their geometric product, without an exception for scalars.

.. code-block:: python

    >>> 4 | e1
    4 𝐞₁
    >>> 4 * e1
    4 𝐞₁

Multivectors
~~~~~~~~~~~~

Multivectors can be defined in terms of the basis blades. For example, you can construct a rotor as a sum of a scalar and bivector, like so

.. code-block:: python

    >>> import math
    >>> theta = math.pi/4
    >>> R = math.cos(theta) - math.sin(theta)*e23
    >>> R
    0.707 + -0.707 𝐞₂₃

You can also mix grades without any reason

.. code-block:: python

    >>> A = 1 + 2*e1 + 3*e12 + 4*e123
    >>> A
    1 + 2 𝐞₁ + 3 𝐞₁₂ + 4 𝐞₁₂₃

Reversion
~~~~~~~~~

The reversion operator is accomplished with the tilde :code:`~` in front of the multivector on which it acts

.. code-block:: python

    >>> ~A
    1 + 2 𝐞₁ + -3 𝐞₁₂ + -4 𝐞₁₂₃

Grade Projection
~~~~~~~~~~~~~~~~

Taking a projection onto a specific grade :math:`n` of a multivector is usually written

.. math::

    \langle A \rangle _n

and can be done with the :code:`grade` method, like so

.. code-block:: python

    >>> A.grade(0)  # get grade-0 elements of A
    1
    >>> A.grade(1)  # get grade-1 elements of A
    2 𝐞₁
    >>> A.grade(2)  # you get it
    3 𝐞₁₂

Individual coefficients are available as attributes. These are plain numbers rather than multivectors.

.. code-block:: python

    >>> A.e12
    3

Magnitude
~~~~~~~~~

Using the reversion and grade projection operators, we can define the magnitude of :math:`A`

.. math::

    |A|^2 = \langle A\tilde{A}\rangle

.. code-block:: python

    >>> (A * ~A).grade(0)
    30

For a multivector such as a vector or a rotor, whose :math:`A\tilde{A}` is a scalar,
:math:`|A|` is given by :code:`abs()`

.. code-block:: python

    >>> S = 3 + 4*e12
    >>> S * ~S
    25
    >>> abs(S)
    5.0

.. warning::
    In general :math:`A\tilde{A}` has other grades besides the scalar, as it does for the :code:`A` above.
    In kingdon :code:`abs(A)` is defined as :math:`|A| = |\langle \sqrt{A\tilde{A}}\rangle|`
    so its square is not equal to :math:`\langle A\tilde{A}\rangle` in that case.

Inverse
~~~~~~~

The inverse of a multivector is defined as :math:`A^{-1}A=1`

.. code-block:: python

    >>> A.inv()
    0.134 + 0.122 𝐞₁ + -0.146 𝐞₃ + 0.183 𝐞₁₂ + 0.0976 𝐞₂₃ + -0.293 𝐞₁₂₃
    >>> A.inv() * A
    1.0 + -1.11e-16 𝐞₃ + 1.11e-16 𝐞₁₂ + -5.55e-17 𝐞₁₃ + 2.78e-17 𝐞₂₃ + 1.11e-16 𝐞₁₂₃

That is 1, up to rounding errors. To keep these out of the rest of this page we recreate the algebra with a :code:`wrapper`.
This is a decorator that :code:`kingdon` applies to every function it generates, and ours replaces the coefficients that are practically zero by zero

.. code-block:: python

    >>> def chop(func):
    ...     def chopped_func(*args):
    ...         return [0.0 if isinstance(v, float) and abs(v) < 1e-12 else v for v in func(*args)]
    ...     return chopped_func
    >>> alg = Algebra(3, wrapper=chop)
    >>> globals().update(alg.blades)
    >>> A = 1 + 2*e1 + 3*e12 + 4*e123
    >>> A.inv() * A
    1.0

Note that this changes the computed values, and not just how they are displayed, so only use it when such small coefficients carry no meaning.

Dual
~~~~

The pseudoscalar of a GA is its highest grade element.
If the inverse of the pseudoscalar :math:`I` exists,
the dual of a multivector :math:`A` can be defined as

.. math::

    AI^{-1}

where :math:`I` is the pseudoscalar for the GA.
In :math:`\mathbb{R}_3`, the dual of a vector is a bivector,

.. code-block:: python

    >>> a = 1*e1 + 2*e2 + 3*e3
    >>> a.dual()
    -3 𝐞₁₂ + 2 𝐞₁₃ + -1 𝐞₂₃
    >>> a * e123.inv()
    -3.0 𝐞₁₂ + 2.0 𝐞₁₃ + -1.0 𝐞₂₃

If the inverse of the pseudoscalar does not exist, such as in PGA, duality can still be defined.
See the documentation of :meth:`~kingdon.multivector.MultiVector.dual` for more details.

Display Precision
~~~~~~~~~~~~~~~~~

Floating point coefficients are displayed with three significant digits. This does not affect the internal precision used for computations.

.. code-block:: python

    >>> a / 7
    0.143 𝐞₁ + 0.286 𝐞₂ + 0.429 𝐞₃
    >>> (a / 7).e1
    0.14285714285714285

Applications
------------

Reflections
~~~~~~~~~~~

.. image:: /_static/reflection_on_vector.svg
   :class: kd-diagram
   :alt: Reflection of a vector c on a vector n
   :align: center

Reflecting a vector :math:`c` about a normalized vector :math:`n` is pretty simple,

.. math::

    c \rightarrow ncn

.. code-block:: python

    >>> c = e1 + e2 + e3  # a vector
    >>> n = e1            # the reflector
    >>> n * c * n         # reflect `c` about `n`
    1 𝐞₁ + -1 𝐞₂ + -1 𝐞₃

Because we have :code:`inv()` available, we can equally well reflect in un-normalized vectors using

.. math::

    a \rightarrow nan^{-1}

.. code-block:: python

    >>> a = e1 + e2 + e3  # the vector
    >>> n = 3*e1          # the reflector
    >>> n * a * n.inv()
    1.0 𝐞₁ + -1.0 𝐞₂ + -1.0 𝐞₃

Reflections can also be made with respect to the hyperplane normal to the vector :math:`n`, in this case the formula is negated

.. math::

    c \rightarrow -ncn^{-1}

This last one is what :code:`kingdon` calls conjugation, and it has its own operator :code:`>>`

.. code-block:: python

    >>> e1 >> c
    -1 𝐞₁ + 1 𝐞₂ + 1 𝐞₃

.. warning::
    The operator :code:`>>` assumes that its left operand is normalized, and does not check this.
    For an un-normalized vector such as :code:`n = 3*e1`, use :code:`n.normalized() >> c` or write out the formula with :code:`inv()`.

Rotations
~~~~~~~~~

A vector can be rotated using the formula

.. math::

    a \rightarrow Ra\tilde{R}

where :math:`R` is a rotor. A rotor can be defined by multiple reflections,

.. math::

    R = mn

or by a plane and an angle,

.. math::

    R = e^{-\frac{\theta}{2}\hat{B}}

For example

.. code-block:: python

    >>> R = (-math.pi/4 * e12).exp()  # enacts rotation by pi/2
    >>> R
    0.707 + -0.707 𝐞₁₂
    >>> R * e1 * ~R  # rotate e1 by pi/2 in the e12-plane
    1.0 𝐞₂

Rotors are normalized, so here too we can use the conjugation operator

.. code-block:: python

    >>> R >> e1
    1.0 𝐞₂

Some Ways to use Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~

Maybe we want to define a function which can return a rotor of some angle :math:`\theta` in the :math:`e_{12}`-plane,

.. math::

    R_{12} = e^{-\frac{\theta}{2}e_{12}}

.. code-block:: python

    >>> R12 = lambda theta: (-theta/2 * e12).exp()
    >>> R12(math.pi/2)
    0.707 + -0.707 𝐞₁₂

And use it like this

.. code-block:: python

    >>> a = e1 + e2 + e3
    >>> R = R12(math.pi/2)
    >>> R >> a
    -1.0 𝐞₁ + 1.0 𝐞₂ + 1 𝐞₃

You might as well make the angle argument a bivector, so that you can control the plane of rotation as well as the angle

.. math::

    R_B = e^{-\frac{B}{2}}

.. code-block:: python

    >>> R_B = lambda B: (-B/2).exp()

Then you could do

.. code-block:: python

    >>> R12 = R_B(math.pi/4 * e12)
    >>> R23 = R_B(math.pi/5 * e23)

or

.. code-block:: python

    >>> R_B(math.pi/6 * (e23 + e12))  # rotor enacting a rotation in the e23+e12-plane
    0.932 + -0.256 𝐞₁₂ + -0.256 𝐞₂₃

Maybe you want to define a function which returns a *function* that enacts a specified rotation,

.. math::

    f(B) \rightarrow \underline{R_B}(a) = R_Ba\tilde{R_B}

This is nice if you are cascading a bunch of rotors, like so

.. math::

    \underline{R_C}( \underline{R_B}( \underline{R_A}(a)))

.. code-block:: python

    >>> def R_factory(B):
    ...     R = (-B/2).exp()
    ...     def apply_rotation(a):
    ...         return R >> a
    ...     return apply_rotation
    >>> R = R_factory(math.pi/6 * (e23 + e12))  # this returns a function
    >>> R(a)  # which acts on a vector
    0.523 𝐞₁ + 0.738 𝐞₂ + 1.48 𝐞₃

Then you can do things like

.. code-block:: python

    >>> R12 = R_factory(math.pi/3 * e12)
    >>> R23 = R_factory(math.pi/3 * e23)
    >>> R13 = R_factory(math.pi/3 * e13)
    >>> R12(R23(R13(a)))
    0.408 𝐞₁ + -0.658 𝐞₂ + 1.55 𝐞₃

.. note::
    When cascading with the operator itself, mind the parentheses: Python evaluates :code:`S >> R >> a` as :code:`(S >> R) >> a`,
    so write :code:`S >> (R >> a)` or :code:`(S * R) >> a` instead.

To make cascading a sequence of rotations as concise as possible, we could define a function which takes a list of bivectors :math:`A,B,C,..`, and enacts the sequence of rotations which they represent on some vector :math:`x`.

.. math::

    f(A,B,C,x) = \underline{R_A}  (\underline{R_B} (\underline{R_C}(x)))

.. code-block:: python

    >>> from functools import reduce
    >>> from operator import mul
    >>> def R_seq(*args):
    ...     *Bs, x = args
    ...     R_lst = [(-B/2).exp() for B in Bs]  # create list of rotors from list of bivectors
    ...     R = reduce(mul, R_lst)  # apply the geometric product to list of rotors
    ...     return R >> x
    >>> # rotation sequence by pi/2-in-e12 THEN pi/2-in-e23
    >>> R_seq(math.pi/2 * e23, math.pi/2 * e12, e1)
    1.0 𝐞₃

Changing Basis Names
--------------------

If you want to use different names for your basis as opposed to e's with numbers, simply assign the blades to the variables of your choice. For example for a two-dimensional GA,

.. code-block:: python

    >>> alg2d = Algebra(2)
    >>> x, y, i = alg2d.blades.e1, alg2d.blades.e2, alg2d.blades.e12
    >>> 1*x + 2*y
    1 𝐞₁ + 2 𝐞₂
    >>> 1 + 4*i
    1 + 4 𝐞₁₂

The names only exist in your code: multivectors are still displayed in terms of :math:`e_1`, :math:`e_2` and :math:`e_{12}`.

*Adapted from the clifford documentation, see* :doc:`credits`.
