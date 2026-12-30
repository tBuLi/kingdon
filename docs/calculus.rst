==================
Geometric Calculus
==================

In 1984 David Hestenes and Garret Sobczyk published Clifford Algebra to Geometric Calculus.

Geometric Functions
===================

Hestenes and Sobczyk [CA2GC]_ define a geometric function as a function from multivectors to a multivector:

.. math::

    F : \mathcal{G}^n \to \mathcal{G}.

In :code:`kingdon`, you define such a function as follows::

    >>> from kingdon import Algebra, Vector
    >>> alg = Algebra(3)
    >>> @alg.geometric_function
    ... def F(x, y):
    ...     return x * y

You can give it as many arguments as you need, but all of them have to be multivectors.

Specializing
------------

You can specialize an argument by calling the function with a type or by adding
a type hint when defining it. Both examples specialize :code:`y` to :code:`Vector`.
Use :code:`None` to skip :code:`x` when calling the function::

    >>> print(F(None, Vector))
    F(MultiVector, Vector)

    >>> @alg.geometric_function
    ... def F(x, y: Vector):
    ...     return x * y
    >>> print(F)
    F(MultiVector, Vector)

Unlike ordinary Python type hints, these are enforced: a :code:`y` that is not a vector raises a :code:`TypeError`.
The types will also become important when we talk about extensors_ later.

Currying
--------

Ordinary python functions have to be called with the exact number of arguments, 
or you will get a :code:`TypeError`.
A :code:`kingdon` geometric function however, can also be called with less arguments than the total. 
In that case, the arguments will be *curried*. Take the following example::

    >>> from kingdon import Algebra
    >>> alg = Algebra(3)
    >>> R = alg.bivector(e12=1).exp()
    >>> u = alg.vector(name='u')
    >>> f = alg.sw(R)
    >>> f
    sw(<curried Bireflection>, MultiVector)
    >>> g = alg.sw(None, u)
    >>> g
    sw(MultiVector, <curried Vector>)

All the built-in operators of kingdon, like the sandwich product :code:`sw`, are also geometric functions.
We see that :code:`f` has curried the first argument (the sandwich)
but the second argument (the element being sandwiched) is still free.
Call :code:`f` on an element to apply the sandwich::

    >>> print(f(u))
    (-0.416146836547142*u1 + 0.909297426825682*u2) 𝐞₁ + (-0.909297426825682*u1 - 0.416146836547142*u2) 𝐞₂ + u3 𝐞₃

The rotor :code:`R` appears twice in the sandwich. After its first call,
:code:`f` reuses the rotation coefficients computed from :code:`R`.

.. list-table:: A fixed random NumPy "rotor cloud" acting on one 3D vector (µs per call)
   :header-rows: 1

   * - Call
     - Muls
     - Adds
     - 1 rotor
     - 1,000 rotors
     - 1,000,000 rotors
   * - :code:`alg.sw(R, u)`
     - 18
     - 12
     - 13.76
     - 21.08
     - 17,085
   * - :code:`f(u)`
     - 9
     - 6
     - 8.25
     - 11.90
     - 8,436

The counts are operations in the generated kernel. 
Binding the rotor cloud once with :code:`f = alg.sw(R)` lets
each subsequent call reuse the rotation coefficients for every rotor.
Times are for the whole cloud, including the Python call, and report the median
of seven runs after warm-up on an Intel Core Ultra 7 155H.

The curried map keeps the rotor cloud's batch shape. For a cloud of size :code:`N`,
:code:`R.shape` is :code:`Bireflection[(N,)]` and :code:`f.shape` is :code:`MultiVector[(N,)]`.
Specializing the open argument to :code:`Vector` gives a map whose :code:`shape` is :code:`Vector[(N,)]`.

Composition
-----------

Because geometric functions return a multivector, you can also provide a function itself as the input
to a function instead of a multivector, to compose the functions::

    >>> f, g, h = alg.reverse, alg.neg, alg.gp
    >>> F = f(g(h))
    >>> F.degree
    2
    >>> F(a, b) == f(g(h(a, b)))
    True

To apply a function to its own output :math:`n` times, :code:`f(f(f(...)))`, use :code:`linalg.matrix_power(f, n)`.
For an extensor this raises its matrix :math:`A` to the power :math:`n` as :math:`A^n`.

Operations on Geometric Functions
---------------------------------

Geometric functions themselves are also first-class citizens of the algebra, and so you can
also use the unary and binary :doc:`operations <operators>` of the algebra on them.

.. include:: _function_operators.rst.inc
   :start-after: .. begin-unary-table
   :end-before: .. end-unary-table

Binary operations fall into two categories:

- both arguments are geometric functions
- one argument is a geometric function, the other a multivector.

The design principle for binary operations between functions is to preserve multilinearity.
Thus, all products between functions combine their arguments, 
and addition preserves the number of arguments:

.. include:: _function_operators.rst.inc
   :start-after: .. begin-binary-table
   :end-before: .. end-binary-table

Extensors
=========

Differential Operators
======================

Derivatives
-----------

:code:`kingdon` makes it easy to construct and apply differential operators in a way that looks
very similar to the mathematical notation.
At the hard of the syntax is :code:`alg.derivative`, which allows you to make derivatives for any type:

.. list-table:: Differential operators
   :widths: 33 33 33
   :header-rows: 1

   * - Name
     - Math
     - Code
   * - Scalar Derivative
     - :math:`\tfrac{d}{dt}`
     - :code:`alg.derivative(Scalar)`
   * - Vector Derivative
     - :math:`\partial = \mathbf{e}^i \partial_i`
     - :code:`d = alg.derivative(Vector)`
   * - Directional Derivative
     - :math:`a \cdot \partial`
     - :code:`a | d`
   * - Laplacian
     - :math:`\partial^2`
     - :code:`d * d`

.. note::

    In all of these examples the derivative is applied to the first argument of a geometric function.
    You can skip arguments by using :code:`None` to act on other arguments. For example,
    :code:`alg.derivative(None, None, Vector)` would act on the third argument of a geometric function.

Differential operators can be applied to geometric functions and return new geometric functions.
For example, say :math:`f(t)` is a function in a scalar variable :math:`t`
and :math:`F(x)` is a function in a vector variable :math:`x`.
In code, they would look like this::

    @alg.geometric_function
    def f(t: Scalar):
        """ Implementation of the function here """

    @alg.geometric_function
    def F(x: Vector):
        """ Implementation of the function here """

Then we can construct the following new geometric functions:

.. list-table:: Applying Differential operators
   :widths: 33 33 33
   :header-rows: 1

   * - Name
     - Math
     - Code
   * - Scalar Derivative
     - :math:`\tfrac{df}{dt}`
     - :code:`alg.derivative(Scalar) * f`
   * - Vector Derivative
     - :math:`\partial F`
     - :code:`d * F`
   * - Directional Derivative
     - :math:`(a \cdot \partial) F`
     - :code:`(a | d) * F`
   * - Laplacian
     - :math:`\partial^2 F`
     - :code:`(d * d) * F`

To evaluate one of these functions, you just have to call it. For example, to evaluate :code:`d * F`
at :code:`y`, you write :code:`(d * F)(y)`. Mathematically, this is :math:`\partial F \vert_{x=y}`.
You can also do this directly by creating the differential operator with a specific 
multivector instance rather than a type:

.. list-table:: Currying Differential operators
   :widths: 33 33 33
   :header-rows: 1

   * - Name
     - Math
     - Code
   * - Scalar Derivative
     - :math:`\tfrac{df}{dt} \vert_{t=s}`
     - :code:`alg.derivative(s) * f`
   * - Vector Derivative
     - :math:`\partial F \vert_{x=y}`
     - :code:`alg.derivative(y) * F`
   * - Directional Derivative
     - :math:`(a \cdot \partial) F \vert_{x=y}`
     - :code:`(a | alg.derivative(y)) * F`
   * - Laplacian
     - :math:`\partial^2 F \vert_{x=y}`
     - :code:`alg.derivative(y) * (d * F)`

This syntax plays well together with the currying syntax of geometric functions: :code:`alg.derivative(y)` "contracts"
away one argument of :code:`F`, leaving a function with one fewer free argument than before,
or evaluates when there are none left.

Simplicial Derivative
---------------------

Hestenes and Sobczyk introduce the simplicial derivative as follows.
Take :math:`r` vector variables :math:`a_j` and wedge them together to make the **simplicial variable**
:math:`a_{(r)} = a_1 \wedge a_2 \wedge \cdots \wedge a_r`.
Similarly, wedge vector derivatives :math:`\partial_j` together to make the **simplicial derivative**
:math:`\partial_{(r)} = \frac{1}{r!}\, \partial_{a_r} \wedge \cdots \wedge \partial_{a_2} \wedge \partial_{a_1}`.

In :math:`n` dimensions,

.. math::

   \partial_{(r)}\, a_{(r)} = \binom{n}{r}

which is the number of independent :math:`r`-blades.

Characteristic polynomial of a linear map
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The outermorphism of a linear map :math:`f` sends :math:`a_1 \wedge \cdots \wedge a_r`
to :math:`f(a_1) \wedge \cdots \wedge f(a_r)`. The scalar
part of the simplicial derivative then gives the trace of the induced map on
:math:`r`-blades. These traces are the coefficients of the characteristic polynomial:

.. math::

   c_r = \left\langle \partial_{(r)}
         \bigl(f(a_1) \wedge \cdots \wedge f(a_r)\bigr) \right\rangle_0,
   \qquad
   \det(\lambda I-f) = \sum_{r=0}^n (-1)^r c_r \lambda^{n-r},
   \qquad c_0 = 1.

In the Euclidean plane, :math:`c_1` is the trace and :math:`c_2` is the
signed area scale factor, the determinant. Let :math:`u` and :math:`v` be
perpendicular unit vectors. For a vector :math:`x = a u + b v`, the map
:math:`f(x) = 2x + (x \cdot u)u` doubles both components, then adds one
more copy of the :math:`u` component. Thus :math:`f(x) = 3a u + 2b v`.

.. code-block:: python

    from kingdon import Algebra, Vector

    alg = Algebra(2)
    u, v = alg.frame

    @alg.geometric_function
    def f(x: Vector):
        return 2 * x + (x | u) * u

    mapped_area = f.outermorphism(alg.op(Vector, Vector))

    da = alg.derivative(Vector)
    db = alg.derivative(None, Vector)
    assert (da | f)(u) == 5
    assert (((db ^ da) / 2) * mapped_area)(u, v) == 6

Thus :math:`\chi_f(\lambda) = \lambda^2 - 5\lambda + 6 = (\lambda-3)(\lambda-2)`.
The derivatives are constant by multilinearity, so any vector inputs give the
same coefficients. This lets you work directly with the geometric function,
without assembling a matrix or computing its minors.

.. [CA2GC] David Hestenes and Garret Sobczyk.
   *Clifford Algebra to Geometric Calculus: A Unified Language for Mathematics and Physics*.
   D. Reidel Publishing Company, Dordrecht, 1984.
   `doi:10.1007/978-94-009-6292-7 <https://doi.org/10.1007/978-94-009-6292-7>`_.
