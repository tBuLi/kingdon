======================================
Interfacing Other Mathematical Systems
======================================

Geometric Algebra is known as a *universal algebra* because it subsumes several other mathematical systems.
Two algebras commonly used by engineers and scientists are complex numbers and quaternions.
These algebras can be subsumed as the even subalgebras of 2 and 3 dimensional geometric algebras, respectively.
This page demonstrates how :code:`kingdon` can be used to incorporate data created with these systems into geometric algebra.

Complex Numbers
---------------

Given a two-dimensional GA with the orthonormal basis,

.. math::

    e_{i}\cdot e_{j}=\delta_{ij}

the geometric algebra consists of scalars, two vectors, and a bivector,

.. math::

    \{\quad\underbrace{\alpha,}_{\text{scalar}}\qquad\underbrace{e_{1},\qquad e_{2},}_{\text{vectors}}\qquad\underbrace{e_{12}}_{\text{bivector}}\quad\}

A complex number can be directly associated with a 2D spinor in the :math:`e_{12}`-plane,

.. math::

    \underbrace{\mathbf{z}=\alpha+\beta i}_{\text{complex number}}\quad\Longrightarrow\quad\underbrace{Z=\alpha+\beta e_{12}}_{\text{2D spinor}}

The even subalgebra of a two-dimensional geometric algebra is isomorphic to the complex numbers.
We can set up translating functions which convert a 2D spinor into a complex number and vice versa. In two dimensions the spinor can also be mapped into vectors if desired.

Below is an illustration of the three different planes, the latter two being contained within the geometric algebra of two dimensions, :math:`\mathbb{R}_2`.
Both spinors and vectors in :math:`\mathbb{R}_2` can be modeled as points on a plane, but they have distinct algebraic properties.

.. image:: /_static/2dmap.svg
   :class: kd-diagram
   :alt: The complex plane, the spinor plane and the vector plane
   :align: center

.. code-block:: python

    >>> from kingdon import Algebra
    >>> alg = Algebra(2)  # instantiate a 2D GA
    >>> globals().update(alg.blades)  # put all blades into the namespace
    >>> def c2s(z):
    ...     """ Convert a complex number to a spinor. """
    ...     return z.real + z.imag*e12
    >>> def s2c(S):
    ...     """ Convert a spinor to a complex number. """
    ...     return complex(S.e, S.e12)

Convert a complex number to a spinor

.. code-block:: python

    >>> c2s(1+2j)
    1.0 + 2.0 𝐞₁₂

Convert a spinor to a complex number

.. code-block:: python

    >>> s2c(1 + 2*e12)
    (1+2j)

Make sure we get what we started with when we make a round trip

.. code-block:: python

    >>> s2c(c2s(1+2j)) == 1+2j
    True

The spinor is then mapped to a vector by choosing a reference direction. This may be done by left multiplying with :math:`e_{1}`.

.. math::

    Z\Longrightarrow e_{1}Z=e_{1}\alpha+\beta e_{1}e_{12}=\underbrace{\alpha e_{1}+\beta e_{2}}_{\text{vector}}

.. code-block:: python

    >>> s = 1 + 2*e12
    >>> e1 * s
    1 𝐞₁ + 2 𝐞₂

Geometrically, this is interpreted as having the spinor rotate a specific vector, in this case :math:`e_1`. Building off of the previously defined functions

.. code-block:: python

    >>> def c2v(c):
    ...     """ Convert a complex number to a vector. """
    ...     return e1 * c2s(c)
    >>> def v2c(v):
    ...     """ Convert a vector to a complex number. """
    ...     return s2c(e1 * v)
    >>> c2v(1+2j)
    1.0 𝐞₁ + 2.0 𝐞₂
    >>> v2c(1*e1 + 2*e2)
    (1+2j)

Depending on your applications, you may wish to have the bivector be an argument to the :code:`c2s` and :code:`s2c` functions.
This allows you to map input data given in the form of complex numbers onto the planes of your choice.
For example, in three-dimensional space there are three bivector-planes; :math:`e_{12}, e_{23}` and :math:`e_{13}`, so there are many bivectors which could be interpreted as the unit imaginary.

Complex numbers mapped in this way can be used to enact rotations within the specified planes.

.. code-block:: python

    >>> alg = Algebra(3)
    >>> globals().update(alg.blades)
    >>> def c2s(z, B):
    ...     """ Convert a complex number to a spinor in the plane of the unit bivector B. """
    ...     return z.real + z.imag*B
    >>> def s2c(S, B):
    ...     """ Convert a spinor in the plane of the unit bivector B to a complex number. """
    ...     return complex(S.e, (S.grade(2) | ~B).e)
    >>> c2s(1+2j, e23)
    1.0 + 2.0 𝐞₂₃
    >>> c2s(3+4j, e13)
    3.0 + 4.0 𝐞₁₃
    >>> s2c(c2s(3+4j, e13), e13)
    (3+4j)

This brings us to the subject of quaternions, which are used to handle rotations in three dimensions much like complex numbers do in two dimensions. With geometric algebra, they are just spinors acting in a different geometry.

Quaternions
-----------

.. note::
    There is support for quaternions in numpy through the package `quaternion <https://github.com/moble/quaternion>`_.

For some reason people think quaternions (`wiki page <https://en.wikipedia.org/wiki/Quaternion>`_) are mystical or something.
They are just spinors in a three-dimensional geometric algebra.

We can explicitly label the bivectors :code:`i`, :code:`j`, and :code:`k`.

.. code-block:: python

    >>> i, j, k = e23, e13, e12

This leads to the commutation relations familiar to quaternion users

.. code-block:: python

    >>> units = {'i': i, 'j': j, 'k': k}
    >>> names = {str(i): 'i', str(j): 'j', str(k): 'k', str(-i): '-i', str(-j): '-j', str(-k): '-k'}
    >>> for m in units:
    ...     for n in units:
    ...         product = str(units[m] * units[n])
    ...         print(f'{m}*{n} = {names.get(product, product)}')
    i*i = -1
    i*j = k
    i*k = -j
    j*i = -k
    j*j = -1
    j*k = i
    k*i = j
    k*j = -i
    k*k = -1

Quaternion data could be stored in a variety of ways. Assuming you have the scalar components for the quaternion, all you will need to do is map each component to the correct bivector.

.. code-block:: python

    >>> def q2S(*q):
    ...     """ Convert quaternion coefficients to a spinor. """
    ...     return q[0] + q[1]*i + q[2]*j + q[3]*k

Then all the quaternion computations can be done using GA

.. code-block:: python

    >>> q1 = q2S(1, 2, 3, 4)
    >>> q1
    1 + 4 𝐞₁₂ + 3 𝐞₁₃ + 2 𝐞₂₃

This prints the :math:`i, j` and :math:`k` components in reverse order, but whatever,

.. code-block:: python

    >>> q1.grade(0)  # 'scalar' part
    1
    >>> q1.grade(2)  # 'vector' part (more like bivector part!)
    4 𝐞₁₂ + 3 𝐞₁₃ + 2 𝐞₂₃

*Quaternion conjugation* is implemented with reversion

.. code-block:: python

    >>> ~q1
    1 + -4 𝐞₁₂ + -3 𝐞₁₃ + -2 𝐞₂₃

The norm

.. code-block:: python

    >>> abs(q1)
    5.477225575051661

Taking the :code:`dual()` of the "vector" part actually returns a vector,

.. code-block:: python

    >>> q1.grade(2).dual()
    2 𝐞₁ + -3 𝐞₂ + 4 𝐞₃

The minus sign appears because :code:`e23, e13, e12` are the duals of :math:`e_1, -e_2, e_3`, which is a left-handed frame.

.. warning::
    Because of this, :code:`q2S(...) >> v` does not reproduce the standard quaternion rotation of :math:`v` in the right-handed frame :math:`e_1, e_2, e_3`.
    To import rotation quaternions, use :code:`i, j, k = -e23, e13, -e12` instead, which satisfy the same commutation relations.

The quaternion product is the geometric product

.. code-block:: python

    >>> q1 = q2S(1, 2, 3, 4)
    >>> q2 = q2S(5, 6, 7, 8)
    >>> q1 * q2
    -60 + 24 𝐞₁₂ + 30 𝐞₁₃ + 12 𝐞₂₃

If you want to keep using names like :math:`i, j` and :math:`k` to label the planes in 3D space, ok.
If you think it makes more sense to use the consistent and transparent approach provided by GA, we think you have good taste.
If we make this switch, the :code:`q2S()` function will be changed to

.. code-block:: python

    >>> def q2S(*q):
    ...     """ Convert quaternion coefficients to a spinor. """
    ...     return q[0] + q[1]*e23 + q[2]*e13 + q[3]*e12
    >>> q2S(1, 2, 3, 4)
    1 + 4 𝐞₁₂ + 3 𝐞₁₃ + 2 𝐞₂₃

*Adapted from the clifford documentation, see* :doc:`credits`.
