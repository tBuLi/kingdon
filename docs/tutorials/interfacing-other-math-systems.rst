======================================
Interfacing Other Mathematical Systems
======================================

Geometric Algebra is known as a *universal algebra* because it subsumes several other mathematical systems.
Complex numbers and quaternions can be subsumed as the even subalgebras of 2 and 3 dimensional geometric algebras, respectively.
Split-complex numbers, dual numbers, dual quaternions, Pauli matrices and Dirac spinors fit in the same way.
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

`Quaternions <https://en.wikipedia.org/wiki/Quaternion>`_ are the even subalgebra of :math:`\mathbb{R}_3`, i.e. the spinors in three dimensions.
The units :math:`i, j` and :math:`k` are the three bivectors, with signs chosen such that a quaternion and its spinor describe the same rotation

.. code-block:: python

    >>> i, j, k = -e23, e13, -e12

These satisfy the multiplication table of the quaternions, :math:`i^2=j^2=k^2=ijk=-1`

.. code-block:: python

    >>> print(i*i, j*j, k*k, i*j*k)
    -1 -1 -1 -1
    >>> i*j == k, j*k == i, k*i == j
    (True, True, True)

To convert a quaternion to a spinor, multiply each coefficient with its bivector. To convert back, read off the coefficients with the same signs.

.. code-block:: python

    >>> def q2S(q):
    ...     """ Convert quaternion coefficients (w, x, y, z) to a spinor. """
    ...     return q[0] + q[1]*i + q[2]*j + q[3]*k
    >>> def S2q(S):
    ...     """ Convert a spinor to quaternion coefficients (w, x, y, z). """
    ...     return S.e, -S.e23, S.e13, -S.e12
    >>> q2S((1, 2, 3, 4))
    1 + -4 𝐞₁₂ + 3 𝐞₁₃ + -2 𝐞₂₃
    >>> S2q(q2S((1, 2, 3, 4)))
    (1, 2, 3, 4)

The quaternion product is the geometric product, and quaternion conjugation is reversion

.. code-block:: python

    >>> S2q(q2S((1, 2, 3, 4)) * q2S((5, 6, 7, 8)))
    (-60, 12, 30, 24)
    >>> S2q(~q2S((1, 2, 3, 4)))
    (1, -2, -3, -4)

See :doc:`euler-angles` for how to rotate vectors with them.

Split-Complex Numbers
---------------------

`Split-complex numbers <https://en.wikipedia.org/wiki/Split-complex_number>`_, also known as hyperbolic numbers, are written :math:`a+bj` with :math:`j^2=+1`.
They are the even subalgebra of :math:`\mathbb{R}_{1,1}`, just like the complex numbers are the even subalgebra of :math:`\mathbb{R}_{2}`.
The only difference is that one of the basis vectors now squares to :math:`-1`, which makes the bivector square to :math:`+1`.

.. code-block:: python

    >>> alg = Algebra(1, 1)
    >>> globals().update(alg.blades)
    >>> e12 * e12
    1
    >>> (3 + 2*e12) * (1 + 4*e12)
    11 + 14 𝐞₁₂

Conjugation is again reversion, and gives the indefinite norm :math:`a^2-b^2`

.. code-block:: python

    >>> z = 3 + 2*e12
    >>> (z * ~z).grade(0)
    5

Where the exponential of :math:`i` yields a rotation, the exponential of :math:`j` yields a hyperbolic rotation, :math:`e^{\varphi j}=\cosh\varphi+j\sinh\varphi`.
In physics this is a Lorentz boost with rapidity :math:`\varphi`, see :doc:`space-time-algebra`.

.. code-block:: python

    >>> (0.5 * e12).exp()
    1.13 + 0.521 𝐞₁₂

Dual Numbers
------------

`Dual numbers <https://en.wikipedia.org/wiki/Dual_number>`_ are written :math:`a+b\varepsilon` with :math:`\varepsilon^2=0`.
This is the geometric algebra with a single null basis vector, which :code:`kingdon` calls :math:`e_0`.

.. code-block:: python

    >>> alg = Algebra(0, 0, 1)
    >>> eps = alg.blades['e0']
    >>> (3 + 2*eps) * (1 + 4*eps)
    3 + 14 𝐞₀

Dual numbers are the basis of forward-mode automatic differentiation.
All higher powers of :math:`\varepsilon` vanish, so the Taylor series of a function stops after the first derivative,

.. math::

    f(x+\varepsilon)=f(x)+f'(x)\,\varepsilon

Evaluating a function at :math:`x+\varepsilon` therefore returns its value and its derivative at once.
For example, :math:`f(x)=x^3+2x` has the derivative :math:`f'(x)=3x^2+2`, so that :math:`f(2)=12` and :math:`f'(2)=14`

.. code-block:: python

    >>> def f(x):
    ...     return x**3 + 2*x
    >>> f(2 + eps)
    12 + 14 𝐞₀

Dual Quaternions
----------------

`Dual quaternions <https://en.wikipedia.org/wiki/Dual_quaternion>`_ are used in robotics and computer graphics to describe rigid body motions.
They are quaternions with dual numbers as coefficients, and form the even subalgebra of 3D projective geometric algebra (PGA), :math:`\mathbb{R}_{3,0,1}`.
The quaternion units are the bivectors we met before, with the signs that match a right-handed frame, and the dual unit is the pseudoscalar :math:`\varepsilon=-e_{0123}`.

.. code-block:: python

    >>> alg = Algebra.fromname("3DPGA")
    >>> globals().update(alg.blades)
    >>> i, j, k, eps = -e23, -e31, -e12, -e0123
    >>> i*j == k
    True
    >>> eps * i == i * eps
    True

A rotation :math:`r` followed by a translation :math:`t` is described by the dual quaternion :math:`r+\tfrac{1}{2}\varepsilon t r`, where :math:`t=t_x i+t_y j+t_z k`

.. code-block:: python

    >>> def rt2S(r, t):
    ...     """ Convert a rotation quaternion and a translation quaternion to a spinor. """
    ...     return r + 0.5 * eps * t * r

As an example, take the rotation by 120° around the diagonal :math:`(1, 1, 1)`, which sends the x-axis to the y-axis, followed by a translation over :math:`(1, 2, 3)`

.. code-block:: python

    >>> r = 0.5 * (1 + i + j + k)
    >>> t = 1*i + 2*j + 3*k
    >>> Q = rt2S(r, t)
    >>> Q
    0.5 + -1.0 𝐞₀₂ + -0.5 𝐞₀₃ + -0.5 𝐞₁₂ + -0.5 𝐞₃₁ + -0.5 𝐞₂₃ + 1.5 𝐞₀₁₂₃

The point :math:`(1, 0, 0)` is rotated to :math:`(0, 1, 0)`, and then translated to :math:`(1, 3, 3)`. The coefficient of :math:`e_0` is the homogeneous coordinate of the point.

.. code-block:: python

    >>> point = alg.upoint([1, 0, 0]).dual()
    >>> (Q >> point).undual()
    1.0 𝐞₁ + 3.0 𝐞₂ + 3.0 𝐞₃ + 1.0 𝐞₀

In PGA the same dual quaternion also transforms lines and planes, with the same :code:`>>`.

Pauli Matrices
--------------

The `Pauli matrices <https://en.wikipedia.org/wiki/Pauli_matrices>`_ :math:`\sigma_1, \sigma_2, \sigma_3` are a matrix representation of the basis vectors of :math:`\mathbb{R}_3`: they square to the identity, and anticommute.
The matrix of any other blade is the product of the matrices of its vectors.

.. code-block:: python

    >>> from functools import reduce
    >>> import numpy as np
    >>> alg = Algebra(3)
    >>> globals().update(alg.blades)
    >>> sigma = {
    ...     '1': np.array([[0, 1], [1, 0]]),
    ...     '2': np.array([[0, -1j], [1j, 0]]),
    ...     '3': np.array([[1, 0], [0, -1]]),
    ... }
    >>> pauli = {name: reduce(np.matmul, [sigma[n] for n in name[1:]], np.eye(2)) for name in alg.blades}

A multivector is converted to a matrix by summing over the blades. The other way around, each coefficient is extracted with a trace.

.. code-block:: python

    >>> def mv2pauli(X):
    ...     """ Convert a multivector to a complex 2x2 matrix. """
    ...     return sum(getattr(X, name) * M for name, M in pauli.items())
    >>> def pauli2mv(A):
    ...     """ Convert a complex 2x2 matrix to a multivector. """
    ...     return alg.multivector(**{name: np.trace(M.conj().T @ A).real / 2 for name, M in pauli.items()})
    >>> mv2pauli(1*e1 + 2*e2 + 3*e3)
    array([[ 3.+0.j,  1.-2.j],
           [ 1.+2.j, -3.+0.j]])
    >>> pauli2mv(mv2pauli(1*e1 + 2*e2 + 3*e3)).grade(1)
    1.0 𝐞₁ + 2.0 𝐞₂ + 3.0 𝐞₃

The matrix product is the geometric product

.. code-block:: python

    >>> a = 1*e1 + 2*e2 + 3*e3
    >>> b = 4*e1 + 5*e2 + 6*e3
    >>> np.allclose(mv2pauli(a) @ mv2pauli(b), mv2pauli(a * b))
    True

The well-known identity :math:`\sigma_1\sigma_2\sigma_3=i` says that the imaginary unit of the Pauli matrices is the pseudoscalar :math:`e_{123}`

.. code-block:: python

    >>> np.allclose(mv2pauli(e123), 1j * np.eye(2))
    True

.. note::
    In the space-time algebra :math:`\mathbb{R}_{1,3}`, the :math:`\sigma_k` are instead the bivectors :math:`\gamma_k\gamma_0`, which also square to :math:`+1`.
    The two views are related by the spacetime split, which maps these bivectors to the vectors of :math:`\mathbb{R}_3`, see :doc:`space-time-algebra`.

Dirac Spinors
-------------

A `Dirac spinor <https://en.wikipedia.org/wiki/Dirac_spinor>`_ is a column :math:`\psi` of four complex numbers, on which the Dirac matrices :math:`\gamma_\mu` act.
These matrices represent the basis vectors of the space-time algebra :math:`\mathbb{R}_{1,3}`. In the Dirac representation they are

.. code-block:: python

    >>> alg = Algebra(1, 3, start_index=0)
    >>> globals().update(alg.blades)
    >>> gamma = {'0': np.kron(sigma['3'], np.eye(2))}
    >>> for n in '123':
    ...     gamma[n] = np.kron(np.array([[0, -1], [1, 0]]), sigma[n])  # lower index

The eight real numbers in :math:`\psi` match the eight blades in the even subalgebra, so a Dirac spinor can be converted to an even multivector :math:`\Psi`.
We identify :math:`\psi` with the first column of the matrix of :math:`\Psi`. The first columns of the even blades are orthonormal, so the coefficients follow from inner products.

.. code-block:: python

    >>> even = [name for name in alg.blades if len(name) % 2]  # 'e', 'e01', ..., 'e0123'
    >>> column = {name: reduce(np.matmul, [gamma[n] for n in name[1:]], np.eye(4))[:, 0] for name in even}
    >>> def dirac2mv(psi):
    ...     """ Convert a Dirac spinor to an even multivector. """
    ...     return alg.multivector(**{name: np.vdot(c, psi).real for name, c in column.items()})
    >>> def mv2dirac(Psi):
    ...     """ Convert an even multivector to a Dirac spinor. """
    ...     return sum(getattr(Psi, name) * c for name, c in column.items())
    >>> psi = np.array([1+2j, 3+4j, 5+6j, 7+8j])
    >>> Psi = dirac2mv(psi)
    >>> Psi
    1.0 + -7.0 𝐞₀₁ + -8.0 𝐞₀₂ + -5.0 𝐞₀₃ + -2.0 𝐞₁₂ + -3.0 𝐞₁₃ + -4.0 𝐞₂₃ + 6.0 𝐞₀₁₂₃
    >>> np.allclose(mv2dirac(Psi), psi)
    True

The product :math:`\gamma_\mu\psi` becomes :math:`e_\mu\Psi e_0`, where the :math:`e_0` on the right keeps the result even. Multiplication by :math:`i` becomes multiplication by :math:`e_{21}` from the right

.. code-block:: python

    >>> np.allclose(mv2dirac(e1 * Psi * e0), gamma['1'] @ psi)
    True
    >>> np.allclose(mv2dirac(Psi * e2 * e1), 1j * psi)
    True

The Dirac current :math:`J^\mu=\bar\psi\gamma^\mu\psi` is the time direction :math:`e_0`, transformed by the spinor

.. code-block:: python

    >>> J = (Psi * e0 * ~Psi).grade(1)
    >>> J
    2.04e+02 𝐞₀ + 1.24e+02 𝐞₁ + -8.0 𝐞₂ + -72.0 𝐞₃

which agrees with the matrix calculation

.. code-block:: python

    >>> upper = [gamma['0'], -gamma['1'], -gamma['2'], -gamma['3']]  # raise the index
    >>> [float((psi.conj() @ gamma['0'] @ g @ psi).real) for g in upper]
    [204.0, 124.0, -8.0, -72.0]

*The sections on complex numbers and quaternions are adapted from the clifford documentation, see* :doc:`credits`.
