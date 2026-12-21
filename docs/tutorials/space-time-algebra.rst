==================
Space Time Algebra
==================

Intro
-----

This page demonstrates how to use :code:`kingdon` to work with Space Time Algebra.
The Pauli algebra of space :math:`\mathbb{R}_3`, and Dirac algebra of space-time :math:`\mathbb{R}_{1,3}`, are related using the *spacetime split*.
The split is implemented by a small function which maps the even blades in :math:`\mathbb{R}_{1,3}` to the blades in :math:`\mathbb{R}_3`.
This *split* allows a spacetime bivector :math:`F` to be broken up into relative electric and magnetic fields in space.
Lorentz transformations are implemented as rotations in :math:`\mathbb{R}_{1,3}`, and the effects on the relative fields are computed with the split.

Setup
-----

First we import :code:`kingdon`, and instantiate the two algebras.
The blades of both algebras are called :math:`e`, so we name the basis vectors of :math:`\mathbb{R}_{1,3}` with a :math:`d`, and those of :math:`\mathbb{R}_3` with a :math:`p`.
Although unconventional, it is easier to read and to translate into code.

.. code-block:: python

    >>> from math import pi
    >>> from kingdon import Algebra
    >>> D = Algebra(1, 3, start_index=0)  # Dirac Algebra
    >>> P = Algebra(3)  # Pauli Algebra
    >>> d0, d1, d2, d3 = (D.blades[b] for b in ['e0', 'e1', 'e2', 'e3'])
    >>> p1, p2, p3 = (P.blades[b] for b in ['e1', 'e2', 'e3'])
    >>> d0 * d0
    1
    >>> d1 * d1
    -1

The Space Time Split
--------------------

The two algebras can be related by the spacetime split.
The bivectors in :math:`\mathbb{R}_{1,3}` which contain the time direction are identified with the vectors in :math:`\mathbb{R}_3`,

.. math::

    p_i = d_i d_0

.. image:: /_static/split.svg
   :class: kd-diagram
   :alt: The map from the blades of D to the blades of P
   :align: center

This fixes the remaining blades as well. For example :math:`p_1 p_2 = d_1 d_0 d_2 d_0 = d_2 d_1`, so :math:`p_{12}` is identified with :math:`d_{21}`, and
:math:`p_{123}` with :math:`d_{0123}`. The scalars in each algebra are equated. As a function this becomes

.. code-block:: python

    >>> def D2P(X):
    ...     """ Map an even multivector in D to a multivector in P. """
    ...     return P.multivector(
    ...         e=X.e,
    ...         e1=X.e10, e2=X.e20, e3=X.e30,
    ...         e12=X.e21, e13=X.e31, e23=X.e32,
    ...         e123=X.e0123,
    ...     )

Note that :code:`X.e10` is the coefficient of :math:`d_{10} = -d_{01}`: :code:`kingdon` takes care of the sign. The inverse reads the same table the other way around

.. code-block:: python

    >>> def P2D(x):
    ...     """ Map a multivector in P to an even multivector in D. """
    ...     return D.multivector(
    ...         e=x.e,
    ...         e01=-x.e1, e02=-x.e2, e03=-x.e3,
    ...         e12=-x.e12, e13=-x.e13, e23=-x.e23,
    ...         e0123=x.e123,
    ...     )

Splitting a space-time vector (an event)
----------------------------------------

A vector in :math:`\mathbb{R}_{1,3}` represents a unique place in space and time, i.e. an event.
To illustrate the split, create an event :math:`X`.

.. code-block:: python

    >>> X = D.vector([4, 1, 2, 3])
    >>> X
    4 𝐞₀ + 1 𝐞₁ + 2 𝐞₂ + 3 𝐞₃

This can be *split* into time and space components by multiplying with the time-vector :math:`d_0`,

.. code-block:: python

    >>> X * d0
    4 + -1 𝐞₀₁ + -2 𝐞₀₂ + -3 𝐞₀₃

and applying the map, which results in a scalar+vector in :math:`\mathbb{R}_3`

.. code-block:: python

    >>> x = D2P(X * d0)
    >>> x
    4 + 1 𝐞₁ + 2 𝐞₂ + 3 𝐞₃

The space and time components can be separated by grade projection,

.. code-block:: python

    >>> x.grade(0)  # the time component
    4
    >>> x.grade(1)  # the space component
    1 𝐞₁ + 2 𝐞₂ + 3 𝐞₃

We therefore define a :code:`split()` function that acts on both vectors and bivectors in :math:`\mathbb{R}_{1,3}`, by multiplying only the odd part with :math:`d_0`.
Splitting a spacetime bivector will be treated in the next section.

.. code-block:: python

    >>> def split(X):
    ...     return D2P(X.grade(1, 3)*d0 + X.grade(0, 2, 4))
    >>> split(X)
    4 + 1 𝐞₁ + 2 𝐞₂ + 3 𝐞₃

The split of a vector can be inverted by applying the inverse map, and multiplying by :math:`d_0`

.. code-block:: python

    >>> P2D(split(X)) * d0
    4 𝐞₀ + 1 𝐞₁ + 2 𝐞₂ + 3 𝐞₃

Splitting a Bivector
--------------------

Given a bivector :math:`F` in :math:`\mathbb{R}_{1,3}`,

.. code-block:: python

    >>> F = D.bivector(e01=1, e02=2, e03=3, e12=4, e13=5, e23=6)
    >>> F
    1 𝐞₀₁ + 2 𝐞₀₂ + 3 𝐞₀₃ + 4 𝐞₁₂ + 5 𝐞₁₃ + 6 𝐞₂₃

:math:`F` *splits* into a vector/bivector in :math:`\mathbb{R}_3`

.. code-block:: python

    >>> split(F)
    -1 𝐞₁ + -2 𝐞₂ + -3 𝐞₃ + -4 𝐞₁₂ + -5 𝐞₁₃ + -6 𝐞₂₃

If :math:`F` is interpreted as the electromagnetic bivector, the electric and magnetic fields can be separated by grade

.. code-block:: python

    >>> E = split(F).grade(1)
    >>> iB = split(F).grade(2)
    >>> E
    -1 𝐞₁ + -2 𝐞₂ + -3 𝐞₃
    >>> iB
    -4 𝐞₁₂ + -5 𝐞₁₃ + -6 𝐞₂₃

Lorentz Transformations
-----------------------

Lorentz transformations are rotations in :math:`\mathbb{R}_{1,3}`, which are implemented with rotors.
A rotor in :math:`\mathbb{R}_{1,3}` will, in general, have scalar, bivector, and quadvector components.
We build one out of a *boost* in the :math:`p_1`-direction, whose bivector contains the time direction, and an ordinary rotation in space

.. code-block:: python

    >>> boost = (0.5 * d1*d0).exp()
    >>> rotation = (-pi/6 * (d2*d1 + d3*d2)).exp()
    >>> R = boost * rotation
    >>> R
    0.832 + -0.385 𝐞₀₁ + 0.249 𝐞₀₂ + 0.538 𝐞₁₂ + 0.538 𝐞₂₃ + -0.249 𝐞₀₁₂₃

.. note::
    :code:`exp()` only supports simple bivectors, i.e. those that square to a scalar.
    This is why the boost and the rotation are exponentiated separately.

In this way, the effect of a Lorentz transformation on the electric and magnetic fields can be computed by rotating the bivector with :math:`F \rightarrow RF\tilde{R}`

.. code-block:: python

    >>> F_ = (R * F * ~R).grade(2)
    >>> F_
    0.502 𝐞₀₁ + -0.264 𝐞₀₂ + 4.27 𝐞₀₃ + 0.699 𝐞₁₂ + 2.63 𝐞₁₃ + 8.61 𝐞₂₃

The grade projection only serves to remove rounding errors, since the result is always a bivector. Then splitting into :math:`E` and :math:`B` fields

.. code-block:: python

    >>> split(F_).grade(1)  # E
    -0.502 𝐞₁ + 0.264 𝐞₂ + -4.27 𝐞₃
    >>> split(F_).grade(2)  # iB
    -0.699 𝐞₁₂ + -2.63 𝐞₁₃ + -8.61 𝐞₂₃

Lorentz Invariants
------------------

The square of a bivector :math:`F` consists of a scalar and a pseudoscalar. Both commute with the rotor :math:`R`, so :math:`F^2` is invariant under Lorentz transformations.

.. code-block:: python

    >>> F * F
    -63 + 16 𝐞₀₁₂₃
    >>> (F_ * F_).grade(0, 4)  # again without the rounding errors
    -63.0 + 16.0 𝐞₀₁₂₃

It can be related to the :math:`E` and :math:`B` fields in :math:`\mathbb{R}_3` through the split. With :math:`i = p_{123}` we have :math:`F = E + iB`, and therefore

.. math::

    F^2 = E^2 - B^2 + 2i \, E \cdot B

.. code-block:: python

    >>> i = p1 * p2 * p3
    >>> B = -i * iB
    >>> E*E - B*B + 2*i*(E | B)
    -63 + 16 𝐞₁₂₃
    >>> split(F * F)
    -63 + 16 𝐞₁₂₃

*Adapted from the clifford documentation, see* :doc:`credits`.
