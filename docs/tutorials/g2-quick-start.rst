================
Quick Start (ℝ₂)
================

This page gives a terse introduction to using :code:`kingdon`, using a two-dimensional geometric algebra as the context.

Setup
-----

First, import :code:`kingdon` and instantiate a two-dimensional algebra :math:`\mathbb{R}_2`,

.. code-block:: python

    >>> from kingdon import Algebra
    >>> alg = Algebra(2)  # creates a 2-dimensional geometric algebra

Inspect the names of the basis blades. Here :code:`e` is the scalar :math:`1`.

.. code-block:: python

    >>> list(alg.blades)
    ['e', 'e1', 'e2', 'e12']

.. note::
    Multivectors are shown the way IPython displays them as text. In a plain Python session, use :code:`print` to get the same output.

Assign blades to variables

.. code-block:: python

    >>> e1 = alg.blades.e1
    >>> e2 = alg.blades.e2
    >>> e12 = alg.blades.e12

Basics
------

.. code-block:: python

    >>> e1 * e2  # geometric product
    1 𝐞₁₂
    >>> e1 | e2  # inner product
    0
    >>> e1 ^ e2  # outer product
    1 𝐞₁₂

Reflection
----------

.. code-block:: python

    >>> a = e1 + e2  # the vector
    >>> n = e1       # the reflector
    >>> -n * a * n.inv()  # reflect `a` in hyperplane normal to `n`
    -1.0 𝐞₁ + 1.0 𝐞₂

When :code:`n` is normalized, :code:`kingdon` has a shorthand for this:

.. code-block:: python

    >>> n >> a
    -1 𝐞₁ + 1 𝐞₂

Rotation
--------

.. code-block:: python

    >>> from math import pi
    >>> R = (-pi/4 * e12).exp()  # enacts rotation by pi/2
    >>> R
    0.707 + -0.707 𝐞₁₂
    >>> R * (e1 + 2*e2) * ~R  # rotate e1 + 2*e2 by pi/2 in the e12-plane
    -2.0 𝐞₁ + 1.0 𝐞₂

The same shorthand works for rotors:

.. code-block:: python

    >>> R >> (e1 + 2*e2)
    -2.0 𝐞₁ + 1.0 𝐞₂

Continue with :doc:`g3-algebra-of-space` for a more detailed look.

*Adapted from the clifford documentation, see* :doc:`credits`.
