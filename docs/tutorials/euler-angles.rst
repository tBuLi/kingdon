===========================================================
Rotations in Space: Euler Angles, Matrices, and Quaternions
===========================================================

This page demonstrates how to use :code:`kingdon` to implement rotations in three dimensions using Euler angles, rotation matrices and quaternions.
All of these forms are derived from the more general rotor form, which is provided by GA.
Conversion from the rotor form to a matrix representation is shown, and takes about three lines of code.
We start with Euler angles.

Euler Angles with Rotors
------------------------

A common way to parameterize rotations in three dimensions is through `Euler Angles <https://en.wikipedia.org/wiki/Euler_angles>`_.

    Any orientation can be achieved by composing three elemental rotations.
    The elemental rotations can either occur about the axes of the fixed coordinate system (*extrinsic rotations*) or about the axes of a rotating coordinate system, which is initially aligned with the fixed one, and modifies its orientation after each elemental rotation (*intrinsic rotations*).

    -- wikipedia

The animation below shows an intrinsic rotation model as each elemental rotation is applied.
Label the left, right, and vertical blue axes as :math:`e_1, e_2,` and :math:`e_3`, respectively.
The series of rotations can be described:

1. rotate about the :math:`e_3`-axis
2. rotate about the rotated :math:`e_1`-axis, call it :math:`e_1^{'}`
3. rotate about the twice rotated :math:`e_3`-axis, call it :math:`e_3^{''}`

So the elemental rotations are about the :math:`e_3, e_{1}^{'}, e_3^{''}`-axes, respectively.

.. figure:: /_static/Euler2a.gif
   :alt: Animation of three intrinsic elemental rotations
   :align: center

   `Euler2a.gif <https://commons.wikimedia.org/wiki/File:Euler2a.gif>`_ by Juansempere, modified by Xavax, licensed under `CC BY-SA 3.0 <https://creativecommons.org/licenses/by-sa/3.0>`_.

Following Sec. 2.7.5 from [DoranLasenby]_, we first rotate an angle :math:`\phi` about the
:math:`e_3`-axis, which is equivalent to rotating in the :math:`e_{12}`-plane. This is done with the rotor

.. math::

    R_{\phi} = e^{-\frac{\phi}{2} e_{12}}

Next we rotate about the rotated :math:`e_1`-axis, which we label :math:`e_1^{'}`. To find where this is, we can rotate the axis,

.. math::

    e_1^{'} = R_{\phi} e_1 \tilde{R_{\phi}}

The plane corresponding to this axis is found by multiplying :math:`e_1^{'}` with the pseudoscalar :math:`I`

.. math::

    I R_{\phi} e_1 \tilde{R_{\phi}} = R_{\phi} e_{23} \tilde{R_{\phi}}

where we have made use of the fact that the pseudoscalar commutes in :math:`\mathbb{R}_3`. Using this result, the second rotation by angle :math:`\theta` about the :math:`e_1^{'}`-axis is then

.. math::

    R_{\theta} = e^{-\frac{\theta}{2} R_{\phi} e_{23} \tilde{R_{\phi}}}

However, noting that

.. math::

    e^{R_{\phi} e_{23} \tilde{R_{\phi}}} = R_{\phi} e^{e_{23}} \tilde{R_{\phi}}

allows us to write the second rotation by angle :math:`\theta` about the :math:`e_1^{'}`-axis as

.. math::

    R_{\theta} = R_{\phi} e^{-\frac{\theta}{2}e_{23}} \tilde{R_{\phi}}

So, the combination of the first two elemental rotations equals

.. math::

    R_{\theta} R_{\phi} &= R_{\phi} e^{-\frac{\theta}{2}e_{23}} \tilde{R_{\phi}} R_{\phi} \\
    &= e^{-\frac{\phi}{2} e_{12}}e^{-\frac{\theta}{2} e_{23}}

This pattern can be extended to the third elemental rotation of angle :math:`\psi` about the twice-rotated :math:`e_3`-axis, creating the total rotor

.. math::

    R = e^{-\frac{\phi}{2} e_{12}} e^{-\frac{\theta}{2} e_{23}} e^{-\frac{\psi}{2} e_{12}}

Implementation of Euler Angles
------------------------------

First, we initialize the algebra and assign the variables

.. code-block:: python

    >>> from math import pi
    >>> from kingdon import Algebra
    >>> alg = Algebra(3)  # create a 3-dimensional geometric algebra
    >>> globals().update(alg.blades)  # lazy way to put entire basis in the namespace

Next we define a function to produce a rotor given Euler angles

.. code-block:: python

    >>> def R_euler(phi, theta, psi):
    ...     Rphi = (-phi/2 * e12).exp()
    ...     Rtheta = (-theta/2 * e23).exp()
    ...     Rpsi = (-psi/2 * e12).exp()
    ...     return Rphi * Rtheta * Rpsi

For example, using this to create a rotation similar to that shown in the animation above,

.. code-block:: python

    >>> R = R_euler(pi/4, pi/4, pi/4)
    >>> R
    0.653 + -0.653 𝐞₁₂ + -0.383 𝐞₂₃

Convert to Quaternions
----------------------

A rotor in 3D space **is** a *unit quaternion*, and so we have essentially created a function that converts Euler angles to quaternions.
All you need to do is interpret the bivectors as :math:`i, j,` and :math:`k`'s.
See :ref:`Interfacing Other Mathematical Systems <tutorials/interfacing-other-math-systems:Quaternions>` for more on quaternions.

Convert to Rotation Matrix
--------------------------

The matrix representation for a rotation can be defined as the result of rotating an orthonormal frame.
Rotating an orthonormal frame can be done easily,

.. code-block:: python

    >>> A = [e1, e2, e3]  # initial orthonormal frame
    >>> B = [R >> a for a in A]  # resultant frame after rotation
    >>> print(*B, sep='\n')
    0.146 𝐞₁ + 0.854 𝐞₂ + 0.5 𝐞₃
    -0.854 𝐞₁ + -0.146 𝐞₂ + 0.5 𝐞₃
    0.5 𝐞₁ + -0.5 𝐞₂ + 0.707 𝐞₃

The components of this frame **are** the rotation matrix, so we just enter the frame components as columns into a matrix.

.. code-block:: python

    >>> import numpy as np
    >>> M = np.array([[float(a | b) for b in B] for a in A])
    >>> M  # rows correspond to A, columns to B
    array([[ 0.14644661, -0.85355339,  0.5       ],
           [ 0.85355339, -0.14644661, -0.5       ],
           [ 0.5       ,  0.5       ,  0.70710678]])

That's a rotation matrix. We can compare transforming the vector :math:`e_1 + 2e_2` via the rotor and via the matrix:

.. code-block:: python

    >>> R >> (e1 + 2*e2)
    -1.56 𝐞₁ + 0.561 𝐞₂ + 1.5 𝐞₃
    >>> M @ np.array([1, 2, 0])
    array([-1.56066017,  0.56066017,  1.5       ])

Convert a Rotation Matrix to a Rotor
------------------------------------

In three dimensions, there is a simple formula which can be used to directly transform a rotation matrix into a rotor, as described in Sec. 4.3.3 of [DoranLasenby]_.
For arbitrary dimensions you have to use a different algorithm.
Given a rotor :math:`R` which transforms an orthonormal frame :math:`A=\{a_k\}` into :math:`B=\{b_k\}` as such,

.. math::

    b_k = Ra_k\tilde{R}

:math:`R` is given by

.. math::

    R = \pm \frac{1 + \sum_k b_ka_k}{\left|1 + \sum_k b_ka_k\right|}

.. note::
    Both signs enact the same rotation. The formula breaks down for rotations by :math:`\pi`, for which the numerator is zero.

So, if you want to convert from a rotation matrix into a rotor, start by converting the columns of the matrix :code:`M` into a frame :math:`B`.

.. code-block:: python

    >>> B = [alg.vector(column) for column in M.T]
    >>> print(*B, sep='\n')
    0.146 𝐞₁ + 0.854 𝐞₂ + 0.5 𝐞₃
    -0.854 𝐞₁ + -0.146 𝐞₂ + 0.5 𝐞₃
    0.5 𝐞₁ + -0.5 𝐞₂ + 0.707 𝐞₃

Then implement the formula

.. code-block:: python

    >>> R = 1 + sum(b * a for a, b in zip(A, B))
    >>> R = R / abs(R)
    >>> R
    0.653 + -0.653 𝐞₁₂ + -0.383 𝐞₂₃

which matches the original rotor

.. code-block:: python

    >>> R_euler(pi/4, pi/4, pi/4)
    0.653 + -0.653 𝐞₁₂ + -0.383 𝐞₂₃

*Adapted from the clifford documentation, see* :doc:`credits`.

.. [DoranLasenby] Chris Doran and Anthony Lasenby, *Geometric Algebra for Physicists*, Cambridge University Press, 2003.
