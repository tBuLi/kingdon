The shape bivector and the covariant derivative
===============================================

Let :math:`I(x)` be the unit tangent blade of an embedded manifold at :math:`x`, and let :math:`a` be a tangent vector there. Hestenes defines the shape bivector by differentiating the blade along :math:`a`:

.. math::

    S_a = I^{-1}(a\cdot\partial)I.

On the unit sphere in Euclidean 3-space the tangent blade is a bivector. Choose its orientation by setting :math:`I(x)=x\,e_{123}` for unit :math:`x`. Differentiation along a tangent direction only uses the values of this field to first order on the sphere.

::

    >>> from kingdon import Algebra, Vector
    >>> alg = Algebra(3)
    >>> e1, e2, e3 = alg.frame
    >>> @alg.add_operator(symbolic=True)
    ... def I(x: Vector):
    ...     return x * alg.pss
    ...
    >>> @alg.add_operator(symbolic=True)
    ... def S(a: Vector, x: Vector):
    ...     return I(x).inv() * ((a | alg.derivative(x)) * I)
    ...
    >>> x, a, b = e1, e2, e3
    >>> assert S(None, x)(a) == S(a, None)(x) == e1 ^ e2
    >>> assert S(b, x) == e1 ^ e3

Both arguments of ``S`` are open. Fixing the point gives a function of direction, while fixing the direction gives a function to evaluate at points where that direction is tangent.

For a tangent multivector field :math:`A`, write :math:`D` for the covariant derivative and :math:`D_a A=(a\cdot D)A` for its action along :math:`a`. The ordinary directional derivative :math:`(a\cdot\partial)A` measures change in the ambient algebra. Even when :math:`A` stays tangent, part of that change comes from the turning of the tangent blade itself. The shape bivector accounts for this part through the commutator :math:`A\times S_a`. Thus the ordinary derivative splits as

.. math::

    (a\cdot\partial)A = D_a A + A\times S_a.

Equivalently, the correction added to the ordinary derivative is :math:`S_a\times A`, since reversing the commutator reverses its sign. Tangent projection gives the same covariant derivative. For the unit tangent blade :math:`I=I(x)`,

.. math::

    D_a A = (a\cdot\partial)A + S_a\times A
          = P_x\big((a\cdot\partial)A\big),
    \qquad P_x(B)=(B\mathbin{\rfloor} I)\,I^{-1}.

For the tangent vector field :math:`A(x)=x\times(e_{12}+e_{23})` at :math:`x=e_1` along :math:`a=e_2`, the ordinary derivative is :math:`e_3-e_1`. Here :math:`S_a=e_{12}` and :math:`A(x)=e_2`, so the correction :math:`S_a\times A(x)=e_1` leaves :math:`D_a A=e_3`.

::

    >>> @alg.add_operator(symbolic=True)
    ... def P(B, x: Vector):
    ...     Ix = I(x)
    ...     return B.lc(Ix) * Ix.inv()
    ...
    >>> @alg.add_operator(symbolic=True)
    ... def A(x: Vector):
    ...     return x.cp(e1 * e2 + e2 * e3)
    ...
    >>> @alg.add_operator(symbolic=True)
    ... def DA(a: Vector, x: Vector):
    ...     return P((a | alg.derivative(x)) * A, x)
    ...
    >>> dA = (a | alg.derivative(x)) * A
    >>> assert dA == e3 - e1
    >>> assert S(a, x).cp(A(x)) == e1
    >>> assert DA(a, x) == dA + S(a, x).cp(A(x)) == e3

Curvature from the shape bivectors
----------------------------------

Equation (19.9) forms the shape commutator :math:`C(a\wedge b)=S_a\times S_b`. Its tangent projection gives the Riemann bivector :math:`R(a\wedge b)=P_x(C(a\wedge b))`. At the point above, :math:`e_{12}e_{13}=-e_{23}` and :math:`e_{13}e_{12}=e_{23}`. Their half-difference is already tangent, so the projection preserves its sign.

::

    >>> @alg.add_operator(symbolic=True)
    ... def R_surface(a: Vector, b: Vector, x: Vector):
    ...     return P(S(a, x).cp(S(b, x)), x)
    ...
    >>> assert R_surface(a, b, x) == -(a ^ b)
    >>> assert R_surface(b, a, x) == a ^ b

This sign follows the operand order of (19.9). The hypersurface curvature formula printed on p. 13 gives the opposite sign on the unit sphere. `Hestenes, The Shape of Differential Geometry in Geometric Calculus, §§19.6–19.7 <https://davidhestenes.net/geocalc/pdf/Shape%20in%20GC-2012.pdf>`_
