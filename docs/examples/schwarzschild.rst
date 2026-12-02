Schwarzschild curvature from the gauge connection
=================================================

Lasenby, Doran and Gull describe the vacuum Schwarzschild solution by a bivector-valued connection :math:`\omega(a)`. We can differentiate that connection and then check the result against their closed expression for the Riemann tensor. Work in spacetime algebra with signature :math:`(+---)`, mass :math:`M>0` and radius :math:`r>0`.

In the paper's Newtonian gauge, put :math:`u=\sqrt{2M/r}`. Equations (6.16), (6.46–47) and (6.74–79) give :math:`\omega(e_t)=0`, :math:`\omega(e_r)=u\,e_r e_t/(2r)`, and :math:`\omega(v)=-u\,v e_t/r` for each spatial :math:`v` perpendicular to :math:`e_r`. By linearity these three values determine the connection on any vector :math:`a`.

The connection depends on position through :math:`u` and the spatial unit vector :math:`e_r`. Use the vector argument :math:`y=u e_t+e_r` to carry both. Write :math:`a_s=a-(a\cdot e_t)e_t` and :math:`a_r=-a\cdot e_r`. In this gauge the spatial displacement along :math:`L_a` is :math:`a_s-u(a\cdot e_t)e_r`. Its radial component gives :math:`L_a r=a_r-u(a\cdot e_t)`, and its transverse component gives :math:`L_a e_r=(a_s-a_r e_r)/r`. Differentiating :math:`u` gives :math:`L_a u=-u L_a r/(2r)`. These determine the direction :math:`L_a y` to pass to Kingdon.

::

    >>> from kingdon import Algebra, Vector
    >>> sta = Algebra(1, 3)
    >>> et, er, etheta, ephi = sta.frame
    >>> M = 1
    >>> def radial_parts(a, y):
    ...     u = y | et
    ...     radial = y - u * et
    ...     spatial = a - (a | et) * et
    ...     ar = -(a | radial)
    ...     return u, radial, spatial, ar
    ...
    >>> @sta.add_operator(symbolic=True)
    ... def omega(a: Vector, y: Vector):
    ...     u, radial, spatial, ar = radial_parts(a, y)
    ...     inv_r = u * u / (2 * M)
    ...     return (3 * ar * radial / 2 - spatial) * et * u * inv_r
    ...
    >>> @sta.add_operator(symbolic=True)
    ... def L_y(a: Vector, y: Vector):
    ...     u, radial, spatial, ar = radial_parts(a, y)
    ...     inv_r = u * u / (2 * M)
    ...     dr = ar - u * (a | et)
    ...     return (spatial - ar * radial - et * u * dr / 2) * inv_r
    ...

For constant argument vectors :math:`a,b`, the frame derivatives satisfy :math:`[L_a,L_b]=L_c`, with :math:`c=a\cdot\omega(b)-b\cdot\omega(a)`. Equation (4.48) includes the correction from this bracket:

.. math::

    \mathcal R(a\wedge b)
    = L_a\omega(b)-L_b\omega(a)+\omega(a)\times\omega(b)-\omega(c).

::

    >>> @sta.add_operator(symbolic=True)
    ... def curvature(a: Vector, b: Vector, y: Vector):
    ...     wa, wb = omega(a, y), omega(b, y)
    ...     c = (a | wb) - (b | wa)
    ...     dy = sta.derivative(None, y)
    ...     La, Lb = L_y(a, y) | dy, L_y(b, y) | dy
    ...     return (La * omega)(b) - (Lb * omega)(a) + wa.cp(wb) - omega(c, y)
    ...

The independent check is Eq. (6.73), with :math:`\sigma_r=e_r e_t`:

.. math::

    \mathcal R(B)=-\frac{M}{2r^3}\left(B+3\sigma_r B\sigma_r\right).

The radial spacetime bivector and its dual have eigenvalue :math:`-2M/r^3`. The other four basis bivectors have eigenvalue :math:`M/r^3`. Agreement on all six determines the linear function on every spacetime bivector. Its Ricci contraction :math:`\partial_a\cdot\mathcal R(a\wedge b)` vanishes in vacuum, even though its Riemann bivector is nonzero.

::

    >>> from itertools import combinations
    >>> r = 8
    >>> y = (2 * M / r)**0.5 * et + er
    >>> sigma_r = er * et
    >>> R = curvature(None, None, y)
    >>> @sta.add_operator(symbolic=True)
    ... def schwarzschild(B):
    ...     return -(B + 3 * sigma_r * B * sigma_r) * M / (2 * r**3)
    ...
    >>> for a, b in combinations(sta.frame, 2):
    ...     assert R(a, b) == schwarzschild(a ^ b)
    ...
    >>> @sta.add_operator(symbolic=True)
    ... def R_ab(a: Vector, b: Vector):
    ...     return schwarzschild(a ^ b)
    ...
    >>> Ric = sta.derivative(et) | R_ab
    >>> for b in sta.frame:
    ...     assert sum(reciprocal | R(a, b)
    ...                for a, reciprocal in zip(sta.frame, sta.reciprocal_frame)) == Ric(b) == 0
    ...

The sum contracts the connection-derived curvature directly. The vector derivative takes the same contraction of the closed expression. Since ``R_ab`` is linear in its first argument, its derivative has the same value at every base point, including ``et``. `Lasenby, Doran and Gull, Gravity, Gauge Theories and Geometric Algebra, §§4.1, 4.3, 5.3 and 6 <https://arxiv.org/abs/gr-qc/0405033v1>`_
