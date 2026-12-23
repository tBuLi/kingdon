.. rubric:: Multivectors only

.. list-table:: Binary operators on two multivectors
   :widths: 50 25 25 25
   :header-rows: 1

   * - Operation
     - Expression
     - Infix
     - Inline
   * - Geometric product
     - :math:`ab`
     - :code:`a*b`
     - :code:`a.gp(b)`
   * - Inner
     - :math:`a \cdot b`
     - :code:`a|b`
     - :code:`a.ip(b)`
   * - Scalar product
     - :math:`\langle a \cdot b \rangle_0`
     -
     - :code:`a.sp(b)`
   * - Left-contraction
     - :math:`a \rfloor b`
     -
     - :code:`a.lc(b)`
   * - Right-contraction
     - :math:`a \lfloor b`
     -
     - :code:`a.rc(b)`
   * - Outer (Exterior)
     - :math:`a \wedge b`
     - :code:`a ^ b`
     - :code:`a.op(b)`
   * - Regressive
     - :math:`a \vee b`
     - :code:`a & b`
     - :code:`a.rp(b)`
   * - Conjugate :code:`a` by :code:`b` with :math:`\widetilde{b}b = 1`
     - :math:`(-1)^{\text{grade}(b) \text{grade}(a)} b a \widetilde{b}`
     - :code:`b >> a`
     - :code:`b.sw(a)`
   * - Conjugate :code:`a` by the reverse of :code:`b` with :math:`\widetilde{b}b = 1`
     - :math:`(-1)^{\text{grade}(b) \text{grade}(a)} \widetilde{b} a b`
     - :code:`a << b`
     - :code:`(~b).sw(a)`
   * - Project :code:`a` onto :code:`b` with :math:`\widetilde{b}b = 1`
     - :math:`(a \cdot b) \widetilde{b}`
     - :code:`a @ b`
     - :code:`a.proj(b)`
   * - Commutator of :code:`a` and :code:`b`
     - :math:`a \times b = \tfrac{1}{2} [a, b]`
     -
     - :code:`a.cp(b)`
   * - Anti-commutator of :code:`a` and :code:`b`
     - :math:`\tfrac{1}{2} \{a, b\}`
     -
     - :code:`a.acp(b)`
   * - Sum of :code:`a` and :code:`b`
     - :math:`a + b`
     - :code:`a + b`
     - :code:`a.add(b)`
   * - Difference of :code:`a` and :code:`b`
     - :math:`a - b`
     - :code:`a - b`
     - :code:`a.sub(b)`
   * - Division
     - :math:`a b^{-1}`
     - :code:`a / b`
     - :code:`a.div(b)`

.. list-table:: Unary operators on a multivector
   :widths: 50 25 25 25
   :header-rows: 1

   * - Operation
     - Expression
     - Python syntax
     - Inline
   * - Negation
     - :math:`-a`
     - :code:`-a`
     - :code:`a.neg()`
   * - Inverse
     - :math:`a^{-1}`
     -
     - :code:`a.inv()`
   * - Power
     - :math:`a^n`
     - :code:`a ** n`
     -
   * - Reverse of :code:`a`
     - :math:`\widetilde{a}`
     - :code:`~a`
     - :code:`a.reverse()`
   * - Grade involution
     - :math:`\widehat{a}`
     -
     - :code:`a.involute()`
   * - Clifford conjugation
     - :math:`\widetilde{\widehat{a}}`
     -
     - :code:`a.conjugate()`
   * - Square
     - :math:`a^2`
     - :code:`a ** 2`
     - :code:`a.square()`
   * - Squared norm of :code:`a`
     - :math:`a \widetilde{a}`
     -
     - :code:`a.normsq()`
   * - Norm of :code:`a`
     - :math:`\sqrt{a \widetilde{a}}`
     -
     - :code:`a.norm()`
   * - Normalize :code:`a`
     - :math:`a / \sqrt{a \widetilde{a}}`
     -
     - :code:`a.normalized()`
   * - Absolute magnitude
     - Absolute value of the scalar part of :code:`a.norm()`
     - :code:`abs(a)`
     -
   * - Square root of :code:`a`
     - :math:`\sqrt{a}`
     -
     - :code:`a.sqrt()`
   * - Exponential of a simple bivector :code:`a`
     - :math:`e^{a}`
     -
     - :code:`a.exp()`
   * - Logarithm of a simple rotor :code:`a`
     - :math:`\log a`
     -
     - :code:`a.log()`
   * - Dual of :code:`a`
     -
     -
     - :code:`a.dual()`
   * - Undual of :code:`a`
     -
     -
     - :code:`a.undual()`
   * - Polarity dual
     -
     -
     - :code:`a.polarity()`
   * - Inverse polarity dual
     -
     -
     - :code:`a.unpolarity()`
   * - Hodge dual
     -
     -
     - :code:`a.hodge()`
   * - Inverse Hodge dual
     -
     -
     - :code:`a.unhodge()`
   * - Outer exponential
     -
     -
     - :code:`a.outerexp()`
   * - Outer sine
     -
     -
     - :code:`a.outersin()`
   * - Outer cosine
     -
     -
     - :code:`a.outercos()`
   * - Outer tangent
     -
     -
     - :code:`a.outertan()`
   * - Grade :code:`k` part of :code:`a`
     - :math:`\langle a \rangle_k`
     -
     - :code:`a.grade(k)`

.. rubric:: One multivector and one geometric function

.. list-table:: Operand order with a fixed multivector
   :header-rows: 1

   * - Example
     - Value at :code:`x`
   * - :code:`a * f`
     - :code:`a * f(x)`
   * - :code:`f * a`
     - :code:`f(x) * a`

.. rubric:: Geometric functions only

.. list-table:: Binary operators on two geometric functions
   :header-rows: 1

   * - Operation
     - Python syntax
     - Result evaluated on its inputs
   * - Sum
     - :code:`f + g` or :code:`f.add(g)`
     - :code:`f(*args) + g(*args)`
   * - Difference
     - :code:`f - g` or :code:`f.sub(g)`
     - :code:`f(*args) - g(*args)`
   * - Geometric product
     - :code:`f * g` or :code:`f.gp(g)`
     - :code:`f(*xs) * g(*ys)`
   * - Composition
     - :code:`f(g)`
     - :code:`f(g(x))` for compatible geometric functions that each take one input

For separate argument groups, pass :code:`xs` followed by :code:`ys`.
For a sum or difference, the geometric functions must have the same number of open arguments
and the result takes its declared input types from :code:`f`.

Unary operations on a geometric function act on the geometric function itself. Powers of an endomorphism correspond
to powers of its matrix representation when it is an extensor.

.. list-table:: Unary operators on a geometric function
   :header-rows: 1

   * - Operation
     - Python syntax
     - Meaning
   * - Negation
     - :code:`-f` or :code:`f.neg()`
     - The geometric function whose output is :code:`-f(*args)`.
   * - Power
     - :code:`f ** n`
     - For a geometric function that composes with itself, apply it :code:`n` times for a positive integer :code:`n`.
       For example, :code:`(f ** 2)(x) == f(f(x))`. The zeroth power is the identity.
       Negative and fractional powers raise :class:`ValueError`.
