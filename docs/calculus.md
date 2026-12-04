# Geometric calculus

This API differentiates a Kingdon geometric function directly from its definition.

## Differentials

For a unary function `f`, `f.differential(x)` is an extensor. Call it with a multivector variation `a` to evaluate the directional derivative

$$
df_x(a)=\left.\frac{d}{dt}f(x+ta)\right|_{t=0}.
$$

For several multivector arguments, supply values in the positions to differentiate. Each supplied position then accepts a variation. A `None` or omitted trailing argument stays open with its original meaning. The differential has the same arity as the original function.

```python
from kingdon import Algebra, Vector

alg = Algebra(3)

@alg.geometric_function
def F(x, y):
    return x * y

x, y, a, b = alg.blades.e1, alg.blades.e2, alg.blades.e3, alg.blades.e1
assert F.differential(x)(a, y) == a * y
assert F.differential(None, y)(x, b) == x * b
assert F.differential(x, y)(a, b) == a * b
```

The last line is the **mixed differential**, taken once in each supplied argument. For comparison, varying both inputs along a single parameter gives the sum of the two first differentials:

$$
\left.\frac{\partial^2}{\partial s\,\partial t}F(x+sa,y+tb)\right|_{s=t=0}=ab,
\qquad
\left.\frac{d}{dt}F(x+ta,y+tb)\right|_{t=0}=ay+xb.
$$

## Vector derivatives

`alg.derivative(Vector)` creates a differential operator belonging to `alg`. It selects the first open argument for vector differentiation and leaves its value open. Use `alg.derivative(None, Vector)` for the second open argument. Other arguments and the output may be arbitrary multivectors.

The algebra supplies the frame and handles degenerate directions. In 3D projective geometric algebra, the full `Vector` space includes the null direction $e_0$. The Euclidean subtype `EVector` spans $e_1,e_2,e_3$, which form their own reciprocal frame. For an identity function `I` on that algebra, both `pga.derivative(EVector) * I` and `pga.derivative(Vector) * I(EVector)` differentiate along those three directions and give the scalar 3 at each Euclidean vector.

We write $\partial$ for the ordinary vector derivative and use lowercase `d` for it in code. The derivative acts as a grade-1 operand. Choose the geometric (`*`), inner (`|`), or outer (`^`) product and put the derivative on the desired side. For `dx = alg.derivative(Vector)`, let $L_i=df_x(e_i)$ for a unary function $f$, with frame $e_i$ and reciprocal frame $e^i$. For any of the three products $\star$,

$$
(\partial_x\star f)(x)=\sum_i e^i\star L_i,
\qquad
(f\star \partial_x)(x)=\sum_i L_i\star e^i.
$$

For a vector field, the left inner derivative gives its divergence and the left outer derivative its bivector curl. For the identity field in dimension $n$, $\partial_x x=n$ and $\partial_x\wedge x=0$.

For the product defined above, these four identities test both operand order and argument selection in Euclidean 3-space:

```python
dx = alg.derivative(Vector)
dy = alg.derivative(None, Vector)

assert (dx * F)(x, y) == 3 * y
assert (F * dx)(x, y) == -y
assert (dy * F)(x, y) == -x
assert (F * dy)(x, y) == 3 * x
```

Supplying a **value** follows the call rules of the resulting geometric function. For example, `F * alg.derivative(x)` means `(F * dx)(x)`, which curries the first argument and leaves `y` open. After currying `F(x, None)`, the first open argument is `y`, so `(dx * F(x, None))(y)` gives `-x`. Supplying the last open argument evaluates the derivative. For $q(x)=x^2$ on Euclidean vectors, $dq_x(a)=ax+xa$ and $\partial_x q=2x$:

```python
@alg.geometric_function
def q(x):
    return x * x

dq = alg.derivative(Vector) * q
assert dq(x) == alg.derivative(x) * q == 2 * x
assert (F * alg.derivative(x))(y) == (F * dx)(x, y)
```

## Laplacian

Compose derivatives while the vector argument is open, then supply its value. For a flat Euclidean vector argument with commuting second partials, $\partial\wedge\partial=0$, so $\partial^2=\partial\cdot\partial$ is the scalar Laplacian. Applied to the square above in three dimensions, it gives $\partial^2 q=\partial(2x)=6$.

```python
d = alg.derivative(Vector)
assert ((d * d) * q)(x) == (d * (d * q))(x)
assert ((d | d) * q)(x) == ((d * d) * q)(x)
assert ((d * d) * q)(x) == 6
```

For different open vector arguments, the rightmost derivative acts first. For $F(x,y)=xy$ above, $\partial_y F=-x$ and $\partial_x F=3y$, giving

```python
assert ((dx * dy) * F)(x, y) == (dx * (dy * F))(x, y) == -3
assert ((dy * dx) * F)(x, y) == (dy * (dx * F))(x, y) == 9
```

[Hestenes & Sobczyk, *Clifford Algebra to Geometric Calculus*, §§2-1–2-3](../refs/Hestenes-Sobczyk-1984-Clifford-Algebra-to-Geometric-Calculus.pdf)

## Simplicial derivative

For independent vector arguments, wedge their vector derivatives in reverse argument order and divide by the factorial of the number of arguments. The quotient is a reusable differential operator. For a simplicial variable and its derivative, Hestenes and Sobczyk give

$$
a_{(r)}=a_1\wedge\cdots\wedge a_r,\qquad
\partial_{(r)}=\frac{1}{r!}\partial_{a_r}\wedge\cdots\wedge\partial_{a_1},
\qquad \partial_{(r)}a_{(r)}=\binom{n}{r}.
$$

In Euclidean 3-space the following acceptance example checks operand order and normalization.

```python
@alg.geometric_function
def area(a, b):
    return a ^ b

da = alg.derivative(Vector)
db = alg.derivative(None, Vector)
S = (db ^ da) / 2
assert ((da ^ da) * area)(x, y) == 0
assert ((db ^ da) * area)(x, y) == 6
assert ((da ^ db) * area)(x, y) == -6
assert (S * area)(x, y) == 3
```

### Directional Derivative

For a fixed vector `a` and `d = alg.derivative(Vector)`, the inner product `a | d` is the directional derivative operator. Acting on any differentiable unary geometric function of a vector argument gives its differential evaluated on `a`:

$$
(a\cdot\partial)F(x)=\sum_i(a\cdot e^i)\,dF_x(e_i)=dF_x(a).
$$

For the square and identity functions in Euclidean 3-space, the API gives

```python
@alg.geometric_function
def identity(x):
    return x

assert ((a | d) * q)(x) == q.differential(x)(a) == a * x + x * a
assert ((a * d) * identity)(x) == 3 * a
assert ((d * a) * identity)(x) == -a
```

### Multivector operations on a differential operator (design contract)

In a binary operation with a multivector, a differential operator participates
in the multivector algebra, with operand order preserved. In a product with
a geometric function, the differential operator acts on the function, using
the chosen product and side. Grade projection selects part of the operator
and leaves it available to act on a field. For independent vector arguments,
one consequence is

```python
assert ((dx * dy).grade(2) * F)(x, y) == ((dx ^ dy) * F)(x, y)
```

The operator's symbolic multivector determines its algebraic action and may
contain any combination of grades. Its commuting scalar symbols identify
coordinate partials. The same
coordinate of the same open argument uses the same symbol throughout an
expression. Each bilinear multivector product acts on a field term by term:
take the indicated partial of the field and combine it with the multivector
coefficient using that product, in operand order. For example, in a Euclidean
plane, `d.cp(F)` at `x` equals `e1.cp(F1) + e2.cp(F2)`, where `F1` and
`F2` are the directional derivatives along `e1` and `e2`.

A field is constant with respect to an absent independent argument. Each
term that differentiates that argument therefore contributes zero.
Supplying a value for the absent argument leaves the field's open arguments
intact. For unary `f`, `alg.derivative(None, y0) * f` is a unary zero field,
and `((dx + dy) * f)(x)` equals `(dx * f)(x)`.

The derivative operator selects the coordinates to differentiate. For
example, let `d = alg.derivative(Vector)` in Euclidean 3-space and let `f`
be the identity specialized to a vector type spanning only `e1` and `e2`.
At a point `x` of that type, `(d * f)(x)` is 2. The selected `e3` partial
contributes zero because the specialized input has no `e3` coordinate.
The full 3D identity has derivative 3 even at a point whose `e3` component
happens to be zero.

In a sum such as `a + d`, the multivector `a` contributes a term of
differential order zero. Thus `((a + d) * F)(x)` equals
`a * F(x) + (d * F)(x)`. A multivector operation on an operator must
give a finite-order differential operator. For example, `d / a` is
defined for an invertible constant multivector `a`, whereas an inverse
of the vector derivative generally requires integration.

### Rotation of a differential operator (design contract)

For a constant unit rotor `R`, `R >> d` rotates each reciprocal vector in
`d` and keeps its coordinate partial fixed. In a Euclidean plane, choose
a quarter-turn such that `R >> e1 == e2` and the scalar field
`F(x) = e1 | x`. The two gradient checks for the proposed operation are

```python
assert (d * F)(x) == e1
assert ((R >> d) * F)(x) == e2
```

For every differentiable field `F` and direction `a` in the plane,
simultaneously rotating the direction and the operator preserves the
directional derivative:

```python
assert (((R >> a) | (R >> d)) * F)(x) == ((R >> (a | d)) * F)(x) == F.differential(x)(a)
```

## The shape bivector and the covariant derivative

For a unit tangent blade field $I(x)$, the shape bivector $S_a=I^{-1}(a\cdot\partial)I$ measures how the blade turns along $a$. On the unit sphere, choose $I(x)=x e_{123}$. Both the direction and the point can stay open:

```python
@alg.geometric_function
def I(x: Vector):
    return x * alg.pss

@alg.geometric_function
def S(a: Vector, x: Vector):
    return I(x).inv() * ((a | alg.derivative(x)) * I)
```

For a tangent multivector field $A$, this turning contributes $A\times S_a$ to the ordinary directional derivative. Adding the commutator in the opposite order gives the covariant derivative, equivalently the tangent projection:

$$
D_a A = (a\cdot\partial)A + S_a\times A = P_x\big((a\cdot\partial)A\big).
$$

The [worked sphere example](examples/sphere.rst) constructs the tangent blade, evaluates both forms of the covariant derivative, and obtains the Riemann bivector from the projected shape commutator.

## Schwarzschild curvature from the gauge connection

The [worked Schwarzschild example](examples/schwarzschild.rst) differentiates the gauge connection in spacetime algebra, checks the resulting Riemann operator on all six basis bivectors against Lasenby, Doran and Gull’s Eq. (6.73), and contracts it to obtain the vacuum Ricci tensor.
