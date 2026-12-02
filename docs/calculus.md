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

@alg.add_operator(symbolic=True)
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

The algebra supplies the frame and handles degenerate directions. In 3D projective geometric algebra, the full `Vector` space includes the null direction $e_0$. The Euclidean subtype `EVector` spans $e_1,e_2,e_3$, which form their own reciprocal frame. For an identity function `I` on that algebra, both `pga.derivative(EVector) * I` and `pga.derivative(Vector) * I(EVector)` differentiate along those three directions and give the scalar 3 at each Euclidean vector. The specialization `I(EVector)` declares which coordinates may vary.

The derivative acts as a grade-1 operand. Choose the geometric (`*`), inner (`|`), or outer (`^`) product and put the derivative on the desired side. For `Dx = alg.derivative(Vector)`, let $L_i=df_x(e_i)$ for a unary function $f$, with frame $e_i$ and reciprocal frame $e^i$. For any of the three products $\star$,

$$
(D_x\star f)(x)=\sum_i e^i\star L_i,
\qquad
(f\star D_x)(x)=\sum_i L_i\star e^i.
$$

For a vector field, the left inner derivative gives its divergence and the left outer derivative its bivector curl. For the identity field in dimension $n$, $\partial_x x=n$ and $\partial_x\wedge x=0$.

For the product defined above, these four identities test both operand order and argument selection in Euclidean 3-space:

```python
Dx = alg.derivative(Vector)
Dy = alg.derivative(None, Vector)

assert (Dx * F)(x, y) == 3 * y
assert (F * Dx)(x, y) == -y
assert (Dy * F)(x, y) == -x
assert (F * Dy)(x, y) == 3 * x
```

Supplying a **value** follows the call rules of the resulting geometric function. For example, `F * alg.derivative(x)` means `(F * Dx)(x)`, which curries the first argument and leaves `y` open. After currying `F(x, None)`, the first open argument is `y`, so `(Dx * F(x, None))(y)` gives `-x`. Supplying the last open argument evaluates the derivative. For $q(x)=x^2$ on Euclidean vectors, $dq_x(a)=ax+xa$ and $\partial_x q=2x$:

```python
@alg.add_operator(symbolic=True)
def q(x):
    return x * x

dq = alg.derivative(Vector) * q
assert dq(x) == alg.derivative(x) * q == 2 * x
assert (F * alg.derivative(x))(y) == (F * Dx)(x, y)
```

## Laplacian

Compose derivatives while the vector argument is open, then supply its value. For a flat Euclidean vector argument with commuting second partials, $D\wedge D=0$, so $D^2=D\cdot D$ is the scalar Laplacian. Applied to the square above in three dimensions, it gives $D^2 q=D(2x)=6$.

```python
D = alg.derivative(Vector)
assert ((D * D) * q)(x) == (D * (D * q))(x)
assert ((D | D) * q)(x) == ((D * D) * q)(x)
assert ((D * D) * q)(x) == 6
```

For different open vector arguments, the rightmost derivative acts first. For $F(x,y)=xy$ above, $D_y F=-x$ and $D_x F=3y$, giving

```python
assert ((Dx * Dy) * F)(x, y) == (Dx * (Dy * F))(x, y) == -3
assert ((Dy * Dx) * F)(x, y) == (Dy * (Dx * F))(x, y) == 9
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
@alg.add_operator(symbolic=True)
def area(a, b):
    return a ^ b

Da = alg.derivative(Vector)
Db = alg.derivative(None, Vector)
S = (Db ^ Da) / 2
assert ((Da ^ Da) * area)(x, y) == 0
assert ((Db ^ Da) * area)(x, y) == 6
assert ((Da ^ Db) * area)(x, y) == -6
assert (S * area)(x, y) == 3
```

### Directional Derivative

For a fixed vector `a` and `D = alg.derivative(Vector)`, the inner product `a | D` is the directional derivative operator. Acting on any differentiable unary geometric function of a vector argument gives its differential evaluated on `a`:

$$
(a\cdot D)F(x)=\sum_i(a\cdot e^i)\,dF_x(e_i)=dF_x(a).
$$

For the square and identity functions in Euclidean 3-space, the API gives

```python
@alg.add_operator(symbolic=True)
def identity(x):
    return x

assert ((a | D) * q)(x) == q.differential(x)(a) == a * x + x * a
assert ((a * D) * identity)(x) == 3 * a
assert ((D * a) * identity)(x) == -a
```
