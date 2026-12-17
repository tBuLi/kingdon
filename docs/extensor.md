# Geometric Functions and Extensors

This document describes how geometric functions work in kingdon, in particular extensors.
The user documentation is `docs/geom_funcs.rst`.

## Geometric functions from GA operations

Geometric functions are created with ``@alg.geometric_function``.
Kingdon generates the code of an operator the first time it is called with given input types, and leaves out every term that is identically zero, so the generated code of an extensor of one argument is in effect a sparse matrix.

A simple first extensor might look like this:
```py
>>> from kingdon import Algebra, Vector, Bivector
>>> alg = Algebra(2)
>>> @alg.geometric_function
... def f(a, b, c):
...     return a * b * c
```
Printing this gives
```py
>>> f
f(MultiVector, MultiVector, MultiVector)
```
Arguments without a typehint are ``MultiVector``.

### Specialization
Calling a geometric function with types instead of instances gives a specialization:
```py
>>> m = f(Vector, Vector, Bivector)
>>> m
f(Vector, Vector, Bivector)
```
A specialization exists to say which input layouts the kernel of the geometric function is for.
It is a description, not a check: ``m`` still works on any multivector, just as a type hint in Python does not stop you from passing something else.
The same holds for type hints on the function, and for ``R >> Vector``.

``m(x, y, z)`` and ``f(x, y, z)`` run the same generated code, because ``m`` shares the compile cache of ``f``, and ``f(Vector, Vector, Bivector)`` always returns the same ``m``.
Both the function and its specializations stay outside the algebra’s operator registry.

### Currying

Calling a geometric function with an instance curries it. ``None`` skips an argument.
```py
>>> x = alg.vector(name='x')
>>> g = f(x)
>>> h = f(None, x)
```

```py
>>> g
f(<curried Vector>, MultiVector, MultiVector)
>>> h
f(MultiVector, <curried Vector>, MultiVector)
```
An open argument prints as its declared type. A curried argument shows the type of the stored value, such as `<curried Vector>`.

After currying, ``g`` and ``h`` are equivalent to the following:
```py
x = alg.vector(name='x')

@alg.geometric_function
def g(b, c):
    return x * b * c

@alg.geometric_function
def h(a, c):
    return a * x * c
```
With ``@alg.geometric_function(symbolic=True)``, Kingdon keeps ``x`` symbolic and factors the result in two: the parts that use only ``x`` are calculated once, and the parts that use the remaining arguments are calculated in every call.
An operator with a ``codegen_symbolcls`` of its own cannot be factored, like one with ``symbolic=False``, see below.
For a rotation ``R = r + s e12`` in ``Algebra(2)``, the generated code of ``alg.sw(R)`` reads ``e1: K0*y2 + K1*y1`` and ``e2: K1*y2 - K0*y1``, where the curried coefficients ``K0`` and ``K1`` are calculated once.
This is only faster when ``x`` enters the operation non-linearly, as the ``R`` in ``R >> y`` does.
For ``x * y`` there is nothing to calculate in advance.

With symbolic compilation, the code is compiled once per type of ``x``, so currying ``f`` with many different vectors, such as ``[f(x) for x in xs]``, compiles only once; each new ``x`` only calculates its own coefficients.
The values of ``x`` may be numbers, arrays or symbols.
``g`` stores a copy of ``x``, so changing ``x`` afterwards does not change ``g``; curry again to use the new value.
An operator with ``symbolic=False`` cannot be factored, so ``f(x)`` only stores ``x`` and passes it on when the result is called; nothing is calculated in advance.
With either ``symbolic=True`` or ``symbolic=False``, the result follows the ``GeometricFunction`` API.

### Checking for linearity
Because geometric functions are compiled symbolically, kingdon can check linearity from the degree of each symbol in the result.
It does so the first time you ask for ``f.kernel``, which only an extensor has.
For a curried geometric function it checks linearity only in the arguments that are still open, so ``alg.sw(R)`` is an extensor even though ``R`` enters quadratically.
The curried values are replaced by symbols for this check, so the answer does not depend on the particular value: ``alg.add(x)`` is not linear, even when ``x`` happens to be zero.
The fixed components of the declared types stay fixed in this check, and a fixed component counts as the one factor of its argument. So in 2DPGA ``pga.div(Point, Point)`` is an extensor: the denominator of ``p / q`` is the fixed component of ``q``, which is ``1``.
For a type with a fixed component, multilinear therefore means multilinear in homogeneous coordinates: in the whole layout, which is affine in the free components. ``pga.add(Point, Point)`` is an extensor too, since on points ``p + q`` equals the bilinear ``q12*p + p12*q``, while ``pga.add`` and ``pga.add(Vector, Vector)`` are not.

### Kernel of an extensor
``f.kernel`` holds the coefficient of the extensor for every combination of input basis blades.
It is computed the first time you access it, and covers every blade of each input type, not just the keys of a particular instance.
An input axis includes the fixed components of its type, and a term without a coefficient of some input belongs to the first nonzero fixed component of that input.
Evaluating the kernel must reproduce the whole output, including its fixed components.
For example, adding the origin to a direction gives a normalized point, but the direction has no fixed component to supply the point's weight. This geometric function has no kernel.
If ``f`` is not an extensor, ``f.kernel`` raises ``TypeError``. So ``a * b + c`` has no kernel.
It is a multivector of the output type, with one axis per input:

```py
>>> f.kernel.shape
MultiVector[(4, 4, 4)]
>>> m.kernel.shape
Bireflection[(2, 2, 1)]
```

The kernel of a curried geometric function only has axes for its open arguments:

```py
>>> g.kernel.shape
MultiVector[(4, 4)]
```

### Coefficient type agnostic currying

Currying is coefficient type agnostic, just like the rest of Kingdon: the same ``M = alg.sw(R)`` works with SymPy expressions, Python floats and NumPy arrays, to name but a few.
Here are three examples in 2DVGA. The kernels are displayed as matrices, with trigonometric expressions simplified and floating-point roundoff omitted. The first uses the full basis ``(1, e1, e2, e12)``.
The middle block is the familiar rotation matrix; scalars and bivectors are unchanged.

First, a symbolic rotor:

```py
>>> import sympy as sp
>>> alg = Algebra(2)
>>> theta = sp.symbols('theta', real=True)
>>> R = alg.bireflection([sp.cos(theta / 2), -sp.sin(theta / 2)])
>>> M = alg.sw(R)
>>> print(M.shape)
MultiVector[()]
>>> print(M.kernel)
[[1,          0,           0, 0],
 [0, cos(theta), -sin(theta), 0],
 [0, sin(theta),  cos(theta), 0],
 [0,          0,           0, 1]]
```

Specializing to ``Vector`` with ``R >> Vector`` gives just the familiar 2×2 block in the basis ``(e1, e2)``:

```py
>>> M = R >> Vector
>>> print(M.shape)
Vector[()]
>>> print(M.kernel)
[[cos(theta), -sin(theta)],
 [sin(theta),  cos(theta)]]
```

Next, a rotor with Python float coefficients:

```py
>>> R = alg.bireflection([0.6, -0.8])
>>> M = R >> Vector
>>> print(M.shape)
Vector[()]
>>> print(M.kernel)
[[-0.28, -0.96],
 [ 0.96, -0.28]]
```

Finally, a NumPy cloud of three rotors, for rotations through 0, 90 and 180 degrees:

```py
>>> import numpy as np
>>> R = alg.bireflection(np.array([
...     [1.,  np.sqrt(0.5),  0.],
...     [0., -np.sqrt(0.5), -1.],
... ]))
>>> R.shape
Bireflection[(3,)]
>>> M = R >> Vector
>>> print(M.shape)
Vector[(3,)]
>>> print(M.kernel)
[
 [[1, 0],
  [0, 1]],

 [[0, -1],
  [1,  0]],

 [[-1,  0],
  [ 0, -1]]
]
```

The last kernel is shown as a list of three matrices; its actual ``M.kernel.values()`` array has shape ``(2, 2, 3)``, with the batch axis last.

### Geometric functions can be composed

```py
>>> R = alg.bireflection(name='R')
>>> f_rotated = R >> f
>>> f_rotated
sw(<curried Bireflection>, f(MultiVector, MultiVector, MultiVector))
```
A binary operator or a geometric function applied to geometric functions gives a geometric function.
Each operand brings its own open arguments, so ``f * g`` is ``(a, b) -> f(a) * g(b)``, except for ``f + g`` and ``f - g``, which share them.
See the developer guide in ``docs/workings.rst``.
A unary operator acts on the output too and keeps the arguments, so ``f ** 2`` is ``x -> f(x) ** 2``,
whereas ``kingdon.linalg.matrix_power(f, n)`` applies ``f`` ``n`` times.

### Geometric functions have a shape
Currying with arrays gives a geometric function whose shape is the broadcast of the shapes of its curried arguments:
```py
>>> import numpy as np
>>> x = alg.vector(np.zeros((2, 10)))
>>> g = f(x)
>>> h = f(None, x)
>>> g.shape
MultiVector[(10,)]
>>> h.shape
MultiVector[(10,)]
```

## Creating an extensor from a kernel

An extensor can also be created from a kernel instead of a function, which allows extensors that cannot be written in terms of GA operations.

A kernel is a multivector of the output type, whose values have one axis per input.
Calling that multivector with the input types gives the extensor:
```py
>>> K = alg.bivector(np.array([[[0., 1.], [-1., 0.]]]))
>>> n = K(Vector, Vector)
>>> n
kernel(Vector, Vector) -> Bivector
```
The output type and the output blades are those of ``K``, so a kernel with only some blades of its type is made with ``keys=``, as any other multivector.
Each input axis follows the layout of its input type, and any further axes are the shape of the extensor.
Kingdon does not look at the shape of the values, so a kernel that does not match its input types fails when the extensor is called.

This is the inverse of ``f.kernel``, so the kernel of an extensor gives the same extensor again:
```py
>>> m = alg.gp(Vector, Vector)
>>> m2 = m.kernel(Vector, Vector)
```
Kingdon treats the kernel entries as values, so zero entries are not eliminated during compilation. Use GA expressions to obtain structural sparsity.

### Contraction

Calling a kernel with multivectors instead of types contracts them against its axes.
Any multivector whose values have an axis can be called this way.
```py
>>> a, b = alg.vector([1., 2.]), alg.vector([3., 5.])
>>> K(a, b) == a ^ b
True
```
In einsum notation ``K(a, b)`` is ``ij,i,j->``. The key identity is
```py
K(a, b) == K(type(a), type(b))(a, b)
```
so an axis follows the layout of the type of its argument, fixed components included, and a sparse argument uses the entries of its keys.

A type leaves its axis open, which gives an extensor again. The contracted axes are summed away first, so ``K(Vector, b)`` is ``ij,j->i``: the extensor whose kernel is ``K`` contracted with ``b``.
```py
>>> K(Vector, b)(a) == K(a, b)
True
```
With fewer arguments than axes, the remaining axes stay on the result, which is therefore a kernel itself:
```py
>>> K(a)(b) == K(a, b)
True
```
Kingdon does not look at the shape of ``K``, so it cannot know that an argument is missing; to get an extensor instead, name the open axis by its type, as in ``K(a, Vector)``.
For the same reason nothing checks that the axes fit the arguments.

## Outermorphism

An extensor ``f: Vector -> Vector`` can be extended to other grades, through its outermorphism: ``f(a ^ b) == f(a) ^ f(b)``.
The outermorphism of ``f`` is constructed by calling ``f.outermorphism``, which is a new extensor ``outermorphism(f): MultiVector -> MultiVector``.
This is the opposite of a specialization: the extensor is generalized to more types instead of fewer.
The outermorphism is the one place where kingdon enforces a type: if the open argument of ``f`` is not declared ``Vector``, if ``f`` is not an extensor, or if ``f`` does not return a vector, ``f.outermorphism`` raises ``TypeError``.
```py
>>> M = np.array([[1., 2.], [0., 1.]])
>>> S = alg.vector(M)(Vector)
>>> S.outermorphism(alg.pss) == np.linalg.det(M) * alg.pss
True
```
This means the shear transformation ``S`` can be applied to an arbitrary multivector ``X`` as ``S.outermorphism(X)``, which is extremely powerful.
Note however that to rotate a bivector ``B``, ``R >> B`` is still the prefered way, since it compiles faster and reads cleaner than ``(R >> Vector).outermorphism(B)``.

## Future Roadmap: Geometric Functions as Homomorphisms

(Is homomorphism the right term?)
```py
vga3 = Algebra(3)
cga3 = Algebra(4, 1)
def up(x: vga3.Vector) -> cga3.Vector:
    return cga3.vector(...)
```
The typehint can also be extracted automatically.
