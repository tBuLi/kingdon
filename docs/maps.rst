====
Maps
====

Each operator in :code:`kingdon` is a *Map*: a function from multivectors to a multivector that the algebra generates code for.
You can call a Map, restrict it to input types, curry it, compose it with other Maps, and get its kernel.
You make a Map with :meth:`~kingdon.algebra.Algebra.add_operator`.
The built-in operators, such as :code:`alg.gp` and :code:`alg.sw`, are Maps too.

::

    >>> from kingdon import Algebra, MultiVector, Vector, Bivector
    >>> alg = Algebra(2)
    >>> @alg.add_operator(symbolic=True)
    ... def f(a, b, c):
    ...     return a * b * c
    >>> f
    f(MultiVector, MultiVector, MultiVector)
    >>> alg.sw
    sw(MultiVector, MultiVector)

A Map prints each argument in its position.
An argument that the Map still needs is an *open argument*, and it prints as its type.
An argument without a type hint is a :code:`MultiVector`.
The number of open arguments of a Map is its *arity*.
Only parameters without a default value are arguments, so :code:`def d(a, b=2)` has arity 1.

Kingdon generates the code of a Map at the first call with given types and keys of the inputs.
A Map with declared input types, or with curried arguments, checks its inputs at each call.
Thus such a call takes a little more time than a call such as :code:`alg.gp(x, y)`.

.. note::
    All of this works with :code:`symbolic=True` and with the default :code:`symbolic=False`, in small and in large algebras.
    The only difference is what currying calculates in advance: a Map without a symbolic compile calculates nothing, see `Partial application`_.

Specialization
--------------

When you give a type in place of a multivector, the Map narrows that argument to the type.
The argument stays open.
The result is a new Map with the same open arguments, which accepts only the given types.

::

    >>> m = f(Vector, Vector, Bivector)
    >>> m
    f(Vector, Vector, Bivector)
    >>> m is f(Vector, Vector, Bivector)
    True

A type hint on the function is the first specialization.
A specialization can only narrow, so :code:`m(Bivector)` raises a :class:`TypeError`.
A Map accepts an input if the input fits the layout of the declared type.
Thus it accepts an :code:`EVector` where you declare a :code:`Vector`.
It also accepts a sparse input, such as :code:`alg.vector(e1=1)`, and generates sparser code for it.
A specialization uses the same generated code as the Map that it narrows.
Kingdon does not add a specialization to :code:`alg.registry`.

Currying
--------

When you give a multivector in place of a type, the Map uses it as the value of that argument.
This is *currying*.
The result is a Map of the same kind, with one open argument fewer.
Give :code:`None` to skip an argument, for example to curry the second argument.

::

    >>> x = alg.vector(name='x')
    >>> g = f(x)
    >>> g
    f(a, MultiVector, MultiVector)
    >>> h = f(None, x)
    >>> h
    f(MultiVector, b, MultiVector)
    >>> a, b, c = alg.vector([1, 2]), alg.vector([3, 4]), alg.bivector([5])
    >>> f(a)(b, c) == f(a, b, c)
    True
    >>> f(None, b)(a, c) == f(a, b, c)
    True

A curried argument prints as the name of its position: :code:`a`, :code:`b`, and so on.
The Map cannot know the name of the value that you gave.
Currying works for numbers, arrays and :mod:`sympy` expressions.
A curried :code:`torch` tensor stays in the autograd graph.
The Map keeps a copy of the value, so a later change of :code:`a` in place does not change :code:`f(a)`.

If the curried argument enters the operation non-linearly, currying makes each call cheaper.
In the sandwich product :code:`R >> y`, the rotor :code:`R` enters two times.
Kingdon calculates the parts of the calculation that use only :code:`R` one time, and uses them again in each call.
These parts are the *curried coefficients*, :code:`K0` and :code:`K1` in the generated code:

::

    >>> import inspect
    >>> R = alg.bireflection(name='R')
    >>> y = alg.vector(name='y')
    >>> rotation = alg.sw(R)
    >>> rotation
    sw(a, MultiVector)
    >>> print(inspect.getsource(rotation[y,].func.__wrapped__))
    def sw_9_x_6_curried(K, B):
        """
        4 muls / 0 divs / 2 adds
        """
        [K0, K1] = K
        [y1, y2] = B
        return [K0*y2+K1*y1, K1*y2-K0*y1]
    >>> print(alg.sw[R, y].func.__doc__.strip())
    9 muls / 0 divs / 3 adds

Thus a call of :code:`rotation` does 4 multiplications, not 9.
The time that this saves depends on the inputs.
For floats, the call itself takes most of the time, so the gain is small.
For a batch of rotors, the gain is large.
If the curried argument enters linearly, as :code:`x` does in :code:`x * y`, there is nothing to calculate in advance.
Then currying does not make the calls faster.

When you curry a Map in a loop, kingdon does not compile again for each new value.
It only calculates the curried coefficients again.
All curried versions of a Map with the same types and keys use the same generated code.

.. note::
    A curried Map calculates its curried coefficients at the first call with given types and keys of the inputs, and keeps them for later calls with the same keys.
    Reading its :code:`shape` or its :code:`outermorphism` calculates none.
    With :code:`torch`, the gradient mode of that first call decides: the curried coefficients are in the graph if the first call is outside :code:`torch.no_grad()`.
    Two :code:`backward()` calls through one curried Map raise a :class:`RuntimeError`, because they share the graph of the curried coefficients.
    To prevent this, curry again in each step of a training loop.

Partial application
~~~~~~~~~~~~~~~~~~~

A Map without a symbolic compile has nothing to calculate in advance.
Thus it only remembers a given argument until the call.
This is *partial application*.
It applies to operators that you make with :code:`symbolic=False`, which is the default of :code:`add_operator`, to operators with a :code:`codegen_symbolcls` of their own, and to the built-in operators of a large algebra.
The result is a Map like all others: it prints the same, and you can compose it and get its shape, its kernel and its outermorphism.
Only the calls do not become faster.

::

    >>> @alg.add_operator
    ... def p(a, b):
    ...     return a * b
    >>> p(a)
    p(a, MultiVector)
    >>> p(a)(b) == p(a, b)
    True
    >>> p(a).kernel.shape
    MultiVector[(4,)]

A large algebra has no multivector types, so its Maps cannot be specialized.
An operator that you make with :code:`add_operator(symbolic=True)` curries in a large algebra too.

Shape
-----

Curried arrays give a Map a *shape*.
This is the broadcast of the shapes of its curried arguments, with its output type.
If the curried arguments do not broadcast, currying raises a :class:`ValueError`.

::

    >>> import numpy as np
    >>> th = np.linspace(0, 1, 10)
    >>> Rs = alg.multivector([np.cos(th), np.sin(th)], keys=(0, 3))
    >>> alg.sw(Rs, Vector).shape
    Vector[(10,)]

Composition
-----------

When you apply a binary operator, or a Map, to Maps, the result is a new Map: a *composition*.
The composition prints the outer Map around the inner Maps.

::

    >>> R = alg.bireflection([0.5, 0.5])
    >>> rotate = alg.sw(R, Vector)
    >>> double = alg.gp(2, Vector)
    >>> double * rotate
    gp(gp(a, Vector), sw(c, Vector))
    >>> (double * rotate)(a, b) == double(a) * rotate(b)
    True
    >>> alg.gp(rotate, Vector)(a, b) == rotate(a) * b
    True
    >>> (double + rotate)(a) == double(a) + rotate(a)
    True

Each Map operand brings its own open arguments, in sequence.
Thus :code:`double * rotate` has two open arguments.
A curried argument prints as the name of its position among all arguments of the composition, so the rotor of :code:`rotate` prints as :code:`c`.
This also makes a product of multilinear maps multilinear.
A multivector operand is curried, so :code:`R >> f` is the Map :code:`(a, b, c) -> R >> f(a, b, c)`.
A sum or difference of two Maps is different, because the two Maps share their open arguments.
Thus :code:`double + rotate` has one open argument.
The two Maps must have the same arity and input types that overlap, or the sum raises a :class:`TypeError`.

A composition checks the output of each Map operand, as a call checks its inputs.
Thus :code:`rotate(alg.gp(Vector, Vector))(a, b)` raises a :class:`TypeError`, as :code:`rotate(a * b)` does.
Before that, it checks the output of each Map operand against the output type that the operand declares, as a call of the operand does.

The *power* :code:`f ** n` applies a Map to its own output :code:`n` times.
Thus :code:`(f ** 2)(x)` is :code:`f(f(x))`, and :code:`f ** 0` is the identity.
This is different from :code:`f * f`, which has two open arguments.
Negative and fractional powers raise a :class:`ValueError`, because they are kept for the inverse and the roots of a Map.

::

    >>> (rotate ** 2)(a) == rotate(rotate(a))
    True
    >>> (rotate ** 0)(a) == a
    True

A unary operation on a Map raises, because it is kept for the operation on the Map itself.
Examples are :code:`-f`, :code:`~f` and :code:`alg.reverse(f)`.
To change the output of a Map, compose it, for example with :code:`-1 * f`.

Multilinearity and the kernel
-----------------------------

A Map is a *multilinear map* if it is linear in each open argument while the other arguments stay the same.
:code:`a * b` is multilinear, while :code:`a + b` is linear but not multilinear.
:code:`ismultilinear` tells you if a Map is multilinear.
Kingdon does this check only when you ask for it.
Curried arguments do not count, but open arguments do.

::

    >>> alg.gp.ismultilinear
    True
    >>> alg.add.ismultilinear
    False
    >>> alg.sw(R).ismultilinear
    True
    >>> alg.sw(Bivector, Vector).ismultilinear
    False

The last Map is not multilinear, because its first argument enters :code:`sw` two times.
Kingdon does not hide errors from the check.
Thus :code:`alg.sw.ismultilinear` raises a :class:`TypeError`, which tells you that :code:`x` must be a versor.

A multilinear map has a *kernel*: its coefficients on the basis blades of its inputs.
The kernel is a multivector of the output type, with one more axis for each input.
It is not the null space.
Kingdon calculates the kernel when you ask for it, for the full layout of the declared input types.
On a Map that is not multilinear, the kernel raises a :class:`TypeError`.

::

    >>> m = alg.gp(Vector, Vector)
    >>> m.kernel.shape
    Bireflection[(2, 2)]
    >>> print(m.kernel[0, 1])
    1.0 𝐞₁₂
    >>> np.round(alg.sw(alg.bireflection([0.6, 0.8]), Vector).kernel.values(), 2)
    array([[-0.28,  0.96],
           [-0.96, -0.28]])

Here :code:`kernel[i, j]` is the Map on the :code:`i`-th and the :code:`j`-th basis blade of the layouts of its inputs.
The values of a kernel are always an array, so you can give them to other linear algebra code.
If there are curried arrays, the kernel uses the same array library.
If a Map has a batch, the batch is in the last axes of its kernel.

::

    >>> alg.sw(Rs, Vector).kernel.shape
    Vector[(2, 10)]

The input axes of the kernel include the fixed components of the input types.
The output axis has only the free components of the output type.

::

    >>> pga = Algebra.fromname('3DPGA')
    >>> from kingdon import Point
    >>> pga.rp(Point, Point).kernel.shape
    Bivector[(4, 4)]

Maps from a kernel
------------------

You can also make a Map from a kernel.
This gives maps that GA operations cannot express.
Give the values of the kernel to the constructor of the output type, followed by the input types.
The kernel has the shape of the layout of the output, followed by the layouts of the inputs, followed by the batch.
The layout of the output has only its free components.
Thus :code:`K` below has the shape :code:`(1, 2, 2)`.

::

    >>> K = np.array([[[0., 1.], [-1., 0.]]])
    >>> n = alg.bivector(K, Vector, Vector, name='n')
    >>> n
    n(Vector, Vector) -> Bivector
    >>> n(alg.vector([1., 2.]), alg.vector([3., 5.])) == alg.vector([1., 2.]) ^ alg.vector([3., 5.])
    True
    >>> alg.bivector(K, Vector, Vector)
    bivector(Vector, Vector) -> Bivector

A Map from a kernel prints its output type, because you declared it.
Without :code:`name=`, the Map has the name of the constructor.
A Map from a kernel is a Map like all others, so you can curry it, compose it and get its kernel.
The kernel of :code:`n` is :code:`K`.

::

    >>> bool(np.all(n.kernel.values() == K))
    True

A kernel with the wrong shape raises a :class:`ValueError`.
A kernel with :mod:`sympy` entries gives a symbolic Map, and a kernel with a batch gives a Map with a batch.
An output type with a fixed component, such as :code:`Point`, raises a :class:`TypeError`, because no linear map can keep a coefficient fixed.

Use :code:`keys=` to select the output blades.
This lets you make a Map from a kernel that does not have all the blades of the output type.
Thus the kernel of a Map gives the same Map again:

::

    >>> k = alg.sp.kernel
    >>> k.shape
    Scalar[(4, 4)]
    >>> sp = alg.multivector(k.values(), MultiVector, MultiVector, keys=k.keys())
    >>> X, Y = alg.multivector([1., 2., 3., 4.]), alg.multivector([5., 6., 7., 8.])
    >>> sp(X, Y) == alg.sp(X, Y)
    True

Without :code:`keys=`, :code:`alg.multivector` needs an output axis for each blade of the algebra, and this kernel raises a :class:`ValueError`.

Outermorphisms
--------------

A linear Map from vectors to vectors only tells what happens to vectors.
Its *outermorphism* extends it to all grades, such that :code:`f(a ^ b) == f(a) ^ f(b)`.
Scalars stay the same, and a multivector of mixed grades is extended grade by grade.
:code:`f.outermorphism` gives this extension as a Map.
A general linear transformation is a good example.

::

    >>> M = np.array([[2., 1.], [0., 3.]])
    >>> S = alg.vector(M, Vector, name='S')
    >>> print(S(a))
    4.0 𝐞₁ + 6.0 𝐞₂
    >>> S.outermorphism
    outermorphism(S(MultiVector))
    >>> S.outermorphism(alg.pss) == np.linalg.det(M) * alg.pss
    True
    >>> S.outermorphism(Bivector)
    outermorphism(S(Bivector))
    >>> print(S.outermorphism(Bivector).kernel)
    [6.] 𝐞₁₂

The outermorphism scales the pseudoscalar by the determinant of the kernel, as it must.
On a vector, :code:`S.outermorphism` gives the same result as :code:`S`.
A specialization of the outermorphism, such as :code:`S.outermorphism(Bivector)`, has a kernel of its own.

A call of :code:`S` itself does not extend, so :code:`S(alg.pss)` raises a :class:`TypeError`.
You must ask for the outermorphism with :code:`S.outermorphism`.
Only a Map with one open argument, declared :code:`Vector`, that is linear and returns a :code:`Vector`, has an outermorphism.
On all other Maps, :code:`f.outermorphism` raises a :class:`TypeError` when you read it.
Thus :code:`alg.involute.outermorphism` raises, because the argument of :code:`alg.involute` is not declared :code:`Vector`.
:code:`alg.involute(Vector).outermorphism` works.

Curried Maps, compositions and Maps from a kernel have an outermorphism too.
For example, :code:`(2 * S).outermorphism` works, and so does the outermorphism of a rotation:

::

    >>> alg3 = Algebra(3)
    >>> R3 = np.cos(.3) + np.sin(.3) * alg3.blades.e12
    >>> rotate3 = R3 >> Vector
    >>> rotate3
    sw(a, Vector)
    >>> u, v = alg3.vector([1., 2., 3.]), alg3.vector([0., 1., 4.])
    >>> np.allclose(rotate3.outermorphism(u ^ v).values(), (R3 >> (u ^ v)).values())
    True
    >>> np.allclose(rotate3.outermorphism(u ^ v).values(), (rotate3(u) ^ rotate3(v)).values())
    True

To rotate a bivector :code:`B`, use :code:`R >> B` and not :code:`(R >> Vector).outermorphism(B)`.
:code:`R >> B` compiles faster, and it is easier to read.
The outermorphism does fewer operations in each call: for a full rotor in :code:`Algebra(3)`, it does 9 multiplications, while :code:`R >> B` does 18.
But with floats, the checks of each call take the time that this saves, so the outermorphism can only be faster for a batch.
