===================
Geometric functions
===================

Each operator in :code:`kingdon` is a *geometric function*: a function from multivectors to a multivector.
You can call a geometric function, restrict it to specific input types, curry it, compose it with other geometric functions, and get its kernel if it is an extensor.
Use :meth:`~kingdon.algebra.Algebra.geometric_function` for a standalone function, or :meth:`~kingdon.algebra.Algebra.add_operator` to register it on the algebra.
The built-in operators, such as :code:`alg.gp` and :code:`alg.sw`, are geometric functions too.

::

    >>> from kingdon import Algebra, MultiVector, Vector, Bivector
    >>> alg = Algebra(2)
    >>> @alg.geometric_function
    ... def f(a, b, c):
    ...     return a * b * c
    >>> f
    f(MultiVector, MultiVector, MultiVector)
    >>> alg.sw
    sw(MultiVector, MultiVector)

A geometric function prints each argument in its position.
An argument that the geometric function still needs is an *open argument*, and it prints as its type.
An argument without a declared type hint defaults to type :code:`MultiVector`.
The number of open arguments of a geometric function is its *arity*.

Kingdon generates the code of a geometric function at the first call with given types and keys of the inputs.

.. note::
    Both decorators default to :code:`symbolic=False`. In a large algebra, custom functions require :code:`symbolic=True`.
    The only difference is what currying calculates in advance: a geometric function without a symbolic compile calculates nothing, see `Partial application`_.

Evaluation
----------

Specialization
--------------

When you give a multivector type in place of a multivector instance, the geometric function declares that type for the argument, 
but the argument stays open.
The result is a new geometric function with the same number of open arguments but with different types.

::

    >>> m = f(Vector, Vector, Bivector)
    >>> m
    f(Vector, Vector, Bivector)
    >>> m is f(Vector, Vector, Bivector)
    True

A specialization says which input layouts the kernel, the shape and the outermorphism of the geometric function are for.
However, it describes and does not check, consistent with type hints Python: :code:`m` still works on any multivector, and runs the same generated code as :code:`f`.
The goal of specialization will become clear once we start computing kernels.

Currying
--------

When you give a number of multivector instance less than the arity of the geometric function, 
the geometric function uses it as the value of that argument, while leaving the others open.
This is *currying*.
The result is a geometric function with one open argument fewer.
Give :code:`None` to skip an argument, for example to curry the second argument.
(You can also skip with a specific type to specialize and curry at the same time.)

::

    >>> x = alg.vector(name='x')
    >>> g = f(x)
    >>> g
    f(<curried Vector>, MultiVector, MultiVector)
    >>> h = f(None, x)
    >>> h
    f(MultiVector, <curried Vector>, MultiVector)
    >>> a, b, c = alg.vector([1, 2]), alg.vector([3, 4]), alg.bivector([5])
    >>> f(a)(b, c) == f(a, b, c)
    True
    >>> f(None, b)(a, c) == f(a, b, c)
    True

An open argument prints as its declared type. A curried argument shows the type of the stored value, such as :code:`<curried Vector>`.
Currying works for any coefficient type, such as numbers, arrays and :mod:`sympy` expressions.
A curried :code:`torch` tensor stays in the autograd graph.
The geometric function keeps a copy of the value, so a later change of :code:`a` in place does not change :code:`f(a)`.

With symbolic compilation, currying can make each call cheaper when the curried argument enters the operation non-linearly.
For example, in the sandwich product :code:`R >> y`, the rotor :code:`R` enters two times.
Kingdon calculates the parts of the calculation that use only :code:`R` one time, and uses them again in each call.
These parts are the *curried coefficients*, :code:`K_0` and :code:`K_1` in the generated code:

::

    >>> import inspect
    >>> R = alg.bireflection(name='R')
    >>> y = alg.vector(name='y')
    >>> rotation = alg.sw(R)
    >>> rotation
    sw(<curried Bireflection>, MultiVector)
    >>> print(inspect.getsource(rotation[y].func.__wrapped__))
    def sw_9_x_6_curried(K, B):
        """
        4 muls / 0 divs / 2 adds
        """
        [[K_0, K_1]] = K
        [y1, y2] = B
        return [K_0*y2+K_1*y1, K_1*y2-K_0*y1]
    >>> print(alg.sw[R, y].func.__doc__.strip())
    9 muls / 0 divs / 3 adds

Thus a call of :code:`rotation` does 4 multiplications, not 9, 
because the values of :code:`K_0` and :code:`K_1` were precomputed and can be reused for every call to :code:`rotation`.
The time that this saves depends on the inputs.
For floats, the call itself takes most of the time, so the gain is small.
For a batch of rotors, the gain is large.
If the curried argument enters linearly, as :code:`x` does in :code:`x * y`, there is nothing to calculate in advance
and currying does not make the calls faster.

When you curry a geometric function in a loop, kingdon does not compile again for each new value.
It only calculates the curried coefficients again.
Curried geometric functions share the generated factors when the input types, keys, unrolled dimensions and positions of the curried arguments agree.

.. note::
    A curried geometric function calculates its curried coefficients at the first call with given types and keys of the inputs, and keeps them for later calls with the same keys.
    Reading its :code:`shape` or its :code:`outermorphism` calculates none.
    With :code:`torch`, the gradient mode of that first call decides: the curried coefficients are in the graph if the first call is outside :code:`torch.no_grad()`.
    Two :code:`backward()` calls through one curried geometric function raise a :class:`RuntimeError`, because they share the graph of the curried coefficients.
    To prevent this, curry again in each step of a training loop.

Partial application
~~~~~~~~~~~~~~~~~~~

A geometric function without a symbolic compile is not curried.
Instead, it simply remembers the given arguments until the call.
Technically this is *partial application*.
It applies to operators that you make with :code:`symbolic=False`, which is the default of :code:`add_operator`, and to the built-in operators of a large algebra.
The result is a geometric function like all others: it prints the same, and you can compose it and get its shape, its kernel and its outermorphism.
The only difference is that there is no performance improvement due to currying.

::

    >>> @alg.add_operator
    ... def p(a, b):
    ...     return a * b
    >>> p(a)
    p(<curried Vector>, MultiVector)
    >>> p(a)(b) == p(a, b)
    True
    >>> p(a).kernel.shape
    MultiVector[(4,)]

A large algebra has no multivector types, so a specialization describes nothing there.
A function that you make with :code:`@alg.geometric_function(symbolic=True)` curries in a large algebra too.

Shape
-----

Curried arrays give a geometric function a *shape*.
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

When you apply a binary operator, or a geometric function, to geometric functions, the result is a new geometric function: a *composition*.
The composition prints the outer geometric function around the inner ones.

::

    >>> R = alg.bireflection([0.5, 0.5])
    >>> rotate = alg.sw(R, Vector)
    >>> double = alg.gp(2, Vector)
    >>> double * rotate
    gp(gp(<curried Scalar>, Vector), sw(<curried Bireflection>, Vector))
    >>> (double * rotate)(a, b) == double(a) * rotate(b)
    True
    >>> alg.gp(rotate, Vector)(a, b) == rotate(a) * b
    True
    >>> (double + rotate)(a) == double(a) + rotate(a)
    True

Each operand that is a geometric function brings its own open arguments, in sequence.
Thus :code:`double * rotate` has two open arguments.
This also makes a product of extensors an extensor.
A multivector operand is curried, so :code:`R >> f` is the geometric function :code:`(a, b, c) -> R >> f(a, b, c)`.
A sum or difference of two geometric functions is different, because the two share their open arguments.
Thus :code:`double + rotate` has one open argument, with the declared type of the first geometric function.
The two geometric functions must have the same arity, or the sum raises a :class:`TypeError`.
A decorated operator takes the open arguments of each geometric function in sequence, even when its function adds the outputs.

A unary operator or multivector method also acts on the output,
and keeps the open arguments of its operand.
Thus :code:`~f` is :code:`x -> ~f(x)` and :code:`f.normalized()` is :code:`x -> f(x).normalized()`.
The *power* :code:`f ** 2` is :code:`x -> f(x) ** 2`.
This differs from :code:`f * f`, which has two open arguments.

To apply a geometric function to its own output :code:`n` times, use :func:`kingdon.linalg.matrix_power`.
For an extensor this raises the matrix of its kernel to the power :code:`n`.
A negative or fractional :code:`n` raises a :class:`ValueError`,
and a geometric function that is not an extensor raises a :class:`TypeError`.

::

    >>> from kingdon.linalg import matrix_power
    >>> (rotate ** 2)(a) == rotate(a) ** 2
    True
    >>> matrix_power(rotate, 2)(a) == rotate(rotate(a))
    True
    >>> matrix_power(rotate, 0)(a) == a
    True

Extensors and the kernel
------------------------

A geometric function is an *extensor* if it is linear in each open argument while the other arguments stay the same.
This is the extensor of Hestenes, not the *k*-extensor of Grassmann–Cayley algebra, which is a blade.
:code:`a * b` is an extensor, while :code:`a + b` is linear but not an extensor.
Curried arguments do not count, but open arguments do.
Thus :code:`alg.gp` and :code:`alg.sw(R)` are extensors, while :code:`alg.add` and :code:`alg.sw(Bivector, Vector)` are not.
The last one is not an extensor, because its first argument enters :code:`sw` two times.

An extensor has a *kernel*: its coefficients on the basis blades of its inputs.
The kernel is a multivector of the output type, with one more axis for each input.
(It is not the null space.)
Kingdon calculates the kernel when you ask for it, for the full layout of the declared input types.
This is what a specialization is for: it says which layouts the kernel has.
On a geometric function that is not an extensor, the kernel raises a :class:`TypeError`.
Kingdon checks multilinearity only when you explicitly ask for the kernel.
For example, :code:`alg.sw.kernel` raises a :class:`TypeError` since it is not an extensor.

::

    >>> m = alg.gp(Vector, Vector)
    >>> m.kernel.shape
    Bireflection[(2, 2)]
    >>> print(m.kernel[0, 1])
    1 𝐞₁₂

Here :code:`kernel[i, j]` is the extensor on the :code:`i`-th and the :code:`j`-th basis blade of the layouts of its inputs.

To get a rotation matrix, fix a unit rotor in the sandwich product and take the kernel on vectors.
Each column gives the image of one basis vector.

::

    >>> rotor = alg.bireflection([0.6, 0.8])
    >>> np.round(alg.sw(rotor, Vector).kernel.values(), 2)
    array([[-0.28,  0.96],
           [-0.96, -0.28]])

The entries of a kernel are the curried coefficients of the extensor, so they are numbers, arrays or symbols as the curried arguments are, and an integer stays an integer.
Like every multivector, a kernel holds its values in the container that :code:`values_asarray` of the algebra makes, which is a nested list by default.
With :code:`Algebra(2, values_asarray=np.asarray)` the values of a kernel are one array, which you can give to other linear algebra code.
If an extensor has a batch, the batch is in the last axes of its kernel.

::

    >>> alg.sw(Rs, Vector).kernel.shape
    Vector[(2, 10)]

The input axes of the kernel include the fixed components of the input types.
The output axis has the free components of the output type.

::

    >>> pga = Algebra.fromname('3DPGA')
    >>> from kingdon import Point
    >>> pga.rp(Point, Point).kernel.shape
    Bivector[(4, 4)]

A fixed component stays fixed and counts as the one factor of its argument.
For a type with a fixed component, multilinear thus means multilinear in homogeneous coordinates, which is affine in the free components.
In 2DPGA the quotient of two points has no denominator, because the denominator is the fixed component of the second point.

::

    >>> pga2d = Algebra.fromname('2DPGA')
    >>> pga2d.div(Point, Point).kernel.shape
    Translation[(3, 3)]

For the same reason :code:`pga2d.add(Point, Point)` has a kernel, while :code:`pga2d.add` has none.

The kernel agrees with the extensor on inputs of the declared types.
On other inputs it is the multilinear extension, while the extensor is the operation itself.

Extensors from a kernel
-----------------------

You can also make an extensor from a kernel.
This gives extensors that GA operations cannot express.
A kernel is a multivector of the output type, whose values have one axis for each input.
Call it with the input types to get the extensor.
Each input axis follows the layout of its input type, fixed components included, and any further axes are the batch.
Thus the values of :code:`K` below have the shape :code:`(1, 2, 2)`.

::

    >>> K = alg.bivector(np.array([[[0., 1.], [-1., 0.]]]))
    >>> n = K(Vector, Vector)
    >>> n
    kernel(Vector, Vector) -> Bivector
    >>> u, v = alg.vector([1., 2.]), alg.vector([3., 5.])
    >>> n(u, v) == u ^ v
    True

The output type and the output blades of the extensor are those of :code:`K`.
Thus you select output blades with :code:`keys=`, as for any multivector, and a kernel of a type with a fixed component, such as :code:`Point`, gives an extensor that returns that type.
An extensor from a kernel is an extensor like all others, so you can curry it, compose it and get its kernel, which is :code:`K`.
The kernel of an extensor gives the same extensor again:

::

    >>> X, Y = alg.multivector([1., 2., 3., 4.]), alg.multivector([5., 6., 7., 8.])
    >>> alg.sp.kernel(MultiVector, MultiVector)(X, Y) == alg.sp(X, Y)
    True

Kingdon does not look at the shape of the values, so a kernel that does not fit its input types fails when you call the extensor.
The entries of a kernel are values, so an entry that is zero does not make the generated code sparser.
All kernels with the same types use the same generated code.

Contraction
~~~~~~~~~~~

When you call a kernel with multivectors in place of types, it contracts them with its axes.
You can call each multivector whose values have an axis in this way.

::

    >>> K(u, v) == u ^ v
    True
    >>> K(Vector, v)(u) == K(u, v)
    True
    >>> K(u)(v) == K(u, v)
    True

:code:`K(u, v)` is :code:`K(type(u), type(v))(u, v)`, so an axis follows the layout of the type of its argument.
A type leaves its axis open, so :code:`K(Vector, v)` is the extensor whose kernel is :code:`K` contracted with :code:`v`.
With fewer arguments than axes, the other axes stay on the result, so :code:`K(u)` is a kernel and not an extensor.
To get an extensor, name the open axis by its type, as in :code:`K(u, Vector)`.

Outermorphisms
--------------

An extensor from vectors to vectors only tells what happens to vectors.
Its *outermorphism* extends it to all grades, such that :code:`f(a ^ b) == f(a) ^ f(b)`.
Scalars stay the same, and a multivector of mixed grades is extended grade by grade.
:code:`f.outermorphism` gives this extension as an extensor.
A general linear transformation is a good example.

::

    >>> M = np.array([[2., 1.], [0., 3.]])
    >>> S = alg.vector(M)(Vector)
    >>> print(S(a))
    4.0 𝐞₁ + 6.0 𝐞₂
    >>> S.outermorphism
    outermorphism(kernel(MultiVector))
    >>> S.outermorphism(alg.pss) == np.linalg.det(M) * alg.pss
    True
    >>> S.outermorphism(Bivector)
    outermorphism(kernel(Bivector))
    >>> np.asarray(S.outermorphism(Bivector).kernel.values())
    array([[6.]])

The outermorphism scales the pseudoscalar by the determinant of the kernel, as it must.
On a vector, :code:`S.outermorphism` gives the same result as :code:`S`.
A specialization of the outermorphism, such as :code:`S.outermorphism(Bivector)`, has a kernel of its own.

A call of :code:`S` itself does not extend, so you must ask for the outermorphism with :code:`S.outermorphism`.
This is the one place where kingdon enforces a declared type.
Only an extensor with one open argument, declared :code:`Vector`, that returns a :code:`Vector`, has an outermorphism.
On all other geometric functions, :code:`f.outermorphism` raises a :class:`TypeError` when you read it.
Thus :code:`alg.involute.outermorphism` raises, because the argument of :code:`alg.involute` is not declared :code:`Vector`.
:code:`alg.involute(Vector).outermorphism` works.

Curried geometric functions, compositions and extensors from a kernel have an outermorphism too.
For example, :code:`(2 * S).outermorphism` works, and so does the outermorphism of a rotation:

::

    >>> alg3 = Algebra(3)
    >>> R3 = np.cos(.3) + np.sin(.3) * alg3.blades.e12
    >>> rotate3 = R3 >> Vector
    >>> rotate3
    sw(<curried Bireflection>, Vector)
    >>> u, v = alg3.vector([1., 2., 3.]), alg3.vector([0., 1., 4.])
    >>> np.allclose(rotate3.outermorphism(u ^ v).values(), (R3 >> (u ^ v)).values())
    True
    >>> np.allclose(rotate3.outermorphism(u ^ v).values(), (rotate3(u) ^ rotate3(v)).values())
    True

To rotate a bivector :code:`B`, use :code:`R >> B` and not :code:`(R >> Vector).outermorphism(B)`.
:code:`R >> B` compiles faster, and it is easier to read.
The outermorphism does fewer operations in each call: for a full rotor in :code:`Algebra(3)`, it does 9 multiplications, while :code:`R >> B` does 18.
But with floats the call itself takes most of the time, so the outermorphism can only be faster for a batch.

Elementary functions
--------------------

A geometric function that calls a function from :code:`alg.elementary` can be differentiated.
Register a new one with one partial derivative per argument, and its implementation in :code:`alg.namespace`:

::

    >>> tanh = alg.elementary('tanh', lambda x: 1 - alg.elementary.tanh(x) ** 2)
    >>> alg.namespace['tanh'] = np.tanh

Pass an array library directly with :code:`Algebra(3, namespace=np)` or override individual functions with a dictionary such as :code:`Algebra(3, namespace={'cos': np.cos})`.
Both forms keep Kingdon's defaults for missing names.
You can also overwrite an implementation in :code:`alg.namespace` before generating code.
:meth:`~kingdon.multivector.MultiVector.exp` uses :func:`~kingdon.elementary_function.stumpff` and :meth:`~kingdon.multivector.MultiVector.log` uses :func:`~kingdon.elementary_function.atan2c`.
