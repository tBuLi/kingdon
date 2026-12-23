=======
History
=======

Unreleased
----------

**Features**

* Multivectors with scalar coefficients, symbolic or numeric, are now typeset with LaTeX in Jupyter and IPython (#183).
* ``float(x)`` converts a multivector that is a scalar to a python ``float`` (#174).

**Bugfixes**

* Fixed ``MultiVector.__setattr__`` writing to the wrong coefficient: it used the binary blade key as an index into ``_values`` instead of the position of that key in ``keys()``, so e.g. ``v.e1 = 10`` on ``alg.vector([1, 2, 3])`` overwrote ``e2``, and ``v.e3 = 10`` raised ``IndexError``. Permuted blades such as ``e21`` are now resolved to their canonical blade with the sign flipped, mirroring ``__getattr__`` (#180).

0.1.0 (2023-08-12)
------------------

* First release on PyPI.

0.2.0 (2024-01-09)
------------------

* Multivectors now have `map` and `filter` methods to apply element-wise operations to the coefficients.
* Make matrix representations of expressions using `expr_as_matrix`.
* Bugfixes.

0.3.0 (2024-03-11)
------------------
* Much faster codegen by the introduction of a GAmphetamine.js inspired RationalPolynomial class, which now replaces
  SymPy for codegen. Particularly for inverses this is orders of magnitude faster.
* Performed a numbotomy: numba is no longer a dependency since it actually didn't add much in most cases.
  Instead the user can now provide the Algebra with any wrapper function, which is applied to the generated functions.
  This can be numba.njit, but also any other decorator.

0.3.2 (2024-03-18)
------------------
* Fixed a high priority bug in the graph function.
* Fixed a bug that stopped multivectors from being callable.

1.0.0 (2024-04-17)
------------------
* Kingdon now has proper support for ganja.js animations and the graphs are interactive!
* Indexing a multivector will no longer access coefficients.
  The whole promise of GA is coordinate independence, so why would you need to access coefficients?
  Instead, slicing a multivector will pass on that information to the underlying datastructures
  (e.g. numpy array or pytorch tensor), and will return a new multivector.
  Moreover, you can use the new slicing syntax to set values as well.
  If you really still need access to the coefficients, there is always the getattr syntax or the .values() method.

1.0.5 (2024-06-26)
------------------
* Blades by grade syntax: alg.blades.grade(2).
* Fixed "define" error in ganja.js integration, kingdon now works with reveal.js voila template.

1.0.6 (2024-07-10)
------------------
Bugfixes to ganja.js integration:
* Make sure camera is an object before checking for 'mv' key.
* Improved draggable points for PGA.

1.1.0 (2024-08-10)
------------------
* Map and filter now support two argument functions. If such a funtion is provided,
  map/filter is applied on key, value pairs.
* Added exponential function for simple objects.
* Raising a mv to 0.5 is now correctly interpreted as a square root.
  This enables e.g. automatic differentiation.

1.1.2 (2024-11-15)
------------------
* Improved printing, especially for multivector with array or multivector coefficients.
* `pretty_blade` options added to algebra, to allow users to choose the printing of basis blades.
* getattr bugfix

1.2.0 (2024-12-16)
------------------
* Binary operators are now broadcasted across lists and tuples, e.g. `R >> [point1, point2]`.
* Projection (@) and conjugation (>>) are now symbolically optimized by default.
* Matrix reps made with `expr_as_matrix` now have better support for numerical (and multidimensional) multivectors.

1.3.0 (2025-03-10)
------------------
* Added custom basis support! You can now choose your own basis, to reduce the number of sign swaps. E.g. `e31` instead of `e13` for the j quaternion.
* Added `Algebra.fromname` alternative constructor, to initiate popular algebras with optimized bases, identical to `GAmphetamine.js`.
* Codegen has been made 2-15 times faster for basic operators.
* Updated the documentation.

1.3.1 (2025-06-06)
------------------
Bugfix release:
* matrix reps are now correct in all signatures (including custom signatures).
* Fixed setattr discrepancy when trying to set a basis blade with setattr.
* Support copying multivectors

1.4.0 (2025-07-11)
------------------
Massive large algebra improvement!
* In theory up to 36 dimensions are supported*
* Above d > 6 kingdon switches to large algebra mode and attempts to make optimizations
* Exotic algebras like 2DCSGA (R5,3), Mother Algebra (R4,4) and 3DCCGA (R6,3) are no longer out of reach, see teahouse!
* Bugfix: multivectors now take priority over numpy arrays in binary operators even when the numpy array is on the left.

2.0.0 (2026-03-03)
------------------
* Length of a multivector is now defined such that multivectors are sequences if their coefficients are arrays.
  This allows users to iterate over e.g. point clouds naturally.
* Improved documentation for array syntax.
* Large algebra performance improvements.

2.1.0 (2026-03-12)
------------------
* The conjugation operator ``>>`` now implements the twisted Clifford-Lipschitz action, meaning that it correctly implements sign flips on the basis of grade. Moreover, it now assumes that :math:`R\tilde{R}=1`, which allows us to carry out performance improvements in the future. See #123. This also means that if this not what you desire, you should implement your own sandwich operator.
* The projection ``@`` now assumes that the second argument is a versor (k-reflection).
* Graphs can now be updated on the fly with the ``GraphWidget.update`` method.
* The options provided to ``GraphWidget`` now also include a ``style`` argument, which allows you to set arbitrary arguments on ``canvas.style`` and so the graphs can now be customized to a much larger degree.

2.1.1 (2026-04-14)
------------------
Bugfix: width and height should be direct options to Algebra.graph

3.0.0 (2026-09-04)
------------------
* Kingdon now has a type system, inspired by ``GAmphetamine.js``. Multivector types such as ``point``, ``direction``, ``translation`` and ``bireflection`` are defined by a ``layout``: either a dict of basis blades, or a classmethod holding a GA expression, from which kingdon derives which coefficients are free and which are structural constants. Constants are no longer stored or computed with, so the generated code is shorter: the counts in the CSE table of the docs are now reached by the built-in operators. Register your own types with the ``extra_types`` (or ``types``) argument to ``Algebra``.
* The ``Algebra`` option ``graded`` has been renamed to ``full_layout``, since it now enforces that every multivector carries the full layout of its type.
* ``Algebra.register`` has been deprecated in favor of ``Algebra.add_operator``, which is what it really does: it adds a new operator to the algebra. The old name still works but raises a ``FutureWarning``.
* ``MultiVector`` is no longer callable. To evaluate an expression for numerical values, build the multivector numerically or compile the expression with ``Algebra.add_operator``/``Algebra.compile``.
* Einops is now supported on Multivectors, allowing users to write einops expressions on multivector coefficients and seamlessly mix them with kingdon operations. See #46.
* GAmphetamine.js inspired Common Subexpression Elimination (CSE) has been implemented, resulting in code that is as fast as hand optimized code for known test cases.
* The ``Algebra.add_operator`` decorator now uses the new CSE by default, so compiled functions are now even faster without any changes to user code.
* ``Algebra.compile`` is no longer a decorator: it now takes the expression followed by the symbolic multivectors to compile it for, and returns a ``CompiledExpression``.
* ``Algebra.graph`` now accepts multivectors whose coefficients are arrays, so meshes and point clouds are a single subject instead of thousands. The shape of the multivector decides what is drawn: ``(N,)`` gives ``N`` separate elements, ``(N, 2)`` line segments and ``(N, 3)`` filled triangles. The coefficients are sent to ``ganja.js`` as a single binary buffer, which is much faster than graphing the elements one by one. See the "Meshes and point clouds" section of the docs.
* ``RationalPolynomial`` now has a ``diff`` method similar to that of SymPy.
* The ``set`` method of Multivectors can be used within compiled functions to update coefficients in-place instead of returning a multivector.
* Large algebras (``large=True``) have no multivector types: every multivector is a plain ``MultiVector``. The k-vector constructors such as ``alg.vector`` and ``alg.pseudovector`` are still but they simply construct a ``MultiVector`` of that grade. ``Algebra.add_operator`` requires ``symbolic=True`` in a large algebra.

3.1.0 (2026-11-01)
------------------
**Features**

* ``abs(mv)`` now works on multivectors and returns ``abs(mv.norm().e)``, so masks like ``points[abs(lines) < 1]`` work. Closes #42 (thanks @HarshRajSinghania).
* New ``%%graph`` cell magic for Jupyter: ``Algebra.graph`` arguments one subject per line, options as flags, e.g. ``%%graph -lineWidth 3 -grid``. It is registered automatically when kingdon is imported in IPython, or with ``%load_ext kingdon``. Closes #138.
* ``import kingdon`` is faster: the graph dependencies (``anywidget``, ``IPython``) are only imported when a graph is made.
* Integer powers ``x ** n`` now use exponentiation by squaring.
* Python 3.10 and 3.14 are now supported.

**Bugfixes**

* Integer powers of multivectors with interval-valued or otherwise non-scalar coefficients were wrong, because squares duplicated their symbolic operand. Fixes #152 (thanks @Samuel-Hills).
* Basis blades outside the algebra are ignored again when constructing a multivector, instead of raising an error. Fixes #144 (thanks @Concode0).
* The sandwich product ``>>`` crashed in ``full_layout`` mode. Fixes #156.
* Numba could not compile functions whose result, or one of whose inputs, is an empty multivector, e.g. ``e0 * e0`` in PGA. Fixes #137.
* ``Algebra.add_operator`` crashed in ``full_layout`` mode.
* In ``large`` mode, array-valued multivectors failed, and ``torch.compile`` took extremely long.
* ``proj`` had no docstring.
* The automatic ``dual`` and ``undual`` modes raise ``ValueError`` instead of a bare ``Exception`` when the algebra has no suitable dual.

**Development**

* Packaging moved from ``setup.py`` to ``pyproject.toml``, and development to uv (thanks @arsenovic). Releases are published with PyPI trusted publishing.
* The code is now linted with ruff.

3.1.1 (2026-11-04)
------------------
* Added backpressure from python to javascript in the ``GraphWidget``, such that scenes that cannot keep up with the frame rate do not end up flooding the kernel, but rather cause the frame rate to drop.

3.2.0 (2026-11-15)
------------------
**Features**

* A type can now be made of several multivectors, by subscripting the type it is made of: ``class LineSegment(Point[2]): pass`` is a line segment made of two points, and ``class PolyLine(Point[None]): pass`` takes any number of them. Such a type keeps its identity through operators, so ``motor >> segment`` is a ``LineSegment`` again. The two points are not part of the shape of a line segment: a single one has shape ``()``. Use ``segment.asmvtype(Point)`` to get at the points, and ``points.asmvtype(LineSegment)`` to go back. See the "Types made of several multivectors" section of the docs.
* A type and the types that are made of it share their generated code, so a ``LineSegment`` does not compile again what was already compiled for a ``Point``.
* Subscripting a type, e.g. ``MultiVector[10]``, now gives a ``Shape`` instead of a ``(MultiVector, 10)`` tuple. This is the same object that ``mv.shape`` returns, and it serves both as typehint in ``Algebra.add_operator`` and as base class. Existing typehints keep working.
* ``asmvtype`` can now cast between two types that have the same layout.

**Documentation**

* The docs have moved to the Shibuya theme, with a page per module in the API reference, a separate operators page, and a videos page (thanks @arsenovic).

3.3.0 (2026-11-24)
------------------
**Features**

* ``exp`` works on bivectors over arrays whose arrays implement ``__array_namespace__`` of the array API standard, such as numpy and jax arrays; for others, such as torch tensors, provide the helper functions explicitely. Each element in the mv array gets the right formula, whether it squares to a negative number (rotation), a positive one (boost, dilation) or zero (translation), so one batch can mix them. The dtype is kept, real or complex, and gradients are finite at zero and at large angles.
* New ``log`` method, the principal logarithm of a simple rotor, for python numbers, arrays and sympy expressions. Like ``exp(cosh=, sinhc=, sqrt=)``, ``log(atanh=, sqrt=)`` takes user-provided functions.
* ``exp`` and ``log`` never branch on the values of the coefficients, so array libraries can trace them to compile them or map them over a batch.
* ``x.pss`` gives the pseudoscalar coefficient of ``x`` in any dimension (#64).
* ``==`` works for multivectors with array coefficients and returns a single ``bool``. Multivectors are compared blade by blade: a blade missing on one side counts as zero, and the fixed values of a type count as coefficients, so multivectors of different types can be equal.
* Operators are now geometric functions. You can specialize a geometric function for input types, curry it for argument values, compose it with other geometric functions, and raise it to a power. See the new documentation page on geometric functions.
* Currying calculates the parts that use only the curried arguments one time, for numbers, arrays and symbols. If the curried argument enters the operation non-linearly, as ``R`` does in ``alg.sw(R)``, this makes each call cheaper.
* An extensor, a multilinear geometric function, has a ``kernel``: its coefficients on the basis blades of its inputs. On any other geometric function the kernel raises a ``TypeError``. For a type with a fixed component, such as ``Point``, multilinear means multilinear in homogeneous coordinates.
* A specialization and a type hint describe the arguments of a geometric function and do not check them.
* You can make an extensor from a kernel, for example ``alg.bivector(K)(Vector, Vector)``. This gives extensors that GA operations cannot easily express. A multivector called with multivectors contracts them with its axes, so ``K(a, b) == K(Vector, Vector)(a, b)``.
* ``f.outermorphism`` extends an extensor from vectors to vectors to all grades, for example ``(R >> Vector).outermorphism(B) == R >> B``. A call of ``f`` itself does not extend.
* The sum and difference of two geometric functions apply both operands to the same open arguments.
* Operators with ``symbolic=False``, and the built-in operators of a large algebra, are geometric functions too. They remember a given argument until the call and calculate nothing in advance. Thus ``alg.sw(None, y)`` also works in a large algebra.

**Changes**

* An empty multivector now equals ``alg.scalar(e=0)``, and e.g. ``pga.multivector(e21=-1) == pga.blades.e12``.
* The shape of a multivector broadcasts the shapes of its coefficients, so a python number next to arrays takes their shape. Coefficients with incompatible shapes raise a ``ValueError`` instead of giving the shape ``()``.
* Breaking: only parameters without a default value are arguments of an operator. Thus ``def d(a, b=2)`` takes one argument, and ``d(x, y)`` raises ``TypeError``.
* An operator prints as its name and its arguments, for example ``gp(MultiVector, MultiVector)``.
* Breaking: ``add_operator`` with ``symbolic=False`` raises ``TypeError`` for a keyword argument it does not know, such as the old ``outermorphism=True``, because such keywords go to the lambdifier and a ``symbolic=False`` operator has none.
* ``kingdon.powers`` is renamed to ``kingdon.reductions``, since it now also holds ``tree_sum``. Importing ``kingdon.powers`` still works, but raises a ``FutureWarning``.

**Bugfixes**

* Common subexpression elimination (``cse=True``, the default) gave wrong results for some expressions, such as ``(a + b) * a`` on full multivectors. Now it gives the same results as ``cse=False``.
* With ``cse=True``, an argument named ``t`` no longer gives wrong results, and an expression such as ``(a * s) * ~a + s * a * s`` no longer raises ``SyntaxError``.
* With ``cse=True``, code generation no longer raises an error on a polynomial such as ``2 - 2*b2*b2``, or on some float coefficients smaller than 1.
* A ``symbolic=False`` operator that uses a constant multivector, such as ``alg.blades.e12`` in ``a + (alg.blades.e12 | a)``, gives the correct keys and values.
* A ``symbolic=False`` operator that calls an operator that is not yet compiled for these types no longer raises ``KeyError``.
* Codegen no longer builds sums by adding terms one at a time to a growing total, which is quadratic in the number of terms, but pairwise with the new ``kingdon.reductions.tree_sum``. This applies to multiplying polynomials, to the products of multivectors and to common subexpression elimination, so e.g. division in a 5D ``full_layout`` algebra compiles in seconds instead of running forever (#94).

3.3.1 (2026-11-25)
------------------

**Bugfixes**

* Multivectors are now hashable. Treat this as an unsafe_hash: hashed multivectors are assumed immutable, but that is not enforced. (``3.3.0`` forgot to pack this feature.)
