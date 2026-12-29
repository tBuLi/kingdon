# Kingdon

A geometric algebra library that generates specialized code for operations on multivectors.

## Language

### API

**Math API**:
What users of kingdon write: `Algebra`, creating multivectors, the operations between them, geometric functions, the decorators that extend these, and the injection hooks. Changing it breaks users and adding to it cannot be undone, so it changes only for a stated reason; everything behind it is free to change.
_Avoid_: public API

**Injection hook**:
An `Algebra` argument through which a user can inject specific functionality: `wrapper=`, `namespace=`, `values_asarray=`, `symbolcls` and `codegen_symbolcls`.

### Coefficients

**Coefficient type agnostic**:
Supporting different coefficient types in multivectors, such as Python numbers, SymPy expressions and NumPy arrays, through the same multivector and geometric function APIs, including currying. This is achieved by making zero assumptions or assertions of what the input coefficients actually are: as long as its a type that supports basic arithmatic, it is a valid coefficient.

**Elementary function**:
A function of one or more coefficients that returns one or more coefficients, such as a cosine or the solution of a linear system. It may know its derivative in terms of other elementary functions, while the algebra's namespace supplies its **runtime** implementation.
_Avoid_: transcendental function

### Multivector types

**Layout**:
The blades of a multivector type, each either a free component or a fixed component.

**Free component**:
A blade of a layout whose coefficient is stored per multivector.

**Fixed component**:
A blade of a layout whose coefficient is the same for every multivector of that type, such as the `1` of a normalized point.
_Avoid_: structural constant, fixed coordinate

**Algebraic subtype**:
A multivector type whose **layout** fits in that of another type of the same algebra, whatever classes they inherit from: its free components are free in the other, and the two agree on the fixed components of the other. A point is an algebraic subtype of a trivector in 3DPGA, and of a bivector in 2DPGA.
_Avoid_: subclass

### Geometric functions

**Geometric function**:
A function of any number of multivectors to a multivector that an algebra can generate code for. A geometric function need not be linear.
_Avoid_: Map, map

**Operator**:
A geometric function registered by name on an algebra.

**Operator dict**:
The object that holds the Python function that defines a geometric function, such as `kingdon.operators.gp`. The operator dict also keeps the code that kingdon generates from this Python function, for each set of input types and keys. A geometric function and its specializations share one operator dict. An operator dict is not a geometric function.

**Code generator**:
The part of an operator dict that makes the code for one set of input types and keys. There are three code generators. The symbolic code generator compiles a symbolic pass. The recording code generator compiles a record of the operators that the defining Python function calls. In a large algebra, the direct code generator calls the defining Python function on the multivectors. The direct code generator compiles nothing.
_Avoid_: compiler

**Runtime**:
When generated code runs on coefficients, of any type, SymPy expressions included. Names in generated code then mean what `Algebra.namespace` gives them.
_Avoid_: numeric, numerical

**Codegen**:
When generated code runs on RationalPolynomials, as in the symbolic pass of another geometric function, so that it builds code instead of values. Names in generated code then mean the elementary functions.
_Avoid_: symbolic, which SymPy coefficients also are

**Extensor**:
A **geometric function** that is linear in each argument while the others are held fixed, including in every **fixed component** of its output. A **fixed component** can supply the factor for its argument, so linearity is in homogeneous coordinates. For example, `a * b` is an extensor, while `a + b` is linear but not an extensor.
_Avoid_: multilinear map

**Open argument**:
An argument a geometric function still needs.
_Avoid_: slot

**Arity**:
The number of open arguments of a geometric function.
_Avoid_: degree

**Specialization**:
A geometric function with declared input types, with the same open arguments as the geometric function it came from. The types describe the inputs that its kernel, shape and outermorphism are for. A multivector instance given as input must be of its declared type or an **algebraic subtype** of it, and so must the type when specializing again.

**Currying**:
Specializing a geometric function for the value of one of its open arguments, which gives a geometric function without that argument. Currying can make an extensor of a geometric function that is not one, as binding `R` does for `R >> x`.

**Partial application**:
Remembering an argument until the call without calculating anything from it in advance, as geometric functions without a symbolic compile do. The result is a geometric function like a curried one, but it has no curried coefficients.

**Factor**:
To divide the symbolic pass of a curried geometric function into its factors. Currying factors a geometric function only with the symbolic code generator on RationalPolynomials; otherwise currying is a partial application.
_Avoid_: split

**Factors**:
The two functions that factoring a curried geometric function gives: one calculates the curried coefficients from the curried arguments, the other calculates the output from the curried coefficients and the open arguments.

**Curried coefficients**:
The parts of a curried geometric function's calculation that use only its curried arguments, calculated once and reused on every call. Curried coefficients that agree up to sign are shared. An extensor can use one curried coefficient in several entries of its kernel.
_Avoid_: baking

**Composition**:
A geometric function formed by applying a binary operator or another geometric function to the results of geometric functions.

**Power**:
A geometric function whose output is that of another raised to a power, so `f ** 2` is `f(x) ** 2`.

**Matrix power**:
A geometric function composed with itself `n` times. For an **extensor** with identical input and output layouts and no **fixed components**, its kernel is the `n`th power of the original's kernel as a matrix.

**Solution of an extensor equation**:
For an **extensor** `f` with one **open argument**, the solution of `f(x) = b` is the multivector `x` of its declared input type, even when the input and output **layouts** differ. For an **extensor** `g` of any **arity** on the right, the solution is a **geometric function** `h` with the open arguments of `g` such that `f(h(...)) = g(...)`.
The right-hand side must be convertible to the output type of `f`. The **shapes** of both sides broadcast.

**Kernel**:
The coefficients of an **extensor** as a multivector of its output type, with one axis per input spanning its full **layout**, including **fixed components**. The kernel stores only **free components** of the output, but calling it with multivectors must reproduce the entire output of the extensor, including its **fixed components**. Called with input types it gives its extensor.
_Avoid_: matrix, null space

**Evaluation extensor**:
The extensor that takes a kernel and multivectors of given types, and contracts them with its axes. There is one for each kernel type and set of input types, shared by all kernels of that type. Currying its kernel gives the kernel's extensor.
_Avoid_: evaluation map, kernel contraction

**Shape**:
The array dimensions a geometric function inherits from its curried arguments.

**Outermorphism**:
The extension of an extensor from vectors to vectors to all grades, such that `f(a ^ b) == f(a) ^ f(b)`.

**Symbolic pass**:
One run of the Python function that defines a geometric function, on symbolic multivectors of given input types and keys. The result is the output of the geometric function, with the output type and layout resolved. Evaluation, currying and kernel extraction share a pass when they use the same symbols, input types, keys and unrolled dimensions. Currying and kernel extraction use RationalPolynomials. For the kernel, this symbolic pass is for the whole layout of the declared types. A composition and an outermorphism are geometric functions with a new defining Python function. The symbolic pass of this new Python function runs the defining Python functions of the operands.
_Avoid_: symbolic run

**Output grades**:
The grades present in the output layout of a **geometric function** for the full input layouts of its **specialization**, including fixed components.

**Differential operator**:
A linear operator on a **geometric function** whose multivector coefficients act by the chosen product on derivatives of the function.

**Multivector derivative**:
The **differential operator** formed by weighting the partial derivative along each blade of a selected open argument by the inverse of that blade. The type of the argument selects the blades. Blades without an inverse, those of a degenerate metric, are left out.

**Vector derivative**:
The **multivector derivative** with respect to a vector: the grade-one **differential operator** formed by weighting each coordinate partial derivative of a selected open vector argument by its reciprocal frame vector. An active rotation by a constant rotor rotates these vector coefficients while keeping the coordinate partials fixed. Restriction to a coordinate subspace retains the partials for its surviving coordinates.

**Directional derivative operator**:
The scalar **differential operator** obtained by contracting a direction with the **vector derivative**. Rotating both operands by the same constant rotor preserves this operator.

**Grades of a differential operator**:
The grades present in its multivector coefficients after terms for the same partial derivative are combined. Repeated differentiation with respect to the same coordinate of the same open argument uses the same commuting symbol. For example, the flat vector derivative has grade one and its square has grade zero.

**Simplicial derivative**:
The **differential operator** formed by wedging the vector derivatives of independent vector arguments in reverse argument order and dividing by the factorial of their number.

**Constant coefficient of a differential operator**:
A value held fixed when the **differential operator** acts on a **geometric function**. A multivector coefficient retains its position in each product.

**Shape bivector**:
For a tangent direction at a point, the inverse unit tangent blade times its directional derivative there. It describes how the tangent blade turns along that direction.

**Covariant derivative**:
For a tangent multivector field on an embedded manifold, the tangent projection of its directional derivative.
