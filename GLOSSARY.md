# Kingdon

A geometric algebra library that generates specialized code for operations on multivectors.

## Language

### Coefficients

**Coefficient type agnostic**:
Supporting different coefficient types in multivectors, such as Python numbers, SymPy expressions and NumPy arrays, through the same multivector and Map APIs, including currying. This is achieved by making zero assumptions or assertions of what the input coefficients actually are: as long as its a type that supports basic arithmatic, it is a valid coefficient.

### Multivector types

**Layout**:
The blades of a multivector type, each either a free component or a fixed component.

**Free component**:
A blade of a layout whose coefficient is stored per multivector.

**Fixed component**:
A blade of a layout whose coefficient is the same for every multivector of that type, such as the `1` of a normalized point.
_Avoid_: structural constant, fixed coordinate

### Maps

**Map**:
A function from multivectors to a multivector that an algebra can generate code for. Being a Map does not imply linearity.
_Avoid_: extensor

**Operator**:
A Map registered by name on an algebra.

**Operator dict**:
The object that holds the Python function that defines a Map, such as `kingdon.operators.gp`. The operator dict also keeps the code that kingdon generates from this Python function, for each set of input types and keys. A Map and its specializations share one operator dict. An operator dict is not a Map.

**Code generator**:
The part of an operator dict that makes the code for one set of input types and keys. There are three code generators. The symbolic code generator compiles a symbolic pass. The recording code generator compiles a record of the operators that the defining Python function calls. In a large algebra, the direct code generator calls the defining Python function on the multivectors. The direct code generator compiles nothing.
_Avoid_: compiler

**Multilinear map**:
A Map that is linear in each argument while the others are held fixed. `a * b` is multilinear, while `a + b` is linear but not multilinear. A fixed component counts as the one factor of its argument, so for a type that has one this means multilinear in homogeneous coordinates.
_Avoid_: extensor

**Open argument**:
An argument a Map still needs.
_Avoid_: slot

**Arity**:
The number of open arguments of a Map.

**Specialization**:
A Map with declared input types, with the same open arguments as the Map it came from. The types describe the inputs that its kernel, shape and outermorphism are for, and are not checked.

**Currying**:
Specializing a Map for the value of one of its open arguments, which gives a Map of the same kind without that argument.

**Partial application**:
Remembering an argument until the call without calculating anything from it in advance, as Maps without a symbolic compile do. The result is a Map like a curried one, but it has no curried coefficients.

**Factor**:
To divide the symbolic pass of a curried Map into its factors. Currying factors a Map only with the symbolic code generator on kingdon's own symbols; otherwise currying is a partial application.
_Avoid_: split

**Factors**:
The two functions that factoring a curried Map gives: one calculates the curried coefficients from the curried arguments, the other calculates the output from the curried coefficients and the open arguments.

**Curried coefficients**:
The parts of a curried Map's calculation that use only its curried arguments, calculated once and reused on every call. Curried coefficients that agree up to sign are shared. A multilinear map can use one curried coefficient in several entries of its kernel.
_Avoid_: baking

**Composition**:
A Map formed by applying a binary operator or another Map to the results of Maps.

**Power**:
A Map applied repeatedly to its own output, so `f ** 2` is `f(f)` and `f ** 0` is the identity.

**Kernel**:
The coefficients of a multilinear map on the basis blades of its inputs, as a multivector with one extra axis per input. It is not the null space. Called with input types it gives its Map, and called with multivectors it contracts them with its axes.
_Avoid_: matrix, null space

**Evaluation map**:
The Map that takes a kernel and multivectors of given types, and contracts them with its axes. There is one for each kernel type and set of input types, shared by all kernels of that type. Currying its kernel gives the kernel's Map.
_Avoid_: kernel contraction

**Shape**:
The array dimensions a Map inherits from its curried arguments.

**Outermorphism**:
The extension of a linear Map from vectors to vectors to all grades, such that `f(a ^ b) == f(a) ^ f(b)`.

**Symbolic pass**:
One run of the Python function that defines a Map, on symbolic multivectors of given input types and keys. The result is the output of the Map, with the output type and layout resolved. Evaluation, currying and kernel extraction share a pass when they use the same symbols, input types, keys and unrolled dimensions. Currying and kernel extraction use Kingdon's own symbols. For the kernel, this symbolic pass is for the whole layout of the declared types. A composition and an outermorphism are Maps with a new defining Python function. The symbolic pass of this new Python function runs the defining Python functions of the operands.
_Avoid_: symbolic run
