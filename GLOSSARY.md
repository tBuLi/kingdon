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
_Avoid_: extensor, operator dict

**Operator**:
A Map registered by name on an algebra.

**Multilinear map**:
A Map that is linear in each argument while the others are held fixed. `a * b` is multilinear, while `a + b` is linear but not multilinear.
_Avoid_: extensor

**Open argument**:
An argument a Map still needs.
_Avoid_: slot

**Arity**:
The number of open arguments of a Map.

**Specialization**:
A Map restricted to declared input types, with the same open arguments as the Map it narrows.

**Currying**:
Specializing a Map for the value of one of its open arguments, which gives a Map of the same kind without that argument.

**Partial application**:
Remembering an argument until the call without calculating anything from it in advance, as Maps without a symbolic compile do. The result is a Map like a curried one, but it has no curried coefficients.

**Curried coefficients**:
The parts of a curried Map's calculation that use only its curried arguments, calculated once and reused on every call. For a multilinear map without denominators, these are the entries of its kernel.
_Avoid_: baking

**Composition**:
A Map formed by applying a binary operator or another Map to the results of Maps.

**Power**:
A Map applied repeatedly to its own output, so `f ** 2` is `f(f)` and `f ** 0` is the identity.

**Kernel**:
The coefficients of a multilinear map on the basis blades of its inputs, as a multivector with one extra axis per input. It is not the null space.
_Avoid_: matrix, null space

**Shape**:
The array dimensions a Map inherits from its curried arguments.

**Outermorphism**:
The extension of a linear Map from vectors to vectors to all grades, such that `f(a ^ b) == f(a) ^ f(b)`.

**Symbolic pass**:
One run of a Map's function on symbolic multivectors of given input types and keys, which gives its output with type and layout resolved. Compilation and currying each do one per set of types and keys, and `ismultilinear` does one with all fixed components free. A composition and an outermorphism are Maps of a new function, whose symbolic pass runs the functions of their operands. The kernel needs none: it runs the compiled code on the basis blades.
_Avoid_: symbolic run
