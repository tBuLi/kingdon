# Operators on geometric functions act on their outputs

Every operator of the algebra, unary or binary, that is given geometric functions as operands acts on their outputs: `~f` is `x ↦ ~f(x)`, `R >> f` is `x ↦ R >> f(x)` and `f ^ g` is `(x, y) ↦ f(x) ^ g(y)`. The same holds for every multivector method, so anything that can be written on a multivector can be written on a geometric function. A unary operator keeps the arguments of its operand, while a binary operator gives each operand its own, except a sum or difference, which shares them so that it stays an extensor. Hence `f ** 2` is `x ↦ f(x) ** 2` and differs from `f * f`, which is `(x, y) ↦ f(x) * f(y)`.

Operations on the function itself, such as composing it with itself, its inverse function, its exponential as a series of compositions or its eigenvalues, live in `kingdon.linalg` as free functions under numpy's names, such as `linalg.matrix_power(f, n)`, and raise for a geometric function that is not an extensor. A name lives on the geometric function only if it has no meaning on a multivector, as with `kernel`, `outermorphism` and `differential`, or means the same on its output, as with `grades` and `shape`.

## Considered Options

- **Unary operators act on the function itself**, so that `f ** n` is a power of composition and `f.inv()` the inverse function. Rejected because it contradicts how `-f`, `a * f` and `R >> f` act, and leaves no spelling for the operators on the output.
- **One name with both meanings**, as numga's `inverse` is the inverse multivector of a value and the inverse function of a map. Rejected because the meaning then depends on the operand.
- **A `f.la` accessor next to the `linalg` module.** Rejected as a second spelling of the same operations.
