# Kingdon

Kingdon is a geometric algebra library that generates specialised code for operations on multivectors. Read `GLOSSARY.md` for the domain language, and use its terms in code, docstrings and replies. Read the ADRs in `docs/adr/` before changing the area they cover; a change that contradicts an ADR updates the ADR in the same change, or is not made. Review changes with `REVIEW.md`.

Run the tests with `uv run pytest` (this includes the doctests in the docs pages listed in `pyproject.toml`) and lint with `uv run ruff check`.

## The math API is sacred

Kingdon is a math library, and the **math API** is what its users write: `Algebra`, creating multivectors, the operations between them, geometric functions, and the decorators that extend these. Every change to it breaks someone's code. Every addition to it is nearly as costly, because once users depend on it it cannot be taken back. So add to it only when the existing math API cannot express the need, and say why in the change.

It covers, for example:

- `Algebra(p, q, r, ...)` with the keyword arguments its docstring documents, and `Algebra.fromname`.
- Creating multivectors: `alg.multivector`, `alg.vector`, `alg.bivector`, `alg.evenmv`, `alg.oddmv`, `alg.purevector`, the named constructors such as `alg.point` and `alg.bireflection`, the blades (`alg.e12`, `alg.blades`), `alg.pss`, `alg.frame`, `alg.reciprocal_frame`, and the multivector types exported from `kingdon`.
- Operations: the Python operators, the named operators as both `alg.gp(x, y)` and `alg.gp[X, Y]`, and their `MultiVector` method forms.
- `MultiVector` methods such as `grade`, `keys`, `values`, `shape`, `map`, `filter`, `norm`, `normalized`, `dual`, `exp`, `log`, `sqrt`, `asmatrix` and `frommatrix`, and indexing.
- `alg.geometric_function`, `alg.derivative`, what their outputs can do, and `kingdon.linalg.matrix_power`.
- `alg.register`, `alg.add_operator` and elementary functions.
- `stack`, `expr_as_matrix`, `alg.graph` and the `%%graph` magic.
- The injection hooks.

Everything behind the math API is free to change. Rename, merge, split or delete private modules, classes and signatures whenever that makes the design deeper; never keep internal code shallow to spare a private caller.

## Coefficient type agnostic

Kingdon is coefficient type agnostic: the same multivector, operator and geometric function code runs on any coefficient that supports arithmetic, from Python numbers to SymPy expressions to arrays of any library. No coefficient type is special, SymPy and NumPy included.

When a coefficient type needs something kingdon does not do for every type, it gets it through an injection hook. New functionality uses an existing hook, or adds a new general one, which is a math API addition like any other. Keep kingdon's code free of `isinstance` checks, imports and branches for a particular coefficient type.

## Design

Build **deep** modules: a small interface over a large implementation, so a change to one idea is made in one place. Keep **coupling** low: a module uses another only through its interface, and each piece of knowledge (a list of operator names, a dispatch on types) lives in one module. These matter as much as correctness.

## Style

- One idea per line, however long. Break a line only when it holds more than one idea; never wrap code to PEP8's line limit.
- Docstrings are plain English, wrapped at 72 characters. Start with a sentence saying what the function does with its own parameters, by name, then say why in short sentences. They must make sense to a reader who has not read the surrounding code.
- Comments say *why*, when the code cannot. Code says what it does; version control holds what it used to do.
- Write as little code as possible. Prefer deleting and reusing over adding.
- Call the symbols of a symbolic pass `RationalPolynomial` in prose and `rat_poly` in names.

## Tests

Tests exercise the math API only, one test per public behaviour, so the internals stay free to change. Leave defaults and details a spec leaves open unpinned, and keep private names out of tests.
