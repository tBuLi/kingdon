# Use the Python Array API for runtime linear algebra

An elementary function can return several coefficients. This lets Kingdon differentiate a linear algebra operation as a whole and leaves the choice of algorithm to the runtime namespace.

Runtime linear algebra follows the Python Array API so users can pass an array library directly to `Algebra(namespace=...)`. Supplied names override individual defaults because array libraries need not provide Kingdon's own elementary functions.

For `kingdon.linalg.solve`, the namespace supplies `linalg.solve` and determines how singular systems are reported.
