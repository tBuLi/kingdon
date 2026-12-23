.. rubric:: Geometric functions only

.. begin-binary-table

.. list-table:: Binary operators on two geometric functions
   :header-rows: 1

   * - Operation
     - Python syntax
     - Result evaluated on its inputs
   * - Sum
     - :code:`f + g`
     - :code:`f(*args) + g(*args)`
   * - Difference
     - :code:`f - g`
     - :code:`f(*args) - g(*args)`
   * - Any GA product (outer product shown)
     - :code:`f ^ g`
     - :code:`f(*xs) ^ g(*ys)`
   * - Composition
     - :code:`f(g)`
     - :code:`f(g(x))` for compatible geometric functions that each take one input

.. end-binary-table

For separate argument groups, pass :code:`xs` followed by :code:`ys`.
For a sum or difference, the geometric functions must have the same number of open arguments
and the result takes its declared input types from :code:`f`.

.. begin-unary-table

Every unary operator and multivector method acts on the output of a geometric function and keeps its arguments,
so :code:`(~f)(x) == ~f(x)` and :code:`f.normalized()(x) == f(x).normalized()`.
Thus :code:`f ** 2` is :code:`x -> f(x) ** 2`, which differs from :code:`f * f`, a geometric function of two arguments.
To compose a geometric function with itself, use :func:`kingdon.linalg.matrix_power`.

.. end-unary-table
