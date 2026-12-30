# Solve extensor equations on the declared multivector types

`kingdon.linalg.solve(f, b)` returns the unique solution of `f(x) = b` in the declared input type of the unary extensor `f`. The input and output layouts may differ but must have equally many free components. Counting free components lets users solve for a normalized point even though its fixed weight gives the kernel an extra column.

The right-hand side must be convertible to the output type of `f` with `asmvtype`. A missing free component means zero and still constrains the solution. The shapes of the operands broadcast.

For an extensor `g` of any degree, `kingdon.linalg.solve(f, g)` returns a geometric function `h` with the open arguments of `g` such that `f(h(...)) = g(...)`. Requiring `h` to be an extensor would exclude valid solutions. For example, subtracting a fixed point from a point gives a direction, but the inverse sends the zero direction to a normalized point.
