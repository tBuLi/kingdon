# Operand classes delegate to MultiVector without a common ancestor

`GeometricFunction` and `TapeRecorder` both accept the operators of the algebra, and each lists its own delegation explicitly, as in `gp = __mul__ = MultiVector.gp`. They share no base class or mixin. Each class's list is its whole operator interface, readable in one place, and the two classes stay independent: a geometric function and a tape recorder change for different reasons, and a common ancestor would couple them through a shallow module that only forwards names.

## Considered Options

- **An `AlgebraOperators` mixin shared by both.** Removed in c6a6a00, because it coupled the two classes for the sake of a few lines of delegation.
