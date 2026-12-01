Geometric functions
===================

Algebra operations and functions decorated with :meth:`~kingdon.algebra.Algebra.add_operator`
are geometric functions. Call a geometric function with multivectors to evaluate it, with types to specialize it,
or with a mixture of values and open arguments to curry it. See :doc:`../geom_funcs`
for examples of binding and composing geometric functions, and :doc:`../workings` for the
implementation of code generation.

.. currentmodule:: kingdon.operator_dict

.. autosummary::
   :toctree: generated/
   :nosignatures:

   GeometricFunction
   AlgebraError
