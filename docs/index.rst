=================================================
Kingdon *— Pythonic Geometric Algebra Package*
=================================================

Features
--------

Kingdon is a Geometric Algebra (GA) library which combines a Pythonic API with
symbolic simplification and just-in-time compilation to achieve high-performance in a single package.

.. rst-class:: kd-features

- Symbolically optimized code generation.
- Leverage sparseness of input.
- `ganja.js <https://github.com/enkimute/ganja.js>`__ enabled graphics in jupyter notebooks.
- Agnostic to the input types: work with GA's over `numpy <https://numpy.org/>`__ arrays, `torch <https://pytorch.org/>`__ tensors, `sympy <https://www.sympy.org/>`__ expressions, etc. Any object that overloads addition, subtraction and multiplication makes for valid multivector coefficients in :code:`kingdon`.
- Automatic broadcasting, such that transformations can be applied to e.g. point-clouds.
- Compatible with `einops <https://einops.rocks/>`__ if you :code:`import kingdon.einops_backend` before you do your einops magic.
- Operators are Maps: you can specialize them for types, curry them, compose them, and get their kernel. Currying makes calls faster if the curried argument enters non-linearly, as :code:`R` does in :code:`R >> x`.
- Compatible with `numba <https://numba.pydata.org/>`__ and other JIT compilers to speed-up numerical computations.

Teahouse Menu
-------------
A small selection of our items:

.. include:: _gallery.rst.inc

Cite as
-------

.. code-block:: bibtex

    @misc{roelfs2025willingkingdoncliffordalgebra,
          title={The Willing Kingdon Clifford Algebra Library},
          author={Martin Roelfs},
          year={2025},
          eprint={2503.10451},
          archivePrefix={arXiv},
          primaryClass={cs.MS},
          url={https://arxiv.org/abs/2503.10451},
    }

.. toctree::
   :caption: Getting started
   :hidden:

   Introduction <self>
   installation
   usage
   operators

.. toctree::
   :caption: User guide
   :hidden:

   arrays
   maps
   types
   examples/index

.. toctree::
   :caption: Reference
   :hidden:

   api/index
   history

.. toctree::
   :caption: Development
   :hidden:

   workings
   contributing
   authors
