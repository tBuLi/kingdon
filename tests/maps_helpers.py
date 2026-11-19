""" Helpers shared by the test_maps_* files. """
import numpy as np
import pytest
import sympy

from .test_array import to_numpy

rng = np.random.default_rng(0)


def fails_loudly():
    """ For the errors where the spec says that something raises and leaves the exception open. A line before it has to show that the feature exists. """
    return pytest.raises(Exception)


def sample(constructor, *batch, xp=np):
    """ A multivector from `constructor` with random free components, none of them zero. """
    values = rng.uniform(0.5, 2, (len(constructor(name='x').keys()), *batch))
    return constructor(xp.asarray(values)) if batch or xp is not np else constructor(values.tolist())


def _close(u, v):
    if isinstance(u, sympy.Expr) or isinstance(v, sympy.Expr):
        difference = sympy.expand(sympy.simplify(sympy.expand(u - v)))
        return all(abs(c) < 1e-9 for c in difference.as_coefficients_dict().values())
    # jax defaults to float32, where a coefficient that nearly cancels depends on the order of the operations by far more than the default `atol`.
    return np.allclose(to_numpy(u), to_numpy(v), atol=1e-5)


def same(a, b):
    """ True if `a` and `b` have the same coefficient on every blade, whichever keys and type they hold it under. """
    return all(_close(getattr(a, blade), getattr(b, blade)) for blade in a.algebra.canon2bin)


def ismultilinear(m) -> bool:
    """
    Whether a Map has a kernel, which only a multilinear map has.
    """
    try:
        m.kernel
    except TypeError as error:
        if 'not multilinear' not in str(error):
            raise
        return False
    return True
