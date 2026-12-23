""" String hints become the types they name, evaluated in the module of the function. That a hint narrows is ticket 03, in test_geom_funcs_binding. """
from typing import TYPE_CHECKING

import numpy as np
import pytest

from kingdon import Algebra, MultiVector, stack

from .geom_funcs_helpers import same, sample

if TYPE_CHECKING:
    from decimal import Decimal as OnlyForTypeCheckers

Pair = MultiVector[2]


@pytest.mark.parametrize('symbolic', [True, False], ids=['symbolic', 'recorded'])
def test_dynamic_hint_selects_the_last_vector_at_each_stack_length(symbolic):
    alg = Algebra(2)

    @alg.add_operator(symbolic=symbolic)
    def last_plus(offset, xs: MultiVector[None]):
        return offset + list(xs)[-1]

    offset = sample(alg.vector)
    curried = last_plus(offset)
    for xs in (sample(alg.vector, 2), sample(alg.vector, 3, 4)):
        expected = offset + xs[-1]
        assert same(last_plus(offset, xs), expected)
        assert same(curried(xs), expected)
        assert same(last_plus(None, xs)(offset), expected)


def test_string_hint_becomes_the_type_it_names_in_the_module_of_the_function():
    alg = Algebra(2)
    x, y = sample(alg.multivector), sample(alg.multivector)

    @alg.add_operator(symbolic=True)
    def stack_product(mvs: 'Pair'):
        a, b = mvs
        return a * b

    assert same(stack_product(stack([x, y], np.asarray)), x * y)


def test_string_hint_on_a_name_imported_only_under_type_checking_raises_name_error_at_first_use():
    alg = Algebra(2)

    @alg.add_operator(symbolic=True)
    def typo(a: 'OnlyForTypeCheckers'):
        return a

    with pytest.raises(NameError):
        typo(sample(alg.vector))
