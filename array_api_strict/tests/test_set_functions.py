import pytest
from hypothesis import given
from hypothesis.extra.array_api import make_strategies_namespace

import array_api_strict as xp

xps = make_strategies_namespace(xp)


@pytest.mark.parametrize("func", [xp.unique_all, xp.unique_inverse])
@given(xps.arrays(dtype=xps.scalar_dtypes(), shape=xps.array_shapes()))
def test_inverse_indices_shape(func, x):
    """
    Inverse indices share shape of input array

    See https://github.com/numpy/numpy/issues/20638
    """
    out = func(x)
    assert out.inverse_indices.shape == x.shape


def test_isin_invert():
    x = xp.asarray([1, 2, 3])
    excluded = xp.asarray([1, 3])
    assert xp.all(xp.isin(x, excluded, invert=True) == xp.asarray([False, True, False]))
