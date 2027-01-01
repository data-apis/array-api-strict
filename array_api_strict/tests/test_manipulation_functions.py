import numpy as np
from numpy.testing import assert_raises

from .._creation_functions import asarray
from .._dtypes import float64, int8
from .._manipulation_functions import concat, reshape, roll, stack


def test_concat_errors():
    assert_raises((TypeError, ValueError), lambda: concat((1, 1), axis=None))
    assert_raises(TypeError, lambda: concat([asarray([1], dtype=int8),
                                             asarray([1], dtype=float64)]))


def test_stack_errors():
    assert_raises(TypeError, lambda: stack([asarray([1, 1], dtype=int8),
                                            asarray([2, 2], dtype=float64)]))


def test_roll_tuple_shift_needs_matching_axis():
    x = asarray(np.arange(6).reshape((2, 3)))
    assert_raises(ValueError, lambda: roll(x, (1, 2)))
    assert_raises(ValueError, lambda: roll(x, (1, 2), axis=0))
    assert_raises(ValueError, lambda: roll(x, (1,), axis=(0, 1)))
    assert_raises(ValueError, lambda: roll(x, (1, 2), axis=(0,)))

    # A tuple shift with a tuple axis of the same length is fine, and so is
    # an int shift with any axis.
    np.testing.assert_array_equal(
        roll(x, (1, 2), axis=(0, 1))._array, np.roll(x._array, (1, 2), axis=(0, 1))
    )
    np.testing.assert_array_equal(
        roll(x, 1, axis=(0, 1))._array, np.roll(x._array, 1, axis=(0, 1))
    )
    np.testing.assert_array_equal(roll(x, 1)._array, np.roll(x._array, 1))


def test_reshape_copy():
    a = asarray(np.ones((2, 3)))
    b = reshape(a, (3, 2), copy=True)
    assert not np.shares_memory(a._array, b._array)

    a = asarray(np.ones((2, 3)))
    b = reshape(a, (3, 2), copy=False)
    assert np.shares_memory(a._array, b._array)

    a = asarray(np.ones((2, 3)).T)
    b = reshape(a, (3, 2), copy=True)
    assert_raises(ValueError, lambda: reshape(a, (2, 3), copy=False))


def test_reshape_copy_false_keeps_an_empty_view():
    a = asarray(np.empty((0,)))
    b = reshape(a, (0, 2), copy=False)
    assert b.shape == (0, 2)

    a = asarray(np.empty((0, 2)))
    b = reshape(a, (2, 0), copy=False)
    assert b.shape == (2, 0)

