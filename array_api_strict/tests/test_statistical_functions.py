import cmath

import pytest

import array_api_strict as xp

from .._flags import ArrayAPIStrictFlags, set_array_api_strict_flags


# sum, prod, and trace were changed in 2023.12 to not upcast floating-point dtypes
# with dtype=None
@pytest.mark.parametrize('func_name', ['sum', 'prod', 'trace'])
def test_sum_prod_trace_2022_12(func_name):
    set_array_api_strict_flags(api_version='2022.12')

    if func_name == 'trace':
        func = getattr(xp.linalg, func_name)
    else:
        func = getattr(xp, func_name)

    a_real = xp.asarray([[1., 2.], [3., 4.]], dtype=xp.float32)
    a_complex = xp.asarray([[1., 2.], [3., 4.]], dtype=xp.complex64)
    a_int = xp.asarray([[1, 2], [3, 4]], dtype=xp.int32)

    assert func(a_real).dtype == xp.float64
    assert func(a_complex).dtype == xp.complex128
    assert func(a_int).dtype == xp.int64

@pytest.mark.parametrize('func_name', ['sum', 'prod', 'trace'])
def test_sum_prod_trace_2023_12(func_name):
    a_real = xp.asarray([[1., 2.], [3., 4.]], dtype=xp.float32)
    a_complex = xp.asarray([[1., 2.], [3., 4.]], dtype=xp.complex64)
    a_int = xp.asarray([[1, 2], [3, 4]], dtype=xp.int32)

    if func_name == 'trace':
        func = getattr(xp.linalg, func_name)
    else:
        func = getattr(xp, func_name)

    assert func(a_real).dtype == xp.float32
    assert func(a_complex).dtype == xp.complex64
    assert func(a_int).dtype == xp.int64


# mean(complex-valued array) is allowed from 2024.12 onwards
def test_mean_complex():
    a = xp.asarray([1j, 2j, 3j])

    with ArrayAPIStrictFlags(api_version='2023.12'):
        with pytest.raises(TypeError):
            xp.mean(a)

    m = xp.mean(a)
    assert cmath.isclose(complex(m), 2j)

    # mean of integer arrays is still not allowed
    with pytest.raises(TypeError):
        xp.mean(xp.arange(3))


def test_cumsum_device():
    x = xp.arange(3, device=xp.Device('device1'))
    y = xp.cumulative_sum(x, include_initial=True)
    expected = xp.asarray([0, 0, 1, 3], device=x.device)
    assert y.device == expected.device
    assert xp.all(y == expected)


def test_cumulative_sum_rejects_0d():
    # The 2024.12 standard says that x should have one or more dimensions,
    # as cumulative_prod already checks.
    x = xp.asarray(3)
    for kwargs in [{}, {"axis": 0}, {"axis": -1}, {"include_initial": True}]:
        with pytest.raises(ValueError):
            xp.cumulative_sum(x, **kwargs)
        with pytest.raises(ValueError):
            xp.cumulative_prod(x, **kwargs)

    # 2023.12 says nothing about 0-D inputs, so the NumPy behaviour is kept
    with ArrayAPIStrictFlags(api_version='2023.12'):
        y = xp.cumulative_sum(x)
        assert y.shape == (1,)
        assert int(y[0]) == 3

    # 1-D inputs are unchanged
    y = xp.cumulative_sum(xp.asarray([1, 2, 3]), include_initial=True)
    assert xp.all(y == xp.asarray([0, 1, 3, 6]))


def test_cumprod_device():
    x = xp.arange(1, 4, device=xp.Device('device1'))
    y = xp.cumulative_prod(x, include_initial=True)
    expected = xp.asarray([1, 1, 2, 6], device=x.device)
    assert y.device == expected.device
    assert xp.all(y == expected)



@pytest.mark.parametrize("func_name", ["std", "var"])
@pytest.mark.parametrize(
    "axis, correction, keepdims",
    [
        (None, 6, False),
        (None, 7.5, False),
        (0, 3, False),
        (-1, 2, True),
        ((0, 1), 6, False),
    ],
)
def test_std_var_nan_without_degrees_of_freedom(func_name, axis, correction, keepdims):
    # The standard requires NaN when M - correction <= 0
    x = xp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]], dtype=xp.float32)
    func = getattr(xp, func_name)
    with pytest.warns(RuntimeWarning):
        res = func(x, axis=axis, correction=correction, keepdims=keepdims)
    expected_shape = func(x, axis=axis, keepdims=keepdims).shape
    assert res.shape == expected_shape
    assert res.dtype == xp.float32
    assert xp.all(xp.isnan(res))


@pytest.mark.parametrize("func_name", ["std", "var"])
def test_std_var_finite_with_degrees_of_freedom(func_name):
    x = xp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]])
    res = getattr(xp, func_name)(x, axis=0, correction=2.5)
    assert not xp.any(xp.isnan(res))
