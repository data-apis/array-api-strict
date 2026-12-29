import pytest

import array_api_strict as xp


@pytest.mark.parametrize(
    "func_name",
    (
        "fft",
        "ifft",
        "fftn",
        "ifftn",
        "irfft",
        "irfftn",
        "hfft",
        "fftshift",
        "ifftshift",
    ),
)
def test_fft_device_support_complex(func_name):
    func = getattr(xp.fft, func_name)
    x = xp.asarray(
        [1, 2.0],
        dtype=xp.complex64,
        device=xp.Device("device1"),
    )
    y = func(x)

    assert x.device == y.device


@pytest.mark.parametrize("func_name", ("rfft", "rfftn", "ihfft"))
def test_fft_device_support_real(func_name):
    func = getattr(xp.fft, func_name)
    x = xp.asarray([1, 2.0], device=xp.Device("device1"))
    y = func(x)

    assert x.device == y.device


@pytest.mark.parametrize("func_name", ("fftfreq", "rfftfreq"))
def test_fft_default_dtype(func_name):
    func = getattr(xp.fft, func_name)
    device = xp.Device("no_float64")
    res = func(3, device=device)
    assert res.device == device
    assert res.dtype == xp.__array_namespace_info__().default_dtypes(device=device)["real floating"]

    with pytest.raises(ValueError):
        func(3, device=device, dtype=xp.float64)


class TestF32Device:
    @pytest.mark.parametrize("dtype_str", ["float64", "complex128"])
    def test_f64_raises(self, dtype_str):
        f32_only_device = xp.Device("no_float64")
        dtype = getattr(xp, dtype_str)
        with pytest.raises(ValueError):
            xp.arange(3, device=f32_only_device, dtype=dtype)

    def test_info_no_f64(self):
        f32_only_device = xp.Device("no_float64")

        info = xp.__array_namespace_info__()
        all_dtypes = info.dtypes(device=f32_only_device)
        assert "float64" not in all_dtypes
        assert "complex128" not in all_dtypes

    def test_info_default_dtypes(self):
        f32_only_device = xp.Device("no_float64")
        info = xp.__array_namespace_info__()
        defaults = info.default_dtypes(device=f32_only_device)
        assert defaults["real floating"] == xp.float32
        assert defaults["complex floating"] == xp.complex64

        cpu_device = xp.Device()
        info = xp.__array_namespace_info__()
        defaults = info.default_dtypes(device=cpu_device)
        assert defaults["real floating"] == xp.float64
        assert defaults["complex floating"] == xp.complex128


@pytest.mark.parametrize("device", [xp.Device("no_x64"), xp.Device("device1"), xp.Device("no_float64"), xp.Device("device2"), xp.Device()])
@pytest.mark.parametrize("name", ["argmax", "argmin", "nonzero", "count_nonzero", "searchsorted",
                                 "argsort", "unique_all", "unique_counts", "unique_inverse", "matrix_rank"])
def test_device_default_index_dtype(device, name):
    import numpy as np

    def assert_values(actual, expected):
        reference = xp.asarray(expected, dtype=actual.dtype, device=device)
        assert actual.shape == reference.shape
        assert xp.all(actual == reference)

    values = [1, 1, 3, 4]
    x = xp.asarray(values, device=device, dtype=xp.int16)
    default = xp.__array_namespace_info__().default_dtypes(device=device)
    expected_dtype = default["indexing"]
    if name == "searchsorted":
        result = xp.searchsorted(x, xp.asarray([0, 1, 2, 5], device=device))
        expected = np.searchsorted(values, [0, 1, 2, 5])
    elif name == "matrix_rank":
        result = xp.linalg.matrix_rank(xp.asarray([[1., 1.], [1., 1.]], device=device))
        expected = 1
        expected_dtype = default["integral"]
    elif name in ("unique_all", "unique_counts", "unique_inverse"):
        res = getattr(xp, name)(x)
        assert res.values.dtype == x.dtype
        assert res.values.device == device
        assert_values(res.values, [1, 3, 4])
        for attr in res._fields[1:]:
            result = getattr(res, attr)
            assert result.dtype == expected_dtype
            assert result.device == device
            assert_values(result, {"indices": [0, 2, 3], "inverse_indices": [0, 0, 1, 2], "counts": [2, 1, 1]}[attr])
        return
    else:
        result = getattr(xp, name)(x)
        expected = getattr(np, name)(values)
        if name == "nonzero":
            result, = result
            expected, = expected
    assert result.dtype == expected_dtype
    assert result.device == device
    assert_values(result, expected)
