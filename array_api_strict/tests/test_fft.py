import pytest

import array_api_strict as xp


@pytest.mark.parametrize(
    "func, dtype",
    [
        (xp.fft.fftn, xp.complex128),
        (xp.fft.ifftn, xp.complex128),
        (xp.fft.rfftn, xp.float64),
        (xp.fft.irfftn, xp.complex128),
    ],
)
def test_s_requires_axes(func, dtype):
    x = xp.ones((2, 4), dtype=dtype)

    # The standard says that axes must not be None when s is not None
    with pytest.raises(ValueError):
        func(x, s=(2, 2))

    assert func(x, s=(2, 2), axes=(0, 1)).shape[0] == 2
    assert func(x, axes=(0, 1)).shape[0] == 2
    assert func(x).shape[0] == 2
