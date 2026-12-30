import pytest

import array_api_strict as xp


def p(func, *args, **kwargs):
    f_sig = ", ".join(
        [str(a) for a in args] + [f"{k}={v}" for k, v in kwargs.items()]
    )
    id_ = f"{func.__name__}({f_sig})"
    return pytest.param(func, args, kwargs, id=id_)


@pytest.mark.parametrize(
    "func, args, kwargs",
    [
        p(xp.can_cast, 42, xp.int8),
        p(xp.can_cast, xp.int8, 42),
        p(xp.result_type, "42"),
    ],
)
def test_raises_on_invalid_types(func, args, kwargs):
    """Function raises TypeError when passed invalidly-typed inputs"""
    with pytest.raises(TypeError):
        func(*args, **kwargs)



_axis_funcs = ["argmax", "argmin", "argsort", "cumulative_sum", "repeat"]
_axes_funcs = ["all", "any", "count_nonzero", "max", "min", "prod", "squeeze", "sum"]
_extra_args = {"repeat": (2,)}


@pytest.mark.parametrize(
    "func_name, axis",
    [(f, a) for f in _axis_funcs + _axes_funcs for a in (0, -1)]
    + [(f, (0,)) for f in _axes_funcs],
)
def test_raises_on_invalid_axis_for_0d_arrays(func_name, axis):
    """A valid axis must be on [-N, N), so no axis is valid for a 0-D array"""
    x = xp.asarray(1)
    with pytest.raises(IndexError):
        getattr(xp, func_name)(x, *_extra_args.get(func_name, ()), axis=axis)
