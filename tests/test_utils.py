"""Tests of utils for `pynapple` package."""

import numpy as np
import pandas as pd
import pytest

import pynapple as nap


def test_get_backend():
    assert nap.core.utils.get_backend() in ["numba", "jax"]


def test_is_array_like():
    assert nap.core.utils.is_array_like(np.ones(3))
    assert nap.core.utils.is_array_like(np.array([]))
    assert not nap.core.utils.is_array_like([1, 2, 3])
    assert not nap.core.utils.is_array_like(1)
    assert not nap.core.utils.is_array_like("a")
    assert not nap.core.utils.is_array_like(True)
    assert not nap.core.utils.is_array_like((1, 2, 3))
    assert not nap.core.utils.is_array_like({0: 1})
    assert not nap.core.utils.is_array_like(np.array(0))


@pytest.mark.parametrize(
    "data,expected",
    [
        # Regular
        (nap.Ts(t=np.arange(10, dtype=float)), True),
        (nap.Tsd(t=np.arange(10, dtype=float), d=np.arange(10)), True),
        (nap.TsdFrame(t=np.arange(10, dtype=float), d=np.random.randn(10, 3)), True),
        (
            nap.TsdTensor(t=np.arange(10, dtype=float), d=np.random.randn(10, 3, 4)),
            True,
        ),
        # Irregular
        (nap.Ts(t=[0.0, 0.1, 0.3, 0.6, 1.0]), False),
        (nap.Tsd(t=[0.0, 0.1, 0.3, 0.6, 1.0], d=np.arange(5)), False),
        (nap.TsdFrame(t=[0.0, 0.1, 0.3, 0.6, 1.0], d=np.random.randn(5, 3)), False),
        (nap.TsdTensor(t=[0.0, 0.1, 0.3, 0.6, 1.0], d=np.random.randn(5, 3, 4)), False),
        # Edge cases
        (nap.Tsd(t=[0.0], d=[1.0]), True),
        (nap.Tsd(t=[0.0, 1.0], d=[1.0, 2.0]), True),
        # Time support: regular within epochs, gap between should be ignored
        (
            nap.Tsd(
                t=np.concatenate([np.arange(0, 5), np.arange(10, 15)]),
                d=np.arange(10),
                time_support=nap.IntervalSet(start=[0, 10], end=[4, 14]),
            ),
            True,
        ),
        # Time support: irregular within an epoch
        (
            nap.Tsd(
                t=[0.0, 1.0, 1.5, 2.5, 3.5],
                d=np.arange(5),
                time_support=nap.IntervalSet(start=[0], end=[10]),
            ),
            False,
        ),
    ],
)
def test_is_regularly_sampled(data, expected):
    assert nap.core.utils._is_regularly_sampled(data) == expected


@pytest.mark.parametrize("key", [1, None, ("column",)])
def test_serialize_metadata_rejects_non_string_keys(key: object) -> None:
    with pytest.raises(TypeError, match="Metadata keys must be strings"):
        nap.core.utils._serialize_metadata({key: np.array([1])})


@pytest.mark.parametrize(
    "array",
    [
        np.array([1 + 2j], dtype=np.complex64),
        np.array([1 + 2j], dtype=np.complex128),
        np.array([1], dtype="timedelta64[s]"),
        np.array([b"abc"], dtype="V3"),
        np.array([(1,)], dtype=[("value", "i4")]),
    ],
    ids=["complex64", "complex128", "timedelta", "void", "structured"],
)
def test_serialize_metadata_rejects_unsupported_dtypes(
    array: np.ndarray,
) -> None:
    with pytest.raises(
        TypeError,
        match="Cannot serialize metadata column 'column' with dtype",
    ):
        nap.core.utils._serialize_metadata({"column": array})


@pytest.mark.parametrize(
    "value",
    [
        b"bytes",
        1 + 2j,
        np.complex128(1 + 2j),
        {"nested": 1},
        [1, 2],
        (1, 2),
        {1, 2},
        np.array([1, 2]),
        object(),
    ],
    ids=[
        "bytes",
        "complex",
        "numpy-complex",
        "dict",
        "list",
        "tuple",
        "set",
        "array",
        "object",
    ],
)
def test_serialize_metadata_rejects_unsupported_object_values(
    value: object,
) -> None:
    # Assignment preserves nested values as individual objects.
    array = np.empty(1, dtype=object)
    array[0] = value

    with pytest.raises(
        TypeError,
        match="Unsupported object value in metadata column 'column'",
    ):
        nap.core.utils._serialize_metadata({"column": array})


@pytest.mark.skipif(
    np.dtype(np.longdouble).itemsize <= 8,
    reason="Extended-precision floats are unavailable on this platform.",
)
def test_serialize_metadata_rejects_extended_precision_floats() -> None:
    array = np.array([1.0], dtype=np.longdouble)

    with pytest.raises(
        TypeError,
        match="Unsupported floating-point dtype .* in metadata column 'column'",
    ):
        nap.core.utils._serialize_metadata({"column": array})
