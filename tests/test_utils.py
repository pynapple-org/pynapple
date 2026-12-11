"""Tests of utils for `pynapple` package."""

import json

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


@pytest.mark.parametrize("text", [None, 1, b"{}", {}])
def test_deserialize_metadata_rejects_non_text(text: object) -> None:
    with pytest.raises(ValueError, match="Metadata must be JSON text"):
        nap.core.utils._deserialize_metadata(text)


def test_deserialize_metadata_rejects_invalid_json() -> None:
    with pytest.raises(json.JSONDecodeError):
        nap.core.utils._deserialize_metadata("{")


@pytest.mark.parametrize(
    "metadata,message",
    [
        (None, "Metadata must be a JSON object"),
        ([], "Metadata must be a JSON object"),
        ("text", "Metadata must be a JSON object"),
        ({"column": None}, "Invalid metadata entry"),
        ({"column": []}, "Invalid metadata entry"),
        ({"column": {}}, "Invalid metadata fields"),
        (
            {"column": {"dtype": "i8", "shape": [1]}},
            "Invalid metadata fields",
        ),
        (
            {
                "column": {
                    "dtype": "i8",
                    "shape": [1],
                    "data": [1],
                    "extra": True,
                }
            },
            "Invalid metadata fields",
        ),
    ],
)
def test_deserialize_metadata_rejects_invalid_structure(
    metadata: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        nap.core.utils._deserialize_metadata(json.dumps(metadata))


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"dtype": None}, "Invalid dtype"),
        ({"dtype": "x" * 33}, "Invalid dtype"),
        ({"dtype": "not-a-dtype"}, "Invalid dtype"),
        ({"dtype": "c16"}, "Unsupported dtype"),
        ({"dtype": "m8[s]"}, "Unsupported dtype"),
        ({"dtype": "V8"}, "Unsupported dtype"),
        ({"dtype": "U1048577"}, "Unicode dtype too large"),
        ({"shape": None}, "Invalid shape"),
        ({"shape": 1}, "Invalid shape"),
        ({"shape": [-1]}, "Invalid shape"),
        ({"shape": [1.0]}, "Invalid shape"),
        ({"shape": [True]}, "Invalid shape"),
        ({"shape": ["1"]}, "Invalid shape"),
        ({"data": None}, "Invalid data"),
        ({"data": "1"}, "Invalid data"),
        ({"data": {}}, "Invalid data"),
        ({"shape": [2]}, "Metadata shape mismatch"),
        ({"shape": [0]}, "Metadata shape mismatch"),
        ({"shape": [33554433]}, "Metadata array too large"),
    ],
)
def test_deserialize_metadata_rejects_invalid_entry(
    overrides: dict[str, object],
    message: str,
) -> None:
    entry = {"dtype": "i8", "shape": [1], "data": [1]}
    entry.update(overrides)

    with pytest.raises(ValueError, match=message):
        nap.core.utils._deserialize_metadata(json.dumps({"column": entry}))


@pytest.mark.skipif(
    np.dtype(np.longdouble).itemsize <= 8,
    reason="Extended-precision floats are unavailable on this platform.",
)
def test_deserialize_metadata_rejects_extended_precision_floats() -> None:
    entry = {
        "dtype": np.dtype(np.longdouble).str,
        "shape": [1],
        "data": ["1.0"],
    }

    with pytest.raises(ValueError, match="Unsupported floating-point dtype"):
        nap.core.utils._deserialize_metadata(json.dumps({"column": entry}))


@pytest.mark.parametrize(
    "dtype,value,message",
    [
        ("bool", 1, "Invalid boolean values"),
        ("bool", "true", "Invalid boolean values"),
        ("i8", True, "Invalid integer values"),
        ("i8", 1.0, "Invalid integer values"),
        ("i8", "1", "Invalid integer values"),
        ("i1", -129, "Invalid integer values"),
        ("i1", 128, "Invalid integer values"),
        ("u1", -1, "Invalid integer values"),
        ("u1", 256, "Invalid integer values"),
        ("S4", 1, "Invalid bytes values"),
        ("M8[ns]", True, "Invalid datetime values"),
        ("M8[ns]", 1.0, "Invalid datetime values"),
        ("M8[ns]", "2026-01-01", "Invalid datetime values"),
        ("M8[ns]", -(2**63) - 1, "Invalid datetime values"),
        ("M8[ns]", 2**63, "Invalid datetime values"),
        ("U2", 1, "Invalid string values"),
        ("U2", "abc", "Invalid string values"),
        ("f8", 1.0, "Invalid floating-point values"),
        ("f8", None, "Invalid floating-point values"),
        ("O", [], "Unsupported object value"),
        ("O", {}, "Unsupported object value"),
        ("O", {"__float__": "invalid"}, "Unsupported object value"),
        ("O", {"__float__": 1}, "Unsupported object value"),
        (
            "O",
            {"__float__": "nan", "extra": True},
            "Unsupported object value",
        ),
        ("O", float("nan"), "Unsupported object value"),
        ("O", float("inf"), "Unsupported object value"),
        ("O", float("-inf"), "Unsupported object value"),
    ],
)
def test_deserialize_metadata_rejects_invalid_values(
    dtype: str,
    value: object,
    message: str,
) -> None:
    entry = {"dtype": dtype, "shape": [1], "data": [value]}

    with pytest.raises(ValueError, match=message):
        nap.core.utils._deserialize_metadata(json.dumps({"column": entry}))


@pytest.mark.parametrize(
    "dtype,value",
    [
        ("S4", "!!!!"),  # Invalid base64 characters.
        ("S4", "YQ"),  # Invalid base64 padding.
        ("S1", "YWI="),  # Decodes to b"ab", exceeding S1.
        ("f8", "not-a-float"),
    ],
)
def test_deserialize_metadata_wraps_conversion_errors(
    dtype: str,
    value: str,
) -> None:
    entry = {"dtype": dtype, "shape": [1], "data": [value]}

    with pytest.raises(ValueError, match="Invalid metadata values") as exc_info:
        nap.core.utils._deserialize_metadata(json.dumps({"column": entry}))

    assert isinstance(exc_info.value.__cause__, ValueError)


def test_deserialize_metadata_rejects_float_overflow() -> None:
    entry = {"dtype": "f8", "shape": [1], "data": ["1e1000"]}

    with pytest.raises(ValueError, match="Invalid metadata values") as exc_info:
        nap.core.utils._deserialize_metadata(json.dumps({"column": entry}))

    assert "Floating-point overflow" in str(exc_info.value.__cause__)


@pytest.mark.parametrize(
    "array",
    [
        np.array([True, False]),
        np.array([-128, 127], dtype=np.int8),
        np.array([0, 255], dtype=np.uint8),
        np.array([1.5, np.nan, np.inf, -np.inf], dtype=np.float32),
        np.array([1.5, np.nan, np.inf, -np.inf], dtype=np.float64),
        np.array(["hello", "世界"]),
        np.array([b"\xff", b"abc"], dtype="S3"),
        np.array(["2026-01-01", "NaT"], dtype="datetime64[ns]"),
        np.array([None, "text", 1, True, 1.5], dtype=object),
        np.arange(6).reshape(2, 3),
        np.array(42),
        np.empty((0, 2), dtype=np.float64),
    ],
    ids=[
        "bool",
        "signed-integer",
        "unsigned-integer",
        "float32",
        "float64",
        "unicode",
        "bytes",
        "datetime",
        "object",
        "multidimensional",
        "scalar",
        "empty",
    ],
)
def test_metadata_round_trip(array: np.ndarray) -> None:
    text = nap.core.utils._serialize_metadata({"column": array})
    decoded = nap.core.utils._deserialize_metadata(text)

    assert set(decoded) == {"column"}
    assert decoded["column"].dtype == array.dtype
    assert decoded["column"].shape == array.shape
    np.testing.assert_array_equal(decoded["column"], array)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_deserialize_metadata_decodes_special_object_floats(value: str) -> None:
    entry = {
        "dtype": "O",
        "shape": [1],
        "data": [{"__float__": value}],
    }

    array = nap.core.utils._deserialize_metadata(json.dumps({"column": entry}))[
        "column"
    ]

    assert array.dtype == np.dtype("O")
    assert array.shape == (1,)
    assert type(array[0]) is float
    if value == "nan":
        assert np.isnan(array[0])
    else:
        assert array[0] == float(value)


def test_deserialize_metadata_accepts_empty_metadata() -> None:
    assert nap.core.utils._deserialize_metadata("{}") == {}
