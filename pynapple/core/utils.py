"""
Utility functions
"""

import base64
import binascii
import inspect
import json
import os
import warnings
from collections.abc import Sequence
from itertools import combinations
from numbers import Number
from pathlib import Path

import numpy as np

from .config import nap_config


def convert_to_array(array, array_name):
    # Check if jax backend
    if get_backend() == "jax":
        from pynajax.utils import convert_to_jax_array

        return convert_to_jax_array(
            array, array_name, nap_config.suppress_conversion_warnings
        )
    else:
        return convert_to_numpy_array(array, array_name)


def convert_to_numpy_array(array, array_name):
    """Convert any array like object to numpy ndarray.

    Parameters
    ----------
    array : ArrayLike

    array_name : str
        Array name if RuntimeError is raised

    Returns
    -------
    numpy.ndarray
        Numpy array object

    Raises
    ------
    RuntimeError
        If input can't be converted to numpy array
    """
    if isinstance(array, Number):
        return np.array([array])
    elif isinstance(array, (list, tuple)):
        return np.array(array)
    elif isinstance(array, np.ndarray):
        return array
    elif is_array_like(array):
        return cast_to_numpy(array, array_name)
    else:
        raise RuntimeError(
            "Unknown format for {}. Accepted formats are numpy.ndarray, list, tuple or any array-like objects.".format(
                array_name
            )
        )


def get_backend():
    """
    Return the current backend of pynapple. Possible backends are
    'numba' or 'jax'.
    """
    return nap_config.backend


def _get_terminal_size():
    """Helper to get terminal size for __repr__

    Returns
    -------
    tuple

    """
    cols = 100  # Default
    rows = 2
    try:
        cols, rows = os.get_terminal_size()
    except Exception:
        import shutil

        cols, rows = shutil.get_terminal_size()

    return (cols, rows)


def is_array_like(obj):
    """
    Check if an object is array-like.

    This function determines if an object has array-like properties.
    An object is considered array-like if it has attributes typically associated with arrays
    (such as `.shape`, `.dtype`, and `.ndim`), supports indexing, and is iterable.

    Parameters
    ----------
    obj : object
        The object to check for array-like properties.

    Returns
    -------
    bool
        True if the object is array-like, False otherwise.

    Notes
    -----
    This function uses a combination of checks for attributes (`shape`, `dtype`, `ndim`),
    indexability, and iterability to determine if the given object behaves like an array.
    It is designed to be flexible and work with various types of array-like objects, including
    but not limited to NumPy arrays and JAX arrays. However, it may not be full proof for all
    possible array-like types or objects that mimic these properties without being suitable for
    numerical operations.

    """
    # Check for array-like attributes
    has_shape = hasattr(obj, "shape")
    has_dtype = hasattr(obj, "dtype")
    has_ndim = hasattr(obj, "ndim")

    # Check for indexability (try to access the first element)

    try:
        obj[0]
        is_indexable = True
    except Exception:
        is_indexable = False

    if not is_indexable:
        if hasattr(obj, "__len__"):
            try:
                if len(obj) == 0:
                    is_indexable = True  # Could be an empty array
            except Exception:
                is_indexable = False

    # Check for iterable property
    try:
        iter(obj)
        is_iterable = True
    except Exception:
        is_iterable = False

    # not_tsd_type = not isinstance(obj, _AbstractTsd)

    return (
        has_shape and has_dtype and has_ndim and is_indexable and is_iterable
        # and not_tsd_type
    )


def cast_to_numpy(array, array_name):
    """
    Convert an input array-like object to a NumPy array.

    This function attempts to convert an input object to a NumPy array using `np.asarray`.
    If the input is not already a NumPy ndarray, it issues a warning indicating that a conversion
    has taken place and shows the original type of the input. This function is useful for
    ensuring compatibility with Numba operations in cases where the input might come from
    various array-like sources (for instance, jax.numpy.Array).

    Parameters
    ----------
    array : array_like
        The input object to convert. This can be any object that `np.asarray` is capable of
        converting to a NumPy array, such as lists, tuples, and other array-like objects,
        including those from libraries like JAX or TensorFlow that adhere to the array interface.
    array_name : str
        The name of the variable that we are converting, printed in the warning message.

    Returns
    -------
    ndarray
        A NumPy ndarray representation of the input `values`. If `values` is already a NumPy
        ndarray, it is returned unchanged. Otherwise, a new NumPy ndarray is created and returned.

    Warnings
    --------
    A warning is issued if the input `values` is not already a NumPy ndarray, indicating
    that a conversion has taken place and showing the original type of the input.

    """
    if (
        not isinstance(array, np.ndarray)
        and not nap_config.suppress_conversion_warnings
    ):
        original_type = type(array).__name__
        warnings.warn(
            f"Converting '{array_name}' to numpy.array. The provided array was of type '{original_type}'.",
            UserWarning,
        )
    return np.asarray(array)


def _check_time_equals(time_arrays):
    """
    Check if a list of time arrays are all equal.
    This is typically use to compare time index arrays or starts and ends of `IntervalSet`

    Parameters
    ----------
    time_arrays : list of arrays
        The time arrays to compare to each other

    Returns
    -------
    bool
        True if all equal else False

    """
    return all(
        np.allclose(*x, rtol=0, atol=1 / (10**nap_config.time_index_precision))
        for x in combinations(time_arrays, 2)
    )


def _split_tsd(func, tsd, indices_or_sections, axis=0):
    """
    Wrappers of numpy split functions
    """
    if func in [np.split, np.array_split, np.vsplit] and axis == 0:
        out = func._implementation(tsd.values, indices_or_sections)
        index_list = np.split(tsd.index.values, indices_or_sections)
        return [
            tsd._define_instance(t, None, values=d) for t, d in zip(index_list, out)
        ]
    elif func in [np.dsplit, np.hsplit]:
        out = func._implementation(tsd.values, indices_or_sections)
        return [tsd._define_instance(tsd.index, None, values=d) for d in out]
    else:
        return func._implementation(tsd.values, indices_or_sections, axis)


def _concatenate_tsd(func, *args, **kwargs):
    """
    Wrappers of concatenation functions
    """
    arrays = []
    time_indexes = []
    time_supports = []
    nap_types = []
    columns = []
    nap_class = None

    if func == np.concatenate:  # search for axis
        if "axis" not in kwargs and len(args) >= 2:  # assume second arg is axis
            if isinstance(args[1], int):
                kwargs["axis"] = args[1]
            else:
                kwargs["axis"] = 0

    for arg in args[0]:
        if all(
            hasattr(arg, x) for x in ["values", "index", "time_support", "nap_class"]
        ):
            arrays.append(arg.values)
            time_indexes.append(arg.index.values)
            time_supports.append(arg.time_support)
            nap_types.append(arg.nap_class)
            nap_class = arg.__class__
            if hasattr(arg, "columns"):
                columns.append(arg.columns)
        else:
            arrays.append(arg)

    output = func._implementation(arrays, **kwargs)

    # dimension increased in the first axis
    if output.shape[0] > arrays[0].shape[0]:
        if len(time_indexes) == len(arrays) and len(time_supports) == len(arrays):
            # check if time indexes can be concatenated
            new_index = np.hstack(time_indexes)
            if np.any(np.diff(new_index) <= 0):
                raise RuntimeError(
                    "The order of the time series indexes should be strictly increasing and non overlapping."
                )
            # Joining Time support
            time_support = time_supports[0]
            for support in time_supports[1:]:
                time_support = time_support.union(support)

            new_kwargs = {"columns": columns[0]} if len(columns) else {}

            return nap_class(
                t=new_index, d=output, time_support=time_support, **new_kwargs
            )
        else:
            return output
    # dimension increased in other axis
    else:
        if len(time_indexes) == 1:
            return nap_class(t=time_indexes[0], d=output, time_support=time_supports[0])
        else:
            time_equal = _check_time_equals(time_indexes)
            support_equal = _check_time_equals([x.values for x in time_supports])

            if time_equal and support_equal:
                new_kwargs = {}
                if len(columns):
                    new_kwargs = {"columns": np.hstack(columns)}
                    if len(new_kwargs["columns"]) != output.shape[1]:
                        new_kwargs = {}
                return args[0][0]._define_instance(
                    time_index=time_indexes[0],
                    time_support=time_supports[0],
                    values=output,
                    **new_kwargs,
                )  # Dropping metadata in this case
            else:
                if not time_equal and not support_equal:
                    msg = "Time indexes and time supports are not all equals up to pynapple precision. Returning numpy array!"
                elif not time_equal and support_equal:
                    msg = "Time indexes are not all equals up to pynapple precision. Returning numpy array!"
                else:
                    msg = "Time supports are not all equals up to pynapple precision. Returning numpy array!"

                warnings.warn(msg, stacklevel=2)
                return output


class _TsdFrameSliceHelper:
    def __init__(self, tsdframe):
        self.tsdframe = tsdframe

    def __getitem__(self, key):
        is_label = isinstance(key, tuple) and key in self.tsdframe.columns
        if is_label or not hasattr(key, "__iter__") or isinstance(key, str):
            if key not in self.tsdframe.columns:
                raise IndexError(str(key))
            index = self.tsdframe.columns.get_indexer([key])
            return self.tsdframe.__getitem__((slice(None, None, None), index[0]))

        for k in key:
            if k not in self.tsdframe.columns:
                raise IndexError(str(k))
        index = self.tsdframe.columns.get_indexer(key)
        return self.tsdframe.__getitem__((slice(None, None, None), index), columns=key)


class _IntervalSetSliceHelper:
    """
    This class helps `IntervalSet` behaves like pandas.DataFrame for the `loc` function.

    Attributes
    ----------
    intervalset : `IntervalSet` to slice

    """

    def __init__(self, intervalset):
        """Class for `loc` slicing function

        Parameters
        ----------
        intervalset : IntervalSet

        """
        self.intervalset = intervalset

    def __getitem__(self, key):
        """Getters for `IntervalSet.loc`. Mimics pandas.DataFrame.

        Parameters
        ----------
        key : int, list or tuple

        Returns
        -------
        IntervalSet or Number or numpy.ndarray

        Raises
        ------
        IndexError

        """
        # Pickle backward compatibility
        try:
            metadata_columns = self.intervalset.metadata_columns
        except Exception:
            metadata_columns = []
        if key in ["start", "end"] + metadata_columns:
            return self.intervalset[key]
        elif isinstance(key, list):
            return self.intervalset[key]
        elif isinstance(key, int):
            return self.intervalset.values[key]
        else:
            if isinstance(key, tuple):
                if len(key) == 2:
                    if key[1] not in ["start", "end"] + metadata_columns:
                        raise IndexError
                    out = self.intervalset[key[0]][key[1]]
                    if len(out) == 1:
                        return out[0]
                    else:
                        return out
                else:
                    raise IndexError
            else:
                raise IndexError


def check_filename(filename):
    """Check if the filename is valid and return the path

    Parameters
    ----------
    filename : str or Path
        The filename

    Returns
    -------
    Path
        The path to the file

    Raises
    ------
    RuntimeError
        If the filename is a directory or the parent does not exist
    """
    filename = Path(filename).resolve()

    if filename.is_dir():
        raise RuntimeError("Invalid filename input. {} is directory.".format(filename))

    filename = filename.with_suffix(".npz")

    parent_folder = filename.parent
    if not parent_folder.exists():
        raise RuntimeError("Path {} does not exist.".format(parent_folder))

    return filename


def _convert_iter_to_str(array):
    """
    This function converts an array of arrays to array of strings.
    This help avoids a DeprecationWarning from numpy when printing an object with metadata
    """
    array = np.array(array)
    if array.ndim > 1:
        shape = array.shape
        array_str = np.empty(shape[0], dtype=object)
        # array = array.flatten()
        for i, arr in enumerate(array):
            if isinstance(arr, np.ndarray):
                array_str[i] = np.array2string(arr, precision=2)
        return array_str
    else:
        if np.issubdtype(array.dtype, np.floating):
            return np.around(array, decimals=2).astype(str)
        elif array.dtype == np.dtype("O"):
            return np.array(
                [
                    "".join(a.astype(str)) if hasattr(a, "astype") else str(a)
                    for a in array
                ]
            )
        else:
            return array.astype(str)


def add_docstring(method_name, cls):
    """Prepend super-class docstrings."""
    attr = getattr(cls, method_name, None)
    if attr is None:
        raise AttributeError(f"{cls.__name__} has no attribute {method_name}!")
    doc = attr.__doc__

    # Decorator to add the docstring
    def wrapper(func):
        func.__doc__ = "\n".join([doc, func.__doc__])  # Combine docstrings
        return func

    return wrapper


def _arg_as_sequence(x):
    return isinstance(x, Sequence) and not isinstance(x, (str, bytes))


def modifies_time_axis(func, new_args, kwargs):
    """
    Return True if calling func(*new_args, **kwargs) would modify/move axis 0.
    Uses inspect.signature(bind_partial + apply_defaults) to get effective args.
    Conservative: if we can't determine array ndim, assume it *may* modify axis 0.
    """
    if func is np.flipud:
        return True
    if func is np.squeeze:
        return False  # This one should be handled by _initialize_tsd_output

    if func in (np.unwrap, np.copy, np.cumsum, np.nancumsum, np.cumprod, np.nancumprod):
        return False

    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return False

    bound = sig.bind_partial(*new_args, **kwargs)
    bound.apply_defaults()

    # Helper to get first array-like from positional args (conservative)
    arr = None
    if new_args:
        arr = new_args[0]
    else:
        # try common kw names
        for name in ("a", "arr", "array", "x", "m"):
            if name in bound.arguments:
                arr = bound.arguments[name]
                break

    ndim = getattr(arr, "ndim", None)
    if ndim is None:
        return False

    ### 1) single-axis arguments ###
    axis = bound.arguments.get("axis", inspect._empty)
    if axis is not inspect._empty:
        # axis=None usually means "all axes" for reductions => affects axis 0
        if (axis is None) or (axis == 0):
            return True
        if isinstance(axis, tuple) and (0 in axis):
            return True
        # axis might be negative; normalize if ndim known
        if axis < 0:
            normalized_axis = axis + ndim
            if func is np.expand_dims:
                if normalized_axis == -1:
                    # normalized_axis will be -1 when expanding first dimension
                    # normalized_axis = 0 will expand in the second dimension
                    return True
            else:
                if normalized_axis == 0:
                    return True

    # Special case for np.rollaxis
    if func is np.rollaxis:
        if bound.arguments.get("start", 0) == 0:
            return True
    # special case for np.rot90
    if func is np.rot90:
        if 0 in bound.arguments.get("axes", (0, 1)):
            return True

    ### 2) multi-axis permutation (e.g., transpose) ###
    axes = bound.arguments.get("axes", inspect._empty)
    if axes is not inspect._empty:
        if axes is None:
            return True  # all axes permuted => affects axis 0
        if _arg_as_sequence(axes):
            # if axis 0 is not at position 0 after permutation, it's moved
            idx = list(axes).index(0)
            # idx is new position of original axis 0
            if idx != 0:
                return True

    ### 3) moveaxis: source/destination can be ints or sequences ###
    for name in ("source", "destination"):
        val = bound.arguments.get(name, inspect._empty)
        if val is not inspect._empty:
            if val is None:
                continue
            elif (_arg_as_sequence(val)) and (0 in val):
                return True
            elif val == 0:
                return True

    ### 4) swapaxes / similar ###
    axis1 = bound.arguments.get("axis1", inspect._empty)
    axis2 = bound.arguments.get("axis2", inspect._empty)
    if (axis1 is not inspect._empty) and (axis1 == 0):
        return True
    if (axis2 is not inspect._empty) and (axis2 == 0):
        return True

    # If none of the checks triggered, assume axis 0 is not modified.
    return False


def _is_regularly_sampled(data, tolerance=1e-6):
    """
    Check if a timeseries has regular sampling.

    Parameters
    ----------
    data : Ts, Tsd, TsdFrame, TsdTensor
        The timeseries to check
    tolerance : float
        Relative tolerance for bin size variation

    Returns
    -------
    bool
        True if sampling is regular (constant bin size)
    """
    if len(data) < 2:
        return True

    time_diffs = data.time_diff().values
    bin_size = time_diffs[0]

    relative_variation = np.abs(time_diffs - bin_size) / bin_size
    return np.all(relative_variation < tolerance)


def is_lazy_array(array):
    """Whether reads from `array` cost per access (disk-backed) rather than per element.

    In-memory arrays are told apart by ``__array_namespace__``; ``np.memmap`` is
    disk-backed despite subclassing ndarray.

    Parameters
    ----------
    array : ndarray or array-like
        Array to classify.

    Returns
    -------
    bool
        True for disk-backed arrays, which should be gathered as slice reads.
    """
    if isinstance(array, np.memmap):
        return True
    if isinstance(array, np.ndarray):
        return False
    return not hasattr(array, "__array_namespace__")


def take(array, idx):
    """Gather ``array[idx]``, as contiguous slice reads when `array` is disk-backed.

    For indices that came from slicing epochs, which arrive as a handful of long
    runs. A point selection on h5py/zarr is served element by element, so each run
    is read as a slice instead; in-memory arrays use plain fancy indexing.

    Not for arbitrary indices: an unstructured `idx` degenerates to one read per
    element. Pass those to the array itself and let the backend decide.

    Parameters
    ----------
    array : ndarray or array-like
        Array to gather from.
    idx : ndarray[int]
        Strictly increasing indices along axis 0, grouped in runs (one per epoch).

    Returns
    -------
    ndarray
        ``array[idx]``.
    """
    n = len(idx)
    if n == 0 or not is_lazy_array(array):
        return array[idx]

    # maximal stretches of indices increasing by exactly 1
    breaks = np.flatnonzero(np.diff(idx) != 1) + 1

    run_starts = np.concatenate(([0], breaks))
    run_stops = np.concatenate((breaks, [n]))

    out = np.empty((n, *array.shape[1:]), dtype=array.dtype)
    for start, stop in zip(run_starts, run_stops):
        out[start:stop] = array[idx[start] : idx[stop - 1] + 1]
    return out


def _format_bytes(size: int) -> str:
    """Return a compact decimal byte size."""
    units = ("B", "kB", "MB", "GB", "TB")
    value = float(size)

    for unit in units:
        if value < 1000 or unit == units[-1]:
            return f"{value:g}{unit}"
        value /= 1000

    return f"{value:g}TB"


def _serialize_metadata(metadata):
    """Serialize metadata arrays as JSON text without pickle."""
    encoded = {}

    for key, values in metadata.items():
        array = np.asarray(values)

        if not isinstance(key, str):
            raise TypeError("Metadata keys must be strings.")

        if array.dtype.kind not in "biufUOMS":
            raise TypeError(
                f"Cannot serialize metadata column {key!r} with dtype {array.dtype}."
            )

        if array.dtype.kind == "O":
            data = []
            for value in array.flat:
                if isinstance(value, np.generic):
                    value = value.item()
                if value is None or type(value) in (str, int, bool):
                    data.append(value)
                elif type(value) is float:
                    if np.isfinite(value):
                        data.append(value)
                    else:
                        data.append({"__float__": repr(value)})
                else:
                    raise TypeError(
                        f"Unsupported object value in metadata column {key!r}: "
                        f"{type(value).__name__}."
                    )

        elif array.dtype.kind == "S":
            data = [base64.b64encode(value).decode("ascii") for value in array.flat]

        elif array.dtype.kind == "M":
            data = array.view(np.int64).ravel().tolist()

        elif array.dtype.kind == "f":
            if array.dtype.itemsize > 8:
                raise TypeError(
                    f"Unsupported floating-point dtype {array.dtype} "
                    f"in metadata column {key!r}."
                )
            data = [repr(float(value)) for value in array.flat]

        else:
            data = array.ravel().tolist()

        encoded[key] = {
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "data": data,
        }

    return json.dumps(encoded, allow_nan=False)


def _deserialize_metadata(text):
    """Deserialize metadata from JSON text without pickle."""
    if not isinstance(text, str):
        raise ValueError("Metadata must be JSON text.")

    metadata = json.loads(text)

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object.")

    decoded = {}

    for key, entry in metadata.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid metadata entry {key!r}.")

        if set(entry) != {"dtype", "shape", "data"}:
            raise ValueError(f"Invalid metadata fields for {key!r}.")

        dtype_str = entry["dtype"]
        shape = entry["shape"]
        data = entry["data"]

        if not isinstance(dtype_str, str) or len(dtype_str) > 32:
            raise ValueError(f"Invalid dtype for {key!r}.")

        try:
            dtype = np.dtype(dtype_str)
        except TypeError as exc:
            raise ValueError(f"Invalid dtype for {key!r}.") from exc

        if dtype.kind not in "biufUOMS":
            raise ValueError(f"Unsupported dtype for {key!r}.")

        if dtype.kind == "U" and dtype.itemsize > 4 * 1024 * 1024:
            raise ValueError(f"Unicode dtype too large for {key!r}.")

        if dtype.kind == "f" and dtype.itemsize > 8:
            raise ValueError(f"Unsupported floating-point dtype for {key!r}.")

        if not isinstance(shape, list) or any(
            type(dim) is not int or dim < 0 for dim in shape
        ):
            raise ValueError(f"Invalid shape for {key!r}.")

        if not isinstance(data, list):
            raise ValueError(f"Invalid data for {key!r}.")

        expected_size = 1
        for dim in shape:
            expected_size *= dim

        if expected_size * dtype.itemsize > 256 * 1024 * 1024:
            raise ValueError(f"Metadata array too large for {key!r}.")

        if expected_size != len(data):
            raise ValueError(f"Metadata shape mismatch for {key!r}.")

        if dtype.kind == "O":
            special_floats = {
                "nan": float("nan"),
                "inf": float("inf"),
                "-inf": float("-inf"),
            }

            decoded_data = []

            for value in data:
                if value is None or type(value) in (str, int, bool):
                    decoded_data.append(value)

                elif type(value) is float and np.isfinite(value):
                    decoded_data.append(value)

                elif (
                    isinstance(value, dict)
                    and set(value) == {"__float__"}
                    and type(value["__float__"]) is str
                    and value["__float__"] in special_floats
                ):
                    decoded_data.append(special_floats[value["__float__"]])

                else:
                    raise ValueError(
                        f"Unsupported object value in metadata column {key!r}."
                    )

            data = decoded_data

        # Validate values before NumPy can silently convert them.
        if dtype.kind == "b":
            if any(type(value) is not bool for value in data):
                raise ValueError(f"Invalid boolean values for {key!r}.")

        elif dtype.kind in "iu":
            limits = np.iinfo(dtype)

            for value in data:
                if type(value) is not int or not limits.min <= value <= limits.max:
                    raise ValueError(f"Invalid integer values for {key!r}.")

        elif dtype.kind == "S":
            if any(type(value) is not str for value in data):
                raise ValueError(f"Invalid bytes values for {key!r}.")

        elif dtype.kind == "M":
            limits = np.iinfo(np.int64)

            if any(
                type(value) is not int or not limits.min <= value <= limits.max
                for value in data
            ):
                raise ValueError(f"Invalid datetime values for {key!r}.")

        elif dtype.kind == "U":
            max_length = dtype.itemsize // np.dtype("U1").itemsize

            if any(
                not isinstance(value, str) or len(value) > max_length for value in data
            ):
                raise ValueError(f"Invalid string values for {key!r}.")

        elif dtype.kind == "f":
            if any(type(value) is not str for value in data):
                raise ValueError(f"Invalid floating-point values for {key!r}.")

        try:
            if dtype.kind == "M":
                array = np.asarray(data, dtype=np.int64).view(dtype).reshape(shape)

            elif dtype.kind == "S":
                raw = [base64.b64decode(value, validate=True) for value in data]

                if any(len(value) > dtype.itemsize for value in raw):
                    raise ValueError(f"Bytes value too long for {key!r}.")

                array = np.asarray(raw, dtype=dtype).reshape(shape)

            else:
                array = np.asarray(data, dtype=dtype).reshape(shape)

            if dtype.kind == "f":
                for original, converted in zip(data, array.flat):
                    if np.isinf(converted) and original.lower() not in ("inf", "-inf"):
                        raise ValueError(
                            f"Floating-point overflow in metadata column {key!r}."
                        )

            decoded[key] = array

        except (TypeError, ValueError, OverflowError, binascii.Error) as exc:
            raise ValueError(f"Invalid metadata values for {key!r}.") from exc

    return decoded


def _load_npz_metadata(file, allow_pickle=False):
    """Read JSON metadata or explicitly trusted legacy pickled metadata."""
    try:
        value = file["_metadata"].item()
    except ValueError as exc:
        if "Object arrays cannot be loaded" in str(exc):
            raise ValueError(
                "This NPZ file contains legacy pickled metadata. "
                "Only load trusted files with "
                "nap.load_file(path, allow_pickle=True)."
            ) from exc
        raise

    if isinstance(value, dict):
        if not allow_pickle:
            raise ValueError("Legacy pickled metadata requires allow_pickle=True.")

        return {
            key: np.asarray(list(column.values()))
            if isinstance(column, dict)
            else np.asarray(column)
            for key, column in value.items()
        }
    return _deserialize_metadata(value)
