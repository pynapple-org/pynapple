from __future__ import annotations

from collections.abc import Callable, Iterator
from inspect import signature
from math import ceil, log, prod
from typing import Any

import numpy as np
import pandas as pd
from numba import njit
from numpy.lib.mixins import NDArrayOperatorsMixin
from numpy.typing import ArrayLike
from scipy.ndimage import convolve1d

from ._core_functions import _restrict_arrays, _sort_merged
from .interval_set import IntervalSet
from .metadata_class import _Metadata
from .time_index import TsIndex
from .time_series import Ts, Tsd, TsdFrame, TsdTensor
from .ts_group import TsGroup
from .utils import _format_bytes

REPR_WIDTH = 100
REPR_COLUMN_GAP = 2


def _normalize_positions(
    key,
    size: int,
    axis_name: str,
) -> tuple[np.ndarray, bool]:
    """Normalize a positional index."""
    if isinstance(key, (int, np.integer)):
        position = int(key)
        if position < 0:
            position += size
        if not 0 <= position < size:
            raise IndexError(f"{axis_name} index {key} is out of bounds.")
        return np.array([position], dtype=int), True

    positions = np.asarray(np.arange(size)[key])

    if positions.ndim == 0:
        return np.array([int(positions)], dtype=int), True
    if positions.ndim != 1:
        raise IndexError(f"{axis_name} indices must be one-dimensional.")

    return positions.astype(int, copy=False), False


def _normalize_labels(
    key: object,
    labels: np.ndarray | pd.Index,
    axis_name: str,
) -> tuple[np.ndarray, bool]:
    """Resolve labels, positional slices, or boolean masks."""
    if isinstance(key, slice):
        return _normalize_positions(key, len(labels), axis_name)

    scalar = np.isscalar(key)
    keys = np.asarray([key] if scalar else key)

    if keys.ndim != 1:
        raise IndexError(f"{axis_name} indices must be one-dimensional.")

    if keys.dtype == np.bool_ and not scalar:
        return _normalize_positions(keys, len(labels), axis_name)

    positions = pd.Index(labels).get_indexer(keys)

    missing = positions < 0
    if missing.any():
        raise KeyError(f"Unknown {axis_name} labels: {keys[missing].tolist()}")

    if len(np.unique(positions)) != len(positions):
        raise ValueError(f"Repeated {axis_name} labels are not supported.")

    return positions, scalar


def _format_preview(
    preview: pd.DataFrame,
    *,
    show_index: bool = True,
) -> list[str]:
    """Format a bounded, left-aligned table."""

    def positions(size: int) -> list[int | None]:
        if size <= 6:
            return list(range(size))
        return [0, 1, None, size - 2, size - 1]

    def format_value(value: object) -> str:
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.6g}"
        return str(value)

    row_positions = positions(len(preview))
    column_positions = positions(len(preview.columns))

    headers = [
        "…" if column is None else str(preview.columns[column])
        for column in column_positions
    ]
    if show_index:
        headers.insert(
            0,
            str(preview.columns.name or preview.index.name or ""),
        )

    rows = [headers]

    if show_index and preview.columns.name and preview.index.name:
        rows.append([str(preview.index.name)] + [""] * len(column_positions))

    for row in row_positions:
        if row is None:
            rows.append(["…"] * len(headers))
            continue

        values = [
            "…" if column is None else format_value(preview.iloc[row, column])
            for column in column_positions
        ]
        if show_index:
            values.insert(0, str(preview.index[row]))
        rows.append(values)

    widths = [max(len(row[column]) for row in rows) for column in range(len(headers))]

    return [
        "  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip()
        for row in rows
    ]


def _format_trial_stack(
    preview: pd.DataFrame,
    trial_ids: np.ndarray,
    *,
    show_index: bool = True,
) -> str:
    """Render a bounded preview of the first trial."""
    if not len(trial_ids):
        return "No trials."

    table = _format_preview(preview, show_index=show_index)

    labels = [str(trial_ids[0])]
    if len(trial_ids) <= 3:
        labels.extend(str(trial_id) for trial_id in trial_ids[1:])
    else:
        labels.extend(
            [
                str(trial_ids[1]),
                "…",
                str(trial_ids[-1]),
            ]
        )

    inner_width = max(
        max(map(len, table)) + 2,
        max(map(len, labels)) + 4,
    )
    height = len(table) + 2
    offset = 2 * (len(labels) - 1)
    canvas = [
        [" "] * (inner_width + 2 + offset) for _ in range(height + len(labels) - 1)
    ]

    for depth in reversed(range(len(labels))):
        x = 2 * depth
        y = len(labels) - depth - 1
        title = f"─ {labels[depth]} "
        top = f"┌{title.ljust(inner_width, '─')}┐"
        bottom = f"└{'─' * inner_width}┘"
        content = table if depth == 0 else [""] * len(table)
        lines = [
            top,
            *(f"│ {line:<{inner_width - 2}} │" for line in content),
            bottom,
        ]

        for row, line in enumerate(lines, start=y):
            canvas[row][x : x + len(line)] = line

    label = "trial ↗ "
    front_row = len(labels) - 1
    return "\n".join(
        (label if row == front_row else " " * len(label)) + "".join(line).rstrip()
        for row, line in enumerate(canvas)
    )


def _copy_metadata(
    obj: TsGroup | TsdFrame,
    *,
    drop: tuple[str, ...] = (),
) -> _Metadata:
    """Copy an object's metadata."""
    metadata = obj._metadata.copy()
    for column in drop:
        if column in metadata.columns:
            metadata.drop(column)
    return metadata


def _expand_key(key: object, ndim: int) -> tuple[object, ...]:
    """Expand ellipsis and fill omitted axes."""
    keys = key if isinstance(key, tuple) else (key,)
    ellipses = sum(item is Ellipsis for item in keys)

    if ellipses > 1:
        raise IndexError("An index can only have one ellipsis.")

    missing = ndim - (len(keys) - ellipses)
    if missing < 0:
        raise IndexError(f"Too many indices for {ndim}-dimensional data.")

    if ellipses:
        position = next(i for i, item in enumerate(keys) if item is Ellipsis)
        return keys[:position] + (slice(None),) * missing + keys[position + 1 :]

    return keys + (slice(None),) * missing


class _TrialIndexer:
    """Select trial data by position or label."""

    def __init__(
        self,
        obj: TsTrials | TsdTrials,
        *,
        positional: bool,
    ) -> None:
        self._obj = obj
        self._positional = positional

    def __getitem__(self, key: object) -> Any:
        obj = self._obj
        if not self._positional:
            return obj[key]

        keys = list(_expand_key(key, len(obj.shape)))
        label_axes = {0: obj.trial_ids}

        if isinstance(obj, TsTrials):
            label_axes[1] = obj.unit_keys
        elif obj.feature_names is not None:
            label_axes[2] = obj.feature_names

        for axis, labels in label_axes.items():
            selector = keys[axis]
            if selector is None:
                raise IndexError("Adding axes with None is not supported.")

            positions, scalar = _normalize_positions(
                selector,
                obj.shape[axis],
                f"axis {axis}",
            )
            selected = np.asarray(labels)[positions]
            keys[axis] = selected[0] if scalar else selected

        return obj[tuple(keys)]


@njit(cache=True)
def _accumulate_timestamps(
    counts: np.ndarray,
    times_ns: np.ndarray,
    trial_index: np.ndarray,
    unit_index: np.ndarray,
    first_edge_ns: int,
    bin_size_ns: int,
    valid: np.ndarray,
) -> None:
    """Accumulate one event batch into the counts."""
    n_bins = counts.shape[1]

    for event in range(len(times_ns)):
        trial = trial_index[event]
        unit = unit_index[event]
        bin_index = (times_ns[event] - first_edge_ns) // bin_size_ns

        if 0 <= bin_index < n_bins and valid[trial, bin_index]:
            counts[trial, bin_index, unit] += 1


class _TrialMetadataMixin:
    _trial_bounds: np.ndarray
    _trial_ids: np.ndarray
    _trial_metadata: _Metadata
    durations: np.ndarray
    alignment: str
    window_starts: np.ndarray
    window_ends: np.ndarray
    _windowed: bool = False

    def _init_trials(
        self,
        trials: IntervalSet | ArrayLike,
        metadata: pd.DataFrame | dict[str, ArrayLike] | None = None,
    ) -> None:
        """Normalize bounds and merge metadata in input trial order."""
        intervals = trials if isinstance(trials, IntervalSet) else None
        bounds = np.asarray(
            intervals.values if intervals is not None else trials,
            dtype=float,
        )

        if bounds.ndim != 2 or bounds.shape[1] != 2:
            raise ValueError("trials must have shape (n_trials, 2).")
        if not np.isfinite(bounds).all():
            raise ValueError("Trial boundaries must be finite.")

        bounds = np.column_stack(
            (
                TsIndex.format_timestamps(bounds[:, 0], "s"),
                TsIndex.format_timestamps(bounds[:, 1], "s"),
            )
        )
        if np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("Each trial start must precede its end.")

        columns = {}
        if intervals is not None:
            columns.update(
                {
                    name: np.asarray(intervals.get_info(name))
                    for name in intervals.metadata_columns
                }
            )
        if metadata is not None:
            columns.update(dict(metadata))

        ids = (
            np.asarray(intervals.index)
            if intervals is not None
            else np.arange(len(bounds))
        )
        order = np.argsort(bounds[:, 0], kind="stable")
        self._trial_bounds = bounds[order]
        self._trial_ids = ids[order].copy()
        self._trial_metadata = _Metadata(self._trial_ids)

        ordered = {}
        for name, values in columns.items():
            values = np.asarray(values)
            if values.ndim != 1 or len(values) != len(order):
                raise ValueError(
                    f"Metadata column {name!r} must have one value per trial."
                )
            ordered[name] = values[order]

        self.set_info(ordered)

    def _copy_trials_from(
        self,
        other: _TrialMetadataMixin,
        positions: np.ndarray | None = None,
    ) -> None:
        """Copy trial bounds, identifiers, and metadata."""
        if positions is None:
            positions = np.arange(len(other.trial_ids), dtype=np.int64)

        self._trial_bounds = other._trial_bounds[positions].copy()
        self._trial_ids = other._trial_ids[positions].copy()
        self._trial_metadata = other._trial_metadata.iloc[positions].copy()

    @property
    def trial_ids(self) -> np.ndarray:
        """Original identifiers of the selected trials."""
        return self._trial_ids

    @property
    def start(self) -> np.ndarray:
        """Original trial starts in absolute seconds."""
        return self._trial_bounds[:, 0].copy()

    @property
    def end(self) -> np.ndarray:
        """Original trial ends in absolute seconds."""
        return self._trial_bounds[:, 1].copy()

    @property
    def metadata(self) -> pd.DataFrame:
        """Trial metadata indexed by original trial identifiers."""
        return self._trial_metadata.as_dataframe().copy()

    @property
    def metadata_columns(self) -> list[str]:
        """Names of the trial metadata columns."""
        return list(self._trial_metadata.columns)

    def set_info(
        self,
        metadata: pd.DataFrame | dict[str, ArrayLike] | None = None,
        **kwargs: ArrayLike,
    ) -> None:
        """Set trial metadata in current row order, ignoring pandas indices."""
        columns = {} if metadata is None else dict(metadata)
        columns.update(kwargs)

        updates = {}
        for name, values in columns.items():
            if not isinstance(name, str) or name in ("start", "end"):
                raise ValueError(
                    "Metadata names must be strings other than 'start' or 'end'."
                )

            values = np.asarray(values)
            if values.ndim != 1 or len(values) != len(self.trial_ids):
                raise ValueError(
                    f"Metadata column {name!r} must have one value per trial."
                )

            if values.dtype.kind == "U":
                values = values.astype(object)
            elif values.dtype.kind == "O":
                values = np.array(
                    [
                        str(value) if isinstance(value, np.str_) else value
                        for value in values
                    ],
                    dtype=object,
                )

            updates[name] = values.copy()

        self._trial_metadata.update(updates)

    def get_info(
        self,
        key: str | list[str],
    ) -> pd.Series | pd.DataFrame:
        """Return selected trial metadata."""
        if isinstance(key, str):
            return pd.Series(
                self._trial_metadata[key].copy(),
                index=self.trial_ids.copy(),
                name=key,
            )
        return self._trial_metadata[key].as_dataframe().copy()

    def groupby(self, by: str) -> dict[Any, TsTrials | TsdTrials]:
        """Group trials by a trial metadata column."""
        if by not in self.metadata_columns:
            raise KeyError(f"Unknown trial metadata column: {by!r}")

        metadata = _Metadata(
            index=np.arange(len(self.trial_ids), dtype=np.int64),
            data=dict(self._trial_metadata),
        )
        return {
            key: self._select_trial_positions(np.asarray(positions, dtype=np.int64))
            for key, positions in metadata.groupby(by).items()
        }

    def _alignment_times(self, column: str) -> np.ndarray:
        """Resolve absolute alignment timestamps."""
        if column == "start":
            values = self.start
        elif column in self.metadata_columns:
            values = np.asarray(self._trial_metadata[column])
        else:
            raise KeyError(f"Unknown trial metadata column: {column!r}")

        if values.dtype.kind not in "iuf":
            raise TypeError(
                f"Alignment column {column!r} must contain real numeric timestamps."
            )

        values = values.astype(float, copy=True)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Alignment column {column!r} must contain finite timestamps."
            )
        if np.any((values < self.start) | (values > self.end)):
            raise ValueError("Alignment timestamps must lie within their trials.")

        return values

    @property
    def iloc(self) -> _TrialIndexer:
        """Index all axes positionally."""
        return _TrialIndexer(self, positional=True)

    @property
    def loc(self) -> _TrialIndexer:
        """Index labels using the same rules as []."""
        return _TrialIndexer(self, positional=False)

    def groupby_apply(
        self,
        by: str,
        func: Callable[..., Any],
        **kwargs: Any,
    ) -> dict[Any, Any]:
        """Apply a function to each trial group."""
        return {key: func(group, **kwargs) for key, group in self.groupby(by).items()}

    def _select_trial_positions(
        self,
        positions: np.ndarray,
    ) -> TsTrials | TsdTrials:
        """Select trials by position."""
        raise NotImplementedError

    def _window_summary(self) -> str:
        """Summarize trial durations or selected windows."""
        if not len(self.durations):
            return "empty"

        if not self._windowed:
            if np.allclose(self.durations, self.durations[0]):
                return f"{self.durations[0]:g} sec"
            minimum = float(self.durations.min())
            maximum = float(self.durations.max())
            return f"variable ({minimum:g}–{maximum:g} sec)"

        if np.allclose(self.window_starts, self.window_starts[0]) and np.allclose(
            self.window_ends, self.window_ends[0]
        ):
            return f"({self.window_starts[0]:g}, {self.window_ends[0]:g}) sec"

        start_min = float(self.window_starts.min())
        start_max = float(self.window_starts.max())
        end_min = float(self.window_ends.min())
        end_max = float(self.window_ends.max())
        return (
            f"variable (start: {start_min:g}–{start_max:g}, "
            f"end: {end_min:g}–{end_max:g}) sec"
        )

    def _window_label(self) -> str:
        """Return the duration or window label."""
        return "window" if self._windowed else "duration"


class TsTrials(_TrialMetadataMixin):
    """
    Trial-aligned timestamps from multiple units.

    Each interval defines a trial. Time zero marks the selected alignment
    reference, which defaults to the trial start.

    ::

                  ┌─ 1 ────────────────┐
        trial ↗ ┌─ 0 ────────────────┐ │
                │ unit ↓  time →     │ │
                │ 10      0.25  0.75 │ │
                │ 20      0.5        │─┘
                └────────────────────┘

        align: 'start', duration: 1 sec
        unbinned, shape: (trial: 2, unit: 2)

    Parameters
    ----------
    source : TsGroup
        Timestamp data for each unit. All entries must be
        :class:`~pynapple.Ts` objects. The source is retained by reference;
        timestamps are read only when needed.
    trials : IntervalSet or array-like of shape (n_trials, 2)
        Trial intervals in the source recording time reference.
        IntervalSet bounds and metadata are copied. Array rows contain start
        and end times in seconds and may overlap. Rows are sorted stably by
        start time, preserving original row positions as trial identifiers.
        Array input initially has no trial metadata.
    align_to : str, optional
        Alignment reference: "start" or a trial metadata column containing
        absolute timestamps in seconds. Timestamps must be finite and lie
        within their trials. Default is "start".
    metadata : pandas.DataFrame or dict, optional
        Additional trial metadata, with one value per input trial row.
        Merged with metadata from ``trials``. Supplied columns override
        matching names.

    Attributes
    ----------
    start, end : numpy.ndarray
        Original trial boundaries in absolute seconds, returned as copies.
        Unchanged by alignment or selection of a relative time window.
    trial_ids : numpy.ndarray
        Original trial identifiers, preserved through selection.
    metadata : pandas.DataFrame
        Copy of trial metadata, indexed by original trial identifiers.
        Use ``set_info`` to add or update columns.
    unit_keys : numpy.ndarray
        Unit identifiers from the source :class:`~pynapple.TsGroup`.
    unit_metadata : metadata table
        Metadata associated with the units, excluding the source rate column.
    timestamps : numpy.ndarray
        Aligned event times in seconds, materialized on access.
    t : numpy.ndarray
        Alias for ``timestamps``.
    trial_index : numpy.ndarray
        Original trial identifier for each event, materialized on access.
    unit_index : numpy.ndarray
        Original unit key for each event, materialized on access.
    d : numpy.ndarray
        Materialized array of shape ``(n_events, 2)`` with columns ``trial``
        and ``unit``, containing the identifiers associated with each event.
    shape : tuple of int
        Number of trials and units, ordered as ``(trial, unit)``.
    alignment : str
        Alignment reference selected by ``align_to`` or :meth:`realign_to`.
    window_starts, window_ends : numpy.ndarray
        Current window boundaries for each trial, in aligned seconds.
    durations : numpy.ndarray
        Current window duration for each trial, in seconds.

    Notes
    -----
    .. warning::

       With a lazy source, operations that read events access disk again,
       which can slow repeated analyses. Load the source into memory
       **before constructing TsTrials** to avoid repeated disk reads:

       .. code-block:: python

           source = source.load()
           trials = nap.TsTrials(source, intervals)

    Indexing follows the axis order (trial, unit).
    Scalar and list selectors use original trial identifiers and unit keys.
    Slices are positional, with an exclusive stop.
    Boolean masks follow the current axis order.
    Selected trials are always returned chronologically, regardless of
    selector order. Selected units follow the requested order.

    Selecting one trial returns a :class:`~pynapple.TsGroup`. Selecting
    one trial and one unit returns a :class:`~pynapple.Ts`. Keeping the
    trial axis with a slice or list returns a :class:`TsTrials` object.

    Construction, subsetting, grouping, :meth:`get`, and :meth:`realign_to`
    do not read events. Operations read one trial at a time; depending on
    source storage, events may be read one unit at a time. The representation
    reads only the first selected trial. Overlapping trials include shared
    events independently.

    The timestamp arrays are parallel: ``timestamps[i]``, ``trial_index[i]``,
    and ``unit_index[i]`` describe the same event while the source is unchanged.
    Materialized events are sorted by aligned time, then trial position and
    unit key. Each array access reads again; results are not cached.
    Modifying returned arrays does not modify this object or its source.

    Use :meth:`realign_to` to express times relative to an event stored
    in trial metadata. Use :meth:`count` to create a :class:`TsdTrials`
    object with axes ``(trial, time, unit)``.

    Examples
    --------
    Create two units and two trials:

    >>> import pynapple as nap
    >>> support = nap.IntervalSet(start=0.0, end=4.0)
    >>> source = nap.TsGroup(
    ...     {
    ...         10: nap.Ts(t=[0.25, 0.75, 2.25], time_support=support),
    ...         20: nap.Ts(t=[0.5, 2.5, 2.75], time_support=support),
    ...     },
    ...     time_support=support,
    ...     metadata={"region": ["ca1", "ca3"]},
    ... )
    >>> intervals = nap.IntervalSet(
    ...     start=[0.0, 2.0],
    ...     end=[1.0, 3.0],
    ...     metadata={"condition": ["a", "b"], "cue": [0.5, 2.5]},
    ... )
    >>> trials = nap.TsTrials(source, intervals)
    >>> trials.shape
    (2, 2)

    Access original trial bounds and metadata directly:

    >>> trials.start
    array([0., 2.])
    >>> trials.get_info("condition").tolist()
    ['a', 'b']

    Select unit ``10`` by its original key:

    >>> trials[0, 10].t
    array([0.25, 0.75])
    >>> trials[1, 10].t
    array([0.25])

    Keep the trial axis when selecting a subset. This does not read events:

    >>> trials[:1].shape
    (1, 2)

    Align events to the cue timestamp in each trial:

    >>> aligned = trials.realign_to("cue")
    >>> aligned[0, 10].t
    array([-0.25,  0.25])

    Count events in 0.5-second bins with :meth:`count`:

    >>> counts = trials.count(0.5)
    >>> counts.shape
    (2, 2, 2)

    Group trials by their condition metadata with :meth:`groupby`:

    >>> groups = trials.groupby("condition")
    >>> groups["a"].shape
    (1, 2)
    """

    def __init__(
        self,
        source: TsGroup,
        trials: IntervalSet | ArrayLike,
        *,
        align_to: str = "start",
        metadata: pd.DataFrame | dict[str, ArrayLike] | None = None,
    ) -> None:
        if not isinstance(source, TsGroup):
            raise TypeError("source must be a TsGroup.")
        if source._is_tsd.any():
            raise TypeError("TsTrials requires a TsGroup containing Ts entries.")

        self._init_trials(trials, metadata)
        references = self._alignment_times(align_to)

        self._source = source
        self.unit_keys = source.index.copy()
        self.unit_metadata = _copy_metadata(source, drop=("rate",))

        self.alignment = align_to
        self._references = references
        self._event_starts = self.start
        self._event_ends = self.end

        self.window_starts = self._event_starts - references
        self.window_ends = self._event_ends - references
        self.durations = self.window_ends - self.window_starts
        self._windowed = False

    @property
    def shape(self) -> tuple[int, int]:
        """Number of trials and units."""
        return len(self.trial_ids), len(self.unit_keys)

    def __len__(self) -> int:
        return self.shape[0]

    def _iter_trial_events(
        self,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield aligned times and local trial/unit positions."""
        if not len(self.unit_keys):
            return

        order = np.argsort(self.unit_keys)
        keys = self.unit_keys[order]

        for trial, times, clusters in self._source._iter_trial_events(
            keys,
            self._event_starts,
            self._event_ends,
        ):
            units = order[np.searchsorted(keys, clusters)]
            yield (
                times - self._references[trial],
                np.full(len(times), trial, dtype=np.int64),
                units,
            )

    def _materialize_events(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Collect events sorted by aligned time, trial position, and unit key."""
        parts = list(self._iter_trial_events())
        if not parts:
            return (
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )

        times, trials, units = (np.concatenate(arrays) for arrays in zip(*parts))
        order = np.lexsort((self.unit_keys[units], trials, times))
        return times[order], trials[order], units[order]

    @property
    def timestamps(self) -> np.ndarray:
        """Materialize aligned event timestamps."""
        times, _, _ = self._materialize_events()
        return times

    @property
    def t(self) -> np.ndarray:
        """Alias for timestamps."""
        return self.timestamps

    @property
    def trial_index(self) -> np.ndarray:
        """Materialize the original trial identifier of each event."""
        _, trials, _ = self._materialize_events()
        return self.trial_ids[trials]

    @property
    def unit_index(self) -> np.ndarray:
        """Materialize the original unit key of each event."""
        _, _, units = self._materialize_events()
        return self.unit_keys[units]

    @property
    def d(self) -> np.ndarray:
        """Materialize event identifiers as trial/unit columns."""
        _, trials, units = self._materialize_events()
        return np.column_stack((self.trial_ids[trials], self.unit_keys[units]))

    def __repr__(self) -> str:
        """Preview only the first selected trial."""
        if len(self):
            n_units = self.shape[1]
            positions = (
                np.arange(n_units, dtype=np.int64)
                if n_units <= 6
                else np.array(
                    [0, 1, n_units - 2, n_units - 1],
                    dtype=np.int64,
                )
            )

            first = self._subset(
                np.array([0], dtype=np.int64),
                positions,
            )
            times, _, units = first._materialize_events()
            rows = [("", "") for _ in range(n_units)]

            for local_unit, position in enumerate(positions):
                timestamps = times[units == local_unit]
                if len(timestamps) > 3:
                    formatted = (
                        f"{timestamps[0]:.3f}  {timestamps[1]:.3f}"
                        f"  …  {timestamps[-1]:.3f}"
                    )
                else:
                    formatted = "  ".join(f"{time:.3f}" for time in timestamps)
                rows[position] = (str(len(timestamps)), formatted)

            preview = pd.DataFrame(
                rows,
                index=pd.Index(self.unit_keys, name="unit ↓"),
                columns=["n", "time →"],
            )
        else:
            preview = pd.DataFrame()

        stack = _format_trial_stack(preview, self.trial_ids)

        return (
            f"{stack}\n\n"
            f"align: {self.alignment!r}, "
            f"{self._window_label()}: {self._window_summary()}\n"
            f"unbinned, shape: "
            f"(trial: {self.shape[0]}, unit: {self.shape[1]})"
        )

    def __getitem__(self, key: object) -> TsTrials | TsGroup | Ts:
        """Select trial and unit labels, with positional slices."""
        trial_key, unit_key = self._split_key(key)
        trial_positions, trial_scalar = _normalize_labels(
            trial_key, self.trial_ids, "trial"
        )
        unit_positions, unit_scalar = _normalize_labels(
            unit_key, self.unit_keys, "unit"
        )

        if trial_scalar:
            trial = int(trial_positions[0])
            if unit_scalar:
                return self._get_timestamps(trial, int(unit_positions[0]))
            return self._get_trial_group(trial, unit_positions)

        return self._subset(trial_positions, unit_positions)

    @staticmethod
    def _split_key(key: object) -> tuple[object, object]:
        trial_key, unit_key = _expand_key(key, 2)
        return trial_key, unit_key

    def _subset(
        self,
        trial_positions: np.ndarray,
        unit_positions: np.ndarray,
    ) -> TsTrials:
        """Select trials and units without reading events."""
        trial_positions = np.sort(trial_positions)
        obj = type(self).__new__(type(self))

        obj._source = self._source
        obj._copy_trials_from(self, trial_positions)
        obj.unit_keys = self.unit_keys[unit_positions].copy()
        obj.unit_metadata = self.unit_metadata.loc[obj.unit_keys].copy()

        obj.alignment = self.alignment
        obj._references = self._references[trial_positions].copy()
        obj._event_starts = self._event_starts[trial_positions].copy()
        obj._event_ends = self._event_ends[trial_positions].copy()
        obj.window_starts = self.window_starts[trial_positions].copy()
        obj.window_ends = self.window_ends[trial_positions].copy()
        obj.durations = self.durations[trial_positions].copy()
        obj._windowed = self._windowed
        return obj

    def _select_trial_positions(
        self,
        positions: np.ndarray,
    ) -> TsTrials:
        return self._subset(
            positions,
            np.arange(self.shape[1], dtype=np.int64),
        )

    def _copy_selection(self) -> TsTrials:
        """Copy the selection state while retaining the source."""
        return self._select_trial_positions(np.arange(len(self), dtype=np.int64))

    def _get_timestamps(self, trial: int, unit: int) -> Ts:
        group = self._get_trial_group(
            trial,
            np.array([unit], dtype=np.int64),
        )
        return group[int(self.unit_keys[unit])]

    def _get_trial_group(
        self,
        trial: int,
        unit_positions: np.ndarray,
    ) -> TsGroup:
        """Read one trial directly into a merged-array TsGroup."""
        selected = self._subset(
            np.array([trial], dtype=np.int64),
            unit_positions,
        )
        times, _, units = selected._materialize_events()
        clusters = selected.unit_keys[units]
        keys = np.sort(selected.unit_keys)

        support = IntervalSet(
            start=self.window_starts[trial],
            end=self.window_ends[trial],
        )
        times = TsIndex.format_timestamps(times, "s")
        times, clusters, _ = _sort_merged(times, clusters, None)
        times, clusters, _ = _restrict_arrays(
            times,
            support.start,
            support.end,
            clusters,
            None,
        )

        return TsGroup._from_arrays(
            times=times,
            clusters=clusters,
            values=None,
            is_tsd=np.zeros(len(keys), dtype=bool),
            index=keys,
            time_support=support,
            metadata=selected.unit_metadata.loc[keys].copy(),
        )

    def realign_to(self, column: str) -> TsTrials:
        """Change alignment without reading or restoring events."""
        references = self._alignment_times(column)
        shifts = references - self._references

        obj = self._copy_selection()
        obj.alignment = column
        obj._references = references
        obj.window_starts = self.window_starts - shifts
        obj.window_ends = self.window_ends - shifts
        return obj

    def get(self, start: float, end: float) -> TsTrials:
        """Select an inclusive aligned window without reading events."""
        start = float(start)
        end = float(end)

        if not np.isfinite(start) or not np.isfinite(end):
            raise ValueError("start and end must be finite.")
        if start >= end:
            raise ValueError("start must be less than end.")

        obj = self._copy_selection()

        # Keep actual event bounds separate from clipped display windows.
        obj._event_starts = np.maximum(
            self._event_starts,
            self._references + start,
        )
        obj._event_ends = np.minimum(
            self._event_ends,
            self._references + end,
        )
        obj.window_starts = np.clip(start, self.window_starts, self.window_ends)
        obj.window_ends = np.clip(end, self.window_starts, self.window_ends)
        obj.durations = obj.window_ends - obj.window_starts
        obj._windowed = True
        return obj

    def to_tsdframe(self) -> TsdFrame:
        """Materialize selected events as a time-sorted trial/unit frame."""
        times, trials, units = self._materialize_events()
        order = np.argsort(times, kind="stable")
        values = np.column_stack(
            (self.trial_ids[trials[order]], self.unit_keys[units[order]])
        )

        support = (
            IntervalSet(
                start=float(self.window_starts.min()),
                end=float(self.window_ends.max()),
            )
            if len(self)
            else IntervalSet([], [])
        )

        return TsdFrame(
            t=times[order],
            d=values,
            columns=["trial", "unit"],
            time_support=support,
        )

    def count(
        self,
        bin_size: float,
        *,
        time_units: str = "s",
        dtype: np.dtype | type = np.float64,
    ) -> TsdTrials:
        """Stream counts into fully contained, half-open aligned bins."""
        if not isinstance(bin_size, (int, float)):
            raise TypeError("bin_size must be an int or float.")
        if not np.isfinite(bin_size) or bin_size <= 0:
            raise ValueError("bin_size must be finite and positive.")

        bin_size = float(TsIndex.format_timestamps(np.array([bin_size]), time_units)[0])

        dtype = np.dtype(dtype)
        if not np.issubdtype(dtype, np.floating):
            raise TypeError(
                "dtype must be floating-point because invalid bins contain NaN."
            )

        nanoseconds = 1_000_000_000
        bin_size_ns = int(np.rint(bin_size * nanoseconds))
        if bin_size_ns <= 0:
            raise ValueError("bin_size must be at least one nanosecond.")

        bin_size = bin_size_ns / nanoseconds
        n_trials, n_units = self.shape

        if n_trials:
            starts_ns = np.rint(self.window_starts * nanoseconds).astype(np.int64)
            ends_ns = np.rint(self.window_ends * nanoseconds).astype(np.int64)

            first_bin = int(starts_ns.min() // bin_size_ns)
            last_bin = int(-(-ends_ns.max() // bin_size_ns))
            edges_ns = np.arange(first_bin, last_bin + 1, dtype=np.int64) * bin_size_ns

            time = (edges_ns[:-1].astype(float) + bin_size_ns / 2) / nanoseconds
            valid = (edges_ns[:-1][None, :] >= starts_ns[:, None]) & (
                edges_ns[1:][None, :] <= ends_ns[:, None]
            )

            counts = np.zeros(
                (n_trials, len(time), n_units),
                dtype=np.int64,
            )

            if valid.any() and n_units:
                for times, trials, units in self._iter_trial_events():
                    times_ns = np.rint(times * nanoseconds).astype(np.int64)
                    _accumulate_timestamps(
                        counts,
                        times_ns,
                        trials,
                        units,
                        int(edges_ns[0]),
                        bin_size_ns,
                        valid,
                    )

            values = counts.astype(dtype)
            values[~valid] = np.nan
        else:
            time = np.empty(0, dtype=float)
            valid = np.empty((0, 0), dtype=bool)
            values = np.empty((0, 0, n_units), dtype=dtype)

        return TsdTrials._from_arrays(
            values=values,
            time=time,
            valid=valid,
            durations=self.durations.copy(),
            window_starts=self.window_starts.copy(),
            window_ends=self.window_ends.copy(),
            windowed=self._windowed,
            trial_source=self,
            feature_names=pd.Index(self.unit_keys),
            feature_metadata=self.unit_metadata.copy(),
            sample_period=bin_size,
            bin_size=bin_size,
            data_kind="count",
            alignment=self.alignment,
        )


class TsdTrials(_TrialMetadataMixin, NDArrayOperatorsMixin):
    """
    Trial-aligned sampled data with a shared relative time axis.

    Each interval defines a trial. Time zero marks the selected alignment
    reference, which defaults to the trial start.
    Data have axes ``(trial, time)`` for a scalar signal,
    ``(trial, time, feature)`` for a frame, or
    ``(trial, time, *tensor_shape)`` for tensor data.
    Shorter trials are padded with NaN.

    Construction retains the source by reference without reading its values.
    Selection remains lazy while both trial and time axes are retained.
    Values are materialized on access and are read-only.

    ::

                  ┌─ 1 ─────────────┐
        trial ↗ ┌─ 0 ─────────────┐ │
                │ feature →  0  1 │ │
                │ time ↓          │ │
                │ 0.0        0  1 │ │
                │ 0.5        2  3 │ │
                │ 1.0        4  5 │─┘
                └─────────────────┘

        align: 'start', duration: 1 sec, sampling interval: 0.5 sec
        dtype: float64, shape: (trial: 2, time: 3, feature: 2), size: 96 B

    Parameters
    ----------
    source : Tsd, TsdFrame, or TsdTensor
        Source data containing at least two samples.
        Values are resampled onto a uniform grid when requested, with
        antialias filtering when downsampling uniformly sampled source
        intervals. The source is retained by reference.
        Columns and column metadata are copied for a TsdFrame source.
        Tensor dimensions are positional and have no labels or metadata.
    trials : IntervalSet or array-like of shape (n_trials, 2)
        Trial intervals in the source recording time reference.
        IntervalSet bounds and metadata are copied. Array rows contain start
        and end times in seconds and may overlap. Rows are sorted stably by
        start time, preserving original row positions as trial identifiers.
        Array input initially has no trial metadata.
    sample_period : float
        Sampling interval in seconds for the shared relative time grid.
    align_to : str, optional
        Alignment reference: "start" or a trial metadata column containing
        absolute timestamps in seconds. Timestamps must be finite and lie
        within their trials. Default is "start".
    metadata : pandas.DataFrame or dict, optional
        Additional trial metadata, with one value per input trial row.
        Merged with metadata from ``trials``. Supplied columns override
        matching names.

    Attributes
    ----------
    start, end : numpy.ndarray
        Original trial boundaries in absolute seconds, returned as copies.
        Unchanged by selection of a relative time window.
    metadata : pandas.DataFrame
        Copy of trial metadata, indexed by original trial identifiers.
        Use ``set_info`` to add or update columns.
    trial_ids : numpy.ndarray
        Read-only original trial identifiers, preserved through selection.
    values : numpy.ndarray
        Read-only dense data with leading axes ``(trial, time)`` followed
        by any feature or tensor dimensions. For source-backed objects,
        each access materializes the current selection without caching it.
    d : numpy.ndarray
        Alias for ``values``.
    t : numpy.ndarray
        Read-only shared aligned timestamps in seconds.
    valid : numpy.ndarray
        Read-only boolean mask with shape ``(trial, time)`` indicating
        which timestamps lie within the trial window and have source
        coverage. Validity applies to all trailing dimensions and does
        not imply that the corresponding values are finite.
    shape : tuple of int
        Dimensions of the aligned data, available without reading values.
    ndim : int
        Number of data dimensions, at least two.
    dtype : numpy.dtype
        Data type of the aligned values.
    columns : pandas.Index
        Feature names for three-dimensional data. Not available for
        scalar or higher-dimensional tensor trial data.
    feature_names : pandas.Index or None
        Feature names for three-dimensional data, otherwise ``None``.
    feature_metadata : metadata table or None
        Metadata associated with features for three-dimensional data,
        otherwise ``None``.
    sample_period : float
        Sampling interval in seconds.
    bin_size : float or None
        Bin width in seconds for data created by
        :meth:`TsTrials.count`; otherwise ``None``.
    data_kind : str
        Data interpretation: ``"continuous"`` for sampled source data
        or ``"count"`` for data created by :meth:`TsTrials.count`.
        Can be changed with :meth:`replace_data`.
    alignment : str
        Alignment reference selected by ``align_to``. Data created by
        :meth:`TsTrials.count` inherit the timestamp object's alignment.
    window_starts, window_ends : numpy.ndarray
        Read-only current window boundaries for each trial, in aligned
        seconds.
    durations : numpy.ndarray
        Read-only current window duration for each trial, in seconds.

    Notes
    -----
    Construction plans a shared grid of integer multiples of
    ``sample_period`` relative to the selected alignment reference.
    The grid spans the earliest aligned trial start through the latest
    aligned trial end. Samples outside an individual trial's window are
    invalid and contain NaN. Trial endpoints are included only when they
    lie on the grid, within numerical tolerance.

    Timestamps, trial information, and the validity mask are held in
    memory. Construction does not read source values or allocate the
    aligned value matrix.

    Resampling is performed independently within each source time-support
    interval. The source sampling interval is estimated from the median
    difference between consecutive timestamps in that interval. Sampling
    is considered uniform when these differences match the estimate
    within a relative tolerance of ``1e-6`` and an absolute tolerance of
    ``1e-12`` seconds.

    For uniformly sampled intervals, if ``sample_period`` exceeds the
    source sampling interval by more than a relative tolerance of ``1e-6``,
    an eighth-order Chebyshev type I low-pass filter is applied before
    resampling. The filter has 0.05 dB passband ripple and a critical
    frequency of ``0.8 / ratio``, normalized to the source Nyquist
    frequency, where ``ratio = sample_period / source_sampling_interval``.
    Forward-backward filtering gives zero phase shift.

    Filtering reads a block covering the original trial and an automatic
    context halo, clipped to the source time-support interval. Halo length
    is conservatively estimated from the filter-pole decay, with a minimum
    proportional to the downsampling ratio. This approximates filtering
    the full support interval; it is not an exact equivalence or a
    guaranteed error bound. Short support intervals may be read in full.
    Short processing blocks use reduced filter padding and may exhibit
    stronger boundary artifacts.

    Filtering context remains anchored to the original trial boundaries
    after selection. Selecting a smaller time window therefore does not
    change the definition of retained values. Overlapping trials may
    differ slightly at the same absolute timestamp because their filtering
    blocks differ.

    Filtered values are linearly interpolated onto the exact trial grid.
    This supports noninteger sampling ratios and trial starts between
    source timestamps. With an integer ratio and matching grid origins,
    this is equivalent to selecting every ``ratio``-th filtered sample
    from the processing block. Interpolation is incorrect for circular
    data.

    Equal-rate sampling, upsampling, and irregularly sampled source
    intervals use linear interpolation without antialias filtering.
    Downsampling irregularly sampled data therefore has no antialias
    protection. Single-sample support intervals are not filtered and
    provide coverage only at that sample, within numerical tolerance.

    Filtering and interpolation operate independently for every trailing
    coordinate. Source NaNs are not removed or filled. Without filtering,
    evaluating a source NaN or interpolating between samples with a NaN
    endpoint produces NaN. With filtering, a source NaN can propagate
    throughout its trailing coordinate within the processing block.

    Filtering and interpolation may use source samples outside the trial
    boundaries, but never cross separate source time-support intervals.
    No extrapolation is performed beyond the available samples, apart
    from clipping numerical roundoff at the boundaries.

    All trial intervals are retained, including those partially or entirely
    outside source coverage. The shared grid is determined by the aligned
    trial boundaries, not by source coverage. Unavailable samples have
    ``valid=False`` and contain NaN. Samples affected by source NaNs remain
    valid but contain NaN.

    Indexing follows the axis order ``(trial, time, ...)``.
    Trial scalar/list selectors use original trial identifiers.
    Feature scalar/list selectors use column names for three-dimensional
    data. Time and tensor-axis indexing are positional, as are all slices.
    Selected trials and time positions are returned chronologically.
    Lists on different axes select independently rather than pairwise.
    Adding axes with ``None`` is not supported.

    Selecting one trial materializes an independent
    :class:`~pynapple.Tsd`, :class:`~pynapple.TsdFrame`, or
    :class:`~pynapple.TsdTensor`, depending on the remaining dimensions,
    with invalid samples removed. These returned time-series objects
    retain their normal mutability without affecting this object.
    Keeping both trial and time axes returns a :class:`TsdTrials`.
    Selecting a single time position returns a read-only NumPy array
    or a scalar.

    When slicing or reducing tensor dimensions leaves one trailing
    dimension, the result is frame-like and receives integer feature
    names and empty feature metadata.

    Arithmetic and shape-preserving NumPy ufuncs materialize their inputs
    and return read-only, in-memory results with the axes and metadata.
    Supported NumPy reductions return different objects depending on the
    reduced axes:

    - Reducing the trial axis while retaining time returns a
      :class:`~pynapple.Tsd`, :class:`~pynapple.TsdFrame`, or
      :class:`~pynapple.TsdTensor`, depending on the remaining dimensions.
      Times invalid in every trial are omitted.
    - Reducing only feature or tensor axes returns an in-memory
      :class:`TsdTrials` with the remaining dimensions.
    - Reducing the time axis or all axes returns a NumPy result.
      Reductions over nonempty axes with ``keepdims=True`` also return
      NumPy results.

    Use ``np.asarray(data)`` to materialize the current selection for
    operations that are not supported directly. Use :meth:`replace_data`
    to attach transformed values to the existing trial and time axes.
    Use :meth:`load_in_memory` to retain the aligned matrix and avoid
    repeated source reads and resampling.

    The representation reads only the first selected trial. Its reported
    size is the logical size of the aligned matrix, not resident memory.

    Source-backed access is read-only but is not a snapshot: changes to
    source values can affect subsequent reads. Source shape, timestamps,
    and time support must remain unchanged, and its backing store must
    remain open. An object returned by :meth:`load_in_memory` is independent
    of the source. Objects created by :meth:`TsTrials.count` are already
    fully materialized.

    Examples
    --------
    Create two trials with different durations from a scalar signal:

    >>> import numpy as np
    >>> import pynapple as nap
    >>> time = np.arange(9) / 2
    >>> source = nap.Tsd(t=time, d=time)
    >>> intervals = nap.IntervalSet(
    ...     start=[0.0, 2.0],
    ...     end=[1.0, 2.5],
    ...     metadata={"condition": ["a", "b"]},
    ... )
    >>> data = nap.TsdTrials(source, intervals, sample_period=0.5)
    >>> data.shape
    (2, 3)
    >>> data.t
    array([0. , 0.5, 1. ])

    The shorter trial is padded rather than filled with zeros:

    >>> data.d
    array([[0. , 0.5, 1. ],
           [2. , 2.5, nan]])
    >>> data.valid
    array([[ True,  True,  True],
           [ True,  True, False]])

    Selecting one trial removes its padding and returns a time series:

    >>> data[1].t
    array([0. , 0.5])
    >>> data[1].d
    array([2. , 2.5])

    Use a slice to retain the trial axis without reading values:

    >>> data[1:].shape
    (1, 3)

    Average across trials while ignoring NaN padding:

    >>> mean = np.nanmean(data, axis=0)
    >>> mean.d
    array([1. , 1.5, 1. ])

    A frame source adds a feature axis and retains its column names:

    >>> frame = nap.TsdFrame(
    ...     t=time,
    ...     d=np.column_stack([time, -time]),
    ...     columns=["x", "y"],
    ... )
    >>> population = nap.TsdTrials(frame, intervals, sample_period=0.5)
    >>> population.shape
    (2, 3, 2)
    >>> list(population.columns)
    ['x', 'y']

    Select the first feature across all trials and times:

    >>> population[..., "x"].shape
    (2, 3)

    Select an inclusive time window with :meth:`get`:

    >>> window = data.get(0.0, 0.5)
    >>> window.t
    array([0. , 0.5])

    A tensor source retains all trailing dimensions:

    >>> tensor = nap.TsdTensor(
    ...     t=time,
    ...     d=np.arange(54).reshape(9, 2, 3),
    ... )
    >>> movies = nap.TsdTrials(tensor, intervals, sample_period=0.5)
    >>> movies.shape
    (2, 3, 2, 3)
    >>> isinstance(movies[0], nap.TsdTensor)
    True

    Tensor axes use positional selectors:

    >>> movies[:, :, 0, 0].shape
    (2, 3)
    >>> movies[..., 0].shape
    (2, 3, 2)

    Averaging trials retains the tensor dimensions:

    >>> average = np.nanmean(movies, axis=0)
    >>> isinstance(average, nap.TsdTensor)
    True
    >>> average.shape
    (3, 2, 3)

    Retain a selected aligned matrix in memory:

    >>> loaded = data.get(0.0, 0.5).load_in_memory()
    >>> loaded.values.flags.writeable
    False
    """

    __array_priority__ = 1000

    def __init__(
        self,
        source: Tsd | TsdFrame | TsdTensor,
        trials: IntervalSet | ArrayLike,
        *,
        sample_period: float,
        align_to: str = "start",
        metadata: pd.DataFrame | dict[str, ArrayLike] | None = None,
    ) -> None:
        if not isinstance(source, (Tsd, TsdFrame, TsdTensor)):
            raise TypeError("source must be a Tsd, TsdFrame, or TsdTensor.")

        self._init_trials(trials, metadata)
        references = self._alignment_times(align_to)
        self._freeze_trials()

        sample_period = float(sample_period)
        if not np.isfinite(sample_period) or sample_period <= 0:
            raise ValueError("sample_period must be finite and positive.")

        timestamps = np.array(source.t, dtype=float, copy=True)
        if len(timestamps) < 2:
            raise ValueError("source must contain at least two samples.")
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
            raise ValueError(
                "source timestamps must be finite and strictly increasing."
            )

        self.sample_period = sample_period
        self.bin_size = None
        self.data_kind = "continuous"
        self.alignment = align_to
        self._windowed = False

        self._source = source
        self._values = None
        self._references = self._readonly(references)
        self._source_timestamps = self._readonly(timestamps)
        self._source_intervals = self._plan_source_intervals(
            timestamps,
            source.time_support,
            sample_period,
        )
        self._source_selectors = tuple(
            self._readonly(np.arange(size, dtype=np.int64)) for size in source.shape[1:]
        )

        self._window_starts = self._readonly(self.start - references)
        self._window_ends = self._readonly(self.end - references)
        self._durations = self._readonly(self.end - self.start)

        tolerance = self._time_tolerance()
        if len(self.trial_ids):
            first = int(np.ceil((self.window_starts.min() - tolerance) / sample_period))
            last = int(np.floor((self.window_ends.max() + tolerance) / sample_period))
            time = np.arange(first, last + 1) * sample_period
        else:
            time = np.empty(0, dtype=float)

        self._set_time(time)
        self._shape = (
            len(self.trial_ids),
            len(self._time),
            *source.shape[1:],
        )
        self._dtype = np.dtype(np.result_type(source.dtype, float))
        self._valid = self._readonly(self._compute_valid())

        self._set_features(
            pd.Index(source.columns) if isinstance(source, TsdFrame) else None,
            _copy_metadata(source) if isinstance(source, TsdFrame) else None,
        )

    @staticmethod
    def _readonly(values: np.ndarray) -> np.ndarray:
        """Copy values into read-only storage."""
        result = np.array(values, copy=True)
        result.setflags(write=False)
        return result

    @staticmethod
    def _readonly_view(values: np.ndarray) -> np.ndarray:
        """Expose a read-only view."""
        result = values.view()
        result.setflags(write=False)
        return result

    def _freeze_trials(self) -> None:
        """Protect copied trial identifiers and bounds."""
        self._trial_ids.setflags(write=False)
        self._trial_bounds.setflags(write=False)

    def _set_time(self, time: np.ndarray) -> None:
        self._time = TsIndex(np.array(time, dtype=float, copy=True))
        self._time.setflags(write=False)

    def _set_features(
        self,
        names: pd.Index | None,
        metadata: _Metadata | None,
    ) -> None:
        if self.ndim != 3:
            self.feature_names = None
            self.feature_metadata = None
            return

        self.feature_names = (
            pd.RangeIndex(self.shape[2]) if names is None else names.copy()
        )
        self.feature_metadata = (
            _Metadata(self.feature_names) if metadata is None else metadata.copy()
        )

    def _time_tolerance(self) -> float:
        period = self.sample_period
        return max(
            abs(period) * 1e-6 if period is not None else 0.0,
            np.finfo(float).eps * 32,
        )

    @staticmethod
    def _plan_source_intervals(
        timestamps: np.ndarray,
        time_support: IntervalSet,
        sample_period: float,
    ) -> tuple[tuple[int, int, np.ndarray | None, int], ...]:
        """Plan support ranges, filters, and automatic halos."""
        from scipy import signal

        intervals = []

        for start, end in zip(time_support.start, time_support.end):
            left = int(np.searchsorted(timestamps, start, side="left"))
            right = int(np.searchsorted(timestamps, end, side="right"))
            if left == right:
                continue

            sos = None
            halo = 0

            if right - left > 1:
                differences = np.diff(timestamps[left:right])
                source_period = float(np.median(differences))
                uniform = np.allclose(
                    differences,
                    source_period,
                    rtol=1e-6,
                    atol=1e-12,
                )
                ratio = sample_period / source_period

                if uniform and ratio > 1.0 + 1e-6:
                    sos = signal.cheby1(
                        8,
                        0.05,
                        0.8 / ratio,
                        output="sos",
                    )
                    radius = max(
                        float(np.max(np.abs(np.roots(section[3:])))) for section in sos
                    )
                    radius = np.clip(
                        radius,
                        np.finfo(float).tiny,
                        1.0 - np.finfo(float).eps,
                    )
                    settling = ceil(log(1e-12) / log(float(radius)))
                    padding = 3 * (2 * len(sos) + 1)
                    halo = max(ceil(64 * ratio), 2 * settling, padding)

            intervals.append((left, right, sos, halo))

        return tuple(intervals)

    def _compute_valid(self) -> np.ndarray:
        """Compute temporal coverage without reading source values."""
        valid = np.zeros(self.shape[:2], dtype=bool)
        tolerance = self._time_tolerance()
        timestamps = self._source_timestamps
        time = self.t

        for trial, reference in enumerate(self._references):
            inside = (time >= self._window_starts[trial] - tolerance) & (
                time <= self._window_ends[trial] + tolerance
            )
            absolute = reference + time

            for left, right, _, _ in self._source_intervals:
                valid[trial] |= (
                    inside
                    & (absolute >= timestamps[left] - tolerance)
                    & (absolute <= timestamps[right - 1] + tolerance)
                )

        return valid

    def _read_source_block(
        self,
        left: int,
        right: int,
    ) -> np.ndarray:
        """Read basic slices, then apply remaining axis selections."""
        keys = [slice(left, right)]
        selections = []

        for selector in self._source_selectors:
            if isinstance(selector, int):
                keys.append(selector)
                continue

            first = int(selector.min())
            stop = int(selector.max()) + 1
            keys.append(slice(first, stop))
            selections.append((selector - first, stop - first))

        values = np.asarray(self._source.values[tuple(keys)])

        for axis, (positions, size) in enumerate(selections, start=1):
            if len(positions) != size or not np.array_equal(
                positions,
                np.arange(size),
            ):
                values = np.take(values, positions, axis=axis)

        return values

    def _read_selection(self) -> np.ndarray:
        """Materialize selected aligned values one trial at a time."""
        from scipy import signal

        values = np.full(self.shape, np.nan, dtype=self.dtype)
        if not values.size or not self._valid.any():
            return values

        timestamps = self._source_timestamps
        tolerance = self._time_tolerance()
        n_features = prod(self.shape[2:])
        output = values.reshape(self.shape[0], self.shape[1], n_features)
        time = self.t

        for trial, reference in enumerate(self._references):
            if not self._valid[trial].any():
                continue

            absolute = reference + time

            for left, right, sos, halo in self._source_intervals:
                available = (
                    self._valid[trial]
                    & (absolute >= timestamps[left] - tolerance)
                    & (absolute <= timestamps[right - 1] + tolerance)
                )
                if not available.any():
                    continue

                query = np.clip(
                    absolute[available],
                    timestamps[left],
                    timestamps[right - 1],
                )

                if sos is None:
                    block_left = max(
                        left,
                        int(
                            np.searchsorted(
                                timestamps,
                                query.min(),
                                side="right",
                            )
                        )
                        - 1,
                    )
                    block_right = min(
                        right,
                        int(
                            np.searchsorted(
                                timestamps,
                                query.max(),
                                side="left",
                            )
                        )
                        + 1,
                    )
                else:
                    start, end = self._trial_bounds[trial]
                    block_left = max(
                        left,
                        int(
                            np.searchsorted(
                                timestamps,
                                start - tolerance,
                                side="right",
                            )
                        )
                        - 1
                        - halo,
                    )
                    block_right = min(
                        right,
                        int(
                            np.searchsorted(
                                timestamps,
                                end + tolerance,
                                side="left",
                            )
                        )
                        + 1
                        + halo,
                    )

                source_time = timestamps[block_left:block_right]
                source_data = self._read_source_block(
                    block_left,
                    block_right,
                ).reshape(len(source_time), n_features)

                if sos is not None:
                    padlen = min(
                        3 * (2 * len(sos) + 1),
                        len(source_time) - 1,
                    )
                    source_data = signal.sosfiltfilt(
                        sos,
                        source_data,
                        axis=0,
                        padlen=padlen,
                    )

                for feature in range(n_features):
                    output[trial, available, feature] = np.interp(
                        query,
                        source_time,
                        source_data[:, feature],
                    )

        return values

    @classmethod
    def _from_arrays(
        cls,
        *,
        values: np.ndarray,
        time: np.ndarray,
        valid: np.ndarray,
        durations: np.ndarray,
        window_starts: np.ndarray,
        window_ends: np.ndarray,
        trial_source: _TrialMetadataMixin,
        trial_positions: np.ndarray | None = None,
        feature_names: pd.Index | None,
        feature_metadata: _Metadata | None,
        sample_period: float | None,
        bin_size: float | None,
        data_kind: str,
        alignment: str = "start",
        windowed: bool = False,
    ) -> TsdTrials:
        """Construct an owned, fully materialized result."""
        obj = cls.__new__(cls)
        obj._source = None
        obj._set_time(time)
        obj._valid = cls._readonly(np.asarray(valid, dtype=bool))
        obj._durations = cls._readonly(np.asarray(durations, dtype=float))
        obj._window_starts = cls._readonly(np.asarray(window_starts, dtype=float))
        obj._window_ends = cls._readonly(np.asarray(window_ends, dtype=float))
        obj._windowed = windowed
        obj._copy_trials_from(trial_source, trial_positions)
        obj._freeze_trials()

        values = np.asarray(values)
        has_invalid = not obj._valid.all()
        dtype = values.dtype

        if has_invalid and not np.issubdtype(dtype, np.inexact):
            dtype = np.result_type(dtype, float)

        owned = np.array(values, dtype=dtype, copy=True)
        if has_invalid:
            owned[~obj._valid] = np.nan
        owned.setflags(write=False)

        obj._values = owned
        obj._shape = owned.shape
        obj._dtype = owned.dtype
        obj._set_features(feature_names, feature_metadata)

        obj.sample_period = sample_period
        obj.bin_size = bin_size
        obj.data_kind = data_kind
        obj.alignment = alignment
        return obj

    @staticmethod
    def _broadcast_valid(valid: np.ndarray, ndim: int) -> np.ndarray:
        """Broadcast a trial/time mask over trailing dimensions."""
        return valid.reshape(valid.shape + (1,) * (ndim - 2))

    @property
    def trial_ids(self) -> np.ndarray:
        """Read-only original identifiers of the selected trials."""
        return self._readonly_view(self._trial_ids)

    @property
    def window_starts(self) -> np.ndarray:
        """Read-only current window starts in aligned seconds."""
        return self._readonly_view(self._window_starts)

    @property
    def window_ends(self) -> np.ndarray:
        """Read-only current window ends in aligned seconds."""
        return self._readonly_view(self._window_ends)

    @property
    def durations(self) -> np.ndarray:
        """Read-only current window durations in seconds."""
        return self._readonly_view(self._durations)

    @property
    def valid(self) -> np.ndarray:
        """Read-only temporal coverage mask."""
        return self._readonly_view(self._valid)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the aligned trial tensor."""
        return self._shape

    @property
    def ndim(self) -> int:
        """Number of tensor dimensions."""
        return len(self._shape)

    @property
    def dtype(self) -> np.dtype:
        """Data type of the aligned values."""
        return self._dtype

    @property
    def time(self) -> TsIndex:
        """Read-only shared relative time index."""
        return self._time.view()

    @property
    def t(self) -> np.ndarray:
        """Read-only shared relative time axis."""
        return self._readonly_view(self._time.values)

    @property
    def values(self) -> np.ndarray:
        """Return read-only values, materializing without caching if needed."""
        if self._values is not None:
            return self._readonly_view(self._values)

        values = self._read_selection()
        values.setflags(write=False)
        return self._readonly_view(values)

    @property
    def d(self) -> np.ndarray:
        """Read-only dense trial values."""
        return self.values

    @property
    def columns(self) -> pd.Index:
        """Feature names for three-dimensional trial data."""
        if self.feature_names is None:
            raise AttributeError("Only three-dimensional TsdTrials has columns.")
        return self.feature_names

    def __len__(self) -> int:
        return self.shape[0]

    def _shape_axes(self) -> str:
        """Return labeled tensor dimensions."""
        names = ["trial", "time"]
        if self.ndim == 3:
            names.append("unit" if self.data_kind == "count" else "feature")
        else:
            names.extend(f"axis_{axis}" for axis in range(2, self.ndim))
        return (
            "("
            + ", ".join(f"{name}: {size}" for name, size in zip(names, self.shape))
            + ")"
        )

    def __repr__(self) -> str:
        """Preview only the first selected trial and summarize the tensor."""
        if len(self):
            values = self[:1].values[0]
            column_label = "unit →" if self.data_kind == "count" else "feature →"

            if self.ndim == 2:
                values = values[:, None]
                columns = ["value"]
            elif self.ndim == 3:
                columns = self.feature_names
            else:
                size = prod(self.shape[2:])
                values = values.reshape(self.shape[1], size)
                columns = pd.RangeIndex(size)
                column_label = "tensor (flattened) →"

            preview = pd.DataFrame(
                values,
                index=pd.Index(
                    [f"{time:.6g}" for time in self.t],
                    name="time ↓",
                ),
                columns=columns,
            )
            preview.columns.name = column_label
        else:
            preview = pd.DataFrame()

        stack = _format_trial_stack(preview, self.trial_ids)
        sampling_label = (
            "bin_size" if self.data_kind == "count" else "sampling interval"
        )
        nbytes = prod(self.shape) * self.dtype.itemsize

        return (
            f"{stack}\n\n"
            f"align: {self.alignment!r}, "
            f"{self._window_label()}: {self._window_summary()}, "
            f"{sampling_label}: {self._sample_size_summary()}\n"
            f"dtype: {self.dtype}, "
            f"shape: {self._shape_axes()}, "
            f"size: {_format_bytes(nbytes)}"
        )

    def _sample_size_summary(self) -> str:
        """Return the sampling interval or bin size."""
        size = self.bin_size if self.bin_size is not None else self.sample_period
        return "unknown" if size is None else f"{size:g} sec"

    def __array__(
        self,
        dtype: np.dtype | type | None = None,
        copy: bool | None = None,
    ) -> np.ndarray:
        requested_dtype = self.dtype if dtype is None else np.dtype(dtype)

        if copy is False and (self._values is None or requested_dtype != self.dtype):
            raise ValueError(
                "A copy is required to materialize or convert trial values."
            )

        values = self.values
        if requested_dtype != values.dtype:
            values = values.astype(requested_dtype)
        elif copy:
            values = values.copy()

        values.setflags(write=False)
        return self._readonly_view(values)

    def __array_ufunc__(
        self,
        ufunc: np.ufunc,
        method: str,
        *inputs: Any,
        **kwargs: Any,
    ) -> Any:
        if method != "__call__" or "out" in kwargs:
            return NotImplemented

        arrays = []
        materialized = {}

        for value in inputs:
            if isinstance(value, TsdTrials):
                if (
                    value.shape != self.shape
                    or not np.array_equal(value.t, self.t)
                    or not np.array_equal(value.valid, self.valid)
                    or not np.array_equal(value.trial_ids, self.trial_ids)
                    or not np.array_equal(value._trial_bounds, self._trial_bounds)
                    or not np.array_equal(value.feature_names, self.feature_names)
                    or value.alignment != self.alignment
                    or not np.array_equal(
                        value.window_starts,
                        self.window_starts,
                    )
                    or not np.array_equal(
                        value.window_ends,
                        self.window_ends,
                    )
                ):
                    return NotImplemented

                identity = id(value)
                if identity not in materialized:
                    materialized[identity] = value.values
                arrays.append(materialized[identity])
            else:
                arrays.append(value)

        result = ufunc(*arrays, **kwargs)

        if not isinstance(result, np.ndarray) or result.shape != self.shape:
            return result

        return self._new(values=result)

    def __array_function__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        reductions = (
            np.mean,
            np.nanmean,
            np.sum,
            np.nansum,
            np.std,
            np.nanstd,
            np.var,
            np.nanvar,
            np.min,
            np.nanmin,
            np.max,
            np.nanmax,
            np.median,
            np.nanmedian,
            np.prod,
            np.nanprod,
            np.all,
            np.any,
        )

        if func not in reductions:
            return NotImplemented
        if not all(issubclass(cls, (TsdTrials, np.ndarray)) for cls in types):
            return NotImplemented

        arguments = signature(func).bind(*args, **kwargs)
        arguments.apply_defaults()
        parameters = arguments.arguments
        parameters["a"] = np.asarray(parameters["a"])

        result = func(**parameters)

        if parameters.get("out") is not None:
            return result

        axis = parameters["axis"]
        if axis is None:
            return result

        axes = axis if isinstance(axis, tuple) else (axis,)
        axes = tuple(int(value) % self.ndim for value in axes)

        keepdims = parameters.get("keepdims", False)
        if keepdims is np._NoValue:
            keepdims = False

        if 1 in axes or (axes and keepdims):
            return result

        return self._wrap_reduction(result, axes)

    def _wrap_reduction(
        self,
        values: np.ndarray,
        axes: tuple[int, ...],
    ) -> TsdTrials | Tsd | TsdFrame | TsdTensor:
        """Wrap a reduction that preserves time."""
        if 0 not in axes:
            return self._new(values=values)

        valid = self._valid.any(axis=0)
        time = self.t[valid]
        values = values[valid]

        support = (
            IntervalSet(
                start=float(self.window_starts.min()),
                end=float(self.window_ends.max()),
            )
            if len(self)
            else IntervalSet([], [])
        )

        if values.ndim == 1:
            return Tsd(t=time, d=values, time_support=support)

        if values.ndim > 2:
            return TsdTensor(t=time, d=values, time_support=support)

        return TsdFrame(
            t=time,
            d=values,
            time_support=support,
            columns=self.feature_names,
            metadata=(
                self.feature_metadata.copy()
                if self.feature_metadata is not None
                else None
            ),
        )

    def __getitem__(
        self,
        key: object,
    ) -> TsdTrials | Tsd | TsdFrame | TsdTensor | np.ndarray | np.generic:
        """Select labels and positional time or tensor axes."""
        keys = self._split_key(key)
        positions = []
        scalars = []

        for axis, selector in enumerate(keys):
            if selector is None:
                raise IndexError("Adding axes with None is not supported.")

            if axis == 0:
                selected, scalar = _normalize_labels(
                    selector,
                    self.trial_ids,
                    "trial",
                )
            elif axis == 2 and self.feature_names is not None:
                selected, scalar = _normalize_labels(
                    selector,
                    self.feature_names,
                    "feature",
                )
            else:
                name = "time" if axis == 1 else f"axis {axis}"
                selected, scalar = _normalize_positions(
                    selector,
                    self.shape[axis],
                    name,
                )

            if axis < 2:
                selected = np.sort(selected)

            positions.append(selected)
            scalars.append(scalar)

        selected = self._subset(positions, scalars)
        trial_scalar, time_scalar = scalars[:2]

        if not trial_scalar and not time_scalar:
            return selected

        values = selected.values

        if time_scalar:
            values = values[:, 0]
            return values[0] if trial_scalar else values

        return self._single_trial(
            trial=int(positions[0][0]),
            time_positions=positions[1],
            values=values[0],
            valid=selected._valid[0],
            feature_positions=(
                positions[2] if self.feature_names is not None else None
            ),
        )

    def _split_key(self, key: object) -> tuple[object, ...]:
        return _expand_key(key, self.ndim)

    def _subset(
        self,
        positions: list[np.ndarray],
        scalars: list[bool],
    ) -> TsdTrials:
        """Select retained trial/time axes without reading a lazy source."""
        trial_positions, time_positions = positions[:2]
        obj = type(self).__new__(type(self))

        obj._copy_trials_from(self, trial_positions)
        obj._freeze_trials()
        obj._set_time(self.t[time_positions])
        obj._valid = self._readonly(
            self._valid[np.ix_(trial_positions, time_positions)]
        )
        obj._window_starts = self._readonly(self._window_starts[trial_positions])
        obj._window_ends = self._readonly(self._window_ends[trial_positions])
        obj._durations = self._readonly(self._durations[trial_positions])
        obj._windowed = self._windowed

        obj._shape = tuple(
            len(selected)
            for axis, selected in enumerate(positions)
            if axis < 2 or not scalars[axis]
        )
        obj._dtype = self.dtype
        obj.sample_period = self.sample_period
        obj.bin_size = self.bin_size
        obj.data_kind = self.data_kind
        obj.alignment = self.alignment
        obj._source = self._source

        if self._values is None:
            obj._values = None
            obj._source_timestamps = self._source_timestamps
            obj._source_intervals = self._source_intervals
            obj._references = self._readonly(self._references[trial_positions])

            selectors = []
            axis = 2
            for selector in self._source_selectors:
                if isinstance(selector, int):
                    selectors.append(selector)
                    continue

                selected = selector[positions[axis]]
                selectors.append(
                    int(selected[0]) if scalars[axis] else self._readonly(selected)
                )
                axis += 1

            obj._source_selectors = tuple(selectors)
        else:
            values = self._values[np.ix_(*positions)]
            trailing_scalars = tuple(
                axis for axis in range(2, self.ndim) if scalars[axis]
            )
            if trailing_scalars:
                values = np.squeeze(values, axis=trailing_scalars)
            obj._values = self._readonly(values)

        if self.feature_names is not None and not scalars[2]:
            names = self.feature_names.take(positions[2])
            metadata = self.feature_metadata.loc[names]
        else:
            names = None
            metadata = None

        obj._set_features(names, metadata)
        return obj

    def _single_trial(
        self,
        *,
        trial: int,
        time_positions: np.ndarray,
        values: np.ndarray,
        valid: np.ndarray,
        feature_positions: np.ndarray | None,
    ) -> Tsd | TsdFrame | TsdTensor:
        time = self.t[time_positions][valid].copy()
        values = values[valid].copy()

        support = IntervalSet(
            start=self.window_starts[trial],
            end=self.window_ends[trial],
        )

        if values.ndim == 1:
            return Tsd(
                t=time,
                d=values,
                time_support=support,
            )

        if values.ndim > 2:
            return TsdTensor(
                t=time,
                d=values,
                time_support=support,
            )

        if feature_positions is not None:
            feature_names = self.feature_names.take(feature_positions)
            feature_metadata = self.feature_metadata.loc[feature_names].copy()
        else:
            feature_names = None
            feature_metadata = None

        return TsdFrame(
            t=time,
            d=values,
            time_support=support,
            columns=feature_names,
            metadata=feature_metadata,
        )

    def _select_trial_positions(
        self,
        positions: np.ndarray,
    ) -> TsdTrials:
        return self[self.trial_ids[positions]]

    def _new(self, *, values: np.ndarray) -> TsdTrials:
        """Attach computed values to the current trial/time axes."""
        preserve_features = (
            values.ndim == 3
            and self.feature_names is not None
            and values.shape[2] == len(self.feature_names)
        )

        return self._from_arrays(
            values=values,
            time=self.t,
            valid=self._valid,
            durations=self._durations,
            window_starts=self._window_starts,
            window_ends=self._window_ends,
            windowed=self._windowed,
            trial_source=self,
            feature_names=(self.feature_names if preserve_features else None),
            feature_metadata=(self.feature_metadata if preserve_features else None),
            sample_period=self.sample_period,
            bin_size=self.bin_size,
            data_kind=self.data_kind,
            alignment=self.alignment,
        )

    def load_in_memory(self) -> TsdTrials:
        """
        Return an independent, materialized copy of the current selection.

        Returns
        -------
        TsdTrials
            Read-only aligned values held in memory, with the same trial
            and time axes, validity, windows, and metadata. The original
            object is unchanged.

        Notes
        -----
        This loads the selected aligned matrix, not the full source
        recording. Source blocks needed for interpolation and filtering
        are temporary and are not retained.

        The returned object does not depend on the source or its backing
        store. Repeated value access does not reread or resample data.
        Calling this method on an already materialized object returns
        an independent copy.

        Examples
        --------
        Select before loading to limit the aligned matrix size:

        >>> import numpy as np
        >>> import pynapple as nap
        >>> source = nap.Tsd(t=np.arange(9) / 2, d=np.arange(9))
        >>> intervals = nap.IntervalSet(
        ...     start=[0.0, 2.0], end=[1.0, 3.0]
        ... )
        >>> data = nap.TsdTrials(source, intervals, sample_period=0.5)
        >>> loaded = data.get(0.0, 0.5).load_in_memory()
        >>> loaded.shape
        (2, 2)
        >>> loaded.values.flags.writeable
        False
        """
        return self._new(values=self.values)

    def replace_data(
        self,
        values: np.ndarray,
        *,
        columns: pd.Index | list[str] | None = None,
        data_kind: str | None = None,
    ) -> TsdTrials:
        """
        Return new trial data with the existing trial and time axes.

        Use this method to attach externally computed values, such as
        model predictions or dimensionality-reduction results, to the
        original trials.

        Parameters
        ----------
        values : array-like
            Replacement data with shape ``(trial, time, ...)``.
            The first two dimensions must match the original data.
            The number and sizes of trailing dimensions may change.
            Values are copied into owned, read-only storage.
        columns : pandas.Index or list of str, optional
            Names for replacement features. Only supported for
            three-dimensional values and must match the feature
            dimension. Explicit names discard existing feature metadata.
        data_kind : str, optional
            Replacement data interpretation. If omitted, the current
            value is retained. Use ``"continuous"`` for transformed values
            that should be selected by timestamp rather than bin edges.
            ``"count"`` requires an existing ``bin_size``; setting this
            argument does not bin sampled data.

        Returns
        -------
        TsdTrials
            Materialized replacement values with the original time axis,
            validity mask, trial metadata, alignment, and window
            boundaries. The original object is unchanged.

        Raises
        ------
        ValueError
            If the data dimensions do not match, the column names are
            incompatible with the feature dimension, or ``"count"`` is
            requested without an existing bin size.

        Notes
        -----
        Invalid samples are set to NaN regardless of the supplied values.
        NaNs at valid samples are preserved. Existing source values are
        not read.

        For three-dimensional values without explicit ``columns``,
        feature names and metadata are retained when the original data
        have the same feature count. Otherwise, features receive integer
        names and empty metadata. Scalar and higher-dimensional tensor
        values have no feature names or metadata.

        Matching dimensions do not verify sample identity: replacement
        values must remain in the original trial and time order.

        Changing ``data_kind`` does not transform the values or change
        ``sample_period`` or ``bin_size``. It changes how :meth:`get`
        interprets the data: ``"count"`` requires complete bins, while
        other values select by timestamp.

        Examples
        --------
        Attach a transformed signal to two trials:

        >>> import numpy as np
        >>> import pynapple as nap
        >>> time = np.arange(9) / 2
        >>> source = nap.Tsd(t=time, d=time)
        >>> intervals = nap.IntervalSet(
        ...     start=[0.0, 2.0], end=[1.0, 3.0]
        ... )
        >>> data = nap.TsdTrials(source, intervals, sample_period=0.5)
        >>> squared = data.replace_data(data.d ** 2)
        >>> squared.d
        array([[0.  , 0.25, 1.  ],
               [4.  , 6.25, 9.  ]])

        Replace the scalar signal with two named features:

        >>> features = np.stack([data.d, data.d ** 2], axis=-1)
        >>> transformed = data.replace_data(
        ...     features, columns=["value", "squared"]
        ... )
        >>> transformed.shape
        (2, 3, 2)
        >>> list(transformed.columns)
        ['value', 'squared']

        Replacement values can also have tensor dimensions:

        >>> tensor = data.replace_data(np.zeros((2, 3, 4, 5)))
        >>> tensor.shape
        (2, 3, 4, 5)
        """
        if data_kind == "count" and self.bin_size is None:
            raise ValueError(
                "data_kind='count' requires an existing bin_size. "
                "Use TsTrials.count() to create binned counts."
            )

        values = np.asarray(values)
        if values.ndim < 2 or values.shape[:2] != self.shape[:2]:
            raise ValueError(
                "values must have matching trial and time dimensions "
                "and optional trailing dimensions."
            )

        if values.ndim != 3:
            if columns is not None:
                raise ValueError("columns requires three-dimensional values.")
            names = None
            metadata = None
        elif columns is not None:
            names = pd.Index(columns)
            if len(names) != values.shape[2]:
                raise ValueError("columns must match the feature dimension.")
            metadata = _Metadata(names)
        elif self.feature_names is not None and (
            len(self.feature_names) == values.shape[2]
        ):
            names = self.feature_names.copy()
            metadata = self.feature_metadata.copy()
        else:
            names = pd.RangeIndex(values.shape[2])
            metadata = _Metadata(names)

        valid = self._broadcast_valid(self._valid, values.ndim)

        return self._from_arrays(
            values=np.where(valid, values, np.nan),
            time=self.t,
            valid=self._valid,
            durations=self._durations,
            window_starts=self._window_starts,
            window_ends=self._window_ends,
            windowed=self._windowed,
            trial_source=self,
            feature_names=names,
            feature_metadata=metadata,
            sample_period=self.sample_period,
            bin_size=self.bin_size,
            data_kind=self.data_kind if data_kind is None else data_kind,
            alignment=self.alignment,
        )

    def get(self, start: float, end: float) -> TsdTrials:
        """
        Select an aligned time window across all trials.

        For continuous data, samples at both boundaries are included.
        For count data, only bins fully contained in the window are selected.
        Source-backed selection does not read values.

        Parameters
        ----------
        start : float
            Window start in seconds, relative to the current alignment.
        end : float
            Window end in seconds, relative to the current alignment.
            Must be greater than ``start``.

        Returns
        -------
        TsdTrials
            Selected time points and values with updated validity,
            window boundaries, and durations. All trials and trailing
            dimensions are retained. The original object is unchanged.

        Raises
        ------
        ValueError
            If either boundary is non-finite or ``start >= end``.

        Notes
        -----
        The requested window is intersected with each trial's current
        window. Invalid samples remain NaN, and previously excluded
        samples are not restored.

        Continuous data use the inclusive interval ``[start, end]``.
        Boundary comparisons allow a small numerical tolerance based
        on the sampling interval.

        For ``data_kind="count"``, both bin edges must lie within the
        window. A bin is not included merely because its center lies
        within the window. Counts are not recomputed or split.

        Selected timestamps keep their existing reference; the window
        start does not become time zero. Original trial intervals and
        metadata are unchanged.

        For source-backed data, filtering context remains anchored to the
        original trial boundaries, not the selected window.

        Examples
        --------
        Select a window from two sampled trials:

        >>> import numpy as np
        >>> import pynapple as nap
        >>> time = np.arange(9) / 2
        >>> source = nap.Tsd(t=time, d=time)
        >>> intervals = nap.IntervalSet(
        ...     start=[0.0, 2.0], end=[1.0, 3.0]
        ... )
        >>> data = nap.TsdTrials(source, intervals, sample_period=0.5)
        >>> selected = data.get(0.5, 1.0)
        >>> selected.t
        array([0.5, 1. ])
        >>> selected.d
        array([[0.5, 1. ],
               [2.5, 3. ]])

        The window changes, but the alignment reference does not:

        >>> selected.window_starts
        array([0.5, 0.5])
        >>> selected.durations
        array([0.5, 0.5])
        """
        start = float(start)
        end = float(end)

        if not np.isfinite(start) or not np.isfinite(end):
            raise ValueError("start and end must be finite.")
        if start >= end:
            raise ValueError("start must be less than end.")

        tolerance = self._time_tolerance()

        if self.data_kind == "count":
            half_bin = self.bin_size / 2
            selected = (self.t - half_bin >= start - tolerance) & (
                self.t + half_bin <= end + tolerance
            )
        else:
            selected = (self.t >= start - tolerance) & (self.t <= end + tolerance)

        obj = self[:, selected]
        window_starts = np.clip(
            start,
            self._window_starts,
            self._window_ends,
        )
        window_ends = np.clip(
            end,
            self._window_starts,
            self._window_ends,
        )
        time = obj.t
        valid = obj._valid.copy()

        if self.data_kind == "count":
            half_bin = self.bin_size / 2
            valid &= (
                time[None, :] - half_bin >= window_starts[:, None] - tolerance
            ) & (time[None, :] + half_bin <= window_ends[:, None] + tolerance)
        else:
            valid &= (time[None, :] >= window_starts[:, None] - tolerance) & (
                time[None, :] <= window_ends[:, None] + tolerance
            )

        if obj._values is not None and not np.array_equal(valid, obj._valid):
            obj._values = self._readonly(
                np.where(
                    self._broadcast_valid(valid, obj.ndim),
                    obj._values,
                    np.nan,
                )
            )
            obj._dtype = obj._values.dtype

        obj._valid = self._readonly(valid)
        obj._window_starts = self._readonly(window_starts)
        obj._window_ends = self._readonly(window_ends)
        obj._durations = self._readonly(window_ends - window_starts)
        obj._windowed = True
        return obj

    def recompute_support(self) -> TsdTrials:
        """
        Trim the shared time axis to the current trial windows.

        All trials are retained. Empty trials contribute their full window
        boundaries, regardless of sample validity or available values.

        Returns
        -------
        TsdTrials
            Selected time points with unchanged trial windows and metadata.
            The original object is unchanged.

        Notes
        -----
        Continuous data retain timestamps within the earliest window start
        and latest window end. Count data retain bins overlapping this
        range, including partial boundary bins with their existing validity.

        This method only trims existing time points. It does not resample,
        restore removed samples, or change the validity of retained samples.
        Source-backed selection does not read values or alter filtering
        context.
        """
        if not len(self):
            return self[:, :0]

        start = float(self.window_starts.min())
        end = float(self.window_ends.max())
        tolerance = self._time_tolerance()

        if self.data_kind == "count":
            half_bin = self.bin_size / 2
            selected = (self.t + half_bin > start + tolerance) & (
                self.t - half_bin < end - tolerance
            )
        else:
            selected = (self.t >= start - tolerance) & (self.t <= end + tolerance)

        return self[:, selected]

    def normalize(
        self,
        axes: int | tuple[int, ...] | None = (0, 1),
    ) -> TsdTrials:
        """
        Standardize values to zero mean and unit variance.

        Parameters
        ----------
        axes : int, tuple of int, or None, optional
            Axes over which to compute the mean and standard deviation:
            ``0`` for trials, ``1`` for time, and ``2`` onward for feature
            or tensor dimensions. The default, ``(0, 1)``, standardizes
            each trailing coordinate across trials and time. Use
            ``None`` to standardize all values together.

        Returns
        -------
        TsdTrials
            Materialized, read-only standardized data with the original
            axes and metadata. The original object is unchanged.

        Notes
        -----
        Invalid samples and NaNs are excluded from the statistics and
        remain NaN in the result. Constant groups become zero. The
        standard deviation is calculated with ``ddof=0``.

        Source-backed inputs are materialized once for this operation.

        Examples
        --------
        Create two trials from a sampled signal:

        >>> import numpy as np
        >>> import pynapple as nap
        >>> source = nap.Tsd(t=np.arange(20) / 10, d=np.arange(20))
        >>> trials = nap.IntervalSet(start=[0.0, 1.0], end=[0.9, 1.9])
        >>> data = nap.TsdTrials(source=source, trials=trials, sample_period=0.1)

        Standardize across trials and time:

        >>> normalized = data.normalize()

        Standardize each trial independently across time:

        >>> normalized = data.normalize(axes=1)
        """
        valid = self._broadcast_valid(self._valid, self.ndim)
        values = np.where(valid, self.values, np.nan)

        mean = np.nanmean(values, axis=axes, keepdims=True)
        std = np.nanstd(values, axis=axes, keepdims=True)
        std = np.where(std == 0, 1.0, std)

        return self._new(values=(values - mean) / std)

    def _require_uniform_time(self, operation: str) -> float:
        """Return the sampling period of a uniform selected time axis."""
        period = self.sample_period
        if (
            period is None
            or not np.isfinite(period)
            or period <= 0
            or not np.allclose(
                np.diff(self.t),
                period,
                rtol=1e-6,
                atol=1e-12,
            )
        ):
            raise ValueError(f"{operation} requires a uniformly sampled time axis.")
        return period

    def convolve(
        self,
        array: np.ndarray,
        trim: str = "both",
    ) -> TsdTrials:
        """
        Convolve each trial independently along the time axis.

        The same one-dimensional kernel is applied separately to every
        trial and trailing coordinate. The full convolution is trimmed
        to preserve the original data shape and timestamps.

        Parameters
        ----------
        array : array-like
            Nonempty one-dimensional convolution kernel.
            Kernel positions correspond to successive time samples.
        trim : {"both", "left", "right"}, optional
            Side of the full convolution to trim. Default is ``"both"``,
            which takes the centered segment. ``"left"`` removes the
            first ``len(array) - 1`` samples; ``"right"`` removes the
            last ``len(array) - 1`` samples.

        Returns
        -------
        TsdTrials
            Materialized, read-only convolved values with the original
            axes, validity mask, and metadata. The original object is
            unchanged.

        Raises
        ------
        ValueError
            If the kernel is empty or not one-dimensional, ``trim`` is
            unknown, or the time axis does not match a positive, uniform
            sampling interval.

        Notes
        -----
        Each trial is zero-padded outside its valid samples. Invalid
        samples are restored to NaN afterward. Trials and trailing
        coordinates never contribute to one another's convolution.

        The kernel is not normalized, and no edge correction is applied.
        For a moving average, supply a kernel that sums to one. Values
        near trial boundaries may be attenuated by the zero padding.

        NaNs within valid samples propagate locally through the kernel.
        For an even-length kernel, ``trim="both"`` removes
        ``(len(array) - 1) // 2`` samples from the left and the remainder
        from the right.

        Source-backed inputs are materialized once for this operation.
        Convolution uses only the selected aligned samples, not the
        source filtering halo.

        Use :meth:`smooth` to construct and apply a Gaussian kernel.

        Examples
        --------
        Apply a three-sample moving average to a constant signal:

        >>> import numpy as np
        >>> import pynapple as nap
        >>> source = nap.Tsd(t=np.arange(5), d=np.ones(5))
        >>> data = nap.TsdTrials(source, nap.IntervalSet(0.0, 4.0), sample_period=1.0)
        >>> averaged = data.convolve(np.ones(3) / 3)
        >>> np.round(averaged.d, 3)
        array([[0.667, 1.   , 1.   , 1.   , 0.667]])

        Boundary values are smaller because the signal is zero-padded.
        The time axis is unchanged:

        >>> averaged.t
        array([0., 1., 2., 3., 4.])
        """
        kernel = np.asarray(array)
        if kernel.ndim != 1 or not kernel.size:
            raise ValueError("array must be a nonempty one-dimensional kernel.")
        if trim not in ("both", "left", "right"):
            raise ValueError("trim must be 'both', 'left', or 'right'.")

        self._require_uniform_time("Convolution")

        valid = self._broadcast_valid(self._valid, self.ndim)
        values = np.where(valid, self.values, 0.0)
        if values.size:
            length = len(kernel)
            origins = {
                "both": -1 if length % 2 == 0 else 0,
                "left": (length - 1) // 2,
                "right": -(length // 2),
            }
            values = convolve1d(
                values,
                kernel,
                axis=1,
                mode="constant",
                cval=0.0,
                origin=origins[trim],
                output=np.result_type(values.dtype, kernel.dtype),
            )
        return self._new(values=np.where(valid, values, np.nan))

    def smooth(
        self,
        std: float,
        windowsize: float | None = None,
        time_units: str = "s",
        size_factor: int = 100,
        norm: bool = True,
    ) -> TsdTrials:
        """
        Smooth each trial independently with a Gaussian kernel.

        Gaussian smoothing combines neighboring time samples to reduce
        rapid fluctuations. Larger standard deviations produce stronger
        smoothing but reduce temporal detail.

        Parameters
        ----------
        std : float
            Positive, finite standard deviation of the Gaussian kernel,
            expressed in ``time_units``.
        windowsize : float or None, optional
            Positive, finite kernel duration in ``time_units``.
            If omitted, the kernel length is determined by ``std`` and
            ``size_factor``.
        time_units : {"s", "ms", "us"}, optional
            Units of ``std`` and ``windowsize``. Default is ``"s"``.
        size_factor : int, optional
            Positive multiplier used to determine kernel length from
            the standard deviation in samples. Default is ``100``.
            Ignored for length calculation when ``windowsize`` is given.
        norm : bool, optional
            Whether to normalize the kernel to sum to one.
            Default is ``True``.

        Returns
        -------
        TsdTrials
            Materialized, read-only smoothed values with the original
            axes, validity mask, and metadata. The original object is
            unchanged.

        Raises
        ------
        ValueError
            If ``std`` or ``windowsize`` is nonpositive or non-finite,
            ``size_factor`` is not a positive integer, or the time axis
            does not match a positive, uniform sampling interval.

        Notes
        -----
        The standard deviation in samples is
        ``std_seconds / sample_period``. Kernel length is the integer
        part of ``std_samples * size_factor``, or of
        ``windowsize_seconds / sample_period`` when a duration is given.
        An even length is increased by one to obtain an odd-length kernel.

        Each trial and trailing coordinate is smoothed separately along
        time. Values outside valid samples are treated as zero, and
        invalid samples are restored to NaN afterward. NaNs within valid
        samples propagate locally through the kernel.

        No edge correction is applied, so values near trial boundaries
        may be attenuated. A kernel much longer than a trial can affect
        every sample through zero padding.

        Source-backed inputs are materialized once for this operation.
        Smoothing uses only selected aligned samples, not the source
        filtering halo.

        Smoothing does not convert counts to rates or change
        ``data_kind``. Use :meth:`convolve` to supply a custom kernel.

        Examples
        --------
        Create two trials from a signal sampled at 100 Hz:

        >>> import numpy as np
        >>> import pynapple as nap
        >>> time = np.arange(200) / 100
        >>> source = nap.Tsd(t=time, d=np.sin(2 * np.pi * time))
        >>> intervals = nap.IntervalSet(
        ...     start=[0.0, 1.0], end=[0.9, 1.9]
        ... )
        >>> data = nap.TsdTrials(source, intervals, sample_period=0.01)

        Smooth with a Gaussian standard deviation of 50 ms:

        >>> smoothed = data.smooth(std=50, time_units="ms")

        Limit the kernel duration to 500 ms:

        >>> smoothed = data.smooth(
        ...     std=50, windowsize=500, time_units="ms"
        ... )
        >>> smoothed.shape == data.shape
        True
        """
        from scipy import signal

        if not np.isfinite(std) or std <= 0:
            raise ValueError("std must be finite and positive.")
        if windowsize is not None and (not np.isfinite(windowsize) or windowsize <= 0):
            raise ValueError("windowsize must be finite and positive.")
        if not isinstance(size_factor, int) or size_factor <= 0:
            raise ValueError("size_factor must be a positive integer.")

        period = self._require_uniform_time("Smoothing")
        std_seconds = TsIndex.format_timestamps(
            np.array([std]),
            time_units,
        )[0]
        std_samples = std_seconds / period

        if windowsize is None:
            length = int(std_samples * size_factor)
        else:
            window_seconds = TsIndex.format_timestamps(
                np.array([windowsize]),
                time_units,
            )[0]
            length = int(window_seconds / period)

        if length % 2 == 0:
            length += 1

        kernel = signal.windows.gaussian(length, std=std_samples)
        if norm:
            kernel /= kernel.sum()

        return self.convolve(kernel)
