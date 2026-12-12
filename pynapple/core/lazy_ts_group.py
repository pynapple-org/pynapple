"""
Lazy TsGroup: a TsGroup that keeps its spike times on disk.

A ``_LazyTsGroup`` reads its spike times from a source only when an operation
needs them. It does not keep them in memory. Each operation reads only the
spike times that it needs into a temporary regular ``TsGroup``, and runs on
that group.

A source knows the layout of the spike times on disk and reads parts of them.
There are two sources:

- ``_ConcatenatedArraySource`` reads a concatenated layout, as in an NWB units table: the
  spike times of each unit, one unit after the other, and the end position of
  each unit. A selection of units is fast.
- ``_SortedArraySource`` reads a sorted layout: all the spike times in one
  sorted array, and the key of each spike in a second array. A selection of
  time is fast.
"""

import functools
import inspect
import warnings
from collections.abc import Iterator
from numbers import Number

import numpy as np

from ._core_functions import _restrict_arrays, _sort_merged
from ._jitted_functions import jitunion_isets
from .interval_set import IntervalSet
from .time_index import TsIndex
from .ts_group import TsGroup

_CLOSED_MESSAGE = (
    "The file is closed. Thus this group cannot read its spike times. Select "
    "the units or the time that you need (e.g. units[[0, 1]] or "
    "units.restrict(ep)) before you close the file."
)


def _warn_unsorted(keys, stacklevel):
    """Warn that the spike times of the units ``keys`` are not sorted."""
    warnings.warn(
        f"Spike times of units {keys} are not sorted in the file. The "
        "lazy TsGroup assumes sorted spike times. Thus its time "
        "support, its rates and its time windows can be wrong. Load "
        "the spike times in memory instead (for an NWB file, use "
        "lazy_loading=False).",
        stacklevel=stacklevel,
    )


def _search(array, lo, hi, t, right):
    """Find the position of ``t`` in the sorted values ``array[lo:hi]``, as
    ``np.searchsorted`` does. For a file, each step of the binary search reads
    one value."""
    if isinstance(array, np.ndarray):
        side = "right" if right else "left"
        return lo + int(np.searchsorted(array[lo:hi], t, side=side))
    while lo < hi:
        mid = (lo + hi) // 2
        value = array[mid]
        if value < t or (right and value == t):
            lo = mid + 1
        else:
            hi = mid
    return lo


def _support_and_counts(first, last, counts):
    """Compute the time support and the number of spikes of each unit, as an
    eager construction does.

    Parameters
    ----------
    first, last : ndarray
        The first and the last spike of each unit that is not empty.
    counts : ndarray
        The number of spikes of each unit.

    Returns
    -------
    time_support : IntervalSet
        The union of the ``[first, last]`` spans of the units. IntervalSet
        drops a span with no duration (a unit with one spike).
    counts : ndarray
        ``counts``, with 0 for a unit with one spike outside the time support.
        An eager construction drops that spike.
    """
    nonempty = counts > 0
    spans = last > first
    ts_start, ts_end = jitunion_isets(first[spans], last[spans])
    if len(ts_start) == 0:
        raise RuntimeError(
            "Union of time supports is empty. Consider passing a time support as argument."
        )

    # Only a unit with one spike can have a spike outside the time support.
    # That spike is `first`.
    is_single = ~spans & (counts[nonempty] == 1)
    if np.any(is_single):
        single = np.flatnonzero(nonempty)[is_single]
        t = first[is_single]
        k = np.searchsorted(ts_start, t, side="right") - 1
        outside = (k < 0) | (t > ts_end[np.maximum(k, 0)])
        counts = counts.copy()
        counts[single[outside]] = 0

    return IntervalSet(ts_start, ts_end), counts


class _ConcatenatedArraySource:
    """Spike times in a concatenated array, e.g. an NWB units table.

    ``concatenated_array`` holds the spike times of each unit, one unit after the
    other. The spike times of each unit are sorted. ``concatenated_array_index``
    holds the end position of each unit in ``concatenated_array``. The arrays can be
    numpy arrays, h5py datasets or other array-likes that support slices.

    The constructor reads only ``concatenated_array_index`` and the first and last
    spike of each unit. These values give the keys, the counts and the time
    support.

    Attributes
    ----------
    keys : ndarray
        The keys of the units, sorted.
    counts : ndarray
        The number of spikes of each unit, in the order of ``keys``.
    time_support : IntervalSet
        The union of the ``[first, last]`` spans of the units.
    keep_alive : object
        An object that the source keeps, so that the file stays open (e.g. the
        ``NWBFile`` that holds the arrays).
    closed : bool
        True after ``close()``.
    """

    def __init__(
        self, concatenated_array, concatenated_array_index, keys, keep_alive=None
    ):
        """
        Parameters
        ----------
        concatenated_array : array-like
            The spike times of all the units.
        concatenated_array_index : array-like
            The end position of each unit in ``concatenated_array`` (one position
            after its last spike).
        keys : array-like of int
            The key of each unit, in the order of ``concatenated_array_index``.
        keep_alive : object, optional
            An object that the source keeps, so that the file stays open.

        Raises
        ------
        ValueError
            - If ``keys`` and ``concatenated_array_index`` do not have the same
              length, or if two keys are equal.
            - If ``concatenated_array_index`` decreases, or if it goes past the end
              of ``concatenated_array``.
        """
        keys = np.asarray(keys, dtype=np.int64)
        stops = np.asarray(concatenated_array_index, dtype=np.int64)
        starts = np.concatenate([[0], stops[:-1]])
        counts = stops - starts

        if len(keys) != len(stops):
            raise ValueError(
                f"keys must have one key for each unit. There are {len(stops)} "
                f"units in concatenated_array_index and {len(keys)} keys."
            )
        if len(np.unique(keys)) != len(keys):
            raise ValueError("Two keys have the same value.")
        if np.any(counts < 0):
            raise ValueError("concatenated_array_index must not decrease.")
        if len(stops) and stops[-1] > len(concatenated_array):
            raise ValueError(
                f"concatenated_array_index goes past the end of concatenated_array: the "
                f"last unit ends at {stops[-1]}, and concatenated_array has "
                f"{len(concatenated_array)} values."
            )

        # The first and the last spike of each unit that is not empty. h5py
        # needs increasing positions for a point selection.
        nonempty = counts > 0
        first = np.asarray(concatenated_array[starts[nonempty]], dtype=np.float64)
        last = np.asarray(concatenated_array[stops[nonempty] - 1], dtype=np.float64)

        # A unit with `last < first` is not sorted, and `_support_and_counts`
        # drops its span.
        reversed_units = last < first
        if np.any(reversed_units):
            _warn_unsorted(keys[nonempty][reversed_units].tolist(), stacklevel=4)

        time_support, counts = _support_and_counts(first, last, counts)

        # The arrays below follow the order of the units in the concatenated array.
        self._concatenated_array = concatenated_array
        self._starts = starts
        self._stops = stops
        self._first = np.full(len(keys), np.nan)
        self._first[nonempty] = first
        self._last = np.full(len(keys), np.nan)
        self._last[nonempty] = last
        # `_sort_index[i]` is the position in the concatenated array of `keys[i]`.
        self._sort_index = np.argsort(keys, kind="stable")

        self.keys = keys[self._sort_index]
        self.counts = counts[self._sort_index]
        self.time_support = time_support
        self.keep_alive = keep_alive
        self.closed = False

    def close(self):
        """Mark the file as closed. After this, a read raises a RuntimeError."""
        self.closed = True

    def _rows(self, keys):
        """Get the positions in the concatenated array of the units ``keys``.
        ``keys`` must be sorted keys of the source."""
        return self._sort_index[np.searchsorted(self.keys, keys)]

    def _read_rows(self, keys, lo, hi):
        """Read ``concatenated_array[lo[i]:hi[i]]`` for each unit ``keys[i]``.

        ``keys`` must be sorted keys of the source.

        Returns
        -------
        times, clusters : ndarray
            The spike times, sorted by time and then by key, and the key of
            each spike.
        """
        lengths = hi - lo
        try:
            array = self._concatenated_array
            n_total = int(self._stops[-1]) if len(self._stops) else 0
            if len(lengths) and np.sum(lengths) == n_total:
                # For all the spikes, one read is faster than one read for
                # each unit.
                array = np.asarray(array[:n_total])
            parts = [
                np.asarray(array[a:b], dtype=np.float64)
                for a, b in zip(lo, hi)
                if b > a
            ]
        except (ValueError, OSError, KeyError) as err:
            raise RuntimeError("Cannot read the spike times from the file.") from err
        times = np.concatenate(parts) if parts else np.zeros(0)
        clusters = np.repeat(keys, lengths)

        # The time support assumes that each unit is sorted.
        ends = np.cumsum(lengths)
        unsorted = np.setdiff1d(np.flatnonzero(times[1:] < times[:-1]) + 1, ends)
        if len(unsorted):
            _warn_unsorted(np.unique(clusters[unsorted]).tolist(), stacklevel=5)

        return _sort_merged(times, clusters)

    def read(self, keys=None, start=-np.inf, end=np.inf):
        """Read the spike times of the units ``keys`` in the time windows.

        The function reads one slice for each unit that has spikes between
        the start of the first window and the end of the last window. The
        slice is the full unit. Then the function keeps only the spikes ``t``
        with ``start <= t <= end`` (in seconds) for a window.

        There is no binary search here. In a remote file, each step of a
        binary search is a slow read, and the steps cost more than the spikes
        outside the windows.

        Parameters
        ----------
        keys : array-like of int, optional
            Sorted keys of the source. The default is all the keys.
        start, end : float or array-like, optional
            The time windows, in seconds. The windows must be sorted, and must
            not overlap or touch. The default is all the time.

        Returns
        -------
        times, clusters : ndarray
            The spike times, sorted by time and then by key, and the key of
            each spike.
        """
        if self.closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        keys = self.keys if keys is None else np.asarray(keys, dtype=np.int64)
        start, end = np.atleast_1d(start), np.atleast_1d(end)
        if len(start) == 0:
            return np.zeros(0), np.zeros(0, dtype=np.int64)
        times, clusters = self._read_window(keys, start[0], end[-1])
        if len(start) > 1 or start[0] > -np.inf or end[-1] < np.inf:
            # Drop the spikes outside the windows.
            times, clusters = _restrict_arrays(times, start, end, clusters)
        return times, clusters

    def _read_window(self, keys, start, end):
        """Read the full units ``keys`` that have spikes in one time window."""
        rows = self._rows(keys)
        lo = self._starts[rows].copy()
        hi = self._stops[rows].copy()

        # Units with no spike in [start, end]. An empty unit has NaN as
        # `first`.
        if start > end:
            outside = np.ones(len(rows), dtype=bool)
        else:
            outside = ~(self._first[rows] <= end) | ~(self._last[rows] >= start)
        hi[outside] = lo[outside]

        return self._read_rows(keys, lo, hi)

    def read_closest(self, t):
        """Read the two spikes around ``t`` (in seconds) in each unit.

        The closest spike of each unit is one of these two spikes.

        Returns
        -------
        times, clusters : ndarray
            As ``read`` returns them.
        """
        if self.closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        rows = self._rows(self.keys)
        lo, hi = self._starts[rows], self._stops[rows]
        pos = np.array(
            [
                _search(self._concatenated_array, a, b, t, right=False)
                for a, b in zip(lo, hi)
            ],
            dtype=np.int64,
        )
        return self._read_rows(
            self.keys, np.maximum(lo, pos - 1), np.minimum(hi, pos + 1)
        )

    def iter_read(
        self,
        keys: np.ndarray,
        start: float,
        end: float,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield one selected unit's events at a time."""
        if self.closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        if not len(keys) or start > end:
            return

        for key, row in zip(keys, self._rows(keys)):
            lo = self._starts[row]
            hi = self._stops[row]

            if lo == hi or self._first[row] > end or self._last[row] < start:
                continue

            left = _search(self._concatenated_array, lo, hi, start, False)
            right = _search(self._concatenated_array, left, hi, end, True)

            if left < right:
                times = np.asarray(
                    self._concatenated_array[left:right],
                    dtype=np.float64,
                )
                yield times, np.full(len(times), key, dtype=np.int64)

    def iter_trials(
        self,
        keys: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Read each selected unit once and extract its trial memberships."""
        if self.closed:
            raise RuntimeError(_CLOSED_MESSAGE)

        trials = np.flatnonzero(starts <= ends)
        if not len(keys) or not len(trials):
            return

        window_start = starts[trials].min()
        window_end = ends[trials].max()

        for key, row in zip(keys, self._rows(keys)):
            lo = self._starts[row]
            hi = self._stops[row]

            if (
                lo == hi
                or self._first[row] > window_end
                or self._last[row] < window_start
            ):
                continue

            times = np.asarray(
                self._concatenated_array[lo:hi],
                dtype=np.float64,
            )
            left = np.searchsorted(times, starts[trials], side="left")
            right = np.searchsorted(times, ends[trials], side="right")

            for trial, first, last in zip(trials, left, right):
                if first < last:
                    yield (
                        int(trial),
                        times[first:last],
                        np.full(last - first, key, dtype=np.int64),
                    )


class _SortedArraySource:
    """Spike times in two arrays: all the spike times in one sorted array, and
    the key of each spike in a second array.

    This is the layout of ``TsGroup.save`` (``t`` and ``index``), and of
    ``TsGroup.to_tsd()`` (its timestamps and its values). The arrays can be
    numpy arrays, h5py datasets, zarr arrays or other array-likes that support
    slices.

    The constructor reads all of ``clusters`` one time, in chunks of
    ``chunk_size`` values. This scan gives the keys, the counts, and the
    position of the first and last spike of each unit. Then the constructor
    reads only the times at these positions, for the time support.

    A selection of time is fast: two binary searches in ``times``, then one
    slice. A selection of units reads all of ``clusters`` again, in chunks, and
    reads ``times`` only in the chunks that hold selected spikes.

    Attributes
    ----------
    keys : ndarray
        The keys of the units, sorted.
    counts : ndarray
        The number of spikes of each unit, in the order of ``keys``.
    time_support : IntervalSet
        The union of the ``[first, last]`` spans of the units.
    keep_alive : object
        An object that the source keeps, so that the file stays open.
    closed : bool
        True after ``close()``.
    """

    def __init__(
        self, times, clusters, keys=None, keep_alive=None, chunk_size=1_000_000
    ):
        """
        Parameters
        ----------
        times : array-like
            The spike times of all the units, sorted.
        clusters : array-like of int
            The key of each spike.
        keys : array-like of int, optional
            The keys of the units. Use it to add units with no spike. The
            default is the keys in ``clusters``.
        keep_alive : object, optional
            An object that the source keeps, so that the file stays open.
        chunk_size : int, optional
            The number of values that a scan of ``clusters`` reads at a time.

        Raises
        ------
        ValueError
            - If ``times`` and ``clusters`` do not have the same length.
            - If two keys are equal, or if ``clusters`` holds a key that is
              not in ``keys``.
        """
        if len(times) != len(clusters):
            raise ValueError(
                f"times and clusters must have the same length. times has "
                f"{len(times)} values and clusters has {len(clusters)}."
            )
        self._times = times
        self._clusters = clusters
        self._n = len(times)
        self._chunk_size = int(chunk_size)
        self.keep_alive = keep_alive
        self.closed = False

        found, counts, first_pos, last_pos = self._scan_clusters()
        if keys is None:
            keys = found
        else:
            given = np.asarray(keys, dtype=np.int64)
            keys = np.unique(given)
            if len(keys) != len(given):
                raise ValueError("Two keys have the same value.")
            missing = np.setdiff1d(found, keys)
            if len(missing):
                raise ValueError(
                    f"clusters holds keys that are not in keys: {missing.tolist()}."
                )

        # A key with no spike has a count of 0 and a position of -1.
        pos = np.searchsorted(keys, found)
        all_counts = np.zeros(len(keys), dtype=np.int64)
        all_counts[pos] = counts
        self._first_pos = np.full(len(keys), -1, dtype=np.int64)
        self._first_pos[pos] = first_pos
        self._last_pos = np.full(len(keys), -1, dtype=np.int64)
        self._last_pos[pos] = last_pos

        values = self._read_points(np.concatenate([first_pos, last_pos]))
        first, last = values[: len(found)], values[len(found) :]
        time_support, all_counts = _support_and_counts(first, last, all_counts)

        self.keys = keys
        self.counts = all_counts
        self.time_support = time_support

    def close(self):
        """Mark the file as closed. After this, a read raises a RuntimeError."""
        self.closed = True

    #################################
    # Low-level reads
    #################################

    def _chunks(self, lo, hi):
        """Read ``clusters[lo:hi]`` in chunks. Give the start position of each
        chunk and its keys."""
        for a in range(lo, hi, self._chunk_size):
            b = min(a + self._chunk_size, hi)
            yield a, np.asarray(self._clusters[a:b], dtype=np.int64)

    def _scan_clusters(self):
        """Read all of ``clusters`` one time.

        Returns
        -------
        found, counts, first_pos, last_pos : ndarray
            The keys in ``clusters`` (sorted), the number of spikes of each
            key, and the position of its first and last spike.
        """
        parts = []
        for a, c in self._chunks(0, self._n):
            u, i_first, n = np.unique(c, return_index=True, return_counts=True)
            _, i_last = np.unique(c[::-1], return_index=True)
            parts.append((u, n, a + i_first, a + len(c) - 1 - i_last))
        if not parts:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty, empty

        u, n, first, last = (np.concatenate(p) for p in zip(*parts))
        found = np.unique(u)
        idx = np.searchsorted(found, u)
        counts = np.zeros(len(found), dtype=np.int64)
        np.add.at(counts, idx, n)
        first_pos = np.full(len(found), self._n, dtype=np.int64)
        np.minimum.at(first_pos, idx, first)
        last_pos = np.full(len(found), -1, dtype=np.int64)
        np.maximum.at(last_pos, idx, last)
        return found, counts, first_pos, last_pos

    def _read_points(self, positions):
        """Read the times at ``positions``. h5py needs unique and increasing
        positions for a point selection."""
        if len(positions) == 0:
            return np.zeros(0)
        unique, inverse = np.unique(positions, return_inverse=True)
        return np.asarray(self._times[unique], dtype=np.float64)[inverse]

    def _sort_if_needed(self, times, clusters):
        """Sort the spikes by time and then by key, only if necessary.

        A slice of ``times`` is already sorted. A sort is necessary if the
        times are not sorted in the file, or if equal times are not in the
        order of the keys.
        """
        dt = np.diff(times)
        if np.any(dt < 0):
            warnings.warn(
                "Spike times are not sorted in the file. The lazy TsGroup "
                "assumes sorted spike times. Thus its time support, its rates "
                "and its time windows can be wrong. Load the spike times in "
                "memory instead.",
                stacklevel=4,
            )
        return _sort_merged(times, clusters)

    #################################
    # Reads for _LazyTsGroup
    #################################

    def read(self, keys=None, start=-np.inf, end=np.inf):
        """Read the spike times of the units ``keys``.

        The function reads only the spikes ``t`` with ``start <= t <= end``
        (in seconds). For each window, two binary searches in ``times`` find
        these spikes.

        Parameters
        ----------
        keys : array-like of int, optional
            Sorted keys of the source. The default is all the keys.
        start, end : float or array-like, optional
            The time windows, in seconds. The windows must be sorted, and must
            not overlap or touch. The default is all the time.

        Returns
        -------
        times, clusters : ndarray
            The spike times, sorted by time and then by key, and the key of
            each spike.
        """
        if self.closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        start, end = np.atleast_1d(start), np.atleast_1d(end)
        start, end = start[start <= end], end[start <= end]
        if len(start) == 0 or (keys is not None and len(keys) == 0):
            return np.zeros(0), np.zeros(0, dtype=np.int64)
        try:
            lo = np.array(
                [
                    0 if s == -np.inf else _search(self._times, 0, self._n, s, False)
                    for s in start
                ],
                dtype=np.int64,
            )
            hi = np.array(
                [
                    (
                        self._n
                        if e == np.inf
                        else _search(self._times, 0, self._n, e, True)
                    )
                    for e in end
                ],
                dtype=np.int64,
            )
            # With unsorted spikes, the binary search can give hi < lo.
            hi = np.maximum(hi, lo)
            if keys is None or np.array_equal(keys, self.keys):
                times, clusters = self._read_slices(lo, hi)
            else:
                parts = [
                    self._read_units(np.asarray(keys), a, b) for a, b in zip(lo, hi)
                ]
                times = np.concatenate([t for t, _ in parts])
                clusters = np.concatenate([c for _, c in parts])
        except (ValueError, OSError, KeyError) as err:
            raise RuntimeError("Cannot read the spike times from the file.") from err
        return self._sort_if_needed(times, clusters)

    def _read_slices(self, lo, hi):
        """Read ``times[lo[i]:hi[i]]`` and ``clusters[lo[i]:hi[i]]`` for each
        window ``i``.

        The function makes the two output arrays first, then reads the windows
        into them one at a time. Thus the memory holds only the output and one
        window, not all the windows and the output (as with
        ``np.concatenate``).
        """
        offsets = np.concatenate([[0], np.cumsum(hi - lo)])
        times = np.empty(offsets[-1], dtype=np.float64)
        clusters = np.empty(offsets[-1], dtype=np.int64)
        for a, b, o in zip(lo, hi, offsets[:-1]):
            if b > a:
                times[o : o + b - a] = self._times[a:b]
                clusters[o : o + b - a] = self._clusters[a:b]
        return times, clusters

    def _read_units(self, keys, lo, hi):
        """Read the spikes of the units ``keys`` in ``[lo, hi)``. Read ``times``
        only in the chunks that hold selected spikes."""
        parts_t, parts_c = [], []
        for a, c in self._chunks(lo, hi):
            mask = np.isin(c, keys)
            if np.any(mask):
                t = np.asarray(self._times[a : a + len(c)], dtype=np.float64)
                parts_t.append(t[mask])
                parts_c.append(c[mask])
        if not parts_t:
            return np.zeros(0), np.zeros(0, dtype=np.int64)
        return np.concatenate(parts_t), np.concatenate(parts_c)

    def read_closest(self, t):
        """Read the spikes around ``t`` (in seconds) in each unit: the last
        spike before ``t`` and the first spike after ``t``.

        The closest spike of each unit is one of these two spikes. The
        function reads ``clusters`` in a window around ``t``. The window grows
        until it holds these two spikes for each unit. Then the function reads
        only the times of these spikes.

        Returns
        -------
        times, clusters : ndarray
            As ``read`` returns them.
        """
        if self.closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        try:
            p = _search(self._times, 0, self._n, t, False)
            before, after = self._window_around(p)
            # The last spike of each unit before `p`, and its first spike from
            # `p`.
            k_before, i_before = np.unique(before[::-1], return_index=True)
            k_after, i_after = np.unique(after, return_index=True)
            positions = np.concatenate([p - 1 - i_before, p + i_after])
            clusters = np.concatenate([k_before, k_after])
            order = np.argsort(positions)
            positions, clusters = positions[order], clusters[order]
            times = self._read_points(positions)
        except (ValueError, OSError, KeyError) as err:
            raise RuntimeError("Cannot read the spike times from the file.") from err
        return self._sort_if_needed(times, clusters)

    def _window_around(self, p):
        """Read ``clusters`` before and after position ``p``. The window grows
        until it holds a spike before ``p`` of each unit that has one, and a
        spike from ``p`` of each unit that has one."""
        need_before = self.keys[(self._first_pos >= 0) & (self._first_pos < p)]
        need_after = self.keys[self._last_pos >= p]
        width = self._chunk_size
        while True:
            lo, hi = max(0, p - width), min(self._n, p + width)
            c = np.asarray(self._clusters[lo:hi], dtype=np.int64)
            before, after = c[: p - lo], c[p - lo :]
            done = np.all(np.isin(need_before, before)) and np.all(
                np.isin(need_after, after)
            )
            if done or (lo == 0 and hi == self._n):
                return before, after
            width *= 4

    def iter_read(
        self,
        keys: np.ndarray,
        start: float,
        end: float,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield selected events from one trial's time slice."""
        if self.closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        if not len(keys) or start > end:
            return

        left = _search(self._times, 0, self._n, start, False)
        right = _search(self._times, left, self._n, end, True)
        clusters = np.asarray(self._clusters[left:right], dtype=np.int64)
        selected = np.isin(clusters, keys)

        if selected.any():
            times = np.asarray(self._times[left:right], dtype=np.float64)
            yield times[selected], clusters[selected]

    def iter_trials(
        self,
        keys: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Read selected events one trial at a time."""
        if self.closed:
            raise RuntimeError(_CLOSED_MESSAGE)

        for trial, (start, end) in enumerate(zip(starts, ends)):
            if start <= end:
                for times, clusters in self.iter_read(keys, start, end):
                    yield trial, times, clusters


def _get_spikes(group, args):
    start, end, time_units = args["start"], args["end"], args["time_units"]
    for name, value in (("start", start), ("end", end)):
        if value is not None and not isinstance(value, Number):
            raise ValueError(
                f"'{name}' must be an int or a float. Type {type(value)} "
                "provided instead!"
            )
    if end is not None:
        s, e = TsIndex.format_timestamps(np.array([start, end]), time_units)
        return group._read_units(start=s, end=e)

    # The closest spike of each unit is one of the two spikes around `start`.
    t = TsIndex.format_timestamps(np.array([start]), time_units)[0]
    times, clusters = group._source.read_closest(t)
    return group._make_tsgroup(group.index, times, clusters)


def _read_then_call(name, reader):
    """Make the _LazyTsGroup method ``name``. The method first gives its
    arguments to ``reader``, which reads the spikes into a regular TsGroup.
    Then it calls the method ``name`` of that TsGroup. It keeps the signature
    and the docstring of ``TsGroup.name``."""
    method = getattr(TsGroup, name)
    signature = inspect.signature(method)

    @functools.wraps(method)
    def method_of_lazy_group(self, *args, **kwargs):
        try:
            bound = signature.bind(self, *args, **kwargs)
        except TypeError as err:
            # Give the name of the method, as for a regular TsGroup. The
            # class is private: users know only TsGroup.
            raise TypeError(f"TsGroup.{name}() {err}") from None
        bound.apply_defaults()
        return getattr(reader(self, bound.arguments), name)(*args, **kwargs)

    method_of_lazy_group.__qualname__ = f"_LazyTsGroup.{name}"
    return method_of_lazy_group


def _read_attribute(name):
    """Property that reads all the spikes, and gives the attribute ``name`` of
    the regular TsGroup."""
    return property(lambda self: getattr(self._read_units(), name))


class _LazyTsGroup(TsGroup):
    """TsGroup that keeps its spike times on disk. It reads them only when an
    operation needs them, and it does not keep them in memory.

    The class is private. Users make a lazy TsGroup only with
    ``TsGroup.from_concatenated_arrays`` or ``TsGroup.from_sorted_arrays``.
    ``nap.load_file`` uses ``TsGroup.from_concatenated_arrays`` for the units table
    of an NWB file.

    A source reads the spike times from the disk (see ``_ConcatenatedArraySource``
    and ``_SortedArraySource``). The constructor uses only the keys, the
    counts and the time support of the source. These give the index, the
    rates and the time support of the group.

    Each operation reads only the spike times that it needs into a temporary
    regular TsGroup, and runs on that group:

    - A selection of units (``units[k]``, ``units[[k1, k2]]``, ``getby_*``)
      reads only the selected units.
    - ``restrict(ep)``, ``get(start, end)`` and the operations with an epoch
      argument (``count``, ``value_from``, ``time_diff``) keep only the spikes
      in the epochs. The source selects how it reads the epochs (see the
      ``read`` method of each source).
    - The other operations (``to_tsd``, ``count`` without ``ep``, iteration,
      ``copy``, ...) read all the spikes. They drop the spikes after the
      operation.

    A selection gives a regular TsGroup, not a lazy TsGroup.

    After ``source.close()``, an operation that reads spikes raises a
    RuntimeError.
    """

    # The source replaces the merged arrays `_times` and `_clusters`.
    _STATE_ATTRS = ("_source", "_data", "_is_tsd", "_columns")
    # The class is private: for the users and for the metadata rules (e.g.
    # `rate` is read-only), the group is a TsGroup.
    _NAP_CLASS = "TsGroup"

    def __init__(self, source, metadata=None):
        """
        Parameters
        ----------
        source : _ConcatenatedArraySource or _SortedArraySource
            The source of the spike times.
        metadata : dict, optional
            The metadata columns, in the order of ``source.keys``.
        """
        # The group holds spike times only: no values and no column names.
        self._init_state(
            source.keys,
            source.time_support,
            metadata,
            _source=source,
            _data=None,
            _is_tsd=np.zeros(len(source.keys), dtype=bool),
            _columns=None,
        )

    def _unit_counts(self):
        # The source gives the counts. Thus the rates need no spike read.
        return self._source.counts

    #################################
    # Read from the source
    #################################

    def _make_tsgroup(self, keys, times, clusters):
        """Make a regular TsGroup with the units ``keys`` and the spikes
        ``times`` and ``clusters``. The function restricts the spikes to the
        time support of this group."""
        ts = self.time_support
        times, clusters = _restrict_arrays(times, ts.start, ts.end, clusters)
        return TsGroup._from_arrays(
            times,
            clusters,
            None,
            np.zeros(len(keys), dtype=bool),
            keys,
            ts,
            metadata=self._metadata.loc[keys].copy().drop("rate"),
        )

    def _read_units(self, keys=None, start=-np.inf, end=np.inf):
        """Read the units ``keys`` (default: all) into a regular TsGroup.

        The function reads only the spikes ``t`` with ``start <= t <= end``
        (in seconds). ``start`` and ``end`` can be arrays of time windows. The
        windows must be sorted, and must not overlap or touch.
        """
        if keys is None:
            keys = self.index
        keys = np.unique(np.asarray(keys, dtype=np.int64))
        times, clusters = self._source.read(keys, start, end)
        return self._make_tsgroup(keys, times, clusters)

    def _load_in_memory(self, ep=None):
        """Read the spikes in ``ep`` into a regular TsGroup. If ``ep`` is
        None, read all the spikes.

        The function gives each epoch to the source as a time window. The
        epochs of an IntervalSet are sorted and never overlap or touch, as
        the sources require."""
        if ep is None:
            return self._read_units()
        if not isinstance(ep, IntervalSet):
            # Read no spike. The method of the regular group then raises its
            # error.
            return self._read_units(keys=[])
        if len(ep) == 0:
            return self._read_units(start=np.inf, end=-np.inf)
        return self._read_units(start=ep.start, end=ep.end)

    def _take(self, keys):
        return self._read_units(keys)

    #################################
    # Methods that read, then call TsGroup
    #################################
    # Each line names a TsGroup method and the spikes that it needs. The
    # method reads these spikes into a regular TsGroup, then calls the same
    # method of that group with the same arguments.

    # Selection of units
    _get_member = _read_then_call("_get_member", lambda g, a: g._read_units([a["key"]]))
    _members = _read_then_call("_members", lambda g, a: g._read_units())

    # Selection of time
    restrict = _read_then_call("restrict", lambda g, a: g._load_in_memory(a["ep"]))
    count = _read_then_call("count", lambda g, a: g._load_in_memory(a["ep"]))
    time_diff = _read_then_call(
        "time_diff", lambda g, a: g._load_in_memory(a["epochs"])
    )
    value_from = _read_then_call(
        "value_from",
        lambda g, a: g._load_in_memory(
            a["ep"] if a["ep"] is not None else getattr(a["tsd"], "time_support", ())
        ),
    )
    get = _read_then_call("get", _get_spikes)

    # Operations on all the spikes
    to_tsd = _read_then_call("to_tsd", lambda g, a: g._read_units())
    subsample = _read_then_call("subsample", lambda g, a: g._read_units())
    save = _read_then_call("save", lambda g, a: g._read_units())
    merge = _read_then_call("merge", lambda g, a: g._read_units())
    __eq__ = _read_then_call("__eq__", lambda g, a: g._read_units())

    def __reduce_ex__(self, protocol):
        # Pickle and deepcopy cannot copy a file dataset. Thus give a regular
        # TsGroup with the spikes. The `__reduce_ex__` of the regular group
        # cannot give the result. For protocol 2 and higher, pickle refuses a
        # result with a class that is not the class of the object.
        return (object.__new__, (TsGroup,), self._read_units().__getstate__())

    # Some code reads the merged arrays directly. These properties read all
    # the spikes for each access, and do not keep them. The code in pynapple
    # calls `_load_in_memory` first.
    _times = _read_attribute("_times")
    _clusters = _read_attribute("_clusters")
    _cluster_positions = _read_attribute("_cluster_positions")
    _concatenated_index = _read_attribute("_concatenated_index")

    def _iter_trial_events(
        self,
        keys: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Read trial events while enforcing the group's time support."""
        support = self.time_support

        for trial, times, clusters in self._source.iter_trials(keys, starts, ends):
            times, clusters = _restrict_arrays(
                times,
                support.start,
                support.end,
                clusters,
            )
            if len(times):
                yield trial, times, clusters
