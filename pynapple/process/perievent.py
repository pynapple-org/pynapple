"""
Functions to realign time series relative to a reference time.
"""

from __future__ import annotations

from numbers import Number
from typing import Optional, Tuple, Union

import numpy as np

from .. import core as nap
from ._process_functions import _perievent_triggered_average


def compute_event_triggered_average(
    data: Union[nap.Tsd, nap.TsdFrame, nap.TsdTensor],
    events: Union[
        nap.Ts, nap.Tsd, nap.TsdFrame, nap.TsdTensor, nap.TsGroup, nap.IntervalSet
    ],
    binsize: float,
    window: Union[float, Tuple[float, float]] = 0,
    time_unit: str = "s",
    epochs: Optional[nap.IntervalSet] = None,
) -> Union[nap.TsdFrame, nap.TsdTensor]:
    """
    Bin the event timestamps and compute the Event-Triggered Average (ETA).

    Notes
    -----
    If `C` is the event count matrix and ``feature`` is a `Tsd`, then the function computes
    the Hankel matrix H from ``window=(-t1,+t2)`` by offsetting the `Tsd`.
    The ETA is then defined as the dot product between `H` and `C` divided by the number of events.

    Parameters
    ----------
    data : Tsd, TsdFrame, or TsdTensor
        The continuous timeseries to use as the feature (must be regularly sampled).
    events : Ts, Tsd, TsdFrame, TsdTensor, TsGroup, or IntervalSet
        The events (or spike trains) to align to. If a ``TsGroup``, each unit's
        spikes are binned and used as a separate event count vector.
        If an ``IntervalSet``, the start of each interval is used as an event.
        For other time-series objects, only the timestamps are used.
    binsize : float or int
        The bin size.
    window : int, float, or tuple
        The alignment window. Can be unequal on each side, e.g. ``(-2, 1)``.
    time_unit : str, optional
        Time units of the ``window`` and ``binsize`` ('s' [default], 'ms', 'us').
    epochs : IntervalSet, optional
        The epochs to perform the operation over. If None, uses the data's ``time_support``.

    Returns
    -------
    TsdFrame or TsdTensor
        The event-triggered average.

    Raises
    ------
    RuntimeError
        If ``time_unit`` is invalid, ``window`` format is invalid, or ``data`` is not
        regularly sampled.
    TypeError
        If ``data`` or ``events`` have unsupported types.

    Examples
    --------
    Compute the ETA of a continuous feature triggered on a single event train:

    >>> import pynapple as nap
    >>> import numpy as np
    >>> times = np.arange(0, 10, 0.1)
    >>> feature = nap.Tsd(t=times, d=np.sin(times))
    >>> events = nap.Ts(t=[1.0, 3.0, 5.0, 7.0])
    >>> eta = nap.compute_event_triggered_average(feature, events, binsize=0.1, window=0.5)
    >>> eta
    Time (s)            0
    ----------  ---------
    -0.5        0.0788719
    -0.4        0.0994986
    -0.3        0.119131
    -0.2        0.137573
    -0.1        0.154641
    0           0.170163
    0.1         0.183986
    0.2         0.19597
    0.3         0.205995
    0.4         0.213963
    0.5         0.219793
    dtype: float64, shape: (11, 1)

    You can restrict the computation to certain parts of the data by passing ``epochs``:

    >>> epochs = nap.IntervalSet(start=[0, 5], end=[4, 9])
    >>> eta = nap.compute_event_triggered_average(feature, events, binsize=0.1, window=0.5, epochs=epochs)
    >>> eta
    Time (s)           0
    ----------  --------
    -0.5        0.323254
    -0.4        0.347921
    -0.3        0.369112
    -0.2        0.386614
    -0.1        0.400254
    0           0.170163
    0.1         0.183986
    0.2         0.19597
    0.3         0.205995
    0.4         0.213963
    0.5         0.219793
    dtype: float64, shape: (11, 1)

    Compute the ETA triggered on multiple spike trains (``TsGroup``), returning one
    column per unit:

    >>> unit1 = nap.Ts(t=[1.0, 3.0, 5.0])
    >>> unit2 = nap.Ts(t=[2.0, 4.0, 6.0])
    >>> spikes = nap.TsGroup({0: unit1, 1: unit2})
    >>> eta = nap.compute_event_triggered_average(feature, spikes, binsize=0.1, window=0.5)
    >>> eta
    Time (s)              0           1
    ----------  -----------  ----------
    -0.5         0.0334559   -0.0196095
    -0.4         0.0288176   -0.0247378
    -0.3         0.0238914   -0.029619
    -0.2         0.0187265   -0.0342041
    -0.1         0.0133745   -0.0384476
    0            0.00788891  -0.0423069
    0.1          0.00232445  -0.0457434
    0.2         -0.00326324  -0.0487229
    0.3         -0.00881832  -0.0512156
    0.4         -0.0142853   -0.0531966
    0.5         -0.0196095   -0.054646
    dtype: float64, shape: (11, 2)

    Compute the ETA of a multiple features (``TsdFrame``), returning a ``TsdTensor``
    with shape ``(n_time_bins, n_events, n_features)``:

    >>> values = np.column_stack([np.sin(times), np.cos(times)])
    >>> features = nap.TsdFrame(t=times, d=values, columns=["sin", "cos"])
    >>> eta = nap.compute_event_triggered_average(features, events, binsize=0.1, window=0.5)
    >>> eta
    Time (s)
    ----------  --------------------------
    -0.5        [[0.078872, 0.210558] ...]
    -0.4        [[0.099499, 0.201632] ...]
    -0.3        [[0.119131, 0.190691] ...]
    -0.2        [[0.137573, 0.177845] ...]
    -0.1        [[0.154641, 0.163222] ...]
    0           [[0.170163, 0.146969] ...]
    0.1         [[0.183986, 0.129246] ...]
    0.2         [[0.19597 , 0.110233] ...]
    0.3         [[0.205995, 0.090118] ...]
    0.4         [[0.213963, 0.069102] ...]
    0.5         [[0.219793, 0.047396] ...]
    dtype: float64, shape: (11, 1, 2)
    """
    if time_unit not in ["s", "ms", "us"]:
        raise RuntimeError("time_unit should be 's', 'ms' or 'us'")

    if isinstance(window, Number):
        window = np.array([window, window], dtype=np.float64)
    if len(window) != 2 or not all(isinstance(x, Number) for x in window):
        raise RuntimeError("window should be a tuple of 2 numbers or a single number.")

    if not isinstance(data, (nap.Tsd, nap.TsdFrame, nap.TsdTensor)):
        raise TypeError(
            f"data should be a continuous time series (Tsd, TsdFrame, or TsdTensor): {type(data)}"
        )

    if isinstance(events, nap.IntervalSet):
        events = nap.Ts(events.start)

    if not isinstance(
        events, (nap.Ts, nap.Tsd, nap.TsdFrame, nap.TsdTensor, nap.TsGroup)
    ):
        raise TypeError(
            f"events should be a time series object or an IntervalSet: {type(events)}"
        )

    if epochs is None:
        epochs = data.time_support

    if not nap.utils._is_regularly_sampled(data):
        raise RuntimeError(
            "Continuous data must be regularly sampled. "
            "Please interpolate or NaN-pad your data to a uniform time grid before "
            "calling compute_event_triggered_average."
        )

    window = np.abs(nap.TsIndex.format_timestamps(np.array(window), time_unit))
    binsize = nap.TsIndex.format_timestamps(
        np.array([binsize], dtype=np.float64), time_unit
    )[0]

    # Build the time index for the output
    idx1 = -np.arange(0, window[0] + binsize, binsize)[::-1][:-1]
    idx2 = np.arange(0, window[1] + binsize, binsize)[1:]
    time_idx = np.hstack((idx1, np.zeros(1), idx2))
    windows = np.array([len(idx1), len(idx2)], dtype=np.int64)

    # Bin the events
    count = events.count(binsize, epochs)

    time_target_array = np.round(count.index.values - (binsize / 2), 9)
    count_array = count.values
    if count_array.ndim == 1:
        count_array = count_array[:, np.newaxis]
    starts = epochs.start
    ends = epochs.end

    time_array = data.index.values
    data_array = data.values

    eta = _perievent_triggered_average(
        time_target_array,
        count_array,
        time_array,
        data_array,
        starts,
        ends,
        windows,
        binsize,
    )

    if eta.ndim == 2:
        columns = events.index if isinstance(events, nap.TsGroup) else None
        return nap.TsdFrame(t=time_idx, d=eta, columns=columns)
    else:
        return nap.TsdTensor(t=time_idx, d=eta)


def compute_spike_triggered_average(
    data: Union[nap.Tsd, nap.TsdFrame, nap.TsdTensor],
    spikes: Union[nap.Ts, nap.Tsd, nap.TsdFrame, nap.TsdTensor, nap.TsGroup],
    binsize: float,
    window: Union[float, Tuple[float, float]] = 0,
    time_unit: str = "s",
    epochs: Optional[nap.IntervalSet] = None,
) -> Union[nap.TsdFrame, nap.TsdTensor]:
    """
    Alias for :func:`~pynapple.process.perievent.compute_event_triggered_average` with ``spikes`` as the events argument.

    Parameters
    ----------
    data : Tsd, TsdFrame, or TsdTensor
        The continuous timeseries to use as the feature (must be regularly sampled).
    spikes : Ts, Tsd, TsdFrame, TsdTensor, or TsGroup
        The spike train(s) to align to.
    binsize : float or int
        The bin size.
    window : int, float, or tuple
        The alignment window. Can be unequal on each side, e.g. ``(-2, 1)``.
    time_unit : str, optional
        Time units of the ``window`` and ``binsize`` ('s' [default], 'ms', 'us').
    epochs : IntervalSet, optional
        The epochs to perform the operation over. If None, uses the data's ``time_support``.

    Returns
    -------
    TsdFrame or TsdTensor
        The spike-triggered average.

    Raises
    ------
    RuntimeError
        If ``time_unit`` is invalid, ``window`` format is invalid, or ``data`` is not
        regularly sampled.
    TypeError
        If ``data`` or ``spikes`` are not valid timeseries objects.

    See Also
    --------
    :func:`~pynapple.process.perievent.compute_event_triggered_average`
    """
    return compute_event_triggered_average(
        data=data,
        events=spikes,
        binsize=binsize,
        window=window,
        time_unit=time_unit,
        epochs=epochs,
    )


def compute_perievent(
    data: nap.Ts | nap.TsGroup | nap.Tsd | nap.TsdFrame | nap.TsdTensor,
    events: nap.Ts | nap.Tsd | nap.TsdFrame | nap.TsdTensor,
    window: float | tuple[float, float],
    time_unit: str = "s",
    epochs: nap.IntervalSet | None = None,
    *,
    sample_period: float | None = None,
) -> nap.TsTrials | nap.TsdTrials:
    """
    Align timestamps or sampled data to events, returning one trial per event.

    Parameters
    ----------
    data : Ts, TsGroup, Tsd, TsdFrame, or TsdTensor
        Data to align. A ``Ts`` is treated as a single unit with identifier
        ``0``. A ``TsGroup`` must contain only ``Ts`` objects.
        Continuous data requires passing ``sample_period``.
    events : Ts, Tsd, TsdFrame, or TsdTensor
        Reference events. Only timestamps are used, values are ignored.
        Each event retained within ``epochs`` defines a separate trial.
    window : float or tuple of float
        Time before and after each event. A scalar gives a symmetric
        window. A pair gives the pre-event and post-event durations,
        using their absolute values.
    time_unit : {"s", "ms", "us"}, optional
        Units of ``window``. Default is ``"s"``.
    epochs : IntervalSet, optional
        Intervals used to select event timestamps. If None, uses
        ``data.time_support``. Restricts events, not source data or
        trial boundaries.
    sample_period : float, optional
        Sampling interval in seconds for continuous data.
        Required for ``Tsd``, ``TsdFrame``, and ``TsdTensor`` inputs,
        ignored for ``Ts`` and ``TsGroup`` inputs.

    Returns
    -------
    TsTrials or TsdTrials
        Event-aligned trials with time zero at each reference event.
        Timestamp inputs return ``TsTrials`` with shape
        ``(n_trials, n_units)``.
        Continuous data return ``TsdTrials`` with shape
        ``(n_trials, n_samples, *data.shape[1:])``.

        Selected event timestamps are stored in the ``"events"`` trial
        metadata column, and the alignment reference is ``"events"``.

    Raises
    ------
    TypeError
        If ``data`` or ``events`` have unsupported types, or a
        ``TsGroup`` contains entries other than ``Ts``.
    ValueError
        If ``time_unit`` is invalid, ``window`` is not a finite scalar
        or pair, or the window has zero duration.
        Also raised if continuous data lack ``sample_period``, the
        sampling interval is not finite and positive, or the source
        has fewer than two samples or invalid timestamps.

    Notes
    -----
    Continuous data are resampled by ``TsdTrials``, with antialias
    filtering when downsampling uniformly sampled source intervals.
    Samples outside source coverage are invalid and contain NaN.
    Resampling does not bridge gaps in the source time support.

    Explicit ``epochs`` can select events outside the source time
    support. Their trials are retained, even when they contain no
    source data. If no events are selected, timestamp trials have
    shape ``(0, n_units)`` and continuous trials have shape
    ``(0, 0, *data.shape[1:])``.

    Examples
    --------
    Align a single spike train to two events.
    Each event defines a trial, and the spike train becomes unit ``0``:

    >>> import numpy as np
    >>> import pynapple as nap
    >>> support = nap.IntervalSet(0.0, 6.0)
    >>> spikes = nap.Ts(
    ...     t=[1.5, 2.0, 2.5, 4.0, 4.5],
    ...     time_support=support,
    ... )
    >>> events = nap.Ts(t=[2.0, 4.0])
    >>> trials = nap.compute_perievent(spikes, events, window=0.5)
    >>> trials
              ┌─ 1 ─────────────────────────────┐
    trial ↗ ┌─ 0 ─────────────────────────────┐ │
            │ unit ↓  n  time →               │ │
            │ 0       3  -0.500  0.000  0.500 │─┘
            └─────────────────────────────────┘
    <BLANKLINE>
    align: 'events', duration: 1 sec
    unbinned, shape: (trial: 2, unit: 1), 5 timestamps, size: 120B

    Align multiple units using an asymmetric window in milliseconds:

    >>> population = nap.TsGroup(
    ...     {
    ...         10: spikes,
    ...         20: nap.Ts(t=[1.75, 4.25], time_support=support),
    ...     },
    ...     time_support=support,
    ... )
    >>> trials = nap.compute_perievent(
    ...     population, events, window=(-500, 1000), time_unit="ms"
    ... )
    >>> trials
              ┌─ 1 ─────────────────────────────┐
    trial ↗ ┌─ 0 ─────────────────────────────┐ │
            │ unit ↓  n  time →               │ │
            │ 10      3  -0.500  0.000  0.500 │ │
            │ 20      1  -0.250               │─┘
            └─────────────────────────────────┘
    <BLANKLINE>
    align: 'events', duration: 1.5 sec
    unbinned, shape: (trial: 2, unit: 2), 7 timestamps, size: 168B

    Align a continuous signal with an explicit sampling interval:

    >>> time = np.arange(13) / 2
    >>> source = nap.Tsd(t=time, d=time)
    >>> trials = nap.compute_perievent(
    ...     source, events, window=1.0, sample_period=0.5
    ... )
    >>> trials
              ┌─ 1 ──────────────┐
    trial ↗ ┌─ 0 ──────────────┐ │
            │ feature →  value │ │
            │ time ↓           │ │
            │ -1         1     │ │
            │ -0.5       1.5   │ │
            │ 0          2     │ │
            │ 0.5        2.5   │ │
            │ 1          3     │─┘
            └──────────────────┘
    <BLANKLINE>
    align: 'events', duration: 2 sec, sampling interval: 0.5 sec
    dtype: float64, shape: (trial: 2, time: 5), size: 80B

    Frame inputs retain their feature axis and column names:

    >>> features = nap.TsdFrame(
    ...     t=time,
    ...     d=np.column_stack([time, -time]),
    ...     columns=["x", "y"],
    ... )
    >>> trials = nap.compute_perievent(
    ...     features, events, window=1.0, sample_period=0.5
    ... )
    >>> trials
              ┌─ 1 ──────────────────┐
    trial ↗ ┌─ 0 ──────────────────┐ │
            │ feature →  x    y    │ │
            │ time ↓               │ │
            │ -1         1    -1   │ │
            │ -0.5       1.5  -1.5 │ │
            │ 0          2    -2   │ │
            │ 0.5        2.5  -2.5 │ │
            │ 1          3    -3   │─┘
            └──────────────────────┘
    <BLANKLINE>
    align: 'events', duration: 2 sec, sampling interval: 0.5 sec
    dtype: float64, shape: (trial: 2, time: 5, feature: 2), size: 160B

    Use ``epochs`` to select reference events without clipping their
    trial windows. The spike at 1.5 seconds remains in the trial even
    though it lies outside ``epochs``:

    >>> epochs = nap.IntervalSet(2.0, 3.0)
    >>> trials = nap.compute_perievent(
    ...     spikes, events, window=0.5, epochs=epochs
    ... )
    >>> trials
    trial ↗ ┌─ 0 ─────────────────────────────┐
            │ unit ↓  n  time →               │
            │ 0       3  -0.500  0.000  0.500 │
            └─────────────────────────────────┘
    <BLANKLINE>
    align: 'events', duration: 1 sec
    unbinned, shape: (trial: 1, unit: 1), 3 timestamps, size: 72B
    """

    if not isinstance(
        data, (nap.Ts, nap.TsGroup, nap.Tsd, nap.TsdFrame, nap.TsdTensor)
    ):
        raise TypeError("data must be a time series or TsGroup.")
    if not isinstance(events, (nap.Ts, nap.Tsd, nap.TsdFrame, nap.TsdTensor)):
        raise TypeError("events must be a time series.")

    if time_unit not in ("s", "ms", "us"):
        raise ValueError("time_unit must be 's', 'ms', or 'us'.")

    bounds = np.asarray(window, dtype=float)
    if bounds.ndim == 0:
        bounds = np.repeat(bounds, 2)
    if bounds.shape != (2,) or not np.isfinite(bounds).all():
        raise ValueError("window must be a finite number or pair of numbers.")

    before, after = np.abs(nap.TsIndex.format_timestamps(bounds, time_unit))
    if before + after == 0:
        raise ValueError("window must have positive duration.")

    if epochs is None:
        epochs = data.time_support

    event_times = events.restrict(epochs).t
    trial_bounds = np.column_stack((event_times - before, event_times + after))
    metadata = {"events": event_times}

    if isinstance(data, nap.Ts):
        data = nap.TsGroup({0: data}, time_support=data.time_support)

    if isinstance(data, nap.TsGroup):
        return nap.TsTrials(
            data,
            trial_bounds,
            align_to="events",
            metadata=metadata,
        )

    if sample_period is None:
        raise ValueError("Specify sample_period for continuous data.")

    return nap.TsdTrials(
        data,
        trial_bounds,
        sample_period=sample_period,
        align_to="events",
        metadata=metadata,
    )
