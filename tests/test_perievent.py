"""Tests for the perievent module."""

from typing import Any

import numpy as np
import pytest

import pynapple as nap

# =============================================================================
# compute_event_triggered_average
# =============================================================================


class TestComputeEventTriggeredAverage:
    def test_tsd_single_event_train(self) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        events = nap.Ts(t=[1.0, 3.0, 5.0, 7.0])

        eta = nap.compute_event_triggered_average(
            feature, events, binsize=0.1, window=0.5
        )

        assert isinstance(eta, nap.TsdFrame)
        assert eta.shape[1] == 1
        np.testing.assert_array_almost_equal(
            eta.index.values,
            np.round(np.arange(-0.5, 0.6, 0.1), 9),
            decimal=5,
        )

    def test_tsd_tsgroup_events(self) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        spikes = nap.TsGroup(
            {0: nap.Ts(t=[1.0, 3.0, 5.0]), 1: nap.Ts(t=[2.0, 4.0, 6.0])}
        )

        eta = nap.compute_event_triggered_average(
            feature, spikes, binsize=0.1, window=0.5
        )

        assert isinstance(eta, nap.TsdFrame)
        assert eta.shape[1] == 2
        assert list(eta.columns) == [0, 1]

    @pytest.mark.parametrize("time_units, scale", [("s", 1.0), ("ms", 1_000.0)])
    def test_intervalset_events_use_interval_starts(
        self, time_units: str, scale: float
    ) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        intervals = nap.IntervalSet(
            start=np.array([1.0, 3.0, 5.0]) * scale,
            end=np.array([1.2, 3.8, 5.4]) * scale,
            time_units=time_units,
        )

        actual = nap.compute_event_triggered_average(
            feature, intervals, binsize=0.1, window=0.5
        )
        expected = nap.compute_event_triggered_average(
            feature, nap.Ts(intervals.start), binsize=0.1, window=0.5
        )

        np.testing.assert_array_equal(actual.index.values, expected.index.values)
        np.testing.assert_array_equal(actual.values, expected.values)

    def test_intervalset_events_with_epochs(self) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        intervals = nap.IntervalSet(
            start=[1.0, 3.0, 5.0, 7.0],
            end=[1.2, 3.4, 5.6, 7.8],
        )
        epochs = nap.IntervalSet(start=[0.0, 6.0], end=[2.0, 9.0])

        actual = nap.compute_event_triggered_average(
            feature, intervals, binsize=0.1, window=0.5, epochs=epochs
        )
        expected = nap.compute_event_triggered_average(
            feature,
            nap.Ts(intervals.start),
            binsize=0.1,
            window=0.5,
            epochs=epochs,
        )

        np.testing.assert_array_equal(actual.index.values, expected.index.values)
        np.testing.assert_array_equal(actual.values, expected.values)

    def test_tsdframe_returns_tsdtensor(self) -> None:
        times = np.arange(0, 10, 0.1)
        features = nap.TsdFrame(
            t=times,
            d=np.column_stack([np.sin(times), np.cos(times)]),
            columns=["sin", "cos"],
        )
        events = nap.Ts(t=[1.0, 3.0, 5.0, 7.0])

        eta = nap.compute_event_triggered_average(
            features, events, binsize=0.1, window=0.5
        )

        assert isinstance(eta, nap.TsdTensor)
        assert eta.shape == (11, 1, 2)

    def test_asymmetric_window(self) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        events = nap.Ts(t=[2.0, 5.0, 8.0])

        eta = nap.compute_event_triggered_average(
            feature, events, binsize=0.1, window=(-0.3, 0.5)
        )

        assert isinstance(eta, nap.TsdFrame)
        assert eta.shape[0] == 9

    def test_with_epochs(self) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        events = nap.Ts(t=[1.0, 3.0, 5.0, 7.0])
        epochs = nap.IntervalSet(start=[0, 5], end=[4, 9])

        eta_full = nap.compute_event_triggered_average(
            feature, events, binsize=0.1, window=0.5
        )
        eta_ep = nap.compute_event_triggered_average(
            feature, events, binsize=0.1, window=0.5, epochs=epochs
        )

        assert isinstance(eta_ep, nap.TsdFrame)
        assert not np.allclose(eta_full.values, eta_ep.values)

    def test_time_units(self) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        events = nap.Ts(t=[1.0, 3.0, 5.0, 7.0])

        eta_s = nap.compute_event_triggered_average(
            feature, events, binsize=0.1, window=0.5, time_unit="s"
        )
        eta_ms = nap.compute_event_triggered_average(
            feature, events, binsize=100.0, window=500.0, time_unit="ms"
        )

        np.testing.assert_array_almost_equal(eta_s.index.values, eta_ms.index.values)
        np.testing.assert_array_almost_equal(eta_s.values, eta_ms.values)

    def test_irregular_sampling_raises(self) -> None:
        feature = nap.Tsd(
            t=[0.0, 0.1, 0.3, 0.6, 1.0, 1.5, 2.1],
            d=np.arange(7),
        )

        with pytest.raises(RuntimeError, match="regularly sampled"):
            nap.compute_event_triggered_average(
                feature,
                nap.Ts(t=[1.0]),
                binsize=0.1,
                window=0.3,
            )

    @pytest.mark.parametrize("bad_unit", ["x", "MS", "", 1, 0.5, None, ["s"], ("ms",)])
    def test_invalid_time_unit(self, bad_unit: Any) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        events = nap.Ts(t=[1.0, 3.0])

        with pytest.raises((RuntimeError, TypeError)):
            nap.compute_event_triggered_average(
                feature,
                events,
                binsize=0.1,
                window=0.5,
                time_unit=bad_unit,
            )

    @pytest.mark.parametrize(
        "bad_window",
        [
            (0.1, 0.2, 0.3),
            (0.1,),
            (0.1, "0.2"),
            ("0.1", 0.2),
            ("0.1", "0.2"),
            {0: 0.1},
            "0.5",
        ],
    )
    def test_invalid_window_format(self, bad_window: Any) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        events = nap.Ts(t=[1.0, 3.0])

        with pytest.raises((RuntimeError, TypeError)):
            nap.compute_event_triggered_average(
                feature, events, binsize=0.1, window=bad_window
            )

    @pytest.mark.parametrize(
        "bad_data",
        [
            np.arange(10),
            {"t": np.arange(10)},
            42,
            "data",
            (0, 1, 2),
            nap.Ts(t=[1.0, 2.0, 3.0]),
        ],
    )
    def test_invalid_data_type(self, bad_data: Any) -> None:
        events = nap.Ts(t=[1.0, 3.0])

        with pytest.raises(TypeError, match="data should be a continuous time series"):
            nap.compute_event_triggered_average(
                bad_data, events, binsize=0.1, window=0.5
            )

    @pytest.mark.parametrize(
        "bad_events",
        [
            np.array([1.0, 2.0, 3.0]),
            {"t": np.array([1.0, 2.0])},
            42,
            "events",
            (1.0, 2.0),
        ],
    )
    def test_invalid_events_type(self, bad_events: Any) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))

        with pytest.raises(
            TypeError,
            match="events should be a time series object or an IntervalSet",
        ):
            nap.compute_event_triggered_average(
                feature, bad_events, binsize=0.1, window=0.5
            )


# =============================================================================
# compute_spike_triggered_average
# =============================================================================


class TestComputeSpikeTriggeredAverage:
    def test_is_alias(self) -> None:
        times = np.arange(0, 10, 0.1)
        feature = nap.Tsd(t=times, d=np.sin(times))
        spikes = nap.Ts(t=[1.0, 3.0, 5.0, 7.0])

        eta = nap.compute_event_triggered_average(
            feature, spikes, binsize=0.1, window=0.5
        )
        sta = nap.compute_spike_triggered_average(
            feature, spikes, binsize=0.1, window=0.5
        )

        np.testing.assert_array_equal(eta.index.values, sta.index.values)
        np.testing.assert_array_equal(eta.values, sta.values)


# =============================================================================
# compute_perievent
# =============================================================================


@pytest.fixture
def perievent_data() -> nap.Ts:
    return nap.Ts(t=np.arange(100.0))


@pytest.fixture
def perievent_events() -> nap.Ts:
    return nap.Ts(t=[20.0, 60.0])


@pytest.fixture(params=[(), (2,), (2, 3)])
def continuous_data(
    request: pytest.FixtureRequest,
) -> nap.Tsd | nap.TsdFrame | nap.TsdTensor:
    time = np.arange(100.0)
    shape = request.param
    offsets = np.arange(int(np.prod(shape))).reshape(shape)
    values = time.reshape((-1,) + (1,) * len(shape)) + offsets

    if not shape:
        return nap.Tsd(t=time, d=values)
    if len(shape) == 1:
        return nap.TsdFrame(
            t=time,
            d=values,
            columns=["x", "y"],
            metadata={"region": ["ca1", "ca3"]},
        )
    return nap.TsdTensor(t=time, d=values)


def assert_event_trials(
    result: nap.TsTrials | nap.TsdTrials,
    events: np.ndarray | list[float],
    before: float,
    after: float,
) -> None:
    """Check event metadata, alignment, and trial windows."""
    events = np.asarray(events, dtype=float)

    assert result.alignment == "events"
    assert result.metadata_columns == ["events"]
    np.testing.assert_array_equal(result.trial_ids, np.arange(len(events)))
    np.testing.assert_array_equal(result.get_info("events"), events)
    np.testing.assert_allclose(result.start, events - before)
    np.testing.assert_allclose(result.end, events + after)
    np.testing.assert_allclose(
        result.window_starts,
        np.full(len(events), -before),
    )
    np.testing.assert_allclose(
        result.window_ends,
        np.full(len(events), after),
    )
    np.testing.assert_allclose(
        result.durations,
        np.full(len(events), before + after),
    )


class TestComputePerieventValidation:
    @pytest.mark.parametrize(
        "bad_data",
        [
            None,
            42,
            "data",
            np.arange(10),
            {"t": np.arange(10)},
            nap.IntervalSet(0, 10),
        ],
    )
    def test_invalid_data(
        self,
        bad_data: Any,
        perievent_events: nap.Ts,
    ) -> None:
        with pytest.raises(TypeError, match="data must be a time series"):
            nap.compute_perievent(
                bad_data,
                perievent_events,
                window=1.0,
            )

    @pytest.mark.parametrize(
        "bad_events",
        [
            None,
            42,
            "events",
            np.array([20.0, 60.0]),
            {"t": [20.0, 60.0]},
            nap.IntervalSet(20, 60),
            nap.TsGroup({0: nap.Ts(t=[20.0, 60.0])}),
        ],
    )
    def test_invalid_events(
        self,
        bad_events: Any,
        perievent_data: nap.Ts,
    ) -> None:
        with pytest.raises(TypeError, match="events must be a time series"):
            nap.compute_perievent(
                perievent_data,
                bad_events,
                window=1.0,
            )

    @pytest.mark.parametrize(
        "bad_unit",
        ["a", "S", "", 1, None, ["s"], ("ms",)],
    )
    def test_invalid_time_unit(
        self,
        bad_unit: Any,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
    ) -> None:
        with pytest.raises(ValueError, match="time_unit must be"):
            nap.compute_perievent(
                perievent_data,
                perievent_events,
                window=1.0,
                time_unit=bad_unit,
            )

    @pytest.mark.parametrize(
        "bad_window",
        [
            (),
            (1,),
            (1, 2, 3),
            [[1, 2]],
            [[1], [2]],
            np.nan,
            np.inf,
            (1, np.nan),
            (np.inf, 1),
            None,
        ],
    )
    def test_invalid_window(
        self,
        bad_window: Any,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
    ) -> None:
        with pytest.raises(ValueError, match="window must be a finite number"):
            nap.compute_perievent(
                perievent_data,
                perievent_events,
                window=bad_window,
            )

    @pytest.mark.parametrize(
        "bad_window",
        ["invalid", (1, "invalid"), {0: 1}],
    )
    def test_nonconvertible_window(
        self,
        bad_window: Any,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
    ) -> None:
        with pytest.raises((TypeError, ValueError)):
            nap.compute_perievent(
                perievent_data,
                perievent_events,
                window=bad_window,
            )

    @pytest.mark.parametrize("window", [0, 0.0, (0, 0)])
    def test_zero_duration_window(
        self,
        window: Any,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
    ) -> None:
        with pytest.raises(ValueError, match="positive duration"):
            nap.compute_perievent(
                perievent_data,
                perievent_events,
                window=window,
            )

    def test_group_requires_timestamp_members(
        self,
        perievent_events: nap.Ts,
    ) -> None:
        source = nap.TsGroup({0: nap.Tsd(t=np.arange(100.0), d=np.ones(100))})

        with pytest.raises(TypeError, match="containing Ts entries"):
            nap.compute_perievent(source, perievent_events, window=1.0)

    def test_continuous_requires_sample_period(
        self,
        continuous_data: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
        perievent_events: nap.Ts,
    ) -> None:
        with pytest.raises(ValueError, match="Specify sample_period"):
            nap.compute_perievent(
                continuous_data,
                perievent_events,
                window=1.0,
            )

    @pytest.mark.parametrize("sample_period", [0, -1, np.nan, np.inf])
    def test_invalid_sample_period(
        self,
        sample_period: float,
        perievent_events: nap.Ts,
    ) -> None:
        source = nap.Tsd(t=np.arange(100.0), d=np.arange(100.0))

        with pytest.raises(ValueError, match="finite and positive"):
            nap.compute_perievent(
                source,
                perievent_events,
                window=1.0,
                sample_period=sample_period,
            )


class TestComputePerieventTsTrials:
    @pytest.mark.parametrize(
        "event_type, shape",
        [
            (nap.Ts, None),
            (nap.Tsd, (2,)),
            (nap.TsdFrame, (2, 2)),
            (nap.TsdTensor, (2, 2, 3)),
        ],
    )
    def test_supported_event_types(
        self,
        event_type: type,
        shape: tuple[int, ...] | None,
        perievent_data: nap.Ts,
    ) -> None:
        kwargs = {} if shape is None else {"d": np.full(shape, 999)}
        events = event_type(t=[20.0, 60.0], **kwargs)

        result = nap.compute_perievent(
            perievent_data,
            events,
            window=1.0,
        )

        assert isinstance(result, nap.TsTrials)
        assert result.shape == (2, 1)
        assert_event_trials(result, [20.0, 60.0], 1.0, 1.0)

        for trial_id in result.trial_ids:
            np.testing.assert_array_equal(
                result[trial_id, 0].t,
                [-1.0, 0.0, 1.0],
            )

    @pytest.mark.parametrize(
        "window, before, after",
        [
            (2.0, 2.0, 2.0),
            (-2.0, 2.0, 2.0),
            ((-1.0, 2.0), 1.0, 2.0),
            ((1.0, 2.0), 1.0, 2.0),
            ((0.0, 2.0), 0.0, 2.0),
            ((1.0, 0.0), 1.0, 0.0),
        ],
    )
    @pytest.mark.parametrize(
        "time_unit, scale",
        [("s", 1.0), ("ms", 1_000.0), ("us", 1_000_000.0)],
    )
    def test_window_conversion(
        self,
        window: float | tuple[float, float],
        before: float,
        after: float,
        time_unit: str,
        scale: float,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
    ) -> None:
        result = nap.compute_perievent(
            perievent_data,
            perievent_events,
            window=np.asarray(window) * scale,
            time_unit=time_unit,
        )

        assert_event_trials(result, perievent_events.t, before, after)
        for trial_id in result.trial_ids:
            np.testing.assert_array_equal(
                result[trial_id, 0].t,
                np.arange(-before, after + 1),
            )

    def test_ts_wrapped_as_unit_zero(
        self,
        perievent_events: nap.Ts,
    ) -> None:
        support = nap.IntervalSet(start=[0, 50], end=[30, 100])
        source = nap.Ts(t=[10.0, 20.0, 60.0], time_support=support)

        result = nap.compute_perievent(
            source,
            perievent_events,
            window=1.0,
            sample_period=-1,
        )

        np.testing.assert_array_equal(result.unit_keys, [0])
        np.testing.assert_array_equal(result._source[0].t, source.t)
        np.testing.assert_array_equal(
            result._source.time_support.values,
            support.values,
        )

    def test_group_is_retained(
        self,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
    ) -> None:
        source = nap.TsGroup(
            {
                3: perievent_data,
                12: nap.Ts(
                    t=[],
                    time_support=perievent_data.time_support,
                ),
            },
            time_support=perievent_data.time_support,
            metadata={"region": ["ca1", "ca3"]},
        )

        result = nap.compute_perievent(
            source,
            perievent_events,
            window=1.0,
        )

        assert result._source is source
        assert result.shape == (2, 2)
        np.testing.assert_array_equal(result.unit_keys, [3, 12])
        np.testing.assert_array_equal(
            result.unit_metadata["region"],
            ["ca1", "ca3"],
        )
        assert "rate" not in result.unit_metadata.columns
        assert result[0, 12].t.size == 0

    def test_overlapping_trials(self, perievent_data: nap.Ts) -> None:
        events = nap.Ts(t=[20.0, 21.0])

        result = nap.compute_perievent(
            perievent_data,
            events,
            window=(-1.0, 2.0),
        )

        assert result.shape == (2, 1)
        assert_event_trials(result, events.t, 1.0, 2.0)
        for trial_id in result.trial_ids:
            np.testing.assert_array_equal(
                result[trial_id, 0].t,
                [-1.0, 0.0, 1.0, 2.0],
            )

    def test_empty_group(self, perievent_events: nap.Ts) -> None:
        source = nap.TsGroup({}, time_support=nap.IntervalSet(0, 99))

        result = nap.compute_perievent(
            source,
            perievent_events,
            window=1.0,
        )

        assert result.shape == (2, 0)
        assert result.t.shape == (0,)
        assert result.d.shape == (0, 2)


class TestComputePerieventTsdTrials:
    @pytest.mark.parametrize(
        "window, sample_period, expected_times",
        [
            (1.0, 1.0, [-1.0, 0.0, 1.0]),
            (1.0, 0.5, [-1.0, -0.5, 0.0, 0.5, 1.0]),
            ((-1.0, 2.0), 1.0, [-1.0, 0.0, 1.0, 2.0]),
            ((0.0, 1.0), 0.5, [0.0, 0.5, 1.0]),
            ((-1.0, 0.0), 0.5, [-1.0, -0.5, 0.0]),
            ((-0.1, 0.1), 1.0, [0.0]),
        ],
    )
    def test_shape_and_values(
        self,
        continuous_data: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
        perievent_events: nap.Ts,
        window: float | tuple[float, float],
        sample_period: float,
        expected_times: list[float],
    ) -> None:
        result = nap.compute_perievent(
            continuous_data,
            perievent_events,
            window=window,
            sample_period=sample_period,
        )

        trailing_shape = continuous_data.shape[1:]
        expected_shape = (2, len(expected_times), *trailing_shape)
        times = np.asarray(expected_times)
        absolute_times = perievent_events.t[:, None] + times
        expected = (
            absolute_times.reshape((2, len(times)) + (1,) * len(trailing_shape))
            + continuous_data.d[0]
        )

        assert isinstance(result, nap.TsdTrials)
        assert result.shape == expected_shape
        assert result.valid.shape == expected_shape[:2]
        assert result.valid.all()
        assert result.sample_period == sample_period
        assert result.bin_size is None
        assert result.data_kind == "continuous"
        np.testing.assert_allclose(result.t, times)
        np.testing.assert_allclose(result.d, expected)

        durations = np.abs(np.asarray(window))
        before, after = np.repeat(durations, 2) if durations.ndim == 0 else durations
        assert_event_trials(result, perievent_events.t, before, after)

    @pytest.mark.parametrize(
        "time_unit, scale",
        [("s", 1.0), ("ms", 1_000.0), ("us", 1_000_000.0)],
    )
    def test_sample_period_is_always_seconds(
        self,
        continuous_data: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
        perievent_events: nap.Ts,
        time_unit: str,
        scale: float,
    ) -> None:
        result = nap.compute_perievent(
            continuous_data,
            perievent_events,
            window=scale,
            time_unit=time_unit,
            sample_period=0.5,
        )

        assert result.sample_period == 0.5
        np.testing.assert_array_equal(
            result.t,
            [-1.0, -0.5, 0.0, 0.5, 1.0],
        )
        assert_event_trials(result, perievent_events.t, 1.0, 1.0)

    def test_frame_metadata(self, perievent_events: nap.Ts) -> None:
        source = nap.TsdFrame(
            t=np.arange(100.0),
            d=np.zeros((100, 2)),
            columns=["x", "y"],
            metadata={"region": ["ca1", "ca3"]},
        )

        result = nap.compute_perievent(
            source,
            perievent_events,
            window=1.0,
            sample_period=0.5,
        )

        assert result.columns.equals(source.columns)
        np.testing.assert_array_equal(
            result.feature_metadata["region"],
            ["ca1", "ca3"],
        )

        source.set_info(region=["changed", "changed"])
        np.testing.assert_array_equal(
            result.feature_metadata["region"],
            ["ca1", "ca3"],
        )

    def test_overlapping_trials(
        self,
        continuous_data: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
    ) -> None:
        events = nap.Ts(t=[20.0, 21.0])

        result = nap.compute_perievent(
            continuous_data,
            events,
            window=(-1.0, 2.0),
            sample_period=0.5,
        )

        assert_event_trials(result, events.t, 1.0, 2.0)
        assert result.shape == (2, 7, *continuous_data.shape[1:])
        assert result.valid.all()
        np.testing.assert_allclose(
            result.d[0, 2:],
            result.d[1, :-2],
        )

    def test_source_support_gaps(self) -> None:
        source = nap.Tsd(
            t=[0.0, 1.0, 3.0, 4.0],
            d=[0.0, 1.0, 3.0, 4.0],
            time_support=nap.IntervalSet([0.0, 3.0], [1.0, 4.0]),
        )
        events = nap.Ts(
            t=[2.0],
            time_support=nap.IntervalSet(0.0, 4.0),
        )

        result = nap.compute_perievent(
            source,
            events,
            window=2.0,
            epochs=nap.IntervalSet(0.0, 4.0),
            sample_period=0.5,
        )

        expected_valid = np.abs(result.t) >= 1.0
        np.testing.assert_array_equal(result.valid[0], expected_valid)
        np.testing.assert_allclose(
            result.d[0, expected_valid],
            2.0 + result.t[expected_valid],
        )
        assert np.isnan(result.d[0, ~expected_valid]).all()


class TestComputePerieventEpochs:
    @pytest.mark.parametrize("continuous", [False, True])
    @pytest.mark.parametrize(
        "epochs, expected_events",
        [
            (None, [20.0, 60.0]),
            (nap.IntervalSet(10, 30), [20.0]),
            (nap.IntervalSet(50, 70), [60.0]),
            (nap.IntervalSet(110, 130), [120.0]),
            (nap.IntervalSet(200, 300), []),
        ],
    )
    def test_event_selection(
        self,
        continuous: bool,
        epochs: nap.IntervalSet | None,
        expected_events: list[float],
    ) -> None:
        time = np.arange(100.0)
        source = nap.Tsd(t=time, d=time) if continuous else nap.Ts(t=time)
        events = nap.Ts(t=[-10.0, 20.0, 60.0, 120.0])

        result = nap.compute_perievent(
            source,
            events,
            window=1.0,
            epochs=epochs,
            sample_period=0.5 if continuous else None,
        )

        assert_event_trials(result, expected_events, 1.0, 1.0)

        if continuous:
            n_samples = 5 if expected_events else 0
            assert result.shape == (len(expected_events), n_samples)

            if expected_events == [120.0]:
                assert not result.valid.any()
                assert np.isnan(result.d).all()
        else:
            assert result.shape == (len(expected_events), 1)

            if not expected_events or expected_events == [120.0]:
                assert result.t.size == 0
                assert result.d.shape == (0, 2)

    @pytest.mark.parametrize("continuous", [False, True])
    def test_epochs_restrict_events_not_source(
        self,
        continuous: bool,
    ) -> None:
        time = np.arange(100.0)
        source = nap.Tsd(t=time, d=time) if continuous else nap.Ts(t=time)
        events = nap.Ts(t=[20.0, 60.0])

        result = nap.compute_perievent(
            source,
            events,
            window=2.0,
            epochs=nap.IntervalSet(20, 21),
            sample_period=1.0 if continuous else None,
        )

        assert_event_trials(result, [20.0], 2.0, 2.0)

        if continuous:
            np.testing.assert_array_equal(
                result.d,
                [[18.0, 19.0, 20.0, 21.0, 22.0]],
            )
        else:
            np.testing.assert_array_equal(
                result[0, 0].t,
                [-2.0, -1.0, 0.0, 1.0, 2.0],
            )

    def test_empty_continuous_selection_preserves_dimensions(
        self,
        continuous_data: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
        perievent_events: nap.Ts,
    ) -> None:
        result = nap.compute_perievent(
            continuous_data,
            perievent_events,
            window=1.0,
            epochs=nap.IntervalSet(200, 300),
            sample_period=0.5,
        )

        assert result.shape == (0, 0, *continuous_data.shape[1:])
        assert result.valid.shape == (0, 0)
        assert_event_trials(result, [], 1.0, 1.0)
