"""Tests for the perievent module."""

from importlib import import_module
from typing import Any
from unittest.mock import MagicMock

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


@pytest.fixture
def trial_constructors(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MagicMock, MagicMock, MagicMock]:
    module = import_module("pynapple.process.perievent")

    def make_table(bounds: np.ndarray) -> MagicMock:
        table = MagicMock()
        table.index = np.arange(len(bounds))
        return table

    table_constructor = MagicMock(side_effect=make_table)
    ts_constructor = MagicMock()
    tsd_constructor = MagicMock()

    monkeypatch.setattr(module, "_TrialTable", table_constructor)
    monkeypatch.setattr(module.nap, "TsTrials", ts_constructor)
    monkeypatch.setattr(module.nap, "TsdTrials", tsd_constructor)

    return table_constructor, ts_constructor, tsd_constructor


class TestComputePerieventValidation:
    @pytest.mark.parametrize(
        "bad_data",
        [
            None,
            42,
            "data",
            np.arange(10),
            {"t": np.arange(10)},
            (0, 1, 2),
            nap.IntervalSet(0, 10),
        ],
    )
    def test_invalid_data(self, bad_data: Any, perievent_events: nap.Ts) -> None:
        with pytest.raises(TypeError, match="data must be a time series or TsGroup"):
            nap.compute_perievent(bad_data, perievent_events, window=1.0)

    @pytest.mark.parametrize(
        "bad_events",
        [
            None,
            42,
            "events",
            np.array([20.0, 60.0]),
            {"t": [20.0, 60.0]},
            (20.0, 60.0),
            nap.IntervalSet(20, 60),
            nap.TsGroup({0: nap.Ts(t=[20.0, 60.0])}),
        ],
    )
    def test_invalid_events(self, bad_events: Any, perievent_data: nap.Ts) -> None:
        with pytest.raises(TypeError, match="events must be a time series"):
            nap.compute_perievent(perievent_data, bad_events, window=1.0)

    @pytest.mark.parametrize("bad_unit", ["a", "S", "", 1, 1.0, None, ["s"], ("ms",)])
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
            -np.inf,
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
            nap.compute_perievent(perievent_data, perievent_events, window=bad_window)

    @pytest.mark.parametrize("bad_window", ["invalid", (1, "invalid"), {0: 1}])
    def test_nonconvertible_window(
        self,
        bad_window: Any,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
    ) -> None:
        with pytest.raises((TypeError, ValueError)):
            nap.compute_perievent(perievent_data, perievent_events, window=bad_window)

    @pytest.mark.parametrize("window", [0, 0.0, (0, 0)])
    def test_zero_duration_window(
        self,
        window: Any,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
    ) -> None:
        with pytest.raises(ValueError, match="window must have positive duration"):
            nap.compute_perievent(perievent_data, perievent_events, window=window)

    @pytest.mark.parametrize(
        "data_type, shape",
        [
            (nap.Tsd, (100,)),
            (nap.TsdFrame, (100, 2)),
            (nap.TsdTensor, (100, 2, 3)),
        ],
    )
    def test_continuous_requires_sample_period(
        self,
        data_type: type,
        shape: tuple[int, ...],
        perievent_events: nap.Ts,
    ) -> None:
        data = data_type(t=np.arange(100.0), d=np.zeros(shape))

        with pytest.raises(ValueError, match="Specify sample_period"):
            nap.compute_perievent(data, perievent_events, window=1.0)


class TestComputePerieventInputs:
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
        kwargs = {} if shape is None else {"d": np.zeros(shape)}
        events = event_type(t=[20.0, 60.0], **kwargs)

        result = nap.compute_perievent(perievent_data, events, window=1.0)

        assert isinstance(result, nap.TsTrials)
        assert result.shape == (2, 1)
        np.testing.assert_array_equal(result.trials["events"], [20.0, 60.0])

    @pytest.mark.parametrize(
        "window",
        [
            1.0,
            -1.0,
            (-1.0, 2.0),
            (1.0, 2.0),
            (0.0, 1.0),
            (1.0, 0.0),
            [1.0, 2.0],
            np.array([1.0, 2.0]),
        ],
    )
    def test_supported_windows(
        self,
        window: Any,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
    ) -> None:
        result = nap.compute_perievent(perievent_data, perievent_events, window=window)

        assert isinstance(result, nap.TsTrials)


class TestComputePerieventTrialConstruction:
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
    def test_window_conversion_and_constructor_arguments(
        self,
        window: float | tuple[float, float],
        before: float,
        after: float,
        time_unit: str,
        scale: float,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
        trial_constructors: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        table_constructor, ts_constructor, tsd_constructor = trial_constructors

        result = nap.compute_perievent(
            perievent_data,
            perievent_events,
            window=np.asarray(window) * scale,
            time_unit=time_unit,
        )

        table_constructor.assert_called_once()
        bounds = table_constructor.call_args.args[0]
        expected = np.column_stack(
            (perievent_events.t - before, perievent_events.t + after)
        )
        np.testing.assert_allclose(bounds, expected)

        ts_constructor.assert_called_once()
        table = ts_constructor.call_args.args[1]
        table.set_info.assert_called_once()
        np.testing.assert_array_equal(
            table.set_info.call_args.kwargs["events"],
            perievent_events.t,
        )
        assert ts_constructor.call_args.kwargs == {"align_to": "events"}
        assert result is ts_constructor.return_value
        tsd_constructor.assert_not_called()

    @pytest.mark.parametrize("continuous", [False, True])
    @pytest.mark.parametrize(
        "time_unit, scale",
        [("s", 1.0), ("ms", 1_000.0), ("us", 1_000_000.0)],
    )
    def test_overlapping_trials_and_event_alignment(
        self,
        continuous: bool,
        time_unit: str,
        scale: float,
    ) -> None:
        times = np.arange(100.0)
        data = nap.Tsd(t=times, d=times) if continuous else nap.Ts(t=times)
        events = nap.Ts(t=[20.0, 21.0])

        result = nap.compute_perievent(
            data,
            events,
            window=(-scale, 2 * scale),
            time_unit=time_unit,
            sample_period=0.5 if continuous else None,
        )

        assert len(result) == 2
        assert result.alignment == "events"
        np.testing.assert_array_equal(result.trial_ids, [0, 1])
        np.testing.assert_array_equal(
            result.trials.values, [[19.0, 22.0], [20.0, 23.0]]
        )
        np.testing.assert_array_equal(result.trials["events"], events.t)
        np.testing.assert_allclose(result.window_starts, [-1.0, -1.0])
        np.testing.assert_allclose(result.window_ends, [2.0, 2.0])

        if continuous:
            expected_times = np.arange(-1.0, 2.5, 0.5)
            assert result.shape == (2, 7)
            assert result.sample_period == 0.5
            np.testing.assert_allclose(result.t, expected_times)
            np.testing.assert_allclose(result.d, events.t[:, None] + expected_times)
        else:
            assert result.shape == (2, 1)
            for trial_id in result.trial_ids:
                np.testing.assert_allclose(result[trial_id, 0].t, [-1.0, 0.0, 1.0, 2.0])


class TestComputePerieventEpochs:
    @pytest.mark.parametrize(
        "epochs, expected_events",
        [
            (None, [20.0, 60.0]),
            (nap.IntervalSet(10, 30), [20.0]),
            (nap.IntervalSet(110, 130), [120.0]),
            (nap.IntervalSet(200, 300), []),
        ],
    )
    def test_event_selection(
        self,
        epochs: nap.IntervalSet | None,
        expected_events: list[float],
        perievent_data: nap.Ts,
        trial_constructors: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        table_constructor, ts_constructor, _ = trial_constructors
        events = nap.Ts(t=[-10.0, 20.0, 60.0, 120.0])

        nap.compute_perievent(perievent_data, events, window=1.0, epochs=epochs)

        selected = np.asarray(expected_events)
        bounds = table_constructor.call_args.args[0]
        np.testing.assert_array_equal(
            bounds,
            np.column_stack((selected - 1.0, selected + 1.0)),
        )

        table = ts_constructor.call_args.args[1]
        np.testing.assert_array_equal(
            table.set_info.call_args.kwargs["events"], selected
        )

    @pytest.mark.parametrize("continuous", [False, True])
    def test_epochs_restrict_events_not_source(self, continuous: bool) -> None:
        times = np.arange(100.0)
        data = nap.Tsd(t=times, d=times) if continuous else nap.Ts(t=times)
        events = nap.Ts(t=[20.0, 60.0])
        epochs = nap.IntervalSet(20, 21)

        result = nap.compute_perievent(
            data,
            events,
            window=2.0,
            epochs=epochs,
            sample_period=1.0 if continuous else None,
        )

        np.testing.assert_array_equal(result.trials["events"], [20.0])

        if continuous:
            assert result.shape == (1, 5)
            np.testing.assert_array_equal(result.d, [[18.0, 19.0, 20.0, 21.0, 22.0]])
        else:
            assert result.shape == (1, 1)
            np.testing.assert_array_equal(result[0, 0].t, [-2.0, -1.0, 0.0, 1.0, 2.0])


class TestComputePerieventDiscrete:
    def test_ts_wrapped_as_unit_zero(
        self,
        perievent_events: nap.Ts,
        trial_constructors: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        _, ts_constructor, _ = trial_constructors
        support = nap.IntervalSet(start=[0, 50], end=[30, 100])
        data = nap.Ts(t=[10.0, 20.0, 60.0], time_support=support)

        nap.compute_perievent(data, perievent_events, window=1.0)

        group = ts_constructor.call_args.args[0]
        assert isinstance(group, nap.TsGroup)
        assert list(group.keys()) == [0]
        np.testing.assert_array_equal(group[0].t, data.t)
        np.testing.assert_array_equal(group.time_support.values, support.values)

    def test_tsgroup_forwarded_unchanged(
        self,
        perievent_data: nap.Ts,
        perievent_events: nap.Ts,
        trial_constructors: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        _, ts_constructor, _ = trial_constructors
        group = nap.TsGroup({3: perievent_data, 12: perievent_data})

        nap.compute_perievent(group, perievent_events, window=1.0)

        assert ts_constructor.call_args.args[0] is group

    @pytest.mark.parametrize("as_group", [False, True])
    @pytest.mark.parametrize(
        "epochs, expected_events",
        [
            (None, [20.0, 60.0]),
            (nap.IntervalSet(10, 30), [20.0]),
            (nap.IntervalSet(110, 130), []),
        ],
    )
    def test_discrete_shape(
        self,
        as_group: bool,
        epochs: nap.IntervalSet | None,
        expected_events: list[float],
    ) -> None:
        support = nap.IntervalSet(0, 99)
        source = nap.Ts(t=np.arange(100.0), time_support=support)
        events = nap.Ts(t=[-10.0, 20.0, 60.0, 150.0])

        if as_group:
            data = nap.TsGroup(
                {
                    3: source,
                    12: nap.Ts(t=[], time_support=support),
                    100: source,
                },
                time_support=support,
            )
            expected_keys = [3, 12, 100]
        else:
            data = source
            expected_keys = [0]

        result = nap.compute_perievent(data, events, window=1.0, epochs=epochs)

        assert isinstance(result, nap.TsTrials)
        assert result.shape == (len(expected_events), len(expected_keys))
        assert len(result) == len(expected_events)
        np.testing.assert_array_equal(result.unit_keys, expected_keys)
        np.testing.assert_array_equal(result.trials["events"], expected_events)

        if not expected_events:
            assert result.t.shape == (0,)
            assert result.d.shape == (0, 2)

    def test_empty_group_shape(self) -> None:
        data = nap.TsGroup({}, time_support=nap.IntervalSet(0, 99))
        events = nap.Ts(t=[20.0, 60.0])

        result = nap.compute_perievent(data, events, window=1.0)

        assert isinstance(result, nap.TsTrials)
        assert result.shape == (2, 0)
        assert result.t.shape == (0,)
        assert result.d.shape == (0, 2)


class TestComputePerieventContinuous:
    @pytest.mark.parametrize(
        "data_type, shape",
        [
            (nap.Tsd, (100,)),
            (nap.TsdFrame, (100, 2)),
            (nap.TsdTensor, (100, 2, 3)),
        ],
    )
    @pytest.mark.parametrize(
        "time_unit, scale",
        [("s", 1.0), ("ms", 1_000.0), ("us", 1_000_000.0)],
    )
    def test_continuous_arguments_forwarded(
        self,
        data_type: type,
        shape: tuple[int, ...],
        time_unit: str,
        scale: float,
        perievent_events: nap.Ts,
        trial_constructors: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        _, ts_constructor, tsd_constructor = trial_constructors
        data = data_type(t=np.arange(100.0), d=np.zeros(shape))

        result = nap.compute_perievent(
            data,
            perievent_events,
            window=scale,
            time_unit=time_unit,
            sample_period=0.5,
        )

        tsd_constructor.assert_called_once()
        assert tsd_constructor.call_args.args[0] is data
        assert tsd_constructor.call_args.kwargs == {
            "sample_period": 0.5,
            "align_to": "events",
        }
        assert result is tsd_constructor.return_value
        ts_constructor.assert_not_called()

    @pytest.mark.parametrize(
        "data_type, trailing_shape",
        [
            (nap.Tsd, ()),
            (nap.TsdFrame, (1,)),
            (nap.TsdFrame, (3,)),
            (nap.TsdTensor, (2, 3)),
        ],
    )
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
    @pytest.mark.parametrize(
        "epochs, expected_events",
        [
            (None, [20.0, 60.0]),
            (nap.IntervalSet(10, 30), [20.0]),
            (nap.IntervalSet(110, 130), []),
        ],
    )
    def test_continuous_shape(
        self,
        data_type: type,
        trailing_shape: tuple[int, ...],
        window: float | tuple[float, float],
        sample_period: float,
        expected_times: list[float],
        epochs: nap.IntervalSet | None,
        expected_events: list[float],
    ) -> None:
        data = data_type(
            t=np.arange(100.0),
            d=np.zeros((100, *trailing_shape)),
        )
        events = nap.Ts(t=[-10.0, 20.0, 60.0, 150.0])

        result = nap.compute_perievent(
            data,
            events,
            window=window,
            epochs=epochs,
            sample_period=sample_period,
        )

        times = expected_times if expected_events else []
        expected_shape = (
            len(expected_events),
            len(times),
            *trailing_shape,
        )

        assert isinstance(result, nap.TsdTrials)
        assert result.shape == expected_shape
        assert result.d.shape == expected_shape
        assert result.ndim == data.ndim + 1
        assert result.valid.shape == expected_shape[:2]
        assert len(result) == len(expected_events)
        assert result.sample_period == sample_period

        np.testing.assert_allclose(result.t, times)
        np.testing.assert_array_equal(result.trials["events"], expected_events)

    def test_frame_columns_preserved(self) -> None:
        data = nap.TsdFrame(
            t=np.arange(100.0),
            d=np.zeros((100, 3)),
            columns=["x", "y", "z"],
        )
        events = nap.Ts(t=[20.0, 60.0])

        result = nap.compute_perievent(data, events, window=1.0, sample_period=0.5)

        assert result.shape == (2, 5, 3)
        assert result.columns.equals(data.columns)
