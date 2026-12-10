"""Tests for trial-aligned timestamps and sampled data."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import signal

import pynapple as nap
from pynapple.core.trials import _accumulate_timestamps

# Fixtures and helpers


@pytest.fixture
def trial_bounds() -> np.ndarray:
    return np.array([[0.0, 2.0], [4.0, 5.5]])


@pytest.fixture
def trial_metadata() -> dict[str, list[Any]]:
    return {
        "condition": ["a", "b"],
        "cue": [0.5, 4.5],
    }


@pytest.fixture
def spike_source() -> nap.TsGroup:
    support = nap.IntervalSet(0.0, 6.0)
    return nap.TsGroup(
        {
            10: nap.Ts(
                t=[0.0, 0.5, 1.0, 2.0, 4.0, 4.5, 5.0, 6.0],
                time_support=support,
            ),
            20: nap.Ts(
                t=[0.25, 1.25, 4.25, 5.25],
                time_support=support,
            ),
        },
        time_support=support,
        metadata={"region": ["ca1", "ca3"]},
    )


@pytest.fixture
def ts_trials(
    spike_source: nap.TsGroup,
    trial_bounds: np.ndarray,
    trial_metadata: dict[str, list[Any]],
) -> nap.TsTrials:
    return nap.TsTrials(
        spike_source,
        trial_bounds,
        metadata=trial_metadata,
    )


@pytest.fixture(params=[(), (2,), (2, 3)])
def sampled_source(
    request: pytest.FixtureRequest,
) -> nap.Tsd | nap.TsdFrame | nap.TsdTensor:
    time = np.arange(13) / 2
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


@pytest.fixture
def tsd_trials(
    sampled_source: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
    trial_bounds: np.ndarray,
    trial_metadata: dict[str, list[Any]],
) -> nap.TsdTrials:
    return nap.TsdTrials(
        sampled_source,
        trial_bounds,
        sample_period=0.5,
        metadata=trial_metadata,
    )


@pytest.fixture(params=["timestamps", "sampled", "counts"])
def trial_data(
    request: pytest.FixtureRequest,
    ts_trials: nap.TsTrials,
    trial_bounds: np.ndarray,
    trial_metadata: dict[str, list[Any]],
) -> nap.TsTrials | nap.TsdTrials:
    if request.param == "timestamps":
        return ts_trials
    if request.param == "counts":
        return ts_trials.count(0.5)

    time = np.arange(13) / 2
    return nap.TsdTrials(
        nap.Tsd(t=time, d=time),
        trial_bounds,
        sample_period=0.5,
        metadata=trial_metadata,
    )


@pytest.fixture(params=["concatenated", "sorted"])
def lazy_source(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    spike_source: nap.TsGroup,
) -> Iterator[tuple[nap.TsGroup, Any]]:
    h5py = pytest.importorskip("h5py")

    with h5py.File(tmp_path / "spikes.h5", "w") as file:
        if request.param == "concatenated":
            members = spike_source.values()
            times = np.concatenate([member.t for member in members])
            stops = np.cumsum([len(member) for member in members])
            file.create_dataset("times", data=times)

            source = nap.TsGroup.from_concatenated_arrays(
                file["times"],
                stops,
                keys=spike_source.index,
                metadata={"region": ["ca1", "ca3"]},
            )
        else:
            events = spike_source.to_tsd()
            file.create_dataset("times", data=events.t)
            file.create_dataset("clusters", data=events.d.astype(np.int64))

            source = nap.TsGroup.from_sorted_arrays(
                file["times"],
                file["clusters"],
                keys=spike_source.index,
                metadata={"region": ["ca1", "ca3"]},
            )

        assert type(source) is not nap.TsGroup
        yield source, file


@pytest.fixture
def lazy_sampled_source(
    sampled_source: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Any, Any, list[Any]]]:
    h5py = pytest.importorskip("h5py")
    calls = []
    original = h5py.Dataset.__getitem__

    def tracked(dataset: Any, key: Any) -> Any:
        if dataset.name == "/values":
            calls.append(key)
        return original(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", tracked)

    with h5py.File(tmp_path / "sampled.h5", "w") as file:
        dataset = file.create_dataset("values", data=sampled_source.d)
        kwargs = {}
        if isinstance(sampled_source, nap.TsdFrame):
            kwargs = {
                "columns": sampled_source.columns,
                "metadata": sampled_source.metadata,
            }

        source = type(sampled_source)(
            t=sampled_source.t,
            d=dataset,
            time_support=sampled_source.time_support,
            load_array=False,
            **kwargs,
        )
        calls.clear()
        yield source, file, calls


@pytest.fixture
def lazy_tsd_trials(
    lazy_sampled_source: tuple[Any, Any, list[Any]],
    trial_bounds: np.ndarray,
    trial_metadata: dict[str, list[Any]],
) -> nap.TsdTrials:
    source, _, _ = lazy_sampled_source
    return nap.TsdTrials(
        source,
        trial_bounds,
        sample_period=0.5,
        metadata=trial_metadata,
    )


def make_trials(
    kind: str,
    source: nap.TsGroup,
    trials: Any,
    **kwargs: Any,
) -> nap.TsTrials | nap.TsdTrials:
    """Construct either public trial class."""
    if kind == "timestamps":
        return nap.TsTrials(source, trials, **kwargs)

    time = np.arange(13) / 2
    return nap.TsdTrials(
        nap.Tsd(t=time, d=time),
        trials,
        sample_period=0.5,
        **kwargs,
    )


def assert_trial_state(
    actual: nap.TsTrials | nap.TsdTrials,
    expected: nap.TsTrials | nap.TsdTrials,
) -> None:
    """Compare trial identity, metadata, and windows."""
    for name in (
        "trial_ids",
        "start",
        "end",
        "durations",
        "window_starts",
        "window_ends",
    ):
        np.testing.assert_array_equal(
            getattr(actual, name),
            getattr(expected, name),
        )

    pd.testing.assert_frame_equal(actual.metadata, expected.metadata)
    assert actual.alignment == expected.alignment
    assert actual._windowed == expected._windowed


def assert_sampled_axes(
    actual: nap.TsdTrials,
    expected: nap.TsdTrials,
) -> None:
    """Compare sampled axes without comparing values."""
    assert_trial_state(actual, expected)
    np.testing.assert_array_equal(actual.t, expected.t)
    np.testing.assert_array_equal(actual.valid, expected.valid)
    assert actual.sample_period == expected.sample_period
    assert actual.bin_size == expected.bin_size
    assert actual.data_kind == expected.data_kind

    if expected.feature_names is None:
        assert actual.feature_names is None
        assert actual.feature_metadata is None
    else:
        pd.testing.assert_index_equal(actual.columns, expected.columns)
        pd.testing.assert_frame_equal(
            actual.feature_metadata.as_dataframe(),
            expected.feature_metadata.as_dataframe(),
        )


def assert_series(
    actual: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
    time: np.ndarray,
    values: np.ndarray,
) -> None:
    """Compare a returned time series."""
    expected_type = (
        nap.Tsd
        if values.ndim == 1
        else nap.TsdFrame
        if values.ndim == 2
        else nap.TsdTensor
    )
    assert isinstance(actual, expected_type)
    np.testing.assert_allclose(actual.t, time)
    np.testing.assert_allclose(actual.d, values, equal_nan=True)


def event_records(trials: nap.TsTrials) -> np.ndarray:
    """Compare events independently of source-dependent ordering."""
    times = trials.t
    identifiers = trials.d
    order = np.lexsort((identifiers[:, 1], identifiers[:, 0], times))
    return np.column_stack((times, identifiers))[order]


# Shared trial metadata


class TestTrialMetadata:
    @pytest.mark.parametrize("kind", ["timestamps", "sampled"])
    @pytest.mark.parametrize("input_kind", ["array", "list", "interval_set"])
    def test_constructor_inputs(
        self,
        kind: str,
        input_kind: str,
        spike_source: nap.TsGroup,
        trial_bounds: np.ndarray,
        trial_metadata: dict[str, list[Any]],
    ) -> None:
        if input_kind == "interval_set":
            trials = nap.IntervalSet(
                trial_bounds[:, 0],
                trial_bounds[:, 1],
                metadata=trial_metadata,
            )
            result = make_trials(kind, spike_source, trials)
        else:
            trials = trial_bounds.tolist() if input_kind == "list" else trial_bounds
            result = make_trials(
                kind,
                spike_source,
                trials,
                metadata=trial_metadata,
            )

        np.testing.assert_array_equal(result.start, trial_bounds[:, 0])
        np.testing.assert_array_equal(result.end, trial_bounds[:, 1])
        np.testing.assert_array_equal(result.trial_ids, [0, 1])
        pd.testing.assert_frame_equal(
            result.metadata,
            pd.DataFrame(trial_metadata),
        )

    @pytest.mark.parametrize("kind", ["timestamps", "sampled"])
    def test_stable_sorting_and_constructor_metadata(
        self,
        kind: str,
        spike_source: nap.TsGroup,
    ) -> None:
        bounds = np.array([[2.0, 4.0], [0.0, 3.0], [0.0, 1.0]])
        metadata = pd.DataFrame(
            {
                "condition": ["a", "b", "c"],
                "cue": [2.5, 0.5, 0.25],
            },
            index=[100, 200, 300],
        )
        result = make_trials(
            kind,
            spike_source,
            bounds,
            metadata=metadata,
            align_to="cue",
        )

        np.testing.assert_array_equal(result.trial_ids, [1, 2, 0])
        np.testing.assert_array_equal(result.start, [0.0, 0.0, 2.0])
        np.testing.assert_array_equal(result.end, [3.0, 1.0, 4.0])
        np.testing.assert_array_equal(
            result.get_info("condition"),
            ["b", "c", "a"],
        )
        np.testing.assert_allclose(
            result.window_starts,
            [-0.5, -0.25, -0.5],
        )

        bounds[:] = -100
        metadata["condition"] = "changed"

        np.testing.assert_array_equal(result.start, [0.0, 0.0, 2.0])
        assert result.get_info("condition").tolist() == ["b", "c", "a"]

    @pytest.mark.parametrize("kind", ["timestamps", "sampled"])
    def test_intervalset_identifiers(
        self,
        kind: str,
        spike_source: nap.TsGroup,
    ) -> None:
        intervals = nap.IntervalSet(
            start=[0.0, 2.0, 4.0],
            end=[1.0, 3.0, 5.0],
            metadata={"condition": ["a", "b", "c"]},
        )[[0, 2]]

        result = make_trials(kind, spike_source, intervals)

        np.testing.assert_array_equal(result.trial_ids, intervals.index)
        np.testing.assert_array_equal(result.metadata.index, intervals.index)
        assert result.get_info("condition").tolist() == ["a", "c"]

        last_id = intervals.index[-1]
        selected = result[[last_id]]

        np.testing.assert_array_equal(selected.trial_ids, [last_id])
        assert selected.get_info("condition").tolist() == ["c"]
        np.testing.assert_array_equal(
            result.groupby("condition")["c"].trial_ids,
            [last_id],
        )

    @pytest.mark.parametrize("kind", ["timestamps", "sampled"])
    def test_interval_metadata_override_and_copy(
        self,
        kind: str,
        spike_source: nap.TsGroup,
        trial_bounds: np.ndarray,
        trial_metadata: dict[str, list[Any]],
    ) -> None:
        intervals = nap.IntervalSet(
            trial_bounds[:, 0],
            trial_bounds[:, 1],
            metadata=trial_metadata,
        )
        result = make_trials(
            kind,
            spike_source,
            intervals,
            metadata={"condition": ["x", "y"], "score": [1, 2]},
        )

        assert result.get_info("condition").tolist() == ["x", "y"]
        np.testing.assert_array_equal(
            result.get_info("cue"),
            trial_metadata["cue"],
        )
        np.testing.assert_array_equal(result.get_info("score"), [1, 2])

        intervals.set_info(cue=[1.0, 5.0])
        np.testing.assert_array_equal(result.get_info("cue"), [0.5, 4.5])

    def test_access_and_updates(
        self,
        trial_data: nap.TsTrials | nap.TsdTrials,
    ) -> None:
        data = trial_data
        data.set_info(
            pd.DataFrame({"score": [1, 2]}, index=[100, 200]),
            condition=["x", "y"],
        )

        assert set(data.metadata_columns) == {"condition", "cue", "score"}
        pd.testing.assert_series_equal(
            data.get_info("score"),
            pd.Series([1, 2], index=data.trial_ids, name="score"),
        )
        pd.testing.assert_frame_equal(
            data.get_info(["score"]),
            pd.DataFrame({"score": [1, 2]}, index=data.trial_ids),
        )

        for frame in (data.metadata, data.get_info(["score"])):
            frame.loc[frame.index[0], "score"] = 99

        series = data.get_info("score")
        series.iloc[0] = 99

        assert data.get_info("score").iloc[0] == 1

        subset = data[[1]]
        subset.set_info(score=[7])
        assert data.get_info("score").tolist() == [1, 2]
        assert subset.get_info("score").index.tolist() == [1]

        start, end = data.start, data.end
        start[:] = end[:] = 99
        np.testing.assert_array_equal(data.start, [0.0, 4.0])
        np.testing.assert_array_equal(data.end, [2.0, 5.5])

    @pytest.mark.parametrize(
        "invalid_metadata",
        [
            {"start": [0, 1]},
            {"end": [1, 2]},
            {1: ["a", "b"]},
            {"bad": ["a"]},
            {"bad": [["a"], ["b"]]},
            {"bad": "a"},
        ],
    )
    def test_invalid_metadata_is_atomic(
        self,
        trial_data: nap.TsTrials | nap.TsdTrials,
        invalid_metadata: dict[Any, Any],
    ) -> None:
        original = trial_data.metadata

        with pytest.raises(ValueError):
            trial_data.set_info({"condition": ["x", "y"], **invalid_metadata})

        pd.testing.assert_frame_equal(trial_data.metadata, original)

    @pytest.mark.parametrize("kind", ["timestamps", "sampled"])
    @pytest.mark.parametrize(
        "invalid_bounds",
        [
            [],
            [0, 1],
            [[0, 1, 2]],
            [[1, 1]],
            [[2, 1]],
            [[np.nan, 1]],
            [[0, np.inf]],
        ],
    )
    def test_invalid_bounds(
        self,
        kind: str,
        invalid_bounds: Any,
        spike_source: nap.TsGroup,
    ) -> None:
        with pytest.raises(ValueError):
            make_trials(kind, spike_source, invalid_bounds)

    @pytest.mark.parametrize("kind", ["timestamps", "sampled"])
    @pytest.mark.parametrize(
        "reference, error",
        [
            ("bad", TypeError),
            (True, TypeError),
            (1j, TypeError),
            (np.nan, ValueError),
            (np.inf, ValueError),
            (-0.5, ValueError),
            (2.5, ValueError),
        ],
    )
    def test_invalid_alignment(
        self,
        kind: str,
        reference: Any,
        error: type[Exception],
        spike_source: nap.TsGroup,
    ) -> None:
        with pytest.raises(error):
            make_trials(
                kind,
                spike_source,
                [[0.0, 2.0]],
                metadata={"cue": [reference]},
                align_to="cue",
            )

    def test_missing_metadata(
        self,
        trial_data: nap.TsTrials | nap.TsdTrials,
    ) -> None:
        with pytest.raises(KeyError):
            trial_data.get_info("missing")
        with pytest.raises(KeyError):
            trial_data.groupby("missing")


# Shared selection and representation


class TestTrialSelection:
    def test_selection_and_grouping(
        self,
        trial_data: nap.TsTrials | nap.TsdTrials,
    ) -> None:
        data = trial_data
        data.set_info(condition=["a", "a"])

        for key in ([1, 0], slice(None, None, -1), Ellipsis):
            np.testing.assert_array_equal(data[key].trial_ids, [0, 1])

        subset = data[[1]]
        np.testing.assert_array_equal(subset.trial_ids, [1])
        np.testing.assert_array_equal(subset.iloc[-1:].trial_ids, [1])
        np.testing.assert_array_equal(subset.loc[[1]].trial_ids, [1])

        groups = subset.groupby("condition")
        assert_trial_state(groups["a"], subset)
        assert subset.groupby_apply("condition", len) == {"a": 1}
        assert groups["a"].groupby_apply("condition", len) == {"a": 1}

        with pytest.raises(KeyError):
            subset[0]
        with pytest.raises(IndexError):
            subset.iloc[1]
        with pytest.raises(ValueError, match="Repeated"):
            data[[0, 0]]
        with pytest.raises(IndexError):
            data[..., ...]

    @pytest.mark.parametrize(
        "start, end",
        [(1, 1), (2, 1), (np.nan, 1), (0, np.inf)],
    )
    def test_invalid_window(
        self,
        trial_data: nap.TsTrials | nap.TsdTrials,
        start: float,
        end: float,
    ) -> None:
        with pytest.raises(ValueError):
            trial_data.get(start, end)

    def test_empty_selection(
        self,
        trial_data: nap.TsTrials | nap.TsdTrials,
    ) -> None:
        result = trial_data[:0]

        assert len(result) == 0
        assert result.shape == (0, *trial_data.shape[1:])
        assert result.metadata.empty
        assert result.groupby("condition") == {}
        assert "No trials." in repr(result)

        if isinstance(result, nap.TsTrials):
            assert result.t.shape == (0,)
            assert result.d.shape == (0, 2)

    @pytest.mark.parametrize("kind", ["timestamps", "sampled"])
    def test_empty_constructor(
        self,
        kind: str,
        spike_source: nap.TsGroup,
    ) -> None:
        result = make_trials(
            kind,
            spike_source,
            np.empty((0, 2)),
            metadata={"cue": np.empty(0)},
            align_to="cue",
        )

        assert len(result) == 0
        assert result.t.size == 0
        assert result.alignment == "cue"

        if isinstance(result, nap.TsTrials):
            assert result.count(0.5).shape == (0, 0, 2)
        else:
            assert result.shape == (0, 0)

    def test_repr(
        self,
        trial_data: nap.TsTrials | nap.TsdTrials,
    ) -> None:
        text = repr(trial_data)

        assert "align: 'start'" in text
        assert "duration:" in text
        assert "shape:" in text
        assert "└" in text

        if isinstance(trial_data, nap.TsTrials):
            assert "unbinned, shape: (trial: 2, unit: 2)" in text
        else:
            assert "dtype:" in text
            assert "size:" in text
            assert "bin_size:" in text or "sampling interval:" in text

        assert "window:" in repr(trial_data.get(0.25, 1.25))


# Timestamp trials


class TestTsTrials:
    def test_constructor_types(self) -> None:
        source = nap.Tsd(t=[0, 1], d=[0, 1])

        with pytest.raises(TypeError, match="source must be a TsGroup"):
            nap.TsTrials(source, [[0, 1]])

        with pytest.raises(TypeError, match="containing Ts entries"):
            nap.TsTrials(nap.TsGroup({0: source}), [[0, 1]])

    def test_selection(self, ts_trials: nap.TsTrials) -> None:
        assert ts_trials.shape == (2, 2)
        np.testing.assert_array_equal(ts_trials.unit_keys, [10, 20])
        np.testing.assert_array_equal(
            ts_trials.unit_metadata["region"],
            ["ca1", "ca3"],
        )
        assert "rate" not in ts_trials.unit_metadata.columns

        group = ts_trials[0]
        assert isinstance(group, nap.TsGroup)
        np.testing.assert_array_equal(group[10].t, [0.0, 0.5, 1.0, 2.0])
        np.testing.assert_array_equal(group[20].t, [0.25, 1.25])
        np.testing.assert_array_equal(ts_trials.iloc[0, 1].t, group[20].t)

        reordered = ts_trials[:, [20, 10]]
        np.testing.assert_array_equal(reordered.unit_keys, [20, 10])
        np.testing.assert_array_equal(
            reordered.unit_metadata["region"],
            ["ca3", "ca1"],
        )

        with pytest.raises(KeyError):
            ts_trials[:, 0]
        with pytest.raises(ValueError, match="Repeated"):
            ts_trials[:, [10, 10]]

    def test_source_is_shared(
        self,
        ts_trials: nap.TsTrials,
        spike_source: nap.TsGroup,
    ) -> None:
        assert ts_trials._source is spike_source

        for result in (
            ts_trials[:1],
            ts_trials.get(0.25, 1.5),
            ts_trials.realign_to("cue"),
            ts_trials.groupby("condition")["a"],
        ):
            assert result._source is spike_source

        spike_source.set_info(region=["changed", "changed"])
        np.testing.assert_array_equal(
            ts_trials.unit_metadata["region"],
            ["ca1", "ca3"],
        )

    def test_event_arrays_are_independent(
        self,
        ts_trials: nap.TsTrials,
    ) -> None:
        for name in ("t", "timestamps", "trial_index", "unit_index", "d"):
            original = getattr(ts_trials, name).copy()
            returned = getattr(ts_trials, name)
            returned[...] = -999
            np.testing.assert_array_equal(getattr(ts_trials, name), original)

        np.testing.assert_array_equal(ts_trials.t, ts_trials.timestamps)
        np.testing.assert_array_equal(
            ts_trials.d[:, 0],
            ts_trials.trial_index,
        )
        np.testing.assert_array_equal(
            ts_trials.d[:, 1],
            ts_trials.unit_index,
        )

    def test_alignment_and_windows(self, ts_trials: nap.TsTrials) -> None:
        selected = ts_trials[[1]].get(0.25, 1.0)
        aligned = selected.realign_to("cue")
        restored = aligned.realign_to("start")

        np.testing.assert_allclose(aligned[1, 10].t, [0.0, 0.5])
        np.testing.assert_allclose(aligned.window_starts, [-0.25])
        np.testing.assert_allclose(aligned.window_ends, [0.5])
        assert_trial_state(restored, selected)
        np.testing.assert_allclose(
            event_records(restored),
            event_records(selected),
        )

        widened = selected.get(-10, 10)
        np.testing.assert_array_equal(
            event_records(widened),
            event_records(selected),
        )

        empty = selected.get(10, 11)
        assert empty.t.size == 0
        np.testing.assert_array_equal(empty.durations, [0.0])

        with pytest.raises(KeyError):
            ts_trials.realign_to("missing")

    @pytest.mark.parametrize(
        "bounds",
        [
            [[0, 2], [1, 3]],
            [[0, 3], [0.5, 1]],
            [[0, 2], [0, 2]],
            [[0, 1], [1, 2]],
            [[1, 3], [0, 2]],
        ],
    )
    def test_overlapping_trials(self, bounds: list[list[float]]) -> None:
        times = np.arange(7) / 2
        source = nap.TsGroup({10: nap.Ts(t=times)})
        trials = nap.TsTrials(source, bounds)
        expected_count = 0

        for trial_id in trials.trial_ids:
            start, end = bounds[trial_id]
            expected = times[(times >= start) & (times <= end)] - start
            np.testing.assert_array_equal(trials[trial_id, 10].t, expected)
            expected_count += len(expected)

        assert len(trials.t) == expected_count

    def test_support_gaps(self) -> None:
        support = nap.IntervalSet([0.0, 4.0], [1.0, 5.0])
        source = nap.TsGroup(
            {10: nap.Ts(t=[0.5, 4.5], time_support=support)},
            time_support=support,
        )
        trials = nap.TsTrials(
            source,
            [[-1.0, 1.0], [1.5, 2.5], [4.0, 6.0]],
        )

        np.testing.assert_array_equal(trials[0, 10].t, [1.5])
        assert trials[1, 10].t.size == 0
        np.testing.assert_array_equal(trials[2, 10].t, [0.5])
        assert len(trials) == 3

    def test_to_tsdframe(self, ts_trials: nap.TsTrials) -> None:
        selected = ts_trials[:, [20]]
        result = selected.to_tsdframe()
        order = np.argsort(selected.t, kind="stable")

        assert isinstance(result, nap.TsdFrame)
        assert list(result.columns) == ["trial", "unit"]
        np.testing.assert_array_equal(result.t, selected.t[order])
        np.testing.assert_array_equal(result.d, selected.d[order])

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize(
        "bin_size, time_units",
        [(0.5, "s"), (500, "ms"), (500_000, "us")],
    )
    def test_counts(
        self,
        ts_trials: nap.TsTrials,
        dtype: type,
        bin_size: float,
        time_units: str,
    ) -> None:
        result = ts_trials.count(
            bin_size,
            time_units=time_units,
            dtype=dtype,
        )
        expected = [
            [[1, 1], [1, 0], [1, 1], [0, 0]],
            [[1, 1], [1, 0], [1, 1], [np.nan, np.nan]],
        ]

        np.testing.assert_allclose(result.d, expected, equal_nan=True)
        np.testing.assert_allclose(result.t, [0.25, 0.75, 1.25, 1.75])
        np.testing.assert_array_equal(
            result.valid,
            [[True, True, True, True], [True, True, True, False]],
        )
        assert result.d.dtype == dtype
        assert result.bin_size == result.sample_period == 0.5
        assert result.data_kind == "count"
        assert_trial_state(result, ts_trials)
        np.testing.assert_array_equal(result.columns, ts_trials.unit_keys)

    def test_aligned_counts(self, ts_trials: nap.TsTrials) -> None:
        trials = ts_trials.realign_to("cue")[:, [20, 10]]
        counts = trials.count(0.5)

        for row, trial_id in enumerate(trials.trial_ids):
            for column, unit in enumerate(trials.unit_keys):
                times = trials[trial_id, unit].t
                expected = [
                    np.count_nonzero((times >= center - 0.25) & (times < center + 0.25))
                    for center in counts.t
                ]
                np.testing.assert_array_equal(
                    counts.d[row, counts.valid[row], column],
                    np.asarray(expected)[counts.valid[row]],
                )

        np.testing.assert_array_equal(counts.columns, [20, 10])
        assert np.isnan(counts.d[~counts.valid]).all()

    def test_count_window_requires_complete_bins(
        self,
        ts_trials: nap.TsTrials,
    ) -> None:
        counts = ts_trials.count(0.5)
        selected = counts.get(0.2, 1.3)

        np.testing.assert_array_equal(selected.t, [0.75])
        np.testing.assert_array_equal(selected.d, counts.d[:, 1:2])

    @pytest.mark.parametrize(
        "bin_size, error",
        [
            ("1", TypeError),
            (0, ValueError),
            (-1, ValueError),
            (np.nan, ValueError),
            (np.inf, ValueError),
            (1e-12, ValueError),
        ],
    )
    def test_invalid_bin_size(
        self,
        ts_trials: nap.TsTrials,
        bin_size: Any,
        error: type[Exception],
    ) -> None:
        with pytest.raises(error):
            ts_trials.count(bin_size)

    def test_count_dtype_and_empty_units(
        self,
        ts_trials: nap.TsTrials,
    ) -> None:
        with pytest.raises(TypeError, match="floating-point"):
            ts_trials.count(0.5, dtype=int)

        result = ts_trials[:, :0].count(0.5)
        assert result.shape == (2, 4, 0)
        np.testing.assert_array_equal(
            result.valid,
            ts_trials.count(0.5).valid,
        )

    def test_repr_truncates_trials_and_units(self) -> None:
        support = nap.IntervalSet(0, 20)
        source = nap.TsGroup(
            {key: nap.Ts(t=np.arange(20), time_support=support) for key in range(10)},
            time_support=support,
        )
        bounds = np.column_stack((np.arange(10), np.arange(10) + 1))
        trials = nap.TsTrials(source, bounds)
        text = repr(trials)

        assert "…" in text
        assert "shape: (trial: 10, unit: 10)" in text
        assert len(text.splitlines()) < 25


# Streaming counting kernel


@pytest.mark.parametrize("compiled", [False, True])
def test_accumulate_timestamps(compiled: bool) -> None:
    accumulate = _accumulate_timestamps if compiled else _accumulate_timestamps.py_func
    valid = np.array([[True, False, True], [True, True, False]])
    counts = np.zeros((2, 3, 2), dtype=np.int64)
    times = np.array(
        [-11, -10, -1, 0, 10, 19, 20, -10, 0, 9, 10],
        dtype=np.int64,
    )
    trials = np.array([0] * 7 + [1] * 4, dtype=np.int64)
    units = np.array(
        [0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1],
        dtype=np.int64,
    )

    for batch in (slice(0, 4), slice(4, None), slice(0, 0)):
        accumulate(
            counts,
            times[batch],
            trials[batch],
            units[batch],
            -10,
            10,
            valid,
        )

    np.testing.assert_array_equal(
        counts,
        [
            [[2, 0], [0, 0], [0, 2]],
            [[0, 1], [1, 1], [0, 0]],
        ],
    )


# Lazy timestamp sources


class TestLazyTsTrials:
    def test_selection_does_not_read(
        self,
        lazy_source: tuple[nap.TsGroup, Any],
        trial_bounds: np.ndarray,
        trial_metadata: dict[str, list[Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        source, _ = lazy_source

        def unexpected_read(*args: Any, **kwargs: Any) -> Any:
            pytest.fail("This operation must not read events.")

        monkeypatch.setattr(source._source, "read", unexpected_read)
        monkeypatch.setattr(source._source, "iter_trials", unexpected_read)

        trials = nap.TsTrials(
            source,
            trial_bounds,
            metadata=trial_metadata,
        )
        results = (
            trials[:1],
            trials[:, [20]],
            trials.get(0.25, 1),
            trials.realign_to("cue"),
            trials.groupby("condition")["a"],
        )

        assert trials._source is source
        for result in results:
            assert result._source is source

        assert trials.groupby_apply("condition", len) == {"a": 1, "b": 1}

    def test_eager_equivalence(
        self,
        lazy_source: tuple[nap.TsGroup, Any],
    ) -> None:
        source, _ = lazy_source
        bounds = [
            [1.0, 3.0],
            [0.0, 2.0],
            [0.0, 2.0],
            [7.0, 8.0],
        ]
        metadata = {
            "cue": [1.5, 0.5, 0.5, 7.5],
            "condition": ["a", "b", "b", "c"],
        }
        lazy = nap.TsTrials(source, bounds, metadata=metadata)
        eager = nap.TsTrials(source.load_in_memory(), bounds, metadata=metadata)

        selections = (
            lambda x: x,
            lambda x: x[:, [20, 10]],
            lambda x: x.realign_to("cue").get(-0.25, 0.75),
            lambda x: x[[0, 3]],
            lambda x: x[:, :0],
            lambda x: x[:0],
        )

        for select in selections:
            actual, expected = select(lazy), select(eager)
            assert_trial_state(actual, expected)
            np.testing.assert_allclose(
                event_records(actual),
                event_records(expected),
            )

            for trial_id in actual.trial_ids:
                for unit in actual.unit_keys:
                    np.testing.assert_allclose(
                        actual[trial_id, unit].t,
                        expected[trial_id, unit].t,
                    )

            actual_counts = actual.count(0.5)
            expected_counts = expected.count(0.5)
            np.testing.assert_allclose(
                actual_counts.d,
                expected_counts.d,
                equal_nan=True,
            )
            assert_sampled_axes(actual_counts, expected_counts)

        actual = lazy[1]
        expected = eager[1]
        assert type(actual) is nap.TsGroup
        np.testing.assert_array_equal(actual.index, expected.index)
        for unit in actual.index:
            np.testing.assert_array_equal(actual[unit].t, expected[unit].t)

        frame = lazy.to_tsdframe()
        order = np.lexsort((frame.d[:, 1], frame.d[:, 0], frame.t))
        np.testing.assert_allclose(
            np.column_stack((frame.t, frame.d))[order],
            event_records(eager),
        )

    def test_reads_repeat_and_repr_is_bounded(
        self,
        lazy_source: tuple[nap.TsGroup, Any],
        trial_bounds: np.ndarray,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        source, _ = lazy_source
        calls = []
        original = source._source.iter_trials

        def tracked(
            keys: np.ndarray,
            starts: np.ndarray,
            ends: np.ndarray,
        ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
            calls.append((keys.copy(), starts.copy(), ends.copy()))
            yield from original(keys, starts, ends)

        monkeypatch.setattr(source._source, "iter_trials", tracked)
        trials = nap.TsTrials(source, trial_bounds)

        first = trials.t
        second = trials.t
        assert len(calls) == 2
        np.testing.assert_array_equal(first, second)

        repr(trials)
        assert len(calls) == 3
        np.testing.assert_array_equal(calls[-1][1], [0.0])
        np.testing.assert_array_equal(calls[-1][2], [2.0])

        trials[1, 20]
        np.testing.assert_array_equal(calls[-1][0], [20])
        np.testing.assert_array_equal(calls[-1][1], [4.0])
        np.testing.assert_array_equal(calls[-1][2], [5.5])

    def test_counts_stream(
        self,
        lazy_source: tuple[nap.TsGroup, Any],
        trial_bounds: np.ndarray,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        source, _ = lazy_source
        trials = nap.TsTrials(source, trial_bounds)
        expected = nap.TsTrials(source.load_in_memory(), trial_bounds).count(0.5)

        def unexpected_materialization(*args: Any, **kwargs: Any) -> Any:
            pytest.fail("Counting must stream events.")

        monkeypatch.setattr(
            nap.TsTrials,
            "_materialize_events",
            unexpected_materialization,
        )
        monkeypatch.setattr(
            source._source,
            "read",
            unexpected_materialization,
        )

        result = trials.count(0.5)
        np.testing.assert_allclose(result.d, expected.d, equal_nan=True)

    def test_loading_detaches_new_trials_only(
        self,
        lazy_source: tuple[nap.TsGroup, Any],
        trial_bounds: np.ndarray,
        trial_metadata: dict[str, list[Any]],
    ) -> None:
        source, file = lazy_source
        existing = nap.TsTrials(
            source,
            trial_bounds,
            metadata=trial_metadata,
        )
        loaded = source.load_in_memory()
        detached = nap.TsTrials(
            loaded,
            trial_bounds,
            metadata=trial_metadata,
        )
        expected = event_records(detached)

        assert type(loaded) is nap.TsGroup
        assert loaded.load_in_memory() is loaded
        assert existing._source is source
        assert detached._source is loaded

        source._source.close()
        file.close()

        np.testing.assert_array_equal(event_records(detached), expected)
        detached.count(0.5)

        with pytest.raises(RuntimeError, match="closed"):
            _ = existing.t

        assert existing[:1]._source is source
        assert existing.get_info("condition").tolist() == ["a", "b"]


# Sampled trials


class TestTsdTrials:
    def test_constructor_types(self, spike_source: nap.TsGroup) -> None:
        with pytest.raises(TypeError, match="source must be a Tsd"):
            nap.TsdTrials(
                spike_source,
                [[0, 1]],
                sample_period=0.5,
            )

    def test_sample_period_required(self) -> None:
        source = nap.Tsd(t=[0, 1], d=[0, 1])

        with pytest.raises(TypeError, match="sample_period"):
            nap.TsdTrials(source, [[0, 1]])

    def test_source_requires_two_samples(self) -> None:
        source = nap.Tsd(
            t=[0],
            d=[0],
            time_support=nap.IntervalSet(0, 1),
        )

        with pytest.raises(ValueError, match="at least two"):
            nap.TsdTrials(source, [[0, 1]], sample_period=0.5)

    @pytest.mark.parametrize("period", [0, -1, np.nan, np.inf])
    def test_invalid_sample_period(self, period: float) -> None:
        source = nap.Tsd(t=[0, 1], d=[0, 1])

        with pytest.raises(ValueError, match="finite and positive"):
            nap.TsdTrials(source, [[0, 1]], sample_period=period)

    def test_construction(
        self,
        tsd_trials: nap.TsdTrials,
        sampled_source: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
    ) -> None:
        data = tsd_trials
        assert data.shape == (2, 5, *sampled_source.shape[1:])
        np.testing.assert_array_equal(data.t, np.arange(5) / 2)
        np.testing.assert_array_equal(data.valid.sum(axis=1), [5, 4])
        assert np.isnan(data.d[~data.valid]).all()

        for row, trial_id in enumerate(data.trial_ids):
            selected = (sampled_source.t >= data.start[row]) & (
                sampled_source.t <= data.end[row]
            )
            assert_series(
                data[trial_id],
                data.t[data.valid[row]],
                sampled_source.d[selected],
            )

        if data.ndim == 3:
            np.testing.assert_array_equal(data.columns, ["x", "y"])
            np.testing.assert_array_equal(
                data.feature_metadata["region"],
                ["ca1", "ca3"],
            )

    def test_overlapping_alignment(
        self,
        sampled_source: nap.Tsd | nap.TsdFrame | nap.TsdTensor,
    ) -> None:
        data = nap.TsdTrials(
            sampled_source,
            [[1.0, 3.0], [0.0, 2.0]],
            sample_period=0.5,
            align_to="cue",
            metadata={"cue": [2.75, 0.75]},
        )
        offsets = sampled_source.d[0]

        np.testing.assert_array_equal(data.trial_ids, [1, 0])
        np.testing.assert_array_equal(
            data.t,
            [-1.5, -1, -0.5, 0, 0.5, 1],
        )

        for row, reference in enumerate([0.75, 2.75]):
            time = data.t[data.valid[row]]
            query = (reference + time).reshape((-1,) + (1,) * (data.ndim - 2))
            assert_series(
                data[data.trial_ids[row]],
                time,
                query + offsets,
            )

    def test_interpolation_nan_and_support_gaps(self) -> None:
        source = nap.Tsd(
            t=[0.0, 0.5, 1.0, 2.0, 3.0],
            d=[0.0, np.nan, 1.0, 2.0, 3.0],
            time_support=nap.IntervalSet([0.0, 2.0], [1.0, 3.0]),
        )
        data = nap.TsdTrials(
            source,
            [[-0.5, 3.5], [4.0, 5.0]],
            sample_period=0.5,
        )

        np.testing.assert_array_equal(
            data.valid[0],
            [False, True, True, True, False, True, True, True, False],
        )
        np.testing.assert_allclose(
            data.d[0],
            [np.nan, 0, np.nan, 1, np.nan, 2, 2.5, 3, np.nan],
            equal_nan=True,
        )
        assert data.valid[0, 2]
        assert not data.valid[1].any()
        assert np.isnan(data.d[1]).all()

    @pytest.mark.parametrize("period", [0.005, 0.01, 0.015, 0.04])
    def test_resampling_grid_and_antialiasing(
        self,
        period: float,
    ) -> None:
        time = np.arange(401) / 100
        values = np.sin(2 * np.pi * time) + 0.5 * np.sin(70 * np.pi * time)
        source = nap.Tsd(t=time, d=values)
        data = nap.TsdTrials(
            source,
            [[0.125, 1.125]],
            sample_period=period,
        )

        expected = values
        if period > 0.01:
            sos = signal.cheby1(
                8,
                0.05,
                0.8 * 0.01 / period,
                output="sos",
            )
            expected = signal.sosfiltfilt(sos, expected)

        size = int(np.floor((1 + period * 1e-6) / period)) + 1
        np.testing.assert_allclose(data.t, np.arange(size) * period)
        np.testing.assert_allclose(
            data.d[0],
            np.interp(0.125 + data.t, time, expected),
            atol=1e-10,
        )
        np.testing.assert_array_equal(source.d, values)
        assert data.valid.all()

    def test_indexing(self, tsd_trials: nap.TsdTrials) -> None:
        data = tsd_trials
        selected = data[[1, 0], [3, 1]]

        np.testing.assert_array_equal(selected.d, data.d[:, [1, 3]])
        np.testing.assert_array_equal(selected.t, [0.5, 1.5])
        np.testing.assert_array_equal(data[:, 0], data.d[:, 0])
        np.testing.assert_array_equal(data.iloc[-1].d, data[1].d)
        np.testing.assert_array_equal(data[:, ::-1].d, data.d)

        if data.ndim == 3:
            reordered = data[:, :, ["y", "x"]]
            np.testing.assert_array_equal(
                reordered.d,
                data.d[:, :, [1, 0]],
            )
            np.testing.assert_array_equal(reordered.columns, ["y", "x"])
            np.testing.assert_array_equal(data[..., "x"].d, data.d[..., 0])
            assert isinstance(data[0, :, "x"], nap.Tsd)

            with pytest.raises(KeyError):
                data[..., 0]
        elif data.ndim > 3:
            frame = data[:, :, 0, :]
            np.testing.assert_array_equal(frame.d, data.d[:, :, 0, :])
            pd.testing.assert_index_equal(frame.columns, pd.RangeIndex(3))
            assert frame.feature_metadata.columns == []
            assert data[:, :, 0, 0].ndim == 2

        with pytest.raises(IndexError, match="None"):
            data[None]

    def test_window_and_support(self, tsd_trials: nap.TsdTrials) -> None:
        selected = tsd_trials.get(0.5, 1.5)
        np.testing.assert_array_equal(selected.t, [0.5, 1.0, 1.5])
        np.testing.assert_array_equal(selected.d, tsd_trials.d[:, 1:4])
        np.testing.assert_array_equal(selected.durations, [1.0, 1.0])

        short = tsd_trials[[1]].recompute_support()
        np.testing.assert_array_equal(short.t, [0, 0.5, 1, 1.5])
        assert short.shape[0] == 1

        empty = tsd_trials[:0].recompute_support()
        assert empty.shape[:2] == (0, 0)

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param(lambda x: x + 2, id="add"),
            pytest.param(lambda x: 2 - x, id="reverse-subtract"),
            pytest.param(lambda x: x * x, id="multiply"),
            pytest.param(lambda x: x > 1, id="compare"),
            pytest.param(np.isfinite, id="isfinite"),
        ],
    )
    def test_ufuncs(
        self,
        tsd_trials: nap.TsdTrials,
        operation: Callable[[Any], Any],
    ) -> None:
        original = tsd_trials.d.copy()
        valid = tsd_trials.valid.reshape(
            tsd_trials.valid.shape + (1,) * (tsd_trials.ndim - 2)
        )
        result = operation(tsd_trials)

        np.testing.assert_array_equal(
            result.d,
            np.where(valid, operation(original), np.nan),
        )
        np.testing.assert_array_equal(tsd_trials.d, original)
        assert_sampled_axes(result, tsd_trials)

    def test_array_conversion_and_binary_validation(
        self,
        tsd_trials: nap.TsdTrials,
    ) -> None:
        np.testing.assert_array_equal(np.asarray(tsd_trials), tsd_trials.d)
        copied = np.array(tsd_trials, dtype=np.float32, copy=True)
        assert copied.dtype == np.float32
        assert not np.shares_memory(copied, tsd_trials.d)

        doubled = tsd_trials + tsd_trials
        np.testing.assert_allclose(
            doubled.d,
            2 * tsd_trials.d,
            equal_nan=True,
        )
        assert_sampled_axes(doubled, tsd_trials)

        with pytest.raises(TypeError):
            tsd_trials + tsd_trials[:1]
        with pytest.raises(TypeError):
            np.transpose(tsd_trials)

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    @pytest.mark.parametrize(
        "reduction",
        [np.mean, np.nanmean, np.sum, np.nanmax],
    )
    @pytest.mark.parametrize("axis", [None, 0, 1, -1, ()])
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_reductions(
        self,
        tsd_trials: nap.TsdTrials,
        reduction: Callable[..., Any],
        axis: int | tuple[int, ...] | None,
        keepdims: bool,
    ) -> None:
        data = tsd_trials
        expected = reduction(data.d, axis=axis, keepdims=keepdims)
        result = reduction(data, axis=axis, keepdims=keepdims)

        if axis is None:
            axes = ()
        elif isinstance(axis, tuple):
            axes = tuple(value % data.ndim for value in axis)
        else:
            axes = (axis % data.ndim,)

        if axis is None or 1 in axes or (axes and keepdims):
            np.testing.assert_allclose(result, expected, equal_nan=True)
        elif 0 in axes:
            valid = data.valid.any(axis=0)
            assert_series(result, data.t[valid], expected[valid])
        else:
            expected_trials = data.replace_data(expected)
            np.testing.assert_allclose(
                result.d,
                expected_trials.d,
                equal_nan=True,
            )
            assert_sampled_axes(result, expected_trials)

    def test_reduction_arguments(self, tsd_trials: nap.TsdTrials) -> None:
        expected = np.nansum(tsd_trials.d, axis=0, initial=2)
        output = np.empty_like(expected)

        result = np.nansum(tsd_trials, 0, out=output, initial=2)

        assert result is output
        np.testing.assert_array_equal(output, expected)

        with pytest.raises((IndexError, ValueError)):
            np.mean(tsd_trials, axis=100)
        with pytest.raises(ValueError):
            np.mean(tsd_trials, axis=(0, 0))

    @pytest.mark.parametrize("trailing_shape", [(), (2,), (3,), (2, 3)])
    def test_replace_data(
        self,
        tsd_trials: nap.TsdTrials,
        trailing_shape: tuple[int, ...],
    ) -> None:
        shape = (*tsd_trials.shape[:2], *trailing_shape)
        values = np.ones(shape)
        result = tsd_trials.replace_data(values)

        assert result.shape == shape
        assert np.all(result.d[result.valid] == 1)
        assert np.isnan(result.d[~result.valid]).all()
        assert_trial_state(result, tsd_trials)
        assert np.all(values == 1)

        if len(trailing_shape) != 1:
            assert result.feature_names is None
            assert result.feature_metadata is None
        elif tsd_trials.ndim == 3 and trailing_shape == (2,):
            pd.testing.assert_index_equal(result.columns, tsd_trials.columns)
            assert result.feature_metadata is not tsd_trials.feature_metadata
        else:
            pd.testing.assert_index_equal(
                result.columns,
                pd.RangeIndex(trailing_shape[0]),
            )
            assert result.feature_metadata.columns == []

    def test_replace_data_validation(
        self,
        tsd_trials: nap.TsdTrials,
    ) -> None:
        with pytest.raises(ValueError, match="matching trial and time"):
            tsd_trials.replace_data(np.ones((1, 1)))
        with pytest.raises(ValueError, match="three-dimensional"):
            tsd_trials.replace_data(
                np.ones(tsd_trials.shape[:2]),
                columns=["x"],
            )
        with pytest.raises(ValueError, match="columns must match"):
            tsd_trials.replace_data(
                np.ones((*tsd_trials.shape[:2], 2)),
                columns=["x"],
            )
        with pytest.raises(ValueError, match="existing bin_size"):
            tsd_trials.replace_data(tsd_trials.d, data_kind="count")

        named = tsd_trials.replace_data(
            np.ones((*tsd_trials.shape[:2], 2)),
            columns=["a", "b"],
            data_kind="transformed",
        )
        assert named.columns.tolist() == ["a", "b"]
        assert named.feature_metadata.columns == []
        assert named.data_kind == "transformed"

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    @pytest.mark.parametrize("axes", [None, 1, (0, 1)])
    def test_normalize(
        self,
        tsd_trials: nap.TsdTrials,
        axes: int | tuple[int, ...] | None,
    ) -> None:
        values = tsd_trials.d
        mean = np.nanmean(values, axis=axes, keepdims=True)
        std = np.nanstd(values, axis=axes, keepdims=True)
        expected = (values - mean) / np.where(std == 0, 1, std)
        result = tsd_trials.normalize(axes)

        np.testing.assert_allclose(result.d, expected, equal_nan=True)
        assert_sampled_axes(result, tsd_trials)

        constant = tsd_trials.replace_data(np.ones(tsd_trials.shape)).normalize()
        assert np.all(constant.d[constant.valid] == 0)

    @pytest.mark.parametrize("length", [1, 3, 4, 11])
    @pytest.mark.parametrize("trim", ["both", "left", "right"])
    def test_convolve(
        self,
        tsd_trials: nap.TsdTrials,
        trim: str,
        length: int,
    ) -> None:
        kernel = np.arange(1, length + 1, dtype=float)
        kernel /= kernel.sum()
        expected = np.full_like(tsd_trials.d, np.nan)
        start = {
            "both": (length - 1) // 2,
            "left": length - 1,
            "right": 0,
        }[trim]

        for trial in range(len(tsd_trials)):
            valid = tsd_trials.valid[trial]
            for coordinate in np.ndindex(tsd_trials.shape[2:]):
                key = (trial, slice(None), *coordinate)
                values = np.where(valid, tsd_trials.d[key], 0)
                convolved = np.convolve(values, kernel)
                expected[key] = np.where(
                    valid,
                    convolved[start : start + tsd_trials.shape[1]],
                    np.nan,
                )

        result = tsd_trials.convolve(kernel, trim)
        np.testing.assert_allclose(result.d, expected, equal_nan=True)
        assert_sampled_axes(result, tsd_trials)

    @pytest.mark.parametrize("norm", [False, True])
    def test_smooth(
        self,
        tsd_trials: nap.TsdTrials,
        norm: bool,
    ) -> None:
        kernel = signal.windows.gaussian(5, std=1)
        if norm:
            kernel /= kernel.sum()

        result = tsd_trials.smooth(
            500,
            windowsize=2000,
            time_units="ms",
            norm=norm,
        )
        expected = tsd_trials.convolve(kernel)

        np.testing.assert_allclose(result.d, expected.d, equal_nan=True)
        assert_sampled_axes(result, tsd_trials)

        with pytest.raises(ValueError):
            tsd_trials.smooth(0)
        with pytest.raises(ValueError):
            tsd_trials.smooth(1, windowsize=-1)
        with pytest.raises(ValueError):
            tsd_trials.smooth(1, size_factor=0)

    def test_filtering_empty_and_irregular_axes(
        self,
        tsd_trials: nap.TsdTrials,
    ) -> None:
        for selected in (tsd_trials[:0], tsd_trials[:, :0]):
            for result in (
                selected.convolve(np.ones(3)),
                selected.smooth(0.5, windowsize=2),
            ):
                assert result.shape == selected.shape
                assert_sampled_axes(result, selected)

        irregular = tsd_trials[:, [0, 1, 3]]
        with pytest.raises(ValueError, match="uniformly sampled"):
            irregular.convolve(np.ones(3))
        with pytest.raises(ValueError, match="uniformly sampled"):
            irregular.smooth(0.5)

    def test_tensor_repr(self, tsd_trials: nap.TsdTrials) -> None:
        text = repr(tsd_trials)

        if tsd_trials.ndim > 3:
            assert "tensor (flattened)" in text
            assert "axis_2:" in text


# Lazy sampled trials


class TestLazyTsdTrials:
    def test_selection_does_not_read(
        self,
        lazy_tsd_trials: nap.TsdTrials,
        lazy_sampled_source: tuple[Any, Any, list[Any]],
    ) -> None:
        source, _, calls = lazy_sampled_source
        data = lazy_tsd_trials

        results = (
            data[:1],
            data[:, [1, 3]],
            data.get(0.5, 1.5),
            data.groupby("condition")["a"],
            data[[1]].recompute_support(),
        )

        assert data.shape[:2] == (2, 5)
        assert data.dtype == np.dtype(float)
        assert data.valid.sum() == 9
        assert data.groupby_apply("condition", len) == {"a": 1, "b": 1}
        assert data.t.size == 5

        for result in results:
            assert result._source is source

        data.replace_data(np.zeros(data.shape))
        assert calls == []

    def test_materialized_equivalence(
        self,
        lazy_tsd_trials: nap.TsdTrials,
    ) -> None:
        lazy = lazy_tsd_trials
        loaded = lazy.load_in_memory()
        selections = [
            lambda x: x,
            lambda x: x[[1, 0], [3, 1]],
            lambda x: x.get(0.5, 1.5),
            lambda x: x[[1]].recompute_support(),
            lambda x: x[:0],
            lambda x: x[:, :0],
        ]

        if lazy.ndim == 3:
            selections.append(lambda x: x[..., ["y", "x"]][..., "x"])
        elif lazy.ndim > 3:
            selections.append(lambda x: x[:, :, 1, :][..., [2, 0]])

        for select in selections:
            actual, expected = select(lazy), select(loaded)
            assert_sampled_axes(actual, expected)
            np.testing.assert_allclose(
                actual.d,
                expected.d,
                equal_nan=True,
            )

    def test_reads_repeat_and_repr_uses_first_trial(
        self,
        lazy_tsd_trials: nap.TsdTrials,
        lazy_sampled_source: tuple[Any, Any, list[Any]],
    ) -> None:
        _, _, calls = lazy_sampled_source
        data = lazy_tsd_trials

        first = data.values
        first_calls = len(calls)
        assert first_calls > 0

        second = data.values
        assert len(calls) == 2 * first_calls
        np.testing.assert_array_equal(first, second)

        calls.clear()
        repr(data)

        assert calls
        for key in calls:
            assert key[0].start == 0
            assert key[0].stop <= 5

    def test_empty_selection_does_not_read(
        self,
        lazy_tsd_trials: nap.TsdTrials,
        lazy_sampled_source: tuple[Any, Any, list[Any]],
    ) -> None:
        _, _, calls = lazy_sampled_source
        selections = [
            lazy_tsd_trials[:0],
            lazy_tsd_trials[:, :0],
        ]
        if lazy_tsd_trials.ndim > 2:
            selections.append(lazy_tsd_trials[..., :0])

        for selected in selections:
            assert selected.values.size == 0

        assert calls == []

    def test_load_in_memory_detaches(
        self,
        lazy_tsd_trials: nap.TsdTrials,
        lazy_sampled_source: tuple[Any, Any, list[Any]],
    ) -> None:
        _, file, calls = lazy_sampled_source
        selected = lazy_tsd_trials.get(0.5, 1.5)
        loaded = selected.load_in_memory()
        expected = loaded.values.copy()

        assert loaded._source is None
        assert_sampled_axes(loaded, selected)

        calls.clear()
        file.close()

        np.testing.assert_array_equal(loaded.values, expected)
        loaded.smooth(0.5)
        loaded.normalize()
        assert calls == []

        with pytest.raises((RuntimeError, ValueError, OSError)):
            _ = selected.values


class TestTsdTrialsStorage:
    @pytest.mark.parametrize(
        "name",
        [
            "values",
            "d",
            "t",
            "time",
            "valid",
            "trial_ids",
            "window_starts",
            "window_ends",
            "durations",
        ],
    )
    def test_readonly(
        self,
        tsd_trials: nap.TsdTrials,
        ts_trials: nap.TsTrials,
        name: str,
    ) -> None:
        for data in (tsd_trials, ts_trials.count(0.5)):
            array = getattr(data, name)
            assert not array.flags.writeable

            error = RuntimeError if name == "time" else ValueError
            with pytest.raises(error):
                array[...] = 0

            with pytest.raises(AttributeError):
                setattr(data, name, array.copy())

    def test_replacement_owns_values(
        self,
        tsd_trials: nap.TsdTrials,
    ) -> None:
        values = np.ones(tsd_trials.shape)
        result = tsd_trials.replace_data(values)
        values[:] = 99

        assert result._source is None
        assert not np.shares_memory(result.values, values)
        assert np.all(result.values[result.valid] == 1)

    def test_single_trial_is_independent(
        self,
        tsd_trials: nap.TsdTrials,
    ) -> None:
        loaded = tsd_trials.load_in_memory()
        expected = loaded.values.copy()
        trial = loaded[0]
        trial.values[...] = -999

        np.testing.assert_array_equal(loaded.values, expected)

    def test_count_results_are_eager(
        self,
        ts_trials: nap.TsTrials,
    ) -> None:
        counts = ts_trials.count(0.5)

        for result in (
            counts,
            counts.smooth(0.5),
            counts.normalize(),
            counts + 1,
        ):
            assert result._source is None
            assert result._values is not None
            assert not result.values.flags.writeable
