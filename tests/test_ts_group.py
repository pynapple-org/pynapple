"""Tests of ts group for `pynapple` package."""

import pickle
import re
import warnings
from contextlib import nullcontext as does_not_raise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pynapple as nap
from pynapple.core.utils import _deserialize_metadata


@pytest.fixture
def group():
    """Fixture to be used in all tests."""
    return {
        0: nap.Ts(t=np.arange(0, 200)),
        1: nap.Ts(t=np.arange(0, 200, 0.5), time_units="s"),
        2: nap.Ts(t=np.arange(0, 300, 0.2), time_units="s"),
    }


@pytest.fixture
def ts_group():
    # Placeholder setup for Ts and Tsd objects. Adjust as necessary.
    ts1 = nap.Ts(t=np.arange(10))
    ts2 = nap.Ts(t=np.arange(5))
    data = {1: ts1, 2: ts2}
    group = nap.TsGroup(data, metadata={"meta": [10, 11]})
    return group


@pytest.fixture
def ts_group_one_group():
    # Placeholder setup for Ts and Tsd objects. Adjust as necessary.
    ts1 = nap.Ts(t=np.arange(10))
    data = {1: ts1}
    group = nap.TsGroup(data, metadata={"meta": [10]})
    return group


class TestTsGroup1:
    def test_create_ts_group(self, group):
        tsgroup = nap.TsGroup(group)
        assert isinstance(tsgroup, nap.TsGroup)
        assert len(tsgroup) == 3

    def test_create_ts_group_from_iter(self, group):
        tsgroup = nap.TsGroup(group.values())
        assert isinstance(tsgroup, nap.TsGroup)
        assert len(tsgroup) == 3

    def test_create_ts_group_from_invalid(self):
        with pytest.raises(TypeError, match="Element 0 of TsGroup should be a Ts"):
            nap.TsGroup(np.arange(0, 200))

    @pytest.mark.parametrize(
        "test_dict, expectation",
        [
            (
                {"1": nap.Ts(np.arange(10)), "2": nap.Ts(np.arange(10))},
                does_not_raise(),
            ),
            ({"1": nap.Ts(np.arange(10)), 2: nap.Ts(np.arange(10))}, does_not_raise()),
            (
                {"1": nap.Ts(np.arange(10)), 1: nap.Ts(np.arange(10))},
                pytest.raises(
                    ValueError, match="Two dictionary keys contain the same integer"
                ),
            ),
            (
                {"1.": nap.Ts(np.arange(10)), 2: nap.Ts(np.arange(10))},
                pytest.raises(ValueError, match="All keys must be convertible"),
            ),
            ({-1: nap.Ts(np.arange(10)), 1: nap.Ts(np.arange(10))}, does_not_raise()),
            (
                {1.5: nap.Ts(np.arange(10)), 1: nap.Ts(np.arange(10))},
                pytest.raises(ValueError, match="All keys must have integer value"),
            ),
        ],
    )
    def test_initialize_from_dict(self, test_dict, expectation):
        with expectation:
            nap.TsGroup(test_dict)

    def test_create_empty_tsgroup(self):
        tsgroup = nap.TsGroup(data={}, time_support=nap.IntervalSet(0, 1))

        assert isinstance(tsgroup, nap.TsGroup)
        assert len(tsgroup) == 0
        # Need to make sure the metadata has the rate attribute
        assert "rate" in tsgroup.metadata.columns

    @pytest.mark.parametrize(
        "tsgroup",
        [
            nap.TsGroup({"1": nap.Ts(np.arange(10)), "2": nap.Ts(np.arange(10))}),
            nap.TsGroup({"1": nap.Ts(np.arange(10)), 2: nap.Ts(np.arange(10))}),
            nap.TsGroup({-1: nap.Ts(np.arange(10)), 1: nap.Ts(np.arange(10))}),
        ],
    )
    def test_metadata_len_match(self, tsgroup):
        assert tsgroup._metadata.shape[0] == len(tsgroup)

    def test_create_ts_group_from_array(self):
        with warnings.catch_warnings(record=True) as w:
            nap.TsGroup(
                {
                    0: np.arange(0, 200),
                    1: np.arange(0, 200, 0.5),
                    2: np.arange(0, 300, 0.2),
                }
            )
        assert (
            str(w[0].message)
            == "Elements should not be passed as <class 'numpy.ndarray'>. Default time units is seconds when creating the Ts object."
        )

    def test_create_ts_group_with_time_support(self, group):
        ep = nap.IntervalSet(start=0, end=100)
        tsgroup = nap.TsGroup(group, time_support=ep)
        np.testing.assert_array_almost_equal(tsgroup.time_support, ep)
        first = [tsgroup[i].index[0] for i in tsgroup]
        last = [tsgroup[i].index[-1] for i in tsgroup]
        assert np.all(first >= ep[0, 0])
        assert np.all(last <= ep[0, 1])

    def test_create_ts_group_with_empty_time_support(self):
        with pytest.raises(RuntimeError) as e_info:
            tmp = nap.TsGroup(
                {
                    0: nap.Ts(t=np.array([])),
                    1: nap.Ts(t=np.array([])),
                    2: nap.Ts(t=np.array([])),
                }
            )
        assert (
            str(e_info.value)
            == "Union of time supports is empty. Consider passing a time support as argument."
        )

    def test_create_ts_group_unknown_keyword(self, group):
        # metadata can no longer be passed as keyword arguments
        with pytest.raises(TypeError, match="unexpected keyword argument 'label'"):
            nap.TsGroup(group, label=["a", "b", "c"])
        with pytest.raises(
            TypeError, match="unexpected keyword argument 'bypass_check'"
        ):
            nap.TsGroup(group, time_support=nap.IntervalSet(0, 100), bypass_check=True)

    def test_create_ts_group_restricts_to_time_support(self, group):
        tsgroup = nap.TsGroup(group, time_support=nap.IntervalSet(0, 100))
        for i in group.keys():
            np.testing.assert_array_equal(tsgroup[i].t, group[i].t[group[i].t <= 100])

    def test_create_ts_group_with_metainfo(self, group):
        sr_info = pd.Series(index=[0, 1, 2], data=[0, 0, 0], name="sr")
        ar_info = np.ones(3) * 1
        tsgroup = nap.TsGroup(group, metadata={"sr": sr_info, "ar": ar_info})
        assert tsgroup._metadata.shape == (3, 3)
        np.testing.assert_array_almost_equal(tsgroup._metadata["sr"], sr_info.values)
        np.testing.assert_array_almost_equal(
            tsgroup._metadata.index, sr_info.index.values
        )
        np.testing.assert_array_almost_equal(tsgroup._metadata["ar"], ar_info)

    def test_copy(self, group):
        sr_info = pd.Series(index=[0, 1, 2], data=[0.5, 1.5, 2.5], name="sr")
        ar_info = np.ones(3) * 10
        tsgroup = nap.TsGroup(group, metadata={"sr": sr_info, "ar": ar_info})

        tsgroup_copy = tsgroup.copy()
        assert isinstance(tsgroup_copy, nap.TsGroup)
        assert len(tsgroup_copy) == len(tsgroup)
        assert tsgroup_copy.keys() == tsgroup.keys()

        # Verify that all Ts objects are the same
        for key in tsgroup.keys():
            np.testing.assert_array_equal(tsgroup_copy[key].index, tsgroup[key].index)
            # If it's a Tsd, also check values
            if hasattr(tsgroup[key], "values"):
                np.testing.assert_array_equal(
                    tsgroup_copy[key].values, tsgroup[key].values
                )

        # Verify that metadata matches
        assert tsgroup_copy._metadata == tsgroup._metadata

        # Verify that time support matches
        np.testing.assert_array_almost_equal(
            tsgroup_copy.time_support.values, tsgroup.time_support.values
        )

        # Verify that metadata columns are the same
        assert list(tsgroup_copy._metadata.columns) == list(tsgroup._metadata.columns)

        # Verify that it's a deep copy (modifying the copy doesn't affect original)
        tsgroup_copy["sr"] = np.array([100, 200, 300])
        assert not np.array_equal(tsgroup_copy.get_info("sr"), tsgroup.get_info("sr"))

    def test_keys(self, group):
        tsgroup = nap.TsGroup(group)
        assert tsgroup.keys() == [0, 1, 2]

    def test_rates_property(self, group):
        tsgroup = nap.TsGroup(group)
        np.testing.assert_array_almost_equal(tsgroup.rates, tsgroup._metadata["rate"])

    def test_items(self, group):
        tsgroup = nap.TsGroup(group)
        items = tsgroup.items()
        assert isinstance(items, list)
        for i, it in items:
            pd.testing.assert_series_equal(tsgroup[i].as_series(), it.as_series())

    def test_items(self, group):
        tsgroup = nap.TsGroup(group)
        values = tsgroup.values()
        assert isinstance(values, list)
        for i, it in enumerate(values):
            pd.testing.assert_series_equal(tsgroup[i].as_series(), it.as_series())

    def test_slicing(self, group):
        tsgroup = nap.TsGroup(group)
        assert isinstance(tsgroup[0], nap.Ts)
        pd.testing.assert_series_equal(group[0].as_series(), tsgroup[0].as_series())
        assert isinstance(tsgroup[[0, 2]], nap.TsGroup)
        assert len(tsgroup[[0, 2]]) == 2
        assert tsgroup[[0, 2]].keys() == [0, 2]

    def test_slicing_error(self, group):
        tsgroup = nap.TsGroup(group)
        with pytest.raises(Exception):
            tmp = tsgroup[4]

    def test_get_rate(self, group):
        tsgroup = nap.TsGroup(group)
        rate = tsgroup._metadata["rate"]
        np.testing.assert_array_almost_equal(rate, tsgroup.get_info("rate"))

    def test_restrict(self, group):
        tsgroup = nap.TsGroup(group)
        ep = nap.IntervalSet(start=0, end=100)
        tsgroup2 = tsgroup.restrict(ep)
        first = [tsgroup2[i].index[0] for i in tsgroup2]
        last = [tsgroup2[i].index[-1] for i in tsgroup2]
        assert np.all(first >= ep[0, 0])
        assert np.all(last <= ep[0, 1])

    def test_value_from(self, group):
        tsgroup = nap.TsGroup(group)
        tsd = nap.Tsd(t=np.arange(0, 300, 0.1), d=np.arange(3000))
        tsgroup2 = tsgroup.value_from(tsd)
        np.testing.assert_array_almost_equal(tsgroup2[0].values, np.arange(0, 2000, 10))
        np.testing.assert_array_almost_equal(tsgroup2[1].values, np.arange(0, 2000, 5))
        np.testing.assert_array_almost_equal(tsgroup2[2].values, np.arange(0, 3000, 2))

    def test_value_from_raise_type_errors(self, group):
        tsgroup = nap.TsGroup(group)
        tsd = nap.Tsd(t=np.arange(0, 300, 0.1), d=np.arange(3000))

        with pytest.raises(
            TypeError,
            match=r"First argument should be an instance of Tsd, TsdFrame or TsdTensor",
        ):
            tsgroup.value_from(tsd={})

        with pytest.raises(
            TypeError, match=r"Argument ep should be of type IntervalSet or None"
        ):
            tsgroup.value_from(tsd=tsd, ep={})

        with pytest.raises(
            ValueError,
            match=r"Argument mode should be 'closest', 'before', or 'after'. 1 provided instead.",
        ):
            tsgroup.value_from(tsd=tsd, mode=1)

    @pytest.mark.parametrize("mode", ["before", "closest", "after"])
    def test_value_from_tsd_mode(self, group, mode):
        # case 1: tim-stamps form tsd are subset of time-stamps of tsd2
        # In this case all modes should do the same thing
        tsgroup = nap.TsGroup(group)
        tsd = nap.Tsd(t=np.arange(0, 300, 0.1), d=np.arange(3000))
        tsgroup2 = tsgroup.value_from(tsd, mode=mode)
        assert len(tsgroup) == len(tsgroup2)
        np.testing.assert_array_almost_equal(tsgroup2[0].values, np.arange(0, 2000, 10))
        np.testing.assert_array_almost_equal(tsgroup2[1].values, np.arange(0, 2000, 5))
        np.testing.assert_array_almost_equal(tsgroup2[2].values, np.arange(0, 3000, 2))

        # case2: timestamps of tsd (integers) are not subset of that of tsd2.
        tsd2 = nap.Tsd(t=np.arange(0.0, 300.3, 0.3), d=np.random.rand(1002))

        tsgroup2 = tsgroup.value_from(tsd2, mode=mode)
        # loop over epochs
        for iset in tsd.time_support:
            single_ep_tsgroup = tsgroup.restrict(iset)
            single_ep_tsgroup2 = tsgroup2.restrict(iset)
            single_ep_tsd2 = tsd2.restrict(iset)

            for idx, ts in single_ep_tsgroup.items():
                ts2 = single_ep_tsgroup2[idx]
                # extract the indices with searchsorted.
                if mode == "before":
                    expected_idx = (
                        np.searchsorted(single_ep_tsd2.t, ts.t, side="right") - 1
                    )
                    # check that times are actually before
                    assert np.all(single_ep_tsd2.t[expected_idx] <= ts2.t)
                    # check that subsequent are after
                    assert np.all(single_ep_tsd2.t[expected_idx[:-1] + 1] > ts2.t[:-1])
                    valid = np.ones(len(ts), dtype=bool)
                elif mode == "after":
                    expected_idx = np.searchsorted(single_ep_tsd2.t, ts.t, side="left")
                    # avoid border errors with searchsorted
                    valid = expected_idx < len(single_ep_tsd2)
                    # check that times are actually before
                    assert np.all(single_ep_tsd2.t[expected_idx[valid]] >= ts2.t[valid])
                    # check that subsequent are after
                    assert np.all(single_ep_tsd2.t[expected_idx[1:] - 1] < ts2.t[1:])
                    expected_idx = expected_idx[valid]
                else:
                    before = np.searchsorted(single_ep_tsd2.t, ts.t, side="right") - 1
                    after = np.searchsorted(single_ep_tsd2.t, ts.t, side="left")
                    dt_before = np.abs(single_ep_tsd2.t[before] - ts.t)
                    # void border errors with searchsorted
                    valid = after < len(single_ep_tsd2)
                    dt_after = np.abs(single_ep_tsd2.t[after[valid]] - ts.t[valid])
                    expected_idx = before[valid].copy()
                    # by default if equi-distance, it assigned to after.
                    expected_idx[dt_after <= dt_before[valid]] = after[valid][
                        dt_after <= dt_before[valid]
                    ]
                np.testing.assert_array_equal(
                    single_ep_tsd2.d[expected_idx], ts2.d[valid]
                )
                np.testing.assert_array_equal(ts.t, ts2.t)

    def test_value_from_with_restrict(self, group):
        tsgroup = nap.TsGroup(group)
        tsd = nap.Tsd(t=np.arange(0, 300, 0.1), d=np.arange(3000))
        ep = nap.IntervalSet(start=0, end=100)
        tsgroup2 = tsgroup.value_from(tsd, ep)
        np.testing.assert_array_almost_equal(tsgroup2[0].values, np.arange(0, 1010, 10))
        np.testing.assert_array_almost_equal(tsgroup2[1].values, np.arange(0, 1005, 5))
        np.testing.assert_array_almost_equal(tsgroup2[2].values, np.arange(0, 1002, 2))

    @pytest.mark.parametrize(
        "ep",
        [
            None,
            nap.IntervalSet(start=0, end=50),
            nap.IntervalSet(start=0, end=100),
            nap.IntervalSet(start=0, end=300),
            nap.IntervalSet(start=[0, 120], end=[50, 221]),
            nap.IntervalSet(start=[20, 201], end=[150, 300]),
        ],
    )
    @pytest.mark.parametrize("bin_size", [None, 1.0, 1, 0.1])
    @pytest.mark.parametrize("metadata", [None, {"label": ["a", "b", "c"]}])
    def test_count(self, group, ep, bin_size, metadata):
        tsgroup = nap.TsGroup(group, time_support=ep, metadata=metadata)
        dt = np.sum(tsgroup.time_support.end - tsgroup.time_support.start)

        count = tsgroup.count(bin_size)

        res = [[] for _ in range(len(tsgroup))]
        for s, e in tsgroup.time_support.values:
            if (bin_size is None) or (bin_size > (e - s)):
                nbins = 2
                # add 1E-6 to make final bin inclusive, like jitrestrict_with_count
                bin_edges = np.array([s, e + 1e-6])
            else:
                # define bin edges like jitcount
                lbound = s
                bin_edges = [lbound]
                while lbound < e:
                    lbound += bin_size
                    lbound = np.round(lbound, 9)
                    bin_edges.append(lbound)

                nbins = int(np.ceil((e - s + bin_size) / bin_size))

            for u in tsgroup:
                # use digitize so last bin is closed on the right edge
                members = np.digitize(tsgroup[u].t, bin_edges)
                # exclude out of bounds bins
                members = members[(members > 0) & (members < nbins)]
                # ensure number of bins returned is nbins
                counts = np.bincount(members, minlength=nbins)
                res[u].extend(counts[1:])  # exclude bin 0 which is empty

        res = np.array(res).T
        np.testing.assert_array_almost_equal(count.values, res)
        # check metadata
        if metadata is not None:
            np.testing.assert_array_equal(
                tsgroup.get_info("label"), count.get_info("label")
            )

        # check dtype
        count = tsgroup.count(bin_size, dtype=np.int16)
        assert count.dtype == np.dtype(np.int16)

    @pytest.mark.parametrize(
        "ep",
        [
            None,
            nap.IntervalSet(start=0, end=50),
            nap.IntervalSet(start=0, end=100),
            nap.IntervalSet(start=0, end=300),
            nap.IntervalSet(start=[0, 120], end=[50, 221]),
            nap.IntervalSet(start=[20, 201], end=[150, 300]),
        ],
    )
    @pytest.mark.parametrize("bin_size", [None, 1.0, 1, 0.1])
    @pytest.mark.parametrize("metadata", [None, {"label": ["a", "b", "c"]}])
    def test_count_with_ep(self, group, ep, bin_size, metadata):
        tsgroup = nap.TsGroup(group, metadata=metadata)

        count = tsgroup.count(bin_size=bin_size, ep=ep)
        if ep is None:
            ep = tsgroup.time_support
        dt = np.sum(ep.end - ep.start)

        res = [[] for _ in range(len(tsgroup))]
        for s, e in ep.values:
            if (bin_size is None) or (bin_size > (e - s)):
                nbins = 2
                # add 1E-6 to make final bin inclusive, like jitrestrict_with_count
                bin_edges = np.array([s, e + 1e-6])
            else:
                # define bin edges like jitcount
                lbound = s
                bin_edges = [lbound]
                while lbound < e:
                    lbound += bin_size
                    lbound = np.round(lbound, 9)
                    bin_edges.append(lbound)

                nbins = int(np.ceil((e - s + bin_size) / bin_size))

            for u in tsgroup:
                # use digitize so last bin is closed on the right edge
                members = np.digitize(tsgroup[u].t, bin_edges)
                # exclude out of bounds bins
                members = members[(members > 0) & (members < nbins)]
                # ensure number of bins returned is nbins
                counts = np.bincount(members, minlength=nbins)
                res[u].extend(counts[1:])  # exclude bin 0 which is empty

        res = np.array(res).T
        np.testing.assert_array_almost_equal(count.values, res)
        # check metadata
        if metadata is not None:
            np.testing.assert_array_equal(
                tsgroup.get_info("label"), count.get_info("label")
            )

    def test_count_time_units(self, group):
        ep = nap.IntervalSet(start=0, end=100)
        tsgroup = nap.TsGroup(group, time_support=ep)
        for b, tu in zip([1, 1e3, 1e6], ["s", "ms", "us"]):
            count = tsgroup.count(b, time_units=tu)
            np.testing.assert_array_almost_equal(
                count.loc[0].values[0:-1].flatten(), np.ones(len(count) - 1)
            )
            np.testing.assert_array_almost_equal(
                count.loc[1].values[0:-1].flatten(), np.ones(len(count) - 1) * 2
            )
            np.testing.assert_array_almost_equal(
                count.loc[2].values[0:-1].flatten(), np.ones(len(count) - 1) * 5
            )

    def test_count_errors(self, group):
        tsgroup = nap.TsGroup(group)
        with pytest.raises(TypeError):
            tsgroup.count(bin_size={})

        with pytest.raises(TypeError):
            tsgroup.count(ep={})

        with pytest.raises(ValueError):
            tsgroup.count(bin_size=1, time_units={})

    def test_get_interval(self, group):
        tsgroup = nap.TsGroup(group)
        tsgroup2 = tsgroup.get(10, 20)

        assert isinstance(tsgroup2, nap.TsGroup)

        assert all(
            map(lambda x: len(x[0]) == x[1], zip(tsgroup2.values(), [11, 21, 51]))
        )

        for a, b in zip(tsgroup.values(), tsgroup2.values()):
            np.testing.assert_array_almost_equal(
                a.t[np.searchsorted(a.t, 10) : np.searchsorted(a.t, 20, "right")], b.t
            )

        np.testing.assert_array_almost_equal(
            tsgroup.time_support.values,
            tsgroup2.time_support.values,
        )

        tsgroup3 = tsgroup.get(10)

        assert isinstance(tsgroup2, nap.TsGroup)

        assert all(map(lambda x: len(x) == 1, tsgroup3.values()))

        assert all(map(lambda x: x.t[0] == 10.0, tsgroup3.values()))

        with pytest.raises(Exception):
            tsgroup.get(20, 10)

        with pytest.raises(Exception):
            tsgroup.get(10, [20])

        with pytest.raises(Exception):
            tsgroup.get([10], 20)

    def test_threshold_slicing(self, group):
        sr_info = pd.Series(index=[0, 1, 2], data=[0, 1, 2], name="sr")
        tsgroup = nap.TsGroup(group, metadata={"sr": sr_info})
        assert tsgroup.getby_threshold("sr", 1).keys() == [2]
        assert tsgroup.getby_threshold("sr", 1, ">").keys() == [2]
        assert tsgroup.getby_threshold("sr", 1, "<").keys() == [0]
        assert tsgroup.getby_threshold("sr", 1, ">=").keys() == [1, 2]
        assert tsgroup.getby_threshold("sr", 1, "<=").keys() == [0, 1]

    def test_threshold_error(self, group):
        sr_info = pd.Series(index=[0, 1, 2], data=[0, 1, 2], name="sr")
        tsgroup = nap.TsGroup(group, metadata={"sr": sr_info})
        op = "!="
        with pytest.raises(RuntimeError) as e_info:
            tsgroup.getby_threshold("sr", 1, op)
        assert str(e_info.value) == "Operation {} not recognized.".format(op)

    def test_intervals_slicing(self, group):
        sr_info = pd.Series(index=[0, 1, 2], data=[0, 1, 2], name="sr")
        tsgroup = nap.TsGroup(group, metadata={"sr": sr_info})
        lgroup, bincenter = tsgroup.getby_intervals("sr", [0, 1, 2])
        np.testing.assert_array_almost_equal(bincenter, np.array([0.5, 1.5]))
        assert lgroup[0].keys() == [0]
        assert lgroup[1].keys() == [1]

    def test_category_slicing(self, group):
        sr_info = pd.Series(index=[0, 1, 2], data=["a", "a", "b"], name="sr")
        tsgroup = nap.TsGroup(group, metadata={"sr": sr_info})
        dgroup = tsgroup.getby_category("sr")
        assert isinstance(dgroup, dict)
        assert list(dgroup.keys()) == ["a", "b"]
        assert dgroup["a"].keys() == [0, 1]
        assert dgroup["b"].keys() == [2]

    def test_to_tsd(self, group):
        t = []
        d = []
        group = {}
        for i in range(3):
            t.append(np.sort(np.random.rand(10) * 100))
            d.append(np.ones(10) * i)
            group[i] = nap.Ts(t=t[-1])

        times = np.array(t).flatten()
        data = np.array(d).flatten()
        idx = np.argsort(times)
        times = times[idx]
        data = data[idx]

        tsgroup = nap.TsGroup(group)

        tsd = tsgroup.to_tsd()

        np.testing.assert_array_almost_equal(tsd.index, times)
        np.testing.assert_array_almost_equal(tsd.values, data)

        alpha = np.random.randn(3)
        tsgroup.set_info(alpha=alpha)
        tsd2 = tsgroup.to_tsd("alpha")
        np.testing.assert_array_almost_equal(tsd2.index, times)
        np.testing.assert_array_almost_equal(
            tsd2.values, np.array([alpha[int(i)] for i in data])
        )

        tsd3 = tsgroup.to_tsd(alpha)
        np.testing.assert_array_almost_equal(tsd3.index, times)
        np.testing.assert_array_almost_equal(
            tsd3.values, np.array([alpha[int(i)] for i in data])
        )

        beta = pd.Series(index=np.arange(3), data=np.random.randn(3))
        tsd4 = tsgroup.to_tsd(beta)
        np.testing.assert_array_almost_equal(tsd4.index, times)
        np.testing.assert_array_almost_equal(
            tsd4.values, np.array([beta[int(i)] for i in data])
        )

    def test_to_tsd_runtime_errors(self, group):
        tsgroup = nap.TsGroup(group)

        with pytest.raises(Exception) as e_info:
            tsgroup.to_tsd(
                pd.Series(
                    index=np.arange(len(tsgroup) + 1), data=np.arange(len(tsgroup) + 1)
                )
            )
        assert str(e_info.value) == "Index are not equals"

        with pytest.raises(Exception) as e_info:
            tsgroup.to_tsd(np.arange(len(tsgroup) + 1))
        assert str(e_info.value) == "Values is not the same length."

        with pytest.raises(Exception) as e_info:
            tsgroup.to_tsd("error")
        assert str(e_info.value) == "Key error not in metadata of TsGroup"

        with pytest.raises(Exception) as e_info:
            tsgroup.to_tsd(dict)
        assert (
            str(e_info.value)
            == """Unknown argument format. Must be pandas.Series, numpy.ndarray or a string from one of the following values : [rate]"""
        )

        tsgroup.set_info(alpha=np.random.rand(len(tsgroup)))

        with pytest.raises(Exception) as e_info:
            tsgroup.to_tsd(dict)
        assert (
            str(e_info.value)
            == """Unknown argument format. Must be pandas.Series, numpy.ndarray or a string from one of the following values : [rate, alpha]"""
        )

    def test_trial_count(self, group):
        tsgroup = nap.TsGroup(group)
        ep = nap.IntervalSet(
            start=np.arange(0, 100, 20), end=np.arange(0, 100, 20) + np.arange(0, 10, 2)
        )

        expected = np.ones((len(group), len(ep), 8)) * np.nan
        for i, k in zip(range(len(ep)), range(2, 10, 2)):
            expected[:, i, 0:k] = 1
        for i, k in zip(range(len(group)), [1, 2, 5]):
            expected[i] *= k

        tensor = tsgroup.trial_count(ep, bin_size=1)
        np.testing.assert_array_almost_equal(tensor, expected)

        tensor = tsgroup[[0]].trial_count(ep, bin_size=1)
        np.testing.assert_array_almost_equal(tensor, expected[0:1])

        tensor = tsgroup.trial_count(ep, bin_size=1, align="start")
        np.testing.assert_array_almost_equal(tensor, expected)

        tensor = tsgroup.trial_count(ep, bin_size=1, align="end")
        np.testing.assert_array_almost_equal(tensor, np.flip(expected, axis=2))

        tensor = tsgroup.trial_count(ep, bin_size=1, time_unit="s")
        np.testing.assert_array_almost_equal(tensor, expected)

        tensor = tsgroup.trial_count(ep, bin_size=1e3, time_unit="ms")
        np.testing.assert_array_almost_equal(tensor, expected)

        tensor = tsgroup.trial_count(ep, bin_size=1e6, time_unit="us")
        np.testing.assert_array_almost_equal(tensor, expected)

        tensor = tsgroup.trial_count(ep, bin_size=1, align="start", padding_value=-1)
        expected[np.isnan(expected)] = -1
        np.testing.assert_array_almost_equal(tensor, expected)

    @pytest.mark.parametrize(
        "ep, bin_size, align, padding_value, time_unit, expectation",
        [
            ([], 1, "start", np.nan, "s", "Argument ep should be of type IntervalSet"),
            (
                nap.IntervalSet(0, 1),
                "a",
                "start",
                np.nan,
                "s",
                "bin_size should be of type int or float",
            ),
            (
                nap.IntervalSet(0, 1),
                1,
                "a",
                np.nan,
                "s",
                "align should be 'start' or 'end'",
            ),
            (
                nap.IntervalSet(0, 1),
                1,
                "start",
                np.nan,
                1,
                "time_unit should be 's', 'ms' or 'us'",
            ),
        ],
    )
    def test_trial_count_runtime_errors(
        self, group, ep, bin_size, align, padding_value, time_unit, expectation
    ):
        tsgroup = nap.TsGroup(group)
        with pytest.raises(RuntimeError, match=re.escape(expectation)):
            tsgroup.trial_count(ep, bin_size, align, padding_value, time_unit)

    @pytest.mark.parametrize(
        "align, expectation",
        [
            ("a", "align should be 'start', 'center' or 'end'"),
        ],
    )
    def test_time_diff_runtime_errors(self, group, align, expectation):
        tsgroup = nap.TsGroup(group)
        with pytest.raises(RuntimeError, match=re.escape(expectation)):
            tsgroup.time_diff(align=align)

    @pytest.mark.parametrize(
        "epochs, expectation",
        [
            (nap.IntervalSet(0, 40), does_not_raise()),
            (None, does_not_raise()),
            (
                [0, 40],
                pytest.raises(
                    TypeError, match="epochs should be an object of type IntervalSet"
                ),
            ),
        ],
    )
    def test_time_diff_epoch_error(self, group, epochs, expectation):
        tsgroup = nap.TsGroup(group)
        with expectation:
            tsgroup.time_diff(epochs=epochs)

    @pytest.mark.parametrize(
        "align, epochs, expectation",
        [
            # default arguments
            (
                None,
                None,
                {
                    0: nap.Tsd(d=np.ones(199), t=np.arange(0.5, 199.5)),
                    1: nap.Tsd(d=np.full(399, 0.5), t=np.arange(0.25, 199.5, 0.5)),
                    2: nap.Tsd(d=np.full(1499, 0.2), t=np.arange(0.1, 299.8, 0.2)),
                },
            ),
            # empty time support
            (
                "start",
                nap.IntervalSet(start=[], end=[]),
                {i: nap.Tsd(d=[], t=[]) for i in range(3)},
            ),
            # empty epochs
            (
                "start",
                nap.IntervalSet(start=[10, 50, 300], end=[20, 60, 310]),
                {
                    0: nap.Tsd(
                        d=np.ones(20),
                        t=np.concatenate([np.arange(10, 20), np.arange(50, 60)]),
                    ),
                    1: nap.Tsd(
                        d=np.full(40, 0.5),
                        t=np.concatenate(
                            [np.arange(10, 20, 0.5), np.arange(50, 60, 0.5)]
                        ),
                    ),
                    2: nap.Tsd(
                        d=np.full(100, 0.2),
                        t=np.concatenate(
                            [np.arange(10, 20, 0.2), np.arange(50, 60, 0.2)]
                        ),
                    ),
                },
            ),
            # single epoch
            (
                "start",
                nap.IntervalSet(start=[10, 50]),
                {
                    0: nap.Tsd(d=np.ones(40), t=np.arange(10, 50)),
                    1: nap.Tsd(d=np.full(80, 0.5), t=np.arange(10, 50, 0.5)),
                    2: nap.Tsd(d=np.full(200, 0.2), t=np.arange(10, 50, 0.2)),
                },
            ),
            # single point in epochs
            (
                "start",
                nap.IntervalSet(start=[10, 50, 299.8], end=[20, 60, 300]),
                {
                    0: nap.Tsd(
                        d=np.ones(20),
                        t=np.concatenate([np.arange(10, 20), np.arange(50, 60)]),
                    ),
                    1: nap.Tsd(
                        d=np.full(40, 0.5),
                        t=np.concatenate(
                            [np.arange(10, 20, 0.5), np.arange(50, 60, 0.5)]
                        ),
                    ),
                    2: nap.Tsd(
                        d=np.full(100, 0.2),
                        t=np.concatenate(
                            [np.arange(10, 20, 0.2), np.arange(50, 60, 0.2)]
                        ),
                    ),
                },
            ),
            # two points in epochs
            (
                "start",
                nap.IntervalSet(start=[10, 50, 299.6], end=[20, 60, 300]),
                {
                    0: nap.Tsd(
                        d=np.ones(20),
                        t=np.concatenate([np.arange(10, 20), np.arange(50, 60)]),
                    ),
                    1: nap.Tsd(
                        d=np.full(40, 0.5),
                        t=np.concatenate(
                            [np.arange(10, 20, 0.5), np.arange(50, 60, 0.5)]
                        ),
                    ),
                    2: nap.Tsd(
                        d=np.full(101, 0.2),
                        t=np.concatenate(
                            [np.arange(10, 20, 0.2), np.arange(50, 60, 0.2), [299.6]]
                        ),
                    ),
                },
            ),
        ],
    )
    def test_time_diff(self, group, align, epochs, expectation):
        tsgroup = nap.TsGroup(group)

        if align is None:
            actual = tsgroup.time_diff(epochs=epochs)
        else:
            actual = tsgroup.time_diff(align=align, epochs=epochs)

        assert isinstance(actual, dict)
        assert len(actual) == len(tsgroup)
        assert len(actual) == len(expectation)

        for ts_idx in tsgroup.index:
            assert ts_idx in actual
            assert isinstance(actual[ts_idx], nap.Tsd)
            np.testing.assert_array_almost_equal(
                actual[ts_idx].times(), expectation[ts_idx].times()
            )
            np.testing.assert_array_almost_equal(
                actual[ts_idx].values, expectation[ts_idx].values
            )

    def test_save_npz(self, group):
        group = {
            0: nap.Tsd(t=np.arange(0, 20), d=np.random.rand(20)),
            1: nap.Tsd(t=np.arange(0, 20, 0.5), d=np.random.rand(40)),
            2: nap.Tsd(t=np.arange(0, 10, 0.2), d=np.random.rand(50)),
        }

        tsgroup = nap.TsGroup(
            group,
            metadata={
                "meta": np.arange(len(group), dtype=np.int64),
                "meta2": np.array(["a", "b", "c"]),
            },
        )

        with pytest.raises(TypeError) as e:
            tsgroup.save(dict)

        with pytest.raises(RuntimeError) as e:
            tsgroup.save("./")
        assert str(e.value) == "Invalid filename input. {} is directory.".format(
            Path("./").resolve()
        )

        fake_path = "./fake/path"
        with pytest.raises(RuntimeError) as e:
            tsgroup.save(fake_path + "/file.npz")
        assert str(e.value) == "Path {} does not exist.".format(
            Path(fake_path).resolve()
        )

        tsgroup.save("tsgroup.npz")
        assert "tsgroup.npz" in [f.name for f in Path(".").iterdir()]

        tsgroup.save("tsgroup2")
        assert "tsgroup2.npz" in [f.name for f in Path(".").iterdir()]

        file = np.load("tsgroup.npz", allow_pickle=False)

        keys = list(file.keys())
        for k in ["t", "d", "start", "end", "index", "_metadata"]:
            assert k in keys

        metadata = _deserialize_metadata(file["_metadata"].item())
        for k in ["meta", "meta2"]:
            assert k in metadata

        times = []
        index = []
        data = []
        for n in group.keys():
            times.append(group[n].index)
            index.append(np.ones(len(group[n])) * n)
            data.append(group[n].values)
        times = np.hstack(times)
        index = np.hstack(index)
        data = np.hstack(data)
        # timestamps shared by several units are saved in key order
        idx = np.argsort(times, kind="stable")
        times = times[idx]
        data = data[idx]
        index = index[idx]

        np.testing.assert_array_almost_equal(file["start"], tsgroup.time_support.start)
        np.testing.assert_array_almost_equal(file["end"], tsgroup.time_support.end)
        np.testing.assert_array_almost_equal(file["t"], times)
        np.testing.assert_array_almost_equal(file["d"], data)
        np.testing.assert_array_almost_equal(file["index"], index)
        np.testing.assert_array_almost_equal(
            metadata["meta"], np.arange(len(group), dtype=np.int64)
        )
        assert np.all(metadata["meta2"] == np.array(["a", "b", "c"]))
        file.close()

        tsgroup3 = nap.TsGroup(
            {
                0: nap.Ts(t=np.arange(0, 20)),
            }
        )
        tsgroup3.save("tsgroup3")

        with np.load("tsgroup3.npz") as file:
            assert "d" not in list(file.keys())
            np.testing.assert_array_almost_equal(file["t"], tsgroup3[0].index)

        Path("tsgroup.npz").unlink()
        Path("tsgroup2.npz").unlink()
        Path("tsgroup3.npz").unlink()

    @pytest.mark.parametrize(
        "keys, expectation",
        [
            (1, does_not_raise()),
            ([1, 2], does_not_raise()),
            ([1, 2], does_not_raise()),
            (np.array([1, 2]), does_not_raise()),
            (np.array([False, True, True]), does_not_raise()),
            ([False, True, True], does_not_raise()),
            (True, does_not_raise()),
            (4, pytest.raises(KeyError, match="Key 4 not in group index.")),
            (
                [3, 4],
                pytest.raises(KeyError, match=r"Key \[3, 4\] not in group index."),
            ),
            ([2, 3], pytest.raises(KeyError, match=r"Key \[3\] not in group index.")),
        ],
    )
    def test_indexing_type(self, group, keys, expectation):
        ts_group = nap.TsGroup(group)
        with expectation:
            out = ts_group[keys]

    def test_setitem_metadata_vals(self, group):
        group = nap.TsGroup(group)
        group["a"] = np.arange(len(group))
        assert all(group._metadata["a"] == np.arange(len(group)))

    def test_setitem_metadata_twice(self, group):
        group = nap.TsGroup(group)
        group["a"] = np.arange(len(group))
        group["a"] = np.arange(len(group)) + 10
        assert all(group._metadata["a"] == np.arange(len(group)) + 10)

    def test_getitem_ts_object(self, ts_group):
        assert isinstance(ts_group[1], nap.Ts)

    @pytest.mark.parametrize(
        "bool_idx",
        [
            [True, False],
            [False, True],
            [True, True],
            np.array([True, False], dtype=bool),
            np.array([False, True], dtype=bool),
            np.array([True, True], dtype=bool),
        ],
    )
    def test_getitem_bool_indexing(self, bool_idx, ts_group):
        out = ts_group[bool_idx]
        assert isinstance(out, nap.TsGroup)
        assert len(out) == sum(bool_idx)
        idx = np.where(bool_idx)[0]
        if len(idx) == 1:
            slc = slice(idx[0], idx[0] + 1)
        else:
            slc = slice(0, 2)
        assert all(out.keys()[i] == ts_group.keys()[slc][i] for i in range(len(idx)))
        for key_i in np.where(bool_idx)[0]:
            key = ts_group.keys()[key_i]
            assert np.all(out[[key]].rates == ts_group._metadata.loc[key]["rate"])
            assert np.all(out[[key]].meta == ts_group._metadata.loc[key]["meta"])
            assert np.all(out[key].t == ts_group[key].t)

    @pytest.mark.parametrize(
        "idx",
        [
            [1],
            [2],
            [1, 2],
            [2, 1],
            np.array([1]),
            np.array([2]),
            np.array([1, 2]),
            np.array([2, 1]),
        ],
    )
    def test_getitem_int_indexing(self, idx, ts_group):
        out = ts_group[idx]
        # check that sorting keys doesn't make a diff
        srt_idx = np.sort(idx)
        assert isinstance(out, nap.TsGroup)
        assert np.all(out.rates == ts_group[srt_idx].rates)
        assert np.all(out.meta == ts_group[srt_idx].meta)
        for k in idx:
            assert np.all(out[k].t == ts_group[k].t)

    def test_getitem_metadata_direct(self, ts_group):
        assert np.all(ts_group.rates == np.array([10 / 9, 5 / 9]))

    def test_getitem_key_error(self, ts_group):
        with pytest.raises(KeyError, match="Key nonexistent not in group index."):
            _ = ts_group["nonexistent"]

    def test_getitem_attribute_error(self, ts_group):
        with pytest.raises(AttributeError, match="'TsGroup' object has no attribute"):
            _ = ts_group.nonexistent_metadata

    @pytest.mark.parametrize(
        "bool_idx, expectation",
        [
            (
                np.ones((3,), dtype=bool),
                pytest.raises(IndexError, match="Boolean index length must be equal"),
            ),
            (
                np.ones((2, 1), dtype=bool),
                pytest.raises(IndexError, match="Only 1-dimensional boolean indices"),
            ),
            (
                np.array(True),
                pytest.raises(IndexError, match="Only 1-dimensional boolean indices"),
            ),
        ],
    )
    def test_getitem_boolean_fail(self, ts_group, bool_idx, expectation):
        with expectation:
            out = ts_group[bool_idx]

    def test_merge_complete(self, ts_group):
        with pytest.raises(TypeError, match="Input at positions(.*)are not TsGroup!"):
            nap.TsGroup.merge_group(ts_group, str, dict)

        ts_group2 = nap.TsGroup(
            {
                3: nap.Ts(t=np.arange(15)),
                4: nap.Ts(t=np.arange(20)),
            },
            time_support=ts_group.time_support,
            metadata={"meta": np.array([12, 13])},
        )
        merged = ts_group.merge(ts_group2)
        assert len(merged) == 4
        assert np.all(merged.keys() == np.array([1, 2, 3, 4]))
        assert np.all(merged.meta == np.array([10, 11, 12, 13]))
        np.testing.assert_equal(merged.metadata_columns, ts_group.metadata_columns)

    @pytest.mark.parametrize(
        "col_name, ignore_metadata, expectation",
        [
            ("meta", False, does_not_raise()),
            ("meta", True, does_not_raise()),
            (
                "wrong_name",
                False,
                pytest.raises(
                    ValueError,
                    match="TsGroup at position 2 has different metadata columns.*",
                ),
            ),
            ("wrong_name", True, does_not_raise()),
        ],
    )
    def test_merge_metadata(self, ts_group, col_name, ignore_metadata, expectation):
        metadata = pd.DataFrame([12, 13], index=[3, 4], columns=[col_name])
        ts_group2 = nap.TsGroup(
            {
                3: nap.Ts(t=np.arange(15)),
                4: nap.Ts(t=np.arange(20)),
            },
            time_support=ts_group.time_support,
            metadata=metadata,
        )

        with expectation:
            merged = ts_group.merge(ts_group2, ignore_metadata=ignore_metadata)

        if ignore_metadata:
            assert merged.metadata_columns[0] == "rate"
        elif col_name == "meta":
            np.testing.assert_equal(merged.metadata_columns, ts_group.metadata_columns)

    @pytest.mark.parametrize(
        "index, reset_index, expectation",
        [
            (
                np.array([1, 2]),
                False,
                pytest.raises(
                    ValueError, match="TsGroup at position 2 has overlapping keys.*"
                ),
            ),
            (np.array([1, 2]), True, does_not_raise()),
            (np.array([3, 4]), False, does_not_raise()),
            (np.array([3, 4]), True, does_not_raise()),
        ],
    )
    def test_merge_index(self, ts_group, index, reset_index, expectation):
        ts_group2 = nap.TsGroup(
            dict(zip(index, [nap.Ts(t=np.arange(15)), nap.Ts(t=np.arange(20))])),
            time_support=ts_group.time_support,
            metadata={"meta": np.array([12, 13])},
        )

        with expectation:
            merged = ts_group.merge(ts_group2, reset_index=reset_index)

        if reset_index:
            assert np.all(merged.keys() == np.arange(4))
        elif np.all(index == np.array([3, 4])):
            assert np.all(merged.keys() == np.array([1, 2, 3, 4]))

    @pytest.mark.parametrize(
        "time_support, reset_time_support, expectation",
        [
            (None, False, does_not_raise()),
            (None, True, does_not_raise()),
            (
                nap.IntervalSet(start=0, end=1),
                False,
                pytest.raises(
                    ValueError,
                    match="TsGroup at position 2 has different time support.*",
                ),
            ),
            (nap.IntervalSet(start=0, end=1), True, does_not_raise()),
        ],
    )
    def test_merge_time_support(
        self, ts_group, time_support, reset_time_support, expectation
    ):
        if time_support is None:
            time_support = ts_group.time_support

        ts_group2 = nap.TsGroup(
            {
                3: nap.Ts(t=np.arange(15)),
                4: nap.Ts(t=np.arange(20)),
            },
            time_support=time_support,
            metadata={"meta": np.array([12, 13])},
        )

        with expectation:
            merged = ts_group.merge(ts_group2, reset_time_support=reset_time_support)

        if reset_time_support:
            np.testing.assert_array_almost_equal(
                ts_group.time_support.as_units("s").to_numpy(),
                merged.time_support.as_units("s").to_numpy(),
            )


def test_pickling(ts_group):
    """Test that pikling works as expected."""
    # pickle and unpickle ts_group
    pickled_obj = pickle.dumps(ts_group)
    unpickled_obj = pickle.loads(pickled_obj)

    # Ensure the type is the same
    assert type(ts_group) is type(unpickled_obj), "Types are different"

    # Ensure that TsGroup have same len
    assert len(ts_group) == len(unpickled_obj)

    # Ensure that metadata content is the same
    assert np.all(unpickled_obj._metadata.keys() == ts_group._metadata.keys())
    for key in ts_group._metadata.keys():
        assert np.all(unpickled_obj._metadata[key] == ts_group._metadata[key])

    # Ensure that metadata columns are the same
    assert np.all(unpickled_obj._metadata.columns == ts_group._metadata.columns)

    # Ensure that the Ts are the same
    assert all(
        [
            np.all(ts_group[key].t == unpickled_obj[key].t)
            for key in unpickled_obj.keys()
        ]
    )

    # Ensure time support is the same
    assert np.all(ts_group.time_support == unpickled_obj.time_support)


@pytest.mark.parametrize(
    "dtype, expectation",
    [
        (None, does_not_raise()),
        (float, does_not_raise()),
        (int, does_not_raise()),
        (np.int32, does_not_raise()),
        (np.int64, does_not_raise()),
        (np.float32, does_not_raise()),
        (np.float64, does_not_raise()),
        (1, pytest.raises(ValueError, match=f"1 is not a valid numpy dtype")),
    ],
)
def test_count_dtype(dtype, expectation, ts_group, ts_group_one_group):
    with expectation:
        count = ts_group.count(bin_size=0.1, dtype=dtype)
        count_one = ts_group_one_group.count(bin_size=0.1, dtype=dtype)
        if dtype:
            assert np.issubdtype(count.dtype, dtype)
            assert np.issubdtype(count_one.dtype, dtype)


class TestSubsample:
    """Tests for the TsGroup.subsample method."""

    def test_subsample_basic(self, group):
        """Test basic subsampling with Ts objects."""
        tsgroup = nap.TsGroup(group)
        subsampled = tsgroup.subsample(0.5, seed=42)

        assert isinstance(subsampled, nap.TsGroup)
        assert len(subsampled) == len(tsgroup)

        # Check that we have approximately 50% of timestamps (with some tolerance)
        for k in tsgroup.keys():
            original_len = len(tsgroup[k])
            subsampled_len = len(subsampled[k])
            # Allow 20% tolerance due to stochastic nature
            assert subsampled_len <= original_len
            assert subsampled_len >= 0

    def test_subsample_with_tsd(self):
        """Test subsampling preserves data values for Tsd objects."""
        tsd1 = nap.Tsd(t=np.arange(100), d=np.arange(100) * 2)
        tsd2 = nap.Tsd(t=np.arange(50), d=np.arange(50) * 3)
        tsgroup = nap.TsGroup({0: tsd1, 1: tsd2})

        subsampled = tsgroup.subsample(0.5, seed=42)

        # Check that values are preserved (subsampled values should be subset of original)
        for k in tsgroup.keys():
            original_times = tsgroup[k].index.values
            original_values = tsgroup[k].values
            subsampled_times = subsampled[k].index.values
            subsampled_values = subsampled[k].values

            # Each subsampled timestamp should exist in original
            for t, v in zip(subsampled_times, subsampled_values):
                idx = np.where(original_times == t)[0]
                assert len(idx) == 1
                assert original_values[idx[0]] == v

    def test_subsample_reproducibility(self, group):
        """Test that using the same seed produces identical results."""
        tsgroup = nap.TsGroup(group)

        subsampled1 = tsgroup.subsample(0.5, seed=123)
        subsampled2 = tsgroup.subsample(0.5, seed=123)

        for k in tsgroup.keys():
            np.testing.assert_array_equal(
                subsampled1[k].index.values, subsampled2[k].index.values
            )

    def test_subsample_different_seeds(self, group):
        """Test that different seeds produce different results."""
        tsgroup = nap.TsGroup(group)

        subsampled1 = tsgroup.subsample(0.5, seed=123)
        subsampled2 = tsgroup.subsample(0.5, seed=456)

        # At least one element should be different (very unlikely to be same)
        any_different = False
        for k in tsgroup.keys():
            if not np.array_equal(
                subsampled1[k].index.values, subsampled2[k].index.values
            ):
                any_different = True
                break
        assert any_different

    def test_subsample_fraction_zero(self, group):
        """Test that fraction=0 returns empty Ts objects."""
        tsgroup = nap.TsGroup(group)
        subsampled = tsgroup.subsample(0.0, seed=42)

        for k in tsgroup.keys():
            assert len(subsampled[k]) == 0

    def test_subsample_fraction_one(self, group):
        """Test that fraction=1 returns all timestamps."""
        tsgroup = nap.TsGroup(group)
        subsampled = tsgroup.subsample(1.0, seed=42)

        for k in tsgroup.keys():
            np.testing.assert_array_equal(
                tsgroup[k].index.values, subsampled[k].index.values
            )

    def test_subsample_preserves_time_support(self, group):
        """Test that time support is preserved."""
        ep = nap.IntervalSet(start=0, end=100)
        tsgroup = nap.TsGroup(group, time_support=ep)
        subsampled = tsgroup.subsample(0.5, seed=42)

        np.testing.assert_array_equal(
            tsgroup.time_support.values, subsampled.time_support.values
        )

    def test_subsample_preserves_metadata(self):
        """Test that metadata is preserved."""
        ts1 = nap.Ts(t=np.arange(100))
        ts2 = nap.Ts(t=np.arange(50))
        metadata = {"label": ["A", "B"], "value": [1.0, 2.0]}
        tsgroup = nap.TsGroup({0: ts1, 1: ts2}, metadata=metadata)

        subsampled = tsgroup.subsample(0.5, seed=42)

        assert "label" in subsampled._metadata.columns
        assert "value" in subsampled._metadata.columns
        np.testing.assert_array_equal(subsampled.get_info("label"), ["A", "B"])
        np.testing.assert_array_equal(subsampled.get_info("value"), [1.0, 2.0])

    def test_subsample_empty_ts(self):
        """Test subsampling with empty Ts objects."""
        ts1 = nap.Ts(t=np.arange(100))
        ts2 = nap.Ts(t=np.array([]))
        ep = nap.IntervalSet(start=0, end=100)
        tsgroup = nap.TsGroup({0: ts1, 1: ts2}, time_support=ep)

        subsampled = tsgroup.subsample(0.5, seed=42)

        assert len(subsampled[1]) == 0

    def test_subsample_empty_tsd(self):
        """Test subsampling with empty Tsd objects."""
        tsd1 = nap.Tsd(t=np.arange(100), d=np.arange(100))
        tsd2 = nap.Tsd(t=np.array([]), d=np.array([]))
        ep = nap.IntervalSet(start=0, end=100)
        tsgroup = nap.TsGroup({0: tsd1, 1: tsd2}, time_support=ep)

        subsampled = tsgroup.subsample(0.5, seed=42)

        assert len(subsampled[1]) == 0
        assert hasattr(subsampled[1], "values")  # Should still be a Tsd

    @pytest.mark.parametrize(
        "fraction, expectation",
        [
            (-0.1, pytest.raises(ValueError, match="fraction must be between 0 and 1")),
            (1.1, pytest.raises(ValueError, match="fraction must be between 0 and 1")),
            (2.0, pytest.raises(ValueError, match="fraction must be between 0 and 1")),
        ],
    )
    def test_subsample_invalid_fraction_value(self, group, fraction, expectation):
        """Test that invalid fraction values raise ValueError."""
        tsgroup = nap.TsGroup(group)
        with expectation:
            tsgroup.subsample(fraction)

    @pytest.mark.parametrize(
        "fraction, expectation",
        [
            ("0.5", pytest.raises(TypeError, match="fraction must be a number")),
            ([0.5], pytest.raises(TypeError, match="fraction must be a number")),
            (None, pytest.raises(TypeError, match="fraction must be a number")),
        ],
    )
    def test_subsample_invalid_fraction_type(self, group, fraction, expectation):
        """Test that invalid fraction types raise TypeError."""
        tsgroup = nap.TsGroup(group)
        with expectation:
            tsgroup.subsample(fraction)

    def test_subsample_timestamps_are_sorted(self, group):
        """Test that subsampled timestamps remain sorted."""
        tsgroup = nap.TsGroup(group)
        subsampled = tsgroup.subsample(0.5, seed=42)

        for k in tsgroup.keys():
            times = subsampled[k].index.values
            assert np.all(np.diff(times) >= 0)

    def test_subsample_timestamps_subset_of_original(self, group):
        """Test that all subsampled timestamps exist in original."""
        tsgroup = nap.TsGroup(group)
        subsampled = tsgroup.subsample(0.5, seed=42)

        for k in tsgroup.keys():
            original_times = set(tsgroup[k].index.values)
            subsampled_times = subsampled[k].index.values
            for t in subsampled_times:
                assert t in original_times


class TestTsGroupStrRepr:
    """Test that __str__ shows all columns/rows and __repr__ truncates."""

    def test_str_shows_all_columns(self):
        n = 5
        tsgroup = nap.TsGroup(
            {i: nap.Ts(t=np.sort(np.random.uniform(0, 10, 20))) for i in range(n)}
        )
        col_names = list("abcdefg")
        for c in col_names:
            tsgroup.set_info(**{c: np.random.random(n)})

        output = str(tsgroup)
        for c in col_names:
            assert c in output

    def test_str_shows_all_rows(self):
        n = 50
        tsgroup = nap.TsGroup(
            {i: nap.Ts(t=np.sort(np.random.uniform(0, 10, 20))) for i in range(n)}
        )

        output = str(tsgroup)
        # All indices 0..49 should appear; "..." row separator should not
        for i in range(n):
            assert str(i) in output
        # The repr should have fewer lines due to row truncation
        repr_output = repr(tsgroup)
        assert repr_output.count("\n") < output.count("\n")

    def test_str_empty_tsgroup(self):
        tsgroup = nap.TsGroup({}, time_support=nap.IntervalSet(0, 1))
        output = str(tsgroup)
        assert isinstance(output, str)
        assert "Index" in output
        assert "rate" in output

    def test_str_no_metadata(self):
        tsgroup = nap.TsGroup({0: nap.Ts(t=[1, 2, 3]), 1: nap.Ts(t=[4, 5, 6])})
        output = str(tsgroup)
        assert "0" in output
        assert "1" in output

    def test_repr_truncates_columns(self):
        n = 5
        tsgroup = nap.TsGroup(
            {i: nap.Ts(t=np.sort(np.random.uniform(0, 10, 20))) for i in range(n)}
        )
        # Add many columns to force truncation in repr
        for c in [f"col_{i}" for i in range(20)]:
            tsgroup.set_info(**{c: np.random.random(n)})

        repr_output = repr(tsgroup)
        str_output = str(tsgroup)
        # repr should have "..." due to column truncation
        assert "..." in repr_output
        # str should show all columns without the trailing "..." column
        for i in range(20):
            assert f"col_{i}" in str_output


class TestSortedArrayMatchesPerUnit:
    """TsGroup operations run on one merged sorted array; each must match the
    same operation applied unit by unit on the members."""

    @staticmethod
    def make(seed=0, with_tsd=False):
        rng = np.random.default_rng(seed)
        # 0.5 s grid: units share timestamps, some land exactly on epoch bounds
        units = {
            k: np.unique(rng.integers(0, 400, 150) * 0.5) for k in [9, 1, 4, 20, 7]
        }
        units[4] = np.array([])
        members = {
            k: (
                nap.Tsd(t=t, d=np.arange(len(t)) * 1.5)
                if with_tsd and k % 2
                else nap.Ts(t)
            )
            for k, t in units.items()
        }
        group = nap.TsGroup(members, time_support=nap.IntervalSet(0, 200))
        edges = np.sort(rng.choice(np.arange(410), 24, replace=False)) * 0.5
        ep = nap.IntervalSet(edges[::2], edges[1::2])
        return group, members, ep

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize("bin_size", [None, 0.5, 0.37, 3.0])
    def test_count(self, seed, bin_size):
        group, members, ep = self.make(seed)
        out = group.count(bin_size, ep)
        for k in group.keys():
            ref = members[k].count(bin_size, ep)
            np.testing.assert_array_equal(out.t, ref.t)
            np.testing.assert_array_equal(out.loc[k].values, ref.values)

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize("with_tsd", [False, True])
    def test_restrict(self, seed, with_tsd):
        group, members, ep = self.make(seed, with_tsd)
        out = group.restrict(ep)
        for k in group.keys():
            ref = members[k].restrict(ep)
            assert type(out[k]) is type(ref)
            np.testing.assert_array_equal(out[k].t, ref.t)
            if with_tsd and k % 2:
                np.testing.assert_array_equal(out[k].values, ref.values)

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize("mode", ["closest", "before", "after"])
    def test_value_from(self, seed, mode):
        group, members, ep = self.make(seed)
        target = nap.Tsd(t=np.arange(0, 200, 0.7), d=np.arange(286) * 2.0)
        out = group.value_from(target, ep, mode=mode)
        for k in group.keys():
            ref = members[k].value_from(target, ep, mode=mode)
            np.testing.assert_array_equal(out[k].t, ref.t)
            np.testing.assert_array_equal(out[k].values, ref.values)

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize("align", ["start", "center", "end"])
    def test_time_diff(self, seed, align):
        group, members, ep = self.make(seed)
        out = group.time_diff(align=align, epochs=ep)
        assert list(out.keys()) == group.keys()
        for k in group.keys():
            if len(members[k]) == 0:  # Ts([]).time_diff crashes
                assert len(out[k]) == 0
                continue
            ref = members[k].time_diff(align=align, epochs=ep)
            np.testing.assert_array_equal(out[k].t, ref.t)
            np.testing.assert_array_equal(out[k].values, ref.values)

    @pytest.mark.parametrize("seed", range(3))
    def test_take_and_members(self, seed):
        group, members, _ = self.make(seed, with_tsd=True)
        sub = group[[20, 1]]
        np.testing.assert_array_equal(sub.index, [1, 20])
        for k in group.keys():
            assert type(group[k]) is type(members[k])
            np.testing.assert_array_equal(group[k].t, members[k].t)
            if k in sub:
                np.testing.assert_array_equal(sub[k].t, members[k].t)

    @pytest.mark.parametrize("seed", range(3))
    def test_to_tsd_and_get(self, seed):
        group, members, _ = self.make(seed)
        tsd = group.to_tsd()
        t = np.concatenate([members[k].t for k in group.keys()])
        keys = np.repeat(group.keys(), [len(members[k]) for k in group.keys()])
        order = np.argsort(t, kind="stable")  # ties in key order
        np.testing.assert_array_equal(tsd.t, t[order])
        np.testing.assert_array_equal(tsd.values, keys[order])

        out = group.get(20.0, 60.0)
        for k in group.keys():
            np.testing.assert_array_equal(
                out[k].t, members[k].t[(members[k].t >= 20) & (members[k].t <= 60)]
            )

    @pytest.mark.parametrize("seed", range(3))
    def test_subsample(self, seed):
        group, members, _ = self.make(seed, with_tsd=True)
        out = group.subsample(0.3, seed=seed)
        for k in group.keys():
            ref = members[k]
            assert len(out[k]) == int(np.round(len(ref) * 0.3))
            assert np.all(np.isin(out[k].t, ref.t))
            if k % 2:  # values follow their timestamps
                np.testing.assert_array_equal(
                    out[k].values, ref.values[np.searchsorted(ref.t, out[k].t)]
                )


class TestTsGroupEquality:
    @staticmethod
    def make():
        data = {
            0: nap.Ts(t=np.arange(0, 100, 1.5)),
            3: nap.Tsd(t=np.arange(0, 100, 2.5), d=np.arange(40) * 1.0),
        }
        return nap.TsGroup(data, metadata={"label": ["a", "b"]})

    def test_equal_by_content(self):
        tsgroup = self.make()
        assert tsgroup == tsgroup
        assert tsgroup == self.make()
        assert tsgroup == tsgroup.copy()
        assert not (tsgroup != self.make())

    @pytest.mark.parametrize(
        "other",
        [
            lambda g: g[[0]],  # keys
            lambda g: g.restrict(nap.IntervalSet(0, 50)),  # timestamps, support
            lambda g: nap.TsGroup(
                {0: g[0], 3: nap.Tsd(t=g[3].t, d=g[3].values + 1)},
                metadata={"label": ["a", "b"]},
            ),  # values
            lambda g: nap.TsGroup(
                {0: g[0], 3: nap.Ts(t=g[3].t)}, metadata={"label": ["a", "b"]}
            ),  # Ts instead of Tsd
            lambda g: nap.TsGroup(dict(g.items()), metadata={"label": ["a", "c"]}),
            lambda g: nap.TsGroup(
                dict(g.items()), time_support=nap.IntervalSet(0, 200)
            ),
        ],
    )
    def test_not_equal(self, other):
        tsgroup = self.make()
        assert tsgroup != other(tsgroup)

    def test_not_equal_to_other_types(self):
        tsgroup = self.make()
        assert tsgroup != dict(tsgroup.items())
        assert tsgroup != 1

    def test_unhashable(self):
        with pytest.raises(TypeError, match="unhashable"):
            hash(self.make())

    def test_shallow_copy(self):
        import copy

        tsgroup = self.make()
        assert copy.copy(tsgroup) == tsgroup

    @pytest.mark.parametrize(
        "method", ["pop", "popitem", "clear", "setdefault", "update", "fromkeys"]
    )
    def test_no_mutable_mapping_methods(self, method):
        assert not hasattr(self.make(), method)


@pytest.mark.parametrize("keys", [[-5, 2], [0, 10**12], [-(10**12), 3, 10**12]])
def test_sparse_keys(keys):
    """Keys far apart must not allocate a lookup table over their range."""
    tsgroup = nap.TsGroup(
        {k: nap.Ts(t=np.arange(i + 1) + 0.5) for i, k in enumerate(keys)},
        time_support=nap.IntervalSet(0, 10),
    )
    n = np.arange(1, len(keys) + 1)
    np.testing.assert_array_equal(tsgroup.count(1.0).values.sum(0), n)
    np.testing.assert_array_equal(tsgroup.rates, n / 10)
    np.testing.assert_array_equal(
        np.unique(tsgroup.to_tsd().values, return_counts=True)[1], n
    )
    for i, k in enumerate(keys):
        np.testing.assert_array_equal(tsgroup[k].t, np.arange(i + 1) + 0.5)
        np.testing.assert_array_equal(tsgroup.time_diff()[k].values, np.ones(i))


@pytest.mark.parametrize(
    "make",
    [
        lambda g: g,
        lambda g: g.restrict(nap.IntervalSet(0, 2)),
        lambda g: g.copy(),
        lambda g: pickle.loads(pickle.dumps(g)),
    ],
    ids=["new", "restrict", "copy", "pickle"],
)
def test_metadata_read_only(make):
    """The rates and the other metadata columns cannot be changed in place."""
    tsgroup = make(
        nap.TsGroup(
            {0: nap.Ts(t=[1.0, 2.0, 3.0]), 5: nap.Ts(t=[2.0, 4.0])},
            time_support=nap.IntervalSet(0, 4),
            metadata={"label": [1, 2]},
        )
    )
    rates = tsgroup.rates.copy()
    with pytest.raises(ValueError, match="read-only"):
        tsgroup.rates[0] = 10
    with pytest.raises(ValueError, match="read-only"):
        tsgroup._metadata["label"][0] = 10
    np.testing.assert_array_equal(tsgroup.rates, rates)


@pytest.mark.parametrize("time_support", [None, nap.IntervalSet(0, 10)])
def test_element_type_error(time_support):
    """A wrong element type raises TypeError, with or without a time support."""
    with pytest.raises(TypeError, match="Element 1 of TsGroup should be a Ts"):
        nap.TsGroup({0: nap.Ts(t=[1.0, 2.0]), 1: "abc"}, time_support=time_support)


@pytest.mark.parametrize(
    "metadata, n_values",
    [
        ({"label": ["a"]}, 1),
        ({"label": ["a", "b", "c"]}, 3),
        ({"label": "ab"}, 1),
        ({"label": 3}, 1),
        (pd.DataFrame({"label": ["a"]}), 1),
    ],
)
def test_metadata_length_error(metadata, n_values):
    """Metadata with a wrong number of values raises a clear ValueError."""
    with pytest.raises(
        ValueError,
        match=f"Metadata 'label' must have 2 values, one for each element. "
        f"It has {n_values}.",
    ):
        nap.TsGroup(
            {0: nap.Ts(t=[1.0, 2.0]), 1: nap.Ts(t=[1.0, 3.0])}, metadata=metadata
        )


@pytest.mark.parametrize(
    "keys, metadata",
    [
        # one label matches, the other does not
        ([3, 4], pd.DataFrame({"label": [1, 2]}, index=[3, 100])),
        # the labels match, in a different order
        ([1, 2, 3], pd.DataFrame({"label": [1, 2, 3]}, index=[1, 3, 2])),
        # a Series in a dict
        ([3, 4], {"label": pd.Series([1, 2], index=[7, 8])}),
        # a default index holds no key of the group
        ([10, 20], pd.DataFrame({"label": [1, 2]})),
        # a default index holds one key of the group
        ([0, 2], pd.DataFrame({"label": [1, 2]})),
    ],
)
def test_metadata_index_must_match_keys(keys, metadata):
    with pytest.raises(ValueError, match="Metadata index does not match"):
        nap.TsGroup({k: nap.Ts(t=[1.0, 2.0]) for k in keys}, metadata=metadata)


@pytest.mark.parametrize(
    "keys, metadata, expected",
    [
        ([20, 10], pd.DataFrame({"label": [1, 2]}, index=[20, 10]), [2, 1]),
        ([20, 10], {"label": [1, 2]}, [2, 1]),
        ([0, 1], pd.DataFrame({"label": [1, 2]}), [1, 2]),
        ([3, 4], {"label": pd.Series([1, 2])}, [1, 2]),
        ([3], {"label": 1}, [1]),
    ],
)
def test_metadata_follows_sorted_keys(keys, metadata, expected):
    group = nap.TsGroup({k: nap.Ts(t=[1.0, 2.0]) for k in keys}, metadata=metadata)
    np.testing.assert_array_equal(group["label"], expected)


def test_data_view_repr():
    """The repr of ``tsgroup.data`` lists each element without building it."""
    tsgroup = nap.TsGroup(
        {
            0: nap.Ts(t=np.arange(10.0)),
            3: nap.Tsd(t=np.arange(5.0), d=np.arange(5.0)),
            7: nap.Ts(t=[2.0]),
        },
        time_support=nap.IntervalSet(0, 10),
    )
    assert repr(tsgroup.data) == (
        "_TsGroupDictView: 3 elements (read-only)\n"
        "  0: Ts, 10 timestamps\n"
        "  3: Tsd, 5 timestamps\n"
        "  7: Ts, 1 timestamp"
    )
    assert "_concatenated_index" not in tsgroup.__dict__

    large = nap.TsGroup({i: nap.Ts(t=np.arange(3.0)) for i in range(12)})
    lines = repr(large.data).splitlines()
    assert len(lines) == 12
    assert lines[6] == "  ..."


def test_data_view_key_error():
    tsgroup = nap.TsGroup({0: nap.Ts(t=np.arange(10.0))})
    with pytest.raises(KeyError, match="Key 3 not in group index."):
        tsgroup.data[3]


class TestMergedSortOrder:
    """Every builder of the merged arrays sorts by time, then by key for
    equal times, as ``TsGroup(dict)`` does. Two groups with the same spikes
    then have the same arrays and compare equal."""

    ep = nap.IntervalSet(0, 10)

    def expected(self, units):
        return nap.TsGroup(
            {k: nap.Ts(t=t) for k, t in units.items()}, time_support=self.ep
        )

    @pytest.mark.parametrize("reset_index", [False, True])
    def test_merge_group(self, reset_index):
        a = nap.TsGroup({5: nap.Ts([1.0, 2.0])}, time_support=self.ep)
        b = nap.TsGroup({0: nap.Ts([1.0, 3.0])}, time_support=self.ep)
        merged = nap.TsGroup.merge_group(
            a, b, reset_index=reset_index, ignore_metadata=True
        )
        if reset_index:
            ref = self.expected({0: [1.0, 2.0], 1: [1.0, 3.0]})
        else:
            ref = self.expected({5: [1.0, 2.0], 0: [1.0, 3.0]})
        np.testing.assert_array_equal(merged._times, ref._times)
        np.testing.assert_array_equal(merged._clusters, ref._clusters)

    def test_merge_group_values_follow(self):
        a = nap.TsGroup(
            {5: nap.Tsd(t=[1.0, 2.0], d=[50.0, 51.0])}, time_support=self.ep
        )
        b = nap.TsGroup({0: nap.Tsd(t=[1.0, 3.0], d=[0.0, 1.0])}, time_support=self.ep)
        merged = nap.TsGroup.merge_group(a, b, ignore_metadata=True)
        np.testing.assert_array_equal(merged._clusters, [0, 5, 5, 0])
        np.testing.assert_array_equal(merged._data, [0.0, 50.0, 51.0, 1.0])

    def test_npz_reader(self):
        file = {
            "t": np.array([1.0, 1.0, 2.0, 3.0]),
            "index": np.array([5, 0, 5, 0]),
            "start": self.ep.start,
            "end": self.ep.end,
        }
        group = nap.TsGroup._from_npz_reader(file)
        ref = self.expected({5: [1.0, 2.0], 0: [1.0, 3.0]})
        np.testing.assert_array_equal(group._times, ref._times)
        np.testing.assert_array_equal(group._clusters, ref._clusters)

    def test_from_sorted_arrays(self):
        group = nap.TsGroup.from_sorted_arrays([1.0, 1.0, 2.0, 3.0], [5, 0, 5, 0])
        np.testing.assert_array_equal(group._clusters, [0, 5, 5, 0])

    def test_from_concatenated_arrays(self):
        group = nap.TsGroup.from_concatenated_arrays(
            [1.0, 2.0, 1.0, 3.0], [2, 4], keys=[5, 0]
        )
        np.testing.assert_array_equal(group._clusters, [0, 5, 5, 0])

    @pytest.mark.parametrize(
        "func, kwargs",
        [
            (nap.shift_timestamps, {"min_shift": 0.5, "max_shift": 0.5}),
            (nap.jitter_timestamps, {"max_jitter": 0.0, "keep_tsupport": True}),
        ],
    )
    def test_randomize(self, func, kwargs):
        # the same shift for each unit keeps the equal times
        group = self.expected({5: [1.0, 2.0], 0: [1.0, 3.0]})
        out = func(group, **kwargs)
        np.testing.assert_array_equal(out._clusters, [0, 5, 5, 0])


class TestSortMerged:
    def test_sort(self):
        from pynapple.core._core_functions import _sort_merged

        times = np.array([2.0, 1.0, 1.0, 1.0])
        clusters = np.array([0, 5, 0, 0])
        values = np.array([10.0, 11.0, 12.0, 13.0])
        t, c, v, none = _sort_merged(times, clusters, values, None)
        np.testing.assert_array_equal(t, [1.0, 1.0, 1.0, 2.0])
        np.testing.assert_array_equal(c, [0, 0, 5, 0])
        # equal time and cluster: the input order is kept
        np.testing.assert_array_equal(v, [12.0, 13.0, 11.0, 10.0])
        assert none is None

    def test_sorted_input_is_not_copied(self):
        from pynapple.core._core_functions import _sort_merged

        times = np.array([1.0, 1.0, 2.0])
        clusters = np.array([0, 5, 0])
        t, c = _sort_merged(times, clusters)
        assert t is times and c is clusters


class TestMemberColumns:
    """Each TsdFrame member keeps its own column names, as in a dict of
    members. The members must only have the same number of columns."""

    t = np.arange(5.0)

    def frame(self, columns=None, shift=0.0):
        return nap.TsdFrame(t=self.t + shift, d=np.ones((5, 2)), columns=columns)

    def make(self):
        return nap.TsGroup(
            {
                0: self.frame(["ch3", "ch4"]),
                1: self.frame(["ch10", "ch11"], 0.5),
                2: self.frame(None, 0.2),
            },
            time_support=nap.IntervalSet(0, 10),
        )

    def columns(self, group):
        return {k: list(m.columns) for k, m in group.items()}

    def test_different_names_are_kept(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            group = self.make()
        assert self.columns(group) == {
            0: ["ch3", "ch4"],
            1: ["ch10", "ch11"],
            2: [0, 1],
        }
        # the default names keep their integer dtype
        assert group[2].columns.dtype == np.int64

    def test_ts_and_tsdframe_members(self):
        group = nap.TsGroup(
            {0: nap.Ts(t=self.t), 1: self.frame(["x", "y"])},
            time_support=nap.IntervalSet(0, 10),
        )
        assert type(group[0]) is nap.Ts
        assert list(group[1].columns) == ["x", "y"]

    @pytest.mark.parametrize(
        "derive",
        [
            lambda g: g.restrict(nap.IntervalSet(0, 3)),
            lambda g: g.get(0, 3),
            lambda g: g.subsample(0.5, seed=1),
            lambda g: pickle.loads(pickle.dumps(g)),
        ],
        ids=["restrict", "get", "subsample", "pickle"],
    )
    def test_kept_by_derived_groups(self, derive):
        group = self.make()
        assert self.columns(derive(group)) == self.columns(group)

    def test_key_subset(self):
        assert self.columns(self.make()[[2, 1]]) == {1: ["ch10", "ch11"], 2: [0, 1]}

    @pytest.mark.parametrize("reset_index", [False, True])
    def test_merge_group(self, reset_index):
        group = self.make()
        other = nap.TsGroup(
            {-1: self.frame(["a", "b"])}, time_support=group.time_support
        )
        merged = nap.TsGroup.merge_group(
            group, other, reset_index=reset_index, ignore_metadata=True
        )
        if reset_index:
            expected = {
                0: ["ch3", "ch4"],
                1: ["ch10", "ch11"],
                2: [0, 1],
                3: ["a", "b"],
            }
        else:
            expected = {
                -1: ["a", "b"],
                0: ["ch3", "ch4"],
                1: ["ch10", "ch11"],
                2: [0, 1],
            }
        assert self.columns(merged) == expected

    @pytest.mark.parametrize("frames_first", [True, False])
    @pytest.mark.parametrize("reset_index", [False, True])
    def test_merge_group_with_ts_group(self, frames_first, reset_index):
        """The result does not depend on which group is the base group."""
        group = self.make()
        other = nap.TsGroup({7: nap.Ts(t=self.t)}, time_support=group.time_support)
        groups = (group, other) if frames_first else (other, group)
        merged = nap.TsGroup.merge_group(
            *groups, ignore_metadata=True, reset_index=reset_index
        )
        if not reset_index:
            keys = [0, 1, 2, 7]
        elif frames_first:
            keys = [0, 1, 2, 3]
        else:
            keys = [1, 2, 3, 0]
        assert list(merged[keys[0]].columns) == ["ch3", "ch4"]
        assert list(merged[keys[1]].columns) == ["ch10", "ch11"]
        assert list(merged[keys[2]].columns) == [0, 1]
        assert type(merged[keys[3]]) is nap.Ts

    def test_value_from_tsdframe(self):
        """Each unit gets the column names of the TsdFrame. The group has more
        units than the TsdFrame has columns."""
        support = nap.IntervalSet(0, 10)
        group = nap.TsGroup(
            {k: nap.Ts(t=self.t + 0.1 * k) for k in range(3)}, time_support=support
        )
        frame = nap.TsdFrame(
            t=np.arange(0, 10, 0.05),
            d=np.ones((200, 2)),
            columns=["x", "y"],
            time_support=support,
        )
        new = group.value_from(frame)
        assert self.columns(new) == {k: ["x", "y"] for k in range(3)}

        other = nap.TsGroup({7: nap.Ts(t=self.t)}, time_support=support)
        for groups in [(new, other), (other, new)]:
            merged = nap.TsGroup.merge_group(*groups, ignore_metadata=True)
            assert list(merged[2].columns) == ["x", "y"]
            assert type(merged[7]) is nap.Ts

    def test_equality(self):
        group = self.make()
        assert group == self.make()
        other = nap.TsGroup(
            {
                0: self.frame(["ch3", "ch4"]),
                1: self.frame(["other", "names"], 0.5),
                2: self.frame(None, 0.2),
            },
            time_support=group.time_support,
        )
        assert group != other

    def test_merge_group_with_unnamed_frames(self):
        """A unit with 2-dimensional values and no entry in ``_columns`` gets
        the default names after a merge."""
        group = self.make()
        unnamed = nap.TsGroup._from_arrays(
            self.t,
            np.full(len(self.t), 7),
            np.ones((len(self.t), 2)),
            np.array([True]),
            np.array([7]),
            group.time_support,
        )
        merged = nap.TsGroup.merge_group(group, unnamed, ignore_metadata=True)
        assert list(merged[7].columns) == [0, 1]
        assert list(merged[1].columns) == ["ch10", "ch11"]


class TestMemberMetadata:
    """Each TsdFrame member keeps its own metadata, as in a dict of members."""

    t = np.arange(5.0)
    support = nap.IntervalSet(0, 10)

    def frame(self, columns, metadata=None, shift=0.0):
        return nap.TsdFrame(
            t=self.t + shift, d=np.ones((5, 2)), columns=columns, metadata=metadata
        )

    def make(self, area=("CA1", "PFC")):
        return nap.TsGroup(
            {
                0: self.frame(["a", "b"], {"area": list(area), "depth": [1, 2]}),
                1: self.frame(["c", "d"], {"area": ["V1", "V2"]}, 0.5),
                2: self.frame(["e", "f"], None, 0.2),
            },
            time_support=self.support,
        )

    def check(self, group):
        assert group[0].get_info("area").tolist() == ["CA1", "PFC"]
        assert group[0].get_info("depth").dtype == np.int64
        assert group[1].get_info("area").tolist() == ["V1", "V2"]
        assert group[1].metadata_columns == ["area"]
        assert group[2].metadata_columns == []

    def test_kept_by_group(self):
        self.check(self.make())

    def test_kept_by_data_view(self):
        self.check(self.make().data)

    @pytest.mark.parametrize(
        "derive",
        [
            lambda g: g.restrict(nap.IntervalSet(0, 3)),
            lambda g: g.get(0, 3),
            lambda g: g.subsample(0.5, seed=1),
            lambda g: g[[0, 1, 2]],
            lambda g: g.copy(),
            lambda g: pickle.loads(pickle.dumps(g)),
        ],
        ids=["restrict", "get", "subsample", "keys", "copy", "pickle"],
    )
    def test_kept_by_derived_groups(self, derive):
        self.check(derive(self.make()))

    @pytest.mark.parametrize("frames_first", [True, False])
    def test_merge_group(self, frames_first):
        group = self.make()
        other = nap.TsGroup({7: nap.Ts(t=self.t)}, time_support=self.support)
        groups = (group, other) if frames_first else (other, group)
        self.check(nap.TsGroup.merge_group(*groups, ignore_metadata=True))

    def test_value_from(self):
        group = nap.TsGroup(
            {k: nap.Ts(t=self.t + 0.1 * k) for k in range(3)},
            time_support=self.support,
        )
        frame = nap.TsdFrame(
            t=np.arange(0, 10, 0.05),
            d=np.ones((200, 2)),
            columns=["x", "y"],
            metadata={"area": ["CA1", "PFC"]},
            time_support=self.support,
        )
        new = group.value_from(frame)
        for k in range(3):
            assert new[k].get_info("area").tolist() == ["CA1", "PFC"]

    def test_equality(self):
        assert self.make() == self.make()
        assert self.make() != self.make(area=("CA3", "PFC"))

    def test_independent_of_input_frame(self):
        """A later change to the input frame does not change the group."""
        frame = self.frame(["a", "b"], {"area": ["CA1", "PFC"]})
        group = nap.TsGroup({0: frame}, time_support=self.support)
        frame.set_info(area=["V1", "V2"])
        assert group[0].get_info("area").tolist() == ["CA1", "PFC"]


@pytest.mark.parametrize(
    "operation",
    [
        lambda g, tsd, ep: g.restrict(ep),
        lambda g, tsd, ep: g.get(0, 5),
        lambda g, tsd, ep: g.value_from(tsd, ep),
    ],
    ids=["restrict", "get", "value_from"],
)
@pytest.mark.parametrize("with_values", [False, True], ids=["ts", "tsd"])
def test_result_shares_no_memory(operation, with_values):
    """A result does not share arrays with the group that made it."""
    t = np.arange(0.0, 10.0, 0.5)
    make = (lambda x: nap.Tsd(t=x, d=x)) if with_values else nap.Ts
    group = nap.TsGroup({0: make(t), 1: make(t + 0.1)})
    tsd = nap.Tsd(t=np.arange(0.0, 11.0, 0.1), d=np.arange(110.0))
    new = operation(group, tsd, group.time_support)

    for name in ("index", "_is_tsd", "_times", "_clusters"):
        assert not np.shares_memory(getattr(new, name), getattr(group, name)), name
    if with_values:
        assert not np.shares_memory(new._data, group._data)


def test_get_and_time_diff_keep_duplicates_at_epoch_end():
    """`Ts` and `TsGroup` keep all the timestamps equal to the end of a slice."""
    support = nap.IntervalSet(0, 5)
    ts = nap.Ts(t=[1.0, 2.0, 2.0], time_support=support)
    group = nap.TsGroup({0: ts}, time_support=support)
    np.testing.assert_array_equal(ts.get(1, 2).t, [1.0, 2.0, 2.0])
    np.testing.assert_array_equal(group.get(1, 2)[0].t, [1.0, 2.0, 2.0])

    ep = nap.IntervalSet(0, 2)
    np.testing.assert_array_equal(ts.time_diff(epochs=ep).values, [1.0, 0.0])
    np.testing.assert_array_equal(group.time_diff(epochs=ep)[0].values, [1.0, 0.0])


@pytest.mark.parametrize(
    "make",
    [lambda t: nap.Ts(t), lambda t: nap.Tsd(t=t, d=t * 2)],
    ids=["ts", "tsd"],
)
def test_init_from_data_view(make):
    """A TsGroup accepts the ``data`` of another TsGroup, and keeps its keys."""
    group = nap.TsGroup({3: make(np.array([1.0, 2.0])), 7: make(np.array([1.5, 3.0]))})
    new = nap.TsGroup(group.data)

    np.testing.assert_array_equal(new.index, [3, 7])
    for k in group.keys():
        np.testing.assert_array_equal(new[k].t, group[k].t)
        assert type(new[k]) is type(group[k])
    if isinstance(group[3], nap.Tsd):
        np.testing.assert_array_equal(new[3].values, group[3].values)
