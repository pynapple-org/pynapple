"""Tests for metadata in IntervalSet, TsdFrame, and TsGroup"""

import inspect
import json
import re
import warnings
from contextlib import nullcontext as does_not_raise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray

import pynapple as nap
from pynapple.core.metadata_class import _Metadata
from pynapple.core.utils import _deserialize_metadata, _serialize_metadata


@pytest.fixture
def label_meta():
    return {"label": [1, 2, 3, 4]}


#################
## IntervalSet ##
#################
class TestIntervalSetMetadata:
    """
    Tests for metadata specific to IntervalSet.
    """

    @pytest.fixture
    def iset_meta(self):
        start = np.array([0, 10, 16, 25])
        end = np.array([5, 15, 20, 40])
        metadata = {"label": ["a", "b", "c", "d"], "info": np.arange(4)}
        return nap.IntervalSet(start=start, end=end, metadata=metadata)

    def test_create_iset_with_metadata(self):
        """
        Test creating IntervalSet with metadata.
        """
        start = np.array([0, 10, 16, 25])
        end = np.array([5, 15, 20, 40])
        sr_info = pd.Series(index=[0, 1, 2, 3], data=[0, 0, 0, 0], name="sr")
        ar_info = np.ones(4)
        lt_info = [2, 2, 2, 2]
        tu_info = (3, 3, 3, 3)
        metadata = {
            "sr": sr_info,
            "ar": ar_info,
            "lt": lt_info,
            "tu": tu_info,
        }
        ep = nap.IntervalSet(start=start, end=end, metadata=metadata)
        assert ep._metadata.shape == (4, 4)
        np.testing.assert_array_almost_equal(ep._metadata["sr"], sr_info.values)
        np.testing.assert_array_almost_equal(ep._metadata.index, sr_info.index.values)
        np.testing.assert_array_almost_equal(ep._metadata["ar"], ar_info)

        # test adding metadata with single interval
        start = 0
        end = 10
        label = [["a", "b"]]
        metadata = {"label": label}
        ep = nap.IntervalSet(start=start, end=end, metadata=metadata)
        assert all(ep._metadata["label"][0] == label[0])

    @pytest.mark.parametrize(
        "start, end",
        [
            # start time not sorted
            (
                np.array([10, 5, 16, 25]),
                np.array([5, 15, 20, 40]),
            ),
            # end time not sorted
            (
                np.array([5, 10, 16, 25]),
                np.array([15, 5, 20, 40]),
            ),
            # overlapping intervals
            (
                np.array([0, 5, 16, 25]),
                np.array([10, 15, 20, 40]),
            ),
            # starts and ends sorted in different orders
            (
                np.array([10, 0, 5, 25]),
                np.array([2, 12, 7, 40]),
            ),
            # out-of-order intervals that overlap after sorting
            (
                np.array([16, 5, 0, 25]),
                np.array([20, 15, 10, 40]),
            ),
        ],
    )
    def test_create_iset_with_metadata_warn_drop(self, start, end, label_meta):
        """
        Tests for warnings when metadata is dropped at creation.
        """
        with warnings.catch_warnings(record=True) as w:
            ep = nap.IntervalSet(start=start, end=end, metadata=label_meta)
        assert "dropping metadata" in str(w[-1].message)
        assert len(ep.metadata_columns) == 0

    @pytest.mark.parametrize(
        "start, end",
        [
            # start and end are equal
            (
                np.array([0, 5, 16, 25]),
                np.array([5, 15, 20, 40]),
            ),
        ],
    )
    def test_create_iset_with_metadata_warn_keep(self, start, end, label_meta):
        """
        Test for warnings at IntervalSet creation where metadata is kept.
        """
        with warnings.catch_warnings(record=True) as w:
            ep = nap.IntervalSet(start=start, end=end, metadata=label_meta)
        assert "dropping metadata" not in str(w[-1].message)
        assert len(ep.metadata_columns) == 1

    @pytest.mark.parametrize(
        "metadata_factory",
        [
            lambda: {"label": ["c", "a", "b", "d"]},
            lambda: {"label": ("c", "a", "b", "d")},
            lambda: {"label": np.array(["c", "a", "b", "d"])},
            lambda: {"label": pd.Series(["c", "a", "b", "d"])},
            lambda: pd.DataFrame({"label": ["c", "a", "b", "d"], "val": [3, 1, 2, 4]}),
        ],
    )
    def test_create_iset_out_of_order_same_sort_keeps_metadata(self, metadata_factory):
        """
        When starts and ends are unsorted in the same order (out-of-order valid
        intervals), metadata is kept and reordered to match the sorted intervals.
        """
        start = np.array([16, 0, 5, 25])
        end = np.array([20, 4, 10, 40])
        with warnings.catch_warnings(record=True) as w:
            ep = nap.IntervalSet(start=start, end=end, metadata=metadata_factory())
        assert all("dropping metadata" not in str(warn.message) for warn in w)
        np.testing.assert_array_almost_equal(ep.start, [0, 5, 16, 25])
        np.testing.assert_array_almost_equal(ep.end, [4, 10, 20, 40])
        np.testing.assert_array_equal(ep["label"].values, ["a", "b", "c", "d"])
        if "val" in ep.metadata_columns:
            np.testing.assert_array_equal(ep["val"].values, [1, 2, 3, 4])

    def test_create_iset_out_of_order_with_nan_keeps_metadata(self):
        """
        NaN rows dropped before sorting still preserve aligned metadata when
        remaining starts and ends sort in the same order.
        """
        start = np.array([16.0, np.nan, 0.0, 5.0])
        end = np.array([20.0, 1.0, 4.0, 10.0])
        metadata = {"label": ["c", "drop", "a", "b"]}
        with warnings.catch_warnings(record=True) as w:
            ep = nap.IntervalSet(start=start, end=end, metadata=metadata)
        assert all("dropping metadata" not in str(warn.message) for warn in w)
        np.testing.assert_array_almost_equal(ep.start, [0.0, 5.0, 16.0])
        np.testing.assert_array_almost_equal(ep.end, [4.0, 10.0, 20.0])
        np.testing.assert_array_equal(ep["label"].values, ["a", "b", "c"])

    def test_create_iset_from_df_with_metadata(self):
        """
        Test for creating and IntervalSet from a DataFrame with metadata.
        """
        df = pd.DataFrame(data=[[16, 100, "a"]], columns=["start", "end", "label"])
        ep = nap.IntervalSet(df)
        np.testing.assert_array_almost_equal(df.start.values, ep.start)
        np.testing.assert_array_almost_equal(df.end.values, ep.end)

    @pytest.mark.parametrize(
        "df, expected",
        [
            # dataframe is sorted and metadata is kept
            (
                pd.DataFrame(
                    {
                        "start": [25.0, 0.0, 10.0, 16.0],
                        "end": [40.0, 5.0, 15.0, 20.0],
                        "label": np.arange(4),
                    }
                ),
                ["DataFrame is not sorted by start times"],
            ),
            (
                # dataframe is sorted and and metadata is dropped
                pd.DataFrame(
                    {
                        "start": [25, 0, 10, 16],
                        "end": [40, 20, 15, 20],
                        "label": np.arange(4),
                    }
                ),
                ["DataFrame is not sorted by start times", "dropping metadata"],
            ),
        ],
    )
    def test_create_iset_from_df_with_metadata_sort(self, df, expected):
        """
        Tests for creating IntervalSet from DataFrame that needs to be sorted and has metadata.
        """
        with warnings.catch_warnings(record=True) as w:
            ep = nap.IntervalSet(df)
        for e in expected:
            assert np.any([e in str(w.message) for w in w])
        if "dropping metadata" not in expected:
            pd.testing.assert_frame_equal(
                ep.as_dataframe(), df.sort_values("start").reset_index(drop=True)
            )

    @pytest.mark.parametrize(
        "index1",
        [
            0,
            -1,
            [0, 2],
            [0, -1],
            [0, 1, 3],
            [0, 1, 2, 3],
            slice(None),
            slice(0, None),
            slice(None, 2),
            slice(0, 2),
            slice(None, -1),
            slice(0, -1),
            slice(0, 1),
            slice(None, 1),
            slice(1, 3),
            slice(1, -1),
            [True, False, True, False],
            pd.Series([True, False, True, False]),
            pd.Series([1, 3]),
            pd.Index([1, 3]),
        ],
    )
    @pytest.mark.parametrize(
        "index2, output_type, has_metadata",
        [
            (None, nap.IntervalSet, True),
            (slice(None), nap.IntervalSet, False),
            (slice(None, 2), nap.IntervalSet, False),
            (slice(1, 3), (np.ndarray, np.float64), False),
            (slice(3, 10), (np.ndarray, np.float64), False),
            ([0, 1], (np.ndarray, np.float64), False),
            ([0, -1], (np.ndarray, np.float64), False),
            ([0, 0, 1, 1], (np.ndarray, np.float64), False),
            ([0, 1, 0, 1], (np.ndarray, np.float64), False),
            (0, (np.ndarray, np.float64), False),
            (-1, (np.ndarray, np.float64), False),
            ([True, False], (np.ndarray, np.float64), False),
            ([True, True], (np.ndarray, np.float64), False),
            (pd.Series([0, 1]), (np.ndarray, np.float64), False),
            (pd.Series([0, 1, 1]), (np.ndarray, np.float64), False),
            (pd.Series([True, True]), (np.ndarray, np.float64), False),
            (pd.Series([True, False]), (np.ndarray, np.float64), False),
        ],
    )
    def test_slice_iset_with_metadata(
        self, iset_meta, index1, index2, output_type, has_metadata
    ):
        """
        Tests for numpy-like slicing of IntervalSets with metadata.
        Mixes and matches indices of different data types.
        """
        if index2 is None:
            index = index1
        else:
            index = (index1, index2)

        # skip if shape mismatch
        try:
            iset_meta[index]
        except Exception as e:
            if "shape mismatch" in str(e):
                pytest.skip("index1 and index2 must have the same shape")
            else:
                raise e

        assert isinstance(iset_meta[index], output_type)

        expected = iset_meta.values[index]

        # check that indexing iset is the same as indexing the np.array values
        if output_type is nap.IntervalSet:
            np.testing.assert_array_almost_equal(
                iset_meta[index].values.squeeze(), expected.squeeze()
            )
        else:
            np.testing.assert_array_almost_equal(iset_meta[index], expected)

        if has_metadata:
            for col in iset_meta.metadata_columns:
                assert np.all(
                    iset_meta[index].get_info(col)
                    == iset_meta.get_info(col).values[index1]
                )

    @pytest.mark.parametrize(
        "index, expected",
        [
            (
                (slice(None), 2),
                pytest.raises(
                    IndexError,
                    match="index 2 is out of bounds for axis 1 with size 2",
                ),
            ),
            (
                (slice(None), [0, 3]),
                pytest.raises(
                    IndexError,
                    match="index 3 is out of bounds",
                ),
            ),
            (
                (slice(None), "label"),
                pytest.raises(
                    IndexError,
                    match="only integers",
                ),
            ),
            (
                (slice(None), ["label", "info"]),
                pytest.raises(
                    IndexError,
                    match="only integers",
                ),
            ),
            (
                (slice(None), [True, True, False]),
                pytest.raises(
                    IndexError,
                    match="boolean index did not match",
                ),
            ),
        ],
    )
    def test_slice_iset_with_metadata_errors(self, iset_meta, index, expected):
        """
        Test slicing that results in errors.
        """
        with expected:
            iset_meta[index]

    def test_iset_as_dataframe_metadata(self):
        """
        Test that IntervalSet can be converted to a DataFrame with metadata.
        """
        ep = nap.IntervalSet(start=0, end=100, metadata={"m1": 0, "m2": 1})
        df = pd.DataFrame(
            data=np.array([[0.0, 100.0, 0, 1]]),
            columns=["start", "end", "m1", "m2"],
            dtype=np.float64,
        )
        np.testing.assert_array_almost_equal(df.values, ep.as_dataframe().values)

    def test_iset_intersect_metadata(self):
        """
        Test for intersecting IntervalSets with metadata.
        """
        ep = nap.IntervalSet(start=[0, 50], end=[30, 70], metadata={"m1": [0, 1]})
        ep2 = nap.IntervalSet(start=20, end=60, metadata={"m2": 2})
        ep3 = nap.IntervalSet(
            start=[20, 50], end=[30, 60], metadata={"m1": [0, 1], "m2": [2, 2]}
        )
        np.testing.assert_array_almost_equal(ep.intersect(ep2).values, ep3.values)
        np.testing.assert_array_almost_equal(ep2.intersect(ep).values, ep3.values)
        np.testing.assert_array_equal(
            ep.intersect(ep2)._metadata["m1"], ep3._metadata["m1"]
        )
        np.testing.assert_array_equal(
            ep.intersect(ep2)._metadata["m2"], ep3._metadata["m2"]
        )
        np.testing.assert_array_equal(
            ep2.intersect(ep)._metadata["m1"], ep3._metadata["m1"]
        )
        np.testing.assert_array_equal(
            ep2.intersect(ep)._metadata["m2"], ep3._metadata["m2"]
        )

        # Case when column names overlap
        np.testing.assert_array_almost_equal(
            ep3.intersect(ep2).values, np.array([[20.0, 30.0], [50.0, 60.0]])
        )
        metadata = ep3.intersect(ep2)._metadata
        np.testing.assert_array_equal(metadata.columns, ["m1"])
        for col in metadata.columns:
            np.testing.assert_array_equal(metadata[col], ep3._metadata[col])

    def test_set_diff_metadata(self):
        """
        Test for set difference of IntervalSets with metadata.
        """
        ep = nap.IntervalSet(start=[0, 60], end=[50, 80], metadata={"m1": [0, 1]})
        ep2 = nap.IntervalSet(start=[20, 40], end=[30, 70], metadata={"m2": [2, 3]})
        ep3 = nap.IntervalSet(
            start=[0, 30, 70], end=[20, 40, 80], metadata={"m1": [0, 0, 1]}
        )
        np.testing.assert_array_almost_equal(ep.set_diff(ep2).values, ep3.values)
        np.testing.assert_array_equal(
            ep.set_diff(ep2)._metadata["m1"], ep3._metadata["m1"]
        )
        ep4 = nap.IntervalSet(start=50, end=60, metadata={"m2": [3]})
        np.testing.assert_array_almost_equal(ep2.set_diff(ep).values, ep4.values)
        np.testing.assert_array_equal(
            ep2.set_diff(ep)._metadata["m2"], ep4._metadata["m2"]
        )

    def test_drop_short_intervals_metadata(self, iset_meta):
        """
        Test for dropping short intervals with metadata.
        """
        iset_dropped = iset_meta.drop_short_intervals(5)
        assert np.all(iset_dropped.metadata_columns == iset_meta.metadata_columns)
        assert len(iset_dropped.metadata_index) == 1  # one interval left
        assert len(iset_dropped._metadata["label"]) == 1  # one interval left
        assert iset_dropped.metadata_index == 0  # index reset to 0
        # label of remaining interval should be "d"
        assert iset_dropped._metadata["label"][0] == "d"

    def test_drop_long_intervals_metadata(self, iset_meta):
        """
        Test for dropping long intervals with metadata.
        """
        iset_dropped = iset_meta.drop_long_intervals(5)
        assert np.all(iset_dropped.metadata_columns == iset_meta.metadata_columns)
        assert len(iset_dropped.metadata_index) == 1  # one interval left
        assert len(iset_dropped._metadata["label"]) == 1  # one interval left
        assert iset_dropped.metadata_index == 0  # index reset to 0
        # label of remaining interval should be "c"
        assert iset_dropped._metadata["label"][0] == "c"

    def test_split_metadata(self, iset_meta):
        """
        Test for splitting IntervalSet with metadata.
        """
        iset_split = iset_meta.split(1)
        for i, iset in enumerate(iset_meta):
            # check number of labels in each split
            iset_i = iset_split[iset_split.info == i]
            assert len(iset_i) == (iset.end - iset.start)
            # check first start and last end
            start_end = iset_i.values[[0, -1]].ravel()[[0, -1]]
            np.testing.assert_array_almost_equal(start_end, iset.values[0])

    def test_drop_metadata_warnings(self, iset_meta):
        """
        Test for IntervalSet methods that drop metadata.
        """
        with pytest.warns(UserWarning, match="metadata incompatible"):
            iset_meta.merge_close_intervals(1)
        with pytest.warns(UserWarning, match="metadata incompatible"):
            iset_meta.union(iset_meta)
        with pytest.warns(UserWarning, match="metadata incompatible"):
            iset_meta.time_span()

    @pytest.mark.parametrize(
        "name, set_exp, set_attr_exp, set_key_exp, get_attr_exp, get_key_exp",
        [
            # existing attribute and key
            (
                "start",
                # warn with set_info
                pytest.warns(UserWarning, match="overlaps with an existing"),
                # error with setattr
                pytest.raises(AttributeError, match="IntervalSet is immutable"),
                # error with setitem
                pytest.raises(RuntimeError, match="IntervalSet is immutable"),
                # attr should not match metadata
                pytest.raises(AssertionError),
                # key should not match metadata
                pytest.raises(AssertionError),
            ),
            # existing attribute and key
            (
                "end",
                # warn with set_info
                pytest.warns(UserWarning, match="overlaps with an existing"),
                # error with setattr
                pytest.raises(AttributeError, match="IntervalSet is immutable"),
                # error with setitem
                pytest.raises(RuntimeError, match="IntervalSet is immutable"),
                # attr should not match metadata
                pytest.raises(AssertionError),
                # key should not match metadata
                pytest.raises(AssertionError),
            ),
            # existing attribute
            (
                "values",
                # warn with set_info
                pytest.warns(UserWarning, match="overlaps with an existing"),
                # error with setattr
                pytest.raises(AttributeError, match="IntervalSet is immutable"),
                # warn with setitem
                pytest.warns(UserWarning, match="overlaps with an existing"),
                # attr should not match metadata
                pytest.raises(AssertionError),
                # key should match metadata
                does_not_raise(),
            ),
            # existing metadata
            (
                "label",
                # no warning with set_info
                does_not_raise(),
                # no warning with setattr
                does_not_raise(),
                # no warning with setitem
                does_not_raise(),
                # attr should match metadata
                does_not_raise(),
                # key should match metadata
                does_not_raise(),
            ),
        ],
    )
    def test_iset_metadata_overlapping_names(
        self,
        iset_meta,
        name,
        set_exp,
        set_attr_exp,
        set_key_exp,
        get_attr_exp,
        get_key_exp,
    ):
        """
        Test various errors and warnings when setting metadata with overlapping names specific to IntervalSets.
        """
        assert hasattr(iset_meta, name)

        # warning when set
        with set_exp:
            iset_meta.set_info({name: np.ones(4)})
        # error when set as attribute
        with set_attr_exp:
            setattr(iset_meta, name, np.ones(4))
        # error when set as key
        with set_key_exp:
            iset_meta[name] = np.ones(4)
        # retrieve with get_info
        np.testing.assert_array_almost_equal(iset_meta.get_info(name), np.ones(4))
        # make sure it doesn't access metadata if its an existing attribute or key
        with get_attr_exp:
            np.testing.assert_array_almost_equal(getattr(iset_meta, name), np.ones(4))
        # make sure it doesn't access metadata if its an existing key
        with get_key_exp:
            np.testing.assert_array_almost_equal(iset_meta[name], np.ones(4))

    def test_iset_metadata_load_old_npz(self, iset_meta):
        """
        Test loading an old NPZ file format for IntervalSet, where metadata is saved as a dictionary using the pandas DataFrame method `to_dict`
        """
        fname = "iset_old.npz"
        np.savez(
            fname,
            start=iset_meta.values[:, 0],
            end=iset_meta.values[:, 1],
            type=np.array(["IntervalSet"], dtype=np.str_),
            _metadata=iset_meta.metadata.to_dict(),
        )

        # legacy files must be rejected by default
        with pytest.raises(ValueError, match="allow_pickle=True"):
            nap.load_file(fname)

        # explicit opt-in restores compatibility with trusted legacy files
        loaded = nap.load_file(fname, allow_pickle=True)

        np.testing.assert_array_equal(loaded.values, iset_meta.values)

        for name in iset_meta.metadata_columns:
            np.testing.assert_array_equal(loaded[name], iset_meta[name])

        # cleaning
        Path(fname).unlink()


##############
## TsdFrame ##
##############
class TestTsdFrameMetadata:
    """
    Tests for metadata specific to TsdFrame.
    """

    @pytest.fixture
    def tsdframe_meta(self):
        return nap.TsdFrame(
            t=np.arange(100),
            d=np.random.rand(100, 4),
            time_units="s",
            columns=["a", "b", "c", "d"],
            metadata={"l1": np.arange(4), "l2": ["x", "x", "y", "y"]},
        )

    def test_tsdframe_metadata_slicing(self, tsdframe_meta):
        """
        Test slicing TsdFrame with metadata using boolean indexing.
        """
        # test slicing obj[obj.mcol == mval] and obj[:, obj.mcol == mval]
        if len(tsdframe_meta.metadata_columns):
            for mcol in tsdframe_meta.metadata_columns:
                mval = tsdframe_meta._metadata[mcol][0]
                fcols = tsdframe_meta.columns[
                    np.where(tsdframe_meta._metadata[mcol] == mval)
                ]
                # assert that obj[obj.mcol == mval] does not work
                with pytest.raises(IndexError, match="boolean index did not match"):
                    tsdframe_meta[tsdframe_meta[mcol] == mval]

                # assert that obj[:, obj.mcol == mval] returns a TsdFrame
                assert isinstance(
                    tsdframe_meta[:, tsdframe_meta[mcol] == mval], nap.TsdFrame
                )
                # assert that the columns are correct
                assert np.all(
                    tsdframe_meta[:, tsdframe_meta[mcol] == mval].columns == fcols
                )
                # assert that the metadata_index equals the columns
                assert np.all(
                    tsdframe_meta[:, tsdframe_meta[mcol] == mval].metadata_index
                    == fcols
                )

    @pytest.mark.parametrize(
        "name, attr_exp, set_exp, set_attr_exp, set_key_exp, get_exp, get_attr_exp, get_key_exp",
        [
            # existing data column
            (
                "a",
                # not attribute
                pytest.raises(AssertionError),
                # error with set_info
                pytest.raises(ValueError, match="Invalid metadata name"),
                # error with setattr
                pytest.raises(ValueError, match="Invalid metadata name"),
                # shape mismatch with setitem
                pytest.raises(ValueError),
                # key error with get_info
                pytest.raises(KeyError),
                # attribute should raise error
                pytest.raises(AttributeError),
                # key should not match metadata
                pytest.raises(AssertionError),
            ),
            (
                "columns",
                # attribute exists
                does_not_raise(),
                # warn with set_info
                pytest.warns(UserWarning, match="overlaps with an existing"),
                # cannot be set as attribute
                pytest.raises(AttributeError, match="Cannot set attribute"),
                # warn when set as key
                pytest.warns(UserWarning, match="overlaps with an existing"),
                # no error with get_info
                does_not_raise(),
                # attribute should not match metadata
                pytest.raises(TypeError),
                # key should match metadata
                does_not_raise(),
            ),
            # existing metadata
            (
                "l1",
                # attribute exists
                does_not_raise(),
                # no warning with set_info
                does_not_raise(),
                # no warning with setattr
                does_not_raise(),
                # no warning with setitem
                does_not_raise(),
                # no error with get_info
                does_not_raise(),
                # attr should match metadata
                does_not_raise(),
                # key should match metadata
                does_not_raise(),
            ),
        ],
    )
    def test_tsdframe_metadata_overlapping_names(
        self,
        tsdframe_meta,
        name,
        attr_exp,
        set_exp,
        set_attr_exp,
        get_exp,
        set_key_exp,
        get_attr_exp,
        get_key_exp,
    ):
        with attr_exp:
            assert hasattr(tsdframe_meta, name)
        # warning when set
        with set_exp:
            # warnings.simplefilter("error")
            tsdframe_meta.set_info({name: np.ones(4)})
        # error when set as attribute
        with set_attr_exp:
            setattr(tsdframe_meta, name, np.ones(4))
        # error when set as key
        # skip jax (no in-place set)
        if nap.nap_config.backend != "jax":
            with set_key_exp:
                tsdframe_meta[name] = np.ones(4)
        # retrieve with get_info
        with get_exp:
            np.testing.assert_array_almost_equal(
                tsdframe_meta.get_info(name), np.ones(4)
            )
        # make sure it doesn't access metadata if its an existing attribute or key
        with get_attr_exp:
            np.testing.assert_array_almost_equal(
                getattr(tsdframe_meta, name), np.ones(4)
            )
        # make sure it doesn't access metadata if its an existing key
        with get_key_exp:
            np.testing.assert_array_almost_equal(tsdframe_meta[name], np.ones(4))

    def test_tsdframe_metadata_load_old_npz(self, tsdframe_meta):
        """
        Test loading an old NPZ file format for TsdFrame, where metadata is saved as a dictionary using the pandas DataFrame method `to_dict`
        """
        fname = "tsdframe_old.npz"
        cols_name = tsdframe_meta.columns
        if cols_name.dtype == np.dtype("O"):
            cols_name = cols_name.astype(str)

        np.savez(
            fname,
            t=tsdframe_meta.index.values,
            d=tsdframe_meta.values[:],
            start=tsdframe_meta.time_support.start,
            end=tsdframe_meta.time_support.end,
            columns=cols_name,
            type=np.array(["TsdFrame"], dtype=np.str_),
            _metadata=tsdframe_meta.metadata.to_dict(),  # save metadata as dictionary
        )

        # legacy files must be rejected by default
        with pytest.raises(ValueError, match="allow_pickle=True"):
            nap.load_file(fname)

        # explicit opt-in allows trusted legacy files
        loaded = nap.load_file(fname, allow_pickle=True)

        np.testing.assert_array_equal(loaded.index.values, tsdframe_meta.index.values)
        np.testing.assert_array_equal(loaded.values, tsdframe_meta.values)
        np.testing.assert_array_equal(loaded.columns, tsdframe_meta.columns)

        for name in tsdframe_meta.metadata_columns:
            np.testing.assert_array_equal(loaded[name], tsdframe_meta[name])
        # cleaning
        Path(fname).unlink()


#############
## TsGroup ##
#############
class TestTsGroupMetadata:
    """
    Tests for metadata specific to TsGroup.
    """

    @pytest.fixture
    def tsgroup_meta(self):
        return nap.TsGroup(
            {
                0: nap.Ts(t=np.arange(0, 200)),
                1: nap.Ts(t=np.arange(0, 200, 0.5), time_units="s"),
                2: nap.Ts(t=np.arange(0, 300, 0.2), time_units="s"),
                3: nap.Ts(t=np.arange(0, 400, 1), time_units="s"),
            },
            metadata={"label": [1, 2, 3, 4]},
        )

    @pytest.mark.parametrize(
        "name, set_exp, set_attr_exp, set_key_exp, get_exp, get_attr_exp, get_key_exp",
        [
            # pre-computed rate metadata
            (
                "rate",
                # error with set_info
                pytest.raises(ValueError, match="Invalid metadata name"),
                # error with setattr
                pytest.raises(AttributeError, match="Cannot set attribute"),
                # error with setitem
                pytest.raises(ValueError, match="Invalid metadata name"),
                # value mismatch with get_info
                pytest.raises(AssertionError),
                # value mismatch with getattr
                pytest.raises(AssertionError),
                # value mismatch with getitem
                pytest.raises(AssertionError),
            ),
            # 'rates' attribute
            (
                "rates",
                # warning with set_info
                pytest.warns(UserWarning, match="overlaps with an existing"),
                # error with setattr
                pytest.raises(AttributeError, match="Cannot set attribute"),
                # warn with setitem
                pytest.warns(UserWarning, match="overlaps with an existing"),
                # no error with get_info
                does_not_raise(),
                # get attribute is not metadata
                pytest.raises(AssertionError),
                # get key is metadata
                does_not_raise(),
            ),
            # existing metadata
            (
                "label",
                # no warning with set_info
                does_not_raise(),
                # no warning with setattr
                does_not_raise(),
                # no warning with setitem
                does_not_raise(),
                # no error with get_info
                does_not_raise(),
                # attr should match metadata
                does_not_raise(),
                # key should match metadata
                does_not_raise(),
            ),
        ],
    )
    def test_tsgroup_metadata_overlapping_names(
        self,
        tsgroup_meta,
        name,
        set_exp,
        set_attr_exp,
        set_key_exp,
        get_exp,
        get_attr_exp,
        get_key_exp,
    ):
        """
        Test various errors and warnings when setting metadata with overlapping names specific to TsGroup.
        """
        assert hasattr(tsgroup_meta, name)

        # warning when set
        with set_exp:
            tsgroup_meta.set_info({name: np.ones(4)})
        # error when set as attribute
        with set_attr_exp:
            setattr(tsgroup_meta, name, np.ones(4))
        # error when set as key
        with set_key_exp:
            tsgroup_meta[name] = np.ones(4)
        # retrieve with get_info
        with get_exp:
            np.testing.assert_array_almost_equal(
                tsgroup_meta.get_info(name), np.ones(4)
            )
        # make sure it doesn't access metadata if its an existing attribute or key
        with get_attr_exp:
            np.testing.assert_array_almost_equal(
                getattr(tsgroup_meta, name), np.ones(4)
            )
        # make sure it doesn't access metadata if its an existing key
        with get_key_exp:
            np.testing.assert_array_almost_equal(tsgroup_meta[name], np.ones(4))

    def test_tsgroup_metadata_kwargs_removed(self):
        """
        Test that setting metadata as kwargs (deprecated since 0.8) raises.
        """
        with pytest.raises(TypeError, match="unexpected keyword argument 'label'"):
            nap.TsGroup(
                {
                    0: nap.Ts(t=np.arange(0, 200)),
                    1: nap.Ts(t=np.arange(0, 200, 0.5), time_units="s"),
                    2: nap.Ts(t=np.arange(0, 300, 0.2), time_units="s"),
                    3: nap.Ts(t=np.arange(0, 400, 1), time_units="s"),
                },
                label=[1, 2, 3, 4],
            )

    def test_tsgroup_drop_rate_error(self, tsgroup_meta):
        """
        Test that dropping the 'rate' metadata raises an error.
        """
        with pytest.raises(ValueError, match="Cannot drop TsGroup 'rate'!"):
            tsgroup_meta.drop_info("rate")

        with pytest.raises(ValueError, match="Cannot drop TsGroup 'rate'!"):
            tsgroup_meta.drop_info(["rate"])

        with pytest.raises(ValueError, match="Cannot drop TsGroup 'rate'!"):
            tsgroup_meta.drop_info(["label", "rate"])

        assert "label" in tsgroup_meta.metadata_columns

    def test_metadata_dict_drop_rate(self, tsgroup_meta):
        """
        Test that rate can be dropped from the metadata dict using the private drop method.
        """
        tsgroup_meta._metadata.drop("rate")
        assert "rate" not in tsgroup_meta.metadata_columns

    def test_tsgroup_metadata_load_old_npz(self, tsgroup_meta):
        """
        Test loading an old NPZ file format for TsGroup, where metadata is saved as a dictionary using the pandas DataFrame method `to_dict`
        """
        fname = "tsgroup_old.npz"
        dicttosave = {"type": np.array(["TsGroup"], dtype=np.str_)}
        # don't save rate in metadata since it will be re-added when loading
        dicttosave["_metadata"] = tsgroup_meta.metadata.drop(columns="rate").to_dict()
        nt = 0
        for n in tsgroup_meta.index:
            nt += len(tsgroup_meta[n])

        times = np.zeros(nt)
        data = np.full(nt, np.nan)
        index = np.zeros(nt, dtype=np.int64)
        k = 0
        for n in tsgroup_meta.index:
            kl = len(tsgroup_meta[n])
            times[k : k + kl] = tsgroup_meta[n].index
            index[k : k + kl] = int(n)
            k += kl

        idx = np.argsort(times)
        times = times[idx]
        index = index[idx]

        dicttosave["t"] = times
        dicttosave["index"] = index
        if not np.all(np.isnan(data)):
            dicttosave["d"] = data[idx]
        dicttosave["keys"] = np.array(tsgroup_meta.keys())
        dicttosave["start"] = tsgroup_meta.time_support.start
        dicttosave["end"] = tsgroup_meta.time_support.end

        np.savez(fname, **dicttosave)

        # legacy files must be rejected by default
        with pytest.raises(ValueError, match="allow_pickle=True"):
            nap.load_file(fname)

        # explicit opt-in allows trusted legacy files
        loaded = nap.load_file(fname, allow_pickle=True)

        np.testing.assert_array_equal(loaded.index, tsgroup_meta.index)
        np.testing.assert_array_equal(
            loaded.time_support.values, tsgroup_meta.time_support.values
        )

        for key in tsgroup_meta.index:
            np.testing.assert_array_equal(
                loaded[key].index.values, tsgroup_meta[key].index.values
            )

        for name in tsgroup_meta.metadata_columns:
            if name != "rate":
                np.testing.assert_array_equal(loaded[name], tsgroup_meta[name])
        # cleaning
        Path(fname).unlink()


##################
## Shared tests ##
##################
@pytest.fixture
def clear_metadata(obj):
    """
    Fixture for removing metadata from objects between tests
    """
    if isinstance(obj, nap.TsGroup):
        # clear metadata columns
        columns = [col for col in obj.metadata_columns if col != "rate"]
    else:
        columns = obj.metadata_columns
    obj.drop_info(columns)
    # obj.__dict__["_metadata"] = obj.metadata
    # assert isinstance(obj._metadata, pd.DataFrame)
    return obj


@pytest.mark.parametrize(
    "obj",
    [
        # IntervalSet length 4
        nap.IntervalSet(start=np.array([0, 10, 16, 25]), end=np.array([5, 15, 20, 40])),
        # IntervalSet length 1
        nap.IntervalSet(start=0, end=5),
        # TsdFrame with 4 columns
        nap.TsdFrame(
            t=np.arange(100),
            d=np.random.rand(100, 4),
            time_units="s",
        ),
        # TsdFrame with 4 columns and column names
        nap.TsdFrame(
            t=np.arange(100),
            d=np.random.rand(100, 4),
            columns=["a", "b", "c", "d"],
            time_units="s",
        ),
        # TsdFrame with 1 column
        nap.TsdFrame(
            t=np.arange(100),
            d=np.random.rand(100, 1),
            time_units="s",
        ),
        # TsGroup length 4
        nap.TsGroup(
            {
                0: nap.Ts(t=np.arange(0, 200)),
                1: nap.Ts(t=np.arange(0, 200, 0.5), time_units="s"),
                2: nap.Ts(t=np.arange(0, 300, 0.2), time_units="s"),
                3: nap.Ts(t=np.arange(0, 400, 1), time_units="s"),
            }
        ),
        # TsGroup length 4 with weird keys
        nap.TsGroup(
            {
                1: nap.Ts(t=np.arange(0, 200)),
                8: nap.Ts(t=np.arange(0, 200, 0.5), time_units="s"),
                2: nap.Ts(t=np.arange(0, 300, 0.2), time_units="s"),
                13: nap.Ts(t=np.arange(0, 400, 1), time_units="s"),
            }
        ),
        # TsGroup length 1
        nap.TsGroup(
            {
                0: nap.Ts(t=np.arange(0, 200)),
            }
        ),
    ],
)
@pytest.mark.usefixtures("clear_metadata")
class TestMetadata:
    """
    Tests for metadata that are common across all objects.
    """

    @pytest.fixture
    def obj_len(self, obj):
        if isinstance(obj, nap.TsdFrame):
            return len(obj.columns)
        else:
            return len(obj)

    @pytest.mark.parametrize(
        "info",
        [
            # pd.Series
            pd.Series(index=[0, 1, 2, 3], data=[1, 1, 1, 1], name="label"),
            # np.ndarray
            np.ones(4) * 2,
            # list
            [3, 3, 3, 3],
            # tuple
            (4, 4, 4, 4),
        ],
    )
    class TestAddMetadata:
        """
        Test adding metadata with different types of input.
        """

        def test_add_metadata(self, obj, info, obj_len):
            """
            Test adding metadata with set_info.
            Test retrieval with get_info, getitem, and getattr.
            """
            info = info[:obj_len]
            if isinstance(info, pd.Series):
                if isinstance(obj, nap.TsdFrame):
                    # enforce object index
                    info = info.set_axis(obj.columns)
                elif isinstance(obj, nap.TsGroup):
                    # enforce object index
                    info = info.set_axis(obj.keys())

            # add metadata with `set_info`
            obj.set_info(label=info)

            # verify shape of metadata
            if isinstance(obj, nap.TsGroup):
                assert obj._metadata.shape == (obj_len, 2)
            else:
                assert obj._metadata.shape == (obj_len, 1)

            # verify value in private metadata
            if isinstance(info, pd.Series):
                np.testing.assert_array_almost_equal(
                    obj._metadata["label"], info[:obj_len].values
                )
            else:
                np.testing.assert_array_almost_equal(
                    obj._metadata["label"], info[:obj_len]
                )

            # verify public retrieval of metadata
            np.testing.assert_array_almost_equal(
                obj.get_info("label"), obj._metadata["label"]
            )
            np.testing.assert_array_almost_equal(obj.label, obj._metadata["label"])
            np.testing.assert_array_almost_equal(obj["label"], obj._metadata["label"])

        def test_add_metadata_key(self, obj, info, obj_len):
            """
            Test adding metadata with setitem.
            Test retrieval with get_info, getitem, and getattr.
            """
            info = info[:obj_len]
            if isinstance(info, pd.Series):
                if isinstance(obj, nap.TsdFrame):
                    # enforce object index
                    info = info.set_axis(obj.columns)
                elif isinstance(obj, nap.TsGroup):
                    # enforce object index
                    info = info.set_axis(obj.keys())

            # add metadata as key
            obj["label"] = info

            # verify shape of metadata
            if isinstance(obj, nap.TsGroup):
                assert obj._metadata.shape == (obj_len, 2)
            else:
                assert obj._metadata.shape == (obj_len, 1)

            # verify value in private metadata
            if isinstance(info, pd.Series):
                np.testing.assert_array_almost_equal(
                    obj._metadata["label"], info[:obj_len].values
                )
            else:
                np.testing.assert_array_almost_equal(
                    obj._metadata["label"], info[:obj_len]
                )

            # verify public retrieval of metadata
            # get_info
            np.testing.assert_array_almost_equal(
                obj.get_info("label"), obj._metadata["label"]
            )
            # getattr
            np.testing.assert_array_almost_equal(obj.label, obj._metadata["label"])
            # getitem
            np.testing.assert_array_almost_equal(obj["label"], obj._metadata["label"])

        def test_add_metadata_attr(self, obj, info, obj_len):
            """
            Test adding metadata with setattr.
            Test retrieval with get_info, getitem, and getattr.
            """
            info = info[:obj_len]
            if isinstance(info, pd.Series):
                if isinstance(obj, nap.TsdFrame):
                    # enforce object index
                    info = info.set_axis(obj.columns)
                elif isinstance(obj, nap.TsGroup):
                    # enforce object index
                    info = info.set_axis(obj.keys())

            # add metadata as attribute
            obj.label = info

            # verify shape of metadata
            if isinstance(obj, nap.TsGroup):
                assert obj._metadata.shape == (obj_len, 2)
            else:
                assert obj._metadata.shape == (obj_len, 1)

            # verify value in private metadata
            if isinstance(info, pd.Series):
                np.testing.assert_array_almost_equal(
                    obj._metadata["label"], info[:obj_len].values
                )
            else:
                np.testing.assert_array_almost_equal(
                    obj._metadata["label"], info[:obj_len]
                )

            # verify public retrieval of metadata
            # get_info
            np.testing.assert_array_almost_equal(
                obj.get_info("label"), obj._metadata["label"]
            )
            # getattr
            np.testing.assert_array_almost_equal(obj.label, obj._metadata["label"])
            # getitem
            np.testing.assert_array_almost_equal(obj["label"], obj._metadata["label"])

    def test_add_metadata_many(self, obj, obj_len):
        """
        Test adding multiple metadata columns with set_info.
        """
        l1 = [1] * obj_len
        l2 = [2] * obj_len
        l3 = [3] * obj_len
        # add with set_info kwargs
        obj.set_info(l1=l1, l2=l2, l3=l3)

        # verify shape and value in private metadata
        if isinstance(obj, nap.TsGroup):
            assert obj._metadata.shape == (obj_len, 4)
        else:
            assert obj._metadata.shape == (obj_len, 3)

        [
            np.testing.assert_array_almost_equal(obj._metadata[col], label)
            for col, label in zip(["l1", "l2", "l3"], [l1, l2, l3])
        ]

    @pytest.mark.parametrize(
        "info",
        [
            # single column
            pd.DataFrame(index=[0, 1, 2, 3], data=[0, 0, 0, 0], columns=["label"]),
            # multiple columns
            pd.DataFrame(
                index=[0, 1, 2, 3],
                data=[[0, "a"], [0, "b"], [0, "c"], [0, "d"]],
                columns=["l1", "l2"],
            ),
        ],
    )
    def test_add_metadata_df(self, obj, info, obj_len):
        """
        Test adding metadata with a DataFrame.
        """
        # get proper length of metadata
        info = info.iloc[:obj_len]

        if isinstance(obj, nap.TsdFrame):
            # enforce object index
            info = info.set_axis(obj.columns, axis=0)
        elif isinstance(obj, nap.TsGroup):
            # enforce object index
            info = info.set_axis(obj.keys(), axis=0)

        # add metadata with `set_info`
        obj.set_info(info)

        # verify shape and value in private metadata
        if isinstance(obj, nap.TsGroup):
            assert obj._metadata.shape == (obj_len, len(info.columns) + 1)
            pd.testing.assert_frame_equal(obj.metadata[info.columns], info)
        else:
            assert obj._metadata.shape == (obj_len, len(info.columns))
            pd.testing.assert_frame_equal(obj.metadata, info)

        # verify public retrieval of metadata
        for col in info.columns:
            # get info
            np.testing.assert_array_equal(obj.get_info(col), obj._metadata[col])
            # getattr
            np.testing.assert_array_equal(getattr(obj, col), obj._metadata[col])
            # getitem
            np.testing.assert_array_equal(obj[col], obj._metadata[col])

    @pytest.mark.parametrize(
        "info",
        [
            # single column
            pd.Series(index=["label"], data=[0]),
            # multiple columns
            pd.Series(index=["l1", "l2", "l3"], data=[0, "a", np.array([1, 2])]),
        ],
    )
    def test_add_metadata_series(self, obj, info, obj_len):
        """
        Test adding metadata with a Series for length 1 objects.
        """
        if obj_len > 1:
            pytest.skip("groupby not relevant for length > 1 objects")

        obj.set_info(info)

        # verify shape and value in private metadata
        if isinstance(obj, nap.TsGroup):
            assert obj._metadata.shape == (obj_len, len(info.index) + 1)
            for col in info.index:
                np.testing.assert_array_equal(obj.metadata[col].values[0], info[col])
        else:
            assert obj._metadata.shape == (obj_len, len(info.index))
            for col in info.index:
                np.testing.assert_array_equal(obj.metadata[col].values[0], info[col])
            # np.testing.assert_array_equal(obj.metadata.values[0], info.values)

        # verify public retrieval of metadata
        for col in info.index:
            # get info
            np.testing.assert_array_equal(obj.get_info(col)[0], obj._metadata[col][0])
            # getattr
            np.testing.assert_array_equal(getattr(obj, col)[0], obj._metadata[col][0])
            # getitem
            np.testing.assert_array_equal(obj[col][0], obj._metadata[col][0])

    @pytest.fixture
    def metadata_slice_type_error(self, obj_len):
        """
        Fixture to return the appropriate error when setting metadata with a slice.
        If the object is length 1, it should not raise an error.
        """
        if obj_len > 1:
            return pytest.raises(
                TypeError,
                match="Cannot set the following metadata",
            )
        else:
            return does_not_raise()

    @pytest.fixture
    def metadata_length_error(self, obj_len):
        """
        Fixture to return the appropriate error when setting metadata with a slice.
        If the object is length 1, it should not raise an error.
        """
        if obj_len > 1:
            return pytest.raises(
                ValueError,
                match="input array length 100 does not match",
            )
        else:
            return does_not_raise()

    @pytest.mark.parametrize(
        "args, kwargs, expected",
        [
            (
                # invalid names as integers
                [pd.DataFrame(data=np.random.randint(0, 5, size=(4, 3)))],
                {},
                pytest.raises(TypeError, match="Invalid metadata type"),
            ),
            (
                # invalid names as strings starting with a number
                [
                    {"1": np.ones(4)},
                ],
                {},
                pytest.warns(UserWarning, match="starts with a number"),
            ),
            (
                # invalid names with spaces
                [
                    {"l 1": np.ones(4)},
                ],
                {},
                pytest.warns(UserWarning, match="contains a special character"),
            ),
            (
                # invalid names with periods
                [
                    {"1.1": np.ones(4)},
                ],
                {},
                pytest.warns(UserWarning, match="contains a special character"),
            ),
            (
                # metadata with wrong length
                [],
                {"label": np.zeros(100)},
                "metadata_length_error",
            ),
            (
                # metadata dataframe with mismatching index
                [
                    pd.DataFrame(
                        index=["r", "s", "t", "q"],
                        data=np.random.randint(0, 5, size=(4, 3)),
                        columns=["l1", "l2", "l3"],
                    )
                ],
                {},
                pytest.raises(
                    ValueError,
                    match="Metadata index does not match",
                ),
            ),
            (
                # metadata series with mismatching index
                [{"label": pd.Series(index=["r", "s", "t", "q"], data=[1, 2, 3, 4])}],
                {},
                pytest.raises(
                    ValueError,
                    match="Metadata index does not match",
                ),
            ),
            (
                # wrong type for metadata argument
                [np.zeros(4)],
                {},
                pytest.raises(
                    TypeError,
                    match="should be passed as a keyword argument",
                ),
            ),
            (
                # wrong type for metadata arg and metadata value
                [slice(4)],
                {},
                pytest.raises(
                    TypeError,
                    match="should be passed as a keyword argument",
                ),
            ),
            (
                # wrong type for metadata value
                [{"label": slice(4)}],
                {},
                "metadata_slice_type_error",
            ),
        ],
    )
    def test_add_metadata_error(self, obj, obj_len, args, kwargs, expected, request):
        """
        Test for errors when adding metadata.
        """
        type(obj._metadata)
        # trim to appropriate length
        if len(args):
            if isinstance(args[0], pd.DataFrame):
                metadata = args[0].iloc[:obj_len]
            elif isinstance(args[0], dict):
                metadata = {
                    k: (v[:obj_len] if type(v) != slice else v)
                    for k, v in args[0].items()
                }
            else:
                metadata = args[0]
        else:
            metadata = None

        if isinstance(expected, str):
            # check for fixture
            expected = request.getfixturevalue(expected)

        with expected:
            obj.set_info(metadata, **kwargs)

    def test_add_metadata_key_error(self, obj, obj_len):
        """
        Test for errors when adding metadata with a key.
        """
        # type specific key errors
        info = np.ones(obj_len)
        if isinstance(obj, nap.IntervalSet):
            with pytest.raises(RuntimeError, match="IntervalSet is immutable"):
                obj[0] = info
            with pytest.raises(RuntimeError, match="IntervalSet is immutable"):
                obj["start"] = info
            with pytest.raises(RuntimeError, match="IntervalSet is immutable"):
                obj["end"] = info

        elif isinstance(obj, nap.TsGroup):
            # currently obj[0] does not raise an error for TsdFrame
            with pytest.raises(TypeError, match="Metadata keys must be strings!"):
                obj[0] = info

    @pytest.mark.parametrize(
        "idx",
        [
            0,
            (0, 0),
            {"label": 1},
        ],
    )
    def test_get_info_error(self, obj, obj_len, idx):
        """
        Test get_info with invalid index.
        """
        obj.set_info(label=[1] * obj_len)
        with pytest.raises(TypeError):
            obj.get_info(idx)

    def test_overwrite_metadata(self, obj, obj_len):
        """
        Test for overwriting metadata with set_info, setitem, and setattr.
        """
        # add metadata
        obj.set_info(label=[1] * obj_len)
        assert np.all(obj.label == 1)

        obj.set_info(label=[2] * obj_len)
        assert np.all(obj.label == 2)

        obj["label"] = [3] * obj_len
        assert np.all(obj.label == 3)

        obj.label = [4] * obj_len
        assert np.all(obj.label == 4)

    def test_drop_metadata(self, obj, obj_len):
        """
        Test for dropping metadata with drop_info.
        """
        info = np.ones(obj_len)
        obj.set_info(label=info)
        assert "label" in obj.metadata_columns
        obj.drop_info("label")
        assert "label" not in obj.metadata_columns

    @pytest.mark.parametrize(
        "drop, error",
        [
            (
                "not_info",
                pytest.raises(KeyError, match="Metadata column not_info not found"),
            ),
            (
                ["not_info", "not_info2"],
                pytest.raises(
                    KeyError,
                    match=r"Metadata column\(s\) \['not_info', 'not_info2'\] not found",
                ),
            ),
            (
                ["label", "not_info"],
                pytest.raises(
                    KeyError, match=r"Metadata column\(s\) \['not_info'\] not found"
                ),
            ),
            (0, pytest.raises(TypeError, match="Invalid metadata column")),
        ],
    )
    def test_drop_metadata_error(self, obj, obj_len, drop, error):
        """
        Test for errors when dropping metadata.
        """
        info = np.ones(obj_len)
        obj.set_info(label=info)

        with error:
            obj.drop_info(drop)

        # make sure label doesn't get dropped if in list
        if isinstance(drop, list) and ("label" in drop):
            assert "label" in obj.metadata_columns

    def test_restrict_metadata(self, obj, obj_len):
        """
        Test for restricting metadata with restrict_info.
        """
        info = np.ones(obj_len)
        obj.set_info(l1=info, l2=info * 2, l3=info * 3)
        for col in ["l1", "l2", "l3"]:
            assert col in obj.metadata_columns

        # restrict to 1 key
        obj.restrict_info("l1")
        assert "l1" in obj.metadata_columns
        for col in ["l2", "l3"]:
            assert col not in obj.metadata_columns

        # rate should always be present in TsGroup
        if isinstance(obj, nap.TsGroup):
            assert "rate" in obj.metadata_columns

        # restrict to multiple keys
        obj.set_info(l2=info * 2, l3=info * 3, l4=info * 4)
        obj.restrict_info(["l1", "l2"])
        for col in ["l1", "l2"]:
            assert col in obj.metadata_columns
        for col in ["l3", "l4"]:
            assert col not in obj.metadata_columns

        # rate should always be present in TsGroup
        if isinstance(obj, nap.TsGroup):
            assert "rate" in obj.metadata_columns

    @pytest.mark.parametrize(
        "keep, error",
        [
            (
                "not_info",
                pytest.raises(
                    KeyError,
                    match=r"Metadata column\(s\) \['not_info'\] not found",
                ),
            ),
            (
                ["not_info", "not_info2"],
                pytest.raises(
                    KeyError,
                    match=r"Metadata column\(s\) \['not_info', 'not_info2'\] not found",
                ),
            ),
            (
                ["label", 0],
                pytest.raises(KeyError, match=r"Metadata column\(s\) \[0\] not found"),
            ),
            (0, pytest.raises(TypeError, match="Invalid metadata column")),
        ],
    )
    def test_restrict_metadata_error(self, obj, obj_len, keep, error):
        """
        Test for errors when dropping metadata.
        """
        info = np.ones(obj_len)
        obj.set_info(label=info, other=info * 2)

        with error:
            obj.restrict_info(keep)

        # make sure nothing gets dropped
        assert "label" in obj.metadata_columns
        assert "other" in obj.metadata_columns

    # test naming overlap of shared attributes
    @pytest.mark.parametrize(
        "name",
        [
            "set_info",
            "_metadata",
            "metadata",
            "_class_attributes",
        ],
    )
    def test_metadata_overlapping_names(self, obj, obj_len, name):
        """
        Test for metadata names that overlap with existing attributes.
        """
        values = np.ones(obj_len)

        # set some metadata to force assertion error with "_metadata" case
        obj.set_info(label=values)

        # assert attribute exists
        assert hasattr(obj, name)

        # warning when set
        with pytest.warns(UserWarning, match="overlaps with an existing"):
            obj.set_info({name: values})
        # error when set as attribute
        with pytest.raises(AttributeError, match="Cannot set attribute"):
            setattr(obj, name, values)
        # warning when set as key
        with pytest.warns(UserWarning, match="overlaps with an existing"):
            obj[name] = values
        # retrieve with get_info
        np.testing.assert_array_almost_equal(obj.get_info(name), values)
        # make sure it doesn't access metadata if its an existing attribute or key
        with pytest.raises((AssertionError, ValueError, TypeError)):
            np.testing.assert_array_almost_equal(getattr(obj, name), values)
        # access metadata as key
        np.testing.assert_array_almost_equal(obj[name], values)

    # test metadata that can only be accessed as key
    @pytest.mark.parametrize(
        "name",
        [
            "l.1",
            "l 1",
            "0",
        ],
    )
    def test_metadata_nonattribute_names(self, obj, obj_len, name):
        """
        Test for adding metadata with names that cannot be accessed as attributes.
        """
        values = np.ones(obj_len)

        # set some metadata to force assertion error with "_metadata" case
        with pytest.warns(UserWarning, match="cannot be accessed as an attribute"):
            obj.set_info({name: values})

        # make sure it can be accessed with get_info
        np.testing.assert_array_almost_equal(obj.get_info(name), values)
        # make sure it can be accessed as key
        np.testing.assert_array_almost_equal(obj[name], values)

    @pytest.mark.parametrize("label, val", [([1, 1, 2, 2], 2)])
    def test_metadata_slicing(self, obj, label, val, obj_len):
        """
        Test slicing of metadata with a boolean
        """
        # slicing not relevant for length 1 objects
        if obj_len > 1:
            # add label
            obj.set_info(label=label, extra=[0, 1, 2, 3])

            # test slicing
            if isinstance(obj, nap.TsdFrame):
                obj2 = obj[:, obj.label == val]
            else:
                obj2 = obj[obj.label == val]

            assert isinstance(obj2, type(obj))
            assert np.all(obj2.label == val)

            if isinstance(obj, nap.IntervalSet):
                # interval set slicing resets index
                pd.testing.assert_frame_equal(
                    obj2.metadata,
                    obj.metadata[obj.label == val].reset_index(drop=True),
                )
            else:
                # other types do not reset index
                pd.testing.assert_frame_equal(
                    obj2.metadata, obj.metadata[obj.label == val]
                )

            # type specific checks
            if isinstance(obj, nap.IntervalSet):
                # slicing will update rows
                np.testing.assert_array_almost_equal(
                    obj2.values, obj.values[obj.label == val]
                )
                # number of columns should be the same
                assert np.all(obj2.columns == obj.columns)

            elif isinstance(obj, nap.TsdFrame):
                # slicing will update columns
                assert np.all(obj2.columns == obj.columns[obj.label == val])
                assert np.all(obj2.metadata_index == obj2.columns)
                # number of rows should be the same
                assert len(obj2) == len(obj)

            elif isinstance(obj, nap.TsGroup):
                # slicing will update keys
                np.testing.assert_array_almost_equal(
                    obj2.index, obj.index[obj.label == val]
                )
                # length of values should be the same
                assert np.all(
                    len(values1) == len(values2)
                    for values1, values2 in zip(obj.values(), obj2.values())
                )

            # metadata columns should be the same
            assert np.all(obj2.metadata_columns == obj.metadata_columns)

    def test_metadata_index_columns(self, obj, obj_len):
        """
        Test getting multiple metadata columns with getitem and get_info.
        """
        # add metadata
        obj.set_info(one=[1] * obj_len, two=[2] * obj_len, three=[3] * obj_len)

        # test metadata columns
        assert np.all(obj["one"] == 1)
        assert np.all(
            obj[["two", "three"]] == obj._metadata[["two", "three"]].as_dataframe()
        )
        assert np.all(obj[["two", "three"]] == obj.get_info(["two", "three"]))

    def test_save_and_load_npz(self, obj, obj_len):
        """
        Test saving and loading objects with metadata as npz files.
        """
        obj.set_info(label1=[1] * obj_len, label2=[2] * obj_len)
        obj.save("obj.npz")

        with np.load("obj.npz", allow_pickle=False) as file:
            assert "_metadata" in file.keys()
            metadata = _deserialize_metadata(file["_metadata"].item())

        for k in ["label1", "label2"]:
            assert k in metadata
            np.testing.assert_array_equal(
                metadata[k],
                np.asarray(obj._metadata[k]),
            )
            np.testing.assert_array_almost_equal(obj._metadata[k], metadata[k])

        # test pynapple loading
        obj2 = nap.load_file("obj.npz")
        assert isinstance(obj2, type(obj))
        assert np.all(list(obj2._metadata.keys()) == list(obj._metadata.keys()))
        for key in obj._metadata.keys():
            np.testing.assert_array_almost_equal(
                obj2._metadata[key], obj._metadata[key]
            )

        # cleaning
        Path("obj.npz").unlink()

    @pytest.mark.parametrize(
        "metadata, group",
        [
            ({"label": [1, 1, 2, 2]}, "label"),
            ({"l1": [1, 1, 2, 2], "l2": ["a", "b", "b", "b"]}, ["l1", "l2"]),
        ],
    )
    class TestMetadataGroup:
        def test_metadata_groupby(self, obj, metadata, group, obj_len):
            """
            Test that groupby matches pandas groupby, and that get_group returns appropriate object.
            """
            if obj_len <= 1:
                pytest.skip("groupby not relevant for length 1 objects")

            obj.set_info(metadata)

            # pandas groups
            pd_groups = obj.metadata.groupby(group).groups

            # group by metadata, assert returned groups
            nap_groups = obj.groupby(group)
            # remove empty groups, since pandas doesn't return them
            # nap_nonempty = {k: v for k, v in nap_groups.items() if len(v)}
            assert nap_groups.keys() == pd_groups.keys()

            for grp, idx in nap_groups.items():
                # index same as pandas
                assert all(idx == pd_groups[grp])
                # return object with get_group argument
                obj_grp = obj.groupby(group, get_group=grp)

                # index same as pandas
                assert all(idx == pd_groups[grp])
                if isinstance(obj, nap.TsdFrame):
                    # a group is always a TsdFrame, including groups holding a single column
                    assert isinstance(obj_grp, nap.TsdFrame)

                    # columns should be the members of the group
                    assert all(obj_grp.columns == idx)

                    # get_group should carry the metadata of the group members
                    pd.testing.assert_frame_equal(
                        obj_grp.metadata, obj.metadata.loc[idx]
                    )

                    # index should be the same for both objects
                    assert all(obj_grp.index == obj.index)
                else:
                    # get_group should be the same as indexed object
                    pd.testing.assert_frame_equal(obj_grp.metadata, obj[idx].metadata)

                    # index should be the same for both objects
                    assert all(obj_grp.index == obj[idx].index)

        @pytest.mark.parametrize(
            "bad_group, get_group, err",
            [
                (
                    "labels",
                    None,
                    pytest.raises(
                        ValueError, match="Metadata column 'labels' not found"
                    ),
                ),
                (
                    ["label", "l2"],
                    None,
                    pytest.raises(ValueError, match="not found"),
                ),
                (
                    None,
                    3,
                    pytest.raises(ValueError, match="Group '3' not found in metadata"),
                ),
            ],
        )
        def test_metadata_groupby_error(
            self, obj, obj_len, metadata, group, bad_group, get_group, err
        ):
            """
            Tests errors when groupby is called with invalid group or get_group.
            """
            if obj_len <= 1:
                pytest.skip("groupby not relevant for length 1 objects")

            obj.set_info(metadata)

            if bad_group is not None:
                group = bad_group

            # groupby with invalid key
            with err:
                obj.groupby(group, get_group)

        @pytest.mark.parametrize("func", [np.mean, np.sum, np.max, np.min])
        def test_metadata_groupby_apply_numpy(
            self, obj, metadata, group, func, obj_len
        ):
            """
            Tests groupby_apply with various numpy functions
            """
            if obj_len <= 1:
                pytest.skip("groupby not relevant for length 1 objects")

            obj.set_info(metadata)
            groups = obj.groupby(group)

            # apply numpy function through groupby_apply
            grouped_out = obj.groupby_apply(group, func)

            for grp, idx in groups.items():
                # check that the output is the same as applying the function to the indexed object
                if isinstance(obj, nap.TsdFrame):
                    np.testing.assert_array_almost_equal(
                        func(obj.loc[idx]), grouped_out[grp]
                    )
                else:
                    np.testing.assert_array_almost_equal(
                        func(obj[idx]), grouped_out[grp]
                    )

        @pytest.mark.parametrize(
            "func, ep, func_kwargs",
            [
                (np.mean, None, dict(axis=-1)),
                (np.mean, "a", dict(axis=-1)),
            ],
        )
        def test_metadata_groupby_apply_func_kwargs(
            self, obj, obj_len, metadata, group, func, ep, func_kwargs
        ):
            """
            Tests groupby_apply with a function that takes additional arguments.
            """
            if obj_len <= 1:
                pytest.skip("groupby not relevant for length 1 objects")

            obj.set_info(metadata)
            groups = obj.groupby(group)
            grouped_out = obj.groupby_apply(group, func, ep, **func_kwargs)

            for grp, idx in groups.items():
                # applying the function to the group should match groupby_apply
                obj_idx = obj.groupby(group, get_group=grp)
                if ep:
                    np.testing.assert_array_almost_equal(
                        func(**{ep: obj_idx, **func_kwargs}), grouped_out[grp]
                    )
                else:
                    np.testing.assert_array_almost_equal(
                        func(obj_idx, **func_kwargs), grouped_out[grp]
                    )

        @pytest.mark.parametrize(
            "func, ep, err",
            [
                (  # input_key is not string
                    nap.compute_tuning_curves,
                    1,
                    pytest.raises(TypeError, match="input_key must be a string"),
                ),
                (  # input_key does not exist in function
                    nap.compute_tuning_curves,
                    "epp",
                    pytest.raises(KeyError, match="does not have input parameter"),
                ),
                (  # function missing required inputs, or incorrect input type
                    nap.compute_tuning_curves,
                    "epochs",
                    pytest.raises(TypeError),
                ),
            ],
        )
        def test_groupby_apply_errors(
            self, obj, obj_len, metadata, group, func, ep, err
        ):
            """
            Tests groupby_apply
            """
            if obj_len <= 1:
                pytest.skip("groupby not relevant for length 1 objects")

            obj.set_info(metadata)
            with err:
                obj.groupby_apply(group, func, ep)


#########################################
## Tests for metadata dictionary class ##
#########################################
@pytest.mark.parametrize(
    "index, data",
    [
        (
            np.arange(4),
            {
                "label": np.array([1, 2, 3, 4]),
                "other": np.array(["a", "b", "c", "d"]),
                "more": np.array([[1, 2], [3, 4], [5, 6], [7, 8]]),
            },
        ),
        (
            np.arange(1),
            {
                "label": np.array([1]),
                "other": np.array(["a"]),
                "more": np.array([[1, 2]]),
            },
        ),
    ],
)
class TestMetadataDict:
    """
    Tests for private metadata dictionary class methods that are used internally.
    """

    def test_metadata_dict_init(self, index, data):
        """
        Test metadata dictionary initialization.
        Used when slicing metadata to maintain the metadata type
        """
        meta = _Metadata(index, data)
        np.testing.assert_array_equal(meta.index, index)
        assert meta.shape == (len(index), len(data))
        assert meta.columns == list(data.keys())
        for key in data.keys():
            np.testing.assert_array_equal(meta[key], data[key])

    @pytest.mark.parametrize(
        "loc1, return_type1, expected1",
        [
            # supported indices
            (pd.Series([False, True, True, False]), _Metadata, None),
            ([True, False, False, False], _Metadata, None),
            (0, _Metadata, None),
            ([0], _Metadata, None),
            ([], _Metadata, None),
            ([0, 1], _Metadata, None),
            (slice(None), _Metadata, None),
            (np.array([2, 3]), _Metadata, None),
            (pd.Index([0, 3]), _Metadata, None),
            # errors
            (
                "label",
                None,
                pytest.raises(KeyError),
            ),
            (
                100,
                None,
                pytest.raises(KeyError),
            ),
            (
                [True, False, False, False, False],
                None,
                pytest.raises(IndexError, match="boolean index"),
            ),
            (
                ["label", "other"],
                None,
                pytest.raises(KeyError),
            ),
            (
                pd.DataFrame(data=[0, 1, 2, 3]),
                None,
                pytest.raises(TypeError),
            ),
            (
                slice(0, 2),
                None,
                pytest.raises(TypeError, match="Unknown metadata index"),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "loc2, return_type2, expected2",
        [
            # supported column indexes
            (None, _Metadata, does_not_raise()),
            ("label", _Metadata, does_not_raise()),
            (["label", "other"], _Metadata, does_not_raise()),
            # errors
            (
                "info",
                None,
                pytest.raises(KeyError),
            ),
            (
                ["label", "info"],
                None,
                pytest.raises(KeyError),
            ),
            (0, None, pytest.raises(TypeError)),
        ],
    )
    def test_metadata_dict_loc(
        self, index, data, loc1, return_type1, expected1, loc2, return_type2, expected2
    ):
        """
        Test getting metadata with loc
        """
        meta = _Metadata(index, data)
        if (
            isinstance(loc1, (list, np.ndarray, pd.Index))
            and (len(index) == 1)
            and (len(loc1) > 1)
            and (return_type1 is not None)
        ):
            pytest.skip("array-like not relevant for length 1 objects")

        if isinstance(loc1, pd.Series):
            loc1 = loc1[: len(index)]
            if return_type1 is not None:
                # if return type is not None, set index to loc1
                loc1 = loc1.set_axis(index)

        ## set up test instance
        # set up loc
        if loc2 is None:
            loc = loc1
        else:
            loc = (loc1, loc2)
        # return type None has priority, otherwise use return_type2
        if (return_type1 is None) or (return_type2 is None):
            return_type = None
        else:
            return_type = return_type2
        # expected1 has priority over expected2
        if expected1 is None:
            expected = expected2
        else:
            expected = expected1

        with expected:
            meta.loc[loc]

        if return_type is not None:
            assert isinstance(meta.loc[loc], return_type)

            if isinstance(loc, tuple):
                np.testing.assert_array_equal(meta.loc[loc].index, index[loc[0]])
                if isinstance(loc[1], str):
                    # tuple that returns some value
                    np.testing.assert_array_equal(
                        meta.loc[loc][loc[1]], data[loc[1]][loc[0]]
                    )
                else:
                    # tuple that returns a _Metadata object
                    for key in loc[1]:
                        np.testing.assert_array_equal(
                            meta.loc[loc][key], data[key][loc[0]]
                        )
            else:
                # single index that returns a _Metadata object
                np.testing.assert_array_equal(meta.loc[loc].index, index[loc])
                for key in data.keys():
                    np.testing.assert_array_equal(meta.loc[loc][key], data[key][loc])

    def test_metadata_dict_loc_tuple_error(self, index, data):
        """
        Test error when accessing metadata with loc using a tuple with more than 2 elements
        """
        meta = _Metadata(index, data)
        with pytest.raises(IndexError, match="Too many indices"):
            meta.loc[0, 1, 2]

    @pytest.mark.parametrize(
        "loc1, return_type1, expected1",
        [
            # supported indices
            (pd.Series([False, True, True, False]), _Metadata, None),
            ([True, False, False, False], _Metadata, None),
            (0, _Metadata, None),
            ([0], _Metadata, None),
            ([], _Metadata, None),
            ([0, 1], _Metadata, None),
            (slice(None), _Metadata, None),
            (slice(0, 10), _Metadata, None),
            (np.array([1, 2]), _Metadata, None),
            (pd.Index([0, 3]), _Metadata, None),
            (pd.DataFrame(data=[0, 1, 2, 3]), _Metadata, None),
            # errors
            (
                "label",
                None,
                pytest.raises(IndexError, match="only integers, slices"),
            ),
            (
                100,
                None,
                pytest.raises(IndexError, match="index 100 is out of bounds"),
            ),
            (
                [True, False, False, False, False],
                None,
                pytest.raises(IndexError, match="boolean index did not match"),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "loc2, return_type2, expected2",
        [
            # supported column indexes
            (None, _Metadata, does_not_raise()),
            (0, _Metadata, does_not_raise()),
            ([0, 1], _Metadata, does_not_raise()),
            (slice(None), _Metadata, does_not_raise()),
            (slice(0, 10), _Metadata, does_not_raise()),
            ([True, False, True], _Metadata, does_not_raise()),
            ([False, False, False], _Metadata, does_not_raise()),
            ([], _Metadata, does_not_raise()),
            # errors
            ("label", None, pytest.raises(IndexError, match="only integers, slices")),
            (
                ["label", "other"],
                None,
                pytest.raises(IndexError, match="only integers, slices"),
            ),
            (
                100,
                None,
                pytest.raises(IndexError, match="index 100 is out of bounds"),
            ),
            (
                [True, False, False, False, False],
                None,
                pytest.raises(IndexError, match="boolean index did not match"),
            ),
        ],
    )
    def test_metadata_dict_iloc(
        self, index, data, loc1, return_type1, expected1, loc2, return_type2, expected2
    ):
        """
        Test getting metadata with iloc
        """
        meta = _Metadata(index, data)
        if (
            isinstance(loc1, (list, np.ndarray, pd.Index, pd.DataFrame))
            and (len(index) == 1)
            and (len(loc1) > 1)
            and (return_type1 is not None)
        ):
            pytest.skip("array-like not relevant for length 1 objects")

        if isinstance(loc1, pd.Series):
            loc1 = loc1[: len(index)]

        ## set up test instance
        # set up loc
        if loc2 is None:
            loc = loc1
        else:
            loc = (loc1, loc2)
        # return type None has priority, otherwise use return_type2
        if (return_type1 is None) or (return_type2 is None):
            return_type = None
        else:
            return_type = return_type2
        # expected1 has priority over expected2
        if expected1 is None:
            expected = expected2
        else:
            expected = expected1

        with expected:
            meta.iloc[loc]

        if return_type is not None:
            assert isinstance(meta.iloc[loc], return_type)

            columns = (
                np.array(list(data.keys()))[loc2]
                if loc2 is not None
                else list(data.keys())
            )
            if isinstance(columns, str):
                columns = [columns]
            rows = index[loc1]

            for col in columns:
                np.testing.assert_array_equal(meta.iloc[loc][col], data[col][rows])

    def test_metadata_dict_loc_tuple_error(self, index, data):
        """
        Test error when accessing metadata with loc using a tuple with more than 2 elements
        """
        meta = _Metadata(index, data)
        with pytest.raises(IndexError, match="Too many indices"):
            meta.iloc[0, 1, 2]

    @pytest.mark.parametrize(
        "dropped",
        [
            "label",
            ["label"],
            ["label", "info"],
        ],
    )
    def test_metadata_dict_drop(self, index, data, dropped):
        """
        Test dropping metadata from the metadata dictionary directly
        """
        meta = _Metadata(index, data)
        meta["info"] = [2] * len(index)

        meta.drop(dropped)
        if not isinstance(dropped, list):
            dropped = [dropped]
        # check that dropped columns are not in metadata
        for drop in dropped:
            assert drop not in meta.columns
        # check that remaining columns are still in metadata
        for no_drop in np.setdiff1d(["label", "info"], dropped):
            assert no_drop in meta.columns

    @pytest.mark.parametrize(
        "dropped, expected",
        [
            (
                "not_info",
                pytest.raises(KeyError, match="Metadata column not_info not found"),
            ),
            (
                ["not_info"],
                pytest.raises(
                    KeyError, match=r"Metadata column\(s\) \['not_info'\] not found"
                ),
            ),
            (
                ["label", "not_info"],
                pytest.raises(
                    KeyError, match=r"Metadata column\(s\) \['not_info'\] not found"
                ),
            ),
            (
                ["not_info", "label", "info"],
                pytest.raises(
                    KeyError,
                    match=r"Metadata column\(s\) \['not_info', 'info'\] not found",
                ),
            ),
            (0, pytest.raises(TypeError, match="Invalid metadata column")),
        ],
    )
    def test_metadata_dict_drop_error(self, index, data, dropped, expected):
        """
        Test dropping metadata with invalid key(s)
        """
        meta = _Metadata(index, data)
        with expected:
            meta.drop(dropped)
        assert "label" in meta.columns

    def test_metadata_dict_copy(self, index, data):
        """
        Test copying metadata dictionaries
        """
        meta1 = _Metadata(index, data)
        meta2 = meta1.copy()
        assert meta1.keys() == meta2.keys()
        for key in meta1.keys():
            np.testing.assert_array_equal(meta1[key], meta2[key])
        assert id(meta1) != id(meta2)
        meta2["info"] = [3] * len(index)
        assert "info" not in meta1.keys()

    def test_metadata_dict_join(self, index, data):
        """
        Test joining metadata dictionary columns.
        """
        meta1 = _Metadata(index)
        meta2 = _Metadata(index)
        meta1["l1"] = [1] * len(index)
        meta2["l2"] = [2] * len(index)

        # join on meta1
        meta1.join(meta2)
        # l1 should be first
        assert list(meta1.keys()) == ["l1", "l2"]
        assert "l1" not in meta2.keys()

        # join on meta2
        meta1.drop("l2")
        meta2.join(meta1)
        # l2 should be first
        assert list(meta2.keys()) == ["l2", "l1"]
        assert "l2" not in meta1.keys()

        # assert type for join
        meta3 = {"l2": [2] * len(index)}
        with pytest.raises(
            TypeError, match="Can only join with another _Metadata object"
        ):
            meta1.join(meta3)

    def test_metadata_dict_merge(self, index, data):
        """
        Test joining metadata dictionary rows.
        """
        meta1 = _Metadata(index)
        meta2 = _Metadata(index)
        meta1["l1"] = [1] * len(index)
        meta2["l1"] = [2] * len(index)

        # join on meta1, make sure warning is raised
        with pytest.warns(
            UserWarning, match="may result in duplicate and unsorted indices"
        ):
            meta1.merge(meta2)
        np.testing.assert_array_equal(meta1["l1"], [1] * len(index) + [2] * len(index))
        np.testing.assert_array_equal(meta1.index, np.hstack((index, index)))

        # join on meta2
        meta1 = _Metadata(index)
        meta1["l1"] = [1] * len(index)
        with pytest.warns(
            UserWarning, match="may result in duplicate and unsorted indices"
        ):
            meta2.merge(meta1)
        np.testing.assert_array_equal(meta2["l1"], [2] * len(index) + [1] * len(index))
        np.testing.assert_array_equal(meta2.index, np.hstack((index, index)))

        # assert type for merge
        meta3 = {"l1": [2] * len(index)}
        with pytest.raises(
            TypeError, match="Can only merge with another _Metadata object"
        ):
            meta1.merge(meta3)

    @pytest.mark.parametrize(
        "col, new_index, axis, expected",
        [
            # duplicate column
            (
                "l1",
                None,
                1,
                pytest.raises(
                    ValueError, match=r"Metadata column\(s\) \['l1'\] already exists"
                ),
            ),
            # mismatched index value
            (
                "l2",
                "value",
                1,
                pytest.raises(ValueError, match=r"Metadata indices must match"),
            ),
            # mismatched index length
            (
                "l2",
                "length",
                1,
                pytest.raises(ValueError, match=r"Metadata indices must match"),
            ),
            # mismatched column names
            (
                "l2",
                None,
                0,
                pytest.raises(ValueError, match=r"Column names must match"),
            ),
        ],
    )
    def test_metadata_dict_join_errors(
        self, index, data, col, new_index, axis, expected
    ):
        """
        Test for axis out of bounds error
        """
        meta1 = _Metadata(index)
        meta2 = meta1.copy()
        meta1["l1"] = [1] * len(index)
        meta2[col] = [2] * len(index)

        if new_index is not None:
            if new_index == "value":
                meta2.index = np.arange(100, 100 + len(index))
            elif new_index == "length":
                meta2 = meta2.iloc[: len(index) - 1]

        with expected:
            if axis == 1:
                meta1.join(meta2)
            else:
                meta1.merge(meta2)

    def test_metadata_dict_repr(self, index, data):
        """
        Test metadata dictionary string representation
        """
        meta = _Metadata(index, data)
        assert isinstance(meta.__repr__(), str)
        # check special length 1 strings returned from iloc and loc
        assert isinstance(meta.iloc[0].__repr__(), str)
        assert isinstance(meta.loc[0].__repr__(), str)
        # test empty
        assert isinstance(meta[[]].__repr__(), str)


##############################
## more groupby_apply tests ##
##############################
class TestGroupbyApplyFunctions:
    """
    Tests for specific groupby_apply functions.
    """

    @pytest.fixture
    def tsgroup_gba(self):
        """
        Fixture to return a TsGroup with metadata.
        """
        units = {
            1: np.geomspace(1, 100, 1000),
            2: np.geomspace(1, 100, 2000),
            3: np.geomspace(1, 100, 3000),
            4: np.geomspace(1, 100, 4000),
        }
        return nap.TsGroup(
            units, metadata={"label": ["A", "A", "B", "B"], "depth": [10, 20, 30, 40]}
        )

    @pytest.fixture
    def iset_gba(self):
        """
        Fixture to return an IntervalSet with metadata.
        """
        start = [1, 21, 41, 61, 81]
        end = [10, 30, 50, 70, 90]
        label = [1, 1, 1, 2, 2]
        return nap.IntervalSet(start=start, end=end, metadata={"label": label})

    @pytest.fixture
    def tsdframe_gba(self):
        """
        Fixture to return a TsdFrame with metadata.
        """
        return nap.TsdFrame(
            t=np.linspace(1, 100, 1000),
            d=np.random.rand(1000, 4),
            time_units="s",
            metadata={"label": ["x", "x", "y", "z"], "region": ["a", "a", "b", "b"]},
        )

    def test_groupby_apply_column_reduction_on_single_column_group(self, tsdframe_gba):
        """
        Test that a column-wise reduction works on a group holding a single column. If such a
        group collapses to a Tsd, np.mean(..., axis=1) raises an AxisError.
        """
        groups = tsdframe_gba.groupby("label")

        # the fixture is shared, so guard the property this test relies on
        assert 1 in map(len, groups.values()), "fixture must hold a single-column group"

        # column reduction should raise no error
        tsdframe_gba.groupby_apply("label", np.mean, axis=1)

    @pytest.mark.parametrize(
        "by, func, func_kwargs, column_source",
        [
            ("label", np.mean, {"axis": 1}, "groups"),
            (["label", "region"], np.mean, {"axis": 1}, "groups"),
            ("label", lambda x: x - np.mean(x.values, 1, keepdims=True), {}, "input"),
        ],
        ids=["aggregate", "aggregate-two-keys", "transform"],
    )
    def test_metadata_groupby_apply_return_tsdframe(
        self, tsdframe_gba, by, func, func_kwargs, column_source
    ):
        """
        Test the return_tsdframe option when a TsdFrame is grouped. The columns of the result
        come either from the groups or from the input:
        1. aggregation gives one column per group, named after it, and one metadata column per
           grouping name, holding that name's component of the group name
        2. transformation gives back the input's columns, which keep their names and all of their
           metadata
        """
        if column_source == "groups":
            columns = list(tsdframe_gba.groupby(by).keys())
            names = [c if isinstance(c, tuple) else (c,) for c in columns]
            metadata = {
                b: [n[i] for n in names]
                for i, b in enumerate(by if isinstance(by, list) else [by])
            }
        else:
            columns = list(tsdframe_gba.columns)
            metadata = tsdframe_gba.metadata.to_dict("list")

        out = tsdframe_gba.groupby_apply(by, func, return_tsdframe=True, **func_kwargs)
        assert isinstance(out, nap.TsdFrame)
        assert list(out.columns) == columns
        assert out.metadata.to_dict("list") == metadata

    def test_metadata_groupby_apply_return_tsdframe_tsgroup(self, tsgroup_gba):
        """
        Test the return_tsdframe option when a TsGroup is grouped. Counting each group gives one
        column per unit, so the columns are the unit indices and they inherit the unit metadata.
        `rate` is derived from the TsGroup rather than attached to it, and is not carried over.
        """
        out = tsgroup_gba.groupby_apply(
            "label", lambda x: x.count(10), return_tsdframe=True
        )
        assert isinstance(out, nap.TsdFrame)
        assert list(out.columns) == list(tsgroup_gba.index)
        assert out.metadata.to_dict("list") == tsgroup_gba.metadata.drop(
            columns="rate"
        ).to_dict("list")

    def test_metadata_groupby_apply_return_tsdframe_intervalset(
        self, iset_gba, tsgroup_gba, tsdframe_gba
    ):
        """
        Test the return_tsdframe option when an IntervalSet is grouped. Each group is a set of
        epochs, and the applied function maps them onto a common axis, here the lags of an
        event-triggered average, so the group results stack.
        """
        out = iset_gba.groupby_apply(
            "label",
            lambda x: nap.compute_event_triggered_average(
                tsdframe_gba[:, 0], tsgroup_gba, binsize=1, window=(-2, 2), epochs=x
            ),
            return_tsdframe=True,
        )
        groups = list(iset_gba.groupby("label").keys())
        units = list(tsgroup_gba.index)

        assert isinstance(out, nap.TsdFrame)
        assert list(out.columns) == [(g, u) for g in groups for u in units]

    @pytest.mark.parametrize("column_name", [None, "name"])
    @pytest.mark.parametrize(
        "grouped, func, names",
        [
            # the function invents the names, so every group returns the same ones
            (
                "tsdframe_gba",
                lambda x: nap.TsdFrame(
                    t=x.index, d=np.ones((len(x), 2)), columns=["mean", "std"]
                ),
                ["mean", "std"],
            ),
            # the function returns the columns of another object, all of them for every group
            (
                "iset_gba",
                lambda x: nap.TsdFrame(
                    t=np.arange(3.0), d=np.ones((3, 2)), columns=["a", "b"]
                ),
                ["a", "b"],
            ),
        ],
        ids=["invented-names", "other-object-columns"],
    )
    def test_metadata_groupby_apply_return_tsdframe_colliding_names(
        self, request, grouped, func, names, column_name
    ):
        """
        Test that column names repeating across groups are prefixed with the group they came from,
        whichever object is grouped, and that the name they were given is recorded as metadata only
        when column_name asks for it.
        """
        obj = request.getfixturevalue(grouped)
        out = obj.groupby_apply(
            "label", func, return_tsdframe=True, column_name=column_name
        )
        groups = list(obj.groupby("label").keys())

        metadata = {"label": [g for g in groups for _ in names]}
        if column_name:
            metadata[column_name] = names * len(groups)

        assert list(out.columns) == [(g, n) for g in groups for n in names]
        assert out.metadata.to_dict("list") == metadata

    @pytest.mark.parametrize(
        "call, err",
        [
            (
                lambda f, _: f.groupby_apply(
                    "label", lambda x: x.shape[1], return_tsdframe=True
                ),
                pytest.raises(ValueError, match="did not preserve time"),
            ),
            (
                lambda f, _: f.groupby_apply(
                    "label", np.diff, axis=1, return_tsdframe=True
                ),
                pytest.raises(ValueError, match="returned no columns"),
            ),
            (  # restrict TsdFrame with different iset -> no shared time index
                lambda f, iset: iset.groupby_apply(
                    "label", lambda x: f.restrict(x), return_tsdframe=True
                ),
                pytest.raises(ValueError, match="not defined on the same timestamps"),
            ),
            (
                lambda f, _: f.groupby_apply("label", np.mean, return_tsdframe="yes"),
                pytest.raises(TypeError, match="return_tsdframe should be a boolean"),
            ),
        ],
    )
    def test_metadata_groupby_apply_return_tsdframe_errors(
        self, tsdframe_gba, iset_gba, call, err
    ):
        """
        Test that groupby_apply raises when the group results cannot be stacked into a TsdFrame.
        """
        with err:
            call(tsdframe_gba, iset_gba)

    def test_metadata_groupby_apply_tuning_curves(self, tsgroup_gba, iset_gba):
        """
        Test for groupby_apply with nap.compute_tuning_curves when:
        1. a TsGroup is grouped
        2. an IntervalSet is grouped
        and makes sure the outputs are different.
        """
        feature = nap.Tsd(t=np.linspace(1, 100, 100), d=np.tile(np.arange(5), 20))

        # apply to intervalset
        out = iset_gba.groupby_apply(
            "label",
            nap.compute_tuning_curves,
            "epochs",
            data=tsgroup_gba,
            features=feature,
            bins=5,
        )
        for grp, idx in iset_gba.groupby("label").items():
            tmp = nap.compute_tuning_curves(
                tsgroup_gba, feature, bins=5, epochs=iset_gba[idx]
            )
            xarray.testing.assert_identical(out[grp], tmp)

        # apply to tsgroup
        out2 = tsgroup_gba.groupby_apply(
            "label",
            nap.compute_tuning_curves,
            features=feature,
            bins=5,
        )

        # make sure groups are different
        assert out2.keys() != out.keys()
        for grp, idx in tsgroup_gba.groupby("label").items():
            tmp = nap.compute_tuning_curves(tsgroup_gba[idx], feature, bins=5)
            xarray.testing.assert_identical(out2[grp], tmp)

    def test_metadata_groupby_apply_tsgroup_lambda(self, tsgroup_gba):
        """
        Test for groupby_apply with a lambda function.
        """
        func = lambda x: np.mean(x.rate)
        out = tsgroup_gba.groupby_apply("label", func)

        for grp, idx in tsgroup_gba.groupby("label").items():
            tmp = func(tsgroup_gba[idx])
            assert out[grp] == tmp

    def test_metadata_groupby_apply_compute_mean_psd(self, tsdframe_gba, iset_gba):
        """
        Test for groupby_apply with compute_mean_power_spectral_density when:
        1. an IntervalSet is grouped
        2. a TsdFrame is grouped
        and makes sure the outputs are different.
        """

        # test on iset
        out = iset_gba.groupby_apply(
            "label",
            nap.compute_mean_power_spectral_density,
            "ep",
            sig=tsdframe_gba,
            interval_size=1,
        )
        for grp, idx in iset_gba.groupby("label").items():
            tmp = nap.compute_mean_power_spectral_density(
                tsdframe_gba, ep=iset_gba[idx], interval_size=1
            )
            pd.testing.assert_frame_equal(out[grp], tmp)

        # test on tsdframe
        out2 = tsdframe_gba.groupby_apply(
            "label",
            nap.compute_mean_power_spectral_density,
            interval_size=1,
        )
        # make sure groups are different
        assert out2.keys() != out.keys()
        for grp, idx in tsdframe_gba.groupby("label").items():
            tmp = nap.compute_mean_power_spectral_density(
                tsdframe_gba[:, idx], interval_size=1
            )
            pd.testing.assert_frame_equal(out2[grp], tmp)

    @pytest.mark.parametrize(
        "obj",
        [
            nap.TsGroup(
                {
                    1: np.geomspace(1, 100, 1000),
                    2: np.geomspace(1, 100, 2000),
                    3: np.geomspace(1, 100, 3000),
                    4: np.geomspace(1, 100, 4000),
                }
            ),
            nap.TsdFrame(
                t=np.linspace(1, 100, 1000),
                d=np.random.rand(1000, 4),
            ),
            nap.Tsd(t=np.linspace(1, 100, 1000), d=np.random.rand(1000)),
        ],
    )
    def test_metadata_groupby_apply_restrict(self, obj, iset_gba):
        """
        Test for groupby_apply with restrict on different pynapple objects.
        """
        out = iset_gba.groupby_apply("label", lambda x: obj.restrict(x))
        for grp, idx in iset_gba.groupby("label").items():
            tmp = obj.restrict(iset_gba[idx])
            if isinstance(obj, nap.TsGroup):
                for val1, val2 in zip(out[grp].values(), tmp.values()):
                    np.testing.assert_array_almost_equal(val1.index, val2.index)
            else:
                np.testing.assert_array_almost_equal(out[grp].values, tmp.values)


#########################
# test double inheritance
def get_defined_members(cls):
    """
    Get all methods and attributes explicitly defined in a class (excluding inherited ones),
    without relying on `__dir__` overrides.
    """
    # Fetch the class's dictionary directly to avoid `__dir__` overrides
    cls_dict = cls.__dict__

    # Use inspect to identify which are functions, properties, or other attributes
    return {
        name
        for name, obj in cls_dict.items()
        if not name.startswith("__")  # Ignore dunder methods
        and (
            inspect.isfunction(obj)
            or isinstance(obj, property)
            or not inspect.isroutine(obj)
        )
    }


@pytest.mark.parametrize(
    "nap_class", [nap.core.IntervalSet, nap.core.TsdFrame, nap.core.TsGroup]
)
def test_no_conflict_between_class_and_metadatamixin(nap_class):
    from pynapple.core.metadata_class import _MetadataMixin  # Adjust import as needed

    iset_members = get_defined_members(nap_class)
    metadatamixin_members = get_defined_members(_MetadataMixin)

    # Check for any overlapping names between IntervalSet and _MetadataMixin
    conflicting_members = iset_members.intersection(metadatamixin_members)

    # set_info, get_info, drop_info, groupby, and groupby_apply are overwritten for class-specific examples in docstrings
    assert len(conflicting_members) == 6, (
        f"Conflict detected! The following methods/attributes are "
        f"overwritten in IntervalSet: {conflicting_members}"
    )


@pytest.mark.unbuilt_tsgroup
@pytest.mark.parametrize("cls", [nap.TsGroup, nap.IntervalSet, nap.TsdFrame])
def test_getattr_before_init(cls):
    """An object that is not fully built has no metadata. A read of a missing
    attribute raises AttributeError, not an infinite recursion. A debugger
    reads attributes of such an object, and the recursion can crash it."""
    obj = cls.__new__(cls)
    obj.__dict__["_initialized"] = False
    for name in ["index", "rate", "_metadata"]:
        with pytest.raises(AttributeError, match=f"no attribute '{name}'"):
            getattr(obj, name)
    assert not hasattr(obj, "index")


def test_json_metadata_mixed_types():
    from pynapple.core.utils import (
        _deserialize_metadata,
        _serialize_metadata,
    )

    original = {"mixed": np.array([1, "left", None], dtype=object)}

    encoded = _serialize_metadata(original)
    restored = _deserialize_metadata(encoded)

    assert restored["mixed"].dtype == object
    np.testing.assert_array_equal(
        restored["mixed"],
        original["mixed"],
    )


@pytest.mark.parametrize(
    "original",
    [
        np.array(
            [np.str_("left"), np.float64(1.5), np.int64(2)],
            dtype=object,
        ),
        np.array(
            ["2026-01-01", "NaT", "2026-01-03"],
            dtype="datetime64[ns]",
        ),
        np.array([b"left", b"\xff\x00", b"right"], dtype="S5"),
    ],
    ids=["numpy-scalars", "datetime64", "bytes"],
)
def test_json_metadata_additional_dtypes(original):
    """Preserve supported metadata types without pickle."""
    encoded = _serialize_metadata({"test": original})
    restored = _deserialize_metadata(encoded)["test"]

    np.testing.assert_array_equal(restored, original)
    assert restored.dtype == original.dtype
    assert restored.shape == original.shape


@pytest.mark.parametrize(
    "dtype, data",
    [
        ("<i8", [1.7]),
        ("|b1", [2]),
        ("<U2", ["long_string"]),
    ],
)
def test_json_metadata_rejects_lossy_conversion(dtype, data):
    import json

    from pynapple.core.utils import _deserialize_metadata

    encoded = json.dumps(
        {
            "test": {
                "dtype": dtype,
                "shape": [1],
                "data": data,
            }
        }
    )

    with pytest.raises(ValueError):
        _deserialize_metadata(encoded)


def test_json_metadata_rejects_float_overflow():
    import json

    from pynapple.core.utils import _deserialize_metadata

    encoded = json.dumps(
        {
            "test": {
                "dtype": "<f8",
                "shape": [1],
                "data": ["1e9999"],
            }
        }
    )

    with pytest.raises(ValueError):
        _deserialize_metadata(encoded)


def test_json_metadata_rejects_oversized_unicode_dtype():
    """Reject oversized Unicode dtypes before allocating an array."""
    import json

    encoded = json.dumps(
        {
            "label": {
                "dtype": "<U100000000",
                "shape": [1],
                "data": ["test"],
            }
        }
    )

    with pytest.raises(ValueError, match="Unicode dtype too large"):
        _deserialize_metadata(encoded)


def test_json_metadata_rejects_oversized_array():
    """Reject metadata arrays whose declared size exceeds 256 MiB."""
    import json

    encoded = json.dumps(
        {
            "large_array": {
                "dtype": "<f8",
                "shape": [40_000_000],
                "data": [],
            }
        }
    )

    with pytest.raises(ValueError, match="Metadata array too large"):
        _deserialize_metadata(encoded)


def test_json_metadata_object_special_floats():
    """Preserve non-finite floats in object metadata without pickle."""
    original = {
        "mixed": np.array(
            ["left", np.nan, np.inf, -np.inf, None, "right"],
            dtype=object,
        )
    }

    encoded = _serialize_metadata(original)
    restored = _deserialize_metadata(encoded)["mixed"]

    assert restored.dtype == object
    assert restored.shape == original["mixed"].shape

    for expected, actual in zip(original["mixed"], restored):
        if isinstance(expected, float) and np.isnan(expected):
            assert isinstance(actual, float)
            assert np.isnan(actual)
        else:
            assert actual == expected
