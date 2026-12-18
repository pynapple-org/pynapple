"""Tests of _LazyTsGroup.

A lazy group must give the same results as a regular TsGroup with the same
spikes, with each source and each storage (numpy, h5py, zarr). It must read
only the spikes that an operation needs, and it must not keep them.
"""

import functools
import inspect
import os
import pickle
import tempfile
import warnings

import h5py
import numpy as np
import pandas as pd
import pytest

import pynapple as nap
from pynapple.core.lazy_ts_group import (
    _ConcatenatedArraySource,
    _LazyTsGroup,
    _SortedArraySource,
)
from pynapple.core.utils import is_lazy_array


def make_spikes():
    """Make spikes with the difficult cases:

    - keys in an unsorted order
    - an empty unit
    - a unit with one spike outside the spans of the other units
    - equal times in two units
    """
    rng = np.random.default_rng(0)
    spikes = {
        7: np.sort(rng.uniform(0, 10, 200)),
        2: np.sort(rng.uniform(5, 20, 300)),
        4: np.sort(np.concatenate([rng.uniform(1, 3, 50), [7.0, 7.0]])),
        9: np.array([]),
        3: np.array([50.0]),
    }
    spikes[2][10] = 7.0
    spikes[2] = np.sort(spikes[2])
    return spikes


SPIKES = make_spikes()
QUALITY = {k: f"q{i}" for i, k in enumerate(SPIKES)}
N_TOTAL = sum(len(t) for t in SPIKES.values())

EP = nap.IntervalSet(start=[2, 6], end=[4, 8])
TSD = nap.Tsd(t=np.linspace(0, 20, 500), d=np.arange(500.0))
EVENT = nap.Ts(t=np.linspace(1, 19, 30))


def make_eager(spikes):
    with warnings.catch_warnings():
        # empty and single-spike units give warnings about their time support
        warnings.simplefilter("ignore")
        return nap.TsGroup(
            {k: nap.Ts(t) for k, t in spikes.items()},
            metadata={"quality": [QUALITY[k] for k in spikes]},
        )


#################################
# Storage and sources
#################################


class CountingArray:
    """Array wrapper that counts the values that each read returns."""

    def __init__(self, array):
        self.array = array
        self.shape = array.shape
        self.dtype = array.dtype
        self.n_read = 0

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        out = np.asarray(self.array[index])
        self.n_read += out.size
        return out


@pytest.fixture(params=["numpy", "h5py", "zarr"])
def store(request, tmp_path):
    """A function that writes an array to the storage and gives the stored
    array back."""
    if request.param == "numpy":
        yield lambda name, array: np.asarray(array)
        return

    if request.param == "h5py":
        files = []

        def store_h5py(name, array):
            # One file for each array: HDF5 cannot write a file that is open
            # for a read.
            path = tmp_path / f"{name}.h5"
            with h5py.File(path, "w") as f:
                f.create_dataset(name, data=np.asarray(array))
            files.append(h5py.File(path, "r"))
            return files[-1][name]

        yield store_h5py
        for f in files:
            f.close()
        return

    zarr = pytest.importorskip("zarr")

    def store_zarr(name, array):
        array = np.asarray(array)
        path = str(tmp_path / f"{name}.zarr")
        z = zarr.open_array(
            path, mode="w", shape=array.shape, dtype=array.dtype, chunks=(64,)
        )
        z[:] = array
        return zarr.open_array(path, mode="r")

    yield store_zarr


def concatenated_source(spikes, store):
    """A concatenated source: the units in the order of `spikes`, one after the
    other."""
    keys = list(spikes)
    flat = np.concatenate([spikes[k] for k in keys])
    index = np.cumsum([len(spikes[k]) for k in keys])
    return _ConcatenatedArraySource(store("concatenated_array", flat), index, keys)


def sorted_source(spikes, store, chunk_size=64):
    """A sorted source: all the spikes sorted by time, then by key. The small
    chunks make the scans of ``clusters`` read several chunks."""
    keys = sorted(spikes)
    times = np.concatenate([spikes[k] for k in keys])
    clusters = np.repeat(keys, [len(spikes[k]) for k in keys])
    order = np.argsort(times, kind="stable")
    return _SortedArraySource(
        store("times", times[order]),
        store("clusters", clusters[order]),
        keys=list(spikes),
        chunk_size=chunk_size,
    )


SOURCES = {"concatenated": concatenated_source, "sorted": sorted_source}


@pytest.fixture(params=list(SOURCES))
def make_lazy(request, store):
    """A function that makes a lazy group from a dict of spikes."""

    def make(spikes, wrap=None):
        stored = store if wrap is None else (lambda n, a: wrap(n, store(n, a)))
        source = SOURCES[request.param](spikes, stored)
        metadata = {"quality": [QUALITY[k] for k in source.keys]}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _LazyTsGroup(source, metadata=metadata)

    return make


#################################
# Same results as a regular TsGroup
#################################


def assert_same(a, b):
    """Check that two results of an operation are equal."""
    if isinstance(a, Exception) or isinstance(b, Exception):
        assert type(a) is type(b), (a, b)
        assert str(a) == str(b)
        return
    assert type(a) is type(b), (type(a), type(b))
    if isinstance(a, nap.TsGroup):
        assert a == b
        np.testing.assert_array_equal(a.rates, b.rates)
    elif isinstance(a, nap.Ts):
        np.testing.assert_array_equal(a.t, b.t)
        np.testing.assert_array_equal(a.time_support.values, b.time_support.values)
    elif isinstance(a, (nap.Tsd, nap.TsdFrame, nap.TsdTensor)):
        np.testing.assert_array_equal(a.t, b.t)
        np.testing.assert_array_equal(a.values, b.values)
        np.testing.assert_array_equal(a.time_support.values, b.time_support.values)
    elif isinstance(a, dict):
        assert list(a) == list(b)
        for k in a:
            assert_same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    elif isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    elif hasattr(a, "values") and hasattr(a, "coords"):  # xarray
        np.testing.assert_array_equal(a.values, b.values)
    else:
        np.testing.assert_array_equal(a, b)


def run(operation, group):
    """Run the operation, and give its exception as the result if it fails."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return operation(group)
    except Exception as err:
        return err


def other_group(g):
    return nap.TsGroup({100: nap.Ts(t=[1.0, 2.0])}, time_support=g.time_support)


def save_and_load(g):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "group.npz")
        g.save(path)
        return nap.load_file(path)


OPERATIONS = {
    # metadata only
    "index": lambda g: g.index,
    "keys": lambda g: g.keys(),
    "len": lambda g: len(g),
    "contains": lambda g: (7 in g, 8 in g),
    "rates": lambda g: g.rates,
    "time_support": lambda g: g.time_support.values,
    "metadata": lambda g: g.quality.values,
    "metadata(table)": lambda g: g.metadata,
    "nap_class": lambda g: g.nap_class,
    "set_info(rate)": lambda g: g.set_info(rate=np.zeros(len(g))),
    "drop_info(rate)": lambda g: g.drop_info("rate"),
    "set_info, drop_info": lambda g: (
        g.set_info(label=np.arange(len(g))),
        g.drop_info("quality"),
        g.metadata,
    ),
    "restrict_info": lambda g: (g.restrict_info("quality"), g.metadata),
    "groupby": lambda g: g.groupby("quality"),
    "groupby_apply": lambda g: g.groupby_apply("quality", len),
    "repr": lambda g: repr(g),
    "str": lambda g: str(g),
    "repr(data)": lambda g: repr(g.data),
    "==": lambda g: (g == make_eager(SPIKES), g == make_eager(SPIKES)[[2, 4]]),
    # selection of units
    "g[k]": lambda g: g[7],
    "g[empty unit]": lambda g: g[9],
    "g[keys]": lambda g: g[[2, 4]],
    "g[bool]": lambda g: g[g.rates > 5],
    "g[missing key]": lambda g: g[[2, 8]],
    "getby_threshold": lambda g: g.getby_threshold("rate", 5),
    "getby_category": lambda g: g.getby_category("quality"),
    "getby_intervals": lambda g: g.getby_intervals("rate", [0, 5, 50]),
    "iter": lambda g: list(g),
    "values": lambda g: g.values(),
    "items": lambda g: g.items(),
    "dict(data)": lambda g: dict(g.data),
    # selection of time
    "restrict": lambda g: g.restrict(EP),
    "restrict(empty)": lambda g: g.restrict(nap.IntervalSet(100, 200)),
    "restrict(bad)": lambda g: g.restrict([0, 1]),
    "get(start, end)": lambda g: g.get(3, 5),
    "get(ms)": lambda g: g.get(3000, 5000, "ms"),
    "get(t)": lambda g: g.get(7.0),
    "get(bad)": lambda g: g.get("a", 5),
    "count(bin, ep)": lambda g: g.count(0.5, EP),
    "count(ep)": lambda g: g.count(ep=EP),
    "count(bad ep)": lambda g: g.count(0.5, [0, 1]),
    "value_from(ep)": lambda g: g.value_from(TSD, EP),
    "value_from": lambda g: g.value_from(TSD),
    "time_diff(epochs)": lambda g: g.time_diff(epochs=EP),
    "trial_count": lambda g: g.trial_count(EP, 0.5),
    # operations on all the spikes
    "count(bin)": lambda g: g.count(0.5),
    "time_diff": lambda g: g.time_diff(),
    "to_tsd": lambda g: g.to_tsd(),
    "to_tsd(metadata)": lambda g: g.to_tsd("rate"),
    "subsample": lambda g: g.subsample(0.5, seed=1),
    "copy": lambda g: g.copy(),
    "load_in_memory": lambda g: g.load_in_memory(),
    "pickle": lambda g: pickle.loads(pickle.dumps(g)),
    "save": save_and_load,
    "merge": lambda g: g.merge(other_group(g), ignore_metadata=True),
    "merge_group": lambda g: nap.TsGroup.merge_group(
        g, other_group(g), ignore_metadata=True
    ),
    # process functions that read the merged arrays directly
    "tuning_curves": lambda g: nap.compute_tuning_curves(g, TSD, bins=5),
    "tuning_curves(epochs)": lambda g: nap.compute_tuning_curves(
        g, TSD, bins=5, epochs=EP
    ),
    "autocorrelogram": lambda g: nap.compute_autocorrelogram(g, 0.1, 1.0),
    "crosscorrelogram(ep)": lambda g: nap.compute_crosscorrelogram(g, 0.1, 1.0, ep=EP),
    "eventcorrelogram": lambda g: nap.compute_eventcorrelogram(g, EVENT, 0.1, 1.0),
    "warp_tensor": lambda g: nap.warp_tensor(g, EP, 4),
}


@pytest.mark.parametrize("name", list(OPERATIONS))
def test_same_as_eager(make_lazy, name):
    operation = OPERATIONS[name]
    lazy = make_lazy(SPIKES)
    assert type(lazy) is _LazyTsGroup
    assert_same(run(operation, lazy), run(operation, make_eager(SPIKES)))


def test_init_from_data_view(make_lazy):
    """The ``data`` of a lazy group gives a regular TsGroup with the same
    spikes."""
    lazy = make_lazy(SPIKES)
    with warnings.catch_warnings():
        # empty and single-spike units give warnings about their time support
        warnings.simplefilter("ignore")
        new = nap.TsGroup(lazy.data, time_support=lazy.time_support)

    assert type(new) is nap.TsGroup
    np.testing.assert_array_equal(new.index, lazy.index)
    for k in lazy.keys():
        np.testing.assert_array_equal(new[k].t, lazy[k].t)


def test_equal_to_eager(make_lazy):
    lazy = make_lazy(SPIKES)
    eager = make_eager(SPIKES)
    assert lazy == eager
    assert eager == lazy
    assert lazy != eager[[2, 4]]


def test_not_hashable(make_lazy):
    with pytest.raises(TypeError, match="unhashable"):
        hash(make_lazy(SPIKES))


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_protocols(make_lazy, protocol):
    """Each pickle protocol gives a regular TsGroup with the spikes."""
    output = pickle.loads(pickle.dumps(make_lazy(SPIKES), protocol=protocol))
    assert type(output) is nap.TsGroup
    assert output == make_eager(SPIKES)


# Members of TsGroup that OPERATIONS does not call, with the reason.
NOT_IN_OPERATIONS = {
    "from_concatenated_arrays": "a constructor: see test_from_concatenated_arrays",
    "from_sorted_arrays": "a constructor: see test_from_sorted_arrays",
}
# The special methods that users call, e.g. with `g[k]` or `len(g)`.
SPECIAL_METHODS = (
    "__contains__",
    "__eq__",
    "__getitem__",
    "__iter__",
    "__len__",
    "__repr__",
    "__str__",
)


def tsgroup_members():
    public = {name for name in dir(nap.TsGroup) if not name.startswith("_")}
    return public | set(SPECIAL_METHODS)


def test_operations_cover_tsgroup(monkeypatch):
    """Each member of TsGroup must be called directly on a lazy group by one
    operation of OPERATIONS. Then `test_same_as_eager` compares its result
    with the result of a regular TsGroup. A new member of TsGroup fails this
    test until it gets an operation, or an entry in NOT_IN_OPERATIONS."""
    called = set()
    depth = [0]

    def record(name, func):
        # Record only the calls of the operation, not the calls inside other
        # members (e.g. `getby_threshold` calls `__getitem__`).
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if depth[0] == 0 and any(isinstance(a, _LazyTsGroup) for a in args):
                called.add(name)
            depth[0] += 1
            try:
                return func(*args, **kwargs)
            finally:
                depth[0] -= 1

        return wrapper

    for name in tsgroup_members():
        member = inspect.getattr_static(_LazyTsGroup, name)
        if isinstance(member, classmethod):
            continue
        if isinstance(member, staticmethod):
            # called as `TsGroup.name(...)`, not through the lazy class
            monkeypatch.setattr(
                nap.TsGroup, name, staticmethod(record(name, member.__func__))
            )
        elif isinstance(member, property):
            monkeypatch.setattr(_LazyTsGroup, name, property(record(name, member.fget)))
        else:
            monkeypatch.setattr(_LazyTsGroup, name, record(name, member))

    # One storage is enough: the test checks which members the operations
    # call, not their results.
    def make_lazy():
        source = concatenated_source(SPIKES, lambda name, array: np.asarray(array))
        metadata = {"quality": [QUALITY[k] for k in source.keys]}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _LazyTsGroup(source, metadata=metadata)

    for operation in OPERATIONS.values():
        run(operation, make_lazy())

    assert set(NOT_IN_OPERATIONS) <= tsgroup_members()
    missing = tsgroup_members() - called - set(NOT_IN_OPERATIONS)
    assert not missing, (
        f"No operation of OPERATIONS calls these TsGroup members on a lazy "
        f"group: {sorted(missing)}. Add an operation for each one, so that "
        "test_same_as_eager compares the lazy and the regular result."
    )


def test_get_closest(make_lazy):
    """``get(t)`` reads the spikes around ``t`` in each unit. The data have no
    empty unit, because ``Ts.get(t)`` fails on an empty Ts. Unit 3 is also
    empty in the group: its only spike is outside the time support."""
    spikes = {k: t for k, t in SPIKES.items() if k not in (9, 3)}
    lazy, eager = make_lazy(spikes), make_eager(spikes)
    for t in [0.0, 2.0, 7.0, 7.05, 19.0, 60.0]:
        assert_same(lazy.get(t), eager.get(t))


#################################
# Read only what the operation needs
#################################


def n_spikes_in(ep):
    """The number of spikes in the epochs ``ep``."""
    return sum(
        np.sum((t >= s) & (t <= e)) for t in SPIKES.values() for s, e in ep.values
    )


def span_of(ep):
    """The span of the epochs ``ep``: from the start of the first epoch to the
    end of the last epoch."""
    return nap.IntervalSet(ep.start[0], ep.end[-1])


def n_spikes_of_units_in(span):
    """The number of spikes of the units whose first and last spikes do not
    exclude them from ``span``: a concatenated source reads these full units."""
    start, end = span.start[0], span.end[-1]
    return sum(
        len(t) for t in SPIKES.values() if len(t) and t[0] <= end and t[-1] >= start
    )


# Operations with epochs, and the epochs that they read.
OPERATIONS_WITH_EPOCHS = [
    (lambda g: g.restrict(EP), EP),
    (lambda g: g.count(0.5, EP), EP),
    (lambda g: g.get(2, 8), nap.IntervalSet(2, 8)),
    (lambda g: nap.compute_tuning_curves(g, TSD, bins=5, epochs=EP), EP),
    (lambda g: nap.warp_tensor(g, EP, 4), EP),
]


@pytest.fixture
def counted(make_lazy):
    """A lazy group whose stored arrays count their reads.

    Returns
    -------
    lazy : _LazyTsGroup
    construction : dict
        The number of values that the construction read from each array.
    n_read : function
        Gives the number of values read from each array since the last call.
    """
    counters = {}

    def wrap(name, array):
        counters[name] = CountingArray(array)
        return counters[name]

    lazy = make_lazy(SPIKES, wrap=wrap)
    construction = {name: c.n_read for name, c in counters.items()}
    last = dict(construction)

    def n_read():
        new = {name: c.n_read - last[name] for name, c in counters.items()}
        last.update({name: c.n_read for name, c in counters.items()})
        return new

    return lazy, construction, n_read


def test_concatenated_reads(counted, request):
    if request.node.callspec.params["make_lazy"] != "concatenated":
        pytest.skip("concatenated source only")
    lazy, construction, n_read_arrays = counted
    eager = make_eager(SPIKES)

    def n_read():
        return n_read_arrays()["concatenated_array"]

    # construction: the first and the last spike of each unit that is not empty
    assert construction == {
        "concatenated_array": 2 * sum(len(t) > 0 for t in SPIKES.values())
    }

    # metadata: no spike read
    lazy.rates, lazy.index, lazy.time_support, repr(lazy), repr(lazy.data)
    lazy.getby_threshold("rate", 1e9)
    assert n_read() == 0

    # units: only the selected units
    lazy[[2, 4]]
    assert n_read() == len(SPIKES[2]) + len(SPIKES[4])
    lazy[7]
    assert n_read() == len(SPIKES[7])

    # time: one slice for each unit that has spikes in the span of the epochs.
    # The slice is the full unit.
    for operation, ep in OPERATIONS_WITH_EPOCHS:
        assert_same(operation(lazy), operation(eager))
        assert n_read() == n_spikes_of_units_in(span_of(ep))
    lazy.restrict(nap.IntervalSet(100, 200))
    assert n_read() == 0

    # closest spike: 2 spikes in each unit, plus one binary search in each unit
    run(lambda g: g.get(7.0), lazy)
    n_units = len(SPIKES)
    assert n_read() <= 2 * n_units + n_units * int(np.ceil(np.log2(N_TOTAL) + 1))

    # all the spikes: the group keeps nothing, so each call reads them again
    lazy.count(1.0)
    lazy.count(1.0)
    assert n_read() == 2 * N_TOTAL
    assert not any(
        isinstance(v, np.ndarray) and len(v) == N_TOTAL for v in lazy.__dict__.values()
    )


def test_sorted_reads(counted, request):
    if request.node.callspec.params["make_lazy"] != "sorted":
        pytest.skip("sorted source only")
    lazy, construction, n_read = counted
    eager = make_eager(SPIKES)
    n_units = len(SPIKES)
    search = 2 * int(np.ceil(np.log2(N_TOTAL) + 1))

    # construction: all of clusters, and the times of the first and last
    # spike of each unit
    assert construction["clusters"] == N_TOTAL
    assert construction["times"] <= 2 * n_units

    # metadata: no spike read
    lazy.rates, lazy.index, lazy.time_support, repr(lazy), repr(lazy.data)
    lazy.getby_threshold("rate", 1e9)
    assert n_read() == {"times": 0, "clusters": 0}

    # units: all of clusters, and times only in the chunks with selected spikes
    lazy[[2, 4]]
    reads = n_read()
    assert reads["clusters"] == N_TOTAL and reads["times"] <= N_TOTAL
    lazy[3]  # one spike, in the last chunk
    reads = n_read()
    assert reads["clusters"] == N_TOTAL and reads["times"] <= 64

    # time: one slice of the spikes in each epoch, plus two binary searches
    for operation, ep in OPERATIONS_WITH_EPOCHS:
        assert_same(operation(lazy), operation(eager))
        in_ep = n_spikes_in(ep)
        reads = n_read()
        assert reads["clusters"] == in_ep
        assert in_ep <= reads["times"] <= in_ep + len(ep) * search
    lazy.restrict(nap.IntervalSet(100, 200))
    reads = n_read()
    assert reads["clusters"] == 0 and reads["times"] <= search

    # closest spike: the times of 2 spikes in each unit, plus one binary search
    run(lambda g: g.get(7.0), lazy)
    assert n_read()["times"] <= 2 * n_units + search

    # all the spikes: the group keeps nothing, so each call reads them again
    lazy.count(1.0)
    lazy.count(1.0)
    assert n_read() == {"times": 2 * N_TOTAL, "clusters": 2 * N_TOTAL}
    assert not any(
        isinstance(v, np.ndarray) and len(v) == N_TOTAL for v in lazy.__dict__.values()
    )


def test_fragmented_epochs(counted, request):
    """Many short epochs over a long time.

    - A concatenated source reads each full unit that has spikes between the
      start of the first epoch and the end of the last epoch. It does no
      binary search.
    - A sorted source reads one slice for each epoch, with two binary
      searches in ``times`` for each epoch. Thus it skips the gaps.
    """
    lazy, _, n_read = counted
    eager = make_eager(SPIKES)
    starts = np.arange(0, 20, 1.0)
    ep = nap.IntervalSet(starts, starts + 0.1)
    steps = int(np.ceil(np.log2(N_TOTAL) + 1))

    assert_same(lazy.restrict(ep), eager.restrict(ep))
    reads = n_read()
    in_ep = n_spikes_in(ep)
    assert in_ep < n_spikes_in(span_of(ep))
    if "concatenated" in request.node.name:
        assert reads["concatenated_array"] == n_spikes_of_units_in(span_of(ep))
    else:
        assert reads["clusters"] == in_ep
        assert in_ep <= reads["times"] <= in_ep + len(ep) * 2 * steps


def test_read_then_call_errors(make_lazy):
    """A method made with ``_read_then_call`` and called with wrong arguments
    gives the name of the TsGroup method in the error: the lazy class is
    private."""
    lazy = make_lazy(SPIKES)
    with pytest.raises(TypeError, match=r"^TsGroup\.restrict\(\) missing"):
        lazy.restrict()
    with pytest.raises(TypeError, match=r"^TsGroup\.count\(\) got an unexpected"):
        lazy.count(x=1)
    assert _LazyTsGroup.count.__qualname__ == "_LazyTsGroup.count"


def test_read_no_window(make_lazy):
    """A read with no time window gives no spike."""
    times, clusters = make_lazy(SPIKES)._source.read(
        start=np.array([]), end=np.array([])
    )
    assert len(times) == 0 and len(clusters) == 0


@pytest.mark.parametrize("chunk_size", [1, 7, 1_000_000])
def test_sorted_chunk_sizes(store, chunk_size):
    """The size of the chunks does not change the results."""
    source = sorted_source(SPIKES, store, chunk_size=chunk_size)
    lazy = _LazyTsGroup(source, metadata={"quality": [QUALITY[k] for k in source.keys]})
    eager = make_eager(SPIKES)
    np.testing.assert_array_equal(lazy.rates, eager.rates)
    for operation in [
        lambda g: g[[2, 3]],
        lambda g: g.restrict(EP),
        lambda g: g.count(0.5),
    ]:
        assert_same(run(operation, lazy), run(operation, eager))


def test_sorted_keys_from_clusters(store):
    """Without ``keys``, the keys are the keys in ``clusters``: a unit with no
    spike is not in the group."""
    spikes = {k: t for k, t in SPIKES.items() if len(t)}
    source = sorted_source(spikes, store)
    times, clusters = source._times, source._clusters
    lazy = _LazyTsGroup(_SortedArraySource(times, clusters))
    np.testing.assert_array_equal(lazy.index, sorted(spikes))
    assert_same(lazy.count(0.5), make_eager(spikes).count(0.5))


def test_sorted_equal_times_in_key_order(store):
    """Equal times come back in the order of the keys, as in a TsGroup."""
    times = store("times", np.array([1.0, 2.0, 2.0, 2.0, 3.0]))
    clusters = store("clusters", np.array([5, 9, 2, 5, 2]))
    lazy = _LazyTsGroup(_SortedArraySource(times, clusters))
    with warnings.catch_warnings():
        # the Ts of unit 9 has one spike: its time support has no duration
        warnings.simplefilter("ignore")
        eager = nap.TsGroup(
            {2: nap.Ts([2.0, 3.0]), 5: nap.Ts([1.0, 2.0]), 9: nap.Ts([2.0])}
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lazy == eager
        np.testing.assert_array_equal(lazy._clusters, eager._clusters)


def test_sorted_unsorted_warns(store):
    """A read of unsorted times gives a warning."""
    times = store("times", np.array([1.0, 3.0, 2.0, 4.0]))
    clusters = store("clusters", np.array([0, 1, 0, 1]))
    lazy = _LazyTsGroup(_SortedArraySource(times, clusters))
    with pytest.warns(UserWarning, match="Spike times are not sorted"):
        lazy.to_tsd()


def test_sorted_errors():
    with pytest.raises(ValueError, match="must have the same length"):
        _SortedArraySource(np.array([1.0, 2.0]), np.array([0]))
    with pytest.raises(ValueError, match=r"not in keys: \[3\]"):
        _SortedArraySource(np.array([1.0, 2.0]), np.array([0, 3]), keys=[0, 1])


#################################
# Closed source and unsorted spikes
#################################


def test_after_close(make_lazy):
    """After ``source.close()``, the metadata work and a spike read raises a
    RuntimeError. A selection made before still works."""
    lazy = make_lazy(SPIKES)
    selection = lazy[[7]]
    lazy._source.close()

    np.testing.assert_array_equal(lazy.rates, make_eager(SPIKES).rates)
    repr(lazy)
    for operation in [
        lambda g: g.count(1.0),
        lambda g: g[7],
        lambda g: g.restrict(EP),
        lambda g: g.to_tsd(),
    ]:
        with pytest.raises(RuntimeError, match="The file is closed"):
            operation(lazy)
    np.testing.assert_array_equal(selection[7].t, SPIKES[7])


@pytest.mark.parametrize("source_type", ["concatenated", "sorted"])
@pytest.mark.parametrize(
    "read",
    [
        lambda s: s.read(),
        lambda s: s.read(start=1.5, end=4.5),
        lambda s: s.read_closest(2.5),
    ],
    ids=["read", "read-window", "read_closest"],
)
def test_read_after_file_close(tmp_path, source_type, read):
    """After a real close of the file, as in ``NWBFile.close``, each read
    raises the closed error, and not the error of h5py. A read with a window
    starts with a binary search in the file."""
    path = tmp_path / "spikes.h5"
    with h5py.File(path, "w") as f:
        f["unit_times"] = np.array([1.0, 3.0, 5.0, 2.0, 4.0, 6.0])
        f["times"] = np.arange(1.0, 7.0)
        f["clusters"] = np.array([0, 1, 0, 1, 0, 1])

    file = h5py.File(path, "r")
    if source_type == "concatenated":
        source = _ConcatenatedArraySource(file["unit_times"], np.array([3, 6]), [0, 1])
    else:
        source = _SortedArraySource(file["times"], file["clusters"])
    file.close()
    source.close()

    with pytest.raises(RuntimeError, match="The file is closed"):
        read(source)


def test_concatenated_unsorted_warns(store):
    """A read of a unit with unsorted spikes gives a warning."""
    spikes = {
        3: np.array([5.0, 1.0, 9.0, 6.0]),
        0: np.array([]),
        1: np.array([2.0, 3.0, 4.0]),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lazy = _LazyTsGroup(concatenated_source(spikes, store))

    with pytest.warns(UserWarning, match=r"units \[3\] are not sorted"):
        lazy[3]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(lazy[1].t, [2.0, 3.0, 4.0])


def test_concatenated_reversed_unit_warns_at_construction(store):
    """A unit with its last spike before its first spike gives a warning
    without a read of the spikes."""
    spikes = {0: np.array([9.0, 5.0, 1.0]), 1: np.array([2.0, 3.0, 4.0])}
    with pytest.warns(UserWarning, match=r"units \[0\] are not sorted"):
        concatenated_source(spikes, store)


#################################
# Public API
#################################


def test_not_exported():
    """The lazy class is private: the entry points are the TsGroup methods."""
    assert not hasattr(nap, "LazyTsGroup")
    assert not hasattr(nap, "_LazyTsGroup")
    assert issubclass(_LazyTsGroup, nap.TsGroup)


@pytest.mark.parametrize("lazy", [True, False])
def test_from_concatenated_arrays(store, lazy):
    keys = list(SPIKES)
    flat = np.concatenate([SPIKES[k] for k in keys])
    index = np.cumsum([len(SPIKES[k]) for k in keys])
    concatenated_array = store("concatenated_array", flat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        units = nap.TsGroup.from_concatenated_arrays(
            concatenated_array,
            index,
            keys=keys,
            metadata={"quality": [QUALITY[k] for k in keys]},
            lazy=lazy,
        )
    # a lazy group only for an array on disk
    on_disk = is_lazy_array(concatenated_array)
    assert type(units) is (_LazyTsGroup if lazy and on_disk else nap.TsGroup)
    assert_same(run(lambda g: g.restrict(EP), units), make_eager(SPIKES).restrict(EP))
    assert units == make_eager(SPIKES)


@pytest.mark.parametrize("lazy", [True, False])
def test_from_sorted_arrays(store, lazy):
    """The round trip through ``to_tsd`` gives the same group."""
    eager = make_eager(SPIKES)
    tsd = eager.to_tsd()
    times = store("times", tsd.t)
    clusters = store("clusters", tsd.values.astype(np.int64))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        units = nap.TsGroup.from_sorted_arrays(
            times,
            clusters,
            keys=eager.index,
            metadata={"quality": eager.quality.values},
            lazy=lazy,
        )
    # a lazy group only for arrays on disk
    on_disk = is_lazy_array(times)
    assert type(units) is (_LazyTsGroup if lazy and on_disk else nap.TsGroup)
    assert units == eager


def test_from_arrays_in_memory_or_on_disk(tmp_path):
    """Arrays in memory give a regular TsGroup. Arrays on disk give a lazy
    TsGroup, unless ``lazy=False``."""
    concatenated_array = np.array([0.5, 1.5, 2.0, 1.0, 3.0])
    index = np.array([3, 5])
    times = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    clusters = np.array([0, 1, 0, 0, 1])
    np.save(tmp_path / "concatenated.npy", concatenated_array)
    np.save(tmp_path / "times.npy", times)
    np.save(tmp_path / "clusters.npy", clusters)
    memmap = {
        n: np.load(tmp_path / f"{n}.npy", mmap_mode="r")
        for n in ["concatenated", "times", "clusters"]
    }

    in_memory = [
        nap.TsGroup.from_concatenated_arrays(concatenated_array, index),
        nap.TsGroup.from_concatenated_arrays(list(concatenated_array), list(index)),
        nap.TsGroup.from_sorted_arrays(times, clusters),
        nap.TsGroup.from_sorted_arrays(list(times), list(clusters)),
        nap.TsGroup.from_concatenated_arrays(memmap["concatenated"], index, lazy=False),
        nap.TsGroup.from_sorted_arrays(memmap["times"], memmap["clusters"], lazy=False),
    ]
    on_disk = [
        nap.TsGroup.from_concatenated_arrays(memmap["concatenated"], index),
        nap.TsGroup.from_sorted_arrays(memmap["times"], memmap["clusters"]),
        # one array on disk is enough
        nap.TsGroup.from_sorted_arrays(times, memmap["clusters"]),
        nap.TsGroup.from_sorted_arrays(memmap["times"], clusters),
    ]
    expected = nap.TsGroup({0: nap.Ts([0.5, 1.5, 2.0]), 1: nap.Ts([1.0, 3.0])})
    for units in in_memory:
        assert type(units) is nap.TsGroup
        assert units == expected
    for units in on_disk:
        assert type(units) is _LazyTsGroup
        assert units == expected


def test_from_concatenated_arrays_default_keys():
    units = nap.TsGroup.from_concatenated_arrays(
        np.array([0.5, 1.5, 2.0, 1.0, 3.0]), np.array([3, 5])
    )
    np.testing.assert_array_equal(units.index, [0, 1])
    np.testing.assert_array_equal(units[1].t, [1.0, 3.0])


@pytest.mark.parametrize("as_dataframe", [False, True])
def test_metadata_order(as_dataframe):
    """The metadata follow the order of the units in the arrays (concatenated) or
    the order of ``keys`` (sorted). The group sorts them with the keys."""
    metadata = {"area": ["a7", "a2"], "depth": [7.0, 2.0]}
    if as_dataframe:
        metadata = pd.DataFrame(metadata)

    concatenated = nap.TsGroup.from_concatenated_arrays(
        np.array([0.5, 1.5, 1.0, 3.0]),
        np.array([2, 4]),
        keys=[7, 2],
        metadata=metadata,
    )
    sorted_ = nap.TsGroup.from_sorted_arrays(
        np.array([0.5, 1.0, 1.5, 3.0]),
        np.array([7, 2, 7, 2]),
        keys=[7, 2],
        metadata=metadata,
    )
    for units in [concatenated, sorted_]:
        np.testing.assert_array_equal(units.index, [2, 7])
        np.testing.assert_array_equal(units.area.values, ["a2", "a7"])
        np.testing.assert_array_equal(units.depth.values, [2.0, 7.0])

    # without keys, the metadata follow the sorted keys in clusters
    units = nap.TsGroup.from_sorted_arrays(
        np.array([0.5, 1.0, 1.5, 3.0]),
        np.array([7, 2, 7, 2]),
        metadata={"area": ["a2", "a7"]},
    )
    np.testing.assert_array_equal(units.area.values, ["a2", "a7"])


def _from_concatenated(metadata, keys):
    return nap.TsGroup.from_concatenated_arrays(
        np.array([0.5, 1.5, 1.0, 3.0]), np.array([2, 4]), keys=keys, metadata=metadata
    )


def _from_sorted(metadata, keys):
    return nap.TsGroup.from_sorted_arrays(
        np.array([0.5, 1.0, 1.5, 3.0]),
        np.array([7, 2, 7, 2]),
        keys=keys,
        metadata=metadata,
    )


@pytest.mark.parametrize("make", [_from_concatenated, _from_sorted])
@pytest.mark.parametrize(
    "metadata",
    [
        pd.DataFrame({"area": ["a2", "a7"]}, index=[2, 7]),
        pd.DataFrame({"area": ["a", "b"]}, index=[100, 200]),
        pd.DataFrame({"area": ["a", "b"]}, index=[7, 100]),
        {"area": pd.Series(["a2", "a7"], index=[2, 7])},
    ],
    ids=["other-order", "other-labels", "one-label", "series"],
)
def test_metadata_index_must_match_keys(make, metadata):
    """A pandas index that is not equal to ``keys`` raises an error, and the
    function does not silently give the metadata to the wrong units."""
    with pytest.raises(ValueError, match="Metadata index does not match"):
        make(metadata, [7, 2])


@pytest.mark.parametrize("make", [_from_concatenated, _from_sorted])
@pytest.mark.parametrize(
    "metadata",
    [
        pd.DataFrame({"area": ["a7", "a2"]}, index=[7, 2]),
        {"area": pd.Series(["a7", "a2"], index=[7, 2])},
    ],
    ids=["dataframe", "series"],
)
def test_metadata_index_equal_to_keys(make, metadata):
    units = make(metadata, [7, 2])
    np.testing.assert_array_equal(units.index, [2, 7])
    np.testing.assert_array_equal(units.area.values, ["a2", "a7"])


def test_metadata_index_without_keys():
    """Without ``keys``, a pandas index must follow the sorted keys in
    ``clusters``."""
    times = np.array([0.5, 1.0, 1.5, 3.0])
    clusters = np.array([7, 2, 7, 2])
    units = nap.TsGroup.from_sorted_arrays(
        times, clusters, metadata=pd.DataFrame({"area": ["a2", "a7"]}, index=[2, 7])
    )
    np.testing.assert_array_equal(units.area.values, ["a2", "a7"])
    with pytest.raises(ValueError, match="Metadata index does not match"):
        nap.TsGroup.from_sorted_arrays(
            times, clusters, metadata=pd.DataFrame({"area": ["a", "b"]}, index=[7, 2])
        )


@pytest.mark.parametrize(
    "make, message",
    [
        (
            lambda: nap.TsGroup.from_concatenated_arrays(
                np.arange(4.0), np.array([2, 4]), keys=[0]
            ),
            "one key for each unit",
        ),
        (
            lambda: nap.TsGroup.from_concatenated_arrays(
                np.arange(4.0), np.array([2, 4]), keys=[1, 1]
            ),
            "Two keys have the same value",
        ),
        (
            lambda: nap.TsGroup.from_concatenated_arrays(
                np.arange(4.0), np.array([3, 2])
            ),
            "must not decrease",
        ),
        (
            lambda: nap.TsGroup.from_concatenated_arrays(
                np.arange(4.0), np.array([2, 5])
            ),
            "goes past the end",
        ),
        (
            lambda: nap.TsGroup.from_concatenated_arrays(
                np.arange(4.0), np.array([2, 4]), metadata={"area": ["a"]}
            ),
            "Metadata 'area' must have 2 values",
        ),
        (
            lambda: nap.TsGroup.from_sorted_arrays(np.arange(4.0), np.array([0, 1])),
            "must have the same length",
        ),
        (
            lambda: nap.TsGroup.from_sorted_arrays(
                np.arange(4.0), np.array([0, 1, 0, 1]), keys=[0, 1, 1]
            ),
            "Two keys have the same value",
        ),
        (
            lambda: nap.TsGroup.from_sorted_arrays(
                np.arange(4.0), np.array([0, 1, 0, 1]), keys=[0]
            ),
            r"not in keys: \[1\]",
        ),
        (
            lambda: nap.TsGroup.from_sorted_arrays(
                np.arange(4.0), np.array([0, 1, 0, 1]), metadata={"area": "a"}
            ),
            "Metadata 'area' must have 2 values",
        ),
    ],
)
def test_from_arrays_errors(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_load_in_memory(make_lazy) -> None:
    lazy = make_lazy(SPIKES)
    loaded = lazy.load_in_memory()

    assert type(loaded) is nap.TsGroup
    assert type(lazy) is _LazyTsGroup
    assert loaded is not lazy
    assert loaded.load_in_memory() is loaded

    lazy._source.close()

    assert_same(loaded, make_eager(SPIKES))
    with pytest.raises(RuntimeError, match="The file is closed"):
        lazy.load_in_memory()


from collections.abc import Callable


@pytest.mark.parametrize("method", ["iter_read", "iter_trials"])
@pytest.mark.parametrize(
    "keys",
    [[2, 3, 4, 7, 9], [2, 4], [3], [9], []],
    ids=["all", "selected", "outside-support", "empty-unit", "no-units"],
)
@pytest.mark.parametrize(
    "starts, ends",
    [
        ([-np.inf], [np.inf]),
        ([2.0, 6.0], [4.0, 8.0]),
        ([7.0], [7.0]),
        ([6.0, 7.0, 6.0], [8.0, 9.0, 8.0]),
        ([100.0], [200.0]),
        ([8.0, 6.0], [2.0, 8.0]),
        ([8.0], [2.0]),
        ([], []),
    ],
    ids=[
        "all-time",
        "disjoint",
        "equal-boundaries",
        "overlapping-and-repeated",
        "no-spikes",
        "mixed-validity",
        "reversed",
        "no-trials",
    ],
)
def test_source_iterators(
    make_lazy: Callable,
    method: str,
    keys: list[int],
    starts: list[float],
    ends: list[float],
) -> None:
    source = make_lazy(SPIKES)._source
    selected = np.asarray(keys, dtype=np.int64)
    starts_array = np.asarray(starts)
    ends_array = np.asarray(ends)

    if method == "iter_trials":
        batches = source.iter_trials(selected, starts_array, ends_array)
    else:
        batches = (
            (trial, times, clusters)
            for trial, (start, end) in enumerate(zip(starts, ends))
            for times, clusters in source.iter_read(selected, start, end)
        )

    actual = []
    for trial, times, clusters in batches:
        assert 0 <= trial < len(starts)
        assert times.ndim == clusters.ndim == 1
        assert len(times) == len(clusters) > 0
        assert times.dtype == np.dtype(np.float64)
        assert clusters.dtype == np.dtype(np.int64)
        actual.extend((trial, t, key) for t, key in zip(times, clusters))

    expected = [
        (trial, t, key)
        for trial, (start, end) in enumerate(zip(starts, ends))
        for key in keys
        for t in SPIKES[key]
        if start <= t <= end
    ]
    assert sorted(actual) == sorted(expected)


def test_iter_read_reads(counted: tuple) -> None:
    lazy, _, n_read = counted
    source = lazy._source
    keys = np.array([2, 4], dtype=np.int64)
    start, end = 6.0, 8.0
    steps = int(np.ceil(np.log2(N_TOTAL) + 1))
    in_window = n_spikes_in(nap.IntervalSet(start, end))

    for _ in range(2):
        iterator = source.iter_read(keys, start, end)
        assert not any(n_read().values())

        if isinstance(source, _ConcatenatedArraySource):
            for key in keys:
                times, clusters = next(iterator)
                expected = SPIKES[key]
                expected = expected[(expected >= start) & (expected <= end)]

                np.testing.assert_array_equal(times, expected)
                np.testing.assert_array_equal(clusters, np.full(len(times), key))

                reads = n_read()["concatenated_array"]
                assert len(expected) <= reads <= len(expected) + 2 * steps
        else:
            times, clusters = next(iterator)
            assert len(times) > 0
            assert np.all(np.isin(clusters, keys))

            reads = n_read()
            assert reads["clusters"] == in_window
            assert in_window <= reads["times"] <= in_window + 2 * steps

        with pytest.raises(StopIteration):
            next(iterator)
        assert not any(n_read().values())


def test_iter_trials_reads(counted: tuple) -> None:
    lazy, _, n_read = counted
    source = lazy._source
    keys = np.array([2, 4], dtype=np.int64)
    starts = np.array([6.0, 7.0])
    ends = np.array([8.0, 9.0])
    steps = int(np.ceil(np.log2(N_TOTAL) + 1))

    for _ in range(2):
        iterator = source.iter_trials(keys, starts, ends)
        assert not any(n_read().values())

        if isinstance(source, _ConcatenatedArraySource):
            for key in keys:
                for trial in range(len(starts)):
                    actual_trial, times, clusters = next(iterator)
                    assert actual_trial == trial
                    assert len(times) > 0
                    np.testing.assert_array_equal(clusters, np.full(len(times), key))

                    # Each unit is read once, then reused for its trials
                    expected_reads = len(SPIKES[key]) if trial == 0 else 0
                    assert n_read() == {"concatenated_array": expected_reads}
        else:
            for trial, (start, end) in enumerate(zip(starts, ends)):
                actual_trial, times, clusters = next(iterator)
                assert actual_trial == trial
                assert len(times) > 0
                assert np.all(np.isin(clusters, keys))

                in_window = n_spikes_in(nap.IntervalSet(start, end))
                reads = n_read()
                assert reads["clusters"] == in_window
                assert in_window <= reads["times"] <= in_window + 2 * steps

        with pytest.raises(StopIteration):
            next(iterator)
        assert not any(n_read().values())


def test_iter_trial_events_time_support(make_lazy: Callable) -> None:
    lazy = make_lazy(SPIKES)
    eager = make_eager(SPIKES)
    starts = np.array([0.0, 6.0, 49.0])
    ends = np.array([60.0, 8.0, 51.0])

    actual = []
    for trial, times, clusters in lazy._iter_trial_events(lazy.index, starts, ends):
        assert len(times) > 0
        actual.extend((trial, t, key) for t, key in zip(times, clusters))

    expected = [
        (trial, t, key)
        for trial, (start, end) in enumerate(zip(starts, ends))
        for key in eager.index
        for t in eager[key].t
        if start <= t <= end
    ]
    assert sorted(actual) == sorted(expected)
    assert not any(key == 3 for _, _, key in actual)
