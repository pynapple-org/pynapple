from pathlib import Path

import numpy as np

from .. import core as nap

#
EXPECTED_ENTRIES = {
    "TsGroup": {"t", "start", "end", "index"},
    "TsdFrame": {"t", "d", "start", "end", "columns"},
    "TsdTensor": {"t", "d", "start", "end"},
    "Tsd": {"t", "d", "start", "end"},
    "Ts": {"t", "start", "end"},
    "IntervalSet": {"start", "end"},
}


def _find_class_from_variables(file_variables, data_ndims=None):
    if data_ndims is not None:
        assert EXPECTED_ENTRIES["Tsd"].issubset(file_variables)

        if data_ndims == 1:
            return "Tsd"
        elif data_ndims == 2:
            return "TsdFrame"
        else:
            return "TsdTensor"

    for possible_type, expected_variables in EXPECTED_ENTRIES.items():
        if expected_variables.issubset(file_variables):
            return possible_type

    return "npz"


class NPZFile(object):
    """Class to read/write NPZ files as a pynapple object.
    Objects have a save function in npz format as well as the Folder class.

    Examples
    --------
    >>> import pynapple as nap
    >>> tsd = nap.load_file("path/to/my_tsd.npz")
    >>> tsd
    Time (s)
    0.0    0
    0.1    1
    0.2    2
    dtype: int64

    """

    def __init__(self, path, allow_pickle=False):
        """Initialization of the NPZ file

        Parameters
        ----------
        path : str
            Valid path to a NPZ file
        allow_pickle : bool, optional
            Allow loading pickled object arrays from trusted NPZ files.
            Default to False for security.
        """
        path = Path(path)
        self.path = path
        self.name = path.name
        self.allow_pickle = allow_pickle
        self.file = np.load(self.path, allow_pickle=allow_pickle)
        type_ = ""

        # First check if type is explicitly defined in the file:
        try:
            type_ = self.file["type"][0]
            assert type_ in EXPECTED_ENTRIES.keys()

        # if not, use heuristics:
        except (KeyError, IndexError, AssertionError):
            file_variables = set(self.file.keys())
            data_ndims = self.file["d"].ndim if "d" in file_variables else None

            type_ = _find_class_from_variables(file_variables, data_ndims)

        except ValueError as exc:
            if not self.allow_pickle and "Object arrays cannot be loaded" in str(exc):
                raise ValueError(
                    "This NPZ file contains a pickle-dependent object array. "
                    "Only load trusted files with "
                    "nap.load_file(path, allow_pickle=True)."
                ) from exc
            raise

        self.type = type_

    def load(self):
        """Load the NPZ file

        Returns
        -------
        (Tsd, Ts, TsdFrame, TsdTensor, TsGroup, IntervalSet)
            A pynapple object
        """
        if self.type == "npz":
            return self.file

        try:
            return getattr(nap, self.type)._from_npz_reader(
                self.file, allow_pickle=self.allow_pickle
            )
        except ValueError as exc:
            if not self.allow_pickle and "Object arrays cannot be loaded" in str(exc):
                raise ValueError(
                    "Object arrays cannot be loaded when allow_pickle=False. "
                    "This NPZ file may use a legacy pickle-dependent format. "
                    "If you trust the file, use "
                    "nap.load_file(path, allow_pickle=True)."
                ) from exc
            raise
