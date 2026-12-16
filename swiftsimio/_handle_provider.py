"""Provide a mixin class for managing file handles."""

import os
from contextlib import contextmanager
from typing import ContextManager
from pathlib import Path
import h5py

#: Environment variable that sets the HDF5 chunk-cache size, in MiB, for files
#: that swiftsimio opens for reading.
CHUNK_CACHE_ENV_VAR = "SWIFTSIMIO_CHUNK_CACHE_MIB"

#: Default HDF5 chunk-cache size in MiB.
#:
#: SWIFT writes particle datasets in chunks of 2**20 rows: 4 MiB for a float32
#: scalar and 24 MiB for a float64 3-vector. HDF5's default cache is 1 MiB, so
#: no chunk is ever kept and every read smaller than a chunk decompresses the
#: whole chunk again. Masked reads move through a file in order, so a cache that
#: holds one chunk is enough; a larger one gives no further speed-up.
#:
#: The cache is per open dataset and fills only with chunks that are read. For a
#: virtual (multi-file) snapshot each source file gets its own cache, so a read
#: that touches N files can use up to N times this much memory, until the
#: dataset is closed.
DEFAULT_CHUNK_CACHE_MIB = 32


def _chunk_cache_bytes() -> int:
    """
    Get the chunk-cache size in bytes, from the environment or the default.

    Returns
    -------
    int
        The chunk-cache size in bytes.

    Raises
    ------
    ValueError
        If the environment variable is set but is not a non-negative number.
    """
    value = os.environ.get(CHUNK_CACHE_ENV_VAR)
    if value is None:
        return DEFAULT_CHUNK_CACHE_MIB * 1024**2
    try:
        mib = float(value)
    except ValueError:
        mib = -1.0
    if not mib >= 0:
        raise ValueError(
            f"{CHUNK_CACHE_ENV_VAR} must be a non-negative number of MiB, "
            f"got {value!r}."
        )
    return int(mib * 1024**2)


class HandleProvider:
    """
    Mixin class for managing file handles.

    Provides a pattern that we use across other classes to either open a file handle or
    receive an existing file handle. The class is aware of when it has opened the file
    handle ("owns" it), and provides a close method that will only close the handle if the
    class if it has ownership.

    Parameters
    ----------
    filename : Path
        The filename used if a handle needs to be opened.

    handle : h5py.File
        The file handle if it was opened externally.
    """

    def __init__(self, filename: Path, handle: h5py.File | None = None) -> None:
        self.filename = Path(filename)
        self._handle = handle

        self.handle_manager = not self._handle

        return

    def _open_snapshot_file(self) -> h5py.File:
        """
        Open ``self.filename`` read-only with a chunk cache sized for SWIFT output.

        The cache size is :data:`DEFAULT_CHUNK_CACHE_MIB`, or the value of the
        ``SWIFTSIMIO_CHUNK_CACHE_MIB`` environment variable if it is set.

        Returns
        -------
        h5py.File
            The open file.
        """
        return h5py.File(self.filename, "r", rdcc_nbytes=_chunk_cache_bytes())

    @property
    def handle(self) -> h5py.File:
        """
        Provide a property that returns the handle, opening it if necessary.

        Returns
        -------
        h5py.File
            The file handle.

        Raises
        ------
        RuntimeError
            If the handle is not managed by this object but is falsy (e.g. it is a closed
            handle).
        """
        if not self._handle:
            if not self.handle_manager:
                raise RuntimeError(
                    f"File handle is managed externally but is {self._handle}."
                )
            self._handle = self._open_snapshot_file()
        return self._handle

    def _close_handle_if_manager(self) -> None:
        """Close the file handle if this object is the manager of the handle."""
        if self.handle_manager:
            self._handle.close()

    @contextmanager
    def open_file(self) -> ContextManager[h5py.File]:
        """
        Return a context manager that can be used to read the file.

        This will use the existing handle if it is open. If not, we
        assume that we're reading local HDF5 files using h5py and
        create a temporary handle.

        Returns
        -------
        ContextManager
            A context manager which can be used to read the file.
        """
        if self._handle:
            yield self._handle
        else:
            with self._open_snapshot_file() as handle:
                yield handle
