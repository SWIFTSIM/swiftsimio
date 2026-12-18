"""Tests for the chunk-cache size of files opened by HandleProvider."""

import h5py
import pytest

from swiftsimio._handle_provider import (
    CHUNK_CACHE_ENV_VAR,
    DEFAULT_CHUNK_CACHE_MIB,
    HandleProvider,
)


@pytest.fixture
def hdf5_file(tmp_path):
    """
    Create a minimal HDF5 file to open.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory provided by pytest.

    Returns
    -------
    Path
        The file that was created.
    """
    filename = tmp_path / "file.hdf5"
    with h5py.File(filename, "w") as handle:
        handle.create_dataset("x", data=[1, 2, 3])
    return filename


def _cache_nbytes(handle: h5py.File) -> int:
    """
    Return the raw-data chunk-cache size (bytes) of an open file.

    Parameters
    ----------
    handle : h5py.File
        The open file.

    Returns
    -------
    int
        The chunk-cache size in bytes.
    """
    return handle.id.get_access_plist().get_cache()[2]


def test_default_chunk_cache(hdf5_file, monkeypatch):
    """Without the environment variable, files get the default cache size."""
    monkeypatch.delenv(CHUNK_CACHE_ENV_VAR, raising=False)
    provider = HandleProvider(hdf5_file)
    with provider.open_file() as handle:
        assert _cache_nbytes(handle) == DEFAULT_CHUNK_CACHE_MIB * 1024**2
    assert _cache_nbytes(provider.handle) == DEFAULT_CHUNK_CACHE_MIB * 1024**2
    provider._close_handle_if_manager()


@pytest.mark.parametrize("value, expected", [("64", 64 * 1024**2), ("0", 0)])
def test_chunk_cache_from_environment(hdf5_file, monkeypatch, value, expected):
    """The environment variable sets the cache size in MiB."""
    monkeypatch.setenv(CHUNK_CACHE_ENV_VAR, value)
    with HandleProvider(hdf5_file).open_file() as handle:
        assert _cache_nbytes(handle) == expected


@pytest.mark.parametrize("value", ["lots", "-1", "nan"])
def test_invalid_chunk_cache_environment(hdf5_file, monkeypatch, value):
    """A value that is not a non-negative number raises a clear error."""
    monkeypatch.setenv(CHUNK_CACHE_ENV_VAR, value)
    with pytest.raises(ValueError, match=CHUNK_CACHE_ENV_VAR):
        with HandleProvider(hdf5_file).open_file():
            pass
