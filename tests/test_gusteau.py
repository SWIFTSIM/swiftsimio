"""Tests for GUSTEAU-translated SWIFT snapshots."""

import h5py
import numpy as np
import pytest

from swiftsimio import cosmo_array, load, mask, validate_file


def _add_field_metadata(
    dataset,
    *,
    length=0.0,
    mass=0.0,
    temperature=0.0,
    a_scale=0.0,
    h_scale=0.0,
):
    """Add GUSTEAU-style unit and cosmology metadata to a dataset."""
    dataset.attrs.update(
        {
            "Description": "Synthetic GUSTEAU field",
            "Lossy_compression": "None",
            "U_I_exponent": 0.0,
            "U_L_exponent": length,
            "U_M_exponent": mass,
            "U_T_exponent": temperature,
            "U_t_exponent": 0.0,
            "a_scale_exponent": a_scale,
            "h_scale_exponent": h_scale,
        }
    )


def _create_gusteau_snapshot(path):
    """Create a small representative GUSTEAU-translated snapshot."""
    with h5py.File(path, "w") as snapshot:
        units = snapshot.create_group("Units")
        units.attrs.update(
            {
                "Unit_length_CGS": 3.08567758e24,
                "Unit_mass_CGS": 1.98841e43,
                "Unit_time_CGS": 3.08567758e19,
                "Unit_temperature_CGS": 1.0,
                "Unit_current_CGS": 1.0,
            }
        )

        code = snapshot.create_group("Code")
        code.attrs["Code"] = "SWIFT"

        header = snapshot.create_group("Header")
        header.attrs.update(
            {
                "Source": "gusteau",
                "OutputType": "FullVolume",
                "NumPart_ThisFile": np.array([2, 0, 0, 0, 0, 0, 0]),
                "CanHaveTypes": np.array([1, 0, 0, 0, 0, 0, 0]),
                "BoxSize": np.array([10.0]),
                "Time": 0.5,
                "Dimension": 3,
                "Redshift": 1.0,
                "Scale_factor": np.array([0.5]),
                "Num_files_per_snapshot": 1,
                "Initial_mass_table": np.array([2.5]),
                "MassTable": np.zeros(7),
                "Run_name": "translated-test",
                "Snapshot_date": "2026-08-26T12:00:00+00:00",
            }
        )

        cosmology = snapshot.create_group("Cosmology")
        cosmology.attrs["Is_cosmological"] = 0

        gas = snapshot.create_group("Gas")
        snapshot["PartType0"] = h5py.SoftLink("/Gas")
        coordinates = gas.create_dataset(
            "Coordinates", data=[[1.0, 1.0, 1.0], [7.0, 7.0, 7.0]]
        )
        _add_field_metadata(coordinates, length=1.0, a_scale=1.0)
        masses = gas.create_dataset("Masses", data=[2.0, 3.0])
        _add_field_metadata(masses)
        thermal = gas.create_group("Thermal")
        temperatures = thermal.create_dataset("Temperatures", data=[100.0, 200.0])
        _add_field_metadata(temperatures, temperature=1.0)
        gas["LegacyMasses"] = h5py.SoftLink("/Gas/Masses")
        thermal["LegacyTemperatures"] = h5py.SoftLink("Temperatures")
        gas["Temperatures"] = h5py.SoftLink("PartType0/Thermal/Temperatures")

        cells = snapshot.create_group("Cells")
        cells.create_dataset("Centres", data=[[2.5, 5.0, 5.0], [7.5, 5.0, 5.0]])
        cell_metadata = cells.create_group("Metadata")
        cell_metadata.attrs["size"] = [5.0, 10.0, 10.0]
        cell_metadata.attrs["dimension"] = [2, 1, 1]
        counts = cells.create_group("Counts")
        counts.create_dataset("PartType0", data=[1, 1])
        offsets = cells.create_group("OffsetsInFile")
        offsets.create_dataset("PartType0", data=[0, 1])
        minimum = cells.create_group("MinPositions")
        minimum.create_dataset("PartType0", data=[[1.0, 1.0, 1.0], [7.0, 7.0, 7.0]])
        maximum = cells.create_group("MaxPositions")
        maximum.create_dataset("PartType0", data=[[1.0, 1.0, 1.0], [7.0, 7.0, 7.0]])


def _create_gusteau_arepo_snapshot(path):
    """Create a compact translated AREPO snapshot with sparse metadata."""
    with h5py.File(path, "w") as snapshot:
        units = snapshot.create_group("Units")
        units.attrs.update(
            {
                "Unit_length_CGS": 3.08567758e21,
                "Unit_mass_CGS": 1.98841e43,
                "Unit_time_CGS": 3.08567758e16,
                "Unit_temperature_CGS": 1.0,
                "Unit_current_CGS": 1.0,
            }
        )

        code = snapshot.create_group("Code")
        code.attrs["Code"] = "AREPO"

        header = snapshot.create_group("Header")
        header.attrs.update(
            {
                "Source": "illustrisTNG",
                "Particle_names": np.array(
                    ["Gas", "ColdDarkMatter", "Stars", "BlackHoles"],
                    dtype=h5py.string_dtype(),
                ),
                "Initial_mass_table": np.array([0.0, 2.0, 0.0, 0.0]),
                "Num_files_per_snapshot": 11,
                "NumPart_ThisFile": np.array([1, 1, 0, 1, 1, 1]),
                "NumPart_Total": np.array([2, 2, 0, 2, 1, 1]),
                "MassTable": np.array([0.0, 2.0, 0.0, 3.0, 0.0, 0.0]),
                "BoxSize": 10.0,
                "Time": 0.5,
                "Dimension": 3,
                "Redshift": 1.0,
            }
        )

        cosmology = snapshot.create_group("Cosmology")
        cosmology.attrs.update(
            {
                "Is_cosmological": 1,
                "Omega_matter": 0.3,
                "Omega_lambda": 0.7,
                "Omega_baryon": 0.05,
                "Scale_factor": 0.5,
                "Redshift": 1.0,
                "h": 0.7,
            }
        )

        particle_groups = {
            "Gas": ("PartType0", 2),
            "ColdDarkMatter": ("PartType1", 2),
            "Stars": ("PartType4", 1),
            "BlackHoles": ("PartType5", 1),
        }
        for semantic_name, (particle_name, count) in particle_groups.items():
            group = snapshot.create_group(particle_name)
            coordinates = group.create_dataset(
                "Coordinates", data=np.ones((count, 3), dtype=np.float64)
            )
            _add_field_metadata(coordinates, length=1.0, a_scale=1.0, h_scale=-1.0)
            if particle_name == "PartType0":
                masses = group.create_dataset("Masses", data=[0.7, 1.4])
                _add_field_metadata(masses, mass=1.0, h_scale=-1.0)
            snapshot[semantic_name] = group

        tracers = snapshot.create_group("PartType3")
        tracers.create_dataset("ParentID", data=np.array([10, 20], dtype=np.uint64))
        tracers.create_dataset("TracerID", data=np.array([30, 40], dtype=np.uint64))
        snapshot["Tracers"] = tracers

        cells = snapshot.create_group("Cells")
        cells.create_dataset("Centres", data=[[5.0, 5.0, 5.0]])
        cell_metadata = cells.create_group("Meta-data")
        cell_metadata.attrs["size"] = [10.0, 10.0, 10.0]
        cell_metadata.attrs["dimension"] = [1, 1, 1]
        counts = cells.create_group("Counts")
        offsets = cells.create_group("OffsetsInFile")
        minimum = cells.create_group("MinPositions")
        maximum = cells.create_group("MaxPositions")
        for semantic_name, (_, count) in particle_groups.items():
            counts.create_dataset(semantic_name, data=[count])
            offsets.create_dataset(semantic_name, data=[0])
            minimum.create_dataset(semantic_name, data=[[1.0, 1.0, 1.0]])
            maximum.create_dataset(semantic_name, data=[[9.0, 9.0, 9.0]])


class _SnapshotConnection:
    """Serve a test snapshot through the hdfstream client's request interface."""

    def __init__(self, snapshot):
        self.snapshot = snapshot

    def request_object(self, path, name, data_size_limit, max_depth):
        item = self.snapshot[name]
        if isinstance(item, h5py.Dataset):
            return {
                "hdf5_object": "dataset",
                "attributes": dict(item.attrs),
                "type": item.dtype.str,
                "kind": "",
                "shape": item.shape,
            }

        members = {}
        for member in item:
            link = item.get(member, getlink=True)
            if isinstance(link, h5py.SoftLink):
                members[member] = {"hdf5_object": "soft_link", "target": link.path}
            elif isinstance(child := item[member], h5py.Dataset):
                members[member] = self.request_object(
                    path, child.name, data_size_limit, max_depth
                )
            else:
                members[member] = None
        return {
            "hdf5_object": "group",
            "attributes": dict(item.attrs),
            "members": members,
        }

    def request_slice(self, path, name, selection):
        start, count = selection[0]
        columns = tuple(slice(s, s + n) for s, n in selection[1:])
        dataset = self.snapshot[name]
        if np.isscalar(start):
            return dataset[(slice(start, start + count), *columns)]
        counts = np.broadcast_to(count, len(start))
        return np.concatenate(
            [dataset[(slice(s, s + n), *columns)] for s, n in zip(start, counts)]
        )

    def request_slice_into(self, path, name, selection, destination):
        destination[...] = self.request_slice(path, name, selection).reshape(
            destination.shape
        )


@pytest.fixture(params=["local", "hdfstream"])
def gusteau_snapshot(tmp_path, request):
    """Open the same translated snapshot by path or through hdfstream."""
    filename = tmp_path / "gusteau.hdf5"
    _create_gusteau_snapshot(filename)
    if request.param == "local":
        yield filename
    else:
        hdfstream = pytest.importorskip("hdfstream")
        with h5py.File(filename) as snapshot:
            yield hdfstream.RemoteFile(
                _SnapshotConnection(snapshot),
                filename.name,
                max_depth=0,
                data={"type": "application/x-hdf5", "size": 0, "last_modified": 0},
            )


def test_gusteau_snapshot_loads_with_nested_fields(gusteau_snapshot):
    """GUSTEAU metadata and nested fields should load through the public API."""
    assert validate_file(gusteau_snapshot)
    data = load(gusteau_snapshot)

    assert data.metadata.present_group_names == ["gas"]
    assert data.metadata.run_name == "translated-test"
    assert data.metadata.snapshot_date.isoformat() == "2026-08-26T12:00:00+00:00"
    assert data.metadata.initial_mass_table.gas.value == 2.5
    np.testing.assert_allclose(data.metadata.boxsize.value, [10.0, 10.0, 10.0])
    np.testing.assert_allclose(data.gas.coordinates.value, [[1, 1, 1], [7, 7, 7]])
    np.testing.assert_allclose(data.gas.thermal.temperatures.value, [100, 200])
    np.testing.assert_allclose(data.gas.legacy_masses.value, [2, 3])
    np.testing.assert_allclose(data.gas.thermal.legacy_temperatures.value, [100, 200])
    assert not hasattr(data.gas, "temperatures")
    assert data.gas.coordinates.comoving
    assert data.gas.coordinates.cosmo_factor.a_factor == 0.5


def test_gusteau_snapshot_supports_spatial_masks(gusteau_snapshot):
    """GUSTEAU cell metadata should support the standard masking interface."""
    selection = mask(gusteau_snapshot)
    boxsize = selection.metadata.boxsize
    region = cosmo_array([np.zeros_like(boxsize), boxsize]).T
    region[0, 1] = 0.4 * boxsize[0]
    selection.constrain_spatial(region)
    data = load(gusteau_snapshot, mask=selection)

    np.testing.assert_allclose(data.gas.coordinates.value, [[1.0, 1.0, 1.0]])
    np.testing.assert_allclose(data.gas.thermal.temperatures.value, [100.0])


def test_gusteau_arepo_snapshot_loads_with_sparse_metadata(tmp_path):
    """Translated AREPO data should use inferred counts and sparse cosmology."""
    filename = tmp_path / "gusteau-arepo.hdf5"
    _create_gusteau_arepo_snapshot(filename)

    assert validate_file(filename)
    data = load(filename)

    assert data.metadata.present_group_names == [
        "gas",
        "dark_matter",
        "tracers",
        "stars",
        "black_holes",
    ]
    assert data.metadata.scale_factor == 0.5
    assert data.metadata.num_files_per_snapshot == 1
    assert data.metadata.n_gas == 2
    assert data.metadata.n_tracers == 2
    assert np.isclose(data.metadata.cosmology.H0.value, 70.0)
    np.testing.assert_allclose(data.metadata.boxsize.value, np.full(3, 10.0 / 0.7))
    assert np.isclose(data.metadata.initial_mass_table.dark_matter.value, 2.0 / 0.7)
    assert np.isclose(data.metadata.initial_mass_table.tracers.value, 3.0 / 0.7)
    np.testing.assert_allclose(data.gas.coordinates.value, np.ones((2, 3)) / 0.7)
    np.testing.assert_allclose(data.gas.masses.value, [1.0, 2.0])
    np.testing.assert_array_equal(data.tracers.tracer_id.value, [30, 40])
    assert data.tracers.tracer_id.dtype == np.uint64


def test_gusteau_arepo_snapshot_masks_semantic_cell_groups(tmp_path):
    """Translated semantic cell names should map to particle groups."""
    filename = tmp_path / "gusteau-arepo.hdf5"
    _create_gusteau_arepo_snapshot(filename)

    selection = mask(filename)
    np.testing.assert_allclose(selection.centers.value, [[5.0 / 0.7] * 3])
    np.testing.assert_allclose(selection.cell_size.value, [10.0 / 0.7] * 3)
    assert selection.maskable_group_names == [
        "gas",
        "dark_matter",
        "stars",
        "black_holes",
    ]
    data = load(filename, mask=selection)

    assert data.black_holes.coordinates.shape == (1, 3)
    assert data.tracers._tracer_id is None


def test_gusteau_arepo_property_masks_apply_h_scaling(tmp_path):
    """Property masks should compare against the same h-scaled data as readers."""
    filename = tmp_path / "gusteau-arepo.hdf5"
    _create_gusteau_arepo_snapshot(filename)

    reference = load(filename).gas.masses
    selection = mask(filename)
    selection.constrain_property(
        "gas", "masses", 0.5 * reference[0], 1.5 * reference[0]
    )
    data = load(filename, mask=selection)

    np.testing.assert_allclose(data.gas.masses.value, [1.0])
