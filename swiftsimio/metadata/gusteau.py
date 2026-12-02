"""Adapter helpers for GUSTEAU-translated simulation snapshots."""

from __future__ import annotations

from collections.abc import Mapping

import h5py
import numpy as np


METADATA_PATHS = {
    "GravityScheme": "RunInfo/GravityScheme",
    "HydroScheme": "RunInfo/HydroScheme",
    "InternalCodeUnits": "RunInfo/InternalCodeUnits",
    "Parameters": "RunInfo/Parameters",
    "Policy": "RunInfo/Policy",
    "SubgridScheme": "RunInfo/SubgridScheme",
    "StarsScheme": "RunInfo/StarsScheme",
}


ATTRIBUTE_ALIASES = {
    "Header": {
        "Initial_mass_table": "InitialMassTable",
        "Num_files_per_snapshot": "NumFilesPerSnapshot",
        "Run_name": "RunName",
        "Scale_factor": "Scale-factor",
        "Snapshot_date": "SnapshotDate",
    },
    "Cosmology": {
        "Is_cosmological": "Cosmological run",
        "H": "H [internal units]",
        "H0": "H0 [internal units]",
        "Critical_density": "Critical density [internal units]",
        "Critical_density_at_z0": (
            "Critical density at redshift zero [internal units]"
        ),
        "Hubble_time": "Hubble time [internal units]",
        "Lookback_time": "Lookback time [internal units]",
        "Mean_baryon_density": "Mean baryonic density [internal units]",
        "Mean_matter_density": "Mean matter density [internal units]",
        "Omega_matter": "Omega_m",
        "Omega_baryon": "Omega_b",
        "Omega_darkmatter": "Omega_cdm",
        "Omega_radiation": "Omega_r",
        "Omega_curvature": "Omega_k",
        "T_CMB_0_SI": "T_CMB_0 [K]",
        "T_CMB_0": "T_CMB_0 [internal units]",
        "Universe_age": "Universe age [internal units]",
        "a_begin": "a_beg",
        "Time_begin": "time_beg [internal units]",
        "Time_end": "time_end [internal units]",
        "Virial_overdensity_BN98": "Virial overdensity (BN98)",
        "Scale_factor": "Scale-factor",
    },
    "Code": {
        "Code_version": "Code Version",
        "Compiler_Name": "Compiler Name",
        "Compiler_Version": "Compiler Version",
        "Configuration_options": "Configuration options",
        "FFTW_library_version": "FFTW library version",
        "GSL_library_version": "GSL library version",
        "Git_Branch": "Git Branch",
        "Git_Date": "Git Date",
        "HDF5_version": "HDF5 library version",
        "MPI_library": "MPI library",
        "VCS_id": "Git Revision",
    },
    "HydroScheme": {
        "Adiabatic_index": "Adiabatic index",
        "Alpha_viscosity": "Alpha viscosity",
        "Alpha_viscosity_max": "Alpha viscosity (max)",
        "Alpha_viscosity_min": "Alpha viscosity (min)",
        "Beta_viscosity": "Beta viscosity",
        "CFL_parameter": "CFL parameter",
        "Diffusion_alpha": "Diffusion alpha",
        "Diffusion_alpha_max": "Diffusion alpha (max)",
        "Diffusion_alpha_min": "Diffusion alpha (min)",
        "Diffusion_beta": "Diffusion beta",
        "Kernel_eta": "Kernel eta",
        "Kernel_function": "Kernel function",
        "Kernel_target_N_ngb": "Kernel target N_ngb",
        "Viscosity_Model": "Viscosity Model",
        "Viscosity_decay_length_internal_units": (
            "Viscosity decay length [internal units]"
        ),
    },
}


PARTICLE_GROUP_NAMES = {
    "Gas": ("PartType0", "gas"),
    "ColdDarkMatter": ("PartType1", "dark_matter"),
    "Tracers": ("PartType3", "tracers"),
    "Stars": ("PartType4", "stars"),
    "BlackHoles": ("PartType5", "black_holes"),
}


def is_gusteau_file(handle: h5py.File) -> bool:
    """Return whether a file uses the GUSTEAU metadata conventions."""
    try:
        return "Unit_length_CGS" in handle["Units"].attrs
    except KeyError:
        return False


def particle_group_names(handle: h5py.File) -> dict[str, str]:
    """Return public particle names declared by a translated snapshot."""
    return {
        particle_group: public_name
        for semantic_group, (
            particle_group,
            public_name,
        ) in PARTICLE_GROUP_NAMES.items()
        if semantic_group in handle and particle_group in handle
    }


def cell_group_names(handle: h5py.File) -> dict[str, str]:
    """Map particle groups to the names used by translated cell metadata."""
    try:
        available_names = set(handle["Cells/Counts"].keys())
    except KeyError:
        return {}

    output = {}
    for semantic_group, (particle_group, _) in PARTICLE_GROUP_NAMES.items():
        if particle_group in available_names:
            output[particle_group] = particle_group
        elif semantic_group in available_names:
            output[particle_group] = semantic_group
    return output


def _particle_field_h_factor(handle: h5py.File, field_name: str) -> float:
    """Return a translated particle field's fixed little-h factor."""
    try:
        h = np.asarray(handle["Cosmology"].attrs["h"]).flat[0]
    except KeyError:
        return 1.0

    for particle_group in particle_group_names(handle):
        try:
            attributes = handle[f"{particle_group}/{field_name}"].attrs
        except KeyError:
            continue
        exponent = attributes.get(
            "h_scale_exponent", attributes.get("h-scale exponent", 0.0)
        )
        return float(h ** np.asarray(exponent).flat[0])

    return 1.0


def spatial_h_factor(handle: h5py.File) -> float:
    """Return the little-h factor shared by positions and spatial metadata."""
    return _particle_field_h_factor(handle, "Coordinates")


def _swiftsimio_value(value: object, *, ensure_array: bool) -> object:
    """Convert translated attributes to SWIFTsimIO's public representation."""
    if isinstance(value, str):
        return value.encode("utf-8")
    if ensure_array and np.isscalar(value):
        return np.atleast_1d(value)
    return value


def _expanded_initial_mass_table(attributes: Mapping[str, object]) -> np.ndarray | None:
    """Map the semantic GUSTEAU mass table back to particle-type positions."""
    try:
        masses = np.atleast_1d(attributes["Initial_mass_table"])
    except KeyError:
        return None

    particle_names = np.atleast_1d(attributes.get("Particle_names", []))
    if masses.size == particle_names.size:
        output_size = max(
            len(np.atleast_1d(attributes.get("MassTable", []))),
            1
            + max(
                (
                    int(particle_group.removeprefix("PartType"))
                    for particle_group, _ in PARTICLE_GROUP_NAMES.values()
                ),
                default=-1,
            ),
        )
        output = np.zeros(output_size, dtype=masses.dtype)
        mass_table = np.atleast_1d(attributes.get("MassTable", []))
        output[: mass_table.size] = mass_table
        type_by_name = {
            semantic_group: int(particle_group.removeprefix("PartType"))
            for semantic_group, (particle_group, _) in PARTICLE_GROUP_NAMES.items()
        }
        for name, mass in zip(particle_names, masses):
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            if name in type_by_name:
                output[type_by_name[name]] = mass
        return output

    try:
        present_types = np.flatnonzero(np.asarray(attributes["CanHaveTypes"]))
    except KeyError:
        return masses

    if masses.size != present_types.size:
        return masses
    output = np.zeros(len(np.asarray(attributes["CanHaveTypes"])), dtype=masses.dtype)
    output[present_types] = masses
    return output


def _first_dataset_length(group: h5py.Group) -> int | None:
    """Return the leading dimension of the first dataset below a group."""
    for item in group.values():
        shape = getattr(item, "shape", None)
        if shape is not None:
            if len(shape):
                return shape[0]
            continue
        length = _first_dataset_length(item)
        if length is not None:
            return length
    return None


def _particle_counts(handle: h5py.File) -> np.ndarray | None:
    """Infer particle counts from the datasets in a translated snapshot."""
    counts = np.zeros(8, dtype=np.int64)
    found = False
    for particle_type in range(len(counts)):
        group_name = f"PartType{particle_type}"
        if group_name not in handle:
            continue
        length = _first_dataset_length(handle[group_name])
        if length is not None:
            counts[particle_type] = length
            found = True
    return counts if found else None


def normalise_metadata_attributes(
    canonical_path: str,
    attributes: Mapping[str, object],
    handle: h5py.File | None = None,
) -> dict[str, object]:
    """Return GUSTEAU attributes under the names expected by SWIFTsimIO."""
    raw = dict(attributes)
    aliases = ATTRIBUTE_ALIASES.get(canonical_path, {})
    normalised = dict(raw)

    for source_name, target_name in aliases.items():
        if target_name not in normalised and source_name in raw:
            normalised[target_name] = raw[source_name]

    if canonical_path == "Header" and "InitialMassTable" not in raw:
        expanded_mass_table = _expanded_initial_mass_table(raw)
        if expanded_mass_table is not None:
            normalised["InitialMassTable"] = expanded_mass_table

    if canonical_path == "Header" and handle is not None:
        counts = _particle_counts(handle)
        if counts is not None:
            normalised["NumPart_ThisFile"] = counts
            normalised["CanHaveTypes"] = (counts != 0).astype(np.int32)
            # A translated file is a single readable snapshot even when its source
            # was assembled from several files.
            normalised["NumFilesPerSnapshot"] = 1

        factor = spatial_h_factor(handle)
        for field in ("BoxSize", "Bounding_box"):
            if field in normalised:
                normalised[field] = np.asarray(normalised[field]) * factor

        mass_factor = _particle_field_h_factor(handle, "Masses")
        for field in ("MassTable", "InitialMassTable"):
            if field in normalised:
                normalised[field] = np.asarray(normalised[field]) * mass_factor

    # The established SWIFT layout generally stores numeric metadata values as
    # one-element arrays.
    # Header fields are mixed scalar/array, so only fields consumed as one-element
    # arrays by postprocess_header need coercing there.
    header_array_fields = {"Time", "Dimension", "Redshift", "Scale-factor"}
    return {
        key: _swiftsimio_value(
            value,
            ensure_array=(canonical_path != "Header" or key in header_array_fields),
        )
        for key, value in normalised.items()
    }
