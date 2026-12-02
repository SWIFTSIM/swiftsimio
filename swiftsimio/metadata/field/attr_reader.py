"""Helper functions to read and parse the metadata attached to individual datasets."""

from swiftsimio.objects import cosmo_factor
from swiftsimio.metadata.objects import (
    SWIFTUnits,
    SWIFTMetadata,
)

import h5py
import numpy as np
import unyt


def _get_attribute(
    field_attributes: h5py.AttributeManager,
    *names: str,
    default: object = None,
) -> object:
    """Get the first available spelling of an HDF5 field attribute."""
    for name in names:
        if name in field_attributes:
            return field_attributes[name]
    return default


def _scalar(value: object) -> object:
    """Extract a scalar from either scalar or one-element attribute values."""
    array = np.asarray(value)
    return array.item() if array.ndim == 0 else array.flat[0]


def load_field_units(
    field_attributes: h5py.AttributeManager, unit_metadata: SWIFTUnits
) -> unyt.Unit:
    """
    Get the units from the HDF5 attribute for a field.

    Parameters
    ----------
    field_attributes : ~h5py._hl.attrs.AttributeManager
        The :mod:`h5py` interface to the attributes for the field.

    unit_metadata : ~swiftsimio.metadata.object.SWIFTUnits
        The metadata describing the unit system for the dataset.

    Returns
    -------
    unyt.Unit
        The loaded units.
    """
    unit_dict = {
        "I": unit_metadata.current,
        "L": unit_metadata.length,
        "M": unit_metadata.mass,
        "T": unit_metadata.temperature,
        "t": unit_metadata.time,
    }
    units = unyt.dimensionless
    for unit_type, unit in unit_dict.items():
        # We store the 'unit exponent' in the SWIFT metadata. This corresponds to the
        # power that we need to raise each unit to, to construct the units for this field.
        unit_exponent = _scalar(
            _get_attribute(
                field_attributes,
                f"U_{unit_type} exponent",
                f"U_{unit_type}_exponent",
                default=0.0,
            )
        )
        # Check if the exponent is 0 manually because of float precision
        if unit_exponent != 0.0:
            units = units * unit**unit_exponent
    # We can simplify like this because e.g.:
    # dimensionless / dimensionless == dimensionless
    # and dimensionless * Mpc / dimensionless == Mpc
    return units / unyt.dimensionless


def load_field_description(field_attributes: h5py.AttributeManager) -> str:
    """
    Get the text description from the HDF5 attribute for a field.

    A description of the mask is included if present (e.g. for SOAP filetypes).

    Parameters
    ----------
    field_attributes : ~h5py._hl.attrs.AttributeManager
        The :mod:`h5py` interface to the attributes for the field.

    Returns
    -------
    str
        The field description.
    """
    description = field_attributes.get("Description", "No description available.")
    if hasattr(description, "decode"):
        description = description.decode("utf-8")
    mask_str = (
        (
            "Only computed for objects where "
            f"{' + '.join(field_attributes['Mask Datasets'])} "
            f">= {field_attributes['Mask Threshold']}."
        )
        if field_attributes.get("Masked", False)
        else "Not masked."
    )
    return f"{description} {mask_str}"


def load_field_compression(field_attributes: h5py.AttributeManager) -> str:
    """
    Get the description of the compression filters from the HDF5 attribute for a field.

    Parameters
    ----------
    field_attributes : ~h5py._hl.attrs.AttributeManager
        The :mod:`h5py` interface to the attributes for the field.

    Returns
    -------
    str
        The compression filter description.
    """
    if not _scalar(_get_attribute(field_attributes, "Is Compressed", default=True)):
        return "Not compressed."
    comp = _get_attribute(
        field_attributes,
        "Lossy compression filter",
        "Lossy_compression",
        default="No compression info available",
    )
    if hasattr(comp, "decode"):
        comp = comp.decode("utf-8")
    return comp


def load_field_cosmo_factor(
    field_attributes: h5py.AttributeManager, metadata: SWIFTMetadata
) -> cosmo_factor:
    """
    Construct the :class:`~swiftsimio.objects.cosmo_factor` for a field.

    Parameters
    ----------
    field_attributes : ~h5py._hl.attrs.AttributeManager
        The :mod:`h5py` interface to the attributes for the field.

    metadata : ~swiftsimio.metadata.objects.SWIFTMetadata
        The metadata for the SWIFT dataset.

    Returns
    -------
    ~swiftsimio.objects.cosmo_factor
        The cosmology information for the field.
    """
    exponent = _scalar(
        _get_attribute(
            field_attributes,
            "a-scale exponent",
            "a_scale_exponent",
            default=0.0,
        )
    )
    return cosmo_factor.create(metadata.scale_factor, exponent)


def load_field_h_factor(
    field_attributes: h5py.AttributeManager, metadata: SWIFTMetadata
) -> float:
    """Return the fixed little-h correction encoded on a translated field."""
    exponent = _scalar(
        _get_attribute(
            field_attributes,
            "h-scale exponent",
            "h_scale_exponent",
            default=0.0,
        )
    )
    if exponent == 0.0:
        return 1.0
    cosmology = metadata.cosmology_raw or {}
    h = _scalar(cosmology.get("h", 1.0))
    return float(h**exponent)


def load_field_physical(field_attributes: h5py.AttributeManager) -> bool:
    """
    Get the flag for comoving/physical coordinates from the HDF5 attribute for a field.

    Parameters
    ----------
    field_attributes : ~h5py._hl.attrs.AttributeManager
        The :mod:`h5py` interface to the attributes for the field.

    Returns
    -------
    bool
        The flag for comoving or physical coordinates.
    """
    return (
        _scalar(_get_attribute(field_attributes, "Value stored as physical", default=0))
        == 1
    )


def load_field_valid_transform(field_attributes: h5py.AttributeManager) -> bool:
    """
    Get whether to allow comoving-physical conversion from the HDF5 attribute for a field.

    Parameters
    ----------
    field_attributes : ~h5py._hl.attrs.AttributeManager
        The :mod:`h5py` interface to the attributes for the field.

    Returns
    -------
    bool
        The flag for whether comoving-physical conversion is allowed.
    """
    # defaults to True for backwards compatibility
    return (
        _scalar(
            _get_attribute(
                field_attributes,
                "Property can be converted to comoving",
                default=1,
            )
        )
        == 1
    )
