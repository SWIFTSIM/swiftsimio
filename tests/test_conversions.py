"""Tests conversions from SWIFT internals to astropy."""

import pytest
from swiftsimio.conversions import (
    swift_cosmology_to_astropy,
    UnavailableCosmologyError,
)
from swiftsimio import load
import swiftsimio.conversions
import numpy as np
from numpy import isclose


def test_basic_tcmb(cosmological_volume):
    """Tests we can recover omega_gamma = 0.0 and tcmb0 in the usual case."""
    data = load(cosmological_volume)

    if "Omega_ur" in data.metadata.cosmology_raw:
        Omega_ur = data.metadata.cosmology_raw["Omega_ur"][0]
    else:
        # expected in LegacyCosmologicalVolume
        assert data.filename.name == "LegacyCosmologicalVolume.hdf5"
        Omega_ur = 0.0
    assert isclose(
        data.metadata.cosmology.Ogamma0,
        data.metadata.cosmology_raw["Omega_r"][0] - Omega_ur,
    )


def test_nonzero_tcmb(cosmological_volume):
    """Tests we can recover omega_gamma = 0.0 and tcmb0 in the usual case."""
    data = load(cosmological_volume)
    units = data.metadata.units

    cosmo = data.metadata.cosmology_raw

    cosmo["Omega_r"] = [0.1]
    cosmo["T_CMB_0 [K]"] = [0.0]

    output_cosmology = swift_cosmology_to_astropy(cosmo=cosmo, units=units)

    assert isclose(output_cosmology.Ogamma0, 0.1)


def test_decaying_dm_raises(cosmological_volume_only_single):
    """Decaying DM cannot be handled by astropy, so conversion should raise."""
    data = load(cosmological_volume_only_single)
    cosmo = dict(data.metadata.cosmology_raw)
    cosmo["Omega_dcdm_ini"] = np.array([0.265])
    cosmo["Omega_dcdm"] = np.array([0.224])
    cosmo["Gamma_dcdm"] = np.array([12.0])

    with pytest.raises(UnavailableCosmologyError, match="decaying dark matter"):
        swift_cosmology_to_astropy(cosmo=cosmo, units=data.metadata.units)


@pytest.mark.parametrize("Omega_dcdm_ini", [0.0, 1e-16])
def test_zero_decaying_dm_ok(cosmological_volume_only_single, Omega_dcdm_ini):
    """Zero decaying DM fractions are a plain cosmology that astropy can handle."""
    data = load(cosmological_volume_only_single)
    cosmo = dict(data.metadata.cosmology_raw)
    cosmo["Omega_dcdm_ini"] = np.array([Omega_dcdm_ini])
    cosmo["Omega_dcdm"] = np.array([0.0])
    cosmo["Gamma_dcdm"] = np.array([0.0])

    swift_cosmology_to_astropy(cosmo=cosmo, units=data.metadata.units)


@pytest.mark.parametrize(
    "unsupported",
    [
        {
            "Omega_dcdm_ini": np.array([0.265]),
            "Omega_dcdm": np.array([0.224]),
            "Gamma_dcdm": np.array([12.0]),
        },
        {"deg_nu": np.array([1.5])},
    ],
)
def test_unsupported_cosmology_lazy_error(cosmological_volume_only_single, unsupported):
    """
    Unsupported cosmologies should not stop us loading data.

    Only accessing ``metadata.cosmology`` should raise.
    """
    data = load(cosmological_volume_only_single)
    expected_coordinates = data.gas.coordinates.to_physical_value("Mpc")

    data = load(cosmological_volume_only_single)
    data.metadata.cosmology_raw.update(unsupported)
    data.metadata.extract_cosmology()

    with pytest.raises(UnavailableCosmologyError, match="cosmology_raw"):
        data.metadata.cosmology
    assert isclose(
        data.gas.coordinates.to_physical_value("Mpc"), expected_coordinates
    ).all()


def test_no_astropy_lazy_error(cosmological_volume_only_single, monkeypatch):
    """
    Without astropy we should still load data.

    Only accessing ``metadata.cosmology`` should raise.
    """
    data = load(cosmological_volume_only_single)
    monkeypatch.setattr(swiftsimio.conversions, "ASTROPY_AVAILABLE", False)
    data.metadata.extract_cosmology()

    with pytest.raises(UnavailableCosmologyError, match="astropy is not installed"):
        data.metadata.cosmology
    assert data.gas.coordinates is not None
