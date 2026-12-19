"""Shared utility functions & decorators for the visualisation tools."""

import numpy as np
from warnings import warn
from functools import reduce, wraps
from inspect import signature
from typing import Callable, Any
from swiftsimio.objects import cosmo_array, cosmo_quantity
from swiftsimio.reader import __SWIFTGroupDataset
from swiftsimio._array_functions import _copy_cosmo_array_attributes


def deposit_each_field(backend_func: Callable) -> Callable:
    """
    Decorate a backend so that it accepts several fields, depositing one at a time.

    Backends that deposit several fields in one pass accept weights ``m`` of shape
    (fields, particles) themselves. This lets the other backends accept the same
    input, by calling the backend once for each field and stacking the results.

    Parameters
    ----------
    backend_func : Callable
        The visualisation backend function to wrap.

    Returns
    -------
    Callable
        The wrapped function.
    """
    backend_signature = signature(backend_func)

    @wraps(backend_func)
    def wrapper(*args: Any, **kwargs: Any) -> np.ndarray:
        """
        Call the backend once for each field if ``m`` has several fields.

        Parameters
        ----------
        *args : Any
            Arbitrary arguments for the wrapped function.

        **kwargs : Any
            Arbitrary kwargs for the wrapped function.

        Returns
        -------
        np.ndarray
            The result of the backend, with the fields along the first axis if ``m``
            has several fields.
        """
        arguments = backend_signature.bind(*args, **kwargs).arguments
        if np.ndim(arguments["m"]) == 1:
            return backend_func(*args, **kwargs)
        return np.stack(
            [backend_func(**{**arguments, "m": field}) for field in arguments["m"]]
        )

    return wrapper


def _get_projection_field(
    data: __SWIFTGroupDataset, field_name: str | list[str] | None
) -> cosmo_array | list[cosmo_array]:
    """
    Fetch the particle field requested for visualisation.

    Can get attributes, e.g. ``gas.temperatures``, and nested attributes, e.g.
    ``gas.element_abundances.carbon``.

    Parameters
    ----------
    data : __SWIFTGroupDataset
        The dataset to get the field data from.

    field_name : str or list of str
        The name of the dataset, or a list of names to fetch several fields.

    Returns
    -------
    cosmo_array or list of cosmo_array
        The requested particle field, or one per name if ``field_name`` is a list.
    """
    if isinstance(field_name, list):
        return [_get_projection_field(data, name) for name in field_name]
    if field_name is None:
        return np.ones_like(data.particle_ids)
    return reduce(getattr, field_name.split("."), data)


def _get_region_info(
    data: __SWIFTGroupDataset,
    region: cosmo_array | None,
    require_cubic: bool = False,
    periodic: bool = True,
) -> dict:
    """
    Unpack the region information into the parameter list we want for backend functions.

    Parameters
    ----------
    data : __SWIFTGroupDataset
        The dataset (with ``coordinates`` attribute).

    region : cosmo_array or None
        A (3,2) cosmo_array giving the (min, max) along each coordinate axis.

    require_cubic : bool
        Some backend functions require the region to be cubic, this flag enforces this if
        ``True``.

    periodic : bool
        If ``True``, set parameters to wrap the periodic box.

    Returns
    -------
    dict
        A dictionary of kwargs for use with backend visualisation functions.
    """
    # do not use in-place conversion for region - changes user's input!
    if data.coordinates.comoving:
        boxsize = data.metadata.boxsize.to_comoving()
        region = getattr(region, "to_comoving", lambda: region)()
    elif data.coordinates.comoving is False:  # compare to False in case None
        boxsize = data.metadata.boxsize.to_physical()
        region = getattr(region, "to_physical", lambda: region)()
    else:
        boxsize = data.metadata.boxsize
    box_x, box_y, box_z = boxsize
    if region is not None:
        x_min, x_max, y_min, y_max = region[:4]
        if len(region) == 6:
            region_includes_z = True
            z_min, z_max = region[4:]
        else:
            region_includes_z = False
            z_min, z_max = np.zeros_like(box_z), box_z
    else:
        region_includes_z = False
        x_min, x_max = np.zeros_like(box_x), box_x
        y_min, y_max = np.zeros_like(box_y), box_y
        z_min, z_max = np.zeros_like(box_z), box_z

    x_range = x_max - x_min
    y_range = y_max - y_min
    z_range = z_max - z_min
    max_range = np.r_[x_range, y_range].max()

    if require_cubic and not (
        np.isclose(x_range, y_range) and np.isclose(x_range, z_range)
    ):
        raise AttributeError(
            "Projection code is currently not able to handle non-cubic images."
        )

    periodic_box_x, periodic_box_y, periodic_box_z = (
        boxsize / max_range if periodic else np.zeros(3)
    )

    return {
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "z_min": z_min,
        "z_max": z_max,
        "x_range": x_range,
        "y_range": y_range,
        "z_range": z_range,
        "max_range": max_range,
        "region_includes_z": region_includes_z,
        "periodic_box_x": periodic_box_x,
        "periodic_box_y": periodic_box_y,
        "periodic_box_z": periodic_box_z,
    }


def _get_rotated_and_wrapped_coordinates(
    data: __SWIFTGroupDataset,
    rotation_matrix: np.ndarray,
    rotation_center: cosmo_array | None,
    periodic: bool,
) -> cosmo_array:
    """
    Get the coordinate dataset and apply rotation or box wrapping.

    A rotated periodic cube can't be straightforwardly wrapped so disallow applying both.

    Parameters
    ----------
    data : __SWIFTGroupDataset
        The dataset to transform (i.e. with a ``coordinates`` attribute).

    rotation_matrix : ndarray
        The rotation matrix to apply. Ignored if ``rotation_center is None``.

    rotation_center : cosmo_array | None
        The center to rotate around, if ``None`` no rotation is applied.

    periodic : bool
        If ``True`` then wrap the periodic box.

    Returns
    -------
    cosmo_array
       The rotated or wrapped coordinates.
    """
    if rotation_center is not None and periodic is True:
        raise ValueError(
            "Rotation and periodic boundaries in visualisation are incompatible."
        )
    if rotation_center is not None:
        if data.coordinates.comoving:
            rotation_center = rotation_center.to_comoving()
        elif data.coordinates.comoving is False:
            rotation_center = rotation_center.to_physical()
        # Rotate co-ordinates as required
        coords = (
            np.matmul(rotation_matrix, (data.coordinates - rotation_center).T).T
            + rotation_center
        )
    else:
        coords = data.coordinates
    if periodic:
        coords %= data.metadata.boxsize.to(comoving=coords.comoving)
    return coords.T


def backend_strip_and_restore_cosmo_and_units(
    backend_func: Callable, norm: cosmo_quantity | float = 1.0
) -> Callable:
    """
    Decorate a function to strip then re-attach cosmology metadata to arguments.

    Parameters
    ----------
    backend_func : Callable
        The visualisation backend function to wrap.

    norm : float or cosmo_quantity, optional
        An optional scaling to apply to the result.

    Returns
    -------
    Callable
        The wrapped function.
    """

    def wrapper(*args: Any, **kwargs: Any) -> cosmo_array:
        """
        Wrap function to re-attach cosmology metadata to output.

        To put things through numba we need to strip off our cosmology metadata. This
        wrapper restores it. This is intended to be applied to the visualisation
        "backend" functions.

        Parameters
        ----------
        *args : Any
            Arbitrary arguments for the wrapped function.

        **kwargs : Any
            Arbitrary kwargs for the wrapped function.

        Returns
        -------
        cosmo_array
            The result with cosmology metadata reattached.
        """
        several_fields = isinstance(kwargs["m"], list)
        fields = kwargs["m"] if several_fields else [kwargs["m"]]
        # The rescaled coordinates are the same comoving or physical, so the fields
        # share one deposit; each field is normalised in its own frame below.
        comoving = getattr(fields[0], "comoving", None)
        if comoving is True:
            if kwargs["x"].comoving is False or kwargs["y"].comoving is False:
                warn(
                    "Projecting a comoving quantity with physical input for coordinates. "
                    "Converting coordinate grid to comoving."
                )
            kwargs["x"].convert_to_comoving()
            kwargs["y"].convert_to_comoving()
            if kwargs["h"].comoving is False:
                warn(
                    "Projecting a comoving quantity with physical input for smoothing "
                    "lengths. Converting smoothing lengths to comoving."
                )
            kwargs["h"].convert_to_comoving()
        elif comoving is False:  # don't use else in case None
            if kwargs["x"].comoving or kwargs["y"].comoving:
                warn(
                    "Projecting a physical quantity with comoving input for coordinates. "
                    "Converting coordinate grid to physical."
                )
            kwargs["x"].convert_to_physical()
            kwargs["y"].convert_to_physical()
            if kwargs["h"].comoving:
                warn(
                    "Projecting a physical quantity with comoving input for smoothing "
                    "lengths. Converting smoothing lengths to physical."
                )
            kwargs["h"].convert_to_physical()

        def field_norm(field: object) -> cosmo_quantity | float:
            field_comoving = getattr(field, "comoving", None)
            if field_comoving is None:
                return 1.0
            return norm.to_comoving() if field_comoving else norm.to_physical()

        def strip(v: object) -> object:
            return (
                v.to_value(v.units, comoving=v.comoving)
                if isinstance(v, cosmo_array)
                else v
            )

        stripped_kwargs = {k: strip(v) for k, v in kwargs.items()}
        if several_fields:
            # the fields are deposited in one call, which returns one grid per field
            stripped_kwargs["m"] = np.stack([strip(field) for field in fields])
        images = backend_func(*args, **stripped_kwargs)
        if not several_fields:
            images = [images]
        images = [
            _copy_cosmo_array_attributes(
                field, image.view(cosmo_array), copy_units=True
            )
            / field_norm(field)
            for field, image in zip(fields, images)
        ]
        return images if several_fields else images[0]

    return wrapper
