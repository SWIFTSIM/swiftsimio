"""Calls functions from `projection_backends`."""

import warnings
from typing import Any

import numpy as np
from swiftsimio import SWIFTDataset, cosmo_array

from swiftsimio.reader import __SWIFTGroupDataset
from swiftsimio.visualisation.projection_backends import backends, backends_parallel
from swiftsimio.visualisation.smoothing_length import backends_get_hsml
from swiftsimio.visualisation.kernels import (
    get_kernel_id,
    kernel_from_metadata,
    kernel_names,
    specialise_for_kernel,
)
from swiftsimio.visualisation._vistools import (
    _get_projection_field,
    _get_region_info,
    _get_rotated_and_wrapped_coordinates,
    backend_strip_and_restore_cosmo_and_units,
)


def project_pixel_grid(
    data: __SWIFTGroupDataset,
    resolution: int,
    project: str | None = "masses",
    region: cosmo_array | None = None,
    mask: np.ndarray | None = None,
    rotation_matrix: np.ndarray | None = None,
    rotation_center: cosmo_array | None = None,
    parallel: bool = False,
    backend: str = "fast",
    periodic: bool = True,
    kernel: str | None = None,
    **kwargs: dict[str, Any],
) -> cosmo_array:
    r"""
    Create a 2D projection of a particle-carried field onto a 2D grid.

    Create a 2D projection of a SWIFT dataset, projected by the "project"
    variable (e.g. if project is Temperature, we return: \bar{T} = \sum_j T_j
    W_{ij}).

    Default projection variable is mass. If it is None, then we don't
    weight with anything, providing a number density image.

    Parameters
    ----------
    data : __SWIFTGroupDataset
        The SWIFT dataset that you wish to visualise (get this from ``load``).

    resolution : int
        The resolution of the image. All images returned are square, ``res``
        by ``res``, pixel grids.

    project : str, optional
        Variable to project to get the weighted density of. By default, this
        is mass. If you would like to mass-weight any other variable, you can
        always create it as ``data.gas.my_variable = data.gas.other_variable
        * data.gas.masses``. The result is comoving if this is comoving, else
        it is physical.

    region : cosmo_array, optional
        Region, determines where the image will be created (this corresponds
        to the left and right-hand edges, and top and bottom edges) if it is
        not None. It should have a length of four or six, and take the form:
        ``[x_min, x_max, y_min, y_max, {z_min, z_max}]``.

    mask : np.array, optional
        Allows only a sub-set of the particles in data to be visualised. Useful
        in cases where you have read data out of a ``velociraptor`` catalogue,
        or if you only want to visualise e.g. star forming particles. This boolean
        mask is applied just before visualisation.

    rotation_matrix : np.array, optional
        Rotation matrix (3x3) that describes the rotation of the box around
        ``rotation_center``. In the default case, this provides a projection
        along the z axis.

    rotation_center : np.array, optional
        Center of the rotation. If you are trying to rotate around a galaxy, this
        should be the most bound particle.

    parallel : bool, optional
        Defaults to ``False``, whether or not to create the image in parallel.
        The parallel version of this function uses significantly more memory.

    backend : str, optional
        Backend to use. See documentation for details. Defaults to 'fast'.

    periodic : bool, optional
        Account for periodic boundary conditions for the simulation box?
        Defaults to ``True``.

    kernel : str, optional
        SPH kernel used to smooth the particles: one of ``"wendland_C2"``,
        ``"cubic_spline"``, ``"quartic_spline"``, ``"quintic_spline"``,
        ``"wendland_C4"`` or ``"wendland_C6"`` (see
        :mod:`swiftsimio.visualisation.kernels`), or SWIFT's own name for one
        (e.g. ``"Cubic spline (M4)"``). Defaults to ``None``, which uses the
        kernel the simulation was run with, as recorded in
        ``data.metadata.hydro_scheme["Kernel function"]``, falling back to
        ``"wendland_C2"`` with a warning if the snapshot does not record a
        supported kernel. Ignored by the
        ``"histogram"`` backend. The ``"gpu"`` backend only supports
        ``"wendland_C2"``: it uses it instead of the snapshot's kernel (with a
        warning) and raises a ``ValueError`` if another kernel is requested.

    **kwargs : dict[str, Any]
        Additional keyword arguments passed through to the backend function,
        for example ``ntarget`` and ``nlevels`` for ``backend="nested"``. See
        :doc:`/visualisation/nested_backend` and the backend documentation for details.

    Returns
    -------
    cosmo_array
        Projected image with units of project / length^2, of size ``res`` x ``res``.
        Comoving if ``project`` data are comoving, else physical.

    Notes
    -----
    + Particles outside of this range are still considered if their smoothing
      lengths overlap with the range.

    + The returned array has x as the first component and y as the second component,
      which is the opposite to what ``imshow`` requires. You should transpose the
      array if you want it to be visualised the 'right way up'. Also use
      `origin="lower"` with `imshow`.
    """
    m = _get_projection_field(data, project)
    region_info = _get_region_info(data, region, periodic=periodic)
    hsml = backends_get_hsml["sph" if backend != "histogram" else "histogram"](data)
    x, y, z = _get_rotated_and_wrapped_coordinates(
        data, rotation_matrix, rotation_center, periodic
    )
    mask = mask if mask is not None else np.s_[...]
    if region_info["region_includes_z"]:
        if periodic:
            if region_info["z_range"] > data.metadata.boxsize[2]:
                raise ValueError(
                    "Projection depth of more than the box depth is not supported."
                )
            if (region_info["z_max"] % data.metadata.boxsize[2]) <= (
                region_info["z_min"] % data.metadata.boxsize[2]
            ):
                z_mask = np.logical_or(
                    z <= region_info["z_max"] % data.metadata.boxsize[2],
                    z >= region_info["z_min"] % data.metadata.boxsize[2],
                )
            else:
                z_mask = np.logical_and(
                    z <= region_info["z_max"] % data.metadata.boxsize[2],
                    z >= region_info["z_min"] % data.metadata.boxsize[2],
                )
        else:
            z_mask = np.logical_and(
                z <= region_info["z_max"], z >= region_info["z_min"]
            )
        mask = np.logical_and(mask, z_mask).astype(bool)

    normed_x = (x[mask] - region_info["x_min"]) / region_info["max_range"]
    normed_y = (y[mask] - region_info["y_min"]) / region_info["max_range"]
    if periodic:
        # place everything in the region inside [0, 1], the backend will tile as needed
        normed_x %= region_info["periodic_box_x"]
        normed_y %= region_info["periodic_box_y"]
    backend_kwargs = dict(
        x=normed_x,
        y=normed_y,
        m=m[mask],
        h=(hsml[mask] / region_info["max_range"]) if hsml is not None else None,
        res=resolution,
        box_x=region_info["periodic_box_x"],
        box_y=region_info["periodic_box_y"],
    )
    norm = region_info["x_range"] * region_info["y_range"]
    backend_func = (backends_parallel if parallel else backends)[backend]
    if backend != "histogram":
        if kernel is None:
            kernel = kernel_from_metadata(data.metadata)
            if backend == "gpu" and get_kernel_id(kernel) != 0:
                warnings.warn(
                    f"The gpu backend only supports the {kernel_names[0]} kernel; "
                    f"using it instead of the snapshot's {kernel} kernel.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                kernel = kernel_names[0]
        backend_func = specialise_for_kernel(backend_func, kernel)
    image = backend_strip_and_restore_cosmo_and_units(backend_func, norm=norm)(
        **backend_kwargs, **kwargs
    )

    # determine the effective number of pixels for each dimension
    xres = int(
        np.ceil(resolution * (region_info["x_range"] / region_info["max_range"]))
    )
    yres = int(
        np.ceil(resolution * (region_info["y_range"] / region_info["max_range"]))
    )

    # trim the image to remove empty pixels
    return image[:xres, :yres]


def project_gas(
    data: SWIFTDataset,
    resolution: int,
    project: str | None = "masses",
    region: cosmo_array | None = None,
    mask: np.ndarray | None = None,
    rotation_center: cosmo_array | None = None,
    rotation_matrix: np.ndarray | None = None,
    parallel: bool = False,
    backend: str = "fast",
    periodic: bool = True,
    kernel: str | None = None,
    **kwargs: dict[str, Any],
) -> cosmo_array:
    r"""
    Create a 2D projection of a gas particle-carried field onto a 2D grid.

    Create a 2D projection of a SWIFT dataset, projected by the "project"
    variable (e.g. if project is Temperature, we return: \bar{T} = \sum_j T_j
    W_{ij}).

    Default projection variable is mass. If it is None, then we don't
    weight with anything, providing a number density image.

    Parameters
    ----------
    data : SWIFTDataset
        The SWIFT dataset that you wish to visualise (get this from ``load``).

    resolution : int
        The resolution of the image. All images returned are square, ``res``
        by ``res``, pixel grids.

    project : str, optional
        Variable to project to get the weighted density of. By default, this
        is mass. If you would like to mass-weight any other variable, you can
        always create it as ``data.gas.my_variable = data.gas.other_variable
        * data.gas.masses``. The result is comoving if this is comoving, else
        it is physical.

    region : cosmo_array, optional
        Region, determines where the image will be created (this corresponds
        to the left and right-hand edges, and top and bottom edges) if it is
        not None. It should have a length of four or six, and take the form:
        ``[x_min, x_max, y_min, y_max, {z_min, z_max}]``.

    mask : np.array, optional
        Allows only a sub-set of the particles in data to be visualised. Useful
        in cases where you have read data out of a ``velociraptor`` catalogue,
        or if you only want to visualise e.g. star forming particles. This boolean
        mask is applied just before visualisation.

    rotation_center : np.array, optional
        Center of the rotation. If you are trying to rotate around a galaxy, this
        should be the most bound particle.

    rotation_matrix : np.array, optional
        Rotation matrix (3x3) that describes the rotation of the box around
        ``rotation_center``. In the default case, this provides a projection
        along the z axis.

    parallel : bool, optional
        Defaults to ``False``, whether or not to create the image in parallel.
        The parallel version of this function uses significantly more memory.

    backend : str, optional
        Backend to use. See documentation for details. Defaults to 'fast'.

    periodic : bool, optional
        Account for periodic boundary conditions for the simulation box?
        Defaults to ``True``.

    kernel : str, optional
        SPH kernel used to smooth the particles: one of ``"wendland_C2"``,
        ``"cubic_spline"``, ``"quartic_spline"``, ``"quintic_spline"``,
        ``"wendland_C4"`` or ``"wendland_C6"`` (see
        :mod:`swiftsimio.visualisation.kernels`), or SWIFT's own name for one
        (e.g. ``"Cubic spline (M4)"``). Defaults to ``None``, which uses the
        kernel the simulation was run with, as recorded in
        ``data.metadata.hydro_scheme["Kernel function"]``, falling back to
        ``"wendland_C2"`` with a warning if the snapshot does not record a
        supported kernel. Ignored by the
        ``"histogram"`` backend. The ``"gpu"`` backend only supports
        ``"wendland_C2"``: it uses it instead of the snapshot's kernel (with a
        warning) and raises a ``ValueError`` if another kernel is requested.

    **kwargs : dict[str, Any]
        Additional keyword arguments passed through to the backend function,
        for example ``ntarget`` and ``nlevels`` for ``backend="nested"``. See
        :doc:`/visualisation/nested_backend` and the backend documentation for details.

    Returns
    -------
    cosmo_array
        Projected image with units of project / length^2, of size ``res`` x ``res``.
        Comoving if ``project`` data are comoving, else physical.

    Notes
    -----
    + Particles outside of this range are still considered if their smoothing
      lengths overlap with the range.

    + The returned array has x as the first component and y as the second component,
      which is the opposite to what ``imshow`` requires. You should transpose the
      array if you want it to be visualised the 'right way up'. Also use
      `origin="lower"` with `imshow`.
    """
    return project_pixel_grid(
        data=data.gas,
        resolution=resolution,
        project=project,
        mask=mask,
        parallel=parallel,
        region=region,
        rotation_matrix=rotation_matrix,
        rotation_center=rotation_center,
        backend=backend,
        periodic=periodic,
        kernel=kernel,
        **kwargs,
    )
