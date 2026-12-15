"""
Nested multi-resolution volume render backend for SPH data.

Particles whose smoothing kernels span many voxels at the target resolution
are scattered onto successively coarser sub-grids and then interpolated back to
the target resolution, conserving their mass.  This bounds the per-particle work
regardless of smoothing length, giving large speedups for simulations with
wide kernel-size distributions (e.g. zoom-in runs or IGM particles).

Notes
-----
Algorithm:

1. For each particle compute how many finest-grid cells its compact-support
   kernel spans::

       support_cells = kernel_gamma * h * res

2. Assign particle to level ``L`` where::

       L = clip(ceil(log2(support_cells / ntarget)), 0, nlevels)

   Level 0 is the finest grid (``res``); each further level has half the
   cells of the one before, rounded up.  At their assigned level every kernel has a support
   radius of at most ``ntarget`` cells, bounding the number of voxels visited
   per particle.

3. Scatter each level's particles onto their coarse grid.

4. Collapse the hierarchy coarse-to-fine: interpolate each coarse grid onto
   the next finer grid and accumulate it there.

5. Return the finest grid.

The algorithm follows a novel Sparse Multi-Scale Grid algorithm
(as described in Benitez-Llambay 2025, doi:10.3847/2515-5172/addab2)
to place particles on a grid using an Adaptive Mesh Refinement (AMR)
approach.

Any resolution can be used. Between two levels, the mass of each coarse cell
is spread over a tent one coarse cell wide on either side of its centre and
averaged over the fine cells, which works for any pair of grid sizes, keeps the
mass of every coarse cell and never creates negative values. For levels that
differ by exactly a factor of two this is trilinear interpolation.
"""

from math import ceil, floor, sqrt

import numpy as np
from numpy.typing import NDArray

from numba import get_num_threads, njit, prange

from swiftsimio.visualisation.nested_grids import (
    assign_levels,
    prepare_particle_arrays,
    validate_hierarchy,
)
from swiftsimio.visualisation.slice_backends.sph import (
    kernel_gamma,
    kernel_constant,
)


@njit(
    fastmath=True,
    cache=True,
    nogil=True,
    boundscheck=False,
    error_model="numpy",
    inline="always",
)
def _deposit_particle_flat(
    destination: NDArray[np.float32],
    level_offset: int,
    level_res: int,
    level_plane: int,
    x_pos: np.float64,
    y_pos: np.float64,
    z_pos: np.float64,
    mass_icv: np.float32,
    weighted_prefactor: np.float32,
    radius_cells_64: np.float64,
    level: int,
    bounds_min: NDArray[np.int32],
    bounds_max: NDArray[np.int32],
) -> None:
    """
    Deposit one particle onto the flat destination array at the given level.

    The destination is a flat (1-D) view shared across all levels; ``level_offset``
    locates the start of this level's sub-array.  Bounds arrays track the
    bounding box of occupied coarse cells so that the collapse step only
    visits cells that were actually written.

    All particle-invariant quantities (``weighted_prefactor``, ``radius_cells_64``,
    ``mass_icv``) are pre-computed by the caller before the periodic-image loop.
    Kernel distances are evaluated in cell-space coordinates so that the inner-loop
    increment is exactly ``1.0`` and the z-loop runs without a branch.

    Parameters
    ----------
    destination : np.ndarray[float32]
        Flat output array (finest or coarse, depending on level).
    level_offset : int64
        Index of the first cell belonging to this level in ``destination``.
    level_res : int32
        Number of cells along one axis at this level.
    level_plane : int32
        ``level_res**2`` — x-plane stride in the flat array.
    x_pos : float64
        Particle x coordinate in [0, 1].
    y_pos : float64
        Particle y coordinate in [0, 1].
    z_pos : float64
        Particle z coordinate in [0, 1].
    mass_icv : float32
        ``mass * level_res**3`` — used by the sub-pixel deposit path.
    weighted_prefactor : float32
        ``mass * (21 / 2 / np.pi) * H**-3``, where ``H = kernel_gamma * hsml`` is
        the kernel support radius — kernel amplitude folded into one scalar.
    radius_cells_64 : float64
        ``kernel_gamma * hsml * level_res`` — kernel radius in cell units, kept
        in float64 for accurate bounding-box derivation.
    level : int32
        Hierarchy level of this particle.
    bounds_min : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box minimum cell indices (updated in-place).
    bounds_max : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box maximum cell indices (updated in-place).
    """
    # Positions scaled to cell-index space; float64 for accurate index derivation.
    scaled_x_64 = np.float64(level_res) * x_pos
    scaled_y_64 = np.float64(level_res) * y_pos
    scaled_z_64 = np.float64(level_res) * z_pos

    radius_cells_f32 = np.float32(radius_cells_64)
    maximal_index = level_res - 1

    # Sub-pixel fast path: kernel radius below half a cell diagonal (sqrt(3)/2),
    # matching the scatter backend. Deposit the full particle weight into the
    # containing cell to preserve mass.
    if radius_cells_f32 < np.float32(0.8660254037844386):
        px = np.int32(floor(scaled_x_64))
        py = np.int32(floor(scaled_y_64))
        pz = np.int32(floor(scaled_z_64))
        if (
            0 <= px <= maximal_index
            and 0 <= py <= maximal_index
            and 0 <= pz <= maximal_index
        ):
            flat_cell = level_offset + (px * level_res + py) * level_res + pz
            destination[flat_cell] += mass_icv
            if level != 0:
                if px < bounds_min[level, 0]:
                    bounds_min[level, 0] = px
                if py < bounds_min[level, 1]:
                    bounds_min[level, 1] = py
                if pz < bounds_min[level, 2]:
                    bounds_min[level, 2] = pz
                if px > bounds_max[level, 0]:
                    bounds_max[level, 0] = px
                if py > bounds_max[level, 1]:
                    bounds_max[level, 1] = py
                if pz > bounds_max[level, 2]:
                    bounds_max[level, 2] = pz
        return

    # Exact kernel bounding box in cell space.  Cell i has its centre at
    # i + 0.5; we include cells where that centre falls strictly inside the
    # kernel compact support.  Float64 avoids the asymmetric rounding produced
    # by the previous (particle_cell ± cells_spanned) approach.
    x_start = np.int32(floor(scaled_x_64 - radius_cells_64 - 0.5)) + 1
    x_stop = np.int32(ceil(scaled_x_64 + radius_cells_64 - 0.5))
    if x_start < 0:
        x_start = 0
    if x_stop > level_res:
        x_stop = level_res

    y_start = np.int32(floor(scaled_y_64 - radius_cells_64 - 0.5)) + 1
    y_stop = np.int32(ceil(scaled_y_64 + radius_cells_64 - 0.5))
    if y_start < 0:
        y_start = 0
    if y_stop > level_res:
        y_stop = level_res

    z_start = np.int32(floor(scaled_z_64 - radius_cells_64 - 0.5)) + 1
    z_stop = np.int32(ceil(scaled_z_64 + radius_cells_64 - 0.5))
    if z_start < 0:
        z_start = 0
    if z_stop > level_res:
        z_stop = level_res

    if x_start >= x_stop or y_start >= y_stop or z_start >= z_stop:
        return

    if level != 0:
        if x_start < bounds_min[level, 0]:
            bounds_min[level, 0] = x_start
        if y_start < bounds_min[level, 1]:
            bounds_min[level, 1] = y_start
        if z_start < bounds_min[level, 2]:
            bounds_min[level, 2] = z_start
        if x_stop - 1 > bounds_max[level, 0]:
            bounds_max[level, 0] = x_stop - 1
        if y_stop - 1 > bounds_max[level, 1]:
            bounds_max[level, 1] = y_stop - 1
        if z_stop - 1 > bounds_max[level, 2]:
            bounds_max[level, 2] = z_stop - 1

    # float32 particle positions for kernel arithmetic; inner-loop distances
    # accumulate by exactly 1.0 rather than pixel_width, removing that multiply.
    scaled_x_f32 = np.float32(scaled_x_64)
    scaled_y_f32 = np.float32(scaled_y_64)
    scaled_z_f32 = np.float32(scaled_z_64)
    radius_cells_2_64 = radius_cells_64 * radius_cells_64
    inverse_radius_cells = np.float32(1.0) / radius_cells_f32

    # Single-cell fast path: evaluate the kernel once, no loop overhead. The
    # bounding box only guarantees the cell centre is within the support along
    # each axis separately, so check the full distance: outside the support the
    # kernel is zero (the polynomial alone would turn positive again).
    if x_stop - x_start == 1 and y_stop - y_start == 1 and z_stop - z_start == 1:
        dx = np.float32(x_start) + np.float32(0.5) - scaled_x_f32
        dy = np.float32(y_start) + np.float32(0.5) - scaled_y_f32
        dz = np.float32(z_start) + np.float32(0.5) - scaled_z_f32
        ratio = sqrt(dx * dx + dy * dy + dz * dz) * inverse_radius_cells
        if ratio < np.float32(1.0):
            one_minus_ratio = np.float32(1.0) - ratio
            one_minus_ratio_2 = one_minus_ratio * one_minus_ratio
            flat_cell = (
                level_offset + (x_start * level_res + y_start) * level_res + z_start
            )
            destination[flat_cell] += (
                weighted_prefactor
                * one_minus_ratio_2
                * one_minus_ratio_2
                * (np.float32(1.0) + np.float32(4.0) * ratio)
            )
        return

    # General kernel loop in cell-space coordinates.
    # Float64 is used only for per-strip analytic bound derivation; the kernel
    # arithmetic stays in float32.  The innermost z-loop is branch-free because
    # tight_z bounds already exclude cells outside the kernel support.
    # Wendland-C2: W(r,H) = (21/2π) H⁻³ (1 - r/H)⁴ (1 + 4r/H)
    dx_64 = np.float64(x_start) + 0.5 - scaled_x_64
    dx = np.float32(dx_64)
    for cell_x in range(x_start, x_stop):
        dx_2 = dx * dx

        # Tight y-strip: analytic bound given the current x-distance.
        rem_x_sq = radius_cells_2_64 - dx_64 * dx_64
        if rem_x_sq < 0.0:
            rem_x_sq = 0.0
        rem_x_64 = sqrt(rem_x_sq)
        tight_y_start = np.int32(floor(scaled_y_64 - rem_x_64 - 0.5)) + 1
        tight_y_stop = np.int32(ceil(scaled_y_64 + rem_x_64 - 0.5))
        if tight_y_start < y_start:
            tight_y_start = y_start
        if tight_y_stop > y_stop:
            tight_y_stop = y_stop

        if tight_y_start < tight_y_stop:
            x_base = level_offset + cell_x * level_plane
            dy_64 = np.float64(tight_y_start) + 0.5 - scaled_y_64
            dy = np.float32(dy_64)

            for cell_y in range(tight_y_start, tight_y_stop):
                dx_dy_2 = dx_2 + dy * dy

                # Tight z-pencil: analytic bound given current x- and y-distances.
                rem_xy_sq = radius_cells_2_64 - dx_64 * dx_64 - dy_64 * dy_64
                if rem_xy_sq < 0.0:
                    rem_xy_sq = 0.0
                rem_xy_64 = sqrt(rem_xy_sq)
                tight_z_start = np.int32(floor(scaled_z_64 - rem_xy_64 - 0.5)) + 1
                tight_z_stop = np.int32(ceil(scaled_z_64 + rem_xy_64 - 0.5))
                if tight_z_start < z_start:
                    tight_z_start = z_start
                if tight_z_stop > z_stop:
                    tight_z_stop = z_stop

                if tight_z_start < tight_z_stop:
                    flat_cell = x_base + cell_y * level_res + tight_z_start
                    dz = np.float32(tight_z_start) + np.float32(0.5) - scaled_z_f32

                    for cell_z in range(tight_z_start, tight_z_stop):
                        radius_2 = dx_dy_2 + dz * dz
                        ratio = sqrt(radius_2) * inverse_radius_cells
                        one_minus_ratio = np.float32(1.0) - ratio
                        one_minus_ratio_2 = one_minus_ratio * one_minus_ratio
                        destination[flat_cell] += (
                            weighted_prefactor
                            * one_minus_ratio_2
                            * one_minus_ratio_2
                            * (np.float32(1.0) + np.float32(4.0) * ratio)
                        )
                        flat_cell += 1
                        dz += np.float32(1.0)
                dy_64 += 1.0
                dy += np.float32(1.0)
        dx_64 += 1.0
        dx += np.float32(1.0)


@njit(fastmath=True, cache=True, nogil=True, boundscheck=False, error_model="numpy")
def _scatter_particles(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    level_index: NDArray[np.int8],
    level_offsets: NDArray[np.int64],
    level_resolutions: NDArray[np.int32],
    finest: NDArray[np.float32],
    coarse: NDArray[np.float32],
    box_x: np.float64,
    box_y: np.float64,
    box_z: np.float64,
    bounds_min: NDArray[np.int32],
    bounds_max: NDArray[np.int32],
) -> None:
    """
    Scatter all particles onto their assigned hierarchy levels.

    Iterates once over all particles, dispatching each to either the finest
    grid (level 0) or the shared coarse flat-array (levels 1+).

    Periodic wrapping is handled by depositing each particle once per image
    whose kernel support overlaps [0, 1].  When a box dimension is 0.0 the
    shift range collapses to a single image, so both periodic and
    non-periodic cases are handled by the same loop.  Per-particle image
    ranges are computed analytically so interior particles (whose kernels do
    not reach any periodic boundary) make only one call to
    ``_deposit_particle_flat``, saving the overhead of 26 no-op calls.

    Parameters
    ----------
    x : np.ndarray[float64]
        Particle x-positions in [0, 1].
    y : np.ndarray[float64]
        Particle y-positions in [0, 1].
    z : np.ndarray[float64]
        Particle z-positions in [0, 1].
    m : np.ndarray[float32]
        Particle masses or weights.
    h : np.ndarray[float32]
        Particle smoothing lengths.
    level_index : np.ndarray[int8]
        Pre-assigned hierarchy level per particle; -1 = skip.
    level_offsets : np.ndarray[int64]
        Flat-array start index of each level.
    level_resolutions : np.ndarray[int32]
        Cell count per axis at each level.
    finest : np.ndarray[float32]
        Flat level-0 accumulator of size ``res**3``.
    coarse : np.ndarray[float32]
        Flat accumulator for levels 1+ (total coarse cells).
    box_x : float64
        Box size in x; 0.0 means no wrapping in x.
    box_y : float64
        Box size in y; 0.0 means no wrapping in y.
    box_z : float64
        Box size in z; 0.0 means no wrapping in z.
    bounds_min : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box minimum (updated in-place).
    bounds_max : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box maximum (updated in-place).
    """
    finest_cells = finest.size

    # Global shift bounds: the widest range any particle could need.
    # Per-particle ranges are derived analytically below and clipped to these.
    xshift_min = np.int32(0) if box_x == 0.0 else np.int32(-1)
    yshift_min = np.int32(0) if box_y == 0.0 else np.int32(-1)
    zshift_min = np.int32(0) if box_z == 0.0 else np.int32(-1)
    xshift_max = np.int32(1) if box_x == 0.0 else np.int32(ceil(1.0 / box_x) + 1)
    yshift_max = np.int32(1) if box_y == 0.0 else np.int32(ceil(1.0 / box_y) + 1)
    zshift_max = np.int32(1) if box_z == 0.0 else np.int32(ceil(1.0 / box_z) + 1)

    for particle in range(h.size):
        level = np.int32(level_index[particle])
        if level < 0:
            continue

        mass = m[particle]
        hsml = h[particle]
        if level == 0:
            destination = finest
            level_offset = np.int64(0)
        else:
            destination = coarse
            level_offset = level_offsets[level] - finest_cells

        level_res = level_resolutions[level]
        level_plane_p = level_res * level_res
        original_x = x[particle]
        original_y = y[particle]
        original_z = z[particle]

        # Compute all per-particle constants once, outside the periodic image loop.
        kernel_width = np.float32(kernel_gamma) * hsml
        inverse_kernel_width = np.float32(1.0) / kernel_width
        weighted_prefactor = (
            mass
            * np.float32(kernel_constant)
            * inverse_kernel_width
            * inverse_kernel_width
            * inverse_kernel_width
        )
        float_res = np.float32(level_res)
        mass_icv = mass * float_res * float_res * float_res
        kernel_width_64 = np.float64(kernel_width)
        radius_cells_64 = kernel_width_64 * np.float64(level_res)

        # Per-particle image range: only shifts whose kernel overlaps [0, 1].
        # For an interior particle this collapses to a single image (shift = 0).
        if box_x != 0.0:
            local_x_min = np.int32(ceil((-kernel_width_64 - original_x) / box_x))
            local_x_max = (
                np.int32(floor((1.0 + kernel_width_64 - original_x) / box_x)) + 1
            )
            if local_x_min < xshift_min:
                local_x_min = xshift_min
            if local_x_max > xshift_max:
                local_x_max = xshift_max
        else:
            local_x_min = np.int32(0)
            local_x_max = np.int32(1)

        if box_y != 0.0:
            local_y_min = np.int32(ceil((-kernel_width_64 - original_y) / box_y))
            local_y_max = (
                np.int32(floor((1.0 + kernel_width_64 - original_y) / box_y)) + 1
            )
            if local_y_min < yshift_min:
                local_y_min = yshift_min
            if local_y_max > yshift_max:
                local_y_max = yshift_max
        else:
            local_y_min = np.int32(0)
            local_y_max = np.int32(1)

        if box_z != 0.0:
            local_z_min = np.int32(ceil((-kernel_width_64 - original_z) / box_z))
            local_z_max = (
                np.int32(floor((1.0 + kernel_width_64 - original_z) / box_z)) + 1
            )
            if local_z_min < zshift_min:
                local_z_min = zshift_min
            if local_z_max > zshift_max:
                local_z_max = zshift_max
        else:
            local_z_min = np.int32(0)
            local_z_max = np.int32(1)

        for xshift in range(local_x_min, local_x_max):
            x_pos = original_x + xshift * box_x
            for yshift in range(local_y_min, local_y_max):
                y_pos = original_y + yshift * box_y
                for zshift in range(local_z_min, local_z_max):
                    _deposit_particle_flat(
                        destination,
                        level_offset,
                        level_res,
                        level_plane_p,
                        x_pos,
                        y_pos,
                        original_z + zshift * box_z,
                        mass_icv,
                        weighted_prefactor,
                        radius_cells_64,
                        level,
                        bounds_min,
                        bounds_max,
                    )


@njit(cache=True, fastmath=True, nogil=True)
def _tent_integral(t: float) -> float:
    """
    Integrate a unit tent ``max(0, 1 - |s|)`` from ``s = -1`` to ``s = t``.

    Parameters
    ----------
    t : float
        Upper limit of the integral.

    Returns
    -------
    float
        The integral, between 0 and 1.
    """
    if t <= -1.0:
        return 0.0
    if t <= 0.0:
        return 0.5 * (t + 1.0) ** 2
    if t <= 1.0:
        return 1.0 - 0.5 * (1.0 - t) ** 2
    return 1.0


@njit(cache=True, fastmath=True, nogil=True)
def _remap_table(coarse_res: int, fine_res: int) -> tuple:
    """
    Tabulate the weights that remap a coarse 1D grid onto a finer one.

    Both grids cover [0, 1]. The mass of each coarse cell is spread over a tent
    one coarse cell wide on either side of its centre, reflected at the edges of
    the grid, and each fine cell takes the average of the tents over its extent.
    Each coarse cell therefore keeps its mass, and no weight is negative. When
    the fine grid has exactly twice as many cells, the weights are 3/4 and 1/4,
    as in trilinear interpolation.

    Parameters
    ----------
    coarse_res : int
        Number of coarse cells.
    fine_res : int
        Number of fine cells, at least ``coarse_res``.

    Returns
    -------
    index : np.ndarray[int32, shape=(fine_res, 4)]
        The coarse cells that contribute to each fine cell.
    weight : np.ndarray[float32, shape=(fine_res, 4)]
        Their weights: a fine cell's value is the weighted sum of these coarse
        values.
    """
    index = np.zeros((fine_res, 4), dtype=np.int32)
    weight = np.zeros((fine_res, 4), dtype=np.float32)
    for fine in range(fine_res):
        # Work in units of coarse cells: the fine cell is [left, right]
        left = fine * coarse_res / fine_res
        right = (fine + 1) * coarse_res / fine_res
        first = int(left) - 1
        for k in range(4):
            coarse = min(max(first + k, 0), coarse_res - 1)
            index[fine, k] = coarse
            if first + k != coarse:
                # Beyond the edge of the grid: covered by the reflections below
                continue
            total = 0.0
            # The tent and its reflections in both edges of the grid
            for centre in (
                coarse + 0.5,
                -(coarse + 0.5),
                2 * coarse_res - coarse - 0.5,
            ):
                total += _tent_integral(right - centre) - _tent_integral(left - centre)
            weight[fine, k] = total / (right - left)
    return index, weight


@njit(cache=True, fastmath=True, nogil=True)
def _remap_value(
    line: NDArray[np.float32],
    line_start: int,
    index: NDArray[np.int32],
    weight: NDArray[np.float32],
    fine: int,
) -> np.float32:
    """
    Compute the value of one fine cell from a line of coarse cells.

    Parameters
    ----------
    line : np.ndarray[float32]
        Values of the coarse cells ``line_start`` to ``line_start + line.size - 1``.
        Cells outside this range are zero.
    line_start : int
        Coarse index of ``line[0]``.
    index : np.ndarray[int32]
        Contributing coarse cells, from :func:`_remap_table`.
    weight : np.ndarray[float32]
        Their weights, from :func:`_remap_table`.
    fine : int
        The fine cell.

    Returns
    -------
    np.float32
        The value of the fine cell.
    """
    total = np.float32(0.0)
    for k in range(4):
        position = index[fine, k] - line_start
        if weight[fine, k] != 0.0 and 0 <= position < line.size:
            total += weight[fine, k] * line[position]
    return total


@njit(cache=True, fastmath=True, nogil=True)
def _fine_range(
    index: NDArray[np.int32], weight: NDArray[np.float32], first: int, last: int
) -> tuple:
    """
    Find the fine cells that the coarse cells ``first`` to ``last`` contribute to.

    Parameters
    ----------
    index : np.ndarray[int32]
        Contributing coarse cells, from :func:`_remap_table`.
    weight : np.ndarray[float32]
        Their weights, from :func:`_remap_table`.
    first : int
        First coarse cell.
    last : int
        Last coarse cell.

    Returns
    -------
    start : int
        First fine cell.
    stop : int
        One past the last fine cell.
    """
    start = index.shape[0]
    stop = 0
    for fine in range(index.shape[0]):
        for k in range(4):
            if weight[fine, k] != 0.0 and first <= index[fine, k] <= last:
                start = min(start, fine)
                stop = max(stop, fine + 1)
    return start, stop


@njit(fastmath=True, cache=True, nogil=True, boundscheck=False, error_model="numpy")
def _collapse_serial_flat(
    finest: NDArray[np.float32],
    coarse: NDArray[np.float32],
    level_offsets: NDArray[np.int64],
    level_resolutions: NDArray[np.int32],
    nlevels: np.int32,
    bounds_min: NDArray[np.int32],
    bounds_max: NDArray[np.int32],
) -> None:
    """
    Remap each coarse level onto the next finer one and add it there.

    Works coarse-to-fine (highest level first) so each remapped contribution
    is ready before it is needed by the next collapse step.  Only the
    bounding box of occupied coarse cells is visited, keeping the work
    proportional to the number of particles rather than the grid volume.

    The remap (see :func:`_remap_table`) is applied along x, then y, then z, one
    fine x-plane at a time, so it works for any pair of grid sizes. It keeps the
    mass of every coarse cell, never creates negative values, and for grids that
    differ by exactly a factor of two it is trilinear interpolation.

    Parameters
    ----------
    finest : np.ndarray[float32]
        Flat level-0 accumulator (modified in-place).
    coarse : np.ndarray[float32]
        Flat accumulator for levels 1+ (read and modified in-place).
    level_offsets : np.ndarray[int64]
        Start index of each level in the flat arrays.
    level_resolutions : np.ndarray[int32]
        Cell count per axis at each level.
    nlevels : int
        Deepest occupied level (collapse stops here).
    bounds_min : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box minimum populated during scatter.
    bounds_max : np.ndarray[int32, shape=(nlevels+1, 3)]
        Per-level bounding-box maximum populated during scatter.
    """
    finest_cells = finest.size

    for level in range(nlevels, 0, -1):
        # Skip levels that received no particles (bounds_max stays at -1).
        if bounds_max[level, 0] < 0:
            continue

        coarse_res = level_resolutions[level]
        fine_res = level_resolutions[level - 1]
        start = level_offsets[level] - finest_cells
        source = coarse[start : start + coarse_res**3].reshape(
            (coarse_res, coarse_res, coarse_res)
        )
        if level == 1:
            destination = finest.reshape((fine_res, fine_res, fine_res))
        else:
            start = level_offsets[level - 1] - finest_cells
            destination = coarse[start : start + fine_res**3].reshape(
                (fine_res, fine_res, fine_res)
            )

        index, weight = _remap_table(coarse_res, fine_res)
        x0, y0, z0 = bounds_min[level, 0], bounds_min[level, 1], bounds_min[level, 2]
        x1, y1, z1 = bounds_max[level, 0], bounds_max[level, 1], bounds_max[level, 2]
        fine_x_start, fine_x_stop = _fine_range(index, weight, x0, x1)
        fine_y_start, fine_y_stop = _fine_range(index, weight, y0, y1)
        fine_z_start, fine_z_stop = _fine_range(index, weight, z0, z1)

        # Coarse cells outside the occupied box are zero, so the remap of a
        # fine x-plane only needs the box in y and z.
        plane = np.empty((y1 - y0 + 1, z1 - z0 + 1), dtype=np.float32)
        row = np.empty(z1 - z0 + 1, dtype=np.float32)
        for fine_x in range(fine_x_start, fine_x_stop):
            for coarse_y in range(y0, y1 + 1):
                for coarse_z in range(z0, z1 + 1):
                    plane[coarse_y - y0, coarse_z - z0] = _remap_value(
                        source[x0 : x1 + 1, coarse_y, coarse_z],
                        x0,
                        index,
                        weight,
                        fine_x,
                    )
            for fine_y in range(fine_y_start, fine_y_stop):
                for coarse_z in range(z0, z1 + 1):
                    row[coarse_z - z0] = _remap_value(
                        plane[:, coarse_z - z0],
                        y0,
                        index,
                        weight,
                        fine_y,
                    )
                for fine_z in range(fine_z_start, fine_z_stop):
                    destination[fine_x, fine_y, fine_z] += _remap_value(
                        row, z0, index, weight, fine_z
                    )

        # Bounds are only consumed by the next collapse. Level zero is final.
        if level > 1:
            bounds_min[level - 1, 0] = min(bounds_min[level - 1, 0], fine_x_start)
            bounds_min[level - 1, 1] = min(bounds_min[level - 1, 1], fine_y_start)
            bounds_min[level - 1, 2] = min(bounds_min[level - 1, 2], fine_z_start)
            bounds_max[level - 1, 0] = max(bounds_max[level - 1, 0], fine_x_stop - 1)
            bounds_max[level - 1, 1] = max(bounds_max[level - 1, 1], fine_y_stop - 1)
            bounds_max[level - 1, 2] = max(bounds_max[level - 1, 2], fine_z_stop - 1)


@njit(cache=True, fastmath=True, nogil=True)
def _build_hierarchy_layout(res: int, nlevels: int) -> tuple:
    """
    Build flattened hierarchy metadata.

    Computes the per-level resolution and flat-array offsets used by the scatter
    and collapse kernels.  Level 0 is the finest grid, with resolution ``res``,
    and each further level has half the cells of the one before, rounded up, so
    ``res`` can be any positive integer.

    Parameters
    ----------
    res : int
        Finest-grid resolution (cells per axis).
    nlevels : int
        Number of coarsening levels.

    Returns
    -------
    level_offsets : np.ndarray[int64, shape=(nlevels+1,)]
        Cumulative flat-array start index for each level.
    level_resolutions : np.ndarray[int32, shape=(nlevels+1,)]
        Cell count per axis at each level.
    total_cells : int
        Total number of cells across all levels.
    """
    level_resolutions = np.empty(nlevels + 1, dtype=np.int32)
    level_offsets = np.empty(nlevels + 1, dtype=np.int64)
    total_cells = 0

    level_res = res
    for level in range(nlevels + 1):
        if level > 0:
            # Each level has half the cells of the next finer one, rounded up
            level_res = (level_res + 1) // 2
        level_resolutions[level] = level_res
        level_offsets[level] = total_cells
        total_cells += level_res * level_res * level_res

    return level_offsets, level_resolutions, total_cells


# ---------------------------------------------------------------------------
# Parallel scatter: split particles across the active Numba threads, run the
# full serial nested pipeline per chunk via prange, accumulate into a shared
# output grid.
# ---------------------------------------------------------------------------


@njit(fastmath=True, cache=True, nogil=True, boundscheck=False, error_model="numpy")
def _scatter_serial_chunk(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    box_x: np.float64,
    box_y: np.float64,
    box_z: np.float64,
    ntarget: int,
    nlevels: int,
) -> np.ndarray:
    """
    Run the complete serial nested scatter pipeline on one particle chunk.

    JIT-callable wrapper around the full assign → scatter → collapse pipeline,
    designed to be invoked from ``prange`` inside the parallel kernel and as
    the single-thread entry point from the public API.  Each call builds its
    own private hierarchy and accumulates into a private finest grid.

    Parameters
    ----------
    x : np.ndarray[float64]
        Particle x-positions for this chunk, in [0, 1].
    y : np.ndarray[float64]
        Particle y-positions for this chunk, in [0, 1].
    z : np.ndarray[float64]
        Particle z-positions for this chunk, in [0, 1].
    m : np.ndarray[float32]
        Particle masses or weights for this chunk.
    h : np.ndarray[float32]
        Smoothing lengths for this chunk.
    res : int
        Finest-grid resolution (cells per axis).
    box_x : float64
        Periodic box size in x; 0.0 disables wrapping on that axis.
    box_y : float64
        Periodic box size in y; 0.0 disables wrapping on that axis.
    box_z : float64
        Periodic box size in z; 0.0 disables wrapping on that axis.
    ntarget : int
        Target kernel support radius, in cells, at the assigned level.
    nlevels : int
        Maximum hierarchy depth.

    Returns
    -------
    np.ndarray[float32, shape=(res, res, res)]
        Partial voxel grid for this chunk.
    """
    level_index, active_nlevels_val = assign_levels(
        h, m, res, ntarget, nlevels, kernel_gamma
    )
    active_nlevels = np.int32(active_nlevels_val)

    level_offsets, level_resolutions, total_cells = _build_hierarchy_layout(
        res, active_nlevels
    )

    finest_cells = np.int64(res) * np.int64(res) * np.int64(res)
    finest = np.zeros(finest_cells, dtype=np.float32)
    n_coarse = total_cells - finest_cells
    coarse = np.zeros(
        n_coarse if n_coarse > np.int64(0) else np.int64(1), dtype=np.float32
    )

    bounds_min = np.empty((active_nlevels + 1, 3), dtype=np.int32)
    bounds_max = np.full((active_nlevels + 1, 3), np.int32(-1), dtype=np.int32)
    for level in range(active_nlevels + 1):
        lr = level_resolutions[level]
        bounds_min[level, 0] = lr
        bounds_min[level, 1] = lr
        bounds_min[level, 2] = lr

    _scatter_particles(
        x,
        y,
        z,
        m,
        h,
        level_index,
        level_offsets,
        level_resolutions,
        finest,
        coarse,
        box_x,
        box_y,
        box_z,
        bounds_min,
        bounds_max,
    )

    _collapse_serial_flat(
        finest,
        coarse,
        level_offsets,
        level_resolutions,
        active_nlevels,
        bounds_min,
        bounds_max,
    )
    return finest.reshape((res, res, res))


@njit(fastmath=True, parallel=True)
def _scatter_parallel_impl(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    box_x: np.float64 = np.float64(0.0),
    box_y: np.float64 = np.float64(0.0),
    box_z: np.float64 = np.float64(0.0),
    ntarget: int = 6,
    nlevels: int = 4,
) -> np.ndarray:
    """
    Parallel nested multi-resolution scatter.

    Splits particles into one contiguous chunk per active Numba thread and
    calls the full serial nested pipeline on each chunk via ``prange``.  Each
    thread independently builds its own hierarchy and finest grid, avoiding
    any write-after-write races.  The per-thread grids are summed into the
    shared output after all chunks complete.

    Particle-level parallelism (rather than voxel-level) is used because
    different particles visit different subsets of voxels; voxel-level
    splitting would require synchronisation on every write.

    Parameters
    ----------
    x : np.ndarray[float64]
        Particle x-positions; contiguous, in [0, 1].
    y : np.ndarray[float64]
        Particle y-positions; contiguous, in [0, 1].
    z : np.ndarray[float64]
        Particle z-positions; contiguous, in [0, 1].
    m : np.ndarray[float32]
        Contiguous particle masses or weights.
    h : np.ndarray[float32]
        Contiguous particle smoothing lengths.
    res : int
        Finest-grid resolution (cells per axis).
    box_x : float64
        Periodic box size in x; 0.0 disables wrapping on that axis.
    box_y : float64
        Periodic box size in y; 0.0 disables wrapping on that axis.
    box_z : float64
        Periodic box size in z; 0.0 disables wrapping on that axis.
    ntarget : int
        Target kernel support radius, in cells.
    nlevels : int
        Maximum hierarchy depth.

    Returns
    -------
    np.ndarray[float32, shape=(res, res, res)]
        Voxel grid of the projected quantity.

    See Also
    --------
    scatter : Serial implementation.
    """
    number_of_particles = x.size
    number_of_chunks = min(get_num_threads(), number_of_particles)

    output = np.zeros((res, res, res), dtype=np.float32)

    for chunk in prange(number_of_chunks):
        left_edge = chunk * number_of_particles // number_of_chunks
        right_edge = (chunk + 1) * number_of_particles // number_of_chunks

        output += _scatter_serial_chunk(
            x[left_edge:right_edge],
            y[left_edge:right_edge],
            z[left_edge:right_edge],
            m[left_edge:right_edge],
            h[left_edge:right_edge],
            res,
            box_x,
            box_y,
            box_z,
            ntarget,
            nlevels,
        )
    return output


def _prepare(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    ntarget: int,
    nlevels: int,
) -> tuple:
    """
    Validate all inputs and return typed, contiguous arrays with scalar config.

    Positions (x, y, z) are promoted to float64 to avoid rounding errors in
    cell-index arithmetic at high resolution.  Masses and smoothing lengths
    (m, h) are cast to float32 to match the Numba kernel signatures.

    Parameters
    ----------
    x : array-like
        Particle x-positions; must be 1-D with equal length.
    y : array-like
        Particle y-positions; must be 1-D with equal length.
    z : array-like
        Particle z-positions; must be 1-D with equal length.
    m : array-like
        Particle masses or weights; must be 1-D with equal length.
    h : array-like
        Particle smoothing lengths; must be 1-D with equal length.
    res : int-like
        Finest-grid resolution (cells per axis).
    ntarget : int-like
        Target kernel support radius, in cells.
    nlevels : int-like
        Maximum hierarchy depth.

    Returns
    -------
    x : np.ndarray[float64]
        Contiguous x-position array.
    y : np.ndarray[float64]
        Contiguous y-position array.
    z : np.ndarray[float64]
        Contiguous z-position array.
    m : np.ndarray[float32]
        Contiguous mass array.
    h : np.ndarray[float32]
        Contiguous smoothing-length array.
    res : int
        Finest-grid resolution (cells per axis).
    ntarget : int
        Target kernel support radius, in cells.
    nlevels : int
        Maximum hierarchy depth.
    """
    res, ntarget, nlevels = validate_hierarchy(
        res, ntarget, nlevels, any_resolution=True
    )
    x, y, z, m, h = prepare_particle_arrays({"x": x, "y": y, "z": z}, m, h)
    return x, y, z, m, h, res, ntarget, nlevels


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def scatter(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    box_x: np.float64 = np.float64(0.0),
    box_y: np.float64 = np.float64(0.0),
    box_z: np.float64 = np.float64(0.0),
    ntarget: int = 6,
    nlevels: int = 4,
) -> np.ndarray:
    """
    Create a weighted voxel grid using nested multi-resolution scatter.

    Particle inputs must be one-dimensional arrays with identical lengths.
    They are converted to contiguous float32/float64 arrays before entering Numba.

    Parameters
    ----------
    x : np.ndarray[np.float64]
        Array of x-positions of the particles. Must be bounded by [0, 1].

    y : np.ndarray[np.float64]
        Array of y-positions of the particles. Must be bounded by [0, 1].

    z : np.ndarray[np.float64]
        Array of z-positions of the particles. Must be bounded by [0, 1].

    m : np.ndarray[np.float32]
        Array of masses (or otherwise weights) of the particles.

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    res : int
        The number of voxels along one axis, i.e. this returns a cube of
        ``res * res * res``.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in x.

    box_y : np.float64
        Box size in y, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in y.

    box_z : np.float64
        Box size in z, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in z.

    ntarget : int
        Target kernel support radius, in voxels, at its assigned level.
        Controls the accuracy/speed trade-off. Default is ``6``.

    nlevels : int
        Maximum number of coarsening levels in the hierarchy. Default is ``4``.

    Returns
    -------
    np.ndarray[np.float32, shape=(res, res, res)]
        Voxel grid of the projected quantity.

    See Also
    --------
    scatter_parallel : Parallel implementation of this function.
    """
    x, y, z, m, h, res, ntarget, nlevels = _prepare(
        x, y, z, m, h, res, ntarget, nlevels
    )
    return _scatter_serial_chunk(
        x,
        y,
        z,
        m,
        h,
        res,
        np.float64(box_x),
        np.float64(box_y),
        np.float64(box_z),
        ntarget,
        nlevels,
    )


def scatter_parallel(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    m: NDArray[np.float32],
    h: NDArray[np.float32],
    res: int,
    box_x: np.float64 = np.float64(0.0),
    box_y: np.float64 = np.float64(0.0),
    box_z: np.float64 = np.float64(0.0),
    ntarget: int = 6,
    nlevels: int = 4,
) -> np.ndarray:
    """
    Create a weighted voxel grid using nested multi-resolution scatter in parallel.

    Uses the serial implementation when only one Numba thread is active, otherwise
    splits particles across threads and accumulates per-thread grids.

    Parameters
    ----------
    x : np.ndarray[np.float64]
        Array of x-positions of the particles. Must be bounded by [0, 1].

    y : np.ndarray[np.float64]
        Array of y-positions of the particles. Must be bounded by [0, 1].

    z : np.ndarray[np.float64]
        Array of z-positions of the particles. Must be bounded by [0, 1].

    m : np.ndarray[np.float32]
        Array of masses (or otherwise weights) of the particles.

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    res : int
        The number of voxels along one axis, i.e. this returns a cube of
        ``res * res * res``.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in x.

    box_y : np.float64
        Box size in y, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in y.

    box_z : np.float64
        Box size in z, in the same rescaled length units as x, y and z.
        Used for periodic wrapping. Set to 0.0 to disable wrapping in z.

    ntarget : int
        Target kernel support radius, in voxels, at its assigned level.
        Controls the accuracy/speed trade-off. Default is ``6``.

    nlevels : int
        Maximum number of coarsening levels in the hierarchy. Default is ``4``.

    Returns
    -------
    np.ndarray[np.float32, shape=(res, res, res)]
        Voxel grid of the projected quantity.

    See Also
    --------
    scatter : Serial implementation of this function.
    """
    x, y, z, m, h, res, ntarget, nlevels = _prepare(
        x, y, z, m, h, res, ntarget, nlevels
    )
    box_x = np.float64(box_x)
    box_y = np.float64(box_y)
    box_z = np.float64(box_z)

    if get_num_threads() == 1:
        return _scatter_serial_chunk(
            x, y, z, m, h, res, box_x, box_y, box_z, ntarget, nlevels
        )

    return _scatter_parallel_impl(
        x, y, z, m, h, res, box_x, box_y, box_z, ntarget, nlevels
    )
