"""
Dimension-independent helpers for the nested multi-resolution backends.

Both the 2D projection backend
(:mod:`swiftsimio.visualisation.projection_backends.nested`) and the 3D volume
render backend
(:mod:`swiftsimio.visualisation.volume_render_backends.nested_grids_scatter`)
implement the Sparse Multi-Scale Grid algorithm of Benitez-Llambay (2025,
doi:10.3847/2515-5172/addab2). This module holds the parts that do not depend
on the number of dimensions: assigning particles to hierarchy levels, the
weights that carry a coarse level onto the next finer one, and validating and
converting the user inputs.
"""

import numpy as np
from numpy.typing import NDArray

from numba import njit


@njit(fastmath=True, cache=True, nogil=True, boundscheck=False, error_model="numpy")
def assign_levels(
    h: NDArray[np.float32],
    m: NDArray[np.float32],
    res: int,
    ntarget: int,
    nlevels: int,
    kernel_gamma: float,
) -> tuple:
    """
    Assign a hierarchy level to every particle in a single pass.

    Replaces ``ceil(log2(support_cells / ntarget))`` with a cheap doubling
    loop, avoiding an expensive ``log2`` evaluation for every particle.  Particles
    with zero mass or negative smoothing length are marked -1 and skipped.

    Parameters
    ----------
    h : np.ndarray[float32]
        Smoothing lengths, in [0, 1] units.
    m : np.ndarray[float32]
        Particle masses or weights.
    res : int
        Finest-grid resolution along one axis.
    ntarget : int
        Target kernel support radius, in cells, at the assigned level.
    nlevels : int
        Maximum hierarchy depth.
    kernel_gamma : float
        Ratio of the kernel support radius to the smoothing length. This
        differs between the 2D and 3D kernels.

    Returns
    -------
    level_index : np.ndarray[int8]
        Per-particle level assignment; -1 for inactive particles.
    deepest : int32
        Highest level actually occupied (bounds hierarchy allocation).
    """
    level_index = np.empty(h.size, dtype=np.int8)
    support_scale = np.float32(kernel_gamma) * np.float32(res)
    target = np.float32(ntarget)
    deepest = np.int32(0)

    for particle in range(h.size):
        if m[particle] != np.float32(0.0) and h[particle] >= np.float32(0.0):
            # Double the threshold at each step rather than computing log2.
            support_cells = h[particle] * support_scale
            threshold = target
            level = np.int32(0)
            while support_cells > threshold and level < nlevels:
                level += np.int32(1)
                threshold *= np.float32(2.0)
            level_index[particle] = level
            if level > deepest:
                deepest = level
        else:
            # Skip zero-mass and unphysical particles entirely.
            level_index[particle] = np.int8(-1)

    return level_index, deepest


@njit(cache=True, fastmath=True, nogil=True)
def tent_integral(t: float) -> float:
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
def remap_table(coarse_res: int, fine_res: int) -> tuple:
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
                total += tent_integral(right - centre) - tent_integral(left - centre)
            weight[fine, k] = total / (right - left)
    return index, weight


@njit(cache=True, fastmath=True, nogil=True)
def remap_value(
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
        Contributing coarse cells, from :func:`remap_table`.
    weight : np.ndarray[float32]
        Their weights, from :func:`remap_table`.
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
def fine_range(
    index: NDArray[np.int32], weight: NDArray[np.float32], first: int, last: int
) -> tuple:
    """
    Find the fine cells that the coarse cells ``first`` to ``last`` contribute to.

    Parameters
    ----------
    index : np.ndarray[int32]
        Contributing coarse cells, from :func:`remap_table`.
    weight : np.ndarray[float32]
        Their weights, from :func:`remap_table`.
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


def validate_hierarchy(res: int, ntarget: int, nlevels: int) -> tuple:
    """
    Validate the hierarchy parameters and return them as integers.

    Parameters
    ----------
    res : int-like
        Finest-grid resolution (cells per axis).
    ntarget : int-like
        Target kernel support radius, in cells.
    nlevels : int-like
        Maximum hierarchy depth.

    Returns
    -------
    res : int
        Validated finest-grid resolution.
    ntarget : int
        Validated target kernel support radius, in cells.
    nlevels : int
        Validated maximum hierarchy depth.

    Raises
    ------
    ValueError
        If ``res`` is not a positive integer, if ``nlevels`` is negative, or if
        ``ntarget`` is not positive.
    """
    res = int(res)
    ntarget = int(ntarget)
    nlevels = int(nlevels)

    if res <= 0:
        raise ValueError(f"Pixel size must be a positive integer. Got res={res}.")
    if nlevels < 0:
        raise ValueError(
            f"The number of hierarchy levels cannot be negative. Got nlevels={nlevels}."
        )
    if ntarget <= 0:
        raise ValueError(f"ntarget must be greater than zero. Got ntarget={ntarget}.")

    return res, ntarget, nlevels


def prepare_particle_arrays(positions: dict, m: np.ndarray, h: np.ndarray) -> tuple:
    """
    Validate particle arrays and return typed, contiguous copies.

    Positions are promoted to float64 to avoid rounding errors in cell-index
    arithmetic at high resolution.  Masses and smoothing lengths are cast to
    float32 to match the Numba kernel signatures.

    Parameters
    ----------
    positions : dict[str, array-like]
        Particle positions keyed by axis name (e.g. ``{"x": x, "y": y}``), in
        the order they should be returned.
    m : array-like
        Particle masses or weights.
    h : array-like
        Particle smoothing lengths.

    Returns
    -------
    tuple[np.ndarray, ...]
        Contiguous float64 position arrays in the order of ``positions``,
        followed by contiguous float32 ``m`` and ``h`` arrays.

    Raises
    ------
    ValueError
        If any input is not one-dimensional, or the inputs differ in length.
    """
    names = (*positions.keys(), "m", "h")
    arrays = tuple(np.asarray(value) for value in (*positions.values(), m, h))
    joined_names = ", ".join(names[:-1]) + f", and {names[-1]}"

    invalid_shapes = [
        f"{name}.shape={array.shape}"
        for name, array in zip(names, arrays)
        if array.ndim != 1
    ]
    if invalid_shapes:
        raise ValueError(
            f"Particle inputs {joined_names} must all be one-dimensional. "
            f"Invalid inputs: {', '.join(invalid_shapes)}."
        )

    lengths = tuple(array.size for array in arrays)
    if len(set(lengths)) != 1:
        length_details = ", ".join(
            f"{name}={length}" for name, length in zip(names, lengths)
        )
        raise ValueError(
            f"Particle inputs {joined_names} must have identical lengths. "
            f"Got {length_details}."
        )

    number_of_positions = len(positions)
    return tuple(
        np.ascontiguousarray(
            array, dtype=np.float64 if i < number_of_positions else np.float32
        )
        for i, array in enumerate(arrays)
    )
