"""
Reference evaluation - returns a 2d histogram (i.e. no smoothing).

Uses double precision.
"""

import numpy as np
from swiftsimio.accelerated import jit, NUM_THREADS, prange


def scatter(
    x: np.float64,
    y: np.float64,
    m: np.float32,
    h: np.float32,
    res: int,
    box_x: np.float64 = 0.0,
    box_y: np.float64 = 0.0,
) -> np.ndarray:
    """
    Create a weighted scatter plot.

    Computes contributions to from particles with positions
    (`x`,`y`) with smoothing lengths `h` weighted by quantities `m`.
    This includes periodic boundary effects.

    Parameters
    ----------
    x : np.ndarray[np.float64]
        Array of x-positions of the particles. Must be bounded by [0, 1].

    y : np.ndarray[np.float64]
        Array of y-positions of the particles. Must be bounded by [0, 1].

    m : np.ndarray[np.float32]
        Array of masses (or otherwise weights) of the particles.
        Several fields can be deposited at once by passing an array of shape (fields,
        particles).

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    res : int
        The number of pixels along one axis, i.e. this returns a square
        of res * res.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x and y. Used
        for periodic wrapping.

    box_y : np.float64
        Box size in y, in the same rescaled length units as x and y. Used
        for periodic wrapping.

    Returns
    -------
    np.ndarray[np.float32, np.float32, np.float32]
        Pixel grid of quantity.
        If ``m`` has several fields, there is one grid per field along a new first
        axis.

    See Also
    --------
    scatter_parallel
        Parallel implementation of this function.

    Notes
    -----
    Explicitly defining the types in this function allows for a 25-50% performance
    improvement. In our testing, using numpy floats and integers is also an improvement
    over using the numba ones.
    """
    if np.ndim(m) == 1:
        return _scatter(x, y, m[np.newaxis], h, res, box_x, box_y)[0]
    return _scatter(x, y, m, h, res, box_x, box_y, True)


@jit(nopython=True, fastmath=True)
def _scatter(
    x: np.float64,
    y: np.float64,
    m: np.float32,
    h: np.float32,
    res: int,
    box_x: np.float64 = 0.0,
    box_y: np.float64 = 0.0,
    several_fields: bool = False,
) -> np.ndarray:
    """
    Implement :func:`scatter` for weights ``m`` of shape (fields, particles).

    The first field is deposited exactly as a single field would be. The other
    fields are only deposited if ``several_fields`` is ``True``. When it is left
    out, numba removes that code, so a single field is as fast as before.
    """
    # Output array for our image
    number_of_fields = m.shape[0]
    images = np.zeros((number_of_fields, res, res), dtype=np.float64)
    # the first field is deposited as a single field would be
    image = images[0]
    maximal_array_index = np.int32(res) - 1

    # Change that integer to a float, we know that our x, y are bounded
    # by [0, 1].
    # We need this for combining with the x_pos and y_pos variables.
    float_res = np.float64(res)
    # Pre-calculate this constant for use with the above
    inverse_cell_area = float_res * float_res

    if box_x == 0.0:
        xshift_min = 0
        xshift_max = 1
    else:
        xshift_min = -1  # x_min is always at x=0
        xshift_max = int(np.ceil(1 / box_x) + 1)  # tile the box to cover [0, 1]
    if box_y == 0.0:
        yshift_min = 0
        yshift_max = 1
    else:
        yshift_min = -1  # y_min is always at y=0
        yshift_max = int(np.ceil(1 / box_y) + 1)  # tile the box to cover [0, 1]

    for particle, (x_pos_original, y_pos_original) in enumerate(zip(x, y)):
        mass = m[0, particle]
        # loop over periodic copies of this particle
        for xshift in range(xshift_min, xshift_max):
            for yshift in range(yshift_min, yshift_max):
                x_pos = x_pos_original + xshift * box_x
                y_pos = y_pos_original + yshift * box_y

                # Calculate the cell that this particle; use the 64 bit version of the
                # resolution as this is the same type as the positions
                particle_cell_x = np.int32(np.floor(float_res * x_pos))
                particle_cell_y = np.int32(np.floor(float_res * y_pos))
                if not (
                    particle_cell_x < 0
                    or particle_cell_x > maximal_array_index
                    or particle_cell_y < 0
                    or particle_cell_y > maximal_array_index
                ):
                    image[particle_cell_x, particle_cell_y] += (
                        np.float64(mass) * inverse_cell_area
                    )
                    if several_fields:
                        for field in range(1, number_of_fields):
                            images[field, particle_cell_x, particle_cell_y] += (
                                np.float64(m[field, particle]) * inverse_cell_area
                            )

    return images


def scatter_parallel(
    x: np.float64,
    y: np.float64,
    m: np.float32,
    h: np.float32,
    res: int,
    box_x: np.float64 = 0.0,
    box_y: np.float64 = 0.0,
) -> np.ndarray:
    """
    Create a weighted scatter plot in parallel.

    Creates a weighted scatter plot. Computes contributions from particles with positions
    (`x`,`y`) with smoothing lengths `h` weighted by quantities `m`. This includes
    periodic boundary effects.

    Parameters
    ----------
    x : np.ndarray[np.float64]
        Array of x-positions of the particles. Must be bounded by [0, 1].

    y : np.ndarray[np.float64]
        Array of y-positions of the particles. Must be bounded by [0, 1].

    m : np.ndarray[np.float32]
        Array of masses (or otherwise weights) of the particles.
        Several fields can be deposited at once by passing an array of shape (fields,
        particles).

    h : np.ndarray[np.float32]
        Array of smoothing lengths of the particles.

    res : int
        The number of pixels along one axis, i.e. this returns a square
        of res * res.

    box_x : np.float64
        Box size in x, in the same rescaled length units as x and y. Used
        for periodic wrapping.

    box_y : np.float64
        Box size in y, in the same rescaled length units as x and y. Used
        for periodic wrapping.

    Returns
    -------
    np.ndarray[np.float32, np.float32, np.float32]
        Pixel grid of quantity.
        If ``m`` has several fields, there is one grid per field along a new first
        axis.

    See Also
    --------
    scatter
        Creates 2D scatter plot from SWIFT data.

    Notes
    -----
    Explicitly defining the types in this function allows for a 25-50% performance
    improvement. In our testing, using numpy floats and integers is also an improvement
    over using the numba ones.
    """
    if np.ndim(m) == 1:
        return _scatter_parallel(x, y, m[np.newaxis], h, res, box_x, box_y)[0]
    return _scatter_parallel(x, y, m, h, res, box_x, box_y, True)


@jit(nopython=True, fastmath=True, parallel=True)
def _scatter_parallel(
    x: np.float64,
    y: np.float64,
    m: np.float32,
    h: np.float32,
    res: int,
    box_x: np.float64 = 0.0,
    box_y: np.float64 = 0.0,
    several_fields: bool = False,
) -> np.ndarray:
    """
    Implement :func:`scatter_parallel` for weights ``m`` of shape (fields, particles).

    The first field is deposited exactly as a single field would be. The other
    fields are only deposited if ``several_fields`` is ``True``. When it is left
    out, numba removes that code, so a single field is as fast as before.
    """
    # Same as scatter, but executes in parallel! This is actually trivial,
    # we just make NUM_THREADS images and add them together at the end.

    number_of_particles = x.size
    core_particles = number_of_particles // NUM_THREADS

    output = np.zeros((m.shape[0], res, res), dtype=np.float64)

    for thread in prange(NUM_THREADS):
        # Left edge is easy, just start at 0 and go to 'final'
        left_edge = thread * core_particles

        # Right edge is harder in case of left over particles...
        right_edge = thread + 1

        if right_edge == NUM_THREADS:
            right_edge = number_of_particles
        else:
            right_edge *= core_particles

        output += _scatter(
            x=x[left_edge:right_edge],
            y=y[left_edge:right_edge],
            m=m[:, left_edge:right_edge],
            h=h[left_edge:right_edge],
            res=res,
            box_x=box_x,
            box_y=box_y,
            several_fields=several_fields,
        )

    return output
