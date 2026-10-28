"""
Nearest-neighbour searches with a parallel k-d tree.

Two searches, both exact (the same as ``scipy.spatial.cKDTree.query``):

+ :func:`~swiftsimio.visualisation.kdtree.k_nearest_distances` finds the distance
  from every particle to its k-th nearest neighbour (for smoothing lengths);
+ :func:`~swiftsimio.visualisation.kdtree.nearest_particles` finds the particle
  nearest to each of a set of points (for nearest-neighbour images).

Notes
-----
The tree is balanced (each node splits its particles in half at the median of
its widest axis), so it is stored implicitly: node ``i`` has children
``2i + 1`` and ``2i + 2``, and every node is a contiguous range of the permuted
particles. The coordinates are copied in tree order (one array per axis), so
that the loops over the particles of a leaf read memory in order.

The searches go down the tree nearer child first, skipping nodes whose bounding
box is no nearer than the k-th (or nearest) particle found so far.

Periodic boxes are handled in the distances rather than by copying particles:
for coordinates wrapped into ``[0, L)``, the separation along a periodic axis is
``min(|dx|, L - |dx|)``, and the distance from a point to a node's bounding box
also tries the box's image through the wrap. A non-periodic axis has period
``FREE_AXIS``, for which both are the non-periodic expressions.

The work is shared between Python threads running functions compiled with
``nogil=True``, rather than with numba's ``prange``, which adds seconds to the
first (uncached) compilation.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from numba import get_num_threads, njit

LEAF_SIZE = 64
# The period of an axis that is not periodic: huge but finite, so that the
# periodic separation min(|dx|, period - |dx|) is |dx| (see _separation)
FREE_AXIS = 1e300
# Floating-point optimisations for numba, except those that assume there are no
# NaNs or infinities ("nnan" and "ninf"): the searches use inf for "none yet"
FASTMATH = {"nsz", "arcp", "contract", "afn", "reassoc"}
# Fewest points per thread when searching (microseconds per point) and when
# building the tree (nanoseconds per particle): smaller inputs use fewer threads,
# as handing work to a thread would take longer than the work
SEARCH_PER_THREAD = 64
BUILD_PER_THREAD = 16384
# Consecutive points searched one after another by a thread: neighbours in tree
# order (or the pixels along a row of an image) visit the same parts of the tree,
# which are then in the cache
CHUNK = 256


def _thread_count(n: int, per_thread: int) -> int:
    """
    Choose how many threads to use for ``n`` points.

    Parameters
    ----------
    n : int
        Number of points.
    per_thread : int
        Fewest points per thread.

    Returns
    -------
    int
        At most ``numba.get_num_threads()``, and at least one.
    """
    return max(1, min(get_num_threads(), n // per_thread))


def _in_threads(
    pool: ThreadPoolExecutor, function: Callable, n_workers: int, *args: object
) -> None:
    """
    Call ``function(w, n_workers, *args)`` for every worker ``w``, in parallel.

    Parameters
    ----------
    pool : ThreadPoolExecutor
        The threads to run on.
    function : Callable
        A function compiled with ``nogil=True``, so that the workers run at once.
    n_workers : int
        Number of workers.
    *args : object
        The other arguments of ``function``.
    """
    if n_workers == 1:
        function(0, 1, *args)
    else:
        # list() waits for every worker, and raises any error from one
        list(pool.map(lambda w: function(w, n_workers, *args), range(n_workers)))


def _wrap(points: NDArray[np.floating], period: NDArray[np.float64]) -> NDArray:
    """
    Wrap points into the box along its periodic axes.

    The points are only copied if some are outside the box.

    Parameters
    ----------
    points : NDArray[np.floating]
        The points, shape ``(N, 3)``.
    period : NDArray[np.float64]
        Period of each axis (``FREE_AXIS`` if it is not periodic).

    Returns
    -------
    NDArray
        The wrapped points, as float64.
    """
    points = np.asarray(points, dtype=np.float64)
    for d in range(3):
        x = points[:, d]
        if period[d] < FREE_AXIS and (x.min() < 0.0 or x.max() >= period[d]):
            if not points.flags.owndata:
                points = points.copy()
            points[:, d] %= period[d]
            # x % L rounds up to L for tiny negative x
            points[points[:, d] >= period[d], d] = 0.0
    return points


def _periods(boxsize: float | NDArray[np.floating] | None) -> NDArray[np.float64]:
    """
    Get the period of each axis of a box.

    Parameters
    ----------
    boxsize : float or NDArray[np.floating] or None
        Side of the box, or of each axis (``None``, or ``<= 0``, if not periodic).

    Returns
    -------
    NDArray[np.float64]
        The period of each axis (``FREE_AXIS`` if it is not periodic).
    """
    period = np.full(3, FREE_AXIS)
    if boxsize is not None:
        box = np.broadcast_to(np.asarray(boxsize, dtype=np.float64), (3,))
        period[box > 0] = box[box > 0]
    return period


@njit(cache=True)
def _split(
    pos: NDArray[np.float64],
    perm: NDArray[np.int64],
    lo: NDArray[np.int64],
    hi: NDArray[np.int64],
    node: int,
) -> None:
    """
    Split a node's particles in half at the median of its widest axis.

    Afterwards the first half of ``perm[lo[node]:hi[node]]`` (the node's first
    child) has no particle beyond the median along that axis, and the second
    half (its second child) none before it (quickselect, median-of-three pivots).

    Parameters
    ----------
    pos : NDArray[np.float64]
        Particle positions, shape ``(N, 3)``.
    perm : NDArray[np.int64]
        Particle indices in tree order, reordered in place.
    lo : NDArray[np.int64]
        First particle of each node.
    hi : NDArray[np.int64]
        One past the last particle of each node.
    node : int
        The node.
    """
    left = lo[node]
    right = hi[node] - 1
    nth = (lo[node] + hi[node]) // 2
    # The widest axis of the node's particles
    width = np.empty(3)
    for d in range(3):
        low = np.inf
        high = -np.inf
        for j in range(left, right + 1):
            low = min(low, pos[perm[j], d])
            high = max(high, pos[perm[j], d])
        width[d] = high - low
    dim = np.argmax(width)
    while right > left:
        a = pos[perm[left], dim]
        b = pos[perm[(left + right) // 2], dim]
        c = pos[perm[right], dim]
        pivot = max(min(a, b), min(max(a, b), c))
        i = left
        j = right
        while i <= j:
            while pos[perm[i], dim] < pivot:
                i += 1
            while pos[perm[j], dim] > pivot:
                j -= 1
            if i <= j:
                perm[i], perm[j] = perm[j], perm[i]
                i += 1
                j -= 1
        if nth <= j:
            right = j
        elif nth >= i:
            left = i
        else:
            return


@njit(cache=True, nogil=True)
def _build_subtrees(
    w: int,
    n_workers: int,
    pos: NDArray[np.float64],
    perm: NDArray[np.int64],
    lo: NDArray[np.int64],
    hi: NDArray[np.int64],
    top: int,
    depth: int,
    xyz: NDArray[np.float64],
    bmin: NDArray[np.float64],
    bmax: NDArray[np.float64],
) -> None:
    """
    Build one worker's subtrees: those below level ``top`` of the tree.

    Worker ``w`` takes the nodes of level ``top`` numbered ``w``,
    ``w + n_workers``, ..., splits every node below them, and then copies the
    coordinates of their particles in tree order and finds their leaves' boxes.

    Parameters
    ----------
    w : int
        The worker.
    n_workers : int
        Number of workers.
    pos : NDArray[np.float64]
        Particle positions, shape ``(N, 3)``.
    perm : NDArray[np.int64]
        Particle indices in tree order, reordered in place.
    lo : NDArray[np.int64]
        First particle of each node.
    hi : NDArray[np.int64]
        One past the last particle of each node.
    top : int
        The level of the roots of the subtrees.
    depth : int
        Depth of the tree.
    xyz : NDArray[np.float64]
        The coordinates in tree order, one row per axis, shape ``(3, N)``,
        written for these subtrees.
    bmin : NDArray[np.float64]
        Lower corners of the nodes' boxes, written for these subtrees' leaves.
    bmax : NDArray[np.float64]
        Upper corners of the nodes' boxes, written for these subtrees' leaves.
    """
    for root in range(w, 1 << top, n_workers):
        for level in range(top, depth + 1):
            # The nodes of this level below the root
            width = 1 << (level - top)
            first = (1 << level) - 1 + root * width
            for node in range(first, first + width):
                if level < depth:
                    _split(pos, perm, lo, hi, node)
                    continue
                for d in range(3):
                    bmin[node, d] = np.inf
                    bmax[node, d] = -np.inf
                    for j in range(lo[node], hi[node]):
                        x = pos[perm[j], d]
                        xyz[d, j] = x
                        bmin[node, d] = min(bmin[node, d], x)
                        bmax[node, d] = max(bmax[node, d], x)


@njit(cache=True)
def _parent_boxes(
    bmin: NDArray[np.float64], bmax: NDArray[np.float64], depth: int
) -> None:
    """
    Compute the boxes of the nodes above the leaves, from their children's.

    Parameters
    ----------
    bmin : NDArray[np.float64]
        Lower corners of the nodes' boxes (the leaves' given, the others written).
    bmax : NDArray[np.float64]
        Upper corners of the nodes' boxes (the leaves' given, the others written).
    depth : int
        Depth of the tree.
    """
    for node in range((1 << depth) - 2, -1, -1):
        for d in range(3):
            bmin[node, d] = min(bmin[2 * node + 1, d], bmin[2 * node + 2, d])
            bmax[node, d] = max(bmax[2 * node + 1, d], bmax[2 * node + 2, d])


def _build(pos: NDArray[np.float64], pool: ThreadPoolExecutor) -> tuple:
    """
    Build the k-d tree.

    The top levels are split on one thread, until there is a node for each
    thread; then each thread builds the subtrees below its nodes.

    Parameters
    ----------
    pos : NDArray[np.float64]
        Particle positions, shape ``(N, 3)``.
    pool : ThreadPoolExecutor
        The threads to run on.

    Returns
    -------
    tuple
        The depth of the tree, the particle indices in tree order, the ranges
        ``lo`` and ``hi`` and the bounding boxes ``bmin`` and ``bmax`` of the
        nodes, and the x, y and z coordinates in tree order.
    """
    n = pos.shape[0]
    depth = 0
    while (n + (1 << depth) - 1) >> depth > LEAF_SIZE:
        depth += 1
    # The particles of each node: halves of its parent's
    lo = np.zeros(2 ** (depth + 1) - 1, dtype=np.int64)
    hi = np.full(lo.size, n, dtype=np.int64)
    for level in range(depth):
        parent = np.arange(2**level - 1, 2 ** (level + 1) - 1)
        mid = (lo[parent] + hi[parent]) // 2
        hi[2 * parent + 1] = mid
        lo[2 * parent + 2] = mid
        lo[2 * parent + 1] = lo[parent]
        hi[2 * parent + 2] = hi[parent]
    perm = np.arange(n)
    n_threads = _thread_count(n, BUILD_PER_THREAD)
    top = min(depth, int(np.ceil(np.log2(n_threads))))
    for node in range(2**top - 1):
        _split(pos, perm, lo, hi, node)
    xyz = np.empty((3, n))
    bmin = np.empty((lo.size, 3))
    bmax = np.empty((lo.size, 3))
    _in_threads(
        pool, _build_subtrees, n_threads, pos, perm, lo, hi, top, depth, xyz, bmin, bmax
    )
    _parent_boxes(bmin, bmax, depth)
    return depth, perm, lo, hi, bmin, bmax, xyz[0], xyz[1], xyz[2]


@njit(cache=True)
def _separation(dx: float, period: NDArray[np.float64], d: int) -> float:
    """
    Compute the minimum-image separation along an axis.

    For coordinates wrapped into ``[0, period[d])`` this is
    ``min(|dx|, period[d] - |dx|)``; on a non-periodic axis (period
    ``FREE_AXIS``) it is ``|dx|``.

    Parameters
    ----------
    dx : float
        Difference of the coordinates.
    period : NDArray[np.float64]
        Period of each axis.
    d : int
        The axis.

    Returns
    -------
    float
        The separation.
    """
    a = abs(dx)
    return min(a, period[d] - a)


@njit(cache=True)
def _gap(low: float, high: float, x: float, period: float) -> float:
    """
    Compute the distance from ``x`` to ``[low, high]``, or through the wrap.

    Parameters
    ----------
    low : float
        Lower end of the interval.
    high : float
        Upper end of the interval.
    x : float
        The coordinate.
    period : float
        Period of the axis.

    Returns
    -------
    float
        The shorter distance (0 inside the interval).
    """
    if x < low:
        return min(low - x, period - (high - x))
    if x > high:
        return min(x - high, period - (x - low))
    return 0.0


@njit(cache=True)
def _box_distance2(
    bmin: NDArray[np.float64],
    bmax: NDArray[np.float64],
    node: int,
    q: tuple[float, float, float],
    period: NDArray[np.float64],
) -> float:
    """
    Compute the squared distance from a point to the nearest point of a node.

    Parameters
    ----------
    bmin : NDArray[np.float64]
        Lower corners of the nodes' boxes.
    bmax : NDArray[np.float64]
        Upper corners of the nodes' boxes.
    node : int
        The node.
    q : tuple[float, float, float]
        The point.
    period : NDArray[np.float64]
        Period of each axis.

    Returns
    -------
    float
        The squared distance.
    """
    x = _gap(bmin[node, 0], bmax[node, 0], q[0], period[0])
    y = _gap(bmin[node, 1], bmax[node, 1], q[1], period[1])
    z = _gap(bmin[node, 2], bmax[node, 2], q[2], period[2])
    return x * x + y * y + z * z


@njit(cache=True, fastmath=FASTMATH)
def _search(
    q: tuple[float, float, float],
    k: int,
    tree: tuple,
    period: NDArray[np.float64],
    heap: NDArray[np.float64],
    which: NDArray[np.int64],
    stack: NDArray[np.int64],
    stack_d2: NDArray[np.float64],
    leaf_d2: NDArray[np.float64],
) -> None:
    """
    Find the ``k`` particles nearest to a point.

    ``heap`` and ``which`` hold the ``k`` nearest squared distances so far, and
    the particles (in tree order), as a max-heap: ``heap[0]`` is the k-th
    nearest. The nearer child of a node is searched first, and nodes no nearer
    than the k-th nearest so far are skipped.

    Parameters
    ----------
    q : tuple[float, float, float]
        The point.
    k : int
        Number of neighbours to find.
    tree : tuple
        The depth, ``lo``, ``hi``, ``bmin``, ``bmax``, and the coordinates
        ``xs``, ``ys``, ``zs`` in tree order (see ``_build``).
    period : NDArray[np.float64]
        Period of each axis.
    heap : NDArray[np.float64]
        The squared distances of the ``k`` nearest, written.
    which : NDArray[np.int64]
        The ``k`` nearest particles (in tree order), written.
    stack : NDArray[np.int64]
        Workspace for the nodes to visit (``2 * depth + 4`` elements).
    stack_d2 : NDArray[np.float64]
        Workspace for their squared distances (as many elements).
    leaf_d2 : NDArray[np.float64]
        Workspace for the squared distances in a leaf (``LEAF_SIZE`` elements).
    """
    depth, lo, hi, bmin, bmax, xs, ys, zs = tree
    first_leaf = (1 << depth) - 1
    for i in range(k):
        heap[i] = np.inf
        which[i] = -1
    # The nodes to visit, with their squared distances from q
    stack[0] = 0
    stack_d2[0] = 0.0
    top = 1
    while top > 0:
        top -= 1
        node = stack[top]
        if stack_d2[top] >= heap[0]:
            continue
        if node >= first_leaf:
            # All the leaf's squared distances first: a loop without branches,
            # which the compiler can run on several particles at once
            n = hi[node] - lo[node]
            nearest = np.inf
            for i in range(n):
                j = lo[node] + i
                dx = _separation(xs[j] - q[0], period, 0)
                dy = _separation(ys[j] - q[1], period, 1)
                dz = _separation(zs[j] - q[2], period, 2)
                leaf_d2[i] = dx * dx + dy * dy + dz * dz
                nearest = min(nearest, leaf_d2[i])
            if nearest >= heap[0]:
                continue
            for i in range(n):
                d2 = leaf_d2[i]
                if d2 < heap[0]:
                    # Replace the k-th nearest, and sift it down the heap
                    h = 0
                    while True:
                        child = 2 * h + 1
                        if child >= k:
                            break
                        if child + 1 < k and heap[child + 1] > heap[child]:
                            child += 1
                        if heap[child] <= d2:
                            break
                        heap[h] = heap[child]
                        which[h] = which[child]
                        h = child
                    heap[h] = d2
                    which[h] = lo[node] + i
            continue
        # Both children, the nearer on top of the stack so it is searched first
        left = 2 * node + 1
        d_left = _box_distance2(bmin, bmax, left, q, period)
        d_right = _box_distance2(bmin, bmax, left + 1, q, period)
        near_left = d_left <= d_right
        stack[top] = left + 1 if near_left else left
        stack_d2[top] = d_right if near_left else d_left
        stack[top + 1] = left if near_left else left + 1
        stack_d2[top + 1] = d_left if near_left else d_right
        top += 2


@njit(cache=True, nogil=True)
def _k_nearest_worker(
    w: int,
    n_workers: int,
    k: int,
    tree: tuple,
    perm: NDArray[np.int64],
    period: NDArray[np.float64],
    out: NDArray[np.float64],
) -> None:
    """
    Find the k-th nearest distances of one worker's particles.

    Worker ``w`` takes chunks ``w``, ``w + n_workers``, ... of ``CHUNK``
    consecutive particles in tree order.

    Parameters
    ----------
    w : int
        The worker.
    n_workers : int
        Number of workers.
    k : int
        The neighbour to find.
    tree : tuple
        The tree (see ``_search``).
    perm : NDArray[np.int64]
        Particle indices in tree order.
    period : NDArray[np.float64]
        Period of each axis.
    out : NDArray[np.float64]
        The k-th nearest distances, written for this worker's particles.
    """
    depth, xs, ys, zs = tree[0], tree[5], tree[6], tree[7]
    heap = np.empty(k)
    which = np.empty(k, dtype=np.int64)
    stack = np.empty(2 * depth + 4, dtype=np.int64)
    stack_d2 = np.empty(2 * depth + 4)
    leaf_d2 = np.empty(LEAF_SIZE)
    for start in range(w * CHUNK, xs.size, n_workers * CHUNK):
        for j in range(start, min(start + CHUNK, xs.size)):
            q = (xs[j], ys[j], zs[j])
            _search(q, k, tree, period, heap, which, stack, stack_d2, leaf_d2)
            out[perm[j]] = np.sqrt(heap[0])


@njit(cache=True, nogil=True)
def _nearest_worker(
    w: int,
    n_workers: int,
    queries: NDArray[np.float64],
    tree: tuple,
    perm: NDArray[np.int64],
    period: NDArray[np.float64],
    out: NDArray[np.int64],
) -> None:
    """
    Find the particle nearest to each of one worker's points.

    Worker ``w`` takes chunks ``w``, ``w + n_workers``, ... of ``CHUNK``
    consecutive points.

    Parameters
    ----------
    w : int
        The worker.
    n_workers : int
        Number of workers.
    queries : NDArray[np.float64]
        The points, shape ``(M, 3)``.
    tree : tuple
        The tree (see ``_search``).
    perm : NDArray[np.int64]
        Particle indices in tree order.
    period : NDArray[np.float64]
        Period of each axis.
    out : NDArray[np.int64]
        The index of the nearest particle to each point, written for this
        worker's points.
    """
    heap = np.empty(1)
    which = np.empty(1, dtype=np.int64)
    stack = np.empty(2 * tree[0] + 4, dtype=np.int64)
    stack_d2 = np.empty(2 * tree[0] + 4)
    leaf_d2 = np.empty(LEAF_SIZE)
    m = queries.shape[0]
    for start in range(w * CHUNK, m, n_workers * CHUNK):
        for i in range(start, min(start + CHUNK, m)):
            q = (queries[i, 0], queries[i, 1], queries[i, 2])
            _search(q, 1, tree, period, heap, which, stack, stack_d2, leaf_d2)
            out[i] = perm[which[0]]


def k_nearest_distances(
    positions: NDArray[np.floating],
    k: int,
    boxsize: float | NDArray[np.floating] | None = None,
) -> NDArray[np.float64]:
    """
    Compute the distance from every particle to its k-th nearest neighbour.

    The particle itself is included (so ``k=1`` gives 0), as in
    ``scipy.spatial.cKDTree(positions, boxsize=boxsize).query(positions, k=[k])``.
    Runs on up to ``numba.get_num_threads()`` threads (fewer for small inputs).

    Parameters
    ----------
    positions : NDArray[np.floating]
        Particle positions, shape ``(N, 3)``.
    k : int
        The neighbour to find.
    boxsize : float or NDArray[np.floating] or None, optional
        Periodic box: distances are minimum-image distances along every axis
        with a positive period (the coordinates are wrapped into it). ``None``,
        or a period ``<= 0``, leaves that axis non-periodic. Default is ``None``.

    Returns
    -------
    NDArray[np.float64]
        The distances, shape ``(N,)`` (``inf`` where there are fewer than ``k``
        particles).
    """
    n = len(positions)
    if k > n:
        return np.full(n, np.inf)
    if k <= 1:
        return np.zeros(n)
    period = _periods(boxsize)
    out = np.empty(n)
    with ThreadPoolExecutor(get_num_threads()) as pool:
        depth, perm, *tree = _build(_wrap(positions, period), pool)
        tree = (depth, *tree)
        n_threads = _thread_count(n, SEARCH_PER_THREAD)
        _in_threads(pool, _k_nearest_worker, n_threads, k, tree, perm, period, out)
    return out


def nearest_particles(
    positions: NDArray[np.floating],
    queries: NDArray[np.floating],
    boxsize: float | NDArray[np.floating] | None = None,
) -> NDArray[np.int64]:
    """
    Find the particle nearest to each of a set of points.

    The same as ``scipy.spatial.cKDTree(positions, boxsize=boxsize).query(queries)``
    (up to the choice between particles at equal distances). Runs on up to
    ``numba.get_num_threads()`` threads (fewer for small inputs).

    Parameters
    ----------
    positions : NDArray[np.floating]
        Particle positions, shape ``(N, 3)`` with ``N > 0``.
    queries : NDArray[np.floating]
        Query points, shape ``(M, 3)``.
    boxsize : float or NDArray[np.floating] or None, optional
        Periodic box: distances are minimum-image distances along every axis
        with a positive period (the coordinates are wrapped into it). ``None``,
        or a period ``<= 0``, leaves that axis non-periodic. Default is ``None``.

    Returns
    -------
    NDArray[np.int64]
        The index of the nearest particle to each query point, shape ``(M,)``.
    """
    if len(positions) == 0:
        raise ValueError("Cannot find the nearest of no particles.")
    period = _periods(boxsize)
    queries = _wrap(np.reshape(queries, (-1, 3)), period)
    out = np.empty(len(queries), dtype=np.int64)
    with ThreadPoolExecutor(get_num_threads()) as pool:
        depth, perm, *tree = _build(_wrap(positions, period), pool)
        tree = (depth, *tree)
        n_threads = _thread_count(len(queries), SEARCH_PER_THREAD)
        _in_threads(pool, _nearest_worker, n_threads, queries, tree, perm, period, out)
    return out
