"""Linear tetrahedron method on a full Γ-centred mesh.

Every mesh cell is cut into six tetrahedra that share its shortest main
diagonal, as in Blöchl, Jepsen and Andersen, Phys. Rev. B 49, 16223 (1994).
The energies are linear inside each tetrahedron (Lehmann and Taut, Phys. Status
Solidi B 54, 469 (1972)), so the integral of a delta or step function is a sum
over the corners with known weights. The later correction for band curvature is
not included.
"""
from itertools import permutations

import numpy as np

# Largest number of tetrahedron corners handled at once.
_CHUNK = 4_000_000


def tetrahedra(mesh, lattice):
    """Mesh points at the corners of all tetrahedra.

    Parameters
    ----------
    mesh
        Three divisions of the mesh.
    lattice
        Direct lattice, vectors as columns.

    Returns
    -------
    numpy.ndarray
        Point indices in NumPy grid order, shape (4, 6 * points).
    """
    mesh = np.asarray(mesh)
    step = np.linalg.inv(lattice).T / mesh
    # A diagonal runs from `start` to the opposite corner of the cell.
    # Of equally short ones take the first, whatever the rounding errors.
    starts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    length = np.linalg.norm((1 - 2 * starts) @ step.T, axis=1)
    start = starts[np.flatnonzero(length < length.min() * (1 + 1e-10))[0]]
    # Each order of the three axes is one path along edges from end to end.
    corners = []
    for order in permutations(range(3)):
        path = [start]
        for axis in order:
            path.append(path[-1] + (1 - 2 * start) * np.eye(3, dtype=int)[axis])
        corners.append(path)
    points = np.indices(tuple(mesh)).reshape(3, 1, 1, -1)
    shifted = points + np.array(corners).transpose(2, 1, 0)[..., None]
    return np.ravel_multi_index(shifted % mesh[:, None, None, None], tuple(mesh)).reshape(4, -1)


def _low(x, e, power):
    """Corner weights when only the lowest corner lies below `x`.

    The surface cuts the three edges from corner 0 at the fractions f. The part
    below is a small tetrahedron with volume f1 f2 f3.
    """
    f = (x - e[0]) / (e[1:] - e[0])
    if power:
        size, share = f.prod(axis=0), f / 4
    else:
        size, share = 3 * f[0] * f[1] / (e[3] - e[0]), f / 3
    return size * np.concatenate((1 - share.sum(axis=0, keepdims=True), share))


def _middle(x, e, power):
    """Corner weights when two corners lie below `x`.

    The surface is a quadrilateral P02, P03, P12, P13, cut into two triangles.
    The part below consists of three tetrahedra.
    """
    a, b = (x - e[0]) / (e[2:] - e[0])  # P02 and P03, fractions from corner 0
    c, d = (x - e[1]) / (e[2:] - e[1])  # P12 and P13, fractions from corner 1
    zero, one = np.zeros_like(a), np.ones_like(a)
    p02, p03 = np.array([1 - a, zero, a, zero]), np.array([1 - b, zero, zero, b])
    p12, p13 = np.array([zero, 1 - c, c, zero]), np.array([zero, 1 - d, zero, d])
    # Areas of the triangles (P02, P03, P12) and (P03, P12, P13).
    first, second = a * (1 - c), c * (1 - d)
    if not power:
        return (first * (p02 + p03 + p12) + second * (p03 + p12 + p13)) / (e[3] - e[0])
    low0, low1 = np.array([one, zero, zero, zero]), np.array([zero, one, zero, zero])
    return (
        b * first * (low0 + p02 + p03 + p12) + b * second * (low0 + p03 + p12 + p13)
        + c * d * (low0 + low1 + p12 + p13)
    ) / 4


def _add_weights(result, corners, part, samples, energies, step):
    """Add the weights of some tetrahedra and bands to `result`, shape (samples, points * bands)."""
    points, bands = energies.shape
    table = energies[:, part][corners].reshape(4, -1)
    index = (corners[..., None] * bands + part).reshape(4, -1)
    order = np.argsort(table, axis=0)
    e = np.take_along_axis(table, order, axis=0)
    index = np.take_along_axis(index, order, axis=0)
    # Sorted by the lowest corner, a sample cuts tetrahedra of a short window
    # only. Everything before the window lies below the sample.
    rank = np.argsort(e[0])
    e, index = e[:, rank], index[:, rank]
    span = np.max(e[3] - e[0])
    below_all, done = np.zeros(points * bands), 0
    for i in np.argsort(samples):
        row, x = result[i], samples[i]
        begin = np.searchsorted(e[0], x - span)
        stop = np.searchsorted(e[0], x, side="right")
        window, inside = e[:, begin:stop], index[:, begin:stop]
        is_cut = window[3] > x
        v = window[:, is_cut]
        below = np.sum(v <= x, axis=0)
        weight = np.empty_like(v)
        for count in (1, 2, 3):
            chosen = below == count
            u = v[:, chosen]
            if count == 1:
                weight[:, chosen] = _low(x, u, step)
            elif count == 2:
                weight[:, chosen] = _middle(x, u, step)
            else:
                # Upside down, this is the first case again.
                top = _low(-x, -u[::-1], step)[::-1]
                weight[:, chosen] = 0.25 - top if step else top
        row += np.bincount(inside[:, is_cut].ravel(), weight.ravel(), len(row))
        if step:
            below_all += np.bincount(index[:, done:begin].ravel(), minlength=len(row))
            done = begin
            row += (below_all + np.bincount(inside[:, ~is_cut].ravel(), minlength=len(row))) / 4


def tetrahedron_weights(corners, samples, energies, *, step=False):
    """Weights of the mesh points for an integral over the Brillouin zone.

    Parameters
    ----------
    corners
        Result of `tetrahedra`.
    samples
        Values x of the frequency.
    energies
        Mesh values, shape (points, bands).
    step
        False for the delta function δ(x - e), True for the step function
        θ(x - e).

    Returns
    -------
    numpy.ndarray
        Shape (points, samples, bands). The sum over points divided by their
        number is the integral over the zone.
    """
    energies = np.asarray(energies, float)
    samples = np.asarray(samples, float)
    points, bands = energies.shape
    result = np.zeros((len(samples), points * bands))
    # Keep the arrays small, first by groups of tetrahedra and then by groups of bands.
    for group in np.array_split(corners, -(-corners.size // _CHUNK), axis=1):
        for part in np.array_split(np.arange(bands), min(bands, -(-group.size * bands // _CHUNK))):
            _add_weights(result, group, part, samples, energies, step)
    # Six tetrahedra fill one mesh cell.
    return result.reshape(len(samples), points, bands).transpose(1, 0, 2) / 6
