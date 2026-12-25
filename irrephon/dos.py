"""Phonon density of states on a Γ-centred mesh, using symmetry-distinct points."""

import warnings
from dataclasses import dataclass

import numpy as np

from .dynamical import eigenvalues_to_thz
from .harmonic import as_harmonic
from .mechanical import atom_map
from .self_energy import _average, integration_grid, tetrahedron_weights
from .symmetry import grid_symmetry

_FLAT = 1e-6  # THz, a tetrahedron this narrow is a delta peak
_CHUNK = 16  # frequencies per tetrahedron batch, limits memory on fine meshes


@dataclass
class DensityOfStates:
    """States per THz and primitive cell. `projected` has shape (atoms, frequencies)."""

    frequencies: np.ndarray
    total: np.ndarray
    projected: np.ndarray
    mesh_frequencies: np.ndarray
    multiplicities: np.ndarray


def density_of_states(
    crystal, pairs, mesh, *, frequencies=None, sigma=None, points=401, symmetry=True, symmetry_rtol=1e-4
):
    r"""Phonon density of states per THz, total and for each atom.

    The total integrates to 3 n_atoms.

    `pairs` is a list of force constants or a `HarmonicModel`, whose
    nonanalytic term is included. At Γ the singular shell is omitted. Unstable
    modes appear at negative frequency. None selects linear tetrahedra.
    `sigma` is a Gaussian standard deviation in THz.

    Without `frequencies`, `points` equal bins cover the spectrum with a
    margin. Tetrahedron values are then bin averages, which conserve every
    state, including flat bands. Explicit `frequencies` give point values.
    States in flat parts of a band, or in a band between two of them, warn.

    `symmetry=True` diagonalizes only symmetry-distinct points and rejects
    force constants that lack the symmetry of the atomic positions. Use
    `symmetry=False` for those. `symmetry_rtol` is relative to the whole set of
    force constants, see `HarmonicModel.check_symmetry`. Tighten it when soft
    modes matter.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    mesh
        Three divisions of the wavevector mesh.
    frequencies
        Sampling points in THz.
    sigma
        Gaussian width in THz.
    points
        Number of automatic bins.
    symmetry
        Use symmetry-distinct points only.
    symmetry_rtol
        Largest accepted symmetry error.

    Returns
    -------
    DensityOfStates
        Total and site-projected states per THz.

    Notes
    -----
    .. math:: g(f) = \frac{1}{N_q} \sum_{qj} \delta(f - f_{qj}), \qquad
        g_\kappa(f) = \frac{1}{N_q} \sum_{qj} |e_{\kappa,qj}|^2\, \delta(f - f_{qj}).
    """
    model = as_harmonic(crystal, pairs)
    mesh = np.asarray(mesh)
    if mesh.shape != (3,) or not np.issubdtype(mesh.dtype, np.integer) or np.any(mesh <= 0):
        raise ValueError("expected three positive integer mesh divisions")
    if sigma is not None and (not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("expected positive Gaussian width")
    n = crystal.n_atoms
    waves = np.indices(tuple(mesh)).reshape(3, -1).T / mesh
    if symmetry:
        grid = grid_symmetry(crystal, mesh)
        used = {op.rotation.tobytes(): op for op in grid.operations}
        model.check_symmetry(used.values(), rtol=symmetry_rtol)
        representatives, star = grid.representatives, grid.star
        # Moving a mode by an operation moves the weight of atom a to its image.
        sites = {key: np.argsort(atom_map(crystal, op)[0].astype(int)) for key, op in used.items()}
        source = np.array([sites[op.rotation.tobytes()] for op in grid.operations])
    else:
        representatives = star = np.arange(len(waves))
        source = np.tile(np.arange(n), (len(waves), 1))
    f = np.empty((len(representatives), 3 * n))
    weight = np.empty((len(f), 3 * n, n))
    for i, index in enumerate(representatives):
        values, u = np.linalg.eigh(model.dynamical(waves[index]))
        f[i] = eigenvalues_to_thz(values)
        # A multiplet shares its site weight, whatever eigenvectors were returned.
        weight[i] = _average(np.sum(abs(u.reshape(n, 3, -1)) ** 2, axis=1).T, f[i])
    edges = None
    if frequencies is None:
        if not isinstance(points, (int, np.integer)) or points < 2:
            raise ValueError("expected at least two frequency points")
        margin = 5 * sigma if sigma is not None else 0.02 * max(np.ptp(f), 1.0)
        edges = np.linspace(f.min() - margin, f.max() + margin, points + 1)
        frequencies = (edges[1:] + edges[:-1]) / 2
    samples = np.array(frequencies, float)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("expected a finite one-dimensional frequency grid")
    projected = np.zeros((n, len(samples)))
    if sigma is None:
        full = f[star]
        table = np.take_along_axis(weight[star], source[:, None, :], axis=2)
        cells = integration_grid(mesh, crystal)
        if edges is None:
            _warn_unresolved(full, samples, cells, mesh)
        for start in range(0, len(samples), _CHUNK):
            part = slice(start, start + _CHUNK)
            if edges is None:
                delta = tetrahedron_weights(cells, mesh, samples[part], full)
            else:
                border = edges[start : start + _CHUNK + 1]
                step = tetrahedron_weights(cells, mesh, border, full, function="J")
                delta = np.diff(step, axis=1) / np.diff(border)[:, None]
            projected[:, part] = np.einsum("qsj,qja->as", delta, table, optimize=True)
        projected /= len(full)
    else:
        # Sum each star first, since its members share their frequencies.
        table = np.zeros_like(weight)
        np.add.at(table, star, np.take_along_axis(weight[star], source[:, None, :], axis=2))
        for i, x in enumerate(samples):
            delta = np.exp(-0.5 * ((x - f) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
            projected[:, i] = np.einsum("qj,qja->a", delta, table)
        projected /= len(star)
    return DensityOfStates(samples, projected.sum(axis=0), projected, f, np.bincount(star))


def _warn_unresolved(f, samples, cells, mesh):
    """Point sampling misses a band between two samples, and any delta peak.

    Bands are sorted by frequency at each point, so a flat branch that crosses
    others is flat only within single tetrahedra. Test those.
    """
    from phonopy.phonon.tetrahedron_method import get_tetrahedra_relative_gr_grid_address

    grid = np.sort(samples)
    low, high = f.min(axis=0), f.max(axis=0)
    left, right = np.searchsorted(grid, low), np.searchsorted(grid, high, side="right")
    between = (left == right) & (left > 0) & (left < len(grid))
    points = np.indices(tuple(mesh)).reshape(3, -1).T
    flat = np.zeros(f.shape[1])
    # The same 24 tetrahedra around each point as in the integration weights.
    tetrahedra = get_tetrahedra_relative_gr_grid_address(cells)
    for corners in tetrahedra:
        values = [f[np.ravel_multi_index(((points + c) % mesh).T, tuple(mesh))] for c in corners]
        low, high = np.min(values, axis=0), np.max(values, axis=0)
        flat += np.mean((high - low < _FLAT) & (low >= grid[0]) & (high <= grid[-1]), axis=0)
    # A band between samples loses everything, flat parts included.
    missed = np.where(between, 1, flat / len(tetrahedra)).sum()
    if missed > 1e-3:
        warnings.warn(
            f"{missed:.3g} states per cell are flat or lie between frequency samples and are not resolved, "
            "omit `frequencies` for bin averages or set `sigma`",
            RuntimeWarning,
            stacklevel=3,
        )
