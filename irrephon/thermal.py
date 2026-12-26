"""Harmonic free energy, entropy, heat capacity and mean-square displacements."""

import warnings
from dataclasses import dataclass

import numpy as np

from .dynamical import _EV_OVER_AMU_TO_THZ2, eigenvalues_to_thz
from .harmonic import as_harmonic
from .mechanical import atom_map, cartesian_rotation
from .self_energy import KB, H
from .symmetry import grid_symmetry
from .transport import heat_capacity


@dataclass
class ThermalProperties:
    """Harmonic properties per primitive cell, one entry per temperature.

    Attributes
    ----------
    temperatures
        Temperatures in K.
    free_energy
        Vibrational Helmholtz energy in eV, including the zero-point energy.
    energy
        Vibrational energy in eV, including the zero-point energy.
    entropy
        Entropy in eV/K.
    heat_capacity
        Heat capacity at constant volume in eV/K.
    displacements
        Mean-square displacement tensors ⟨u_α u_β⟩ in Å², with shape
        (temperatures, atoms, 3, 3).
    """

    temperatures: np.ndarray
    free_energy: np.ndarray
    energy: np.ndarray
    entropy: np.ndarray
    heat_capacity: np.ndarray
    displacements: np.ndarray


def thermal_properties(crystal, pairs, mesh, temperatures, *, cutoff=1e-2, symmetry=True, symmetry_rtol=1e-4):
    r"""Thermodynamics of independent harmonic modes on a Γ-centred mesh.

    Modes below `cutoff` are left out. These should be the three acoustic
    modes at Γ. The function warns if it leaves out any other mode, and raises
    an error for unstable modes, which have no harmonic free energy.

    The missing modes make all results converge slowly with the mesh. The
    error of the displacements falls as the inverse of the mesh division in
    three dimensions. In a chain or a sheet the displacements at a finite
    temperature diverge as the mesh grows.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    mesh
        Three divisions of the wavevector mesh.
    temperatures
        Temperatures in K. Zero gives the zero-point values.
    cutoff
        Frequency in THz below which a mode is left out.
    symmetry
        Use symmetry-distinct points only.
    symmetry_rtol
        Largest accepted symmetry error, see `HarmonicModel.check_symmetry`.

    Returns
    -------
    ThermalProperties
        Values per primitive cell and displacement tensors per atom.

    Notes
    -----
    .. math:: F = \frac{1}{N_q} \sum_{qj} \left[ \frac{h f_{qj}}{2}
        + k_B T \ln\left(1 - e^{-h f_{qj}/k_B T}\right) \right], \qquad
        \langle u_{\kappa\alpha} u_{\kappa\beta} \rangle = \frac{1}{N_q} \sum_{qj}
        \frac{\hbar\,(2 n_{qj} + 1)}{2 m_\kappa \omega_{qj}}
        \mathrm{Re}\left( e_{\kappa\alpha,qj}\, e^*_{\kappa\beta,qj} \right).
    """
    model = as_harmonic(crystal, pairs)
    mesh = np.asarray(mesh)
    if mesh.shape != (3,) or not np.issubdtype(mesh.dtype, np.integer) or np.any(mesh <= 0):
        raise ValueError("expected three positive integer mesh divisions")
    temperatures = np.atleast_1d(np.asarray(temperatures, float))
    if temperatures.ndim != 1 or not np.isfinite(temperatures).all() or np.any(temperatures < 0):
        raise ValueError("expected nonnegative temperatures in K")
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("expected a positive cutoff in THz")
    n = crystal.n_atoms
    waves = np.indices(tuple(mesh)).reshape(3, -1).T / mesh
    if symmetry:
        grid = grid_symmetry(crystal, mesh)
        operations = {op.rotation.tobytes(): op for op in grid.operations}
        model.check_symmetry(operations.values(), rtol=symmetry_rtol)
        representatives, star = grid.representatives, grid.star
    else:
        representatives = star = np.arange(len(waves))
    f = np.empty((len(representatives), 3 * n))
    tensors = np.empty((len(f), len(temperatures), n, 3, 3))
    for i, index in enumerate(representatives):
        values, vectors = np.linalg.eigh(model.dynamical(waves[index]))
        f[i] = eigenvalues_to_thz(values)
        square = _amplitudes(f[i], temperatures, cutoff)
        e = vectors.reshape(n, 3, -1)
        tensors[i] = np.einsum("tj,axj,ayj->taxy", square, e, e.conj()).real / crystal.masses[:, None, None]
    _check_modes(f, np.bincount(star), cutoff)
    if symmetry:
        displacements = np.zeros_like(tensors[0])
        keys = np.array([list(operations).index(op.rotation.tobytes()) for op in grid.operations])
        for number, op in enumerate(operations.values()):
            total = tensors[star[keys == number]].sum(axis=0)
            rotation, images = cartesian_rotation(crystal, op), atom_map(crystal, op)[0]
            displacements[:, images] += rotation @ total @ rotation.T
    else:
        displacements = tensors.sum(axis=0)
    displacements /= len(star)
    weight = np.bincount(star)[:, None] / len(star)
    used = f > cutoff
    weight, x = (weight * used)[used], H * f[used]
    zero_point = weight @ x / 2
    free, energy, entropy, capacity = np.zeros((4, len(temperatures)))
    for i, t in enumerate(temperatures):
        free[i] = energy[i] = zero_point
        if t > 0:
            reduced = x / (KB * t)
            occupied = _occupation(reduced)
            free[i] += KB * t * weight @ np.log(-np.expm1(-reduced))
            energy[i] += weight @ (x * occupied)
            entropy[i] = (energy[i] - free[i]) / t
            capacity[i] = weight @ heat_capacity(f[used], t)
    return ThermalProperties(temperatures, free, energy, entropy, capacity, displacements)


def _occupation(x):
    """Bose factor of a reduced energy."""
    x = np.minimum(x, 700.0)  # exp overflows later, and the factor is zero by then
    return 1 / np.expm1(x)


def _amplitudes(f, temperatures, cutoff):
    """ħ(2n + 1)/(2ω) in amu Å² for each temperature and mode, zero below the cutoff."""
    out = np.zeros((len(temperatures), len(f)))
    use = f > cutoff
    for i, t in enumerate(temperatures):
        occupied = _occupation(H * f[use] / (KB * t)) if t > 0 else 0.0
        out[i, use] = H * _EV_OVER_AMU_TO_THZ2 * (2 * occupied + 1) / (2 * f[use])
    return out


def _check_modes(f, sizes, cutoff):
    if f.min() < -cutoff:
        raise ValueError(f"unstable mode at {f.min():.4g} THz has no harmonic free energy; "
                         "raise `cutoff` only if this is noise in the acoustic modes at Γ")
    missing = (f <= cutoff).sum(axis=1)
    missing[0] = max(missing[0] - 3, 0)  # Γ is the first point and forms its own star
    extra = missing @ sizes
    if extra:
        warnings.warn(f"{extra} modes besides the acoustic modes at Γ lie below {cutoff} THz and are left out",
                      stacklevel=3)
