"""Intensities of phonons in coherent inelastic neutron scattering."""

from dataclasses import dataclass

import numpy as np

from .dynamical import _EV_OVER_AMU_TO_THZ2, eigenvalues_to_thz
from .harmonic import as_harmonic
from .self_energy import KB, H
from .thermal import _occupation

_SAME = 1e-4  # THz, modes closer than this count as degenerate


@dataclass
class PhononScattering:
    """One-phonon scattering, one row per wavevector and one column per mode.

    Attributes
    ----------
    wavevectors
        Reduced momentum transfers Q as given.
    momentum
        Cartesian Q in 1/Å, including the factor 2π.
    frequencies
        Signed frequencies in THz, in ascending order.
    structure_factors
        abs(F)² in fm²/(Å² amu) for scattering lengths in fm. Degenerate modes
        share their sum equally, because only the sum is defined.
    creation
        Intensity in fm² per primitive cell of the peak at +f, where the
        neutron loses energy. NaN for modes below the cutoff.
    annihilation
        Intensity of the peak at −f, where the neutron gains energy.
    """

    wavevectors: np.ndarray
    momentum: np.ndarray
    frequencies: np.ndarray
    structure_factors: np.ndarray
    creation: np.ndarray
    annihilation: np.ndarray


def phonon_scattering(crystal, pairs, wavevectors, lengths, temperature, *, displacements=None,
                      direction=None, cutoff=1e-2):
    r"""Coherent one-phonon intensities at given momentum transfers.

    The wavevector Q is not folded into the first zone. Q and Q + G have the
    same frequencies but different intensities.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    wavevectors
        Reduced momentum transfers, one per row, in any Brillouin zone.
    lengths
        Coherent scattering lengths in fm. Either a dictionary with one value
        per species, or an array with one value per atom. An array of shape
        (wavevectors, atoms) may depend on Q, like the form factors of X-rays.
    temperature
        Temperature in K.
    displacements
        Mean-square displacement tensors in Å², shape (atoms, 3, 3), for the
        Debye–Waller factors. `thermal_properties` calculates them. If omitted,
        these factors are one.
    direction
        Reduced direction for the nonanalytic term of a polar model. It is used
        where Q is a reciprocal lattice vector.
    cutoff
        Frequency in THz below which a mode has no intensity in this theory.

    Returns
    -------
    PhononScattering
        Frequencies, structure factors and intensities.

    Notes
    -----
    .. math:: F_j(Q) = \sum_\kappa \frac{b_\kappa}{\sqrt{m_\kappa}}\, e^{-W_\kappa}\,
        (Q \cdot e_{\kappa j})\, e^{-i Q \cdot x_\kappa}, \qquad
        W_\kappa = \tfrac12 \sum_{\alpha\beta} Q_\alpha Q_\beta
        \langle u_{\kappa\alpha} u_{\kappa\beta} \rangle,

    .. math:: S_j^{+} = \frac{\hbar}{2\omega_j} |F_j|^2 (n_j + 1), \qquad
        S_j^{-} = \frac{\hbar}{2\omega_j} |F_j|^2\, n_j .

    The cross section contains the additional factor k_final/k_initial. The
    resolution of the instrument, multiphonon and incoherent scattering are
    not included.

    Examples
    --------
    Along [100] the momentum transfer sees only the longitudinal modes:

    >>> from irrephon import phonon_scattering
    >>> from irrephon.dynamical import central_force_model
    >>> from irrephon.structure import diamond
    >>> crystal = diamond(3.57)
    >>> springs = central_force_model(crystal, 2.53, 8.0)
    >>> result = phonon_scattering(crystal, springs, [[0, 0.25, 0.25]], {"C": 6.646}, 300)
    >>> (result.structure_factors[0] > 1e-9).tolist()
    [False, False, True, False, False, False]
    """
    model = as_harmonic(crystal, pairs)
    n = crystal.n_atoms
    waves = np.atleast_2d(np.asarray(wavevectors, float))
    if waves.ndim != 2 or waves.shape[1] != 3 or not np.isfinite(waves).all():
        raise ValueError("expected finite reduced wavevectors, one per row")
    if isinstance(lengths, dict):
        missing = sorted(set(crystal.species) - set(lengths))
        if missing:
            raise ValueError(f"no scattering length for {', '.join(missing)}")
        lengths = [lengths[s] for s in crystal.species]
    lengths = np.asarray(lengths)
    if lengths.shape not in ((n,), (len(waves), n)) or not np.isfinite(lengths).all():
        raise ValueError("expected one finite scattering length per atom")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("expected a nonnegative temperature in K")
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("expected a positive cutoff in THz")
    displacements = np.zeros((n, 3, 3)) if displacements is None else np.asarray(displacements, float)
    if displacements.shape != (n, 3, 3) or not np.isfinite(displacements).all():
        raise ValueError("expected one 3×3 displacement tensor per atom")
    if direction is not None and model.nac is None:
        raise ValueError("a direction requires a polar model")

    momentum = 2 * np.pi * waves @ np.linalg.inv(crystal.lattice)
    exponent = np.einsum("qa,kab,qb->qk", momentum, displacements, momentum) / 2
    amplitude = lengths / np.sqrt(crystal.masses) * np.exp(-exponent - 2j * np.pi * waves @ crystal.frac.T)
    f = np.empty((len(waves), 3 * n))
    square = np.empty_like(f)
    for i, wave in enumerate(waves):
        # The eigenvectors repeat with the reciprocal lattice in the cell-phase convention.
        q = wave - np.rint(wave)
        values, vectors = np.linalg.eigh(model.dynamical(q, direction))
        f[i] = eigenvalues_to_thz(values)
        projected = np.einsum("a,kaj->kj", momentum[i], vectors.reshape(n, 3, -1))
        square[i] = _share(f[i], abs(amplitude[i] @ projected) ** 2)
    creation = np.full_like(f, np.nan)
    use = f > cutoff
    creation[use] = H * _EV_OVER_AMU_TO_THZ2 / (2 * f[use]) * square[use]
    occupied = np.zeros_like(f)
    if temperature > 0:
        occupied[use] = _occupation(H * f[use] / (KB * temperature))
    return PhononScattering(waves, momentum, f, square, creation * (occupied + 1), creation * occupied)


def _share(f, values):
    """Mean over each set of degenerate modes."""
    level = np.concatenate([[0], np.cumsum(np.diff(f) > _SAME)])
    return (np.bincount(level, values) / np.bincount(level))[level]
