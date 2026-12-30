"""Free energy of self-consistent phonons corrected with the energies of displaced supercells."""

import warnings
from dataclasses import dataclass

import numpy as np

from ..harmonic.modes import EV_OVER_AMU_TO_THZ2, KB
from ..harmonic.thermal import thermal_properties
from .thermal_average import _mean_squares, _stable_modes, _supercell, thermal_displacements


@dataclass
class CorrectedFreeEnergy:
    """Free energy in eV per primitive cell, relative to the atoms at rest.

    Attributes
    ----------
    temperature
        Temperature in K.
    harmonic
        Vibrational free energy of the phonon model on the wavevector mesh.
    first_order
        `harmonic` plus the average difference between the energies and those
        of the model. With `quantum=True` its expected value is an upper bound
        of the free energy, up to the change from the supercell to the mesh.
    first_order_error
        Standard error of `first_order`.
    free_energy
        Free energy with the full classical correction, or None with `quantum=True`.
    error
        Standard error of `free_energy` from the number of samples, or None.
        It does not contain the classical treatment of the correction or
        wells that the displacements never reach.
    effective_samples
        Effective number of supercells in the weighted average, or None.
    displacements
        Displacements in Å, shape (samples, cells, atoms, 3).
    energies
        Energies in eV per supercell, relative to the undisplaced one.
    """

    temperature: float
    harmonic: float
    first_order: float
    first_order_error: float
    free_energy: float | None
    error: float | None
    effective_samples: float | None
    displacements: np.ndarray
    energies: np.ndarray


def corrected_free_energy(model, energies, supercell, mesh, temperature, *, samples=100, quantum=False, seed=0,
                          data=None):
    r"""Correct the free energy of a phonon model with the energies of displaced supercells.

    The supercells are displaced as in the thermal vibrations of the model.
    The difference between their energies and the harmonic energies of the
    model gives the correction. It contains all orders of the potential.

    Parameters
    ----------
    model
        `HarmonicModel` without unstable modes, usually `harmonic` of
        self-consistent phonons at the same temperature on the mesh of the supercell.
    energies
        Function `energies(S, u)` that returns the energy in eV of the
        supercell S with displacements u in Å of shape (cells, atoms, 3). It
        is called once more with zero displacements. With None only `data` are used.
    supercell
        Integer 3×3 matrix or three divisions.
    mesh
        Three divisions of the wavevector mesh for the free energy of the
        model. A finer mesh than the supercell adds the long waves with the
        frequencies of the model.
    temperature
        Temperature in K.
    samples
        Number of displaced supercells.
    quantum
        False displaces the atoms as in classical vibrations and gives the
        full correction. True includes the zero-point motion and gives only
        `first_order`.
    seed
        Seed of the random displacements.
    data
        Displacements from `thermal_displacements` with the same model,
        supercell, temperature and `quantum` and with `floor=0`, and the
        energies of the supercells minus that of the undisplaced one. New
        samples in addition need another `seed`.

    Returns
    -------
    CorrectedFreeEnergy
        Free energy to first order and with the full correction, with standard errors.

    Notes
    -----
    With the energy difference :math:`\delta V=V-V_\mathrm{harm}` of a
    supercell of N primitive cells and averages over the vibrations of the model,

    .. math:: F_1 = F_\mathrm{harm} + \frac{1}{N}\langle\delta V\rangle, \qquad
        F = F_\mathrm{harm} - \frac{k_B T}{N} \ln\left\langle e^{-\delta V/k_B T}\right\rangle .

    :math:`F_\mathrm{harm}` is the quantum free energy of the phonons. The
    second formula treats only the correction classically. Its average has the
    weights :math:`w=e^{-\delta V/k_B T}`. The function warns if the effective
    number of supercells is below 20 or below a tenth of all, or if the
    largest weights have a tail index above 0.7. The index is defined by
    `Vehtari and co-workers <https://jmlr.org/papers/v25/19-556.html>`_.

    A well that no displacement reaches leaves no trace in the weights. To
    find it, repeat the calculation with another model, for example a softer
    one, and compare. With `mesh` equal to the supercell the result does not
    depend on the model, apart from the classical treatment of the correction.
    """
    supercell = _supercell(supercell)
    if not np.isfinite(temperature) or temperature < 0 or (temperature == 0 and not quantum):
        raise ValueError("expected a positive temperature in K, or zero with `quantum=True`")
    if energies is None and data is None:
        raise ValueError("expected an energy function or data")
    if energies is not None and (not isinstance(samples, (int, np.integer)) or samples < 1):
        raise ValueError("expected a positive number of samples")
    f, vectors, masses = _stable_modes(model, supercell)
    harmonic = thermal_properties(model.crystal, model, mesh, temperature).free_energy[0]
    n, a = len(masses) // (3 * model.crystal.n_atoms), model.crystal.n_atoms
    u, values = np.empty((0, n, a, 3)), np.empty(0)
    if data is not None:
        u, values = np.asarray(data[0], float), np.asarray(data[1], float)
        if u.shape[1:] != (n, a, 3) or values.shape != (len(u),) or not (np.isfinite(u).all() and np.isfinite(values).all()):
            raise ValueError(f"expected finite displacements of shape (samples, {n}, {a}, 3) and one energy for each")
    if energies is not None:
        new = thermal_displacements(model, supercell, temperature, samples, seed=seed, quantum=quantum, floor=0)
        rest = float(energies(supercell, np.zeros((n, a, 3))))
        u = np.concatenate([u, new])
        values = np.concatenate([values, [float(energies(supercell, x)) - rest for x in new]])
        if not np.isfinite(values).all():
            raise ValueError("the energy function returned a value that is not finite")
    if len(u) < 2:
        raise ValueError("expected at least two displaced supercells")
    if len(np.unique(u.reshape(len(u), -1), axis=0)) < len(u):
        raise ValueError("the same displacements occur more than once, use another `seed` for new samples")
    square = ((u.reshape(len(u), -1) * np.sqrt(masses)) @ vectors) ** 2
    square_model = _mean_squares(f, temperature, quantum)
    # The cube root of a mean square is close to normal (Wilson and Hilferty), for each mode and for all together.
    for ratio, count in ((np.mean(square / square_model, axis=0), len(u)), (np.array([np.mean(square / square_model)]), square.size)):
        off = (np.cbrt(ratio) - 1 + 2 / (9 * count)) / np.sqrt(2 / (9 * count))
        worst = abs(off).argmax()
        if abs(off[worst]) > 6:
            raise ValueError(f"the displacements have {ratio[worst]:.3g} times the mean square of this model at {temperature:g} K; use "
                             "`thermal_displacements` with the same model, supercell, temperature and `quantum`, and with `floor=0`")
    if temperature > 0:
        # The other statistics must not describe the displacements better.
        other = _mean_squares(f, temperature, not quantum)
        gain = np.sum(square * (1 / square_model - 1 / other) + np.log(square_model / other)) / 2
        if gain > 7:
            raise ValueError(f"the displacements have {'classical' if quantum else 'quantum'} statistics, use the same `quantum` for both")
    difference = values - square @ f**2 / (2 * EV_OVER_AMU_TO_THZ2)
    first = harmonic + difference.mean() / n
    first_error = difference.std(ddof=1) / np.sqrt(len(u)) / n
    if quantum:
        return CorrectedFreeEnergy(float(temperature), float(harmonic), float(first), float(first_error), None, None, None, u, values)
    kt = KB * temperature
    change, error, effective = _reweight(difference, kt)
    return CorrectedFreeEnergy(float(temperature), float(harmonic), float(first), float(first_error), float(harmonic + change / n),
                               float(error / n), float(effective), u, values)


def _reweight(difference, kt):
    """Free energy of a change of the potential from its values, standard error and effective number of samples."""
    count, lowest = len(difference), difference.min()
    weights = np.exp(-(difference - lowest) / kt)
    error = kt * weights.std(ddof=1) / weights.mean() / np.sqrt(count)
    effective = weights.sum() ** 2 / (weights @ weights)
    index = _tail_index(weights)
    if effective < max(min(20, count / 2), 0.1 * count) or index > 0.7:
        warnings.warn(f"too few supercells contribute to the free energy (effective number {effective:.1f} of {count}, tail index "
                      f"{index:.2f}), so neither it nor its error is reliable; use more samples or a better model",
                      RuntimeWarning, stacklevel=3)
    return lowest - kt * np.log(weights.mean()), error, effective


def _tail_index(weights):
    """Shape of the generalized Pareto distribution of the largest weights, by the method of Zhang and Stephens.

    Above 1/2 the variance of the weights is infinite.
    """
    count = int(min(0.2 * len(weights), 3 * np.sqrt(len(weights))))
    if count < 5:
        return 0.0
    ordered = np.sort(weights)
    x = ordered[-count:] - ordered[-count - 1]
    x = x[x > 1e-12 * ordered[-1]]
    n = len(x)
    if n < 5:
        return 0.0
    grid = 30 + int(np.sqrt(n))
    b = 1 / x[-1] + (1 - np.sqrt(grid / (np.arange(1, grid + 1) - 0.5))) / (3 * x[int(n / 4 + 0.5) - 1])
    b = b[b != 0]
    k = np.log1p(-b[:, None] * x).mean(axis=1)
    likelihood = n * (np.log(-b / k) - k - 1)
    chance = np.exp(likelihood - likelihood.max())
    k = np.log1p(-(b @ chance) / chance.sum() * x).mean()
    # A weak prior at 1/2 steadies the result for few weights.
    return (n * k + 5) / (n + 10)
