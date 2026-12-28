"""Irreducible derivatives of all orders and phonons at a temperature, from displaced supercells."""

from dataclasses import dataclass
from math import ceil, factorial

import numpy as np

from ..derivatives.design import OrderCell
from ..derivatives.interpolate import OrderInterpolator
from ..derivatives.order import OrderMesh
from ..harmonic.dynamical import eigenvalues_to_thz
from ..harmonic.model import HarmonicModel, as_harmonic
from ..harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H, bose
from ..symmetry.supercell import cells_in_supercell
from .renormalized import self_consistent_phonons


@dataclass
class ThermalPhonons:
    """Phonons and irreducible derivatives that describe a crystal at one temperature.

    Attributes
    ----------
    temperature
        Temperature in K.
    harmonic
        `HarmonicModel` with the thermally averaged force constants. Use it like any other.
    cubic, quartic
        Fitted `OrderInterpolator` of third and fourth order, or None if the order was not fitted.
    coefficients
        Fitted irreducible derivatives for each order, in the order of
        `OrderMesh`. Those of second order are added to the force constants
        given as input.
    residual
        Part of the forces that the fit leaves over, as a ratio of root mean squares.
    displacements
        Displacements in Å of all force calculations, shape (samples, cells, atoms, 3).
    forces
        Forces in eV/Å, in the same layout.
    """

    temperature: float
    harmonic: HarmonicModel
    cubic: OrderInterpolator | None
    quartic: OrderInterpolator | None
    coefficients: dict
    residual: float
    displacements: np.ndarray
    forces: np.ndarray


def _supercell(supercell):
    supercell = np.asarray(supercell)
    if supercell.shape == (3,):
        supercell = np.diag(supercell)
    return supercell.astype(int)


def _lattice_waves(crystal, supercell):
    """Wavevectors of a supercell and their phases in each cell."""
    points = OrderMesh(crystal, supercell, 2).points
    cells = np.asarray(cells_in_supercell(supercell), int)
    return points, np.exp(2j * np.pi * cells @ points.T) / np.sqrt(len(cells))


def thermal_displacements(model, supercell, temperature, count, *, seed=0):
    """Random displacements of a supercell with the thermal distribution of a harmonic model.

    An unstable mode gets the amplitude of a stable mode with the same
    absolute frequency. Very soft modes are treated as if they had a tenth of
    the median frequency.

    Parameters
    ----------
    model
        `HarmonicModel` of the crystal.
    supercell
        Integer 3×3 matrix or three divisions.
    temperature
        Temperature in K.
    count
        Number of displaced supercells.
    seed
        Seed of the random numbers.

    Returns
    -------
    ndarray
        Displacements in Å with shape (count, cells, atoms, 3). The cells follow `cells_in_supercell`.
    """
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("expected a positive number of displaced supercells")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("expected a nonnegative temperature in K")
    points, phases = _lattice_waves(model.crystal, _supercell(supercell))
    n, a = len(points), model.crystal.n_atoms
    matrices = np.array([model.dynamical(q) for q in points])
    full = np.einsum("rq,qij,sq->risj", phases, matrices, phases.conj(), optimize=True).real
    values, vectors = np.linalg.eigh(full.reshape(3 * a * n, 3 * a * n))
    masses = np.tile(np.repeat(model.crystal.masses, 3), n)
    uniform = np.sqrt(masses / masses[::3].sum())[:, None] * np.tile(np.eye(3), (a * n, 1))
    # Leave out the three uniform translations.
    keep = np.argsort(np.linalg.norm(uniform.T @ vectors, axis=0))[:-3]
    f = abs(eigenvalues_to_thz(values[keep]))
    f = np.maximum(f, 0.1 * np.median(f))
    n_bose = bose(H * f / (KB * temperature)) if temperature > 0 else 0.0
    legs = vectors[:, keep] / np.sqrt(masses)[:, None] * np.sqrt(H * EV_OVER_AMU_TO_THZ2 * (2 * n_bose + 1) / (2 * f))
    # The symmetric square root does not depend on the choice of degenerate eigenvectors.
    normal = np.random.default_rng(seed).normal(size=(count, 3 * a * n))
    return (normal @ (vectors[:, keep] @ legs.T)).reshape(count, n, a, 3)


def _harmonic_forces(model, supercell, u):
    points, phases = _lattice_waves(model.crystal, supercell)
    blocks = np.array([model.force_constants(q) for q in points])
    waves = np.einsum("rq,srj->sqj", phases.conj(), u.reshape(len(u), len(points), -1), optimize=True)
    return -np.einsum("rq,qij,sqj->sri", phases, blocks, waves, optimize=True).real.reshape(u.shape)


class _JointFit:
    """Forces of displaced supercells as a linear function of the irreducible derivatives of several orders."""

    def __init__(self, crystal, supercell, order):
        self.models = {n: OrderMesh(crystal, supercell, n) for n in range(2, order + 1)}
        self.cells = {n: OrderCell(m, supercell) for n, m in self.models.items()}
        # The forces on all atoms of a supercell add up to zero.
        self.equations = 3 * crystal.n_atoms * len(self.models[2].points) - 3

    def needed(self, order):
        """Smallest number of supercells with as many equations as unknowns."""
        return ceil(sum(self.models[n].count for n in range(2, order + 1)) / self.equations)

    def rows(self, u):
        """Force per irreducible derivative for each order, shape (samples, components, derivatives)."""
        return {
            n: cell.design(np.repeat(u[:, None], n - 1, axis=1)).reshape(len(u), -1, self.models[n].count) / factorial(n - 1)
            for n, cell in self.cells.items()
        }

    def solve(self, rows, forces, order):
        """Ordinary least squares for all derivatives up to an order at once."""
        orders = range(2, order + 1)
        matrix = np.concatenate([rows[n] for n in orders], axis=2)
        matrix = matrix.reshape(-1, matrix.shape[2])
        # Equal column norms improve the numerical accuracy and do not change the solution.
        scale = np.linalg.norm(matrix, axis=0)
        x, _, rank, _ = np.linalg.lstsq(matrix / scale, forces.ravel(), rcond=1e-10)
        if rank < len(x):
            raise ValueError(f"the displaced supercells determine only {rank} of {len(x)} irreducible derivatives")
        x = x / scale
        rest = forces.ravel() - matrix @ x
        ends = np.cumsum([self.models[n].count for n in orders])
        return dict(zip(orders, np.split(x, ends[:-1]), strict=True)), rest


def thermal_phonons(crystal, pairs, forces, supercell, mesh, temperature, *, order=4, samples=None,
                    rounds=3, seed=0, data=None):
    r"""Phonons at a temperature from the forces in a few displaced supercells.

    One least-squares fit gives the irreducible derivatives of second, third
    and fourth order for all irreps at once. The force constants needed for
    `harmonic` follow from them by `self_consistent_phonons`. No anharmonic
    force constants are needed as input. The displacements have the size of
    the thermal vibrations, so the fitted derivatives also contain the average
    effect of higher orders.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a
        `HarmonicModel`. They may have unstable modes. They set the size of
        the first displacements, and a polar model keeps its dipole forces.
    forces
        Function `forces(S, u)` that returns forces in eV/Å for displacements
        u in Å of the supercell S, both with shape (cells, atoms, 3). With
        None only `data` are fitted.
    supercell
        Integer 3×3 matrix or three divisions.
    mesh
        Three divisions of the wavevector mesh for the mean-square displacements.
    temperature
        Temperature in K.
    order
        Highest order in the fit, 2, 3 or 4.
    samples
        Total number of force calculations. The default is 1.5 times the
        smallest number that determines all derivatives.
    rounds
        Number of rounds over which the calculations are spread. Each round
        displaces the atoms according to the phonons found so far.
    seed
        Seed of the random displacements.
    data
        Displacements and forces that are calculated already, both with shape
        (samples, cells, atoms, 3). They are added to the fit.

    Returns
    -------
    ThermalPhonons
        Effective phonons with the fitted cubic and quartic force constants.

    Notes
    -----
    The fit minimizes

    .. math:: \sum \left| F + \Phi\,u + \tfrac12\,\Phi_3\,u u + \tfrac16\,\Phi_4\,u u u \right|^2

    over the irreducible derivatives in :math:`\Phi`, :math:`\Phi_3` and
    :math:`\Phi_4`. A round with too few calculations for the highest order
    uses the highest one that they determine.
    """
    supercell = _supercell(supercell)
    harmonic = as_harmonic(crystal, pairs)
    if order not in (2, 3, 4):
        raise ValueError("expected order 2, 3 or 4")
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("expected at least one round")
    if forces is None and data is None:
        raise ValueError("expected a force function or data")
    fit = _JointFit(crystal, supercell, order)
    shape = (abs(round(np.linalg.det(supercell))), crystal.n_atoms, 3)
    samples = ceil(1.5 * fit.needed(order)) if samples is None else samples
    if forces is not None and samples < 1:
        raise ValueError("expected a positive number of samples")
    u, f, rows = np.empty((0, *shape)), np.empty((0, *shape)), None

    def add(new, values):
        nonlocal u, f, rows
        new, values = np.asarray(new, float), np.asarray(values, float)
        if new.shape[1:] != shape or values.shape != new.shape or not np.isfinite(values).all():
            raise ValueError(f"displacements and finite forces must have the shape (samples, {shape[0]}, {shape[1]}, 3)")
        u, f = np.concatenate([u, new]), np.concatenate([f, values])
        part = fit.rows(new)
        rows = part if rows is None else {n: np.concatenate([rows[n], part[n]]) for n in rows}

    def solve(last):
        # Ask for a margin above the bare minimum before a round uses a higher order.
        top = max([n for n in range(2, order + 1) if len(u) >= 1.2 * fit.needed(n)], default=2)
        top = order if last else top
        rest = f - _harmonic_forces(harmonic, supercell, u)
        x, left = fit.solve(rows, rest, top)
        terms = {n: OrderInterpolator(fit.models[n], x[n]) if n <= top else None for n in (3, 4)}
        model = HarmonicModel(crystal, harmonic.pairs + fit.models[2].pairs(x[2]), harmonic.nac)
        if terms[4] is not None:
            model = self_consistent_phonons(crystal, model, terms[4], mesh, temperature).harmonic
        return model, terms, x, np.sqrt(np.mean(left**2) / np.mean(f**2))

    if data is not None:
        add(*data)
    if forces is not None:
        model = harmonic if data is None else solve(False)[0]
        for number, count in enumerate(len(x) for x in np.array_split(np.arange(samples), rounds)):
            if count:
                new = thermal_displacements(model, supercell, temperature, count, seed=[seed, number])
                add(new, [forces(supercell, x) for x in new])
                if number < rounds - 1:
                    model = solve(False)[0]
    if len(u) < fit.needed(order):
        raise ValueError(f"order {order} needs at least {fit.needed(order)} force calculations, got {len(u)}")
    model, terms, x, residual = solve(True)
    return ThermalPhonons(float(temperature), model, terms[3], terms[4], x, float(residual), u, f)
