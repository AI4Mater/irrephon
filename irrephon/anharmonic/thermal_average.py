"""Irreducible derivatives of all orders and phonons at a temperature, from displaced supercells."""

import warnings
from dataclasses import dataclass
from math import ceil, factorial

import numpy as np

from ..derivatives.design import OrderCell
from ..derivatives.interpolate import OrderInterpolator
from ..derivatives.order import OrderMesh
from ..harmonic.dynamical import eigenvalues_to_thz
from ..harmonic.interpolate import mesh_points
from ..harmonic.model import HarmonicModel, as_harmonic
from ..harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H, bose
from ..symmetry.supercell import cells_in_supercell
from .renormalized import scph_from_force_constants


@dataclass
class SelfConsistentFit:
    """Self-consistent phonons and the irreducible derivatives fitted to forces at one temperature.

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
    condition
        Condition number of the fit with columns of equal norm. It bounds the
        amplification of relative errors of the forces.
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
    condition: float
    displacements: np.ndarray
    forces: np.ndarray


def _supercell(supercell):
    """Integer supercell matrix with at most one million cells, from a matrix or three divisions."""
    supercell = np.asarray(supercell)
    if np.isrealobj(supercell):
        supercell = supercell.astype(float)
        if supercell.shape == (3,) and np.all(supercell > 0):
            supercell = np.diag(supercell)
        if supercell.shape == (3, 3) and np.all(abs(supercell) < 1e6) and np.all(supercell == np.rint(supercell)):
            # Python integers are exact, a floating-point determinant is not.
            a, b, c = supercell.astype(int).tolist()
            size = sum(a[i] * (b[i - 2] * c[i - 1] - b[i - 1] * c[i - 2]) for i in range(3))
            if 0 < abs(size) <= 10**6:
                return supercell.astype(int)
    raise ValueError("expected three positive integer divisions or an invertible integer 3×3 supercell matrix")


def _lattice_waves(supercell):
    """Wavevectors of a supercell and their phases in each cell."""
    points = np.array(mesh_points(supercell))
    cells = np.asarray(cells_in_supercell(supercell), int)
    return points, np.exp(2j * np.pi * cells @ points.T) / np.sqrt(len(cells))


def _supercell_modes(model, supercell):
    """Frequencies in THz of all modes of a supercell but the uniform translations.

    Returns the frequencies, the eigenvectors as columns and the masses for all components.
    """
    points, phases = _lattice_waves(supercell)
    n, a = len(points), model.crystal.n_atoms
    matrices = np.array([model.dynamical(q) for q in points])
    full = np.einsum("rq,qij,sq->risj", phases, matrices, phases.conj(), optimize=True).real
    full = full.reshape(3 * a * n, 3 * a * n)
    masses = np.tile(np.repeat(model.crystal.masses, 3), n)
    uniform = np.sqrt(masses / masses[::3].sum())[:, None] * np.tile(np.eye(3), (a * n, 1))
    # Move the three uniform translations away from all other modes and leave them out.
    values, vectors = np.linalg.eigh(full + 10 * max(abs(full).sum(axis=1).max(), 1e-6) * uniform @ uniform.T)
    return eigenvalues_to_thz(values[:-3]), vectors[:, :-3], masses


def _stable_modes(model, supercell):
    """The modes of a supercell, for models with a finite free energy."""
    f, vectors, masses = _supercell_modes(model, supercell)
    if f.min() <= 1e-2:
        raise ValueError(f"mode at {f.min():.4g} THz in the supercell, give self-consistent phonons without unstable modes")
    uniform = np.tile(np.eye(3), (model.crystal.n_atoms, 1)) * np.sqrt(np.repeat(model.crystal.masses, 3) / model.crystal.masses.sum())[:, None]
    if eigenvalues_to_thz(np.linalg.norm(model.dynamical([0, 0, 0]) @ uniform, axis=0)).max() > 1e-2:
        raise ValueError("the uniform translations of the model have a frequency, apply `enforce_invariance` to its force constants")
    return f, vectors, masses


def _mean_squares(f, temperature, quantum):
    """Mean squares in amu Å² of normal coordinates with frequencies in THz."""
    if not quantum:
        return KB * temperature * EV_OVER_AMU_TO_THZ2 / f**2
    n_bose = bose(H * f / (KB * temperature)) if temperature > 0 else 0.0
    return H * EV_OVER_AMU_TO_THZ2 * (2 * n_bose + 1) / (2 * f)


def thermal_displacements(model, supercell, temperature, count, *, seed=0, quantum=True, floor=0.1):
    """Random displacements of a supercell with the thermal distribution of a harmonic model.

    An unstable mode gets the amplitude of a stable mode with the same
    absolute frequency.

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
    quantum
        Include the zero-point motion. False gives classical vibrations.
    floor
        Lowest frequency for the size of the displacements, as a fraction of
        the median frequency. It limits the displacements of very soft modes.
        Use 0 for `corrected_free_energy`.

    Returns
    -------
    ndarray
        Displacements in Å with shape (count, cells, atoms, 3). The cells follow `cells_in_supercell`.
    """
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("expected a positive number of displaced supercells")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("expected a nonnegative temperature in K")
    if not np.isfinite(floor) or floor < 0:
        raise ValueError("expected a nonnegative floor")
    f, vectors, masses = _supercell_modes(model, _supercell(supercell))
    f = abs(f)
    if np.median(f) < 1e-3:
        raise ValueError("most modes have no stiffness, give a harmonic model that sets the size of the displacements")
    f = np.maximum(f, floor * np.median(f))
    if f.min() < 1e-3:
        raise ValueError("a mode has no stiffness, use a positive floor")
    legs = vectors / np.sqrt(masses)[:, None] * np.sqrt(_mean_squares(f, temperature, quantum))
    # The symmetric square root does not depend on the choice of degenerate eigenvectors.
    normal = np.random.default_rng(seed).normal(size=(count, len(masses)))
    return (normal @ (vectors @ legs.T)).reshape(count, -1, model.crystal.n_atoms, 3)


def _harmonic_forces(model, supercell, u):
    points, phases = _lattice_waves(supercell)
    blocks = np.array([model.force_constants(q) for q in points])
    waves = np.einsum("rq,srj->sqj", phases.conj(), u.reshape(len(u), len(points), -1), optimize=True)
    return -np.einsum("rq,qij,sqj->sri", phases, blocks, waves, optimize=True).real.reshape(u.shape)


class _JointFit:
    """Forces of displaced supercells as a linear function of the irreducible derivatives of several orders."""

    def __init__(self, crystal, supercell, order):
        self.models = {n: OrderMesh(crystal, supercell, n) for n in range(2, order + 1)}
        self.cells = {n: OrderCell(m, supercell) for n, m in self.models.items()}
        # The forces on all atoms of a supercell add up to zero.
        self.width = 3 * crystal.n_atoms * len(self.models[2].points)
        self.equations = self.width - 3
        if not self.equations:
            raise ValueError("a supercell with one atom has no relative displacements")

    def needed(self, order):
        """Lower bound of the number of supercells, from as many equations as unknowns."""
        return ceil(sum(self.models[n].count for n in range(2, order + 1)) / self.equations)

    def rows(self, u):
        """Force per irreducible derivative for each order, shape (samples, components, derivatives)."""
        return {
            n: cell.design(np.repeat(u[:, None], n - 1, axis=1)).reshape(len(u), self.width, self.models[n].count) / factorial(n - 1)
            for n, cell in self.cells.items()
        }

    def check(self, u, order):
        """Require that displacements determine all derivatives up to an order."""
        self.solve(self.rows(u), np.zeros((len(u), self.width)), order)

    def solve(self, rows, forces, order):
        """Ordinary least squares for all derivatives up to an order at once."""
        orders = range(2, order + 1)
        matrix = np.concatenate([rows[n] for n in orders], axis=2)
        matrix = matrix.reshape(-1, matrix.shape[2])
        # Equal column norms improve the numerical accuracy and do not change the solution.
        scale = np.linalg.norm(matrix, axis=0)
        scale[scale == 0] = 1
        x, _, rank, sv = np.linalg.lstsq(matrix / scale, forces.ravel(), rcond=1e-10)
        if rank < len(x):
            raise ValueError(f"{len(forces)} displaced supercells determine only {rank} of {len(x)} irreducible derivatives")
        x = x / scale
        rest = forces.ravel() - matrix @ x
        ends = np.cumsum([self.models[n].count for n in orders])
        return dict(zip(orders, np.split(x, ends[:-1]), strict=True)), rest, sv[0] / sv[-1]


def scph_from_forces(crystal, pairs, forces, supercell, mesh, temperature, *, order=4, samples=None,
                     rounds=3, seed=0, data=None):
    r"""Self-consistent phonons from the forces in a few displaced supercells.

    One least-squares fit gives the irreducible derivatives of second, third
    and fourth order for all irreps at once. The force constants needed for
    `harmonic` follow from them by `scph_from_force_constants`. No anharmonic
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
        number of unknowns divided by the number of independent force components.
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
    SelfConsistentFit
        Effective phonons with the fitted cubic and quartic force constants.

    Notes
    -----
    The fit minimizes

    .. math:: \sum \left| F + \Phi\,u + \tfrac12\,\Phi_3\,u u + \tfrac16\,\Phi_4\,u u u \right|^2

    over the irreducible derivatives in :math:`\Phi`, :math:`\Phi_3` and
    :math:`\Phi_4`. A round with too few calculations for the highest order
    uses the highest one that they determine, or keeps the phonons of the
    round before.

    The final fit uses the samples of all rounds with equal weights. If terms
    above fourth order matter, pass the last `harmonic` as `pairs` in a second
    call, so that all samples have the size of the converged vibrations.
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
        if new.shape[1:] != shape or values.shape != new.shape or not np.isfinite([new, values]).all():
            raise ValueError(f"finite displacements and forces must have the shape (samples, {shape[0]}, {shape[1]}, 3)")
        u, f = np.concatenate([u, new]), np.concatenate([f, values])
        part = fit.rows(new)
        rows = part if rows is None else {n: np.concatenate([rows[n], part[n]]) for n in rows}

    def solve(last):
        # Ask for a margin above the bare minimum before a round uses a higher order.
        top = max([n for n in range(2, order + 1) if len(u) >= 1.2 * fit.needed(n)], default=2)
        top = order if last else top
        rest = f - _harmonic_forces(harmonic, supercell, u)
        x, left, condition = fit.solve(rows, rest, top)
        terms = {n: OrderInterpolator(fit.models[n], x[n]) if n <= top else None for n in (3, 4)}
        model = HarmonicModel(crystal, harmonic.pairs + fit.models[2].pairs(x[2]), harmonic.nac)
        if terms[4] is not None:
            model = scph_from_force_constants(crystal, model, terms[4], mesh, temperature).harmonic
        return model, terms, x, np.sqrt(np.mean(left**2) / np.mean(f**2)), condition

    def improve(model):
        try:
            return solve(False)[0]
        except ValueError:
            return model  # too few calculations so far

    if data is not None:
        add(*data)
    total = len(u) + (0 if forces is None else samples)
    if total < fit.needed(order):
        raise ValueError(f"order {order} needs at least {fit.needed(order)} force calculations, got {total}")
    if forces is not None:
        # Find out before the first force calculation if this number is too small.
        fit.check(np.concatenate([u, thermal_displacements(harmonic, supercell, temperature, samples, seed=seed)]), order)
        model = harmonic if data is None else improve(harmonic)
        for number, count in enumerate(len(x) for x in np.array_split(np.arange(samples), rounds)):
            if count:
                new = thermal_displacements(model, supercell, temperature, count, seed=[seed, number])
                add(new, [forces(supercell, x) for x in new])
                if number < rounds - 1:
                    model = improve(model)
    model, terms, x, residual, condition = solve(True)
    if condition > 1e4:
        warnings.warn(f"the condition number {condition:.3g} of the fit is large, increase the number of samples", RuntimeWarning, stacklevel=2)
    return SelfConsistentFit(float(temperature), model, terms[3], terms[4], x, float(residual), float(condition), u, f)
