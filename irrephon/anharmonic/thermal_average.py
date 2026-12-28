"""Thermal averages of the second irreducible derivatives, from few displaced supercells."""

from dataclasses import dataclass

import numpy as np

from ..derivatives.order import OrderMesh
from ..harmonic.dynamical import eigenvalues_to_thz
from ..harmonic.model import HarmonicModel, as_harmonic, same_crystal
from ..harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H, bose
from ..symmetry.supercell import cells_in_supercell
from .renormalized import self_consistent_phonons


@dataclass
class ThermalPhonons:
    """Self-consistent phonons in the complete potential at one temperature.

    Attributes
    ----------
    temperature
        Temperature in K.
    harmonic
        `HarmonicModel` with the thermally averaged force constants. Use it like any other.
    coefficients
        Sampled part of the averaged irreducible derivatives in eV/Å², in the
        order of `OrderMesh(crystal, supercell, 2)`. The harmonic and quartic
        force constants supply the rest.
    errors
        Their standard errors from the scatter of the samples.
    displacements
        Displacements in Å of all force calculations, shape (samples, cells, atoms, 3).
    forces
        Forces in eV/Å, in the same layout.
    """

    temperature: float
    harmonic: HarmonicModel
    coefficients: np.ndarray
    errors: np.ndarray
    displacements: np.ndarray
    forces: np.ndarray


def _supercell(supercell):
    supercell = np.asarray(supercell)
    if supercell.shape == (3,):
        supercell = np.diag(supercell)
    return supercell.astype(int)


def thermal_displacements(model, supercell, temperature, count, *, seed=0):
    """Random displacements of a supercell with the thermal distribution of a harmonic model.

    Each pattern comes with its mirror image -u. Terms of odd order in the
    potential then cancel from the averaged force constants.

    Parameters
    ----------
    model
        `HarmonicModel` with stable modes, for example from `self_consistent_phonons`.
    supercell
        Integer 3×3 matrix or three divisions.
    temperature
        Temperature in K.
    count
        Even number of patterns.
    seed
        Seed of the random numbers.

    Returns
    -------
    ndarray
        Displacements in Å with shape (count, cells, atoms, 3). The cells follow `cells_in_supercell`.
    """
    if not isinstance(count, (int, np.integer)) or count < 2 or count % 2:
        raise ValueError("expected an even number of patterns, since each has a mirror image")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("expected a nonnegative temperature in K")
    supercell = _supercell(supercell)
    cells = np.asarray(cells_in_supercell(supercell), int)
    n, a = len(cells), model.crystal.n_atoms
    waves = OrderMesh(model.crystal, supercell, 2).points
    phases = np.exp(2j * np.pi * cells @ waves.T) / np.sqrt(n)
    matrices = np.array([model.dynamical(q) for q in waves])
    full = np.einsum("rq,qij,sq->risj", phases, matrices, phases.conj(), optimize=True).real
    values, vectors = np.linalg.eigh(full.reshape(3 * a * n, 3 * a * n))
    masses = np.tile(np.repeat(model.crystal.masses, 3), n)
    uniform = np.sqrt(masses / masses[::3].sum())[:, None] * np.tile(np.eye(3), (a * n, 1))
    keep = np.linalg.norm(uniform.T @ vectors, axis=0) < 0.5
    f = eigenvalues_to_thz(values[keep])
    if keep.sum() != len(values) - 3 or f.min() < 1e-3:
        raise ValueError("the model must have stable modes at all wavevectors of the supercell")
    n_bose = bose(H * f / (KB * temperature)) if temperature > 0 else 0.0
    legs = vectors[:, keep] / np.sqrt(masses)[:, None] * np.sqrt(H * EV_OVER_AMU_TO_THZ2 * (2 * n_bose + 1) / (2 * f))
    # The symmetric square root does not depend on the choice of degenerate eigenvectors.
    half = np.random.default_rng(seed).normal(size=(count // 2, 3 * a * n)) @ (vectors[:, keep] @ legs.T)
    return np.concatenate([half, -half]).reshape(count, n, a, 3)


def taylor_forces(interpolator, displacements):
    """Forces in eV/Å of the cubic or quartic term for displacements of its own supercell."""
    cells, s = interpolator.cells, interpolator.mesh
    n, a, order = len(cells), interpolator.crystal.n_atoms, interpolator.order
    u = np.asarray(displacements, float)
    if u.ndim != 4 or u.shape[1:] != (n, a, 3):
        raise ValueError("displacements do not belong to the supercell of the force constants")
    adjugate = np.rint(n * np.linalg.inv(s)).astype(int)
    lookup = {tuple(adjugate @ c % n): i for i, c in enumerate(cells)}
    moved = np.array([[lookup[tuple(adjugate @ (c + d) % n)] for d in cells] for c in cells])
    # Displacements of all sites as seen from every cell, shape (samples × cells, components).
    seen = u[:, moved].reshape(-1, 3 * n * a)
    out = np.zeros((len(seen), a, 3))
    factor = -1 / np.prod(np.arange(1, order))
    for i in range(a):
        for offset, block in interpolator._chunks(i):
            size = 3 * block.shape[1]
            part = block.reshape(3, size, *([3 * n * a] * (order - 2)))
            value = np.tensordot(part, seen, axes=(-1, 1))
            for _ in range(order - 3):
                value = np.einsum("...cs,sc->...s", value, seen)
            out[:, i] += factor * np.einsum("xcs,sc->sx", value, seen[:, 3 * offset : 3 * offset + size])
    return out.reshape(u.shape)


class _Fit:
    """Symmetry-adapted regression of second derivatives to forces."""

    def __init__(self, crystal, supercell):
        self.model = OrderMesh(crystal, supercell, 2)
        self.cells = np.asarray(cells_in_supercell(supercell), int)
        n, d, count = len(self.cells), 3 * crystal.n_atoms, self.model.count
        self.phases = np.exp(-2j * np.pi * self.model.points @ self.cells.T) / np.sqrt(n)
        self.basis = np.empty((count, n, d, d), complex)
        for k in range(count):
            for key, block in self.model.tensors(np.eye(count)[k]):
                self.basis[k, key[1]] = block

    def waves(self, field):
        """Fourier components, shape (wavevector, sample, component)."""
        return np.einsum("qr,srk->qsk", self.phases, field.reshape(len(field), len(self.cells), -1), optimize=True)

    def harmonic_forces(self, model, u):
        blocks = np.array([model.force_constants(q) for q in self.model.points])
        waves = -np.einsum("qij,qsj->qsi", blocks, self.waves(u))
        return np.einsum("qr,qsi->sri", self.phases.conj(), waves, optimize=True).real.reshape(u.shape)

    def normal(self, u, forces):
        """Normal equations of each sample."""
        response = -np.einsum("kqij,qsj->kqsi", self.basis, self.waves(u), optimize=True)
        left = np.einsum("kqsi,lqsi->skl", response.conj(), response, optimize=True).real
        return left, np.einsum("kqsi,qsi->sk", response.conj(), self.waves(forces), optimize=True).real

    def solve(self, u, forces):
        """Coefficients and their standard errors. The first and second half of `u` are mirror images."""
        left, right = self.normal(u, forces)
        half = len(u) // 2
        left, right = left[:half] + left[half:], right[:half] + right[half:]
        total = left.sum(axis=0)
        if np.linalg.cond(total) > 1e10:
            raise ValueError("too few displaced supercells for the irreducible derivatives")
        x = np.linalg.solve(total, right.sum(axis=0))
        errors = np.full(len(x), np.nan)
        if half > 1:
            scatter = np.linalg.solve(total, (right - left @ x).T)
            errors = np.sqrt(half / (half - 1) * np.sum(scatter**2, axis=1))
        return x, errors


def _mirrored(parts):
    """Join samples whose halves are mirror images, keeping that order."""
    return np.concatenate([p[: len(p) // 2] for p in parts] + [p[len(p) // 2 :] for p in parts])


def thermal_phonons(crystal, pairs, forces, supercell, mesh, temperature, *, quartic=None, cubic=None,
                    samples=8, rounds=3, seed=0, start=None):
    r"""Self-consistent phonons in the complete potential, from forces in displaced supercells.

    The effective force constants are the second derivatives of the potential,
    averaged over the thermal displacements. The irreducible derivatives of
    second, third and fourth order supply the largest part of this average
    without noise. Only the remainder is sampled. It contains all higher
    orders and, at the wavevectors of the supercell, any error of the cubic and
    quartic force constants. Better force constants need fewer samples.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    forces
        Function `forces(S, u)` that returns forces in eV/Å for displacements
        u in Å of the supercell S, both with shape (cells, atoms, 3).
    supercell
        Integer 3×3 matrix or three divisions. That of `cubic` and `quartic`, if given.
    mesh
        Three divisions of the wavevector mesh for the quartic mean field. The
        remainder is averaged over the wavevectors of the supercell.
    temperature
        Temperature in K.
    quartic, cubic
        `OrderInterpolator` of fourth and third order. Without `quartic` the
        whole anharmonic part is sampled.
    samples
        Even number of force calculations in each round.
    rounds
        Number of rounds. Each samples the phonons found by the one before,
        and the final fit uses all samples.
    seed
        Seed of the random displacements.
    start
        `HarmonicModel` for the first round. Needed only if there is no
        `quartic` and the harmonic modes are unstable.

    Returns
    -------
    ThermalPhonons
        Effective model, sampled coefficients and their standard errors.

    Notes
    -----
    .. math:: \Phi^{\mathrm{eff}} = \left\langle \frac{\partial^2 V}{\partial u\,\partial u} \right\rangle
        = \Phi + \tfrac12\,\Phi_4 \langle uu \rangle + \sum_k x_k B_k ,

    where the :math:`B_k` are the symmetry-allowed matrices and the
    coefficients :math:`x_k` are fitted to the forces that remain after the
    terms of second to fourth order are subtracted.
    """
    supercell = _supercell(supercell)
    harmonic = as_harmonic(crystal, pairs)
    known = [(3, cubic), (4, quartic)]
    for order, term in known:
        if term is None:
            continue
        if term.order != order or not same_crystal(crystal, term.crystal) or not np.array_equal(term.mesh, supercell):
            raise ValueError(f"expected order-{order} force constants of the same crystal and supercell")
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("expected at least one round")
    fit = _Fit(crystal, supercell)

    def effective(x):
        model = harmonic
        if x is not None:
            model = HarmonicModel(crystal, harmonic.pairs + fit.model.pairs(x), harmonic.nac)
        if quartic is None:
            return model
        return self_consistent_phonons(crystal, model, quartic, mesh, temperature).harmonic

    trial = effective(None) if start is None else start
    fields, results, remainders = [], [], []
    for number in range(rounds):
        u = thermal_displacements(trial, supercell, temperature, samples, seed=[seed, number])
        f = np.array([forces(supercell, x) for x in u], float)
        if f.shape != u.shape or not np.isfinite(f).all():
            raise ValueError("forces must be finite and have the shape of the displacements")
        rest = f - fit.harmonic_forces(harmonic, u)
        for _, term in known:
            if term is not None:
                rest = rest - taylor_forces(term, u)
        fields, results, remainders = [*fields, u], [*results, f], [*remainders, rest]
        x, errors = fit.solve(_mirrored(fields), _mirrored(remainders))
        trial = effective(x)
    return ThermalPhonons(float(temperature), trial, x, errors, _mirrored(fields), _mirrored(results))
