"""Free energy of a supercell from samples of its true distribution, with classical or quantum nuclei."""

import warnings
from dataclasses import dataclass
from itertools import product

import numpy as np

from ..harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H
from ..harmonic.thermal import thermal_properties
from .corrected import _reweight
from .elastic import GPA, StrainInvariants, components, tensor
from .thermal_average import _stable_modes, _supercell

START = 4.0  # largest width of the starting points relative to the model
JUMPS, LONGEST = 0.3, 20.0  # share of moves along one coordinate, and their largest width relative to the model

IMPOSSIBLE = 1e8  # energy in kT of a structure that is never accepted


@dataclass
class SampledFreeEnergy:
    """Free energy in eV per primitive cell, relative to the atoms at rest.

    Attributes
    ----------
    temperature
        Temperature in K.
    harmonic
        Vibrational free energy of the phonon model on the wavevector mesh.
    free_energy
        Free energy with the potential in place of the model.
    error
        Standard error of `free_energy`, from independent runs and from
        blocks of each run, whichever is larger.
    closure
        Error in eV of a free-energy difference that is known exactly,
        between the first and the last window. None without `softening`.
    closure_error
        Standard error of `closure`, or None.
    calls
        Number of energy calculations.
    windows
        Weights of the potential and of the model in each window, shape (windows, 2).
    displacements
        Displacements in Å with the distribution of the potential, shape
        (samples, cells, atoms, 3) or with quantum nuclei (samples, beads, cells, atoms, 3).
    energies
        Potential energies in eV per supercell of these samples, relative to
        the undisplaced one, averaged over the beads.
    strains
        Biot strains ε of these samples, shape (samples, 3, 3), or None at fixed cell.
    supercell
        Integer 3×3 matrix.
    """

    temperature: float
    harmonic: float
    free_energy: float
    error: float
    closure: float | None
    closure_error: float | None
    calls: int
    windows: np.ndarray
    displacements: np.ndarray
    energies: np.ndarray
    strains: np.ndarray | None
    supercell: np.ndarray


class _Ladder:
    """Replica exchange between a Gaussian model and a potential.

    A window has the weight a of the potential and the weight b of the model.
    Its distribution is exp(-a V - b M - K), all in units of kT. The model is
    M = Σ m c²/2 and the springs between the beads are K = Σ s c²/2, for the
    normal coordinates c.
    """

    def __init__(self, energy, model, springs, windows, rng, spread=1.0):
        self.energy, self.model, self.springs, self.rng = energy, model, springs, rng
        self.windows = np.asarray(windows, float)
        k = len(self.windows)
        # Starting points that are spread wider than the distribution show whether the runs forget them.
        start = self.windows.sum(axis=1) / rng.uniform(1, spread, size=k) ** 2
        self.c = self.width(start) * rng.normal(size=(k, len(model)))
        self.v, self.m = self.potential(self.c), self.quadratic(self.c)
        self.step = np.full(k, 0.5)
        self.free = np.flatnonzero(springs == 0)
        self.chance = 1 / np.sqrt(model[self.free])
        self.chance /= max(self.chance.sum(), 1e-300)

    def width(self, total):
        return 1 / np.sqrt(np.multiply.outer(total, self.model) + self.springs)

    def quadratic(self, c):
        return c**2 @ self.model / 2

    def potential(self, c):
        return np.array([self.energy(x) for x in c])

    def sweep(self, adapt=False):
        a, b = self.windows.T
        width = self.width(a + b)
        jump = self.rng.random() < JUMPS and len(self.free) > 0
        if jump:
            # Move one coordinate of all beads together, soft ones more often, by up to many times its width.
            new, rows = self.c.copy(), np.arange(len(a))
            mode = self.rng.choice(self.free, size=len(a), p=self.chance)
            new[rows, mode] += width[rows, mode] * np.exp(self.rng.uniform(0, np.log(LONGEST), len(a))) * self.rng.normal(size=len(a))
        else:
            # This move keeps the Gaussian with the stiffness a + b, so only a (V - M) decides.
            step = self.step[:, None]
            new = np.sqrt(1 - step**2) * self.c + step * width * self.rng.normal(size=self.c.shape)
        v, m = self.potential(new), self.quadratic(new)
        change = a * (v - self.v) + (b if jump else -a) * (m - self.m)
        accept = np.log(self.rng.random(len(a))) < -change
        self.c[accept], self.v[accept], self.m[accept] = new[accept], v[accept], m[accept]
        if adapt and not jump:
            self.step = np.clip(self.step * np.exp(0.2 * (np.exp(-np.maximum(change, 0)) - 0.35)), 0.01, 1.0)
        return self.exchange()

    def exchange(self):
        """Offer all pairs of neighbours an exchange, first the even and then the odd ones."""
        rate = np.zeros(len(self.windows) - 1)
        for start in (0, 1):
            for i in range(start, len(rate), 2):
                da, db = self.windows[i] - self.windows[i + 1]
                chance = min(0.0, da * (self.v[i] - self.v[i + 1]) + db * (self.m[i] - self.m[i + 1]))
                rate[i] = np.exp(chance)
                if np.log(self.rng.random()) < chance:
                    for x in (self.c, self.v, self.m):
                        x[[i, i + 1]] = x[[i + 1, i]]
        return rate


def _window_free_energies(windows, v, m):
    """Free energies in kT of all windows relative to the first, from samples of shape (sweeps, windows).

    This is the multistate Bennett acceptance ratio of Shirts and Chodera.
    """
    n = len(v)
    reduced = np.multiply.outer(windows[:, 0], v.ravel()) + np.multiply.outer(windows[:, 1], m.ravel())
    # Start from the acceptance ratio of each pair of neighbours, which has one solution between two bounds.
    da, db = np.diff(windows, axis=0).T
    up, down = (da * v[:, x] + db * m[:, x] for x in (slice(None, -1), slice(1, None)))
    low, high = np.minimum(up, down).min(axis=0) - 1, np.maximum(up, down).max(axis=0) + 1
    for _ in range(100):
        middle = (low + high) / 2
        forward, back = (1 / (1 + np.exp(np.clip(x, -500, 500))) for x in (up - middle, middle - down))
        above = forward.sum(axis=0) > back.sum(axis=0)
        low, high = np.where(above, low, middle), np.where(above, middle, high)
    f = np.append(0, np.cumsum((low + high) / 2))

    def weights(f):
        x = f[:, None] - reduced
        x = np.exp(x - x.max(axis=0))
        x /= x.sum(axis=0)
        return x, x.sum(axis=1)

    w, totals = weights(f)
    for _ in range(500):
        off = abs(totals / n - 1).max()
        if off < 1e-9:
            return f
        # Newton step for the maximum of the likelihood, with the first window fixed, shortened until it improves.
        hessian = np.diag(totals) - w @ w.T
        step = np.zeros(len(f))
        step[1:] = np.linalg.lstsq(hessian[1:, 1:], (n - totals)[1:], rcond=1e-12)[0]
        for size in (1.0, 0.3, 0.1, 0.03):
            trial = f + size * step
            new = weights(trial)
            if abs(new[1] / n - 1).max() < off:
                break
        else:
            trial = f - np.log(np.maximum(totals, 1e-300) / n)
            trial -= trial[0]
            new = weights(trial)
        f, (w, totals) = trial, new
    raise ValueError("the free energies of the windows did not converge, increase `sweeps`")


def _path(softening, points=4):
    """Windows from the model to the potential, on to a softer potential and back to a softer model."""
    mix = np.linspace(0, 1, points)
    windows = [(x, 1 - x) for x in mix]
    if softening > 1:
        steps = max(1, int(np.ceil(2 * np.log(softening))))
        soft = 1 / softening
        windows += [(x, 0.0) for x in np.geomspace(1, soft, steps + 1)[1:]]
        windows += [(soft * x, soft * (1 - x)) for x in mix[-2::-1]]
    return np.array(windows)


def _spaced_ladder(make, windows, sweeps, rounds=8, lowest=0.2):
    """Insert windows until neighbours exchange often enough. Returns the windows and step sizes."""
    for _ in range(rounds):
        ladder = make(windows)
        for _ in range(sweeps // 2):
            ladder.sweep(adapt=True)
        rate = np.mean([ladder.sweep(adapt=True) for _ in range(sweeps)], axis=0)
        low = np.flatnonzero(rate < lowest)
        if not len(low):
            break
        windows = np.insert(windows, low + 1, (windows[low] + windows[low + 1]) / 2, axis=0)
    return ladder.windows, ladder.step


class _System:
    """Supercell in normal coordinates c, with its energy in units of kT."""

    def __init__(self, model, energies, supercell, temperature, beads):
        self.supercell = _supercell(supercell)
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("expected a positive temperature in K")
        if not isinstance(beads, (int, np.integer)) or beads < 1:
            raise ValueError("expected an integer of at least 1 for `beads`")
        f, vectors, self.masses = _stable_modes(model, self.supercell)
        shifts = np.array(list(product((-1, 0, 1), repeat=3)))
        apart = model.crystal.frac[:, None] - model.crystal.frac + shifts[:, None, None]
        apart = np.linalg.norm(apart @ model.crystal.lattice.T, axis=-1)
        self.gap = apart[apart > 1e-6].min()
        self.energies, self.kt, self.beads = energies, KB * temperature, beads
        self.n = len(self.masses) // (3 * model.crystal.n_atoms)
        self.shape = (beads, self.n, model.crystal.n_atoms, 3)
        self.vectors, self.legs = vectors, (vectors / np.sqrt(self.masses)[:, None]).T
        # Normal modes of the ring of beads. The first one moves all beads together.
        ring = 2 * np.eye(beads) - np.roll(np.eye(beads), 1, axis=0) - np.roll(np.eye(beads), -1, axis=0)
        stiffness, self.waves = np.linalg.eigh(ring if beads > 1 else np.zeros((1, 1)))
        self.waves[:, 0] = 1 / np.sqrt(beads)
        self.springs = np.repeat(np.maximum(stiffness, 0) * beads * self.kt / (H**2 * EV_OVER_AMU_TO_THZ2), len(f))
        self.springs[: len(f)] = 0
        self.parabola = np.tile(f**2 / (EV_OVER_AMU_TO_THZ2 * self.kt * beads), beads)
        self.inner, self.cell, self.held, self.fixed = beads * len(f), None, None, ()
        self._rest, self.calls = None, 0

    @property
    def rest(self):
        """Energy of the undisplaced supercell."""
        if self._rest is None:
            still = np.zeros(self.shape[1:])
            self._rest = self.evaluate([still], *([np.zeros((3, 3))] if self.cell is not None or self.fixed else []))
        return self._rest

    def release_strain(self, directions, stiffness, work):
        """Add coordinates of the strain."""
        self.cell = directions, work
        self.parabola = np.append(self.parabola, stiffness)
        self.springs = np.append(self.springs, np.zeros(len(stiffness)))
        # Springs between the beads in eV/Å², for the change of their length with the cell.
        self.bond = self.beads * self.kt**2 / (H**2 * EV_OVER_AMU_TO_THZ2) * self.masses.reshape(self.shape[1:])

    def hold(self, patterns, amplitudes, strain=None):
        """Fix the mass-weighted projection of the mean position of the beads on the patterns, and the strain.

        Returns the logarithm of the Gaussian integral over the held system relative to that of the free one.
        """
        free = np.log(self.parabola + self.springs).sum() / 2
        count = self.vectors.shape[1]
        held = self.vectors.T @ (np.sqrt(self.masses)[:, None] * patterns.reshape(len(patterns), -1).T)
        rest = np.linalg.svd(held, full_matrices=True)[0][:, held.shape[1] :]
        stiffness, turn = np.linalg.eigh(rest.T @ (self.parabola[:count, None] * rest))
        self.held = np.sqrt(self.beads) * held @ amplitudes, rest @ turn
        self.parabola = np.append(stiffness, self.parabola[count:])
        self.springs = np.append(np.zeros(len(stiffness)), self.springs[count:])
        self.inner = len(self.parabola)
        self.fixed = () if strain is None else (strain,)
        return free - np.log(self.parabola + self.springs).sum() / 2

    def from_sites(self, c):
        """Displacements before the strain moves them with the sites."""
        c = c[: self.inner]
        if self.held is not None:
            shift, rest = self.held
            c = np.append(shift + rest @ c[: rest.shape[1]], c[rest.shape[1] :])
        return (self.waves @ c.reshape(self.beads, -1) @ self.legs).reshape(self.shape)

    def displacements(self, c):
        u = self.from_sites(c)
        return u if self.cell is None else u @ (np.eye(3) + self.strain(c))

    def strain(self, c):
        return tensor(self.cell[0] @ c[self.inner :])

    def evaluate(self, u, *strain):
        self.calls += len(u)
        value = float(np.mean([self.energies(self.supercell, x, *strain) for x in u]))
        if value == np.inf:
            return IMPOSSIBLE * self.kt  # overlapping atoms
        if not np.isfinite(value):
            raise ValueError("the energy function returned a value that is not finite")
        return value

    def __call__(self, c):
        if self.cell is None:
            return (self.evaluate(self.displacements(c), *self.fixed) - self.rest) / self.kt
        e = self.strain(c)
        if np.linalg.eigvalsh(e)[0] <= -0.5:
            return IMPOSSIBLE  # no crystal has such a cell
        deform = np.eye(3) + e
        u = self.from_sites(c)
        return (self.evaluate(u @ deform, e) - self.rest) / self.kt + self.load(c)

    def load(self, c):
        """Contributions of the strain in kT that do not belong to the potential."""
        u, deform = self.from_sites(c), np.eye(3) + self.strain(c)
        stretch = np.linalg.slogdet(deform)[1]
        value = self.n * self.cell[1] * np.expm1(stretch) / self.kt
        # The sites carry the displacements with them, which changes the volume element.
        value -= self.beads * (len(self.masses) // 3 - 1) * stretch
        if self.beads > 1:
            springs = [np.sum(self.bond * (x - np.roll(x, 1, axis=0)) ** 2) / 2 for x in (u @ deform, u)]
            value += (springs[0] - springs[1]) / self.kt
        return value

    def spread(self, c):
        """Logarithm of the width of the sampled strains, zero at fixed cell."""
        if self.cell is None:
            return 0.0
        y = c[:, self.inner :]
        return np.linalg.slogdet(np.cov(y.T).reshape(y.shape[1], -1))[1] / 2


@dataclass
class _Run:
    """Results of the ladder in kT: changes of (free energy, closure), errors and the samples of the potential.

    The free energy contains the logarithm of the width of the strains.
    """

    change: np.ndarray
    error: np.ndarray
    windows: np.ndarray
    samples: np.ndarray
    values: np.ndarray


def _sample(system, sweeps, runs, softening, seed):
    """Free energy of the potential relative to the Gaussian model of a system."""
    for name, value, least in (("sweeps", sweeps, 100), ("runs", runs, 2)):
        if not isinstance(value, (int, np.integer)) or value < least:
            raise ValueError(f"expected an integer of at least {least} for `{name}`")
    if not np.isfinite(softening) or softening < 1:
        raise ValueError("expected `softening` of at least 1")
    parabola, springs = system.parabola, system.springs
    if not len(parabola):  # everything is held
        still = np.zeros((1, 0))
        if system(still[0]) >= IMPOSSIBLE / 2:
            raise ValueError("the held structure has an infinite energy")
        return _Run(np.array([system(still[0]), 0.0]), np.zeros(2), np.array([[1.0, 0.0]]), still, np.zeros(1))

    def ladder(windows, number):
        return _Ladder(system, parabola, springs, windows, np.random.default_rng([*np.atleast_1d(seed), number]), START)

    windows, step = _spaced_ladder(lambda w: ladder(w, 0), _path(softening), max(100, sweeps // 10))
    target = int(np.flatnonzero((windows == [1, 0]).all(axis=1))[0])
    known = np.log(windows[-1].sum() * parabola + springs).sum() / 2 - np.log(parabola + springs).sum() / 2
    found, blocks, samples, values, rates = [], [], [], [], []
    for number in range(1, runs + 1):
        chain = ladder(windows, number)
        chain.step = step.copy()
        for _ in range(max(50, sweeps // 5)):
            chain.sweep()
        v, m = np.empty((2, sweeps, len(windows)))
        for i in range(sweeps):
            rates.append(chain.sweep())
            v[i], m[i] = chain.v, chain.m
            samples.append(chain.c[target].copy())
            values.append(chain.v[target])
        own = np.array(samples[-sweeps:])

        def results(v, m, c):
            free = _window_free_energies(windows, v, m)
            return free[target] + system.spread(c), free[-1] - known

        found.append(results(v, m, own))
        parts = np.array_split(np.arange(sweeps), 10)
        left = np.array([results(*(np.delete(x, p, axis=0) for x in (v, m, own))) for p in parts])
        blocks.append(0.9 * ((left - left.mean(axis=0)) ** 2).sum(axis=0))
    found = np.array(found)
    inside = np.sqrt(np.sum(blocks, axis=0)) / runs
    between = found.std(axis=0, ddof=1) / np.sqrt(runs)
    error, mean = np.maximum(inside, between), found.mean(axis=0)
    problems = []
    if np.mean(rates, axis=0).min() < 0.1:
        problems.append("neighbouring windows hardly exchange")
    if between[0] > 3 * inside[0]:
        problems.append("the runs disagree")
    if softening > 1 and abs(mean[1]) > 4 * error[1]:
        problems.append("the known free-energy difference is not reproduced")
    if problems:
        warnings.warn(f"the sampled free energy is not converged: {', '.join(problems)}; increase `sweeps`", RuntimeWarning, stacklevel=3)
    samples = np.array(samples)
    center = system.displacements(np.zeros(len(parabola))).mean(axis=0)
    away = np.array([np.linalg.norm(system.displacements(c).mean(axis=0) - center, axis=-1).max() for c in samples])
    if away.max() > system.gap / 2:
        warnings.warn(f"atoms have left their sites in {np.mean(away > system.gap / 2):.0%} of the samples, so the free energy belongs to more than "
                      "one arrangement of the atoms; without this diffusion in the crystal reduce `softening`", RuntimeWarning, stacklevel=3)
    # The width of all samples together has a smaller bias than the mean of the runs.
    mean[0] += system.spread(samples) - np.mean([system.spread(x) for x in np.split(samples, runs)])
    return _Run(mean, error, windows, samples, np.array(values))


def _separation(x):
    """Distance of two groups of numbers in units of their widths, for the division that makes it largest.

    A Gaussian distribution gives at most about 3.5, two distinct peaks more than 5.
    """
    x, n = np.sort(x), len(x)
    size = np.arange(max(2, n // 50), n - max(2, n // 50) + 1)
    first, second = np.cumsum(x), np.cumsum(x**2)
    left, right = first[size - 1] / size, (first[-1] - first[size - 1]) / (n - size)
    spread = second[size - 1] / size - left**2 + (second[-1] - second[size - 1]) / (n - size) - right**2
    return float(np.max((right - left) / np.sqrt(np.maximum(spread, 1e-300) / 2)))


def _strain_model(crystal, strain, elastic, pressure, scale):
    """Orthogonal strain coordinates, their stiffness times `scale`, and the work of the pressure in eV per cell and unit of ΔV/V."""
    if strain is None:
        raise ValueError("`elastic` and `pressure` need a sampled `strain`")
    if strain not in ("symmetric", "all"):
        raise ValueError('expected `strain` to be None, "symmetric" or "all"')
    elastic = np.asarray(elastic, float)
    if elastic.shape != (6, 6) or not np.isfinite(elastic).all() or not np.allclose(elastic, elastic.T, atol=1e-6 * abs(elastic).max()):
        raise ValueError("a sampled strain needs `elastic`, a symmetric 6×6 matrix in GPa")
    volume = abs(np.linalg.det(crystal.lattice))
    basis = StrainInvariants(crystal, 2, strain == "symmetric").directions
    shear = np.sqrt([1, 1, 1, 2, 2, 2])
    values, vectors = np.linalg.eigh(basis.T @ (shear[:, None] * elastic * shear / GPA) @ basis)
    if values[0] <= 0:
        raise ValueError("the elastic constants describe an unstable cell")
    return basis @ vectors, values * volume * scale, pressure / GPA * volume


def sampled_free_energy(model, energies, supercell, mesh, temperature, *, beads=1, sweeps=1000, runs=4, softening=20.0,
                        strain=None, elastic=None, pressure=0.0, seed=0):
    r"""Free energy of a potential by sampling the distribution of its atoms.

    The supercell moves in the potential itself, so its distribution can have
    several peaks. A series of windows connects the phonon model, whose free
    energy is known, with the potential. All windows are sampled at once and
    exchange their displacements.

    Parameters
    ----------
    model
        `HarmonicModel` without unstable modes, usually `harmonic` of
        self-consistent phonons. It fixes the starting point, not the result.
    energies
        Function `energies(S, u)` that returns the energy in eV of the
        supercell S with displacements u in Å of shape (cells, atoms, 3).
    supercell
        Integer 3×3 matrix or three divisions.
    mesh
        Three divisions of the wavevector mesh for the free energy of the model.
    temperature
        Temperature in K.
    beads
        Number of copies of the supercell in the path integral of the nuclei.
        One bead treats the difference between potential and model
        classically. Increase the number until the result converges.
    sweeps
        Steps of each run. Each step takes one energy per window and bead.
    runs
        Independent runs, which give the error.
    softening
        The windows continue to the potential and the model divided by this
        number. There the atoms cross barriers and find wells far from the
        model. One leaves this part out.
    strain
        None keeps the cell. "symmetric" also samples the strains that preserve
        all symmetry, and "all" samples every strain. The energy function then
        takes the strain as third argument, `energies(S, u, e)`. The cell is
        (1 + e)A, and u are the displacements from the strained sites.
    elastic
        Approximate elastic constants in GPa as a 6×6 Voigt matrix, for the
        strain in the model. They fix the starting point, not the result.
    pressure
        Hydrostatic pressure in GPa for the sampled strain.
    seed
        Seed of the random numbers.

    Returns
    -------
    SampledFreeEnergy
        Free energy with its error, and samples of the true distribution.

    Notes
    -----
    A window with the weights a and b has the distribution
    :math:`e^{-(aV+bV_\mathrm{harm})/k_BT}`. The free energies of all windows
    follow from all samples together by the multistate Bennett acceptance
    ratio. With `softening` s the first window (0, 1) and the last (0, 1/s)
    contain only the model, so their free-energy difference is known. Its
    error is `closure`.

    With `strain` the result is the Gibbs energy at the mean strain, if the
    strains have a Gaussian distribution. The integral over the k strain
    coordinates, with the covariance C of the samples, is divided by :math:`\sqrt{(2\pi)^k\det C}`.
    """
    system = _System(model, energies, supercell, temperature, beads)
    if strain is not None or elastic is not None or pressure:
        system.release_strain(*_strain_model(model.crystal, strain, elastic, pressure, system.n / system.kt))
    harmonic = float(thermal_properties(model.crystal, model, mesh, temperature).free_energy[0])
    run = _sample(system, sweeps, runs, softening, seed)
    samples, n, kt = run.samples, system.n, system.kt
    free, values, strains = harmonic + run.change[0] * kt / n, run.values * kt, None
    if system.cell is not None:
        strains = tensor(samples[:, system.inner :] @ system.cell[0].T)
        free += kt / (2 * n) * np.log(system.parabola[system.inner :]).sum()
        y = samples[:, system.inner :] - samples[:, system.inner :].mean(axis=0)
        if max(_separation(x) for x in (y @ np.linalg.eigh(y.T @ y)[1]).T) > 4.5:
            warnings.warn("the sampled strains have more than one peak, so their mean describes no single phase", RuntimeWarning, stacklevel=2)
        values = values - kt * np.array([system.load(c) for c in samples])
    u = np.array([system.displacements(c) for c in samples])
    closure, closure_error = (run.change[1], run.error[1]) if softening > 1 else (None, None)
    return SampledFreeEnergy(
        temperature=float(temperature), harmonic=harmonic, free_energy=float(free), error=float(run.error[0] * kt / n),
        closure=None if closure is None else float(closure * kt / n), closure_error=None if closure is None else float(closure_error * kt / n),
        calls=system.calls, windows=run.windows, displacements=u[:, 0] if beads == 1 else u, energies=values,
        strains=strains, supercell=system.supercell)


def switched_free_energy(sampled, energies, *, samples=100):
    r"""Free energy of a more accurate potential from samples of a faster one.

    Sample with a machine-learned potential, for example, and give DFT here.

    Parameters
    ----------
    sampled
        `SampledFreeEnergy` of the fast potential.
    energies
        Function with the accurate energies, with the same arguments as the
        one of `sampled_free_energy`. It is called for every bead of the
        samples and once for the undisplaced supercell.
    samples
        Number of samples, taken at equal distances from all runs.

    Returns
    -------
    free_energy, error, effective_samples
        Free energy in eV per primitive cell, its standard error, which
        contains that of `sampled`, and the effective number of samples.

    Notes
    -----
    .. math:: F = F_\mathrm{fast} - \frac{k_B T}{N} \ln\left\langle e^{-(V - V_\mathrm{fast})/k_B T}\right\rangle_\mathrm{fast}
    """
    total = len(sampled.energies)
    if not isinstance(samples, (int, np.integer)) or not 20 <= samples <= total:
        raise ValueError(f"expected between 20 and {total} samples")
    chosen = ((np.arange(samples) + 0.5) * total / samples).astype(int)
    cell = sampled.supercell
    u = sampled.displacements if sampled.displacements.ndim == 5 else sampled.displacements[:, None]
    still = np.zeros(u.shape[2:])
    rest = energies(cell, still) if sampled.strains is None else energies(cell, still, np.zeros((3, 3)))
    values = np.array([
        np.mean([energies(cell, x) if sampled.strains is None else energies(cell, x, sampled.strains[i]) for x in u[i]]) for i in chosen
    ])
    if not np.isfinite(values).all():
        raise ValueError("the energy function returned a value that is not finite")
    kt, n = KB * sampled.temperature, u.shape[2]
    difference = values - rest - sampled.energies[chosen]
    _, error, effective = _reweight(difference, kt)
    if sampled.strains is not None and effective < 10:
        raise ValueError(f"an effective number of {effective:.1f} samples does not determine the width of the strains, sample a closer potential")

    def change(use):
        """Change of the free energy, with that of the width of the strains."""
        lowest = difference[use].min()
        weights = np.exp(-(difference[use] - lowest) / kt)
        value = lowest - kt * np.log(weights.mean())
        if sampled.strains is not None:
            y = components(sampled.strains[chosen][use])
            y = y @ np.linalg.svd(components(sampled.strains), full_matrices=False)[2][: np.linalg.matrix_rank(sampled.strains.reshape(total, -1), tol=1e-9)].T
            new, old = (np.linalg.slogdet(np.cov(y.T, aweights=w).reshape(y.shape[1], -1))[1] for w in (weights, np.ones(len(use))))
            value += kt * (new - old) / 2
        return value

    # Neighbouring samples are not independent, so blocks give a second estimate of the error.
    blocks = np.array_split(np.arange(samples), 10)
    left = np.array([change(np.delete(np.arange(samples), b)) for b in blocks])
    error = max(error, np.sqrt(0.9 * np.sum((left - left.mean()) ** 2)))
    return float(sampled.free_energy + change(np.arange(samples)) / n), float(np.hypot(sampled.error, error / n)), float(effective)


@dataclass
class FreeEnergyLandscape:
    """Free energy of a crystal whose average structure is held, one entry per point.

    Attributes
    ----------
    temperature
        Temperature in K.
    amplitudes
        Amplitudes Q of the patterns, shape (points, patterns).
    strains
        Biot strains of the points, shape (points, 3, 3), or None.
    free_energies
        Free energies in eV per primitive cell, relative to the undistorted atoms at rest.
    errors
        Their standard errors.
    calls
        Number of energy calculations.
    """

    temperature: float
    amplitudes: np.ndarray
    strains: np.ndarray | None
    free_energies: np.ndarray
    errors: np.ndarray
    calls: int


def free_energy_landscape(model, energies, supercell, mesh, temperature, patterns, amplitudes, *, strains=None, beads=1,
                          sweeps=1000, runs=4, softening=20.0, seed=0):
    r"""Free energy as a function of the amplitudes of chosen distortions and of the strain.

    At each point the amplitudes are held, and all other coordinates are
    sampled as in `sampled_free_energy`.

    Parameters
    ----------
    model, energies, supercell, mesh, temperature, beads, sweeps, runs, softening, seed
        As in `sampled_free_energy`.
    patterns
        Displacement patterns p of the supercell, shape (patterns, cells,
        atoms, 3), for example `patterns` of a `Distortion` with its supercell.
        They must not contain a uniform translation.
    amplitudes
        Amplitudes Q of the points, shape (points, patterns). One pattern can
        have a list of numbers.
    strains
        Biot strain of each point, shape (points, 3, 3). The energy function
        then takes the strain e as third argument, `energies(S, u, e)`. The
        cell is (1 + e)A, and u are the displacements in Å from the strained
        sites. The strain does not change the patterns or the amplitudes.

    Returns
    -------
    FreeEnergyLandscape
        Free energies and errors of all points.

    Notes
    -----
    The displacements are :math:`u=\sum_aQ_ap_a+w` with
    :math:`\sum_\kappa m_\kappa\,p_{a\kappa}\cdot w_\kappa=0` for each pattern.
    With quantum nuclei u is the mean position of the beads. The free
    energy leaves out the motion along the k patterns, so that

    .. math:: e^{-NF/k_BT} = \int \sqrt{\det M}\left(\frac{k_BT}{2\pi\hbar^2}\right)^{k/2}
        e^{-NF(Q)/k_BT}\,\mathrm{d}^kQ, \qquad M_{ab}=\sum_\kappa m_\kappa\,p_{a\kappa}\cdot p_{b\kappa} .
    """
    size = (abs(round(np.linalg.det(_supercell(supercell)))), model.crystal.n_atoms, 3)
    patterns = np.asarray(patterns, float)
    if patterns.ndim != 4 or patterns.shape[1:] != size or not np.isfinite(patterns).all() or not len(patterns):
        raise ValueError(f"expected patterns of shape (patterns, {size[0]}, {size[1]}, 3)")
    amplitudes = np.asarray(amplitudes, float)
    if amplitudes.ndim == 1 and len(patterns) == 1:
        amplitudes = amplitudes[:, None]
    if amplitudes.ndim != 2 or amplitudes.shape[1] != len(patterns) or not np.isfinite(amplitudes).all():
        raise ValueError(f"expected amplitudes of shape (points, {len(patterns)})")
    weighted = patterns * np.sqrt(model.crystal.masses)[:, None]
    drift = np.einsum("pcax,a->px", patterns, model.crystal.masses)
    if np.max(abs(drift)) > 1e-6 * np.linalg.norm(weighted) * np.sqrt(size[0] * model.crystal.masses.sum()):
        raise ValueError("the patterns contain a uniform translation")
    if np.linalg.matrix_rank(weighted.reshape(len(patterns), -1), tol=1e-6 * np.linalg.norm(weighted)) < len(patterns):
        raise ValueError("the patterns depend on each other")
    if strains is not None:
        strains = np.asarray(strains, float)
        if strains.shape != (len(amplitudes), 3, 3) or not np.allclose(strains, strains.transpose(0, 2, 1), atol=1e-10):
            raise ValueError("expected one symmetric 3×3 strain for each point")
        if np.linalg.eigvalsh(strains).min() <= -0.5:
            raise ValueError("strain below -0.5 along one direction")
    harmonic = float(thermal_properties(model.crystal, model, mesh, temperature).free_energy[0])
    free, errors, calls = [], [], 0
    for i, amplitude in enumerate(amplitudes):
        system = _System(model, energies, supercell, temperature, beads)
        change = system.hold(patterns, amplitude, None if strains is None else strains[i])
        # The kinetic part of the held coordinates is left out, see the notes.
        change += len(patterns) / 2 * np.log(beads * H**2 * EV_OVER_AMU_TO_THZ2 / system.kt)
        run = _sample(system, sweeps, runs, softening, [seed, i])
        free.append(harmonic + (run.change[0] - change) * system.kt / system.n)
        errors.append(run.error[0] * system.kt / system.n)
        calls += system.calls
    return FreeEnergyLandscape(float(temperature), amplitudes, strains, np.array(free), np.array(errors), calls)
