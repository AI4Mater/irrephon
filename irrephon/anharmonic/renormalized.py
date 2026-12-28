"""Phonons at a temperature as harmonic models: self-consistent or with perturbative shifts."""

from dataclasses import dataclass

import numpy as np

from ..harmonic.dynamical import Pair, eigenvalues_to_thz
from ..harmonic.interpolate import shortest_images
from ..harmonic.model import HarmonicModel, as_harmonic, same_crystal
from ..harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H, bose, occupation
from ..symmetry.mechanical import atom_map, cartesian_rotation
from ..symmetry.operations import grid_symmetry
from ..symmetry.supercell import cells_in_supercell
from .self_energy import bubble_kernel, vertex


@dataclass
class SelfConsistentPhonons:
    """Phonons in the mean field of all forces up to fourth order at one temperature.

    Attributes
    ----------
    temperature
        Temperature in K.
    harmonic
        `HarmonicModel` with the effective force constants. Use it like any other.
    free_energy
        Variational Helmholtz energy in eV per primitive cell, relative to the atoms at rest.
    entropy
        Entropy in eV/K per primitive cell.
    iterations
        Number of iterations.
    """

    temperature: float
    harmonic: HarmonicModel
    free_energy: float
    entropy: float
    iterations: int


class _MeanField:
    """Force constants ½ Φ₄⟨uu⟩ from the displacement correlations of a harmonic model."""

    def __init__(self, crystal, quartic, mesh, order=4):
        if quartic.order != order or not same_crystal(crystal, quartic.crystal):
            raise ValueError(f"expected {'third' if order == 3 else 'fourth'}-order force constants of the same crystal and masses")
        mesh = np.asarray(mesh)
        if mesh.shape != (3,) or not np.issubdtype(mesh.dtype, np.integer) or np.any(mesh <= 0):
            raise ValueError("expected three positive integer mesh divisions")
        self.crystal, self.quartic = crystal, quartic
        self.points = np.indices(tuple(mesh)).reshape(3, -1).T / mesh
        self.roots = np.sqrt(np.repeat(crystal.masses, 3))
        a, n = crystal.n_atoms, len(quartic.cells)
        # Phases from an atom in cell 0 to every site, averaged over its shortest images.
        self.phases = np.stack([quartic.phases(q) for q in self.points]).reshape(len(self.points), a, n, a)
        # Cell of the difference between two sites, modulo the supercell.
        adjugate = np.rint(n * np.linalg.inv(quartic.mesh)).astype(int)
        lookup = {tuple(adjugate @ c % n): i for i, c in enumerate(quartic.cells)}
        self.difference = np.array([[lookup[tuple(adjugate @ (d - c) % n)] for d in quartic.cells] for c in quartic.cells])

    def modes(self, model):
        """Signed frequencies in THz and mass-weighted eigenvectors. Uniform translations get frequency zero."""
        d = np.stack([model.dynamical(q) for q in self.points])
        t = np.repeat(np.sqrt(self.crystal.masses / self.crystal.masses.sum()), 3)[:, None]
        t = t * np.tile(np.eye(3), (self.crystal.n_atoms, 1))
        # Move the translations out of the way of small optical frequencies.
        lift = 10 * max(np.abs(d[0]).sum(axis=1).max(), 1e-6)
        d[0] = d[0] + lift * t @ t.T
        values, vectors = np.linalg.eigh(d)
        overlap = np.linalg.norm(t.T @ vectors[0], axis=0)
        acoustic = np.argsort(-overlap)[:3]
        f = eigenvalues_to_thz(values)
        f[0, acoustic] = 0
        return f, vectors, acoustic

    def correlations(self, model, temperature, floor):
        """⟨u u⟩ in Å² between an atom in cell 0 and every site, shape (atom, 3, cell, atom, 3)."""
        f, vectors, acoustic = self.modes(model)
        size = np.maximum(abs(f), floor)
        n = bose(H * size / (KB * temperature)) if temperature > 0 else 0.0
        square = H * EV_OVER_AMU_TO_THZ2 * (2 * n + 1) / (2 * size)
        square[0, acoustic] = 0
        a = self.crystal.n_atoms
        legs = vectors / self.roots[:, None]
        moments = np.einsum("qij,qj,qkj->qik", legs, square, legs.conj(), optimize=True).reshape(-1, a, 3, a, 3)
        # u(R) carries exp(2πi q·R), and the second displacement is conjugated.
        return np.einsum("qatb,qaxby->axtby", self.phases.conj(), moments, optimize=True).real / len(self.points)

    def blocks(self, correlations):
        """½ Φ₄⟨uu⟩ with the layout of the correlations."""
        a, n = self.crystal.n_atoms, len(self.quartic.cells)
        sites = correlations[:, :, self.difference].transpose(2, 0, 1, 3, 4, 5).reshape(n * a, 3, n * a, 3)
        out = np.zeros((a, 3, n * a, 3))
        for i in range(a):
            for offset, block in self.quartic._chunks(i):
                out[i, :, offset : offset + block.shape[1]] = np.tensordot(block, sites, axes=4) / 2
        return out.reshape(a, 3, n, a, 3)

    def springs(self):
        """Unit springs between all atoms, which make every mode stiffer except the uniform translations."""
        a, n = self.crystal.n_atoms, len(self.quartic.cells)
        out = np.full((a, n, a), -1 / (n * a))
        out[range(a), self.difference[0, 0], range(a)] += 1
        return np.einsum("inj,xy->ixnjy", out, np.eye(3))

    def model(self, harmonic, blocks):
        """Harmonic model with added force constants, spread over the shortest images."""
        quartic, a = self.quartic, self.crystal.n_atoms
        pairs = list(harmonic.pairs)
        for index, (i, cell, j) in enumerate(np.ndindex(a, len(quartic.cells), a)):
            phi = blocks[i, :, cell, j] / quartic.counts[index]
            for image in quartic.images[quartic.offsets[index] :][: quartic.counts[index]]:
                pairs.append(Pair(i, j, image, phi))
        return HarmonicModel(harmonic.crystal, pairs, harmonic.nac)


def _next_guess(inputs, outputs, mixing):
    """Anderson mixing of the latest inputs and outputs of a fixed-point iteration."""
    residuals = np.array([y - x for x, y in zip(inputs, outputs, strict=True)])
    if len(inputs) == 1:
        return inputs[0] + mixing * residuals[0]
    steps = np.diff(residuals, axis=0).T
    weights = np.linalg.lstsq(steps, residuals[-1], rcond=1e-8)[0]
    moves = np.diff(np.array(inputs), axis=0).T
    return inputs[-1] + mixing * residuals[-1] - (moves + mixing * steps) @ weights


def scph_from_force_constants(crystal, pairs, quartic, mesh, temperatures, *, cutoff=1e-2, tolerance=1e-7, max_iterations=200):
    r"""Self-consistent phonons from harmonic and quartic force constants, also for unstable harmonic modes.

    These are phonons in the mean field of all forces up to fourth order.
    The effective force constants are the second derivatives of the potential,
    averaged over the vibrations of the same phonons. They minimize the
    variational free energy. The harmonic and quartic terms contribute. The
    cubic term averages to zero while the atoms vibrate around the positions
    of the force constants, which stay fixed. `shifted_phonons` adds the
    frequency shifts due to cubic forces. For the average effect of higher
    orders use `scph_from_forces`.

    The effective frequencies are positive also where the crystal prefers a
    distorted structure. They do not show whether the structure is stable.

    Several temperatures are solved from the highest to the lowest, each from
    the solution before.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        Harmonic force constants, a list of `Pair` in eV/Å² or a `HarmonicModel`.
    quartic
        Fourth-order `OrderInterpolator`.
    mesh
        Three divisions of the wavevector mesh for the mean-square displacements.
    temperatures
        Temperature in K, or a sequence of them.
    cutoff
        Smallest accepted frequency in THz besides the three acoustic modes at Γ.
    tolerance
        Largest change of an effective force constant in eV/Å² at convergence.
    max_iterations
        Largest number of iterations per temperature.

    Returns
    -------
    SelfConsistentPhonons
        Effective model, free energy and entropy, or a list for several temperatures.

    Notes
    -----
    .. math:: \Phi^{\mathrm{eff}} = \Phi + \tfrac12\,\Phi_4 \langle uu \rangle_{\mathrm{eff}}, \qquad
        F = F_{\mathrm{harm}}[\Phi^{\mathrm{eff}}]
        - \tfrac18\,\Phi_4 \langle uu \rangle_{\mathrm{eff}} \langle uu \rangle_{\mathrm{eff}}.

    The last term removes the interaction energy that the harmonic expression
    counts twice. The entropy is that of the effective phonons.
    """
    harmonic = as_harmonic(crystal, pairs)
    wanted = np.atleast_1d(np.asarray(temperatures, float))
    if wanted.ndim != 1 or not len(wanted) or not np.isfinite(wanted).all() or np.any(wanted < 0):
        raise ValueError("expected nonnegative temperatures in K")
    if not np.isfinite(cutoff) or cutoff <= 0 or not tolerance > 0:
        raise ValueError("expected a positive cutoff in THz and a positive tolerance")
    field = _MeanField(crystal, quartic, mesh)
    results, guess = {}, None
    for t in sorted(set(wanted.tolist()), reverse=True):
        results[t], guess = _solve(field, harmonic, t, guess, cutoff, tolerance, max_iterations)
    found = [results[t] for t in wanted.tolist()]
    return found if np.ndim(temperatures) else found[0]


class _State:
    """Trial force constants with their mean field, free energy and entropy at one temperature."""

    def __init__(self, field, harmonic, t, x, cutoff):
        shape = (field.crystal.n_atoms, 3, len(field.quartic.cells), field.crystal.n_atoms, 3)
        self.x, self.model = x, field.model(harmonic, x.reshape(shape))
        f, _, acoustic = field.modes(self.model)
        keep = np.ones_like(f, bool)
        keep[0, acoustic] = False
        self.lowest = f[keep].min()
        self.stable = self.lowest > cutoff
        correlations = field.correlations(self.model, t, cutoff)
        self.y = field.blocks(correlations).ravel()
        self.change = np.max(abs(self.y - x))
        if not self.stable:
            return
        energy, n = H * f[keep], len(field.points)
        free, entropy = energy.sum() / 2, 0.0
        if t > 0:
            reduced = energy / (KB * t)
            logarithm = np.log(-np.expm1(-reduced))
            free += KB * t * logarithm.sum()
            entropy = KB * (reduced * bose(reduced) - logarithm).sum()
        # Mean of the true potential minus that of the trial potential. At x = y this is -y·⟨uu⟩/4.
        self.free = float(free / n + np.vdot(self.y / 2 - x, correlations) / 2)
        self.entropy = float(entropy / n)


def _starts(field, harmonic, t, guess, cutoff):
    """Trial force constants with stable phonons, one or two."""
    springs = field.springs().ravel()
    first = _State(field, harmonic, t, np.zeros(len(springs)) if guess is None else guess, cutoff)
    if first.stable:
        yield first
        return
    # A stronger mean field is close to the solution for deep wells. Coupled modes can make it useless.
    for power in range(20):
        state = _State(field, harmonic, t, 2**power * first.y, cutoff)
        if state.stable:
            yield state
            break
    # Uniform springs stabilize any crystal.
    for power in range(24):
        state = _State(field, harmonic, t, first.x + 0.1 * 2**power * springs, cutoff)
        if state.stable:
            yield state
            break


def _solve(field, harmonic, t, guess, cutoff, tolerance, max_iterations):
    """Minimum of the free energy, from the first start that leads to it."""
    problem = "found no stable trial force constants, check the harmonic force constants"
    for start in _starts(field, harmonic, t, guess, cutoff):
        state, iterations, problem = _descend(field, harmonic, t, start, cutoff, tolerance, max_iterations)
        if problem is None:
            return SelfConsistentPhonons(t, state.model, state.free, state.entropy, iterations), state.x
    raise ValueError(problem)


def _descend(field, harmonic, t, state, cutoff, tolerance, max_iterations):
    """Minimum of the free energy over stable trial force constants, or the reason why it was not reached.

    A step is accepted only if the trial phonons stay stable and their free
    energy does not rise. Where mixing fails, as for very soft modes whose
    amplitude depends strongly on the force constants, a Newton step follows.
    """
    inputs, outputs = [], []
    for iteration in range(1, max_iterations + 1):
        if state.change < tolerance:
            return state, iteration, None
        inputs, outputs = [*inputs, state.x][-6:], [*outputs, state.y][-6:]
        limit = state.free + 1e-10
        new = _State(field, harmonic, t, _next_guess(inputs, outputs, 0.5), cutoff)
        if not new.stable or new.free > limit or new.change > 0.9 * state.change:
            inputs, outputs = [], []
            # The Newton step can point uphill far from the minimum, the mean field never does.
            newton = _newton_direction(field, harmonic, t, state, cutoff)
            for direction, smallest in ((newton, 1e-3), (state.y - state.x, 1e-8)):
                new = _line_step(field, harmonic, t, state, direction, smallest, limit, cutoff)
                if new is not None:
                    break
            else:
                return state, iteration, (f"found no self-consistent phonons with frequencies above {cutoff:g} THz at {t:g} K, "
                                          f"the lowest reached {state.lowest:.3g} THz")
        state = new
    return state, max_iterations, (f"no self-consistent phonons at {t:g} K after {max_iterations} iterations, "
                                   f"largest change {state.change:.2g} eV/Å²")


def _line_step(field, harmonic, t, state, direction, smallest, limit, cutoff):
    """First of the steps 1, ½, ¼, … that keeps the phonons stable and the free energy below a limit, or None."""
    step = 1.0
    while step > smallest:
        new = _State(field, harmonic, t, state.x + step * direction, cutoff)
        if new.stable and new.free <= limit:
            return new
        step /= 2
    return None


def _newton_direction(field, harmonic, t, state, cutoff, size=8):
    """Change of the trial force constants that makes them equal to their mean field, to first order.

    Few modes are very soft, so a small Krylov space of the linear equation is enough.
    """
    residual = state.y - state.x
    basis, images = [residual / np.linalg.norm(residual)], []
    for _ in range(size):
        v = basis[-1]
        # Small against the stiffness of the softest mode, but large against rounding errors.
        h = 5e-3 * min(1.0, state.lowest**2 / EV_OVER_AMU_TO_THZ2 * field.roots.min() ** 2) / abs(v).max()
        ahead, behind = (_State(field, harmonic, t, state.x + sign * h * v, cutoff).y for sign in (1, -1))
        slope = (ahead - behind) / (2 * h)
        images.append(v - slope)
        weights = np.linalg.lstsq(np.array(images).T, residual, rcond=None)[0]
        rest = images[-1].copy()
        for _ in range(2):
            for b in basis:
                rest -= (b @ rest) * b
        left = residual - np.array(images).T @ weights
        if np.linalg.norm(left) < 1e-3 * np.linalg.norm(residual) or np.linalg.norm(rest) < 1e-8 * np.linalg.norm(images[-1]):
            break
        basis.append(rest / np.linalg.norm(rest))
    return weights @ np.array(basis[: len(weights)])


def shifted_phonons(engine, temperatures, *, epsilon, quartic=None, symmetry=True, symmetry_rtol=1e-4):
    r"""Harmonic models whose frequencies contain the shifts of `SelfEnergy.shifts`.

    The shifts are calculated on the mesh of `engine` and added to the force
    constants, which are then interpolated to all wavevectors. Eigenvectors
    and group velocities change with them. Pass a result to `SelfEnergy` for
    linewidths and thermal conductivity with shifted phonons.

    Parameters
    ----------
    engine
        `SelfEnergy` with the harmonic and cubic force constants and the mesh.
    temperatures
        Temperature in K, or a sequence of them.
    epsilon
        Broadening of the bubble poles in THz.
    quartic
        Fourth-order `OrderInterpolator` for the loop. Leave it out only if
        the harmonic model of `engine` contains the loop already, as that of
        `scph_from_force_constants` does.
    symmetry
        Calculate the bubble at symmetry-distinct wavevectors only.
    symmetry_rtol
        Largest accepted symmetry error, see `HarmonicModel.check_symmetry`.

    Returns
    -------
    HarmonicModel
        One model, or a list for several temperatures.

    Notes
    -----
    Between two modes i and j of one wavevector the shift is the matrix

    .. math:: \Delta_{ij} = \tfrac12 \left[ \Delta_{ij}(f_i) + \Delta_{ij}(f_j) \right], \qquad
        \mathcal{D}_{ij} \to f_i^2\,\delta_{ij} + 2\sqrt{f_i f_j}\,\Delta_{ij} .

    Its diagonal is the shift of `SelfEnergy.shifts`.
    """
    wanted = np.atleast_1d(np.asarray(temperatures, float))
    if wanted.ndim != 1 or not len(wanted) or not np.isfinite(wanted).all() or np.any(wanted < 0):
        raise ValueError("expected nonnegative temperatures in K")
    crystal, points, nq = engine.crystal, engine.points, engine.nq
    grid = grid_symmetry(crystal, engine.mesh) if symmetry else None
    rows = np.arange(nq) if grid is None else grid.representatives
    if grid is not None:
        operations = {op.rotation.tobytes(): op for op in grid.operations}.values()
        engine.harmonic.check_symmetry(operations, rtol=symmetry_rtol)
        engine.cubic.check_symmetry(operations, rtol=symmetry_rtol)
    modes = [engine._modes(p) for p in points]
    roots = np.sqrt(np.repeat(crystal.masses, 3))[:, None]
    optical, z = modes[0]
    inverse = np.divide(1.0, optical, out=np.zeros_like(optical), where=optical > engine.cutoff)

    # Mean force of the vibrations on the optical modes at Γ.
    drive = np.zeros((len(wanted), len(optical)), complex)
    for p, (f, legs) in zip(points, modes, strict=True):
        tensor = engine.cubic.tensor([-p, p, np.zeros(3)], packing=engine._packing)
        square = np.stack([2 * occupation(f, t, engine.cutoff) + 1 for t in wanted])
        drive += square @ np.einsum("iij->ij", vertex(tensor, [legs.conj(), legs, z], nq))

    added = np.empty((len(rows), len(wanted), len(optical), len(optical)), complex)
    for i, row in enumerate(rows):
        q = points[row]
        f, u = modes[row]
        shift = np.zeros((len(wanted), len(f), len(f)), complex)
        for p in points:
            (a, v), (b, w) = engine._modes(p), engine._modes(q - p)
            tensor = engine.cubic.tensor([-q, p, q - p], packing=engine._packing)
            psi = vertex(tensor, [u.conj(), v, w], nq).reshape(len(f), -1)
            for j, t in enumerate(wanted):
                na, nb = (occupation(x, t, engine.cutoff) for x in (a, b))
                kernel = bubble_kernel(f[:, None, None], a[:, None], b, na[:, None], nb, epsilon).reshape(len(f), -1)
                part = (psi * kernel) @ psi.conj().T
                shift[j] += 9 / H**2 * (part + part.conj().T)
        tensor = engine.cubic.tensor([-q, q, np.zeros(3)], packing=engine._packing)
        static = vertex(tensor, [u.conj(), u, z], nq)
        tadpole = np.einsum("ijn,tn->tij", static, drive.conj() * inverse)
        shift -= 18 / H**2 * (tadpole + tadpole.conj().swapaxes(1, 2))
        # Dual vectors of the modes, u† dual = 1, so that u† Φ u = h Δ.
        square = np.sum(abs(u * roots) ** 2, axis=0)
        dual = np.divide(u * roots**2, square, out=np.zeros_like(u), where=square > 0)
        added[i] = H * dual @ shift @ dual.conj().T

    loops = None if quartic is None else _MeanField(crystal, quartic, engine.mesh)
    results = []
    for j, t in enumerate(wanted):
        blocks = added[:, j] if grid is None else _unfold(crystal, grid, points, added[:, j])
        pairs = engine.harmonic.pairs + _pairs(crystal, engine.mesh, points, blocks)
        model = HarmonicModel(crystal, pairs, engine.harmonic.nac)
        if loops is not None:
            model = loops.model(model, loops.blocks(loops.correlations(engine.harmonic, t, engine.cutoff)))
        results.append(model)
    return results if np.ndim(temperatures) else results[0]


def _pairs(crystal, mesh, points, blocks):
    """Pairs of small force constants Φ(q) on a mesh, all kept so that the acoustic sum rule stays exact."""
    supercell, a = np.diag(mesh), crystal.n_atoms
    cells = np.asarray(cells_in_supercell(supercell), int)
    real = np.tensordot(np.exp(-2j * np.pi * cells @ points.T), blocks, axes=1) / len(points)
    if abs(real.imag).max() > 1e-6 * max(1e-3, abs(real).max()):
        raise ValueError("the shifts violate time reversal")
    out = []
    for cell, matrix in zip(cells, real.real.reshape(-1, a, 3, a, 3), strict=True):
        for i, j in np.ndindex(a, a):
            images = shortest_images(crystal, supercell, cell, i, j)
            out.extend(Pair(i, j, image, matrix[i, :, j] / len(images)) for image in images)
    return out


def _unfold(crystal, grid, points, blocks):
    """Matrices Φ(q) at every mesh point from those at the representatives."""
    a = crystal.n_atoms
    out = np.empty((len(points), 3 * a, 3 * a), complex)
    maps = {}
    for i, (star, op) in enumerate(zip(grid.star, grid.operations, strict=True)):
        key = op.rotation.tobytes()
        if key not in maps:
            images, shifts = atom_map(crystal, op)
            maps[key] = cartesian_rotation(crystal, op), images, np.rint(shifts)
        rotation, images, shifts = maps[key]
        source = blocks[star].reshape(a, 3, a, 3)
        reverse = not np.allclose(grid.rotations[i], rotation)
        # Time reversal takes q to -q and Φ to its complex conjugate.
        q = -points[i] if reverse else points[i]
        phase = np.exp(2j * np.pi * (shifts @ q))
        turned = np.einsum("ij,ajbk,lk->aibl", rotation, source, rotation, optimize=True)
        turned = phase.conj()[:, None, None, None] * turned * phase[:, None]
        block = np.empty_like(turned)
        block[np.ix_(images, range(3), images, range(3))] = turned
        block = block.reshape(3 * a, 3 * a)
        out[i] = block.conj() if reverse else block
    return out
