"""Corrected free energies against exact levels, integrals and thermodynamic integration."""

import unittest
import warnings

import numpy as np

from irrephon import HarmonicModel, corrected_free_energy, scph_from_force_constants, thermal_displacements
from irrephon.anharmonic.corrected import _tail_index
from irrephon.anharmonic.thermal_average import _supercell_modes
from irrephon.harmonic.dynamical import Pair
from irrephon.harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H
from irrephon.symmetry.supercell import cells_in_supercell

from .test_free_energy import CUBIC, QUARTIC
from .test_gruneisen import spring_pairs
from .test_renormalized import MASS, quartic_oscillator, spread
from .test_thermal_average import MESH, Bonds

ONE = (1, 1, 1)


def oscillators(k):
    """Three independent oscillators per cell, the first with the spring constant k."""
    return HarmonicModel(quartic_oscillator(1.0)[0], spring_pairs(np.zeros((1, 3), int), [np.diag([k, 3.0, 4.0])]))


def energies(well):
    def energy(_, u):
        x, y, z = u[0, 1] - u[0, 0]
        return well(x) + 1.5 * y**2 + 2 * z**2

    return energy


def double_well(barrier, a=0.35):
    """Two wells at -a and a. The energy is zero at the top of the barrier, where the atoms are at rest."""
    return lambda x: barrier * (((x / a) ** 2 - 1) ** 2 - 1)


def triple_well(barrier, a=0.4):
    """Three wells of equal depth at -a, 0 and a."""
    return lambda x: 6.75 * barrier * (x / a) ** 2 * (1 - (x / a) ** 2) ** 2


def exact(well, t, size=1000):
    """Free energy from the levels on a fine grid, with the two harmonic oscillators."""
    total = 0
    for v in (well, lambda x: 1.5 * x**2, lambda x: 2 * x**2):
        x = np.linspace(-2, 2, size)
        hop = H**2 * EV_OVER_AMU_TO_THZ2 / (2 * MASS * (x[1] - x[0]) ** 2)
        e = np.linalg.eigvalsh(np.diag(v(x) + 2 * hop) - hop * (np.eye(size, k=1) + np.eye(size, k=-1)))
        total += e[0] - KB * t * np.log(np.exp(-(e - e[0]) / (KB * t)).sum())
    return total


def self_consistent(well, t):
    """Spring constant equal to the thermal average of the curvature."""
    g, w = np.polynomial.hermite_e.hermegauss(80)
    k = 3.0
    for _ in range(2000):
        s = spread(k, t)
        k = 0.8 * k + 0.2 * (w / w.sum() @ (well(g * np.sqrt(s)) * (g**2 - 1))) / s
    return k


def classical_correction(well, k, t):
    """Exact classical free energy of the well minus that of the spring."""
    x = np.linspace(-3, 3, 60001)
    return -KB * t * np.log(np.exp(-well(x) / (KB * t)).sum() / np.exp(-k * x**2 / (2 * KB * t)).sum())


def bond_energy(bonds):
    """Energy of the bonds, also for many supercells at once."""
    origins = np.asarray(cells_in_supercell(np.diag(MESH)), int)
    lookup = {tuple(r % MESH): i for i, r in enumerate(origins)}
    others = [[lookup[tuple((r + c) % MESH)] for r in origins] for c in bonds.cells]

    def energy(_, u):
        total = 0
        for other, axis, spring in zip(others, bonds.axes, bonds.springs, strict=True):
            d = u[..., other, 1, :] - u[..., :, 0, :]
            s = d @ axis
            total = total + (np.einsum("...i,ij,...j", d, spring, d) / 2 + CUBIC * s**3 / 6 + QUARTIC * s**4 / 24).sum(-1)
        return total

    return energy


class CorrectedFreeEnergyTests(unittest.TestCase):
    def test_no_correction_for_the_model_itself(self):
        model = oscillators(2.0)
        for quantum in (False, True):
            found = corrected_free_energy(model, energies(lambda x: x**2), ONE, ONE, 300.0, samples=30, quantum=quantum)
            wanted = exact(lambda x: x**2, 300.0)
            self.assertLess(abs(found.first_order - wanted), 2e-5)  # error of the grid
            self.assertLess(found.first_order_error, 1e-9)
        self.assertIsNone(found.free_energy)
        found = corrected_free_energy(model, energies(lambda x: x**2), ONE, ONE, 300.0, samples=30)
        self.assertLess(abs(found.free_energy - wanted), 2e-5)
        self.assertAlmostEqual(found.effective_samples, 30, 6)

    def test_double_and_triple_wells(self):
        """The full correction is exact but for the classical treatment, and first order is an upper bound."""
        for well in (double_well(0.02), double_well(0.1), triple_well(0.02), triple_well(0.05)):
            t = 900.0
            k = self_consistent(well, t)
            model, energy = oscillators(k), energies(well)
            found = corrected_free_energy(model, energy, ONE, ONE, t, samples=4000)
            wanted = found.harmonic + classical_correction(well, k, t)
            self.assertLess(found.error, 2e-3)
            self.assertLess(abs(found.free_energy - wanted), 4 * found.error)
            truth = exact(well, t)
            self.assertLess(abs(found.free_energy - truth), 4 * found.error + 2.5e-3)
            first = corrected_free_energy(model, energy, ONE, ONE, t, samples=4000, quantum=True)
            self.assertGreater(first.first_order, truth + 4 * first.first_order_error)
            self.assertLess(abs(found.free_energy - truth), 0.4 * (first.first_order - truth))

    def test_error_describes_the_scatter(self):
        well = double_well(0.05)
        k, t = self_consistent(well, 600.0), 600.0
        model, energy = oscillators(k), energies(well)
        runs = [corrected_free_energy(model, energy, ONE, ONE, t, samples=100, seed=s) for s in range(60)]
        wanted = runs[0].harmonic + classical_correction(well, k, t)
        z = np.array([(r.free_energy - wanted) / r.error for r in runs])
        self.assertLess(abs(z.mean()), 0.5)
        self.assertTrue(0.7 < z.std() < 1.4, z.std())

    def test_a_softer_model_finds_hidden_wells(self):
        """Displacements inside the central well do not show the side wells, but a softer model does."""
        well, t = triple_well(0.1), 300.0
        narrow, wide = (corrected_free_energy(oscillators(k), energies(well), ONE, ONE, t, samples=2000) for k in (self_consistent(well, t), 0.6))
        self.assertGreater(narrow.effective_samples, 1000)
        self.assertGreater(narrow.free_energy - wide.free_energy, 10 * np.hypot(narrow.error, wide.error))
        self.assertLess(abs(wide.free_energy - wide.harmonic - classical_correction(well, 0.6, t)), 4 * wide.error)

    def test_warning(self):
        well = double_well(0.4)
        with self.assertWarnsRegex(RuntimeWarning, "supercells contribute"):
            corrected_free_energy(oscillators(20.0), energies(well), ONE, ONE, 300.0, samples=100)
        with self.assertWarnsRegex(RuntimeWarning, "supercells contribute"):
            corrected_free_energy(oscillators(0.01), energies(well), ONE, ONE, 300.0, samples=2000)

    def test_coupled_modes(self):
        """45 coupled modes of a crystal against thermodynamic integration from the model to the potential."""
        t, kt = 700.0, KB * 700.0
        bonds = Bonds({3: CUBIC, 4: QUARTIC})
        energy = bond_energy(bonds)
        model = scph_from_force_constants(bonds.crystal, bonds.pairs, bonds.interpolator(4), MESH, t).harmonic
        found = corrected_free_energy(model, energy, MESH, MESH, t, samples=3000)
        f, vectors, masses = _supercell_modes(model, np.diag(MESH))
        width = np.sqrt(kt * EV_OVER_AMU_TO_THZ2) / f
        rng, walkers = np.random.default_rng(3), 400

        def difference(c):
            u = c @ (vectors / np.sqrt(masses)[:, None]).T
            return energy(None, u.reshape(walkers, 8, 2, 3)) - ((c / width) ** 2).sum(1) * kt / 2

        integral = 0
        for x, weight in zip(*np.polynomial.legendre.leggauss(3), strict=True):
            c = width * rng.normal(size=(walkers, len(f)))
            now, mean = difference(c), 0
            for step in range(250):
                # This step alone keeps the distribution of the model, so only the difference decides.
                new = 0.8 * c + 0.6 * width * rng.normal(size=c.shape)
                then = difference(new)
                accept = rng.random(walkers) < np.exp(np.minimum(0, (x + 1) / 2 * (now - then) / kt))
                c[accept], now[accept] = new[accept], then[accept]
                mean += now.mean() / 200 if step >= 50 else 0
            integral += weight / 2 * mean
        self.assertLess(abs(found.free_energy - found.harmonic - integral / 8), 4 * found.error)
        self.assertGreater(abs(integral / 8), 10 * found.error)
        self.assertGreater(found.first_order - found.free_energy, 5 * found.error)

    def test_saved_energies(self):
        model, energy = oscillators(2.0), energies(double_well(0.05))
        u = thermal_displacements(model, ONE, 300.0, 200, seed=4, quantum=False, floor=0)
        saved = np.array([energy(None, x) for x in u])
        found = corrected_free_energy(model, None, ONE, ONE, 300.0, data=(u, saved))
        # The energy of the undisplaced supercell drops out.
        direct = corrected_free_energy(model, lambda S, u: energy(S, u) - 7.0, ONE, ONE, 300.0, samples=200, seed=4)
        self.assertAlmostEqual(found.free_energy, direct.free_energy, 12)
        both = corrected_free_energy(model, energy, ONE, ONE, 300.0, samples=100, seed=5, data=(u, saved))
        self.assertEqual((len(both.energies), len(both.displacements)), (300, 300))
        for args in ((oscillators(5.0), ONE, ONE, 300.0), (model, ONE, ONE, 900.0)):
            with self.assertRaisesRegex(ValueError, "times the mean square of this model"):
                corrected_free_energy(args[0], None, *args[1:], data=(u, saved))

    def test_soft_mode(self):
        """A stable mode far below the others keeps its own frequency."""
        model, energy = oscillators(0.005), energies(lambda x: 0.0025 * x**2)
        for t, quantum in ((20.0, False), (300.0, False), (20.0, True)):
            found = corrected_free_energy(model, energy, ONE, ONE, t, samples=50, quantum=quantum)
            self.assertAlmostEqual(found.first_order, found.harmonic, 9)
            self.assertLess(found.first_order_error, 1e-9)

    def test_tail_index(self):
        """Powers of uniform numbers have a known tail index."""
        rng = np.random.default_rng(0)
        for index in (0.3, 0.7, 1.2):
            found = [_tail_index(rng.random(4000) ** -index) for _ in range(40)]
            # 189 weights belong to the tail, and the prior counts as 10 with the value 1/2.
            self.assertLess(abs(np.mean(found) - (189 * index + 5) / 199), 0.05)
        self.assertEqual(_tail_index(np.ones(100)), 0)

    def test_rarely_visited_wells(self):
        """Few samples reach the side wells. The effective number alone lets wrong results pass."""
        well, t = triple_well(0.05), 300.0
        k = self_consistent(well, t)
        wanted, wrong, silent, many = classical_correction(well, k, t), 0, 0, 0
        for seed in range(60):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                found = corrected_free_energy(oscillators(k), energies(well), ONE, ONE, t, samples=100, seed=seed)
            if abs(found.free_energy - found.harmonic - wanted) > 3 * found.error:
                wrong += 1
                many += found.effective_samples > 20
                silent += not any("contribute" in str(w.message) for w in caught)
        self.assertGreaterEqual(many, 4)
        self.assertLessEqual(silent, 2)

    def test_few_samples_without_scatter(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            corrected_free_energy(oscillators(2.0), energies(lambda x: x**2), ONE, ONE, 300.0, samples=6)

    def test_unsuitable_input(self):
        model, energy = oscillators(2.0), energies(double_well(0.05))
        u = thermal_displacements(model, ONE, 300.0, 100, quantum=False, floor=0)
        saved = np.array([energy(None, x) for x in u])
        with self.assertRaisesRegex(ValueError, "more than once"):
            corrected_free_energy(model, energy, ONE, ONE, 300.0, samples=100, data=(u, saved))
        with self.assertRaisesRegex(ValueError, "mean square"):
            corrected_free_energy(model, None, ONE, ONE, 300.0, data=(u * np.sqrt([0.25, 1.75, 1]), saved))
        for quantum in (False, True):
            wrong = thermal_displacements(model, ONE, 300.0, 400, quantum=not quantum, floor=0)
            with self.assertRaisesRegex(ValueError, "classical statistics" if quantum else "quantum statistics"):
                corrected_free_energy(model, None, ONE, ONE, 300.0, quantum=quantum, data=(wrong, np.zeros(400)))
        # A spring that holds the crystal in place gives the translations a frequency.
        pairs = [Pair(k, k, np.zeros(3, int), 1e-3 * np.eye(3)) for k in (0, 1)]
        with self.assertRaisesRegex(ValueError, "translations"):
            corrected_free_energy(HarmonicModel(model.crystal, model.pairs + pairs), energy, ONE, ONE, 300.0)

    def test_input(self):
        model, energy = oscillators(2.0), energies(double_well(0.05))
        with self.assertRaisesRegex(ValueError, "without unstable modes"):
            corrected_free_energy(oscillators(-2.0), energy, ONE, ONE, 300.0)
        with self.assertRaisesRegex(ValueError, "positive temperature"):
            corrected_free_energy(model, energy, ONE, ONE, 0.0)
        with self.assertRaisesRegex(ValueError, "energy function or data"):
            corrected_free_energy(model, None, ONE, ONE, 300.0)
        with self.assertRaisesRegex(ValueError, "at least two"):
            corrected_free_energy(model, energy, ONE, ONE, 300.0, samples=1)
        with self.assertRaisesRegex(ValueError, "one energy for each"):
            corrected_free_energy(model, None, ONE, ONE, 300.0, data=(np.zeros((3, 1, 2, 3)), np.zeros(2)))
        with self.assertRaisesRegex(ValueError, "not finite"):
            corrected_free_energy(model, lambda S, u: np.nan, ONE, ONE, 300.0, samples=5)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            zero = corrected_free_energy(model, energy, ONE, ONE, 0.0, samples=50, quantum=True)
        self.assertTrue(np.isfinite(zero.first_order))


if __name__ == "__main__":
    unittest.main()
