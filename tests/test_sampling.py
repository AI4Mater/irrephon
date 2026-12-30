"""Free energies of the sampled distribution against exact levels, integrals and other calculations."""

import unittest
import warnings
from math import erf

import numpy as np

from irrephon import (
    HarmonicModel,
    corrected_free_energy,
    sampled_free_energy,
    scph_from_force_constants,
    switched_free_energy,
)
from irrephon.anharmonic.elastic import GPA
from irrephon.anharmonic.sampling import _window_free_energies
from irrephon.harmonic.dynamical import Pair
from irrephon.harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H

from .test_corrected import (
    MASS,
    ONE,
    bond_energy,
    classical_correction,
    double_well,
    energies,
    exact,
    oscillators,
    self_consistent,
    triple_well,
)
from .test_free_energy import CUBIC, QUARTIC
from .test_thermal_average import MESH, Bonds


class SampledFreeEnergyTests(unittest.TestCase):
    def near(self, found, wanted, extra=0.0):
        self.assertLess(abs(found.free_energy - wanted), 4 * found.error + extra)

    def test_window_free_energies(self):
        """Gaussians of different stiffness have a known ratio of normalizations."""
        rng = np.random.default_rng(0)
        windows = np.array([(x, 1 - x) for x in (0, 0.3, 0.6, 1)])
        stiffness = 5 * windows[:, 0] + windows[:, 1]
        x = rng.normal(size=(20000, 4)) / np.sqrt(stiffness)
        found = _window_free_energies(windows, 2.5 * x**2, x**2 / 2)
        np.testing.assert_allclose(found, np.log(stiffness) / 2, atol=0.02)

    def test_many_windows(self):
        """600 coordinates and 35 windows, where a plain iteration needs thousands of steps."""
        stiffness = np.geomspace(1, 8, 35)
        windows = np.column_stack([(stiffness - 1) / 7, (8 - stiffness) / 7])
        m = np.random.default_rng(1).chisquare(600, (120, 35)) / stiffness / 2
        self.assertLess(abs(_window_free_energies(windows, 8 * m, m)[-1] - 300 * np.log(8)), 2)

    def test_impossible_structures(self):
        """A model with 100 equal structures, 10 of which the potential excludes."""
        v = np.zeros((100, 2))
        v[:10, 0] = 1e8
        self.assertAlmostEqual(_window_free_energies(np.array([[0, 1], [1, 0]]), v, 0 * v)[1], -np.log(0.9), 9)
        # The integral of a harmonic well with walls is an error function of each coordinate.
        t, k, wall = 300.0, 2.0, 0.2
        found = sampled_free_energy(oscillators(k), energies(lambda x: np.where(abs(x) < wall, k * x**2 / 2, np.inf)), ONE, ONE, t, sweeps=400, softening=1)
        wanted = -KB * t * np.log(erf(wall * np.sqrt(k / (2 * KB * t))))
        self.assertLess(abs(found.free_energy - found.harmonic - wanted), 4 * found.error)

    def test_model_with_a_pinned_atom(self):
        """Three zero frequencies at Γ that are not the uniform translations."""
        good = oscillators(2.0)
        pairs = [Pair(0, 0, np.zeros(3, int), np.diag([2.0, 3.0, 4.0]))]
        bad = HarmonicModel(good.crystal, pairs)
        for f in (sampled_free_energy, corrected_free_energy):
            with self.assertRaisesRegex(ValueError, "uniform translations"):
                f(bad, energies(lambda x: x**2), ONE, ONE, 300.0)

    def test_atoms_that_leave_their_sites(self):
        """A periodic calculator gives the same energy after a jump to the next site."""
        with self.assertWarnsRegex(RuntimeWarning, "left their sites"):
            sampled_free_energy(oscillators(0.5), energies(lambda x: 0.02 * (1 - np.cos(np.pi * x))), ONE, ONE, 600.0, sweeps=400, softening=1)

    def test_harmonic_potential(self):
        """The model may be wrong. The classical result is the quantum energy of the model plus a classical difference."""
        well, t = (lambda x: 2 * x**2), 300.0
        found = sampled_free_energy(oscillators(2.0), energies(well), ONE, ONE, t, sweeps=400)
        self.near(found, found.harmonic + classical_correction(well, 2.0, t))
        self.assertLess(found.error, 1e-3)
        self.assertLess(abs(found.closure), 4 * found.closure_error)
        np.testing.assert_allclose(np.mean(found.energies), 1.5 * KB * t, rtol=0.1)

    def test_hidden_wells(self):
        """Wells that the model never visits are found by the soft windows."""
        well, t = triple_well(0.1), 300.0
        k = self_consistent(well, t)
        found = sampled_free_energy(oscillators(k), energies(well), ONE, ONE, t, sweeps=1500)
        wanted = found.harmonic + classical_correction(well, k, t)
        self.near(found, wanted)
        self.assertLess(found.error, 2e-3)
        missed = corrected_free_energy(oscillators(k), energies(well), ONE, ONE, t, samples=1500)
        self.assertGreater(missed.free_energy - wanted, 0.01)
        x = np.diff(found.displacements[:, 0, :, 0], axis=1)[:, 0]
        grid = np.linspace(-1, 1, 4001)
        weight = np.exp(-well(grid) / (KB * t))
        self.assertLess(abs(np.mean(abs(x) > 0.25) - weight[abs(grid) > 0.25].sum() / weight.sum()), 0.1)

    def test_high_barriers(self):
        """Barriers of 15 kT, seen from models that sit in one well."""
        for well, k in ((triple_well(0.4), 30.0), (lambda x: triple_well(0.2)(x) - 0.03 * (x > 0.23), 12.6)):
            found = sampled_free_energy(oscillators(k), energies(well), ONE, ONE, 300.0, sweeps=800)
            self.near(found, found.harmonic + classical_correction(well, k, 300.0))
            self.assertLess(found.error, 6e-3)

    def test_switch_to_another_potential(self):
        """Few energies of the accurate potential are enough if the fast one is similar."""
        fast, accurate, t = triple_well(0.1), triple_well(0.12, 0.42), 300.0
        for beads in (1, 8):
            sampled = sampled_free_energy(oscillators(3.0), energies(fast), ONE, ONE, t, sweeps=1000, beads=beads)
            calls = []

            def energy(S, u):
                calls.append(u)
                return energies(accurate)(S, u) + 5.0

            free, error, effective = switched_free_energy(sampled, energy, samples=200)
            wanted = exact(accurate, t) if beads > 1 else sampled.harmonic + classical_correction(accurate, 3.0, t)
            self.assertLess(abs(free - wanted), 4 * error + (5e-4 if beads > 1 else 0))
            self.assertLess(error, 4e-3)
            self.assertGreater(effective, 50)
            self.assertEqual(len(calls), 200 * beads + 1)
        with self.assertRaisesRegex(ValueError, "between 20 and 4000"):
            switched_free_energy(sampled, energy, samples=5000)

    def test_coupled_wells(self):
        """Four wells in the plane whose depth depends on the third coordinate, against a sum over a grid."""
        t = 400.0

        def well(x, y, z):
            return triple_well(0.08)(x) + double_well(0.05, 0.3)(y) + 0.6 * x**2 * y**2 + 2 * z**2 + 1.5 * z * (x**2 - y**2)

        x, z = np.linspace(-1.2, 1.2, 121), np.linspace(-1.2, 1.2, 121)
        grid = np.meshgrid(x, x, z, indexing="ij")
        k = np.array([4.0, 3.0, 4.0])
        model = k[0] * grid[0] ** 2 / 2 + k[1] * grid[1] ** 2 / 2 + k[2] * grid[2] ** 2 / 2
        wanted = -KB * t * np.log(np.exp(-well(*grid) / (KB * t)).sum() / np.exp(-model / (KB * t)).sum())
        found = sampled_free_energy(oscillators(4.0), lambda S, u: well(*(u[0, 1] - u[0, 0])), ONE, ONE, t, sweeps=1500)
        self.near(found, found.harmonic + wanted)
        self.assertLess(found.error, 3e-3)

    def test_crystal(self):
        """45 coupled modes of a stable crystal, where reweighting works as well."""
        bonds, t = Bonds({3: CUBIC, 4: QUARTIC}), 700.0
        energy = bond_energy(bonds)
        model = scph_from_force_constants(bonds.crystal, bonds.pairs, bonds.interpolator(4), MESH, t).harmonic
        found = sampled_free_energy(model, energy, MESH, MESH, t, sweeps=400)
        other = corrected_free_energy(model, energy, MESH, MESH, t, samples=4000)
        self.assertLess(abs(found.free_energy - other.free_energy), 4 * np.hypot(found.error, other.error))
        self.assertLess(found.error, 4e-4)

    def test_quantum_nuclei(self):
        for well, t in ((double_well(0.2), 300.0), (triple_well(0.1), 300.0), (double_well(0.05), 100.0)):
            model = oscillators(self_consistent(well, t))
            truth = exact(well, t)
            found = sampled_free_energy(model, energies(well), ONE, ONE, t, beads=12, sweeps=500)
            self.near(found, truth, 3e-4)
            self.assertLess(found.error, 1.5e-3)
            self.assertEqual(found.displacements.shape, (2000, 12, 1, 2, 3))

    def test_convergence_with_beads(self):
        well, t = double_well(0.2), 300.0
        model, truth = oscillators(self_consistent(well, t)), exact(well, t)
        errors = [sampled_free_energy(model, energies(well), ONE, ONE, t, beads=b, sweeps=500).free_energy - truth for b in (1, 2, 12)]
        self.assertLess(errors[0], -7e-3)
        self.assertLess(errors[0], errors[1])
        self.assertLess(errors[1], errors[2])

    def test_strain(self):
        """Oscillators whose springs depend on the volume, against integrals over the strain."""
        t, kt, pressure = 300.0, KB * 300.0, 4.0
        model = oscillators(2.0)
        volume = abs(np.linalg.det(model.crystal.lattice))
        bulk = 60 / GPA * volume

        def static(x):
            """Energy for the trace x of the strain, with thermal expansion of the lattice itself."""
            return bulk * x**2 / 2 - 4 * bulk * x**3 / 2 + 20 * bulk * x**4

        def springs(x):
            return np.multiply.outer(np.exp(-8 * x), [2.0, 3.0, 4.0])

        def energy(_, u, e):
            d = u[0, 1] - u[0, 0]
            shear = e - np.trace(e) / 3 * np.eye(3)
            return static(np.trace(e)) + 40 / GPA * volume * np.sum(shear**2) + springs(np.trace(e)) @ d**2 / 2

        elastic = np.diag([80.0] * 3 + [40.0] * 3)
        elastic[:3, :3] += 60 - 80 / 3
        y = np.linspace(-0.25, 0.25, 4001)
        x = np.sqrt(3) * y
        work = pressure / GPA * volume * ((1 + x / 3) ** 3 - 1)
        for beads in (1, 10):
            if beads == 1:
                free = kt / 2 * np.log(springs(x) / springs(0)).sum(axis=-1)
            else:
                f = np.sqrt(springs(x) / MASS * EV_OVER_AMU_TO_THZ2)
                free = kt * np.log(2 * np.sinh(H * f / (2 * kt))).sum(axis=-1)
            total = static(x) + work + free
            weight = np.exp(-(total - total.min()) / kt)
            mean = weight @ y / weight.sum()
            square = weight @ (y - mean) ** 2 / weight.sum()
            wanted = total.min() - kt * np.log(weight.sum() * (y[1] - y[0])) + kt / 2 * np.log(2 * np.pi * square)
            found = sampled_free_energy(model, energy, ONE, ONE, t, beads=beads, sweeps=1500, strain="symmetric",
                                        elastic=elastic, pressure=pressure)
            wanted += found.harmonic if beads == 1 else 0
            self.near(found, wanted, 0 if beads == 1 else 3e-4)
            self.assertLess(found.error, 2e-3)
            samples = np.trace(found.strains, axis1=1, axis2=2) / np.sqrt(3)
            self.assertLess(abs(samples.mean() - mean), 0.15 * np.sqrt(square))
            np.testing.assert_allclose(samples.var(), square, rtol=0.15)

    def test_switch_with_strain(self):
        """The same potential gives the same free energy, and another elastic energy its known change."""
        model, elastic = oscillators(2.0), np.diag([100.0, 100.0, 100.0, 50.0, 50.0, 50.0])
        volume = abs(np.linalg.det(model.crystal.lattice))

        def energy(factor):
            def value(_, u, e):
                return factor * 100 / GPA * volume * np.sum(e**2) / 2 + [2.0, 3.0, 4.0] @ (u[0, 1] - u[0, 0]) ** 2 / 2

            return value

        for beads in (1, 4):
            calls = []

            def counted(S, u, e):
                calls.append(e)
                return energy(1.0)(S, u, e)

            found = sampled_free_energy(model, counted, ONE, ONE, 300.0, sweeps=400, runs=3, softening=1, strain="all", elastic=elastic,
                                        pressure=1.0, beads=beads)
            self.assertEqual(found.calls, len(calls))
            same = switched_free_energy(found, energy(1.0), samples=600)[0]
            self.assertAlmostEqual(same, found.free_energy, 9)
            # The mean strain stays small, so a stiffer cell changes the free energy at the mean strain only a little.
            other, error, _ = switched_free_energy(found, energy(1.1), samples=600)
            self.assertLess(abs(other - found.free_energy), 4 * error + 1e-3)

    def test_switch_to_a_very_different_potential(self):
        """One sample with all the weight does not determine the width of the strains."""
        def energy(k):
            return lambda _, u, e: k * np.sum(e**2) + [2.0, 3.0, 4.0] @ (u[0, 1] - u[0, 0]) ** 2 / 2

        found = sampled_free_energy(oscillators(2.0), energy(5.0), ONE, ONE, 300.0, sweeps=200, softening=1, strain="all", elastic=30 * np.eye(6))
        with self.assertRaisesRegex(ValueError, "effective"):
            switched_free_energy(found, energy(1e6), samples=50)

    def test_error_contains_the_strain(self):
        """For an exactly Gaussian system the only uncertainty is that of the covariance."""
        model, t = oscillators(2.0), 300.0
        volume = abs(np.linalg.det(model.crystal.lattice))

        def energy(_, u, e):
            sites = u[0] @ np.linalg.inv(np.eye(3) + e)
            volume_element = KB * t * np.linalg.slogdet(np.eye(3) + e)[1]
            return 100 / GPA * volume * np.sum(e**2) / 2 + [2.0, 3.0, 4.0] @ (sites[1] - sites[0]) ** 2 / 2 + volume_element

        elastic = np.diag([100.0, 100.0, 100.0, 50.0, 50.0, 50.0])
        found = [sampled_free_energy(model, energy, ONE, ONE, t, sweeps=400, softening=1, strain="all", elastic=elastic, seed=s) for s in range(8)]
        off = np.array([(x.free_energy - x.harmonic) / x.error for x in found])
        self.assertLess(np.sqrt(np.mean(off**2)), 2)

    def test_two_strained_phases(self):
        model = oscillators(2.0)

        def energy(_, u, e):
            shear = e - np.trace(e) / 3 * np.eye(3)
            return 0.15 * (((np.trace(e) / 0.1) ** 2 - 1) ** 2 - 1) + 20 * np.sum(shear**2) + [2.0, 3.0, 4.0] @ (u[0, 1] - u[0, 0]) ** 2 / 2

        # With a tilt the second peak has only a small part of the samples.
        for tilt in (0.0, 0.2):
            with self.assertWarnsRegex(RuntimeWarning, "more than one peak"):
                sampled_free_energy(model, lambda S, u, e, tilt=tilt: energy(S, u, e) + tilt * np.trace(e), ONE, ONE, 300.0, sweeps=600,
                                    strain="symmetric", elastic=30 * np.eye(6))

    def test_all_strains(self):
        """The covariance of the strain is kT times the inverse of the elastic constants."""
        model, t = oscillators(2.0), 300.0
        volume = abs(np.linalg.det(model.crystal.lattice))
        elastic = np.diag([120.0, 100.0, 90.0, 30.0, 40.0, 50.0])
        elastic[0, 1] = elastic[1, 0] = 40.0

        def energy(_, u, e):
            v = np.array([e[0, 0], e[1, 1], e[2, 2], 2 * e[1, 2], 2 * e[0, 2], 2 * e[0, 1]])
            d = u[0, 1] - u[0, 0]
            return volume / GPA * v @ elastic @ v / 2 + [2.0, 3.0, 4.0] @ d**2 / 2

        found = sampled_free_energy(model, energy, ONE, ONE, t, sweeps=2000, strain="all", elastic=1.3 * elastic)
        self.near(found, found.harmonic)
        v = found.strains[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]] * [1, 1, 1, 2, 2, 2]
        wanted = KB * t * GPA / volume * np.linalg.inv(elastic)
        size = np.sqrt(np.diag(wanted))
        np.testing.assert_allclose(np.cov(v.T) / np.outer(size, size), wanted / np.outer(size, size), atol=0.2)

    def test_warning_and_calls(self):
        calls = []

        def energy(S, u):
            calls.append(u)
            return energies(double_well(0.05))(S, u) + 3.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = sampled_free_energy(oscillators(1.0), energy, ONE, ONE, 300.0, sweeps=100, runs=2, beads=2)
        self.assertEqual(found.calls, len(calls))
        with self.assertWarnsRegex(RuntimeWarning, "not converged"):
            sampled_free_energy(oscillators(300.0), energies(double_well(2.0)), ONE, ONE, 300.0, sweeps=100)

    def test_input(self):
        args = (oscillators(2.0), energies(double_well(0.05)), ONE, ONE, 300.0)
        for wrong, message in (({"beads": 0}, "`beads`"), ({"sweeps": 10}, "`sweeps`"), ({"runs": 1}, "`runs`"), ({"softening": 0.5}, "`softening`")):
            with self.assertRaisesRegex(ValueError, message):
                sampled_free_energy(*args, **wrong)
        for wrong, message in (({"strain": "cubic"}, "expected `strain`"), ({"strain": "all"}, "needs `elastic`"), ({"pressure": 1.0}, "sampled `strain`"),
                               ({"strain": "all", "elastic": -np.eye(6)}, "unstable cell")):
            with self.assertRaisesRegex(ValueError, message):
                sampled_free_energy(*args, **wrong)
        with self.assertRaisesRegex(ValueError, "positive temperature"):
            sampled_free_energy(*args[:4], 0.0)
        with self.assertRaisesRegex(ValueError, "without unstable modes"):
            sampled_free_energy(oscillators(-1.0), *args[1:])
        with self.assertRaisesRegex(ValueError, "not finite"):
            sampled_free_energy(args[0], lambda S, u: np.nan if u.any() else 0.0, *args[2:])


if __name__ == "__main__":
    unittest.main()
