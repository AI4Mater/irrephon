"""Thermal expansion and elastic constants from tables of free energies, with an unstable harmonic mode."""

import unittest
from unittest import mock

import numpy as np

from irrephon import (
    Crystal,
    HarmonicModel,
    Quasiharmonic,
    VibrationalFreeEnergy,
    corrected_free_energy,
    design_strains,
    fit_strain_energy,
    sampled_free_energy,
    thermal_properties,
)
from irrephon.anharmonic.elastic import GPA, deformed_crystal
from irrephon.harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H

from .test_gruneisen import spring_pairs
from .test_quasiharmonic import tetragonal

ONE = (1, 1, 1)
CRYSTAL = Crystal(np.diag([3.2, 3.2, 3.6]), ["A", "B"], [[0, 0, 0], [0.5] * 3], [30.0, 15.0])
VOLUME = np.linalg.det(CRYSTAL.lattice)
MASS = 10.0


def static(e):
    """Elastic energy of a tetragonal cell in eV."""
    x, y, z = np.diag(e)
    shear = 0.5 * (e[1, 2] ** 2 + e[0, 2] ** 2) + 0.7 * e[0, 1] ** 2
    trace = x + y + z
    return 1.5 * VOLUME * (0.25 * (x**2 + y**2) + 0.2 * x * y + 0.35 * z**2 + 0.15 * (x + y) * z + shear - 0.4 * trace**3)


def well(r, e, axis):
    """Double well along each axis. Expansion makes it deeper, along the axis more than across it."""
    k = -0.8 - 3 * e[axis, axis] - 1.2 * np.trace(e)
    return (1.0 if axis < 2 else 1.3) * k * r**2 / 2 + 60 * r**4 / 24


def levels(e, axis, size=300):
    r = np.linspace(-1.3, 1.3, size)
    hop = H**2 * EV_OVER_AMU_TO_THZ2 / (2 * MASS * (r[1] - r[0]) ** 2)
    return np.linalg.eigvalsh(np.diag(well(r, e, axis) + 2 * hop) - hop * (np.eye(size, k=1) + np.eye(size, k=-1)))


def vibrational(e, temperatures):
    """Exact free energies of the three axes."""
    out = np.zeros(len(temperatures))
    for axis in range(3):
        x = levels(e, axis)
        out += [x[0] - KB * t * np.log(np.exp(-(x - x[0]) / (KB * t)).sum()) for t in temperatures]
    return out


def model(e):
    """Springs of about the size of the self-consistent ones."""
    return HarmonicModel(deformed_crystal(CRYSTAL, e), spring_pairs(np.zeros((1, 3), int), [np.diag([1.6, 1.6, 1.4])]))


def self_consistent(e, t):
    """Self-consistent phonons of the three wells."""
    springs = []
    for axis in range(3):
        bare, low, high = 2 * (well(1e-3, e, axis) - 60 * 1e-12 / 24) / 1e-6, 1e-6, 20.0
        # The mean square falls with the spring constant, so there is one solution. A plain iteration can oscillate.
        for _ in range(100):
            k = (low + high) / 2
            f = np.sqrt(k / MASS * EV_OVER_AMU_TO_THZ2)
            excess = k - bare - 30 * H * EV_OVER_AMU_TO_THZ2 / (2 * MASS * f * np.tanh(H * f / (2 * KB * t)))
            low, high = (low, k) if excess > 0 else (k, high)
        assert abs(excess) < 1e-9
        springs.append(k)
    return HarmonicModel(deformed_crystal(CRYSTAL, e), spring_pairs(np.zeros((1, 3), int), [np.diag(springs)]))


def equilibrium(t):
    """Diagonal strain with the lowest exact free energy, by Newton steps with finite differences."""
    basis = np.array([np.diag([1.0, 1.0, 0.0]) / np.sqrt(2), np.diag([0.0, 0.0, 1.0])])
    h = 2e-3

    def total(y):
        e = np.tensordot(y, basis, 1)
        return static(e) + vibrational(e, [t])[0]

    y = np.zeros(2)
    for _ in range(8):
        steps = h * np.eye(2)
        slope = np.array([total(y + d) - total(y - d) for d in steps]) / (2 * h)
        curve = np.array([[total(y + a + b) - total(y + a - b) - total(y - a + b) + total(y - a - b) for a in steps] for b in steps]) / (4 * h**2)
        y = y - np.linalg.solve(curve, slope)
    return y @ basis.reshape(2, -1), total(y)


class TableTests(unittest.TestCase):
    TEMPERATURES = np.array([200.0, 300.0, 400.0, 500.0, 600.0])

    def quasiharmonic(self, *, symmetric=True, order=3, tables=None):
        strains = design_strains(CRYSTAL, 4, (0.01, 0.02), source="energy", symmetric=symmetric)
        energy = fit_strain_energy(CRYSTAL, strains, energies=[static(e) for e in strains], symmetric=symmetric)
        if tables is None:
            cells = design_strains(CRYSTAL, order, (0.01, 0.02), source="energy", symmetric=symmetric)
            tables = [VibrationalFreeEnergy(deformed_crystal(CRYSTAL, e), self.TEMPERATURES, vibrational(e, self.TEMPERATURES), model(e), ONE, degree=3)
                      for e in cells]
        return Quasiharmonic(CRYSTAL, energy, tables, order=order, symmetric=symmetric)

    def test_table(self):
        """Entropy and heat capacity of a double well against sums over the levels."""
        e = np.zeros((3, 3))
        table = VibrationalFreeEnergy(CRYSTAL, self.TEMPERATURES, vibrational(e, self.TEMPERATURES), model(e), ONE, degree=3)
        t, total, square = 350.0, 0.0, 0.0
        for axis in range(3):
            x = levels(e, axis)
            p = np.exp(-(x - x[0]) / (KB * t))
            p /= p.sum()
            total += p @ x
            square += p @ x**2 - (p @ x) ** 2
        free, entropy, capacity = table.sample(t)
        exact = vibrational(e, [t])[0]
        self.assertAlmostEqual(free, exact, 5)
        self.assertLess(abs(entropy / ((total - exact) / t) - 1), 2e-3)
        self.assertLess(abs(capacity / (square / (KB * t**2)) - 1), 0.02)

    def test_narrow_range_of_temperatures(self):
        """A polynomial of fourth degree over half a kelvin."""
        e = np.zeros((3, 3))
        t = 1000 + 0.1 * np.arange(-3, 4)
        harmonic = thermal_properties(CRYSTAL, model(e), ONE, t).free_energy
        table = VibrationalFreeEnergy(CRYSTAL, t, harmonic + 1e-3 * (t - 1000) ** 4, model(e), ONE, degree=4)
        reference = thermal_properties(CRYSTAL, model(e), ONE, [1000.0]).heat_capacity[0]
        self.assertLess(abs(table.sample(1000.0)[2] - reference), 1e-7 * 1000)

    def test_zero_temperature(self):
        """The entropy of a table that starts at zero temperature vanishes there."""
        e, t = np.zeros((3, 3)), np.array([0.0, 100.0, 200.0, 300.0, 400.0])
        ground = sum(levels(e, axis)[0] for axis in range(3))
        table = VibrationalFreeEnergy(CRYSTAL, t, np.append(ground, vibrational(e, t[1:])), model(e), ONE, degree=3)
        self.assertEqual(table.sample(0.0)[1], 0.0)
        self.assertLess(abs(table.sample(0.0)[0] - ground), 2 * table.residual)

    def test_one_inaccurate_cell(self):
        """A cell with a large error has little weight in the fit of the strain."""
        q = self.quasiharmonic(order=2)
        wanted, tables = q.state(400.0).strain, []
        for i, x in enumerate(q.tables):
            shift, error = (0.02, 0.1) if i == 1 else (0.0, 1e-5)
            tables.append(VibrationalFreeEnergy(x.crystal, x.temperatures, x.free_energies + shift, x.model, ONE, errors=np.full(5, error), degree=3))
        fitted = self.quasiharmonic(order=2, tables=tables)
        self.assertLess(fitted.residual, 0.02)
        found = fitted.state(400.0).strain
        np.testing.assert_allclose(found, wanted, atol=2e-4)

    def test_errors_that_leave_too_few_points(self):
        """One extremely small error takes the weight of all other points."""
        q, errors = self.quasiharmonic(order=2), np.array([0.01, 0.01, 1e-18, 0.01, 0.01])
        x = q.tables[0]
        with self.assertRaisesRegex(ValueError, "errors differ too much"):
            VibrationalFreeEnergy(x.crystal, x.temperatures, x.free_energies, x.model, ONE, errors=errors)
        tables = [VibrationalFreeEnergy(x.crystal, x.temperatures, x.free_energies, x.model, ONE, errors=np.full(5, 1e-18 if i == 0 else 0.01))
                  for i, x in enumerate(q.tables)]
        with self.assertRaisesRegex(ValueError, "errors differ too much"):
            self.quasiharmonic(order=2, tables=tables)

    def test_resampled_tables_share_the_phonons(self):
        """The reference phonons do not depend on the random errors, so copies do not calculate them again."""
        q = self.quasiharmonic(order=2)
        tables = [VibrationalFreeEnergy(x.crystal, x.temperatures, x.free_energies, x.model, ONE, errors=np.full(5, 1e-4)) for x in q.tables]
        q = self.quasiharmonic(order=2, tables=tables)
        first = q.state(400.0).free_energy
        with mock.patch("irrephon.anharmonic.quasiharmonic.thermal_properties", side_effect=AssertionError("calculated again")):
            self.assertNotEqual(q.resampled(0).state(400.0).free_energy, first)

    def test_negative_heat_capacity(self):
        """Noise that gives an impossible heat capacity is reported."""
        q, noise = self.quasiharmonic(), 0.03 * np.array([1, 0, -1, 0, 1])
        tables = [VibrationalFreeEnergy(x.crystal, x.temperatures, x.free_energies + noise, x.model, ONE) for x in q.tables]
        with self.assertWarnsRegex(RuntimeWarning, "heat capacity"):
            self.quasiharmonic(tables=tables).state(400.0)

    def test_harmonic_tables(self):
        """Tables of harmonic free energies give the same state as the phonons."""
        morse, temperatures = tetragonal(), np.array([100.0, 200.0, 300.0, 400.0])
        strains = design_strains(morse.crystal, 4, (0.01, 0.02))
        energy = fit_strain_energy(morse.crystal, strains, stresses=[morse.stress(e) for e in strains])
        phonons = [morse.phonons(e) for e in design_strains(morse.crystal, 2, (0.01,), source="energy")]
        mesh = (3, 3, 3)
        tables = [VibrationalFreeEnergy(m.crystal, temperatures, thermal_properties(m.crystal, m, mesh, temperatures).free_energy, m, mesh)
                  for m in phonons]
        wanted = Quasiharmonic(morse.crystal, energy, phonons, mesh).state(250.0, pressure=1.0)
        found = Quasiharmonic(morse.crystal, energy, tables).state(250.0, pressure=1.0)
        for name in ("strain", "expansion", "isothermal", "adiabatic", "entropy", "heat_capacity"):
            np.testing.assert_allclose(getattr(found, name), getattr(wanted, name), rtol=1e-6, atol=1e-9 * abs(np.max(getattr(wanted, name))))

    def test_expansion_of_an_unstable_crystal(self):
        """The harmonic crystal is unstable at every strain. The equilibrium agrees with a direct minimization."""
        q = self.quasiharmonic()
        for t in (300.0, 500.0):
            state = q.state(t)
            strain, free = equilibrium(t)
            np.testing.assert_allclose(np.diag(state.strain), strain[[0, 4, 8]], atol=3e-5)
            self.assertLess(abs(state.free_energy - free), 2 * max(x.residual for x in q.tables))
            rate = (equilibrium(t + 20)[0] - equilibrium(t - 20)[0])[[0, 4, 8]] / 40 / (1 + strain[[0, 4, 8]])
            np.testing.assert_allclose(np.diag(state.expansion), rate, atol=0.03 * abs(rate).max())

    def test_elastic_constants(self):
        """Second derivatives of the exact free energy by the Lagrangian strain, at the equilibrium cell."""
        t = 400.0
        state = self.quasiharmonic(symmetric=False).state(t)
        cell, h = np.eye(3) + state.strain, 2e-3

        def total(lagrangian):
            values, vectors = np.linalg.eigh(cell @ (np.eye(3) + 2 * lagrangian) @ cell)
            e = vectors @ np.diag(np.sqrt(values)) @ vectors.T - np.eye(3)
            return static(e) + vibrational(e, [t])[0]

        axes = [np.diag(x) * h for x in np.eye(3)]
        for i, j in ((0, 0), (0, 1), (0, 2), (2, 2)):
            a, b = axes[i], axes[j]
            curve = (total(a + b) - total(a - b) - total(b - a) + total(-a - b)) / (4 * h**2)
            self.assertLess(abs(GPA * curve / state.volume - state.isothermal[i, j]), 0.01 * state.isothermal[0, 0])

    def test_corrected_self_consistent_phonons(self):
        """Corrected free energies of self-consistent phonons give the lattice and its expansion."""
        temperatures, tables = np.array([300.0, 400.0, 500.0, 600.0]), []
        for e in design_strains(CRYSTAL, 2, (0.02,), source="energy", symmetric=True):
            def energy(_, u, e=e):
                r = u[0, 1] - u[0, 0]
                return sum(well(r[axis], e, axis) for axis in range(3))

            # The same random numbers in every cell cancel part of the noise in the strain derivatives.
            found = [corrected_free_energy(self_consistent(e, t), energy, ONE, ONE, t, samples=6000, seed=1) for t in temperatures]
            tables.append(VibrationalFreeEnergy(deformed_crystal(CRYSTAL, e), temperatures, [x.free_energy for x in found],
                                                self_consistent(e, 400.0), ONE))
        state = self.quasiharmonic(tables=tables, order=2).state(500.0)
        strain = equilibrium(500.0)[0]
        np.testing.assert_allclose(np.diag(state.strain), strain[[0, 4, 8]], atol=3e-4)
        rate = (equilibrium(520.0)[0] - equilibrium(480.0)[0])[[0, 4, 8]] / 40 / (1 + strain[[0, 4, 8]])
        np.testing.assert_allclose(np.diag(state.expansion), rate, rtol=0.25)

    def test_sampled_tables_and_errors(self):
        """Free energies from sampling reproduce the equilibrium within the error of resampled tables."""
        temperatures, tables = np.array([300.0, 600.0]), []
        for number, e in enumerate(design_strains(CRYSTAL, 2, (0.03,), source="energy", symmetric=True)):
            def energy(_, u, e=e):
                r = u[0, 1] - u[0, 0]
                return sum(well(r[axis], e, axis) for axis in range(3))

            found = [sampled_free_energy(model(e), energy, ONE, ONE, t, beads=6, sweeps=2000, softening=1, seed=number) for t in temperatures]
            tables.append(VibrationalFreeEnergy(deformed_crystal(CRYSTAL, e), temperatures, [x.free_energy for x in found], model(e), ONE,
                                                errors=[x.error for x in found], degree=1))
        q = self.quasiharmonic(tables=tables, order=2)
        copies = np.array([np.diag(q.resampled(s).state(450.0).strain) for s in range(30)])
        error = copies.std(axis=0)
        self.assertTrue(np.all(error < 4e-3))
        off = np.diag(q.state(450.0).strain) - equilibrium(450.0)[0][[0, 4, 8]]
        self.assertTrue(np.all(abs(off) < 4 * error + 5e-4), (off, error))

    def test_input(self):
        e = np.zeros((3, 3))
        t, f = self.TEMPERATURES, vibrational(e, self.TEMPERATURES)
        with self.assertRaisesRegex(ValueError, "one finite free energy"):
            VibrationalFreeEnergy(CRYSTAL, t, f[:3], model(e), ONE)
        with self.assertRaisesRegex(ValueError, "degree between 1 and 4"):
            VibrationalFreeEnergy(CRYSTAL, t, f, model(e), ONE, degree=5)
        with self.assertRaisesRegex(ValueError, "another cell"):
            VibrationalFreeEnergy(CRYSTAL, t, f, model(0.01 * np.eye(3)), ONE)
        other = Crystal(CRYSTAL.lattice, ["A", "B"], CRYSTAL.frac, [30.0, 16.0])
        with self.assertRaisesRegex(ValueError, "other atoms"):
            VibrationalFreeEnergy(other, t, f, model(e), ONE)
        with self.assertRaisesRegex(ValueError, "positive error"):
            VibrationalFreeEnergy(CRYSTAL, t, f, model(e), ONE, errors=np.zeros(5))
        q = self.quasiharmonic()
        with self.assertRaisesRegex(ValueError, "only between 200 and 600 K"):
            q.state(700.0)
        with self.assertRaisesRegex(ValueError, "needs the errors"):
            q.resampled()
        with self.assertRaisesRegex(ValueError, "leave out `mesh`"):
            Quasiharmonic(CRYSTAL, q.energy, q.tables, (2, 2, 2), symmetric=True)


if __name__ == "__main__":
    unittest.main()
