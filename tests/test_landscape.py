"""Free energies at held distortions against exact integrals."""

import unittest

import numpy as np

from irrephon import free_energy_curvature, free_energy_landscape, scph_from_force_constants
from irrephon.harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H

from .test_corrected import MASS, ONE, bond_energy, double_well, energies, exact, oscillators, triple_well
from .test_free_energy import CUBIC, QUARTIC
from .test_thermal_average import MESH, Bonds

M1, M2 = oscillators(1.0).crystal.masses
# Relative displacements along x, y and z with the centre of mass at rest.
AXES = np.stack([np.outer([-M2, M1], e) / (M1 + M2) for e in np.eye(3)])[:, None]


def quantum(k, t):
    x = H * np.sqrt(np.asarray(k) / MASS * EV_OVER_AMU_TO_THZ2) / (2 * KB * t)
    return KB * t * np.log(2 * np.sinh(x)).sum()


def motion(k, t):
    """Free energy of the classical motion along a held coordinate with the spring constant k."""
    return KB * t * np.log(H * np.sqrt(k / MASS * EV_OVER_AMU_TO_THZ2) / (KB * t))


def bath(well):
    """Energy of the relative displacement for a function of all three coordinates."""
    return lambda S, u, *e: well(*(u[0, 1] - u[0, 0]), *e)


class LandscapeTests(unittest.TestCase):
    def near(self, found, wanted, extra=1e-6):
        off = abs(found.free_energies - wanted)
        self.assertTrue(np.all(off < 4 * found.errors + extra), (found.free_energies, wanted, found.errors))

    def test_harmonic(self):
        """The mean position of a quantum oscillator has the classical distribution."""
        t, q = 200.0, np.array([0.0, 0.1, -0.2])
        wanted = quantum([2.0, 3.0, 4.0], t) - motion(2.0, t) + q**2
        for beads in (1, 6):
            found = free_energy_landscape(oscillators(2.0), energies(lambda x: x**2), ONE, ONE, t, AXES[:1], q, beads=beads, sweeps=100, runs=2)
            np.testing.assert_allclose(found.free_energies, wanted, atol=1e-6)
        # A strain adds its elastic energy at every number of beads.
        strain = 0.01 * np.diag([1.0, 2.0, -1.0])
        found = free_energy_landscape(oscillators(2.0), bath(lambda x, y, z, e: x**2 + 1.5 * y**2 + 2 * z**2 + 50 * np.sum(e**2)), ONE, ONE, t,
                                      AXES[:1], q, strains=[strain] * 3, beads=6, sweeps=100, runs=2)
        np.testing.assert_allclose(found.free_energies, wanted + 50 * np.sum(strain**2), atol=1e-6)
        # Two patterns in one plane, neither of which is an eigenvector.
        turned = np.einsum("ij,j...->i...", [[1.0, 0.5], [-0.3, 2.0]], AXES[:2])
        points = np.array([[0.0, 0.0], [0.1, -0.05]])
        x, y = np.transpose(points @ [[1.0, 0.5], [-0.3, 2.0]])
        found = free_energy_landscape(oscillators(2.0), energies(lambda x: x**2), ONE, ONE, t, turned, points, sweeps=300)
        self.near(found, quantum([2.0, 3.0, 4.0], t) - motion(2.0, t) - motion(3.0, t) + x**2 + 1.5 * y**2)

    def test_coupled_bath(self):
        """Exact integrals over the two free coordinates, with several wells at some points."""
        t, k = 300.0, 3.0

        def well(x, y, z):
            return triple_well(0.1)(x) + double_well(0.04, 0.3)(y) * (1 + 4 * x**2) + 2 * z**2 + 3 * z * x * y

        q, grid = np.array([0.0, 0.2, 0.4]), np.linspace(-1.2, 1.2, 401)
        y, z = np.meshgrid(grid, grid, indexing="ij")
        gauss = np.exp(-(3 * y**2 + 4 * z**2) / (2 * KB * t)).sum()
        wanted = [-KB * t * np.log(np.exp(-well(x, y, z) / (KB * t)).sum() / gauss) for x in q]
        found = free_energy_landscape(oscillators(k), bath(well), ONE, ONE, t, AXES[:1], q, sweeps=700)
        self.near(found, np.array(wanted) + quantum([k, 3.0, 4.0], t) - motion(k, t))
        self.assertLess(found.errors.max(), 3e-3)

    def test_integral_gives_the_total(self):
        """The integral over the held coordinate is the exact quantum free energy, for a double well at low temperature."""
        t, well = 150.0, double_well(0.06)
        q = np.linspace(0, 0.65, 14)
        found = free_energy_landscape(oscillators(2.0), energies(well), ONE, ONE, t, AXES[:1], q, beads=12, sweeps=150, runs=3)
        fine = np.linspace(0, 0.65, 651)
        curve = np.interp(fine, q, found.free_energies - well(q)) + well(fine)
        weight = np.exp(-(curve - curve.min()) / (KB * t))
        integral = 2 * (weight.sum() - weight[0] / 2) * (fine[1] - fine[0])
        length = np.sqrt(MASS * KB * t / (2 * np.pi * H**2 * EV_OVER_AMU_TO_THZ2))
        self.assertLess(abs(curve.min() - KB * t * np.log(integral * length) - exact(well, t)), 1.5e-3)

    def test_nothing_left_to_sample(self):
        """With all three relative coordinates held, only the quantum motion of the beads about their mean remains."""
        q = np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]])
        wanted = quantum([2.0, 3.0, 4.0], 300.0) - sum(motion(k, 300.0) for k in (2.0, 3.0, 4.0)) + q**2 @ [1.0, 1.5, 2.0]
        for beads in (1, 4):
            found = free_energy_landscape(oscillators(2.0), energies(lambda x: x**2), ONE, ONE, 300.0, AXES, q, beads=beads, sweeps=100, runs=2)
            np.testing.assert_allclose(found.free_energies, wanted, atol=1e-6)

    def test_impossible_structure(self):
        with self.assertRaisesRegex(ValueError, "infinite energy"):
            free_energy_landscape(oscillators(2.0), energies(lambda x: np.where(abs(x) < 0.2, x**2, np.inf)), ONE, ONE, 300.0, AXES, [[0.3, 0, 0]],
                                  sweeps=100, runs=2)

    def test_symmetry(self):
        """Equivalent distortions of a cubic crystal with 45 coupled modes have the same free energy."""
        bonds = Bonds({3: CUBIC, 4: QUARTIC})
        model = scph_from_force_constants(bonds.crystal, bonds.pairs, bonds.interpolator(4), MESH, 300.0).harmonic
        masses = bonds.crystal.masses
        patterns = np.stack([np.tile(np.outer([-masses[1], masses[0]], e) / masses.sum(), (8, 1, 1)) for e in np.eye(3)])
        q = 0.1 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]])
        found = free_energy_landscape(model, bond_energy(bonds), MESH, MESH, 300.0, patterns, q, sweeps=2000, softening=1)
        off = found.free_energies - found.free_energies.mean()
        self.assertTrue(np.all(abs(off) < 4 * found.errors.max() + 1e-6), (off, found.errors))
        self.assertLess(found.errors.max(), 2e-4)

    def test_two_structures(self):
        """The distorted crystal has the lower energy and the stiffer bath. The two amplitudes are equal at a known temperature."""
        depth, stiffer, a = 0.012, 1.0, 0.4

        def well(x, y, z):
            r = (x / a) ** 2
            return triple_well(0.05, a)(x) - depth * r**2 * (3 - 2 * r) + (1.5 * y**2 + 2 * z**2) * (1 + stiffer * r)

        transition = depth / (KB * np.log(1 + stiffer))
        for t in (0.7 * transition, transition, 1.4 * transition):
            found = free_energy_landscape(oscillators(5.0), bath(well), ONE, ONE, t, AXES[:1], [0.0, a], sweeps=400)
            change, error = np.diff(found.free_energies)[0], np.hypot(*found.errors)
            self.assertLess(abs(change - depth * (t / transition - 1)), 4 * error)
            self.assertLess(error, 2e-3)

    def test_strain(self):
        """A strain that couples to the held amplitude and changes the springs of the bath."""
        t, q = 300.0, np.array([0.0, 0.2, 0.2])
        strains = np.array([0.0, 0.0, 0.03])[:, None, None] * np.eye(3)

        def well(x, y, z, e):
            v = np.trace(e)
            return 30 * v**2 + x**2 - 8 * v * x**2 + (1.5 * y**2 + 2 * z**2) * np.exp(-5 * v)

        v = 3 * strains[:, 0, 0]
        wanted = quantum([2.0, 3.0, 4.0], t) - motion(2.0, t) + 30 * v**2 + (1 - 8 * v) * q**2 - KB * t * 5 * v
        found = free_energy_landscape(oscillators(2.0), bath(well), ONE, ONE, t, AXES[:1], q, strains=strains, sweeps=400)
        self.near(found, wanted)

    def test_crystal(self):
        """The curvature at the origin is close to that of the free energy with 45 modes, and exact without interactions."""
        t = 300.0
        bonds = Bonds({3: CUBIC, 4: QUARTIC})
        model = scph_from_force_constants(bonds.crystal, bonds.pairs, bonds.interpolator(4), MESH, t).harmonic
        curvature = free_energy_curvature(model, bonds.interpolator(3), MESH, t, quartic=bonds.interpolator(4))
        masses = bonds.crystal.masses
        pattern = np.tile(np.outer([-masses[1], masses[0]], [0, 0, 1]) / masses.sum(), (1, 8, 1, 1))
        found = free_energy_landscape(model, bond_energy(bonds), MESH, MESH, t, pattern, [0.0, 0.06], sweeps=250, softening=1)
        stiffness = 2 * np.diff(found.free_energies)[0] / 0.06**2
        # The pattern is an optical mode at Γ, so the frequency follows from the reduced mass.
        reduced = masses.prod() / masses.sum()
        wanted = curvature.frequencies([0, 0, 0])[3] ** 2 * reduced / EV_OVER_AMU_TO_THZ2
        self.assertLess(abs(stiffness / wanted - 1), 0.05)

    def test_input(self):
        args = (oscillators(2.0), energies(lambda x: x**2), ONE, ONE, 300.0)
        for patterns, amplitudes, message in (
            (AXES[0], [0.0], "expected patterns"),
            (AXES[:2], [0.0], "expected amplitudes"),
            (np.ones((1, 1, 2, 3)), [0.0], "uniform translation"),
            (np.stack([AXES[0], 2 * AXES[0]]), [[0.0, 0.0]], "depend on each other"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                free_energy_landscape(*args, patterns, amplitudes)
        with self.assertRaisesRegex(ValueError, "one symmetric 3×3 strain"):
            free_energy_landscape(*args, AXES[:1], [0.0], strains=np.eye(3))
        with self.assertRaisesRegex(ValueError, "strain below"):
            free_energy_landscape(*args, AXES[:1], [0.0], strains=-np.eye(3)[None])


if __name__ == "__main__":
    unittest.main()
