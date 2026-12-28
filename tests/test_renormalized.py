"""Self-consistent phonons and phonons with shifted frequencies against closed forms and other routes."""

import unittest
from itertools import permutations

import numpy as np

from irrephon import (
    Crystal,
    HarmonicModel,
    OrderInterpolator,
    SelfEnergy,
    Transport,
    anharmonic_properties,
    scph_from_force_constants,
    shifted_phonons,
    thermal_properties,
)
from irrephon.harmonic.dynamical import Pair
from irrephon.harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H

from .test_free_energy import QUARTIC, bond_tensor, bonded_crystal, engine, exact_free_energy, tensor_power
from .test_gruneisen import spring_pairs
from .test_higher_strain import pack
from .test_self_energy import oscillator

MASS = 12 * 16 / 28


def quartic_oscillator(k2):
    """One oscillator per cell with the energy k2 x²/2 + 9 x⁴/24, and two harmonic ones."""
    cubic, _, fit = oscillator()
    pairs = spring_pairs(np.zeros((1, 3), int), [np.diag([k2, 3.0, 4.0])])
    return cubic.crystal, pairs, OrderInterpolator(*fit)


def spread(stiffness, t):
    """⟨x²⟩ of an oscillator in Å²."""
    f = np.sqrt(stiffness / MASS * EV_OVER_AMU_TO_THZ2)
    return H * f / (2 * stiffness) / np.tanh(H * f / (2 * KB * t))


class SelfConsistentTests(unittest.TestCase):
    def test_oscillator(self):
        for k2, t in ((2.0, 300.0), (2.0, 2000.0), (-0.3, 600.0)):
            crystal, pairs, quartic = quartic_oscillator(k2)
            result = scph_from_force_constants(crystal, pairs, quartic, [1, 1, 1], t)
            low, high = max(k2, 0) + 1e-6, 50.0
            for _ in range(200):
                middle = (low + high) / 2
                low, high = (middle, high) if k2 + 4.5 * spread(middle, t) > middle else (low, middle)
            wanted = np.sqrt(np.array([middle, 3.0, 4.0]) / MASS * EV_OVER_AMU_TO_THZ2)
            np.testing.assert_allclose(result.harmonic.frequencies([0, 0, 0])[3:], np.sort(wanted), rtol=1e-6)
            # Gibbs and Bogoliubov: the minimum over all springs, never below the exact free energy.
            springs = np.linspace(0.9 * middle, 1.1 * middle, 401)
            trial = [exact_free_energy(k, 0, 0, MASS, [t])[0] + (k2 - k) / 2 * spread(k, t) + 9 / 8 * spread(k, t) ** 2 for k in springs]
            harmonic = sum(exact_free_energy(k, 0, 0, MASS, [t])[0] for k in (3.0, 4.0))
            basis = exact_double_well(k2, 9.0, t)
            self.assertGreater(result.free_energy - harmonic, basis - 1e-9)
            self.assertAlmostEqual(result.free_energy - harmonic, min(trial), 6)

    def test_entropy_is_the_derivative(self):
        crystal, pairs, quartic = quartic_oscillator(-0.3)
        low, middle, high = scph_from_force_constants(crystal, pairs, quartic, [1, 1, 1], [599.0, 600.0, 601.0], tolerance=1e-10)
        self.assertAlmostEqual((low.free_energy - high.free_energy) / 2 / middle.entropy, 1, 6)

    def test_effective_springs_of_a_crystal(self):
        """The quartic energy of bond stretches gives each bond an effective spring along its axis."""
        mesh, t = (2, 2, 2), 700.0
        c, cells, axes, springs = bonded_crystal(0.02)
        quartic = OrderInterpolator(*pack(c, np.diag(mesh), 4, bond_tensor(cells, axes, 4, QUARTIC)))
        result = scph_from_force_constants(c, spring_pairs(cells, springs), quartic, mesh, t)
        extra = np.zeros(4)
        points = np.indices(mesh).reshape(3, -1).T / np.array(mesh)
        root = np.sqrt(np.repeat(c.masses, 3))
        for _ in range(100):
            model = HarmonicModel(c, spring_pairs(cells, springs + extra[:, None, None] * axes[:, :, None] * axes[:, None, :]))
            total = np.zeros(4)
            for q in points:
                values, vectors = np.linalg.eigh(model.dynamical(q))
                f = np.sqrt(np.maximum(values, 1e-9) * EV_OVER_AMU_TO_THZ2)
                move = np.exp(2j * np.pi * cells @ q)[:, None] * (axes @ (vectors / root[:, None])[3:]) - axes @ (vectors / root[:, None])[:3]
                amplitude = H * EV_OVER_AMU_TO_THZ2 / (2 * f) / np.tanh(H * f / (2 * KB * t))
                total += abs(move) ** 2 @ np.where(f > 0.01, amplitude, 0) / len(points)
            extra = QUARTIC / 2 * total
        for q in ([0.0, 0, 0], [0.5, 0, 0], [0.13, 0.31, -0.2]):
            np.testing.assert_allclose(result.harmonic.frequencies(q), model.frequencies(q), atol=1e-5)
        self.assertGreater(extra.min(), 0.05)

    def test_leading_order_is_the_loop(self):
        mesh, t = (2, 2, 2), 300.0
        c, cells, axes, springs = bonded_crystal()
        pairs = spring_pairs(cells, springs)
        base = thermal_properties(c, pairs, mesh, t).free_energy[0]
        changes = []
        for size in (1.0, 0.5):
            quartic = OrderInterpolator(*pack(c, np.diag(mesh), 4, bond_tensor(cells, axes, 4, size)))
            loop = anharmonic_properties(engine(mesh, mesh), t, quartic=quartic).loop[0]
            free = scph_from_force_constants(c, pairs, quartic, mesh, t, tolerance=1e-12).free_energy - base
            changes.append(free / loop - 1)
        self.assertLess(abs(changes[0]), 2e-3)
        self.assertAlmostEqual(changes[0] / changes[1], 2, delta=0.05)

    def test_soft_crystal_at_low_temperature(self):
        """Bonds that push the atoms apart: a stable solution exists at every temperature and minimizes F."""
        crystal = Crystal(3.2 * np.eye(3), ["A", "B"], [[0, 0, 0], [0.5, 0.5, 0.5]], [60.0, 30.0])
        cells = -np.array(list(np.ndindex(2, 2, 2)))
        axes = (2 * cells + 1) / np.sqrt(3)
        pairs = spring_pairs(cells, [-0.35 * np.outer(a, a) for a in axes])
        for atom, axis, sign in np.ndindex(2, 3, 2):
            spring = np.diag(0.8 + 1.2 * np.eye(3)[axis])
            cell = (1 - 2 * sign) * np.eye(3, dtype=int)[axis]
            pairs += [Pair(atom, atom, cell, -spring), Pair(atom, atom, [0, 0, 0], spring)]
        quartic = OrderInterpolator(*pack(crystal, 2 * np.eye(3), 4, bond_tensor(cells, axes, 4, 60.0)))
        self.assertLess(HarmonicModel(crystal, pairs).frequencies([0, 0, 0])[0], -1)
        temperatures = [600.0, 101.0, 100.0, 99.0]
        found = scph_from_force_constants(crystal, pairs, quartic, [2, 2, 2], temperatures)
        # Values of a direct minimization of the free energy over all symmetric force constants.
        self.assertAlmostEqual(found[0].free_energy, -0.2157485, 6)
        self.assertAlmostEqual(found[2].free_energy, 0.0590464, 6)
        self.assertAlmostEqual(found[2].harmonic.frequencies([0, 0, 0])[3], 1.209, 3)
        self.assertAlmostEqual((found[3].free_energy - found[1].free_energy) / 2, found[2].entropy, 7)
        alone = scph_from_force_constants(crystal, pairs, quartic, [2, 2, 2], 100.0)
        self.assertAlmostEqual(alone.free_energy, found[2].free_energy, 9)

    def test_input(self):
        crystal, pairs, quartic = quartic_oscillator(2.0)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            scph_from_force_constants(crystal, pairs, quartic, [1, 1, 1], -1.0)
        with self.assertRaisesRegex(ValueError, "fourth-order"):
            scph_from_force_constants(crystal, pairs, oscillator()[0], [1, 1, 1], 1.0)
        # Nothing stabilizes a mode without a quartic term.
        bad = spring_pairs(np.zeros((1, 3), int), [np.diag([2.0, -3.0, 4.0])])
        with self.assertRaisesRegex(ValueError, "found no self-consistent phonons"):
            scph_from_force_constants(crystal, bad, quartic, [1, 1, 1], 300.0)

    def test_double_wells(self):
        """Deep wells at low temperature leave a very soft mode, whose amplitude changes strongly with its spring."""
        for k2 in (-0.5, -1.0, -1.6, -3.0, -6.0, -20.0, -30.0):
            crystal, pairs, quartic = quartic_oscillator(k2)
            for t in (0.0, 30.0, 300.0):
                with self.subTest(k2=k2, t=t):
                    low, high = 1e-6, 50.0
                    for _ in range(100):
                        middle = np.sqrt(low * high)
                        low, high = (middle, high) if k2 + 4.5 * spread(middle, max(t, 1e-3)) > middle else (low, middle)
                    found = scph_from_force_constants(crystal, pairs, quartic, [1, 1, 1], t)
                    wanted = np.sqrt(middle / MASS * EV_OVER_AMU_TO_THZ2)
                    self.assertAlmostEqual(found.harmonic.frequencies([0, 0, 0])[3], wanted, 5)
                    self.assertLess(found.iterations, 30)

    def test_coupled_soft_modes(self):
        """A stronger mean field alone would never stabilize the first of these two modes."""
        crystal = oscillator()[0].crystal
        x, y, _ = np.c_[-np.eye(3), np.eye(3)]
        tensor = 9 * tensor_power(x, 4) + 70 * tensor_power(y, 4)
        for order in set(permutations((0, 0, 1, 1))):
            tensor = tensor - 6 * np.einsum("i,j,k,l->ijkl", *[(x, y)[i] for i in order])
        quartic = OrderInterpolator(*pack(crystal, np.eye(3, dtype=int), 4, lambda _: tensor))
        pairs = spring_pairs(np.zeros((1, 3), int), [np.diag([-1.0, 0.5, 4.0])])
        # Solutions of k₁ = -1 + 4.5⟨x²⟩ - 3⟨y²⟩ and k₂ = 0.5 + 35⟨y²⟩ - 3⟨x²⟩.
        for t, k in ((0.1, (0.0027551, 0.4433400)), (300.0, (0.0980108, 0.8434650))):
            a, b = (spread(stiffness, t) for stiffness in k)
            np.testing.assert_allclose([-1 + 4.5 * a - 3 * b, 0.5 + 35 * b - 3 * a], k, atol=2e-3 if t < 1 else 1e-5)
            found = scph_from_force_constants(crystal, pairs, quartic, [1, 1, 1], t).harmonic.frequencies([0, 0, 0])
            wanted = np.sqrt(np.array([*k, 4.0]) / MASS * EV_OVER_AMU_TO_THZ2)
            np.testing.assert_allclose(found[3:], wanted, atol=1e-2 if t < 1 else 1e-4)


def exact_double_well(k2, k4, t, size=120):
    """Free energy from the levels of k2 x²/2 + k4 x⁴/24 on the basis of a stable oscillator."""
    k = 2.0
    f = np.sqrt(k / MASS * EV_OVER_AMU_TO_THZ2)
    a = np.diag(np.sqrt(np.arange(1, size + 8)), 1)
    x = (a + a.T) * np.sqrt(H * f / (2 * k))
    energy = np.diag(H * f * (np.arange(size + 8) + 0.5)) + (k2 - k) / 2 * x @ x + k4 / 24 * x @ x @ x @ x
    levels = np.linalg.eigvalsh(energy[:size, :size])
    return levels[0] - KB * t * np.log(np.exp(-(levels - levels[0]) / (KB * t)).sum())


class ShiftedTests(unittest.TestCase):
    MESH = (3, 3, 3)

    def setUp(self):
        c, cells, axes, _ = bonded_crystal(0.02)
        self.quartic = OrderInterpolator(*pack(c, 2 * np.eye(3), 4, bond_tensor(cells, axes, 4, QUARTIC)))
        self.engine = engine(self.MESH, [2, 2, 2], 0.02)

    def test_diagonal_is_the_shift(self):
        models = shifted_phonons(self.engine, [0.0, 400.0], epsilon=0.3, quartic=self.quartic)
        for t, model in zip([0.0, 400.0], models, strict=True):
            for q in self.engine.points[[0, 1, 5, 14]]:
                shifts = self.engine.shifts(q, t, epsilon=0.3, quartic=self.quartic)
                f, legs = self.engine._modes(q)
                change = model.force_constants(q) - self.engine.harmonic.force_constants(q)
                np.testing.assert_allclose(np.einsum("ij,ik,kj->j", legs.conj(), change, legs).real / H, shifts.total, atol=1e-7)
                if q.any():
                    np.testing.assert_allclose(model.frequencies(q), f + shifts.total, atol=0.02)

    def test_symmetry(self):
        short, full = (shifted_phonons(self.engine, 400.0, epsilon=0.3, symmetry=s) for s in (True, False))
        for q in ([0, 0, 0], [1 / 3, 0, 2 / 3], [0.11, 0.23, -0.4]):
            np.testing.assert_allclose(short.force_constants(q), full.force_constants(q), atol=1e-10)

    def test_conductivity_with_shifted_phonons(self):
        model = shifted_phonons(self.engine, 400.0, epsilon=0.3, quartic=self.quartic)
        calc = Transport(SelfEnergy(self.engine.cubic, model, self.MESH), symmetry=True)
        plain = Transport(self.engine, symmetry=True)
        np.testing.assert_allclose(calc.frequencies[5], model.frequencies(self.engine.points[5]))
        ratio = calc.solve(400.0, sigma=0.5).rta[0, 0] / plain.solve(400.0, sigma=0.5).rta[0, 0]
        self.assertGreater(abs(ratio - 1), 1e-3)
        self.assertLess(abs(ratio - 1), 0.3)


if __name__ == "__main__":
    unittest.main()
