"""Phonons and force constants from thermally displaced supercells of a model with terms up to sixth order."""

import unittest

import numpy as np

from irrephon import (
    Crystal,
    HarmonicModel,
    OrderInterpolator,
    scph_from_force_constants,
    scph_from_forces,
    thermal_displacements,
)
from irrephon.anharmonic.thermal_average import _supercell, _supercell_modes
from irrephon.harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H
from irrephon.symmetry.supercell import cells_in_supercell

from .test_free_energy import CUBIC, QUARTIC, bond_tensor, bonded_crystal
from .test_gruneisen import spring_pairs
from .test_higher_strain import pack
from .test_renormalized import quartic_oscillator, spread

MESH, T = (2, 2, 2), 700.0


class Bonds:
    """Forces of bonds with the stretch energy Σ c_n sⁿ / n! next to their harmonic springs."""

    def __init__(self, constants):
        self.crystal, self.cells, self.axes, self.springs = bonded_crystal()
        self.constants, self.calls = constants, 0
        self.pairs = spring_pairs(self.cells, self.springs)

    def interpolator(self, order):
        tensor = bond_tensor(self.cells, self.axes, order, self.constants[order])
        return OrderInterpolator(*pack(self.crystal, np.diag(MESH), order, tensor))

    def __call__(self, S, u):
        self.calls += 1
        origins = np.asarray(cells_in_supercell(S), int)
        lookup = {tuple(r % np.diag(S)): i for i, r in enumerate(origins)}
        out = np.zeros_like(u)
        for cell, axis, spring in zip(self.cells, self.axes, self.springs, strict=True):
            other = [lookup[tuple((r + cell) % np.diag(S))] for r in origins]
            d = u[other, 1] - u[:, 0]
            s = d @ axis
            size = sum(c * s ** (n - 1) / np.prod(np.arange(1.0, n)) for n, c in self.constants.items())
            pull = d @ spring + size[:, None] * axis
            out[:, 0] += pull
            out[other, 1] -= pull
        return out


class ThermalAverageTests(unittest.TestCase):
    def test_displacements_have_the_thermal_distribution(self):
        crystal, pairs, _ = quartic_oscillator(2.0)
        u = thermal_displacements(HarmonicModel(crystal, pairs), (1, 1, 1), 300.0, 40000)
        np.testing.assert_allclose(np.mean((u[:, 0, 1] - u[:, 0, 0]) ** 2, axis=0), [spread(k, 300.0) for k in (2, 3, 4)], rtol=0.03)
        np.testing.assert_allclose(np.einsum("sax,a->sx", u[:, 0], crystal.masses), 0, atol=1e-10)
        # An unstable mode moves like a stable one.
        soft = thermal_displacements(HarmonicModel(crystal, quartic_oscillator(-2.0)[1]), (1, 1, 1), 300.0, 40000)
        np.testing.assert_allclose(soft.std(axis=0), u.std(axis=0), atol=1e-10)

    def test_supercell_of_lower_symmetry(self):
        """Doubling a cubic crystal along one axis breaks its symmetry."""
        bonds = Bonds({3: CUBIC})
        model = HarmonicModel(bonds.crystal, bonds.pairs)
        for supercell in (np.diag([1, 1, 2]), np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])):
            found = np.sort(_supercell_modes(model, supercell)[0])
            size = round(abs(np.linalg.det(supercell)))
            points = [[0, 0, 0], [0, 0, 0.5]][:size]
            wanted = np.sort(np.concatenate([model.frequencies(q) for q in points]))
            np.testing.assert_allclose(found, np.delete(wanted, np.argsort(abs(wanted))[:3]), atol=1e-6)

    def test_quartic_potential_is_exact(self):
        """The smallest number of supercells recovers the force constants of a potential of fourth order."""
        model = Bonds({3: CUBIC, 4: QUARTIC})
        result = scph_from_forces(model.crystal, model.pairs, model, MESH, MESH, T, samples=30)
        self.assertEqual(model.calls, 30)
        self.assertLess(result.residual, 1e-9)
        self.assertLess(result.condition, 1e4)
        q = [0.5, 0.0, 0.0]
        exact = scph_from_force_constants(model.crystal, model.pairs, model.interpolator(4), MESH, T).harmonic
        np.testing.assert_allclose(result.harmonic.frequencies(q), exact.frequencies(q), atol=1e-6)
        np.testing.assert_allclose(result.cubic.tensor([q, q, [0, 0, 0]]), model.interpolator(3).tensor([q, q, [0, 0, 0]]), atol=1e-6)
        args = [q, q, q, q]
        np.testing.assert_allclose(result.quartic.tensor(args), model.interpolator(4).tensor(args), atol=1e-4)

    def test_higher_orders(self):
        """Wick: the average of the second derivative of c₆ s⁶/6! is c₆⟨s²⟩²/8, that of c₄ s⁴/4! is c₄⟨s²⟩/2."""
        model = Bonds({3: CUBIC, 4: QUARTIC, 5: -200.0, 6: 30000.0})
        wanted, q = self.effective(model), [0.5, 0.5, 0.0]
        plain = scph_from_force_constants(model.crystal, model.pairs, model.interpolator(4), MESH, T).harmonic.frequencies(q)
        self.assertGreater(abs(plain - wanted(q)).max(), 0.05)
        found = scph_from_forces(model.crystal, model.pairs, model, MESH, MESH, T, samples=100)
        np.testing.assert_allclose(found.harmonic.frequencies(q), wanted(q), atol=0.03)
        rough = scph_from_forces(model.crystal, model.pairs, model, MESH, MESH, T, samples=100, order=2)
        self.assertGreater(abs(rough.harmonic.frequencies(q) - wanted(q)).max(), abs(found.harmonic.frequencies(q) - wanted(q)).max())
        self.assertIsNone(rough.cubic)

    def test_double_well_and_saved_data(self):
        """The fitted curvature is that at the top of the barrier, and the effective phonons are stable."""
        crystal, pairs, quartic = quartic_oscillator(-2.0)

        def forces(_, u):
            d = u[:, 1] - u[:, 0]
            pull = d * [-2.0, 3.0, 4.0] + 9 * d**3 / 6 * [1, 0, 0]
            return np.stack([pull, -pull], axis=1)

        cell, zero = (1, 1, 1), [0, 0, 0]
        found = scph_from_forces(crystal, pairs, forces, cell, cell, 300.0, samples=60)
        exact = scph_from_force_constants(crystal, pairs, quartic, cell, 300.0).harmonic
        self.assertLess(HarmonicModel(crystal, pairs).frequencies(zero)[0], -1)
        np.testing.assert_allclose(found.coefficients[2], 0, atol=1e-8)
        np.testing.assert_allclose(found.harmonic.frequencies(zero)[3:], exact.frequencies(zero)[3:], atol=1e-5)
        again = scph_from_forces(crystal, pairs, None, cell, cell, 300.0, data=(found.displacements, found.forces))
        np.testing.assert_allclose(again.harmonic.frequencies(zero), found.harmonic.frequencies(zero), atol=1e-5)

    def test_forbidden_order(self):
        """Inversion between the two atoms forbids all cubic derivatives."""
        crystal = Crystal(3.2 * np.eye(3), ["A", "B"], [[0, 0, 0], [0.5] * 3], [60.0, 30.0])

        def forces(_, u):
            x = u[:, 1] - u[:, 0]
            return np.stack([x + x**3, -x - x**3], axis=1)

        cell, zero = [1, 1, 1], [0, 0, 0]
        result = scph_from_forces(crystal, spring_pairs(np.zeros((1, 3), int), [np.eye(3)]), forces, cell, cell, 300.0, samples=8)
        self.assertEqual([len(result.coefficients[n]) for n in (2, 3, 4)], [1, 0, 2])
        self.assertLess(result.residual, 1e-9)
        np.testing.assert_allclose(result.cubic.tensor([zero] * 3), 0)

    def test_zero_modes_keep_the_centre_of_mass(self):
        """An optical mode without stiffness mixes with the translations in a plain diagonalization."""
        widths = []
        for k in (0.0, 1e-14):
            crystal, pairs, _ = quartic_oscillator(k)
            u = thermal_displacements(HarmonicModel(crystal, pairs), (1, 1, 1), 300.0, 4000)[:, 0]
            np.testing.assert_allclose(np.einsum("sax,a->sx", u, crystal.masses), 0, atol=1e-9)
            widths.append((u[:, 1] - u[:, 0]).std(axis=0))
        np.testing.assert_allclose(*widths, rtol=1e-6)

    def test_too_few_calculations(self):
        crystal, pairs, _ = quartic_oscillator(2.0)
        calls = []

        def forces(_, u):
            calls.append(u)
            pull = (u[:, 1] - u[:, 0]) * [2.0, 3.0, 4.0]
            return np.stack([pull, -pull], axis=1)

        args = (crystal, pairs, forces, [1, 1, 1], [1, 1, 1], 300.0)
        # The first rounds have one calculation each, which determines nothing yet.
        self.assertLess(scph_from_forces(*args, samples=12, rounds=12).residual, 1e-9)
        self.assertEqual(len(calls), 12)
        calls.clear()
        # In graphene two cells give six equations for six unknowns, but not six independent ones.
        graphene = Crystal([[2.46, -1.23, 0], [0, 1.23 * 3**0.5, 0], [0, 0, 15]], ["C", "C"], [[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0]], [12.0, 12.0])
        springs = spring_pairs(np.zeros((1, 3), int), [np.eye(3)])
        with self.assertRaisesRegex(ValueError, "2 displaced supercells determine only 5 of 6"):
            scph_from_forces(graphene, springs, *args[2:], samples=2)
        self.assertEqual(calls, [])
        # Displacements that are almost the same determine the derivatives only barely.
        u = thermal_displacements(HarmonicModel(crystal, pairs), [1, 1, 1], 300.0, 40)
        u = u[:1] + 1e-3 * u
        with self.assertWarnsRegex(RuntimeWarning, "condition number"):
            scph_from_forces(crystal, pairs, None, *args[3:], order=3, data=(u, np.array([forces(None, x) for x in u])))
        still = np.zeros((50, 1, 2, 3))
        with self.assertRaisesRegex(ValueError, "determine only 0 of"):
            scph_from_forces(crystal, pairs, None, *args[3:], order=2, data=(still, still))
        for wrong in ([1.9, 1, 1], [1, 0, 1], [np.inf, 1, 1], np.array([1 + 0.1j, 1, 1]), [2**63 + 1, 1, 1], np.ones((3, 3), int)):
            with self.assertRaisesRegex(ValueError, "supercell matrix"):
                thermal_displacements(HarmonicModel(crystal, pairs), wrong, 300.0, 1)
        # The third row is the sum of the others, but the floating-point determinant is not zero.
        singular = [[200000, 1, 200000], [1, 200000, 200000], [200001, 200001, 400000]]
        for wrong in (singular, [1000, 1001, 1]):
            with self.assertRaisesRegex(ValueError, "supercell matrix"):
                _supercell(wrong)
        for right in ([1000, 1000, 1], [100, 100, 100], [[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 1, 0], [1, 0, 0], [0, 0, 1]]):
            np.testing.assert_array_equal(_supercell(right), np.diag(right) if np.ndim(right) == 1 else right)
        with self.assertRaisesRegex(ValueError, "no stiffness"):
            thermal_displacements(HarmonicModel(crystal, []), (1, 1, 1), 300.0, 1)

    def test_input(self):
        model = Bonds({4: QUARTIC})
        args = (model.crystal, model.pairs, model, MESH, MESH, T)
        with self.assertRaisesRegex(ValueError, "at least 28 force calculations, got 5"):
            scph_from_forces(*args, samples=5)
        with self.assertRaisesRegex(ValueError, "order 2, 3 or 4"):
            scph_from_forces(*args, order=5)
        with self.assertRaisesRegex(ValueError, "force function or data"):
            scph_from_forces(*args[:2], None, *args[3:])
        with self.assertRaisesRegex(ValueError, "must have the shape"):
            scph_from_forces(*args[:2], None, *args[3:], data=(np.zeros((30, 8, 1, 3)), np.zeros((30, 8, 1, 3))))

    @staticmethod
    def effective(model):
        """Frequencies with the exact effective spring of each bond, iterated on the supercell mesh."""
        c, cells, axes = model.crystal, model.cells, model.axes
        points = np.indices(MESH).reshape(3, -1).T / np.array(MESH)
        root = np.sqrt(np.repeat(c.masses, 3))[:, None]
        extra = np.zeros(len(cells))
        for _ in range(100):
            springs = model.springs + extra[:, None, None] * axes[:, :, None] * axes[:, None, :]
            harmonic = HarmonicModel(c, spring_pairs(cells, springs))
            square = np.zeros(len(cells))
            for q in points:
                values, vectors = np.linalg.eigh(harmonic.dynamical(q))
                f = np.sqrt(np.maximum(values, 1e-9) * EV_OVER_AMU_TO_THZ2)
                legs = vectors / root
                move = np.exp(2j * np.pi * cells @ q)[:, None] * (axes @ legs[3:]) - axes @ legs[:3]
                amplitude = H * EV_OVER_AMU_TO_THZ2 / (2 * f) / np.tanh(H * f / (2 * KB * T))
                square += abs(move) ** 2 @ np.where(f > 0.01, amplitude, 0) / len(points)
            extra = model.constants[4] * square / 2 + model.constants[6] * square**2 / 8
        return harmonic.frequencies


if __name__ == "__main__":
    unittest.main()
