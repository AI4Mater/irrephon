"""Thermally averaged irreducible derivatives in a model with terms of every order up to six."""

import unittest

import numpy as np

from irrephon import OrderInterpolator, self_consistent_phonons, thermal_displacements, thermal_phonons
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

    def interpolator(self, order, scale=1.0):
        tensor = bond_tensor(self.cells, self.axes, order, scale * self.constants[order])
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
        from irrephon import HarmonicModel

        u = thermal_displacements(HarmonicModel(crystal, pairs), (1, 1, 1), 300.0, 40000)
        np.testing.assert_array_equal(u[:20000], -u[20000:])
        np.testing.assert_allclose(np.mean((u[:, 0, 1] - u[:, 0, 0]) ** 2, axis=0), [spread(k, 300.0) for k in (2, 3, 4)], rtol=0.03)
        np.testing.assert_allclose(np.einsum("sax,a->sx", u[:, 0], crystal.masses), 0, atol=1e-10)

    def test_quartic_potential_needs_no_samples(self):
        model = Bonds({3: CUBIC, 4: QUARTIC})
        cubic, quartic = model.interpolator(3), model.interpolator(4)
        result = thermal_phonons(model.crystal, model.pairs, model, MESH, MESH, T, cubic=cubic, quartic=quartic, samples=2, rounds=1)
        self.assertEqual(model.calls, 2)
        np.testing.assert_allclose(result.coefficients, 0, atol=1e-8)
        exact = self_consistent_phonons(model.crystal, model.pairs, quartic, MESH, T).harmonic
        np.testing.assert_allclose(result.harmonic.frequencies([0.5, 0, 0]), exact.frequencies([0.5, 0, 0]), atol=1e-6)

    def test_higher_orders(self):
        """Wick: the average of the second derivative of c₆ s⁶/6! is c₆⟨s²⟩²/8, that of c₄ s⁴/4! is c₄⟨s²⟩/2."""
        model = Bonds({3: CUBIC, 4: QUARTIC, 5: -200.0, 6: 30000.0})
        wanted = self.effective(model)
        q = [0.5, 0.5, 0.0]
        options = {"cubic": model.interpolator(3), "quartic": model.interpolator(4)}
        found = thermal_phonons(model.crystal, model.pairs, model, MESH, MESH, T, samples=100, rounds=3, **options)
        plain = self_consistent_phonons(model.crystal, model.pairs, options["quartic"], MESH, T).harmonic.frequencies(q)
        self.assertGreater(abs(plain - wanted(q)).max(), 0.05)
        np.testing.assert_allclose(found.harmonic.frequencies(q), wanted(q), atol=0.02)
        self.assertEqual(model.calls, 300)

        # Wrong cubic and quartic constants cost accuracy at a given number of samples but give no bias.
        off = {"cubic": model.interpolator(3, 0.8), "quartic": model.interpolator(4, 0.8)}
        rough = thermal_phonons(model.crystal, model.pairs, model, MESH, MESH, T, samples=100, rounds=3, **off)
        np.testing.assert_allclose(rough.harmonic.frequencies(q), wanted(q), atol=0.02)
        self.assertGreater(np.median(rough.errors / found.errors), 1.2)

    def test_error_bars(self):
        model = Bonds({3: CUBIC, 4: QUARTIC, 5: -200.0, 6: 30000.0})
        options = {"cubic": model.interpolator(3), "quartic": model.interpolator(4), "samples": 16, "rounds": 1}
        runs = [thermal_phonons(model.crystal, model.pairs, model, MESH, MESH, T, seed=s, **options) for s in range(24)]
        scatter = np.std([r.coefficients for r in runs], axis=0)
        predicted = np.sqrt(np.mean([r.errors**2 for r in runs], axis=0))
        np.testing.assert_array_less(abs(np.log(scatter / predicted)), np.log(2))

    def test_input(self):
        model = Bonds({4: QUARTIC})
        with self.assertRaisesRegex(ValueError, "same crystal and supercell"):
            thermal_phonons(model.crystal, model.pairs, model, (1, 1, 1), MESH, T, quartic=model.interpolator(4))
        with self.assertRaisesRegex(ValueError, "even number"):
            thermal_phonons(model.crystal, model.pairs, model, MESH, MESH, T, samples=3)

    @staticmethod
    def effective(model):
        """Frequencies with the exact effective spring of each bond, iterated on the supercell mesh."""
        from irrephon import HarmonicModel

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
