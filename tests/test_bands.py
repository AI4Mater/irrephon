"""Branches connected by irreps, and rotational invariance of force constants."""

import unittest

import numpy as np

from benchmarks.check_polar import engine
from irrephon.harmonic.bands import band_structure
from irrephon.harmonic.dynamical import Pair, central_force_model
from irrephon.harmonic.invariance import enforce_invariance, invariance_residual
from irrephon.harmonic.model import HarmonicModel
from irrephon.harmonic.realspace import symmetrize_force_constants
from irrephon.harmonic.spectra import symmetry_report
from irrephon.symmetry.operations import space_group_operations
from irrephon.symmetry.structure import Crystal, diamond

from .test_phonons import _wurtzite


def graphene():
    return Crystal(np.array([[2.46, -1.23, 0], [0, 2.46 * np.sqrt(3) / 2, 0], [0, 0, 20]]),
                   ["C", "C"], [[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]], [12.011, 12.011])


def noisy(crystal, reach, stiffness, seed=3):
    """Symmetric force constants that respect translations only."""
    pairs = [Pair(p.kappa, p.kappa_prime, p.cell, p.phi) for p in central_force_model(crystal, reach, stiffness)]
    random = np.random.default_rng(seed)
    for p in pairs:
        p.phi = p.phi + 0.05 * stiffness * random.normal(size=(3, 3))
    pairs = symmetrize_force_constants(crystal, pairs)
    total = np.zeros((crystal.n_atoms, 3, 3))
    for p in pairs:
        total[p.kappa] += p.phi
    return pairs + [Pair(a, a, np.zeros(3), -(t + t.T) / 2) for a, t in enumerate(total)]


class BandTests(unittest.TestCase):
    def test_sorted_frequencies_agree(self):
        for crystal, bond, path in (
            (diamond(3.57), 2.53, [[0, 0, 0], [0.5, 0.5, 0], [0.75, 0.5, 0.25], [0.5, 0, 0], [0, 0, 0]]),
            (_wurtzite(), 3.3, [[0, 0, 0], [0.5, 0, 0], [1 / 3, 1 / 3, 0], [0, 0, 0], [0, 0, 0.5], [0.5, 0, 0.5]]),
        ):
            model = HarmonicModel(crystal, central_force_model(crystal, bond, 5.0))
            for s in band_structure(crystal, model, path, points=7):
                expected = [model.frequencies(q) for q in s.q]
                np.testing.assert_allclose(np.sort(s.frequencies, axis=1), expected, atol=1e-4)

    def test_branches_are_smooth_through_a_crossing(self):
        c = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), ["Na", "Cl"],
                    [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
        springs = central_force_model(c, 2.83, 0.7) + central_force_model(c, 4.01, 0.9)
        s, = band_structure(c, springs, [[0, 0, 0], [0.5, 0.5, 0]], points=201)
        kink = abs(np.diff(s.frequencies, n=2, axis=0)).max()
        ordered = abs(np.diff(np.sort(s.frequencies, axis=1), n=2, axis=0)).max()
        self.assertLess(2 * kink, ordered)
        gap = s.frequencies[:, 1] - s.frequencies[:, 4]  # longitudinal minus transverse optical
        self.assertLess(gap[40], -0.05)
        self.assertGreater(gap[-1], 1)
        self.assertEqual(s.irreps, ["DT1"] * 2 + ["DT5"] * 4)
        self.assertEqual(s.start, {"GM4-": {"DT1": 1, "DT5": 1}})
        np.testing.assert_allclose(s.frequencies[:, 2], s.frequencies[:, 3], atol=1e-6)

    def test_compatibility_counts_every_mode(self):
        c = _wurtzite()
        for s in band_structure(c, central_force_model(c, 3.3, 5.0), [[0, 0, 0], [0, 0, 0.5], [0.5, 0, 0.5]], points=3):
            size = {name: round(abs(x[0])) for name, x in s.characters.items()}
            for q, table in ((s.q[0], s.start), (s.q[-1], s.end)):
                dims = {label: (d, m) for label, d, m in symmetry_report(c, q)["irreps"]}
                self.assertEqual(set(dims), set(table))
                for label, counts in table.items():
                    self.assertEqual(sum(size[k] * v for k, v in counts.items()), dims[label][0])
                for name in s.characters:
                    total = sum(dims[label][1] * counts.get(name, 0) for label, counts in table.items())
                    self.assertEqual(total * size[name], s.irreps.count(name))

    def test_tetragonal_example_of_the_international_tables(self):
        # Vol. D, section 2.1.3.6.1: along a* the four one-dimensional irreps give
        # two even and two odd branches, and the pair gives one of each.
        plane = [(.2, .1), (.8, .9), (.9, .8), (.1, .8), (.2, .9), (.8, .1), (.9, .2), (.1, .2)]
        c = Crystal(np.diag([7.0, 7.0, 5.0]), ["Na", "Cl"] + ["O"] * 8,
                    [[0, 0, 0], [.5, .5, .6], *([x, y, 0] for x, y in plane)], [23.0, 35.0] + [16.0] * 8)
        s, = band_structure(c, central_force_model(c, 3.0, 2.0), [[0, 0, 0], [0.5, 0, 0]], points=3)
        rows = sorted(tuple(sorted(row.items())) for row in s.start.values())
        self.assertEqual(rows, [(("DT1", 1),), (("DT1", 1),), (("DT1", 1), ("DT2", 1)), (("DT2", 1),), (("DT2", 1),)])

    def test_polar_limit(self):
        model = engine(np.array([2, 2, 2])).harmonic
        self.assertIsNotNone(model.nac)
        s, = band_structure(model.crystal, model, [[0, 0, 0], [0.5, 0.5, 0]], points=101)
        np.testing.assert_allclose(np.sort(s.frequencies[0]), model.frequencies([0, 0, 0], [0.5, 0.5, 0]), atol=1e-4)
        self.assertGreater(s.frequencies[0, 1] - s.frequencies[0, 4], 1)
        self.assertLess(abs(np.diff(s.frequencies[:3], axis=0)).max(), 0.3)


class InvarianceTests(unittest.TestCase):
    def test_unstretched_springs_satisfy_all(self):
        for c, bond in ((diamond(3.57), 2.53), (_wurtzite(), 3.3), (graphene(), 2.46)):
            self.assertLess(max(invariance_residual(c, central_force_model(c, bond, 5.0)).largest), 1e-10)

    def test_only_anisotropic_stress_is_seen(self):
        # Bonds along the axes under tension t: a turned bond pulls back with t/length.
        c = Crystal(3.0 * np.eye(3), ["C"], [[0, 0, 0]], [12.0])
        for tension, seen in ((np.ones(3), 0), (np.array([1.0, 0, 0]), 2 * 9)):
            pairs = [Pair(0, 0, s * e, -t * (np.eye(3) - np.outer(e, e)))
                     for e, t in zip(np.eye(3), tension, strict=True) for s in (1, -1)]
            pairs = _with_translations(c, pairs)
            translation, rotation, huang = invariance_residual(c, pairs).largest
            self.assertLess(max(translation, rotation), 1e-12)
            self.assertAlmostEqual(huang, seen)

    def test_correction_is_the_nearest_solution(self):
        c = _wurtzite()
        pairs = noisy(c, 3.3, 5.0)
        self.assertGreater(min(invariance_residual(c, pairs).largest[1:]), 0.1)
        fixed = enforce_invariance(c, pairs)
        self.assertLess(max(invariance_residual(c, fixed).largest), 1e-8)
        # A projection: exact force constants stay, a second pass changes nothing,
        # and the correction is orthogonal to the difference of two solutions.
        exact = enforce_invariance(c, central_force_model(c, 3.3, 5.0))
        table = lambda ps: {(p.kappa, p.kappa_prime, *map(int, p.cell)): p.phi for p in ps}  # noqa: E731
        a, b = table(fixed), table(enforce_invariance(c, fixed))
        spring = {}
        for p in central_force_model(c, 3.3, 5.0):
            key = (p.kappa, p.kappa_prime, *map(int, p.cell))
            spring[key] = spring.get(key, 0) + p.phi
        original = {}
        for p in pairs:
            key = (p.kappa, p.kappa_prime, *map(int, p.cell))
            original[key] = original.get(key, 0) + p.phi
        for key, phi in a.items():
            np.testing.assert_allclose(b[key], phi, atol=1e-9)
        for key, phi in table(exact).items():
            np.testing.assert_allclose(spring[key], phi, atol=1e-9)
        inner = sum(np.sum((original[k] - a[k]) * (a[k] - spring[k])) for k in a)
        size = sum(np.sum((original[k] - a[k]) ** 2) for k in a)
        self.assertLess(abs(inner), 1e-8 * size)
        # Symmetry survives, since the check compares every block with its images.
        HarmonicModel(c, fixed).check_symmetry(space_group_operations(c), rtol=1e-8)

    def test_free_sheet_bends_quadratically(self):
        c = graphene()
        pairs = noisy(c, 4.3, 5.0)
        for p in pairs:  # some out-of-plane stiffness, so that the sheet is stable
            if p.kappa != p.kappa_prime or np.any(p.cell):
                p.phi = p.phi - np.diag([0, 0, 0.5])
        pairs = _with_translations(c, pairs)

        def exponent(ps):
            model = HarmonicModel(c, ps)
            z = [model.dynamical(np.array([t, 0, 0]))[2::3, 2::3] for t in (0.004, 0.008)]
            low = [np.linalg.eigvalsh(m)[0] for m in z]
            return np.log2(abs(low[1] / low[0])) / 2

        self.assertAlmostEqual(exponent(pairs), 1, places=2)
        self.assertAlmostEqual(exponent(enforce_invariance(c, pairs)), 2, places=2)
        self.assertAlmostEqual(exponent(enforce_invariance(c, pairs, stress_free=False)), 1, places=2)


def _with_translations(crystal, pairs):
    total = np.zeros((crystal.n_atoms, 3, 3))
    for p in pairs:
        total[p.kappa] += p.phi
    return pairs + [Pair(a, a, np.zeros(3), -t) for a, t in enumerate(total)]
