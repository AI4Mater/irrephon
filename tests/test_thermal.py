"""Harmonic thermodynamics against closed forms, and optical selection rules."""

import unittest

import numpy as np

from benchmarks.reproduce_prb import rocksalt
from irrephon.harmonic.dynamical import Pair, central_force_model
from irrephon.harmonic.model import HarmonicModel
from irrephon.harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H
from irrephon.harmonic.spectra import symmetry_report
from irrephon.harmonic.thermal import thermal_properties
from irrephon.symmetry.structure import Crystal, diamond, perovskite

from .test_phonons import _wurtzite


class ThermalTests(unittest.TestCase):
    def test_einstein_oscillators(self):
        c = Crystal(np.diag([3.0, 4.0, 5.0]), ["C"], [[0, 0, 0]], [12.0])
        k = np.array([4.0, 9.0, 16.0])
        f = np.sqrt(EV_OVER_AMU_TO_THZ2 * k / 12)
        t = np.array([0.0, 40.0, 900.0])
        r = thermal_properties(c, [Pair(0, 0, np.zeros(3), np.diag(k))], [2, 2, 2], t)
        coth = np.array([np.ones(3), *(1 / np.tanh(H * f / (2 * KB * x)) for x in t[1:])])
        np.testing.assert_allclose(r.energy, (H * f / 2 * coth).sum(axis=1))
        np.testing.assert_allclose(r.displacements[:, 0], [np.diag(H * f / (2 * k) * x) for x in coth])
        np.testing.assert_allclose(r.free_energy[1:], [
            KB * x * np.log(2 * np.sinh(H * f / (2 * KB * x))).sum() for x in t[1:]])
        self.assertEqual(r.entropy[0], 0)

    def test_thermodynamic_relations(self):
        c = _wurtzite()
        pairs = central_force_model(c, 3.3, 5.0)
        step = 0.01
        r = thermal_properties(c, pairs, [4, 4, 3], [300 - step, 300, 300 + step])
        self.assertAlmostEqual(-(r.free_energy[2] - r.free_energy[0]) / (2 * step), r.entropy[1], places=9)
        self.assertAlmostEqual((r.energy[2] - r.energy[0]) / (2 * step), r.heat_capacity[1], places=9)

    def test_symmetry_and_classical_limit(self):
        c = _wurtzite()
        pairs = central_force_model(c, 3.3, 5.0)
        mesh = np.array([4, 4, 3])
        a, b = (thermal_properties(c, pairs, mesh, [0, 5e4], symmetry=s) for s in (True, False))
        np.testing.assert_allclose(a.free_energy, b.free_energy, rtol=1e-12)
        np.testing.assert_allclose(a.displacements, b.displacements, atol=1e-10 * b.displacements.max())
        # Equipartition: the covariance is kT times the inverse force constants, without Γ translations.
        model, total = HarmonicModel(c, pairs), 0
        for q in np.indices(tuple(mesh)).reshape(3, -1).T / mesh:
            d = model.dynamical(q)
            total = total + np.linalg.pinv(d, rcond=1e-9, hermitian=True).real
        inverse = total.reshape(4, 3, 4, 3) / mesh.prod()
        expected = [KB * 5e4 * inverse[k, :, k] / c.masses[k] for k in range(4)]
        np.testing.assert_allclose(a.displacements[1], expected, rtol=1e-4, atol=1e-8)
        self.assertAlmostEqual(a.heat_capacity[1] / KB, 12 - 3 / mesh.prod(), places=3)

    def test_rejects_unstable_and_reports_soft_modes(self):
        c = Crystal(np.eye(3) * 3, ["C"], [[0, 0, 0]], [12.0])
        with self.assertRaisesRegex(ValueError, "unstable"):
            thermal_properties(c, [Pair(0, 0, np.zeros(3), -np.eye(3))], [1, 1, 1], 300)
        with self.assertWarnsRegex(UserWarning, "21 modes"):
            thermal_properties(c, [Pair(0, 0, np.zeros(3), np.zeros((3, 3)))], [2, 2, 2], 300)


class OpticalTests(unittest.TestCase):
    def modes(self, crystal):
        """Sorted (dimension, count, infrared, raman)."""
        report = symmetry_report(crystal, [0, 0, 0])
        dimension = {label: d for label, d, _ in report["irreps"]}
        return sorted((dimension[label], *rest) for label, *rest in report["optical_modes"])

    def test_known_crystals(self):
        self.assertEqual(self.modes(diamond()), [(3, 1, False, True)])  # T2g
        self.assertEqual(self.modes(rocksalt()), [(3, 1, True, False)])  # T1u
        self.assertEqual(self.modes(perovskite()), [(3, 1, False, False), (3, 3, True, False)])  # T2u, 3 T1u
        self.assertEqual(self.modes(_wurtzite()), [  # 2 B1, A1, E1, 2 E2
            (1, 1, True, True), (1, 2, False, False), (2, 1, True, True), (2, 2, False, True)])
        self.assertIsNone(symmetry_report(diamond(), [0.5, 0, 0])["optical_modes"])

    def test_tetragonal_example_of_the_international_tables(self):
        # Vol. D, chapter 2.1, tables 2.1.3.1 and 2.1.3.8: ten atoms in P4mm.
        plane = [(.2, .1), (.8, .9), (.9, .8), (.1, .8), (.2, .9), (.8, .1), (.9, .2), (.1, .2)]
        c = Crystal(np.diag([7.0, 7.0, 5.0]), ["Na", "Cl"] + ["O"] * 8,
                    [[0, 0, 0], [.5, .5, .6], *([x, y, 0] for x, y in plane)], [23.0, 35.0] + [16.0] * 8)
        irreps = sorted((d, m) for _, d, m in symmetry_report(c, [0, 0, 0])["irreps"])
        self.assertEqual(irreps, [(1, 3), (1, 3), (1, 3), (1, 5), (2, 8)])
        self.assertEqual(self.modes(c), [(1, 3, False, False), (1, 3, False, True), (1, 3, False, True),
                                         (1, 4, True, True), (2, 7, True, True)])
