"""Little-group operations and characters against hand counts and, if installed, spgrep."""

import importlib.util
import unittest

import numpy as np

from benchmarks.check_spgrep import compare, compare_time_reversal, general_crystal, named_crystals
from irrephon import Crystal, phonon_spectrum, symmetry_report
from irrephon.harmonic.dynamical import central_force_model

RUTILE = named_crystals()[0][1]


class IrrepTests(unittest.TestCase):
    def test_rutile_doublets_at_X_differ_in_the_horizontal_mirror(self):
        """In-plane motion is even under z → −z and motion along z is odd."""
        report = symmetry_report(RUTILE, [0.5, 0, 0])
        self.assertEqual(sorted(entry[1:] for entry in report["irreps"]), [(2, 3), (2, 6)])
        mirror, = (i for i, op in enumerate(report["operations"]) if np.array_equal(op.rotation, np.diag([1, 1, -1])))
        for label, _dimension, copies in report["irreps"]:
            self.assertAlmostEqual(report["characters"][label][mirror], {6: 2, 3: -2}[copies])
        self.assertEqual(report["n_irreducible_derivatives"], 21 + 6)

    def test_characters_are_orthogonal_and_carry_the_lattice_phase(self):
        for q in ([0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0.5], [0.2, 0, 0]):
            report = symmetry_report(RUTILE, q)
            table = np.array([report["characters"][label] for label, _, _ in report["irreps"]])
            np.testing.assert_allclose(table @ table.conj().T, len(report["operations"]) * np.eye(len(table)), atol=1e-8)
        # Along (h, 0, 0) the glide y → −y squares to the cell vector (1, 0, 1): each eigenvalue is ± exp(−πi h).
        glide, = (i for i, op in enumerate(report["operations"]) if np.array_equal(op.rotation, np.diag([1, -1, 1])))
        self.assertEqual(report["irreps"][0][1], 1)
        np.testing.assert_allclose(table[:, glide] ** 2, np.exp(-2j * np.pi * 0.2), atol=1e-8)

    @unittest.skipUnless(importlib.util.find_spec("spgrep"), "needs spgrep")
    def test_displacements_split_as_in_spgrep(self):
        for name, crystal, q in named_crystals():
            with self.subTest(name):
                self.assertLess(compare(crystal, q)[1], 1e-9)
        # Another primitive cell with wrapped atoms.
        change = np.array([[1, 1, 0], [0, 1, 0], [0, 1, 1]])
        other = Crystal(RUTILE.lattice @ change, RUTILE.species, RUTILE.frac @ np.linalg.inv(change).T % 1, RUTILE.masses)
        self.assertEqual(compare(other, change.T @ [0.5, 0, 0])[0], [(2, 3), (2, 6)])
        # Groups with irreps that time reversal pairs with themselves or with each other.
        checked = 0
        for number in (19, 76, 106, 144, 198):
            crystal = general_crystal(number, np.random.default_rng(number))
            for q in ([0, 0, 0], [0, 0, 0.5], [0.5, 0.5, 0.5]):
                checked += compare_time_reversal(crystal, q)
        self.assertGreater(checked, 10)


class CharacterConventionTests(unittest.TestCase):
    def test_reported_characters_differ_by_the_translation_phase(self):
        """Rutile between Γ and X, where the fractions of a lattice vector matter."""
        q = np.array([0.2, 0.0, 0.0])
        report = symmetry_report(RUTILE, q)
        phase = np.exp(2j * np.pi * np.array([op.translation for op in report["operations"]]) @ q)
        self.assertGreater(np.abs(phase - 1).max(), 0.1)
        blocks = phonon_spectrum(RUTILE, central_force_model(RUTILE, 1.95, 10.0), [q])[0].derivatives
        self.assertEqual({b.label for b in blocks}, set(report["characters"]))
        for block in blocks:
            np.testing.assert_allclose(block.character, phase * report["characters"][block.label], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
