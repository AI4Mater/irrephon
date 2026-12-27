"""Nonsymmorphic crystals checked against forces and permutations of the supercell."""

import unittest

import numpy as np

from benchmarks.check_nonsymmorphic import check_crystal, count_by_permutation, crystals
from benchmarks.check_spgrep import general_crystal
from irrephon.derivatives.order import invariant_counts


class NonsymmorphicTests(unittest.TestCase):
    def test_measured_derivatives(self):
        # Screw axes of both hands, glide planes, and the fourfold modes of the K4 net.
        for name, _, crystal, mesh, cutoffs, orders in crystals():
            if name in ("hcp Mg", "tellurium", "tellurium, mirror image", "alpha-uranium", "K4 carbon"):
                with self.subTest(name=name, mesh=mesh):
                    _, errors = check_crystal(crystal, mesh, cutoffs, orders)
                    self.assertLess(max(errors), 1e-6)

    def test_counts_in_real_space(self):
        # P2_1/c, Fdd2, P4_1, P6_1 and Pa-3 with atoms in general positions.
        mesh = 2 * np.eye(3, dtype=int)
        for number in (14, 43, 76, 169, 205):
            with self.subTest(number=number):
                crystal = general_crystal(number, np.random.default_rng(number))
                self.assertEqual(invariant_counts(crystal, mesh, 4), count_by_permutation(crystal, mesh, 4))


if __name__ == "__main__":
    unittest.main()
