"""Isotropy subgroups of frozen-in modes against published tilt systems and spglib."""

import unittest

import numpy as np
import spglib

from irrephon import Crystal, HarmonicModel, distortions, mode_patterns
from irrephon.dynamical import central_force_model
from irrephon.structure import diamond

A = 4.0
PEROVSKITE = Crystal(A * np.eye(3), ["Ca", "Ti", "O", "O", "O"],
                     [[0.5, 0.5, 0.5], [0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]], [40.08, 47.87, 16, 16, 16])
R, M = [0.5, 0.5, 0.5], [0.5, 0.5, 0]


def tilts(axes):
    """Rotations of the TiO6 octahedron about Cartesian axes."""
    columns = []
    for axis in axes:
        u = np.zeros((5, 3))
        u[2:] = np.cross(np.eye(3)[axis], np.eye(3))
        columns.append(u.ravel())
    return np.array(columns).T


def found_by_spglib(distortion):
    cell = distortion.structure(0.1)
    numbers = [cell.species.index(name) for name in cell.species]
    return spglib.get_symmetry_dataset((cell.lattice.T, cell.frac, numbers), symprec=1e-4).number


class DistortionTests(unittest.TestCase):
    def check(self, result, expected):
        self.assertEqual({(d.number, d.dimension, d.variants) for d in result}, expected)
        self.assertEqual(len(result), len(expected))
        for d in result:
            self.assertEqual(found_by_spglib(d), d.number)

    def test_tilts_at_R_and_on_the_star_of_M(self):
        """Pure tilt systems of Howard and Stokes, Acta Cryst. B 54, 782 (1998)."""
        self.check(distortions(PEROVSKITE, [(R, tilts([0, 1, 2]))]),
                   {(140, 1, 6), (74, 1, 12), (167, 1, 8), (12, 2, 24), (15, 2, 24), (2, 3, 48)})
        self.check(distortions(PEROVSKITE, [(M, tilts([2]))]), {(127, 1, 6), (139, 1, 12), (204, 1, 8), (71, 3, 24)})

    def test_mixed_tilts_include_the_published_space_groups(self):
        result = distortions(PEROVSKITE, [(M, tilts([2])), (R, tilts([0, 1, 2]))])
        howard_stokes = {127, 139, 204, 71, 140, 74, 167, 12, 15, 2, 63, 62, 11, 137}
        self.assertLessEqual(howard_stokes, {d.number for d in result})
        for d in result:
            self.assertEqual(found_by_spglib(d), d.number)

    def test_one_arm_keeps_the_other_wavevectors_out(self):
        single, = distortions(PEROVSKITE, [(M, tilts([2]))], star=False)
        self.assertEqual((single.number, single.dimension, single.variants), (127, 1, 2))
        self.assertEqual(len(single.cells), 2)

    def test_nonsymmorphic_boundary_modes(self):
        """The pairs at X of diamond split into chiral, centred and general structures."""
        crystal = diamond(3.57)
        model = HarmonicModel(crystal, central_force_model(crystal, 2.53, 8.0))
        X = [0.5, 0, 0.5]
        # Groups 91 and 95, and 92 and 96, are mirror images of each other.
        for branch, expected in ((0, [{62}, {92, 96}, {19}]), (2, [{53}, {91, 95}, {17}]), (4, [{51}, {115}, {25}])):
            result = distortions(crystal, [(X, mode_patterns(crystal, model, X, branch))], star=False)
            self.assertEqual(len(result), 3)
            for allowed in expected:
                self.assertEqual(sum(d.number in allowed for d in result), 1)
            for d in result:
                self.assertEqual(found_by_spglib(d), d.number)

    def test_complex_wavevector_keeps_the_phase_as_a_free_choice(self):
        """A longitudinal wave at K of a triangular sheet needs q and -q together."""
        lattice = np.array([[3.0, -1.5, 0], [0, 1.5 * np.sqrt(3), 0], [0, 0, 9]])
        sheet = Crystal(lattice, ["C"], [[0, 0, 0]], [12.0])
        out_of_plane = np.array([[0], [0], [1.0]])
        result = distortions(sheet, [([1 / 3, 1 / 3, 0], out_of_plane)])
        self.assertEqual(max(d.dimension for d in result), 2)
        for d in result:
            self.assertEqual(d.patterns.shape[1:], (3, 1, 3))
            self.assertEqual(found_by_spglib(d), d.number)

    def test_energy_and_size_of_the_distortion(self):
        """Every pattern has the harmonic energy of its mode."""
        crystal = diamond(3.57)
        model = HarmonicModel(crystal, central_force_model(crystal, 2.53, 8.0))
        X = np.array([0.5, 0, 0.5])
        squared = (model.frequencies(X)[0] / 15.633302) ** 2 * crystal.masses[0]
        for d in distortions(crystal, [(X, mode_patterns(crystal, model, X))]):
            for pattern in d.patterns:
                energy = 0.0
                for p in model.pairs:
                    shifted = {tuple(np.round((np.linalg.solve(d.supercell, c)) % 1, 6) % 1): i for i, c in enumerate(d.cells)}
                    for i, c in enumerate(d.cells):
                        j = shifted[tuple(np.round((np.linalg.solve(d.supercell, c + p.cell)) % 1, 6) % 1)]
                        energy += pattern[i, p.kappa] @ p.phi @ pattern[j, p.kappa_prime]
                self.assertAlmostEqual(energy, squared, places=8)
            before = (d.cells[:, None] + crystal.frac[None]) @ crystal.lattice.T
            cell = d.structure(0.07)
            move = cell.frac - np.linalg.solve(cell.lattice, before.reshape(-1, 3).T).T
            self.assertAlmostEqual(np.linalg.norm((move - np.rint(move)) @ cell.lattice.T, axis=1).max(), 0.07, places=10)

    def test_unusable_patterns_are_refused(self):
        with self.assertRaisesRegex(ValueError, "complete degenerate set"):
            distortions(PEROVSKITE, [(R, tilts([0]))])
        with self.assertRaisesRegex(ValueError, "uniform translation"):
            distortions(PEROVSKITE, [([0, 0, 0], np.tile(np.eye(3), (5, 1)))])
        with self.assertRaisesRegex(ValueError, "max_cells"):
            distortions(PEROVSKITE, [([1 / 7, 0, 0], tilts([0]))])
        with self.assertRaisesRegex(ValueError, "weights"):
            distortions(PEROVSKITE, [(R, tilts([0, 1, 2]))])[0].structure(weights=[0])


if __name__ == "__main__":
    unittest.main()
