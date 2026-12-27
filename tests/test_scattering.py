"""One-phonon neutron intensities."""

import unittest

import numpy as np

from irrephon import HarmonicModel, band_structure, phonon_scattering, symmetry_report, thermal_properties
from irrephon.harmonic.dynamical import central_force_model
from irrephon.harmonic.modes import EV_OVER_AMU_TO_THZ2, KB, H
from irrephon.symmetry.structure import Crystal, diamond
from tests.test_phonons import _wurtzite

# KLiSO4 as printed in the UNISOFT manual, G. Eckold, report Jül-2639 (1992), pages 69 and 94.
# The second lattice vector is given there as (-2.571, 4.453, 0).
SPECIES = ["K", "K", "Li", "Li", "S", "S"] + 8 * ["O"]
POSITIONS = np.array([
    [0, 0, 0], [0, 0, 4.312], [0, 2.96874, 5.882], [2.571, 1.48437, 1.57], [0, 2.96874, 2.535],
    [2.571, 1.48437, 6.847], [0, 2.9687, 3.967], [2.571, 1.4844, 8.279], [1.3909, 2.9257, 2.0611],
    [1.1801, 1.5274, 6.3731], [4.4838, 4.1948, 2.0611], [3.2292, 0.2583, 6.3731],
    [4.4093, 1.7857, 2.0611], [3.3037, 2.6674, 6.3731]])
MASSES = np.array([39.10, 39.10, 6.94, 6.94, 32.06, 32.06] + 8 * [16.0])
LENGTHS = {"K": 0.35, "Li": -0.18, "S": 0.31, "O": 0.577}  # in 10 fm
ISOTROPIC = [0.0174, 0.0174, 0.0201, 0.0201, 0.0084, 0.0084, 0.0218, 0.0218]
OXYGEN = [  # xx, xy, xz, yy, yz of O2, O3 and O4; zz is 0.00507
    (0.00142, 0.00101, 0.00097, 0.00205, -0.00220), (0.00102, -0.00078, -0.00239, 0.00245, 0.00026),
    (0.00277, -0.00023, 0.00142, 0.00070, 0.00194)]
# Page 95: sums over the three acoustic modes at Γ, times 1000.
PRINTED = {(0, 0, 1): 0, (0, 0, 2): 100, (0, 0, 3): 0, (0, 1, 0): 6, (0, 1, 1): 119, (0, 1, 2): 45, (0, 1, 3): 55,
           (0, 2, 0): 60, (0, 2, 1): 103, (0, 2, 2): 70, (0, 2, 3): 152, (0, 3, 0): 3290, (0, 3, 1): 2, (0, 3, 2): 289}


def kliso4(height=4.453):
    lattice = np.array([[5.142, -2.571, 0], [0, height, 0], [0, 0, 8.624]])
    return Crystal(lattice, SPECIES, np.linalg.solve(lattice, POSITIONS.T).T, MASSES)


class ScatteringTests(unittest.TestCase):
    def test_acoustic_structure_factors_of_unisoft(self):
        crystal = kliso4()
        tensors = [u * np.eye(3) for u in ISOTROPIC]
        for xx, xy, xz, yy, yz in OXYGEN:
            for s in (1, -1):  # the second atom follows from the screw axis
                tensors.append([[xx, xy, s * xz], [xy, yy, s * yz], [s * xz, s * yz, 0.00507]])
        result = phonon_scattering(crystal, central_force_model(crystal, 3.3, 5.0), list(PRINTED), LENGTHS, 298,
                                   displacements=tensors)
        self.assertLess(abs(result.frequencies[:, :3]).max(), 1e-4)
        self.assertGreater(result.frequencies[:, 3].min(), 0.1)
        # The eigenvectors printed by UNISOFT are not normalized. Their squared lengths are
        # 2.960 for the mode along z and 3.634 for the pair in the plane.
        along, plane = (v * MASSES.sum() for v in (0.408249**2 / 16, 2 * 0.5**2 / 39.10))
        q2 = result.momentum**2
        ours = 1000 * result.structure_factors[:, :3].sum(axis=1) / q2.sum(axis=1)
        ours *= along * q2[:, 2] + plane * (q2[:, 0] + q2[:, 1])
        # Three printed integers were added.
        np.testing.assert_allclose(ours, list(PRINTED.values()), atol=1.5)

    def test_symmetry_of_a_larger_cell(self):
        report = symmetry_report(kliso4(5.142 * np.sqrt(0.75)), [0, 0, 0], symprec=1e-2)
        # Page 95 lists four representations with seven frequencies each. Two are doubly degenerate, because
        # time reversal joins complex conjugate irreps, which are listed separately here.
        self.assertEqual([(d, m) for _, d, m in report["irreps"]], 6 * [(1, 7)])
        # Real symmetric blocks of A (six optical copies) and B, Hermitian blocks of the two pairs
        self.assertEqual(report["n_irreducible_derivatives"], 21 + 28 + 36 + 49)

    def test_classical_sum_over_modes(self):
        crystal = _wurtzite()
        model = HarmonicModel(crystal, central_force_model(crystal, 3.3, 5.0))
        b, wave, t = np.array([5.68, 5.68, 5.80, 5.80]), np.array([1.13, -0.27, 2.41]), 1e5
        u = thermal_properties(crystal, model, [3, 3, 3], [300]).displacements[0]
        result = phonon_scattering(crystal, model, [wave], b, t, displacements=u)
        total = np.sum(result.creation + result.annihilation)
        # ⟨|Σ b Q·u exp(-iQ·x)|²⟩ from the inverse force constants, without any eigenvector
        momentum = 2 * np.pi * np.linalg.solve(crystal.lattice.T, wave)
        weight = b * np.exp(-np.einsum("a,kab,b->k", momentum, u, momentum) / 2 + 2j * np.pi * crystal.frac @ wave)
        vector = np.kron(weight, momentum)
        expected = KB * t * np.vdot(vector, np.linalg.solve(model.force_constants(wave), vector)).real
        self.assertAlmostEqual(total / expected, 1, places=5)

    def test_detailed_balance_and_cold_limit(self):
        crystal = diamond(3.57)
        springs = central_force_model(crystal, 2.53, 8.0)
        wave = [[0.2, 1.1, 2.3]]
        warm = phonon_scattering(crystal, springs, wave, {"C": 6.646}, 500)
        np.testing.assert_allclose(warm.annihilation / warm.creation, np.exp(-H * warm.frequencies / (KB * 500)))
        cold = phonon_scattering(crystal, springs, wave, {"C": 6.646}, 0)
        np.testing.assert_allclose(cold.creation, H * EV_OVER_AMU_TO_THZ2 * cold.structure_factors
                                   / (2 * cold.frequencies))
        self.assertEqual(cold.annihilation.max(), 0)

    def test_glide_plane_hides_one_longitudinal_branch(self):
        # Along [100] diamond scatters as if its zone were twice as long.
        crystal = diamond(3.57)
        springs = central_force_model(crystal, 2.53, 8.0)
        line, = band_structure(crystal, springs, [[0, 0, 0], [0, 0.3, 0.3]], points=2)
        acoustic, optical = line.frequencies[-1, :2]
        self.assertGreater(optical - acoustic, 1)
        for h, seen in ((0.6, acoustic), (1.4, optical), (2.6, optical), (3.4, acoustic)):
            wave = crystal.lattice.T @ [h / 3.57, 0, 0]
            result = phonon_scattering(crystal, springs, [wave], {"C": 6.646}, 300)
            f = result.frequencies[0][result.structure_factors[0] > 1e-8]
            self.assertEqual(len(f), 1)
            self.assertAlmostEqual(f[0], seen, places=6)

    def test_intensity_does_not_depend_on_the_equivalent_direction(self):
        crystal = diamond(3.57)
        springs = central_force_model(crystal, 2.53, 8.0)
        cubic = np.array([[1.2, 0.3, 3], [0.3, 3, 1.2], [-1.2, 3, 0.3]]) / 3.57
        result = phonon_scattering(crystal, springs, cubic @ crystal.lattice, {"C": 6.646}, 300)
        np.testing.assert_allclose(result.creation, result.creation[[0, 0, 0]], rtol=1e-7)

    def test_input_and_soft_modes(self):
        crystal = diamond(3.57)
        springs = central_force_model(crystal, 2.53, 8.0)
        result = phonon_scattering(crystal, springs, [1, 1, 1], [6.646, 6.646], 300)
        self.assertEqual(np.isnan(result.creation[0]).tolist(), [True] * 3 + [False] * 3)
        wave = np.array([[0.2, 0.1, 1]])
        constant = phonon_scattering(crystal, springs, wave, {"C": 2.0}, 300).creation
        varying = phonon_scattering(crystal, springs, wave, [[2.0, 2.0]], 300).creation
        np.testing.assert_allclose(constant, varying)
        for bad in ({"lengths": {"Si": 4.1}}, {"lengths": [1.0]}, {"temperature": -1}, {"displacements": np.eye(3)},
                    {"direction": [1, 0, 0]}, {"wavevectors": [[0, 0]]}):
            arguments = {"wavevectors": wave, "lengths": {"C": 6.646}, "temperature": 300} | bad
            with self.assertRaises(ValueError):
                phonon_scattering(crystal, springs, **arguments)


if __name__ == "__main__":
    unittest.main()
