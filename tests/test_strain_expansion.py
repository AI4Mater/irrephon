"""Strain expansion of phonons against direct evaluation in the strained cells."""

import unittest

import numpy as np

from irrephon import Crystal, HarmonicModel, Quasiharmonic, StrainExpansion, design_strains, fit_strain_energy
from irrephon.anharmonic.elastic import deformed_crystal
from irrephon.harmonic.dynamical import Pair
from irrephon.harmonic.interpolate import mesh_points, pairs_from_mesh

from .test_quasiharmonic import fcc, tetragonal

MESH = 2 * np.eye(3, dtype=int)


def random_strain(size, seed=1):
    x = np.random.default_rng(seed).normal(size=(3, 3))
    x += x.T
    return size * x / np.linalg.norm(x)


class Zincblende:
    """Smooth pair potential with atoms that move under shear, optionally with charges that depend on the strain."""

    def __init__(self, polar=False):
        self.polar = polar
        lattice = 2.7 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        self.crystal = Crystal(lattice, ["Zn", "S"], [[0] * 3, [0.25] * 3], [65.38, 32.06])

    def phonons(self, strain):
        cell = deformed_crystal(self.crystal, strain)
        shift = 0.4 * np.array([strain[1, 2], strain[0, 2], strain[0, 1]])
        moved = cell.cartesian + np.array([[0, 0, 0], shift + strain @ shift])
        cell = Crystal(cell.lattice, cell.species, np.linalg.solve(cell.lattice, moved.T).T, cell.masses)
        cut, pairs = 5.0, []
        total = np.zeros((2, 3, 3))
        for c in np.indices((7, 7, 7)).reshape(3, -1).T - 3:
            for i in range(2):
                for j in range(2):
                    r = moved[j] + cell.lattice @ c - moved[i]
                    t = 1 - r @ r / cut**2
                    if t <= 0 or not r.any():
                        continue
                    size = 2.0 if i != j else 0.3
                    # Hessian of size t^4 with respect to r.
                    hessian = size * (48 * t**2 * np.outer(r, r) / cut**4 - 8 * t**3 * np.eye(3) / cut**2)
                    pairs.append(Pair(i, j, c.astype(float), -hessian))
                    total[i] += hessian
        pairs += [Pair(i, i, np.zeros(3), total[i]) for i in range(2)]
        if not self.polar:
            return HarmonicModel(cell, pairs)
        whole = HarmonicModel(cell, pairs)
        points = mesh_points(MESH)
        folded = pairs_from_mesh(cell, MESH, [whole.force_constants(q) for q in points], points)
        charge = 2 * (1 - 0.5 * np.trace(strain)) * np.eye(3) + strain
        dielectric = 5 * np.eye(3) + 8 * strain + 4 * strain @ strain
        return HarmonicModel.from_full(cell, folded, MESH, np.array([charge, -charge]), dielectric)


class StrainExpansionTests(unittest.TestCase):
    def test_error_falls_with_the_order(self):
        for model in (fcc(), tetragonal()):
            strain, errors = random_strain(0.005), []
            for order, sizes in ((1, (0.005,)), (2, (0.005,)), (3, (0.004, 0.008))):
                cells = design_strains(model.crystal, order, sizes, source="phonons")
                expansion = StrainExpansion(model.crystal, [model.phonons(e) for e in cells], 4 * np.eye(3, dtype=int), order=order)
                found, exact = expansion.at(strain), model.phonons(strain)
                errors.append(max(abs(found.frequencies(q) - exact.frequencies(q)).max() for q in np.random.default_rng(0).random((4, 3))))
            self.assertLess(errors[1], errors[0] / 10)
            self.assertLess(errors[2], errors[1] / 10)
            self.assertLess(errors[2], 1e-5)

    def test_few_cells_for_a_cubic_crystal(self):
        self.assertEqual(len(design_strains(fcc().crystal, 2, (0.01,), source="phonons")), 7)

    def test_atoms_and_dipoles_follow_the_strain(self):
        for polar in (False, True):
            with self.subTest(polar=polar):
                model = Zincblende(polar)
                cells = design_strains(model.crystal, 2, (0.004,), source="phonons")
                expansion = StrainExpansion(model.crystal, [model.phonons(e) for e in cells], MESH)
                self.assertLess(expansion.residual, 1e-3)
                strain = random_strain(0.004, 5)
                found, exact = expansion.at(strain), model.phonons(strain)
                rest = model.phonons(np.zeros((3, 3)))
                difference = found.crystal.frac[1] - found.crystal.frac[0] - exact.crystal.frac[1] + exact.crystal.frac[0]
                np.testing.assert_allclose(difference, 0, atol=1e-7)
                for q in mesh_points(MESH):
                    change = abs(exact.frequencies(q) - rest.frequencies(q)).max()
                    self.assertLess(abs(found.frequencies(q) - exact.frequencies(q)).max(), 2e-3 * change + 1e-6)
                if polar:
                    np.testing.assert_allclose(found.nac._born, exact.nac._born, atol=1e-5)
                    np.testing.assert_allclose(found.nac._dielectric, exact.nac._dielectric, atol=1e-5)

    def test_atoms_on_a_cell_face(self):
        """The same strained crystals with an origin that puts an atom on either side of a cell face."""
        model = Zincblende()
        plain = [model.phonons(e) for e in design_strains(model.crystal, 2, (0.004,), source="phonons")]
        strain, q = random_strain(0.004, 5), [0.25, 0.1, 0.4]
        wanted = StrainExpansion(model.crystal, plain, MESH).at(strain).frequencies(q)

        def shifted(cell, origin):
            frac = cell.crystal.frac + origin
            m = np.floor(frac)
            crystal = Crystal(cell.crystal.lattice, cell.crystal.species, frac, cell.crystal.masses)
            pairs = [Pair(p.kappa, p.kappa_prime, p.cell + m[p.kappa_prime] - m[p.kappa], p.phi) for p in cell.pairs]
            return HarmonicModel(crystal, pairs)

        rest = model.phonons(np.zeros((3, 3)))
        # The internal shifts are below 1e-2, so at 0.75 the second atom crosses the face in some cells only.
        for origin in (0.8, 0.75 - 1e-9, 0.75 + 1e-9):
            cells = [shifted(m, origin) for m in plain]
            for reference in (model.crystal, shifted(rest, origin).crystal):
                found = StrainExpansion(reference, cells, MESH).at(strain)
                np.testing.assert_allclose(found.frequencies(q), wanted, atol=1e-7)

    def test_derivatives(self):
        model, h = Zincblende(), 1e-3
        cells = design_strains(model.crystal, 2, (0.002,), source="phonons")
        expansion = StrainExpansion(model.crystal, [model.phonons(e) for e in cells], MESH)
        a, b = random_strain(1, 2), random_strain(1, 3)
        q = [0.5, 0.5, 0]

        def phi(strain):
            return model.phonons(strain).force_constants(q)

        zero = np.zeros((3, 3))
        np.testing.assert_allclose(expansion.derivative(q), phi(zero), atol=1e-8)
        first = (phi(h * a) - phi(-h * a)) / (2 * h)
        np.testing.assert_allclose(expansion.derivative(q, a), first, atol=1e-3 * abs(first).max())
        second = (phi(h * (a + b)) - phi(h * (a - b)) - phi(h * (b - a)) + phi(-h * (a + b))) / (4 * h**2)
        np.testing.assert_allclose(expansion.derivative(q, a, b), second, atol=1e-3 * abs(second).max())
        with self.assertRaisesRegex(ValueError, "at most 2"):
            expansion.derivative(q, a, a, a)

    def test_quasiharmonic_state(self):
        """An expansion gives the state found from many directly calculated cells."""
        model = fcc()
        cells = design_strains(model.crystal, 4, (0.01, 0.02))
        energy = fit_strain_energy(model.crystal, cells, stresses=[model.stress(e) for e in cells])
        direct = design_strains(model.crystal, 4, (0.005, 0.01), source="energy")
        reference = Quasiharmonic(model.crystal, energy, [model.phonons(e) for e in direct], (4, 4, 4), order=4).state(200)
        few = design_strains(model.crystal, 3, (0.005, 0.01), source="phonons")
        expansion = StrainExpansion(model.crystal, [model.phonons(e) for e in few], 4 * np.eye(3, dtype=int), order=3)
        found = Quasiharmonic(model.crystal, energy, expansion, (4, 4, 4)).state(200)
        self.assertLess(len(few), len(direct))
        np.testing.assert_allclose(found.lattice, reference.lattice, atol=1e-6)
        np.testing.assert_allclose(found.adiabatic, reference.adiabatic, atol=2e-3 * reference.adiabatic.max())
        np.testing.assert_allclose(found.expansion, reference.expansion, rtol=2e-3, atol=1e-10)

    def test_volume_only(self):
        model = fcc()
        cells = design_strains(model.crystal, 2, (0.01,), source="phonons", symmetric=True)
        self.assertEqual(len(cells), 3)
        expansion = StrainExpansion(model.crystal, [model.phonons(e) for e in cells], MESH, symmetric=True)
        strain = 0.004 * np.eye(3)
        self.assertLess(abs(expansion.at(strain).frequencies([0.5, 0, 0]) - model.phonons(strain).frequencies([0.5, 0, 0])).max(), 1e-3)
        with self.assertRaisesRegex(ValueError, "lowers the symmetry"):
            expansion.at(random_strain(0.004))
        energy_cells = design_strains(model.crystal, 2, (0.01,))
        energy = fit_strain_energy(model.crystal, energy_cells, stresses=[model.stress(e) for e in energy_cells], order=2)
        with self.assertRaisesRegex(ValueError, "symmetric=True"):
            Quasiharmonic(model.crystal, energy, expansion, (2, 2, 2))
        self.assertGreater(Quasiharmonic(model.crystal, energy, expansion, (2, 2, 2), symmetric=True).state(300).expansion[0, 0], 0)

    def test_too_few_cells(self):
        model = fcc()
        with self.assertRaisesRegex(ValueError, "do not determine"):
            StrainExpansion(model.crystal, [model.phonons(e) for e in (0 * np.eye(3), 0.01 * np.eye(3))], MESH)
        with self.assertRaisesRegex(ValueError, "strained cells"):
            StrainExpansion(model.crystal, [model.phonons(np.zeros((3, 3)))], MESH)


if __name__ == "__main__":
    unittest.main()
