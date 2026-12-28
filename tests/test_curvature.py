"""Curvature of the free energy against displaced crystals and a sum over all phonon pairs."""

import unittest

import numpy as np

from irrephon import (
    OrderInterpolator,
    SelfEnergy,
    anharmonic_properties,
    free_energy_curvature,
    scph_from_force_constants,
    shifted_phonons,
)
from irrephon.anharmonic.curvature import _amplitudes, _divided
from irrephon.anharmonic.renormalized import _MeanField
from irrephon.harmonic.model import HarmonicModel
from irrephon.symmetry.structure import diamond

from .test_free_energy import CUBIC, QUARTIC, bond_tensor, bonded_crystal
from .test_gruneisen import spring_pairs
from .test_higher_strain import pack

MESH, T = (2, 2, 2), 700.0


class CurvatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c, cells, axes, springs = bonded_crystal()
        cls.crystal, cls.pairs = c, spring_pairs(cells, springs)
        cls.cubic = OrderInterpolator(*pack(c, 2 * np.eye(3), 3, bond_tensor(cells, axes, 3, 1.5 * CUBIC)))
        cls.quartic = OrderInterpolator(*pack(c, 2 * np.eye(3), 4, bond_tensor(cells, axes, 4, 3 * QUARTIC)))

    def solve(self, mesh=MESH, t=T):
        return scph_from_force_constants(self.crystal, self.pairs, self.quartic, mesh, t).harmonic

    def displaced(self, shift, mesh, t):
        """Free energy per cell with sublattice B moved by `shift`, from the expansion about the new positions."""
        n = len(self.cubic.cells)
        u = np.zeros((2, n, 2, 3))
        u[:, :, 1] = shift
        u = u - u[[0, 1], 0, [0, 1]][:, None, None]
        third = self.cubic.contract_field(u)
        fourth = np.stack([np.tensordot(b, u[i].reshape(-1, 3), axes=2) for i, b in enumerate(self.quartic.contract_field(u))])
        field = _MeanField(self.crystal, self.quartic, mesh)
        model = field.model(HarmonicModel(self.crystal, self.pairs), (third + fourth / 2).reshape(2, 3, n, 2, 3))
        move = np.concatenate([np.zeros(3), shift])
        second = HarmonicModel(self.crystal, self.pairs).force_constants([0, 0, 0]).real
        still = move @ second @ move / 2
        for blocks, factor in ((third, 6), (fourth, 24)):
            still += np.einsum("iasb,ia,isb->", blocks, move.reshape(2, 3), np.broadcast_to(u[0], u.shape).reshape(2, -1, 3)) / factor
        return still + scph_from_force_constants(self.crystal, model, self.quartic, mesh, t, tolerance=1e-10).free_energy

    def test_curvature_is_that_of_displaced_crystals(self):
        for mesh, t in ((MESH, T), ((3, 3, 3), 0.0)):
            phonons = self.solve(mesh, t)
            found = free_energy_curvature(phonons, self.cubic, mesh, t, quartic=self.quartic).force_constants([0, 0, 0]).real
            step, center = 0.004, self.displaced(np.zeros(3), mesh, t)
            for direction in (np.array([1.0, 0, 0]), np.array([1.0, 1, 1]) / np.sqrt(3)):
                e = [self.displaced(k * step * direction, mesh, t) - center for k in (-2, -1, 1, 2)]
                wanted = (16 * (e[1] + e[2]) - e[0] - e[3]) / (12 * step**2)
                self.assertAlmostEqual(direction @ found[3:, 3:] @ direction, wanted, 5)
                self.assertGreater(abs(wanted - direction @ phonons.force_constants([0, 0, 0]).real[3:, 3:] @ direction), 0.01)

    def test_sum_over_phonon_pairs(self):
        """Modes and tensors in reciprocal space, with a dense matrix over all pairs of phonons."""
        phonons = self.solve()
        field = _MeanField(self.crystal, self.quartic, MESH)
        f, vectors, acoustic = field.modes(phonons)
        skip = np.zeros_like(f, bool)
        skip[0, acoustic] = True
        f = np.where(skip, 1, f)
        square, slope = _amplitudes(f, T)
        legs, points = vectors / field.roots[:, None], field.points
        q = np.array([0.5, 0.0, 0.0])
        index = {tuple(np.rint(2 * p).astype(int) % 2): i for i, p in enumerate(points)}
        moved = np.array([index[tuple(np.rint(2 * (p + q)).astype(int) % 2)] for p in points])
        ratio = _divided(f[moved], f, square[moved], square, slope[moved], slope)
        ratio[skip[moved]] = 0
        ratio.swapaxes(1, 2)[skip] = 0
        third = np.concatenate([
            np.einsum("abc,am,bn->mnc", self.cubic.tensor([-p - q, p, q]), legs[j].conj(), legs[i]).reshape(-1, 6)
            for i, (p, j) in enumerate(zip(points, moved, strict=True))])
        fourth = np.block([[
            np.einsum("abcd,am,bn,ck,dl->mnkl", self.quartic.tensor([-p - q, p, r + q, -r]),
                      legs[j].conj(), legs[i], legs[l], legs[k].conj(), optimize=True).reshape(36, 36)
            for k, (r, l) in enumerate(zip(points, moved, strict=True))]
            for i, (p, j) in enumerate(zip(points, moved, strict=True))])
        weight = ratio.ravel() / len(points)
        bubble = third.conj().T @ (weight[:, None] * third) / 2
        full = third.conj().T @ (weight[:, None] * np.linalg.solve(np.eye(len(weight)) - fourth * weight / 2, third)) / 2
        for part, quartic in ((bubble, None), (full, self.quartic)):
            found = free_energy_curvature(phonons, self.cubic, MESH, T, quartic=quartic)
            np.testing.assert_allclose(found.force_constants(q) - phonons.force_constants(q), part, atol=1e-9)
        self.assertGreater(abs(full - bubble).max(), 0.01)

    def test_symmetry_and_translations(self):
        mesh = (3, 3, 3)
        phonons = self.solve(mesh)
        fast, slow = (free_energy_curvature(phonons, self.cubic, mesh, T, quartic=self.quartic, symmetry=s) for s in (True, False))
        for q in ([0, 0, 0], [1 / 3, 0, 0], [0.2, 0.1, 0.4]):
            np.testing.assert_allclose(fast.force_constants(q), slow.force_constants(q), atol=1e-8)
        np.testing.assert_allclose(slow.frequencies([0, 0, 0])[:3], 0, atol=1e-3)

    def test_symmetry_with_glides(self):
        """The irreducible wavevectors of diamond, a nonsymmorphic crystal, give the sum over all of them."""
        _, cells, axes, springs = bonded_crystal()
        c = diamond(5.43)
        pairs, mesh = spring_pairs(cells, springs), (3, 3, 3)
        cubic, quartic = (OrderInterpolator(*pack(c, 2 * np.eye(3), n, bond_tensor(cells, axes, n, k))) for n, k in ((3, CUBIC), (4, QUARTIC)))
        phonons = scph_from_force_constants(c, pairs, quartic, mesh, T).harmonic
        engine = SelfEnergy(cubic, phonons, mesh)
        curvature = [free_energy_curvature(phonons, cubic, mesh, T, quartic=quartic, symmetry=s) for s in (True, False)]
        shifted = [shifted_phonons(engine, T, epsilon=0.3, symmetry=s) for s in (True, False)]
        for fast, slow in (curvature, shifted):
            self.assertGreater(abs(slow.frequencies([1 / 3, 0, 0]) - phonons.frequencies([1 / 3, 0, 0])).max(), 1e-3)
            for q in ([0, 0, 0], [1 / 3, 1 / 3, 0], [0.2, 0.1, 0.4]):
                np.testing.assert_allclose(fast.force_constants(q), slow.force_constants(q), atol=1e-8)
        fast, slow = (anharmonic_properties(engine, 300.0, quartic=quartic, symmetry=s) for s in (True, False))
        np.testing.assert_allclose(fast.free_energy, slow.free_energy, atol=1e-10)

    def test_input(self):
        phonons = self.solve()
        with self.assertRaisesRegex(ValueError, "third-order"):
            free_energy_curvature(phonons, self.quartic, MESH, T)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            free_energy_curvature(phonons, self.cubic, MESH, -1.0)
        soft = HarmonicModel(self.crystal, spring_pairs(np.zeros((1, 3), int), [-np.eye(3)]))
        with self.assertRaisesRegex(ValueError, "must be stable"):
            free_energy_curvature(soft, self.cubic, MESH, T, symmetry=False)


if __name__ == "__main__":
    unittest.main()
