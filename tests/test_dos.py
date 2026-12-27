"""Normalization, site weights and an analytic one-dimensional band."""

import unittest
import warnings

import numpy as np

from benchmarks.check_polar import engine
from irrephon.harmonic.dos import density_of_states
from irrephon.harmonic.dynamical import Pair, central_force_model, eigenvalues_to_thz
from irrephon.harmonic.model import HarmonicModel
from irrephon.harmonic.nac import NonanalyticCorrection
from irrephon.symmetry.operations import grid_symmetry, space_group_operations
from irrephon.symmetry.structure import Crystal

from .test_phonons import _wurtzite


def integral(d):
    return np.trapezoid(d.total, d.frequencies)


def direct(crystal, pairs, mesh, sigma, samples):
    """Brute-force sum over the full grid, without symmetry."""
    model = HarmonicModel(crystal, pairs)
    out = np.zeros((crystal.n_atoms, len(samples)))
    points = np.indices(tuple(mesh)).reshape(3, -1).T / mesh
    for q in points:
        values, u = np.linalg.eigh(model.dynamical(q))
        f = eigenvalues_to_thz(values)
        g = np.exp(-0.5 * ((samples[:, None] - f) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
        out += np.sum(abs(u.reshape(crystal.n_atoms, 3, -1)) ** 2, axis=1) @ g.T
    return out / len(points)


class DosTests(unittest.TestCase):
    def test_chain(self):
        # Uncoupled Einstein directions sit far above one acoustic chain.
        c = Crystal(np.diag([2.0, 7.0, 8.0]), ["C"], [[0, 0, 0]], [12.0])
        k = np.diag([3.0, 0, 0])
        pairs = [Pair(0, 0, np.zeros(3), 2 * k + np.diag([0, 40.0, 50.0]))]
        pairs += [Pair(0, 0, np.array([s, 0, 0]), -k) for s in (1, -1)]
        top = eigenvalues_to_thz(np.array([12.0 / 12.0]))[0]
        x = np.array([0.2, 0.5, 0.8]) * top
        d = density_of_states(c, pairs, [400, 1, 1], frequencies=x)
        np.testing.assert_allclose(d.total, 2 / np.pi / np.sqrt(top**2 - x**2), rtol=0.01)

    def test_nonsymmorphic_sites(self):
        c = _wurtzite()
        pairs = central_force_model(c, 2.0, 8.0)
        for pair in pairs:
            pair.phi[:] += np.trace(pair.phi) * 0.1 * np.eye(3)
        mesh = np.array([4, 4, 3])
        x = np.linspace(-1, 20, 40)
        d = density_of_states(c, pairs, mesh, sigma=0.5, frequencies=x)
        np.testing.assert_allclose(d.projected, direct(c, pairs, mesh, 0.5, x), atol=1e-10)
        self.assertLess(len(d.mesh_frequencies), 48 / 4)
        self.assertEqual(d.multiplicities.sum(), 48)
        for sigma in (None, 0.3):
            d = density_of_states(c, pairs, [8, 8, 6], sigma=sigma, points=2001)
            self.assertAlmostEqual(integral(d), 12, delta=0.03)
            np.testing.assert_allclose(d.projected.sum(axis=0), d.total)

    def test_polar_and_unstable(self):
        m = engine([1, 1, 1])
        c = m.crystal
        polar = density_of_states(c, m.harmonic, [10] * 3, points=1001)
        self.assertAlmostEqual(integral(polar), 6, delta=0.03)
        short = density_of_states(c, m.pairs, [10] * 3)
        self.assertGreater(abs(polar.mesh_frequencies.max() - short.mesh_frequencies.max()), 0.5)
        pairs = [Pair(p.kappa, p.kappa_prime, p.cell, -p.phi) for p in m.pairs]
        soft = density_of_states(c, pairs, [6] * 3, sigma=0.3)
        self.assertLess(soft.frequencies[0], -5)
        self.assertAlmostEqual(integral(soft), 6, places=5)

    def test_flat_bands(self):
        c = Crystal(3 * np.eye(3), ["C"], [[0, 0, 0]], [12.0])
        pairs = [Pair(0, 0, np.zeros(3), 5.0 * np.eye(3))]
        d = density_of_states(c, pairs, [4] * 3)
        width = d.frequencies[1] - d.frequencies[0]
        self.assertAlmostEqual(d.total.sum() * width, 3, places=10)
        f = eigenvalues_to_thz(np.array([5.0 / 12.0]))[0]
        self.assertLess(abs(d.frequencies[np.argmax(d.total)] - f), width)
        with self.assertWarnsRegex(RuntimeWarning, "3 states"):
            density_of_states(c, pairs, [4] * 3, frequencies=[f - 1, f + 1])
        # An exact hit has no finite value either.
        exact = d.mesh_frequencies[0, 0]
        np.testing.assert_array_equal(d.mesh_frequencies, exact)
        with self.assertWarnsRegex(RuntimeWarning, "3 states"):
            density_of_states(c, pairs, [4] * 3, frequencies=[f - 1, exact, f + 1])
        # A Γ-only grid makes every band flat.
        m = engine([1, 1, 1])
        for mesh in ([1] * 3, [2] * 3, [5] * 3):
            for points in (50, 401):
                d = density_of_states(m.crystal, m.harmonic, mesh, points=points)
                total = d.total.sum() * (d.frequencies[1] - d.frequencies[0])
                self.assertAlmostEqual(total, 6, places=9)

    def test_flat_branch_crossing(self):
        # Atom 2 is an oscillator whose flat x branch crosses the chain of atom 1.
        c = Crystal(np.diag([3.0, 8, 9]), ["C", "C"], [[0, 0, 0], [0.5, 0, 0]], [12.0, 12.0])
        k, origin = np.diag([20.0, 0, 0]), np.zeros(3)
        chain = [Pair(0, 0, origin, 2 * k)] + [Pair(0, 0, np.array([s, 0, 0]), -k) for s in (1, -1)]
        pairs = chain + [Pair(1, 1, origin, np.diag([30.0, 0, 0]))]
        x = np.arange(1, 45.0, 0.05)
        for mesh, lost in (([160, 1, 1], 1), ([12, 3, 3], 1)):
            with self.assertWarnsRegex(RuntimeWarning, "states") as caught:
                density_of_states(c, pairs, mesh, frequencies=x)
            self.assertAlmostEqual(float(str(caught.warning).split()[0]), lost, delta=0.3)
        # The dispersive chain alone is resolved and stays silent.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            density_of_states(c, chain, [160, 1, 1], frequencies=x)

    def test_symmetry_tolerance(self):
        # A small x-only second-neighbour spring passes the global default.
        c = Crystal(3 * np.eye(3), ["C"], [[0, 0, 0]], [12.0])
        pairs = []
        for a, axis in enumerate(np.eye(3)):
            k = np.diag(np.where(np.arange(3) == a, 1.0, 0.2))
            pairs += [Pair(0, 0, 0 * axis, 2 * k)] + [Pair(0, 0, s * axis, -k) for s in (1, -1)]
        k, axis = 4e-5 * np.diag([1.0, 0, 0]), np.eye(3)[0]
        pairs += [Pair(0, 0, 0 * axis, 2 * k)] + [Pair(0, 0, s * 2 * axis, -k) for s in (1, -1)]
        density_of_states(c, pairs, [4] * 3)
        with self.assertRaisesRegex(ValueError, "force constants"):
            density_of_states(c, pairs, [4] * 3, symmetry_rtol=1e-6)

    def test_broken_symmetry(self):
        c = Crystal(3 * np.eye(3), ["C"], [[0, 0, 0]], [12.0])
        pairs = [Pair(0, 0, np.zeros(3), 14.0 * np.eye(3))]
        for axis, k in enumerate((1.0, 2.0, 4.0)):
            pairs += [Pair(0, 0, s * np.eye(3)[axis], -k * np.eye(3)) for s in (1, -1)]
        x = np.linspace(-1, 20, 60)
        with self.assertRaisesRegex(ValueError, "symmetry=False"):
            density_of_states(c, pairs, [4] * 3, sigma=0.3, frequencies=x)
        d = density_of_states(c, pairs, [4] * 3, sigma=0.3, frequencies=x, symmetry=False)
        np.testing.assert_allclose(d.projected, direct(c, pairs, np.array([4] * 3), 0.3, x), atol=1e-10)

    def test_broken_symmetry_hidden_at_generic_points(self):
        # An x-only term that vanishes at six chosen components. Comparing the
        # model at two fixed wavevectors with these components cannot see it.
        components = np.array([0.137, 0.221, 0.043, 0.311, 0.083, 0.119])
        orders = np.arange(7)
        c_n = np.linalg.svd(np.cos(2 * np.pi * np.outer(components, orders)))[2][-1]
        c = Crystal(3 * np.eye(3), ["C"], [[0, 0, 0]], [12.0])
        pairs = [Pair(0, 0, np.zeros(3), (14 + c_n[0]) * np.eye(3))]
        for axis in np.eye(3):
            pairs += [Pair(0, 0, s * axis, -np.eye(3)) for s in (1, -1)]
        for n in orders[1:]:
            pairs += [Pair(0, 0, s * n * np.eye(3)[0], c_n[n] / 2 * np.eye(3)) for s in (1, -1)]
        model = HarmonicModel(c, pairs)
        q = np.array([0.137, -0.221, 0.043])
        np.testing.assert_allclose(model.dynamical(q), model.dynamical(q[[1, 2, 0]]), atol=1e-12)
        with self.assertRaisesRegex(ValueError, "force constants"):
            density_of_states(c, pairs, [4] * 3, sigma=0.15)

    def test_inputs(self):
        m = engine([1, 1, 1])
        for mesh, options in (
            ([2, 2], {}),
            ([2, 2, 0], {}),
            ([2, 2, 2], {"sigma": 0.0}),
            ([2, 2, 2], {"frequencies": [np.nan]}),
            ([2, 2, 2], {"points": 1}),
        ):
            with self.assertRaises(ValueError):
                density_of_states(m.crystal, m.harmonic, mesh, **options)

    def test_grid_orbits(self):
        c = _wurtzite()
        for mesh in ([4, 4, 3], [3, 2, 2]):
            g = grid_symmetry(c, mesh)
            self.assertEqual(g.sizes.sum(), np.prod(mesh))
            points = np.indices(tuple(mesh)).reshape(3, -1).T / mesh
            for i, r in enumerate(g.star):
                # Cartesian wavevectors rotate like velocities.
                q = np.linalg.solve(c.lattice.T, points[i])
                p = np.linalg.solve(c.lattice.T, points[g.representatives[r]])
                delta = c.lattice.T @ (q - g.rotations[i] @ p)
                np.testing.assert_allclose(delta, np.rint(delta), atol=1e-9)
        # An unequal in-plane mesh keeps only operations that map it to itself.
        self.assertGreater(len(grid_symmetry(c, [3, 2, 2]).representatives), 4)

    def test_symmetry_check_of_a_noisy_cell(self):
        # Atoms 1.2e-5 Å off their sites map onto each other only at a looser tolerance.
        c = Crystal(4 * np.eye(3), ["Na", "Cl", "Cl"], np.array([[0, 0, 0], [0.5, 0, 0], [0.5 + 3e-6, 0.5, 0]]), np.ones(3))
        loose = space_group_operations(c, 1e-4)
        self.assertGreater(len(loose), len(space_group_operations(c, 1e-6)))
        born = np.array([2, -1, -1])[:, None, None] * np.eye(3)
        nac = NonanalyticCorrection(c, born, 3 * np.eye(3), symprec=1e-4, symmetrize_tensors=True)
        nac.check_symmetry(loose)
        HarmonicModel(c, [], nac).check_symmetry(loose, symprec=1e-4)
        with self.assertRaisesRegex(RuntimeError, "map atoms"):
            HarmonicModel(c, []).check_symmetry(loose)

    def test_dipole_must_share_the_grid_symmetry(self):
        # The offset makes the crystal tetragonal at the tolerance of the tensors
        # and cubic at that of the grid. Both tensors are only tetragonal.
        frac = np.array([[0, 0, 0], [0.5, 0.5, 0.5 + 3e-7]])
        c = Crystal(4.0 * np.eye(3), ["Na", "Cl"], frac, np.array([23.0, 35.5]))
        pairs = [Pair(a, a, np.zeros(3), 16 * np.eye(3)) for a in (0, 1)]
        for cell in np.ndindex(2, 2, 2):
            cell = np.array(cell) - 1.0
            pairs += [Pair(0, 1, cell, -2 * np.eye(3)), Pair(1, 0, -cell, -2 * np.eye(3))]
        for z, epsilon, message in (
            (np.diag([1.0, 1.0, 2.0]), 3 * np.eye(3), "Born charges"),
            (np.eye(3), np.diag([2.0, 2.0, 4.5]), "dielectric tensor"),
        ):
            nac = NonanalyticCorrection(c, np.array([z, -z]), epsilon, symprec=1e-8)
            model = HarmonicModel(c, pairs, nac)
            with self.assertRaisesRegex(ValueError, message):
                density_of_states(c, model, [4, 4, 4])
            density_of_states(c, model, [4, 4, 4], symmetry=False)


if __name__ == "__main__":
    unittest.main()
