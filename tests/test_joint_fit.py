"""The fit of second to fourth order without a design matrix against one dense least-squares problem."""

import itertools
import unittest
import warnings

import numpy as np

from irrephon import (
    Crystal,
    OrderInterpolator,
    OrderMesh,
    fit_anharmonic_force_constants,
    fit_force_constants,
    scph_from_force_constants,
)
from irrephon.anharmonic.joint_fit import _Fine, _System
from irrephon.anharmonic.thermal_average import _JointFit
from irrephon.symmetry.supercell import cells_in_supercell
from tests.test_effective import allowed_forces, hexagonal, zincblende

I = np.eye(3, dtype=int)


def rocksalt():
    return Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]]), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3], [22.99, 35.45])


def dense(crystal, supercell, orders, u, f):
    """Coefficients of each order, and average forces, from one matrix with all force components."""
    fit = _JointFit(crystal, supercell, max(orders))
    rows = fit.rows(u)
    parts = [rows[n].reshape(u.size, -1) for n in orders]
    constant = allowed_forces(crystal, fit.models[2])
    parts.append(np.array([np.broadcast_to(e, u.shape).ravel() for e in constant]).reshape(len(constant), u.size).T)
    matrix = np.concatenate(parts, axis=1)
    norm = np.linalg.norm(matrix, axis=0)
    x = np.linalg.lstsq(matrix / norm, f.ravel(), rcond=None)[0] / norm
    split = np.split(x, np.cumsum([p.shape[1] for p in parts])[:-1])
    rest = np.linalg.norm(f.ravel() - matrix @ x) / np.linalg.norm(f)
    return dict(zip(orders, split)), np.tensordot(split[-1], constant, axes=1) if len(constant) else 0, rest


def sample(crystal, supercell, count, seed=0):
    rng = np.random.default_rng(seed)
    shape = (count, abs(round(np.linalg.det(supercell))), crystal.n_atoms, 3)
    f = rng.normal(size=shape)
    return rng.normal(scale=0.1, size=shape), f - f.mean(axis=(1, 2), keepdims=True)


class DenseTests(unittest.TestCase):
    def test_equal_to_one_dense_problem(self):
        cases = {
            "rocksalt": (rocksalt(), 2 * I, {3: 2 * I, 4: 2 * I}, 40),
            "zincblende": (zincblende(), 2 * I, {3: 2 * I, 4: 2 * I}, 60),
            "rocksalt, q differs from -q": (rocksalt(), 3 * I, {3: 3 * I}, 8),
            "wurtzite": (hexagonal(), np.diag([3, 3, 1]), {3: np.diag([3, 3, 1])}, 45),
            "wurtzite cell": (hexagonal(), I, {3: I, 4: I}, 60),
        }
        for name, (crystal, supercell, meshes, count) in cases.items():
            with self.subTest(name):
                u, f = sample(crystal, supercell, count)
                fit = fit_anharmonic_force_constants(crystal, supercell, u, f, meshes, tolerance=1e-10)
                expected, average, rest = dense(crystal, supercell, [2, *meshes], u, f)
                for n, x in expected.items():
                    found = OrderMesh(crystal, supercell, n).project({**{o.indices: np.zeros((fit.meshes[n].dim,) * n) for o in fit.meshes[n].orbits}, **fit.tensors[n]})
                    np.testing.assert_allclose(found, x, atol=1e-7 * abs(x).max())
                np.testing.assert_allclose(fit.forces, average, atol=1e-7)
                self.assertAlmostEqual(fit.residual, rest, places=8)
                self.assertAlmostEqual(np.linalg.norm(f - fit.predict(u)) / np.linalg.norm(f), rest, places=8)

    def test_effective_model_is_the_thermal_average(self):
        # For Gaussian displacements the average equals a fit of second order alone, up to the scatter of the samples.
        # Forces without a trend leave a large quartic term with 40 supercells, which makes the difference clear.
        u, f = sample(rocksalt(), 2 * I, 40)
        first = fit_anharmonic_force_constants(rocksalt(), 2 * I, u, f, {4: 2 * I})
        many, _ = sample(rocksalt(), 2 * I, 6000, seed=3)
        scale = np.sqrt((u**2).mean() / (many**2).mean())
        effective = fit_force_constants(rocksalt(), 2 * I, many * scale, first.predict(many * scale)).harmonic
        for q in ([0, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.5]):
            a, b, bare = (m.force_constants(q) for m in (effective, first.effective, first.harmonic))
            self.assertLess(np.linalg.norm(a - b), 0.25 * np.linalg.norm(a - bare))


class MixedMeshTests(unittest.TestCase):
    CASES = {
        "rocksalt": (rocksalt(), 3 * I, {3: 2 * I, 4: 2 * I}, 30),
        "rocksalt, conventional cell": (rocksalt(), 4 * I, {3: 2 * I, 4: np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])}, 6),
        "wurtzite": (hexagonal(), np.diag([3, 3, 1]), {3: I}, 12),
    }

    def test_transpose(self):
        rng = np.random.default_rng(1)
        for name, (crystal, supercell, meshes, _) in self.CASES.items():
            with self.subTest(name):
                system = _System(crystal, supercell, meshes, 1e-5)
                u, f = sample(crystal, supercell, 3)
                waves, rest = system.displacement_waves(u), system.force_waves(f)
                system.prepare(waves)
                x = [rng.normal(size=len(system.constant))]
                for part in system.parts.values():
                    x += [rng.normal(size=[s.dim] * s.order) + 1j * rng.normal(size=[s.dim] * s.order) for s in part.unknown_stars]
                left = np.vdot(rest, system.apply(x, waves)).real
                right = sum(np.vdot(a, b).real for a, b in zip(system.transpose(rest, waves), x))
                self.assertAlmostEqual(left, right, delta=1e-11 * abs(left) + 1e-11)

    def test_known_force_constants_come_back(self):
        """Forces of interpolated force constants give the same force constants, at all wavevectors."""
        rng = np.random.default_rng(2)
        for name, (crystal, supercell, meshes, count) in self.CASES.items():
            with self.subTest(name):
                u, f = sample(crystal, supercell, count)
                start = fit_anharmonic_force_constants(crystal, supercell, u, f, meshes, tolerance=1e-4)
                fit = fit_anharmonic_force_constants(crystal, supercell, u, start.predict(u), meshes, tolerance=1e-9)
                self.assertLess(fit.residual, 1e-8)
                for n in meshes:
                    for key, x in start.tensors[n].items():
                        np.testing.assert_allclose(fit.tensors[n][key], x, atol=1e-6 * abs(x).max())
                    q = rng.random((n, 3))
                    q[-1] = -q[:-1].sum(axis=0)
                    a, b = (x._interpolator(n).tensor(q) for x in (start, fit))
                    np.testing.assert_allclose(a, b, atol=1e-6 * abs(a).max())
                q = rng.random(3)
                np.testing.assert_allclose(fit.harmonic.force_constants(q), start.harmonic.force_constants(q), atol=1e-6)

    def test_fit_uses_the_interpolation_of_the_result(self):
        """Tensors at the wavevectors of the supercell equal those of the interpolators that the fit returns."""
        for name, (crystal, supercell, meshes, count) in self.CASES.items():
            with self.subTest(name):
                u, f = sample(crystal, supercell, count)
                fit = fit_anharmonic_force_constants(crystal, supercell, u, f, meshes, tolerance=1e-3)
                _, fine = fit._system.tensors(fit._solution)
                for n in meshes:
                    stars = fit._system.parts[n].stars
                    for k in np.linspace(0, len(stars) - 1, 5).astype(int):
                        expected = fit._interpolator(n).tensor(fit._system.points[list(stars[k].key)], packing="weighted")
                        np.testing.assert_allclose(fine[n][k], expected, atol=1e-9 * abs(expected).max())

    def test_quartic_goes_into_self_consistent_phonons(self):
        crystal, supercell = rocksalt(), 2 * I
        u, f = sample(crystal, supercell, 40)
        fit = fit_anharmonic_force_constants(crystal, supercell, u, f - 8 * u, {4: I}, tolerance=1e-8)
        self.assertIsInstance(fit.quartic, OrderInterpolator)
        found = scph_from_force_constants(crystal, fit.harmonic, fit.quartic, [3, 3, 3], 100)
        self.assertGreater(found.harmonic.frequencies([0.1, 0.2, 0.3]).min(), 0)


class ExactModelTests(unittest.TestCase):
    """Forces of simple models that the fit can describe exactly."""

    @staticmethod
    def bonds(crystal, supercell, u, cutoff):
        """Forces of springs between near atoms with second, third and fourth order in the bond vector."""
        cells = np.asarray(cells_in_supercell(supercell))
        sites = [(r, k) for r in range(len(cells)) for k in range(crystal.n_atoms)]
        x = np.array([crystal.lattice @ (cells[r] + crystal.frac[k]) for r, k in sites])
        box = crystal.lattice @ supercell
        v, f = u.reshape(len(u), -1, 3), np.zeros((len(u), len(sites), 3))
        for shift in itertools.product((-1, 0, 1), repeat=3):
            for i, j in itertools.product(range(len(sites)), repeat=2):
                bond = x[j] + box @ shift - x[i]
                length = np.linalg.norm(bond)
                if 0 < length < cutoff:
                    e = bond / length
                    s = (v[:, j] - v[:, i]) @ e
                    f[:, i] += (5 * s - 9 * s**2 + 12 * s**3)[:, None] * e
        return f.reshape(u.shape)

    def test_short_range_forces_need_only_a_coarse_mesh(self):
        crystal = Crystal(np.diag([3.4, 3.4, 3.0]), ["Cs", "Cl"], [[0, 0, 0], [0.5] * 3], [133.0, 35.0])
        supercell = np.diag([1, 1, 4])
        u, _ = sample(crystal, supercell, 60)
        f = self.bonds(crystal, supercell, u, 2.9)
        fit = fit_anharmonic_force_constants(crystal, supercell, u, f, {3: np.diag([1, 1, 3]), 4: np.diag([1, 1, 3])}, tolerance=1e-11)
        self.assertLess(fit.residual, 1e-9)

    def test_centered_cell_has_the_symmetry_of_the_crystal(self):
        crystal = Crystal(3 * np.eye(3), ["Fe"] * 2, [[0, 0, 0], [0.5] * 3], [55.8] * 2)
        u, f = sample(crystal, I, 60)
        fit = fit_anharmonic_force_constants(crystal, I, u, f, {3: I, 4: I}, tolerance=1e-10)
        expected, _, rest = dense(crystal, I, [2, 3, 4], u, f)
        self.assertAlmostEqual(fit.residual, rest, places=8)
        for n, x in expected.items():
            full = {o.indices: np.zeros((6,) * n) for o in fit.meshes[n].orbits}
            np.testing.assert_allclose(fit.meshes[n].project({**full, **fit.tensors[n]}), x, atol=1e-7 * max(abs(x).max(initial=0), 1e-9))

    def test_direction_with_small_displacements(self):
        crystal = Crystal(np.diag([3.0, 3.4, 4.1]), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3], [23.0, 35.0])
        d = np.random.default_rng(5).normal(size=(200, 3)) * [0.3, 0.3, 3e-4]
        g = d + [0, 0, 1] * d**3 / 3e-4**2
        u, f = np.stack([d, -d], axis=1)[:, None] / 2, np.stack([-g, g], axis=1)[:, None]
        fit = fit_anharmonic_force_constants(crystal, I, u, f, {4: I}, tolerance=1e-10)
        self.assertLess(abs(fit.predict(u) - f)[..., 2].max(), 1e-6 * abs(f[..., 2]).max())

    def test_order_without_allowed_terms(self):
        u, f = sample(rocksalt(), 2 * I, 12)
        fit = fit_anharmonic_force_constants(rocksalt(), 2 * I, u, f, {3: I, 4: I})
        other = fit_anharmonic_force_constants(rocksalt(), 2 * I, u, f, {4: I})
        self.assertEqual(fit.count, other.count)
        self.assertAlmostEqual(fit.residual, other.residual, places=6)
        self.assertEqual(abs(fit.cubic.tensor([[0.1, 0, 0], [0.2, 0, 0], [-0.3, 0, 0]])).max(), 0)


class InputTests(unittest.TestCase):
    def test_displacements_that_leave_directions_out(self):
        crystal = Crystal(np.diag([3.0, 3.4, 4.1]), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3], [23.0, 35.0])
        u, f = sample(crystal, I, 40)
        u[..., 1] = 0
        with self.assertRaisesRegex(ValueError, "do not displace"):
            fit_anharmonic_force_constants(crystal, I, u, f, {4: I})

    def test_mesh_finer_than_the_supercell(self):
        u, f = sample(rocksalt(), 2 * I, 60)
        for mesh in (3 * I, np.diag([4, 1, 1])):
            with self.assertRaisesRegex(ValueError, "finer than the supercell"):
                fit_anharmonic_force_constants(rocksalt(), 2 * I, u, f, {3: mesh})

    def test_other_vectors_of_the_same_supercell(self):
        system = _System(rocksalt(), 2 * I, {3: np.array([[0, 2, 0], [2, 0, 0], [0, 0, 2]])}, 1e-5)
        self.assertIsInstance(system.parts[3], _Fine)

    def test_errors(self):
        crystal = rocksalt()
        u, f = sample(crystal, 2 * I, 4)
        fit = fit_anharmonic_force_constants
        with self.assertRaisesRegex(ValueError, "use at least 17 or coarser meshes"):
            fit(crystal, 2 * I, u, f, {3: 2 * I, 4: 2 * I})
        with self.assertRaisesRegex(ValueError, "different supercells"):
            fit(crystal, 2 * I, np.repeat(u[:1], 40, axis=0), np.repeat(f[:1], 40, axis=0), {3: 2 * I, 4: 2 * I})
        with self.assertRaisesRegex(ValueError, "shape"):
            fit(crystal, 3 * I, u, f, {3: I})
        with self.assertRaisesRegex(ValueError, "order 3, order 4"):
            fit(crystal, 2 * I, u, f, {5: I})
        with self.assertRaisesRegex(ValueError, "no order 4"):
            fit(crystal, 2 * I, u, f, {3: 2 * I}).quartic
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit(crystal, 2 * I, u, f, {3: 2 * I}, max_iterations=2)
        self.assertTrue(any("stopped after 2 iterations" in str(w.message) for w in caught))


if __name__ == "__main__":
    unittest.main()
