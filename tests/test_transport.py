"""Kinetic, dimensional and independent direct-solve checks."""

import unittest

import numpy as np

from benchmarks.check_self_energy import engine
from irrephon.anharmonic.transport import Transport, group_velocities, solve_collision
from irrephon.harmonic.dynamical import Pair, dynamical_matrix, eigenvalues_to_thz
from irrephon.harmonic.modes import KB, heat_capacity


class TransportTests(unittest.TestCase):
    def test_velocity(self):
        m = engine([3] * 3)
        q = np.array([0.11, 0.23, -0.31])
        c = m.crystal

        def f(p):
            return eigenvalues_to_thz(np.linalg.eigvalsh(dynamical_matrix(c, m.pairs, p)))

        h = 1e-5
        ref = np.column_stack([(f(q + h * v) - f(q - h * v)) / (2 * h) for v in c.lattice]) * 100
        np.testing.assert_allclose(group_velocities(m, q), ref, rtol=2e-6, atol=1e-4)
        np.testing.assert_allclose(group_velocities(m, -q), -ref, rtol=2e-6, atol=1e-4)
        np.testing.assert_allclose(group_velocities(m, np.zeros(3)), 0.0, atol=1e-9)

    def test_x_crossing(self):
        from benchmarks.check_transport import radial

        m = engine([4] * 3, model=radial)
        q = np.array([0.0, 0.5, 0.5])
        v = group_velocities(m, q)
        np.testing.assert_allclose(np.sort(v[:, 0]), [-4839.83, 0, 0, 0, 0, 4839.83], atol=0.02)
        t = Transport(m)
        r = t.solve(300, sigma=0.35, lbte=True)
        np.testing.assert_allclose(r.rta, np.eye(3) * 81.43807, atol=3e-5)
        self.assertLess(r.collision_asymmetry, 1e-12)
        rng = np.random.default_rng(12)
        for f, legs in m._cache.values():
            for i in range(len(f) - 1):
                if abs(f[i + 1] - f[i]) < 1e-7:
                    rot = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
                    legs[:, i : i + 2] = legs[:, i : i + 2] @ rot
        other = Transport(m).solve(300, sigma=0.35, lbte=True)
        np.testing.assert_allclose(other.rta, r.rta, atol=1e-9)
        np.testing.assert_allclose(other.kappa, r.kappa, atol=1e-9)

    def test_wurtzite_face(self):
        from irrephon.anharmonic.self_energy import SelfEnergy
        from irrephon.derivatives.interpolate import OrderInterpolator
        from irrephon.derivatives.order import OrderMesh
        from irrephon.harmonic.dynamical import central_force_model

        from .test_phonons import _wurtzite

        c = _wurtzite()
        mesh = OrderMesh(c, np.diag([1, 1, 2]), 3)
        fc = OrderInterpolator(mesh, np.random.default_rng(15).normal(size=mesh.count))
        pairs = central_force_model(c, 2.0, 8.0)
        for pair in pairs:
            pair.phi[:] += np.trace(pair.phi) * 0.1 * np.eye(3)
        for nz in (2, 4):
            m = SelfEnergy(fc, pairs, [3, 3, nz])
            calc = Transport(m)
            r = calc.solve(300, sigma=1.0, lbte=True, boundary_mfp_um=0.2)
            self.assertLess(r.collision_asymmetry, 1e-11)
            self.assertGreater(r.kappa[2, 2], 100)
            # A one-sided frequency derivative resolves opposite slopes at the face.
            h = 1.0e-6
            for i, q in enumerate(m.points):
                if q[2] != 0.5:
                    continue
                f = m._modes(q)[0]
                df = (m._modes(q + h * c.lattice[2])[0] - f) * 100 / h
                np.testing.assert_allclose(
                    np.sum(df**2),
                    np.sum(calc.velocities[i, :, 2] ** 2 + calc.velocity_covariance[i, :, 2, 2]),
                    rtol=2e-4,
                )
            reduced = Transport(SelfEnergy(fc, pairs, [3, 3, nz]), symmetry=True)
            s = reduced.solve(300, sigma=1.0, lbte=True, boundary_mfp_um=0.2)
            self.assertLess(len(s.collision), len(r.collision) / 5)
            np.testing.assert_allclose(s.mode_kappa, r.mode_kappa, atol=1e-9)
            np.testing.assert_allclose(s.mode_rta, r.mode_rta, atol=1e-9)
            np.testing.assert_allclose(s.spectral.solution, r.spectral.solution, atol=1e-7)
            if nz == 2:
                np.testing.assert_allclose(r.rta[2, 2], r.kappa[2, 2])
                aliased = SelfEnergy(fc, pairs, m.mesh, average=False)
                with self.assertWarnsRegex(RuntimeWarning, "asymmetry"):
                    bad = Transport(aliased).solve(300, sigma=1.0, lbte=True, boundary_mfp_um=0.2)
                self.assertGreater(bad.collision_asymmetry, 0.01)

    def test_dark_negative(self):
        a = np.diag([2.0, -0.02])
        with self.assertWarnsRegex(RuntimeWarning, "negative"):
            result = solve_collision(a, np.array([[1.0], [0.0]]))
        np.testing.assert_allclose(result.solution, [[0.5], [0.0]])
        with self.assertRaisesRegex(ValueError, "negative"):
            solve_collision(a, np.ones((2, 1)))

    def test_bose(self):
        f = np.array([0.0, 1.0, 5.0, 12.0])
        np.testing.assert_allclose(heat_capacity(f, 1e9), [0, KB, KB, KB], atol=1e-15)
        np.testing.assert_array_equal(heat_capacity(f, 0.001), 0)
        from irrephon.harmonic.modes import H

        def energy(t):
            return H * f[1:] / np.expm1(H * f[1:] / (KB * t))

        np.testing.assert_allclose(heat_capacity(f, 100)[1:], (energy(100.01) - energy(99.99)) / 0.02)

    def test_spectral_solver(self):
        x = np.array([[1.0, 2.0, 0], [0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        a = np.array([[2.0, -0.5, 0.0], [-0.5, 1.0, 0.0], [0.0, 0.0, 0.0]])
        y = solve_collision(a, x)
        np.testing.assert_allclose(y.solution, np.linalg.pinv(a) @ x, atol=1e-12)
        self.assertEqual(y.discarded, 1)
        with self.assertRaisesRegex(ValueError, "null"):
            solve_collision(a, np.ones_like(x))
        with self.assertRaisesRegex(ValueError, "negative"):
            solve_collision(-a, x)

    def test_boundary_limit(self):
        m = engine([3] * 3)
        m.cubic.blocks.fill(0)
        model = Transport(m)
        with self.assertRaisesRegex(ValueError, "rate"):
            model.solve(300.0, sigma=0.5)
        r = model.solve(300.0, sigma=0.5, boundary_mfp_um=0.2, lbte=True)
        np.testing.assert_allclose(r.kappa, r.rta, atol=1e-10)
        # Sum one-sided slope squares for each Cartesian direction. The
        # ordering of the split branches can differ between directions.
        speed = np.zeros_like(model.speeds)
        for i, q in enumerate(m.points):
            f = model.frequencies[i]

            def slope(h, q=q, f=f):
                return np.array([(m._modes(q + h * a)[0] - f) * 100 / h for a in m.crystal.lattice])

            v = 2 * slope(1e-6) - slope(2e-6)
            for freq in np.unique(f.round(7)):
                if freq <= m.cutoff:
                    continue
                bands = f.round(7) == freq
                speed[i, bands] = np.linalg.norm(v[:, bands]) / np.sqrt(bands.sum())
        np.testing.assert_allclose(model.speeds, speed, atol=1e-4)
        expected = (
            (r.capacities * speed).sum() * 2e-7 * 1.602176634e-19 / (3 * m.nq * model.volume * 1e-30)
        )
        np.testing.assert_allclose(r.rta, np.eye(3) * expected, atol=1e-9)

    def test_numerically_ballistic(self):
        model = Transport(engine([3] * 3))
        with self.assertRaisesRegex(ValueError, "rate"):
            model.solve(300.0, sigma=0.35)

    def test_intrinsic_and_rebasing(self):
        from benchmarks.check_transport import radial
        from irrephon.anharmonic.self_energy import SelfEnergy
        from irrephon.derivatives.interpolate import OrderInterpolator
        from irrephon.derivatives.order import OrderMesh
        from irrephon.symmetry.structure import Crystal

        m = engine([3] * 3, model=radial)
        t = Transport(m)
        result = t.solve(300, sigma=0.35, lbte=True)
        self.assertEqual(result.spectral.discarded, 3)
        np.testing.assert_allclose(result.kappa, np.eye(3) * 59.459038, atol=2e-5)
        cv = t.frequencies > m.cutoff
        rhs = np.sqrt(result.capacities[cv])[:, None] * t.velocities[cv]
        x = np.linalg.solve(result.collision[np.ix_(cv.ravel(), cv.ravel())], rhs)
        np.testing.assert_allclose(result.spectral.solution[cv.ravel()], x, rtol=1e-9, atol=1e-9)
        c = m.crystal
        u = np.array([[1, 0, 0], [-2, 1, 0], [0, 0, 1]])
        inv = np.linalg.inv(u).astype(int)
        other = Crystal(c.lattice @ u, c.species, c.frac @ inv.T, c.masses)
        new = OrderMesh(other, inv @ m.cubic.mesh, 3)
        blocks = {key: m.cubic.tensor(new.points[list(key)] @ inv, packing="first") for key in new.ordered_keys()}
        pairs = [Pair(p.kappa, p.kappa_prime, inv @ p.cell, p.phi) for p in m.pairs]
        rebased = Transport(SelfEnergy(OrderInterpolator.from_tensors(new, blocks), pairs, m.mesh))
        second = rebased.solve(300.0, sigma=0.35, lbte=True)
        np.testing.assert_allclose(result.kappa, second.kappa, atol=1e-9)
        np.testing.assert_allclose(result.rta, second.rta, atol=1e-9)

    def test_sweep(self):
        from unittest.mock import patch

        from benchmarks.check_transport import radial

        temperatures = [200.0, 300.0, 700.0]
        for symmetry in (False, True):
            m = engine([3] * 3, model=radial)
            calc = Transport(m, symmetry=symmetry)
            with patch.object(m, "channels", wraps=m.channels) as calls:
                results = calc.sweep(temperatures, sigma=0.35, lbte=True)
            self.assertEqual(calls.call_count, 4 if symmetry else 27)
            for t, r in zip(temperatures, results, strict=True):
                single = Transport(engine([3] * 3, model=radial)).solve(t, sigma=0.35, lbte=True)
                self.assertEqual(r.temperature, t)
                np.testing.assert_allclose(r.kappa, single.kappa, atol=1e-9)
                np.testing.assert_allclose(r.hwhm, single.hwhm, atol=1e-12)
        with self.assertRaises(ValueError):
            calc.sweep([])
        widths = m.linewidth(m.points[1], temperatures, sigma=0.35)
        np.testing.assert_allclose(widths[2].hwhm, results[2].hwhm[1], atol=1e-12)

    def test_broken_symmetry(self):
        from benchmarks.check_transport import radial

        m = engine([3] * 3, model=radial)
        m.cubic.blocks[0, 0, 1, 0, 1, 0] *= 1.1
        with self.assertRaisesRegex(ValueError, "order-3 tensor"):
            Transport(m, symmetry=True)
        m = engine([3] * 3, model=radial)
        # Stiffen one bond per cell. This keeps reciprocity and the sum rule.
        k, cell = 0.2 * np.eye(3), np.array([1, 0, 0])
        bond = [Pair(0, 1, cell, -k), Pair(1, 0, -cell, -k), Pair(0, 0, 0 * cell, k), Pair(1, 1, 0 * cell, k)]
        broken = type(m)(m.cubic, m.pairs + bond, m.mesh)
        Transport(broken)
        with self.assertRaisesRegex(ValueError, "force constants"):
            Transport(broken, symmetry=True)
        # A common Cartesian rotation keeps the tensor norm at every wavevector.
        m = engine([3] * 3, model=radial)
        c, s = np.cos(0.3), np.sin(0.3)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        m.cubic.blocks = np.einsum("aisjuk,xi,yj,zk->axsyuz", m.cubic.blocks, r, r, r, optimize=True)
        with self.assertRaisesRegex(ValueError, "order-3 tensor"):
            Transport(m, symmetry=True)

    def test_coupled(self):
        m = engine([3] * 3)
        model = Transport(m)
        for sigma in (0.5, None):
            r = model.solve(300.0, sigma=sigma, boundary_mfp_um=0.1, lbte=True)
            np.testing.assert_allclose(r.collision, r.collision.T, atol=1e-12)
            np.testing.assert_allclose(r.kappa, r.kappa.T, atol=1e-9)
            self.assertGreater(np.linalg.norm(r.kappa - r.rta), 0.01)
            self.assertGreater(np.min(np.linalg.eigvalsh(r.kappa)), 0.0)
            np.testing.assert_allclose(r.mode_kappa.sum((0, 1)), r.kappa, atol=1e-10)
            np.testing.assert_allclose(r.hwhm[1], m.linewidth(m.points[1], 300.0, sigma=sigma).hwhm)
            np.testing.assert_allclose(model.solve(300.0, sigma=sigma, boundary_mfp_um=0.1).kappa, r.rta)


if __name__ == "__main__":
    unittest.main()
