"""Independent oscillator and thermal checks of thesis section 5.2–5.3."""

import unittest

import numpy as np

from irrephon.anharmonic.self_energy import SelfEnergy, bubble_kernel, vertex
from irrephon.derivatives.interpolate import OrderInterpolator
from irrephon.harmonic.modes import KB, H
from irrephon.symmetry.structure import Crystal

from .test_gruneisen import spring_pairs
from .test_higher_strain import pack


def oscillator():
    c = Crystal(np.diag([4.0, 5.0, 6.0]), ["C", "O"], [[0, 0, 0], [0.2, 0.13, 0.22]], [12.0, 16.0])
    v = np.array([-1.0, 0, 0, 1, 0, 0])
    s = np.eye(3, dtype=int)
    cubic = OrderInterpolator(*pack(c, s, 3, lambda _: 7 * np.einsum("i,j,k->ijk", v, v, v)))
    quartic = pack(c, s, 4, lambda _: 9 * np.einsum("i,j,k,l->ijkl", v, v, v, v))
    return cubic, spring_pairs(np.zeros((1, 3), int), [np.diag([2.0, 3.0, 4.0])]), quartic


class Tests(unittest.TestCase):
    def test_soft_quartic_loop(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from irrephon.derivatives.interpolate import OrderInterpolator
        from irrephon.derivatives.order import OrderMesh
        from irrephon.harmonic.dynamical import central_force_model

        from .test_order import K, graphene

        grid = OrderMesh(graphene(), K, 4)
        fc = OrderInterpolator(grid, np.random.default_rng(7).normal(size=grid.count))
        p = grid.points[1]
        acoustic = np.tile([1.0, 0.0, 0.0], 2)

        def coupling(h):
            q = np.array([h, 0.0, 0.0])
            return np.linalg.norm(fc.contract([-q, q, -p, p], [acoustic, acoustic], packing="weighted"))

        a, b = coupling(0.002), coupling(0.001)
        self.assertGreater(b, 1e-10)
        self.assertAlmostEqual(a / b, 4, delta=0.002)
        # Exercise the actual loop including the internal optical modes.
        pairs = central_force_model(grid.crystal, 2.0, 8.0)
        for pair in pairs:
            pair.phi[:] += 0.1 * np.trace(pair.phi) * np.eye(3)
        engine = SelfEnergy(SimpleNamespace(crystal=grid.crystal, order=3), pairs, [2, 1, 1])
        coarse, fine = [engine._loop(np.array([h, 0.0, 0.0]), 300, fc)[:3] for h in (0.002, 0.001)]
        self.assertGreater(np.linalg.norm(fine), 1e-7)
        np.testing.assert_allclose(coarse, 2 * fine, rtol=0.001, atol=1e-11)
        for options, mode in [({}, "weighted"), ({"average": False}, "first")]:
            calc = SelfEnergy(SimpleNamespace(crystal=grid.crystal, order=3), pairs, [2, 1, 1], **options)
            with patch.object(fc, "tensor", wraps=fc.tensor) as calls:
                result = calc._loop(np.array([0.013, 0.0, 0.0]), 300, fc)
            self.assertTrue(np.isfinite(result).all())
            self.assertEqual([call.kwargs.get("packing") for call in calls.call_args_list], [mode] * 2)

    def test_isotope_mismatch(self):
        from irrephon.anharmonic.higher_strain import HigherStrainResponse

        cubic, pairs, (m, x) = oscillator()
        c = m.crystal
        from irrephon.derivatives.order import OrderMesh

        isotope = Crystal(c.lattice, c.species, c.frac, [13.0, 16.0])
        with self.assertRaises(ValueError):
            HigherStrainResponse(cubic, pairs, (OrderMesh(isotope, m.mesh, 4), x))

    def test_oscillator(self):
        cubic, pairs, fourth = oscillator()
        engine = SelfEnergy(cubic, pairs, [1, 1, 1])
        mu = 12 * 16 / 28
        freq = 15.633302 * np.sqrt(2 / mu)
        length = np.sqrt(H * freq / (2 * 2))
        psi3 = 7 * length**3 / 6
        psi4 = 9 * length**4 / 24
        # Independent Rayleigh-Schrödinger energy corrections using number states.
        a = np.diag(np.sqrt(np.arange(1, 12)), 1)
        x = a + a.T

        def energy(n):
            states = np.arange(12)
            other = states != n
            v = psi3 * np.linalg.matrix_power(x, 3)[n]
            return (
                psi4 * np.linalg.matrix_power(x, 4)[n, n]
                + (v[other] ** 2 / (H * freq * (n - states[other]))).sum()
            )

        for temp in (0.0, 350.0):
            r = engine.shifts([0, 0, 0], temp, epsilon=1e-6, quartic=fourth)
            thermal = 1 if temp == 0 else 1 + 2 / np.expm1(H * freq / (KB * temp))
            self.assertAlmostEqual(r.loop[3], 12 * psi4 / H * thermal)
            self.assertAlmostEqual(r.bubble[3], -24 * psi3**2 / (H**2 * freq) * thermal)
            self.assertAlmostEqual(r.tadpole[3], -36 * psi3**2 / (H**2 * freq) * thermal)
            self.assertAlmostEqual(r.total[3], (energy(1) - energy(0)) / H * thermal)
        r = engine.linewidth([0, 0, 0], 0.0, sigma=freq)
        self.assertAlmostEqual(
            r.hwhm[3], 18 * np.pi * (psi3 / H) ** 2 * np.exp(-0.5) / (freq * np.sqrt(2 * np.pi))
        )
        np.testing.assert_allclose(r.fwhm, 2 * r.hwhm)
        np.testing.assert_array_equal(r.hwhm[:3], 0)
        self.assertAlmostEqual(r.lifetime_ps[3], 1 / (4 * np.pi * r.hwhm[3]))

    def test_thermal_dispersion(self):
        from scipy.integrate import quad

        # Hilbert transform of the odd spectral density, unequal internal frequencies.
        w, a, b, eps = 4.1, 1.7, 4.8, 0.24
        na, nb = 1.3, 0.4

        def gamma(x):
            def line(y):
                return eps / (y * y + eps * eps)

            return (na + nb + 1) * (line(x - a - b) - line(x + a + b)) + (na - nb) * (
                line(x + a - b) - line(x - a + b)
            )

        real = quad(gamma, -500, 500, weight="cauchy", wvar=w, limit=500, epsabs=1e-10)[0] / (-np.pi)
        self.assertAlmostEqual(real, bubble_kernel(w, a, b, na, nb, eps), places=7)
        self.assertAlmostEqual(real, bubble_kernel(w, b, a, nb, na, eps), places=7)

    def test_normalization_across_meshes(self):
        cubic, pairs, quartic = oscillator()
        # Independent copies of the same local oscillator. All flat-mode
        # shifts must be independent of how many copies are integrated.
        q = np.zeros(3)
        a = SelfEnergy(cubic, pairs, [1, 1, 1])
        b = SelfEnergy(cubic, pairs, [2, 1, 1])
        v = np.array([-1.0, 0, 0, 1, 0, 0])
        other = pack(
            cubic.crystal, np.diag([2, 1, 1]), 4, lambda _: 9 * np.einsum("i,j,k,l->ijkl", v, v, v, v)
        )
        r = a.shifts(q, 180.0, epsilon=0.13, quartic=quartic)
        s = b.shifts(q, 180.0, epsilon=0.13, quartic=other)
        for field in ("loop", "bubble", "tadpole"):
            np.testing.assert_allclose(getattr(r, field), getattr(s, field), atol=1e-12)
        from irrephon.derivatives.interpolate import OrderInterpolator

        interp = OrderInterpolator(*quartic)
        away = b.shifts([0.136, -0.07, 0.12], 180.0, epsilon=0.13, quartic=interp)
        np.testing.assert_allclose(away.loop, r.loop, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "quartic mesh"):
            b.shifts(q, 180.0, epsilon=0.13, quartic=quartic)
        np.testing.assert_allclose(
            a.linewidth(q, 300, sigma=1).hwhm, b.linewidth(q, 300, sigma=1).hwhm, atol=1e-12
        )

    def test_silicon_gauge(self):
        from benchmarks.check_self_energy import engine

        model = engine([5, 5, 5])
        q = np.array([0.4, 0.2, 0.0])
        expected = [model.linewidth(q, 300.0, sigma=s).hwhm for s in (None, 0.35)]
        # Independent external phono3py result including internal degeneracy averaging.
        np.testing.assert_allclose(
            expected[0],
            [0.00079888, 0.00081805, 0.00194116, 0.00220485, 0.00493639, 0.00395554],
            atol=1e-8,
        )
        bare = model._modes

        def rotated(p, *direction):
            f, v = bare(p, *direction)
            v = v.copy()
            for i in range(len(f) - 1):
                if abs(f[i] - f[i + 1]) < 1e-8:
                    v[:, i : i + 2] = v[:, i : i + 2] @ np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
            return f, v

        model._modes = rotated
        for sigma, ref in zip([None, 0.35], expected):
            for k in (q, -q, q + [2, -1, 0]):
                np.testing.assert_allclose(model.linewidth(k, 300.0, sigma=sigma).hwhm, ref, atol=1e-10)
        with self.assertRaises(ValueError):
            model.linewidth(q, -1.0, sigma=1.0)
        with self.assertRaises(ValueError):
            model.linewidth(q, 300.0, sigma=0.0)

    def test_rebased_silicon(self):
        from benchmarks.check_self_energy import engine
        from irrephon.derivatives.order import OrderMesh
        from irrephon.harmonic.dynamical import Pair

        model = engine([3, 3, 3])
        c = model.crystal
        U = np.array([[1, 0, 0], [-2, 1, 0], [0, 0, 1]])
        inv = np.rint(np.linalg.inv(U)).astype(int)
        # Keep the same Cartesian atom representatives to isolate the q gauge.
        # Use a negative shear so the transformed basis sites remain inside.
        other = Crystal(c.lattice @ U, c.species, c.frac @ inv.T, c.masses)
        new = OrderMesh(other, inv @ model.cubic.mesh, 3)
        blocks = {key: model.cubic.tensor(new.points[list(key)] @ inv, packing="first") for key in new.ordered_keys()}
        pairs = [Pair(p.kappa, p.kappa_prime, inv @ p.cell, p.phi) for p in model.pairs]
        transformed = SelfEnergy(OrderInterpolator.from_tensors(new, blocks), pairs, model.mesh)
        q = np.array([1 / 3, 1 / 3, 0])
        np.testing.assert_allclose(
            model.linewidth(q, 300.0, sigma=0.45).hwhm,
            transformed.linewidth(U.T @ q, 300.0, sigma=0.45).hwhm,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            model.shifts(q, 300.0, epsilon=0.2).bubble,
            transformed.shifts(U.T @ q, 300.0, epsilon=0.2).bubble,
            atol=1e-11,
        )

    def test_vertex(self):
        rng = np.random.default_rng(51)
        for n in (3, 4):
            t = rng.normal(size=(3,) * n)
            u = [rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)) for _ in range(n)]
            v = vertex(t, u, 1)
            phases = np.exp(1j * rng.normal(size=(n, 3)))
            np.testing.assert_allclose(
                abs(vertex(t, [a * b for a, b in zip(u, phases)], 8)), abs(v) * 8 ** (1 - n / 2)
            )


if __name__ == "__main__":
    unittest.main()
