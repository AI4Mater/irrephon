"""Analytic higher strain checks without electronic calculations."""

import unittest

import numpy as np

from benchmarks.reproduce_order import bond_model
from benchmarks.reproduce_prb import graphene
from irrephon.anharmonic.higher_strain import HigherStrainResponse, mode_strain
from irrephon.derivatives.interpolate import OrderInterpolator
from irrephon.derivatives.order import OrderMesh
from irrephon.harmonic.dynamical import dynamical_matrix

from .test_gruneisen import Q, spring_pairs


def pack(c, mesh, n, tensor):
    model = OrderMesh(c, mesh, n)
    x = model.project({o.indices: tensor(o.points) for o in model.orbits})
    return (model, x)


def graphene_model(mesh):
    c = graphene()
    shifts = np.array([[0, 0, 0], [0, -1, 0], [-1, -1, 0]])
    vectors = (shifts + c.frac[1] - c.frac[0]) @ c.lattice.T
    length = np.linalg.norm(vectors[0])
    axes = vectors / length

    def hessian(t):
        x = t * length / 2
        return spring_pairs(
            shifts,
            2 * np.eye(3)
            + (4 - 3 * x + 5 * x * x / 2 + 7 * x**3 / 6) * axes[:, :, None] * axes[:, None, :],
        )

    def terms(n, f):
        _, tensor = bond_model(c, shifts, n)
        return pack(c, mesh, n, lambda q: f * tensor(q))

    return HigherStrainResponse(
        OrderInterpolator(*terms(3, -3)), hessian(0), terms(4, 5), terms(5, 7), dimensions=2
    ), hessian


def difference(f, h=0.002):
    a, b, c, d, e = [f(i * h) for i in (-2, -1, 0, 1, 2)]
    return (
        (a - 8 * b + 8 * d - e) / (12 * h),
        (-a + 16 * b - 30 * c + 16 * d - e) / (12 * h * h),
        (e - 2 * d + 2 * b - a) / (2 * h**3),
    )


class StrainTests(unittest.TestCase):
    def test_graphene_quintic(self):
        for mesh in (np.array([[2, -1, 0], [1, 1, 0], [0, 0, 1]]), np.diag([2, 2, 1])):
            sr, hess = graphene_model(mesh)
            c = sr.cubic.crystal
            q = Q[0]
            for variable in ("trace", "log"):

                def direct(t, variable=variable, c=c, hess=hess, q=q):
                    return dynamical_matrix(
                        c, hess(t if variable == "trace" else 2 * np.expm1(t / 2)), q
                    )

                for r, expected in enumerate(difference(direct, 0.0008), 1):
                    np.testing.assert_allclose(
                        sr.derivative(q, r, variable=variable), expected, atol=[1e-10, 1e-8, 4e-6][r - 1]
                    )
                modes = sr.modes(q, variable=variable)
                self.assertEqual(modes.variable, variable)
                exact = difference(lambda t: np.linalg.eigvalsh(direct(t)), 0.0008)
                for r, row in enumerate(exact):
                    np.testing.assert_allclose(
                        modes.eigenvalue_derivatives[r], row, atol=[1e-9, 1e-8, 8e-6][r]
                    )
                np.testing.assert_allclose(
                    modes.stiffness_derivatives, c.masses[0] * modes.eigenvalue_derivatives
                )

    def test_screw_relaxation(self):
        from irrephon.harmonic.dynamical import Pair

        from .test_phonons import _wurtzite

        c = _wurtzite()
        mesh = np.diag([1, 1, 2])
        # Vertical and three oblique Zn-O neighbours have distinct axial
        # stiffnesses. The latter coincide in projection onto the c axis.
        bonds = [(0, 2, 0), (1, 3, 0), (0, 3, -1), (1, 2, 0)]
        k = np.array([4.0, 4.0, 7.0, 7.0])
        g = np.array([3.0, 3.0, -4.0, -4.0])
        f = np.array([6.0, 6.0, 2.0, 2.0])
        height = np.array([t + c.frac[b, 2] - c.frac[a, 2] for a, b, t in bonds]) * c.lattice[2, 2]

        def leg(q):
            v = np.zeros((4, 12), complex)
            for i, (a, b, t) in enumerate(bonds):
                v[i, 3 * a + 2] = -1
                v[i, 3 * b + 2] = np.exp(2j * np.pi * q[2] * t)
            return v

        third = pack(c, mesh, 3, lambda qs: np.einsum("a,ai,aj,ak->ijk", g, *map(leg, qs)))
        fourth = pack(c, mesh, 4, lambda qs: np.einsum("a,ai,aj,ak,al->ijkl", f, *map(leg, qs)))

        def direct(s):
            z = 0.0
            for _ in range(7):
                x = height * s / 3 + z
                h = k + g * x + f * x * x / 2
                z -= (k * x + g * x * x / 2 + f * x**3 / 6).sum() / h.sum()
            pairs = []
            for i, (a, b, t) in enumerate(bonds):
                r = np.array([0, 0, t])
                mat = np.diag([k[i], k[i], h[i]])
                pairs.extend(
                    [
                        Pair(a, a, np.zeros(3), mat),
                        Pair(b, b, np.zeros(3), mat),
                        Pair(a, b, r, -mat),
                        Pair(b, a, -r, -mat),
                    ]
                )
            return pairs, z

        sr = HigherStrainResponse(OrderInterpolator(*third), direct(0)[0], fourth, relax=True)
        q = np.array([0.0, 0.0, 0.187])
        expected = difference(lambda s: dynamical_matrix(c, direct(s)[0], q))
        shifts = difference(lambda s: direct(s)[1])
        for i, z in enumerate(sr.internal_derivatives()):
            self.assertGreater(abs(shifts[i]), 1e-3)
            np.testing.assert_allclose(z[2] - z[0], [0, 0, shifts[i]], atol=1e-8)
            np.testing.assert_allclose(sr.derivative(q, i + 1), expected[i], atol=1e-8)
        self.assertIsNone(sr.modes(q).stiffness_derivatives)
        with self.assertRaises(ValueError):
            sr.derivative(q, 3)

    def test_skew_three_body(self):
        from irrephon.harmonic.dynamical import Pair
        from irrephon.symmetry.structure import Crystal

        c = Crystal(
            [[2.0, 0.3, 0.2], [0, 5.0, 0.1], [0, 0, 6.0]],
            ["A", "B"],
            [[0, 0, 0], [0.4, 0.08, 0.03]],
            [2.0, 5.0],
        )
        mesh = np.diag([3, 1, 1])
        cells = np.array([[0, 0, 0], [0, 0, 0], [-1, 0, 0]])
        sites = [0, 1, 1]
        r = (cells[1:] + c.frac[1]) @ c.lattice.T
        b = np.kron([[-1, 1, 0], [-1, 0, 1]], np.eye(3))
        j = np.kron([[0, 1], [1, 0]], np.eye(3))
        k = np.diag(np.repeat([3.0, 7.0], 3))
        # Squared dot-product deviation gives three different quartic pairings.
        u = b.T @ j @ r.ravel()
        v = b.T @ j @ b
        t = np.einsum("i,jk->ijk", u, v)
        third = t + t.transpose(1, 2, 0) + t.transpose(2, 0, 1)
        t = np.einsum("ij,kl->ijkl", v, v)
        fourth = t + t.transpose(0, 2, 1, 3) + t.transpose(0, 3, 2, 1)

        def leg(q):
            return np.kron(np.exp(2j * np.pi * cells @ q)[:, None] * np.eye(2)[sites], np.eye(3))

        cubic = pack(
            c, mesh, 3, lambda q: np.einsum("ijk,ia,jb,kc->abc", third, *map(leg, q), optimize=True)
        )
        quartic = pack(
            c,
            mesh,
            4,
            lambda q: np.einsum("ijkl,ia,jb,kc,ld->abcd", fourth, *map(leg, q), optimize=True),
        )

        def direct(s, relax, deform=lambda s: (1 + s / 3) * np.eye(3)):
            z = np.zeros(3)
            for _ in range(7):
                x = r @ deform(s).T + z
                delta = x[0] @ x[1] - r[0] @ r[1]
                grad = j @ x.ravel()
                h = k + np.outer(grad, grad) + delta * j
                if relax:
                    force = k @ (x - r).ravel() + delta * grad
                    z -= np.linalg.solve(h.reshape(2, 3, 2, 3).sum((0, 2)), force.reshape(2, 3).sum(0))
            hess = (b.T @ h @ b).reshape(3, 3, 3, 3)
            return [
                Pair(a, d, cells[l] - cells[i], hess[i, :, l, :])
                for i, a in enumerate(sites)
                for l, d in enumerate(sites)
            ], z

        for relax in (False, True):
            sr = HigherStrainResponse(
                OrderInterpolator(*cubic), direct(0, False)[0], quartic, relax=relax
            )
            expected = difference(lambda s, relax=relax: dynamical_matrix(c, direct(s, relax)[0], Q[0]))
            z = sr.internal_derivatives()[1]
            np.testing.assert_allclose(sr.derivative(Q[0]), expected[1], atol=1e-8)
            np.testing.assert_allclose(
                z[1] - z[0], difference(lambda s, relax=relax: direct(s, relax)[1])[1], atol=1e-8
            )

        # A general tensor makes F = I + tE and exp(sE) different paths.
        e = np.array([[0.3, 0.2, 0], [0.2, -0.1, 0.15], [0, 0.15, 0.4]])
        values, axes = np.linalg.eigh(e)
        for relax in (False, True):
            sr = HigherStrainResponse(
                OrderInterpolator(*cubic), direct(0, False)[0], quartic, strain=e, relax=relax
            )
            for variable, deform in (
                ("trace", lambda t: np.eye(3) + t * e),
                ("log", lambda s: (axes * np.exp(s * values)) @ axes.T),
            ):
                run = lambda s, i, relax=relax, deform=deform: direct(s, relax, deform)[i]  # noqa: E731
                matrix = difference(lambda s, run=run: dynamical_matrix(c, run(s, 0), Q[0]))
                shift = difference(lambda s, run=run: run(s, 1))
                z = sr.internal_derivatives(variable=variable)
                for order in (1, 2):
                    got = sr.derivative(Q[0], order, variable=variable)
                    np.testing.assert_allclose(got, matrix[order - 1], atol=1e-7)
                    np.testing.assert_allclose(z[order - 1, 1] - z[order - 1, 0], shift[order - 1], atol=1e-7)

    def test_relaxed_quintic_chain(self):
        from irrephon.harmonic.dynamical import eigenvalues_to_thz
        from irrephon.symmetry.structure import Crystal

        c = Crystal(np.diag([2.0, 5.0, 6.0]), ["C", "Si"], [[0, 0, 0], [0.4, 0, 0]], [2.0, 5.0])
        mesh = np.diag([2, 1, 1])
        shifts = np.array([[0, 0, 0], [-1, 0, 0]])
        k, g, f, l = np.array([[3.0, 7.0], [4.0, -2.0], [13.0, 1.0], [-6.0, 9.0]])

        def source(n, values):
            def tensor(points):
                t = values
                for i, q in enumerate(points):
                    leg = np.zeros((2, 6), complex)
                    leg[:, 0] = -1
                    leg[:, 3] = np.exp(2j * np.pi * shifts @ q)
                    t = t[..., None] * leg.reshape(2, *([1] * i), 6)
                return t.sum(axis=0)

            return pack(c, mesh, n, tensor)

        def direct(s):
            z = 0.0
            for _ in range(8):
                x = z + s * np.array([0.8, -1.2])
                grad = k * x + g * x * x / 2 + f * x**3 / 6 + l * x**4 / 24
                h = k + g * x + f * x * x / 2 + l * x**3 / 6
                z -= grad.sum() / h.sum()
            hess = np.array([np.diag([v, 12.0, 16.0]) for v in h])
            return spring_pairs(shifts, hess), z

        sr = HigherStrainResponse(
            OrderInterpolator(*source(3, g)),
            direct(0)[0],
            source(4, f),
            source(5, l),
            relax=True,
            dimensions=1,
        )
        q = Q[0]

        def matrix(t):
            return dynamical_matrix(c, direct(t)[0], q)

        def freq(t):
            return eigenvalues_to_thz(np.linalg.eigvalsh(matrix(t)))

        def extrapolated(func):
            coarse = np.array(difference(func, 0.006))
            fine = np.array(difference(func, 0.003))
            return (4 * fine - coarse) / 3

        z = sr.internal_derivatives()
        np.testing.assert_allclose(
            z[:, 1, 0] - z[:, 0, 0], extrapolated(lambda s: direct(s)[1]), atol=1e-6
        )
        np.testing.assert_allclose(
            [sr.derivative(q, r) for r in (1, 2, 3)], extrapolated(matrix), atol=1e-6
        )
        np.testing.assert_allclose(sr.modes(q).frequency_derivatives, extrapolated(freq), atol=2e-5)

    def test_mixing_and_degeneracy(self):
        d = np.diag([0.0, 2.0, 2.0, 2.0, 5.0])
        a = np.diag([0.0, 1.0, 1.0, 3.0, -1.0]).astype(complex)
        a[1, 4] = 1j
        a[4, 1] = -1j
        b = np.zeros_like(a)
        b[1, 3] = b[3, 1] = 2.0
        result = mode_strain(d, a, b, np.zeros_like(a))
        np.testing.assert_allclose(
            result.eigenvalue_derivatives[1], [0, -2 / 3, 0, 0, 2 / 3], atol=1e-12
        )
        # The lower branch gains -t²/(3-2t) from mode 4 and
        # -t⁴/(2t) from mode 3. Third derivative = -4/3 - 3.
        np.testing.assert_allclose(
            result.eigenvalue_derivatives[2], [0, -13 / 3, 0, 3, 4 / 3], atol=1e-12
        )
        self.assertTrue(np.isnan(result.frequency_derivatives[:, 0]).all())
        u = np.linalg.qr(np.random.default_rng(5).normal(size=(5, 5)))[0]
        rotated = mode_strain(*(u.T @ m @ u for m in [d, a, b, np.zeros_like(a)]))
        np.testing.assert_allclose(
            rotated.eigenvalue_derivatives, result.eigenvalue_derivatives, atol=1e-10
        )


if __name__ == "__main__":
    unittest.main()
