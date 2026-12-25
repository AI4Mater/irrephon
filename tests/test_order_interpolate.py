"""Fourier replay, image aliasing and acoustic constraints."""

import unittest

import numpy as np

from irrephon.order import OrderMesh
from irrephon.order_interpolate import OrderInterpolator
from benchmarks.reproduce_order import bond_model
from irrephon.structure import diamond
from .test_higher_strain import pack
from .test_order import K, graphene

RNG_SEED = 528


def momenta(n):
    q = np.random.default_rng(RNG_SEED).uniform(-0.4, 0.4, (n, 3))
    q[-1] = -q[:-1].sum(axis=0)
    return q


class FourierTests(unittest.TestCase):
    def test_bonds(self):
        for c, s, shifts, n in [
            (graphene(), K, [[0, 0, 0], [0, -1, 0], [-1, -1, 0]], 4),
            (diamond(), np.eye(3, dtype=int) * 2, [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], 4),
            (graphene(), K, [[0, 0, 0], [0, -1, 0], [-1, -1, 0]], 5),
        ]:
            _, exact = bond_model(c, np.array(shifts), n)
            model, x = pack(c, s, n, exact)
            q = momenta(n)
            interp = OrderInterpolator(model, x)
            for mode in ("first", "symmetric", "weighted", "mean"):
                np.testing.assert_allclose(interp.tensor(q, packing=mode), exact(q), atol=1e-10)

    def test_anchor_weights(self):
        from irrephon.cubic import CubicMesh
        from irrephon.cubic_interpolate import CubicInterpolator

        m = CubicMesh(graphene(), K)
        x = np.random.default_rng(7).normal(size=m.count)
        ref = CubicInterpolator(m, x)
        grid = OrderMesh(m.crystal, K, 3)
        obj = OrderInterpolator.from_tensors(grid, dict(m.tensors(x)))
        q = momenta(3)
        vectors = np.random.default_rng(3).normal(size=(3, 6)) + 1j
        expected = ref.tensor(q, average=True)
        for k in range(4):
            np.testing.assert_allclose(
                obj.contract(q, vectors[:k], packing="weighted"), expected, atol=1e-11
            )
            expected = np.tensordot(vectors[k], expected, axes=1) if k < 3 else expected
        for mode in ("weighted", "mean"):
            tensor = obj.tensor(q, packing=mode)
            np.testing.assert_allclose(obj.tensor(q[::-1], packing=mode), tensor.T, atol=1e-11)
            with self.assertRaisesRegex(ValueError, "real.space"):
                obj.real_space([0] * 3, np.zeros((3, 3), int), packing=mode)

    def test_weighted_quartic_acoustic_leg(self):
        m = OrderMesh(graphene(), K, 4)
        x = np.random.default_rng(43).normal(size=m.count)
        q = momenta(4)
        q[3] += q[0]
        q[0] = 0
        for backend in ("dense", "blocked"):
            interp = OrderInterpolator(m, x, backend=backend)
            t = interp.tensor(q, packing="weighted")
            np.testing.assert_allclose(t[:3] + t[3:], 0, atol=1e-10)
            np.testing.assert_allclose(interp.tensor(q[::-1], packing="weighted"), t.T, atol=1e-10)
            np.testing.assert_allclose(
                interp.tensor(q + np.eye(4, 3), packing="weighted"), t, atol=1e-10
            )
            self.assertGreater(np.linalg.norm(interp.tensor(q, packing="mean") - t), 1e-4)

    def test_alias(self):
        m = OrderMesh(graphene(), K, 4)
        x = np.random.default_rng(1).normal(size=m.count)
        interp = OrderInterpolator(m, x)
        for key, t in m.tensors(x):
            np.testing.assert_allclose(interp.tensor(m.points[list(key)]), t, atol=1e-10)
        q = momenta(4)
        ref = interp.tensor(q)
        np.testing.assert_allclose(interp.tensor(-q), ref.conj(), atol=1e-10)
        for i in range(3):
            v = q.copy()
            v[[i, i + 1]] = v[[i + 1, i]]
            np.testing.assert_allclose(interp.tensor(v), ref.swapaxes(i, i + 1), atol=1e-10)
        q[0] = 0
        q[-1] = -q.sum(0) + q[-1]
        raw = interp.tensor(q, packing="first")
        self.assertGreater(np.linalg.norm(raw[:3] + raw[3:]), 1e-3)
        for i in range(4):
            block = interp.tensor(np.roll(q, i, axis=0))
            np.testing.assert_allclose(
                np.take(block, [0, 1, 2], axis=i) + np.take(block, [3, 4, 5], axis=i), 0, atol=1e-10
            )

    def test_screw_covariance(self):
        from irrephon.mechanical import mechanical_matrix
        from irrephon.symmetry import space_group_operations
        from .test_phonons import _wurtzite

        c = _wurtzite()
        model = OrderMesh(c, np.diag([1, 1, 2]), 4)
        interp = OrderInterpolator(model, np.random.default_rng(22).normal(size=model.count))
        q = momenta(4)
        ref = interp.tensor(q)
        for op in space_group_operations(c):
            image = q @ np.linalg.inv(op.rotation)
            rotated = ref
            for i, v in enumerate(image):
                mat = mechanical_matrix(c, op, v, translation_phase="cell").conj()
                rotated = np.moveaxis(np.tensordot(mat, rotated, axes=(1, i)), 0, i)
            np.testing.assert_allclose(interp.tensor(image), rotated, atol=1e-9)

    def test_rebase(self):
        from irrephon.structure import Crystal

        c = graphene()
        m = OrderMesh(c, K, 4)
        x = np.random.default_rng(23).normal(size=m.count)
        shear = np.array([[1, 3, 0], [0, 1, 0], [0, 0, 1]])
        inv = np.linalg.inv(shear).astype(int)
        g = Crystal(c.lattice @ shear, c.species, c.frac @ inv.T, c.masses)
        other = OrderMesh(g, inv @ K, 4)
        shifts = np.rint(c.frac @ inv.T - g.frac)

        def transform(value, points):
            for axis, k in enumerate(points):
                phase = np.repeat(np.exp(2j * np.pi * shifts @ k), 3)
                value = np.moveaxis(np.moveaxis(value, axis, -1) * phase, -1, axis)
            return value

        blocks = {}
        for key, v in m.tensors(x):
            points = m.points[list(key)] @ shear
            index = tuple(other.index[tuple(np.rint(3 * k).astype(int) % 3)] for k in points)
            blocks[index] = transform(v, points)
        ref = OrderInterpolator(m, x)
        test = OrderInterpolator.from_tensors(other, blocks)
        q = momenta(4)
        np.testing.assert_allclose(
            test.tensor(q @ shear), transform(ref.tensor(q), q @ shear), atol=1e-10
        )

    def test_invalid(self):
        m = OrderMesh(graphene(), K, 4)
        x = np.ones(m.count)
        with self.assertRaisesRegex(ValueError, "max_elements"):
            OrderInterpolator(m, x, max_elements=10)
        with self.assertRaisesRegex(ValueError, "momentum"):
            OrderInterpolator(m, x).tensor(np.ones((4, 3)) * 0.1)
        data = dict(m.tensors(x))
        data[0, 0, 0, 0] = np.ones((6,) * 4)
        with self.assertRaisesRegex(ValueError, "acoustic"):
            OrderInterpolator.from_tensors(m, data)

    def test_cubic_limit_and_periodicity(self):
        from irrephon.cubic_interpolate import CubicInterpolator

        model = OrderMesh(graphene(), K, 3)
        x = np.random.default_rng(8).normal(size=model.count)
        raw = CubicInterpolator(model, x)
        q = momenta(3)
        obj = OrderInterpolator(model, x)
        np.testing.assert_allclose(obj.tensor(q, packing="first"), raw.tensor(q), atol=1e-11)
        np.testing.assert_allclose(obj.tensor(q + np.eye(3)), obj.tensor(q), atol=1e-11)
        # Two independent rigid legs can be removed at the same time.
        v = np.vstack([q[0], -q[0], np.zeros(3)])
        t = obj.tensor(v).reshape(6, 6, 2, 3)
        np.testing.assert_allclose(t.sum(axis=2), 0, atol=1e-11)

    def test_finite_fourier_support(self):
        # Independent DFT of the continuous interpolation on a fine 1-D grid.
        # Verify the unfolded coefficients directly under reanchoring.
        from irrephon.structure import Crystal

        c = Crystal(np.diag([1.0, 3.0, 4.0]), ["C"], [[0.0, 0.0, 0.0]], [12.0])
        m = OrderMesh(c, np.diag([2, 1, 1]), 4)
        interp = OrderInterpolator(m, np.random.default_rng(11).normal(size=m.count))
        n = 13
        values = np.empty((n, n, n), complex)
        for key in np.ndindex(values.shape):
            q = np.zeros((4, 3))
            q[1:, 0] = np.array(key) / n
            q[0] = -q.sum(axis=0)
            values[key] = interp.tensor(q)[0, 0, 0, 0]
        coeff = np.fft.fftshift(np.fft.fftn(values) / values.size)
        np.testing.assert_allclose(coeff.imag, 0, atol=1e-12)
        for key in np.ndindex(coeff.shape):
            cells = np.zeros((4, 3), int)
            cells[1:, 0] = np.array(key) - n // 2
            block = interp.real_space([0] * 4, cells)
            np.testing.assert_allclose(block[0, 0, 0, 0], coeff[key], atol=1e-12)
        for i in range(3):
            np.testing.assert_allclose(coeff.sum(axis=i), 0, atol=1e-12)
        for i, j, k in np.ndindex(coeff.shape):
            a, b, d = np.array([i, j, k]) - n // 2
            np.testing.assert_allclose(
                coeff[i, j, k],
                coeff[(-a + n // 2) % n, (b - a + n // 2) % n, (d - a + n // 2) % n],
                atol=1e-12,
            )

    def test_projected_quintic(self):
        m = OrderMesh(graphene(), K, 5)
        interp = OrderInterpolator(m, np.random.default_rng(3).normal(size=m.count))
        q = momenta(5)
        rng = np.random.default_rng(4)
        vectors = rng.normal(size=(5, 6)) + 1j * rng.normal(size=(5, 6))
        expected = interp.tensor(q)
        for i, u in enumerate(vectors, 1):
            expected = np.tensordot(expected, u, axes=(0, 0))
            np.testing.assert_allclose(interp.contract(q, vectors[:i]), expected, atol=1e-11)

    def test_real_multisite(self):
        c = graphene()
        m = OrderMesh(c, K, 4)
        obj = OrderInterpolator(m, np.random.default_rng(17).normal(size=m.count))
        cells = np.zeros((4, 3), int)
        cells[1, 1] = 1
        sites = np.array([1, 0, 0, 1])
        original = obj.real_space(sites, cells)
        self.assertGreater(np.linalg.norm(original), 1e-5)
        for i in range(1, 4):
            order = np.roll(np.arange(4), i)
            other = obj.real_space(sites[order], cells[order] + [3, 1, -4])
            np.testing.assert_allclose(other, original.transpose(order), atol=1e-11)

    def test_finite_mesh_real_replay(self):
        # Fold every finite image back into the three-cell supercell.
        from irrephon.structure import Crystal

        c = Crystal(np.diag([1.0, 3.0, 4.0]), ["C"], [[0.0, 0.0, 0.0]], [12.0])
        m = OrderMesh(c, np.diag([3, 1, 1]), 3)
        x = np.random.default_rng(11).normal(size=m.count)
        obj = OrderInterpolator(m, x)
        self.assertGreater(np.linalg.norm(obj.blocks), 1e-5)
        total = {}
        for i in range(-6, 7):
            for j in range(-6, 7):
                block = obj.real_space([0] * 3, [[0, 0, 0], [i, 0, 0], [j, 0, 0]])
                key = (i % 3, j % 3)
                total[key] = total.get(key, 0.0) + block
        for key, t in m.tensors(x):
            q = m.points[list(key)]
            recovered = sum(
                block * np.exp(2j * np.pi * (i * q[1, 0] + j * q[2, 0]))
                for (i, j), block in total.items()
            )
            np.testing.assert_allclose(t, recovered, atol=1e-11)

    def test_three_site_angle(self):
        # An angular interaction mixes three distinct sites across a cell boundary.
        # The model is P1 so that no symmetry images have to be inferred.
        from irrephon.structure import Crystal

        c = Crystal(
            np.array([[2.0, 0.27, 0.19], [0.0, 3.0, 0.12], [0.0, 0.0, 4.0]]),
            ["C", "O", "N"],
            [[0.10, 0.10, 0.1], [0.31, 0.23, 0.19], [0.84, 0.20, 0.14]],
            [12.0, 16.0, 14.0],
        )
        model = OrderMesh(c, np.diag([3, 1, 1]), 4)

        def exact(points):
            # Fourth derivative of (delta r . delta s)^2 / 2
            legs = []
            for q in points:
                one = np.eye(3)
                zero = np.zeros_like(one)
                legs.append(
                    (
                        np.hstack([-one, one, zero]),
                        np.hstack([-one, zero, np.exp(-2j * np.pi * q[0]) * one]),
                    )
                )

            def pair(i, j):
                left, right = legs[i]
                x, y = legs[j]
                return left.T @ y + right.T @ x

            return (
                np.einsum("ij,kl->ijkl", pair(0, 1), pair(2, 3))
                + np.einsum("ik,jl->ijkl", pair(0, 2), pair(1, 3))
                + np.einsum("il,jk->ijkl", pair(0, 3), pair(1, 2))
            )

        data = {key: exact(model.points[list(key)]) for key, _ in model.tensors(np.zeros(model.count))}
        interp = OrderInterpolator.from_tensors(model, data)
        q = momenta(4)
        np.testing.assert_allclose(interp.tensor(q), exact(q), atol=1e-11)
        block = interp.real_space([0, 1, 2, 0], [[0, 0, 0], [0, 0, 0], [-1, 0, 0], [0, 0, 0]])
        np.testing.assert_allclose(block, exact(np.zeros((4, 3)))[:3, 3:6, 6:9, :3], atol=1e-11)

    def test_blocked_vs_dense(self):
        for order in (3, 4, 5):
            model = OrderMesh(graphene(), K, order)
            values = np.random.default_rng(77).normal(size=model.count)
            reference = OrderInterpolator(model, values)
            small = OrderInterpolator(model, values, max_elements=6**order * 30, backend="blocked")
            self.assertEqual(small.backend, "blocked")
            for mode in ("first", "symmetric", "projected"):
                q = momenta(order)
                np.testing.assert_allclose(
                    small.tensor(q, packing=mode), reference.tensor(q, packing=mode), atol=1e-10
                )
                sites = np.arange(order) % 2
                shifts = np.zeros((order, 3), int)
                np.testing.assert_allclose(
                    small.real_space(sites, shifts, packing=mode),
                    reference.real_space(sites, shifts, packing=mode),
                    atol=1e-10,
                )
            self.assertLess(small.blocks.size, reference.blocks.size)
            for key, t in model.tensors(values):
                np.testing.assert_allclose(small.tensor(model.points[list(key)]), t, atol=1e-10)

    def test_blocked_import_and_guard(self):
        model = OrderMesh(graphene(), K, 4)
        rng = np.random.default_rng(5)
        x = rng.normal(size=model.count)
        records = dict(model.tensors(x, cache_basis=False))
        automatic = OrderInterpolator(model, x, max_elements=15000)
        self.assertEqual(automatic.backend, "blocked")
        self.assertFalse(any("basis" in vars(orbit) for orbit in model.orbits))
        via_data = OrderInterpolator.from_tensors(model, records, backend="blocked")
        np.testing.assert_allclose(automatic.blocks, via_data.blocks, atol=1e-11)
        with self.assertRaisesRegex(ValueError, "max_elements"):
            OrderInterpolator(model, x, backend="dense", max_elements=15000)
        q = momenta(4)
        v = rng.normal(size=(2, 6)) + 1j * rng.normal(size=(2, 6))
        np.testing.assert_allclose(
            automatic.contract(q, v), np.einsum("ijkl,i,j->kl", automatic.tensor(q), *v), atol=1e-10
        )
        first = next(k for k in records if k != tuple(sorted(k)))
        records[first] = records[first] + 0.1
        with self.assertRaisesRegex(ValueError, "permutation"):
            OrderInterpolator.from_tensors(model, records, backend="blocked")

    def test_low_order_chunking(self):
        m = OrderMesh(graphene(), K, 2)
        x = np.random.default_rng(0).normal(size=m.count)
        q = momenta(2)
        obj = OrderInterpolator(m, x, backend="blocked")
        expected = OrderInterpolator(m, x)
        np.testing.assert_allclose(obj.tensor(q), expected.tensor(q), atol=1e-11)
        np.testing.assert_allclose(
            obj.real_space([0, 1], [[0, 0, 0], [0, 0, 0]]),
            expected.real_space([0, 1], [[0, 0, 0], [0, 0, 0]]),
            atol=1e-11,
        )
