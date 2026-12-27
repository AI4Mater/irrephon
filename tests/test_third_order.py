"""Third-order counts, recovery from forces computed without design matrices, and an analytic bond model."""

import unittest

import numpy as np

from benchmarks.reproduce_cubic import (
    LID,
    fluorite_vectors,
    indices,
    lone_design,
    orbit_of,
    rank_check,
    real_space_count,
    zirconia,
)
from benchmarks.reproduce_prb import graphene, rocksalt
from irrephon.derivatives.design import OrderCell, design_order
from irrephon.derivatives.differences import central_difference
from irrephon.derivatives.order import OrderMesh
from irrephon.symmetry.structure import Crystal, diamond
from irrephon.symmetry.supercell import cells_in_supercell


def _direct_forces(model, tensors, target):
    """Independent contraction of expanded ordered tensors, without design matrices."""
    cells = cells_in_supercell(target.cell)
    local = target.local
    n = len(cells)
    phase = np.exp(-2j*np.pi * model.points[target.indices] @ cells.T)
    t = np.zeros((n, n, model.dim, model.dim, model.dim), complex)
    output = np.zeros((n, n), int)
    for (i, j, k), value in tensors.items():
        if i in local and j in local:
            t[local[i], local[j]] = value
            output[local[i], local[j]] = local[k]

    def force(u):
        amplitude = phase @ u.reshape(n, -1) / n
        w = np.einsum("ijabc,ia,jb->ijc", t, amplitude, amplitude, optimize=True)
        result = np.zeros_like(amplitude)
        np.add.at(result, output.ravel(), w.reshape(-1, model.dim))
        forces = -.5 * phase.T @ result
        if np.max(abs(forces.imag)) > 1e-10:
            raise AssertionError("nonreal force")
        return forces.real.reshape(target.shape)

    return force


class CountTests(unittest.TestCase):
    def test_rocksalt(self):
        model = OrderMesh(rocksalt(), 2*np.eye(3, dtype=int), 3)
        self.assertEqual(model.count, 33)
        self.assertEqual(design_order(model, "SS-BID").pattern_count, 1)

    def test_fluorite(self):
        model = zirconia()
        self.assertEqual(model.count, 2589)
        self.assertEqual(real_space_count(model.crystal, model.mesh), 2589)
        for seed in (1, 7, 123):
            self.assertEqual(rank_check(model, seed), (364, 378, 378))
        self.assertEqual(len(model.orbits), 20)
        self.assertEqual(len(model.ordered_keys()), 32**2)

    def test_triclinic(self):
        p1 = Crystal(np.array([[3, .1, .2], [0, 4, .3], [0, 0, 5]]),
                     ["Na", "Cl"], np.array([[0, 0, 0], [.21, .34, .43]]), np.ones(2))
        model = OrderMesh(p1, np.diag([3, 1, 1]), 3)
        self.assertEqual(model.count, real_space_count(p1, model.mesh))
        tensors = dict(model.tensors(np.random.default_rng(8).normal(size=model.count)))
        for key, t in tensors.items():
            negative = tuple(model.negative[i] for i in key)
            np.testing.assert_allclose(t.conj(), tensors[negative], atol=1e-10)
        # Symmetric cube of three optical coordinates.
        self.assertEqual(OrderMesh(p1, np.eye(3), 3).count, 10)

    def test_invalid_cells(self):
        with self.assertRaises(ValueError):
            OrderCell(OrderMesh(graphene(), np.eye(3), 3), np.eye(3)*2)
        with self.assertRaises(ValueError):
            OrderMesh(rocksalt(), np.diag([1, 2, 3]), 3)

    def test_rounded_symmetry(self):
        c = graphene()
        c.frac[:] = np.round(c.frac, 5)
        with self.assertWarnsRegex(UserWarning, "symprec"):
            model = OrderMesh(c, np.diag([3, 3, 1]), 3)
        self.assertEqual(model.count, 359)
        self.assertEqual(OrderMesh(c, np.diag([3, 3, 1]), 3, symprec=1e-4).count, 121)


class RecoveryTests(unittest.TestCase):
    def check(self, model, method, patterns=None, **options):
        """Fit synthetic forces that also hold constant, harmonic and fifth-order parts."""
        plan = design_order(model, method, **options)
        if patterns is not None:
            self.assertEqual(plan.pattern_count, patterns)
        x = np.random.default_rng(7).normal(size=model.count)
        tensors = dict(model.tensors(x))
        cubic = {tuple(m.cell.cell.ravel()): _direct_forces(model, tensors, m.cell) for m in plan.measurements}

        def forces(cell, u):
            return cubic[tuple(cell.ravel())](u) + 2*u + 30*u**4 + .001

        fit = plan.measure(forces, (.01, .02, .03), select=False)
        np.testing.assert_allclose(fit.coefficients, x, atol=1e-7, rtol=0)
        return plan, fit

    def test_zirconia_full_supercell(self):
        self.check(zirconia(), "SS-BID", 10)

    def test_zirconia_small_supercells(self):
        plan, fit = self.check(zirconia(), "HS-BID", 55, trials=3)
        self.assertEqual(len(plan.measurements), 14)
        # A damaged pattern is named.
        damaged = fit.response.copy()
        start = sum(len(m.matrix) for m in plan.measurements[:4])
        damaged[start:start + int(np.prod(plan.measurements[4].cell.shape))] *= 1.5
        with self.assertRaisesRegex(ValueError, "cell 4 p000"):
            plan.fit(damaged)

    def test_wurtzite(self):
        from .test_phonons import _wurtzite

        self.check(OrderMesh(_wurtzite(), np.diag([1, 1, 2]), 3), "HS-BID")

    def test_zirconia_single_triplets(self):
        model = zirconia()
        x = np.random.default_rng(7).normal(size=model.count)
        tensors = dict(model.tensors(x))
        total = 0
        for name, _, _ in LID:
            key = indices(model, name)
            plan = lone_design(model, key, fluorite_vectors)
            total += len(plan.directions)
            force = _direct_forces(model, tensors, plan.cell)
            measured = plan.select(np.array([central_difference(force, pair, .01) for pair in plan.directions]))
            recovered, _, rank, _ = np.linalg.lstsq(plan.matrix, measured.ravel(), rcond=1e-10)
            expected = x[model.slices[orbit_of(model, key).indices]]
            self.assertEqual(rank, len(expected))
            np.testing.assert_allclose(recovered, expected, atol=1e-8, rtol=0, err_msg=name)
        self.assertEqual(total, 850)

    def test_extra_pattern_reduces_noise(self):
        from dft.zirconia.noise import noise_errors, validation_matrix

        model = OrderMesh(graphene(), np.diag([3, 3, 1]), 3)
        probe = validation_matrix(model)
        plain, extra = (noise_errors(design_order(model, "HS-BID", extra_patterns=n, condition_warn=None), probe)
                        for n in (0, 1))
        self.assertTrue(np.all(extra < plain / 3))

    def test_extra_patterns_extend_the_plan(self):
        model = OrderMesh(graphene(), np.eye(3), 3)
        base, more = (design_order(model, "SS-BID", extra_patterns=n) for n in (0, 2))
        self.assertEqual(more.pattern_count, 3)
        np.testing.assert_allclose(more.measurements[0].directions[:1], base.measurements[0].directions)

    def test_diamond_bonds(self):
        """Analytic forces from a cubic NN stretch on the two diamond sublattices."""
        crystal = diamond()
        model = OrderMesh(crystal, 2*np.eye(3, dtype=int), 3)
        plan = design_order(model, "SS-BID")
        cells = cells_in_supercell(model.mesh)
        lookup = {tuple(v): i for i, v in enumerate(cells)}
        bonds = np.vstack([np.zeros(3, int), -np.eye(3, dtype=int)])
        axes = (bonds + crystal.frac[1]) @ crystal.lattice.T
        axes /= np.linalg.norm(axes, axis=1)[:, None]

        def forces(_, u):
            f = np.zeros_like(u)
            for i, r in enumerate(cells):
                for offset, axis in zip(bonds, axes):
                    j = lookup[tuple((r+offset) % 2)]
                    stretch = (u[j, 1]-u[i, 0]) @ axis
                    pull = axis * (2*stretch + .5*stretch**2)
                    f[i, 0] += pull
                    f[j, 1] -= pull
            return f + .007

        fit = plan.measure(forces, [.005], select=False)
        x = fit.coefficients
        self.assertLess(fit.residual, 1e-8)
        self.assertGreater(np.linalg.norm(x), .1)
        test = design_order(model, "SS-BID", seed=88)
        np.testing.assert_allclose(test.matrix @ x, test.measure(forces, [.01], select=False).response, atol=1e-8)
        # The bond vectors give the Fourier tensor itself, including sign and factorial.
        for key, tensor in model.tensors(x):
            legs = []
            for i in key:
                phase = np.exp(2j*np.pi*bonds @ model.points[i])
                legs.append(np.hstack([-axes, phase[:, None]*axes]))
            expected = np.einsum("ia,ib,ic->abc", *legs)
            np.testing.assert_allclose(tensor, expected, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
