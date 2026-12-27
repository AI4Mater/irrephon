"""Analytic checks independent of the order-N force-design implementation."""

import unittest
from math import ceil, factorial

import numpy as np

from benchmarks.reproduce_order import bond_model
from benchmarks.reproduce_prb import fluorite, mesh_q
from irrephon.derivatives.design import OrderPlan, design_order
from irrephon.derivatives.differences import central_difference, quadratic_tail
from irrephon.derivatives.order import OrderMesh
from irrephon.harmonic.dynamical import symmetry_adapted_basis
from irrephon.harmonic.interpolate import irreducible_mesh
from irrephon.harmonic.realspace import supercell_force_function
from irrephon.symmetry.operations import space_group_operations
from irrephon.symmetry.structure import Crystal

from .test_order import I2, K, graphene
from .test_polar import _wurtzite


def _same(a, b):
    return np.allclose(a - b, np.rint(a - b), atol=1e-7)


class DifferenceTests(unittest.TestCase):
    def test_mixed_directions_and_coalescing(self):
        seen = []

        def observe(u):
            seen.append(tuple(u))
            x, y = u
            return 3 * x * x * y + 5 * x**4

        x, y = np.eye(2)
        self.assertAlmostEqual(central_difference(observe, [x, x, y], 0.07), 6.0)
        self.assertEqual(len(seen), 6)
        seen.clear()
        self.assertAlmostEqual(central_difference(observe, [x] * 4, 0.07), 120.0)
        self.assertEqual(len(seen), 5)

    def test_component_selection(self):
        h = np.arange(1.0, 8.0) * 0.01
        data = np.array([1 + h**2, 3 - 4 * h**2]).T
        data[0, 0] += 0.1
        data[-1, 1] -= 0.2
        fit = quadratic_tail(h, data)
        np.testing.assert_allclose(fit.intercept, [1.0, 3.0], atol=1e-12)
        np.testing.assert_allclose(fit.slope, [1.0, -4.0], atol=1e-10)
        self.assertFalse(fit.selected[0, 0])
        self.assertFalse(fit.selected[-1, 1])
        with self.assertRaises(ValueError):
            quadratic_tail(h[:3], data[:3])


class ForceTests(unittest.TestCase):
    def test_quartic_tail_with_lower_and_higher_forces(self):
        from benchmarks.reproduce_order import recover

        fit = recover(4, K, "SS-BID")
        self.assertGreater(np.linalg.norm(fit.tail.slope), 0.01)
        self.assertTrue(np.all(fit.tail.selected.sum(axis=0) >= 4))

    def test_nonsymmorphic_quartic(self):
        from irrephon.derivatives.design import OrderCell
        from irrephon.symmetry.structure import diamond

        c = diamond()
        s = 2 * np.eye(3, dtype=int)
        model = OrderMesh(c, s, 4)
        force, tensor = bond_model(c, np.vstack([np.zeros(3, int), -np.eye(3, dtype=int)]), 4)
        x = model.project({o.indices: tensor(o.points) for o in model.orbits})
        cell = OrderCell(model, s)
        u = np.random.default_rng(24).normal(size=(2, 3, *cell.shape))
        expected = [central_difference(lambda v: force(s, v), directions, 0.12) for directions in u]
        np.testing.assert_allclose(cell.design(u) @ x, np.ravel(expected), atol=1e-9)
        for key, block in model.tensors(x):
            np.testing.assert_allclose(block, tensor(model.points[list(key)]), atol=1e-9)

    def test_all_methods_on_graphene(self):
        c = graphene()
        for degree in range(2, 6):
            model = OrderMesh(c, K, degree)
            force, tensor = bond_model(c, np.array([[0, 0, 0], [0, -1, 0], [-1, -1, 0]]), degree)
            x = model.project({o.indices: tensor(o.points) for o in model.orbits})
            for method in ("SS-BID", "HS-BID", "LID"):
                with self.subTest(degree=degree, method=method):
                    plan = design_order(model, method)
                    fit = plan.measure(force, [0.02, 0.03, 0.04, 0.05])
                    self.assertEqual(plan.rank, len(x))
                    np.testing.assert_allclose(fit.coefficients, x, atol=1e-8)
                    self.assertLess(fit.relative_residual, 1e-9)
                    self.assertTrue(np.all(fit.noise_gain > 0))
                    self.assertTrue(fit.evaluations > 0)

    def test_noise_and_shared_corners(self):
        model = OrderMesh(graphene(), np.eye(3), 5)
        plan = design_order(model, extra_patterns=1)

        def zero(s, u):
            return np.zeros_like(u)

        steps = [0.02, 0.04]
        fit = plan.measure(zero, steps, select=False)
        # Fourth force difference, 0, ±2h and ±4h, shared across amplitudes.
        self.assertEqual(fit.evaluations, 1 + 6 * plan.pattern_count)
        offsets = {tuple(u.ravel()) for h in steps for _, u, _ in plan.measurements[0].stencil(h)}
        jac = []
        for key in offsets:
            for j in range(6):

                def impulse(s, u, j=j, key=key):
                    return (np.eye(6)[j] * (tuple(u.ravel()) == key)).reshape(u.shape)

                trial = plan.measure(
                    impulse, steps, select=False, residual_warn=None, residual_raise=None
                )
                jac.append(trial.coefficients)
        np.testing.assert_allclose(fit.noise_gain, np.linalg.norm(jac, axis=0), rtol=1e-10)

    def test_empty_and_invalid(self):
        from irrephon.symmetry.structure import Crystal

        c = Crystal(np.eye(3), ["Si"], [[0, 0, 0]], [28.0])
        for method in ("SS-BID", "HS-BID", "LID"):
            plan = design_order(OrderMesh(c, np.eye(3), 4), method)
            self.assertEqual(plan.measure(None, [0.1], select=False).evaluations, 0)
        plan = design_order(OrderMesh(graphene(), K, 4))
        with self.assertRaises(ValueError):
            plan.measure(lambda s, v: v.ravel(), [0.1], select=False)
        with self.assertRaises(ValueError):
            plan.fit(np.ones(len(plan.matrix)))


def ordered_forces(model, x):
    """Independent dense ordered contraction for small test cells, without design rows."""
    from irrephon.symmetry.supercell import cells_in_supercell

    r = model.order - 1
    n = len(model.points)
    d = model.dim
    table = np.empty((n**r, d**r, d), complex)
    output = np.empty(n**r, int)
    for key, block in model.tensors(x):
        row = np.ravel_multi_index(key[:-1], (n,) * r)
        table[row] = block.reshape(d**r, d)
        output[row] = key[-1]
    transforms = {}

    def forces(s, u):
        k = tuple(s.ravel())
        if k not in transforms:
            cells = cells_in_supercell(s)
            inside = np.all(model.keys @ s % n == 0, axis=1)
            transforms[k] = np.exp(-2j * np.pi * model.points @ cells.T) * inside[:, None]
        phase = transforms[k]
        a = phase @ u.reshape(len(u), d) / len(u)
        weights = a
        for _ in range(r - 1):
            weights = np.einsum("ij,kl->ikjl", weights, a).reshape(len(weights) * n, -1)
        partial = np.einsum("ij,ijk->ik", weights, table)
        f = -phase[output].T @ partial / factorial(r)
        np.testing.assert_allclose(f.imag, 0.0, atol=1e-10)
        return f.real.reshape(u.shape)

    return forces


class RandomTests(unittest.TestCase):
    def test_random_recovery(self):
        from irrephon.derivatives.design import OrderCell

        for degree, mesh, method in [
            (4, K, "HS-BID"),
            (4, K, "LID"),
            (5, I2, "SS-BID"),
            (6, np.eye(3), "SS-BID"),
        ]:
            model = OrderMesh(graphene(), mesh, degree)
            rng = np.random.default_rng(702)
            x = rng.normal(size=model.count)
            plan = design_order(model, method)
            force = ordered_forces(model, x)
            fit = plan.measure(force, [0.04], select=False)
            np.testing.assert_allclose(fit.coefficients, x, atol=1e-9, rtol=0)
            cell = OrderCell(model, mesh)
            hold = rng.normal(size=(1, degree - 1, *cell.shape))
            exact = central_difference(lambda u, force=force, mesh=mesh: force(mesh, u), hold[0], 0.1)
            np.testing.assert_allclose(
                cell.design(hold) @ fit.coefficients, exact.ravel(), atol=1e-8, rtol=0
            )


class ReviewTests(unittest.TestCase):
    def test_decimal_corners(self):
        from irrephon.derivatives.differences import central_stencil

        self.assertEqual(len(list(central_stencil([[0.1], [0.2], [0.3]]))), 6)
        self.assertEqual(len(list(central_stencil([[0.1], [0.2], [0.3 + 1e-10]]))), 8)
        plan = design_order(OrderMesh(graphene(), np.eye(3), 4))

        def run(h):
            fit = plan.measure(lambda s, u: np.zeros_like(u), [h, round(3 * h, 8)], select=False)
            self.assertEqual(fit.evaluations, 6 * plan.pattern_count)
            return fit.noise_gain * h**3

        np.testing.assert_allclose(run(0.0625), run(0.07), rtol=1e-12)

    def test_lid_equivalent_geometries_and_noise(self):
        c = graphene()
        plan = design_order(OrderMesh(c, K, 4), "LID")
        force, _ = bond_model(c, np.array([[0, 0, 0], [0, -1, 0], [-1, -1, 0]]), 4)
        seen = {}
        rng = np.random.default_rng(49)

        def noisy(s, u):
            other = seen.setdefault(tuple(s.flat), [])
            self.assertFalse(any(np.max(abs(u - v)) < 1e-14 for v in other))
            other.append(u)
            return force(s, u) + rng.normal(scale=1e-7, size=u.shape)

        fit = plan.measure(noisy, [0.02, 0.04], select=False, residual_warn=None, residual_raise=None)
        self.assertEqual(fit.evaluations, sum(map(len, seen.values())))
        seen.clear()
        fit = plan.measure(noisy, [0.03], select=False, force_atol=5e-7)
        self.assertGreater(max(fit.pattern_residuals), 0.1)
        corrupted = fit.response.copy()
        corrupted[0] += 1
        with self.assertRaisesRegex(ValueError, "residual"):
            plan.fit(corrupted, response_atol=fit.response_atol)

    def test_screw_lid(self):
        from irrephon.symmetry.structure import Crystal

        from .test_phonons import _p21

        c = _p21()
        # Single screw pair also has inversion (P2_1/m).
        c = Crystal(c.lattice, c.species[:2], c.frac[:2], c.masses[:2])
        for n, count in [(3, 116), (4, 738)]:
            with self.assertWarnsRegex(RuntimeWarning, "condition number"):
                plan = design_order(OrderMesh(c, I2, n), "LID", condition_warn=1)
            self.assertEqual(plan.rank, count)
            self.assertLess(plan.condition, 100)
            x = np.random.default_rng(3).normal(size=count)
            np.testing.assert_allclose(plan.fit(plan.matrix @ x).coefficients, x, atol=1e-9)

    def test_rounding_does_not_choose_the_plan(self):
        """Linear algebra libraries round differently. The plan must be the same on every computer."""
        from unittest import mock

        from irrephon.harmonic.dynamical import symmetry_adapted_basis
        from irrephon.symmetry.structure import Crystal

        from .test_phonons import _p212121

        rng = np.random.default_rng(4)
        exact = np.linalg.eigh

        def rounded(a, *args, **kwargs):
            noise = rng.normal(size=a.shape) * 3e-16 * abs(a).max()
            return exact(a + noise + np.swapaxes(noise, -1, -2), *args, **kwargs)

        fcc = 2.83 * (1 - np.eye(3))
        nacl = Crystal(fcc, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
        model = OrderMesh(nacl, 2 * np.eye(3, dtype=int), 3)
        points = [(c, q) for c in (nacl, graphene(), _p212121()) for q in ([0, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.5])]
        plan = design_order(model, "LID")
        bases = [[b.basis for b in symmetry_adapted_basis(c, np.array(q, float))] for c, q in points]
        with mock.patch("numpy.linalg.eigh", rounded):
            for _ in range(3):
                other = design_order(OrderMesh(nacl, 2 * np.eye(3, dtype=int), 3), "LID")
                for a, b in zip(plan.measurements, other.measurements, strict=True):
                    np.testing.assert_allclose(a.directions, b.directions, atol=1e-10)
                for (c, q), expected in zip(points, bases, strict=True):
                    found = [b.basis for b in symmetry_adapted_basis(c, np.array(q, float))]
                    for a, b in zip(expected, found, strict=True):
                        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_force_weighted_intercept(self):
        plan = design_order(OrderMesh(graphene(), np.eye(3), 4))
        h = np.array([0.011, 0.024, 0.037, 0.051, 0.067])

        def zero(s, u):
            return np.zeros_like(u)

        weighted = plan.measure(zero, h, select=False, weight_by_step=True)
        base = plan.measure(zero, h, select=False)
        # Independent weighted least squares, with h^3 multiplying each row.
        design = np.column_stack([np.ones_like(h), h * h])
        expected = np.linalg.pinv(h[:, None] ** 3 * design)[0] * h**3
        np.testing.assert_allclose(weighted.tail.weights[:, 0], expected, atol=1e-12)
        self.assertLess(np.linalg.norm(weighted.noise_gain), np.linalg.norm(base.noise_gain))
        with self.assertRaises(ValueError):
            plan.measure(zero, h, weight_by_step=True)

    def test_quintic_noise_warning(self):
        c = graphene()
        plan = design_order(OrderMesh(c, I2, 5))
        force, _ = bond_model(c, np.array([[0, 0, 0], [0, -1, 0], [-1, -1, 0]]), 5)
        rng = np.random.default_rng(80)

        def noisy(s, u):
            return force(s, u) + rng.normal(scale=1e-4, size=u.shape)

        with self.assertWarnsRegex(RuntimeWarning, "poorly determined"):
            fit = plan.measure(noisy, [0.015, 0.02, 0.025, 0.03, 0.035], force_atol=2e-4)
        self.assertGreater(fit.coefficient_noise_ratio, 0.1)
        self.assertAlmostEqual(
            fit.coefficient_noise_ratio,
            np.linalg.norm(fit.noise_gain) * 2e-4 / np.linalg.norm(fit.coefficients),
        )

    def test_conditioned_trials(self):
        model = OrderMesh(graphene(), K, 4)
        candidates = [design_order(model, seed=i, trials=1) for i in range(3)]
        best = design_order(model, seed=0, trials=3)
        self.assertAlmostEqual(best.condition, min(p.condition for p in candidates))
        self.assertGreater(
            best.pattern_count, design_order(model, seed=0, trials=1, extra_patterns=0).pattern_count
        )


class HarmonicTests(unittest.TestCase):
    def test_pattern_counts_of_table_ii(self):
        # Fu et al., Table II, zirconia on the conventional cell. HS-BID needs 8, or 6 with overbundling.
        mesh = 2 * np.ones((3, 3), dtype=int) - 4 * np.eye(3, dtype=int)
        model = OrderMesh(fluorite(), mesh, 2)
        plans = [design_order(model, method) for method in ("SS-BID", "HS-BID", "HS-LID")]
        self.assertEqual([p.pattern_count for p in plans], [1, 6, 36])
        self.assertLess(plans[1].condition, 12)
        plain = design_order(model, "HS-BID", overbundle=False)
        cells = [(m.cell.shape[0], len(m.directions)) for m in plain.measurements]
        self.assertEqual(sorted(cells), [(1, 1), (2, 1), (2, 2), (4, 1), (4, 1), (4, 2)])

    def test_pattern_counts_from_irreps(self):
        """Bandi and Marianetti, PRB 107, 174302 (2023), Eq. (3) and its halving when q maps to -q."""
        conventional = 2 * np.ones((3, 3), dtype=int) - 4 * np.eye(3, dtype=int)
        for crystal, mesh, total in [
            (fluorite(), conventional, 8),
            (_wurtzite(), 2 * np.eye(3, dtype=int), 12),
            (graphene(), np.diag([6, 6, 1]), 8),
        ]:
            predicted = 0
            for q in irreducible_mesh(crystal, mesh_q(mesh)):
                images = [np.linalg.inv(op.rotation).T @ q for op in space_group_operations(crystal)]
                reversed_ = not _same(q, -q) and any(_same(k, -q) for k in images)
                needed = []
                for block in symmetry_adapted_basis(crystal, q):
                    copies = block.multiplicity
                    if np.allclose(q, 0):
                        # Uniform translations are not measured.
                        span = np.linalg.qr(block.basis.reshape(3 * crystal.n_atoms, -1))[0]
                        shift = np.tile(np.eye(3), (crystal.n_atoms, 1)) / np.sqrt(crystal.n_atoms)
                        copies -= round(np.linalg.norm(span.conj().T @ shift) ** 2 / block.dimension)
                    needed.append(ceil(copies / (block.dimension * (2 if reversed_ else 1))))
                predicted += max(needed)
            plan = design_order(OrderMesh(crystal, mesh, 2), "HS-BID", overbundle=False, trials=1)
            self.assertEqual((predicted, plan.pattern_count), (total, total))

    def test_equal_irrep_weights(self):
        """Condition numbers of the CNO basis against 50 random designs of the same size."""
        for crystal, mesh, bound in [
            (fluorite(), 4 * np.eye(3, dtype=int), 4),
            (graphene(), np.diag([6, 6, 1]), 2.5),
        ]:
            model = OrderMesh(crystal, mesh, 2)
            random = design_order(model, "HS-BID", basis="random")
            equal = design_order(model, "HS-BID", basis="CNO", trials=1)
            self.assertEqual(equal.pattern_count, random.pattern_count)
            self.assertLess(equal.condition, bound)
            self.assertLess(equal.condition, random.condition / 2)
            target = np.random.default_rng(5).normal(size=model.count)
            np.testing.assert_allclose(equal.fit(equal.matrix @ target).coefficients, target, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "order 2"):
            design_order(OrderMesh(graphene(), I2, 3), "HS-BID", basis="CNO")

    def test_low_symmetry_and_one_atom(self):
        """Forces from random springs, on crystals with few or no operations."""
        oblique = np.array([[1.0, 0.0, 0.0], [0.2, 1.3, 0.0], [0.1, 0.15, 0.8]])
        triclinic = Crystal(3 * oblique, ["A", "B"], [[0, 0, 0], [0.17, 0.31, 0.44]], [12.0, 16.0])
        x = 0.305
        sites = [[0, 0, 0], [0.5, 0.5, 0.5], [x, x, 0], [-x, -x, 0], [0.5 + x, 0.5 - x, 0.5], [0.5 - x, 0.5 + x, 0.5]]
        rutile = Crystal(np.diag([4.594, 4.594, 2.959]), ["Ti"] * 2 + ["O"] * 4, sites, [47.867] * 2 + [15.999] * 4)
        sodium = Crystal(4 * np.eye(3), ["Na"], [[0, 0, 0]], [22.99])
        for crystal, mesh, count in [
            (triclinic, np.eye(3, dtype=int), 3),
            (triclinic, 2 * np.eye(3, dtype=int), None),
            (rutile, np.diag([2, 2, 1]), 5),
            (sodium, 2 * np.eye(3, dtype=int), 3),
        ]:
            model = OrderMesh(crystal, mesh, 2)
            plan = design_order(model, "HS-BID", trials=1)
            if count:
                self.assertEqual(plan.pattern_count, count)
            for m in plan.measurements:
                np.testing.assert_allclose(np.linalg.norm(m.directions[:, 0], axis=-1).max(axis=(1, 2)), 1)
            target = np.random.default_rng(8).normal(size=model.count)
            pairs = model.pairs(target)
            fit = plan.measure(
                lambda s, u: supercell_force_function(crystal, pairs, s)(u), (0.01,), select=False
            )
            np.testing.assert_allclose(fit.coefficients, target, atol=1e-8)

    def test_many_patterns(self):
        # Trying every combination of pattern counts is hopeless for a crystal without symmetry.
        frac = np.random.default_rng(2).uniform(size=(5, 3))
        lattice = np.array([[5, 0.3, 0.2], [0, 5.4, 0.5], [0, 0, 5.9]])
        crystal = Crystal(lattice, ["Si"] * 3 + ["O"] * 2, frac, [28.0] * 3 + [16.0] * 2)
        plan = design_order(OrderMesh(crystal, 2 * np.eye(3, dtype=int), 2), "HS-BID", trials=1, basis="random")
        self.assertEqual((plan.rank, plan.pattern_count), (918, 105))

    def test_saved_patterns(self):
        model = OrderMesh(graphene(), np.diag([2, 2, 1]), 2)
        plan = design_order(model, "HS-BID")
        saved = [(m.cell.cell, u[0]) for m in plan.measurements for u in m.directions]
        again = OrderPlan.from_patterns(model, saved)
        np.testing.assert_allclose(again.matrix, plan.matrix, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "shape"):
            OrderPlan.from_patterns(model, [(np.eye(3, dtype=int), saved[-1][1][:, :1])])


if __name__ == "__main__":
    unittest.main()
