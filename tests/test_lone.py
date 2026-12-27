"""Energy measurements of chosen derivatives and their use in a complete fit."""

import json
import tempfile
import unittest
from math import factorial
from pathlib import Path

import numpy as np

from irrephon import (
    Crystal,
    OrderMesh,
    SymmetryCoordinates,
    design_lone,
    design_order,
    fit_order_manifest,
    little_group_partners,
    read_order_plan,
    write_order_inputs,
)
from irrephon.derivatives.design import OrderCell, repeat_pattern
from irrephon.symmetry.supercell import supercell_crystal

from .test_codes import PAIR, pair_potential, rocksalt, run_lammps


def cesium_chloride():
    return Crystal(3.2 * np.eye(3), ["Au", "Zn"], [[0] * 3, [0.5] * 3], [196.97, 65.38])


def energies(model, coefficients):
    """Energy of a supercell in a potential of one order."""

    def energy(s, u):
        legs = repeat_pattern(u[None], model.order)
        return np.array(OrderCell(model, s).observable(legs, 0)[0] @ coefficients) / factorial(model.order)

    return energy


class LoneTests(unittest.TestCase):
    def named(self, crystal, mesh, order):
        model = OrderMesh(crystal, mesh, order)
        return model, SymmetryCoordinates(model, little_group_partners(model))

    def test_hybrid_repairs_the_sensitive_modes_only(self):
        """The three B2-like derivatives at (1/3, 1/3, 0) of the B2 structure, as for AuZn in PRB 107, 174302."""
        model, names = self.named(cesium_chloride(), 3 * np.eye(3, dtype=int), 2)
        point = next(d.points for d in names.derivatives if np.allclose(sorted(model.points[d.points[0]]), [0, 1 / 3, 1 / 3]))
        repeated = {}
        for i, d in enumerate(names.derivatives):
            if d.points == point:
                repeated.setdefault(d.irreps[0].lstrip("0123456789"), []).append(i)
        chosen = next(v for v in repeated.values() if len(v) == 3)
        exact = np.random.default_rng(2).normal(size=model.count)
        plan = design_lone(names, chosen)
        self.assertEqual((plan.rank, plan.derivative, len(plan.measurements)), (3, 0, 1))
        self.assertEqual(plan.measurements[0].cell.shape[0], 3)
        fit = plan.measure(energies(model, exact), (0.01, 0.02), select=False)
        np.testing.assert_allclose(fit.coefficients, names.values(exact)[chosen], atol=1e-9)
        wrong = exact + 0.3 * np.random.default_rng(3).normal(size=model.count)
        hybrid = names.values(plan.replace(wrong, fit))
        others = np.setdiff1d(np.arange(model.count), chosen)
        np.testing.assert_allclose(hybrid[chosen], names.values(exact)[chosen], atol=1e-9)
        np.testing.assert_allclose(hybrid[others], names.values(wrong)[others], atol=1e-9)

    def test_every_derivative_can_be_measured(self):
        for order, mesh in ((2, 3 * np.eye(3, dtype=int)), (3, 2 * np.eye(3, dtype=int)), (4, np.eye(3, dtype=int))):
            model, names = self.named(rocksalt(0.25), mesh, order)
            exact = np.random.default_rng(order).normal(size=model.count)
            energy = energies(model, exact)
            with self.subTest(order=order):
                everything = design_lone(names, range(names.count))
                fit = everything.measure(energy, (0.1,), select=False)
                np.testing.assert_allclose(fit.coefficients, names.values(exact), atol=1e-6)
                alone = 0
                for i in range(names.count):
                    try:
                        plan = design_lone(names, i)
                    except ValueError as error:
                        self.assertIn("select those as well", str(error))
                        continue
                    alone += 1
                    value = plan.measure(energy, (0.1,), select=False).coefficients
                    np.testing.assert_allclose(value, names.values(exact)[[i]], atol=1e-6)
                self.assertGreater(alone, 0)
                if order == 2:
                    self.assertEqual(alone, names.count)

    def test_files(self):
        crystal = rocksalt(0.25)
        model, names = self.named(crystal, 2 * np.eye(3, dtype=int), 2)
        plan = design_lone(names, [4, 1])

        def direct(s, u):
            host = supercell_crystal(crystal, s)
            return np.array(pair_potential(host.lattice, host.species, host.cartesian + u.reshape(-1, 3))[0])

        exact = plan.measure(direct, (0.03,), select=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "potential").write_text(PAIR)
            options = dict(code="lammps", template=root / "potential")
            with self.assertRaisesRegex(ValueError, "holdout"):
                write_order_inputs(plan, root / "run", (0.03,), **options)
            write_order_inputs(plan, root / "run", (0.03,), holdout_seed=None, **options)
            for record in json.loads((root / "run/manifest.json").read_text())["records"]:
                run_lammps(root / "run" / record["id"])
            saved = read_order_plan(root / "run")
            result = fit_order_manifest(saved, root / "run", (0.03,), holdout_seed=None, select=False)
        np.testing.assert_allclose(result.fit.coefficients, exact.coefficients, atol=1e-7)
        base = np.arange(1.0, model.count + 1)
        np.testing.assert_allclose(saved.replace(base, result.fit), plan.replace(base, exact), atol=1e-6)

    def test_wrong_use(self):
        model, names = self.named(rocksalt(), np.eye(3, dtype=int), 2)
        for bad in ([], [0, 0], [names.count], [-1]):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "distinct positions"):
                design_lone(names, bad)
        plan = design_order(model, "HS-BID")
        with self.assertRaisesRegex(ValueError, "nothing to replace"):
            plan.replace(np.zeros(model.count), None)


if __name__ == "__main__":
    unittest.main()
