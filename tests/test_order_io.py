"""Order-N VASP replay against independent analytic bond forces."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.reproduce_order import bond_model
from benchmarks.reproduce_prb import fluorite
from irrephon.derivatives.design import design_order
from irrephon.derivatives.order import OrderMesh
from irrephon.harmonic.dynamical import force_constant_matrix
from irrephon.harmonic.realspace import supercell_force_function
from irrephon.io.order import fit_order_manifest, read_order_plan, write_order_inputs
from irrephon.io.vasp import outcar_header, vasp_site_permutation
from irrephon.symmetry.supercell import supercell_crystal

from .test_order import K, graphene

STEPS = (0.01, 0.015, 0.03, 0.045)


def synthetic(root, plan, precision=13, scale_holdout=1.0, strength=1.0, curvature=0.0):
    data = json.loads((root / "manifest.json").read_text())
    m = plan.model
    bonds = np.array([[0, 0, 0], [0, -1, 0], [-1, -1, 0]])
    forces, tensor = bond_model(m.crystal, bonds, m.order)
    # Two orders below a cubic term is a constant force, which vanishes at equilibrium.
    lower = bond_model(m.crystal, bonds, m.order - 2)[0] if m.order > 3 else lambda s, u: np.zeros_like(u)
    higher, _ = bond_model(m.crystal, bonds, m.order + 2)
    eighth, _ = bond_model(m.crystal, bonds, 8)
    for rec in data["records"]:
        s = np.array(rec["cell"])
        host = supercell_crystal(m.crystal, s)
        perm = vasp_site_permutation(host.species)
        u = np.array(rec["shift"])
        f = strength * (forces(s, u) + 0.01 * lower(s, u) + 4 * higher(s, u))
        if curvature:
            f += curvature * eighth(s, u)
        if rec["role"] == "holdout":
            f *= scale_holdout
        table = np.column_stack((host.cartesian + u.reshape(-1, 3), f.reshape(-1, 3)))[perm]
        with (root / rec["id"] / "OUTCAR").open("w") as out:
            out.write(outcar_header(host.lattice))
            out.write("POSITION TOTAL-FORCE (eV/Angst)\n----\n")
            np.savetxt(out, table, fmt=["%.5f"] * 3 + [f"%.{precision}f"] * 3)
            out.write("Elapsed time (sec): 1\n")
    return strength * m.project({o.indices: tensor(o.points) for o in m.orbits})


def write_forces(folder, crystal, record, forces):
    """OUTCAR with these forces for one record of a manifest."""
    host = supercell_crystal(crystal, np.array(record["cell"]))
    order = vasp_site_permutation(host.species)
    shift = np.reshape(record["shift"], (-1, 3))
    with (folder / "OUTCAR").open("w") as out:
        out.write(outcar_header(host.lattice))
        out.write("POSITION TOTAL-FORCE (eV/Angst)\n----\n")
        np.savetxt(out, np.column_stack((host.cartesian + shift, forces.reshape(-1, 3)))[order], fmt="%.12f")
        out.write("Elapsed time (sec): 1\n")


def fake_forces(root, crystal, pairs):
    """OUTCAR files of a harmonic crystal for every record of a manifest."""
    for record in json.loads((root / "manifest.json").read_text())["records"]:
        evaluate = supercell_force_function(crystal, pairs, np.array(record["cell"]))
        write_forces(root / record["id"], crystal, record, evaluate(np.array(record["shift"])))


class OrderIOTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "inputs"

    def test_round_trip(self):
        for degree, method, mesh in [
            (3, "HS-BID", K),
            (3, "LID", K),
            (4, "HS-BID", K),
            (4, "LID", np.eye(3)),
            (5, "SS-BID", np.eye(3)),
            (6, "SS-BID", np.eye(3)),
        ]:
            plan = design_order(OrderMesh(graphene(), mesh, degree), method)
            root = self.root / f"{method}_{degree}"
            write_order_inputs(plan, root, STEPS)
            target = synthetic(root, plan, precision=16)
            result = fit_order_manifest(plan, root, STEPS, force_atol=1e-12)
            np.testing.assert_allclose(result.fit.coefficients, target, atol=1e-6)
            self.assertLess(result.holdout_relative, 1e-6)
            self.assertEqual(result.evaluations, len(list(root.glob("*/OUTCAR"))))
            self.assertEqual(len(list(root.glob("*/POSCAR"))), result.evaluations)
            self.assertLess(result.fit.evaluations, result.evaluations)
            # The undisplaced structure is computed once per supercell.
            records = json.loads((root / "manifest.json").read_text())["records"]
            still = [tuple(np.ravel(r["cell"])) for r in records if not np.any(r["shift"])]
            self.assertEqual(len(still), len(set(still)))
            if degree in (3, 5):
                self.assertTrue(still)

    def test_harmonic_measurement_with_one_step(self):
        # One signed pair per pattern is enough for phonons, without validation runs.
        crystal = graphene()
        model = OrderMesh(crystal, np.diag([3, 3, 1]), 2)
        plan = design_order(model, "HS-BID")
        data = write_order_inputs(plan, self.root, (0.01,), holdout_seed=None)
        self.assertEqual(len(data["records"]), 2 * plan.pattern_count)
        target = np.random.default_rng(4).normal(size=model.count)
        pairs = model.pairs(target)
        fake_forces(self.root, crystal, pairs)
        plan = read_order_plan(self.root)
        result = fit_order_manifest(plan, self.root, (0.01,), holdout_seed=None, select=False)
        np.testing.assert_allclose(result.fit.coefficients, target, atol=1e-7)
        self.assertIsNone(result.holdout_relative)
        # The pairs give back the fitted matrices on the mesh.
        for (_, j), block in model.tensors(target):
            np.testing.assert_allclose(force_constant_matrix(crystal, pairs, model.points[j]), block, atol=1e-10)

    def test_harmonic_residuals(self):
        crystal = fluorite()
        mesh = 2 * np.ones((3, 3), dtype=int) - 4 * np.eye(3, dtype=int)
        plan = design_order(OrderMesh(crystal, mesh, 2), "HS-BID")
        write_order_inputs(plan, self.root, (0.007,), holdout_seed=None)
        fake_forces(self.root, crystal, plan.model.pairs(np.random.default_rng(4).normal(size=plan.rank)))
        largest = json.loads((self.root / "manifest.json").read_text())["records"]
        self.assertAlmostEqual(max(np.linalg.norm(r["shift"], axis=-1).max() for r in largest), 0.007)

        def fit(**options):
            return fit_order_manifest(plan, self.root, (0.007,), holdout_seed=None, select=False, **options)

        fit()
        paths = [self.root / r["id"] / "OUTCAR" for r in largest]
        # Repeated forces in the first signed pair, one row of the table per atom.
        original = [p.read_text() for p in paths]

        def scale(*factors):
            for path, text, factor in zip(paths, original, factors):
                head, table = text.split("----\n")
                rows, foot = table.split("Elapsed")
                rows = np.array([row.split() for row in rows.strip().splitlines()], float)
                rows[:, 3:] *= factor
                body = "\n".join(" ".join(f"{x:.12f}" for x in row) for row in rows)
                path.write_text(f"{head}----\n{body}\nElapsed{foot}")

        scale(1.05, 1.05)
        with self.assertWarnsRegex(UserWarning, "residual"):
            fit()
        scale(0, 0)
        with self.assertRaisesRegex(ValueError, "cell 0 p000"):
            fit()
        fit(residual_warn=None, residual_raise=None)
        scale(1, 1)
        with self.assertRaises(FileExistsError):
            write_order_inputs(plan, self.root, (0.007,), holdout_seed=None)
        poscar = self.root / largest[0]["id"] / "POSCAR"
        poscar.write_bytes((self.root / largest[1]["id"] / "POSCAR").read_bytes())
        with self.assertRaisesRegex(ValueError, "displaced structure"):
            fit()

    def test_corruption(self):
        p = design_order(OrderMesh(graphene(), np.eye(3), 4))
        write_order_inputs(p, self.root, STEPS)
        synthetic(self.root, p, scale_holdout=1.3)
        with self.assertRaisesRegex(ValueError, "holdout"):
            fit_order_manifest(p, self.root, STEPS)
        with self.assertRaisesRegex(ValueError, "manifest"):
            fit_order_manifest(p, self.root, [0.011, *STEPS[1:]])
        a, b, *_ = self.root.glob("*/OUTCAR")
        text = a.read_text()
        second = text[text.index("POSITION") : text.index("Elapsed")]
        for bad in (
            text.replace("EDIFF is reached", "EDIFF was not reached"),
            text.replace("Elapsed time (sec)", ""),
            text.replace("Elapsed", second + "Elapsed"),
        ):
            a.write_text(bad)
            with self.assertRaisesRegex(ValueError, "unconverged"):
                fit_order_manifest(p, self.root, STEPS)
        a.write_bytes(b.read_bytes())
        with self.assertRaisesRegex(ValueError, "positions"):
            fit_order_manifest(p, self.root, STEPS)
        a.write_text("TOTAL-FORCE")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            fit_order_manifest(p, self.root, STEPS)
        a.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            fit_order_manifest(p, self.root, STEPS)

    def test_omitted_bad_step(self):
        plan = design_order(OrderMesh(graphene(), np.eye(3), 4))
        steps = [0.01, 0.014, 0.018, 0.022, 0.026]
        data = write_order_inputs(plan, self.root, steps)
        synthetic(self.root, plan)
        # Fu selection can discard this amplitude. The all-step check must still catch it.
        path = self.root / data["records"][0]["id"] / "OUTCAR"
        rows = path.read_text().splitlines()
        first = next(i for i, row in enumerate(rows) if "TOTAL-FORCE" in row) + 2
        rows[first] = " ".join(rows[first].split()[:3] + ["1", "0", "0"])
        path.write_text("\n".join(rows))
        with self.assertRaisesRegex(ValueError, "step fit"):
            fit_order_manifest(plan, self.root, steps, force_atol=1e-12)

    def test_selected_curved_tail(self):
        plan = design_order(OrderMesh(graphene(), np.eye(3), 4))
        steps = [0.01, 0.015, 0.02, 0.025, 0.03, 0.09]
        write_order_inputs(plan, self.root, steps)
        target = synthetic(self.root, plan, curvature=5e4)
        with self.assertWarnsRegex(RuntimeWarning, "excluded"):
            result = fit_order_manifest(plan, self.root, steps, force_atol=1e-10)
        self.assertGreater(max(result.excluded_residuals.values()), 0.1)
        np.testing.assert_allclose(result.fit.coefficients, target, atol=0.03)
        with self.assertRaises(ValueError):
            fit_order_manifest(plan, self.root, steps, select=False, residual_raise=0.01)

    def test_subset_reuses_manifest(self):
        plan = design_order(OrderMesh(graphene(), np.eye(3), 4))
        write_order_inputs(plan, self.root, STEPS)
        target = synthetic(self.root, plan)
        short = fit_order_manifest(
            plan, self.root, STEPS, fit_steps=STEPS[:-1], select=False, force_atol=1e-10
        )
        self.assertEqual(len(short.fit.step_responses), 3)
        np.testing.assert_allclose(short.fit.coefficients, target, atol=1e-6)
        self.assertLess(short.fit.evaluations, short.evaluations)
        for subset in ([], [0.011], [0.01, 0.01]):
            with self.assertRaisesRegex(ValueError, "fit_steps"):
                fit_order_manifest(plan, self.root, STEPS, fit_steps=subset, select=False)

    def test_displacement_limit(self):
        plan = design_order(OrderMesh(graphene(), np.eye(3), 4))
        with self.assertRaisesRegex(ValueError, "atomic displacement"):
            write_order_inputs(plan, self.root, STEPS, max_displacement=0.072)
        self.assertFalse(self.root.exists())

    def test_unresolved(self):
        p = design_order(OrderMesh(graphene(), np.eye(3), 4))
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            write_order_inputs(p, self.root, [0.01, 0.01000001, 0.03, 0.04])
        self.assertFalse(self.root.exists())
