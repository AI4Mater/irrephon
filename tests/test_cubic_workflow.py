"""Regression tests for cubic measurement and fitting."""
import unittest
import numpy as np

from irrephon.cubic import CubicMesh
from irrephon.cubic_design import CubicDesign, bundled_design, hierarchical_designs, fit_hierarchy
from irrephon.realspace import outcar_header
from benchmarks.reproduce_prb import graphene
from .test_cubic import _direct_forces


class Workflow(unittest.TestCase):
    def test_mixed_hierarchy(self):
        from .test_phonons import _wurtzite

        model = CubicMesh(_wurtzite(), np.diag([1, 1, 2]))
        plans = hierarchical_designs(model)
        first, group = plans[-1]
        rng = np.random.default_rng(342)
        second = rng.normal(size=first.patterns.shape)
        matrix = first.cell.design(first.patterns, group, second=second)
        sv = np.linalg.svd(matrix, compute_uv=False)
        self.assertGreater(sv[-1], 1e-9)
        plans[-1] = CubicDesign(first.cell, first.patterns, matrix, sv, second), group
        truth = rng.normal(size=model.count)
        tensors = dict(model.tensors(truth))
        ys = [p.measure(_direct_forces(model, tensors, p.cell), .04) for p, _ in plans]
        from irrephon.cubic_design import fit_joint
        joint, _ = fit_joint(model, plans, ys)
        np.testing.assert_allclose(joint, truth, atol=1e-9, rtol=0)
        with self.assertRaisesRegex(ValueError, "rank"):
            fit_joint(model, plans[:1], ys[:1])
        x, residuals = fit_hierarchy(model, plans, ys)
        np.testing.assert_allclose(x, truth, atol=1e-9, rtol=0)
        self.assertLess(max(residuals), 1e-9)

    def test_rounded_symmetry(self):
        c = graphene()
        c.frac[:] = np.round(c.frac, 5)
        with self.assertWarnsRegex(UserWarning, "symprec"):
            model = CubicMesh(c, np.diag([3, 3, 1]))
        self.assertEqual(model.count, 359)
        corrected = CubicMesh(c, np.diag([3, 3, 1]), symprec=1e-4)
        self.assertEqual(corrected.count, 121)

    def test_extra_patterns(self):
        model = CubicMesh(graphene(), np.eye(3))
        base = bundled_design(model)
        more = bundled_design(model, extra_patterns=2)
        self.assertEqual(len(more.patterns), 3)
        np.testing.assert_allclose(more.patterns[:1], base.patterns)
        self.assertLess(more.noise_amplification, base.noise_amplification)
        with self.assertRaises(ValueError):
            bundled_design(model, extra_patterns=-1)

    def test_extrapolation(self):
        model = CubicMesh(graphene(), np.eye(3))
        plan = bundled_design(model, extra_patterns=1)
        calls = []

        def forces(u):
            calls.append(u)
            return .031 + u + 5*u**2 + 20*u**4

        result = plan.extrapolate(forces, (.06, .02, .04))
        self.assertEqual(len(calls), 13)
        np.testing.assert_allclose(result.intercept, (10*plan.patterns**2).ravel(), atol=1e-10)
        np.testing.assert_allclose(result.slope, (40*plan.patterns**4).ravel(), atol=1e-8)
        self.assertLess(result.residual, 1e-10)
        for bad in [(.01,), (.01, .01), (.02, np.nan), (.01, 0)]:
            with self.assertRaises(ValueError):
                plan.extrapolate(forces, bad)

    def test_weighted_extrapolation(self):
        plan = bundled_design(CubicMesh(graphene(), np.eye(3)))
        result = plan.extrapolate(lambda u: u**2 + 100*u**6, (.02, .04, .06), weight_h4=True)
        # Fitting undivided force differences to h² and h⁴ gives the same intercept.
        h = result.steps
        expected = np.linalg.lstsq(np.column_stack([h**2, h**4]),
                                   h[:, None]**2 * result.responses, rcond=None)[0]
        np.testing.assert_allclose(result.intercept, expected[0], atol=1e-12, rtol=0)

    def test_augmented_zirconia(self):
        from dft.zirconia.cubic_noise import noise_plans, zirconia, validation_probe, fit_validated

        model = zirconia()
        plans = noise_plans(model)
        self.assertEqual(sum(len(d.patterns) for d, _ in plans), 59)
        self.assertEqual(model.count, 2589)
        x = np.random.default_rng(17).normal(size=model.count)
        tensors = dict(model.tensors(x))
        responses = []
        for design, _ in plans:
            force = _direct_forces(model, tensors, design.cell)
            data = design.extrapolate(lambda u: force(u)+2*u+30*u**4+.001, (.02, .04, .06))
            responses.append(data.intercept)
        probe = validation_probe(model)
        holdout = probe.measure(_direct_forces(model, tensors, probe.cell), .04)
        recovered, residuals = fit_validated(model, plans, responses, holdout)
        with self.assertRaisesRegex(ValueError, "holdout"):
            fit_validated(model, plans, responses, holdout*1.05)
        rng = np.random.default_rng(84)
        noisy = [r + .001*np.sqrt(np.mean(r**2))*rng.normal(size=r.shape) for r in responses]
        joint, _ = fit_validated(model, plans, noisy, holdout)
        seq, _ = fit_hierarchy(model, plans, noisy, residual_warn=None, residual_raise=None)
        self.assertLess(np.linalg.norm(joint-x), np.linalg.norm(seq-x))
        self.assertLess(np.linalg.norm(probe.matrix @ joint-holdout),
                        np.linalg.norm(probe.matrix @ seq-holdout))
        damaged = [r.copy() for r in responses]
        i = max(j for j, (d, _) in enumerate(plans) if np.prod(d.cell.shape) == 144)
        damaged[i][:144] *= 1.2
        with self.assertWarnsRegex(UserWarning, f"cell {i} .*p000"):
            with self.assertRaisesRegex(ValueError, "holdout"):
                fit_validated(model, plans, damaged, holdout)
        np.testing.assert_allclose(recovered, x, atol=1e-9, rtol=0)
        self.assertLess(max(residuals), 1e-9)

    def test_indistinguishable_corners(self):
        from dataclasses import replace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from irrephon.cubic_io import write_cubic_inputs

        plan = bundled_design(CubicMesh(graphene(), np.eye(3)))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"mixed"
            for factor in (1.00000001, 1.0001):
                mixed = replace(plan, second=plan.patterns*factor)
                with self.assertRaisesRegex(ValueError, "indistinguishable"):
                    write_cubic_inputs(mixed, root, (.02, .04, .06))
                self.assertFalse(root.exists())

    def test_shared_lid_equilibrium(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from irrephon.cubic_design import lone_design
        from irrephon.cubic_io import write_cubic_inputs, read_cubic_responses
        from irrephon.fitting import supercell_crystal, vasp_site_permutation
        from benchmarks.reproduce_cubic import zirconia, indices, fluorite_vectors
        from irrephon.structure import Crystal

        model = zirconia()
        for label, shared in (("G L L", 6), ("G -A A", 9)):
            key = indices(model, label)
            plan = lone_design(model, key, fluorite_vectors)
            host = supercell_crystal(model.crystal, plan.cell.cell)
            order = vasp_site_permutation(host.species)
            x = np.random.default_rng(13).normal(size=model.count)
            force = _direct_forces(model, dict(model.tensors(x)), plan.cell)
            with TemporaryDirectory() as tmp:
                root = Path(tmp)/"mixed"
                write_cubic_inputs(plan, root, (.02, .04))
                files = list(root.glob("*/POSCAR"))
                self.assertEqual(len(files), 8*len(plan.patterns)-4*shared+1)
                self.assertTrue((root/"equilibrium"/"POSCAR").exists())
                for path in files:
                    actual = Crystal.from_poscar(path)
                    delta = actual.frac-host.frac[order]
                    u = np.empty(plan.cell.shape)
                    u.reshape(-1, 3)[order] = (delta-np.rint(delta)) @ host.lattice.T
                    f = (force(u)+u+.01).reshape(-1, 3)[order]
                    np.savetxt(path.with_name("OUTCAR"), np.c_[actual.cartesian, f],
                               header=outcar_header(actual.lattice) + "POSITION TOTAL-FORCE\n --------", footer="Elapsed time (sec): 1", comments="")
                data = read_cubic_responses(plan, root)
                target = x[model.slices[model.lookup[key].indices]]
                np.testing.assert_allclose(plan.fit(data.intercept)[0], target, atol=1e-8, rtol=0)

    def test_cubic_outcars(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from irrephon.cubic_io import write_cubic_inputs, read_cubic_responses
        from irrephon.structure import Crystal
        from irrephon.fitting import supercell_crystal, vasp_site_permutation
        from benchmarks.reproduce_prb import rocksalt

        model = CubicMesh(rocksalt(), 2*np.eye(3))
        plan = bundled_design(model)
        x = np.random.default_rng(3).normal(size=model.count)
        force = _direct_forces(model, dict(model.tensors(x)), plan.cell)
        host = supercell_crystal(model.crystal, model.mesh)
        order = vasp_site_permutation(host.species)
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "probe"
            write_cubic_inputs(plan, root, (.02, .04, .06))
            files = sorted(root.glob("*/POSCAR"))
            self.assertEqual(len(files), 7)
            for poscar in files:
                actual = Crystal.from_poscar(poscar)
                delta = actual.frac-host.frac[order]
                u = np.empty(plan.cell.shape)
                u.reshape(-1, 3)[order] = (delta-np.rint(delta)) @ host.lattice.T
                result = (force(u) + 2*u + 100*u**4 + .004).reshape(-1, 3)[order]
                np.savetxt(poscar.with_name("OUTCAR"), np.c_[actual.cartesian, result],
                           header=outcar_header(actual.lattice) + "POSITION TOTAL-FORCE\n --------", footer="Elapsed time (sec): 1", comments="")
            data = read_cubic_responses(plan, root)
            np.testing.assert_allclose(plan.fit(data.intercept)[0], x, atol=1e-8)
            with self.assertRaises(FileExistsError):
                write_cubic_inputs(plan, root, (.02, .04, .06))
            outcar = files[1].with_name("OUTCAR")
            text = outcar.read_text()
            for old in ("EDIFF is reached", "Elapsed time (sec)"):
                outcar.write_text(text.replace(old, "EDIFF was not reached"))
                with self.assertRaisesRegex(ValueError, "unconverged"):
                    read_cubic_responses(plan, root)
            # The last ionic step decides.
            outcar.write_text(text.replace("POSITION", "Iteration      2(   1)\nPOSITION"))
            with self.assertRaisesRegex(ValueError, "unconverged"):
                read_cubic_responses(plan, root)
            outcar.write_text(text)
            files[1].with_name("OUTCAR").write_bytes(files[2].with_name("OUTCAR").read_bytes())
            with self.assertRaisesRegex(ValueError, "positions"):
                read_cubic_responses(plan, root)


if __name__ == "__main__":
    unittest.main()
