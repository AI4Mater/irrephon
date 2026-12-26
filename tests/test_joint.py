"""End-to-end checks for the harmonic measurement workflows."""
import numpy as np

from irrephon.fitting import supercell_force_function
from irrephon.interpolate import expand_mesh, pairs_from_mesh
from irrephon.realspace import outcar_header
from benchmarks.reproduce_prb import fluorite
from irrephon.structure import diamond


def _reference(plan):
    rng = np.random.default_rng(72)
    values = rng.normal(size=plan.matrix.shape[1])
    points, blocks = expand_mesh(plan.crystal, plan.points, plan.reconstruct(values), plan.mesh)
    return values, pairs_from_mesh(plan.crystal, plan.mesh, blocks, points)


def test_joint_table_ii_recovery():
    from irrephon.joint import design_measurements

    crystal = fluorite()
    mesh = 2 * np.ones((3, 3), dtype=int) - 4 * np.eye(3, dtype=int)
    for method, count in [('SS-BID', 1), ('HS-BID', 6), ('HS-LID', 36)]:
        plan = design_measurements(crystal, mesh, method)
        assert len(plan.probes) == count
        assert plan.rank == plan.matrix.shape[1] == 52
        if method == 'SS-BID':
            assert plan.matrix.shape == (288, 52)
        values, pairs = _reference(plan)
        forces = [supercell_force_function(crystal, pairs, p.supercell)(p.pattern) for p in plan.probes]
        fit = plan.fit(forces)
        assert np.max(abs(fit.coefficients - values)) < 1e-8
        assert fit.residual < 1e-8


def test_joint_diamond():
    from irrephon.joint import design_measurements

    plan = design_measurements(diamond(), 2 * np.eye(3, dtype=int), 'SS-BID')
    with np.testing.assert_raises_regex(ValueError, "outside"):
        design_measurements(plan.crystal, np.eye(3, dtype=int), probes=plan.probes)
    values, pairs = _reference(plan)
    forces = [supercell_force_function(plan.crystal, pairs, p.supercell)(p.pattern) for p in plan.probes]
    np.testing.assert_allclose(plan.fit(forces).coefficients, values, atol=1e-8)


def test_joint_manifest():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from irrephon.joint import design_measurements
    from irrephon.joint_io import write_joint_manifest, fit_joint_manifest
    from irrephon.fitting import supercell_crystal, vasp_site_permutation
    from irrephon.structure import Crystal

    crystal = fluorite()
    mesh = 2 * np.ones((3, 3), dtype=int) - 4 * np.eye(3, dtype=int)
    plan = design_measurements(crystal, mesh)
    values, pairs = _reference(plan)
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        write_joint_manifest(plan, root, maximum_displacement=0.007)
        for i, p in enumerate(plan.probes):
            host = supercell_crystal(crystal, p.supercell)
            order = vasp_site_permutation(host.species)
            evaluate = supercell_force_function(crystal, pairs, p.supercell)
            for sign in ("plus", "minus"):
                folder = root / f"p{i:03d}_{sign}"
                displaced = Crystal.from_poscar(folder / "POSCAR", masses={"Zr": 91., "O": 16.})
                shift = displaced.frac - host.frac[order]
                shift -= np.rint(shift)
                pattern = np.empty_like(p.pattern)
                pattern.reshape(-1, 3)[order] = shift @ host.lattice.T
                assert abs(np.max(np.linalg.norm(pattern, axis=2)) - .007) < 1e-10
                forces = evaluate(pattern).reshape(-1, 3)[order]
                with (folder / "OUTCAR").open("w") as out:
                    out.write(outcar_header(host.lattice))
                    print(" POSITION TOTAL-FORCE (eV/Angst)\n -------------------", file=out)
                    np.savetxt(out, np.c_[displaced.cartesian, forces], fmt="%.12f", footer="Elapsed time (sec): 1", comments="")
        saved, fit = fit_joint_manifest(root)
        np.testing.assert_allclose(fit.coefficients, values, atol=1e-8)
        assert fit.relative_residual < 1e-8 and saved.pairs(fit)
        paths = [root / f"p000_{sign}/OUTCAR" for sign in ("plus", "minus")]
        tables = [np.loadtxt(path, skiprows=7, comments="Elapsed") for path in paths]

        text = paths[0].read_text()
        paths[0].write_text(text.replace("EDIFF is reached", "EDIFF was not reached"))
        with np.testing.assert_raises_regex(ValueError, "unconverged"):
            fit_joint_manifest(root)
        paths[0].write_text(text)

        cell = outcar_header(supercell_crystal(crystal, plan.probes[0].supercell).lattice)

        def scale_pair(a, b):
            for path, table, factor in zip(paths, tables, (a, b)):
                changed = table.copy()
                changed[:, 3:] *= factor
                np.savetxt(path, changed, header=cell + "POSITION TOTAL-FORCE\n ----------", footer="Elapsed time (sec): 1", comments="")

        scale_pair(1.05, 1.05)
        with np.testing.assert_warns(UserWarning):
            _, noisy = fit_joint_manifest(root)
        assert noisy.pattern_residuals[0] > .01
        scale_pair(0.5, 1)
        with np.testing.assert_raises_regex(ValueError, "p000"):
            fit_joint_manifest(root)
        _, diagnostic = fit_joint_manifest(root, residual_warn=None, residual_raise=None)
        np.testing.assert_allclose(diagnostic.pair_ratios[0], 1/3, atol=1e-8)
        scale_pair(0, 0)
        with np.testing.assert_raises_regex(ValueError, "p000"):
            fit_joint_manifest(root)
        scale_pair(1, 1)
        with np.testing.assert_raises(FileExistsError):
            write_joint_manifest(plan, root)
        (root / "p000_plus/OUTCAR").write_bytes((root / "p000_minus/OUTCAR").read_bytes())
        with np.testing.assert_raises_regex(ValueError, "positions"):
            fit_joint_manifest(root)
