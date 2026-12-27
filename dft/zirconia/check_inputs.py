"""Exercise the archived HS-BID geometries with synthetic forces in a temporary copy."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from irrephon.derivatives.order import OrderMesh
from irrephon.harmonic.realspace import supercell_force_function
from irrephon.symmetry.structure import Crystal
from irrephon.symmetry.supercell import supercell_crystal
from irrephon.io.vasp import outcar_header, vasp_site_permutation
from .benchmark import compare, load, predict_holdout, zirconia


def main():
    crystal = zirconia()
    mesh = 2 * np.ones((3, 3), dtype=int) - 4 * np.eye(3, dtype=int)
    model = OrderMesh(crystal, mesh, 2)
    coefficients = np.random.default_rng(72).normal(size=model.count)
    pairs = model.pairs(coefficients)
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "synthetic"
        source = Path(__file__).parent / "hs_bid"
        shutil.copytree(source, root, ignore=shutil.ignore_patterns("OUTCAR*"))
        holdout = Path(tmp) / "holdout"
        shutil.copytree(source.with_name("ss_bid"), holdout, ignore=shutil.ignore_patterns("OUTCAR*"))
        folders = sorted(root.glob("p*/POSCAR"))
        assert len(folders) == 12
        folders.extend(sorted(holdout.glob("p*/POSCAR")))
        assert len(folders) == 14
        for path in folders:
            displaced = Crystal.from_poscar(path, masses={"Zr": 91.224, "O": 15.9994})
            cell = np.linalg.solve(crystal.lattice, displaced.lattice)
            np.testing.assert_allclose(cell, np.rint(cell), atol=1e-10)
            cell = np.rint(cell).astype(int)
            host = supercell_crystal(crystal, cell)
            order = vasp_site_permutation(host.species)
            shift = displaced.frac - host.frac[order]
            displacement = np.empty_like(shift)
            displacement[order] = (shift - np.rint(shift)) @ host.lattice.T
            np.testing.assert_allclose(np.linalg.norm(displacement, axis=1).max(), .01)
            evaluate = supercell_force_function(crystal, pairs, cell)
            forces = evaluate(displacement).reshape(-1, 3)[order]
            with path.with_name("OUTCAR").open("w") as out:
                out.write(outcar_header(host.lattice))
                print("POSITION TOTAL-FORCE (eV/Angst)\n -------------------", file=out)
                fmt = ["%.5f"] * 3 + ["%.6f"] * 3 if holdout in path.parents else "%.12f"
                np.savetxt(out, np.c_[displaced.cartesian, forces], fmt=fmt, footer="Elapsed time (sec): 1", comments="")
        plan, fit, *_ = load(root)
        assert plan.rank == 52
        assert predict_holdout(plan, fit, holdout) < 1e-3
        np.testing.assert_allclose(fit.coefficients, coefficients, atol=1e-8, rtol=0)
        print("Synthetic HS-BID relative residual", fit.relative_residual)
        tensors = dict(born=np.array([4, -2, -2])[:, None, None] * np.eye(3), dielectric=5 * np.eye(3))
        assert compare(model, pairs) < 1e-8
        tensors["born"][0, 0, 0] += .01
        tensors["dielectric"][0, 0] += .01
        assert compare(model, pairs, tensors) < 1e-6
        assert tensors["born"][0, 0, 0] == 4.01


if __name__ == "__main__":
    main()
