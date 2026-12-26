"""Cross-check the nine local POSCARs against a known E2g potential."""
from pathlib import Path
import shutil
import warnings
from tempfile import TemporaryDirectory

import numpy as np

from irrephon.cubic_io import read_cubic_responses
from irrephon.realspace import outcar_header
from irrephon.structure import Crystal
from .cubic_gamma import ROOT, primitive_design, fu_gamma, check_y, odd_stiffness, equilibrium_energy


def main():
    plan = primitive_design()
    c = plan.cell.model.crystal
    truth = 400.
    with TemporaryDirectory() as temp:
        root = Path(temp)/"pilot"
        shutil.copytree(ROOT/"gamma_cubic", root, ignore=shutil.ignore_patterns("OUTCAR*"))
        files = sorted(root.glob("*/POSCAR"))
        assert len(files) == 9
        for name in ("INCAR", "KPOINTS"):
            assert len({path.with_name(name).read_bytes() for path in files}) == 1
        for path in files:
            actual = Crystal.from_poscar(path)
            delta = actual.frac-c.frac
            u = (delta-np.rint(delta)) @ c.lattice.T
            h = u[0, 0]-u[1, 0]
            # Transverse force on C1 from the E2g cubic invariant, with an
            # equilibrium offset, a harmonic term, and a fifth-order bias.
            dy = u[0, 1]-u[1, 1]
            even = truth*(h*h-dy*dy)/(4*np.sqrt(2)) + 300*h**4
            f = np.array([-55*h, -55*dy + even + .0001, 0.])
            rows = np.c_[actual.cartesian, np.stack([f, -f])]
            np.savetxt(path.with_name("OUTCAR"), rows, header=outcar_header(c.lattice) + "POSITION TOTAL-FORCE\n --------",
                       footer="Elapsed time (sec): 1", comments="", fmt=["%.5f"]*3+["%.6f"]*3)
        np.testing.assert_allclose(odd_stiffness(plan, root), 110., atol=1e-8)
        with (root/"equilibrium"/"OUTCAR").open("a") as out:
            out.write(" free  energy   TOTEN  =  -20.186028 eV\n")
        assert equilibrium_energy(root) == -20.186028
        fit = read_cubic_responses(plan, root)
        value, residual = fu_gamma(plan, fit.intercept)
        np.testing.assert_allclose(value, truth, rtol=0, atol=.01)
        assert abs(fu_gamma(plan, fit.responses[-1])[0]-truth) > 5
        y, error = check_y(plan, root, value)
        assert abs(y-truth) < .01 and error < .01
        holdout = root/"y_plus"/"OUTCAR"
        bad = np.loadtxt(holdout, skiprows=7, comments="Elapsed")
        bad[:, 4] *= -1
        np.savetxt(holdout, bad, header=outcar_header(c.lattice) + "POSITION TOTAL-FORCE\n --------", footer="Elapsed time (sec): 1", comments="")
        with np.testing.assert_raises_regex(ValueError, "y holdout relative residual"):
            check_y(plan, root, value)
        weighted = read_cubic_responses(plan, root, weight_h4=True)
        assert abs(fu_gamma(plan, weighted.intercept)[0]-truth) < .01
        damaged = root/"h01_p000_plus"/"OUTCAR"
        original = damaged.read_bytes()
        table = np.loadtxt(damaged, skiprows=7, comments="Elapsed")
        for factor in (1.2, -1., 0.):
            bad = table.copy()
            if factor == 0:
                bad[:, 4] = 0.
            else:
                bad[:, 3:] *= factor
            np.savetxt(damaged, bad, header=outcar_header(c.lattice) + "POSITION TOTAL-FORCE\n --------", footer="Elapsed time (sec): 1", comments="")
            with np.testing.assert_raises_regex(ValueError, "residual"):
                read_cubic_responses(plan, root)
        damaged.write_bytes(original)
        # A forbidden z term proportional to h² passes the step fit exactly.
        for fraction in (.05, .20):
            for j, h in enumerate(fit.steps):
                for path in root.glob(f"h{j:02d}_*/OUTCAR"):
                    bad = np.loadtxt(path, skiprows=7, comments="Elapsed")
                    bad[:, 5] = fraction*truth*h*h/(4*np.sqrt(2))
                    np.savetxt(path, bad, header=outcar_header(c.lattice) + "POSITION TOTAL-FORCE\n --------", footer="Elapsed time (sec): 1", comments="")
            if fraction < .1:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    read_cubic_responses(plan, root)
                assert any("symmetry fit relative residual" in str(w.message) for w in caught)
            else:
                with np.testing.assert_raises_regex(ValueError, "symmetry fit relative residual"):
                    read_cubic_responses(plan, root)
        print(f"Held-out y: {y:.6f} eV/Å³, prediction residual {error:.6g} eV/Å³")
        print(f"Synthetic Γ: {value:.6f} vs {truth:.3f} eV/Å³, residual {residual:.3g}")


if __name__ == "__main__":
    main()
