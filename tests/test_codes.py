"""LAMMPS and Quantum ESPRESSO files, replayed with an analytic pair potential.

The stand-in programs read only the input files that irrephon wrote and print
results in the frame, units and layout of the real programs.
"""

import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from irrephon import (
    OrderMesh,
    design_order,
    fit_order_manifest,
    fit_strain_energy,
    read_elastic,
    read_order_plan,
    write_elastic_inputs,
    write_order_inputs,
    write_strain_inputs,
)
from irrephon.anharmonic.elastic import deformed_crystal
from irrephon.io import lammps, qe
from irrephon.symmetry.structure import Crystal
from irrephon.symmetry.supercell import supercell_crystal

EV_PER_A3 = 160.2176634  # GPa
RCUT = 5.0
AMPLITUDE = {("Cl", "Cl"): 0.9, ("Cl", "Na"): -1.7, ("Na", "Na"): 0.6}

PAIR = "pair_style tersoff\npair_coeff * * /potentials/NaCl.tersoff Na Cl\n"
PW = """&control
  calculation = 'scf', prefix = 'salt'
  outdir = './tmp'
/
&system
  ibrav = 2, celldm(1) = 10.6, nat = 2, ntyp = 2  ! primitive cell
  ecutwfc = 40.0
/
&electrons
  conv_thr = 1.0d-11
/
ATOMIC_SPECIES
 Cl 35.45 Cl.upf
 Na 22.99 Na.upf  ! semicore
ATOMIC_POSITIONS alat
 Na 0.0 0.0 0.0
 Cl 0.5 0.5 0.5
K_POINTS automatic
 6 6 6 1 1 1
"""


def rocksalt(x=0.5):
    a = 5.6 / 2
    return Crystal(a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), ["Na", "Cl"], [[0] * 3, [x] * 3], [22.99, 35.45])


def pair_potential(lattice, species, positions):
    """Energy, forces and true stress in GPa of a smooth short-ranged pair potential."""
    n = np.ceil(RCUT * np.linalg.norm(np.linalg.inv(lattice), axis=1)).astype(int) + 1
    images = np.stack(np.meshgrid(*(np.arange(-k, k + 1) for k in n), indexing="ij"), -1).reshape(-1, 3) @ lattice.T
    energy, forces, virial = 0.0, np.zeros_like(positions), np.zeros((3, 3))
    for i, x in enumerate(positions):
        for j, y in enumerate(positions):
            r = y + images - x
            r2 = np.sum(r * r, axis=1)
            keep = (r2 > 1e-9) & (r2 < RCUT**2)
            r, t = r[keep], 1 - r2[keep] / RCUT**2
            strength = AMPLITUDE[tuple(sorted((species[i], species[j])))]
            energy += strength * np.sum(t**4) / 2
            slope = -8 * strength * t[:, None] ** 3 * r / RCUT**2  # d(pair energy)/dr
            forces[i] += slope.sum(axis=0)
            virial += r.T @ slope / 2
    return energy, forces, virial / abs(np.linalg.det(lattice)) * EV_PER_A3


def run_lammps(folder):
    lines = (folder / "structure.data").read_text().splitlines()
    n = int(lines[2].split()[0])
    box = np.diag([float(line.split()[1]) for line in lines[5:8]])
    box[0, 1], box[0, 2], box[1, 2] = tilt = [float(x) for x in lines[8].split()[:3]]
    mass = lines.index("Masses") + 2
    names = {}
    while lines[mass]:
        names[lines[mass].split()[0]] = lines[mass].split()[-1]
        mass += 1
    start = lines.index("Atoms # charge") + 2
    rows = [line.split() for line in lines[start : start + n]]
    x = np.array([r[3:6] for r in rows], float)
    energy, forces, stress = pair_potential(box, [names[r[1]] for r in rows], x)
    xy, xz, yz = tilt
    low = [min(0, xy, xz, xy + xz), min(0, yz), 0]
    high = np.diag(box) + [max(0, xy, xz, xy + xz), max(0, yz), 0]
    text = ["ITEM: TIMESTEP", "0", "ITEM: NUMBER OF ATOMS", str(n), "ITEM: BOX BOUNDS xy xz yz pp pp pp"]
    text += [f"{a:.16e} {b:.16e} {t:.16e}" for a, b, t in zip(low, high, tilt)]
    text.append("ITEM: ATOMS id type x y z fx fy fz")
    for r, a, f in zip(rows, x, forces):
        text.append(f"{r[0]} {r[1]} " + " ".join(f"{v:.16g}" for v in [*a, *f]))
    (folder / "forces.dump").write_text("\n".join(text) + "\n")
    p = -1e4 * stress
    values = [energy, p[0, 0], p[1, 1], p[2, 2], p[0, 1], p[1, 2], p[0, 2]]
    keys = re.findall(r"(\w+) \$\(", (folder / "run.lmp").read_text())
    (folder / "values.txt").write_text(
        "irrephon " + " ".join(f"{k} {v:.16g}" for k, v in zip(keys, values, strict=True)) + "\n"
    )


def run_qe(folder):
    lines = (folder / "pw.in").read_text().splitlines()
    cell = lines.index("CELL_PARAMETERS angstrom") + 1
    lattice = np.array([line.split() for line in lines[cell : cell + 3]], float).T
    start = lines.index("ATOMIC_POSITIONS crystal") + 1
    n = next(int(line.split("=")[1]) for line in lines if line.split()[:1] == ["nat"])
    rows = [line.split() for line in lines[start : start + n]]
    species = [r[0] for r in rows]
    x = np.array([r[1:4] for r in rows], float) @ lattice.T
    energy, forces, stress = pair_potential(lattice, species, x)
    unit = np.linalg.norm(lattice[:, 0])
    triple = "{:11.6f}{:11.6f}{:11.6f}"
    text = [f"     lattice parameter (alat)  = {unit / qe.BOHR:11.4f}  a.u.", f"     number of atoms/cell      = {n:12d}"]
    text += [f"               a({i + 1}) = (" + triple.format(*v) + " )  " for i, v in enumerate(lattice.T / unit)]
    for i, (k, v) in enumerate(zip(species, x / unit), 1):
        text.append(f"     {i:5d}           {k:2s}  tau({i:4d}) = (" + "{:12.7f}{:12.7f}{:12.7f}".format(*v) + "  )")
    text.append(f"!    total energy              = {energy / qe.RYDBERG:17.8f} Ry")
    text += ["     convergence has been achieved in   9 iterations", "     Forces acting on atoms (cartesian axes, Ry/au):"]
    for i, f in enumerate(forces * qe.BOHR / qe.RYDBERG, 1):
        text.append(f"     atom {i:4d} type  1   force = " + "{:14.8f}{:14.8f}{:14.8f}".format(*f))
    text.append("          total   stress  (Ry/bohr**3)                   (kbar)     P=        0.00")
    for s in -10 * stress:
        text.append("{:14.8f}{:14.8f}{:14.8f}".format(*(s / 147105.1)) + " {:13.2f}{:12.2f}{:12.2f}".format(*s))
    text.append("   JOB DONE.")
    (folder / "pw.out").write_text("\n".join(text) + "\n")


CODES = {"lammps": (PAIR, run_lammps, "forces.dump"), "qe": (PW, run_qe, "pw.out")}


class CodesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for code, (text, _, _) in CODES.items():
            (self.root / f"{code}.template").write_text(text)

    def options(self, code):
        return dict(code=code, template=self.root / f"{code}.template")

    def test_fits_equal_direct_evaluation(self):
        # Without inversion at the atoms this small mesh has cubic derivatives.
        crystal = rocksalt(0.25)
        mesh = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
        for order, derivative in ((2, 1), (3, 1), (2, 0)):
            plan = design_order(OrderMesh(crystal, mesh, order), "HS-BID", derivative=derivative)

            def direct(s, u, derivative=derivative):
                host = supercell_crystal(crystal, s)
                e, f, _ = pair_potential(host.lattice, host.species, host.cartesian + u.reshape(-1, 3))
                return f.reshape(u.shape) if derivative else np.array(e)

            exact = plan.measure(direct, (0.03,), select=False)
            # Quantum ESPRESSO prints eight decimals, in Ry or Ry/bohr.
            rounding = 1e-8 / np.sqrt(12) * qe.RYDBERG / (qe.BOHR if derivative else 1)
            for code, (_, run, _) in CODES.items():
                with self.subTest(code=code, order=order, derivative=derivative):
                    root = self.root / f"{code}{order}{derivative}"
                    write_order_inputs(plan, root, (0.03,), **self.options(code))
                    for record in json.loads((root / "manifest.json").read_text())["records"]:
                        run(root / record["id"])
                    result = fit_order_manifest(
                        read_order_plan(root), root, (0.03,), select=False, residual_raise=None, residual_warn=None
                    )
                    error = np.abs(result.fit.coefficients - exact.coefficients)
                    allowed = 1e-8 * np.abs(exact.coefficients).max()
                    if code == "qe":
                        allowed = allowed + 5 * rounding * exact.noise_gain
                    self.assertTrue((error < allowed).all(), error / allowed)

    def test_stress_and_energy_of_strained_cells(self):
        crystal = rocksalt()
        for code, (_, run, _) in CODES.items():
            for source in ("stress", "energy"):
                with self.subTest(code=code, source=source):
                    root = self.root / f"{code}_{source}"
                    strains = write_elastic_inputs(crystal, root, 2, (0.004,), source=source, **self.options(code))
                    exact = []
                    for i, strain in enumerate(strains):
                        run(root / f"e{i:03d}")
                        cell = deformed_crystal(crystal, strain)
                        e, _, s = pair_potential(cell.lattice, cell.species, cell.cartesian)
                        exact.append(s if source == "stress" else e)
                    keyword = "stresses" if source == "stress" else "energies"
                    reference = fit_strain_energy(crystal, strains, order=2, **{keyword: exact})
                    np.testing.assert_allclose(
                        read_elastic(root).elastic_constants(), reference.elastic_constants(), atol=0.3 if code == "qe" else 1e-5
                    )

    def test_wrong_results_are_refused(self):
        crystal = rocksalt()
        plan = design_order(OrderMesh(crystal, np.eye(3, dtype=int) * 2, 2), "HS-BID")
        breaks = {
            "lammps": [("forces.dump", r"(ITEM: ATOMS.*\n1 1 )\S+", r"\g<1>0.5", "positions"),
                       ("forces.dump", r"\n[^\n]*\n$", "\n", "atoms"),
                       ("forces.dump", r"(pp pp pp\n\S+ )\S+", r"\g<1>9.0", "lattice")],
            "qe": [("pw.out", "JOB DONE", "", "incomplete"),
                   ("pw.out", "convergence has been", "convergence NOT", "unconverged"),
                   ("pw.out", r"(tau\(\s*1\) = \(\s*)\S+", r"\g<1>0.3000000", "positions"),
                   ("pw.out", r"(a\(1\) = \(\s*)\S+", r"\g<1>0.900000", "lattice"),
                   ("pw.out", r"(\(alat\)  =\s+)\S+", r"\g<1>9.0000", "lattice"),
                   ("pw.out", r"(atoms/cell\s+=\s+)\d+", r"\g<1>17", "atoms"),
                   ("pw.out", r"atom    1 type", "atom    7 type", "force table")],
        }  # fmt: skip
        for code, (_, run, _) in CODES.items():
            root = self.root / code
            records = write_order_inputs(plan, root, (0.02,), holdout_seed=None, **self.options(code))["records"]
            for record in records:
                run(root / record["id"])
            fit_order_manifest(plan, root, (0.02,), holdout_seed=None, select=False)
            for name, old, new, message in breaks[code]:
                with self.subTest(code=code, message=message):
                    path = root / records[0]["id"] / name
                    good = path.read_text()
                    bad = re.sub(old, new, good, count=1)
                    self.assertNotEqual(good, bad)
                    path.write_text(bad)
                    with self.assertRaisesRegex(ValueError, message):
                        fit_order_manifest(plan, root, (0.02,), holdout_seed=None, select=False)
                    path.write_text(good)

    def test_several_runs_in_one_output_are_refused(self):
        crystal, outputs = rocksalt(), []
        strains = write_elastic_inputs(crystal, self.root / "e", 2, (0.01,), **self.options("qe"))
        for i in (0, 1):
            run_qe(self.root / f"e/e{i:03d}")
            outputs.append((self.root / f"e/e{i:03d}/pw.out").read_text())
        cell = deformed_crystal(crystal, strains[0])
        qe.read_strained(self.root / "e/e000", cell, "energy")
        for second in (outputs[1], outputs[1][:900]):
            (self.root / "e/e000/pw.out").write_text(outputs[0] + second)
            with self.assertRaisesRegex(ValueError, "several runs"):
                qe.read_strained(self.root / "e/e000", cell, "energy")

    def test_quantum_espresso_input(self):
        crystal = rocksalt()
        plan = design_order(OrderMesh(crystal, np.eye(3, dtype=int) * 2, 2), "SS-BID")
        write_order_inputs(plan, self.root / "a", (0.02,), holdout_seed=None, **self.options("qe"))
        text = next((self.root / "a").glob("*/pw.in")).read_text()
        for expected in ("ibrav = 0", "nat = 16", "ntyp = 2", "tprnfor = .true.", "ecutwfc = 40.0", "prefix = 'salt'", "3 3 3 1 1 1"):
            self.assertIn(expected, text)
        self.assertNotIn("celldm", text)
        self.assertEqual(text.count("nat ="), 1)
        write_elastic_inputs(crystal, self.root / "b", 2, (0.01,), **self.options("qe"))
        text = (self.root / "b/e001/pw.in").read_text()
        self.assertIn("calculation = 'relax'", text)
        self.assertIn("&ions", text)
        self.assertIn("6 6 6 1 1 1", text)

    def test_unfinished_relaxation_is_refused(self):
        crystal = rocksalt()
        write_elastic_inputs(crystal, self.root / "e", 2, (0.01,), **self.options("qe"))
        folder = self.root / "e/e000"
        run_qe(folder)
        qe.read_strained(folder, crystal, "stress")
        path = folder / "pw.out"
        path.write_text(path.read_text() + "     BFGS Geometry Optimization\n")
        with self.assertRaisesRegex(ValueError, "relaxation"):
            qe.read_strained(folder, crystal, "stress")

    def test_lammps_cell_is_a_rotated_copy(self):
        rng = np.random.default_rng(4)
        for _ in range(20):
            lattice = rng.normal(size=(3, 3)) * 5
            box, rotation = lammps.lammps_cell(lattice)
            self.assertTrue((np.diag(box) > 0).all())
            np.testing.assert_allclose(np.tril(box, -1), 0, atol=1e-9)
            np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rotation), 1)
            change = np.linalg.solve(lattice, rotation.T @ box)
            np.testing.assert_allclose(change, np.rint(change), atol=1e-8)
            self.assertAlmostEqual(abs(np.linalg.det(change)), 1)

    def test_templates_are_checked(self):
        crystal = rocksalt()
        plan = design_order(OrderMesh(crystal, np.eye(3, dtype=int), 2))
        cases = [
            ("lammps", "mass 1 1.0\n", "pair_style"),
            ("lammps", PAIR + "run 0\n", "command run"),
            ("qe", PW.replace("ecutwfc", "nbnd = 8, ecutwfc"), "nbnd"),
            ("qe", PW.replace(" Cl 35.45 Cl.upf\n", ""), "lacks Cl"),
            ("qe", PW.replace("automatic", "gamma"), "K_POINTS"),
            ("vasp", "ENCUT = 500", "no template"),
            ("abinit", "", "unknown code"),
        ]
        path = self.root / "t"
        for code, text, message in cases:
            path.write_text(text)
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                write_order_inputs(plan, self.root / "x", (0.01,), code=code, template=path)
            self.assertFalse((self.root / "x").exists())
        with self.assertRaisesRegex(ValueError, "template"):
            write_order_inputs(plan, self.root / "x", (0.01,), code="lammps")
        with self.assertRaisesRegex(ValueError, "VASP"):
            write_strain_inputs(crystal, np.eye(3, dtype=int), self.root / "x", polar=True, **self.options("qe"))


if __name__ == "__main__":
    unittest.main()
