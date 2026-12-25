"""Graphene Γ E2g cubic pilot in the convention of Fu thesis Eq. 7.4."""
import argparse
import json
from pathlib import Path

import numpy as np

from irrephon.cubic import CubicMesh
from irrephon.cubic_design import CubicCell, CubicDesign, check_residual
from irrephon.cubic_io import read_cubic_responses, read_geometry, write_cubic_inputs
from irrephon.structure import Crystal
from irrephon.fitting import _cartesian_mismatch
from .compare_table_i import ROOT, STEP, _load

STEPS = (.02, .04, .06)
Y_STEP = .04
REFERENCE = 425.751


def primitive_design():
    source = json.loads((ROOT / "forces.json").read_text())["cells"]["p"]
    crystal = _load(source)["crystal"]
    mesh = np.eye(3, dtype=int)
    model = CubicMesh(crystal, mesh)
    if model.count != 1 or model.space_group != "P6/mmm (191)":
        raise ValueError("expected one cubic Γ coefficient in P6/mmm graphene")
    cell = CubicCell(model, mesh)
    u = np.zeros((1, *cell.shape))
    u[0, 0, 0, 0] = 1
    matrix = cell.design(u)
    return CubicDesign(cell, u, matrix, np.linalg.svd(matrix, compute_uv=False))


def fu_gamma(plan, response):
    """Project the reconstructed derivative onto the normalized E2g coordinates."""
    coefficients, residual = plan.fit(response)
    _, tensor = next(plan.cell.model.tensors(coefficients))
    # Fu x points from C1 to C2 (+y in the archived cell). Fu y is -x.
    # Supplement Table II gives (y1-y2)/sqrt(2), (-x1+x2)/sqrt(2).
    modes = np.array([[-1, 0, 0, 1, 0, 0], [0, -1, 0, 0, 1, 0]]) / np.sqrt(2)
    t = np.einsum("ijk,ai,bj,ck->abc", tensor, modes, modes, modes)
    # V3 = d (3 u0² u1 - u1³) / 6 per primitive cell.
    d = (t[0, 0, 1] + t[0, 1, 0] + t[1, 0, 0] - t[1, 1, 1]) / 4
    if not np.isclose(d.imag, 0, atol=1e-8) or not np.isclose(t[1, 1, 1], -d, atol=1e-8):
        raise ValueError("incompatible graphene partner convention")
    return float(d.real), residual


def archived_estimate(plan):
    jobs = json.loads((ROOT / "forces.json").read_text())["cells"]["p"]["jobs"]
    c = plan.cell.model.crystal
    tables = []
    for sign, key in ((1, "xp"), (-1, "xm")):
        data = np.asarray(jobs[key]["position_force"], float)
        expected = c.cartesian + sign * STEP * plan.patterns[0, 0]
        if _cartesian_mismatch(data[:, :3], expected, c.lattice) > 2e-5:
            raise ValueError(f"wrong archived {key} geometry")
        tables.append(data[:, 3:])
    # Equilibrium force is zero by site symmetry. This is a single-step estimate.
    total = tables[0] + tables[1]
    value, residual = fu_gamma(plan, total.ravel()/STEP**2)
    direct = np.sqrt(2)*(total[0, 1]-total[1, 1])/STEP**2
    np.testing.assert_allclose(value, direct, rtol=1e-8)
    return value, residual


def y_pair(plan):
    for name, sign in (("y_plus", 1), ("y_minus", -1)):
        shift = np.zeros(plan.cell.shape)
        shift[0, 0, 1] = sign * Y_STEP
        yield name, shift


def complete_inputs(plan, root):
    """Keep the two y geometries separate from the x training manifest."""
    c = plan.cell.model.crystal
    incar = (ROOT/"k_cell/xp/INCAR").read_text().replace("graphene phonon FD K", "graphene cubic Gamma")
    kpoints = json.loads((ROOT/"forces.json").read_text())["cells"]["p"]["kpoints"]
    for name, shift in y_pair(plan):
        folder = root/name
        folder.mkdir()
        frac = c.frac + np.linalg.solve(c.lattice, shift[0].T).T
        Crystal(c.lattice, c.species, frac, c.masses).write_poscar(folder/"POSCAR")
    for poscar in root.glob("*/POSCAR"):
        for filename, data in (("INCAR", incar), ("KPOINTS", kpoints)):
            with poscar.with_name(filename).open("x") as out:
                out.write(data)


def equilibrium_energy(root):
    """Last VASP free energy in eV, matching the archive's TOTEN field."""
    energy = None
    with (root/"equilibrium"/"OUTCAR").open() as stream:
        for line in stream:
            if "TOTEN" in line and "=" in line and "free" in line:
                energy = float(line.split("=")[1].split()[0])
    if energy is None or not np.isfinite(energy):
        raise ValueError("missing or invalid equilibrium TOTEN")
    return energy


def odd_stiffness(plan, root):
    """E2g stiffness from the antisymmetric C1 x response at the smallest step."""
    c = plan.cell.model.crystal
    seen = set()
    h = STEPS[0]
    odd = np.zeros((2, 3))
    for sign, suffix in ((1, "plus"), (-1, "minus")):
        shift = sign*h*plan.patterns[0]
        odd += sign*read_geometry(root, c, np.arange(2), plan.cell.shape,
                                  "h00_p000_"+suffix, shift, seen)[0]
    return (odd[1, 0]-odd[0, 0])/(2*h)


def check_y(plan, root, d):
    """Predict the full even response for the unseen y pair from the x intercept."""
    c = plan.cell.model.crystal
    seen = set()

    def read(name, shift):
        return read_geometry(root, c, np.arange(2), plan.cell.shape, name, shift, seen)[0]

    base = read("equilibrium", np.zeros(plan.cell.shape))
    measured = (sum(read(*pair) for pair in y_pair(plan)) - 2*base) / Y_STEP**2
    predicted = np.zeros_like(measured)
    predicted[:, 1] = np.array([-d, d]) / (2*np.sqrt(2))
    check_residual("y holdout", measured.ravel(), predicted.ravel(), 1)
    return np.sqrt(2)*(measured[1, 1]-measured[0, 1]), np.linalg.norm(measured-predicted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--prepare", type=Path)
    options.add_argument("--fit", type=Path)
    parser.add_argument("--weight-h4", action="store_true", help="weight step fits by h⁴")
    options.add_argument("--energy", type=Path, help="check equilibrium TOTEN before displacements")
    args = parser.parse_args()
    plan = primitive_design()
    value, residual = archived_estimate(plan)
    print(f"Archived h={STEP} Å, symmetry-zero F(0): {value:.6f} eV/Å³, residual {residual:.4g} eV/Å³")
    print(f"Fu Table I: {REFERENCE} eV/Å³, single-step difference {value/REFERENCE-1:+.2%}")
    if args.prepare:
        write_cubic_inputs(plan, args.prepare, STEPS)
        complete_inputs(plan, args.prepare)
    if args.energy or args.fit:
        energy = equilibrium_energy(args.energy or args.fit)
        print(f"Equilibrium TOTEN {energy:.8f} eV, offset from −20.18603 eV: {(energy+20.18603)*1e6:+.1f} µeV")
    if args.fit:
        result = read_cubic_responses(plan, args.fit, weight_h4=args.weight_h4)
        if not np.array_equal(result.steps, STEPS):
            raise ValueError(f"expected graphene pilot steps {STEPS}")
        print(f"Odd x stiffness at {STEPS[0]} Å: {odd_stiffness(plan, args.fit):.4f} eV/Å² (archive 111.19)")
        for h, y in zip(result.steps, result.responses, strict=True):
            print(f"h={h:g} Å: {fu_gamma(plan, y)[0]:.6f} eV/Å³")
        value, residual = fu_gamma(plan, result.intercept)
        print(f"h→0: {value:.6f} eV/Å³, difference {value/REFERENCE-1:+.2%}")
        print(f"Step fit residual {result.residual:.6g}, symmetry residual {residual:.6g} eV/Å³")
        y, error = check_y(plan, args.fit, value)
        x = fu_gamma(plan, result.responses[STEPS.index(Y_STEP)])[0]
        print(f"Equal-step y minus x: {y-x:+.6f} eV/Å³")
        print(f"Held-out y at {Y_STEP:g} Å: {y:.6f} eV/Å³, prediction residual {error:.6g} eV/Å³")


if __name__ == "__main__":
    main()
