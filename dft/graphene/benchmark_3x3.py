"""Graphene area response on 3×3×1 and direct fixed-K strain validation."""
import argparse
import json
import re
from dataclasses import replace

import numpy as np

from irrephon.harmonic.dynamical import dynamical_matrix, eigenvalues_to_thz
from irrephon.symmetry.supercell import supercell_crystal
from irrephon.io.vasp import read_geometry, vasp_site_permutation
from irrephon.anharmonic.gruneisen import StrainResponse
from irrephon.derivatives.order import OrderMesh
from irrephon.derivatives.design import OrderCell, OrderPlan
from irrephon.derivatives.interpolate import OrderInterpolator
from .cubic_gamma import ROOT, STEPS, primitive_design
from .prepare_k_cell import SHIFTS, STEP, SUPERCELL
from .stencil import Stencil, check_residual, solve

MESH = np.diag([3, 3, 1])
STRAINS = {"compression": .995, "tension": 1.005}
BASE = ROOT / "area_3x3"


def designs():
    """Archived patterns, the number of rows that train the fits, and the harmonic plan of these rows."""
    crystal = primitive_design().cell.model.crystal
    stencil = Stencil.open(BASE, OrderMesh(crystal, MESH, 3))
    harmonic = OrderPlan.from_patterns(OrderMesh(crystal, MESH, 2), [(MESH, p) for p in stencil.patterns[:-1]])
    if len(stencil.patterns) != 6 or stencil.cell.model.count != 121 or harmonic.matrix.shape != (270, 15):
        raise ValueError("unexpected graphene design dimensions")
    return stencil, 270, harmonic


def strained(c, factor):
    return replace(c, lattice=np.diag([factor, factor, 1.]) @ c.lattice)


def check_run(folder):
    out = (folder / "OUTCAR").read_text(errors="replace")
    if "EDIFF is reached" not in out or "Elapsed time (sec)" not in out:
        raise ValueError(f"{folder} incomplete or unconverged")
    return float(re.findall(r"free\s+energy\s+TOTEN\s*=\s*([-0-9.]+)", out)[-1])


def forces(root, label, host, shift, seen):
    check_run(root / label)
    return read_geometry(root, host, vasp_site_permutation(host.species),
                         shift.shape, label, shift, seen)


def equilibrium(root):
    c = primitive_design().cell.model.crystal
    host = supercell_crystal(c, MESH)
    f = forces(root, "equilibrium", host, np.zeros((9, 2, 3)), set())
    energy = check_run(root / "equilibrium") / 9
    print(f"Equilibrium per primitive cell {energy:.9f} eV, max |F| {abs(f).max():.2e} eV/Å")
    if abs(energy + 20.18603) > .001 or abs(f).max() > 1e-4:
        raise ValueError("check equilibrium against archived graphene")


def report_fit(name, measured, predicted, count):
    check_residual(name, measured, predicted, count)
    print(f"{name} {np.linalg.norm(measured-predicted)/np.linalg.norm(measured):.4%}")


def fit(root):
    equilibrium(root)
    stencil, n, harmonic = designs()
    matrix = stencil.design()
    model = stencil.cell.model
    c = model.crystal
    host = supercell_crystal(c, MESH)
    if json.loads((root / "manifest.json").read_text())["steps"] != list(STEPS):
        raise ValueError("unexpected amplitudes")
    y = replace(stencil, root=root).read()[1]
    x, _ = solve(matrix[:n], y[:n])
    report_fit("Cubic training", y[:n], matrix[:n] @ x, 5)
    report_fit("Cubic holdout", y[n:], matrix[n:] @ x, 1)
    seen = set()
    rows = []
    for j, h in enumerate(STEPS):
        responses = []
        for i, u in enumerate(stencil.patterns):
            label = f"h{j:02d}_p{i:03d}"
            plus = forces(root, label+"_plus", host, h*u, seen)
            minus = forces(root, label+"_minus", host, -h*u, seen)
            responses.append((plus-minus)/(2*h))
        rows.append(np.ravel(responses))
    basis = np.column_stack([np.ones(len(STEPS)), np.square(STEPS)])
    limits = np.linalg.lstsq(basis, rows, rcond=None)[0]
    check_residual("Odd extrapolation", np.array(rows), basis @ limits, 6)
    odd = limits[0]
    # The next lines report the residuals themselves.
    hfit = harmonic.fit(odd[:n], residual_warn=None, residual_raise=None)
    report_fit("Harmonic training", odd[:n], harmonic.matrix @ hfit.coefficients, 5)
    hold = OrderCell(harmonic.model, MESH).repeated(stencil.patterns[-1:])
    report_fit("Harmonic holdout", odd[n:], hold @ hfit.coefficients, 1)
    result = StrainResponse(OrderInterpolator(model, x), harmonic.model.pairs(hfit.coefficients), dimensions=2)
    print("Unapplied Γ correction, eV/Å² and relative", result.acoustic_correction_norm,
          result.acoustic_correction_relative)
    return result


def direct(root, label, factor):
    c = strained(primitive_design().cell.model.crystal, factor)
    host = supercell_crystal(c, SUPERCELL)
    probes, rows, seen = [], [], set()
    for axis in ("x", "z"):
        u = np.zeros((3, 2, 3))
        u[0, 0] = SHIFTS[axis+"p"]/STEP
        probes.append((SUPERCELL, u))
        plus = forces(root/label, axis+"p", host, STEP*u, seen)
        minus = forces(root/label, axis+"m", host, -STEP*u, seen)
        rows.append((plus-minus)/(2*STEP))
    plan = OrderPlan.from_patterns(OrderMesh(c, SUPERCELL, 2), probes)
    hfit = plan.fit(np.ravel(rows), residual_warn=None, residual_raise=None)
    report_fit(label, np.ravel(rows), plan.matrix @ hfit.coefficients, 2)
    return c, plan.model.pairs(hfit.coefficients)


def compare(root, predict=True):
    small, large = [direct(root, k, v) for k,v in STRAINS.items()]
    ds = 2*np.log(STRAINS["tension"]/STRAINS["compression"])
    response = fit(root) if predict else None
    for name, q, start in [("Γ", np.zeros(3), 3), ("K", np.array([1/3,1/3,0]), 0)]:
        freq = [eigenvalues_to_thz(np.linalg.eigvalsh(dynamical_matrix(c,p,q)))[start:]
                for c,p in (small, large)]
        if np.min(freq) <= 0:
            raise ValueError("unstable mode in strain comparison")
        print(name, "compressed / expanded THz", *freq)
        print(name, "direct area gamma", -np.log(freq[1]/freq[0])/ds)
        if response:
            raw = response.force_derivative(q, raw=True)
            print(name, "relative anti-Hermitian", np.linalg.norm(raw-raw.conj().T)/(2*np.linalg.norm(raw)))
            modes = response.modes(q)
            print(name, "predicted THz", modes.frequencies[start:], "area gamma", modes.gamma[start:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["equilibrium", "direct", "compare"])
    action = parser.parse_args().action
    if action == "equilibrium":
        equilibrium(BASE)
    else:
        compare(BASE, action == "compare")
