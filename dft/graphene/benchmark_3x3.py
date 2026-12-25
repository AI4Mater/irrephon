"""Graphene area response on 3×3×1 and direct fixed-K strain validation."""
import argparse
import json
import re
from dataclasses import replace

import numpy as np

from irrephon.cubic import CubicMesh
from irrephon.cubic_design import conditioned_design, check_residual
from irrephon.cubic_io import write_cubic_inputs, read_geometry, read_cubic_stencil
from irrephon.fitting import supercell_crystal, vasp_site_permutation
from irrephon.cubic_interpolate import CubicInterpolator
from irrephon.dynamical import dynamical_matrix, eigenvalues_to_thz
from irrephon.gruneisen import StrainResponse
from irrephon.joint import Probe, design_measurements
from .cubic_gamma import ROOT, STEPS, primitive_design
from .prepare_k_cell import SHIFTS, STEP, SUPERCELL

MESH = np.diag([3, 3, 1])
STRAINS = {"compression": .995, "tension": 1.005}
BASE = ROOT / "area_3x3"


def designs():
    crystal = primitive_design().cell.model.crystal
    model = CubicMesh(crystal, MESH)
    train = conditioned_design(model, MESH, model.orbits, extra_patterns=2)
    u = np.random.default_rng(2026).normal(size=train.cell.shape)
    u -= u.mean(axis=(0, 1))
    u /= np.linalg.norm(u, axis=-1).max()
    patterns = np.concatenate([train.patterns, u[None]])
    matrix = np.vstack([train.matrix, train.cell.design(u[None])])
    all_patterns = replace(train, patterns=patterns, matrix=matrix,
                           singular_values=np.linalg.svd(matrix, compute_uv=False))
    probes = [Probe(MESH, p) for p in patterns]
    harmonic = design_measurements(crystal, MESH, "SS-BID", probes=probes[:-1])
    if train.matrix.shape != (270, 121) or harmonic.matrix.shape != (270, 15):
        raise ValueError("unexpected graphene design dimensions")
    return train, all_patterns, harmonic


def strained(c, factor):
    return replace(c, lattice=np.diag([factor, factor, 1.]) @ c.lattice)


def prepare():
    train, stencil, harmonic = designs()
    c = train.cell.model.crystal
    print("Training condition numbers", train.condition, harmonic.condition)
    write_cubic_inputs(stencil, BASE, STEPS)
    for label, factor in STRAINS.items():
        host = supercell_crystal(strained(c, factor), SUPERCELL)
        for sign, shift in SHIFTS.items():
            folder = BASE / label / sign
            folder.mkdir(parents=True)
            coords = host.frac.copy()
            coords[0] += np.linalg.solve(host.lattice, shift)
            replace(host, frac=coords).write_poscar(folder / "POSCAR")
    settings = ROOT / "k_cubic" / "equilibrium"
    inputs = sorted(BASE.rglob("POSCAR"))
    if len(inputs) != 45:
        raise ValueError("unexpected input count")
    for pos in inputs:
        k = 58 if pos.parent.parent.name in STRAINS else 33
        incar = (settings / "INCAR").read_bytes()
        if pos.parent.name.startswith("h"):
            incar = incar.replace(b"KPAR = 16", b"KPAR = 4")
        (pos.parent / "INCAR").write_bytes(incar)
        (pos.parent / "KPOINTS").write_text(f"Gamma\n0\nGamma\n{k} {k} 1\n0 0 0\n")
    (BASE / "benchmark.json").write_text(json.dumps(dict(
        training=list(range(5)), holdout=5, linear_factors=STRAINS,
        step=STEP, shifts={s: v.tolist() for s, v in SHIFTS.items()}), indent=2)+"\n")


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
    train, stencil, harmonic = designs()
    model = train.cell.model
    c = model.crystal
    host = supercell_crystal(c, MESH)
    if json.loads((root / "manifest.json").read_text())["steps"] != list(STEPS):
        raise ValueError("unexpected amplitudes")
    even = read_cubic_stencil(stencil, root)
    y = even.intercept
    n = train.matrix.shape[0]
    x, _ = train.fit(y[:n])
    report_fit("Cubic training", y[:n], train.matrix @ x, 5)
    report_fit("Cubic holdout", y[n:], stencil.matrix[n:] @ x, 1)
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
    hfit = harmonic.fit(odd[:n].reshape(train.patterns.shape))
    report_fit("Harmonic training", odd[:n], harmonic.matrix @ hfit.coefficients, 5)
    hold = design_measurements(c, MESH, "SS-BID", probes=[Probe(MESH, stencil.patterns[-1])])
    report_fit("Harmonic holdout", odd[n:], hold.matrix @ hfit.coefficients, 1)
    result = StrainResponse(CubicInterpolator(model, x), harmonic.pairs(hfit), dimensions=2)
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
        probes.append(Probe(SUPERCELL, u))
        plus = forces(root/label, axis+"p", host, STEP*u, seen)
        minus = forces(root/label, axis+"m", host, -STEP*u, seen)
        rows.append((plus-minus)/(2*STEP))
    plan = design_measurements(c, SUPERCELL, "SS-BID", probes=probes)
    hfit = plan.fit(rows)
    report_fit(label, np.ravel(rows), plan.matrix @ hfit.coefficients, 2)
    return c, plan.pairs(hfit)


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
    parser.add_argument("action", choices=["prepare", "equilibrium", "direct", "compare"])
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "equilibrium":
        equilibrium(BASE)
    else:
        compare(BASE, action == "compare")
