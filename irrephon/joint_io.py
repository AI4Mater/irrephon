"""Export joint measurements and read paired VASP forces in the saved geometry."""
from dataclasses import replace
import json
import warnings
from pathlib import Path

import numpy as np

from .fitting import (
    _cartesian_mismatch, _OUTCAR_TOLERANCE, _require_poscar,
    amplitude_for_displacement, reshape_supercell_forces, supercell_crystal,
    vasp_site_permutation,
)
from .joint import JointPlan, Probe, design_measurements
from .realspace import check_converged, check_lattice, read_force_table
from .structure import Crystal


def _geometries(plan, maximum):
    for i, probe in enumerate(plan.probes):
        host = supercell_crystal(plan.crystal, probe.supercell)
        step = amplitude_for_displacement(probe.pattern, maximum)
        shift = step * probe.pattern.reshape(-1, 3)
        if _cartesian_mismatch(shift, -shift, host.lattice) <= 2 * _OUTCAR_TOLERANCE:
            raise ValueError(f"probe {i} signs cannot be distinguished at OUTCAR precision")
        yield host, step, ((f"p{i:03d}_plus", shift), (f"p{i:03d}_minus", -shift))


def write_joint_manifest(plan: JointPlan, directory, maximum_displacement=0.01):
    """Create a fresh directory. The largest displacement in each pattern is in Å."""
    root = Path(directory)
    crystal = plan.crystal
    records = [dict(supercell=p.supercell.tolist(), pattern=p.pattern.tolist(),
                    host_q=None if p.host_q is None else p.host_q.tolist()) for p in plan.probes]
    data = dict(format="joint-1", lattice=crystal.lattice.tolist(), species=list(crystal.species),
                frac=crystal.frac.tolist(), masses=crystal.masses.tolist(), method=plan.method,
                mesh=plan.mesh.tolist(), maximum_displacement=float(maximum_displacement), probes=records)
    manifest = json.dumps(data, indent=2, allow_nan=False)
    geometries = list(_geometries(plan, maximum_displacement))
    root.mkdir(parents=True, exist_ok=False)
    for host, _, signs in geometries:
        for label, shift in signs:
            folder = root / label
            folder.mkdir()
            frac = host.frac + np.linalg.solve(host.lattice, shift.T).T
            Crystal(host.lattice, host.species, frac, host.masses).write_poscar(folder / "POSCAR")
    (root / "manifest.json").write_text(manifest + "\n")


def _probe(record):
    cell = np.asarray(record["supercell"])
    if (cell.shape != (3, 3) or not np.isfinite(cell).all()
            or not np.array_equal(cell, np.rint(cell)) or abs(np.linalg.det(cell)) < .5):
        raise ValueError("invalid joint probe supercell")
    q = record["host_q"]
    return Probe(cell.astype(int), np.asarray(record["pattern"], float),
                 None if q is None else np.asarray(q, float))


def read_joint_responses(directory):
    """Read differentiated responses and pair imbalance without fitting. Requires positions in every OUTCAR."""
    root = Path(directory)
    data = json.loads((root / "manifest.json").read_text())
    if data["format"] != "joint-1":
        raise ValueError("unsupported joint manifest format")
    crystal = Crystal(np.array(data["lattice"]), data["species"], np.array(data["frac"]),
                      np.array(data["masses"]))
    probes = [_probe(record) for record in data["probes"]]
    plan = design_measurements(crystal, data["mesh"], data["method"], probes=probes)
    responses = []
    ratios = []
    seen = set()
    for host, step, signs in _geometries(plan, data["maximum_displacement"]):
        order = vasp_site_permutation(host.species)
        forces = []
        for label, shift in signs:
            record = {"id": label, "poscar": f"{label}/POSCAR"}
            _require_poscar(root, record, host, shift, order)
            path = root / label / "OUTCAR"
            stat = path.stat()
            key = (stat.st_dev, stat.st_ino)
            if key in seen:
                raise ValueError(f"{label} reuses an OUTCAR")
            seen.add(key)
            positions, table = read_force_table(path, host.n_atoms)
            expected = (host.cartesian + shift)[order]
            if positions is None or _cartesian_mismatch(positions, expected, host.lattice) > _OUTCAR_TOLERANCE:
                raise ValueError(f"{label} OUTCAR positions missing or inconsistent with displacement")
            check_lattice(path, host.lattice)
            check_converged(path)
            forces.append(reshape_supercell_forces(table, host.n_atoms // crystal.n_atoms,
                                                   crystal.n_atoms, order))
        difference = forces[0] - forces[1]
        norm = np.linalg.norm(difference)
        ratios.append(float(np.linalg.norm(forces[0] + forces[1]) / norm) if norm else None)
        responses.append(difference / (2 * step))
    return plan, responses, tuple(ratios)


def fit_joint_manifest(directory, *, residual_warn=0.01, residual_raise=0.10):
    """Check the joint and individual relative residuals. None disables a limit."""
    for limit in (residual_warn, residual_raise):
        if limit is not None and (not np.isfinite(limit) or limit < 0):
            raise ValueError("residual limits must be nonnegative finite numbers or None")
    plan, responses, ratios = read_joint_responses(directory)
    fit = replace(plan.fit(responses), pair_ratios=ratios)
    if responses and fit.response_norm <= 1e-8:
        raise ValueError("no measurable joint force response")
    checks = [("global", fit.relative_residual)]
    checks.extend((f"p{i:03d}", r) for i, r in enumerate(fit.pattern_residuals))
    for limit, fatal in ((residual_raise, True), (residual_warn, False)):
        if limit is None:
            continue
        failures = [f"{label} {r:.2%}" for label, r in checks if r is not None and r > limit]
        if failures:
            message = f"joint fit relative residual above {limit:.2%}: " + ", ".join(failures)
            if fatal:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
    return plan, fit
