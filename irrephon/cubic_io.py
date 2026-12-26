"""Write one cubic design per directory and check its signed static force files."""
import json
from pathlib import Path

import numpy as np

from .cubic_design import step_grid, check_residual
from .fitting import (_OUTCAR_TOLERANCE, _cartesian_mismatch, _require_poscar,
                      reshape_supercell_forces, supercell_crystal, vasp_site_permutation)
from .realspace import check_converged, check_lattice, read_force_table
from .structure import Crystal


def _metadata(plan, steps):
    model = plan.cell.model
    crystal = model.crystal
    return dict(format="cubic-1", steps=step_grid(steps).tolist(), mesh=model.mesh.tolist(),
                cell=plan.cell.cell.tolist(), space_group=model.space_group, symprec=model.symprec,
                count=model.count, lattice=crystal.lattice.tolist(), frac=crystal.frac.tolist(),
                species=list(crystal.species), masses=crystal.masses.tolist(),
                patterns=plan.patterns.tolist(), output=None if plan.output is None else int(plan.output),
                second=None if plan.second is None else plan.second.tolist())


def _records(plan, steps):
    """Same order as CubicDesign.extrapolate, checked on callback replay."""
    if plan.second is None and len(plan.patterns):
        yield "equilibrium", np.zeros(plan.cell.shape)
    for j, h in enumerate(steps):
        for i, u in enumerate(plan.patterns):
            name = f"h{j:02d}_p{i:03d}"
            if plan.second is None:
                yield name + "_plus", h*u
                yield name + "_minus", -h*u
            else:
                for a, first in ((-1, "m"), (1, "p")):
                    for b, second in ((-1, "m"), (1, "p")):
                        yield f"{name}_{first}{second}", h*(a*u+b*plan.second[i])


def _checked_records(plan, steps, host):
    """Return one canonical label per request, preserving stencil order."""
    records = []
    unique = {}
    for name, shift in _records(plan, steps):
        key = tuple(shift.ravel())
        label = unique.setdefault(key, name if np.any(shift) else "equilibrium")
        records.append((label, shift))

    # Compare only distinct displacements, including periodic images.
    if unique:
        names = list(unique.values())
        frac = np.array(list(unique)).reshape(len(names), -1, 3) @ np.linalg.inv(host.lattice.T)
        for i in range(1, len(names)):
            delta = frac[:i] - frac[i]
            cart = (delta - np.rint(delta)) @ host.lattice.T
            distance = np.linalg.norm(cart, axis=-1).max(axis=1)
            for j in np.flatnonzero(distance <= 2*_OUTCAR_TOLERANCE):
                raise ValueError(f"{names[i]} and {names[j]} indistinguishable at OUTCAR precision")
    return records


def write_cubic_inputs(plan, directory, steps):
    """Write all stencil geometries, including F(0) once for repeated probes."""
    root = Path(directory)
    data = _metadata(plan, steps)
    model = plan.cell.model
    host = supercell_crystal(model.crystal, plan.cell.cell)
    print(f"{model.space_group}, {model.count} cubic coefficients on mesh, "
          f"{plan.matrix.shape[1]} in design, {len(plan.patterns)} patterns")
    encoded = json.dumps(data, indent=2, allow_nan=False)
    steps = data["steps"]
    records = _checked_records(plan, steps, host)
    root.mkdir(parents=True, exist_ok=False)
    for name, shift in dict(records).items():
        folder = root / name
        folder.mkdir()
        frac = host.frac + np.linalg.solve(host.lattice, shift.reshape(-1, 3).T).T
        Crystal(host.lattice, host.species, frac, host.masses).write_poscar(folder / "POSCAR")
    (root / "manifest.json").write_text(encoded + "\n")


def read_geometry(root, host, order, shape, label, shift, seen):
    """Read one static force table in cell-major order for an expected displacement."""
    record = dict(id=label, poscar=f"{label}/POSCAR")
    _require_poscar(root, record, host, shift, order)
    path = root / label / "OUTCAR"
    stat = path.stat()
    key = (stat.st_dev, stat.st_ino)
    if key in seen:
        raise ValueError(f"{label}: reused OUTCAR")
    seen.add(key)
    positions, table = read_force_table(path, host.n_atoms)
    target = (host.cartesian + shift.reshape(-1, 3))[order]
    if positions is None or _cartesian_mismatch(positions, target, host.lattice) > _OUTCAR_TOLERANCE:
        raise ValueError(f"{label}: OUTCAR positions missing or inconsistent")
    check_lattice(path, host.lattice)
    check_converged(path)
    return reshape_supercell_forces(table, shape[0], shape[1], order)


def read_cubic_stencil(plan, directory, *, residual_warn=.01, residual_raise=.10, weight_h4=False):
    """Check the expected design, POSCARs and final OUTCAR positions, then extrapolate."""
    root = Path(directory)
    data = json.loads((root / "manifest.json").read_text())
    steps = data["steps"]
    if data != _metadata(plan, steps):
        raise ValueError("cubic manifest does not match the expected design")
    crystal = plan.cell.model.crystal
    host = supercell_crystal(crystal, plan.cell.cell)
    order = vasp_site_permutation(host.species)
    records = iter(_checked_records(plan, steps, host))
    seen = set()
    cache = {}

    def read(shift):
        label, expected = next(records)
        if not np.array_equal(shift, expected):
            raise ValueError(f"{label}: force request differs from the expected stencil")
        if label not in cache:
            cache[label] = read_geometry(root, host, order, plan.cell.shape, label, shift, seen)
        return cache[label]

    result = plan.extrapolate(read, steps, weight_h4=weight_h4)
    if next(records, None) is not None:
        raise ValueError("incomplete cubic stencil")
    expected = result.intercept + result.steps[:, None]**2 * result.slope
    check_residual("step fit", result.responses, expected, len(plan.patterns), residual_warn, residual_raise)
    return result


def read_cubic_responses(plan, directory, *, residual_warn=.01, residual_raise=.10, weight_h4=False):
    """Read a training stencil and validate the symmetry fit when self-contained."""
    result = read_cubic_stencil(plan, directory, residual_warn=residual_warn,
                                residual_raise=residual_raise, weight_h4=weight_h4)
    # A partial hierarchical design omits smaller-cell contributions. Its
    # symmetry residual is meaningful only after subtraction in fit_hierarchy.
    if plan.matrix.shape[1] == plan.cell.model.count or plan.output is not None:
        if len(plan.patterns) and np.linalg.norm(result.intercept) <= 1e-10:
            raise ValueError("no measurable cubic response")
        x, _ = plan.fit(result.intercept)
        check_residual("symmetry fit", result.intercept, plan.matrix @ x, len(plan.patterns),
                       residual_warn, residual_raise)
    return result
