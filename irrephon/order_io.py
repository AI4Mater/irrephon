"""Checked static VASP stencils for real order-N measurements."""

import json
import re
import warnings
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .differences import TailFit, _Geometries, _real
from .dynamical import _EV_OVER_AMU_TO_THZ2
from .fitting import _OUTCAR_TOLERANCE, _cartesian_mismatch, read_geometry, supercell_crystal, vasp_site_permutation
from .order_design import Measurement, OrderCell, OrderFit, _repeat, _sample
from .realspace import check_response_loops
from .structure import Crystal


@dataclass
class OrderValidation:
    """Result of `fit_order_manifest`.

    Attributes
    ----------
    fit
        Fit to the training calculations.
    holdout
        Step extrapolation of the validation response, None without validation.
    predicted
        Validation response predicted by the fit, or None.
    holdout_relative
        Relative error of that prediction, or None.
    step_residuals
        Relative residual of each step extrapolation.
    evaluations
        Number of archived geometries.
    max_displacement
        Largest atomic displacement in Å.
    excluded_residuals
        Residuals of components left out by the step selection.
    fit_steps
        Steps used in the fit.
    weighted_step_residuals
        Step residuals with the weighting of the fit, if any.
    """

    fit: OrderFit
    holdout: TailFit | None
    predicted: np.ndarray | None
    holdout_relative: float | None
    step_residuals: dict[str, float]
    evaluations: int
    max_displacement: float
    excluded_residuals: dict[str, float]
    fit_steps: np.ndarray
    weighted_step_residuals: dict[str, float]


def _holdout(model, seed, derivative=1):
    cell = OrderCell(model, model.mesh)
    # An energy gives one number per pattern, so test several of them.
    u = np.random.default_rng(seed).normal(size=(1 if derivative else 4, *cell.shape))
    u -= u.mean(axis=(1, 2), keepdims=True)
    u /= np.linalg.norm(u, axis=-1).max(axis=(1, 2))[:, None, None, None]
    legs = _repeat(u, model.order - derivative)
    return Measurement(cell, legs, cell.observable(legs, derivative), 0, derivative)


def _distinguishable(host, registry, labels):
    # All components must be close to be ambiguous. Filter on the widest
    # fractional component, including the wrap at the periodic boundary.
    inv = np.linalg.inv(host.lattice)
    frac = np.asarray(registry.offsets).reshape(len(labels), -1, 3) @ inv.T
    frac -= np.rint(frac)
    k = int(np.argmax(np.ptp(frac, axis=0)))
    x = frac.reshape(len(labels), -1)[:, k]
    tol = 2 * _OUTCAR_TOLERANCE
    span = tol * np.linalg.norm(inv[k % 3])
    order = np.argsort(x)
    ordered = x[order]
    for i, j in enumerate(order):
        end = np.searchsorted(ordered, ordered[i] + span, side="right")
        wrap = np.searchsorted(ordered, ordered[i] + 1 - span)
        candidates = np.union1d(order[i + 1 : end], order[max(i + 1, wrap) :])
        if not len(candidates):
            continue
        delta = frac[candidates] - frac[j]
        distances = np.linalg.norm((delta - np.rint(delta)) @ host.lattice.T, axis=-1)
        bad = np.flatnonzero(distances.max(axis=1) <= tol)
        if len(bad):
            raise ValueError(
                f"{labels[j]} and {labels[candidates[bad[0]]]} indistinguishable at OUTCAR precision"
            )


def _layout(plan, steps, holdout_seed):
    h = _real(steps, "steps")
    if h.ndim != 1 or len(h) < 1 or (h <= 0).any() or len(np.unique(h)) != len(h):
        raise ValueError("expected distinct positive steps")
    if not plan.rank:
        raise ValueError("no active coefficients to measure")
    model = plan.model
    c = model.crystal
    validation = [] if holdout_seed is None else [_holdout(model, holdout_seed, plan.derivative)]
    hosts = {}
    registries = {}
    labels = {}
    records = []
    requests = []
    designs = []
    for index, m in enumerate([*plan.measurements, *validation]):
        role = "train" if index < len(plan.measurements) else "holdout"
        s = m.cell.cell
        key = tuple(s.ravel())
        if key not in hosts:
            hosts[key] = supercell_crystal(c, s)
            registries[key] = _Geometries()
            labels[key] = []
        elif role == "train":
            raise ValueError("combine training measurements on identical supercells")
        registry = registries[key]
        names = labels[key]
        designs.append({"role": role, "cell": s.tolist(), "directions": m.directions.tolist()})
        previous = len(names)
        for i, step in enumerate(h):
            for j, u, w in m.stencil(step):
                k = registry.index(u)
                if k == len(names):
                    name = f"{role}_c{index:02d}_g{k:05d}"
                    names.append(name)
                    records.append({"id": name, "role": role, "cell": s.tolist(), "shift": u.tolist()})
                if k < previous and np.any(u):
                    raise ValueError("holdout reuses a training displacement")
                requests.append([index, i, j, names[k], float(w)])
    for key, host in hosts.items():
        _distinguishable(host, registries[key], labels[key])
    data = {
        "format": "order-1",
        "order": model.order,
        "mesh": model.mesh.tolist(),
        "method": plan.method,
        "space_group": model.space_group,
        "symprec": float(model.symprec),
        "steps": h.tolist(),
        "rank": int(plan.rank),
        "holdout_seed": None if holdout_seed is None else int(holdout_seed),
        "lattice": c.lattice.tolist(),
        "species": list(c.species),
        "masses": c.masses.tolist(),
        "frac": c.frac.tolist(),
        "measurements": designs,
        "records": records,
        "stencil_columns": ["measurement", "step", "pattern", "geometry", "weight"],
        "stencil": requests,
    }
    if plan.derivative != 1:
        data["derivative"] = plan.derivative
    return data, hosts, validation


def write_order_inputs(plan, directory, steps, *, holdout_seed=718, max_displacement=None):
    """Write one POSCAR folder for every displaced structure of a design.

    The new directory also receives a manifest and, unless `holdout_seed` is
    None, an independent holdout measurement that later tests the fit. Add INCAR, KPOINTS and POTCAR, run
    VASP in every folder and pass the directory to `fit_order_manifest`.

    Parameters
    ----------
    plan
        An `OrderPlan` from `design_order`.
    directory
        New folder. An existing one is refused.
    steps
        Positive amplitudes that scale the patterns.
    holdout_seed
        Seed of the validation pattern. None saves its calculations.
    max_displacement
        Refuse larger atomic displacements, in Å.

    Returns
    -------
    dict
        The manifest, also saved as manifest.json.
    """
    if plan.derivative > 2:
        raise ValueError("VASP supplies energies, forces and force constants only")
    root = Path(directory)
    data, hosts, _ = _layout(plan, steps, holdout_seed)
    if max_displacement is not None:
        actual = max(np.linalg.norm(r["shift"], axis=-1).max() for r in data["records"])
        if (
            not np.isfinite(max_displacement)
            or max_displacement <= 0
            or actual > max_displacement + 1e-12
        ):
            raise ValueError(
                f"maximum atomic displacement {actual:.6g} Å exceeds limit {max_displacement}"
            )
    encoded = json.dumps(data, allow_nan=False, indent=2)
    root.mkdir(parents=True, exist_ok=False)
    for rec in data["records"]:
        host = hosts[tuple(np.ravel(rec["cell"]))]
        folder = root / rec["id"]
        folder.mkdir()
        shift = np.reshape(rec["shift"], (-1, 3))
        frac = host.frac + np.linalg.solve(host.lattice, shift.T).T
        Crystal(host.lattice, host.species, frac, host.masses).write_poscar(folder / "POSCAR")
    (root / "manifest.json").write_text(encoded + "\n")
    return data


def _energy(text, name):
    """Free energy, the potential whose derivatives are the VASP forces."""
    values = re.findall(r"free\s+energy\s+TOTEN\s*=\s*(\S+)\s+eV", text)
    if not values or not np.isfinite(float(values[-1])):
        raise ValueError(f"{name}: missing free energy TOTEN")
    return np.array(float(values[-1]))


def _read_hessian(path, host, permutation, shift):
    """Mass-weighted Hessian of vasprun.xml, after comparing its structures with this record.

    Every structure must be the displaced cell. The mass weights are removed.

    The Hessian belongs to the structure of its own calculation, which a run
    that moves atoms does not share with the input structure.
    """
    species, types, structures, hessians, units = None, None, {}, [], ""
    for _, node in ElementTree.iterparse(path):
        if node.tag == "atominfo":
            species = [(row.findtext("c") or "").strip() for row in node.findall("array[@name='atoms']/set/rc")]
            # Columns: number of atoms, element, mass, valence, potential.
            rows = [[c.text or "" for c in row] for row in node.findall("array[@name='atomtypes']/set/rc")]
            types = [row[1].strip() for row in rows for _ in range(int(row[0]))]
            masses = np.array([float(row[2]) for row in rows for _ in range(int(row[0]))])
        elif node.tag == "structure" and node.get("name") != "primitive_cell":
            # The file can start with a reduced primitive cell, which is not computed.
            structures[node.get("name") or f"calculation {len(structures)}"] = node
        elif node.tag == "dynmat":
            hessians += [
                [(v.text or "").split() for v in table.findall("v")] for table in node.findall("varray[@name='hessian']")
            ]
            units = (node.findtext("i[@name='unit']") or "").strip()
        elif node.tag in ("scstep", "eigenvalues", "projected", "dos"):
            node.clear()
    if "initialpos" not in structures or not species:
        raise ValueError(f"{path}: no input structure")
    if len(hessians) != 1:
        raise ValueError(f"{path}: expected one Hessian, found {len(hessians)}")
    if not species == types == [host.species[i] for i in permutation]:
        raise ValueError(f"{path}: site order or atom counts differ from the design")
    expected = (host.cartesian + shift.reshape(-1, 3))[permutation]
    for name, structure in structures.items():
        basis, frac = (
            np.array([(v.text or "").split() for v in structure.findall(where)], float)
            for where in ("crystal/varray[@name='basis']/v", "varray[@name='positions']/v")
        )
        if basis.shape != (3, 3) or not np.max(abs(basis - host.lattice.T)) <= _OUTCAR_TOLERANCE:
            raise ValueError(f"{path}: {name} lattice belongs to another cell")
        if frac.shape != expected.shape or not (
            _cartesian_mismatch(frac @ host.lattice.T, expected, host.lattice) <= _OUTCAR_TOLERANCE
        ):
            raise ValueError(f"{path}: {name} positions inconsistent with the displacement")
    size = 3 * len(masses)
    if len(hessians[0]) != size or any(len(row) != size for row in hessians[0]):
        raise ValueError(f"{path}: incomplete force constants")
    # VASP stores -Φ / sqrt(m m'). Version 5 writes eV/(Å² amu) and names no unit, version 6 writes THz².
    if units not in ("", "THz^2"):
        raise ValueError(f"{path}: unknown unit {units!r} of the Hessian")
    root = np.sqrt(np.repeat(masses, 3))
    result = -np.array(hessians[0], float) * np.outer(root, root)
    if units == "THz^2":
        result /= _EV_OVER_AMU_TO_THZ2
    return result


def _force_constants(path, host, permutation, shift):
    """Second energy derivatives in eV/Å², cell-major, from a VASP linear-response run."""
    table = _read_hessian(path, host, permutation, shift)
    if not np.isfinite(table).all():
        raise ValueError(f"{path}: incomplete force constants")
    inverse = np.argsort(permutation)
    table = table.reshape(host.n_atoms, 3, host.n_atoms, 3)[inverse][:, :, inverse]
    return table.reshape(shift.shape + shift.shape)


def _reader(root, records, hosts, force_atol, warn, fail, derivative=1):
    names = {r["id"] for r in records}
    found = {str(p.parent.relative_to(root)) for p in root.rglob("OUTCAR")}
    if names != found:
        raise ValueError(
            f"OUTCAR mismatch, missing {sorted(names - found)}, unexpected {sorted(found - names)}"
        )
    seen = set()
    stored = {}
    registries = {key: _Geometries() for key in hosts}
    for r in records:
        name = r["id"]
        text = (root / name / "OUTCAR").read_text(errors="replace")
        # Linear response iterates further after the ground-state forces.
        reached = text.find("EDIFF is reached") if derivative == 2 else text.rfind("EDIFF is reached")
        if not (
            0 <= reached < text.rfind("TOTAL-FORCE") < text.rfind("Elapsed time (sec)")
            and (derivative == 2 or text.count("TOTAL-FORCE") == 1)
        ):
            raise ValueError(f"{name}: incomplete, unconverged or nonstatic calculation")
        if derivative == 2:
            check_response_loops(text, name)
        key = tuple(np.ravel(r["cell"]))
        host = hosts[key]
        u = np.asarray(r["shift"])
        permutation = vasp_site_permutation(host.species)
        f = read_geometry(root, host, permutation, u.shape, name, u, seen)
        if derivative == 1:
            # Translational invariance holds at every displacement, even when
            # higher orders take a point outside the fitted quadratic window.
            _check(
                f"{name} step fit force balance",
                f,
                f - f.mean(axis=(0, 1)),
                np.full_like(f, force_atol),
                warn,
                fail,
            )
        elif derivative == 0:
            f = _energy(text, name)
        elif derivative == 2:
            f = _force_constants(root / name / "vasprun.xml", host, permutation, u)
            flat = f.reshape(u.size, u.size)
            balanced = (flat + flat.T) / 2
            blocks = balanced.reshape(-1, 3, u.size)
            balanced = (blocks - blocks.mean(axis=0)).reshape(u.size, -1, 3)
            balanced = (balanced - balanced.mean(axis=1, keepdims=True)).reshape(flat.shape)
            _check(
                f"{name} force-constant symmetry and sum rule",
                flat,
                balanced,
                np.full_like(flat, force_atol),
                warn,
                fail,
            )
        stored[key, registries[key].index(u)] = f

    def read(s, u):
        key = tuple(s.ravel())
        index = registries[key].index(u)
        if (key, index) not in stored:
            raise ValueError("requested geometry absent from manifest")
        return stored[key, index]

    return read


def _check(label, observed, predicted, allowance, warn, fail):
    diff = np.linalg.norm(observed - predicted)
    norm = np.linalg.norm(observed)
    ratio = diff / norm if norm else (np.inf if diff else 0.0)
    if diff > np.linalg.norm(allowance) + 1e-10:
        message = f"{label} relative residual {ratio:.2%}"
        if fail is not None and ratio > fail:
            raise ValueError(message)
        if warn is not None and ratio > warn:
            warnings.warn(message, RuntimeWarning, stacklevel=3)
    return ratio


def fit_order_manifest(
    plan,
    directory,
    steps,
    *,
    holdout_seed=718,
    fit_steps=None,
    select=True,
    weight_by_step=False,
    force_atol=0.0,
    residual_warn=0.01,
    residual_raise=0.1,
):
    """Read finished calculations, fit the derivatives and predict the holdout.

    Only the training structures enter the fit.

    force_atol is the tolerance on the fitted quantity: eV for energies,
    eV/Å for forces and eV/Å² for force constants.

    Parameters
    ----------
    plan
        The `OrderPlan` that wrote the inputs.
    directory
        Folder with the manifest and finished calculations.
    steps
        Amplitudes given to `write_order_inputs`.
    holdout_seed
        Seed of the validation pattern, as written.
    fit_steps
        Subset of the steps to fit.
    select
        Choose steps by Fu's score, which needs at least four.
    weight_by_step
        Weight steps for constant raw noise. Requires select=False.
    force_atol
        Absolute tolerance of the raw data.
    residual_warn, residual_raise
        Relative residual limits. None disables a limit.

    Returns
    -------
    OrderValidation
        Fit, validation and residuals.
    """
    root = Path(directory)
    data, hosts, validation = _layout(plan, steps, holdout_seed)
    if json.loads((root / "manifest.json").read_text()) != data:
        raise ValueError("order manifest differs from expected design or steps")
    h = np.array(data["steps"])
    if fit_steps is not None:
        chosen = _real(fit_steps, "fit_steps")
        if (
            chosen.ndim != 1
            or not len(chosen)
            or len(np.unique(chosen)) != len(chosen)
            or not np.isin(chosen, h).all()
        ):
            raise ValueError("fit_steps must be a nonempty distinct subset of manifest steps")
        h = h[np.isin(h, chosen)]
    if not np.isscalar(force_atol) or not np.isfinite(force_atol) or force_atol < 0:
        raise ValueError("expected nonnegative raw force tolerance")
    read = _reader(
        root, data["records"], hosts, force_atol, residual_warn, residual_raise, plan.derivative
    )
    fit = plan.measure(
        read,
        h,
        select=select,
        weight_by_step=weight_by_step,
        force_atol=force_atol,
        residual_warn=residual_warn,
        residual_raise=residual_raise,
    )
    if not np.linalg.norm(fit.response):
        raise ValueError("no measurable training signal")
    groups = [("train", fit.tail, fit.step_responses, plan.measurements)]
    tail = predicted = relative = None
    if validation:
        tail, allowance, _, _, responses = _sample(validation, read, h, select, weight_by_step, force_atol)
        predicted = validation[0].matrix @ fit.coefficients
        relative = _check("holdout", tail.intercept, predicted, allowance, residual_warn, residual_raise)
        groups.append(("holdout", tail, responses, validation))
    diagnostics = {}
    excluded = {}
    weighted = {}
    if len(h) >= 3:
        # Fu selects a separate amplitude window for each force component.
        for group, result, values, measurements in groups:
            expected = result.intercept + h[:, None] ** 2 * result.slope
            start = 0
            for i, m in enumerate(measurements):
                width = int(np.prod(m.response_shape))
                for j in range(len(m.directions)):
                    rows = slice(start, start + width)
                    label = f"{group} cell {i} p{j:03d} step fit"
                    noise = np.broadcast_to(
                        (force_atol / h ** (plan.model.order - plan.derivative))[:, None], (len(h), width)
                    )
                    selected = result.selected[:, rows]
                    obs, ref = values[:, rows], expected[:, rows]
                    diagnostics[label] = _check(
                        label,
                        obs[selected],
                        ref[selected],
                        noise[selected],
                        residual_warn,
                        residual_raise,
                    )
                    if weight_by_step:
                        scale = (h[:, None] / h.max()) ** (plan.model.order - plan.derivative)
                        weighted[label] = _check(
                            label + " weighted",
                            obs * scale,
                            ref * scale,
                            noise * scale,
                            residual_warn,
                            residual_raise,
                        )
                    if not selected.all():
                        excluded[label] = _check(
                            label + " excluded components",
                            obs[~selected],
                            ref[~selected],
                            noise[~selected],
                            residual_warn,
                            None,
                        )
                    start += width
    maximum = max(np.linalg.norm(r["shift"], axis=-1).max() for r in data["records"])
    return OrderValidation(
        fit, tail, predicted, relative, diagnostics, len(data["records"]), maximum, excluded, h, weighted
    )
