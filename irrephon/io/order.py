"""Displaced structures of a design as input folders, and the fit to the finished calculations."""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..derivatives.design import Measurement, OrderCell, OrderFit, OrderPlan, Selection, repeat_pattern, sample_response
from ..derivatives.differences import GeometryRegistry, TailFit, finite_real
from ..derivatives.order import OrderMesh
from ..symmetry.structure import Crystal
from ..symmetry.supercell import supercell_crystal
from .codes import get_code, template_text
from .vasp import OUTCAR_TOLERANCE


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
    legs = repeat_pattern(u, model.order - derivative)
    return Measurement(cell, legs, cell.observable(legs, derivative), 0, derivative)


def _distinguishable(host, registry, labels):
    # All components must be close to be ambiguous. Filter on the widest
    # fractional component, including the wrap at the periodic boundary.
    inv = np.linalg.inv(host.lattice)
    frac = np.asarray(registry.offsets).reshape(len(labels), -1, 3) @ inv.T
    frac -= np.rint(frac)
    k = int(np.argmax(np.ptp(frac, axis=0)))
    x = frac.reshape(len(labels), -1)[:, k]
    tol = 2 * OUTCAR_TOLERANCE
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
    h = finite_real(steps, "steps")
    if h.ndim != 1 or len(h) < 1 or (h <= 0).any() or len(np.unique(h)) != len(h):
        raise ValueError("expected distinct positive steps")
    if not plan.rank:
        raise ValueError("no active coefficients to measure")
    model = plan.model
    c = model.crystal
    if plan.selection is not None and holdout_seed is not None:
        raise ValueError("a plan of selected derivatives cannot predict a holdout, pass holdout_seed=None")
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
            registries[key] = GeometryRegistry()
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
    if plan.selection is not None:
        data["selection"] = {
            "indices": plan.selection.indices,
            "functionals": plan.selection.functionals.tolist(),
            "columns": plan.selection.columns.tolist(),
        }
    return data, hosts, validation


def write_order_inputs(plan, directory, steps, *, holdout_seed=718, max_displacement=None, code="vasp", template=None):
    """Write one input folder for every displaced structure of a design.

    The new directory also receives a manifest and, unless `holdout_seed` is
    None, an independent holdout measurement that later tests the fit. Run
    every folder and pass the directory to `fit_order_manifest`.
    `read_order_plan` recovers the plan later.

    * VASP: each folder has a POSCAR. Add INCAR, KPOINTS and POTCAR.
    * LAMMPS: run `lmp -in run.lmp` in each folder.
    * Quantum ESPRESSO: run `pw.x -in pw.in > pw.out` in each folder.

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
    code
        "vasp", "lammps" or "qe".
    template
        Path of a file, not used by VASP. For LAMMPS, the commands that define the
        potential in metal units, such as pair_style and pair_coeff. Types are
        numbered in the order in which the species first appear. For Quantum
        ESPRESSO, the pw.x input of the primitive cell. Give absolute paths
        inside both, since the runs start in their own folders.

    Returns
    -------
    dict
        The manifest, also saved as manifest.json.
    """
    program = get_code(code)
    text = program.prepare(plan.model.crystal, template_text(template), plan.derivative)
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
    if code != "vasp":
        data["code"] = code
    encoded = json.dumps(data, allow_nan=False, indent=2)
    root.mkdir(parents=True, exist_ok=False)
    for rec in data["records"]:
        host = hosts[tuple(np.ravel(rec["cell"]))]
        folder = root / rec["id"]
        folder.mkdir()
        shift = np.reshape(rec["shift"], (-1, 3))
        frac = host.frac + np.linalg.solve(host.lattice, shift.T).T
        cell = Crystal(host.lattice, host.species, frac, host.masses)
        program.write_folder(folder, cell, text, primitive=plan.model.crystal)
    (root / "manifest.json").write_text(encoded + "\n")
    return data


def read_order_plan(directory):
    """The design saved by `write_order_inputs`, to fit it in a later session.

    Parameters
    ----------
    directory
        Folder with the manifest.

    Returns
    -------
    OrderPlan
        Plan with the saved displacement patterns.
    """
    data = json.loads((Path(directory) / "manifest.json").read_text())
    if data["format"] != "order-1":
        raise ValueError("expected an order-1 manifest")
    crystal = Crystal(np.array(data["lattice"]), data["species"], np.array(data["frac"]), np.array(data["masses"]))
    model = OrderMesh(crystal, np.array(data["mesh"]), data["order"], symprec=data["symprec"])
    derivative = data.get("derivative", 1)
    measurements = []
    for saved in data["measurements"]:
        if saved["role"] == "train":
            cell = OrderCell(model, np.array(saved["cell"]))
            u = np.array(saved["directions"])
            matrix = cell.observable(u, derivative)
            measurements.append(Measurement(cell, u, matrix, np.linalg.matrix_rank(matrix), derivative))
    selection = data.get("selection")
    if selection is not None:
        selection = Selection(selection["indices"], np.array(selection["functionals"]), np.array(selection["columns"]))
    return OrderPlan(model, data["method"], measurements, selection)


def _reader(code, root, records, hosts, force_atol, warn, fail, derivative=1):
    names = {r["id"] for r in records}
    found = {str(p.parent.relative_to(root)) for p in root.rglob(code.OUTPUT)}
    if names != found:
        raise ValueError(
            f"{code.OUTPUT} mismatch, missing {sorted(names - found)}, unexpected {sorted(found - names)}"
        )
    seen = set()
    stored = {}
    registries = {key: GeometryRegistry() for key in hosts}
    for r in records:
        name = r["id"]
        stat = (root / name / code.OUTPUT).stat()
        if (stat.st_dev, stat.st_ino) in seen:
            raise ValueError(f"{name}: reused {code.OUTPUT}")
        seen.add((stat.st_dev, stat.st_ino))
        key = tuple(np.ravel(r["cell"]))
        u = np.asarray(r["shift"])
        f = code.read_response(root / name, hosts[key], u, derivative)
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
        elif derivative == 2:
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
        The `OrderPlan` that wrote the inputs, also from `read_order_plan`.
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
    saved = json.loads((root / "manifest.json").read_text())
    code = get_code(saved.pop("code", "vasp"))
    if saved != data:
        raise ValueError("order manifest differs from expected design or steps")
    h = np.array(data["steps"])
    if fit_steps is not None:
        chosen = finite_real(fit_steps, "fit_steps")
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
        code, root, data["records"], hosts, force_atol, residual_warn, residual_raise, plan.derivative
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
        tail, allowance, _, _, responses = sample_response(validation, read, h, select, weight_by_step, force_atol)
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
