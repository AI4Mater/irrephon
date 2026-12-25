"""Read-only diagnostics for the 36 graphene quartic jobs. No accepted fit is produced."""

import csv
import json
import re

import numpy as np

from irrephon.realspace import read_force_table

from .quartic_gamma import BASE, REFERENCE, STEPS, design, fit_order_manifest, physical

AMPLITUDES = np.array([0.006, 0.008, 0.018, 0.024, 0.054, 0.072])
OUT = BASE.parent / "quartic_diagnostics"


def stencil(steps):
    """Map odd restoring forces at distinct positive amplitudes to third derivatives."""
    h = np.asarray(steps)
    a = AMPLITUDES
    return (np.isclose(3 * h[:, None], a).astype(float) - 3 * np.isclose(h[:, None], a)) / (
        4 * h[:, None] ** 3
    )


def quartic_rows(axis):
    """Map xxxx, xxzz, zzzz to the third derivative of C1 restoring force."""
    x, y, z = axis
    r = x * x + y * y
    return 2 * np.array([[x * r, 3 * x * z * z, 0], [y * r, 3 * y * z * z, 0], [0, 3 * z * r, z**3]])


def estimate(force, axes, steps, method="weighted"):
    h = np.array(steps)
    L = stencil(h)
    basis = np.column_stack([np.ones(len(h)), (h / h.max()) ** 2])
    if method == "gls":
        # Exact shared-file correlations under independent equal-variance raw errors.
        root = np.linalg.inv(np.linalg.cholesky(L @ L.T))
    elif method == "weighted":
        root = np.diag((h / h.max()) ** 3)
    elif method == "equal":
        root = np.eye(len(h))
    else:
        raise ValueError(method)
    intercept = (np.linalg.pinv(root @ basis) @ root)[0]
    weights = intercept @ L
    rows = np.vstack([quartic_rows(u) for u in axes])
    pinv = np.linalg.pinv(rows[:6])
    response = (weights @ force).ravel()
    coefficients = pinv @ response[:6]
    error = rows @ coefficients - response
    # Each odd restoring force averages four raw components with weights ±1/4.
    return {
        "coefficients": coefficients,
        "weights": weights,
        "training": np.linalg.norm(error[:6]) / np.linalg.norm(response[:6]),
        "holdout": np.linalg.norm(error[6:]) / np.linalg.norm(response[6:]),
        "holdout_error": error[6:],
        "pinv": pinv,
        "by_step": (L @ force[:2]).transpose(1, 0, 2).reshape(len(h), 6) @ pinv.T,
    }


def curvature(t, force, energy):
    """Local directional quartic measured over consecutive triples of squared amplitudes."""
    s = t * t
    q_energy = 6 * np.diff(np.diff(energy) / np.diff(s)) / (s[2:] - s[:-2])
    g = force / t
    slope = np.diff(g) / np.diff(s)
    quad = np.diff(slope) / (s[2:] - s[:-2])
    center = (s[:-2] + s[1:-1] + s[2:]) / 3
    q_force = 3 * (slope[:-1] + quad * (2 * center - s[:-2] - s[1:-1]))
    return q_force, q_energy


def read(path):
    text = path.read_text()

    def last(pattern):
        return float(re.findall(pattern, text)[-1])

    e = last(r"free\s+energy\s+TOTEN\s+=\s+([-0-9.]+)")
    f = read_force_table(path, 2)[1]
    correction = np.array(
        [line.split()[-3:] for line in text.split("convergence-correction")[-1].splitlines()[2:4]], float
    )
    info = {
        "iterations": len(re.findall("total energy-change", text)),
        "last_dE": last(r"total energy-change .*?:\s*([-+0-9.E]+)"),
        "max_scf_correction": abs(correction).max(),
        "drift": abs(f.sum(axis=0)).max(),
        "entropy_term": last(r"EENTRO\s+=\s+([-0-9.]+)"),
        "nkpts": int(last(r"NKPTS\s*=\s*(\d+)")),
    }
    return e, f, correction, info


def save(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load():
    data = json.loads((BASE / "manifest.json").read_text())
    axes = np.array([u[0][0][0] for m in data["measurements"] for u in m["directions"]])
    xml = {
        r[0]: np.array(r[1:], float).reshape(2, 3)
        for r in (line.split() for line in (BASE / "xml_forces.tsv").read_text().splitlines())
    }
    assert len(xml) == len(data["records"]) == 36
    table = []
    samples = {}
    for record in data["records"]:
        u = np.array(record["shift"])[0, 0]
        j = np.argmax(abs(axes @ u))
        h = round(u @ axes[j], 6)
        np.testing.assert_allclose(u, h * axes[j], atol=1e-12)
        key = j, h
        if key in samples:
            raise ValueError("duplicate direction and amplitude")
        folder = record["id"]
        e, f, c, info = read(BASE / folder / "OUTCAR")
        diff = abs(xml[folder] - f).max()
        if diff > 5.1e-7:
            raise ValueError(f"{folder} OUTCAR/XML force mismatch")
        table.append(
            dict(folder=folder, pattern=j, amplitude=h, free_energy=e, xml_difference=diff, **info)
        )
        samples[key] = e, np.array([f, xml[folder], c])
    save("files.csv", table)
    for name in ("iterations", "last_dE", "max_scf_correction", "drift", "nkpts", "xml_difference"):
        a = np.abs([r[name] for r in table])
        print(name, a.min(), a.max())
    energies = []
    forces = []
    for j in range(3):
        energies.append([(samples[j, t][0] + samples[j, -t][0]) / 2 for t in AMPLITUDES])
        odd = np.array([(samples[j, -t][1] - samples[j, t][1]) / 2 for t in AMPLITUDES])
        forces.append((odd[:, :, 0] - odd[:, :, 1]) / 2)
    return axes, np.array(energies), np.array(forces).transpose(2, 0, 1, 3)


def pure_x():
    # Archived C1-only displacement d has the same relative coordinate as ±d/2.
    forces = []
    energies = []
    for j in range(3):
        plus, minus = [
            read(REFERENCE.parent / f"h{j:02d}_p000_{sign}" / "OUTCAR") for sign in ("plus", "minus")
        ]
        forces.append((minus[1][0, 0] - minus[1][1, 0] - plus[1][0, 0] + plus[1][1, 0]) / 4)
        energies.append((plus[0] + minus[0]) / 2)
    return np.array([0.01, 0.02, 0.03]), np.array(forces), np.array(energies)


def main():
    OUT.mkdir(exist_ok=True)
    plan = design()
    # Inspect the rejected data without changing the pilot's acceptance policy.
    fits = [
        fit_order_manifest(
            plan,
            BASE,
            STEPS,
            fit_steps=h,
            select=False,
            weight_by_step=True,
            residual_raise=None,
            residual_warn=None,
            force_atol=5e-7,
        )
        for h in (STEPS, STEPS[:-1])
    ]
    axes, energy, (force, precise, correction) = load()
    np.set_printoptions(precision=5, suppress=True)
    rows = []
    weights = []
    for steps, ref in zip((STEPS, STEPS[:-1]), fits, strict=True):
        for method in ("weighted", "gls", "equal"):
            a = estimate(force, axes, steps, method)
            b = estimate(precise, axes, steps, method)
            if method == "weighted":
                np.testing.assert_allclose(
                    a["coefficients"], physical(plan, ref.fit.coefficients), atol=1e-7
                )
                np.testing.assert_allclose(a["holdout"], ref.holdout_relative, atol=1e-9)
                weights.append(a["weights"])
                print(
                    "Steps", steps, "per-step", a["by_step"], "holdout vector error", a["holdout_error"]
                )
            print(
                len(steps), method, a["coefficients"], "XML", b["coefficients"], "holdout", a["holdout"]
            )
            for i, name in enumerate(("xxxx", "xxzz", "zzzz")):
                rows.append(
                    {
                        "steps": len(steps),
                        "method": method,
                        "component": name,
                        "outcar": a["coefficients"][i],
                        "xml": b["coefficients"][i],
                        "training": a["training"],
                        "holdout": a["holdout"],
                    }
                )
    save("fits.csv", rows)
    w = weights[0] - weights[1]
    pinv = a["pinv"]
    delta = pinv @ (w @ force[:2]).ravel()
    print("Window shift", delta)
    print("Worst rounding bound", 5e-7 * np.linalg.norm(w, 1) * abs(pinv).sum(axis=1))
    print("Contribution of printed SCF correction", pinv @ (w @ correction[:2]).ravel())
    print(
        "Independent force sigma for 1-sigma shift",
        abs(delta) * 2 / (np.linalg.norm(w) * np.linalg.norm(pinv, axis=1)),
    )
    # Remove trends annihilated by the contrast so individual entries
    # do not have large cancelling harmonic terms.
    x = AMPLITUDES[:, None] ** [1, 3, 5]
    residual = force - x @ np.linalg.pinv(x) @ force
    terms = []
    for j in range(2):
        for i, t in enumerate(AMPLITUDES):
            contribution = pinv[:, 3 * j : 3 * j + 3] @ (w[i] * residual[j, i])
            terms.append(
                {
                    "pattern": j,
                    "t": t,
                    "weight_all": weights[0][i],
                    "weight_short": weights[1][i],
                    **dict(zip(("xxxx", "xxzz", "zzzz"), contribution, strict=True)),
                }
            )
    np.testing.assert_allclose(
        [sum(row[k] for row in terms) for k in ("xxxx", "xxzz", "zzzz")], delta, atol=1e-7
    )
    save("window_shift.csv", terms)
    print("Odd residuals micro eV/A", np.linalg.norm(residual, axis=2) * 1e6)
    omissions = []
    for j, y in enumerate(precise):
        for i, t in enumerate(AMPLITUDES):
            keep = np.arange(len(y)) != i
            prediction = x @ np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
            error = np.linalg.norm(prediction - y, axis=1)
            omissions.append(
                {
                    "pattern": j,
                    "omitted": t,
                    "remaining_max": error[keep].max(),
                    "omitted_error": error[i],
                }
            )
    save("omit_pair.csv", omissions)
    curves = []
    for method in ("weighted", "gls"):
        for steps in (STEPS, STEPS[:-1]):
            fit = estimate(precise, axes, steps, method)
            print("Holdout component error", method, len(steps), fit["holdout_error"])
    print("p001 raw third differences", stencil(STEPS) @ precise[1])
    print("p001 directional sensitivity to [xxxx,xxzz,zzzz]", axes[1] @ quartic_rows(axes[1]) / 2)
    print("Holdout column norms", np.linalg.norm(quartic_rows(axes[2]), axis=0))
    probes = [(AMPLITUDES, f @ u, e) for u, f, e in zip(axes, precise, energy, strict=True)]
    for name, (t, g, e) in zip(("p000", "p001", "holdout", "pure_x"), [*probes, pure_x()], strict=True):
        qf, qe = curvature(t, g, e)
        print(name, "force", qf, "energy", qe)
        for i, (vf, ve) in enumerate(zip(qf, qe, strict=True)):
            curves.append(
                {
                    "pattern": name,
                    "low": t[i],
                    "middle": t[i + 1],
                    "high": t[i + 2],
                    "force": vf,
                    "energy": ve,
                }
            )
    save("curvature.csv", curves)


if __name__ == "__main__":
    main()
