"""Two-atom graphene Γ quartic pilot. No submission or POTCAR handling."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from irrephon import OrderMesh, design_order, fit_order_manifest, write_order_inputs
from irrephon.realspace import outcar_lattice
from irrephon.structure import Crystal

from .cubic_gamma import ROOT, primitive_design

BASE = ROOT / "gamma_quartic"
STEPS = (0.006, 0.008, 0.018, 0.024)
REFERENCE = ROOT / "gamma_cubic" / "equilibrium"


def design():
    c = primitive_design().cell.model.crystal
    model = OrderMesh(c, np.eye(3, dtype=int), 4)
    plan = design_order(model, seed=167, trials=1, extra_patterns=0)
    if model.space_group != "P6/mmm (191)" or plan.rank != 3 or plan.pattern_count != 2:
        raise ValueError("unexpected graphene Γ design")
    return plan


def settings():
    return {
        "INCAR": (REFERENCE / "INCAR").read_text().replace("cubic Gamma", "quartic Gamma"),
        "KPOINTS": (REFERENCE / "KPOINTS").read_text(),
    }


def prepare(plan, root):
    data = write_order_inputs(plan, root, STEPS, max_displacement=0.072)
    for name, text in settings().items():
        for r in data["records"]:
            (root / r["id"] / name).write_text(text)
    print(
        f"{len(data['records'])} unique static geometries, maximum displacement "
        f"{max(np.linalg.norm(r['shift'], axis=-1).max() for r in data['records']):.4f} Å"
    )


def physical(plan, x):
    """Fourth derivatives in the orthonormal Cartesian relative coordinates."""
    _, t = next(plan.model.tensors(x))
    basis = np.hstack([np.eye(3), -np.eye(3)]) / np.sqrt(2)
    block = np.einsum("abcd,ia,jb,kc,ld->ijkl", t, basis, basis, basis, basis, optimize=True)
    if abs(block.imag).max() > 1e-8:
        raise ValueError("complex Γ tensor")
    return block.real[(0, 0, 2), (0, 0, 2), (0, 2, 2), (0, 2, 2)]


def analyze(plan, root, force_atol):
    for name, text in settings().items():
        for poscar in root.glob("*/POSCAR"):
            if (poscar.parent / name).read_text() != text:
                raise ValueError(f"{poscar.parent}: unexpected {name}")

    def fit(steps):
        return fit_order_manifest(
            plan,
            root,
            STEPS,
            fit_steps=steps,
            select=False,
            weight_by_step=True,
            force_atol=force_atol,
            residual_raise=0.01,
        )

    result = fit(STEPS)
    shorter = fit(STEPS[:-1])
    f = result.fit
    print(
        f"Training {f.relative_residual:.3%}, holdout {result.holdout_relative:.3%}, "
        f"largest step-fit residual {max(result.step_residuals.values()):.3%}"
    )
    print("Fit basis noise gain", f.noise_gain, "coefficient noise ratio", f.coefficient_noise_ratio)
    print("Γ xxxx, xxzz, zzzz in eV/Å⁴")
    for h, row in zip(STEPS, f.step_responses, strict=True):
        print(f"h={h:.3f}", physical(plan, np.linalg.lstsq(plan.matrix, row, rcond=1e-10)[0]))
    coeff = physical(plan, f.coefficients)
    print("h→0   ", coeff)
    reduced = physical(plan, shorter.fit.coefficients)
    print(f"Without h={STEPS[-1]:.3f}", reduced)
    print("Full minus reduced", coeff - reduced)
    print(
        f"Reduced holdout {shorter.holdout_relative:.3%}, maximum step residual {max(shorter.step_residuals.values()):.3%}"
    )
    for fit_name, trial in [("full", result), ("reduced", shorter)]:
        weighted = max(trial.weighted_step_residuals.values())
        print(f"{fit_name} maximum weighted step residual {weighted:.3%}")
        if max(weighted, trial.holdout_relative) > 0.01:
            raise ValueError(
                f"{fit_name} holdout or weighted step residual exceeds 1%, investigate before using coefficients"
            )
    return coeff


def check(plan):
    # Independent optical polynomial with nonzero mixed and flexural terms.
    a, b, c = target = np.array([2400.0, -260.0, 320.0])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "synthetic"
        prepare(plan, root)
        host = plan.model.crystal
        for poscar in root.glob("*/POSCAR"):
            cell = Crystal.from_poscar(poscar, masses={"C": 12.011})
            delta = cell.frac - host.frac
            u = (delta - np.rint(delta)) @ host.lattice.T
            v = (u[0] - u[1]) / np.sqrt(2)
            x, y, z = v
            r2 = x * x + y * y
            grad = np.array(
                [
                    x * (a * r2 / 6 + b * z * z / 2),
                    y * (a * r2 / 6 + b * z * z / 2),
                    z * (c * z * z / 6 + b * r2 / 2),
                ]
            )
            grad += v * np.array([111.0, 111.0, 35.0]) + 80 * (v @ v) ** 2 * v
            forces = np.array([-grad, grad]) / np.sqrt(2)
            with (poscar.parent / "OUTCAR").open("w") as out:
                out.write("aborting loop because EDIFF is reached\n" + outcar_lattice(host.lattice))
                out.write("POSITION TOTAL-FORCE\n----\n")
                np.savetxt(
                    out, np.column_stack([cell.cartesian, forces]), fmt=["%.5f"] * 3 + ["%.6f"] * 3
                )
                out.write("Elapsed time (sec): 1\n")
        print("Synthetic target", target)
        np.testing.assert_allclose(analyze(plan, root, 5e-7), target, atol=0.15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "fit"])
    parser.add_argument("--force-atol", type=float, default=5e-7, help="raw force tolerance in eV/Å")
    args = parser.parse_args()
    plan = design()
    print(f"{plan.model.space_group} rank {plan.rank}/3 condition {plan.condition:.3f}")
    if args.action == "prepare":
        prepare(plan, BASE)
    elif args.action == "check":
        check(plan)
    else:
        analyze(plan, BASE, args.force_atol)


if __name__ == "__main__":
    main()
