"""Compare first-anchor and symmetric cubic packing on archived graphene forces."""

import csv
from itertools import pairwise, permutations

import numpy as np

from irrephon import OrderInterpolator, OrderMesh
from irrephon.cubic_design import fit_hierarchy
from irrephon.cubic_interpolate import CubicInterpolator
from irrephon.cubic_io import read_cubic_responses, read_cubic_stencil

from . import benchmark_3x3 as bench
from .cubic_k import ROOT, designs, primitive_design

OUT = ROOT / "packing_comparison"


def models():
    model, plans, stencil = designs()
    gamma = read_cubic_responses(primitive_design(), ROOT / "gamma_cubic")
    measured = read_cubic_stencil(stencil, ROOT / "k_cubic")
    x, _ = fit_hierarchy(model, plans, [gamma.intercept, measured.intercept[:18]])
    yield "SK", model, x
    train, all_probes, _ = bench.designs()
    response = read_cubic_stencil(all_probes, bench.BASE).intercept
    x, _ = train.fit(response[: len(train.matrix)])
    yield "3x3", train.cell.model, x


def evaluate(interp, q, packing):
    t = interp.tensor(q, packing=packing)
    residual = 0.0
    for order in permutations(range(3)):
        if order == (0, 1, 2):
            continue
        swapped = interp.tensor(q[list(order)], packing=packing)
        residual = max(residual, np.linalg.norm(swapped - t.transpose(order)))
    acoustic = []
    for i, v in enumerate(q):
        if np.max(abs(v - np.rint(v))) < 1e-10:
            block = np.moveaxis(t, i, 0)
            acoustic.append(np.linalg.norm(block[:3] + block[3:]))
    return t, residual, max(acoustic, default=np.nan)


def plot(rows, samples):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    length = np.array([0.0, 1.0, 1 + 1 / np.sqrt(3), 1 + np.sqrt(3)])
    x = np.interp(np.arange(3 * samples + 1), np.arange(4) * samples, length)
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.1), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.16, top=0.81, hspace=0.24, wspace=0.21)
    fig.text(
        0.09,
        0.939,
        "Graphene cubic interpolation along Γ–M–K–Γ",
        fontsize=16,
        weight="bold",
    )
    for col, (probe, title) in enumerate(
        [("acoustic", r"$(\Gamma,-q,q)$"), ("scattering", r"$(-q,p,q-p)$")]
    ):
        axs[0, col].set_title(title, fontsize=13, pad=10)
        for mesh, color, label in [("SK", "#b65022", r"$S_K$"), ("3x3", "#18638e", "3×3")]:
            group = [r for r in rows if r["mesh"] == mesh and r["probe"] == probe]
            scale = np.sqrt(np.mean([r["first_norm"] ** 2 for r in group if r["point"] % samples]))

            def series(key, group=group, scale=scale):
                return np.array([r[key] for r in group]) / scale

            axs[0, col].plot(x, series("gap"), color=color, label=label, lw=2)
            axs[1, col].plot(x, series("perm_first"), color=color, lw=1.9)
            axs[1, col].plot(x, series("perm_symmetric"), color=color, lw=1.25, ls="--")
    for ax in axs.flat:
        ax.set_xticks(length, ["Γ", "M", "K", "Γ"])
        ax.set_xlim(0, x[-1])
        ax.set_ylim(bottom=-0.003)
        ax.grid(color="#d9e0e6", lw=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axs[0, 0].set_ylabel("Difference between packings")
    axs[1, 0].set_ylabel("Largest permutation error")
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.985),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.09,
        0.064,
        "Solid curves below show first-anchor errors. Dashed curves show symmetric errors at numerical zero.",
        fontsize=10,
    )
    fig.text(
        0.09,
        0.024,
        "Each curve uses the first-anchor RMS norm on its mesh and probe. The second probe fixes p = (0.137, 0.076, 0).",
        fontsize=9,
    )
    for suffix in ["png", "pdf"]:
        fig.savefig(OUT / f"comparison.{suffix}", dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    samples = 60
    vertices = np.array([[0, 0, 0], [0.5, 0, 0], [1 / 3, 1 / 3, 0], [0, 0, 0]])
    p = np.array([0.137, 0.076, 0.0])
    path = np.vstack(
        [np.linspace(v, w, samples, endpoint=False) for v, w in pairwise(vertices)] + [vertices[-1:]]
    )
    previous = {}
    rows = []
    for mesh, model, x in models():
        reference = CubicInterpolator(model, x)
        grid = OrderMesh(model.crystal, model.mesh, 3)
        np.testing.assert_allclose(grid.points, model.points)
        obj = OrderInterpolator.from_tensors(grid, dict(model.tensors(x)))
        replay = max(abs(obj.tensor(model.points[list(key)]) - t).max() for key, t in model.tensors(x))
        print(mesh, model.count, "mesh max component error", replay, flush=True)
        if replay > 1.0e-8:
            raise ValueError("mesh replay failed")
        for j, q in enumerate(path):
            for probe, points in [("acoustic", [np.zeros(3), -q, q]), ("scattering", [-q, p, q - p])]:
                v = np.array(points)
                raw, perm, asr = evaluate(obj, v, "first")
                sym, perm2, asr2 = evaluate(obj, v, "symmetric")
                np.testing.assert_allclose(raw, reference.tensor(v), atol=1e-9, rtol=0)
                if j in (0, 2 * samples, 3 * samples) and probe == "acoustic":
                    np.testing.assert_allclose(raw, sym, atol=1e-9, rtol=0)
                if mesh == "SK":
                    previous[j, probe] = (raw, sym)
                delta = [
                    np.linalg.norm(cur - old)
                    for cur, old in zip((raw, sym), previous[j, probe], strict=True)
                ]
                rows.append(
                    {
                        "delta_first": delta[0],
                        "delta_sym": delta[1],
                        "mesh": mesh,
                        "probe": probe,
                        "point": j,
                        "q1": q[0],
                        "q2": q[1],
                        "first_norm": np.linalg.norm(raw),
                        "symmetric_norm": np.linalg.norm(sym),
                        "gap": np.linalg.norm(raw - sym),
                        "perm_first": perm,
                        "perm_symmetric": perm2,
                        "acoustic_first": asr,
                        "acoustic_symmetric": asr2,
                    }
                )
                if perm2 > 1e-8 or asr2 > 1e-8:
                    raise ValueError("symmetry or translation constraint failed")
    with (OUT / "path.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, samples)
    for mesh in ("SK", "3x3"):
        for probe in ("acoustic", "scattering"):
            group = [
                r for r in rows if r["mesh"] == mesh and r["probe"] == probe and r["point"] % samples
            ]
            scale = np.linalg.norm([r["first_norm"] for r in group])
            print(mesh, probe, "RMS normalization", scale / np.sqrt(len(group)))
            if mesh == "3x3":
                for field in ("delta_first", "delta_sym"):
                    print("mesh change", field, np.linalg.norm([r[field] for r in group]) / scale)
            print(mesh, probe)
            for field in ("gap", "perm_first", "perm_symmetric", "acoustic_first", "acoustic_symmetric"):
                values = np.array([r[field] for r in group])
                if np.isfinite(values).all():
                    print(field, "relative RMS", np.linalg.norm(values) / scale, "max abs", values.max())


def held_out():
    """Predict the archived sixth even force pattern from the independent small-cell data."""
    train, probes, _ = bench.designs()
    cell = train.cell
    response = read_cubic_stencil(probes, bench.BASE).intercept
    target = response[len(train.matrix) :].reshape(9, 6)
    amplitudes = cell.phase @ probes.patterns.reshape(6, 9, 6) / 9
    q = cell.model.points[cell.indices]
    small = next(models())[1].mesh
    unseen = np.max(abs(q @ small - np.rint(q @ small)), axis=1) > 1e-9
    assert unseen.sum() == 6
    measured = cell.phase.conj() @ target / 9
    rows = []
    for label, m, x in models():
        grid = OrderMesh(m.crystal, m.mesh, 3)
        np.testing.assert_allclose(grid.points, m.points)
        obj = OrderInterpolator.from_tensors(grid, dict(m.tensors(x)))
        ref = CubicInterpolator(m, x)
        for packing in ("first", "symmetric", "mean", "weighted"):
            result = np.zeros_like(amplitudes)
            for i, u in enumerate(q):
                for j, v in enumerate(q):
                    k = cell.local[
                        cell.model.index[
                            tuple(
                                (-cell.model.keys[cell.indices[i]] - cell.model.keys[cell.indices[j]])
                                % 9
                            )
                        ]
                    ]
                    pts = np.array([u, v, q[k]])
                    t = obj.tensor(pts, packing=packing)
                    if packing == "weighted":
                        np.testing.assert_allclose(t, ref.tensor(pts, average=True), atol=1e-9, rtol=0)
                    result[:, k] -= np.einsum("abc,ia,ib->ic", t, amplitudes[:, i], amplitudes[:, j])
            all_forces = cell.phase.T @ result
            pred = all_forces[-1]
            np.testing.assert_allclose(pred.imag, 0, atol=1e-10)
            if label == "3x3":
                np.testing.assert_allclose(
                    pred.real.ravel(), probes.matrix[len(train.matrix) :] @ x, atol=1e-9
                )
            rel = np.linalg.norm(pred - target) / np.linalg.norm(target)
            partial = np.linalg.norm(result[-1, unseen] - measured[unseen]) / np.linalg.norm(
                measured[unseen]
            )
            residuals = np.linalg.norm(
                all_forces.real - response.reshape(6, 9, 6), axis=(1, 2)
            ) / np.linalg.norm(response.reshape(6, 9, 6), axis=(1, 2))
            np.testing.assert_allclose(residuals[-1], rel)
            print(label, packing, rel, partial, "all six", residuals)
            rows.append([label, packing, rel, partial, *residuals[:5]])
    with (OUT / "holdout.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "mesh",
                "packing",
                "relative_force_error",
                "six_new_wavevectors",
                *[f"p{i:03}" for i in range(5)],
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
    held_out()
