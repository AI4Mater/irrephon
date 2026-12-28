"""Graphene dispersion on the 12×12 mesh against Fig. 3 of Fu et al.

    python -m dft.graphene.compare_fig3

Reads the 20 OUTCAR files in dft/thesis/graphene/harmonic12 and the curves and
points read from the vector artwork of the article. Frequencies are in cm⁻¹.
The path runs Γ, M, K, Γ with the distance s in units of Γ–M.
"""

from pathlib import Path

import numpy as np

from dft.joint_archive import read_archive
from irrephon import HarmonicModel

ROOT = Path(__file__).resolve().parent
KNOTS = np.array([0.0, 1.0, 1 + 1 / np.sqrt(3), 1 + np.sqrt(3)])
NODES = np.array([[0.0, 0, 0], [0.5, 0, 0], [1 / 3, 1 / 3, 0], [0, 0, 0]])
CM = 33.35641  # cm⁻¹ per THz


def main():
    archive = read_archive(ROOT.parent / "thesis/graphene/harmonic12")
    fit = archive.fit()
    model = HarmonicModel(archive.plan.model.crystal, archive.pairs(fit))

    def bands(s):
        q = np.stack([np.interp(s, KNOTS, n) for n in NODES.T], axis=-1)
        return CM * np.array([model.frequencies(k) for k in q])

    print(f"relative residual of the forces {float(fit.relative_residual):.1e}")
    curves = np.loadtxt(ROOT / "fig3/fu_curves.csv", delimiter=",", skiprows=1)
    s, fu = curves[:, 0], curves[:, 1:]
    ours = bands(s)
    error = ours - fu
    print("rms difference of the six bands ", np.sqrt((error**2).mean(0)).round(1))
    print("mean difference of the six bands", error.mean(0).round(1))
    s_points, points = np.loadtxt(ROOT / "fig3/fu_points.csv", delimiter=",", skiprows=1).T
    nearest = np.array([w[abs(w - p).argmin()] - p for w, p in zip(bands(s_points), points)])
    print(f"{len(points)} points, rms difference {np.sqrt((nearest**2).mean()):.1f}")
    for name, value in zip("ΓMK", bands(KNOTS[:3])):
        print(name, value.round(1))
    header = "s," + ",".join(f"irrephon_{i}" for i in range(1, 7)) + "," + ",".join(f"fu_{i}" for i in range(1, 7))
    np.savetxt(ROOT / "fig3/comparison.csv", np.c_[s, ours, fu], fmt=["%.5f"] + ["%.1f"] * 12, delimiter=",", header=header, comments="")


if __name__ == "__main__":
    main()
