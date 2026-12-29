"""NbSe2 phonons on the 6×6×1 mesh against Fig. 7.16 of Fu's thesis.

    python -m dft.nbse2.compare_fig716

Reads the OUTCAR files in dft/thesis/nbse2{,_xx,_yy}/harmonic18/h0.01 and the
points and densities of states read from the vector artwork of the thesis.
Energies are in meV, unstable modes are negative. The path runs Γ, M, K, Γ with
the distance s in units of Γ–M. The strain of 1% along y softens this M most.
"""

from pathlib import Path

import numpy as np

from dft.joint_archive import read_archive
from irrephon import HarmonicModel
from irrephon.harmonic.dos import density_of_states

ROOT = Path(__file__).resolve().parent
KNOTS = np.array([0.0, 1.0, 1 + 1 / np.sqrt(3), 1 + np.sqrt(3)])
NODES = np.array([[0.0, 0, 0], [0, 0.5, 0], [-1 / 3, 2 / 3, 0], [0, 0, 0]])
MEV = 4.135667696  # meV per THz
FOLDERS = {"none": "nbse2", "xx": "nbse2_xx", "yy": "nbse2_yy"}


def rows(name):
    lines = [line.split(",") for line in (ROOT / "fig716" / name).read_text().split()[1:]]
    return {k: np.array([line[1:] for line in lines if line[0] == k], float) for k in FOLDERS}


def main():
    points, dos = rows("fu_points.csv"), rows("fu_dos.csv")
    table = []
    for strain, folder in FOLDERS.items():
        archive = read_archive(ROOT.parent / "thesis" / folder / "harmonic18/h0.01")
        fit = archive.fit()
        model = HarmonicModel(archive.plan.model.crystal, archive.pairs(fit))
        s, fu = points[strain][:, 0], points[strain][:, 1:]
        q = np.stack([np.interp(s, KNOTS, n) for n in NODES.T], axis=-1)
        ours = MEV * np.array([model.frequencies(k) for k in q])
        error = ours - fu
        soft = np.abs(s - 2 / 3) < 0.02
        rest = np.ones_like(error, bool)
        rest[soft, :2] = False
        print(f"strain {strain}: relative residual of the forces {float(fit.relative_residual):.1e}")
        print(f"  rms difference {np.sqrt((error**2).mean()):.2f}, without the two soft points {np.sqrt((error[rest] ** 2).mean()):.2f}")
        for name, x in (("2/3 of Γ–M", 2 / 3), ("M", 1.0)):
            i = np.abs(s - x).argmin()
            print(f"  two lowest at {name}: {ours[i, :2].round(1)}, Fu {fu[i, :2].round(1)}")
        energy, density = dos[strain].T
        states = density_of_states(model.crystal, model, (48, 48, 1), frequencies=np.linspace(-3, 9, 1201), sigma=0.05)
        grid, value = MEV * states.frequencies, states.total / MEV
        ratio = [np.trapezoid(np.where(x < 0, y, 0), x) for x, y in ((grid, value), (energy, density))]
        print(f"  unstable modes per cell {ratio[0]:.2f}, Fu {ratio[1]:.2f}")
        for low, high in ((16, 26), (26, 30)):
            peaks = [x[(x > low) & (x < high)][y[(x > low) & (x < high)].argmax()] for x, y in ((grid, value), (energy, density))]
            print(f"  highest peak between {low} and {high}: {peaks[0]:.1f}, Fu {peaks[1]:.1f}")
        table += [f"{strain},{a:.4f},{i + 1},{x:.2f},{y:.2f}" for a, u, v in zip(s, ours, fu) for i, (x, y) in enumerate(zip(u, v))]
    (ROOT / "fig716/comparison.csv").write_text("strain,s,band,irrephon,fu\n" + "\n".join(table) + "\n")


if __name__ == "__main__":
    main()
