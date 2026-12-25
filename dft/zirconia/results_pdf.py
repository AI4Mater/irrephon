"""Render the comparison CSV as a one-page companion to the dispersion."""
import csv

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from .table_iii import ROOT


def main():
    with (ROOT / "table_iii.csv").open() as stream:
        data = list(csv.reader(stream))[1:]
    errors = np.array([float(row[-1]) for row in data])
    if len(data) != 52:
        raise ValueError("expected 52 derivatives")
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(11.7, 8.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ink, blue, rust = "#142F46", "#126995", "#B9441E"

    def text(x, y, value, size=9, color=ink, bold=False, right=False):
        ax.text(x, y, value, fontsize=size, color=color, va="center",
                fontweight="bold" if bold else "normal", ha="right" if right else "left")

    text(.048, .945, "Cubic ZrO₂   /   Table III comparison", 19, bold=True)
    text(.048, .899, "52 harmonic derivatives in eV/Å²    •    Fu et al., Phys. Rev. B 100, 014303 (2019)    •    HS-BID without NAC", 10)
    text(.048, .86, f"Mean absolute difference   {abs(errors).mean():.4f}          "
         f"RMS   {np.mean(errors**2)**.5:.4f}          Maximum   {abs(errors).max():.4f}", 10, blue, True)
    for start, rows in ((.048, data[:26]), (.521, data[26:])):
        ax.add_patch(Rectangle((start-.005, .793), .436, .034, color=ink))
        columns = [0, .054, .115, .248, .333, .421]
        for j, title in enumerate(["Point", "Irrep", "Copies", "Fu", "Fit", "Fit − Fu"]):
            text(start+columns[j], .81, title, 9, "white", True, j >= 3)
        previous = None
        for i, (point, irrep, a, b, ref, fit, diff) in enumerate(rows):
            y = .779 - i*.0244
            if i % 2 == 0:
                ax.add_patch(Rectangle((start-.005, y-.0122), .436, .0244, color="#EDF4F7"))
            if previous != point:
                text(start, y, point, 9, blue, True)
            previous = point
            text(start+columns[1], y, irrep)
            text(start+columns[2], y, f"{a}, {b}")
            for j, val in enumerate([ref, fit, diff], 3):
                fmt = "+.3f" if j == 5 else ".3f"
                text(start+columns[j], y, format(float(val), fmt).replace("-", "−"), 9,
                     rust if j == 5 else ink, right=True)
    text(.048, .112, "Copies start at 0. The upper triangle contains each independent derivative once. Differences use unrounded fitted values.", 9)
    text(.048, .079, "Signs and oxygen copy order were aligned to Table III. The repeated blocks depend on that choice of basis.", 9)
    text(.048, .046, "The fit uses 12 static force calculations. Two separate 96-atom calculations test its predictions.", 9, blue)
    fig.savefig(ROOT / "table_iii.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
