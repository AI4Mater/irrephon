"""Draw the figures of the theory chapters. Run from the project root: python docs/figures.py"""

from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

from irrephon import (
    Crystal,
    HarmonicModel,
    band_structure,
    density_of_states,
    free_energy_curvature,
    phonon_scattering,
    scph_from_force_constants,
    thermal_properties,
)
from irrephon.harmonic.dynamical import central_force_model, little_group_matrices
from irrephon.symmetry.reduce import reduce_representation
from irrephon.symmetry.structure import diamond

OUT = Path(__file__).parent / "_static"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY, PALE = "#191919", "#666666", "#dcdcdc"

plt.rcParams.update({
    "font.size": 11, "font.family": "sans-serif", "axes.edgecolor": GREY, "axes.labelcolor": INK,
    "xtick.color": GREY, "ytick.color": GREY, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "svg.hashsalt": "irrephon", "figure.facecolor": "white",
    "mathtext.fontset": "cm",
})


def save(figure, name):
    figure.savefig(OUT / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def arrow(axis, start, end, color=INK, width=2, style="-|>"):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=13, lw=width, color=color,
                                   shrinkA=0, shrinkB=0, zorder=4))


def bare(axis):
    axis.set_aspect("equal")
    axis.axis("off")


# Diatomic chain, as in chapter 0
K, M1, M2 = 5.0, 23.0, 35.5


def chain(q, springs=(K,)):
    """Frequencies in THz. springs[n] joins atoms 2n+1 half-cells apart."""
    diagonal, off = 0, 0
    for n, k in enumerate(springs):
        diagonal += 2 * k
        off -= k * (np.exp(2j * np.pi * q * n) + np.exp(-2j * np.pi * q * (n + 1)))
    matrix = np.array([[diagonal / M1, off / np.sqrt(M1 * M2)], [np.conj(off) / np.sqrt(M1 * M2), diagonal / M2]])
    return 15.633302 * np.sqrt(abs(np.linalg.eigvalsh(matrix)))


def draw_atoms(axis, y, shifts, cells=4, springs=True):
    x = np.arange(2 * cells) * 1.0
    moved = x + shifts
    if springs:
        for a, b in pairwise(moved):
            t = np.linspace(0, 1, 60)
            axis.plot(a + (b - a) * t, y + 0.09 * np.sin(8 * np.pi * t) * (t > .22) * (t < .78), color=GREY, lw=1)
    for k, (start, end) in enumerate(zip(x, moved, strict=True)):
        axis.add_patch(Circle((end, y), 0.17 if k % 2 == 0 else 0.23, color=BLUE if k % 2 == 0 else ORANGE, zorder=3))
        if abs(end - start) > 0.01:
            arrow(axis, (end, y + 0.38), (end + 1.5 * (end - start), y + 0.38), width=1.5)


def chain_figure():
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=[1.25, 1])
    patterns = [
        ("at rest", np.zeros(8)),
        ("acoustic, $q=0$", np.full(8, 0.2)),
        ("optical, $q=0$", np.tile([0.24, -0.16], 4)),
        ("light atoms, $q=1/2$", np.tile([0.24, 0, -0.24, 0], 2)),
        ("heavy atoms, $q=1/2$", np.tile([0, 0.24, 0, -0.24], 2)),
    ]
    for row, (name, shift) in enumerate(patterns):
        y = -1.35 * row
        draw_atoms(left, y, shift)
        left.text(-0.6, y, name, ha="right", va="center")
    for x in (-0.5, 1.5):
        left.plot([x, x], [-0.45, 0.62], color=GREY, lw=1, ls=":")
    left.text(0.5, 0.75, "one cell", ha="center", color=GREY)
    left.set(xlim=(-4.6, 7.8), ylim=(-6, 1.2))
    bare(left)
    q = np.linspace(-0.5, 0.5, 201)
    bands = np.array([chain(x) for x in q])
    right.plot(q, bands[:, 1], color=ORANGE)
    right.plot(q, bands[:, 0], color=BLUE)
    right.text(0, bands[100, 1] - 0.9, "optical", ha="center")
    right.text(0.13, 2.0, "acoustic")
    right.set(xlabel="wavevector $q$", ylabel="frequency (THz)", xlim=(-0.5, 0.5), ylim=(0, None), xticks=[-0.5, 0, 0.5])
    right.set_xticklabels([r"$-\frac{1}{2}$", r"$0$", r"$\frac{1}{2}$"])
    save(figure, "chain")


def waves_figure():
    figure, axes = plt.subplots(3, 1, figsize=(7.6, 4.2))
    x = np.linspace(-0.4, 8.4, 400)
    for axis, (q, label, n) in zip(axes, ((1 / 2, "$q=1/2$", 2), (1 / 3, "$q=1/3$", 3), (1 / 4, "$q=1/4$", 4)), strict=True):
        axis.add_patch(Rectangle((-0.35, -1.35), n, 2.7, color="#e6f0fc", zorder=0))
        axis.plot(x, np.cos(2 * np.pi * q * x), color=PALE)
        cells = np.arange(9)
        values = np.cos(2 * np.pi * q * cells)
        axis.vlines(cells, 0, values, color=BLUE, lw=1.5)
        axis.plot(cells, values, "o", color=BLUE, ms=8)
        axis.axhline(0, color=GREY, lw=0.8)
        axis.text(-0.7, 0, label, ha="right", va="center")
        axis.text(8.75, 0, f"repeats after {n} cells", va="center")
        axis.set(xlim=(-0.7, 8.7), ylim=(-1.4, 1.4))
        axis.axis("off")
    save(figure, "waves")


TRIANGLE = np.array([[0, 1], [-np.sqrt(3) / 2, -0.5], [np.sqrt(3) / 2, -0.5]])


def triangle_figure():
    figure, axes = plt.subplots(1, 4, figsize=(10, 2.9))
    turn = np.stack([-TRIANGLE[:, 1], TRIANGLE[:, 0]], axis=1)
    # Two partners of the vibrating E pair: even and odd under the vertical mirror
    even = np.array([[0, 1], [np.sqrt(3) / 2, -0.5], [-np.sqrt(3) / 2, -0.5]])
    odd = np.array([[-1, 0], [0.5, np.sqrt(3) / 2], [0.5, -np.sqrt(3) / 2]])
    modes = [("$A_1$: breathing", TRIANGLE), ("$A_2$: rotation", turn), ("$E$: partner 1", odd), ("$E$: partner 2", even)]
    for axis, (name, u) in zip(axes, modes, strict=True):
        axis.add_patch(Polygon(TRIANGLE, fill=False, ec=PALE, lw=2))
        axis.plot([0, 0], [-1.0, 1.75], color=GREY, lw=1, ls=":")
        for r, d in zip(TRIANGLE, u, strict=True):
            axis.add_patch(Circle(r, 0.13, color=BLUE, zorder=5))
            arrow(axis, r, r + 0.62 * d, ORANGE)
        axis.set_title(name, fontsize=11)
        axis.set(xlim=(-1.65, 1.65), ylim=(-1.35, 1.8))
        bare(axis)
    save(figure, "triangle")


def star_figure():
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    angles = np.pi / 3 * np.arange(6)
    corners = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    middles = (corners + np.roll(corners, -1, axis=0)) / 2
    general = []
    for angle in angles:
        for sign in (1, -1):
            t = angle + sign * 0.2
            general.append([0.62 * np.cos(t), 0.62 * np.sin(t)])
    data = [
        ("general point", np.array(general), "star of 12, little group of 1"),
        ("M", middles, "star of 3, little group of 4"),
        ("K", corners, "star of 2, little group of 6"),
    ]
    for axis, (name, points, text) in zip(axes, data, strict=True):
        axis.add_patch(Polygon(corners, fill=False, ec=GREY, lw=1.5))
        axis.plot(0, 0, "+", color=GREY, ms=9)
        axis.text(0.05, -0.16, r"$\Gamma$", color=GREY)
        if name == "K":
            colors = [BLUE, ORANGE] * 3
        elif name == "M":
            colors = [BLUE, ORANGE, AQUA] * 2
        else:
            colors = [BLUE] * 12
        axis.scatter(points[:, 0], points[:, 1], c=colors, s=75, zorder=4)
        axis.set_title(name, fontsize=11)
        axis.text(0, -1.17, text, ha="center")
        axis.set(xlim=(-1.15, 1.15), ylim=(-1.25, 1.0))
        bare(axis)
    save(figure, "stars")


def error_figure():
    figure, axis = plt.subplots(figsize=(6, 3.7))
    h = np.logspace(-3, -0.4, 200)
    truncation, noise = 40 * h**2, 1e-4 / h**2
    axis.loglog(h, truncation + noise, color=INK, lw=2)
    axis.loglog(h, truncation, color=BLUE, ls="--")
    axis.loglog(h, noise, color=ORANGE, ls="--")
    best = h[np.argmin(truncation + noise)]
    axis.plot(best, (truncation + noise).min(), "o", color=INK, ms=8)
    axis.annotate("best amplitude", (best, (truncation + noise).min()), (best, 2.5), ha="center",
                  arrowprops={"arrowstyle": "-", "color": GREY})
    axis.text(0.0055, 12, r"force noise $\propto 1/h^2$")
    axis.text(0.24, 0.55, r"truncation $\propto h^2$", ha="left")
    axis.set(xlabel="displacement amplitude $h$ (Å)", ylabel="error of the derivative (arb. units)",
             xlim=(3e-3, 1), ylim=(1e-2, 30))
    save(figure, "error")


def tail_figure():
    figure, axis = plt.subplots(figsize=(6, 3.5))
    h = np.array([0.1, 0.2, 0.3, 0.4])
    values = -((np.sin(h) / h) ** 3)
    slope, intercept = np.polyfit(h**2, values, 1)
    x = np.linspace(0, 0.18, 50)
    axis.plot(x, intercept + slope * x, color=BLUE)
    axis.plot(h**2, values, "o", color=BLUE, ms=8)
    axis.plot(0, intercept, "o", mfc="white", mec=ORANGE, mew=2, ms=10, clip_on=False, zorder=5)
    axis.annotate(f"$h=0$: {intercept:.3f}".replace("-", "−"), (0, intercept), (0.012, -0.955), va="center",
                  arrowprops={"arrowstyle": "-", "color": GREY, "shrinkB": 7})
    for a, b in zip(h, values, strict=True):
        axis.text(a * a + 0.004, b - 0.006, f"$h={a}$", color=GREY, fontsize=10)
    axis.set(xlabel="$h^2$", ylabel="central difference", xlim=(0, 0.19), ylim=(-1.012, -0.91))
    save(figure, "tail")


def folding_figure():
    springs = np.array([5.0, -0.9, 0.55, 0.25])
    q = np.linspace(0, 0.5, 201)
    exact = np.array([chain(x, springs) for x in q])
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for axis, n in zip(axes, (2, 4, 8), strict=True):
        # Fold every spring into the supercell of n cells, then use the shortest image.
        folded = np.zeros(n)
        for m, k in enumerate(springs):
            length = 2 * m + 1
            image = min(length % (2 * n), 2 * n - length % (2 * n))
            folded[(image - 1) // 2] += k
        bands = np.array([chain(x, folded) for x in q])
        for j in range(2):
            axis.plot(q, exact[:, j], color=PALE, lw=5, label="exact" if j == 0 else None)
            axis.plot(q, bands[:, j], color=BLUE, label="interpolated" if j == 0 else None)
        mesh = np.arange(n // 2 + 1) / n
        points = np.array([chain(x, springs) for x in mesh])
        axis.plot(np.repeat(mesh, 2), points.ravel(), "o", color=ORANGE, ms=8, label="measured", clip_on=False, zorder=5)
        axis.set_title(f"{n} cells", fontsize=11)
        axis.set(xlabel="wavevector $q$", xlim=(0, 0.5), ylim=(0, 14), xticks=[0, 0.25, 0.5])
    axes[0].set_ylabel("frequency (THz)")
    axes[0].legend(frameon=False, loc=(0.4, 0.0), fontsize=10)
    save(figure, "folding")


def loto_figure():
    figure, axes = plt.subplots(2, 1, figsize=(8.4, 3.6))
    x = np.arange(13) * 1.5
    for axis, longitudinal in zip(axes, (False, True), strict=True):
        for a, w in zip(x, np.cos(2 * np.pi * np.arange(13) / 12), strict=True):
            for y, sign in ((0.9, 1), (-0.9, -1)):
                step = 0.95 * w * sign * (np.array([1, 0]) if longitudinal else np.array([0, 1]))
                axis.add_patch(Circle((a, y), 0.16, color=BLUE if sign > 0 else ORANGE, zorder=5))
                if abs(w) > 0.3:
                    arrow(axis, np.array([a, y]), np.array([a, y]) + step, width=1.4)
        if longitudinal:
            for a, sign in ((4.5, "+"), (13.5, "−")):
                axis.text(a, 0, sign, fontsize=22, ha="center", va="center", color=GREY)
        title = "longitudinal: charge piles up and pushes back" if longitudinal else "transverse: no charge builds up"
        axis.set_title(title, fontsize=11)
        axis.text(-1.3, 0.9, "ions +", ha="right", va="center")
        axis.text(-1.3, -0.9, "ions −", ha="right", va="center")
        arrow(axis, (19.4, 0), (21.6, 0), GREY, 1.5)
        axis.text(21.9, 0, "$k$", va="center", color=GREY)
        axis.set(xlim=(-3, 22.6), ylim=(-2.0, 2.0))
        bare(axis)
    save(figure, "loto")


def vertex(axis, legs, title, caption):
    for start, end, color, label, offset in legs:
        axis.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=2)
        middle = (np.array(start) * 0.45 + np.array(end) * 0.55)
        direction = np.array(end) - np.array(start)
        arrow(axis, middle - 0.03 * direction, middle + 0.03 * direction, color)
        axis.text(middle[0] + offset[0], middle[1] + offset[1], label, ha="center", va="center")
    axis.plot(0, 0, "o", color=INK, ms=8, zorder=5)
    axis.set_title(title, fontsize=11)
    axis.text(0, -1.25, caption, ha="center")
    axis.set(xlim=(-1.3, 1.3), ylim=(-1.4, 1.05))
    bare(axis)


def scattering_figure():
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    vertex(axes[0], [((-1.1, 0), (0, 0), BLUE, "$q$", (0, 0.2)), ((0, 0), (0.95, 0.75), ORANGE, "$p$", (-0.12, 0.2)),
                     ((0, 0), (0.95, -0.75), ORANGE, "$q-p$", (0.36, 0.1))], "decay", "$f=f_a+f_b$")
    vertex(axes[1], [((-1.05, 0.75), (0, 0), BLUE, "$q$", (0.12, 0.2)), ((-1.05, -0.75), (0, 0), AQUA, "$p$", (0.15, -0.18)),
                     ((0, 0), (1.1, 0), ORANGE, "$q+p$", (0, 0.2))], "absorption", "$f+f_a=f_b$")
    axis = axes[2]
    axis.add_patch(Rectangle((-0.6, -0.6), 1.2, 1.2, fill=False, ec=GREY, lw=1.5))
    a, b = np.array([0.45, 0.12]), np.array([0.4, 0.25])
    arrow(axis, (0, 0), a, BLUE)
    arrow(axis, a, a + b, AQUA)
    arrow(axis, (0, 0), a + b - [1.2, 0], ORANGE)
    arrow(axis, a + b, a + b - [1.2, 0], GREY, 1.2)
    axis.text(0.25, -0.08, "$q$", ha="center")
    axis.text(0.79, 0.16, "$p$", ha="center")
    axis.text(0.25, 0.44, "$G$", ha="center", color=GREY)
    axis.text(-0.27, -0.17, "$q+p-G$", ha="center")
    axis.set_title("Umklapp", fontsize=11)
    axis.text(0, -1.0, "the sum leaves the zone\nand is folded back", ha="center", va="center")
    axis.set(xlim=(-1.0, 1.15), ylim=(-1.2, 0.85))
    bare(axis)
    save(figure, "scattering")


def expansion_figure():
    """Quasiharmonic chain of chapter 5: free energy against strain, and the minimum against temperature."""
    h, boltzmann, cubic = 4.135667696e-3, 8.617333e-5, -15.0
    rest = np.array([chain((n + 0.5) / 100) for n in range(100)])
    s = np.linspace(-0.006, 0.022, 1401)
    static = 4 * K * s**2 + 8 * cubic * s**3 / 3

    def free(t):
        f = rest[..., None] * np.sqrt(1 + 2 * cubic * s / K)
        thermal = boltzmann * t * np.log(1 - np.exp(-h * f / (boltzmann * t))) if t else 0
        return static + (h * f / 2 + thermal).sum(axis=(0, 1)) / len(rest)

    def minimum(t):
        return np.interp(0, np.gradient(free(t), s), s)

    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    left.plot(100 * s, 1000 * static, color=GREY, ls="--", lw=1.5)
    left.text(1.72, 7.6, "at rest", color=GREY, ha="right")
    for t, color in ((0, AQUA), (400, BLUE), (800, ORANGE)):
        energy, best = free(t), minimum(t)
        start = np.interp(0, s, energy)
        left.plot(100 * s, 1000 * (energy - start), color=color)
        left.plot(100 * best, 1000 * (np.interp(best, s, energy) - start), "o", color=color)
        left.text(2.22, 1000 * (energy[-1] - start), f"{t} K", color=color, va="center")
        right.plot(t, 100 * best, "o", color=color, zorder=3)
    grid = np.linspace(0, 800, 41)
    right.plot(grid, [100 * minimum(t) for t in grid], color=INK)
    left.set(xlabel="strain (%)", ylabel="$F(T,s)-F(T,0)$ (meV per cell)", xlim=(-0.6, 2.2), ylim=(-4, 9))
    right.set(xlabel="temperature (K)", ylabel="strain at the minimum (%)", xlim=(0, 820), ylim=(0, 1.3))
    figure.tight_layout()
    save(figure, "expansion")


def workflow_figure():
    figure, axis = plt.subplots(figsize=(10, 3.7))
    boxes = {
        "crystal": (0, 1, "crystal,\nmesh of\nwavevectors"), "count": (2.1, 1, "count\nirreducible\nderivatives"),
        "design": (4.2, 1, "choose\ndisplaced\nsupercells"), "forces": (6.3, 1, "calculate\nforces"),
        "fit": (8.4, 1, "fit and\ncheck"), "phonons": (4.2, -1, "phonon\nfrequencies"),
        "strain": (6.3, -1, "thermal\nexpansion"), "transport": (8.4, -1, "linewidths,\nconductivity"),
    }
    for name, (x, y, text) in boxes.items():
        color = ORANGE if name == "forces" else BLUE if y > 0 else AQUA
        axis.add_patch(Rectangle((x - 0.8, y - 0.6), 1.6, 1.2, fc="white", ec=color, lw=2))
        axis.text(x, y, text, ha="center", va="center")
    for x in (0, 2.1, 4.2, 6.3):
        arrow(axis, (x + 0.85, 1), (x + 1.25, 1), GREY, 1.5)
    arrow(axis, (8.4, 0.35), (8.4, -0.35), GREY, 1.5)
    axis.plot([4.2, 8.4], [0, 0], color=GREY, lw=1.5)
    for x in (4.2, 6.3):
        arrow(axis, (x, 0), (x, -0.35), GREY, 1.5)
    for x, y, text in ((0, 1.8, "Chapter 1"), (2.1, 1.8, "Chapter 2"), (6.3, 1.8, "Chapter 3"),
                       (4.2, -1.8, "Chapters 1 and 4"), (6.3, -1.8, "Chapter 5"), (8.4, -1.8, "Chapter 6")):
        axis.text(x, y, text, ha="center", va="center", color=GREY)
    axis.set(xlim=(-0.9, 9.3), ylim=(-2, 2))
    bare(axis)
    save(figure, "workflow")


def triangle_bases():
    """Springs and one mirror of the triangle, and the bases of the linear algebra page."""
    angles = np.radians([90, 210, 330])

    def pattern(directions):
        return np.stack([np.cos(directions), np.sin(directions)], axis=1).ravel() / np.sqrt(3)

    corners = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    phi = np.zeros((6, 6))
    for i, j in ((0, 1), (1, 2), (0, 2)):
        bond = (corners[j] - corners[i]) / np.sqrt(3)
        stretch = np.zeros(6)
        stretch[2 * j:2 * j + 2], stretch[2 * i:2 * i + 2] = bond, -bond
        phi += 2 * np.outer(stretch, stretch)
        # The spring towards the centre of atom i or j, each atom once
        k = 3 - i - j
        stretch = np.zeros(6)
        stretch[2 * k:2 * k + 2] = corners[k]
        phi += np.outer(stretch, stretch)
    line = angles[1]
    mirror = np.array([[np.cos(2 * line), np.sin(2 * line)], [np.sin(2 * line), -np.cos(2 * line)]])
    gamma = np.zeros((6, 6))
    for atom, image in enumerate((2, 1, 0)):
        gamma[2 * image:2 * image + 2, 2 * atom:2 * atom + 2] = mirror
    half = np.pi / 2
    singles = [pattern(angles), pattern(angles + half)]
    shift = np.array([pattern(0 * angles), pattern(0 * angles + half)]).T
    vibration = np.array([pattern(3 * half - angles), pattern(2 * half - angles)]).T

    def turned(degrees):
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        return np.array([[c, -s], [s, c]])

    c, s = np.cos(np.radians(35)), np.sin(np.radians(35))
    split = np.column_stack([*singles, (c * shift + s * vibration) @ turned(20), (c * vibration - s * shift) @ turned(65)])
    aligned = np.column_stack([*singles, shift, vibration])
    return phi, gamma, [np.eye(6), split, aligned, aligned[:, [0, 1, 2, 4, 3, 5]]]


def blocks_figure():
    phi, gamma, bases = triangle_bases()
    titles = ["1. atoms", "2. split", "3. aligned", "4. sorted"]
    outlines = {
        (0, 1): [(0, 1), (1, 1), (2, 2), (4, 2)], (0, 2): [(0, 1), (1, 1), (2, 2), (4, 2)], (0, 3): [(0, 1), (1, 1), (2, 4)],
        (1, 1): [(0, 1), (1, 1), (2, 4)], (1, 2): [(0, 1), (1, 1), (2, 4)], (1, 3): [(0, 1), (1, 1), (2, 2), (4, 2)],
    }
    figure, axes = plt.subplots(2, 4, figsize=(11.4, 6.1))
    for row, (matrix, limit, name) in enumerate(((gamma, 1.0, r"mirror $U^T\Gamma U$"), (phi, 5.0, r"springs $U^T\Phi U$"))):
        for column, basis in enumerate(bases):
            axis = axes[row, column]
            table = basis.T @ matrix @ basis
            axis.imshow(table, cmap="RdBu", vmin=-limit, vmax=limit)
            for i in range(6):
                for j in range(6):
                    if abs(table[i, j]) > 5e-3:
                        axis.text(j, i, f"{table[i, j]:.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=8,
                                  color="white" if abs(table[i, j]) > 0.62 * limit else INK)
            for start, size in outlines.get((row, column), []):
                axis.add_patch(Rectangle((start - 0.47, start - 0.47), size - 0.06, size - 0.06, fill=False, ec=ORANGE, lw=2))
            axis.set_xticks([])
            axis.set_yticks([])
            for side in axis.spines.values():
                side.set_color(PALE)
            if row == 0:
                axis.set_title(titles[column], fontsize=12, pad=8)
            if column == 0:
                axis.set_ylabel(name, fontsize=11.5)
    figure.tight_layout(h_pad=1.2, w_pad=1.2)
    save(figure, "blocks")


def two_steps_figure():
    """Force constants of a rocksalt supercell in atoms, waves and irreps."""
    from irrephon import Crystal
    from irrephon.harmonic.dynamical import central_force_model, symmetry_adapted_basis

    d = 2.82
    crystal = Crystal(d * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3], [22.99, 35.45])
    pairs = central_force_model(crystal, bond=d, stiffness=2.0) + central_force_model(crystal, bond=d * np.sqrt(2), stiffness=0.5)
    cells = np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1).T
    large = np.zeros((48, 48))
    for a, cell in enumerate(cells):
        for pair in pairs:
            b = int(np.ravel_multi_index((cell + pair.cell) % 2, (2, 2, 2)))
            i, j = 6 * a + 3 * pair.kappa, 6 * b + 3 * pair.kappa_prime
            large[i:i + 3, j:j + 3] += pair.phi
    bloch = np.kron(np.exp(1j * np.pi * cells @ cells.T) / np.sqrt(8), np.eye(6))
    local, sizes = np.zeros((48, 48), dtype=complex), []
    for n, cell in enumerate(cells):
        columns = []
        for irrep in symmetry_adapted_basis(crystal, cell / 2):
            for partner in range(irrep.dimension):
                columns.append(irrep.basis[:, partner::irrep.dimension])
                sizes.append(irrep.multiplicity)
        local[6 * n:6 * n + 6, 6 * n:6 * n + 6] = np.column_stack(columns)
    names = [r"$\Gamma$" if not c.any() else "$X$" if c.sum() == 2 else "$L$" for c in cells]
    figure, axes = plt.subplots(1, 3, figsize=(11.4, 4.2))
    titles = ("atoms", "waves", "waves and irreps")
    for axis, basis, title, outline in zip(axes, (np.eye(48), bloch, bloch @ local), titles, ([], [6] * 8, sizes), strict=True):
        table = abs(basis.conj().T @ large @ basis)
        axis.imshow(np.where(table > 1e-9, 0.18 + 0.82 * np.sqrt(table / table.max()), 0), cmap="Blues", vmin=0, vmax=1.15)
        start = 0
        for size in outline:
            axis.add_patch(Rectangle((start - 0.5, start - 0.5), size, size, fill=False, ec=ORANGE, lw=1.1))
            start += size
        axis.set_title(title, fontsize=12, pad=8)
        axis.set_yticks([])
        axis.set_xticks([] if not outline else 6 * np.arange(8) + 2.5)
        if outline:
            axis.set_xticklabels(names, fontsize=11)
        axis.tick_params(length=0)
        for side in axis.spines.values():
            side.set_color(GREY)
    figure.tight_layout(w_pad=2)
    save(figure, "two_steps")


def ellipse_figure():
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    angle = np.linspace(0, 2 * np.pi, 300)
    circle = np.array([np.cos(angle), np.sin(angle)])
    for axis, design, title in zip(axes, ([[1, 1], [1, -1]], [[1, 1], [1, 0.9]]), ("good design", "poor design"), strict=True):
        u, s, vt = np.linalg.svd(np.array(design))
        axis.plot([-2.1, 2.1], [0, 0], color=PALE, lw=1, zorder=0)
        axis.plot([0, 0], [-1.7, 1.7], color=PALE, lw=1, zorder=0)
        axis.plot(*circle, color=ORANGE, lw=2)
        axis.plot(*(np.array(design) @ circle), color=BLUE, lw=2)
        for k in range(2):
            tip = s[k] * u[:, k] * (1 if u[0, k] >= 0 else -1)
            if s[k] > 0.2:
                arrow(axis, (0, 0), tip, BLUE)
        first = s[0] * u[:, 0] * (1 if u[0, 0] >= 0 else -1)
        axis.text(first[0] + 0.08, first[1] + 0.1, f"$s_1={s[0]:.2f}$", color=INK, fontsize=11)
        if s[1] > 0.2:
            second = s[1] * u[:, 1] * (1 if u[0, 1] >= 0 else -1)
            axis.text(second[0] + 0.1, second[1] - 0.12, f"$s_2={s[1]:.2f}$", color=INK, fontsize=11, va="top")
        else:
            axis.annotate(f"$s_2={s[1]:.2f}$", xy=(0.3, 0.24), xytext=(1.0, -0.9), color=INK, fontsize=11,
                          arrowprops={"arrowstyle": "-", "color": GREY})
        axis.set_title(title, fontsize=12)
        axis.set(xlim=(-2.2, 2.5), ylim=(-1.75, 1.85))
        bare(axis)
    figure.tight_layout()
    save(figure, "ellipse")


def schur_figure():
    """Rocksalt X force-constant matrix in Cartesian vs symmetry-adapted irrep basis."""
    U_X = np.zeros((6, 6))
    U_X[2, 0] = U_X[5, 1] = U_X[0, 2] = U_X[3, 3] = U_X[1, 4] = U_X[4, 5] = 1.0
    S = np.zeros((6, 6))
    S[0:2, 0:2] = [[5.5, -3.2], [-3.2, 4.5]]
    for off in (2, 4):
        S[off:off + 2, off:off + 2] = [[4.2, 2.4], [2.4, 3.8]]
    cart = U_X @ S @ U_X.T
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.1))
    vmax = max(np.max(np.abs(cart)), np.max(np.abs(S)))
    cart_lbl = [r"$\mathrm{Na}_x$", r"$\mathrm{Na}_y$", r"$\mathrm{Na}_z$",
                r"$\mathrm{Cl}_x$", r"$\mathrm{Cl}_y$", r"$\mathrm{Cl}_z$"]
    sym_lbl = [r"$\mathrm{Na}_z$", r"$\mathrm{Cl}_z$", r"$\mathrm{Na}_x$",
               r"$\mathrm{Cl}_x$", r"$\mathrm{Na}_y$", r"$\mathrm{Cl}_y$"]
    for ax, mat, lbl, title, blocks in (
        (ax1, cart, cart_lbl, r"Cartesian basis $\Phi(X)$", []),
        (ax2, S, sym_lbl, r"Symmetry basis $U^\dagger \Phi(X) U$", [(0, 2, BLUE), (2, 2, AQUA), (4, 2, AQUA)]),
    ):
        ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax)
        for i in range(6):
            for j in range(6):
                if abs(mat[i, j]) > 0.05:
                    txt = f"${mat[i, j]:.1f}$"
                    ax.text(j, i, txt, ha="center", va="center",
                            color="white" if abs(mat[i, j]) > 0.6 * vmax else INK, fontsize=9.5)
        for start, size, col in blocks:
            ax.add_patch(Rectangle((start - 0.48, start - 0.48), size - 0.04, size - 0.04,
                                   fill=False, ec=col, lw=2.6))
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(lbl)
        ax.set_yticklabels(lbl)
        ax.set_title(title, fontsize=11.5, pad=8)
    fig.tight_layout()
    save(fig, "schur")


def nonsymmorphic_figure():
    """Glide-protected band sticking vs glide-broken gap on a 1D zigzag chain."""
    q = np.linspace(0, 0.5, 201)
    k1, k2, m = 6.0, 0.8, 12.011
    thz = 15.633302
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.3), width_ratios=[1.2, 1.2, 0.95])
    for ax, dk, title in (
        (ax1, 0.0, r"Glide preserved ($\Delta K = 0$)"),
        (ax2, 1.5, r"Glide broken ($\Delta K = 1.5\ \mathrm{eV/\AA^2}$)"),
    ):
        diag = 2 * k1 + 2 * k2 * (1 - np.cos(2 * np.pi * q))
        off = np.abs(-(k1 + dk) - (k1 - dk) * np.exp(-2j * np.pi * q))
        w_lo = thz * np.sqrt(np.maximum(0, (diag - off) / m))
        w_hi = thz * np.sqrt(np.maximum(0, (diag + off) / m))
        ax.plot(q, w_lo, color=BLUE, label=r"$\lambda_+ = +e^{-i\pi q}$")
        ax.plot(q, w_hi, color=ORANGE, label=r"$\lambda_- = -e^{-i\pi q}$")
        ax.plot(0.5, w_lo[-1], "o", color=BLUE, ms=6)
        ax.plot(0.5, w_hi[-1], "o", color=ORANGE, ms=6)
        ax.set(xlabel=r"wavevector $q$", xlim=(0, 0.5), ylim=(0, 26), xticks=[0, 0.25, 0.5])
        ax.set_xticklabels([r"$0$", r"$\frac{1}{4}$", r"$\frac{1}{2}$"])
        ax.set_title(title, fontsize=10.5)
    ax1.set_ylabel(r"frequency $f$ (THz)")
    ax1.legend(frameon=False, fontsize=9.5, loc="lower right")
    # Unit circle of glide eigenvalues at q = 1/2
    th = np.linspace(0, 2 * np.pi, 200)
    ax3.plot(np.cos(th), np.sin(th), color=PALE, lw=1.5)
    ax3.axhline(0, color=PALE, lw=1)
    ax3.axvline(0, color=PALE, lw=1)
    arrow(ax3, (0, 0), (0, -1), BLUE, 2.5)
    arrow(ax3, (0, 0), (0, 1), ORANGE, 2.5)
    arrow(ax3, (0, 0), (-1, 0), GREY, 1.8)
    ax3.text(0.14, -0.82, r"$\lambda_+ = -i$", color=BLUE, fontsize=10)
    ax3.text(0.14, 0.78, r"$\lambda_- = +i$", color=ORANGE, fontsize=10)
    ax3.text(-0.98, 0.14, r"$g^2 = -1$", color=GREY, fontsize=10)
    ax3.set_title(r"Phase circle at $q = \frac{1}{2}$", fontsize=10.5)
    ax3.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
    bare(ax3)
    fig.tight_layout()
    save(fig, "nonsymmorphic")


def hierarchy_figure():
    """Fu PRB Table II cubic ZrO2 hierarchical supercells and DFT cost scaling."""
    p = 2.5
    basis = 3
    points = [
        (r"$\Gamma$", 1, 2, True, r"$L$"),
        (r"$L$", 2, 4, False, ""),
        (r"$X$", 2, 2, True, r"$A$"),
        (r"$A$", 4, 4, False, ""),
        (r"$\Delta$", 4, 2, False, ""),
        (r"$W$", 4, 2, False, ""),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6), width_ratios=[1.15, 1])
    y_pos = np.arange(len(points) + 1)[::-1]
    ax1.barh(y_pos[0], 96, color="#fdeae0", edgecolor=ORANGE, lw=1.6, height=0.6)
    ax1.text(98, y_pos[0], r"SS-BID ($96$ atoms, $2$ runs)", va="center", fontsize=9.5)
    for idx, (lbl, det, runs, carried, carrier) in enumerate(points, 1):
        atoms = det * basis
        ax1.barh(y_pos[idx], atoms, color="#f3f5f7" if carried else "#e3f0fd",
                 edgecolor=GREY if carried else BLUE, ls="--" if carried else "-", lw=1.6, height=0.6)
        note = rf"${atoms}$ atoms (carried by {carrier})" if carried else rf"${atoms}$ atoms, ${runs}$ runs"
        ax1.text(atoms + 2.5, y_pos[idx], note, va="center", fontsize=9.5, color=GREY if carried else INK)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(["Full"] + [x[0] for x in points])
    ax1.set(xlabel="atoms per supercell", xlim=(0, 162))
    ax1.set_title(r"$\mathrm{ZrO}_2$ minimum cells ($|\det S|$)", fontsize=11)

    ss = 2 * 96**p
    hs_alone = sum(runs * (det * basis) ** p for _, det, runs, _, _ in points)
    hs_over = sum(runs * (det * basis) ** p for _, det, runs, carried, _ in points if not carried)
    lid = 4 * 3**p + 24 * 6**p + 44 * 12**p
    names = ["SS-BID\n(2 runs)", "HS-LID\n(72 runs)", "HS-BID alone\n(16 runs)", "HS-BID over.\n(12 runs)"]
    vals = [ss / hs_over, lid / hs_over, hs_alone / hs_over, 1.0]
    cols = [ORANGE, GREY, BLUE, AQUA]
    ax2.barh(range(4)[::-1], vals, color=cols, height=0.55)
    ax2.set_xscale("log")
    for i, v in enumerate(vals):
        fmt = f"{v:.2f}" if v < 2 else f"{v:.1f}"
        ax2.text(v * 1.18, 3 - i, rf"${fmt}\times$", va="center", fontsize=10)
    ax2.set_yticks(range(4)[::-1])
    ax2.set_yticklabels(names)
    ax2.set(xlabel=r"relative DFT cost ($\propto N_{\mathrm{atoms}}^{2.5}$)", xlim=(0.7, max(vals) * 3.5))
    ax2.set_title("Cost relative to overbundled HS-BID", fontsize=11)
    fig.tight_layout()
    save(fig, "hierarchy")


def wignerseitz_figure():
    """2D Wigner-Seitz shortest images and boundary ties for square 4x4 and hexagonal 3x3."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0))
    configs = [
        (ax1, np.eye(2), 4, (2, 2), r"Square $4\times 4$: corner tie ($|\mathcal{I}_R|=4$)"),
        (ax2, np.array([[1.0, 0.5], [0.0, np.sqrt(3) / 2]]), 3, (1, 1), r"Hexagonal $3\times 3$: corner tie ($|\mathcal{I}_R|=3$)"),
    ]
    for ax, A, n, (rx, ry), title in configs:
        # Compute Voronoi cell by half-plane clipping
        poly = np.array([[-6, -6], [6, -6], [6, 6], [-6, 6]], float)
        for m in range(-2, 3):
            for k in range(-2, 3):
                if m == 0 and k == 0:
                    continue
                v = A @ np.array([n * m, n * k])
                lim = 0.5 * (v @ v)
                nxt = []
                for i in range(len(poly)):
                    p1, p2 = poly[i], poly[(i + 1) % len(poly)]
                    d1, d2 = v @ p1 - lim, v @ p2 - lim
                    if d1 <= 1e-9:
                        nxt.append(p1)
                    if (d1 < -1e-9 and d2 > 1e-9) or (d1 > 1e-9 and d2 < -1e-9):
                        t = d1 / (d1 - d2)
                        nxt.append(p1 + t * (p2 - p1))
                poly = np.array(nxt)
        ax.add_patch(Polygon(poly, fc="#e8f3fe", ec=BLUE, lw=1.8, zorder=1))
        for i in range(-4, 5):
            for j in range(-4, 5):
                p = A @ np.array([i, j])
                if abs(p[0]) <= 3.6 and abs(p[1]) <= 3.6:
                    ax.plot(p[0], p[1], "o", color=PALE, ms=3, zorder=2)
        copies = []
        for m in range(-2, 3):
            for k in range(-2, 3):
                R = np.array([rx + n * m, ry + n * k])
                p = A @ R
                copies.append((np.linalg.norm(p), p, R))
        dmin = min(c[0] for c in copies)
        for dist, p, _ in copies:
            if abs(p[0]) > 3.6 or abs(p[1]) > 3.6:
                continue
            if dist <= dmin + 1e-9:
                arrow(ax, (0, 0), p, ORANGE, 2.2)
                ax.plot(p[0], p[1], "o", color=ORANGE, mec=INK, mew=1.2, ms=8, zorder=5)
            else:
                ax.plot(p[0], p[1], "o", mfc="white", mec=GREY, ms=5, zorder=3)
        ax.plot(0, 0, "o", color=BLUE, mec="white", mew=1.5, ms=9, zorder=6)
        ax.text(-0.35, -0.35, r"$0$", fontsize=11, color=INK)
        ax.set_title(title, fontsize=11)
        ax.set(xlim=(-3.5, 3.5), ylim=(-3.3, 3.3))
        bare(ax)
    fig.tight_layout()
    save(fig, "wignerseitz")


def relaxation_figure():
    """Clamped vs relaxed internal coordinate under strain on a dimerized chain."""
    k2, ratio, m, thz = 4.0, 3.5, 20.0, 15.633302
    k1 = k2 * ratio
    g1, g2 = -6 * k1, -6 * k2
    s0 = 0.02
    z = np.linspace(-0.06, 0.04, 161)
    d1, d2 = 2 * s0 + z, 2 * s0 - z
    V = 0.5 * k1 * d1**2 + g1 * d1**3 / 6 + 0.5 * k2 * d2**2 + g2 * d2**3 / 6
    z_eq = z[np.argmin(V)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
    ax1.plot(z, V, color=BLUE)
    ax1.plot(0, V[np.argmin(np.abs(z))], "o", mfc="white", mec=GREY, mew=2, ms=8, label=r"clamped ($z=0$)")
    ax1.plot(z_eq, V.min(), "o", color=AQUA, ms=8, label=r"relaxed ($F_{\mathrm{int}}=0$)")
    ax1.set(xlabel=r"internal shift $z$ ($\mathrm{\AA}$)", ylabel=r"elastic energy $V(s, z)$ (eV)")
    ax1.set_title(r"Energy relaxation at $s = +2\%$, $K_1/K_2 = 3.5$", fontsize=10.5)
    ax1.legend(frameon=False, fontsize=9.5)

    ss = np.linspace(-0.03, 0.03, 121)
    f_cl = thz * np.sqrt(2 * ((k1 + 2 * g1 * ss) + (k2 + 2 * g2 * ss)) / m)
    z_lin = -((k1 - k2) / (k1 + k2)) * 2 * ss
    f_rx = thz * np.sqrt(2 * ((k1 + g1 * (2 * ss + z_lin)) + (k2 + g2 * (2 * ss - z_lin))) / m)
    ax2.plot(100 * ss, f_cl, color=GREY, ls="--", label=r"clamped ($\gamma = 6.0$)")
    ax2.plot(100 * ss, f_rx, color=AQUA, label=r"relaxed ($\gamma = 4.15$)")
    ax2.set(xlabel=r"strain $s$ ($\%$)", ylabel=r"optical frequency $f_{\mathrm{opt}}$ (THz)")
    ax2.set_title(r"Relaxation softens the Grüneisen slope", fontsize=10.5)
    ax2.legend(frameon=False, fontsize=9.5)
    fig.tight_layout()
    save(fig, "relaxation")


def selfenergy_figure():
    """Feynman diagrams (bubble, tadpole, loop) and shifted Lorentzian spectral peak."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6), width_ratios=[1.15, 1])
    # Left: three Feynman diagrams stacked cleanly
    ax1.set(xlim=(0, 10), ylim=(0, 6.4))
    bare(ax1)
    # Bubble
    ax1.plot([0.8, 2.45], [5.25, 5.25], color=INK, lw=2)
    ax1.add_patch(Circle((3.3, 5.25), 0.85, fill=False, ec=BLUE, lw=2))
    ax1.plot([4.15, 5.8], [5.25, 5.25], color=INK, lw=2)
    ax1.plot([2.45, 4.15], [5.25, 5.25], "o", color=INK, ms=6)
    ax1.text(6.3, 5.25, r"bubble $\Delta^{\mathrm{bubble}} < 0$", va="center", fontsize=10.5)
    # Tadpole
    ax1.plot([1.2, 5.4], [2.45, 2.45], color=INK, lw=2)
    ax1.plot([3.3, 3.3], [2.45, 3.0], color=ORANGE, lw=2)
    ax1.add_patch(Circle((3.3, 3.42), 0.42, fill=False, ec=ORANGE, lw=2))
    ax1.plot([3.3, 3.3], [2.45, 3.0], "o", color=INK, ms=5)
    ax1.text(6.3, 2.95, r"tadpole $\Delta^{\mathrm{tadpole}}$", va="center", fontsize=10.5)
    # Loop
    ax1.plot([1.2, 5.4], [0.55, 0.55], color=INK, lw=2)
    ax1.add_patch(Circle((3.3, 1.13), 0.58, fill=False, ec=AQUA, lw=2))
    ax1.plot(3.3, 0.55, "o", color=INK, ms=6)
    ax1.text(6.3, 1.0, r"quartic loop $\Delta^{\mathrm{loop}}$", va="center", fontsize=10.5)
    ax1.set_title("Leading self-energy diagrams", fontsize=11)

    # Right: harmonic line vs shifted broadened Lorentzian
    f = np.linspace(6.5, 13.5, 300)
    f0, shift, gamma = 10.0, -0.45, 0.35
    spec = (1 / np.pi) * gamma / ((f - (f0 + shift)) ** 2 + gamma**2)
    ax2.axvline(f0, color=GREY, ls="--", lw=1.6, label=r"harmonic $f_0$")
    ax2.fill_between(f, 0, spec, color="#e3f0fd")
    ax2.plot(f, spec, color=BLUE, label=r"anharmonic $A(f)$")
    half = 0.5 / (np.pi * gamma)
    arrow(ax2, (f0 + shift - gamma, half), (f0 + shift + gamma, half), ORANGE, 1.8, "<|-|>")
    ax2.text(f0 + shift - gamma - 0.18, half, r"$\mathrm{FWHM}=2\Gamma$", ha="right", va="center",
             color=ORANGE, fontsize=9.5)
    ax2.set(xlabel=r"frequency $f$ (THz)", ylabel=r"spectral function $A(f)$", xlim=(6.5, 13.5), ylim=(0, 1.15))
    ax2.set_title(r"Frequency shift $\Delta$ and broadening $2\Gamma$", fontsize=11)
    ax2.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.tight_layout()
    save(fig, "selfenergy")


def lbte_figure():
    """RTA vs full LBTE conductivity and collision-matrix eigenvalues vs gamma_N / gamma_U."""
    gu, vr = 0.5, 0.5
    ratio = np.linspace(0, 25, 200)
    gn = ratio * gu
    rta = (1 + vr**2) / (gu + 0.5 * gn)
    lbte = 0.5 * (1 + vr) ** 2 / gu + 0.5 * (1 - vr) ** 2 / (gu + gn)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.5))
    ax1.plot(ratio, lbte, color=BLUE, lw=2.4, label=r"full LBTE ($B^T M^{-1} B$)")
    ax1.plot(ratio, rta, color=ORANGE, ls="--", lw=2.2, label=r"RTA ($\sum B_i^2 / M_{ii}$)")
    ax1.set(xlabel=r"Normal / Umklapp ratio $\gamma_N / \gamma_U$", ylabel=r"thermal conductivity $\kappa$ (arb. units)",
            xlim=(0, 25), ylim=(0, 2.8))
    ax1.set_title("Collective flow preserved by full LBTE", fontsize=11)
    ax1.legend(frameon=False, fontsize=9.5)

    ax2.plot(ratio, np.full_like(ratio, gu), color=AQUA, lw=2.4, label=r"drift $\lambda_\parallel = \gamma_U$")
    ax2.plot(ratio, gu + gn, color=GREY, lw=2.2, label=r"relative $\lambda_\perp = \gamma_U + \gamma_N$")
    ax2.set(xlabel=r"Normal / Umklapp ratio $\gamma_N / \gamma_U$", ylabel=r"eigenvalue of $M$ ($\mathrm{ps}^{-1}$)",
            xlim=(0, 25), ylim=(0, 13.5))
    ax2.set_title(r"Eigenvalues of collision matrix $M$", fontsize=11)
    ax2.legend(frameon=False, fontsize=9.5)
    fig.tight_layout()
    save(fig, "lbte")


def crossing_figure():
    """LO and TO branches of a rocksalt spring model on the line Γ-X and on a tilted path."""
    a = 5.66
    crystal = Crystal(a / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), ["Na", "Cl"],
                      [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    springs = central_force_model(crystal, 2.83, 0.7) + central_force_model(crystal, 4.01, 0.9)
    model = HarmonicModel(crystal, springs)
    t = np.linspace(0.004, 0.5, 125)
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True)
    # Reduced (1, 1, 0) is the cubic axis z. The tilted path stays in the mirror plane x = -y.
    normal = np.array([1, 1, 0]) / np.sqrt(2)
    for axis, direction in zip(axes, ([1, 1, 0], [1.2, 0.8, 0]), strict=True):
        along, wave = [], np.linalg.inv(crystal.lattice).T @ direction
        assert abs(wave @ normal) < 1e-12 or np.allclose(direction, [1, 1, 0])
        for x in t:
            values, vectors = np.linalg.eigh(model.dynamical(x * np.array(direction)))
            odd = np.sum(abs(np.einsum("a,kaj->kj", normal, vectors.reshape(2, 3, 6))) ** 2, axis=0)
            axial = np.sum(abs(vectors.reshape(2, 3, 6)[:, 2]) ** 2, axis=0)
            along.append((15.633302 * np.sqrt(abs(values[3:])), odd[3:], axial[3:]))
        f, odd, axial = (np.array(x) for x in zip(*along, strict=True))
        if direction == [1, 1, 0]:
            longitudinal = axial > 0.5
            axis.plot(t, f[longitudinal], color=BLUE)
            axis.plot(t, f[~longitudinal].reshape(len(t), 2)[:, 0], color=ORANGE)
            axis.text(0.40, 10.75, "longitudinal", color=BLUE, ha="right")
            axis.text(0.36, 8.55, "transverse ($\\times 2$)", color=ORANGE)
            axis.set_title(r"on the symmetry line $\Gamma$–$X$: they cross", fontsize=11)
        else:
            axis.plot(t, f[odd < 0.5].reshape(len(t), 2), color=BLUE)
            axis.plot(t, f[odd > 0.5], color=ORANGE, ls="--")
            axis.text(0.39, 10.75, "even", color=BLUE, ha="right")
            axis.text(0.43, 9.95, "even", color=BLUE)
            axis.text(0.43, 8.7, "odd", color=ORANGE)
            axis.set_title("on a tilted path: the even pair repels", fontsize=11)
        axis.set(xlabel="position along the path", xlim=(0, 0.5), ylim=(7, 11.4), xticks=[0, 0.25, 0.5])
    axes[0].set_ylabel("frequency (THz)")
    save(figure, "crossing")


def thermal_figure():
    """Density of states and heat capacity of the diamond spring model with its own Debye model."""
    crystal = diamond(3.57)
    model = HarmonicModel(crystal, central_force_model(crystal, 2.53, 8.0))
    dos = density_of_states(crystal, model, [32, 32, 32], points=300)
    # Average v^-3 over directions, with v = f/|k| in THz Å.
    random = np.random.default_rng(1).normal(size=(2000, 3))
    unit = random / np.linalg.norm(random, axis=1)[:, None]
    slopes = np.array([model.frequencies(crystal.lattice.T @ (1e-3 * u))[:3] / 1e-3 for u in unit])
    volume = abs(np.linalg.det(crystal.lattice))
    top = (3 * 2 / (4 * np.pi * volume * np.mean(slopes**-3.0))) ** (1 / 3)
    temperature = np.linspace(120, 3000, 100)
    exact = thermal_properties(crystal, model, [24, 24, 24], temperature).heat_capacity / 8.617333262e-5
    x = np.linspace(1e-6, 1, 1500) * 4.135667696e-3 * top / 8.617333262e-5 / temperature[:, None]
    debye = 18 * np.mean(np.linspace(1e-6, 1, 1500) ** 2 * (x / (2 * np.sinh(x / 2))) ** 2, axis=1)
    figure, (left, right, cold) = plt.subplots(1, 3, figsize=(11.6, 3.5), constrained_layout=True)
    left.fill_between(dos.frequencies, dos.total, color=BLUE, alpha=0.25, lw=0)
    left.plot(dos.frequencies, dos.total, color=BLUE)
    f = np.linspace(0, top, 100)
    left.plot([*f, top], [*(18 * f**2 / top**3), 0], color=ORANGE, ls="--")
    left.set(xlabel="frequency (THz)", ylabel="states per THz and cell", xlim=(0, 58), ylim=(0, None))
    left.text(13, 0.33, "spring model", color=BLUE, ha="center")
    left.text(top + 0.8, 0.2, "Debye", color=ORANGE)
    right.axhline(6, color=GREY, lw=1, ls=":")
    right.plot(temperature, exact, color=BLUE)
    right.plot(temperature, debye, color=ORANGE, ls="--")
    # Einstein: one frequency for all modes, the root mean square, which is right at high temperature.
    single = np.sqrt(np.trapezoid(dos.total * dos.frequencies**2, dos.frequencies) / 6)
    t = np.geomspace(50, 1000, 80)
    grid = np.linspace(1e-4, 1, 4000)

    def capacity(frequency):
        x = 4.135667696e-3 * frequency / 8.617333262e-5 / t[:, None]
        return (x / 2 / np.sinh(np.minimum(x / 2, 300))) ** 2

    cold.loglog(t, np.trapezoid(dos.total * capacity(np.maximum(dos.frequencies, 1e-6)), dos.frequencies), color=BLUE)
    cold.loglog(t, 18 * np.trapezoid(grid**2 * capacity(grid * top), grid), color=ORANGE, ls="--")
    cold.loglog(t, 6 * capacity(np.array([single]))[:, 0], color=AQUA, ls="-.")
    cold.set(xlabel="temperature (K)", ylabel="heat capacity ($k_B$ per cell)", xlim=(50, 1000), ylim=(1e-3, 9),
             xticks=[50, 100, 200, 500, 1000])
    cold.set_xticklabels(["50", "100", "200", "500", "1000"])
    cold.minorticks_off()
    cold.text(125, 0.0022, "Einstein", color=AQUA)
    cold.text(53, 0.055, "Debye", color=ORANGE)
    right.text(150, 6.08, "$3n_a=6$", color=GREY)
    right.set(xlabel="temperature (K)", ylabel="heat capacity ($k_B$ per cell)", xlim=(0, 3000), ylim=(0, 6.6))
    save(figure, "thermal")
    return top


def spring_block_figure():
    """Force on one atom when its neighbour moves, for a single slanted spring."""
    figure, axis = plt.subplots(figsize=(5.6, 3.0))
    left, right = np.array([0.0, 0.0]), np.array([3.2, 2.4])
    move, bond = np.array([1.25, 0.0]), (right - left) / 4.0
    axis.plot(*zip(left, right, strict=True), color=PALE, lw=3, zorder=1)
    axis.plot(*zip(left, right + move, strict=True), color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=1)
    axis.add_patch(Circle(right + move, 0.24, fill=False, ec=ORANGE, ls="--", lw=1.4))
    for point, color in ((left, BLUE), (right, ORANGE)):
        axis.add_patch(Circle(point, 0.24, color=color, zorder=5))
    arrow(axis, right, right + move, INK)
    force = 1.7 * (bond @ move) * bond
    arrow(axis, left, left + force, INK)
    axis.text(3.75, 2.68, "$u$", ha="center")
    axis.text(0.35, 0.98, "$F$")
    axis.text(-0.38, -0.08, "atom 1", ha="right", color=BLUE)
    axis.text(2.85, 2.45, "atom 2", ha="right", color=ORANGE)
    axis.set(xlim=(-1.6, 5.0), ylim=(-0.4, 3.0))
    bare(axis)
    save(figure, "spring_block")


def dispersion_figure():
    """Branches of the diamond spring model along a path, with the density of states."""
    crystal = diamond(3.57)
    model = HarmonicModel(crystal, central_force_model(crystal, 2.53, 8.0))
    dos = density_of_states(crystal, model, [32, 32, 32], points=300)
    # The second X differs from the first by a reciprocal lattice vector. Its line to Γ contains K.
    pieces = [([0, 0, 0], [0.5, 0.5, 0]), ([0.5, 0.5, 1], [0, 0, 0]), ([0, 0, 0], [0.5, 0, 0])]
    figure, (axis, side) = plt.subplots(1, 2, figsize=(9.2, 4.1), sharey=True, width_ratios=[4.2, 1],
                                        constrained_layout=True)
    start, ticks = 0.0, [(0.0, r"$\Gamma$")]
    for (a, b), name in zip(pieces, ("$X$", r"$\Gamma$", "$L$"), strict=True):
        segment, = band_structure(crystal, model, [a, b], points=81)
        x = start + segment.distances
        for label in dict.fromkeys(segment.irreps):
            columns = segment.frequencies[:, [i == label for i in segment.irreps]]
            size = round(max(abs(segment.characters[label])))  # dimension of the irrep
            for branch in columns.T[::size]:
                axis.plot(x, branch, color=ORANGE if size == 2 else BLUE, lw=3 if size == 2 else 1.6)
        if name == r"$\Gamma$":
            ticks.append((x[0] + (x[-1] - x[0]) / 4, "$K$"))
        start = x[-1]
        ticks.append((start, name))
    for x, _ in ticks:
        axis.axvline(x, color=PALE, lw=1, zorder=0)
    axis.set_xticks([x for x, _ in ticks], [name for _, name in ticks])
    axis.set(xlim=(0, start), ylim=(0, 44), ylabel="frequency (THz)")
    note = {"color": INK, "fontsize": 9.5, "arrowprops": {"arrowstyle": "-", "color": GREY, "lw": 0.8}}
    axis.annotate("slope = speed of sound", (0.045, 7.8), (0.075, 3.2), **note)
    axis.annotate("three optical modes meet", (0.003, 20.9), (0.105, 16.2), **note)
    axis.annotate("all in pairs", (0.28, 32.9), (0.19, 41.5), **note)
    axis.plot([], [], color=ORANGE, lw=3, label="two modes")
    axis.plot([], [], color=BLUE, lw=1.6, label="one mode")
    axis.legend(frameon=False, fontsize=9.5, loc="lower right", bbox_to_anchor=(0.66, 0.0))
    side.fill_betweenx(dos.frequencies, dos.total, color=BLUE, alpha=0.25, lw=0)
    side.plot(dos.total, dos.frequencies, color=BLUE, lw=1.5)
    side.set(xlim=(0, None), xlabel="states per THz", xticks=[])
    save(figure, "dispersion")


def ladder_figure():
    """Energy levels of one mode and their populations at two temperatures."""
    figure, (well, cold, hot) = plt.subplots(1, 3, figsize=(9.4, 3.3), sharey=True, width_ratios=[1.35, 1, 1])
    x = np.linspace(-3.35, 3.35, 200)
    well.plot(x, x**2 / 2, color=GREY)
    for n in range(5):
        edge = np.sqrt(2 * n + 1)
        well.plot([-edge, edge], [n + 0.5] * 2, color=BLUE)
        well.text(edge + 0.25, n + 0.5, f"$n={n}$", va="center", color=BLUE, fontsize=10)
    well.add_patch(FancyArrowPatch((0, 1.5), (0, 2.5), arrowstyle="<|-|>", mutation_scale=10, color=INK, shrinkA=0,
                                   shrinkB=0))
    well.text(0.18, 2.0, r"$\hbar\omega$", va="center")
    well.set(xlabel="normal coordinate $Q$", ylabel=r"energy ($\hbar\omega$)", xlim=(-3.4, 4.6), ylim=(0, 5.3), xticks=[])
    for axis, ratio in ((cold, 0.5), (hot, 2.0)):
        step = np.exp(-1 / ratio)
        p = (1 - step) * step ** np.arange(5)
        axis.barh(np.arange(5) + 0.5, p, height=0.55, color=ORANGE)
        for n, value in enumerate(p):
            axis.text(value + 0.02, n + 0.5, f"{100 * value:.0f}%" if value > 0.005 else "<1%", va="center", fontsize=9.5)
        mean = step / (1 - step)
        axis.set_title(rf"$k_BT={ratio:g}\,\hbar\omega$, $\bar n={mean:.2f}$", fontsize=11)
        axis.set(xlabel="probability", xlim=(0, 1.08), xticks=[0, 0.5, 1])
    figure.tight_layout()
    save(figure, "ladder")


def cell_phase_figure():
    """A quarter turn sends an atom of cell 0 into the neighbouring cell."""
    figure, axis = plt.subplots(figsize=(5.4, 3.3))
    for column, color in ((-1, "white"), (0, "#eef4fc")):
        axis.add_patch(Rectangle((column, 0), 1, 1, fc=color, ec=GREY, lw=1.3))
    axis.text(0.5, -0.1, "cell $(0,0)$", ha="center", va="top", color=GREY)
    axis.text(-0.5, -0.1, "cell $(-1,0)$", ha="center", va="top", color=GREY)
    x, y = np.array([0.8, 0.3]), np.array([-0.3, 0.8])
    u = np.array([0.0, 0.24])
    turn = np.array([[0, -1], [1, 0]])
    t = np.linspace(np.arctan2(0.3, 0.8), np.arctan2(0.8, -0.3), 60)
    radius = np.hypot(0.8, 0.3)
    axis.plot(radius * np.cos(t[3:-7]), radius * np.sin(t[3:-7]), color=GREY, lw=1.1, ls=(0, (4, 3)))
    arrow(axis, radius * np.array([np.cos(t[-8]), np.sin(t[-8])]), radius * np.array([np.cos(t[-5]), np.sin(t[-5])]), GREY, 1.1)
    axis.plot(0, 0, "s", color=INK, ms=7, zorder=6)
    axis.text(0.05, 0.05, "axis", fontsize=10)
    for point, d, color in ((x, u, BLUE), (y, turn @ u, ORANGE)):
        axis.add_patch(Circle(point, 0.05, color=color, zorder=5))
        arrow(axis, point, point + d, color)
    axis.text(0.86, 0.22, r"$x_\kappa$", color=BLUE)
    axis.text(-0.36, 0.9, r"$Wx_\kappa$", color=ORANGE, ha="right")
    axis.add_patch(Circle((0.7, 0.8), 0.05, fill=False, ec=ORANGE, ls="--", lw=1.4, zorder=5))
    axis.text(0.76, 0.85, r"$x_{g\kappa}$", color=ORANGE)
    axis.set(xlim=(-1.08, 1.12), ylim=(-0.25, 1.1))
    bare(axis)
    save(figure, "cell_phase")


def surface_figure():
    """A sheet with a threefold axis and the sixfold contours of one of its branches."""
    a = 2.5
    lattice = np.array([[a, -a / 2, 0], [0, a * np.sqrt(3) / 2, 0], [0, 0, 20]])
    crystal = Crystal(lattice, ["B", "N"], [[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]], [10.81, 14.007])
    model = HarmonicModel(crystal, central_force_model(crystal, a / np.sqrt(3), 30.0) + central_force_model(crystal, a, 4.0))
    figure, (real, wave) = plt.subplots(1, 2, figsize=(8.6, 3.9), constrained_layout=True)
    cells = [lattice[:2, :2] @ [i, j] for i in range(-3, 4) for j in range(-3, 4)]
    centre = crystal.cartesian[0, :2]
    for r in cells:
        for one in cells:
            b, n = r + centre, one + crystal.cartesian[1, :2]
            if np.linalg.norm(b - n) < 1.5:
                real.plot(*zip(b, n, strict=True), color=PALE, lw=2, zorder=1)
    for atom, color, size in ((0, ORANGE, 0.24), (1, BLUE, 0.31)):
        for r in cells:
            real.add_patch(Circle(r + crystal.cartesian[atom, :2], size, color=color, zorder=3))
    angles = np.pi / 2 + 2 * np.pi / 3 * np.arange(3)
    real.add_patch(Polygon(centre + 0.62 * np.stack([np.cos(angles), np.sin(angles)], axis=1), fc="white", ec=INK, lw=1.6,
                           zorder=5))
    real.set(xlim=centre[0] + np.array([-3.6, 3.6]), ylim=centre[1] + np.array([-3.3, 3.3]))
    real.set_title("crystal: threefold axis", fontsize=11)
    edge = 2 / (3 * a)  # corner of the zone, without 2π
    grid = np.linspace(-edge, edge, 141)
    kx, ky = np.meshgrid(grid, grid)
    inside = np.all([abs(kx * np.cos(t) + ky * np.sin(t)) <= edge * np.sqrt(3) / 2 * 1.0001
                     for t in np.pi / 6 + np.pi / 3 * np.arange(3)], axis=0)
    f = np.full(kx.shape, np.nan)
    for i in np.argwhere(inside):
        f[tuple(i)] = model.frequencies(lattice.T @ [kx[tuple(i)], ky[tuple(i)], 0])[3]
    picture = wave.contourf(kx, ky, f, levels=12, cmap="Blues")
    wave.contour(kx, ky, f, levels=12, colors="white", linewidths=0.6)
    figure.colorbar(picture, ax=wave, shrink=0.8, label="frequency (THz)")
    corner = np.pi / 3 * np.arange(6)
    wave.add_patch(Polygon(edge * np.stack([np.cos(corner), np.sin(corner)], axis=1), fill=False, ec=GREY, lw=1.5))
    q = 0.13 * np.array([np.cos(0.35), np.sin(0.35)])
    for sign, name in ((1, "$q$"), (-1, "$-q$")):
        wave.plot(*(sign * q), "o", color=ORANGE, ms=8, mec="white")
        wave.annotate(name, sign * q, (0, 9), textcoords="offset points", ha="center", color="white", fontsize=14)
    wave.set_title("frequencies: sixfold", fontsize=11)
    for axis in (real, wave):
        bare(axis)
    save(figure, "surface")


def by_hand_figure():
    """Ten atoms in P4mm: the structure and its force constants before and after sorting by irrep."""
    ring = [(0.2, 0.1), (0.8, 0.9), (0.9, 0.8), (0.1, 0.8), (0.2, 0.9), (0.8, 0.1), (0.9, 0.2), (0.1, 0.2)]
    crystal = Crystal(np.diag([6.0, 6, 5]), ["Ba", "Ti"] + 8 * ["O"],
                      [[0, 0, 0], [0.5, 0.5, 0.6]] + [[x, y, 0] for x, y in ring], [137.3, 47.9] + 8 * [16.0])
    _, matrices = little_group_matrices(crystal, [0, 0, 0])
    blocks = sorted(reduce_representation(matrices), key=lambda b: (b.dimension, -b.multiplicity))
    random = np.random.default_rng(3).normal(size=(30, 30))
    phi = np.mean([m @ (random + random.T) @ m.conj().T for m in matrices], axis=0)
    # Collect the copies of one partner, so that each partner has its own block.
    basis = np.concatenate([b.basis[:, p::b.dimension] for b in blocks for p in range(b.dimension)], axis=1)
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 3.7), constrained_layout=True)
    axes[0].add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=GREY, lw=1.5))
    for line in ([(0.5, 0.5), (0, 1)], [(0, 1), (0.5, 0.5)], [(0, 1), (0, 1)], [(0, 1), (1, 0)]):
        axes[0].plot(*line, color=GREY, lw=0.8, ls=":")
    for x, y in np.ndindex(2, 2):
        axes[0].add_patch(Circle((x, y), 0.055, color=INK, zorder=4))
    axes[0].add_patch(Circle((0.5, 0.5), 0.05, color=ORANGE, zorder=4))
    for number, (x, y) in enumerate(ring, start=3):
        axes[0].add_patch(Circle((x, y), 0.038, color=BLUE, zorder=4))
        shift = 0.085 * np.sign([x - 0.5, y - 0.5]) * (-1, -1) * ([1, 0.4] if min(x, 1 - x) > min(y, 1 - y) else [0.4, 1])
        axes[0].text(x + shift[0], y + shift[1], str(number), ha="center", va="center", fontsize=9, color=BLUE)
    axes[0].text(-0.06, -0.1, "1", ha="center", fontsize=9)
    axes[0].text(0.57, 0.435, "2", ha="center", fontsize=9, color=ORANGE)
    axes[0].set(xlim=(-0.14, 1.1), ylim=(-0.14, 1.1))
    axes[0].set_title("ten atoms, seen along $z$", fontsize=11)
    bare(axes[0])
    for axis, matrix, title in ((axes[1], phi, "$x,y,z$ of each atom"), (axes[2], basis.conj().T @ phi @ basis, "sorted by irrep")):
        axis.imshow(abs(matrix) > 1e-9, cmap="Blues", vmin=0, vmax=1.5, interpolation="nearest")
        axis.set_title(title, fontsize=11)
        axis.set(xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set(visible=True, color=GREY)
    start = 0
    for size, name in zip((5, 3, 3, 3, 8, 8), ("$A_1$", "$A_2$", "$B_1$", "$B_2$", "$E$, partner 1", "$E$, partner 2"), strict=True):
        right = start + size - 0.1
        inside = start + size > 24
        axes[2].text(start - 1.2 if inside or size == 8 else right + 0.4, start + size / 2 - 0.5, name, va="center",
                     ha="right" if inside or size == 8 else "left", fontsize=10)
        start += size
    save(figure, "by_hand")


def screw_figure():
    """Branches of a crystal with a threefold screw axis, folded and unfolded."""
    a, c = 4.45, 5.93
    lattice = np.array([[a, -a / 2, 0], [0, a * np.sqrt(3) / 2, 0], [0, 0, c]])
    x, y = 0.27, 0.05
    crystal = Crystal(lattice, 3 * ["Te"], [[x, y, 0], [-y, x - y, 1 / 3], [y - x, -x, 2 / 3]], 3 * [127.6])
    springs = [p for reach, k in ((2.75, 6.0), (3.6, 1.2), (4.45, 0.5)) for p in central_force_model(crystal, reach, k)]
    line, = band_structure(crystal, springs, [[0, 0, 0], [0, 0, 0.5]], points=61)
    first, *others = line.characters
    assert len(others) == 2
    f = {name: line.frequencies[:, [i == name for i in line.irreps]] for name in line.characters}
    # The partner that meets the first irrep at the zone boundary continues it in the extended zone.
    second, third = sorted(others, key=lambda n: abs(f[n][-1] - f[first][-1]).max())
    assert abs(f[second][-1] - f[first][-1]).max() < 1e-6 and abs(f[second][0] - f[third][0]).max() < 1e-6
    q = np.linspace(0, 0.5, 61)
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True, width_ratios=[1, 2.1],
                                         constrained_layout=True)
    colors = {first: BLUE, second: ORANGE, third: AQUA}
    for name, style, width in ((first, "-", 2), (second, "-", 2), (third, "--", 2)):
        left.plot(q, f[name], color=colors[name], ls=style, lw=width)
    right.plot(q, f[first], color=BLUE)
    right.plot(1 - q, f[second], color=ORANGE)
    right.plot(1 + q, f[third], color=AQUA, ls="--")
    for edge in (0.5, 1.0):
        right.axvline(edge, color=PALE, lw=1, zorder=0)
    top = 1.12 * max(v.max() for v in f.values())
    left.set(xlim=(0, 0.5), ylim=(0, top), ylabel="frequency (THz)", xticks=[0, 0.5])
    left.set_xticklabels([r"$\Gamma$", "$A$"])
    left.set_title("one zone, nine branches", fontsize=11)
    right.set(xlim=(0, 1.5), xticks=[0, 0.5, 1, 1.5])
    right.set_xticklabels([r"$\Gamma$", "$A$", r"$\Gamma$", "$A$"])
    right.set_title("unfolded, three branches", fontsize=11)
    save(figure, "screw")


def light_figure():
    """The optical mode of rocksalt makes a dipole, that of diamond a change of polarizability."""
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), constrained_layout=True)
    t = np.linspace(0, 1, 120)
    for axis, title in zip(axes, ("infrared absorption: rocksalt", "Raman scattering: diamond"), strict=True):
        axis.set_title(title, fontsize=11)
        axis.set(xlim=(-3.6, 3.6), ylim=(-1.5, 1.6))
        axis.add_patch(Rectangle((-0.95, -0.75), 1.9, 1.5, fc="#f4f4f4", ec=GREY, lw=1.2))
        axis.plot(-3.3 + 2.0 * t, 0.42 * np.sin(6 * np.pi * t), color=INK, lw=1.5)
        arrow(axis, (-1.32, 0), (-1.0, 0), INK, 1.5)
        axis.text(-2.3, 0.65, "light in", ha="center", fontsize=10)
    for axis, colors, signs in ((axes[0], (BLUE, ORANGE), "+−"), (axes[1], (GREY, GREY), "  ")):
        for x, color, sign, d in zip((-0.42, 0.42), colors, signs, (0.55, -0.55), strict=True):
            axis.plot(x, 0, "o", color=color, ms=19, zorder=5)
            axis.text(x, -0.01, sign, color="white", ha="center", va="center", zorder=6, fontsize=12)
            arrow(axis, (x, 0.2 * np.sign(d)), (x, 0.2 * np.sign(d) + 0.45 * np.sign(d)), color)
    axes[0].plot(1.0 + 1.9 * t, 0.14 * np.sin(6 * np.pi * t), color=INK, lw=1.5)
    arrow(axes[0], (2.9, 0), (3.2, 0), INK, 1.5)
    axes[0].text(2.1, 0.65, "weaker light out", ha="center", fontsize=10)
    axes[0].text(0, -1.15, r"the mode makes a dipole", ha="center", fontsize=10)
    axes[1].plot(1.0 + 1.9 * t, 0.3 * np.sin(4.5 * np.pi * t), color=INK, lw=1.5)
    arrow(axes[1], (2.92, 0.3), (3.2, 0.3), INK, 1.5)
    axes[1].text(2.15, 0.65, r"light out, $\omega_{\rm in}\pm\omega$", ha="center", fontsize=10)
    axes[1].text(0, -1.15, "the mode changes the polarizability", ha="center", fontsize=10)
    for axis in axes:
        axis.axis("off")
    save(figure, "light")


def tilt_figure():
    """Tilting octahedra: a layer seen from above, and the directions of the tilt axis with their space groups."""
    figure, (layer, cube) = plt.subplots(1, 2, figsize=(9.6, 4.0), width_ratios=[1, 1.35], constrained_layout=True)
    angle = np.radians(13)
    for i, j in np.ndindex(3, 3):
        turn = angle * (-1) ** (i + j)
        corners = np.array([[np.cos(t + turn), np.sin(t + turn)] for t in np.pi / 2 * np.arange(4)]) * 0.5 / np.cos(angle)
        layer.add_patch(Polygon(corners + (i, j), fc="#dbe8fb", ec=BLUE, lw=1.6))
        layer.add_patch(Circle((i, j), 0.07, color=ORANGE, zorder=5))
        for corner in corners:
            layer.add_patch(Circle(corner + (i, j), 0.055, color=BLUE, zorder=4))
    for x, y in np.ndindex(2, 2):
        layer.add_patch(Circle((x + 0.5, y + 0.5), 0.11, color=GREY, zorder=3))
    layer.set(xlim=(-0.65, 2.65), ylim=(-0.65, 2.65))
    layer.set_title("one layer, tilt axis upwards", fontsize=11)
    bare(layer)

    def flat(p):
        return np.array([p[1] - 0.42 * p[0], p[2] - 0.30 * p[0]])

    points = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    for a in points:
        for b in points:
            if np.sum(a != b) == 1 and a.sum() < b.sum():
                hidden = min(a[0], b[0]) < 0 and (min(a[1], b[1]) < 0 and min(a[2], b[2]) < 0)
                cube.plot(*zip(flat(a), flat(b), strict=True), color=PALE if hidden else GREY, lw=1.3)
    for direction, color, name in (((0, 0, 1), BLUE, "face, 6 ways: $I4/mcm$"), ((0, 1, 1), ORANGE, "edge, 12 ways: $Imma$"),
                                   ((1, 1, 1), AQUA, r"corner, 8 ways: $R\bar{3}c$")):
        tip = flat(np.array(direction, float))
        arrow(cube, (0, 0), tip, color, 2.4)
        cube.plot(*tip, "o", color=color, ms=8, zorder=6)
        height = {BLUE: 1.42, ORANGE: 0.95, AQUA: 0.35}[color]
        cube.plot([tip[0], 1.5], [tip[1], height], color=color, lw=0.8)
        cube.text(1.56, height, name, color=color, va="center", fontsize=11)
    cube.set(xlim=(-1.6, 4.0), ylim=(-1.4, 1.6))
    cube.set_title("direction of the tilt axis", fontsize=11, loc="left")
    bare(cube)
    save(figure, "tilt")


def rutile_orders_figure():
    """Rutile along z: inversion and glide in both orders take one oxygen to atoms one diagonal apart."""
    figure, axis = plt.subplots(figsize=(6.2, 5.6), constrained_layout=True)
    u = 0.305
    atoms = [((0, 0), 0, AQUA), ((0.5, 0.5), 1, AQUA), ((u, u), 0, BLUE), ((-u, -u), 0, BLUE),
             ((0.5 - u, 0.5 + u), 1, BLUE), ((0.5 + u, 0.5 - u), 1, BLUE)]
    for line in (-1, 0, 1):
        axis.plot([-1, 1], [line, line], color=PALE, lw=1.4, zorder=0)
        axis.plot([line, line], [-1, 1], color=PALE, lw=1.4, zorder=0)
    for (x, y), half, color in atoms:
        for i, j in np.ndindex(5, 5):
            p = np.array([x + i - 2, y + j - 2])
            if np.all(np.abs(p) < 1.02):
                size = 0.055 if color == AQUA else 0.042
                axis.add_patch(Circle(p, size, fc="white" if half else color, ec=color, lw=1.8, alpha=0.45, zorder=2))
    start = np.array([u, u])

    def glide(p):
        return np.array([0.5 - p[0], 0.5 + p[1]])

    for color, first, second, names in ((ORANGE, -start, glide(-start), ((0.23, 0.11, r"$\mathcal{I}$"), (0.42, 0.10, "$g$"))),
                                        (INK, glide(start), -glide(start), ((0.31, 0.62, "$g$"), (-0.18, -0.40, r"$\mathcal{I}$")))):
        arrow(axis, start, first, color, 2.2)
        arrow(axis, first, second, color, 2.2)
        for x, y, name in names:
            axis.text(x, y, name, color=color, fontsize=13, ha="center", va="center")
        axis.add_patch(Circle(second, 0.075, fc="none", ec=color, lw=2.2, zorder=5))
    axis.add_patch(Circle(start, 0.075, fc="none", ec=BLUE, lw=2.2, zorder=5))
    axis.text(start[0] + 0.1, start[1] + 0.03, "start", color=BLUE, fontsize=11)
    axis.set(xlim=(-1.1, 1.1), ylim=(-1.22, 1.1))
    axis.text(0, -1.16, r"filled: $z=0$,  open: $z=\frac{1}{2}$.  Green: Ti, blue: O", ha="center", fontsize=10.5, color=INK)
    bare(axis)
    save(figure, "rutile_orders")


def neutron_figure():
    """Neutron intensities of the diamond spring model along two lines through several zones."""
    crystal = diamond(3.57)
    model = HarmonicModel(crystal, central_force_model(crystal, 2.53, 8.0))
    u = thermal_properties(crystal, model, [12, 12, 12], [300]).displacements[0]
    x, energy = np.linspace(2, 6, 401), np.linspace(0, 44, 441)
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True, constrained_layout=True)
    lines = [np.column_stack([x, 0 * x, 0 * x]), np.column_stack([0 * x + 4, x - 4, 0 * x])]
    for axis, cubic, shift in zip(axes, lines, (0, 4), strict=True):
        result = phonon_scattering(crystal, model, cubic @ crystal.lattice / 3.57, {"C": 6.646}, 300, displacements=u)
        peaks = np.exp(-((energy[:, None, None] - result.frequencies) ** 2) / (2 * 0.45**2))
        picture = np.nansum(peaks * result.creation, axis=2)
        axis.imshow(picture, origin="lower", aspect="auto", extent=(2 - shift, 6 - shift, 0, 44), cmap="Blues",
                    vmax=np.percentile(picture, 98.5), interpolation="bilinear")
        axis.plot(x - shift, result.frequencies, color=GREY, lw=0.6, ls=(0, (4, 4)))
        axis.set_xticks(np.arange(2, 7) - shift)
    axes[0].set_xlabel("$h$ in $Q=(h,0,0)$")
    axes[1].set_xlabel("$k$ in $Q=(4,k,0)$")
    axes[0].set_ylabel("frequency (THz)")
    axes[0].set_title("along the wave: longitudinal", fontsize=11)
    axes[1].set_title("across the wave: mainly transverse", fontsize=11)
    save(figure, "neutrons")


def position_vectors_figure():
    """Primitive cell origin AR, basis vector Ax_kappa, equilibrium site and displacement u."""
    figure, axis = plt.subplots(figsize=(7.6, 3.6))
    a1, a2 = np.array([2.2, 0.0]), np.array([0.75, 1.55])
    # Draw 3x2 grid of primitive cells
    for i in range(3):
        for j in range(2):
            origin = i * a1 + j * a2
            corners = np.array([origin, origin + a1, origin + a1 + a2, origin + a2])
            highlight = (i == 1 and j == 1)
            axis.add_patch(Polygon(corners, fc="#eef4fc" if highlight else "white",
                                   ec=BLUE if highlight else PALE, lw=1.6 if highlight else 1.0, zorder=1))
            for frac, col in ((np.array([0.10, 0.86]), GREY), (np.array([0.66, 0.40]), GREY)):
                pos = origin + frac[0] * a1 + frac[1] * a2
                axis.add_patch(Circle(pos, 0.075, color=PALE if not highlight else "#c9d9ee", zorder=2))
    # Primitive lattice vectors a_1, a_2 from origin (0,0)
    origin = np.array([0.0, 0.0])
    axis.plot(0, 0, "o", color=INK, ms=5, zorder=6)
    axis.text(-0.18, -0.18, r"$0$", ha="right", va="top", fontsize=11)
    arrow(axis, origin, a1, GREY, 1.8)
    arrow(axis, origin, a2, GREY, 1.8)
    axis.text(1.12, -0.22, r"$a_1$", ha="center", color=GREY, fontsize=11)
    axis.text(0.18, 0.85, r"$a_2$", ha="right", color=GREY, fontsize=11)
    # Cell R = (1, 1)
    cell_r = a1 + a2
    basis = 0.10 * a1 + 0.86 * a2
    site = cell_r + basis
    disp = np.array([0.62, 0.22])
    moved = site + disp
    arrow(axis, origin, cell_r, BLUE, 2.2)
    arrow(axis, cell_r, site, AQUA, 2.2)
    arrow(axis, origin, site, INK, 1.6, style="-|>")
    arrow(axis, site, moved, ORANGE, 2.4)
    axis.add_patch(Circle(site, 0.10, color=BLUE, zorder=5))
    axis.add_patch(Circle(moved, 0.10, fc="white", ec=ORANGE, lw=2.0, ls="--", zorder=5))
    axis.text(1.95, 0.72, r"$AR$", color=BLUE, fontsize=11.5)
    axis.text(cell_r[0] + 0.62, cell_r[1] + 0.55, r"$Ax_\kappa$", color=AQUA, fontsize=11.5)
    axis.text(1.75, 1.85, r"$r_{R\kappa}$", color=INK, fontsize=11.5, ha="right")
    axis.text(site[0] + 0.02, site[1] + 0.24, r"$u_{R\kappa}$", color=ORANGE, fontsize=11)
    axis.text(cell_r[0] + 1.35, cell_r[1] + 0.12, r"cell $R$", color=BLUE, fontsize=10.5)
    axis.set(xlim=(-0.45, 7.6), ylim=(-0.45, 3.45))
    bare(axis)
    save(figure, "position_vectors")


def bond_symmetry_figure():
    """Symmetry maps a bond (k, k') to (gk, gk'), rotating Phi as R Phi R^T, and may split cell 0."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.0, 3.7), constrained_layout=True)
    # Left panel: real-space tensor transformation Phi(g k, g k') = R Phi(k, k') R^T
    theta = np.radians(105)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    p1, p2 = np.array([0.55, 0.25]), np.array([1.75, 0.72])
    u1, u2 = np.array([0.05, 0.52]), np.array([0.48, -0.18])
    q1, q2 = rot @ p1, rot @ p2
    v1, v2 = rot @ u1, rot @ u2
    left.plot(0, 0, "o", color=GREY, ms=5)
    left.plot(*zip(p1, p2, strict=True), color=BLUE, lw=2.4, zorder=2)
    left.plot(*zip(q1, q2, strict=True), color=ORANGE, lw=2.4, zorder=2)
    for pt, d, col in ((p1, u1, BLUE), (p2, u2, BLUE), (q1, v1, ORANGE), (q2, v2, ORANGE)):
        left.add_patch(Circle(pt, 0.10, color=col, zorder=5))
        arrow(left, pt, pt + d, col, 1.8)
    arc_t = np.linspace(np.arctan2(p1[1], p1[0]) + 0.18, np.arctan2(q1[1], q1[0]) - 0.14, 40)
    left.plot(0.62 * np.cos(arc_t), 0.62 * np.sin(arc_t), color=GREY, lw=1.2, ls="--")
    arrow(left, 0.62 * np.array([np.cos(arc_t[-4]), np.sin(arc_t[-4])]),
          0.62 * np.array([np.cos(arc_t[-1]), np.sin(arc_t[-1])]), GREY, 1.2)
    left.text(-0.30, 0.74, r"$g = \{W|w\}$", color=GREY, fontsize=10)
    left.text(p1[0] - 0.12, p1[1] - 0.26, r"$\kappa$", color=BLUE, fontsize=11)
    left.text(p2[0] + 0.08, p2[1] + 0.14, r"$\kappa'$", color=BLUE, fontsize=11)
    left.text(1.18, 0.24, r"$\Phi(\kappa,\kappa')$", color=BLUE, fontsize=10.5, ha="center")
    left.text(q1[0] - 0.34, q1[1] - 0.16, r"$g\kappa$", color=ORANGE, fontsize=11)
    left.text(q2[0] - 0.18, q2[1] + 0.14, r"$g\kappa'$", color=ORANGE, fontsize=11, ha="right")
    left.text(-0.10, 2.02, r"$\Phi(g\kappa,g\kappa') = \mathsf{R}\,\Phi(\kappa,\kappa')\,\mathsf{R}^T$",
              color=ORANGE, fontsize=10.5, ha="center")
    left.text(p2[0] + 0.34, p2[1] - 0.36, r"$u_{\kappa'}$", color=BLUE, fontsize=10)
    left.text(q2[0] + 0.10, q2[1] + 0.34, r"$\mathsf{R}u_{\kappa'}$", color=ORANGE, fontsize=10)
    left.set_title("Force-constant tensor rotates with the bond", fontsize=11)
    left.set(xlim=(-1.45, 2.45), ylim=(-0.45, 2.25))
    bare(left)

    # Right panel: two atoms in cell (0,0) sent into DIFFERENT cells L_k != L_k' by a 90° rotation
    for ix in (-1, 0):
        for iy in (0, 1):
            fc = "#eef4fc" if (ix, iy) == (0, 0) else "white"
            right.add_patch(Rectangle((ix, iy), 1, 1, fc=fc, ec=GREY, lw=1.2, zorder=1))
    right.text(0.5, -0.10, "cell $(0,0)$", ha="center", va="top", color=BLUE, fontsize=9.5)
    right.text(-0.5, -0.10, "cell $(-1,0)$", ha="center", va="top", color=GREY, fontsize=9.5)
    right.text(-0.5, 2.07, "cell $(-1,1)$", ha="center", va="bottom", color=GREY, fontsize=9.5)
    # 90 deg rotation about (0, 0.5): (x, y) -> (0.5 - y, 0.5 + x)
    # Atom k at (0.22, 0.22) -> (0.28, 0.72) in cell (0, 0), L_k = (0, 0)
    # Atom k' at (0.82, 0.72) -> (-0.22, 1.32) in cell (-1, 1), L_k' = (-1, 1)
    right.plot(0, 0.5, "s", color=INK, ms=6, zorder=6)
    right.text(-0.08, 0.48, "axis", ha="right", va="center", color=INK, fontsize=9)
    a_k, a_kp = np.array([0.22, 0.22]), np.array([0.82, 0.72])
    b_k = np.array([0.5 - a_k[1], 0.5 + a_k[0]])   # (0.28, 0.72) in cell (0,0)
    b_kp = np.array([0.5 - a_kp[1], 0.5 + a_kp[0]])  # (-0.22, 1.32) in cell (-1,1)
    right.plot(*zip(a_k, a_kp, strict=True), color=BLUE, lw=2.2, zorder=2)
    right.plot(*zip(b_k, b_kp, strict=True), color=ORANGE, lw=2.2, zorder=2)
    for pt, col in ((a_k, BLUE), (a_kp, BLUE), (b_k, ORANGE), (b_kp, ORANGE)):
        right.add_patch(Circle(pt, 0.055, color=col, zorder=5))
    right.text(a_k[0] + 0.06, a_k[1] - 0.12, r"$\kappa$", color=BLUE, fontsize=10.5)
    right.text(a_kp[0] + 0.06, a_kp[1] - 0.08, r"$\kappa'$", color=BLUE, fontsize=10.5)
    right.text(b_k[0] + 0.04, b_k[1] + 0.13, r"$g\kappa,\ L_\kappa=(0,0)$", color=ORANGE, fontsize=9.0)
    right.text(-0.56, 1.56, r"$g\kappa',\ L_{\kappa'}=(-1,1)$", color=ORANGE, fontsize=9.2, ha="center")
    right.text(0.50, 1.62, r"relative phase:" + "\n" + r"$e^{2\pi i\,gq\cdot(L_{\kappa'}-L_\kappa)}$",
               color=INK, fontsize=9.8, ha="center", va="center",
               bbox={"boxstyle": "round,pad=0.3", "fc": "#fff6ef", "ec": ORANGE, "lw": 1.1})
    right.set_title("One cell's atoms can land in different cells", fontsize=11)
    right.set(xlim=(-1.12, 1.15), ylim=(-0.28, 2.25))
    bare(right)
    save(figure, "bond_symmetry")


def projection_figure():
    """Explicit P4mm symmetry coordinates from the projection operator and the sparse 30x30 matrix U."""
    ring = np.array([(0.2, 0.1), (0.8, 0.9), (0.9, 0.8), (0.1, 0.8),
                     (0.2, 0.9), (0.8, 0.1), (0.9, 0.2), (0.1, 0.2)])
    pos = np.vstack([[0.0, 0.0], [0.5, 0.5], ring])
    # Exact real 4mm projection of x_3 onto A1, A2, B1 (atoms 3..10)
    # 4mm operations acting on fractional (x, y) mod 1
    ops = [
        np.array([[1, 0], [0, 1]]), np.array([[0, -1], [1, 0]]),
        np.array([[-1, 0], [0, -1]]), np.array([[0, 1], [-1, 0]]),
        np.array([[-1, 0], [0, 1]]), np.array([[1, 0], [0, -1]]),
        np.array([[0, 1], [1, 0]]), np.array([[0, -1], [-1, 0]]),
    ]
    chars = {
        r"$A_1$: $P^{(A_1)} x_3$": [1, 1, 1, 1, 1, 1, 1, 1],
        r"$A_2$: $P^{(A_2)} x_3$": [1, 1, 1, 1, -1, -1, -1, -1],
        r"$B_1$: $P^{(B_1)} x_3$": [1, -1, 1, -1, 1, 1, -1, -1],
    }

    def project_x3(chi):
        vec = np.zeros((10, 2))
        for R, c in zip(ops, chi, strict=True):
            img = (R @ pos[2]) % 1.0
            k = int(np.argmin(np.linalg.norm(pos - img, axis=1)))
            vec[k] += c * (R @ np.array([1.0, 0.0]))
        return vec / np.max(np.linalg.norm(vec, axis=1))

    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), constrained_layout=True)
    for ax, (title, chi) in zip(axes, chars.items(), strict=True):
        ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=GREY, lw=1.4))
        for line in ([(0.5, 0.5), (0, 1)], [(0, 1), (0.5, 0.5)], [(0, 1), (0, 1)], [(0, 1), (1, 0)]):
            ax.plot(*line, color=PALE, lw=0.9, ls=":")
        disp = project_x3(chi)
        for idx, (x, y) in enumerate(pos):
            col = INK if idx == 0 else ORANGE if idx == 1 else BLUE
            ax.add_patch(Circle((x, y), 0.042 if idx < 2 else 0.032, color=col, zorder=4))
            if np.linalg.norm(disp[idx]) > 1e-6:
                arrow(ax, (x, y), (x + 0.16 * disp[idx, 0], y + 0.16 * disp[idx, 1]), ORANGE, 1.9)
        ax.set_title(title, fontsize=11)
        ax.set(xlim=(-0.18, 1.18), ylim=(-0.18, 1.18))
        bare(ax)
    save(figure, "projection")


def compatibility_figure():
    """Compatibility relations of P4mm leaving Gamma along q = [xi, 0, 0]."""
    figure, axis = plt.subplots(figsize=(6.8, 4.4))
    x = np.linspace(0, 1.0, 120)
    # Six representative curves illustrating all five 4mm irreps at Gamma splitting into even / odd branches along [xi,0,0]
    curves = [
        (5.4, 5.4 + 0.35 * np.sin(1.4 * x) - 0.15 * x**2, BLUE, "-", r"$A_1$", r"$\Delta_1$ (even)"),
        (4.5, 4.5 + 0.25 * x - 0.12 * x**2, ORANGE, "--", r"$A_2$", r"$\Delta_2$ (odd)"),
        (3.5, 3.5 + 0.42 * x**1.2, BLUE, "-", r"$B_1$", r"$\Delta_1$"),
        (2.6, 2.6 - 0.35 * x + 0.15 * x**2, ORANGE, "--", r"$B_2$", r"$\Delta_2$"),
        (1.3, 1.3 + 0.55 * x - 0.12 * x**2, BLUE, "-", r"$E$", r"$\Delta_1$"),
        (1.3, 1.3 - 0.45 * x + 0.08 * x**2, ORANGE, "--", None, r"$\Delta_2$"),
    ]
    for y0, y, col, ls, gamma_lbl, line_lbl in curves:
        axis.plot(x, y, color=col, ls=ls, lw=2.3)
        axis.plot(0, y0, "o", color=INK, ms=5.5, zorder=5)
        if gamma_lbl:
            axis.text(-0.04, y0, gamma_lbl, ha="right", va="center", fontsize=11.5, color=INK)
        axis.text(1.03, y[-1], line_lbl, ha="left", va="center", fontsize=10.5, color=col)
    axis.annotate("the pair $E$ splits",
                  (0.32, 1.32), (0.45, 0.38), fontsize=10, color=INK,
                  arrowprops={"arrowstyle": "-", "color": GREY, "lw": 1.0})
    axis.set(xlim=(-0.18, 1.42), ylim=(0.0, 6.2), xticks=[0, 1], yticks=[])
    axis.set_xticklabels([r"$\Gamma$", r"$q=(h,0,0)$"])
    axis.set_ylabel(r"frequency $\omega$")
    save(figure, "compatibility")


def recipe_figure():
    """Bands and DOS of the recipes page, drawn by the code printed there."""
    text = (OUT.parent / "recipes.md").read_text().split("```python\n")[1:]
    code = [part.split("```")[0] for part in text]
    with plt.rc_context():
        plt.rcdefaults()
        draw = next(part for part in code if "bands.svg" in part)
        exec(code[0] + draw.replace('"bands.svg"', "target"), {"target": OUT / "recipe_bands.svg"})  # noqa: S102



def stability_figure():
    """Self-consistent frequency and curvature of the free energy, for the crystal of the guide on high temperature."""
    text = (OUT.parent / "THERMAL_PHONONS.md").read_text().split("```python\n")[1]
    guide = {}
    exec(text.split("```")[0], guide)  # noqa: S102
    crystal, harmonic, cubic, quartic = (guide[k] for k in ("crystal", "harmonic", "cubic", "quartic"))
    mesh, temperatures = [4, 4, 4], np.arange(600, 90, -10)
    move = np.sqrt(np.array([1 / 60, 1 / 30]) / (1 / 60 + 1 / 30)) * [1, -1]
    lines = []
    for s in scph_from_force_constants(crystal, harmonic, quartic, mesh, temperatures):
        curvature = free_energy_curvature(s.harmonic, cubic, mesh, s.temperature, quartic=quartic)
        # Modes at the zone centre: A against B, along one axis.
        values = [(move @ m.dynamical([0, 0, 0])[::3, ::3].real @ move) for m in (s.harmonic, curvature)]
        lines.append(np.sign(values) * 15.633302 * np.sqrt(np.abs(values)))
    lines = np.array(lines)
    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    k = np.flatnonzero(np.diff(np.sign(lines[:, 1])))[0]
    zero = temperatures[k : k + 2].mean()
    axis.axvspan(100, zero, color="#f3f3f3", lw=0)
    axis.axhline(0, color=GREY, lw=1)
    for column, color in ((0, BLUE), (1, ORANGE)):
        axis.plot(temperatures, lines[:, column], color=color)
    axis.text(590, 2.62, "self-consistent", color=BLUE, ha="right")
    axis.text(590, 0.62, "curvature of the\nfree energy", color=ORANGE, ha="right", va="center")
    axis.text((100 + zero) / 2, 2.4, "undistorted structure\nunstable", color=GREY, ha="center", va="center")
    axis.set(xlabel="temperature (K)", ylabel="frequency (THz)", xlim=(100, 600), ylim=(-1.3, 2.9))
    figure.tight_layout()
    save(figure, "stability")


def phonon(axis, start, end, color=INK, width=1.8):
    axis.plot(*zip(start, end, strict=True), color=color, lw=width, solid_capstyle="butt")


def closed(axis, centre, radius, color, width=1.8):
    axis.add_patch(Circle(centre, radius, fill=False, ec=color, lw=width))


def vertices(axis, *points):
    for point in points:
        axis.plot(*point, "o", color=INK, ms=6, zorder=5)


def diagram_parts_figure():
    """The elements of a diagram."""
    figure, axes = plt.subplots(1, 4, figsize=(9.2, 2.1))
    for axis, title in zip(axes, (r"line: phonon $q$", r"cubic vertex $\Phi_3$", r"quartic vertex $\Phi_4$", r"closed line: $\langle uu\rangle$"), strict=True):
        axis.set(xlim=(-1.3, 1.3), ylim=(-1.1, 1.25))
        bare(axis)
        axis.set_title(title, y=-0.22, fontsize=11)
    phonon(axes[0], (-1, 0), (1, 0))
    for axis, angles in ((axes[1], (180, 45, -45)), (axes[2], (135, 45, -45, -135))):
        for a in np.radians(angles):
            phonon(axis, (0, 0), (np.cos(a), np.sin(a)))
        vertices(axis, (0, 0))
    closed(axes[3], (0, 0.35), 0.6, AQUA)
    vertices(axes[3], (0, -0.25))
    figure.tight_layout()
    save(figure, "diagram_parts")


def dyson_figure():
    """The full propagator as a geometric series."""
    figure, axis = plt.subplots(figsize=(9.2, 1.3))
    axis.set(xlim=(0, 18.4), ylim=(-1, 1))
    bare(axis)
    phonon(axis, (0.2, 0), (2, 0), BLUE, 5)
    x = 2.0
    for count, sign in enumerate(("=", "+", "+")):
        axis.text(x + 0.5, 0, sign, ha="center", va="center", fontsize=15)
        x += 1
        phonon(axis, (x, 0), (x + 1.6, 0))
        x += 1.6
        for _ in range(count):
            axis.add_patch(Circle((x + 0.45, 0), 0.45, fc="#e3f0fd", ec=INK, lw=1.4))
            axis.text(x + 0.45, -0.02, r"$\Pi$", ha="center", va="center", fontsize=12)
            phonon(axis, (x + 0.9, 0), (x + 2.1, 0))
            x += 2.1
    axis.text(x + 0.35, 0, r"$+\ \cdots$", ha="left", va="center", fontsize=15)
    save(figure, "dyson")


def diagrams_figure():
    """Loop, tadpole, bubble and sunset with their wavevectors."""
    figure, axes = plt.subplots(1, 4, figsize=(9.6, 2.5))
    for axis, title in zip(axes, ("loop", "tadpole", "bubble", "sunset"), strict=True):
        axis.set(xlim=(-1.75, 1.75), ylim=(-1.1, 1.75))
        bare(axis)
        axis.set_title(title, y=-0.16, fontsize=12)
    loop, tadpole, bubble, sunset = axes
    for axis in (loop, tadpole):
        phonon(axis, (-1.6, -0.3), (1.6, -0.3))
        axis.text(-1.3, -0.62, "$q$", ha="center")
        axis.text(1.3, -0.62, "$q$", ha="center")
    closed(loop, (0, 0.25), 0.55, AQUA)
    vertices(loop, (0, -0.3))
    loop.text(0, 0.95, "$p$", ha="center")
    phonon(tadpole, (0, -0.3), (0, 0.4), ORANGE)
    closed(tadpole, (0, 0.85), 0.45, ORANGE)
    vertices(tadpole, (0, -0.3), (0, 0.4))
    tadpole.text(0, 1.42, "$p$", ha="center")
    tadpole.text(0.13, -0.05, r"$\Gamma$", ha="left")
    for axis, color in ((bubble, BLUE), (sunset, INK)):
        for side in (-1, 1):
            phonon(axis, (0.8 * side, 0.2), (1.65 * side, 0.2))
            axis.text(1.4 * side, -0.12, "$q$", ha="center")
        closed(axis, (0, 0.2), 0.8, color)
        vertices(axis, (-0.8, 0.2), (0.8, 0.2))
    bubble.text(0, 1.12, "$p$", ha="center")
    bubble.text(0, -0.92, "$q-p$", ha="center")
    phonon(sunset, (-0.8, 0.2), (0.8, 0.2))
    figure.tight_layout()
    save(figure, "diagrams")


def dressed_figure():
    """The self-consistent loop and the chain of bubbles."""
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(9.2, 4.0))
    for axis in (top, bottom):
        axis.set(xlim=(0, 14.5), ylim=(-0.6, 2.7))
        bare(axis)
    for x, circles, sign in ((0.2, 0, "="), (4.0, 1, "+"), (7.8, 2, r"$+\ \cdots$")):
        phonon(top, (x, 0), (x + 2.6, 0))
        y = 0
        for _ in range(max(circles, 1)):
            vertices(top, (x + 1.3, y))
            closed(top, (x + 1.3, y + 0.5), 0.5, AQUA, 1.8 if circles else 5)
            y += 1
        top.text(x + 3.2 + (0.3 if circles == 2 else 0), 0.4, sign, ha="center", va="center", fontsize=15)
    for x, circles, sign in ((0.2, 1, "+"), (3.95, 2, "+"), (8.7, 3, "")):
        phonon(bottom, (x, 0.9), (x + 0.7, 0.9))
        for i in range(circles):
            closed(bottom, (x + 1.2 + i, 0.9), 0.5, BLUE)
        vertices(bottom, *((x + 0.7 + i, 0.9) for i in range(circles + 1)))
        end = x + 0.7 + circles
        phonon(bottom, (end, 0.9), (end + 0.7, 0.9))
        bottom.text(end + 1.35 + (0 if sign else 0.3), 0.9, sign or r"$+\ \cdots$", ha="center", va="center", fontsize=15)
    save(figure, "dressed")


def double_well_figure():
    """A double well, its harmonic and effective parabolas, and the effective spring constant."""
    k, quartic, boltzmann = -1.0, 100.0, 8.617333e-5

    def spring(temperature):
        return k / 2 + np.sqrt(k**2 / 4 + quartic * boltzmann * temperature / 2)

    figure, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.5), width_ratios=[1.25, 1])
    x = np.linspace(-0.6, 0.6, 601)
    effective = spring(600)
    left.fill_between(x, -0.05, -0.05 + 0.07 * np.exp(-effective * x**2 / (2 * boltzmann * 600)), color="#e3f0fd", lw=0)
    left.plot(x, k * x**2 / 2 + quartic * x**4 / 24, color=INK)
    left.plot(x, k * x**2 / 2, color=ORANGE, ls="--")
    left.plot(x, effective * x**2 / 2, color=BLUE)
    left.text(0.73, 0.05, "potential", ha="right")
    left.text(0, 0.085, "effective\n(600 K)", ha="center", va="center")
    left.text(0.36, -0.035, "harmonic", ha="left", va="center")
    left.set(xlabel=r"displacement $x$ (Å)", ylabel="energy (eV)", xlim=(-0.6, 0.75), ylim=(-0.05, 0.12))
    t = np.linspace(0, 800, 401)
    right.axhline(0, color=GREY, lw=1)
    right.axhline(k, color=ORANGE, ls="--")
    right.plot(t, spring(t), color=BLUE)
    right.text(790, k + 0.08, "harmonic $k$", ha="right")
    right.text(790, 0.95, r"effective $k^{\rm eff}$", ha="right")
    right.set(xlabel="temperature (K)", ylabel=r"spring constant (eV/Å$^2$)", xlim=(0, 800), ylim=(-1.2, 1.6))
    figure.tight_layout()
    save(figure, "double_well")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for draw in (blocks_figure, two_steps_figure, ellipse_figure, tilt_figure, rutile_orders_figure, position_vectors_figure, bond_symmetry_figure, projection_figure, compatibility_figure,
                 spring_block_figure, dispersion_figure, ladder_figure, cell_phase_figure, surface_figure, by_hand_figure,
                 screw_figure, light_figure, neutron_figure, crossing_figure, thermal_figure, chain_figure, waves_figure, triangle_figure, star_figure, error_figure, tail_figure,
                 folding_figure, loto_figure, expansion_figure, scattering_figure, workflow_figure,
                 schur_figure, nonsymmorphic_figure, hierarchy_figure, wignerseitz_figure,
                 relaxation_figure, selfenergy_figure, lbte_figure, recipe_figure, stability_figure,
                 diagram_parts_figure, dyson_figure, diagrams_figure, dressed_figure, double_well_figure):
        draw()
