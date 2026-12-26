"""Draw the figures of the theory chapters. Run from the project root: python docs/figures.py"""

from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

from irrephon import Crystal, HarmonicModel, density_of_states, phonon_scattering, thermal_properties
from irrephon.dynamical import central_force_model
from irrephon.structure import diamond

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


def workflow_figure():
    figure, axis = plt.subplots(figsize=(10, 3.3))
    boxes = {
        "crystal": (0, 1, "crystal\n+ mesh"), "count": (2.1, 1, "count the\nindependent\nnumbers"),
        "design": (4.2, 1, "choose\ndisplaced\nsupercells"), "forces": (6.3, 1, "forces\nfrom DFT"),
        "fit": (8.4, 1, "fit and\ncheck"), "phonons": (4.2, -1, "phonons,\nDOS"),
        "strain": (6.3, -1, "Grüneisen\nparameters"), "transport": (8.4, -1, "linewidths,\nconductivity"),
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
    for x, y, text in ((2.1, 1.72, "Chapters 1 and 2"), (5.25, 1.72, "Chapter 3"), (2.95, -1, "Chapters 4 and 5")):
        axis.text(x, y, text, ha="center" if y > 0 else "right", va="center", color=GREY)
    axis.set(xlim=(-0.9, 9.3), ylim=(-1.7, 1.95))
    bare(axis)
    save(figure, "workflow")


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
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.6))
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
    right.text(150, 6.08, "$3n_a=6$", color=GREY)
    right.set(xlabel="temperature (K)", ylabel="heat capacity ($k_B$ per cell)", xlim=(0, 3000), ylim=(0, 6.6))
    save(figure, "thermal")
    return top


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


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for draw in (neutron_figure, crossing_figure, thermal_figure, chain_figure, waves_figure, triangle_figure, star_figure, error_figure, tail_figure,
                 folding_figure, loto_figure, scattering_figure, workflow_figure,
                 schur_figure, nonsymmorphic_figure, hierarchy_figure, wignerseitz_figure,
                 relaxation_figure, selfenergy_figure, lbte_figure):
        draw()
