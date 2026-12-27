"""Reconstruct Fu Fig. 10 and compare the force fit with and without NAC."""
import numpy as np
from matplotlib import pyplot as plt
from phonopy.physical_units import get_physical_units

from irrephon.harmonic.dynamical import dynamical_matrix, eigenvalues_to_thz
from irrephon.harmonic.interpolate import expand_mesh, pairs_from_mesh
from irrephon.harmonic.nac import NonanalyticCorrection
from benchmarks.reproduce_prb import _zirconia_points
from irrephon.harmonic.spectra import phonon_spectrum
from dft.joint_archive import read_archive
from .table_iii import ROOT, REFERENCE, partners, project


def printed_pairs(crystal, mesh):
    points = _zirconia_points()
    matrices = []
    for name, q in points.items():
        phi = np.zeros((9, 9), complex)
        for label, copies in partners(name, q).items():
            basis = np.hstack(copies)
            block = np.zeros((len(copies), len(copies)))
            block[np.triu_indices(len(copies))] = REFERENCE[name][label]
            block += np.triu(block, 1).T
            phi += basis @ np.kron(block, np.eye(copies[0].shape[1])) @ basis.conj().T
        matrices.append(phi)
    waves, full = expand_mesh(crystal, list(points.values()), matrices, mesh)
    pairs = pairs_from_mesh(crystal, mesh, full, waves)
    for name, q in points.items():
        groups, _ = project(crystal, pairs, name, q)
        for key, block in groups.items():
            np.testing.assert_allclose(block[np.triu_indices(len(block))], REFERENCE[name][key],
                                       atol=1e-10, rtol=0)
    return pairs


def path():
    # Cartesian coordinates in 2π/a. Choose adjacent arms for X-W-L.
    vertices = np.array([[0, 0, 0], [0, 0, 1], [.5, 0, 1], [.5, .5, .5], [0, 0, 0]])
    segments = np.diff(vertices, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    ticks = np.r_[0, np.cumsum(lengths)]
    steps = (320, 160, 226, 278)
    distance = np.r_[np.concatenate([np.linspace(a, b, n, endpoint=False)
                                     for a, b, n in zip(ticks, ticks[1:], steps)]), ticks[-1]]
    cart = np.column_stack([np.interp(distance, ticks, col) for col in vertices.T])
    return distance, ticks, cart @ ((np.ones((3, 3)) - np.eye(3)) / 2)


def spectra():
    archive = read_archive(ROOT / "hs_bid")
    c, mesh_matrix = archive.plan.model.crystal, archive.plan.model.mesh
    pairs = archive.pairs(archive.fit())
    printed = printed_pairs(c, mesh_matrix)
    distance, ticks, waves = path()
    units = get_physical_units()
    with np.load(ROOT / "dielectric/tensors.npz") as data:
        opts = dict(born=data["born"], dielectric=data["dielectric"], nac_factor=units.Hartree*units.Bohr)
    correction = NonanalyticCorrection(c, **opts)
    short = correction.remove_from_pairs(pairs, mesh_matrix)
    mass = np.sqrt(np.repeat(c.masses, 3))
    values = []
    for i, q in enumerate(waves):
        ray = waves[1] if i == 0 else waves[-2] if i == len(waves)-1 else None
        polar = dynamical_matrix(c, short, q) + correction.matrix(q, ray) / np.outer(mass, mass)
        matrices = np.stack([dynamical_matrix(c, printed, q), dynamical_matrix(c, pairs, q), polar])
        values.append(eigenvalues_to_thz(np.linalg.eigvalsh(matrices)))
    values = np.array(values)
    # Cross-check endpoints, mesh points and points inside each segment through the public API.
    mesh = np.max(abs(waves @ mesh_matrix - np.rint(waves @ mesh_matrix)), axis=1) < 1e-10
    indices = np.unique(np.r_[np.flatnonzero(mesh), 81, 407, 559, 809])
    for i in indices:
        ray = waves[-2] if i == len(waves)-1 else waves[1]
        for j, kw in [(1, {}), (2, dict(opts, supercell=mesh_matrix, q_direction=ray))]:
            result = phonon_spectrum(c, pairs, [waves[i]], **kw)[0]
            np.testing.assert_allclose(np.sort(result.frequencies), values[i, j], atol=2e-6, rtol=0)
    np.testing.assert_allclose(values[mesh][1:-1, 1], values[mesh][1:-1, 2], atol=1e-7)
    values[abs(values) < 2e-6] = 0
    np.savetxt(ROOT / "dispersion.csv", np.column_stack([distance, waves, mesh, values.reshape(len(waves), -1)]),
               delimiter=",", fmt="%.11g", comments="", header="distance_2pi_a,q1,q2,q3,on_mesh," +
               ",".join(f"{label}_{j+1}_THz" for label in ("Fu", "fit", "NAC") for j in range(9)))
    for idx in np.flatnonzero(mesh):
        print(waves[idx], values[idx, :, 0], values[idx, :, -1])
    return distance, ticks, mesh, values


def plot(distance, ticks, mesh, values):
    navy, blue, red, grey = "#142F46", "#126995", "#B9441E", "#627786"
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.edgecolor": grey,
                         "axes.labelcolor": navy, "xtick.color": navy, "ytick.color": navy})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.55), sharey=True)
    fig.subplots_adjust(left=.075, right=.972, top=.745, bottom=.155, wspace=.105)
    fig.text(.074, .92, "Cubic ZrO₂   /   Harmonic phonon dispersion", color=navy, size=21, weight="bold")
    fig.text(.075, .864, "Fluorite   •   a = 5.0303 Å   •   32 primitive cells   •   52 independent derivatives",
             color=grey, size=11)
    axes[0].set_ylabel("Frequency (THz)", fontsize=12)
    for ax, title in zip(axes, ("a    Fig. 10  ·  Without LO–TO splitting", "b    Effect of the polar correction")):
        ax.set_title(title, loc="left", color=navy, size=13, weight="bold", pad=29)
        ax.set_xlim(0, ticks[-1])
        ax.set_ylim(-7, 23)
        ax.set_xticks(ticks, list("ΓXWLΓ"), fontsize=12)
        ax.set_yticks([-5, 0, 5, 10, 15, 20], ["5i", "0", "5", "10", "15", "20"])
        ax.tick_params(length=0, pad=7)
        ax.axhspan(-7, 0, color="#F3F5F7")
        ax.axhline(0, color=grey, lw=.8)
        ax.grid(axis="y", color="#DFE5EA", lw=.6)
        for x in ticks[1:-1]:
            ax.axvline(x, color="#A4B4C0", ls="--", lw=.85)
    a, b = axes
    curves = a.plot(distance, values[:, 0], color=blue, lw=1.15)
    dots = a.plot(distance[mesh], values[mesh, 1], "o", ms=4.3, color=red, mec="white", mew=.5,
                  clip_on=False)
    base = b.plot(distance, values[:, 1], color=grey, lw=1.1, ls=(0, (4, 2)))
    nac = b.plot(distance, values[:, 2], color=red, lw=1.15)
    for ax, handles, labels in [(a, [curves[0], dots[0]], ["Fu Table III interpolation", "HS-BID mesh"]),
                                (b, [base[0], nac[0]], ["HS-BID", "HS-BID + NAC"])]:
        ax.legend(handles, labels, frameon=False, ncol=2, bbox_to_anchor=(0, 1.01), loc="lower left",
                  borderaxespad=0, borderpad=0, fontsize=10, labelcolor=navy)
    fig.text(.075, .045, "Imaginary frequencies appear below zero.   •   Γ limits follow the adjacent path segments.",
             fontsize=10, color=grey)
    fig.savefig(ROOT / "figure_10.pdf")
    fig.savefig(ROOT / "figure_10.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot(*spectra())
