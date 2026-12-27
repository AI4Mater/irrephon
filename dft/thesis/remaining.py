"""Write VASP inputs for the graphene, NbSe2, AuZn, Pu and U results that are still open. Submits nothing.

Cutoffs, k meshes and lattice constants come from the PRB, Sec. II, and thesis Table 7.1. A k mesh
that does not fold into the supercells is replaced by the nearest one that does. NbSe2, α-Pu and α-U
have free atomic positions that the thesis omits. Run `relax` first, then `choose`, then `phonons`.
"""

import argparse
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from dft.graphene.fu_modes import PARTNERS, POINTS
from dft.thesis.prepare import METAL, STATIC, grid
from irrephon.derivatives.differences import central_stencil
from irrephon.derivatives.order import OrderMesh
from irrephon.derivatives.design import design_order
from irrephon.io.order import write_order_inputs
from irrephon.io.strain import write_strain_inputs
from irrephon.symmetry.structure import Crystal
from irrephon.symmetry.supercell import cells_in_supercell, supercell_crystal

ROOT = Path(__file__).resolve().parent
MASS = {"C": 12.011, "Nb": 92.90637, "Se": 78.971, "Au": 196.96657, "Zn": 65.38, "Pu": 244.0, "U": 238.02891}
UNIT = 0.01 / np.sqrt(3)  # spacing of the steps in supplement Fig. 2, Å
GRAPHENE = STATIC + "ADDGRID = .TRUE.\nENCUT = 625\nISMEAR = 0\nSIGMA = 0.2\n"  # as in the archived runs
AREAS = (0.01, 0.02, 0.04)  # log area, for three strain derivatives


def flat(n):
    return np.diag([n, n, 1])


TWO_K = np.array([[2, 2, 0], [-2, 4, 0], [0, 0, 1]])


@cache
def graphene():
    """The archived cell with exact coordinates. Its rounding makes equal displacements look different."""
    a = 2.44994
    return Crystal([[a, -a / 2, 0], [0, a * np.sqrt(3) / 2, 0], [0, 0, 20]], ["C"] * 2, [[0, 0, 0], [1 / 3, 2 / 3, 0]],
                   [MASS["C"]] * 2)


def deck(folder, crystal, incar, kmesh, potentials):
    """Complete a folder that holds a POSCAR. `crystal` is its primitive cell."""
    supercell = Crystal.from_poscar(folder / "POSCAR", masses=MASS)
    matrix = np.linalg.solve(crystal.lattice, supercell.lattice)
    cell = np.rint(matrix).astype(int)
    if not np.allclose(cell, matrix, atol=1e-7, rtol=0):
        raise ValueError(f"{folder} is not a supercell of its primitive lattice")
    (folder / "INCAR").write_text(incar)
    (folder / "KPOINTS").write_text(grid(cell, kmesh))
    (folder / "potentials").write_text(potentials + "\n")


def decks(root, crystal, incar, kmesh, potentials):
    for poscar in sorted(root.glob("**/POSCAR")):
        deck(poscar.parent, crystal, incar, kmesh, potentials)


# Bundled sets. The steps are multiples of UNIT, which is how Fu's points are spaced.
BUNDLED = {
    # name: mesh, order, basis, multiples of UNIT, further steps in Å
    "sbb_n2": (flat(6), 2, "SBB", range(1, 11), ()),
    "sbb_n3_2x2": (flat(2), 3, "SBB", range(1, 11), ()),
    "sbb_n3_2k": (TWO_K, 3, "SBB", range(1, 11), (0.02, 0.06, 0.14)),  # single steps of PRB Fig. 8
    "sbb_n4_2x2": (flat(2), 4, "SBB", range(1, 11), ()),
    "cno_n4_2x2": (flat(2), 4, "random", range(1, 11), ()),
    "sbb_n4_3x3": (flat(3), 4, "SBB", (3, 4, 5, 6, 8), ()),
    "sbb_n5_2x2": (flat(2), 5, "SBB", range(3, 11), ()),  # smaller steps drown in force noise
}
LONE = {"lid_n3_2k": (TWO_K, 3, (2, 3, 4, 5)), "lid_n4_2x2": (flat(2), 4, (3, 4, 5, 6))}
# One derivative each over Fu's own steps, read from the markers of thesis Fig. 4.2.
SERIES = {
    "fig4a": (np.array([[1, 1, 0], [-1, 2, 0], [0, 0, 1]]), [("K", "A1'", 0)] * 2, 0.0011547 * np.arange(1, 26)),
    "fig4b": (np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]]), [("Γ", "E2g", 1), ("Ma", "A1g", 0), ("Ma", "B2g", 0)],
              0.0035355 * np.arange(1, 21)),
    "fig4c": (np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]]),
              [("Γ", "E2g", 0), ("Γ", "E2g", 1), ("Ma", "B2u", 0), ("Ma", "B2u", 0)], 0.0035355 * np.arange(1, 16)),
}


def steps(multiples, extra=()):
    return tuple(sorted({*(UNIT * k for k in multiples), *extra}))


def graphene_steps(name):
    return steps(*BUNDLED[name][3:]) if name in BUNDLED else steps(LONE[name][2])


@cache
def graphene_plan(name):
    """Seeded design of a graphene set, needed again by `fit_order_manifest`."""
    if name in BUNDLED:
        mesh, order, basis, *_ = BUNDLED[name]
        # Fourth and fifth order carry the default 25% extra patterns.
        return design_order(OrderMesh(graphene(), mesh, order), "SS-BID", basis=basis,
                            extra_patterns=None if order > 3 else 1)
    mesh, order, _ = LONE[name]
    return design_order(OrderMesh(graphene(), mesh, order), "LID")


def mode(cell, point, irrep, partner):
    """Fu's symmetry mode as a real displacement of every atom in a supercell, cell-major."""
    axes = np.kron(np.eye(2), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    # The rows of PARTNERS project a displacement onto a mode. The mode itself is the conjugate.
    vector = (np.conj(PARTNERS[point][irrep][partner]) @ axes).reshape(2, 3)
    b, ab = POINTS[point]
    phase = np.exp(2j * np.pi * (cells_in_supercell(cell) @ [ab - b, b, 0]))
    u = (phase[:, None, None] * vector).real
    return u / np.linalg.norm(u, axis=-1).max()


def write_series(root, crystal, cell, probes, amplitudes):
    """Central differences of the force along given legs, for derivatives measured alone.

    `probes` has shape (probes, legs, cells, atoms, 3) with a largest atomic displacement of one.
    Force derivative p at step h is the sum of weight times force over the entries of `series`.
    """
    host = supercell_crystal(crystal, cell)
    names, series, shifts = {}, [], []
    for p, legs in enumerate(probes):
        for h in amplitudes:
            for offset, weight in central_stencil(np.asarray(legs)):
                shift = h * np.asarray(offset).reshape(-1, 3)
                key = tuple(np.rint(shift * 1e9).astype(int).ravel())
                if key not in names:
                    names[key] = f"g{len(names):05d}"
                    shifts.append(shift)
                series.append([p, float(h), names[key], float(weight / h ** len(legs))])
    root.mkdir(parents=True)
    for name, shift in zip(names.values(), shifts, strict=True):
        (root / name).mkdir()
        frac = host.frac + np.linalg.solve(host.lattice, shift.T).T
        Crystal(host.lattice, host.species, frac, host.masses).write_poscar(root / name / "POSCAR")
    data = dict(format="series-1", cell=np.asarray(cell).tolist(), legs=np.asarray(probes).tolist(), series=series,
                shifts={n: s.tolist() for n, s in zip(names.values(), shifts, strict=True)})
    (root / "series.json").write_text(json.dumps(data) + "\n")


def write_harmonics():
    """The 12-point phonon mesh, and phonons at strained areas."""
    base, g = ROOT / "graphene", graphene()
    plan = design_order(OrderMesh(g, flat(12), 2), "HS-BID")
    write_order_inputs(plan, base / "harmonic12", (0.01,), holdout_seed=None)
    decks(base / "harmonic12", g, GRAPHENE, (96, 96, 1), "LDA C")
    write_strain_inputs(g, flat(6), base / "strain6", AREAS, strain=2)
    from irrephon.anharmonic.gruneisen import strained_crystal

    for i, h in enumerate(AREAS):
        for label, sign in (("plus", 1), ("minus", -1)):
            decks(base / f"strain6/s{i:02d}_{label}", strained_crystal(g, sign * h, 2), GRAPHENE, (102, 102, 1), "LDA C")


def write_set(name):
    """One bundled, lone or single-derivative set of graphene."""
    root, g = ROOT / "graphene" / name, graphene()
    if name in SERIES:
        cell, legs, amplitudes = SERIES[name]
        write_series(root, g, cell, [[mode(cell, *leg) for leg in legs]], amplitudes)
    else:
        write_order_inputs(graphene_plan(name), root, graphene_steps(name))
    decks(root, g, GRAPHENE, (102, 102, 1), "LDA C")


def write_quintic_check(every=15, multiples=(4, 5, 6, 8)):
    """Every 15th fifth-order measurement of the lone design, the kind of subset shown in PRB Fig. 9."""
    plan = design_order(OrderMesh(graphene(), flat(2), 5), "LID")
    for m in plan.measurements:
        root = ROOT / "graphene/lid_n5_2x2" / f"cell{m.cell.shape[0]}"
        write_series(root, graphene(), m.cell.cell, m.directions[::every], steps(multiples))
        decks(root, graphene(), GRAPHENE, (102, 102, 1), "LDA C")


# Metals. Smearing is not stated anywhere in the thesis. This is the choice that reproduced Al.
def metal(cutoff, extra=""):
    return STATIC + "ISPIN = 1\n" + f"ENCUT = {cutoff}\n" + METAL + extra


def hubbard(u):
    return f"LDAU = .TRUE.\nLDAUTYPE = 2\nLDAUL = 3\nLDAUU = {u}\nLDAUJ = 0\nLMAXMIX = 6\n" if u else ""


CUBIC = np.eye(3)
BODY = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / 2


def simple(a, cell, species, frac):
    return Crystal(a * cell, species, frac, [MASS[s] for s in species])


READY = {
    # name: crystal, phonon meshes, k mesh, INCAR, potentials
    "auzn_lda": (simple(3.0999, CUBIC, ["Au", "Zn"], [[0, 0, 0], [0.5] * 3]), (8,), 24, metal(520), "LDA Au Zn"),
    "auzn_pbe": (simple(3.1875, CUBIC, ["Au", "Zn"], [[0, 0, 0], [0.5] * 3]), (8,), 24, metal(520), "PBE Au Zn"),
    # The PBE curve of Fig. 7.17 matches PBE at the LDA lattice constant, not at the 3.1875 Å of Table 7.1.
    "auzn_pbe_3.0999": (simple(3.0999, CUBIC, ["Au", "Zn"], [[0, 0, 0], [0.5] * 3]), (8,), 24, metal(520), "PBE Au Zn"),
    "gamma_u": (simple(3.4325, BODY, ["U"], [[0, 0, 0]]), (4, 8), 16, metal(520), "PBE U"),
}


def nbse2(xx=0.0, yy=0.0):
    """2H stacking with Nb on 2b and Se on 4f. The published z = 0.118 is only the starting value."""
    a, c, z = 3.5038, 13.7213, 0.118
    lattice = np.diag([1 + xx, 1 + yy, 1]) @ np.array([[a, -a / 2, 0], [0, a * np.sqrt(3) / 2, 0], [0, 0, c]])
    p, q = [1 / 3, 2 / 3], [2 / 3, 1 / 3]
    frac = [[0, 0, 0.25], [0, 0, 0.75], [*p, z], [*q, -z], [*q, 0.5 + z], [*p, 0.5 - z]]
    return Crystal(lattice, ["Nb"] * 2 + ["Se"] * 4, frac, [MASS["Nb"]] * 2 + [MASS["Se"]] * 4)


def alpha_u(ratio):
    """Table 7.1 gives the primitive lengths. `ratio` is b/a of the conventional cell, 2.063 in experiment."""
    edge, c, y = 3.2886, 4.8626, 0.10228
    a = 2 * edge / np.sqrt(1 + ratio**2)
    lattice = np.array([[a / 2, a / 2, 0], [-a * ratio / 2, a * ratio / 2, 0], [0, 0, c]])
    return Crystal(lattice, ["U"] * 2, [[-y, y, 0.25], [y, -y, 0.75]], [MASS["U"]] * 2)


def alpha_pu(beta):
    """Lengths of Table 7.1. Starting positions of Zachariasen and Ellinger, Acta Cryst. 16, 777 (1963)."""
    sites = [(0.345, 0.162), (0.767, 0.168), (0.128, 0.340), (0.657, 0.457),
             (0.025, 0.618), (0.473, 0.653), (0.328, -0.074), (0.869, 0.894)]
    a, b, c, t = 5.9207, 4.4688, 10.9462, np.radians(beta)
    lattice = np.array([[a, 0, c * np.cos(t)], [0, b, 0], [0, 0, c * np.sin(t)]])
    frac = [v for x, z in sites for v in ([x, 0.25, z], [-x, 0.75, -z])]
    return Crystal(lattice, ["Pu"] * 16, frac, [MASS["Pu"]] * 16)


# name: starting cells, phonon mesh, k mesh, INCAR, potentials, amplitudes in Å
RELAXED = {
    "nbse2": ({"start": nbse2()}, (6, 6, 1), (24, 24, 10), metal(550), "PBE Nb_pv Se", (0.01, 0.02)),
    "nbse2_xx": ({"start": nbse2(xx=0.01)}, (6, 6, 1), (24, 24, 10), metal(550), "PBE Nb_pv Se", (0.01, 0.02)),
    "nbse2_yy": ({"start": nbse2(yy=0.01)}, (6, 6, 1), (24, 24, 10), metal(550), "PBE Nb_pv Se", (0.01, 0.02)),
    **{f"alpha_u_{int(10 * u):02d}": ({f"ratio_{r:.3f}": alpha_u(r) for r in (2.003, 2.033, 2.063, 2.093, 2.123) + (2.153,) * (u == 0)},
                                      (4, 4, 4), 12, metal(520, hubbard(u)), "PBE U", (0.01, 0.02))
       for u in (0, 0.5, 1.0)},
    "alpha_pu": ({f"beta_{b:.1f}": alpha_pu(b) for b in (99.8, 100.8, 101.8, 102.8, 103.8)},
                 (1, 1, 1), 4, metal(260), "PBE Pu", (0.01, 0.02)),
}


def write_ready():
    for name, (crystal, meshes, kmesh, incar, potentials) in READY.items():
        for n in meshes:
            plan = design_order(OrderMesh(crystal, n * np.eye(3, dtype=int), 2), "HS-BID")
            for h in (0.01, 0.02):
                root = ROOT / name / f"harmonic{n}/h{h:.2f}"
                write_order_inputs(plan, root, (h,), holdout_seed=None)
                decks(root, crystal, incar, kmesh, potentials)


def write_relax():
    for name, (cells, _, kmesh, incar, potentials, _) in RELAXED.items():
        for label, crystal in cells.items():
            folder = ROOT / name / "relax" / label
            if folder.exists():
                continue
            folder.mkdir(parents=True)
            crystal.write_poscar(folder / "POSCAR")
            moving = incar.replace("IBRION = -1\nNSW = 0", "IBRION = 1\nNSW = 80\nISIF = 2\nEDIFFG = -1E-4")
            if moving == incar:
                raise ValueError("static tags not found")
            deck(folder, crystal, moving, kmesh, potentials)


def energy(folder):
    lines = [s for s in (folder / "OUTCAR").read_text(errors="replace").splitlines() if "free  energy   TOTEN" in s]
    if "reached required accuracy" not in (folder / "OUTCAR").read_text(errors="replace"):
        raise ValueError(f"{folder} did not finish relaxing")
    return float(lines[-1].split()[-2])


def write_choice(names):
    """One more relaxation at the minimum of a parabola through the scanned cells."""
    for name in names or ("alpha_u_00", "alpha_u_05", "alpha_u_10", "alpha_pu"):
        build = alpha_pu if name == "alpha_pu" else alpha_u
        cells, _, kmesh, incar, potentials, _ = RELAXED[name]
        x = np.array([float(k.split("_")[1]) for k in cells])
        e = np.array([energy(ROOT / name / "relax" / k) for k in cells])
        a, b, _ = np.polyfit(x, e, 2)
        best = -b / (2 * a)
        if a <= 0 or not x[0] < best < x[-1]:
            raise ValueError(f"{name} has no minimum inside the scan, energies {e}")
        folder = ROOT / name / "relax/best"
        folder.mkdir()
        crystal = build(best)
        crystal.write_poscar(folder / "POSCAR")
        deck(folder, crystal, incar.replace("IBRION = -1\nNSW = 0", "IBRION = 1\nNSW = 80\nISIF = 2\nEDIFFG = -1E-4"),
             kmesh, potentials)
        print(f"{name}: {best:.4f}")


def relaxed_crystal(name):
    folder = ROOT / name / "relax" / ("start" if name.startswith("nbse2") else "best")
    energy(folder)
    return Crystal.from_poscar(folder / "CONTCAR", masses=MASS)


def write_phonons(names, crystal=relaxed_crystal):
    for name in names:
        _, mesh, kmesh, incar, potentials, amplitudes = RELAXED[name]
        cell = crystal(name)
        plan = design_order(OrderMesh(cell, np.diag(mesh), 2), "HS-BID")
        for h in amplitudes:
            root = ROOT / name / f"harmonic/h{h:.2f}"
            write_order_inputs(plan, root, (h,), holdout_seed=None)
            decks(root, cell, incar, kmesh, potentials)


def count():
    names = ["graphene", *READY, *RELAXED]
    for sub in sorted(p for n in names for p in (ROOT / n).glob("*/")):
        atoms = Counter(Crystal.from_poscar(p, masses=MASS).n_atoms for p in sub.glob("**/POSCAR"))
        print(f"{sub.relative_to(ROOT)}: {sum(atoms.values())} jobs, by atoms {dict(sorted(atoms.items()))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("graphene", "quintic", "metals", "relax", "choose", "phonons", "count"))
    parser.add_argument("names", nargs="*", help="materials for phonons or graphene sets, default all")
    args = parser.parse_args()
    if args.part == "graphene":
        for name in args.names or ["harmonics", *BUNDLED, *LONE, *SERIES]:
            write_harmonics() if name == "harmonics" else write_set(name)
    elif args.part == "quintic":
        write_quintic_check()
    elif args.part == "metals":
        write_ready()
    elif args.part == "relax":
        write_relax()
    elif args.part == "choose":
        write_choice(args.names)
    elif args.part == "phonons":
        write_phonons(args.names or list(RELAXED))
    else:
        count()
