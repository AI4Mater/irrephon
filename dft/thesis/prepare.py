"""Write VASP inputs for the Al, NaCl-SCAN, ThO2 and PbTe results of Fu's thesis. Submits nothing.

Lattice constants, cutoffs and meshes come from thesis Table 7.1 and Appendix B.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from irrephon.joint import design_measurements
from irrephon.joint_io import write_joint_manifest
from irrephon.order import OrderMesh
from irrephon.order_design import design_order
from irrephon.order_io import write_order_inputs
from irrephon.strain_io import write_strain_inputs
from irrephon.structure import Crystal

ROOT = Path(__file__).resolve().parent
STEPS = (0.02, 0.03, 0.04, 0.05)  # cubic step h in Å
STRAINS = (0.01, 0.02)  # log volume
MASS = {"Al": 26.9815385, "Th": 232.0377, "Te": 127.6}
I3 = np.eye(3, dtype=int)
CUBE = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])  # conventional cell, thesis Eq. 2.5
BCC = np.array([[3, -1, -1], [-1, 3, -1], [-1, -1, 3]])  # thesis Eq. 7.13
STATIC = """PREC = Accurate
EDIFF = 1E-8
NELM = 200
LREAL = .FALSE.
IBRION = -1
NSW = 0
LWAVE = .FALSE.
LCHARG = .FALSE.
"""
INSULATOR = "ISMEAR = 0\nSIGMA = 0.05\n"
METAL = "ISMEAR = 1\nSIGMA = 0.2\n"
SCAN = "METAGGA = SCAN\nLASPH = .TRUE.\nALGO = All\n"


def read(poscar):
    return Crystal.from_poscar(poscar, masses=MASS)


class Material:
    """One material and functional with the settings shared by all its runs."""

    def __init__(self, a, species, sites, masses, cutoff, kmesh, tags, potentials):
        self.a, self.species, self.sites, self.masses = a, species, sites, masses
        self.cutoff, self.kmesh, self.tags = cutoff, kmesh, tags
        self.potentials = potentials  # library and dataset names, in POSCAR order

    def crystal(self, a=None):
        lattice = (self.a if a is None else a) / 2 * (np.ones((3, 3)) - np.eye(3))
        return Crystal(lattice, self.species, self.sites, self.masses)

    def incar(self, extra=""):
        return STATIC + f"ENCUT = {self.cutoff}\n" + self.tags + extra


PAIR = [[0, 0, 0], [0.5] * 3]
FLUORITE = [[0, 0, 0], [0.25] * 3, [0.75] * 3]
SALT = (["Na", "Cl"], PAIR, [22.98976928, 35.453])
THORIA = (["Th", "O", "O"], FLUORITE, [232.0377, 15.999, 15.999])
LEAD = (["Pb", "Te"], PAIR, [207.2, 127.6])
MATERIALS = {
    # The thesis mesh of 14 does not fold into the cells of the 8x8x8 phonon mesh. Pilot forces
    # differ from a mesh of 40 by 1.1% at 24, and from a mesh of 24 by 3.4% at 16.
    "al": Material(4.0361, ["Al"], [[0, 0, 0]], [26.9815385], 520, 24, METAL, "PBE Al"),
    "nacl_scan": Material(5.5138, *SALT, 625, 8, INSULATOR + SCAN, "PBE Na Cl"),
    "tho2_pbe": Material(5.6202, *THORIA, 400, 8, INSULATOR, "PBE Th O"),
    # Table 7.1 lists the PBE lattice constant. The other two are our own minima from the pilot.
    "tho2_scan": Material(5.5958, *THORIA, 400, 8, INSULATOR + SCAN, "PBE Th O"),
    "tho2_lda": Material(5.5359, *THORIA, 400, 8, INSULATOR, "LDA Th O"),
    "pbte": Material(6.3813, *LEAD, 350, 16, INSULATOR, "LDA Pb Te"),
}


def grid(cell, divisions):
    """Generalized regular mesh whose points are the folded primitive mesh. One division or three."""
    inverse = divisions * np.linalg.inv(cell)
    if not np.allclose(inverse, np.rint(inverse), atol=1e-9, rtol=0):
        raise ValueError("supercell does not fold the primitive k mesh")
    rows = "".join(" ".join(f"{x:.16g}" for x in row) + "\n" for row in np.asarray(cell) / np.reshape(divisions, (-1, 1)))
    return f"primitive {divisions} mesh equivalent\n0\nReciprocal\n{rows}0 0 0\n"


def fine_grid(lattice, cutoff, factor=2):
    """NGXF tags for `factor` times the fine grid that PREC = Accurate gives.

    SCAN energies change with the position of an atom between grid points. On the default grid
    that spoils displaced NaCl forces by 12.6%. Twice the grid leaves 0.3%, and 0.01% in ThO2.
    """
    tags = ""
    for axis, length in zip("XYZ", np.linalg.norm(lattice, axis=0)):
        n = int(np.ceil(2 * np.sqrt(cutoff / 3.80998) * length / np.pi))
        n += n % 2
        while not _smooth(n):
            n += 2
        tags += f"NG{axis}F = {2 * factor * n}\n"
    return tags


def _smooth(n):
    for prime in (2, 3, 5, 7):
        while n % prime == 0:
            n //= prime
    return n == 1


def deck(folder, material, crystal, *, kmesh=None, potentials=None, incar=None):
    """Complete a folder that holds a POSCAR. `crystal` is its primitive cell."""
    matrix = np.linalg.solve(crystal.lattice, read(folder / "POSCAR").lattice)
    cell = np.rint(matrix).astype(int)
    if not np.allclose(cell, matrix, atol=1e-7, rtol=0):
        raise ValueError(f"{folder} is not a supercell of its primitive lattice")
    text = material.incar() if incar is None else incar
    if SCAN in material.tags:
        text += fine_grid(read(folder / "POSCAR").lattice, material.cutoff)
    (folder / "INCAR").write_text(text)
    (folder / "KPOINTS").write_text(grid(cell, kmesh or material.kmesh))
    (folder / "potentials").write_text((potentials or material.potentials) + "\n")


def cubic_plan(name):
    """Seeded cubic designs, needed again by `fit_order_manifest`."""
    base, _, mesh = name.partition("/")
    cell, extra = {
        "al/cubic": (2 * CUBE, 1),
        "nacl_scan/cubic": (2 * I3, 2),
        "tho2/cubic2": (2 * I3, 1),
        "tho2/cubic_bcc": (BCC, 1),
        "pbte/cubic": (2 * CUBE, 1),
    }[f"{base.partition('_')[0] if base.startswith('tho2') else base}/{mesh}"]
    return design_order(OrderMesh(MATERIALS[base].crystal(), cell, 3), "HS-BID", extra_patterns=extra)


def write_harmonic(name, divisions):
    m = MATERIALS[name]
    write_joint_manifest(design_measurements(m.crystal(), divisions * I3), ROOT / name / "harmonic")
    for poscar in sorted((ROOT / name / "harmonic").glob("*/POSCAR")):
        deck(poscar.parent, m, m.crystal())


def polar_deck(folder, material, crystal):
    """Born charges and dielectric tensor. VASP has no LEPSILON response for SCAN, so that uses finite fields."""
    scan = SCAN in material.tags
    deck(folder, material, crystal, incar=material.incar("LCALCEPS = .TRUE.\n" if scan else "LEPSILON = .TRUE.\n"))
    if scan:  # finite fields accept only an automatic grid, here the same points
        k = material.kmesh
        (folder / "KPOINTS").write_text(f"regular\n0\nGamma\n{k} {k} {k}\n0 0 0\n")


def write_cubic(name, part="cubic"):
    m = MATERIALS[name]
    write_order_inputs(cubic_plan(f"{name}/{part}"), ROOT / name / part, STEPS, max_displacement=0.1 + 1e-9)
    for poscar in sorted((ROOT / name / part).glob("*/POSCAR")):
        deck(poscar.parent, m, m.crystal())


def write_strain(name, divisions, polar):
    from irrephon.gruneisen import strained_crystal

    m = MATERIALS[name]
    root = ROOT / name / "strain"
    write_strain_inputs(m.crystal(), divisions * I3, root, STRAINS, polar=polar)
    for i, h in enumerate(STRAINS):
        for label, sign in (("plus", 1), ("minus", -1)):
            primitive = strained_crystal(m.crystal(), sign * h)
            for poscar in sorted((root / f"s{i:02d}_{label}").glob("**/POSCAR")):
                write = polar_deck if poscar.parent.name == "dielectric" else deck
                write(poscar.parent, m, primitive)


def write_dielectric(name):
    m = MATERIALS[name]
    folder = ROOT / name / "polar/dielectric"
    folder.mkdir(parents=True)
    m.crystal().write_poscar(folder / "POSCAR")
    polar_deck(folder, m, m.crystal())


def write_pilot():
    """Energy-volume scans to identify the datasets, then force and timing checks."""
    root = ROOT / "pilot"
    root.mkdir()
    scans = {
        "al": ("al", 14, "PBE Al"),
        "nacl_scan_na": ("nacl_scan", 8, "PBE Na Cl"),
        "nacl_scan_napv": ("nacl_scan", 8, "PBE Na_pv Cl"),
        "tho2_pbe": ("tho2_pbe", 12, "PBE Th O"),
        "tho2_scan": ("tho2_scan", 12, "PBE Th O"),
        "tho2_lda": ("tho2_lda", 12, "LDA Th O"),
        "pbte_pbd": ("pbte", 16, "LDA Pb_d Te"),
        "pbte_pb": ("pbte", 16, "LDA Pb Te"),
    }
    for label, (name, kmesh, potentials) in scans.items():
        m = MATERIALS[name]
        for scale in (0.985, 0.99, 0.995, 1.0, 1.005, 1.01, 1.015):
            folder = root / f"eos_{label}_{scale:.3f}"
            folder.mkdir()
            center = 5.6202 if name.startswith("tho2") else m.a
            crystal = m.crystal(center * scale)
            crystal.write_poscar(folder / "POSCAR")
            deck(folder, m, crystal, kmesh=kmesh, potentials=potentials)
    # Largest cubic cell of each material. The 12-atom ThO2 cell tests its k mesh and cutoff.
    probes = {
        "al": ("al/cubic", 16, ((16, None), (24, None))),
        "nacl_scan": ("nacl_scan/cubic", 8, ((8, None),)),
        "tho2_pbe": ("tho2_pbe/cubic_bcc", 12, ((8, None), (20, None), (8, 600))),
        "tho2_scan": ("tho2_scan/cubic_bcc", 48, ((8, None),)),
        "pbte": ("pbte/cubic", 32, ((8, None), (16, None))),
    }
    for name, (plan, atoms, settings) in probes.items():
        m = MATERIALS[name]
        source = root / "source" / name
        source.parent.mkdir(exist_ok=True)
        write_order_inputs(cubic_plan(plan), source, STEPS[:1])
        geometry = next(
            p for p in sorted(source.glob("train_*/POSCAR"))[1:] if read(p).n_atoms == atoms
        )
        for kmesh, cutoff in settings:
            folder = root / f"force_{name}_{atoms}at_k{kmesh}_e{cutoff or m.cutoff}"
            folder.mkdir()
            (folder / "POSCAR").write_text(geometry.read_text())
            text = m.incar().replace(f"ENCUT = {m.cutoff}\n", f"ENCUT = {cutoff or m.cutoff}\n")
            deck(folder, m, m.crystal(), kmesh=kmesh, incar=text)
    names = sorted((p.parent.name for p in root.glob("*/POSCAR")), reverse=True)
    (root / "pilot.list").write_text("".join(f"{n}\n" for n in names))


def count():
    """Print the jobs of every written part by number of atoms."""
    for part in sorted({p.parent for p in ROOT.glob("*/*/") if p.is_dir()} | set(ROOT.glob("*/"))):
        for sub in sorted(part.glob("*/")):
            if part.name == "pilot" or part.name == "__pycache__":
                continue
            atoms = Counter(read(p).n_atoms for p in sub.glob("**/POSCAR"))
            if atoms:
                print(f"{sub.relative_to(ROOT)}: {sum(atoms.values())} jobs, by atoms {dict(sorted(atoms.items()))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("pilot", "al", "nacl_scan", "pbte", "tho2", "tho2_scan", "nacl_scan_forces", "count"))
    choice = parser.parse_args().part
    if choice == "pilot":
        write_pilot()
    elif choice == "al":
        write_harmonic("al", 8)
        write_cubic("al")
        write_strain("al", 8, polar=False)
    elif choice == "nacl_scan":
        write_dielectric("nacl_scan")
        write_harmonic("nacl_scan", 4)
        write_cubic("nacl_scan")
    elif choice == "pbte":
        write_dielectric("pbte")
        write_harmonic("pbte", 8)
        write_cubic("pbte")
    elif choice == "tho2":
        for name in ("tho2_pbe", "tho2_scan", "tho2_lda"):
            write_dielectric(name)
            write_harmonic(name, 4)
        write_cubic("tho2_pbe", "cubic2")
        write_cubic("tho2_pbe", "cubic_bcc")
        write_strain("tho2_pbe", 4, polar=True)
    elif choice == "nacl_scan_forces":
        write_harmonic("nacl_scan", 4)
        write_cubic("nacl_scan")
    elif choice == "tho2_scan":  # the linewidth figure is drawn with SCAN phonons
        write_harmonic("tho2_scan", 4)
        write_cubic("tho2_scan", "cubic_bcc")
        write_strain("tho2_scan", 4, polar=True)
    count()
