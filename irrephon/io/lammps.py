"""LAMMPS inputs in metal units, and forces, energies and stresses read back in the frame of the crystal."""

import re
from pathlib import Path

import numpy as np

from ..symmetry.supercell import lll_unimodular
from .vasp import OUTCAR_TOLERANCE, cartesian_mismatch

OUTPUT = "forces.dump"
_VALUES = ("pe", "pxx", "pyy", "pzz", "pxy", "pyz", "pxz")
_GPA = 1e-4  # GPa in one bar


def lammps_cell(lattice):
    """Compact cell of the same lattice in the orientation of LAMMPS, and the rotation into it.

    LAMMPS wants the first vector along x, the second in the xy plane and
    positive diagonal elements. A vector x of the crystal becomes `rotation @ x`.
    """
    compact = lattice @ lll_unimodular(lattice)
    if np.linalg.det(compact) < 0:
        compact = -compact
    q, r = np.linalg.qr(compact)
    signs = np.sign(np.diag(r))
    return signs[:, None] * r, (q * signs).T


def _types(species):
    return list(dict.fromkeys(species))


def prepare(crystal, template, derivative=1):
    """Commands that define the potential, such as pair_style and pair_coeff."""
    if derivative > 1:
        raise ValueError("LAMMPS inputs supply energies and forces, not force constants")
    if template is None or not re.search(r"^\s*pair_style\s", template, re.MULTILINE):
        raise ValueError("LAMMPS needs a template file with the pair_style and pair_coeff commands of the potential")
    for word in ("units", "atom_style", "read_data", "run", "minimize"):
        if re.search(rf"^\s*{word}\b", template, re.MULTILINE):
            raise ValueError(f"leave the command {word} out of the LAMMPS template, irrephon writes it")
    return template.rstrip() + "\n"


def write_folder(folder, cell, template, *, primitive=None, relax=False):
    """Write structure.data and run.lmp for one cell."""
    box, rotation = lammps_cell(cell.lattice)
    kinds = _types(cell.species)
    masses = [cell.masses[list(cell.species).index(k)] for k in kinds]
    # Positions inside the box, so that LAMMPS has nothing to wrap except rounding.
    frac = np.linalg.solve(box, rotation @ cell.cartesian.T).T
    positions = (frac - np.floor(frac)) @ box.T
    lines = ["irrephon", "", f"{cell.n_atoms} atoms", f"{len(kinds)} atom types", ""]
    lines += [f"0 {box[i, i]:.16g} {a}lo {a}hi" for i, a in enumerate("xyz")]
    lines += [f"{box[0, 1]:.16g} {box[0, 2]:.16g} {box[1, 2]:.16g} xy xz yz", "", "Masses", ""]
    lines += [f"{i} {m:.10g} # {k}" for i, (k, m) in enumerate(zip(kinds, masses, strict=True), 1)]
    lines += ["", "Atoms # charge", ""]
    for i, (k, x) in enumerate(zip(cell.species, positions, strict=True), 1):
        lines.append(f"{i} {kinds.index(k) + 1} 0 " + " ".join(f"{v:.16g}" for v in x))
    folder = Path(folder)
    (folder / "structure.data").write_text("\n".join(lines) + "\n")
    move = "min_style cg\nminimize 0 1e-10 10000 100000\n" if relax else ""
    values = " ".join(f"{v} $({v}:%.16g)" for v in _VALUES)
    (folder / "run.lmp").write_text(
        "units metal\natom_style charge\natom_modify map array sort 0 0\nbox tilt large\nread_data structure.data\n"
        f"{template}"
        "thermo_style custom step pe pxx pyy pzz pxy pyz pxz\n"
        f"{move}run 0\n"
        f'print "irrephon {values}" file values.txt\n'
        f"write_dump all custom {OUTPUT} id type x y z fx fy fz modify sort id format float %.16g\n"
    )


def _read_dump(folder, cell, relaxed):
    """Forces in the frame of the crystal, after comparing the box and the atoms with `cell`."""
    path = Path(folder) / OUTPUT
    lines = path.read_text().splitlines()
    heads = {line.split(":")[1].strip().split(" xy")[0]: i for i, line in enumerate(lines) if line.startswith("ITEM:")}
    box, rotation = lammps_cell(cell.lattice)
    try:
        bounds = next(i for i, line in enumerate(lines) if line.startswith("ITEM: BOX BOUNDS"))
        table = next(i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS"))
        count = int(lines[heads["NUMBER OF ATOMS"] + 1])
        limits = np.array([line.split() for line in lines[bounds + 1 : bounds + 4]], float)
        rows = np.array([line.split() for line in lines[table + 1 :]], float)
    except (KeyError, ValueError, StopIteration) as error:
        raise ValueError(f"{path} is not a finished force dump") from error
    if lines[table].split()[2:] != ["id", "type", "x", "y", "z", "fx", "fy", "fz"]:
        raise ValueError(f"{path} has other columns than run.lmp requests")
    if count != cell.n_atoms or rows.shape != (count, 8) or not np.isfinite(rows).all():
        raise ValueError(f"{path} has {len(rows)} atoms, expected {cell.n_atoms}")
    tilt = limits[:, 2] if limits.shape[1] == 3 else np.zeros(3)
    xy, xz, yz = tilt
    # LAMMPS prints the bounding box of a tilted cell.
    low = limits[:, 0] - [min(0, xy, xz, xy + xz), min(0, yz), 0]
    high = limits[:, 1] - [max(0, xy, xz, xy + xz), max(0, yz), 0]
    found = np.diag(high - low)
    found[0, 1], found[0, 2], found[1, 2] = xy, xz, yz
    if np.max(abs(found - box)) > OUTCAR_TOLERANCE:
        raise ValueError(f"{path} lattice vectors belong to another cell")
    rows = rows[np.argsort(rows[:, 0])]
    kinds = _types(cell.species)
    if rows[:, 0].tolist() != list(range(1, count + 1)) or rows[:, 1].tolist() != [
        kinds.index(k) + 1 for k in cell.species
    ]:
        raise ValueError(f"{path} lists other atoms than structure.data")
    if not relaxed and cartesian_mismatch(rows[:, 2:5] @ rotation, cell.cartesian, cell.lattice) > OUTCAR_TOLERANCE:
        raise ValueError(f"{path} positions belong to another structure")
    return rows[:, 5:] @ rotation


def _read_values(folder):
    path = Path(folder) / "values.txt"
    words = path.read_text().split() if path.is_file() else []
    if len(words) != 1 + 2 * len(_VALUES) or tuple(words[1::2]) != _VALUES:
        raise ValueError(f"{path} is missing or incomplete")
    values = np.array(words[2::2], float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains a non-finite value")
    return dict(zip(_VALUES, values, strict=True))


def read_response(folder, host, shift, derivative):
    """Energy in eV or forces in eV/Å of the supercell `host` displaced by `shift`."""
    moved = type(host)(host.lattice, host.species, _moved(host, shift), host.masses)
    forces = _read_dump(folder, moved, relaxed=False)
    return np.array(_read_values(folder)["pe"]) if derivative == 0 else forces.reshape(shift.shape)


def _moved(host, shift):
    return host.frac + np.linalg.solve(host.lattice, np.reshape(shift, (-1, 3)).T).T


def read_strained(folder, cell, source):
    """True stress in GPa, positive under tension, or energy in eV of a strained cell."""
    forces = _read_dump(folder, cell, relaxed=True)
    if np.max(abs(forces)) > 1e-3:
        raise ValueError(f"{folder}: the atoms are not relaxed, largest force {np.max(abs(forces)):.2g} eV/Å")
    v = _read_values(folder)
    if source == "energy":
        return v["pe"]
    pressure = np.array([[v["pxx"], v["pxy"], v["pxz"]], [v["pxy"], v["pyy"], v["pyz"]], [v["pxz"], v["pyz"], v["pzz"]]])
    rotation = lammps_cell(cell.lattice)[1]
    return -_GPA * rotation.T @ pressure @ rotation
