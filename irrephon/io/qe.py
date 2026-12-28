"""Quantum ESPRESSO pw.x inputs made from the input of the primitive cell, and results read from pw.out."""

import re
from pathlib import Path

import numpy as np

from .vasp import OUTCAR_TOLERANCE, cartesian_mismatch

OUTPUT = "pw.out"
RYDBERG = 13.605693122994  # eV
BOHR = 0.529177210903  # Å
_CARDS = ("ATOMIC_SPECIES", "ATOMIC_POSITIONS", "K_POINTS", "CELL_PARAMETERS", "CONSTRAINTS", "OCCUPATIONS",
          "ATOMIC_VELOCITIES", "ATOMIC_FORCES", "SOLVENTS", "HUBBARD", "ADDITIONAL_K_POINTS")  # fmt: skip
# Values that would have to grow with the supercell.
_EXTENSIVE = ("nbnd", "tot_charge", "tot_magnetization", "nelup", "neldw", "nr1", "nr2", "nr3", "nr1s", "nr2s", "nr3s")


def _set(text, block, **values):
    """Set variables of a namelist and drop other settings of the same names."""
    match = re.search(rf"&{block}\b(.*?)^\s*/\s*$", text, re.IGNORECASE | re.DOTALL | re.MULTILINE)
    if not match:
        if block.lower() in ("control", "system"):
            raise ValueError(f"the Quantum ESPRESSO template has no &{block} namelist")
        end = re.search(r"&electrons\b.*?^\s*/\s*$", text, re.IGNORECASE | re.DOTALL | re.MULTILINE).end()
        text = text[:end] + f"\n&{block}\n/\n" + text[end:]
        return _set(text, block, **values)
    if not values:
        return text
    names = "|".join(re.escape(n) for n in values)
    body = re.sub(rf"(?<![\w(])(?:{names})\s*=\s*(?:'[^']*'|\"[^\"]*\"|[^,\s!]+)[ \t]*,?", "", match[1], flags=re.IGNORECASE)
    lines = [line for line in body.split("\n") if line.strip()]
    lines = [f"  {name} = {value}" for name, value in values.items()] + lines
    return text[: match.start()] + f"&{block}\n" + "\n".join(lines) + "\n/" + text[match.end() :]


def _cards(text):
    """Split the text into the namelists and a dictionary of cards."""
    pattern = rf"^[ \t]*({'|'.join(_CARDS)})\b"
    parts = re.split(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    bodies = [re.sub(r"[ \t]*[!#].*", "", body).rstrip() for body in parts[2::2]]
    return parts[0], dict(zip((name.upper() for name in parts[1::2]), bodies, strict=True))


def prepare(crystal, template, derivative=1):
    """A complete pw.x input of the primitive cell with an automatic k-point grid."""
    if derivative > 1:
        raise ValueError("Quantum ESPRESSO inputs supply energies and forces, not force constants")
    if template is None:
        raise ValueError("Quantum ESPRESSO needs a template, the pw.x input of your primitive cell")
    head, cards = _cards(template)
    bare = re.sub(r"!.*", "", head)
    for name in _EXTENSIVE:
        if re.search(rf"(?<!\w){name}\s*=", bare, re.IGNORECASE):
            raise ValueError(f"{name} depends on the size of the supercell, leave it out of the template")
    for name in ("SYSTEM", "CONTROL", "ELECTRONS"):
        if not re.search(rf"&{name}\b", bare, re.IGNORECASE):
            raise ValueError(f"the Quantum ESPRESSO template has no &{name.lower()} namelist")
    listed = {line.split()[0] for line in cards.get("ATOMIC_SPECIES", "").splitlines() if line.strip()}
    missing = sorted(set(crystal.species) - listed)
    if missing:
        raise ValueError(f"ATOMIC_SPECIES of the template lacks {', '.join(missing)}")
    if not _grid(cards):
        raise ValueError("the template needs K_POINTS automatic with the grid of the primitive cell")
    return template


def _grid(cards):
    words = cards.get("K_POINTS", "").replace("{", " ").replace("}", " ").replace("(", " ").replace(")", " ").split()
    if not words or words[0].lower() != "automatic" or len(words) != 7:
        return None
    return [int(w) for w in words[1:]]


def _divisions(cell, primitive, grid):
    """The same k points where a diagonal supercell allows it, else a grid at least as dense as the template."""
    matrix = np.linalg.solve(primitive.lattice, cell.lattice)
    repeats = np.rint(np.diag(matrix)).astype(int)
    if np.allclose(matrix, np.diag(repeats), atol=1e-6) and not np.any(np.mod(grid, repeats)):
        return np.array(grid) // repeats

    def lengths(crystal):
        return np.linalg.norm(np.linalg.inv(crystal.lattice), axis=1)

    spacing = np.max(lengths(primitive) / grid)
    return np.maximum(np.ceil(lengths(cell) / spacing - 1e-6), 1).astype(int)


def write_folder(folder, cell, template, *, primitive, relax=False):
    """Write pw.in for one cell."""
    head, cards = _cards(template)
    grid = _grid(cards)
    head = _set(head, "control", calculation="'relax'" if relax else "'scf'", tprnfor=".true.", tstress=".true.")
    kinds = [line for line in cards["ATOMIC_SPECIES"].splitlines() if line.strip()]
    size = dict(ibrav=0, nat=cell.n_atoms, ntyp=len(kinds))
    cleared = _set(head, "system", **size, celldm=0, A=0, B=0, C=0, cosAB=0, cosAC=0, cosBC=0)
    cleared = re.sub(r"celldm\s*\(\s*\d\s*\)\s*=\s*[^,\s!]+[ \t]*,?", "", cleared, flags=re.IGNORECASE)
    head = re.sub(r"^  (?:celldm|A|B|C|cosAB|cosAC|cosBC) = 0\n", "", cleared, flags=re.MULTILINE)
    if relax:
        head = _set(head, "ions")
    divisions = _divisions(cell, primitive, grid[:3])
    lines = [head.rstrip(), "ATOMIC_SPECIES", *kinds]
    lines += ["K_POINTS automatic", " ".join(str(int(n)) for n in [*divisions, *grid[3:]])]
    lines += ["CELL_PARAMETERS angstrom", *(" ".join(f"{x:.12f}" for x in row) for row in cell.lattice.T)]
    lines.append("ATOMIC_POSITIONS crystal")
    lines += [k + " " + " ".join(f"{x:.14f}" for x in np.mod(row, 1.0)) for k, row in zip(cell.species, cell.frac)]
    for name, body in cards.items():
        if name not in ("ATOMIC_SPECIES", "K_POINTS", "CELL_PARAMETERS", "ATOMIC_POSITIONS"):
            lines.append(name + body)
    (Path(folder) / "pw.in").write_text("\n".join(lines) + "\n")


def _read_output(folder, cell):
    """Text of a finished pw.out that belongs to `cell`."""
    path = Path(folder) / OUTPUT
    text = path.read_text(errors="replace")
    if len(re.findall(r"^\s*number of atoms/cell", text, re.MULTILINE)) > 1:
        raise ValueError(f"{path} contains several runs, keep only the last one")
    if "JOB DONE." not in text or "convergence NOT achieved" in text or "convergence has been achieved" not in text:
        raise ValueError(f"{path} is incomplete or its electronic loop is unconverged")
    if "BFGS Geometry Optimization" in text and "bfgs converged in" not in text:
        raise ValueError(f"{path} has no finished relaxation")
    count = re.search(r"number of atoms/cell\s+=\s+(\d+)", text)
    if count is None or int(count[1]) != cell.n_atoms:
        raise ValueError(f"{path} does not list the cell and its {cell.n_atoms} atoms")
    number = r"(-?\d+\.\d+)"
    # With ibrav = 0 the unit of length is the first lattice vector.
    unit = np.linalg.norm(cell.lattice[:, 0])
    length = re.search(rf"lattice parameter \(alat\)\s+=\s+{number}\s+a\.u\.", text)
    # It is printed in bohr with four decimals.
    if length is None or abs(float(length[1]) * BOHR - unit) > OUTCAR_TOLERANCE * max(1.0, unit / 10) + 5e-5 * BOHR:
        raise ValueError(f"{path} lattice vectors belong to another cell")
    axes = re.findall(rf"a\([123]\) = \(\s*{number}\s+{number}\s+{number}\s*\)", text)[:3]
    sites = re.findall(rf"^\s+\d+\s+(\S+)\s+tau\(\s*\d+\) = \(\s*{number}\s+{number}\s+{number}\s*\)", text, re.MULTILINE)
    sites = sites[: cell.n_atoms]
    if len(axes) != 3 or len(sites) != cell.n_atoms:
        raise ValueError(f"{path} does not list the cell and its {cell.n_atoms} atoms")
    if np.max(abs(np.array(axes, float) * unit - cell.lattice.T)) > OUTCAR_TOLERANCE * max(1.0, unit / 10):
        raise ValueError(f"{path} lattice vectors belong to another cell")
    if [re.sub(r"[^A-Za-z]", "", s[0]) for s in sites] != [re.sub(r"[^A-Za-z]", "", k) for k in cell.species]:
        raise ValueError(f"{path} lists other atoms than pw.in")
    positions = np.array([s[1:] for s in sites], float) * unit
    if cartesian_mismatch(positions, cell.cartesian, cell.lattice) > OUTCAR_TOLERANCE:
        raise ValueError(f"{path} positions belong to another structure")
    return path, text


def _forces(path, text, n_atoms):
    start = text.rfind("Forces acting on atoms")
    rows = re.findall(
        r"^\s+atom\s+(\d+)\s+type\s+\d+\s+force =\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", text[max(start, 0) :], re.MULTILINE
    )[:n_atoms]
    if start < 0 or [int(r[0]) for r in rows] != list(range(1, n_atoms + 1)):
        raise ValueError(f"{path} has no complete force table")
    return np.array([r[1:] for r in rows], float) * RYDBERG / BOHR


def _energy(path, text):
    values = re.findall(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", text, re.MULTILINE)
    if not values:
        raise ValueError(f"{path} has no total energy")
    return float(values[-1]) * RYDBERG


def read_response(folder, host, shift, derivative):
    """Energy in eV or forces in eV/Å of the supercell `host` displaced by `shift`."""
    frac = host.frac + np.linalg.solve(host.lattice, np.reshape(shift, (-1, 3)).T).T
    path, text = _read_output(folder, type(host)(host.lattice, host.species, frac, host.masses))
    if derivative == 0:
        return np.array(_energy(path, text))
    return _forces(path, text, host.n_atoms).reshape(shift.shape)


def read_strained(folder, cell, source):
    """True stress in GPa, positive under tension, or energy in eV of a strained cell."""
    path, text = _read_output(folder, cell)
    if source == "energy":
        return _energy(path, text)
    start = text.rfind("total   stress")
    rows = [line.split() for line in text[max(start, 0) :].splitlines()[1:4]]
    if start < 0 or [len(r) for r in rows] != [6, 6, 6]:
        raise ValueError(f"{path} has no stress tensor")
    # The last three columns are in kbar and positive under compression.
    return -0.1 * np.array([r[3:] for r in rows], float)
