"""Reading and checking VASP files.

Every reader compares the lattice, the positions and the electronic
convergence printed by VASP with what the calculation was meant to be, so a
file in the wrong folder is refused.
"""

import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np

from ..harmonic.modes import EV_OVER_AMU_TO_THZ2
from ..symmetry.structure import Crystal

# A VASP TOTAL-FORCE coordinate printed to five decimals is off by at most
# 5e-6 Å per component, about 1e-5 Å in length. This window accepts that
# printout and still rejects a 0.01 Å step that is wrong by about a percent.
OUTPUT = "OUTCAR"
OUTCAR_TOLERANCE = 2e-5


def prepare(crystal, template, derivative=1):
    """VASP inputs other than POSCAR are left to the caller."""
    if template is not None:
        raise ValueError("VASP takes no template, add INCAR, KPOINTS and POTCAR to every folder")
    if derivative > 2:
        raise ValueError("VASP supplies energies, forces and force constants only")


def write_folder(folder, cell, template=None, *, primitive=None, relax=False):
    """Write the POSCAR of one cell."""
    cell.write_poscar(Path(folder) / "POSCAR")


def read_response(folder, host, shift, derivative):
    """Energy in eV, forces in eV/Å or force constants in eV/Å² of `host` displaced by `shift`."""
    folder = Path(folder)
    name = folder.name
    text = (folder / OUTPUT).read_text(errors="replace")
    # Linear response iterates further after the ground-state forces.
    reached = text.find("EDIFF is reached") if derivative == 2 else text.rfind("EDIFF is reached")
    if not (
        0 <= reached < text.rfind("TOTAL-FORCE") < text.rfind("Elapsed time (sec)")
        and (derivative == 2 or text.count("TOTAL-FORCE") == 1)
    ):
        raise ValueError(f"{name}: incomplete, unconverged or nonstatic calculation")
    if derivative == 2:
        check_response_loops(text, name)
    permutation = vasp_site_permutation(host.species)
    forces = read_geometry(folder.parent, host, permutation, shift.shape, name, shift, set())
    if derivative == 1:
        return forces
    if derivative == 0:
        return read_energy(text, name)
    return read_force_constants(folder / "vasprun.xml", host, permutation, shift)


def read_strained(folder, cell, source):
    """True stress in GPa, positive under tension, or energy in eV of a strained cell."""
    path = Path(folder) / OUTPUT
    check_lattice(path, cell.lattice)
    check_converged(path)
    check_relaxed(path)
    return (read_stress if source == "stress" else read_energy)(path.read_text(errors="replace"), path.parent.name)


def vasp_site_permutation(species: list[str]) -> np.ndarray:
    """POSCAR species groups, as indices into the original site list.

    `permutation[vasp_index]` is the index in `species`. Groups follow the
    first occurrence of each name.
    """
    order = []
    for name in species:
        if name not in order:
            order.append(name)
    permutation = [index for name in order for index, item in enumerate(species) if item == name]
    return np.asarray(permutation, dtype=int)


def read_geometry(root, host, order, shape, label, shift, seen):
    """Read one static force table in cell-major order for an expected displacement."""
    _require_poscar(root / label / "POSCAR", host, shift, order)
    path = root / label / "OUTCAR"
    stat = path.stat()
    key = (stat.st_dev, stat.st_ino)
    if key in seen:
        raise ValueError(f"{label}: reused OUTCAR")
    seen.add(key)
    positions, table = read_force_table(path, host.n_atoms)
    target = (host.cartesian + shift.reshape(-1, 3))[order]
    if positions is None or cartesian_mismatch(positions, target, host.lattice) > OUTCAR_TOLERANCE:
        raise ValueError(f"{label}: OUTCAR positions missing or inconsistent")
    check_lattice(path, host.lattice)
    check_converged(path)
    return table[np.argsort(order)].reshape(shape[0], shape[1], 3)


def _require_poscar(path, host, shift, order):
    """Refuse a POSCAR that is not the supercell displaced by `shift`."""
    if not path.is_file():
        raise ValueError(f"{path} is missing")
    try:
        loaded = Crystal.from_poscar(path, masses=dict.fromkeys(host.species, 1.0))
    except (OSError, ValueError, IndexError) as error:
        raise ValueError(f"{path} does not match the displaced structure") from error
    expected = (host.cartesian + shift.reshape(-1, 3))[order]
    if (
        loaded.species != [host.species[i] for i in order]
        or not np.allclose(loaded.lattice, host.lattice, atol=1e-6, rtol=0)
        or cartesian_mismatch(loaded.cartesian, expected, host.lattice) > 1e-6
    ):
        raise ValueError(f"{path} does not match the displaced structure")


def cartesian_mismatch(actual: np.ndarray, expected: np.ndarray, lattice: np.ndarray) -> float:
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)) or not np.all(np.isfinite(lattice)):
        raise ValueError("coordinates are not finite")
    delta = np.asarray(actual, dtype=float) - np.asarray(expected, dtype=float)
    fractional = delta @ np.linalg.inv(np.asarray(lattice, dtype=float).T)
    fractional -= np.rint(fractional)
    mismatch = fractional @ np.asarray(lattice, dtype=float).T
    if len(mismatch) == 0:
        return 0.0
    worst = float(np.max(np.linalg.norm(mismatch, axis=1)))
    if not np.isfinite(worst):
        raise ValueError("coordinates are not finite")
    return worst


def read_forces(path: str, n_atoms: int) -> np.ndarray:
    """Last TOTAL-FORCE block of a VASP OUTCAR, or a plain n_atoms×3 table.

    The last TOTAL-FORCE block must contain exactly `n_atoms` force rows.
    A shorter final block is not replaced by an earlier one, and a longer
    block is not truncated. A file with no TOTAL-FORCE header is accepted
    only when it is exactly `n_atoms` lines of three floats. Positions printed
    beside an OUTCAR force are available from `read_force_table`.
    """
    _positions, forces = read_force_table(path, n_atoms)
    return forces


def read_force_table(path: str, n_atoms: int) -> tuple[np.ndarray | None, np.ndarray]:
    """Forces, and the Cartesian positions printed with them when the file has any.

    An OUTCAR TOTAL-FORCE row is position then force. A plain three-column
    table has no positions, so the first return is None. Positions are the
    only way to tell which displaced structure produced a force file.
    """
    with open(path) as stream:
        text = stream.read().splitlines()
    headers = [index for index, line in enumerate(text) if "TOTAL-FORCE" in line]
    if headers:
        rows = _total_force_rows(text, headers[-1])
        if len(rows) != n_atoms:
            raise ValueError(f"{path} last TOTAL-FORCE block has {len(rows)} rows, expected {n_atoms}")
        array = np.array(rows, dtype=float)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{path} TOTAL-FORCE block contains a non-finite value")
        return array[:, :3], array[:, 3:6]
    rows = []
    for line in text:
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 3:
            raise ValueError(f"{path} has no TOTAL-FORCE block and is not an {n_atoms}×3 force table")
        try:
            rows.append([float(values[0]), float(values[1]), float(values[2])])
        except ValueError as exc:
            raise ValueError(f"{path} has no TOTAL-FORCE block and is not an {n_atoms}×3 force table") from exc
    if len(rows) != n_atoms:
        raise ValueError(f"{path} has {len(rows)} force rows, expected {n_atoms}")
    table = np.array(rows, dtype=float)
    if not np.all(np.isfinite(table)):
        raise ValueError(f"{path} force table contains a non-finite value")
    return None, table


def _total_force_rows(text: list[str], header: int) -> list[list[float]]:
    """Position and force columns of one TOTAL-FORCE block, stopping before the drift line."""
    index = header + 1
    if index < len(text) and set(text[index].strip()) <= set("- "):
        index += 1
    rows = []
    while index < len(text):
        values = text[index].split()
        if len(values) < 6:
            break
        try:
            numbers = [float(value) for value in values[:6]]
        except ValueError:
            break
        rows.append(numbers)
        index += 1
    return rows


def check_lattice(path, lattice, tolerance=2e-5):
    """Compare the last lattice printed in an OUTCAR with the columns of `lattice`.

    Positions and volume do not determine the cell. A strain can keep both.
    """
    lines = Path(path).read_text(errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if "direct lattice vectors" in line]
    if not starts:
        raise ValueError(f"{path} has no lattice vectors")
    rows = [_lattice_row(line) for line in lines[starts[-1] + 1 : starts[-1] + 4]]
    if [len(row) for row in rows] != [3, 3, 3]:
        raise ValueError(f"{path} has unreadable lattice vectors")
    if np.max(abs(np.array(rows, float) - lattice.T)) > tolerance:
        raise ValueError(f"{path} lattice vectors belong to another cell")


def _lattice_row(line):
    """The direct vector in the first three of six columns."""
    words = line.split()
    if len(words) != 6:
        # VASP's nine-decimal columns can touch without spaces.
        words = re.findall(r"-?\d+\.\d{9}", line)
    try:
        return [float(word) for word in words[:3]]
    except ValueError:
        return []


def check_converged(path):
    """Require a finished OUTCAR whose last forces follow a converged electronic loop."""
    text = Path(path).read_text(errors="replace")
    last = text.rfind("TOTAL-FORCE")
    loop = max((m.start() for m in re.finditer(r"Iteration\s+\d+\(\s*1\)", text[: max(last, 0)])), default=-1)
    if not loop < text.rfind("EDIFF is reached", 0, max(last, 0)) < last < text.rfind("Elapsed time (sec)"):
        raise ValueError(f"{path} is incomplete or its electronic loop is unconverged")


def check_relaxed(path):
    """Require that a relaxation of the atoms ended because the forces are small, not at the last step."""
    text = Path(path).read_text(errors="replace")
    steps, mode = (re.search(rf"\b{key}\s*=\s*(-?\d+)", text) for key in ("NSW", "IBRION"))
    if steps and mode and int(steps[1]) > 0 and int(mode[1]) in (1, 2, 3) and "reached required accuracy" not in text:
        raise ValueError(f"{path} has no finished relaxation")


def check_response_loops(text, name):
    """Require convergence of the ground state and of every linear-response loop."""
    loops = re.split(r"Iteration\s+\d+\(\s*1\)", text)[1:]
    if len(loops) < 2:
        raise ValueError(f"{name}: OUTCAR has no linear-response loops")
    bad = sum("EDIFF is reached" not in loop for loop in loops)
    if bad:
        raise ValueError(f"{name}: {bad} of {len(loops)} electronic loops unconverged")


def outcar_header(lattice):
    """Convergence line and lattice block of an OUTCAR, for synthetic files."""
    rows = np.hstack([np.asarray(lattice).T, np.linalg.inv(lattice)])
    head = "      direct lattice vectors" + 17 * " " + "reciprocal lattice vectors\n"
    head = " aborting loop because EDIFF is reached\n" + head
    return head + "".join("   " + "".join(f"{x:13.9f}" for x in row) + "\n" for row in rows)


def read_dielectric(path, crystal):
    """Born charges in package layout and atom order, and the ion-clamped dielectric tensor.

    Reads the last tensors of a VASP LEPSILON or LCALCEPS OUTCAR for this primitive cell.
    """
    text = Path(path).read_text(errors="replace")
    order = vasp_site_permutation(crystal.species)
    positions, _ = read_force_table(path, crystal.n_atoms)
    expected = crystal.cartesian[order]
    if positions is None or cartesian_mismatch(positions, expected, crystal.lattice) > OUTCAR_TOLERANCE:
        raise ValueError(f"{path} positions missing or from another cell")
    check_lattice(path, crystal.lattice)
    check_converged(path)
    check_response_loops(text, path)
    number = r"\s+[-+0-9.Ee]+"
    dielectric = re.findall(
        r"MACROSCOPIC STATIC DIELECTRIC TENSOR \(including local field effects(?: in DFT)?\)\s*\n\s*-+\s*\n"
        rf"((?:(?:{number}){{3}}\s*\n){{3}})",
        text,
    )
    charges = re.findall(
        r"BORN EFFECTIVE CHARGES \(including local field effects\)[^\n]*\n\s*-+\s*\n"
        rf"((?:\s*ion\s+\d+\s*\n(?:\s*[123](?:{number}){{3}}\s*\n){{3}}){{{crystal.n_atoms}}})",
        text,
    )
    if not dielectric or not charges:
        raise ValueError(f"{path} lacks a dielectric tensor or Born charges with local fields")
    epsilon = np.array(dielectric[-1].split(), float).reshape(3, 3)
    rows = [line.split()[1:] for line in charges[-1].splitlines() if line.strip() and "ion" not in line]
    born = np.empty((crystal.n_atoms, 3, 3))
    born[order] = np.array(rows, float).reshape(-1, 3, 3)
    return born, epsilon


def read_energy(text, name):
    """Free energy, the potential whose derivatives are the VASP forces."""
    values = re.findall(r"free\s+energy\s+TOTEN\s*=\s*(\S+)\s+eV", text)
    if not values or not np.isfinite(float(values[-1])):
        raise ValueError(f"{name}: missing free energy TOTEN")
    return np.array(float(values[-1]))


def read_stress(text, name):
    """True stress of the last ionic step in GPa, positive under tension. VASP prints the opposite sign in kbar."""
    rows = re.findall(r"in kB((?:\s+-?\d+\.\d+){6})\s*$", text, re.MULTILINE)
    if not rows:
        raise ValueError(f"{name}: missing stress tensor, set ISIF = 2")
    xx, yy, zz, xy, yz, zx = -0.1 * np.array(rows[-1].split(), float)
    return np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]])


def _read_hessian(path, host, permutation, shift):
    """Mass-weighted Hessian of vasprun.xml, after comparing its structures with this record.

    Every structure must be the displaced cell. The mass weights are removed.

    The Hessian belongs to the structure of its own calculation, which a run
    that moves atoms does not share with the input structure.
    """
    species, types, structures, hessians, units = None, None, {}, [], ""
    for _, node in ElementTree.iterparse(path):
        if node.tag == "atominfo":
            species = [(row.findtext("c") or "").strip() for row in node.findall("array[@name='atoms']/set/rc")]
            # Columns: number of atoms, element, mass, valence, potential.
            rows = [[c.text or "" for c in row] for row in node.findall("array[@name='atomtypes']/set/rc")]
            types = [row[1].strip() for row in rows for _ in range(int(row[0]))]
            masses = np.array([float(row[2]) for row in rows for _ in range(int(row[0]))])
        elif node.tag == "structure" and node.get("name") != "primitive_cell":
            # The file can start with a reduced primitive cell, which is not computed.
            structures[node.get("name") or f"calculation {len(structures)}"] = node
        elif node.tag == "dynmat":
            hessians += [
                [(v.text or "").split() for v in table.findall("v")] for table in node.findall("varray[@name='hessian']")
            ]
            units = (node.findtext("i[@name='unit']") or "").strip()
        elif node.tag in ("scstep", "eigenvalues", "projected", "dos"):
            node.clear()
    if "initialpos" not in structures or not species:
        raise ValueError(f"{path}: no input structure")
    if len(hessians) != 1:
        raise ValueError(f"{path}: expected one Hessian, found {len(hessians)}")
    if not species == types == [host.species[i] for i in permutation]:
        raise ValueError(f"{path}: site order or atom counts differ from the design")
    expected = (host.cartesian + shift.reshape(-1, 3))[permutation]
    for name, structure in structures.items():
        basis, frac = (
            np.array([(v.text or "").split() for v in structure.findall(where)], float)
            for where in ("crystal/varray[@name='basis']/v", "varray[@name='positions']/v")
        )
        if basis.shape != (3, 3) or not np.max(abs(basis - host.lattice.T)) <= OUTCAR_TOLERANCE:
            raise ValueError(f"{path}: {name} lattice belongs to another cell")
        if frac.shape != expected.shape or not (
            cartesian_mismatch(frac @ host.lattice.T, expected, host.lattice) <= OUTCAR_TOLERANCE
        ):
            raise ValueError(f"{path}: {name} positions inconsistent with the displacement")
    size = 3 * len(masses)
    if len(hessians[0]) != size or any(len(row) != size for row in hessians[0]):
        raise ValueError(f"{path}: incomplete force constants")
    # VASP stores -Φ / sqrt(m m'). Version 5 writes eV/(Å² amu) and names no unit, version 6 writes THz².
    if units not in ("", "THz^2"):
        raise ValueError(f"{path}: unknown unit {units!r} of the Hessian")
    root = np.sqrt(np.repeat(masses, 3))
    result = -np.array(hessians[0], float) * np.outer(root, root)
    if units == "THz^2":
        result /= EV_OVER_AMU_TO_THZ2
    return result


def read_force_constants(path, host, permutation, shift):
    """Second energy derivatives in eV/Å², cell-major, from a VASP linear-response run."""
    table = _read_hessian(path, host, permutation, shift)
    if not np.isfinite(table).all():
        raise ValueError(f"{path}: incomplete force constants")
    inverse = np.argsort(permutation)
    table = table.reshape(host.n_atoms, 3, host.n_atoms, 3)[inverse][:, :, inverse]
    return table.reshape(shift.shape + shift.shape)
