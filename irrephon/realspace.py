"""Real-space force constants: acoustic sum rule, symmetrization, and file input.

The acoustic sum rule is a condition on the pair force constants,
sum_{R, κ'} Φ(κ, κ'; R) = 0. Correcting one Fourier component at Γ leaves
a jump in the acoustic branches as q moves away from Γ.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .dynamical import Pair
from .mechanical import atom_map, cartesian_rotation
from .structure import Crystal


def pair_acoustic_residual(pairs: list[Pair], n_atoms: int) -> float:
    """Frobenius norm of sum_{R, κ'} Φ(κ, κ'; R). Zero when translations are free."""
    return float(np.linalg.norm(_pair_sum(pairs, n_atoms)))


def reindex_pairs(pairs: list[Pair], shifts: np.ndarray) -> list[Pair]:
    """Move pair cells after atoms are wrapped by integer lattice vectors.

    If atom κ is stored as x_κ - s_κ, the cell index from κ to κ' changes by
    s_κ' - s_κ. That keeps the Cartesian bond attached to the same atoms.
    """
    shifts = np.asarray(shifts, dtype=int)
    reindexed = []
    for pair in pairs:
        cell = np.rint(np.asarray(pair.cell, dtype=float)).astype(int)
        cell = cell + shifts[pair.kappa_prime] - shifts[pair.kappa]
        reindexed.append(Pair(pair.kappa, pair.kappa_prime, cell.astype(float), np.array(pair.phi, dtype=float)))
    return reindexed


def enforce_acoustic_sum_rule(pairs: list[Pair], n_atoms: int) -> list[Pair]:
    """Enforce sum_{κ', R} Φ(κ, κ'; R) = 0 without breaking reciprocity.

    The symmetric part of each row sum is absorbed by the on-site block, which
    is itself symmetric. An antisymmetric remainder is moved onto off-site
    pairs. A pair and its partner Φ(κ', κ; −R) = Φ(κ, κ'; R)^T are corrected
    together, so reciprocity is kept. The projection raises if the pairs that
    exist cannot carry that remainder.
    """
    total = _pair_sum(pairs, n_atoms)
    onsite = np.zeros((n_atoms, 3, 3))
    offsite: list[Pair] = []
    for pair in pairs:
        cell = np.rint(np.asarray(pair.cell, dtype=float)).astype(int)
        if pair.kappa == pair.kappa_prime and np.all(cell == 0):
            onsite[pair.kappa] += np.array(pair.phi, dtype=float)
        else:
            offsite.append(pair)
    for kappa in range(n_atoms):
        symmetric_error = 0.5 * (total[kappa] + total[kappa].T)
        onsite[kappa] = 0.5 * (onsite[kappa] + onsite[kappa].T) - symmetric_error
    corrected = list(offsite)
    for kappa in range(n_atoms):
        corrected.append(Pair(kappa, kappa, np.zeros(3), onsite[kappa]))
    residual = _pair_sum(corrected, n_atoms)
    if np.linalg.norm(residual) < 1e-8:
        return corrected
    corrected = _project_antisymmetric_residual(corrected, residual, n_atoms)
    leftover = float(np.linalg.norm(_pair_sum(corrected, n_atoms)))
    if leftover > 1e-6:
        raise ValueError(f"acoustic sum rule residual is {leftover}")
    return corrected


def symmetrize_force_constants(crystal: Crystal, pairs: list[Pair], symprec: float = 1e-5) -> list[Pair]:
    """Average Φ over the space group. A small symmetry-breaking noise is removed."""
    from .symmetry import space_group_operations

    operations = space_group_operations(crystal, symprec)
    mapped = []
    for operation in operations:
        images, lattices = atom_map(crystal, operation, tol=symprec)
        mapped.append((operation, images, lattices, cartesian_rotation(crystal, operation)))
    accumulated: dict[tuple, np.ndarray] = {}
    for pair in pairs:
        for operation, images, lattices, rotation in mapped:
            origin = int(images[pair.kappa])
            image = int(images[pair.kappa_prime])
            cell = lattices[pair.kappa_prime] + operation.rotation @ np.asarray(pair.cell, dtype=float) - lattices[pair.kappa]
            cell = np.rint(cell).astype(int)
            phi = rotation @ pair.phi @ rotation.T
            key = (origin, image, int(cell[0]), int(cell[1]), int(cell[2]))
            accumulated[key] = accumulated.get(key, 0.0) + phi
    scale = float(len(operations))
    scaled = {key: value / scale for key, value in accumulated.items()}
    return _enforce_reciprocity(scaled)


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


def _enforce_reciprocity(accumulated: dict[tuple, np.ndarray]) -> list[Pair]:
    """Replace each pair and its partner by the average of Φ and Φ_partner^T.

    A missing partner is set from Φ^T. Treating it as zero would halve the
    pair. On-site blocks are symmetric because they are their own partners.
    """
    seen: set[tuple] = set()
    symmetrized = []
    for key, phi in accumulated.items():
        if key in seen:
            continue
        origin, image, c0, c1, c2 = key
        partner = (image, origin, -c0, -c1, -c2)
        seen.add(key)
        if partner == key:
            averaged = 0.5 * (phi + phi.T)
            symmetrized.append(Pair(origin, image, np.array([c0, c1, c2], dtype=float), averaged))
            continue
        if partner in accumulated:
            averaged = 0.5 * (phi + accumulated[partner].T)
            seen.add(partner)
        else:
            averaged = np.array(phi, dtype=float)
        symmetrized.append(Pair(origin, image, np.array([c0, c1, c2], dtype=float), averaged))
        symmetrized.append(Pair(image, origin, np.array([-c0, -c1, -c2], dtype=float), averaged.T))
    return symmetrized


def _project_antisymmetric_residual(pairs: list[Pair], residual: np.ndarray, n_atoms: int) -> list[Pair]:
    """Minimum-norm off-site correction that cancels `residual` and keeps reciprocity."""
    accumulated: dict[tuple, np.ndarray] = {}
    for pair in pairs:
        cell = tuple(int(value) for value in np.rint(np.asarray(pair.cell, dtype=float)))
        key = (pair.kappa, pair.kappa_prime, cell)
        accumulated[key] = accumulated.get(key, 0.0) + np.array(pair.phi, dtype=float)
    seen: set[tuple] = set()
    links = []
    for key in list(accumulated):
        if key in seen:
            continue
        kappa, kappa_prime, cell = key
        partner = (kappa_prime, kappa, tuple(-np.asarray(cell, dtype=int)))
        seen.add(key)
        if partner != key:
            seen.add(partner)
        if kappa != kappa_prime:
            links.append(key)
    if not links:
        raise ValueError("acoustic sum rule residual is antisymmetric and no off-site pair can carry it")
    design = np.zeros((n_atoms * 9, len(links) * 9))
    for link_index, (kappa, kappa_prime, _cell) in enumerate(links):
        for row in range(3):
            for col in range(3):
                unknown = link_index * 9 + row * 3 + col
                design[kappa * 9 + row * 3 + col, unknown] += 1.0
                # The partner receives C^T, so column (col, row) of C hits (row, col) there.
                design[kappa_prime * 9 + row * 3 + col, link_index * 9 + col * 3 + row] += 1.0
    target = -np.asarray(residual, dtype=float).reshape(n_atoms * 9)
    correction, *_rest = np.linalg.lstsq(design, target, rcond=1e-10)
    if np.linalg.norm(design @ correction - target) > 1e-6:
        raise ValueError("acoustic sum rule residual is antisymmetric and no off-site pair can carry it")
    for link_index, key in enumerate(links):
        matrix = correction[link_index * 9 : (link_index + 1) * 9].reshape(3, 3)
        kappa, kappa_prime, cell = key
        partner = (kappa_prime, kappa, tuple(-np.asarray(cell, dtype=int)))
        accumulated[key] = accumulated.get(key, 0.0) + matrix
        accumulated[partner] = accumulated.get(partner, 0.0) + matrix.T
    projected = []
    for (kappa, kappa_prime, cell), phi in accumulated.items():
        projected.append(Pair(kappa, kappa_prime, np.array(cell, dtype=float), phi))
    return projected


def _pair_sum(pairs: list[Pair], n_atoms: int) -> np.ndarray:
    total = np.zeros((n_atoms, 3, 3))
    for pair in pairs:
        total[pair.kappa] += pair.phi
    return total
