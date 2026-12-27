"""Compare the finished graphene finite-displacement forces with Fu Table I.

Primitive jobs p_xp, p_xm, p_zp, p_zm displace one carbon by ±0.01 Å.
They use the paper's 100×100×1 mesh. S_K jobs sk_* use the integer matrix
2I − σ_x on the VASP primitive cell. In Fu's lattice basis, Eq. (1), that
matrix contains K. On this 120° cell it does not. The k_* jobs use
[[2, -1, 0], [1, 1, 0], [0, 0, 1]], which does contain K, on a 58×58×1 mesh.

Table I N = 3 is not measured. One-atom central differences determine
second derivatives only.

N = 2 values were read from PhysRevB.100.014303.pdf, page 8.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

from irrephon.harmonic.dynamical import Pair, little_group_matrices
from irrephon.harmonic.realspace import reindex_pairs
from irrephon.harmonic.spectra import phonon_spectrum
from irrephon.symmetry.structure import Crystal
from irrephon.symmetry.operations import little_group, space_group_operations

ROOT = Path(__file__).resolve().parent
STEP = 0.01
MASS = 12.011
# Phonopy's VaspToTHz, then THz to cm^-1. ω/(2πc) with ω = sqrt(d/m).
_CM = 15.633302 * 33.35640951981521
TABLE_I = (
    ("B2g", "Gamma", 35.417),
    ("E2g", "Gamma", 113.986),
    ("A1'", "K", 80.806),
    ("A2'", "K", 43.951),
    ("E'", "K", 69.174),
    ("E''", "K", 12.708),
)
# Ordinary D3h characters. They are the traces in the setting whose origin
# is the hexagon center, where every space-group translation vanishes.
_D3H = {
    "A1'": {"E": 1, "C3": 1, "C2p": 1, "sigh": 1, "S3": 1, "sigv": 1},
    "A2'": {"E": 1, "C3": 1, "C2p": -1, "sigh": 1, "S3": 1, "sigv": -1},
    "E'": {"E": 2, "C3": -1, "C2p": 0, "sigh": 2, "S3": -1, "sigv": 0},
    "E''": {"E": 2, "C3": -1, "C2p": 0, "sigh": -2, "S3": 1, "sigv": 0},
}


def main() -> None:
    raw = json.loads((ROOT / "forces.json").read_text())
    primitive = _load(raw["cells"]["p"])
    sk = _load(raw["cells"]["sk"])
    supercell = _supercell_matrix(primitive["crystal"], sk["crystal"])
    print(f"a0 = {_length(primitive['crystal'].lattice[:, 0]):.5f} A")
    print("VASP S_K, lattice vectors as columns")
    print(supercell)
    print("\nprimitive 100x100x1")
    _print_jobs(primitive)
    gamma = _derivatives(primitive["crystal"], read_force_constants(primitive, primitive["crystal"], np.eye(3, dtype=int)))
    print("\nS_K 88x88x1")
    _print_jobs(sk)
    sk_modes = _derivatives(primitive["crystal"], read_force_constants(sk, primitive["crystal"], supercell))
    print("\ncommensurate wavevectors of the VASP S_K cell")
    _mesh_report(primitive["crystal"], supercell, require_absent=True)
    k_raw = json.loads((ROOT / "k_forces.json").read_text())
    kcell = _load(k_raw["cells"]["k"])
    k_matrix = _supercell_matrix(primitive["crystal"], kcell["crystal"])
    print("\nK cell, 58x58x1, lattice vectors as columns")
    print(k_matrix)
    _mesh_report(primitive["crystal"], k_matrix, require_absent=False)
    _print_jobs(kcell)
    k_pairs = read_force_constants(kcell, primitive["crystal"], k_matrix)
    print("\nK cell Gamma, cross-check")
    k_gamma = _derivatives(primitive["crystal"], k_pairs)
    k_modes = _k_derivatives(primitive["crystal"], k_pairs)
    print("\nTable I N = 2, eV/A^2")
    _compare("primitive", gamma, "wrong S_K", sk_modes, k_gamma, k_modes)
    print("\nN = 3 rows of Table I were not measured.")


def _load(block: dict) -> dict:
    rows = [line.split() for line in block["poscar"].splitlines() if line.strip()]
    lattice = np.array([[float(value) for value in rows[index]] for index in range(2, 5)])
    count = int(rows[6][0])
    if rows[7][0].lower() != "cartesian":
        raise SystemExit(f"expected Cartesian coordinates, found {rows[7]}")
    coords = np.array([[float(value) for value in row[:3]] for row in rows[8 : 8 + count]], dtype=float)
    coords[0, 0] -= STEP
    crystal = Crystal(lattice.T, ["C"] * count, coords @ np.linalg.inv(lattice), np.full(count, MASS))
    jobs = {}
    for name, job in block["jobs"].items():
        table = np.asarray(job["position_force"], dtype=float)
        if len(table) != count:
            raise SystemExit(f"{name} has {len(table)} force rows for {count} atoms")
        jobs[name] = {
            "forces": table[:, 3:],
            "drift": np.asarray(job["drift"], dtype=float),
            "toten": float(job["toten"]),
        }
    return {"crystal": crystal, "jobs": jobs}


def _supercell_matrix(primitive: Crystal, supercell: Crystal) -> np.ndarray:
    found = np.linalg.solve(primitive.lattice, supercell.lattice)
    integer = np.rint(found)
    if np.max(np.abs(found - integer)) > 1e-6:
        raise SystemExit(f"S_K is not an integer supercell:\n{found}")
    return integer.astype(int)


def _print_jobs(cell: dict) -> None:
    for name in ("xp", "xm", "zp", "zm"):
        job = cell["jobs"][name]
        drift = np.array2string(job["drift"], precision=2)
        print(f"  {name} energy {job['toten']:.8f} eV   drift {drift} eV/A")


def read_force_constants(cell: dict, primitive: Crystal, supercell: np.ndarray) -> list[Pair]:
    atoms = PhonopyAtoms(
        symbols=["C", "C"],
        cell=primitive.lattice.T,
        scaled_positions=primitive.frac,
        masses=[MASS, MASS],
    )
    phonon = Phonopy(atoms, supercell, primitive_matrix="P", symprec=1e-5)
    order = _match(np.asarray(phonon.supercell.positions), cell["crystal"].cartesian)
    records = []
    for name, displacement in (
        ("xp", (STEP, 0.0, 0.0)),
        ("xm", (-STEP, 0.0, 0.0)),
        ("zp", (0.0, 0.0, STEP)),
        ("zm", (0.0, 0.0, -STEP)),
    ):
        records.append(
            {
                "number": int(np.where(order == 0)[0][0]),
                "displacement": np.array(displacement, dtype=float),
                "forces": cell["jobs"][name]["forces"][order],
            }
        )
    phonon.dataset = {"natom": len(order), "first_atoms": records}
    phonon.produce_force_constants(show_drift=False)
    _check_central_difference(phonon, records)
    return _pairs(phonon)


def _match(generated: np.ndarray, reference: np.ndarray) -> np.ndarray:
    order = []
    used = set()
    for position in generated:
        distances = np.linalg.norm(reference - position, axis=1)
        index = int(np.argmin(distances))
        if distances[index] > 1e-4 or index in used:
            raise SystemExit("phonopy supercell sites do not match the VASP atoms")
        used.add(index)
        order.append(index)
    return np.asarray(order, dtype=int)


def _check_central_difference(phonon: Phonopy, records: list[dict]) -> None:
    fc = np.asarray(phonon.force_constants)
    plus, minus = records[0], records[1]
    harmonic = (plus["forces"] - minus["forces"]) / 2.0
    displacement = np.zeros_like(plus["forces"])
    displacement[plus["number"]] = plus["displacement"]
    predicted = -np.einsum("ijab,jb->ia", fc, displacement)
    residual = float(np.linalg.norm(predicted - harmonic))
    print(f"  x central-difference residual {residual:.3e} eV/A")


def _pairs(phonon: Phonopy) -> list[Pair]:
    fc = np.asarray(phonon.force_constants)
    primitive = phonon.primitive
    s2p = [int(value) for value in primitive.s2p_map]
    p2s = [int(value) for value in primitive.p2s_map]
    super_cart = np.asarray(phonon.supercell.positions)
    prim_cart = np.asarray(primitive.positions)
    prim_lat = np.asarray(primitive.cell).T
    pairs = []
    for i_super, representative in enumerate(s2p):
        if i_super != representative:
            continue
        kappa = p2s.index(i_super)
        for j_super in range(len(s2p)):
            kappa_prime = p2s.index(s2p[j_super])
            cell = np.linalg.solve(prim_lat, super_cart[j_super] - prim_cart[kappa_prime])
            integer = np.rint(cell)
            if np.max(np.abs(cell - integer)) > 1e-5:
                raise SystemExit(f"pair {i_super},{j_super} is not a primitive translation")
            pairs.append(Pair(kappa, kappa_prime, integer.astype(int), np.array(fc[i_super, j_super], dtype=float)))
    return pairs


def _derivatives(crystal: Crystal, pairs: list[Pair]) -> dict[str, float]:
    result = phonon_spectrum(crystal, pairs, [np.zeros(3)], asr="keep", symmetrize=True)[0]
    frequencies = np.sort(result.frequencies.real)
    print(f"  Gamma frequencies (THz) {np.array2string(frequencies, precision=4)}")
    found = {}
    for block in result.derivatives:
        value = _scalar(block.matrix)
        label = _gamma_label(block.basis, block.multiplicity)
        found[label] = value
        print(f"  {label:4} {value:.6f} eV/A^2   {_cm(value):.2f} cm^-1")
    if set(found) != {"B2g", "E2g"}:
        raise SystemExit(f"Gamma optical derivatives are {sorted(found)}")
    return found


def _scalar(matrix: np.ndarray) -> float:
    values = np.linalg.eigvalsh(np.asarray(matrix)).real
    if np.max(values) - np.min(values) > 1e-6:
        raise SystemExit(f"Gamma block is not one derivative: {values}")
    return float(values[0])


def _gamma_label(basis: np.ndarray, multiplicity: int) -> str:
    if multiplicity != 1:
        raise SystemExit(f"Gamma optical multiplicity is {multiplicity}")
    z = float(np.sum(np.abs(basis[2::3, :]) ** 2))
    total = float(np.sum(np.abs(basis) ** 2))
    if z / total > 0.9:
        return "B2g"
    if z / total < 0.1:
        return "E2g"
    raise SystemExit(f"Gamma mode is neither in-plane nor out-of-plane, z weight {z / total}")


def _mesh_report(crystal: Crystal, supercell: np.ndarray, require_absent: bool) -> None:
    operations = space_group_operations(crystal)
    radius = 4.0 * np.pi / (3.0 * _length(crystal.lattice[:, 0]))
    reciprocal = 2.0 * np.pi * np.linalg.inv(crystal.lattice).T
    seen = set()
    k_found = False
    determinant = int(round(abs(np.linalg.det(supercell))))
    for n1 in range(determinant):
        for n2 in range(determinant):
            q = np.mod(np.linalg.solve(supercell.T, np.array([n1, n2, 0.0], dtype=float)), 1.0)
            key = tuple(np.round(q, 6))
            if key in seen:
                continue
            seen.add(key)
            length = _shortest(reciprocal, q)
            order = len(little_group(operations, q))
            mark = "K" if abs(length - radius) / radius < 1e-6 else "not K"
            k_found = k_found or mark == "K"
            print(
                f"  q = {np.array2string(q, precision=4)}  |k| = {length:.4f} A^-1  "
                f"little group {order}  {mark}"
            )
    print(f"  K radius = {radius:.4f} A^-1, {len(seen)} distinct wavevectors, |det S| = {determinant}")
    if len(seen) != determinant:
        raise SystemExit(f"found {len(seen)} wavevectors for a cell of multiplicity {determinant}")
    if require_absent and k_found:
        raise SystemExit("the VASP cell does contain K; the comparison must use those derivatives")
    if not require_absent and not k_found:
        raise SystemExit("the candidate cell does not contain K")


def _shortest(reciprocal: np.ndarray, q: np.ndarray) -> float:
    best = np.inf
    for g1 in range(-2, 3):
        for g2 in range(-2, 3):
            best = min(best, float(np.linalg.norm(reciprocal @ (q + np.array([g1, g2, 0.0])))))
    return best


def _k_derivatives(crystal: Crystal, pairs: list[Pair]) -> dict[str, float]:
    """K derivatives labeled by ordinary D3h characters.

    The VASP primitive origin sits on a carbon, so the little-group traces
    are ray characters. Shifting the origin to the hexagon center makes every
    translation vanish and the traces become the D3h character table.
    """
    centered, centered_pairs = _hexagon_center(crystal, pairs)
    found = None
    for q in (np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]), np.array([2.0 / 3.0, 2.0 / 3.0, 0.0])):
        result = phonon_spectrum(centered, centered_pairs, [q], asr="keep", symmetrize=True)[0]
        modes = _mulliken(centered, q, result.derivatives)
        frequencies = np.sort(result.frequencies.real)
        print(f"  q = {np.array2string(q, precision=4)}  frequencies (THz) {np.array2string(frequencies, precision=4)}")
        for label, value in modes.items():
            print(f"  {label:4} {value:.6f} eV/A^2   {_cm(value):.2f} cm^-1")
        if found is None:
            found = modes
            continue
        for label, value in found.items():
            if abs(value - modes[label]) > 1e-4:
                raise SystemExit(f"{label} differs between K and Kbar")
    return found


def _hexagon_center(crystal: Crystal, pairs: list[Pair]) -> tuple[Crystal, list[Pair]]:
    origin = np.array([2.0 / 3.0, 1.0 / 3.0, 0.0])
    raw = crystal.frac - origin
    stored = np.mod(raw, 1.0)
    stored = np.where(np.abs(stored - 1.0) < 1e-10, 0.0, stored)
    shifts = np.rint(raw - stored).astype(int)
    shifted = Crystal(crystal.lattice, list(crystal.species), stored, crystal.masses.copy())
    translations = np.vstack([op.translation for op in space_group_operations(shifted)])
    if np.max(np.abs(translations)) > 1e-8:
        raise SystemExit("the hexagon-center setting is not symmorphic")
    return shifted, reindex_pairs(pairs, shifts)


def _mulliken(crystal: Crystal, q: np.ndarray, blocks) -> dict[str, float]:
    operations, _matrices = little_group_matrices(crystal, q)
    found = {}
    for block in blocks:
        observed = {}
        for index, operation in enumerate(operations):
            name = _class_name(crystal, operation)
            value = complex(block.character[index])
            if abs(value.imag) > 1e-6:
                raise SystemExit(f"character of {name} is not real: {value}")
            previous = observed.get(name)
            if previous is not None and abs(previous - value.real) > 1e-4:
                raise SystemExit(f"{name} character is not constant")
            observed[name] = float(value.real)
        label = _match_d3h(observed)
        found[label] = _scalar(block.matrix)
    if set(found) != set(_D3H):
        raise SystemExit(f"K derivatives are {sorted(found)}")
    return found


def _match_d3h(observed: dict[str, float]) -> str:
    hits = []
    for label, table in _D3H.items():
        if set(observed) != set(table):
            continue
        if all(abs(observed[name] - expected) < 1e-4 for name, expected in table.items()):
            hits.append(label)
    if len(hits) != 1:
        raise SystemExit(f"character {observed} matches {hits}")
    return hits[0]


def _class_name(crystal: Crystal, operation) -> str:
    cartesian = crystal.lattice @ operation.rotation.astype(float) @ np.linalg.inv(crystal.lattice)
    trace = float(np.trace(cartesian))
    determinant = float(np.linalg.det(cartesian))
    zz = float(cartesian[2, 2])
    if np.allclose(cartesian, np.eye(3), atol=1e-6):
        return "E"
    if abs(determinant - 1) < 1e-6 and abs(zz - 1) < 1e-6 and abs(trace) < 1e-6:
        return "C3"
    if abs(determinant + 1) < 1e-6 and abs(zz + 1) < 1e-6 and abs(trace + 2) < 1e-6:
        return "S3"
    if abs(determinant + 1) < 1e-6 and abs(zz + 1) < 1e-6 and abs(trace - 1) < 1e-6:
        return "sigh"
    if abs(determinant + 1) < 1e-6 and abs(zz - 1) < 1e-6 and abs(trace - 1) < 1e-6:
        return "sigv"
    if abs(determinant - 1) < 1e-6 and abs(zz + 1) < 1e-6 and abs(trace + 1) < 1e-6:
        return "C2p"
    raise SystemExit(f"unclassified operation, trace {trace}, det {determinant}")


def _compare(
    primary: str,
    gamma: dict[str, float],
    other: str,
    sk_gamma: dict[str, float],
    k_gamma: dict[str, float],
    k_modes: dict[str, float],
) -> None:
    for label, point, printed in TABLE_I:
        got = gamma[label] if point == "Gamma" else k_modes[label]
        delta = got - printed
        source = primary if point == "Gamma" else "K cell"
        if point == "Gamma":
            suffix = f"{other} Gamma {sk_gamma[label]:10.4f}   K-cell Gamma {k_gamma[label]:10.4f}"
        else:
            suffix = ""
        print(
            f"  {label:4}  {source:9} {got:10.4f}   Fu {printed:10.4f}   "
            f"difference {delta:8.4f}   {suffix}"
        )


def _cm(value: float) -> float:
    return float(np.sqrt(value / MASS) * _CM)


def _length(vector: np.ndarray) -> float:
    return float(np.linalg.norm(vector))


if __name__ == "__main__":
    main()
