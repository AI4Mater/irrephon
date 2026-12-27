"""Check actual p005 meshes and compare static forces at primitive N=8 and N=12."""
from collections import Counter

import numpy as np

from irrephon.io.vasp import OUTCAR_TOLERANCE, cartesian_mismatch
from irrephon.io.vasp import read_force_table
from irrephon.symmetry.structure import Crystal
from .vasp_inputs import ROOT, prepare, verify_grid


def check_ibzkpt(path, points, n):
    # The displaced p005 structures are P1. Only time reversal can reduce the grid.
    lines = path.read_text().splitlines()
    count = int(lines[1].split()[0])
    if count < 1 or not lines[2].strip().lower().startswith("r"):
        raise ValueError(f"{path}: expected reciprocal k-points")
    rows = np.array([line.split()[:4] for line in lines[3:3 + count]], dtype=float)
    if rows.shape != (count, 4) or not np.isfinite(rows).all() or np.any(rows[:, 3] <= 0):
        raise ValueError(f"{path}: invalid IBZKPT rows")
    scaled = rows[:, :3] * n
    if not np.allclose(scaled, np.rint(scaled), atol=1e-6, rtol=0):
        raise ValueError(f"{path}: off-grid points")
    actual = np.rint(scaled).astype(int) % n
    full = set(map(tuple, points))
    observed = set(map(tuple, actual))
    if not observed <= full or len(observed) != count:
        raise ValueError(f"{path}: duplicate or unexpected points")

    def orbit(k):
        return min(tuple(k), tuple(-k % n))

    expected = Counter(map(orbit, points))
    if observed == full:
        weights = np.ones(count)
    else:
        keys = list(map(orbit, actual))
        if set(keys) != set(expected) or len(keys) != len(expected):
            raise ValueError(f"{path}: incomplete time-reversal mesh")
        weights = np.array([expected[key] for key in keys])
    if not np.allclose(rows[:, 3] / rows[:, 3].sum(), weights / len(points), rtol=1e-5, atol=1e-8):
        raise ValueError(f"{path}: wrong k-point weights")
    return count


def read_pair(base, n):
    tables = []
    for sign in ("plus", "minus"):
        folder = base / f"p005_{sign}"
        points = verify_grid(folder / "POSCAR", (folder / "KPOINTS").read_text(), n)
        count = check_ibzkpt(folder / "IBZKPT", points, n)
        host = Crystal.from_poscar(folder / "POSCAR", masses={"Zr": 91.224, "O": 15.9994})
        pos, forces = read_force_table(folder / "OUTCAR", host.n_atoms)
        if pos is None or cartesian_mismatch(pos, host.cartesian, host.lattice) > OUTCAR_TOLERANCE:
            raise ValueError(f"{folder}: OUTCAR positions disagree")
        print(folder.name, f"N={n}", count, "IBZ points verified")
        tables.append(forces)
    return np.array(tables)


def compare_forces(coarse, dense):
    delta = (coarse - dense) * 1000
    odd = (delta[0] - delta[1]) / 2
    maxima = []
    for label, array in zip(("plus", "minus", "half-difference"), (*delta, odd), strict=True):
        norms = np.linalg.norm(array, axis=1)
        maxima.append(norms.max())
        print(f"{label}: max atom {norms.max():.6g}, RMS atom {np.sqrt(np.mean(norms**2)):.6g} meV/Å")
    return max(maxima)


if __name__ == "__main__":
    prepare()
    error = compare_forces(read_pair(ROOT / "hs_bid", 8), read_pair(ROOT / "convergence_n12", 12))
    if error > 1.0:
        raise SystemExit("p005 force change exceeds 1 meV/Å")
    print("p005 force change within 1 meV/Å")
