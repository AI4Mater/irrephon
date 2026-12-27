"""Matched primitive reciprocal grids for the archived zirconia structures."""
import argparse
import json
from pathlib import Path

import numpy as np

from irrephon.symmetry.structure import Crystal
from .benchmark import zirconia

ROOT = Path(__file__).resolve().parent
STATIC = """PREC = Accurate
ENCUT = 700
EDIFF = 1E-8
ISMEAR = -5
LREAL = .FALSE.
IBRION = -1
NSW = 0
LWAVE = .FALSE.
LCHARG = .FALSE.
"""


def decks():
    yield ROOT / "hs_bid", ROOT / "hs_bid", np.eye(3, dtype=int), 8, True
    for method in ("hs_bid", "ss_bid"):
        base = ROOT / method
        probes = json.loads((base / "manifest.json").read_text())["probes"]
        for i, probe in enumerate(probes):
            cell = np.asarray(probe["supercell"], dtype=int)
            for sign in ("plus", "minus"):
                source = base / f"p{i:03d}_{sign}"
                yield source, source, cell, 8, False
                if method == "hs_bid" and i == 5:
                    yield source, ROOT / "convergence_n12" / source.name, cell, 12, False


def grid(cell, n):
    # A_super = A @ S, so row coordinates transform as k_super = k_prim @ S.
    inverse = n * np.linalg.inv(cell)
    if not np.allclose(inverse, np.rint(inverse), atol=1e-10, rtol=0):
        raise ValueError("incommensurate primitive sampling")
    return (f"ZrO2 primitive {n}x{n}x{n} equivalent\n0\nReciprocal\n"
            + "".join(" ".join(f"{x:.16g}" for x in row) + "\n" for row in cell / n)
            + "0 0 0\n")


def verify_grid(poscar, kpoints, n):
    """Recover S from the lattice on disk and compare every folded primitive point."""
    host = Crystal.from_poscar(poscar, masses={"Zr": 91.224, "O": 15.9994})
    matrix = np.linalg.solve(zirconia().lattice, host.lattice)
    cell = np.rint(matrix).astype(int)
    det = round(np.linalg.det(cell))
    if not np.allclose(cell, matrix, rtol=0, atol=1e-10) or det <= 0 or host.n_atoms != 3 * det:
        raise ValueError(f"{poscar} is not a zirconia supercell")
    lines = kpoints.splitlines()
    if lines[1:3] != ["0", "Reciprocal"] or lines[6:] != ["0 0 0"]:
        raise ValueError("expected unshifted generalized reciprocal mesh")
    generators = np.array([row.split() for row in lines[3:6]], float)
    inverse = np.linalg.inv(generators)
    if not np.allclose(inverse, np.rint(inverse), rtol=0, atol=1e-10):
        raise ValueError("noncommensurate generators")
    indices = np.indices((n, n, n)).reshape(3, -1).T
    expected, counts = np.unique(indices @ cell % n, axis=0, return_counts=True)
    actual = indices @ generators * n
    if (not np.allclose(actual, np.rint(actual), rtol=0, atol=1e-8)
            or not np.array_equal(np.unique(np.rint(actual).astype(int) % n, axis=0), expected)
            or not np.all(counts == det)):
        raise ValueError(f"{poscar} grid does not unfold to the primitive grid")
    return expected


def prepare(write=False):
    files = {}
    for source, folder, cell, n, dielectric in decks():
        if source != folder:
            files[folder / "POSCAR"] = (source / "POSCAR").read_text()
        files[folder / "INCAR"] = STATIC + ("LEPSILON = .TRUE.\n" if dielectric else "")
        text = grid(cell, n)
        verify_grid(source / "POSCAR", text, n)
        files[folder / "KPOINTS"] = text
    for path, content in files.items():
        if path.exists() and path.read_text() != content:
            raise ValueError(f"unexpected existing file {path}")
        if not path.exists() and (path.parent / "OUTCAR").exists():
            raise ValueError(f"refusing to populate a completed run {path.parent}")
    for path, content in files.items():
        if write and not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("x") as stream:
                stream.write(content)
        if path.read_text() != content:
            raise ValueError(f"unexpected input {path}")
    for _, folder, _, n, _ in decks():
        points = verify_grid(folder / "POSCAR", (folder / "KPOINTS").read_text(), n)
        print(folder.relative_to(ROOT), f"N={n}", len(points), "points before symmetry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    prepare(parser.parse_args().write)
