"""Offline sampling regressions. Synthetic output stays in a temporary directory."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .convergence import check_ibzkpt, compare_forces, read_pair
from .vasp_inputs import ROOT, Crystal, decks, grid, prepare, verify_grid


def main():
    prepare()
    for source, _, cell, n, _ in decks():
        if source.name == "p002_plus":
            with np.testing.assert_raises_regex(ValueError, "unfold"):
                verify_grid(source / "POSCAR", grid(cell.T, n), n)
            with np.testing.assert_raises_regex(ValueError, "incommensurate"):
                grid(cell, 6)
    results = []
    for n, name in ((8, "hs_bid"), (12, "convergence_n12")):
        with TemporaryDirectory() as tmp:
            for sign in ("plus", "minus"):
                folder = Path(tmp) / f"p005_{sign}"
                folder.mkdir()
                source = ROOT / name / folder.name
                for file in ("POSCAR", "KPOINTS"):
                    (folder / file).write_bytes((source / file).read_bytes())
                points = verify_grid(folder / "POSCAR", (folder / "KPOINTS").read_text(), n)
                rows = [list(k / n) + [1 if np.array_equal(k, -k % n) else 2]
                        for k in points if tuple(k) <= tuple(-k % n)]
                ibz = folder / "IBZKPT"
                header = f"test\n{len(rows)}\nReciprocal"
                np.savetxt(ibz, rows, header=header, comments="")
                host = Crystal.from_poscar(folder / "POSCAR", masses={"Zr": 91.224, "O": 15.9994})
                force = np.zeros_like(host.cartesian)
                force[0, 0] = (.01 if n == 8 else .0105) * (1 if sign == "plus" else -1)
                np.savetxt(folder / "OUTCAR", np.c_[host.cartesian, force],
                           header="POSITION TOTAL-FORCE\n ---------", comments="")
            results.append(read_pair(Path(tmp), n))
            rows[0][3] *= 2
            np.savetxt(ibz, rows, header=header, comments="")
            with np.testing.assert_raises_regex(ValueError, "weights"):
                check_ibzkpt(ibz, points, n)
    np.testing.assert_allclose(compare_forces(*results), .5)
    results[1][0, 0, 0] += .002
    assert compare_forces(*results) > 1


if __name__ == "__main__":
    main()
