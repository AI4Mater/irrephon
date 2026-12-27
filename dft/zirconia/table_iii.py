"""Explicit fluorite partner bases for the six representatives of Fu thesis Eq. 7.9."""
import csv
from pathlib import Path

import numpy as np

from irrephon.harmonic.dynamical import force_constant_matrix
from benchmarks.fluorite_modes import partners
from irrephon.symmetry.mechanical import mechanical_matrix
from benchmarks.reproduce_prb import _zirconia_points
from irrephon.symmetry.operations import little_group, space_group_operations
from dft.joint_archive import read_archive

ROOT = Path(__file__).resolve().parent / "hkp_results"

# PRB 100, 014303, Table III. Each tuple is the upper triangle in row order.
REFERENCE = {
    "Γ": {"T2g": (20.105,), "T1u": (9.189,)},
    "L": {"A1g": (20.828,), "Eg": (15.766,), "A2u": (33.220, -9.242, 14.278),
          "Eu": (5.937, -2.346, 9.819)},
    "X": {"A1g": (27.957,), "Eg": (6.221,), "A2u": (43.374,), "B1u": (-2.139,),
          "Eu": (6.614, -1.339, 18.834)},
    "A": {"A1": (30.934, 4.000, -10.720, 22.021, -1.691, 21.250),
          "B2": (6.135, -2.558, 12.342), "A2": (13.783,),
          "B1": (13.532, -2.990, 2.580, 3.481, -1.515, 10.480)},
    "Δ": {"A1": (41.658, -18.449, 24.050), "B2": (11.378,),
          "E": (6.380, -2.896, .918, 4.395, 2.673, 18.958)},
    "W": {"A1": (26.263,), "B1": (7.193, .973, 21.398), "A2": (.659,),
          "B2": (3.936,), "E": (23.596, 1.211, 12.905)},
}


def project(crystal, pairs, name, q):
    phi = force_constant_matrix(crystal, pairs, q)
    ops = little_group(space_group_operations(crystal), q)
    actions = np.stack([mechanical_matrix(crystal, op, q) for op in ops])
    groups = partners(name, q)
    all_columns = np.hstack([v for copies in groups.values() for v in copies])
    np.testing.assert_allclose(all_columns.conj().T @ all_columns,
                               np.eye(6 if name == "Γ" else 9), atol=1e-10)
    rebuilt = np.zeros_like(phi)
    characters, blocks = [], {}
    for label, copies in groups.items():
        first = copies[0]
        dim = first.shape[1]
        rep = first.conj().T @ actions @ first
        for v in copies:
            np.testing.assert_allclose(actions @ v, v @ rep, atol=1e-10)
        characters.append(np.trace(rep, axis1=1, axis2=2))
        block = np.array([[np.trace(u.conj().T @ phi @ v) / dim for v in copies] for u in copies])
        np.testing.assert_allclose(block.imag, 0, atol=1e-9)
        basis = np.hstack(copies)
        rebuilt += basis @ np.kron(block.real, np.eye(dim)) @ basis.conj().T
        blocks[label] = block.real
    chars = np.array(characters)
    np.testing.assert_allclose(chars @ chars.conj().T / len(ops), np.eye(len(groups)), atol=1e-10)
    np.testing.assert_allclose(rebuilt, phi, atol=1e-9, rtol=0)
    return blocks, np.max(abs(rebuilt-phi))


def main():
    archive = read_archive(ROOT / "hs_bid")
    pairs = archive.pairs(archive.fit())
    rows, bases = [], {}
    for name, q in _zirconia_points().items():
        blocks, error = project(archive.plan.model.crystal, pairs, name, q)
        print(name, "reconstruction error", error)
        if blocks.keys() != REFERENCE[name].keys():
            raise ValueError(name)
        for label, copies in partners(name, q).items():
            bases[f"{name}_{label}"] = np.stack(copies)
            tri = np.triu_indices(len(copies))
            for i, j, ref in zip(*tri, REFERENCE[name][label], strict=True):
                value = blocks[label][i, j]
                rows.append([name, label, i, j, ref, value, value-ref])
    if len(rows) != 52:
        raise ValueError("incomplete Table III")
    with (ROOT / "table_iii.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["point", "irrep", "copy_i", "copy_j", "Fu_eV_A2", "fit_eV_A2", "delta_eV_A2"])
        writer.writerows(rows)
    np.savez_compressed(ROOT / "partners.npz", **bases, **_zirconia_points())
    errors = np.array([row[-1] for row in rows])
    print("MAE", abs(errors).mean(), "RMS", np.sqrt(np.mean(errors**2)), "worst", rows[abs(errors).argmax()])


if __name__ == "__main__":
    main()
