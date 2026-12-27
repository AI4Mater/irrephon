"""Compare the silicon 2x2x2 Fu fit with phonopy at Gamma, X and L.

The pilot folder was written by version 0.1.0, one manifest per wavevector.
Its patterns are fitted together here.

Excerpts of each run directory's OUTCAR are written to the manifest force
names. The fit is judged by the relative residual and the OUTCAR total-drift
line. Frequencies use asr="project". The keep setting is printed so the
acoustic branches are visible; agreement of the two settings is not a
force-quality test, because the Gamma derivative basis already omits
uniform translations.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from phonopy import load
from phonopy.interface.vasp import parse_set_of_forces

from irrephon.derivatives.order import OrderMesh
from irrephon.derivatives.design import OrderPlan
from irrephon.harmonic.spectra import phonon_spectrum
from irrephon.symmetry.structure import Crystal
from irrephon.symmetry.supercell import supercell_crystal
from irrephon.io.vasp import OUTCAR_TOLERANCE, cartesian_mismatch, read_force_table

from ..outcar_excerpt import excerpt

ROOT = Path(__file__).resolve().parent / "pilot"
MESH = 2 * np.eye(3, dtype=int)
POINTS = {
    "G": np.zeros(3),
    "X": np.array([0.0, 0.5, 0.5]),
    "L": np.array([0.5, 0.5, 0.5]),
}


def total_drift(path: Path) -> np.ndarray:
    last = None
    for line in path.read_text(errors="replace").splitlines():
        if "total drift:" in line:
            last = np.array([float(value) for value in line.split()[-3:]])
    if last is None:
        raise SystemExit(f"no total drift line in {path}")
    return last


def attach_forces() -> list[tuple[str, np.ndarray]]:
    drifts = []
    for label in ("G", "L", "X"):
        manifest = ROOT / "manifests" / f"q_{label}"
        for record_id, sign in (("00_plus", "plus"), ("00_minus", "minus")):
            del sign
            source = ROOT / "run" / f"q_{label}_{record_id}" / "OUTCAR"
            if not source.is_file() or source.stat().st_size < 1000:
                raise SystemExit(f"missing force OUTCAR {source}")
            destination = manifest / f"FORCES_{record_id}"
            destination.write_text(excerpt(source.read_text(errors="replace")))
            drift = total_drift(source)
            drifts.append((f"q_{label}_{record_id}", drift))
            print(f"{label} {record_id} total drift {drift} eV/A")
    return drifts


def fu_frequencies(crystal: Crystal) -> dict[str, np.ndarray]:
    patterns, responses = [], []
    for label in ("G", "L", "X"):
        supercell, pattern, response = read_pair(crystal, ROOT / "manifests" / f"q_{label}")
        patterns.append((supercell, pattern))
        responses.append(response.ravel())
    model = OrderMesh(crystal, MESH, 2)
    plan = OrderPlan.from_patterns(model, patterns)
    fit = plan.fit(np.concatenate(responses))
    print(f"rank {plan.rank} condition {plan.condition:.4g} relative residuals {fit.pattern_residuals}")
    pairs = model.pairs(fit.coefficients)
    projected = {}
    for label, q in POINTS.items():
        kept = phonon_spectrum(crystal, pairs, [q], asr="keep", symmetrize=True)[0]
        done = phonon_spectrum(crystal, pairs, [q], asr="project", symmetrize=True)[0]
        print(f"fu {label} project {np.array2string(np.sort(done.frequencies), precision=5)}")
        print(f"fu {label} keep    {np.array2string(np.sort(kept.frequencies), precision=5)}")
        projected[label] = np.sort(np.real(done.frequencies))
    return projected


def read_pair(crystal: Crystal, directory: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Supercell, pattern and central difference of the forces for one archived wavevector."""
    data = json.loads((directory / "manifest.json").read_text())
    supercell, order = np.array(data["supercell"]), np.array(data["permutation"])
    host = supercell_crystal(crystal, supercell)
    forces, shifts = [], []
    for record in data["records"]:
        shift = np.array(record["displacement"])
        positions, table = read_force_table(directory / record["forces"], host.n_atoms)
        expected = (host.cartesian + shift.reshape(-1, 3))[order]
        if positions is None or cartesian_mismatch(positions, expected, host.lattice) > OUTCAR_TOLERANCE:
            raise SystemExit(f"{directory.name} {record['id']} positions do not match its displacement")
        forces.append(table[np.argsort(order)].reshape(shift.shape))
        shifts.append(shift / record["delta"])
    if len(forces) != 2 or not np.allclose(shifts[0], -shifts[1], atol=1e-12):
        raise SystemExit(f"{directory.name} is not one signed pair")
    return supercell, shifts[0], (forces[0] - forces[1]) / (2 * data["records"][0]["delta"])


def phonopy_frequencies() -> dict[str, np.ndarray]:
    phonon = load(ROOT / "phonopy" / "phonopy_disp.yaml")
    files = [ROOT / "run" / f"phonopy_{index:03d}" / "vasprun.xml" for index in (1, 2)]
    for path in files:
        if not path.is_file():
            raise SystemExit(f"missing {path}")
    parsed = parse_set_of_forces(len(phonon.supercell), files, verbose=False)
    if not parsed:
        raise SystemExit("phonopy could not read the vasprun forces")
    for index, path in enumerate(files):
        print(f"phonopy {index + 1} total drift {total_drift(path.with_name('OUTCAR'))} eV/A")
    phonon.forces = parsed["forces"]
    phonon.produce_force_constants(show_drift=False)
    q_points = [POINTS[label] for label in ("G", "X", "L")]
    phonon.run_qpoints(q_points, with_dynamical_matrices=False)
    frequencies = phonon.get_qpoints_dict()["frequencies"]
    found = {}
    for label, row in zip(("G", "X", "L"), frequencies):
        found[label] = np.sort(np.real(row))
        print(f"phonopy {label} {np.array2string(found[label], precision=5)}")
    return found


def main() -> None:
    crystal = Crystal.from_poscar(ROOT / "POSCAR")
    a = (4.0 * abs(np.linalg.det(crystal.lattice))) ** (1.0 / 3.0)
    print(f"conventional a = {a:.6f} A")
    attach_forces()
    fu = fu_frequencies(crystal)
    reference = phonopy_frequencies()
    print("largest |fu - phonopy| (THz)")
    worst = 0.0
    for label in ("G", "X", "L"):
        delta = np.max(np.abs(fu[label] - reference[label]))
        worst = max(worst, float(delta))
        print(f"  {label} {delta:.5f}")
    print(f"max {worst:.5f}")


if __name__ == "__main__":
    main()
