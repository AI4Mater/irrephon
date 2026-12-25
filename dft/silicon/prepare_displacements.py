"""Write the silicon force jobs from one relaxed primitive POSCAR.

The primitive cell is diamond Si. A 2x2x2 mesh has irreducible points Gamma,
L and X. Each point uses the Fu minimum supercell and one probe, so there
are six displaced cells. Phonopy supplies the independent reference on the
16-atom 2x2x2 primitive supercell, with a central difference of 0.01 A.

K-point meshes keep the same Cartesian spacing as a Gamma-centered 12x12x12
mesh of the primitive cell. Electronic settings match the relaxation.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import spglib
from phonopy import Phonopy
from phonopy.interface.vasp import write_vasp
from phonopy.structure.atoms import PhonopyAtoms

from irrephon.interpolate import irreducible_mesh, mesh_points
from irrephon.structure import Crystal
from irrephon.supercell import minimum_supercell
from irrephon.symmetry import idealize_crystal

PRIMITIVE_MESH = 12
STEP = 0.01
PHONOPY_SUPERCELL = 2 * np.eye(3, dtype=int)

FORCE_INCAR = """SYSTEM = silicon LDA force {label}
PREC = Accurate
ENCUT = 625
EDIFF = 1E-8
ISMEAR = 0
SIGMA = 0.05
IBRION = -1
NSW = 0
LREAL = .FALSE.
ADDGRID = .TRUE.
LASPH = .TRUE.
LWAVE = .FALSE.
LCHARG = .FALSE.
# Set NPAR, not NCORE. NCORE = ranks / (KPAR * NPAR), so it changes when
# KPAR or the allocation changes. NPAR=1 keeps a single band group.
# The GPU build of VASP does not accept NPAR.
KPAR = 16
NPAR = 1
ISYM = -1
NELM = 120
"""

RUN_SCRIPT = """#!/bin/bash
#SBATCH -J {name}
#SBATCH -o vasp.o%j
#SBATCH -e vasp.e%j
#SBATCH -p amd64
#SBATCH -N 1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --mem-per-cpu=3430M
#SBATCH --exclusive
ulimit -s unlimited
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_DEBUG_CPU_TYPE=5
export MKL_CBWR=AVX2
export I_MPI_PIN_DOMAIN=numa
module purge
module load vasp/amd/6.4.0/original
cd "$SLURM_SUBMIT_DIR"
echo "start $(hostname) $(date)"
mpirun -bootstrap slurm vasp_std > vasp.out
echo "end $(date)"
"""


def kmesh(crystal: Crystal, supercell: np.ndarray) -> np.ndarray:
    """Integer mesh whose spacing matches a 12x12x12 primitive Gamma mesh."""
    direct = crystal.lattice
    reciprocal = 2.0 * np.pi * np.linalg.inv(direct).T
    spacing = np.min(np.linalg.norm(reciprocal, axis=0)) / PRIMITIVE_MESH
    folded = 2.0 * np.pi * np.linalg.inv(direct @ np.asarray(supercell, dtype=float)).T
    lengths = np.linalg.norm(folded, axis=0)
    return np.maximum(1, np.rint(lengths / spacing).astype(int))


def physical_label(q: np.ndarray) -> str:
    """Gamma, L ([111] in Cartesian reciprocal space), or X (a cube axis)."""
    q = np.mod(np.asarray(q, dtype=float), 1.0)
    if np.max(np.abs(q)) < 1e-8:
        return "G"
    k = _RECIPROCAL @ q
    direction = np.abs(k) / np.linalg.norm(k)
    if np.max(np.abs(direction - direction[0])) < 1e-6:
        return "L"
    if np.max(direction) > 0.9:
        return "X"
    raise ValueError(f"mesh point {q} is neither Gamma, L nor X")


_RECIPROCAL = None


def require_diamond(crystal: Crystal) -> Crystal:
    """Keep the relaxed cell when it is already Fd-3m. Otherwise snap it."""
    cell = (crystal.lattice.T, crystal.frac, [14, 14])
    found = spglib.get_spacegroup(cell, symprec=1e-5)
    if found is not None and found.startswith("Fd-3m"):
        print(f"relaxed cell is {found}")
        return crystal
    loose = spglib.get_spacegroup(cell, symprec=1e-3)
    if loose is None or not loose.startswith("Fd-3m"):
        raise SystemExit(f"relaxed cell is {found} at 1e-5 and {loose} at 1e-3, not Fd-3m")
    ideal, shifts = idealize_crystal(crystal, symprec=1e-3)
    delta = ideal.cartesian - crystal.cartesian
    mismatch = float(np.max(np.linalg.norm(delta, axis=1)))
    lattice_change = float(np.max(np.abs(ideal.lattice - crystal.lattice)))
    print(f"idealized {loose}: atom shift {mismatch:.3e} A, lattice change {lattice_change:.3e} A, shifts {shifts.tolist()}")
    if mismatch > 1e-3 or lattice_change > 1e-3:
        raise SystemExit("idealizing the relaxed cell would move it by more than 0.001 A")
    checked = spglib.get_spacegroup((ideal.lattice.T, ideal.frac, [14, 14]), symprec=1e-5)
    if checked is None or not checked.startswith("Fd-3m"):
        raise SystemExit(f"idealized cell is {checked}")
    return ideal


def write_run(directory: Path, label: str, poscar: Path, mesh: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(poscar, directory / "POSCAR")
    (directory / "INCAR").write_text(FORCE_INCAR.format(label=label))
    (directory / "KPOINTS").write_text(
        "Gamma centered, spacing of a primitive 12x12x12 mesh\n0\nGamma\n"
        + " ".join(str(int(n)) for n in mesh)
        + "\n0 0 0\n"
    )
    name = "si_" + label.replace("q_", "").replace("_00_plus", "p").replace("_00_minus", "m").replace("phonopy_", "ph")
    script = directory / "run_one.sh"
    script.write_text(RUN_SCRIPT.format(name=name))
    script.chmod(0o755)


def main() -> None:
    global _RECIPROCAL
    if len(sys.argv) != 3:
        raise SystemExit("usage: prepare_displacements.py CONTCAR OUTPUT_DIR")
    source = Path(sys.argv[1])
    root = Path(sys.argv[2])
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} is not empty")
    crystal = require_diamond(Crystal.from_poscar(source))
    _RECIPROCAL = 2.0 * np.pi * np.linalg.inv(crystal.lattice).T
    # Four primitive cells fill the conventional cube.
    conventional = float((4.0 * abs(np.linalg.det(crystal.lattice))) ** (1.0 / 3.0))
    print(f"conventional cubic a = {conventional:.6f} A")
    points = irreducible_mesh(crystal, mesh_points(PHONOPY_SUPERCELL))
    labels = {}
    from irrephon.fitting import write_displacement_manifest

    manifest_root = root / "manifests"
    for q in points:
        label = physical_label(q)
        if label in labels:
            raise SystemExit(f"two irreducible points labeled {label}")
        labels[label] = [float(value) for value in q]
        directory = manifest_root / f"q_{label}"
        write_displacement_manifest(crystal, q, str(directory), maximum_displacement=STEP)
        mesh = kmesh(crystal, minimum_supercell(q))
        manifest = json.loads((directory / "manifest.json").read_text())
        print(f"q_{label} q={np.round(q, 5)} supercell={manifest['supercell']} records={len(manifest['records'])} kmesh={mesh.tolist()}")
        for record in manifest["records"]:
            write_run(root / "run" / f"q_{label}_{record['id']}", f"q_{label}_{record['id']}", directory / record["poscar"], mesh)
    (manifest_root / "labels.json").write_text(json.dumps({"step_A": STEP, "primitive_mesh": PRIMITIVE_MESH, "q": labels}, indent=2) + "\n")
    crystal.write_poscar(root / "POSCAR")

    atoms = PhonopyAtoms(symbols=list(crystal.species), cell=crystal.lattice.T, scaled_positions=crystal.frac, masses=crystal.masses)
    phonon = Phonopy(atoms, supercell_matrix=PHONOPY_SUPERCELL.T.astype(int).tolist(), primitive_matrix=np.eye(3))
    phonon.generate_displacements(distance=STEP, is_plusminus=True)
    cells = phonon.supercells_with_displacements
    if cells is None or any(cell is None for cell in cells):
        raise SystemExit("phonopy did not build every displaced supercell")
    phonopy_root = root / "phonopy"
    phonopy_root.mkdir(parents=True)
    phonon.save(phonopy_root / "phonopy_disp.yaml")
    write_vasp(phonopy_root / "POSCAR", atoms)
    write_vasp(phonopy_root / "SPOSCAR", phonon.supercell)
    mesh = kmesh(crystal, PHONOPY_SUPERCELL)
    print(f"phonopy displacements {len(cells)} kmesh {mesh.tolist()}")
    for index, cell in enumerate(cells, start=1):
        poscar = phonopy_root / f"POSCAR-{index:03d}"
        write_vasp(poscar, cell)
        write_run(root / "run" / f"phonopy_{index:03d}", f"ph_{index:03d}", poscar, mesh)
    print(f"wrote {root}")


if __name__ == "__main__":
    main()
