"""Write the six-atom graphene cell that is commensurate with K.

The finished sk jobs used [[2, -1, 0], [-1, 2, 0], [0, 0, 1]] on the 120 degree
primitive cell. That mesh does not contain K. This matrix does. The k-mesh
matches the in-plane spacing of the primitive 100x100x1 mesh. NPAR is set and
NCORE is not: on 64 ranks, KPAR=16 and NPAR=1 give one band group.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import spglib
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

ROOT = Path(__file__).resolve().parent
STEP = 0.01
MESH = (58, 58, 1)
# Column convention, the same convention as Crystal.lattice.
SUPERCELL = np.array([[2, -1, 0], [1, 1, 0], [0, 0, 1]], dtype=int)
PRIMITIVE = np.array(
    [
        [2.4499400000, 0.0000000000, 0.0000000000],
        [-1.2249700000, 2.1217102777, 0.0000000000],
        [0.0000000000, 0.0000000000, 20.0000000000],
    ]
)
BASIS = np.array([[0.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0, 0.0]])
SHIFTS = {
    "xp": np.array([STEP, 0.0, 0.0]),
    "xm": np.array([-STEP, 0.0, 0.0]),
    "zp": np.array([0.0, 0.0, STEP]),
    "zm": np.array([0.0, 0.0, -STEP]),
}

INCAR = """SYSTEM = graphene phonon FD K
PREC = Accurate
ENCUT = 625
EDIFF = 1E-8
ISMEAR = 0
SIGMA = 0.2
IBRION = -1
NSW = 0
LREAL = .FALSE.
ADDGRID = .TRUE.
LWAVE = .FALSE.
LCHARG = .FALSE.
KPAR = 16
NPAR = 1
"""

KPOINTS = """Gamma
0
Gamma
58 58 1
0 0 0
"""

RUN = """#!/bin/bash
#SBATCH -J gph_k
#SBATCH -o vasp.o%j
#SBATCH -e vasp.e%j
#SBATCH -p amd64
#SBATCH -N 1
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


def main() -> None:
    lattice, positions = _supercell()
    _check(lattice, positions)
    for name, shift in SHIFTS.items():
        cartesian = positions.copy()
        cartesian[0] += shift
        directory = ROOT / "k_cell" / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "POSCAR").write_text(_poscar(lattice, cartesian))
        (directory / "INCAR").write_text(INCAR)
        (directory / "KPOINTS").write_text(KPOINTS)
        script = directory / "run_one.sh"
        script.write_text(RUN)
        script.chmod(0o755)
        print(name, "atom0", np.array2string(cartesian[0], precision=6))


def _supercell() -> tuple[np.ndarray, np.ndarray]:
    atoms = PhonopyAtoms(symbols=["C", "C"], cell=PRIMITIVE, scaled_positions=BASIS, masses=[12.011, 12.011])
    phonon = Phonopy(atoms, SUPERCELL, primitive_matrix="P", symprec=1e-5)
    lattice = np.array(phonon.supercell.cell, dtype=float)
    positions = np.array(phonon.supercell.scaled_positions) @ lattice
    return lattice, positions


def _check(lattice: np.ndarray, positions: np.ndarray) -> None:
    found = np.linalg.solve(PRIMITIVE.T, lattice.T)
    if np.max(np.abs(found - SUPERCELL)) > 1e-8:
        raise SystemExit(f"supercell is not the requested matrix:\n{found}")
    if len(positions) != 6 or np.linalg.norm(positions[0]) > 1e-8:
        raise SystemExit("expected six atoms with the first at the origin")
    primitive_cart = BASIS @ PRIMITIVE
    for position in positions:
        distance = np.min(np.linalg.norm(position - _images(primitive_cart), axis=1))
        if distance > 1e-6:
            raise SystemExit(f"supercell site {position} is not a primitive basis atom")
    cell = (lattice, np.linalg.solve(lattice.T, positions.T).T, [6] * 6)
    dataset = spglib.get_symmetry_dataset(cell, symprec=1e-5)
    if dataset is None or not dataset.international.startswith("P6/mmm"):
        raise SystemExit(f"equilibrium cell is {None if dataset is None else dataset.international}")
    q = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
    if np.max(np.abs(SUPERCELL.T @ q - np.rint(SUPERCELL.T @ q))) > 1e-8:
        raise SystemExit("K is not commensurate")


def _images(basis_cart: np.ndarray) -> np.ndarray:
    offsets = np.array([[n1, n2, 0] for n1 in range(-3, 4) for n2 in range(-3, 4)], dtype=float)
    return (basis_cart[:, None, :] + offsets @ PRIMITIVE).reshape(-1, 3)


def _poscar(lattice: np.ndarray, cartesian: np.ndarray) -> str:
    rows = ["graphene K", "1.0"]
    rows.extend(" ".join(f"{value:16.10f}" for value in vector) for vector in lattice)
    rows.extend(["C", "6", "Cartesian"])
    rows.extend(" ".join(f"{value:16.10f}" for value in vector) for vector in cartesian)
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    main()
