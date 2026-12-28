<h1><img src="https://raw.githubusercontent.com/ai4mater/irrephon/main/docs/_static/irrephon-logo.png" width="286" alt="irrephon"></h1>

[Manual](https://irrephon.readthedocs.io/en/latest/) · [Tutorial](https://irrephon.readthedocs.io/en/latest/tutorial.html) · [Source code](https://github.com/ai4mater/irrephon)

irrephon is an open-source Python package for harmonic and anharmonic lattice dynamics. It extracts force constants of any order from the forces in displaced supercells and calculates phonon properties from them.

Its unknowns are the **space-group irreducible derivatives**, the independent numbers that remain after all symmetries have been applied to the force constants. This keeps the calculations few and small, and the symmetry exact.

**Force constants**

- Harmonic, cubic, quartic and higher orders
- Displacement patterns in one supercell or in the smallest commensurate supercells
- Irreducible derivatives labelled by wavevector and irrep

**Harmonic properties**

- Phonon dispersion and density of states, with the nonanalytic term correction
- Irreps of the modes, infrared and Raman activity
- Free energy, entropy, heat capacity and mean-square displacements
- One-phonon neutron scattering intensities
- Distorted structures and isotropy subgroups from unstable modes

**Anharmonic properties**

- Phonon linewidths, lifetimes and frequency shifts
- Anharmonic free energy, entropy and heat capacity
- Self-consistent phonons at any temperature, also with unstable harmonic modes
- Structural stability against temperature from the curvature of the free energy
- Lattice thermal conductivity from the relaxation-time approximation or the full linearized Boltzmann equation, with three- and four-phonon scattering
- Mode Grüneisen parameters and strain derivatives through third order
- Thermal expansion, elastic constants and sound velocities at any temperature and stress

**Calculators**

- Built-in input and output for VASP, LAMMPS and Quantum ESPRESSO
- Python interface for any other source of energies, forces or force constants, such as other DFT codes, machine-learning potentials and classical force fields

## Why use it?

- **Few calculations.** Every displaced supercell determines many derivatives at once. Ten displaced structures give all cubic force constants of a 64-atom NaCl supercell.
- **Small supercells.** Each set of wavevectors is calculated in its smallest commensurate supercell. Phonons of NaCl on a 4×4×4 mesh need at most 8 atoms per calculation instead of 128, which brings hybrid functionals and other expensive methods within reach.
- **Exact symmetry.** Space-group, translational and permutation symmetry hold by construction, even with noisy forces.
- **Only independent parameters.** Symmetry relates the force constants to each other. In the 64-atom NaCl supercell, 758 numbers determine every cubic force constant, and irrephon calculates only these 758.
- **Strain without strained cells.** Grüneisen parameters follow from the cubic force constants, without calculations at other volumes.

You can also [start from an existing phonopy calculation](https://irrephon.readthedocs.io/en/latest/recipes.html#start-from-a-phonopy-calculation).

## Get started

```bash
python -m pip install irrephon
```

Find the displaced structures for the cubic force constants of NaCl:

```python
import numpy as np
from irrephon import Crystal, OrderMesh, design_order

fcc = 2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])  # Å
nacl = Crystal(fcc, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], masses=[22.99, 35.45])
supercell = 2 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])  # 64 atoms

model = OrderMesh(nacl, supercell, order=3)
plan = design_order(model, "SS-BID")  # all patterns in this one supercell
print(2 * plan.pattern_count, "displaced structures for", model.count, "derivatives")
```

```text
10 displaced structures for 758 derivatives
```

Next, [`write_order_inputs`](https://irrephon.readthedocs.io/en/latest/ORDER.html#calculations-with-vasp-lammps-or-quantum-espresso) writes these structures for VASP, LAMMPS or Quantum ESPRESSO, and `fit_order_manifest` reads the forces. With a Python force function, `plan.measure` does both steps. The [tutorial](https://irrephon.readthedocs.io/en/latest/tutorial.html) continues to the thermal conductivity and runs on a laptop in seconds.

Python 3.11 or newer is required. The only dependencies are NumPy, spglib and seekpath.

## Citation

irrephon implements the method of L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B 100, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303). Please cite this paper if you use irrephon.
