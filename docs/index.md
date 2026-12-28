# irrephon

irrephon is an open-source Python package for harmonic and anharmonic lattice dynamics. It extracts force constants of any order from finite displacements in terms of space-group irreducible derivatives, and calculates phonon properties from them.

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

- Phonon linewidths, lifetimes and frequency shifts, with three- and four-phonon scattering
- Lattice thermal conductivity from the relaxation-time approximation or the full linearized Boltzmann equation
- Mode Grüneisen parameters and strain derivatives through third order

**Calculators**

- Built-in input and output for VASP, LAMMPS and Quantum ESPRESSO
- Python interface for any other source of energies, forces or force constants, such as other DFT codes, machine-learning potentials and classical force fields

## Why use it?

- **Few calculations.** One displaced supercell determines many force constants at once. Ten calculations give all cubic force constants of a 64-atom $\mathrm{NaCl}$ supercell.
- **Small supercells.** Each set of wavevectors is calculated in its smallest commensurate supercell. Phonons of $\mathrm{NaCl}$ on a $4\times4\times4$ mesh need at most 8 atoms per calculation instead of 128, which brings hybrid functionals and other expensive methods within reach.
- **Exact symmetry.** Space-group, translational and permutation symmetry hold by construction, even with noisy forces.
- **Only independent parameters.** The 7 million cubic force constants of the 64-atom supercell reduce to 758 irreducible derivatives, which are easy to store, share and compare.
- **Strain from the same data.** Grüneisen parameters and higher strain derivatives need no calculations at other volumes.

You can also [start from an existing phonopy calculation](recipes.md#start-from-a-phonopy-calculation).

## Get started

```bash
python -m pip install irrephon
```

See [Installation](installation.md) for the requirements and other ways to install.

Plan the cubic force constants of $\mathrm{NaCl}$:

```python
import numpy as np
from irrephon import Crystal, OrderMesh, design_order

fcc = 2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
nacl = Crystal(fcc, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], masses=[22.99, 35.45])
supercell = 2 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])  # 64 atoms

model = OrderMesh(nacl, supercell, order=3)
plan = design_order(model, "SS-BID")
print(plan.pattern_count, "displacement patterns, each with both signs")
```

```text
5 displacement patterns, each with both signs
```

Then write the structures for VASP, LAMMPS or Quantum ESPRESSO with [`write_order_inputs`](ORDER.md#calculations-with-vasp-lammps-or-quantum-espresso), or pass your own force function to `plan.measure`. The [tutorial](tutorial.md) goes all the way to thermal conductivity and runs on a laptop in seconds.

## How this manual is organized

[Installation](installation.md) and the [tutorial](tutorial.md) are all you need to begin. Open the other parts when you need them.

| Part | Open it when | What it contains |
|---|---|---|
| 1. [Tutorial](tutorial.md) | you are new to irrephon | One complete calculation, from forces to thermal conductivity |
| 2. [Recipes](recipes.md) | you want to calculate your own crystal | Short code for the most common tasks |
| 3. [Guides](guides.md) | a recipe does not cover your case | All options, formulas and limits of one kind of calculation |
| 4. [Theory](theory/index.md) | you want to know why it works | A course that starts from a chain of atoms |
| 5. [Reference](reference.md) | you look up a function, a symbol or a convention | Lists and tables |

irrephon implements the method of L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303). Please cite this paper if you use irrephon.

```{toctree}
:hidden:

installation
tutorial
recipes
guides
theory/index
reference
```
