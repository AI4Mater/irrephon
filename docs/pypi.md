<h1><img src="https://raw.githubusercontent.com/ai4mater/irrephon/main/docs/_static/irrephon-logo.png" width="286" alt="irrephon"></h1>

[Manual](https://irrephon.readthedocs.io/en/latest/) · [Tutorial](https://irrephon.readthedocs.io/en/latest/tutorial.html) · [Source code](https://github.com/ai4mater/irrephon)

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
- Thermal expansion, elastic constants and sound velocities at any temperature and stress

**Calculators**

- Built-in input and output for VASP, LAMMPS and Quantum ESPRESSO
- Python interface for any other source of energies, forces or force constants, such as other DFT codes, machine-learning potentials and classical force fields

## Why use it?

- **Few calculations.** One displaced supercell determines many force constants at once. Ten calculations give all cubic force constants of a 64-atom NaCl supercell.
- **Small supercells.** Each set of wavevectors is calculated in its smallest commensurate supercell. Phonons of NaCl on a 4×4×4 mesh need at most 8 atoms per calculation instead of 128, which brings hybrid functionals and other expensive methods within reach.
- **Exact symmetry.** Space-group, translational and permutation symmetry hold by construction, even with noisy forces.
- **Only independent parameters.** The 7 million cubic force constants of the 64-atom supercell reduce to 758 irreducible derivatives, which are easy to store, share and compare.
- **Strain from the same data.** Grüneisen parameters and higher strain derivatives need no calculations at other volumes.

You can also [start from an existing phonopy calculation](https://irrephon.readthedocs.io/en/latest/recipes.html#start-from-a-phonopy-calculation).

## Get started

```bash
python -m pip install irrephon
```

Plan the cubic force constants of NaCl:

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

Then write the structures for VASP, LAMMPS or Quantum ESPRESSO with [`write_order_inputs`](https://irrephon.readthedocs.io/en/latest/ORDER.html#calculations-with-vasp-lammps-or-quantum-espresso), or pass your own force function to `plan.measure`. The [tutorial](https://irrephon.readthedocs.io/en/latest/tutorial.html) goes all the way to thermal conductivity and runs on a laptop in seconds.

Python 3.11 or newer is required. The only dependencies are NumPy and spglib.

## Citation

irrephon implements the method of L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B 100, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303). Please cite this paper if you use irrephon.
