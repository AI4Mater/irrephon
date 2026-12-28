# irrephon

irrephon is an open-source Python package for harmonic and anharmonic lattice dynamics. It extracts force constants of any order from the forces in displaced supercells and calculates phonon properties from them.

Its unknowns are the **space-group irreducible derivatives**, the independent numbers that remain after all symmetries have been applied to the force constants. This keeps the calculations few and small, and the symmetry exact.

| Task | What irrephon calculates |
|---|---|
| [Force constants](ORDER.md) | Harmonic, cubic, quartic and higher orders |
| [Harmonic phonons](HARMONIC.md) | Dispersion with LO–TO splitting, density of states, thermal properties, neutron intensities |
| [Mode symmetry](recipes.md#infrared-and-raman-active-modes) | Irreducible representations (irreps), infrared and Raman activity, structures that follow from an unstable mode |
| [Strain](GRUNEISEN.md) | Grüneisen parameters and strain derivatives through third order |
| [Thermal expansion](QUASIHARMONIC.md) | Lattice parameters, elastic constants and sound velocities at any temperature and stress |
| [Phonon interactions](SELF_ENERGY.md) | Linewidths, lifetimes and frequency shifts |
| [Thermal conductivity](TRANSPORT.md) | Relaxation-time approximation or full linearized Boltzmann equation, with three- and four-phonon scattering |

Forces can come from VASP, LAMMPS, Quantum ESPRESSO or [any Python function](recipes.md#phonons-with-a-machine-learning-potential), such as a machine-learning potential. You can also [start from a phonopy calculation](recipes.md#start-from-a-phonopy-calculation).

![Phonon bands coloured by irrep, and the density of states](_static/recipe_bands.svg)

*Phonon bands of a model crystal, coloured by irrep, and its density of states. The key above each segment names its irreps, which are numbered separately on every segment. A [recipe](recipes.md#plot-bands-and-density-of-states) contains the code.*

## Why use it?

- **Few calculations.** Every displaced supercell determines many derivatives at once. Ten displaced structures give all cubic force constants of a 64-atom $\mathrm{NaCl}$ supercell.
- **Small supercells.** Each set of wavevectors is calculated in its smallest commensurate supercell. Phonons of $\mathrm{NaCl}$ on a $4\times4\times4$ mesh need at most 8 atoms per calculation instead of 128, which brings hybrid functionals and other expensive methods within reach.
- **Exact symmetry.** Space-group, translational and permutation symmetry hold by construction, even with noisy forces.
- **Only independent parameters.** Symmetry relates the force constants to each other. In the 64-atom $\mathrm{NaCl}$ supercell, 758 numbers determine every cubic force constant, and irrephon calculates only these 758.
- **Strain without strained cells.** Grüneisen parameters follow from the cubic force constants, without calculations at other volumes.

## Get started

```bash
python -m pip install irrephon
```

[Installation](installation.md) lists the requirements and other ways to install.

Find the displaced structures for the cubic force constants of $\mathrm{NaCl}$:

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

Next, [`write_order_inputs`](ORDER.md#calculations-with-vasp-lammps-or-quantum-espresso) writes these structures for VASP, LAMMPS or Quantum ESPRESSO, and `fit_order_manifest` reads the forces. With a Python force function, `plan.measure` does both steps. The [tutorial](tutorial.md) continues to the thermal conductivity and runs on a laptop in seconds.

## How this manual is organized

[Installation](installation.md) and the [tutorial](tutorial.md) are all you need to begin. Open the other parts when you need them.

| Part | Open it when | What it contains |
|---|---|---|
| [Tutorial](tutorial.md) | you are new to irrephon | One complete calculation, from forces to thermal conductivity |
| [Recipes](recipes.md) | you want to calculate your own crystal | Short code for the most common tasks |
| [Guides](guides.md) | a recipe does not cover your case | All options, formulas and limits of one kind of calculation |
| [Theory](theory/index.md) | you want to know why it works | A course that begins with a chain of atoms |
| [Reference](reference.md) | you look something up | Functions, conventions, symbols and release notes |

## Citation

irrephon implements the method of L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303). Please cite this paper if you use irrephon.

The [source code](https://github.com/ai4mater/irrephon) is available under the MIT license.

```{toctree}
:hidden:

installation
tutorial
recipes
guides
theory/index
reference
```
