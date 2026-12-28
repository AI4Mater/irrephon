<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/irrephon-logo-dark.svg">
    <img src="docs/_static/irrephon-logo.svg" width="286" alt="irrephon">
  </picture>
</h1>

**[Manual](https://irrephon.readthedocs.io/en/latest/)** · **[Installation](https://irrephon.readthedocs.io/en/latest/installation.html)** · **[Tutorial](https://irrephon.readthedocs.io/en/latest/tutorial.html)** · **[Recipes](https://irrephon.readthedocs.io/en/latest/recipes.html)** · **[API](https://irrephon.readthedocs.io/en/latest/api.html)**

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

- **Few calculations.** Every displaced supercell determines many derivatives at once. Ten displaced structures give all cubic force constants of a 64-atom $\mathrm{NaCl}$ supercell.
- **Small supercells.** Each set of wavevectors is calculated in its smallest commensurate supercell. Phonons of $\mathrm{NaCl}$ on a $4\times4\times4$ mesh need at most 8 atoms per calculation instead of 128, which brings hybrid functionals and other expensive methods within reach.
- **Exact symmetry.** Space-group, translational and permutation symmetry hold by construction, even with noisy forces.
- **Only independent parameters.** Symmetry relates the force constants to each other. In the 64-atom $\mathrm{NaCl}$ supercell, 758 numbers determine every cubic force constant, and irrephon calculates only these 758.
- **Strain without strained cells.** Grüneisen parameters follow from the cubic force constants, without calculations at other volumes.

You can also [start from an existing phonopy calculation](https://irrephon.readthedocs.io/en/latest/recipes.html#start-from-a-phonopy-calculation).

## Get started

```bash
python -m pip install irrephon
```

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

Next, [`write_order_inputs`](https://irrephon.readthedocs.io/en/latest/ORDER.html#calculations-with-vasp-lammps-or-quantum-espresso) writes these structures for VASP, LAMMPS or Quantum ESPRESSO, and `fit_order_manifest` reads the forces. With a Python force function, `plan.measure` does both steps. The [tutorial](https://irrephon.readthedocs.io/en/latest/tutorial.html) continues to the thermal conductivity and runs on a laptop in seconds.

Python 3.11 or newer is required. The only dependencies are NumPy, spglib and seekpath.

## Learn

The [manual](https://irrephon.readthedocs.io/en/latest/) is written for starting graduate students. It begins with a [chain of atoms](https://irrephon.readthedocs.io/en/latest/theory/0-chain.html) that you can solve by hand and builds up to thermal conductivity, with interactive figures and exercises.

## Status

irrephon is young, and its interface may change before version 1.0. It is tested against phonopy, phono3py and spgrep, and against published results. The [reproduction audit](docs/FU_COVERAGE.md) shows what agrees, what does not, and what is still being calculated.

## Tests and data

```bash
python -m pip install -e ".[test]"
python -m pytest
```

Tests that compare with phonopy or spgrep are skipped if those are missing. To run them and the `check_*` scripts, install the other codes with pip 25.1 or later:

```bash
python -m pip install --group compare
```

`benchmarks/` reproduces published counts and tables, for example `python -m benchmarks.reproduce_prb`. [`dft/`](dft/README.md) holds VASP inputs, results and analysis scripts.

## Building the manual

```bash
python -m pip install -e ".[docs]"
python -m sphinx -W -b html docs docs/_build
```

This builds the manual with its interactive figures and an API reference from the docstrings. Open `docs/_build/index.html`.

## Citation

irrephon implements the method of L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303). Please cite this paper if you use irrephon.

irrephon is an independent implementation and is not affiliated with the authors of the paper. It is also unrelated to [PhononIrep](https://github.com/zhangzeyingvv/PhononIrep), which labels phonon bands by irreducible representation.

## License

[MIT](LICENSE)
