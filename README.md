# irrephon

Phonons and phonon interactions from first principles, computed with space-group irreducible derivatives. The package implements the method of L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303). Symmorphic and nonsymmorphic space groups are supported.

This is an independent implementation and is not affiliated with the authors of the paper. It is also unrelated to [PhononIrep](https://github.com/zhangzeyingvv/PhononIrep), which labels phonon bands by irreducible representation. irrephon computes the irreducible derivatives themselves, and from them phonons, their interactions, strain response and transport. The interface may change before version 1.0.

## Features

- **Symmetry:** irreps at any wavevector, irreducible derivatives of any order, and named derivatives that can be compared with published tables
- **Measurement:** lone and bundled displacement designs (LID, SS-BID, HS-BID, MIN-BID), with VASP input and output
- **Harmonic phonons:** dispersion with LO–TO splitting, branches followed along a path, density of states, thermal properties and neutron intensities
- **Interpolation:** harmonic, cubic and higher-order force constants at any wavevector
- **Strain:** first to third strain derivatives for a general strain, with internal relaxation, also in polar crystals
- **Soft modes:** distorted structures that an unstable mode can lead to, with their space groups
- **Interactions:** linewidths, frequency shifts and thermal conductivity, in the relaxation-time approximation and from the full linearized Boltzmann equation

The package needs only NumPy and spglib. It does not depend on phonopy or phono3py, and can start from [a finished phonopy calculation](docs/recipes.md#start-from-a-phonopy-calculation).

## Installation

Python 3.11 or newer is required.

```bash
git clone https://github.com/ai4mater/irrephon.git
cd irrephon
python -m pip install .
```

## Example

Diamond with nearest-neighbour springs. Force constants are in $\mathrm{eV}/\mathrm{Å}^2$, frequencies in $\mathrm{THz}$.

```python
import numpy as np
from irrephon import density_of_states, phonon_spectrum, symmetry_report
from irrephon.dynamical import central_force_model
from irrephon.structure import diamond

crystal = diamond()
pairs = central_force_model(crystal, bond=1.546, stiffness=20.0)

# Number of independent second derivatives at X in the nonsymmorphic diamond structure
print(symmetry_report(crystal, [0.5, 0.5, 0.0])["n_irreducible_derivatives"])

for q in phonon_spectrum(crystal, pairs, np.array([[0, 0, 0], [0.5, 0.5, 0]])):
    print(q.q, q.frequencies.round(2))

dos = density_of_states(crystal, pairs, [8, 8, 8])
```

```text
3
[0. 0. 0.] [ 0.    0.    0.   32.94 32.94 32.94]
[0.5 0.5 0. ] [ 0.    0.   23.29 23.29 32.94 32.94]
```

For a calculation with VASP forces, start from [measurement design and fitting](docs/ORDER.md).

## Documentation

The manual is written for starting graduate students. The theory chapters work through examples by hand, with figures and exercises. [Build it](#building-the-manual) to use the interactive figures.

**Learn**

| Topic | Page |
|---|---|
| From forces to thermal conductivity in a few seconds | [Tutorial](docs/tutorial.md) |
| Theory with worked examples and exercises | [Theory](docs/theory/index.md), starting with [a chain of atoms](docs/theory/0-chain.md) |
| Block diagonal matrices, projections and least squares | [Linear algebra toolbox](docs/theory/linear-algebra.md) |
| Companion to Fu's paper and thesis | [Reading Fu](docs/reading-fu.md) |
| Single tasks from beginning to end | [Recipes](docs/recipes.md) |
| Phases, signs, units and what is arbitrary in a result | [Conventions](docs/conventions.md) |
| Symbols and terms | [Glossary](docs/glossary.md) |

**Guides**

| Topic | Page |
|---|---|
| Displacement designs, VASP files, fits | [General-order derivatives](docs/ORDER.md) |
| Derivatives in named symmetry coordinates | [Named derivatives](docs/IRREDUCIBLE.md) |
| Dispersion, polar crystals, density of states, thermal properties, neutron intensities | [Harmonic model](docs/HARMONIC.md) |
| Force constants between the mesh points | [Interpolation](docs/ORDER_INTERPOLATION.md) |
| Grüneisen parameters | [First strain derivatives](docs/GRUNEISEN.md) |
| Second and third strain derivatives | [Higher strain derivatives](docs/HIGHER_STRAIN.md) |
| Linewidths and frequency shifts | [Self-energy](docs/SELF_ENERGY.md) |
| Thermal conductivity | [Transport](docs/TRANSPORT.md) |

## Validation status

We are recalculating the figures and tables of the paper, its supplement and [Fu's dissertation](https://doi.org/10.7916/d8-wkbr-m336) with our own VASP calculations. The [reproduction audit](docs/FU_COVERAGE.md) lists all 73 of them with the evidence available here, including the differences that we cannot explain. Conductivities below are at $300\ \mathrm{K}$ in $\mathrm{W}/(\mathrm{m}\ \mathrm{K})$.

| Material | Result against Fu et al. |
|---|---|
| $\mathrm{ZrO_2}$ | All 52 harmonic derivatives, mean difference $0.077\ \mathrm{eV}/\mathrm{Å}^2$ |
| $\mathrm{NaCl}$ | Phonons within $0.06\ \mathrm{THz}$. 32 of 33 cubic derivatives within 5%. RTA conductivity $10.6$ against $10.6$, full solution $11.7$ against $12.6$ |
| $\mathrm{PbTe}$ | Phonons within $0.005\ \mathrm{THz}$ rms, summed linewidths within 2%. RTA conductivity $3.55$ against $3.62$, full solution $3.94$ against $3.92$ |
| $\mathrm{Al}$ | Phonons within $0.12\ \mathrm{THz}$ rms, summed linewidths within 0.5%. RTA conductivity $10.3$ against $9.7$, full solution $14.0$ against $13.5$ |
| $\mathrm{ThO_2}$ | Phonons with three functionals within $0.4\ \mathrm{meV}$ rms |

Conductivities depend on the integration mesh, which the thesis does not state for $\mathrm{NaCl}$ and $\mathrm{PbTe}$. For $\mathrm{NaCl}$, a cubic mesh twice as dense along each axis lowers the RTA value to about $7.4$.

**Unexplained differences.** The graphene linewidths drawn in the thesis are about ten times ours. Several cubic derivatives of $\mathrm{NaCl}$ with the SCAN functional, some $\alpha$-$\mathrm{Pu}$ branches and the $\gamma$-$\mathrm{U}$ frequencies at $H$ and $P$ also differ. The cubic derivative of graphene at $\Gamma$ is 10% lower than printed.

**Still being calculated.** Graphene terms of fourth and fifth order, interactions in $\mathrm{ThO_2}$, and phonons of $\mathrm{AuZn}$, $\mathrm{NbSe_2}$ and $\alpha$-$\mathrm{U}$.

The code is also checked against other programs: irreps against spgrep in all 230 space groups, tetrahedron weights against phonopy on all 14 Bravais lattices, and linewidths, shifts and conductivity against phono3py on model crystals.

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

If you use this code, please cite the paper above.

## License

[MIT](LICENSE)
