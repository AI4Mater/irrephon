# irrephon

Phonons and phonon interactions from first principles, computed with space-group irreducible derivatives. The package implements the method of L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303). Symmorphic and nonsymmorphic space groups are supported.

This is an independent implementation and is not affiliated with the authors of the paper. It is also unrelated to [PhononIrep](https://github.com/zhangzeyingvv/PhononIrep), which labels phonon bands by irreducible representation. irrephon computes the irreducible derivatives themselves, and from them phonons, their interactions, strain response and transport. The interface may change before version 1.0.

## Features

- Symmetry analysis at any wavevector, irreducible derivatives of any order, and named derivatives in symmetry coordinates
- Lone and bundled displacement designs (LID, SS-BID, HS-BID, MIN-BID) with VASP input and output
- Fourier interpolation of harmonic, cubic and higher-order force constants
- LO–TO splitting, phonon density of states
- First to third strain derivatives for a general strain, with internal relaxation, also in polar crystals
- Distorted structures that a soft mode can lead to, with their space groups
- Linewidths, frequency shifts and thermal conductivity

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

| Topic | Guide |
|---|---|
| First steps, from forces to conductivity | [Tutorial](docs/tutorial.md) |
| New to the method? Start with a chain of atoms | [The method on a chain](docs/theory/0-chain.md) |
| Theory with worked examples and exercises | [Theory](docs/theory/index.md) |
| Companion to Fu's paper and thesis | [Reading Fu](docs/reading-fu.md) |
| Symbols, units and terms | [Glossary](docs/glossary.md) |
| Displacement designs, VASP files, fits | [ORDER](docs/ORDER.md) |
| Named derivatives | [IRREDUCIBLE](docs/IRREDUCIBLE.md) |
| Harmonic model, polar crystals, branches along a path, rotational invariance, density of states, thermal properties, neutron intensities | [HARMONIC](docs/HARMONIC.md) |
| Interpolation of higher orders | [ORDER_INTERPOLATION](docs/ORDER_INTERPOLATION.md) |
| Strain derivatives and Grüneisen parameters | [GRUNEISEN](docs/GRUNEISEN.md) |
| Second and third strain derivatives | [HIGHER_STRAIN](docs/HIGHER_STRAIN.md) |
| Linewidths and frequency shifts | [SELF_ENERGY](docs/SELF_ENERGY.md) |
| Thermal conductivity | [TRANSPORT](docs/TRANSPORT.md) |

## Validation status

The [coverage table](docs/FU_COVERAGE.md) lists every figure and table of the paper, its supplement and [Fu's dissertation](https://doi.org/10.7916/d8-wkbr-m336) with the evidence available here. In short:

- Harmonic zirconia and the first area derivative of graphene are compared with DFT.
- Irreps, their number of copies and their displacement subspaces are compared with spgrep in all 230 space groups.
- Linewidths, shifts and conductivity are compared with phono3py on model crystals.
- The NaCl comparison includes polar strain derivatives, linewidths and conductivity. Second and third strain derivatives have been tested on model crystals. The graphene measurements for those orders remain incomplete.
- The graphene cubic comparison with Supplementary Table III uses two inferred sign rules and an empirical scale factor of $0.919$. Their origin remains unresolved.

## Tests and data

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The package itself needs only NumPy and spglib. Tests that compare with phonopy or spgrep are skipped if those are missing. To run them and the `check_*` scripts, install the other codes with pip 25.1 or later:

```bash
python -m pip install --group compare
```

`benchmarks/` reproduces published counts and tables, for example `python -m benchmarks.reproduce_prb`. [`dft/`](dft/README.md) holds VASP inputs, results and analysis scripts.

## Building the manual

```bash
python -m pip install -e ".[docs]"
python -m sphinx -W -b html docs docs/_build
```

This builds the guides and an API reference from the docstrings. Open `docs/_build/index.html`.

## Citation

If you use this code, please cite the paper above.

## License

[MIT](LICENSE)
