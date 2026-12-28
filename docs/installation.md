# Installation

irrephon needs Python 3.11 or newer. pip installs its three dependencies: [NumPy](https://numpy.org) 2.4 or newer, [spglib](https://spglib.readthedocs.io) 2.7 or newer and [seekpath](https://seekpath.readthedocs.io) 2.2 or newer. irrephon itself is written in Python, so you need no compiler.

## Install with pip

Use a separate environment, so that irrephon and its dependencies do not change your other Python programs:

```bash
python -m venv phonons
source phonons/bin/activate
python -m pip install irrephon
```

On Windows, activate the environment with `phonons\Scripts\activate`. A conda environment works too. Create it with `conda create -n phonons python=3.13`, activate it with `conda activate phonons`, and run the same `pip` command.

To move to a newer version later:

```bash
python -m pip install --upgrade irrephon
```

This manual has two versions, which you select in the menu at the lower right. `stable` describes the last release, which the commands above install. `latest` describes the development version on GitHub, in which some modules have other names. Install that version with

```bash
python -m pip install "irrephon @ git+https://github.com/ai4mater/irrephon"
```

## Check the installation

This example counts the independent cubic force constants of $\mathrm{NaCl}$ in a 16-atom supercell:

```python
import numpy as np
from irrephon import Crystal, OrderMesh

fcc = 2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
nacl = Crystal(fcc, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], masses=[22.99, 35.45])
print(OrderMesh(nacl, 2 * np.eye(3, dtype=int), order=3).count)
```

```text
33
```

Continue with the [tutorial](tutorial.md).

## Install a force calculator

irrephon does not calculate forces itself. The tutorial uses a simple spring model, so you can follow it without other software. For real materials you need one of these:

- VASP, LAMMPS or Quantum ESPRESSO. irrephon writes their input and reads their results, see [calculations with these programs](ORDER.md#calculations-with-vasp-lammps-or-quantum-espresso). It does not include pseudopotentials or interatomic potentials.
- Any other DFT code, machine-learning potential or force field that you can call from Python, see [force measurements](ORDER.md#force-measurements).

## Install from source

Use the source code to change irrephon or to try changes that are not released yet:

```bash
git clone https://github.com/ai4mater/irrephon.git
cd irrephon
python -m pip install -e ".[test]"
python -m pytest
```

The last command runs the tests, which take several minutes. Tests that compare with phonopy or spgrep are skipped if those are missing. To include them, install the other codes with pip 25.1 or newer:

```bash
python -m pip install --group compare
```

To build this manual, run the following commands and open `docs/_build/index.html`:

```bash
python -m pip install -e ".[docs]"
python -m sphinx -W -b html docs docs/_build
```
