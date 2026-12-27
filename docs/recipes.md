# Recipes

Each recipe solves one task from beginning to end. Copy it and replace the stand-in with your own data. The recipes run in order as printed. The [conventions](conventions.md) explain the transposes and phases.

## Start from a phonopy calculation

The package does not depend on phonopy. This recipe and the next one do, so install it first with `python -m pip install phonopy`.

You have a finished phonopy calculation and want to use its force constants here. With your own files, call `phonon = phonopy.load("phonopy_params.yaml", is_nac=False)` and skip the next block.

To keep this page self-contained, we let phonopy build a small rocksalt calculation whose forces come from springs:

```python
import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

a = 5.66
fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
cell = PhonopyAtoms(
    symbols=["Na"] * 4 + ["Cl"] * 4,
    cell=a * np.eye(3),
    scaled_positions=np.vstack([fcc, fcc + [0.5, 0, 0]]),
)
phonon = Phonopy(cell, supercell_matrix=np.diag([2, 2, 2]), primitive_matrix="F")
phonon.generate_displacements(distance=0.01)


def spring_forces(displacement):
    """Forces of springs to first and second neighbours, in place of a DFT calculation."""
    positions, lattice = phonon.supercell.positions, phonon.supercell.cell
    bonds = positions[None] - positions[:, None]
    bonds -= np.rint(bonds @ np.linalg.inv(lattice)) @ lattice  # shortest image
    lengths = np.linalg.norm(bonds, axis=2)
    forces = np.zeros_like(positions)
    for length, stiffness in ((a / 2, 1.5), (a / np.sqrt(2), 0.3)):
        i, j = np.where(abs(lengths - length) < 0.01)
        n = bonds[i, j] / length
        stretch = np.sum((displacement[j] - displacement[i]) * n, axis=1)
        np.add.at(forces, i, stiffness * stretch[:, None] * n)
    return forces


rest = phonon.supercell.positions
phonon.forces = [spring_forces(s.positions - rest) for s in phonon.supercells_with_displacements]
phonon.produce_force_constants()
```

The conversion has three steps: transpose the lattice, take the matrices at the wavevectors that fit into the supercell, and turn them into springs between atoms.

```python
from irrephon import Crystal, HarmonicModel
from irrephon.harmonic.interpolate import mesh_points, pairs_from_mesh

primitive = phonon.primitive
crystal = Crystal(primitive.cell.T, primitive.symbols, primitive.scaled_positions, primitive.masses)
supercell = np.rint(np.linalg.solve(crystal.lattice, phonon.supercell.cell.T)).astype(int)


def phonopy_dynamical(q):
    """Phonopy's dynamical matrix with the phase moved from the atoms to the cells."""
    phonon.dynamical_matrix.run(q)
    phase = np.repeat(np.exp(2j * np.pi * crystal.frac @ q), 3)
    return phase[:, None] * phonon.dynamical_matrix.dynamical_matrix * phase.conj()


root = np.sqrt(np.repeat(crystal.masses, 3))
points = mesh_points(supercell)
blocks = [root[:, None] * phonopy_dynamical(q) * root for q in points]
model = HarmonicModel(crystal, pairs_from_mesh(crystal, supercell, blocks, points))
print(len(points), "wavevectors")
print(model.frequencies([0.13, 0.21, 0.34]).round(3))
```

```text
32 wavevectors
[2.308 3.542 5.063 6.522 7.286 7.646]
```

`model` now works with every function of the [API](api.md#force-constants-and-phonons) that takes a harmonic model.

* **Polar crystals.** Load the force constants with `is_nac=False` as shown. Then add the charges: `HarmonicModel.from_full(crystal, pairs, supercell, born, dielectric)`, where `pairs` is the result of `pairs_from_mesh`. See [Polar crystals](theory/4-interpolation-strain.md#polar-crystals).
* **Broken symmetry.** Some functions refuse force constants that lack the symmetry of the crystal. Average them with `symmetrize_force_constants` from `irrephon.harmonic.realspace`.

## Compare with phonopy

Compare in this order. Each step tests more than the one before.

1. **Frequencies** at a wavevector *between* the mesh points. At the mesh points even a wrong interpolation agrees.
2. **Dynamical matrices**, after the phase is moved.
3. **Eigenvectors**, as projectors. For a degenerate set only the projector on the whole set has a meaning.

```python
q = np.array([0.13, 0.21, 0.34])
phonon.run_qpoints([q])
print("frequencies agree:", np.allclose(model.frequencies(q), phonon.qpoints.frequencies[0], atol=1e-5))
print("matrices agree:", np.allclose(model.dynamical(q), phonopy_dynamical(q), atol=1e-7))

x = np.array([0.5, 0.5, 0])  # the two lowest modes are degenerate here
ours = np.linalg.eigh(model.dynamical(x))[1][:, :2]
theirs = np.linalg.eigh(phonopy_dynamical(x))[1][:, :2]
print("projectors agree:", np.allclose(ours @ ours.conj().T, theirs @ theirs.conj().T, atol=1e-6))
```

```text
frequencies agree: True
matrices agree: True
projectors agree: True
```

If the frequencies differ at every wavevector, check the transpose of the lattice first. If they differ only for a polar crystal near $\Gamma$, compare the treatment of the [electric field](HARMONIC.md#usage).

## Compare irreps with spgrep

[spgrep](https://spglib.github.io/spgrep/) constructs all irreps of a little group from its operations alone. irrephon goes the other way and finds only those that occur in the displacements. The comparison tests whether both lists agree. It is ready to run in a copy of the repository and covers all 230 space groups:

```bash
pip install spgrep
python -m benchmarks.check_spgrep
```

To test your own crystal, call `compare(crystal, q)` from `benchmarks.check_spgrep`. It returns two things: a list with the dimension and the number of copies of every irrep, and the largest difference between the projectors of both programs. A projector fixes the displacements that belong to an irrep, so this checks more than the counts. Disagreement raises an error.

**What the test does not cover.** Both sides use the symmetry operations and the displacement matrices of irrephon. An error in those would not show up here. They are tested separately, for example by checking that the [dynamical matrix](theory/2-symmetry.md) commutes with them.

## Check nonsymmorphic crystals in real space

In crystals with screw axes or glide planes, some operations move an atom into another cell. A wave then picks up an extra phase, and a mistake in it can stay hidden if every check uses the same phases. This benchmark uses none of them. It is ready to run in a copy of the repository:

```bash
python -m benchmarks.check_nonsymmorphic
```

It has two parts:

* **Counting.** The number of irreducible derivatives is found a second time from the way the symmetry operations permute the atoms of a supercell. This is done for all 157 nonsymmorphic space groups, in a $2\times2\times2$ supercell and for orders two to four.
* **Measuring.** Eleven crystals, among them hexagonal magnesium, tellurium in both hands, $\alpha$-uranium, rutile and pyrite, are given springs with cubic and angular terms. irrephon obtains the derivatives from the forces. The frequencies must agree with those of the full supercell matrix. For nine of the crystals, the third-order derivatives must also predict the forces of random displacements that were not used in the fit.

## Find what an unstable mode leads to

A calculated branch has a negative frequency. Which structure does the crystal want to adopt? Our stand-in is a cubic perovskite with springs that make the tilts of the octahedra unstable:

```python
import numpy as np
from irrephon import HarmonicModel, distortions, mode_patterns
from irrephon.harmonic.dynamical import central_force_model
from irrephon.symmetry.structure import perovskite
from irrephon.harmonic.interpolate import mesh_points

a = 5.763
cubic = perovskite(a)
pairs = []
for bond, stiffness in ((a / 2, 10.0), (0.867 * a, 0.2), (1.118 * a, -0.05)):
    pairs += central_force_model(cubic, bond, stiffness)
soft = HarmonicModel(cubic, pairs)
```

**Step 1. Find all unstable wavevectors.** The most unstable point is often at the zone boundary. Look at every point of your mesh:

```python
for q in mesh_points(np.diag([2, 2, 2])):
    lowest = soft.frequencies(q)[0]
    if lowest < -0.01:
        print(q, lowest.round(2))
```

```text
[0.  0.5 0.5] -0.34
[0.5 0.  0.5] -0.34
[0.5 0.5 0. ] -0.34
[0.5 0.5 0.5] -0.34
```

These are $R$ and the three arms of $M$.

**Step 2. List the candidates.** Here we follow the mode at $R$:

```python
R = np.array([0.5, 0.5, 0.5])
for d in distortions(cubic, [(R, mode_patterns(cubic, soft, R))]):
    print(d.number, d.symbol, "free amplitudes:", d.dimension, "atoms:", d.structure(0.05).n_atoms)
```

```text
140 I4/mcm free amplitudes: 1 atoms: 10
167 R-3c free amplitudes: 1 atoms: 10
74 Imma free amplitudes: 1 atoms: 10
15 C2/c free amplitudes: 2 atoms: 10
12 C2/m free amplitudes: 2 atoms: 10
2 P-1 free amplitudes: 3 atoms: 10
```

**Step 3. Relax each candidate.** `d.structure(0.05).write_poscar("POSCAR")` writes a starting structure in which the largest displacement is $0.05\ \mathrm{Å}$. Relax the positions and the cell with your electronic-structure code while it keeps the symmetry. Then compare the energies per formula unit.

**Step 4. Check the winner.** Calculate its phonons. If a branch is still unstable, repeat the recipe from there. If the parent is unstable at several wavevectors, as here, try the modes together as well. With $M=(\frac12,\frac12,0)$ the list becomes `[(R, mode_patterns(cubic, soft, R)), (M, mode_patterns(cubic, soft, M))]`.

Symmetry gives the list, and the calculation chooses from it. [Freezing in a mode](theory/2-symmetry.md#freezing-in-a-mode) explains how the list is made.
