# Recipes

Each recipe solves one common task with code that you can copy and adapt. If you are new to irrephon, start with the [tutorial](tutorial.md), which explains every step.

The first group of recipes produces two objects, `crystal` and `model`, the harmonic phonons. The later recipes start from them. To try a later recipe without data of your own, run this spring model first. It has the structure of $\mathrm{CaF_2}$:

```python
import numpy as np
from irrephon import Crystal, HarmonicModel
from irrephon.harmonic.dynamical import central_force_model

a = 5.46  # cubic lattice constant in Å
fcc = a / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])  # primitive vectors in columns
sites = [[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]
crystal = Crystal(fcc, ["Ca", "F", "F"], sites, masses=[40.078, 18.998, 18.998])

pairs = []
for length, stiffness in ((0.44 * a, 4.0), (0.5 * a, 0.8), (0.71 * a, 0.1)):  # Å, eV/Å²
    pairs += central_force_model(crystal, length, stiffness)
# Born charges, one 3x3 matrix per atom
born = 2.36 * np.array([np.eye(3), -np.eye(3) / 2, -np.eye(3) / 2])
dielectric = 2.1 * np.eye(3)
model = HarmonicModel.from_full(crystal, pairs, 4 * np.eye(3, dtype=int), born, dielectric)
```

All printed numbers on this page come from simple model forces.

## Harmonic force constants

### Phonons with VASP

**Step 1. Write the structures.** `POSCAR` contains the relaxed primitive cell. If you have another cell, for example the conventional one, convert it first to the [standard primitive cell](conventions.md#standard-cell).

```python
from irrephon import Crystal, OrderMesh, design_order, write_order_inputs

crystal = Crystal.from_poscar("POSCAR", masses={"Ca": 40.078, "F": 18.998})
mesh = 4 * np.eye(3, dtype=int)  # phonons on a 4x4x4 mesh
plan = design_order(OrderMesh(crystal, mesh, 2), "HS-BID")
data = write_order_inputs(plan, "phonons", [0.01], holdout_seed=None)  # step in Å
atoms = [np.prod(m.cell.shape[:2]) for m in plan.measurements]
print(len(data["records"]), "calculations, at most", max(atoms), "atoms")
```

```text
18 calculations, at most 12 atoms
```

A conventional calculation uses the full supercell, here with 192 atoms. The method `"HS-BID"` uses the smallest supercell for each group of wavevectors instead.

**Step 2. Run VASP in every folder.** Order the potentials in `POTCAR` as the species in the POSCAR files. The supercells differ in shape, and `KSPACING` gives them all about the same density of $k$-points. Adapt the cutoff, the $k$-point density and the smearing to your material.

```bash
cat > INCAR <<EOF
PREC = Accurate
ENCUT = 520
EDIFF = 1E-8
ISMEAR = 0
SIGMA = 0.05
KSPACING = 0.2
LREAL = .FALSE.
LWAVE = .FALSE.
LCHARG = .FALSE.
EOF
for d in phonons/*/; do
    cp INCAR POTCAR "$d"
    (cd "$d" && mpirun vasp_std > vasp.out)
done
```

For an insulator with charged ions, also run the primitive cell in a folder `dielectric` with the additional line `LEPSILON = .TRUE.` This gives the Born charges and the dielectric tensor.

**Step 3. Read the forces.** This works in a new Python session, because the folder contains the plan.

```python
from irrephon import HarmonicModel, fit_order_manifest, read_order_plan
from irrephon.io.vasp import read_dielectric

plan = read_order_plan("phonons")
fit = fit_order_manifest(plan, "phonons", [0.01], holdout_seed=None, select=False).fit
crystal, mesh = plan.model.crystal, plan.model.mesh
pairs = plan.model.pairs(fit.coefficients)
born, dielectric = read_dielectric("dielectric/OUTCAR", crystal)
model = HarmonicModel.from_full(crystal, pairs, mesh, born, dielectric)
print(model.frequencies([0.5, 0.5, 0]).round(1))  # THz at X
```

```text
[ 4.8  4.8  9.2  9.4  9.4  9.7 11.9 14.  14. ]
```

For a metal or a nonpolar crystal leave out `read_dielectric` and use `model = HarmonicModel(crystal, pairs)`.

**Other programs.** `write_order_inputs` also writes inputs for [LAMMPS and Quantum ESPRESSO](ORDER.md#programs).

### Phonons with a machine-learning potential

Any calculator of the Atomic Simulation Environment (ASE) can supply the forces. Install it with `python -m pip install ase`. The example uses copper and the simple potential EMT that comes with ASE.

```python
from ase import Atoms
from ase.calculators.emt import EMT
from irrephon import Crystal, HarmonicModel, OrderMesh, design_order
from irrephon.symmetry.supercell import supercell_crystal

lattice = 3.59 / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])  # Å
copper = Crystal(lattice, ["Cu"], [[0, 0, 0]], [63.546])
calculator = EMT()  # put your potential here


def forces(S, u):
    """Forces in eV/Å for the displacements u in the supercell S."""
    cell = supercell_crystal(copper, S)
    positions = cell.cartesian + u.reshape(-1, 3)
    atoms = Atoms(cell.species, positions, cell=cell.lattice.T, pbc=True)
    atoms.calc = calculator
    return atoms.get_forces().reshape(u.shape)


mesh = OrderMesh(copper, 4 * np.eye(3, dtype=int), 2)
fit = design_order(mesh, "HS-BID").measure(forces, [0.01], select=False)
copper_model = HarmonicModel(copper, mesh.pairs(fit.coefficients))
print(copper_model.frequencies([0.5, 0.5, 0]).round(2))  # THz at X
```

```text
[5.53 5.53 8.14]
```

* **Your potential.** Replace `EMT()` by the ASE calculator of your potential. For the MACE foundation models, for example, it is `mace_mp(default_dtype="float64")` from `mace.calculators`.
* **Double precision.** Use it whenever the potential offers it. Rounding errors in single precision are divided by the step and grow with the order.
* **Relax first.** Use the lattice constant and the positions that minimize the energy of the *same* potential.
* **Higher orders.** The same function `forces` works for every order. The [tutorial](tutorial.md#5-cubic-force-constants) continues with cubic force constants and the thermal conductivity.

### Start from a phonopy calculation

This recipe converts the force constants of a finished phonopy calculation. It needs phonopy and a file `phonopy_params.yaml` with force constants or with displacements and forces.

```python
import phonopy
from irrephon import Crystal, HarmonicModel
from irrephon.harmonic.interpolate import mesh_points, pairs_from_mesh

phonon = phonopy.load("phonopy_params.yaml", is_nac=False)
primitive = phonon.primitive
crystal = Crystal(
    primitive.cell.T, primitive.symbols, primitive.scaled_positions, primitive.masses
)
supercell = np.rint(np.linalg.solve(crystal.lattice, phonon.supercell.cell.T)).astype(int)


def phonopy_dynamical(q):
    """Phonopy's dynamical matrix with the phase moved from the atoms to the cells."""
    phonon.dynamical_matrix.run(q)
    phase = np.repeat(np.exp(2j * np.pi * crystal.frac @ q), 3)
    return phase[:, None] * phonon.dynamical_matrix.dynamical_matrix * phase.conj()


root = np.sqrt(np.repeat(crystal.masses, 3))
points = mesh_points(supercell)
blocks = [root[:, None] * phonopy_dynamical(q) * root for q in points]
pairs = pairs_from_mesh(crystal, supercell, blocks, points)
model = HarmonicModel(crystal, pairs)
```

Compare the two programs at a wavevector *between* the points of the mesh. At the points themselves even a wrong interpolation agrees.

```python
q = np.array([0.13, 0.21, 0.34])
phonon.run_qpoints([q])
expected = phonon.qpoints.frequencies[0]
print("frequencies agree:", np.allclose(model.frequencies(q), expected, atol=1e-5))
print("matrices agree:", np.allclose(model.dynamical(q), phonopy_dynamical(q), atol=1e-7))
```

```text
frequencies agree: True
matrices agree: True
```

* **Polar crystals.** Keep `is_nac=False` as shown. Then use `HarmonicModel.from_full(crystal, pairs, supercell, born, dielectric)`.
* **Broken symmetry.** Some functions refuse force constants that lack the symmetry of the crystal. Average them with `symmetrize_force_constants` from `irrephon.harmonic.realspace`.
* **Eigenvectors.** They differ from phonopy's by [a phase on each atom](theory/1-lattice-dynamics.md#comparing-eigenvectors-with-phonopy).

## Phonon properties

### Plot bands and density of states

`band_structure` follows the standard path of [seekpath](https://seekpath.readthedocs.io) through the Brillouin zone. The colours distinguish the irreps, and a key above each segment names them.

```python
import matplotlib.pyplot as plt
from irrephon import band_structure, density_of_states, latex_symbol

figure, (left, right) = plt.subplots(1, 2, sharey=True, width_ratios=[4, 1], figsize=(9, 4))
colors = ["#257de0", "#f47230", "#00b894", "black"]
start, ticks, names = 0, [0], []
for segment in band_structure(crystal, model):
    irreps = sorted(set(segment.irreps))
    lines = {}
    for irrep, branch in zip(segment.irreps, segment.frequencies.T):
        lines[irrep], = left.plot(start + segment.distances, branch, color=colors[irreps.index(irrep)])
    # The key of this segment, centred above it.
    figure.legend([lines[irrep] for irrep in irreps], [latex_symbol(irrep) for irrep in irreps],
                  loc="lower center", bbox_to_anchor=(start + segment.distances[-1] / 2, 1),
                  bbox_transform=left.get_xaxis_transform(), frameon=False, handlelength=0.8)
    # Two names share a tick where the path jumps, for example U and K.
    first, last = map(latex_symbol, segment.names)
    if not names:
        names = [first]
    elif names[-1] != first:
        names[-1] += "|" + first
    names.append(last)
    start += segment.distances[-1]
    ticks.append(start)
    left.axvline(start, color="0.8", lw=0.8)
left.set(xlim=(0, start), ylabel="Frequency (THz)")
left.set_xticks(ticks, names)

dos = density_of_states(crystal, model, [16, 16, 16])
right.fill_betweenx(dos.frequencies, dos.total, color="0.85", label="total")
right.plot(dos.projected[0], dos.frequencies, color="0.1", label="Ca")
right.plot(dos.projected[1] + dos.projected[2], dos.frequencies, color="0.1", ls=":", label="F")
right.set(xlabel="States per THz")
right.legend()
figure.savefig("bands.svg", bbox_inches="tight")
```

![Bands coloured by irrep, and the density of states](_static/recipe_bands.svg)

*The result for the spring model. Every line of the Brillouin zone has its own irreps, so the colours start again after a vertical line. The pieces $XU$ and $K\Gamma$ both belong to the line $\Sigma$, and their names continue through $U|K$. Between $\Gamma$ and $X$, $\Delta_1$ and $\Delta_3$ are longitudinal, and $\Delta_5$ is transverse and twofold degenerate.*

The names follow Cracknell, Davies, Miller and Love (CDML), like those of the Bilbao Crystallographic Server. In the code they are plain text, for example `DT5` for $\Delta_5$ and `GM4-` for $\Gamma_4^-$. `latex_symbol` turns them into formulas. [Names of irreps](conventions.md#names-of-irreps) explains the details.

For another path, pass the reduced wavevectors of its corners, for example `band_structure(crystal, model, [[0, 0, 0], [0.5, 0.5, 0]])`. `band_path(crystal)` returns the names and coordinates of the standard points for your primitive cell.

### LO–TO splitting

In a polar crystal the frequencies at $\Gamma$ depend on the direction from which $q$ approaches zero. Pass this direction to see the longitudinal optical (LO) mode. The example prints the six optical frequencies in $\mathrm{THz}$:

```python
print("no field:      ", model.frequencies([0, 0, 0])[3:].round(1))
print("along [1, 1, 0]:", model.frequencies([0, 0, 0], q_direction=[1, 1, 0])[3:].round(1))
```

```text
no field:       [11.4 11.4 11.4 12.8 12.8 12.8]
along [1, 1, 0]: [11.4 11.4 11.4 12.8 12.8 17.6]
```

Without a direction the macroscopic field is zero, and the optical modes of a cubic crystal keep their threefold degeneracy. If the LO mode is missing in your own calculation, the model was made without Born charges. Use `HarmonicModel.from_full`, as in the recipe for VASP.

### Free energy and heat capacity

```python
from irrephon import thermal_properties

temperatures = [0, 100, 300, 600]  # K
thermal = thermal_properties(crystal, model, [16, 16, 16], temperatures)
for T, F, C in zip(temperatures, thermal.free_energy, thermal.heat_capacity):
    print(f"{T:4d} K   F = {F:6.3f} eV   C = {C * 96485.332:5.1f} J/(K mol)")
```

```text
   0 K   F =  0.176 eV   C =   0.0 J/(K mol)
 100 K   F =  0.172 eV   C =  22.2 J/(K mol)
 300 K   F =  0.098 eV   C =  61.0 J/(K mol)
 600 K   F = -0.163 eV   C =  70.9 J/(K mol)
```

All values belong to one primitive cell, here one formula unit, at fixed volume. The factor converts $\mathrm{eV}$ per cell to $\mathrm{J/mol}$. At high temperature $C$ approaches $3n_ak_B$ per cell, here $74.8\ \mathrm{J/(K\,mol)}$. The entropy is in `thermal.entropy` and the mean-square displacements are in `thermal.displacements`.

### Infrared and Raman active modes

```python
from irrephon import phonon_spectrum, symmetry_report

gamma = phonon_spectrum(crystal, pairs, [[0, 0, 0]])[0]
for label, count, infrared, raman in symmetry_report(crystal, [0, 0, 0])["optical_modes"]:
    same = np.array(gamma.irreps) == label
    found = gamma.frequencies[same & (gamma.frequencies > 0.1)]
    print(label, np.unique(found.round(1)), "THz, infrared:", infrared, "Raman:", raman)
```

```text
GM4- [12.8] THz, infrared: True Raman: False
GM5+ [11.4] THz, infrared: False Raman: True
```

These are the transverse frequencies, without the macroscopic field. For Mulliken names, here $T_{1u}$ and $T_{2g}$, pass `gamma_labels="Mulliken"` to both functions.

### Find the structure behind an unstable mode

A negative frequency in a converged dispersion means that the structure is unstable. This recipe finds the structures of lower symmetry that the mode leads to. The example is a cubic perovskite with springs that make the tilts of the octahedra unstable:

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

**Step 1. Find all unstable wavevectors.** The most unstable point is often at the zone boundary. Check every point of the mesh:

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
    atoms = d.structure(0.05).n_atoms
    print(d.number, d.symbol, "free amplitudes:", d.dimension, "atoms:", atoms)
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

**Step 4. Check the structure of lowest energy.** Calculate its phonons. If a branch is still unstable, repeat the recipe for this structure. If the original structure is unstable at several wavevectors, as here, combine the modes as well. With $M=(\frac12,\frac12,0)$ the list becomes `[(R, mode_patterns(cubic, soft, R)), (M, mode_patterns(cubic, soft, M))]`.

[Freezing in a mode](theory/2-symmetry.md#freezing-in-a-mode) explains how the list is made.

## Anharmonic properties

### Thermal conductivity and Grüneisen parameters

This recipe starts from the harmonic `model` and adds cubic force constants from VASP.

**Step 1. Write the structures.** Cubic force constants are second derivatives of the forces. Four steps allow an extrapolation to zero displacement.

```python
from irrephon import OrderMesh, design_order, write_order_inputs

steps = [0.02, 0.03, 0.04, 0.05]  # Å
plan = design_order(OrderMesh(crystal, 2 * np.eye(3, dtype=int), 3), "SS-BID")
data = write_order_inputs(plan, "cubic", steps, holdout_seed=None)
print(plan.rank, "irreducible derivatives,", len(data["records"]), "calculations")
```

```text
155 irreducible derivatives, 25 calculations
```

**Step 2. Run VASP in every folder**, as in [Phonons with VASP](#phonons-with-vasp).

**Step 3. Read the forces and calculate the conductivity.** Refine the integration mesh until the result no longer changes.

```python
from irrephon import OrderInterpolator, SelfEnergy, Transport
from irrephon import fit_order_manifest, read_order_plan

plan = read_order_plan("cubic")
result = fit_order_manifest(plan, "cubic", steps, holdout_seed=None)
cubic = OrderInterpolator(plan.model, result.fit.coefficients)
for n in (4, 5, 6):
    engine = SelfEnergy(cubic, model, [n, n, n])
    transport = Transport(engine, symmetry=True)
    print(n, transport.solve(300).rta[0, 0].round(1), "W/(m K)")
```

```text
4 15.9 W/(m K)
5 21.3 W/(m K)
6 21.3 W/(m K)
```

The last two values agree by accident: a mesh of $8\times8\times8$ gives $19.0$. Compare several larger meshes before you trust a value. The result is the relaxation-time approximation. For the full solution of the Boltzmann equation use `transport.solve(300, lbte=True).kappa`. Converge the supercell of the cubic force constants as well. The [guide](TRANSPORT.md) treats boundary scattering, four-phonon processes and sheets.

**Linewidths and Grüneisen parameters** come from the same cubic force constants:

```python
from irrephon import StrainResponse

q = [0.5, 0.5, 0]
print("full widths (THz):", engine.linewidth(q, 300).fwhm.round(3))
print("Grüneisen parameters:", StrainResponse(cubic, model).modes(q).gamma.round(1))
```

```text
full widths (THz): [0.036 0.036 0.031 0.064 0.064 0.102 0.021 0.093 0.093]
Grüneisen parameters: [-0.2 -0.2  1.4  1.3  1.3  1.1  1.5  1.7  1.7]
```

## Checks

### Choose the displacement

A small displacement amplifies the errors of the forces, and a large one adds higher-order terms. Several steps and an independent test show whether yours is suitable. The test, the **holdout**, is a displaced structure that does not enter the fit.

```python
from irrephon import OrderMesh, design_order, write_order_inputs

steps = [0.005, 0.01, 0.02, 0.04]  # Å
plan = design_order(OrderMesh(crystal, 2 * np.eye(3, dtype=int), 2), "HS-BID")
data = write_order_inputs(plan, "steps", steps)
```

Run VASP in every folder and compare. The forces of this example contain random errors of $10^{-4}\ \mathrm{eV}/\mathrm{Å}$:

```python
from irrephon import fit_order_manifest

for h in steps:
    result = fit_order_manifest(plan, "steps", steps, fit_steps=[h], select=False)
    print(h, "Å, error of the holdout:", f"{100 * result.holdout_relative:.2f}%")
```

```text
0.005 Å, error of the holdout: 0.33%
0.01 Å, error of the holdout: 0.18%
0.02 Å, error of the holdout: 0.10%
0.04 Å, error of the holdout: 0.26%
```

At the small steps the errors of the forces dominate, and at the large step the anharmonic terms do. Here $0.02\ \mathrm{Å}$ is best. For cubic force constants the errors are divided by the square of the step, so the best steps are larger. With four or more steps `fit_order_manifest` can also [extrapolate to zero displacement](ORDER.md#finite-differences-and-extrapolation).

### Choose the supercell

Compare the frequencies from two or more meshes at a wavevector that belongs to none of them:

```python
from irrephon import OrderMesh, design_order, write_order_inputs

for n in (2, 3, 4):
    plan = design_order(OrderMesh(crystal, n * np.eye(3, dtype=int), 2), "HS-BID")
    write_order_inputs(plan, f"mesh{n}", [0.01], holdout_seed=None)
```

After the VASP runs:

```python
from irrephon import HarmonicModel, fit_order_manifest, read_order_plan

q = [0.17, 0.23, 0.31]
for n in (2, 3, 4):
    plan = read_order_plan(f"mesh{n}")
    fit = fit_order_manifest(plan, f"mesh{n}", [0.01], holdout_seed=None, select=False).fit
    pairs = plan.model.pairs(fit.coefficients)
    trial = HarmonicModel.from_full(crystal, pairs, plan.model.mesh, born, dielectric)
    print(n, trial.frequencies(q)[:4].round(2))
```

```text
2 [ 2.5   2.64  4.76 10.19]
3 [ 2.39  3.1   5.91 10.43]
4 [ 2.61  2.83  5.58 10.28]
```

The values still change by $0.3\ \mathrm{THz}$ from the second mesh to the third, so this example needs a larger one. The residual of the fit does not reveal this, because the forces in a small supercell can be fitted perfectly. Look at the lowest branches in particular. They depend on a cancellation of large force constants.

### Remove imaginary frequencies near Γ

Small imaginary frequencies close to $\Gamma$ often have a numerical origin, while a large one, or one at the zone boundary, usually means that the structure is unstable. Try these steps in order:

1. **Forces.** Converge the electronic steps more tightly, increase the cutoff and relax the structure until the residual forces are far below those of the displaced structures.
2. **Supercell.** Use a larger mesh.
3. **Rotations.** In sheets and chains the lowest branch must be quadratic at $\Gamma$. Restore the conditions behind this with `enforce_invariance(crystal, pairs)`, and [compare the frequencies before and after](HARMONIC.md#rotational-invariance).

If the frequency stays imaginary, [find the structure behind the mode](#find-the-structure-behind-an-unstable-mode).

## Other tasks

The [guides](guides.md) cover what is missing here, among them [thermal expansion](QUASIHARMONIC.md), [frequency shifts](SELF_ENERGY.md#frequency-shifts), [neutron intensities](HARMONIC.md#neutron-intensities) and [four-phonon scattering](TRANSPORT.md#four-phonon-scattering).
