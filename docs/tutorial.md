# Tutorial

This tutorial calculates phonons, Grüneisen parameters, linewidths and the thermal conductivity of a crystal from forces. The forces come from a spring model, so you need no other software and can check the results against the known energy.

**Before you start.** [Install irrephon](installation.md) and open a fresh Python session or notebook. Run the blocks in order and compare with the printed output. Each step links to the theory behind it. If words such as *irreducible derivative* or *supercell* are new to you, read [the method on a chain](theory/0-chain.md) first. It does the same calculation for a chain.

## 1. A crystal and its forces

The model has the structure of silicon. Morse springs connect first and second neighbours. They are at rest in the equilibrium structure, and they are anharmonic. The parameters are chosen for illustration and are not fitted to silicon.

```python
import numpy as np
from irrephon import Crystal
from irrephon.symmetry.supercell import cells_in_supercell

a = 5.43  # cubic lattice constant in Å


def silicon(scale=1.0):
    fcc = a / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    return Crystal(scale * fcc, ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]], [28.085] * 2)


crystal = silicon()
# rest length (Å), depth (eV), inverse range (1/Å)
shells = [(a * np.sqrt(3) / 4, 1.6, 1.4), (a / np.sqrt(2), 0.25, 1.2)]
bonds = []
for i in range(2):
    for j in range(2):
        for cell in np.ndindex(5, 5, 5):
            cell = np.array(cell) - 2
            bond = crystal.lattice @ (cell + crystal.frac[j] - crystal.frac[i])
            distance = np.linalg.norm(bond)
            bonds += [(i, j, cell, *s) for s in shells if abs(distance - s[0]) < 0.01]
print(len(bonds), "bond ends per cell")
```

```text
32 bond ends per cell
```

**Check the count.** Each atom has four first and twelve second neighbours, so two atoms give 32 bond ends. Every bond appears twice, once for the force on each of its atoms.

A Morse spring with the well depth $D$ and the inverse range $\alpha$, stretched by $\delta$, has the energy

$$
D\,(1-z)^2,\qquad z=e^{-\alpha\delta}.
$$

Its derivative with respect to the bond length is $2D\alpha\,(1-z)\,z$. This is `pull` below. For a stretched bond $z<1$, and atom $i$ is pulled towards its neighbour. At the rest length $z=1$ and the force vanishes.

irrephon obtains forces from a function `forces(S, u)`. `S` is the supercell matrix and `u` holds Cartesian displacements in $\mathrm{Å}$ with the shape (cells, atoms, 3). The cells follow the order of `cells_in_supercell(S)`. The function returns forces in $\mathrm{eV}/\mathrm{Å}$ with the same shape.

A bond can cross the boundary of the supercell. The dictionary `index` then finds the stored copy of its far end.

```python
def forces(S, u, crystal=crystal):
    cells = cells_in_supercell(S)
    n = len(cells)
    fold = np.rint(n * np.linalg.inv(S)).astype(int)
    index = {tuple(fold @ c % n): k for k, c in enumerate(cells)}
    result = np.zeros_like(u)
    for i, j, cell, rest, depth, alpha in bonds:
        partner = [index[tuple(fold @ (c + cell) % n)] for c in cells]
        bond = crystal.lattice @ (cell + crystal.frac[j] - crystal.frac[i])
        vector = bond + u[partner, j] - u[:, i]
        length = np.linalg.norm(vector, axis=1)
        decay = np.exp(-alpha * (length - rest))
        pull = 2 * depth * alpha * (1 - decay) * decay
        result[:, i] += (pull / length)[:, None] * vector
    return result


print(np.abs(forces(np.eye(3, dtype=int), np.zeros((1, 2, 3)))).max() < 1e-12)
```

```text
True
```

## 2. Count the unknowns

Theory: [symmetry](theory/2-symmetry.md).

For a given mesh of wavevectors, symmetry determines the number of independent force constants, the irreducible derivatives.

```python
from irrephon import OrderMesh, symmetry_report

mesh = 3 * np.eye(3, dtype=int)
for order in (2, 3):
    model = OrderMesh(crystal, mesh, order)
    print("order", order, ":", len(model.orbits), "orbits,", model.count, "derivatives")
print("at Γ:", [(d, m) for _, d, m in symmetry_report(crystal, [0, 0, 0])["irreps"]])
```

```text
order 2 : 4 orbits, 20 derivatives
order 3 : 14 orbits, 561 derivatives
at Γ: [(3, 1), (3, 1)]
```

A $3\times3\times3$ supercell has 54 atoms and $162^3=4.25\times10^6$ cubic force constants. Symmetry reduces them to 561 irreducible derivatives. An **orbit** is a set of wavevector tuples that symmetry relates to one another. The last line lists (dimension, multiplicity) of the irreps at $\Gamma$.

## 3. Harmonic force constants

Theory: [measurement](theory/3-measurement.md) and [phonons](theory/1-lattice-dynamics.md#harmonic-phonons).

Harmonic force constants are the derivatives of order 2. `design_order` chooses displacement patterns in the smallest supercells that hold their wavevectors. `measure` calls the force function for each pattern with both signs, takes the central difference and fits the derivatives.

```python
from irrephon import HarmonicModel, design_order

model = OrderMesh(crystal, mesh, 2)
plan = design_order(model, "HS-BID")
print("cells and patterns:", [(m.cell.shape[0], len(m.directions)) for m in plan.measurements])

h = 0.01  # Å
fit = plan.measure(forces, [h], select=False)
harmonic = HarmonicModel(crystal, model.pairs(fit.coefficients))
print("relative residual below 0.1%:", fit.relative_residual < 1e-3)
for name, q in {"Γ": [0, 0, 0], "X": [0.5, 0.5, 0], "L": [0.5, 0, 0]}.items():
    print(name, abs(harmonic.frequencies(q)).round(2))
```

```text
cells and patterns: [(3, 1), (3, 1), (3, 1)]
relative residual below 0.1%: True
Γ [ 0.    0.    0.   12.06 12.06 12.06]
X [ 5.01  5.01 11.09 11.09 13.06 13.06]
L [ 3.54  3.54  9.3  12.57 12.57 12.62]
```

Three patterns determine all harmonic derivatives. $X$ and $L$ are not on the $3\times3\times3$ mesh, so their values are interpolated. The springs reach only second neighbours and fit in the supercell. The interpolation can therefore be compared with a direct calculation in a $2\times2\times2$ supercell, whose mesh contains $X$.

```python
small = 2 * np.eye(3, dtype=int)
other = OrderMesh(crystal, small, 2)
fit = design_order(other, "HS-BID").measure(forces, [h], select=False)
direct = HarmonicModel(crystal, other.pairs(fit.coefficients))
print(np.abs(direct.frequencies([0.5, 0.5, 0]) - harmonic.frequencies([0.5, 0.5, 0])).max() < 0.01)
```

```text
True
```

## 4. Density of states

Theory: [reading a dispersion plot](theory/1-lattice-dynamics.md#reading-a-dispersion-plot).

The harmonic force constants give the frequencies at any wavevector. A sum over a dense mesh gives the density of states.

```python
from irrephon import density_of_states

dos = density_of_states(crystal, harmonic, [12, 12, 12], points=200)
width = dos.frequencies[1] - dos.frequencies[0]
print("states per cell:", round(float(dos.total.sum() * width), 6))
print("highest frequency:", round(float(dos.mesh_frequencies.max()), 1), "THz")
```

```text
states per cell: 6.0
highest frequency: 13.5 THz
```

The integral equals the number of branches, $3n_a=6$.

## 5. Cubic force constants

Theory: [finite differences](theory/3-measurement.md#finite-differences).

Cubic force constants are second derivatives of the forces. The two functions are the same as before. A finite difference has an error proportional to the square of the amplitude. With four amplitudes `measure` extrapolates the result to zero amplitude.

```python
from irrephon import OrderInterpolator, design_order

cubic_model = OrderMesh(crystal, mesh, 3)
cubic_plan = design_order(cubic_model, "HS-BID")
cubic_fit = cubic_plan.measure(forces, steps=[0.010, 0.015, 0.020, 0.025])
print(cubic_plan.pattern_count, "patterns,", cubic_fit.evaluations, "force calculations")
print("condition number:", round(float(cubic_plan.condition)))
print("relative residual below 1e-5:", cubic_fit.relative_residual < 1e-5)
cubic = OrderInterpolator(cubic_model, cubic_fit.coefficients)
```

```text
20 patterns, 167 force calculations
condition number: 122
relative residual below 1e-5: True
```

The condition number is the largest factor by which the fit can amplify relative errors of the forces, here about 120. With DFT forces, reduce it with `extra_patterns` and `trials`, and pass the force error as `force_atol` to see the effect on the coefficients.

## 6. Grüneisen parameters, checked independently

Theory: [strain](theory/5-strain.md#strain).

The cubic force constants determine how the frequencies change with volume.

```python
from irrephon import StrainResponse

response = StrainResponse(cubic, harmonic)
q = [0.5, 0.5, 0]
predicted = response.modes(q).gamma
print(predicted.round(2))
```

```text
[0.35 0.35 1.65 1.65 1.6  1.6 ]
```

The same quantity follows without cubic force constants from the harmonic frequencies of slightly compressed and expanded crystals. This comparison needs small errors, so we use two amplitudes per pattern and extrapolate to zero amplitude. With the single amplitude of section 3 the first value would be wrong by $0.013$.

```python
def frequencies_at(log_volume):
    strained = silicon(np.exp(log_volume / 3))
    model = OrderMesh(strained, mesh, 2)
    fit = design_order(model, "HS-BID").measure(lambda s, u: forces(s, u, strained), [h, 2 * h], select=False)
    return HarmonicModel(strained, model.pairs(fit.coefficients)).frequencies(q)


step = 0.005
direct = -(np.log(frequencies_at(step)) - np.log(frequencies_at(-step))) / (2 * step)
print("largest difference below 0.01:", np.abs(direct - predicted).max() < 0.01)
```

```text
largest difference below 0.01: True
```

The two routes agree. With DFT forces the same comparison tests supercell size and displacement amplitudes together.

## 7. Linewidths

Theory: [three-phonon collisions](theory/6-interactions-transport.md#three-phonon-collisions).

The cubic terms give phonons a finite lifetime, and hence a linewidth. The third argument of `SelfEnergy` is the integration mesh.

```python
from irrephon import SelfEnergy

engine = SelfEnergy(cubic, harmonic, [7, 7, 7])
for T in (100, 300, 600):
    print(T, "K, full widths in THz:", engine.linewidth([0.3, 0.3, 0], T).fwhm.round(3))
```

```text
100 K, full widths in THz: [0.001 0.001 0.014 0.008 0.021 0.021]
300 K, full widths in THz: [0.008 0.008 0.042 0.017 0.045 0.045]
600 K, full widths in THz: [0.019 0.019 0.085 0.033 0.085 0.085]
```

The widths grow with temperature, in proportion to $T$ at the upper end. The mesh is much too coarse for a real study. Refine it until the result converges.

## 8. Thermal conductivity

Theory: [thermal conductivity](theory/6-interactions-transport.md#thermal-conductivity).

`Transport` solves the Boltzmann equation for phonons, in the relaxation-time approximation (RTA) and in full:

```python
from irrephon import Transport

transport = Transport(SelfEnergy(cubic, harmonic, [5, 5, 5]), symmetry=True)
result = transport.solve(300, lbte=True)
print("RTA ", result.rta.diagonal().round(1), "W/(m K)")
print("full", result.kappa.diagonal().round(1), "W/(m K)")
```

```text
RTA  [55.2 55.2 55.2] W/(m K)
full [62.5 62.5 62.5] W/(m K)
```

The full solution is larger than the RTA value here, because normal processes redistribute the crystal momentum of the phonons without destroying it. The cubic symmetry of the crystal makes the three diagonal elements equal.

## 9. Forces from a simulation program

To calculate a real material, replace the function `forces` by files that a simulation program reads and writes.

| Step | In this tutorial | With files |
|---|---|---|
| Any order | `plan.measure(forces, steps)` | [`write_order_inputs`](ORDER.md#calculations-with-vasp-lammps-or-quantum-espresso), then `fit_order_manifest` |
| Strain | `frequencies_at` | [`write_strain_inputs`](GRUNEISEN.md), then `read_strain` |
| Polar crystal | none | VASP run with `LEPSILON`, then `irrephon.io.vasp.read_dielectric` |

The writers create one folder per displaced structure. For VASP you add `INCAR`, `KPOINTS` and `POTCAR`. For LAMMPS and Quantum ESPRESSO you pass a template and get complete inputs. Run the program in every folder and pass the directory to the reader. The readers check that every calculation finished with the right lattice and positions.

Before trusting a result, check these points:

- The residual forces of the undisplaced structure are small.
- The $k$-point *density* is the same in all supercells.
- The force noise is small enough for your displacement step $h$. An order-$N$ energy derivative estimated from forces amplifies the noise by a factor proportional to $1/h^{N-1}$.
- The prediction for a displacement left out of the fit agrees with the measured forces to the accuracy you need.
- The frequencies, widths and conductivity are stable when the force-constant mesh and the integration mesh grow.

**Next.** The recipe [Phonons with VASP](recipes.md#phonons-with-vasp) applies these steps to your own crystal. The [theory](theory/index.md) explains why they work.
