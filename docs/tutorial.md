# Tutorial: from forces to thermal conductivity

We will calculate forces in a crystal whose energy we know, then use only those forces and the crystal symmetry to recover its vibrations. We can then compare the frequencies predicted from cubic derivatives under strain with frequencies calculated directly in the strained crystal. The example uses a spring model and runs without electronic-structure software. With DFT you would supply calculated forces, check their numerical convergence and repeat the calculation on larger supercells before interpreting the results.

**Before you start.** From the repository root, install the package with `python -m pip install .` in a Python environment that meets the [installation requirements](../README.md). Open a fresh Python session or notebook in that environment. Run each block once, in order. The blocks marked as output show what to expect.

The code blocks run in order. Each step links to the theory behind it. If words such as *irreducible derivative* or *supercell* are new to you, read the [warm-up chapter](theory/0-chain.md) first. It does the same calculation on a chain, by hand.

## 1. A crystal and its forces

The model has the structure of silicon. Morse springs connect first and second neighbours. They are at rest in the equilibrium structure, and they are anharmonic. The parameters are invented, so the numbers below are **not** properties of silicon.

```python
import numpy as np
from irrephon import Crystal
from irrephon.supercell import cells_in_supercell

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

**Check the count.** Each atom has four first neighbours and twelve second neighbours. Two atoms give 32 directed bond ends. We visit each physical bond from both ends because each pass adds the force only to the atom at the starting end. An energy sum over the same list would need a factor of $\frac12$.

A Morse spring with the well depth $D$ and the inverse range $a$, stretched by $\delta$, has the energy $D(1-z)^2$ with $z=e^{-a\delta}$, measured from the minimum. Its derivative with respect to the bond length is $2Da\,(1-z)\,z$. This is `pull` below. A stretched bond has $z<1$, so it pulls atom $i$ towards its neighbour. At the rest length $z=1$ and the force vanishes.

The package asks for forces through a function `forces(S, u)`. `S` is the supercell matrix and `u` holds Cartesian displacements in $\mathrm{Å}$ with the shape (cells, atoms, 3). The cells follow the order of `cells_in_supercell(S)`. The function returns forces in $\mathrm{eV}/\mathrm{Å}$ with the same shape.

**Periodic neighbours.** A bond can cross the supercell boundary. The dictionary `index` finds the stored copy of its far end. In supercell coordinates, equivalent cells differ by integers. Multiplying by the cell count `n` makes the coordinates integers, and taking the remainder modulo `n` gives equivalent cells the same key. We wrap the index used to fetch a displacement while retaining the original bond vector for its direction and length.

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

Choose a mesh and ask how many numbers symmetry leaves.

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

A $3\times3\times3$ supercell has 54 atoms and $162^3=4.25\times10^6$ cubic force constants. Symmetry reduces them to a few hundred.

## 3. Harmonic force constants

Theory: [measurement](theory/3-measurement.md) and [phonons](theory/1-lattice-dynamics.md#harmonic-phonons).

`design_measurements` chooses displacement patterns, each in the smallest supercell that holds its wavevectors. The response is the central difference of the forces.

```python
from irrephon import HarmonicModel
from irrephon.joint import design_measurements

plan = design_measurements(crystal, mesh, "HS-BID")
print("cells per pattern:", [round(abs(np.linalg.det(p.supercell))) for p in plan.probes])

h = 0.01  # Å
responses = [
    (forces(p.supercell, h * p.pattern) - forces(p.supercell, -h * p.pattern)) / (2 * h)
    for p in plan.probes
]
fit = plan.fit(responses)
harmonic = HarmonicModel(crystal, plan.pairs(fit))
print("relative residual below 0.1%:", fit.relative_residual < 1e-3)
for name, q in {"Γ": [0, 0, 0], "X": [0.5, 0.5, 0], "L": [0.5, 0, 0]}.items():
    print(name, abs(harmonic.frequencies(q)).round(2))
```

```text
cells per pattern: [3, 3, 3]
relative residual below 0.1%: True
Γ [ 0.    0.    0.   12.06 12.06 12.06]
X [ 5.01  5.01 11.09 11.09 13.06 13.06]
L [ 3.54  3.54  9.3  12.57 12.57 12.62]
```

Three patterns determine all harmonic derivatives. $X$ and $L$ are not on the $3\times3\times3$ mesh, so their values are interpolated. The springs reach only second neighbours and fit in the supercell. The interpolation can therefore be compared with a direct calculation in a $2\times2\times2$ supercell, whose mesh contains $X$.

```python
small = 2 * np.eye(3, dtype=int)
other = design_measurements(crystal, small, "HS-BID")
responses = [
    (forces(p.supercell, h * p.pattern) - forces(p.supercell, -h * p.pattern)) / (2 * h)
    for p in other.probes
]
direct = HarmonicModel(crystal, other.pairs(other.fit(responses)))
print(np.abs(direct.frequencies([0.5, 0.5, 0]) - harmonic.frequencies([0.5, 0.5, 0])).max() < 0.01)
```

```text
True
```

## 4. Density of states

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

At third order the forces are differentiated twice. `design_order` plans the patterns and `measure` calls the force function at every displaced structure. Four amplitudes let it extrapolate the quadratic error tail to zero.

```python
from irrephon import CubicInterpolator, design_order

cubic_model = OrderMesh(crystal, mesh, 3)
cubic_plan = design_order(cubic_model, "HS-BID")
cubic_fit = cubic_plan.measure(forces, steps=[0.010, 0.015, 0.020, 0.025])
print(cubic_plan.pattern_count, "patterns,", cubic_fit.evaluations, "force calculations")
print("condition number:", round(float(cubic_plan.condition)))
print("relative residual below 1e-5:", cubic_fit.relative_residual < 1e-5)
cubic = CubicInterpolator(cubic_model, cubic_fit.coefficients)
```

```text
20 patterns, 167 force calculations
condition number: 122
relative residual below 1e-5: True
```

The condition number says that relative errors in the forces may be amplified by up to two orders of magnitude. The forces here are exact to rounding. With DFT forces, reduce it with `extra_patterns` and `trials`, and pass the force error as `force_atol` to see the effect on the coefficients.

## 6. Grüneisen parameters, checked independently

Theory: [strain](theory/4-interpolation-strain.md#strain).

The cubic tensor predicts how frequencies change with volume.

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

The model lets us compute the same quantity without any cubic force constants, from harmonic frequencies in slightly compressed and expanded crystals.

```python
def frequencies_at(log_volume):
    strained = silicon(np.exp(log_volume / 3))
    plan = design_measurements(strained, mesh, "HS-BID")
    responses = []
    for p in plan.probes:
        plus = forces(p.supercell, h * p.pattern, strained)
        minus = forces(p.supercell, -h * p.pattern, strained)
        responses.append((plus - minus) / (2 * h))
    return HarmonicModel(strained, plan.pairs(plan.fit(responses))).frequencies(q)


step = 0.005
direct = -(np.log(frequencies_at(step)) - np.log(frequencies_at(-step))) / (2 * step)
print("largest difference below 0.01:", np.abs(direct - predicted).max() < 0.01)
```

```text
largest difference below 0.01: True
```

The two routes agree. With DFT forces the same comparison tests supercell size and displacement amplitudes together.

## 7. Linewidths

Theory: [three-phonon collisions](theory/5-interactions-transport.md#three-phonon-collisions).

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

The widths grow with temperature, in proportion to $T$ at the upper end. The mesh is far too coarse for a real study. Repeat such a calculation on finer meshes until the result is stable.

## 8. Thermal conductivity

Theory: [thermal conductivity](theory/5-interactions-transport.md#thermal-conductivity).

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

The full solution of the Boltzmann equation is larger than the relaxation-time value here, because normal processes redistribute momentum instead of destroying it. The cubic symmetry of the crystal makes the three diagonal elements equal.

## Using VASP instead

Replace the function `forces` by files.

| Step | In this tutorial | With VASP |
|---|---|---|
| Harmonic | `plan.fit(responses)` | `irrephon.joint_io.write_joint_manifest`, then `fit_joint_manifest` |
| Cubic and higher | `plan.measure(forces, steps)` | [`write_order_inputs`](ORDER.md#static-vasp-workflow), then `fit_order_manifest` |
| Strain | `frequencies_at` | [`write_strain_inputs`](GRUNEISEN.md), then `read_strain` |
| Polar crystal | none | `LEPSILON` run, then `irrephon.strain_io.read_dielectric` |

The writers create one folder per displaced structure. You add `INCAR`, `KPOINTS` and `POTCAR`, run VASP and pass the folder to the reader. The readers check every `OUTCAR` for electronic convergence, the lattice and the positions.

Before trusting a result, check these points:

- The residual forces of the undisplaced structure are small.
- The $k$-point *density* is the same in all supercells.
- The force noise is small enough for your displacement step $h$. An order-$N$ energy derivative estimated from forces amplifies the noise by a factor proportional to $1/h^{N-1}$.
- The prediction for a displacement left out of the fit agrees with the measured forces to the accuracy you need.
- The frequencies, widths and conductivity are stable when the force-constant mesh and the integration mesh grow.
