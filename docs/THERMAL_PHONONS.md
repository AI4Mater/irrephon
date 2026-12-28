# Phonons at high temperature

This guide explains how to calculate phonons whose frequencies depend on temperature, also for crystals that are stable only at high temperature.

**Before you start.** You need harmonic force constants, and a force calculator or cubic and quartic force constants, depending on the method. [Chapter 6](theory/6-interactions-transport.md#self-consistent-phonons) explains the theory.

**In short.** Four functions return the phonons at a temperature as a `HarmonicModel`. You can use it for everything that a harmonic model can do: bands, irreps, linewidths and thermal conductivity.

| Function | Use it if | Needs |
|---|---|---|
| `shifted_phonons` | the interactions are weak | cubic and quartic force constants |
| `self_consistent_phonons` | harmonic modes are soft or unstable | quartic force constants |
| `thermal_phonons` | you have no quartic force constants, or fourth order is not enough | forces in a few displaced supercells |
| `free_energy_curvature` | you want to know whether the structure is stable | cubic and quartic force constants |

## Example

The crystal has the structure of caesium chloride. Springs connect equal atoms. The bonds between A and B push the atoms away from the ideal positions, but terms of fourth and sixth order limit the displacement. The bonds also have a term of third order. In a real calculation `forces` is your force calculator.

```python
import numpy as np
from irrephon import Crystal, HarmonicModel, OrderInterpolator, OrderMesh, design_order
from irrephon.symmetry.supercell import cells_in_supercell

crystal = Crystal(3.2 * np.eye(3), ["A", "B"], [[0, 0, 0], [0.5, 0.5, 0.5]], [60.0, 30.0])


def forces(S, u):
    cells = cells_in_supercell(S)
    n = len(cells)
    fold = np.rint(n * np.linalg.inv(S)).astype(int)
    index = {tuple(fold @ c % n): k for k, c in enumerate(cells)}
    result = np.zeros_like(u)
    for shift in np.ndindex(2, 2, 2):  # the eight A atoms around each B atom
        axis = (2 * np.array(shift) - 1) / np.sqrt(3)
        far = [index[tuple(fold @ (c + shift) % n)] for c in cells]
        s = (u[far, 0] - u[:, 1]) @ axis
        pull = (-0.35 * s - 8 * s**2 / 2 + 60 * s**3 / 6 + 800 * s**5 / 120)[:, None] * axis
        result[:, 1] += pull
        result[far, 0] -= pull
    for shift in np.eye(3, dtype=int):  # springs between equal atoms
        far = [index[tuple(fold @ (c + shift) % n)] for c in cells]
        pull = (0.8 + 1.2 * shift) * (u[far] - u)
        result += pull
        result[far] -= pull
    return result


supercell = 2 * np.eye(3, dtype=int)


def fit(order, steps):
    model = OrderMesh(crystal, supercell, order)
    return model, design_order(model, "HS-BID").measure(forces, steps, select=False).coefficients


mesh2, x2 = fit(2, [0.005, 0.01])
harmonic = HarmonicModel(crystal, mesh2.pairs(x2))
cubic = OrderInterpolator(*fit(3, [0.01, 0.02]))
quartic = OrderInterpolator(*fit(4, [0.02, 0.04]))
print("optical modes at Γ", harmonic.frequencies([0, 0, 0])[:3].round(2), "THz")
```

```text
optical modes at Γ [-3.38 -3.38 -3.38] THz
```

The negative value marks an unstable mode. The harmonic crystal has no free energy and no lifetimes.

## Self-consistent phonons

At a temperature the atoms spread over a range of positions. The quartic forces, averaged over this range, act as additional springs. The springs in turn determine the range, so both are found together.

```python
from irrephon import self_consistent_phonons

for s in self_consistent_phonons(crystal, harmonic, quartic, [6, 6, 6], [600, 300, 100]):
    f = s.harmonic.frequencies([0, 0, 0])[3]
    print(f"{s.temperature:.0f} K  optical mode {f:.2f} THz  F = {s.free_energy:.3f} eV")
```

```text
600 K  optical mode 2.39 THz  F = -0.228 eV
300 K  optical mode 0.85 THz  F = -0.007 eV
100 K  optical mode 0.27 THz  F = 0.066 eV
```

The optical mode is real at every temperature and becomes softer on cooling. `s.harmonic` is the model at that temperature and `s.entropy` its entropy.

* **Stability.** Self-consistent frequencies are always positive, also where the crystal prefers a distorted structure. Use the [curvature of the free energy](#stability-of-the-structure) to test that.
* **Mesh.** The third argument is the mesh for the mean-square displacements. Increase it until the frequencies converge.
* **Several temperatures** are solved from the highest to the lowest, each starting from the previous solution.
* **Cubic forces** do not enter. Add their effect with `shifted_phonons`.
* **Atomic positions** stay fixed. The method therefore suits crystals in which symmetry fixes the positions.

## Stability of the structure

A structure is stable if its free energy rises whenever the average positions of the atoms are displaced. `free_energy_curvature` calculates the second derivative of the free energy for all such displacements. It returns a `HarmonicModel`, in which a negative frequency marks an instability.

```python
from irrephon import free_energy_curvature

mesh = [4, 4, 4]
temperatures = [600, 500, 400, 300]
for s in self_consistent_phonons(crystal, harmonic, quartic, mesh, temperatures):
    curvature = free_energy_curvature(s.harmonic, cubic, mesh, s.temperature, quartic=quartic)
    f = s.harmonic.frequencies([0, 0, 0])
    c = curvature.frequencies([0, 0, 0])
    optical = c[0] if c[0] < -0.02 else c[3]  # an unstable mode comes before the acoustic modes
    print(f"{s.temperature:.0f} K  self-consistent {f[3]:.2f} THz  curvature {optical:.2f} THz")
```

```text
600 K  self-consistent 2.46 THz  curvature 1.69 THz
500 K  self-consistent 2.08 THz  curvature 1.19 THz
400 K  self-consistent 1.64 THz  curvature 0.39 THz
300 K  self-consistent 1.18 THz  curvature -0.81 THz
```

The self-consistent frequency is positive at all four temperatures. The curvature changes sign between $400$ and $300\ \mathrm{K}$. Below this temperature the free energy falls when A and B move against each other, and the crystal distorts. The irrep of the unstable mode gives the [possible distorted structures](recipes.md).

![Self-consistent frequency and curvature of the free energy against temperature](_static/stability.svg)

*Optical mode at $\Gamma$ in the example. Values below zero are frequencies of unstable modes, which are imaginary.*

* **Use the same** mesh, temperature and quartic force constants as for the self-consistent phonons.
* **Other wavevectors.** Check all wavevectors of the mesh. An instability away from $\Gamma$ leads to a larger unit cell.
* **First-order transitions.** The curvature shows where the undistorted structure stops being a minimum of the free energy. A distorted structure can have the lower free energy already at a higher temperature. Compare the free energies of both structures to find out.
* **Without `quartic`** only the bubble is added, which can overestimate the instability.
* **Spectra.** The curvature describes slow displacements. For the frequencies in a spectrum use `shifted_phonons`.

## Shifted frequencies in linewidths and conductivity

`shifted_phonons` adds the bubble, the tadpole and the loop of [`SelfEnergy.shifts`](SELF_ENERGY.md#frequency-shifts) to the force constants. Linewidths and conductivity then use the shifted frequencies, eigenvectors and velocities.

```python
from irrephon import SelfEnergy, Transport, shifted_phonons


def conductivity(cubic, model, temperature, quartic=None):
    engine = SelfEnergy(cubic, model, [10, 10, 10])
    shifted = shifted_phonons(engine, temperature, epsilon=0.1, quartic=quartic)
    return Transport(SelfEnergy(cubic, shifted, [10, 10, 10]), symmetry=True).solve(temperature)
```

* **Weak interactions.** Start from the harmonic model and pass `quartic`.
* **Strong interactions.** Start from the model of `self_consistent_phonons` and leave out `quartic`. This model contains the loop already.
* **Broadening.** `epsilon` in $\mathrm{THz}$ has the same meaning as for [frequency shifts](SELF_ENERGY.md#frequency-shifts).

## Phonons from displaced supercells

Quartic force constants are often too expensive to calculate one by one. `thermal_phonons` does not need them. It displaces all atoms of a few supercells at once, by about as much as the thermal vibrations do, and calculates the forces. One least-squares fit then gives the [irreducible derivatives](theory/2-symmetry.md) of second, third and fourth order for all irreps together.

```python
from irrephon import thermal_phonons

result = thermal_phonons(crystal, harmonic, forces, supercell, [6, 6, 6], 600)
f = result.harmonic.frequencies([0, 0, 0])[3]
print(f"{len(result.forces)} force calculations, optical mode {f:.2f} THz")
```

```text
26 force calculations, optical mode 2.53 THz
```

The only input besides the forces is a harmonic model, which may have unstable modes. It sets the size of the first displacements. The function then repeats two steps.

1. **Fit.** The unknowns are the irreducible derivatives. Each supercell gives one equation per force component, here $48$, of which three follow from the others. With $755$ unknowns, $17$ supercells are the minimum. The default is $1.5$ times the minimum.
2. **Self-consistent phonons.** They follow from the fitted derivatives as above and set the size of the next displacements.

For this simple crystal the exact self-consistent frequency is known, $2.52\ \mathrm{THz}$. Twelve different sets of $26$ calculations scatter around it by $0.015\ \mathrm{THz}$. The quartic force constants above gave $2.39\ \mathrm{THz}$, because the bonds also have a term of sixth order. At thermal displacements the fitted derivatives contain its average effect.

`result.cubic` and `result.quartic` are the fitted force constants. Pass them with `result.harmonic` to `free_energy_curvature`, or to the linewidths and the conductivity above.

* **Number of calculations.** Increase `samples` until the frequencies converge, and change `seed` to see the scatter. `result.residual` is the part of the forces that the fit does not describe.
* **Large supercells** have many quartic derivatives. With `order=3` or `order=2` the fit needs fewer supercells, but the phonons scatter more.
* **Supercell and mesh.** The supercell limits the range of the force constants. The mesh for the mean-square displacements can be finer.
* **Relaxed structure.** The forces must vanish for zero displacement. Subtract the forces of the undisplaced supercell if they do not.

To calculate the forces outside Python, write the displacements to files and fit the forces later:

```python
from irrephon import thermal_displacements

u = thermal_displacements(harmonic, supercell, 600, 26)
f = np.array([forces(supercell, x) for x in u])  # your calculations
first = thermal_phonons(crystal, harmonic, None, supercell, [6, 6, 6], 600, data=(u, f))
```

Take `first.harmonic` for the next set of displacements, and pass both sets together as `data`.

### Why all orders are fitted together

Many codes fit step by step: first effective harmonic force constants, then cubic ones to the remaining forces, then quartic ones. The harmonic force constants from the first step are thermal averages, so soft modes get real frequencies directly.

In the joint fit the second-order term is the curvature of the potential near the ideal positions. For a soft mode it stays negative. The self-consistent phonons add the average of the quartic term, and the frequency becomes real.

Both ways lead to the same phonons if there are many calculations. With few, the first step of the other way treats cubic and quartic forces as random errors. The joint fit describes them. The table shows the optical mode of the example on the $2\times2\times2$ mesh, with the scatter between different random displacements.

| Force calculations | Step by step ($\mathrm{THz}$) | Joint fit ($\mathrm{THz}$) |
|---:|---:|---:|
| 26 | 2.89 ± 0.24 | 3.177 ± 0.006 |
| 51 | 2.96 ± 0.18 | 3.180 ± 0.003 |
| 150 | 3.11 ± 0.20 | 3.184 ± 0.004 |
| 400 | 3.18 ± 0.16 | 3.187 ± 0.003 |

## Related methods

* **Irreducible derivatives of fourth order.** [Xiao and Marianetti](https://doi.org/10.1103/PhysRevB.107.094303) calculate self-consistent phonons of $\mathrm{CaF_2}$ from them, as `self_consistent_phonons` does. They add the bubble and the four-phonon linewidths afterwards and compare with classical molecular dynamics. Self-consistency improves the frequencies at $900\ \mathrm{K}$ clearly, and the optical linewidths need the four-phonon processes above $500\ \mathrm{K}$.
* **[SSCHA](https://arxiv.org/abs/2103.03973)** minimizes the same free energy with random displacements, and also relaxes the atomic positions and the cell.
* **[TDEP](https://arxiv.org/abs/1303.1145)** fits effective force constants to forces, originally from molecular dynamics. These follow the true distribution of the atoms, which includes static effects of the cubic forces. The frequencies therefore differ from self-consistent ones, and the bubble must not be added in full. [Monacelli](https://doi.org/10.1103/8611-5k5v) compares both methods.
* **[hiPhive](https://arxiv.org/abs/1811.09267)** fits force constants of several orders or effective ones to forces.
* **[Special displacements](https://arxiv.org/abs/2212.10633)** replace the random average by a designed displacement in a large supercell.
