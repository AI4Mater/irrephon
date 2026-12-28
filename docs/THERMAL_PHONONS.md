# Phonons at high temperature

This guide explains how to calculate phonons whose frequencies depend on temperature, also for crystals that are stable only at high temperature.

**Before you start.** You need harmonic force constants, and cubic or quartic ones depending on the method. [Chapter 6](theory/6-interactions-transport.md#self-consistent-phonons) explains the theory.

**In short.** Four functions return the phonons at a temperature as a `HarmonicModel`. You can use it for everything that a harmonic model can do: bands, irreps, linewidths and thermal conductivity.

| Function | Use it if | Needs |
|---|---|---|
| `shifted_phonons` | the interactions are weak | cubic and quartic force constants |
| `self_consistent_phonons` | harmonic modes are soft or unstable | quartic force constants |
| `thermal_phonons` | the vibrations are so large that fourth order is not enough | forces in a few displaced supercells, in addition |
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

## All orders of the potential

The quartic force constants are the end of a Taylor expansion. When atoms move far, higher orders matter. The self-consistent force constants of the complete potential are averages of its second derivatives over the thermal displacements. They have the same symmetry as harmonic force constants, so they consist of the same few [irreducible derivatives](theory/2-symmetry.md).

`thermal_phonons` determines these averages in two parts.

1. **Known part.** The irreducible derivatives up to fourth order give most of the average exactly.
2. **Remainder.** The function displaces supercells at random, with the thermal distribution, and subtracts the known forces. The averaged irreducible derivatives of the remainder follow from a fit.

The random error comes only from the remainder, so fewer supercells are needed. Each comes with its mirror image $-u$, which cancels odd orders.

```python
from irrephon import thermal_phonons

result = thermal_phonons(
    crystal, harmonic, forces, supercell, [6, 6, 6], 600, quartic=quartic, samples=8, rounds=3
)
print(len(result.forces), "force calculations")
print(f"optical mode {result.harmonic.frequencies([0, 0, 0])[3]:.2f} THz")
```

```text
24 force calculations
optical mode 2.68 THz
```

The fourth order alone gave $2.39\ \mathrm{THz}$. With $1200$ force calculations the result is $2.68\ \mathrm{THz}$. With $24$, twenty different sets of random displacements scatter by $0.1\ \mathrm{THz}$ around it.

`result.coefficients` are the averaged derivatives of the remainder and `result.errors` their standard errors. Add samples until the errors are small enough. The known part needs only one set of quartic force constants for all temperatures.

* **Rounds.** Each round samples the phonons found by the one before. Two or three rounds are usually enough. The final fit uses all samples.
* **Mesh.** The quartic part uses the wavevector mesh of the fifth argument, the remainder only the wavevectors of the supercell. Here the frequency is $3.19\ \mathrm{THz}$ on the $2\times2\times2$ mesh of the supercell and $2.68\ \mathrm{THz}$ on $6\times6\times6$. Quartic force constants therefore also reduce the error of a small supercell.
* **Errors of the force constants** in `quartic` and `cubic` are corrected by the samples at the wavevectors of the supercell. Less accurate force constants need more samples.
* **Without quartic force constants** the function samples the complete anharmonic part. In this example the scatter of $24$ calculations then grows from $0.04$ to $1.8\ \mathrm{THz}$ on the $2\times2\times2$ mesh. If harmonic modes are unstable, pass a stable `HarmonicModel` as `start`.
* **Supercell.** It must be the supercell of the quartic and cubic force constants.

To calculate the forces outside Python, get the displacements from `thermal_displacements(model, supercell, temperature, count)`.

## Comparison of the number of force calculations

The table shows the average error of the frequencies in a model of a zincblende crystal at $700\ \mathrm{K}$, whose bonds have terms up to sixth order. The supercell has $16$ atoms and the force constants $12$ irreducible derivatives. All methods fit the same thermal average.

| Force calculations at this temperature | 4 | 16 | 64 |
|---|---:|---:|---:|
| Random displacements, all forces fitted ($\mathrm{THz}$) | 0.22 | 0.11 | 0.05 |
| With mirror images ($\mathrm{THz}$) | 0.05 | 0.02 | 0.01 |
| With mirror images, only the remainder fitted ($\mathrm{THz}$) | 0.0013 | 0.0006 | 0.0004 |

The last row uses cubic and quartic force constants, which need $9$ and $70$ displacement patterns once. The advantage is therefore largest for several temperatures or high accuracy. It decreases if orders above the fourth are strong.

## Related methods

* **Irreducible derivatives of fourth order.** [Xiao and Marianetti](https://doi.org/10.1103/PhysRevB.107.094303) calculate self-consistent phonons of $\mathrm{CaF_2}$ from them, as `self_consistent_phonons` does. They add the bubble and the four-phonon linewidths afterwards and compare with classical molecular dynamics. Self-consistency improves the frequencies at $900\ \mathrm{K}$ clearly, and the optical linewidths need the four-phonon processes above $500\ \mathrm{K}$.
* **[SSCHA](https://arxiv.org/abs/2103.03973)** minimizes the same free energy with random displacements, and also relaxes the atomic positions and the cell. `thermal_phonons` has the same solution for fixed positions.
* **[TDEP](https://arxiv.org/abs/1303.1145)** fits effective force constants to forces, originally from molecular dynamics. These follow the true distribution of the atoms, which includes static effects of the cubic forces. The frequencies therefore differ from self-consistent ones, and the bubble must not be added in full. [Monacelli](https://doi.org/10.1103/8611-5k5v) compares both methods.
* **[hiPhive](https://arxiv.org/abs/1811.09267)** fits force constants of several orders or effective ones to forces.
* **[Special displacements](https://arxiv.org/abs/2212.10633)** replace the random average by a designed displacement in a large supercell.
