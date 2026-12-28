# Phonons at high temperature

This guide explains how to calculate phonons whose frequencies depend on temperature, also for crystals that are stable only at high temperature.

**Before you start.** You need harmonic force constants, and a force calculator or cubic and quartic force constants, depending on the method. [Chapter 6](theory/6-interactions-transport.md#self-consistent-phonons) explains the theory.

**In short.** Four functions return the phonons at a temperature as a `HarmonicModel`. You can use it for everything that a harmonic model can do: bands, irreps, linewidths and thermal conductivity.

| Function | Use it if | Needs |
|---|---|---|
| `shifted_phonons` | the interactions are weak | cubic and quartic force constants |
| `scph_from_force_constants` | harmonic modes are soft or unstable, and you have quartic force constants | quartic force constants |
| `scph_from_forces` | harmonic modes are soft or unstable, and you have no quartic force constants or need higher orders | forces in a few displaced supercells |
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

At a temperature the atoms spread over a range of positions. Each phonon therefore feels the curvature of the potential averaged over this range, the *mean field* of all forces. In a potential up to fourth order the average consists of the harmonic force constants and a contribution of the quartic ones, which act as additional springs. The cubic contribution averages to zero. The force constants in turn determine the range, so both are found together.

Two functions solve this problem. They differ in the source of the potential.

* `scph_from_force_constants` uses harmonic and quartic force constants that you have already.
* `scph_from_forces` uses the forces in supercells displaced as at the temperature of interest.

SCPH stands for self-consistent phonons.

### From force constants

```python
from irrephon import scph_from_force_constants

for s in scph_from_force_constants(crystal, harmonic, quartic, [6, 6, 6], [600, 300, 100]):
    f = s.harmonic.frequencies([0, 0, 0])[3]
    print(f"{s.temperature:.0f} K  optical mode {f:.2f} THz  F = {s.free_energy:.3f} eV")
```

```text
600 K  optical mode 2.39 THz  F = -0.228 eV
300 K  optical mode 0.85 THz  F = -0.007 eV
100 K  optical mode 0.27 THz  F = 0.066 eV
```

The optical mode is real at every temperature and becomes softer on cooling. `s.harmonic` is the model at that temperature and `s.entropy` its entropy.

* **Stability.** Self-consistent frequencies are positive at all wavevectors of the mesh, apart from the uniform translations at $\Gamma$, also where the crystal prefers a distorted structure. Use the [curvature of the free energy](#stability-of-the-structure) to test that.
* **Mesh.** The argument `mesh` is the grid of wavevectors for the mean-square displacements. Increase it until the frequencies converge.
* **Several temperatures** are solved from the highest to the lowest, each starting from the previous solution.
* **Cubic forces** have no average effect at fixed positions, but they shift the frequencies in a spectrum. Add this shift with `shifted_phonons`.
* **Atomic positions** stay fixed. The method therefore suits crystals in which symmetry fixes the positions.

### From forces

Quartic force constants are often too expensive to calculate one by one. `scph_from_forces` does not need them. It displaces all atoms of a few supercells at once, by about as much as the thermal vibrations do, and calculates the forces. One least-squares fit then gives the [irreducible derivatives](theory/2-symmetry.md) of second, third and fourth order for all irreps together.

```python
from irrephon import scph_from_forces

result = scph_from_forces(crystal, harmonic, forces, supercell, [6, 6, 6], 600)
f = result.harmonic.frequencies([0, 0, 0])[3]
print(f"{len(result.forces)} force calculations, optical mode {f:.2f} THz")
```

```text
26 force calculations, optical mode 2.53 THz
```

The only input besides the forces is a harmonic model, which may have unstable modes. It sets the size of the first displacements. The function then repeats two steps.

1. **Fit.** The unknowns are the irreducible derivatives. Each supercell gives one equation per force component, here $48$, of which three follow from the others. With $755$ unknowns, at least $17$ supercells are needed. Symmetry can make more equations dependent, so some crystals need a few more. The default is $1.5$ times this number. The function checks before the first force calculation that the displacements determine all unknowns.
2. **Self-consistent phonons.** They follow from the fitted derivatives as above and set the size of the next displacements.

For this simple crystal the exact self-consistent frequency is known, $2.52\ \mathrm{THz}$. Twelve different sets of $26$ calculations scatter around it by $0.015\ \mathrm{THz}$. The quartic force constants above gave $2.39\ \mathrm{THz}$, because the bonds also have a term of sixth order. At thermal displacements the fitted derivatives contain its average effect.

`result.cubic` and `result.quartic` are the fitted force constants. Pass them with `result.harmonic` to `free_energy_curvature`, or use them for [linewidths and the conductivity](#shifted-frequencies-in-linewidths-and-conductivity).

* **Number of calculations.** Increase `samples` until the frequencies converge, and change `seed` to see the scatter. `result.residual` is the part of the forces that the fit does not describe. `result.condition` tells how much the fit can amplify errors of the forces, and values above $10^4$ give a warning.
* **Large supercells** have many quartic derivatives. With `order=3` or `order=2` the fit needs fewer supercells, but the phonons scatter more.
* **Supercell and mesh.** The supercell limits the range of the force constants. The mesh for the mean-square displacements can be finer.
* **Relaxed structure.** The forces must vanish for zero displacement. Subtract the forces of the undisplaced supercell if they do not.

To calculate the forces outside Python, write the displacements to files and fit the forces later:

```python
from irrephon import thermal_displacements

u = thermal_displacements(harmonic, supercell, 600, 26)
f = np.array([forces(supercell, x) for x in u])  # your calculations
first = scph_from_forces(crystal, harmonic, None, supercell, [6, 6, 6], 600, data=(u, f))
```

Take `first.harmonic` for the next set of displacements, and pass both sets together as `data`.

#### Why all orders are fitted together

Many codes fit step by step: first effective harmonic force constants, then cubic ones to the remaining forces, then quartic ones. The harmonic force constants from the first step are thermal averages, so soft modes get real frequencies directly.

A single mode with displacement $u$ shows how the two ways are related. Its potential is a double well with $\Phi<0$ and $\Phi_4>0$:

$$V=\tfrac12\Phi u^2+\tfrac1{24}\Phi_4u^4,\qquad F=-\Phi u-\tfrac16\Phi_4u^3 .$$

**The joint fit** finds $\Phi$ and $\Phi_4$ separately. $\Phi$ is the curvature at the top of the barrier and stays negative. The self-consistent phonons then add the average of the quartic term:

$$\Phi^{\rm eff}=\Phi+\tfrac12\Phi_4\langle u^2\rangle .$$

$\Phi^{\rm eff}$ is positive if the vibrations are large enough. The cubic term does not enter, because its average is zero.

**The first step of the other way** describes the force by one spring, $F\approx-\Phi^{\rm eff}u$. For a Gaussian distribution $\langle u^4\rangle=3\langle u^2\rangle^2$, and the spring constant with the smallest mean square error is

$$\frac{-\langle uF\rangle}{\langle u^2\rangle}=\Phi+\frac{\Phi_4\langle u^4\rangle}{6\langle u^2\rangle}=\Phi+\tfrac12\Phi_4\langle u^2\rangle ,$$

the same as above. The spring leaves over the force $-\tfrac16\Phi_4\,(u^3-3\langle u^2\rangle u)$. The average of this force times $u$ is zero over many displacements. Over few it is not, and the spring constant gets a random error. In the joint fit this force is part of the model.

The table shows this for the soft optical mode of the example on the $2\times2\times2$ mesh. The joint fit gives an imaginary frequency from $\Phi$, about $-3.5\ \mathrm{THz}$. The last column is the frequency from $\Phi^{\rm eff}$. The numbers after ± are the scatter between eight sets of random displacements. The script [compare_force_fits.py](../benchmarks/compare_force_fits.py) produces the table.

| Force calculations | $\Phi^{\rm eff}$ step by step ($\mathrm{THz}$) | $\Phi^{\rm eff}$ after the joint fit ($\mathrm{THz}$) |
|---:|---:|---:|
| 26 | 2.89 ± 0.24 | 3.177 ± 0.006 |
| 51 | 2.96 ± 0.18 | 3.180 ± 0.003 |
| 150 | 3.11 ± 0.20 | 3.184 ± 0.004 |
| 400 | 3.18 ± 0.16 | 3.187 ± 0.003 |

This crystal is strongly anharmonic. In a weakly anharmonic crystal the difference is smaller.

The two ways agree exactly if the potential ends at fourth order and the displacements follow the distribution of the effective phonons. Terms of sixth order change the fitted $\Phi$ and $\Phi_4$ by amounts that depend on $\langle u^2\rangle$ of the displacements. The self-consistent phonons should then have the same $\langle u^2\rangle$. Use a supercell large enough for $\langle u^2\rangle$ to converge and displacements of the same temperature. The final fit uses the displacements of all rounds, also the first ones. To leave them out, call the function again with `result.harmonic` as the starting model.

## Stability of the structure

A structure is stable if its free energy rises whenever the average positions of the atoms are displaced. `free_energy_curvature` calculates the second derivative of the free energy for all such displacements. It returns a `HarmonicModel`, in which a negative frequency marks an instability.

```python
from irrephon import free_energy_curvature

mesh = [4, 4, 4]
temperatures = [600, 500, 400, 300]
for s in scph_from_force_constants(crystal, harmonic, quartic, mesh, temperatures):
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
* **Strong interactions.** Start from the model of `scph_from_force_constants` and leave out `quartic`. This model contains the loop already.
* **Broadening.** `epsilon` in $\mathrm{THz}$ has the same meaning as for [frequency shifts](SELF_ENERGY.md#frequency-shifts).

## Methods for self-consistent phonons

Many programs calculate phonons at a temperature. The names differ more than the theory. Two questions distinguish the methods. Terms such as loop and bubble are explained in [appendix A3](theory/diagrams.md).

**Where does the potential come from?**

* **A Taylor series.** Force constants up to fourth order are calculated once. The average over the vibrations is then a sum over wavevectors, without random numbers and without further force calculations. Terms above fourth order are missing.
* **Forces at thermal displacements.** The forces are calculated in supercells displaced as at the temperature of interest. All orders of the potential contribute on average, but each temperature needs its own displacements.

**Which distribution do the displacements follow?**

* **That of the effective phonons.** The displacements determine the force constants, and these determine the displacements. This is the self-consistent theory.
* **The true one,** from molecular dynamics. It contains the static effects of the cubic forces and, with classical nuclei, no zero-point motion.

| Method | Potential | Distribution | How the average is taken |
|---|---|---|---|
| [ALAMODE](https://doi.org/10.1103/PhysRevB.92.054301), mode SCPH | Taylor series | effective phonons | sum over wavevectors |
| [Xiao and Marianetti](https://doi.org/10.1103/PhysRevB.107.094303) | Taylor series in irreducible derivatives | effective phonons | sum over wavevectors |
| **`scph_from_force_constants`** | Taylor series in irreducible derivatives | effective phonons | sum over wavevectors |
| [SSCHA](https://arxiv.org/abs/2103.03973) | forces and energies | effective phonons | random displacements, reweighted while the free energy is minimized |
| [QSCAILD](https://doi.org/10.1016/j.cpc.2021.107945) | forces | effective phonons | random displacements, reweighted, least squares |
| [hiPhive](https://hiphive.materialsmodeling.org/advanced_topics/scph_from_force_constants.html), self-consistent module | forces | effective phonons | random displacements, fit repeated with mixing |
| [Stochastic TDEP](https://arxiv.org/abs/2412.17711) | forces | effective phonons | random displacements, least squares |
| [Special displacements](https://arxiv.org/abs/2212.10633) | force constants of the displaced supercell | effective phonons | one designed displacement |
| **`scph_from_forces`** | forces | effective phonons | random displacements, least squares in irreducible derivatives of second to fourth order |
| [TDEP](https://doi.org/10.1103/PhysRevB.87.104111) | forces | molecular dynamics | least squares |

**ALAMODE and SSCHA solve the same equation.** ALAMODE is described with the loop diagram and the Dyson equation, SSCHA with the minimum of a free energy. Both lead to

$$
\Phi^{\rm eff}=\Big\langle\frac{\partial^2V}{\partial u\,\partial u}\Big\rangle .
$$

If the potential ends at fourth order, the average is $\Phi+\frac12\Phi_4\langle uu\rangle$, and all methods in the table except TDEP with molecular dynamics converge to the same phonons for the same atomic positions, supercell and occupation of the modes. In a real crystal the terms above fourth order make the difference.

**Molecular dynamics answers a different question.** A harmonic fit to the true distribution gives the static response of the crystal, which includes the static bubble. The frequencies differ from self-consistent ones even for the same potential, and the bubble must not be added in full. [Monacelli](https://doi.org/10.1103/8611-5k5v) compares both.

**What the programs add.**

* **Bubble.** ALAMODE and SSCHA add it to the self-consistent phonons, for spectra and for the curvature of the free energy. In irrephon use `shifted_phonons` and `free_energy_curvature`.
* **Positions and cell.** SSCHA relaxes both at each temperature. ALAMODE does so [from the Taylor series](https://doi.org/10.1103/PhysRevB.106.224104), and QSCAILD adjusts the cell to a pressure. In irrephon the positions stay fixed during the calculation. The cell follows from the [free energy at several strains](QUASIHARMONIC.md#interactions-between-phonons).
* **Tests against dynamics.** Xiao and Marianetti compare self-consistent phonons of $\mathrm{CaF_2}$ with classical molecular dynamics. Self-consistency improves the frequencies at $900\ \mathrm{K}$ clearly, and the optical linewidths need four-phonon processes above $500\ \mathrm{K}$.

**Which one to choose.** With a Taylor series, further temperatures cost no force calculations, and the results have no statistical noise. It suits crystals in which fourth order is enough. Forces at thermal displacements suit strong anharmonicity, and large cells in which quartic force constants are too expensive.
