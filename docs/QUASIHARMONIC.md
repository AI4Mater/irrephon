# Thermal expansion and elastic constants

This guide explains how to calculate the lattice parameters of a crystal, its elastic constants and its sound velocities at any temperature and stress.

**Before you start.** You need a relaxed crystal and a way to calculate stresses or energies and phonons of strained cells. [Strain and thermal expansion](theory/5-strain.md) explains the theory on a chain.

**In short.** `design_strains` lists the strained cells. `fit_strain_energy` turns their stresses into the elastic energy. `Quasiharmonic` adds the phonons of a few strained cells, and its method `state` returns the equilibrium at one temperature and stress.

## How it works

The method is the generalized quasiharmonic approximation of M. A. Mathis, A. Khanolkar, L. Fu and coworkers, [Phys. Rev. B **106**, 014314 (2022)](https://doi.org/10.1103/PhysRevB.106.014314). A strain $\varepsilon$ changes the lattice $A$ to $(1+\varepsilon)A$, where $\varepsilon$ is a symmetric $3\times3$ matrix. The free energy per cell is

$$
F(T,\varepsilon)=V(\varepsilon)+\frac{1}{N_q}\sum_{qj}\left[\frac{h f_{qj}(\varepsilon)}{2}+k_BT\ln\left(1-e^{-h f_{qj}(\varepsilon)/k_BT}\right)\right].
$$

$V$ is the energy per primitive cell with the atoms at rest, and $h$ is Planck's constant. The phonons are harmonic in each strained cell, but their frequencies depend on the strain. Without stress the crystal has the strain at which $F$ is smallest.

**Symmetry reduces the work.** A strain and its image under an operation of the point group have the same energy and the same free energy. Expanded in powers of the strain, both functions therefore contain only polynomials that the point group leaves unchanged. A cubic crystal with all rotations and mirrors of the cube, such as rocksalt, has $1$, $3$, $6$ and $11$ independent ones at orders $1$ to $4$. Without symmetry there would be $6$, $21$, $56$ and $126$. `design_strains` looks for a small set of strains that determines them all. A calculated stress has six components and an energy is one number, so stresses need fewer cells. For all orders up to four, such a cubic crystal needs $13$ cells with stresses and $45$ with energies.

## Example

The example is a tetragonal crystal with one atom per cell and Morse bonds. The function `bonds` gives the energy, the stress and the phonons of a strained cell. In a real calculation these numbers come from your force calculator.

```python
import numpy as np
from irrephon import Crystal, HarmonicModel
from irrephon.harmonic.dynamical import Pair

crystal = Crystal(np.diag([3.0, 3.0, 3.6]), ["X"], [[0, 0, 0]], [20.0])
# cell of the neighbour and depth of the bond in eV
half = [([1, 0, 0], 0.8), ([0, 1, 0], 0.8), ([0, 0, 1], 0.5), ([1, 1, 0], 0.5), ([1, -1, 0], 0.5)]
half += [([1, 0, 1], 0.35), ([-1, 0, 1], 0.35), ([0, 1, 1], 0.35), ([0, -1, 1], 0.35)]
cells = np.array([s * np.array(c) for c, _ in half for s in (1, -1)])
depth = np.repeat([d for _, d in half], 2)
rest = np.linalg.norm(cells @ crystal.lattice.T, axis=1)


def bonds(strain, alpha=1.6):
    lattice = (np.eye(3) + strain) @ crystal.lattice
    r = cells @ lattice.T
    length = np.linalg.norm(r, axis=1)
    e = np.exp(-alpha * (length - rest))
    first = 2 * alpha * depth * (1 - e) * e
    second = 2 * alpha**2 * depth * e * (2 * e - 1)
    stress = np.einsum("i,ia,ib->ab", first / length, r, r) / 2 / np.linalg.det(lattice)
    along = np.einsum("ia,ib->iab", r, r) / length[:, None, None] ** 2
    phi = -second[:, None, None] * along - (first / length)[:, None, None] * (np.eye(3) - along)
    pairs = [Pair(0, 0, c, p) for c, p in zip(cells, phi)] + [Pair(0, 0, np.zeros(3, int), -phi.sum(axis=0))]
    strained = Crystal(lattice, crystal.species, crystal.frac, crystal.masses)
    return 160.2176634 * stress, HarmonicModel(strained, pairs)
```

The first step is the elastic energy, here to fourth order.

```python
from irrephon import design_strains, fit_strain_energy

strains = design_strains(crystal, order=4, amplitudes=(0.01, 0.02))
energy = fit_strain_energy(crystal, strains, stresses=[bonds(e)[0] for e in strains])
print(len(strains), "strained cells, relative misfit below 1e-3:", energy.residual < 1e-3)
print("static elastic constants in GPa")
print(energy.elastic_constants().round(1) + 0.0)
```

```text
25 strained cells, relative misfit below 1e-3: True
static elastic constants in GPa
[[361.6 113.9  94.1   0.    0.    0. ]
 [113.9 361.6  94.1   0.    0.    0. ]
 [ 94.1  94.1 435.2   0.    0.    0. ]
 [  0.    0.    0.   94.1   0.    0. ]
 [  0.    0.    0.    0.   94.1   0. ]
 [  0.    0.    0.    0.    0.  113.9]]
```

The misfit measures the terms above fourth order. It decreases rapidly with the amplitude. Order four needs at least two amplitudes.

The second step is the phonons. Their free energy is one number for each cell, so this design uses `source="energy"`. `Quasiharmonic` fits it to second order in the strain by default, and to fourth order if you pass a [`StrainExpansion`](#expansion-of-the-force-constants-in-the-strain) instead of a list of models.

```python
from irrephon import Quasiharmonic

cells_for_phonons = design_strains(crystal, order=2, amplitudes=(0.01,), source="energy")
phonons = [bonds(e)[1] for e in cells_for_phonons]
qha = Quasiharmonic(crystal, energy, phonons, mesh=(6, 6, 6))
print(len(phonons), "cells with phonons")
for t in (0, 100, 300, 600):
    s = qha.state(t)
    along_a, along_c = np.diag(s.lattice)[[0, 2]]
    print(f"{t:3d} K  a {along_a:.4f} Å  c {along_c:.4f} Å  expansion {s.expansion[0, 0] * 1e6:5.2f} {s.expansion[2, 2] * 1e6:5.2f} per 10^6 K")
```

```text
13 cells with phonons
  0 K  a 3.0059 Å  c 3.6067 Å  expansion  0.00  0.00 per 10^6 K
100 K  a 3.0059 Å  c 3.6068 Å  expansion  0.55  0.89 per 10^6 K
300 K  a 3.0074 Å  c 3.6091 Å  expansion  4.06  4.92 per 10^6 K
600 K  a 3.0120 Å  c 3.6155 Å  expansion  5.66  6.47 per 10^6 K
```

The lattice is larger than the $3\ \mathrm{Å}$ and $3.6\ \mathrm{Å}$ at rest even at $0\ \mathrm{K}$. This is the effect of zero-point motion. The two axes expand by different amounts, which no function of the volume alone can describe.

The same object gives the elastic constants at a temperature and pressure.

```python
s = qha.state(300, pressure=2.0)
print("strain", np.diag(s.strain).round(4))
print("C11, C33 isothermal", s.isothermal[[0, 2], [0, 2]].round(1), "adiabatic", s.adiabatic[[0, 2], [0, 2]].round(1))
speeds, polarizations = s.sound_velocities([0, 0, 1])
print("sound along c in m/s", speeds.round(-1))
```

```text
strain [-0.0012 -0.0012 -0.0005]
C11, C33 isothermal [372.2 446.6] adiabatic [373.9 449.2]
sound along c in m/s [ 9710.  9710. 20860.]
```

A sound wave is too fast for heat to flow, so its speed follows from the adiabatic constants. They are the default of `sound_velocities`.

## Expansion of the force constants in the strain

The list of phonons above gives the free energy at any strain, but the phonons only in the $13$ calculated cells. `StrainExpansion` expands the force constants themselves in the strain,

$$
\Phi_q(\varepsilon)=\Phi_q+\sum_i\frac{\partial\Phi_q}{\partial\varepsilon_i}\varepsilon_i+\frac12\sum_{ij}\frac{\partial^2\Phi_q}{\partial\varepsilon_i\,\partial\varepsilon_j}\varepsilon_i\varepsilon_j+\dots
$$

In symmetry-adapted displacements and strains, these coefficients are the irreducible derivatives of the paper. A rotated strain gives rotated force constants, so each calculated cell also provides the force constants of all equivalent strains. The design for this fit is `source="phonons"`. It needs as many cells as the free energy does, $7$ for a cubic crystal at second order and $13$ for this tetragonal one.

```python
from irrephon import StrainExpansion

few = design_strains(crystal, order=2, amplitudes=(0.01,), source="phonons")
expansion = StrainExpansion(crystal, [bonds(e)[1] for e in few], mesh=4 * np.eye(3, dtype=int))
print(len(few), "cells with phonons")

strain = np.array([[0.004, 0.001, 0.0], [0.001, -0.002, 0.003], [0.0, 0.003, 0.005]])
q = [0.5, 0.25, 0.0]
print("expansion ", expansion.at(strain).frequencies(q).round(3), "THz")
print("calculated", bonds(strain)[1].frequencies(q).round(3), "THz")
```

```text
13 cells with phonons
expansion  [11.993 14.131 17.767] THz
calculated [11.993 14.132 17.768] THz
```

This strain breaks all rotations and mirrors of the crystal, and it was not among the calculated cells. The method `derivative` returns the strain derivatives of $\Phi_q$. `Quasiharmonic` accepts the expansion in place of the list of models.

```python
s = Quasiharmonic(crystal, energy, expansion, mesh=(6, 6, 6)).state(300)
print(f"300 K  a {s.lattice[0, 0]:.4f} Å  c {s.lattice[2, 2]:.4f} Å")
```

```text
300 K  a 3.0074 Å  c 3.6091 Å
```

Here `mesh` is the supercell of the harmonic calculations. Both routes give the same lattice, and their elastic constants differ by less than half a percent at $600\ \mathrm{K}$. If you only need thermal expansion and elastic constants, the list of models is enough. `at` does not check whether a strain lies inside the sampled range, whose size is `expansion.extent`. `expansion.residual` is the misfit relative to the change of the force constants with strain.

## Interactions between phonons

At high temperature the interactions between the phonons also change the free energy. Their leading contribution $F_{\rm anh}(T,\varepsilon)$ comes from cubic and quartic force constants, see [chapter 6](theory/6-interactions-transport.md#anharmonic-free-energy). `Quasiharmonic` adds it to $F(T,\varepsilon)$ if you calculate it in a few strained cells.

For each cell, fit the cubic and quartic force constants as for any other crystal, and pass them to [`anharmonic_properties`](SELF_ENERGY.md#free-energy-entropy-and-heat-capacity). In the following function, `fit(strain)` stands for your own fits. It returns the `HarmonicModel` of the strained cell and its `OrderInterpolator` of third and fourth order.

```python
from irrephon import SelfEnergy, anharmonic_properties


def with_interactions(fit, temperatures):
    results = []
    for strain in design_strains(crystal, order=2, amplitudes=(0.01,), source="energy"):
        model, cubic, quartic = fit(strain)
        engine = SelfEnergy(cubic, model, [8, 8, 8])
        results.append(anharmonic_properties(engine, temperatures, quartic=quartic))
    return Quasiharmonic(crystal, energy, phonons, mesh=(6, 6, 6), anharmonic=results)
```

The object is used as before, for example `with_interactions(fit, [0, 100, 300, 600]).state(300)`. All results of `state` then contain the interactions: lattice, thermal expansion, entropy, heat capacities and elastic constants.

* **Temperatures.** `state` accepts the temperatures of the anharmonic results only. Choose them before you calculate the results.
* **Number of cells.** The anharmonic part has its own polynomial in the strain, of the order `anharmonic_order`, by default $2$. It is a small correction, so it can use fewer and other cells than the phonons. For the thermal expansion alone, use `symmetric=True`. A cubic crystal then needs three volumes. With `anharmonic_order=1` the part contributes a stress that depends on temperature, but no curvature to the elastic constants.
* **Atoms that can move.** The tadpole term contains the energy that the crystal gains when the atoms move from the minimum of $V$ to that of $F$ at a fixed cell, to leading order.

## Crystals with unstable phonons

Some crystals are stable only because of the thermal motion of the atoms. Their harmonic phonons are unstable, and the sum over harmonic modes does not exist. [Self-consistent phonons](THERMAL_PHONONS.md) and the [corrected](THERMAL_PHONONS.md#corrected-free-energy) or [sampled](THERMAL_PHONONS.md#sampled-free-energy) free energy still give $F$ at a fixed cell. Calculate it in several strained cells and at several temperatures, and put one `VibrationalFreeEnergy` for each cell in place of the phonons.

In the following function, `phonons(cell, t)` returns self-consistent phonons of a strained cell and `potential(strain)` the energy function of its supercell. Both stand for your own calculations.

```python
from irrephon import VibrationalFreeEnergy, corrected_free_energy
from irrephon.anharmonic.elastic import deformed_crystal


def from_free_energies(phonons, potential, temperatures, supercell, mesh):
    tables = []
    for strain in design_strains(crystal, order=2, amplitudes=(0.02,), source="energy"):
        cell = deformed_crystal(crystal, strain)
        seed = 1000 * len(tables)  # independent samples for each strain and temperature
        found = [corrected_free_energy(phonons(cell, t), potential(strain), supercell, mesh, t, seed=seed + i)
                 for i, t in enumerate(temperatures)]
        values, errors = [x.free_energy for x in found], [x.error for x in found]
        reference = phonons(cell, temperatures[-1])
        tables.append(VibrationalFreeEnergy(cell, temperatures, values, reference, mesh, errors=errors))
    return Quasiharmonic(crystal, energy, tables)
```

The object is used as before, for example `from_free_energies(phonons, potential, [300, 400, 500, 600], [2, 2, 2], [8, 8, 8]).state(450)`.

* **What to put in.** The free energies are per primitive cell, relative to the atoms at rest in the *same* strained cell. This is what the functions above return. The energy of the atoms at rest enters once, through `energy`.
* **Which free energy.** The expansion is a small derivative and needs an accurate $F$. In a test crystal with double wells of $16$ and $27\ \mathrm{meV}$, the free energy of self-consistent phonons alone is $22\ \mathrm{meV}$ too high at $400\ \mathrm{K}$, and the expansion at $350\ \mathrm{K}$ is wrong by more than a factor of six. With the correction from $6000$ samples the strain agrees with the exact one to about $2\times10^{-4}$, and the expansion at $500\ \mathrm{K}$ within $15\,\%$. The correction is classical, which changes the expansion at $350\ \mathrm{K}$ by up to $2\times10^{-6}\ \mathrm{K}^{-1}$ there. Use [sampling with several beads](THERMAL_PHONONS.md#sampled-free-energy) at low temperature.
* **Temperatures.** `state` accepts any temperature within the tables. A table describes the difference from the free energy of the reference phonons by a polynomial in $T$, by default of second degree, and `residual` is its misfit. The entropy and the heat capacity are derivatives of this function, so errors of $F$ matter more for them, most of all at the two ends of the table. Repeat the fit with another `degree` or without the last temperature to see how much they change. Use at least four temperatures, spread over a few hundred kelvin. Below about $50\ \mathrm{K}$ a crystal with several wells can have a free energy that no low polynomial describes.
* **Errors.** `q.resampled(seed)` repeats the calculation with random errors added to every free energy. The scatter of the results of about 30 copies is the standard error of the lattice, the expansion or an elastic constant. It contains the statistical errors, provided that they are independent, and not the misfit of the polynomials. Cells with a larger error have less weight in the fit of the strain.
* **Size of the strain.** An error $\sigma$ of the free energy gives an error of about $\sigma/\varepsilon$ in the stress and $\sigma/\varepsilon^2$ in the elastic constants. Sampled free energies therefore need larger strains than harmonic ones, about $0.02$ to $0.03$.
* **Same settings.** Use the same supercell, mesh and number of beads for every strain, so that their errors cancel.
* **Atoms that can move.** Sampling lets the atoms move to new mean positions in the strained cell. For self-consistent phonons, relax the positions in each cell first.

## Choice of the strained cells

* **Only thermal expansion.** Pass `symmetric=True` to `design_strains`, `fit_strain_energy` and `Quasiharmonic`. The strains then keep the full symmetry of the crystal, and a cubic crystal needs just a few volumes. Elastic constants need the lower symmetry.
* **Large strain.** A polynomial describes the sampled strains and is unreliable beyond them. `state` warns if the equilibrium leaves the sampled range. Add cells with larger amplitudes, and raise the order if the residual grows.
* **Phonons from force constants.** If you have cubic and quartic force constants, `StrainedPhonons(response, t)` takes the place of a `HarmonicModel` at the strain $t$ along the strain of a [`StrainResponse`](GRUNEISEN.md) or [`HigherStrainResponse`](HIGHER_STRAIN.md). The first gives frequencies to first order in the strain only, which leaves out part of the temperature dependence of the elastic constants.
* **Atoms that can move.** In many crystals a strain also shifts the atoms inside the cell. Relax them in every strained cell, and calculate the phonons at the relaxed positions. The atoms are then in equilibrium for $V$ and not for $F$, a common approximation at low and moderate temperature. The [interactions](#interactions-between-phonons) correct it.
* **Polar crystals.** Give each strained cell a `HarmonicModel` with its own Born charges and dielectric tensor.

All strained lattices must be $(1+\varepsilon)A$ with a symmetric $\varepsilon$, without an extra rotation. The code reads $\varepsilon$ from the lattice and refuses a rotated one.

## Input files

```python
from irrephon import read_elastic, write_elastic_inputs
```

`write_elastic_inputs(crystal, "elastic")` writes one folder with a POSCAR for each strained cell. For VASP add INCAR, KPOINTS and POTCAR and relax the atoms at fixed lattice, `ISIF = 2`. Inputs for LAMMPS and Quantum ESPRESSO, chosen with `code` and `template` as in [`write_order_inputs`](ORDER.md#calculations-with-vasp-lammps-or-quantum-espresso), relax the atoms themselves. For Quantum ESPRESSO set a tight `forc_conv_thr` in the template. Use the same cutoff energy and the same k-point divisions in every cell. Stresses need a high cutoff energy, since a fixed cutoff energy gives each cell a different set of plane waves. `read_elastic("elastic")` returns the fitted elastic energy. It checks that each result belongs to its cell, that the electronic loop converged and that the relaxation of the atoms did not stop early. A VASP calculation without relaxation passes this check, so make sure that the atoms are relaxed. For LAMMPS the largest accepted force is $10^{-3}\ \mathrm{eV/Å}$.

For the phonons, build each strained cell, plan its harmonic calculation with `design_order` and write it with `write_order_inputs`, as for any other crystal. See [harmonic models](HARMONIC.md).

## Conventions

* Stress is the true (Cauchy) stress in $\mathrm{GPa}$, positive under tension. A pressure $P$ is the stress $-P\,\mathbf 1$.
* `expansion` is the tensor $\alpha$ of the current cell. The relative change of a length along the unit vector $n$ is $n^T\alpha n$ per kelvin, and the trace is the volume coefficient.
* `isothermal` and `adiabatic` are second derivatives of the energy with respect to the Lagrangian strain from the current cell, divided by its volume. Under stress they differ from the coefficients between stress and strain, which `stiffness` returns. The order of the six indices is $xx, yy, zz, yz, xz, xy$.
* `heat_capacity` is taken at fixed strain and `heat_capacity_stress` at fixed stress. Both are per primitive cell.

## Limits

Without `anharmonic` the phonons are harmonic at each strain. With it, the [interactions](#interactions-between-phonons) enter in the leading order of perturbation theory. Crystals in which they are strong, or with unstable modes, need [tables of free energies](#crystals-with-unstable-phonons). With a list of phonons the method needs real frequencies in every strained cell. It stops if any frequency, with imaginary ones counted as negative, is below $-$`cutoff`. Exactly three modes at $\Gamma$, the translations, and none elsewhere may lie at or below `cutoff`.

`python -m benchmarks.reproduce_quasiharmonic` starts from the derivatives of $\mathrm{ThO_2}$ printed in the paper and calculates the lattice parameter and the adiabatic elastic constants at $0$ and $300\ \mathrm{K}$. For three density functionals the lattice parameters agree with the printed ones within $0.001\ \mathrm{Å}$ and the elastic constants within $1\ \mathrm{GPa}$.
