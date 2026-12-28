# Linewidths and frequency shifts

This guide explains how to calculate the linewidths, lifetimes and frequency shifts that phonons acquire through their interactions, and the corrections to the free energy, entropy and heat capacity.

**Before you start.** You need a harmonic model and a cubic fit, and a quartic fit for complete shifts and free energies. [Interactions and transport](theory/6-interactions-transport.md) explains the processes and derives the formulas.

**In short.** `SelfEnergy(cubic, pairs, mesh)` combines the force constants with an integration mesh. `linewidth(q, temperature).hwhm` is the half width at half maximum $\Gamma$ of each mode in $\mathrm{THz}$. The lifetime is $1/(4\pi\Gamma)$ in $\mathrm{ps}$. Refine the integration mesh until the result converges. When you compare with another code or an experiment, check first whether it gives half or [full widths](theory/6-interactions-transport.md#factors-of-two).

## Example

This example uses a spring model on the silicon lattice. Run it in a copy of the repository.

```python
from benchmarks.check_self_energy import engine

calc = engine([5, 5, 5])
q = [0.4, 0.2, 0]
widths = calc.linewidth(q, 300)
print(widths.frequencies, widths.fwhm, widths.lifetime_ps)
print(calc.linewidth(q, 300, sigma=0.35).hwhm)
shifts = calc.shifts(q, 300, epsilon=0.2)
print(shifts.bubble, shifts.tadpole)
```

For your own crystal, `calc = SelfEnergy(cubic, pairs, mesh)` takes a third-order `OrderInterpolator`, the harmonic force constants and three integers for the integration mesh. A list of temperatures, `calc.linewidth(q, [100, 200, 300])`, returns a list of results and calculates the interactions only once.

All frequencies, widths and shifts are cyclic, in $\mathrm{THz}$. Multiply them by $4.135667696$ to get $\mathrm{meV}$. Temperatures are in $\mathrm{K}$.

## Linewidths

| Attribute | Meaning |
|---|---|
| `hwhm` | Half width $\Gamma$, the sum of the next two |
| `decay` | Part from the decay into two phonons |
| `collision` | Part from the absorption of a thermal phonon |
| `fwhm` | Full width $2\Gamma$. Fu's thesis plots this one |
| `lifetime_ps` | $1/(4\pi\Gamma)$ in $\mathrm{ps}$, infinite if the width is zero |

The [formula of chapter 6](theory/6-interactions-transport.md#linewidth) contains delta functions for the conservation of energy. The code offers two ways to integrate them.

* **Linear tetrahedra** are the default. Every cell of the mesh is cut into six tetrahedra along its shortest diagonal, and the frequencies are linear inside each one ([Lehmann and Taut](https://doi.org/10.1002/pssb.2220540211), [Blöchl, Jepsen and Andersen](https://doi.org/10.1103/PhysRevB.49.16223)). The curvature correction of the second paper is not included. On a coarse mesh the result can depend slightly on the choice of the primitive vectors.
* **Gaussians** are used if you pass `sigma`, their standard deviation in $\mathrm{THz}$. Then check the convergence with respect to both the mesh and `sigma`.

Modes whose frequencies differ by less than $10^{-7}\ \mathrm{THz}$ count as degenerate, and their widths are averaged.

## Frequency shifts

`calc.shifts(q, temperature, epsilon=...)` returns the contributions `bubble`, `tadpole` and `loop` of [chapter 6](theory/6-interactions-transport.md#frequency-shift) and their sum `total`. They hold at a fixed cell and do not contain thermal expansion or changes of the macroscopic electric field.

* **`epsilon`** is the parameter $\epsilon$ in $P(x)=x/(x^2+\epsilon^2)$, in $\mathrm{THz}$. Decrease it together with the mesh spacing until the bubble converges.
* **The loop needs quartic force constants.** Pass `quartic=OrderInterpolator(model4, x4)`. Without them `loop` is `None`, and `total` raises an error. A pair `quartic=(model4, x4)` is also possible if $q$ and all points of the integration mesh lie on the mesh of the quartic fit.

## Free energy, entropy and heat capacity

`anharmonic_properties` returns the corrections that the interactions add to the [harmonic values](HARMONIC.md#free-energy-heat-capacity-and-displacements) at a fixed cell. [Chapter 6](theory/6-interactions-transport.md#anharmonic-free-energy) derives the formulas.

```python
from irrephon import SelfEnergy, anharmonic_properties, thermal_properties

temperatures = [0, 100, 300, 600]
harmonic = thermal_properties(crystal, model, [16, 16, 16], temperatures)
change = anharmonic_properties(SelfEnergy(cubic, model, [8, 8, 8]), temperatures, quartic=quartic)
print(harmonic.free_energy + change.free_energy)       # eV per primitive cell
print(harmonic.heat_capacity + change.heat_capacity)   # eV/K per primitive cell
```

Here `model` is a `HarmonicModel`, and `cubic` and `quartic` are an `OrderInterpolator` of third and fourth order.

| Attribute | Meaning |
|---|---|
| `bubble`, `tadpole` | Free energy from two cubic interactions |
| `loop` | Free energy from one quartic interaction |
| `free_energy` | Sum of the three |
| `energy`, `entropy`, `heat_capacity` | Corrections that follow from the sum |

* **Quartic force constants** are needed for the sums, because the loop is as large as the cubic terms and often has the opposite sign. Without `quartic` you get only `bubble` and `tadpole`.
* **Mesh.** The harmonic values and the corrections can use different meshes. Increase both until the results converge. No broadening is needed.
* **Symmetry.** The interactions are calculated at symmetry-distinct wavevectors only. The force constants must have the symmetry of the crystal, as for the [density of states](HARMONIC.md). `symmetry=False` uses all wavevectors.
* **Heat capacity.** The result is $C_V$ at the cell of the force constants. [Thermal expansion](QUASIHARMONIC.md) adds the difference $C_p-C_V$.
* **Thermal expansion.** The results of several strained cells can be passed to [`Quasiharmonic`](QUASIHARMONIC.md#interactions-between-phonons).

## Interpolation of the interactions

The force constants are interpolated with the `"weighted"` packing, which keeps permutation symmetry and the acoustic sum rule. `SelfEnergy(..., average=False)` uses the first atom as the anchor instead, as in Fu's paper. The [interpolation guide](ORDER_INTERPOLATION.md#choice-of-the-anchor) explains the difference. If the two results differ, the supercell of the force constants is too small.

## Polar crystals

Pass a [`HarmonicModel`](HARMONIC.md) with a nonanalytic correction in place of `pairs`. All frequencies and eigenvectors then include the dipole term.

At $\Gamma$ the longitudinal branch depends on the direction of approach. Select it in reduced coordinates with `linewidth(q, T, q_direction=[1, 1, 0])` or `shifts(..., q_direction=...)`. The direction sets the frequencies and eigenvectors of the external phonon in all contributions. At other wavevectors it is ignored. In the linewidth and the bubble, an internal phonon at $\Gamma$ uses the same direction. The internal phonons of the loop and the tadpole, and all phonons at $\Gamma$ in the free energy, use zero macroscopic field. The cubic force constants get no separate nonanalytic term.

## Differences from the thesis

`SelfEnergy` implements §§5.2–5.3 of [Fu's thesis](https://doi.org/10.7916/d8-wkbr-m336). Some formulas differ from the printed ones.

* **Interaction strength.** The [interaction energy](theory/6-interactions-transport.md) $\Psi_r$ of $r$ phonons contains the factor $N_q^{1-r/2}/r!$, where $N_q$ is the number of integration points. For $r=3$ this agrees with Eq. (5.3).
* **Bubble.** The code uses the [formula of chapter 6](theory/6-interactions-transport.md#frequency-shift). In contrast to the printed Eq. (5.5), it contains the denominator with the difference of the two internal frequencies, and opposite signs of the two terms with their sum. A test calculates the bubble independently as a principal-value integral over the spectral function.
* **Loop.** The thesis prints $2\bar n-1$. The code uses $2\bar n+1$, which follows from the mean-square displacement of an oscillator, including its zero-point motion.
* **Integration of the shift.** The thesis integrates the energy denominators with tetrahedra. The code uses $P(x)$, as phono3py does. A width with Gaussians and a shift with $P(x)$ are therefore broadened differently.
* **Lifetime.** Eq. (5.7) prints $\tau=1/\Gamma$. In the units used here the lifetime of the population is $1/(4\pi\Gamma)$.

A single oscillator with the frequency $f$ at zero temperature confirms the prefactors. Perturbation theory gives the shifts $-24\Psi_3^2/(h^2f)$ for the bubble, $-36\Psi_3^2/(h^2f)$ for the tadpole and $+12\Psi_4/h$ for the loop.

## Limits

* Compare several supercells for the force constants as well as several integration meshes.
* All harmonic modes must be stable, and the harmonic force constants must obey the acoustic sum rule.
* Modes below `cutoff`, by default $0.0001\ \mathrm{THz}$, are left out. Check the convergence if the crystal has soft modes.
* The force constants do not depend on temperature.
* The memory for each wavevector $q$ grows as $N_q(3n_a)^3$.

## Tests

`python -m tests.test_self_energy` runs the internal tests. The comparison with phono3py needs additional packages. Run it in a copy of the repository:

```sh
python -m pip install --group compare
python -m benchmarks.check_self_energy
python -m benchmarks.check_polar
```

Both programs receive force constants from the same bond potential of silicon. The table lists the largest differences at $0$ and $300\ \mathrm{K}$ for all branches at $\Gamma$, $(0.2,0,0)$ and $(0.4,0.2,0)$, on a $5\times5\times5$ mesh with phono3py 4.15.0.

| Quantity | Largest difference ($\mathrm{THz}$) |
|---|---:|
| Half width, Gaussians with $\sigma=0.35\ \mathrm{THz}$ | $3.37\times10^{-9}$ |
| Half width, tetrahedra | $2.83\times10^{-9}$ |
| Bubble shift, $\epsilon=0.2\ \mathrm{THz}$ | $4.21\times10^{-8}$ |

For a polar rocksalt model at $300\ \mathrm{K}$ on a $4\times4\times4$ mesh, the widths agree to $5\times10^{-8}\ \mathrm{THz}$ and the bubble shifts to $1.2\times10^{-7}\ \mathrm{THz}$.
