# 7. Self-consistent phonons

**How can a crystal be stable when its harmonic phonons are not?**

Many crystals exist only at high temperature. Cubic perovskites and body-centred cubic zirconium are examples. Their harmonic force constants give imaginary frequencies, although experiments find ordinary phonons. This chapter explains the contradiction and the theory that resolves it.

You need chapter 1 and the [thermal vibrations](1-lattice-dynamics.md#vibrations-at-a-temperature) described there. The words loop, bubble and tadpole are explained in [appendix A3](diagrams.md).

## One atom in a double well

Take an atom that moves along one axis in the potential

$$
V(x)=\tfrac12kx^2+\tfrac1{24}\Phi_4x^4,\qquad k<0,\quad \Phi_4>0 .
$$

The point $x=0$ is a maximum between two minima. The harmonic approximation uses only the curvature at this point, $V''(0)=k$. It is negative, so the harmonic frequency $\sqrt{k/m}$ is imaginary.

At high temperature the atom does not stay at $x=0$. It moves back and forth over both minima and is stopped by the steep walls outside. What matters is therefore the curvature in the whole range that the atom visits. At a displacement $x$ it is

$$
V''(x)=k+\tfrac12\Phi_4x^2 .
$$

Averaged over the vibration, this gives an **effective spring constant**

$$
k^{\rm eff}=\langle V''\rangle=k+\tfrac12\Phi_4\langle x^2\rangle .
$$

It is positive if the vibration is wide enough.

![A double well with its harmonic and effective parabolas, and the effective spring constant against temperature](../_static/double_well.svg)

*Left: the potential for $k=-1\ \mathrm{eV}/\mathrm{Å}^2$ and $\Phi_4=100\ \mathrm{eV}/\mathrm{Å}^4$. The harmonic parabola describes only the top of the barrier. The effective parabola at $600\ \mathrm{K}$ has the average curvature. The shaded curve is the distribution of an atom held by the effective spring. Right: the effective spring constant.*

## Self-consistency

The width of the vibration depends on the spring. A classical oscillator with the spring constant $k^{\rm eff}$ has $\langle x^2\rangle=k_BT/k^{\rm eff}$. Hence

$$
k^{\rm eff}=k+\frac{\Phi_4k_BT}{2k^{\rm eff}} .
$$

The unknown stands on both sides. The spring determines the vibration, and the vibration determines the spring. A solution for which both agree is called **self-consistent**.

Here the equation is quadratic, with the positive solution

$$
k^{\rm eff}=\frac k2+\sqrt{\frac{k^2}4+\frac{\Phi_4k_BT}2} .
$$

In a crystal there is no such formula, and the equation is solved by iteration. Guess a spring constant, calculate the vibration, and from it a new spring constant. The new value overshoots, because a soft spring gives a wide vibration and therefore a stiff spring. The next guess is therefore a mixture of the old and the new value.

```python
import numpy as np

k, quartic, kT = -1.0, 100.0, 8.617333e-5 * 600  # eV/Å², eV/Å⁴, eV
guess = 2.0
for step in range(6):
    new = k + quartic * (kT / guess) / 2
    print(f"guess {guess:.3f}  new {new:.3f}")
    guess = (guess + new) / 2
print(f"exact {k / 2 + np.sqrt(k**2 / 4 + quartic * kT / 2):.3f}")
```

```text
guess 2.000  new 0.293
guess 1.146  new 1.255
guess 1.201  new 1.153
guess 1.177  new 1.197
guess 1.187  new 1.178
guess 1.183  new 1.186
exact 1.184
```

The effective spring constant grows with temperature, because the vibrations become wider. An unstable harmonic mode thus becomes a real mode that softens on cooling.

## Why the average curvature

The average curvature is a plausible choice of the spring constant. It is also the best one, in the following sense.

**The variational principle.** Replace the potential by a harmonic one with a trial spring constant $k^{\rm eff}$. Let $\langle\cdots\rangle$ be the average over the vibrations of this trial oscillator, and $F_{\rm harm}$ its free energy. The Gibbs–Bogoliubov inequality states that the true free energy $F$ is never larger than

$$
F_{\rm trial}=F_{\rm harm}+\big\langle V-\tfrac12k^{\rm eff}x^2\big\rangle .
$$

The best trial oscillator is the one with the lowest $F_{\rm trial}$.

**The minimum.** Change $k^{\rm eff}$ a little. Two facts are needed.

* The free energy of an oscillator changes by $\mathrm dF_{\rm harm}=\frac12\langle x^2\rangle\,\mathrm dk^{\rm eff}$.
* The displacements of a harmonic oscillator have a Gaussian distribution. If its width changes, the average of any function changes by $\mathrm d\langle V\rangle=\frac12\langle V''\rangle\,\mathrm d\langle x^2\rangle$.

Insert both. The terms with $\mathrm dk^{\rm eff}$ cancel, and

$$
\mathrm dF_{\rm trial}=\tfrac12\big(\langle V''\rangle-k^{\rm eff}\big)\,\mathrm d\langle x^2\rangle .
$$

This vanishes if $k^{\rm eff}=\langle V''\rangle$. The self-consistent spring constant therefore minimizes the free energy among all harmonic oscillators, and this holds for any potential $V$.

**The free energy.** For the double well $\langle x^4\rangle=3\langle x^2\rangle^2$, and the minimum is

$$
F_{\rm trial}=F_{\rm harm}-\tfrac18\Phi_4\langle x^2\rangle^2 .
$$

The harmonic expression alone would count the quartic energy twice, and the second term corrects this.

## In a crystal

In a crystal the spring constant becomes the matrix of force constants. The same derivation gives

$$
\Phi^{\rm eff}=\Big\langle\frac{\partial^2V}{\partial u\,\partial u}\Big\rangle .
$$

This is the central equation of the chapter. The force constants on the left are the average curvature of the potential, and the average runs over the vibrations that they produce. Each phonon moves in the average field of all others, the **mean field**. The calculation repeats four steps:

1. Start from trial force constants whose frequencies are all real.
2. Calculate the frequencies and eigenvectors at all wavevectors of a mesh.
3. Add up the correlations $\langle uu\rangle$ of the displacements over all modes. Quantum statistics enters here, since each mode contributes in proportion to $(2n+1)/\omega$.
4. Average the curvature with these correlations. The result, mixed with the old values, gives the next trial force constants.

**What each order contributes.** Let the atoms vibrate about average positions at which $\langle u\rangle=0$. The orders of the potential enter as follows.

| Order | Contribution to $\Phi^{\rm eff}$ | |
|---|---|---|
| 2 | $\Phi$ | the harmonic force constants |
| 3 | $\Phi_3\langle u\rangle=0$ | averages to zero |
| 4 | $\frac12\Phi_4\langle uu\rangle$ | the loop diagram |
| 5 | $0$ | averages to zero, like all odd orders |
| 6 | $\frac18\Phi_6\langle uu\rangle\langle uu\rangle$ | two loops on one vertex |

For a potential that ends at fourth order,

$$
\Phi^{\rm eff}=\Phi+\tfrac12\,\Phi_4\langle uu\rangle .
$$

With the harmonic correlations on the right side this is the loop term of the [frequency shift](6-interactions-transport.md#frequency-shift). Self-consistency replaces them by the correlations of the effective phonons, which exist also when harmonic modes are unstable.

**Cubic forces** do not change the average curvature at fixed average positions. They still matter in three other places: they can move the average positions, they change the stability of the structure, and they shift and broaden the lines in a spectrum. The next section treats the last two.

**Symmetry.** The average over all vibrations keeps the symmetry of the crystal. $\Phi^{\rm eff}$ therefore has the same irreducible derivatives as $\Phi$, with values that depend on temperature.

## Three kinds of frequency

At a temperature the word "phonon frequency" can mean three things. They agree in a harmonic crystal and differ in an anharmonic one.

| Frequency from | Question it answers | Always real? | Function |
|---|---|---|---|
| the average curvature $\Phi^{\rm eff}$ | Which harmonic crystal describes the vibrations best? | yes | `scph_from_force_constants`, `scph_from_forces` |
| the curvature of the free energy | Is the structure stable? | no | `free_energy_curvature` |
| the peaks of the spectrum | What does an experiment measure? | – | `shifted_phonons` |

### Stability

Self-consistent frequencies cannot show an instability. A soft mode has wide vibrations, these increase the average curvature, and the frequency remains positive. In the double well above, $k^{\rm eff}>0$ at every temperature.

The structure is stable if the free energy rises when the average positions $\mathcal R$ of the atoms are displaced. The second derivative of the free energy contains a term that $\Phi^{\rm eff}$ lacks. Displace the average positions by a small $\delta\mathcal R$ and follow the consequences.

1. The cubic term changes the force constants by $\Phi_3\,\delta\mathcal R$.
2. The vibrations respond to the new force constants. Let $\mathcal L$ be the change of $\langle uu\rangle$ per change of the force constants. Stiffer springs reduce the vibrations, so $\mathcal L$ is negative.
3. The changed vibrations alter the average of the quartic term. The force constants change once more, by $\frac12\Phi_4\,\delta\langle uu\rangle$.

Steps 2 and 3 depend on each other. Together they read

$$
\delta\langle uu\rangle=\mathcal L\left(\Phi_3\,\delta\mathcal R+\tfrac12\,\Phi_4\,\delta\langle uu\rangle\right),
$$

and solved for the change of the vibrations,

$$
\delta\langle uu\rangle=\left[1-\tfrac12\,\mathcal L\,\Phi_4\right]^{-1}\mathcal L\,\Phi_3\,\delta\mathcal R .
$$

The restoring force on the displaced atoms is $\Phi^{\rm eff}\,\delta\mathcal R$ plus the change of the average cubic force, $\frac12\Phi_3\,\delta\langle uu\rangle$. Divided by $\delta\mathcal R$ this is the curvature of the free energy, first derived by [Bianco and co-workers](https://doi.org/10.1103/PhysRevB.96.014111):

$$
\frac{\partial^2F}{\partial\mathcal R\,\partial\mathcal R}=\Phi^{\rm eff}+\tfrac12\,\Phi_3\left[1-\tfrac12\,\mathcal L\,\Phi_4\right]^{-1}\mathcal L\,\Phi_3 .
$$

* **The second term is negative,** because $\mathcal L$ is. A structure can therefore be unstable although all self-consistent frequencies are positive. It becomes unstable at the temperature at which one eigenvalue reaches zero.
* **Without $\Phi_4$ in the bracket** the second term is the bubble at zero frequency. A positive $\Phi_4$ makes the bracket larger than one and weakens the effect. In strongly anharmonic crystals the bubble alone can predict an instability that does not exist, as [Monacelli](https://doi.org/10.1103/8611-5k5v) shows for $\mathrm{CsSnI_3}$. ALAMODE (from version 2, `BUBBLE = 4`) and the SSCHA program calculate this curvature too. SSCHA calls it the free energy Hessian and includes $\Phi_4$ only on request (`include_v4=True`).

The [guide](../THERMAL_PHONONS.md#stability-of-the-structure) follows a mode through its instability.

### Measured spectrum

A neutron or a photon excites a vibration of a definite frequency. The cubic forces shift this frequency and give the line a width. The shift is the real part of the bubble at the frequency of the phonon, and the width is its imaginary part. Both are calculated as in [chapter 6](6-interactions-transport.md#frequency-shift), but with the self-consistent phonons in place of the harmonic ones. The loop must not be added again, since $\Phi^{\rm eff}$ contains it.

## Comparison of methods

Many programs calculate phonons at a temperature. Their names differ more than their theory. Two questions distinguish them.

### Where does the potential come from?

The average curvature can be obtained in three ways.

* **From a Taylor series.** The force constants, usually up to fourth order, are calculated once. The average is then a sum over the modes. It needs no random numbers, and other temperatures need no new force calculations. Contributions of higher order are missing.
* **From the forces in displaced supercells.** The atoms are displaced as in a thermal vibration, and the forces are calculated. A fit of force constants to these forces gives the average curvature.
* **From the curvature of a displaced supercell.** The atoms are displaced in the same way. A complete phonon calculation for the displaced supercell then gives the second derivatives themselves.

In the last two ways all orders of the potential contribute. The displacements depend on the phonons, so the calculations are repeated for several rounds and for each temperature.

**Why forces are enough.** For a Gaussian distribution of one displacement $x$, integration by parts gives

$$
\langle V''\rangle=\frac{\langle x\,V'\rangle}{\langle x^2\rangle} .
$$

The force is $-V'$. The right side is, up to this sign, the slope of the straight line that fits the forces best in the sense of least squares. The slope of the forces at thermal displacements is thus the average curvature.

### How are the atoms distributed?

* **As the effective phonons prescribe.** This is the self-consistent theory of this chapter. The distribution is Gaussian.
* **As in molecular dynamics.** The atoms follow the forces of the full potential. Their distribution need not be Gaussian, and with classical nuclei it has no zero-point motion.

The choice changes the result even for the same potential. In molecular dynamics the atoms have already responded to the cubic forces. A harmonic fit then gives the *static response* of the crystal, which contains the bubble at zero frequency. Adding the full bubble to such phonons counts this part twice. [Monacelli](https://doi.org/10.1103/8611-5k5v) compares both kinds of phonon.

### Programs

| Method | Calculated quantity | Distribution | Calculation of the average |
|---|---|---|---|
| [ALAMODE](https://github.com/alamode-code/alamode), SCPH mode ([theory](https://doi.org/10.1103/PhysRevB.92.054301)) | force constants | effective phonons | sum over modes |
| [Xiao and Marianetti](https://doi.org/10.1103/PhysRevB.107.094303) | irreducible derivatives | effective phonons | sum over modes |
| **irrephon**, `scph_from_force_constants` | irreducible derivatives | effective phonons | sum over modes |
| [SSCHA](https://arxiv.org/abs/2103.03973) | forces and energies | effective phonons | random displacements, minimization of the free energy |
| [QSCAILD](https://doi.org/10.1016/j.cpc.2021.107945) | forces | effective phonons | random displacements, least squares |
| [Stochastic TDEP](https://arxiv.org/abs/2412.17711) | forces | effective phonons | random displacements, least squares |
| [hiPhive](https://hiphive.materialsmodeling.org/advanced_topics/self_consistent_phonons.html), self-consistent module | forces | effective phonons | random displacements, repeated fit |
| [phonopy](https://phonopy.github.io/phonopy/), SSCHA mode | forces of a machine-learned potential | effective phonons | random displacements, repeated least squares |
| [Special displacements](https://doi.org/10.1103/PhysRevB.108.035155) (A-SDM) | curvature of a displaced supercell | effective phonons | one designed displacement per round, no fit |
| **irrephon**, `scph_from_forces` | forces | effective phonons | random displacements, least squares for irreducible derivatives of second to fourth order |
| **irrephon**, `fit_force_constants` | forces | that of the given displacements | least squares for irreducible derivatives of second order, star by star |
| [TDEP](https://doi.org/10.1103/PhysRevB.87.104111) | forces | molecular dynamics | least squares |

**One theory, two languages.** ALAMODE derives its equation from the loop diagram, SSCHA from the minimum of the free energy. The equation is the same. For a potential that ends at fourth order, all methods with the distribution of the effective phonons have the same solution, if they use the same average positions, supercell and statistics. In a real crystal they differ by the terms above fourth order, which only the methods with displaced supercells contain.

**One displacement in place of many.** A random sample needs many supercells to represent the thermal average. The special displacement method uses a single one. Each mode is displaced by its root-mean-square amplitude, and the signs are chosen such that the errors of the modes cancel each other. The approximation improves with the size of the supercell. [Zacharias and co-workers](https://doi.org/10.1103/PhysRevB.108.035155) calculate the second derivatives at this displacement by finite differences. The displaced supercell itself has no symmetry left that could save calculations. Their program ZG.x therefore moves each of its atoms forwards and backwards along three axes. A round takes six force calculations per atom of the supercell, or 240 for 40 atoms. The authors also give a formula that uses only the forces of the displaced supercell itself. It follows from the same integration by parts as above.

**Symmetry turns one displacement into many.** The force constants of a single displaced supercell do not have the symmetry of the crystal. The effective force constants must have it, because the thermal average treats equivalent displacements equally. A-SDM therefore averages them over the space group of the *undisplaced* crystal. Let $\Phi(u)$ be the matrix of second derivatives at the displacement $u$ of all atoms of the supercell. Let the matrix $\Gamma(g)$ describe how the operation $g$ exchanges the atoms and rotates their displacements. The symmetrized force constants are

$$
\bar\Phi=\frac{1}{\lvert G\rvert}\sum_{g\in G}\Gamma(g)\,\Phi(u)\,\Gamma(g)^{T} ,
$$

where $G$ contains the rotations and the translations of the primitive cell that fit the supercell. The crystal has the same energy at $u$ and at $\Gamma(g)u$, so each term of the sum is the matrix $\Phi(\Gamma(g)u)$. The symmetrization is thus an average over $\lvert G\rvert$ equivalent displacements, for the price of one. In a cubic crystal with 48 rotations and a supercell of 8 primitive cells, these are $48\times8=384$ displacements.

`scph_from_forces` uses the same symmetry in another way. It fits only the irreducible derivatives, so its force constants have the full symmetry from the start.

**One set of forces for several steps.** SSCHA changes the effective force constants in small steps down the free energy. After a step the old supercells no longer have the right distribution. Each supercell $s$ therefore receives a weight $w_s$, the ratio of its probability under the new and under the old force constants. The averages are taken with these weights, and no new forces are needed. When the weights become too unequal, only a few supercells still count. This is measured by the effective number of samples

$$
N_{\rm eff}=\frac{\left(\sum_s w_s\right)^2}{\sum_s w_s^2} .
$$

By default the program draws new supercells when $N_{\rm eff}$ falls below half of their number.

**The orders of the fit.** TDEP fits the orders one after another. The second order is fitted to the forces, the third order to what the lower orders leave over, and the fourth order to what then remains. `scph_from_forces` fits the second to fourth orders together.

**The first guess.** A mode with an imaginary frequency has no thermal amplitude, so the first round needs a rule for it. The same authors relax a supercell into its distorted ground state, whose phonons are real, and average them over the symmetry of the undistorted crystal. With mixing, three to four rounds are then enough in their examples. ALAMODE, SSCHA and `scph_from_forces` can start without a relaxation. They treat an unstable mode like a stable one with the same absolute frequency. TDEP can start from simple model force constants that match a given Debye temperature. `scph_from_force_constants` makes the trial force constants stiffer until all frequencies are real.

**Average positions and cell.** They change with temperature as well. SSCHA relaxes both, and ALAMODE does so [from the Taylor series](https://doi.org/10.1103/PhysRevB.106.224104). QSCAILD adjusts the cell to a pressure. ZG.x can update the positions in each round, and TDEP can fit the average forces that show where the atoms move. irrephon keeps the positions fixed, which is exact where symmetry fixes them. [Chapter 5](5-strain.md#thermal-expansion) explains how the cell follows from the free energy.

**Which way to choose.** A Taylor series is the better choice if fourth order is enough and you need many temperatures. Displaced supercells are the better choice for strong anharmonicity, or if the quartic force constants are too expensive. The [guide](../THERMAL_PHONONS.md#self-consistent-phonons) shows both.

## Correcting the free energy

The trial free energy is an upper bound. How far is it from the exact value? Let $\delta V=V-V_{\rm harm}$ be the difference between the potential of a supercell and that of its effective phonons. The classical free energies of both follow from integrals over all displacements $u$,

$$
F=-k_BT\ln\int e^{-V/k_BT}\,\mathrm du+\dots,\qquad F_{\rm harm}=-k_BT\ln\int e^{-V_{\rm harm}/k_BT}\,\mathrm du+\dots
$$

The dots stand for the kinetic energy, which is the same in both. Insert $V=V_{\rm harm}+\delta V$ into the first integral and divide by the second. The ratio is an average over the vibrations of the effective phonons:

$$
F=F_{\rm harm}-k_BT\ln\big\langle e^{-\delta V/k_BT}\big\rangle .
$$

This is the formula of [Zwanzig](https://doi.org/10.1063/1.1740409), known as free-energy perturbation. It contains all orders of the potential. Its expansion for small $\delta V$,

$$
F=F_{\rm harm}+\langle\delta V\rangle-\frac{\langle\delta V^2\rangle-\langle\delta V\rangle^2}{2k_BT}+\dots ,
$$

begins with the trial free energy of the variational principle. The next term is never positive, so the first order lies above the exact value.

**Sampling.** Displace supercells as the effective phonons prescribe and calculate their energies. Supercell $s$ enters the average with the weight $w_s=e^{-\delta V_s/k_BT}$. The effective number $N_{\rm eff}$ [defined above](#programs) tells how many of them count.

**Hidden wells.** The weights only compare energies at displacements that occur. Take a triple well with barriers of $100\ \mathrm{meV}$ at $300\ \mathrm{K}$. The effective phonon stays in the central well, and more than $70\,\%$ of the samples count. The result is nevertheless $18\ \mathrm{meV}$ too high, because no sample reaches the side wells. The exact average does not depend on the effective phonons, so a second calculation with softer phonons reveals the error.

**Quantum statistics.** The vibrations of the effective phonons are quantized, and $F_{\rm harm}$ contains their zero-point energy. The formula treats only the correction classically. This is accurate if $hf\ll k_BT$ for the modes with strong anharmonicity. The [guide](../THERMAL_PHONONS.md#corrected-free-energy) shows a calculation.

## Sampling the distribution

The formula above fails if the effective phonons do not reach all wells. The remedy is to change the potential in small steps. Let the potential of a window be

$$
V_{ab}=a\,V+b\,V_{\rm harm} .
$$

The window $(0,1)$ contains the effective phonons and the window $(1,0)$ the real potential. Windows between them, such as $(\tfrac13,\tfrac23)$, overlap with their neighbours, so the free-energy difference of each pair follows from the energies of the samples. [Shirts and Chodera](https://doi.org/10.1063/1.2978177) derived the estimate with the smallest error from all windows together.

**Random walk.** Each window needs samples of its own distribution. The Metropolis rule produces them. Propose new displacements, calculate the energy, and accept them with the probability

$$
\min\left(1,\,e^{-\Delta/k_BT}\right) .
$$

If the proposal mixes the old displacements with a random vibration of the window's harmonic part, as the cosine and sine of an angle, the harmonic part drops out, and $\Delta$ is the change of $a\,(V-V_{\rm harm})$ alone. If $V=V_{\rm harm}$, every such step is accepted.

**Crossing barriers.** At low temperature a random walk stays in one well. Two windows may exchange their displacements by a similar rule. A supercell then travels to the window of the effective phonons, forgets its well and comes back. To reach wells far from the effective phonons, the series continues beyond the real potential to $(\tfrac1s,0)$ and $(0,\tfrac1s)$ with $s>1$. There the barriers are lower by the factor $s$, and the vibrations wider by $\sqrt s$. The last window is harmonic again, which gives a test: the free-energy difference between $(0,1)$ and $(0,\tfrac1s)$ is known.

For the triple well above, this series finds the side wells and gives the exact free energy within a statistical error of about $1\ \mathrm{meV}$.

**Quantum nuclei.** [Feynman's path integral](https://doi.org/10.1103/RevModPhys.20.367) replaces each quantum particle by a ring of $P$ classical beads. Neighbouring beads are connected by springs, and each bead feels the potential divided by $P$. For $P\to\infty$ the free energy of the ring is that of the quantum particle, and $P=1$ is classical mechanics. The springs and the effective phonons together are still harmonic, so the same series of windows works. A light atom at low temperature needs more beads. The number needed grows with $hf/k_BT$ of the highest anharmonic frequency.

**Strain.** The cell can take part in the random walk. When the strain changes, the atoms move with their sites. The displacements relative to the sites then have the volume element $\det(1+\epsilon)$ for each atom but one, because the centre of mass is fixed.

**Holding a distortion.** Let $Q$ be the amplitude of a symmetry mode in a supercell of $N$ primitive cells. If $Q$ is held at a value and everything else is sampled, the result is the free energy $F(Q)$ per cell. The probability to find $Q$ in the free crystal is proportional to $e^{-NF(Q)/k_BT}$. In a large crystal this is sharply peaked at the minimum of $F(Q)$, which is the stable structure. Near a first-order transition $F(Q)$ has two minima, and the structure changes where they are equally deep. The position of a minimum can move with the temperature as well.

## Range of validity

* **The distribution is Gaussian.** An atom in a deep double well at low temperature stays near one of the minima for a long time. Its distribution has two peaks, which no harmonic oscillator describes. Start then from a distorted structure, or [sample the distribution](#sampling-the-distribution).
* **There is no linewidth.** The effective phonons are harmonic and live forever. Lifetimes follow from the bubble, and from four-phonon processes.

## Summary

* The harmonic approximation uses the curvature of the potential at one point. A vibrating atom feels the average curvature over its whole range.
* The average depends on the vibrations and the vibrations on the average, so both are found together.
* The self-consistent force constants minimize the free energy among all harmonic crystals.
* Self-consistent frequencies, the curvature of the free energy and the peaks of a spectrum answer different questions.
* The methods in use differ in the source of the potential and in the distribution of the atoms.

## Exercises

1. Let $k>0$ and $\Phi_4$ be small. Expand $k^{\rm eff}$ to first order in $\Phi_4$ and compare it with the loop in [appendix A3](diagrams.md#loop-tadpole-and-bubble).
2. Let $k<0$. How does $k^{\rm eff}$ behave for $T\to0$ in the classical formula? Is the atom at $x=0$ stable there?
3. Two programs give different frequencies for the same crystal and temperature. One uses a Taylor series to fourth order, the other forces at thermal displacements. Both use the distribution of the effective phonons. What is the likely cause, and how can you test it?

<details>
<summary>Solutions</summary>

**1.** To first order the vibration on the right side is the harmonic one, $\langle x^2\rangle=k_BT/k$. This gives $k^{\rm eff}=k+\Phi_4k_BT/2k$, the harmonic spring constant plus the loop.

**2.** For small $T$ the root is approximately $|k|/2+\Phi_4k_BT/2|k|$, so $k^{\rm eff}\approx\Phi_4k_BT/2|k|$. It is positive and goes to zero. The point $x=0$ is nevertheless a maximum of the potential, and at low temperature the atom prefers one of the minima. A positive effective spring constant does not prove stability.

**3.** The terms above fourth order. Use the first potential, the Taylor series, to calculate the forces for the second program. If the frequencies then agree, the higher orders are the cause.

</details>

**Further reading.** [Tadano and Tsuneyuki (2015)](https://doi.org/10.1103/PhysRevB.92.054301) for the derivation from diagrams, [Monacelli and co-workers (2021)](https://arxiv.org/abs/2103.03973) for the derivation from the free energy.
