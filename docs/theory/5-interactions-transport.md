# 5. Interactions and transport

**How long does a phonon live, and how well does the crystal conduct heat?**

In a perfect harmonic crystal each normal mode keeps its energy. Anharmonic terms allow modes to exchange energy. Two questions follow. Can a particular phonon decay? And if it does, how much heat current survives in the modes it creates? The first question leads to a lifetime. The second leads to thermal conductivity.

For a first pass, read [three-phonon collisions](#three-phonon-collisions), [factors of two](#factors-of-two) and [thermal conductivity](#thermal-conductivity). Return to the interaction strengths when you want to calculate a rate. Here $h$ denotes Planck's constant and $\hbar=h/2\pi$. The displacement step of chapter 3 no longer appears.

## Phonon operators

A quantum oscillator of frequency $f$ can gain or lose energy in steps of $hf$. The annihilation operator removes one quantum from a state containing $n$ quanta and multiplies the state by $\sqrt n$. The creation operator adds one and multiplies by $\sqrt{n+1}$. This difference matters. An empty mode can receive a quantum, but it cannot supply one.

Each branch at each $q$ is a harmonic oscillator. Its energy levels are equally spaced by $hf$, and a **phonon** is one such quantum. Quantization replaces the amplitude of each branch by operators that create and annihilate phonons. On a mesh of $N_q$ integration points,

$$
u_{q\kappa\alpha}=\frac1{\sqrt{N_q}}\sum_j L_{\kappa\alpha,j}(q)\,\big(a_{qj}+a^\dagger_{-qj}\big),\qquad
L_{\kappa\alpha,j}(q)=\sqrt{\frac{\hbar}{2m_\kappa\,\omega_{qj}}}\;e_{\kappa\alpha,j}(q).
$$

$L$ is the zero-point displacement in $\mathrm{Å}$, the familiar $\sqrt{\hbar/2m\omega}$ of a single oscillator. Inserting this in the energy expansion gives the interaction of $r$ phonons. Its strength is

$$
\Psi_{1\cdots r}=\frac{N_q^{1-r/2}}{r!}\;D_{q_1\cdots q_r}[L_1,\ldots,L_r],
$$

an energy in $\mathrm{eV}$. It is the force-constant tensor evaluated for the zero-point displacements of the phonons involved. The number $1/r!$ is part of $\Psi$. Other texts place it elsewhere, which changes the prefactors below.

**Check the volume dependence.** The energy in chapter 1 was per primitive cell. Multiplying by the number of cells gives the total interaction energy. Each quantized wave contributes one inverse square root of that number because a single quantum is spread over the crystal. Three waves therefore contribute a factor $N_q^{-1/2}$ overall, and four waves a factor $N_q^{-1}$. For two waves the cell count cancels, as it must for a harmonic frequency.

In thermal equilibrium the mean number of phonons in a mode is the Bose–Einstein function

$$
n_f=\frac1{e^{hf/k_BT}-1},\qquad f=\frac{\omega}{2\pi}.
$$

At high temperature $n\approx k_BT/hf$, which is much larger than one and grows linearly with $T$.

## Three-phonon collisions

A cubic term contains three operators. Two kinds of process are possible at lowest order.

![Decay, absorption and Umklapp](../_static/scattering.svg)

*Left and middle: the two processes that limit the life of the phonon $q$ (blue). Right: a sum of two wavevectors that leaves the Brillouin zone.*

* **Decay.** The phonon splits into two. The new frequencies add up to the old one.
* **Absorption.** The phonon merges with a thermal phonon and forms a third one. This needs thermal phonons and therefore stops at zero temperature.

Both conserve energy and, up to a reciprocal lattice vector, momentum. These two conditions are restrictive. For a given phonon only a surface of partner wavevectors $p$ satisfies both.

If the wavevectors add up exactly, the process is **normal**. If a reciprocal lattice vector is needed to return to the zone, it is **Umklapp**. The distinction matters for heat flow. In the right-hand drawing two phonons moving to the right produce one that moves to the left.

<div class="lab" data-lab="umklapp">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*A square crystal. The shaded square is the Brillouin zone, and wavevectors are in units of the reciprocal lattice vectors.*

**Try it.** Drag the ends of the two wavevectors. As long as their sum stays in the shaded zone, nothing special happens. Push it across the edge and watch the orange arrow jump to the other side.

**A third test is symmetry.** Even when both conservation laws hold, the force tensor evaluated on the three vibration patterns can vanish. In that case there is no transition through that cubic term. Exercise 2 gives an example.

<div class="lab" data-lab="decay">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*The chain of chapter 0. Left: a decay conserves energy where the blue curve crosses the orange line. Right: the contributions of the two bonds to the cubic coupling at a crossing, drawn as arrows in the complex plane.*

**Try it.** At the initial mass ratio and $q=0$ the energies match but the arrows cancel. Move $q$ slightly away from zero. The mirror no longer maps the wave onto itself, the cancellation is incomplete, and the decay is allowed. At equal masses an extra translation by half a cell can still forbid the coupling. Then return to $q=0$ and raise the mass ratio above 3. Now energy conservation forbids the decay as well.

### Linewidth

Fermi's golden rule gives the rate of all processes together. A state that decays has no sharp frequency, and its spectral line acquires a width. For the phonon $\lambda=(q,j)$ with frequency $f$ the half width at half maximum in cyclic $\mathrm{THz}$ is

$$
\begin{aligned}
\Gamma_\lambda=\frac{18\pi}{h^2}\sum_{p,ab}|\Psi_{-\lambda,ab}|^2\Big\{&(1+n_a+n_b)\,\delta(f-f_a-f_b)\\
&+(n_a-n_b)\,\big[\delta(f+f_a-f_b)-\delta(f-f_a+f_b)\big]\Big\}.
\end{aligned}
$$

Phonon $a$ has the wavevector $p$ and phonon $b$ has $q-p$. All legs of $\Psi$ point inwards, so $-\lambda=(-q,j)$ makes the three wavevectors add up to zero. Read the formula in pieces.

* $|\Psi|^2$ is the strength of the coupling, squared as in every golden rule.
* The delta functions enforce conservation of energy.
* The first line is decay, the `decay` part of [`linewidth`](../SELF_ENERGY.md). The factor $1+n_a+n_b$ remains 1 at zero temperature: decay is spontaneous.
* The second line is absorption, the `collision` part. The factor $n_a-n_b$ is the rate of the process minus that of its reverse. It vanishes at zero temperature.
* At high temperature every $n$ is proportional to $T$, so $\Gamma$ grows linearly with $T$.

**Where does the decay factor come from?** Add a small excess population to the initial mode. The added forward decay rate is proportional to $(1+n_a)(1+n_b)$, since it creates two phonons. The reverse process removes one phonon from each of those modes and contributes $n_a n_b$ in the other direction. Subtracting leaves $1+n_a+n_b$. Even at zero temperature an excited phonon can decay if there is an allowed final state.

**Check the units.** Use Planck's constant in $\mathrm{eV\,ps}$ and frequency in cycles per picosecond. The squared interaction energy divided by $h^2$ has units of $\mathrm{ps}^{-2}$. A delta function of a frequency has units of time. Their product, the width, is in inverse picoseconds, or $\mathrm{THz}$.

The delta functions are integrated with linear tetrahedra or replaced by Gaussians. A computed width must be converged with respect to the integration mesh, and with Gaussians also with respect to their width.

### Factors of two

The word "linewidth" has several meanings. Before you compare with another code or an experiment, find out which one is used.

| Quantity | In terms of $\Gamma$ ($\mathrm{THz}$) |
|---|---|
| Full width at half maximum | $2\Gamma$ |
| Half width in angular frequency | $2\pi\Gamma\ \mathrm{rad}/\mathrm{ps}$ |
| Decay rate of the phonon *population* | $4\pi\Gamma$ in $\mathrm{ps}^{-1}$ |
| Lifetime | $\tau=1/(4\pi\Gamma)$ in $\mathrm{ps}$ |

A Lorentzian spectral line with half width $\Gamma$ corresponds to a mode amplitude that decays exponentially at the rate $2\pi\Gamma$. The energy in a damped oscillation is proportional to the squared amplitude. Squaring the exponential doubles the rate. The corresponding excess phonon population therefore relaxes at the rate $4\pi\Gamma$.

<div class="lab" data-lab="widths">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*Left: a Lorentzian of half width $\Gamma$, normalized to a peak of one. The orange segment is the full width $2\Gamma$. Right: the amplitude $e^{-2\pi\Gamma t}$ and the population $e^{-4\pi\Gamma t}$.*

**Try it.** Increase $\Gamma$. The line grows wider and both curves fall faster. At a fixed time the orange curve is the square of the teal one. The lifetime read from the formula is the time in which the population falls by a factor $e$.

## Frequency shift

*This section can be skipped on first reading.*

Collisions also shift the frequency, even when energy is not conserved in the intermediate state. This is second-order perturbation theory, where every state $m$ contributes with $|V|^2/(E-E_m)$. Three terms contribute at the same order in the displacement amplitude. They are named after their Feynman diagrams:

* the **bubble**, from two cubic vertices, usually negative,
* the **tadpole**, also from two cubic vertices, which describes the mean displacement of atoms with free coordinates,
* the **loop**, from one quartic vertex.

With $P(x)=x/(x^2+\epsilon^2)$, a smooth form of $1/x$, the bubble is

$$
\begin{aligned}
\Delta_\lambda^{\rm bubble}=\frac{18}{h^2}\sum_{p,ab}|\Psi_{-\lambda,ab}|^2\Big\{&(1+n_a+n_b)\big[P(f-f_a-f_b)-P(f+f_a+f_b)\big]\\
&+(n_a-n_b)\big[P(f+f_a-f_b)-P(f-f_a+f_b)\big]\Big\}.
\end{aligned}
$$

Compare it with the linewidth: the delta functions have become energy denominators. The tadpole joins two cubic vertices by an optical mode $\nu$ at $\Gamma$,

$$
\Delta_\lambda^{\rm tadpole}=-\frac{36}{h^2}\sum_\nu\frac{\Psi_{-\lambda,\lambda,\nu}}{f_\nu}\Big[\sum_{pb}(2n_b+1)\,\Psi_{-b,b,\nu}\Big]^* .
$$

The bracket is proportional to the thermal force on the mode $\nu$. It vanishes when symmetry fixes all atomic positions, as in rocksalt and diamond. In both sums phonon $b$ has the wavevector $p$. The loop is

$$
\Delta_\lambda^{\rm loop}=\frac{12}{h}\sum_{pb}\Psi_{-\lambda,\lambda,-b,b}\,(2n_b+1).
$$

A single oscillator at zero temperature is a useful check. Its two cubic terms are $-24\Psi_3^2/(h^2f)$ and $-36\Psi_3^2/(h^2f)$, and the quartic term is $+12\Psi_4/h$, as in textbook perturbation theory. Fu's thesis prints $2n-1$ in the loop term of Eq. (5.5) and $\tau=1/\Gamma$ in Eq. (5.7). The formulas here differ from those on purpose. [The guide](../SELF_ENERGY.md) lists the differences.

These are shifts at a fixed cell. Thermal expansion changes the frequency as well, by about $-\gamma f\,\Delta\Omega/\Omega$. Bubble and loop often cancel in large part. A shift computed without the quartic term can therefore have the wrong sign.

<div class="lab" data-lab="selfenergy">
<img src="../_static/selfenergy.svg" alt="Bubble, tadpole and quartic loop Feynman diagrams and the resulting shifted and broadened Lorentzian phonon spectral line.">
</div>

*Top: the three leading self-energy diagrams and their shifts in $\mathrm{THz}$. Bottom left: the harmonic line $f_0$ (dashed) and the anharmonic Lorentzian spectral function $A(f)=\frac{1}{\pi}\frac{\Gamma}{(f-f_0-\Delta)^2+\Gamma^2}$, drawn relative to its maximum and marking $\mathrm{FWHM}=2\Gamma$. Bottom right: signed shift contributions.*

**Try it.** Increase the temperature $T$ from $0$ to $800\ \mathrm{K}$ to watch both the linewidth $\Gamma$ and the shifts grow linearly at high $T$. Then slide the quartic coupling $\Psi_4$ from $0$ through $60\ \mu\mathrm{eV}$ and above: the positive quartic loop first cancels the negative cubic bubble and then reverses the sign of the net shift. Switch the **tadpole** on, as for a crystal with a free internal coordinate. In this model it lowers the frequency further. In a real crystal it can have either sign.

## Thermal conductivity

### The picture of a gas

Think of phonons as a gas. For a gas of particles, kinetic theory gives $\kappa=\frac13C\,v\,\ell$ with heat capacity per volume $C$, speed $v$ and mean free path $\ell=v\tau$. Phonons follow the same formula, except that each mode has its own values.

The velocity of a mode is its **group velocity** $v_\lambda=\partial\omega_\lambda/\partial k$, the slope of the dispersion. Flat optical branches carry little heat. The heat capacity of a mode is

$$
C_\lambda=k_B\,\frac{x^2e^x}{(e^x-1)^2},\qquad x=\frac{hf_\lambda}{k_BT}.
$$

### Relaxation-time approximation

Consider a sample that gets hotter to the right. Right-moving phonons reaching a point have come from a cooler region. Left-moving phonons have come from a warmer one. More energy travels left than right.

The **relaxation-time approximation** (RTA) lets each mode's excess energy relax independently towards local equilibrium. In one lifetime a phonon travels a typical distance equal to its velocity times its lifetime. Multiply the temperature gradient by that distance to estimate the temperature difference it samples. Multiply by the mode heat capacity to obtain the energy difference. One more factor of velocity converts this excess energy into a current. Dividing by the crystal volume and comparing with Fourier's law (heat current density equals minus conductivity times temperature gradient) gives

$$
\kappa^{\rm RTA}_{\alpha\beta}=\frac{1}{N_q\Omega}\sum_\lambda C_\lambda\,v_{\lambda\alpha}\,v_{\lambda\beta}\,\tau_\lambda .
$$

The first velocity component measures current along the observed axis. The second selects motion along the temperature gradient. Opposite velocities contribute with the same sign to diagonal conductivity. In an isotropic crystal the average of $v_\alpha^2$ is $v^2/3$, which returns the formula of kinetic theory. At high temperature $C_\lambda\to k_B$ and $\tau_\lambda\propto1/T$, so $\kappa\propto1/T$. Many insulators follow this law above room temperature.

```python
import numpy as np
from irrephon.harmonic.modes import heat_capacity

boltzmann = 8.617333262e-5
print((heat_capacity(np.array([1.0, 6.25, 25.0]), 300) / boltzmann).round(3))
```

```text
[0.998 0.921 0.304]
```

At $300\ \mathrm{K}$ the thermal energy $k_BT$ corresponds to $6.25\ \mathrm{THz}$. Modes well below it carry the classical value $k_B$, and modes well above it hardly contribute.

<div class="lab" data-lab="heat">
<img src="../_static/heat.svg" alt="The local dispersion slope sets the velocity and its square enters the heat carried by one mode.">
</div>

**Follow one mode.** Use the same $4\ \mathrm{Å}$ chain. The orange tangent measures the slope in $\mathrm{THz}$ per unit of reduced wavevector. Multiplying by the period in nanometres gives the velocity in $\mathrm{nm}/\mathrm{ps}$, numerically equal to $\mathrm{km}/\mathrm{s}$. The lower bar is one term of the conductivity sum before division by volume and mesh size. Its units use the Boltzmann constant. We choose a lifetime by hand here to isolate its effect.

**Try it.** Reverse the wavevector. Then take the mode to the zone edge, where the tangent is horizontal. Finally compare the two branches at $20\ \mathrm{K}$ and $600\ \mathrm{K}$. A mode can carry little heat either because it is difficult to excite or because its energy barely travels. Which bar distinguishes these explanations?

### Beyond the RTA

A collision changes several mode populations at once. Normal processes conserve total crystal momentum. They can redistribute the heat current, but by themselves cannot relax a net crystal momentum. A finite lifetime for individual phonons therefore does not guarantee a finite conductivity. For example, Umklapp processes and boundaries can relax the momentum that normal collisions preserve. Treating every collision as a loss of current is one reason the RTA can underestimate conductivity.

The full solution of the linearized **Boltzmann equation** accounts for this. It balances the drift of phonons down the temperature gradient against collisions that scatter them out of *and into* each mode. With a symmetric **collision matrix** $M$ it reads

$$
\kappa_{\alpha\beta}=\frac{1}{N_q\Omega}\sum_{\lambda\lambda'}B_{\lambda\alpha}\,(M^{+})_{\lambda\lambda'}\,B_{\lambda'\beta},\qquad B_\lambda=\sqrt{C_\lambda}\,v_\lambda ,\qquad M=\mathrm{diag}(4\pi\Gamma)+A .
$$

Without $A$ this is the RTA, since the inverse of $4\pi\Gamma_\lambda$ is $\tau_\lambda$. The symmetric matrix $A$ couples the modes and describes scattering into them. It can have diagonal elements of its own, because a mode also couples to itself when the third phonon has the wavevector $2q$. $M^+$ is the pseudoinverse. It omits combinations of population deviations that the collisions cannot relax. If one of these combinations carries heat, the code raises an error.

The two predictions can differ substantially when normal collisions rapidly redistribute momentum while the processes that relax it are slow. [Transport](../TRANSPORT.md) explains the treatment of degenerate branches, symmetry and boundaries.

<div class="lab" data-lab="lbte">
<img src="../_static/lbte.svg" alt="Full LBTE versus RTA thermal conductivity and collision-matrix eigenvalues as a function of the Normal-to-Umklapp scattering ratio.">
</div>

*Two coupled phonon channels with momentum-conserving Normal rate $\gamma_N$ and resistive Umklapp rate $\gamma_U$. Left: full LBTE conductivity $B^T M^{-1} B$ (blue) versus RTA $\sum B_i^2 / M_{ii}$ (dashed orange) against $\gamma_N/\gamma_U$. Right: eigenvalues of the collision matrix $M$ and live conductivity comparison.*

**Try it.** Click **Pure Umklapp** ($\gamma_N = 0$): $M$ is diagonal and full LBTE matches RTA exactly. The two channels are a toy model, and its enhancement is not that of a real crystal. Then click **Hydrodynamic** ($\gamma_N \gg \gamma_U$): RTA collapses toward zero because it treats Normal collisions as resistive, while the full collision matrix keeps its collective drift eigenvalue pinned at $\lambda_\parallel = \gamma_U$ and preserves the heat current. Vary $v_2/v_1$ to see how velocity mismatch couples the heat current into the relative mode $\lambda_\perp = \gamma_U + \gamma_N$.

## Range of validity

* Perturbation theory requires $\Gamma_\lambda\ll f_\lambda$: a phonon must oscillate many times before it decays. Strongly anharmonic crystals and those near a phase transition need renormalized frequencies.
* Unstable harmonic modes have no phonon operators. The code raises an error when it meets one.
* The conductivity contains three-phonon scattering and, on request, [four-phonon](../TRANSPORT.md#four-phonon-scattering) and boundary scattering. Isotopes, defects, electrons and coherence between branches of different frequency are not included.
* Force constants are taken at one volume and do not depend on temperature.

## Summary

* Cubic terms let phonons decay and merge. The golden rule gives the half width $\Gamma$, and the lifetime is $1/(4\pi\Gamma)$.
* Two cubic vertices and one quartic vertex shift the frequency at the same order.
* In the RTA, each mode contributes in proportion to its heat capacity, squared velocity along the chosen direction and lifetime. The linearized Boltzmann equation also accounts for how collisions couple modes.

## Exercises

1. A phonon has $\Gamma=0.05\ \mathrm{THz}$ and the group velocity $5\ \mathrm{km}/\mathrm{s}$. Find its lifetime and mean free path.
2. In the infinite [chain](0-chain.md), the optical phonon at $\Gamma$ has frequency $13.23\ \mathrm{THz}$. Can two acoustic phonons with opposite wavevectors share that energy? At what mass ratio does energy conservation rule this out? Now reflect the chain through a light atom. Does the cubic interaction allow this decay?
3. The bubble shift of a mode is negative. At fixed cell volume, must its frequency fall as the temperature rises?

<details>
<summary>Solutions</summary>

**1.** $\tau=1/(4\pi\cdot0.05)=1.6\ \mathrm{ps}$. Since $5\ \mathrm{km/s}$ is $5\ \mathrm{nm/ps}$, the mean free path is $8\ \mathrm{nm}$.

**2. Energy and momentum.** The two phonons have equal frequencies, so each needs $6.62\ \mathrm{THz}$. The acoustic branch runs continuously from zero to $8.30\ \mathrm{THz}$. The required pair exists at reduced wavevectors near $\pm0.347$. In general, the squared optical angular frequency at $\Gamma$ is $2K(1/m_1+1/m_2)$. The square of twice the maximum acoustic angular frequency is $4\cdot2K/m_2=8K/m_2$. The first exceeds the second when $m_2>3m_1$. Energy conservation then forbids the decay.

**Symmetry.** Reflection reverses the $\Gamma$ optical displacement. It exchanges the two acoustic waves. Reflecting twice restores each wave, so any phase factors acquired in the exchange multiply to one. The product of the two acoustic amplitudes is even. Multiplying by the odd optical amplitude makes the whole cubic term odd. Its coefficient must vanish. **This decay is forbidden in the chain**, even when the energies match.

Why did chapter 0 find a nonzero cubic derivative? Its two zone-boundary patterns belong to *different* branches, one light and one heavy. Their product is odd, which is exactly what the optical pattern needs.

**3.** No. The parameter $\gamma$ describes the effect of a change in volume, which is excluded at fixed volume. What remains is the shift by bubble, tadpole and loop, and the loop can be positive.

</details>

**Further reading.** J. M. Ziman, *Electrons and Phonons* (Oxford University Press, 1960), for the Boltzmann equation. A. A. Maradudin and A. E. Fein, Phys. Rev. **128**, 2589 (1962), for the self-energy. A. Togo, $L$. Chaput and I. Tanaka, Phys. Rev. B **91**, 094306 (2015), for the formulas as they are used in phono3py.
