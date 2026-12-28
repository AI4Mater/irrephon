# 6. Interactions and transport

**How long does a phonon live, and how well does the crystal conduct heat?**

In a harmonic crystal the energy of each normal mode is constant. Anharmonic terms transfer energy between the modes. A phonon then has a finite lifetime, and the lifetimes limit the thermal conductivity.

On a first reading, start with [three-phonon collisions](#three-phonon-collisions), [factors of two](#factors-of-two) and [thermal conductivity](#thermal-conductivity). In this chapter $h$ is Planck's constant and $\hbar=h/2\pi$.

## Phonon operators

Each mode is a harmonic oscillator with [energy levels](1-lattice-dynamics.md#vibrations-at-a-temperature) $(n+\frac12)hf$, where $n$ is the number of phonons. The annihilation operator removes one phonon and the creation operator adds one:

$$
a\,|n\rangle=\sqrt n\,|n-1\rangle,\qquad a^\dagger|n\rangle=\sqrt{n+1}\,|n+1\rangle .
$$

The displacement is a sum of both. On a mesh of $N_q$ integration points,

$$
u_{q\kappa\alpha}=\frac1{\sqrt{N_q}}\sum_j L_{\kappa\alpha,j}(q)\,\big(a_{qj}+a^\dagger_{-qj}\big),\qquad
L_{\kappa\alpha,j}(q)=\sqrt{\frac{\hbar}{2m_\kappa\,\omega_{qj}}}\;e_{\kappa\alpha,j}(q).
$$

The creation operator belongs to $-q$ because the displacements in real space are real, so that $u_q^\dagger=u_{-q}$. The eigenvectors at $q$ and $-q$ are chosen as complex conjugates. $L$ has the unit $\mathrm{Å}$. It is the zero-point displacement $\sqrt{\hbar/2m\omega}$ of an oscillator, multiplied by the eigenvector. Inserting $u$ in the energy expansion gives the interaction of $r$ phonons. Its strength is

$$
\Psi_{1\cdots r}=\frac{N_q^{1-r/2}}{r!}\;D_{q_1\cdots q_r}[L_1,\ldots,L_r],
$$

an energy in $\mathrm{eV}$. It is the force-constant tensor evaluated for the zero-point displacements of the phonons involved. The factor $1/r!$ is part of $\Psi$ here. Other texts place it elsewhere, which changes the prefactors below.

The power of $N_q$ has two sources. The energy of the whole crystal is $N_q$ times the energy per cell, and each displacement contributes $N_q^{-1/2}$. For $r=2$ the factors cancel, so harmonic frequencies do not depend on $N_q$.

In thermal equilibrium the mean number of phonons in a mode is the Bose–Einstein function

$$
n_f=\frac1{e^{hf/k_BT}-1},\qquad f=\frac{\omega}{2\pi}.
$$

At high temperature $n\approx k_BT/hf$, which is proportional to $T$.

## Three-phonon collisions

A cubic term contains three operators. To lowest order it leads to two kinds of process.

![Decay, absorption and Umklapp](../_static/scattering.svg)

*Left and middle: the two processes that limit the lifetime of the phonon $q$ (blue). Right: a sum of two wavevectors outside the Brillouin zone.*

* **Decay.** The phonon is replaced by two others, whose frequencies add up to its own.
* **Absorption.** The phonon and a thermal phonon are replaced by a third one. This process requires thermal phonons and does not occur at zero temperature.

Both conserve energy and, up to a reciprocal lattice vector, crystal momentum. For a given phonon, only the wavevectors $p$ on a surface in the Brillouin zone fulfil both conditions.

If the wavevectors add up exactly, the process is **normal**. If a reciprocal lattice vector is needed to return to the zone, it is **Umklapp**. Only Umklapp processes change the total crystal momentum. In the right-hand drawing two phonons that move to the right produce one that moves to the left.

<div class="lab" data-lab="umklapp">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*A square crystal. The shaded square is the Brillouin zone, and wavevectors are in units of the reciprocal lattice vectors.*

**Try it.** Drag the ends of the two wavevectors. If their sum lies in the shaded zone, the process is normal. If you move the sum across the edge, a reciprocal lattice vector is added and the orange arrow points to the opposite side.

**Symmetry is a third condition.** Even when both conservation laws are fulfilled, the coupling of the three modes can vanish by symmetry. Exercise 2 gives an example.

<div class="lab" data-lab="decay">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*The chain of chapter 0. Left: a decay conserves energy where the blue curve crosses the orange line. Right: the contributions of the two bonds to the cubic coupling at a crossing, drawn as arrows in the complex plane.*

**Try it.** At the initial mass ratio and $q=0$ energy is conserved, but the arrows cancel. Move $q$ slightly away from zero. The mirror no longer maps the wave onto itself, the cancellation is incomplete, and the decay is allowed. At equal masses an extra translation by half a cell can still forbid the coupling. Then return to $q=0$ and raise the mass ratio above 3. Now energy conservation forbids the decay as well.

### Linewidth

Fermi's golden rule gives the total rate of these processes. The spectral line of a state with a finite lifetime has a finite width. For the phonon $\lambda=(q,j)$ with frequency $f$ the half width at half maximum in cyclic $\mathrm{THz}$ is

$$
\begin{aligned}
\Gamma_\lambda=\frac{18\pi}{h^2}\sum_{p,ab}|\Psi_{-\lambda,ab}|^2\Big\{&(1+n_a+n_b)\,\delta(f-f_a-f_b)\\
&+(n_a-n_b)\,\big[\delta(f+f_a-f_b)-\delta(f-f_a+f_b)\big]\Big\}.
\end{aligned}
$$

Phonon $a$ has the wavevector $p$ and phonon $b$ has $q-p$. The wavevectors of $\Psi$ must add up to zero, or to a reciprocal lattice vector if they are folded back into the Brillouin zone. It therefore contains $-\lambda=(-q,j)$. The parts of the formula have the following meaning.

* $|\Psi|^2$ is the squared coupling, as in every golden rule.
* The delta functions express the conservation of energy.
* The first line is decay, the `decay` part of [`linewidth`](../SELF_ENERGY.md). The factor $1+n_a+n_b$ equals 1 at zero temperature, so a phonon can decay even then.
* The second line is absorption, the `collision` part. The factor $n_a-n_b$ is the rate of the process minus that of its reverse. It vanishes at zero temperature.
* At high temperature every $n$ is proportional to $T$, so $\Gamma$ grows linearly with $T$.

**The occupation factor of the decay.** The decay creates two phonons, at a rate proportional to $(1+n_a)(1+n_b)$. The reverse process removes them, with $n_an_b$. The difference is $1+n_a+n_b$.

The delta functions are integrated with linear tetrahedra or replaced by Gaussians. A computed width must be converged with respect to the integration mesh, and with Gaussians also with respect to their width.

### Factors of two

The word "linewidth" is used for several quantities. Check which one is meant before you compare with another code or an experiment.

| Quantity | In terms of $\Gamma$ ($\mathrm{THz}$) |
|---|---|
| Full width at half maximum | $2\Gamma$ |
| Half width in angular frequency | $2\pi\Gamma\ \mathrm{rad}/\mathrm{ps}$ |
| Decay rate of the phonon *population* | $4\pi\Gamma$ in $\mathrm{ps}^{-1}$ |
| Lifetime | $\tau=1/(4\pi\Gamma)$ in $\mathrm{ps}$ |

A Lorentzian line of half width $\Gamma$ belongs to an amplitude that decays at the rate $2\pi\Gamma$. The population is proportional to the squared amplitude, so it decays twice as fast, at $4\pi\Gamma$.

<div class="lab" data-lab="widths">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*Left: a Lorentzian of half width $\Gamma$, normalized to a peak of one. The orange segment is the full width $2\Gamma$. Right: the amplitude $e^{-2\pi\Gamma t}$ and the population $e^{-4\pi\Gamma t}$.*

**Try it.** Increase $\Gamma$. The line becomes wider and both curves decay faster. At every time the orange curve is the square of the teal one. The lifetime $\tau$ is the time in which the population decreases by a factor $e$.

## Frequency shift

*This section can be skipped on first reading.*

The interactions also shift the frequency. In second-order perturbation theory all intermediate states contribute to this shift, including those that do not conserve energy. Each term is divided by an energy difference. Three terms are of the same order. They are named after their Feynman diagrams, which [appendix A3](diagrams.md) explains:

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

Compared with the linewidth, energy denominators replace the delta functions. The tadpole joins two cubic vertices by an optical mode $\nu$ at $\Gamma$,

$$
\Delta_\lambda^{\rm tadpole}=-\frac{36}{h^2}\sum_\nu\frac{\Psi_{-\lambda,\lambda,\nu}}{f_\nu}\Big[\sum_{pb}(2n_b+1)\,\Psi_{-b,b,\nu}\Big]^* .
$$

In the tadpole and the loop, unlike in the bubble, phonon $b$ has the wavevector $p$, and $-b$ has $-p$. The bracket is proportional to the mean force of the thermal vibrations on the mode $\nu$. It vanishes when symmetry fixes all atomic positions, as in rocksalt and diamond. The loop is

$$
\Delta_\lambda^{\rm loop}=\frac{12}{h}\sum_{pb}\Psi_{-\lambda,\lambda,-b,b}\,(2n_b+1).
$$

A single oscillator at zero temperature is a check of the prefactors. Its two cubic terms are $-24\Psi_3^2/(h^2f)$ and $-36\Psi_3^2/(h^2f)$, and the quartic term is $+12\Psi_4/h$, as in textbook perturbation theory. Fu's thesis prints $2n-1$ in the loop term of Eq. (5.5) and $\tau=1/\Gamma$ in Eq. (5.7). The formulas here differ from these for reasons given in [the guide](../SELF_ENERGY.md).

These are shifts at a fixed cell. [Thermal expansion](5-strain.md#thermal-expansion) changes the frequency as well, by about $-\gamma f\,\Delta\Omega/\Omega$. Bubble and loop often cancel in large part. A shift computed without the quartic term can therefore have the wrong sign.

<div class="lab" data-lab="selfenergy">
<img src="../_static/selfenergy.svg" alt="Bubble, tadpole and quartic loop Feynman diagrams and the resulting shifted and broadened Lorentzian phonon spectral line.">
</div>

*Top: the three leading self-energy diagrams and their shifts in $\mathrm{THz}$. Bottom left: the harmonic line $f_0$ (dashed) and the anharmonic Lorentzian spectral function $A(f)=\frac{1}{\pi}\frac{\Gamma}{(f-f_0-\Delta)^2+\Gamma^2}$, drawn relative to its maximum and marking $\mathrm{FWHM}=2\Gamma$. Bottom right: signed shift contributions.*

**Try it.** Raise the temperature: at high $T$ the width and the shifts grow linearly. Then increase the quartic coupling $\Psi_4$. The positive loop first cancels the negative bubble and then reverses the sign of the net shift. Switch the **tadpole** on, as for a crystal with a free internal coordinate. Here it lowers the frequency further. In a real crystal it can have either sign.

## Anharmonic free energy

*This section can be skipped on first reading.*

The interactions also change the free energy of the crystal, and with it the entropy and the heat capacity. The leading correction at a fixed cell has the same three parts as the frequency shift: loop, tadpole and bubble.

**Loop.** In first-order perturbation theory the correction is the thermal average of the quartic energy. The average of four displacements of independent oscillators is a sum over the three ways to group them in pairs. Each pair $-\lambda,\lambda$ contributes $2n_\lambda+1$, so per primitive cell

$$
F_{\rm loop}=\frac{3}{N_q}\sum_{\lambda\mu}\Psi_{-\lambda,\lambda,-\mu,\mu}\,(2n_\lambda+1)(2n_\mu+1).
$$

**Tadpole and bubble.** The average of the cubic energy is zero, because the number of displacements is odd. It therefore contributes in second order, where each intermediate state is divided by its energy difference:

$$
\begin{aligned}
F_{\rm tadpole}&=-\frac{9}{N_q}\sum_\nu\frac{1}{hf_\nu}\Big|\sum_\lambda\Psi_{-\lambda,\lambda,\nu}\,(2n_\lambda+1)\Big|^2,\\
F_{\rm bubble}&=-\frac{6}{hN_q}\sum_{abc}|\Psi_{abc}|^2\left[\frac{(1+n_a)(1+n_b+n_c)+n_bn_c}{f_a+f_b+f_c}+3\,\frac{n_a(1+n_b+n_c)-n_bn_c}{f_b+f_c-f_a}\right].
\end{aligned}
$$

The optical modes $\nu$ are at $\Gamma$, and the wavevectors of $a$, $b$ and $c$ add up to a reciprocal lattice vector. Both cubic terms are negative. In the bubble the last numerator equals $(1+n_b+n_c)\,[n(f_a)-n(f_b+f_c)]$. It vanishes together with its denominator, so the sum needs no broadening $\epsilon$.

**Relation to the frequency shift.** The change of $N_qF$ with the occupation of one mode is $h\Delta_\lambda$, the shift of the previous section times $h$. Two consequences help in practice.

* **Entropy.** To leading order, the harmonic formula for the entropy with the shifted frequencies $f_\lambda+\Delta_\lambda$ gives the correct result.
* **Free energy.** The same replacement in the harmonic formula for $F$ is wrong. For the loop it gives $\frac{1}{N_q}\sum_\lambda(n_\lambda+\frac12)h\Delta_\lambda^{\rm loop}$, which is $2F_{\rm loop}$. The interaction of two modes shifts both frequencies and would be counted twice.

At high temperature $n\approx k_BT/hf$, and all three terms grow as $T^2$. With $F\approx-A\,T^2$, the entropy changes by $2AT$ and the heat capacity by the same amount, $C_V=-T\,\partial^2F/\partial T^2=2AT$. The harmonic $C_V$ approaches the constant $3n_ak_B$ per primitive cell, so at high temperature the interactions cause a change that is linear in $T$. The sign depends on the balance between the loop and the two negative cubic terms.

A single oscillator at zero temperature is again a check. The formulas give $F=3\Psi_4-11\Psi_3^2/(hf)$, the textbook result for the ground state. The bubble contributes $-2$ and the tadpole $-9$ to the factor $-11$. [Cowley (1963)](https://doi.org/10.1080/00018736300101333) derives the general theory. The function [`anharmonic_properties`](../SELF_ENERGY.md#free-energy-entropy-and-heat-capacity) evaluates these terms.

The terms also depend on the strain of the cell. Added to the quasiharmonic free energy, they change the [thermal expansion and the elastic constants](../QUASIHARMONIC.md#interactions-between-phonons).

## Self-consistent phonons

*This section can be skipped on first reading.*

Perturbation theory starts from stable harmonic phonons. In some crystals a harmonic mode is unstable, although the crystal exists at high temperature. Large vibrations then feel the quartic term, which holds the atoms back.

The idea is to replace the potential $V$ by the *best* harmonic one. Let $\Phi^{\rm eff}$ be trial force constants, and let $\langle\cdots\rangle$ denote the thermal average over the vibrations that they produce. The Gibbs–Bogoliubov inequality states that

$$
F\le F_{\rm harm}[\Phi^{\rm eff}]+\big\langle V-V_{\rm harm}[\Phi^{\rm eff}]\big\rangle .
$$

The right side has its minimum where the force constants equal the averaged second derivatives of the potential:

$$
\Phi^{\rm eff}=\Big\langle\frac{\partial^2V}{\partial u\,\partial u}\Big\rangle .
$$

The average depends on $\Phi^{\rm eff}$ itself, so the equation is solved by iteration. For a potential of fourth order the average is simple. The cubic term is linear in $u$ after two derivatives, and its average vanishes. The quartic term gives

$$
\Phi^{\rm eff}=\Phi+\tfrac12\,\Phi_4\langle uu\rangle ,
$$

where $\langle uu\rangle$ is the correlation of the displacements. With the harmonic $\langle uu\rangle$ on the right side this is the loop term of the [frequency shift](#frequency-shift). The self-consistent solution repeats the step with the new phonons.

**One oscillator.** Take the energy $\frac12kx^2+\frac1{24}\Phi_4x^4$ with $k<0$ at high temperature, where $\langle x^2\rangle=k_BT/k^{\rm eff}$. Then $k^{\rm eff}=k+\Phi_4k_BT/2k^{\rm eff}$, with the positive solution

$$
k^{\rm eff}=\frac{k}{2}+\sqrt{\frac{k^2}{4}+\frac{\Phi_4k_BT}{2}} .
$$

The effective spring is positive at every temperature and becomes stiffer when it is heated.

**Symmetry.** The average over a symmetric distribution keeps the symmetry of the crystal. $\Phi^{\rm eff}$ therefore has the same irreducible derivatives as $\Phi$, with values that depend on temperature. This holds to all orders of the potential, and the [guide](../THERMAL_PHONONS.md) uses it to obtain $\Phi^{\rm eff}$ from the forces in a few displaced supercells.

### Stability and the measured spectrum

Self-consistent frequencies are parameters of the best harmonic potential. The following two questions need one more step.

**Is the structure stable?** The self-consistent frequencies cannot tell. They are positive for every structure, because a mode with a small frequency has large vibrations, and these cost quartic energy. The structure is stable if the *free energy* rises when the average positions $\mathcal R$ of the atoms are displaced.

Displace the average positions by a small $\delta\mathcal R$. Three things happen.

1. The cubic forces change the effective force constants by $\Phi_3\,\delta\mathcal R$.
2. The phonons change with them, and so do the correlations $\langle uu\rangle$. Let $\mathcal L$ denote the change of the correlations per change of the force constants. Stiffer springs reduce the vibrations, so $\mathcal L$ is negative.
3. The quartic forces turn the change of $\langle uu\rangle$ into another change of the force constants, $\frac12\Phi_4\,\delta\langle uu\rangle$.

Together,

$$
\delta\langle uu\rangle=\mathcal L\left(\Phi_3\,\delta\mathcal R+\tfrac12\,\Phi_4\,\delta\langle uu\rangle\right).
$$

The restoring force has the harmonic form with $\Phi^{\rm eff}$, and the cubic term adds $\frac12\Phi_3\,\delta\langle uu\rangle$. Solving for $\delta\langle uu\rangle$ gives the second derivative of the free energy, first derived by [Bianco and co-workers](https://doi.org/10.1103/PhysRevB.96.014111):

$$
\frac{\partial^2F}{\partial\mathcal R\,\partial\mathcal R}=\Phi^{\rm eff}+\tfrac12\,\Phi_3\left[1-\tfrac12\,\mathcal L\,\Phi_4\right]^{-1}\mathcal L\,\Phi_3 .
$$

Without $\Phi_4$ the second term is the bubble at zero frequency. It is negative, so a structure can be unstable although all self-consistent frequencies are positive. A positive $\Phi_4$ makes the bracket larger than one and weakens the effect. In strongly anharmonic crystals the bubble alone can therefore predict an instability that does not exist, as [Monacelli](https://doi.org/10.1103/8611-5k5v) shows for $\mathrm{CsSnI_3}$. The [guide](../THERMAL_PHONONS.md#stability-of-the-structure) has an example with `free_energy_curvature`.

**Where are the peaks in a measured spectrum?** Cubic forces shift them. The shift is the real part of the bubble at the frequency of the phonon, calculated with self-consistent phonons. `shifted_phonons` adds it, see the [guide](../THERMAL_PHONONS.md#shifted-frequencies-in-linewidths-and-conductivity).

## Thermal conductivity

### Kinetic theory

For a gas of particles, kinetic theory gives $\kappa=\frac13C\,v\,\Lambda$ with the heat capacity per volume $C$, the speed $v$ and the mean free path $\Lambda=v\tau$. The same formula holds for each phonon mode with its own heat capacity, velocity and mean free path.

The velocity of a mode is its **group velocity** $v_\lambda=\partial\omega_\lambda/\partial k$, the slope of the dispersion. Flat optical branches therefore carry little heat. The heat capacity of a mode is

$$
C_\lambda=k_B\,\frac{x^2e^x}{(e^x-1)^2},\qquad x=\frac{hf_\lambda}{k_BT}.
$$

### Relaxation-time approximation

In the **relaxation-time approximation** (RTA) the population of each mode relaxes to local equilibrium independently of all other modes, with the time constant $\tau_\lambda$. The conductivity follows in three steps.

1. In one lifetime a phonon travels the distance $v_\lambda\tau_\lambda$. It therefore comes from a region whose temperature differs by $-\tau_\lambda\,v_\lambda\cdot\nabla T$.
2. The energy of the mode differs from local equilibrium by $-C_\lambda\tau_\lambda\,v_\lambda\cdot\nabla T$.
3. This energy moves with the velocity $v_\lambda$. The sum over all modes, divided by the volume, is the heat current $-\kappa\,\nabla T$.

The result is

$$
\kappa^{\rm RTA}_{\alpha\beta}=\frac{1}{N_q\Omega}\sum_\lambda C_\lambda\,v_{\lambda\alpha}\,v_{\lambda\beta}\,\tau_\lambda .
$$

In an isotropic crystal the average of $v_\alpha^2$ is $v^2/3$, as in the formula of kinetic theory. At high temperature $C_\lambda\to k_B$ and $\tau_\lambda\propto1/T$, so $\kappa\propto1/T$. Many insulators follow this law above room temperature.

```python
import numpy as np
from irrephon.harmonic.modes import heat_capacity

boltzmann = 8.617333262e-5
print((heat_capacity(np.array([1.0, 6.25, 25.0]), 300) / boltzmann).round(3))
```

```text
[0.998 0.921 0.304]
```

At $300\ \mathrm{K}$ the thermal energy $k_BT$ corresponds to $6.25\ \mathrm{THz}$. Modes well below it have the classical heat capacity $k_B$, and modes well above it contribute little.

<div class="lab" data-lab="heat">
<img src="../_static/heat.svg" alt="The local dispersion slope sets the velocity and its square enters the heat carried by one mode.">
</div>

*One mode of the $4\ \mathrm{Å}$ chain. The orange tangent is the slope. Multiplied by the period it gives the velocity in $\mathrm{nm}/\mathrm{ps}$, which equals $\mathrm{km}/\mathrm{s}$. The lower bar is the term of this mode in the conductivity sum, before division by volume and mesh size. The lifetime is chosen by hand.*

**Try it.** Reverse the wavevector. Then take the mode to the zone edge, where the tangent is horizontal. Finally compare the two branches at $20\ \mathrm{K}$ and $600\ \mathrm{K}$. A mode can carry little heat because its heat capacity is small or because its velocity is small. Which bar distinguishes the two cases?

### Beyond the RTA

A collision changes the populations of several modes. Normal processes conserve the total crystal momentum. They redistribute it among the modes. A heat current that carries crystal momentum therefore cannot decay to zero through normal processes alone. Umklapp processes, boundaries and defects can stop it. The RTA treats every collision as resistive, and this is one reason why it can underestimate the conductivity.

The full solution of the linearized **Boltzmann equation** does not make this approximation. It includes collisions that scatter phonons out of *and into* each mode. With a symmetric **collision matrix** $M$ it reads

$$
\kappa_{\alpha\beta}=\frac{1}{N_q\Omega}\sum_{\lambda\lambda'}B_{\lambda\alpha}\,(M^{+})_{\lambda\lambda'}\,B_{\lambda'\beta},\qquad B_\lambda=\sqrt{C_\lambda}\,v_\lambda ,\qquad M=\mathrm{diag}(4\pi\Gamma)+A .
$$

Without $A$ (here not the lattice matrix) this is the RTA, since the inverse of $4\pi\Gamma_\lambda$ is $\tau_\lambda$. The symmetric matrix $A$ couples the modes and describes scattering into them. It can have diagonal elements of its own, because a mode also couples to itself when the third phonon has the wavevector $2q$. $M^+$ is the pseudoinverse. It omits combinations of populations that collisions do not relax. If one of these combinations carries heat, the code raises an error.

The two results differ most when normal collisions are frequent and the others rare. [Transport](../TRANSPORT.md) explains the treatment of degenerate branches, symmetry and boundaries.

<div class="lab" data-lab="lbte">
<img src="../_static/lbte.svg" alt="Full LBTE versus RTA thermal conductivity and collision-matrix eigenvalues as a function of the Normal-to-Umklapp scattering ratio.">
</div>

*Two coupled phonon channels with momentum-conserving Normal rate $\gamma_N$ and resistive Umklapp rate $\gamma_U$. Left: full LBTE conductivity $B^T M^{-1} B$ (blue) versus RTA $\sum B_i^2 / M_{ii}$ (dashed orange) against $\gamma_N/\gamma_U$. Right: eigenvalues of the collision matrix $M$ and live conductivity comparison.*

**Try it.** Click **Pure Umklapp** ($\gamma_N=0$). $M$ is diagonal and both results agree. Then click **Hydrodynamic** ($\gamma_N\gg\gamma_U$). The RTA falls towards zero, because it treats normal collisions as resistive. In the full solution the common drift of both channels relaxes only at the rate $\lambda_\parallel=\gamma_U$, so the heat current remains. The size of the effect in this simple model is not that of a real crystal.

## Range of validity

* Perturbation theory requires $\Gamma_\lambda\ll f_\lambda$: a phonon must oscillate many times before it decays. Strongly anharmonic crystals and those near a phase transition need [self-consistent phonons](#self-consistent-phonons).
* Unstable harmonic modes have no phonon operators. Linewidths and shifts then need self-consistent phonons in place of the harmonic ones.
* The conductivity contains three-phonon scattering and, on request, [four-phonon](../TRANSPORT.md#four-phonon-scattering) and boundary scattering. Isotopes, defects, electrons and coherence between branches of different frequency are not included.
* Force constants are taken at one volume and do not depend on temperature.

## Summary

* Cubic terms lead to decay and absorption of phonons. The golden rule gives the half width $\Gamma$, and the lifetime is $1/(4\pi\Gamma)$.
* Two cubic vertices and one quartic vertex shift the frequency at the same order. The same three terms correct the free energy.
* In the RTA, each mode contributes in proportion to its heat capacity, squared velocity along the chosen direction and lifetime. The linearized Boltzmann equation also includes the coupling of the modes by collisions.

## Exercises

1. A phonon has $\Gamma=0.05\ \mathrm{THz}$ and the group velocity $5\ \mathrm{km}/\mathrm{s}$. Find its lifetime and mean free path.
2. In the infinite [chain](0-chain.md), the optical phonon at $\Gamma$ has frequency $13.23\ \mathrm{THz}$. Can it decay into two acoustic phonons with opposite wavevectors without violating energy conservation? Above which mass ratio does energy conservation forbid this? Now reflect the chain through a light atom. Does the cubic interaction allow this decay?
3. The bubble shift of a mode is negative. At fixed cell volume, must its frequency fall as the temperature rises?

<details>
<summary>Solutions</summary>

**1.** $\tau=1/(4\pi\cdot0.05)=1.6\ \mathrm{ps}$. Since $5\ \mathrm{km/s}$ is $5\ \mathrm{nm/ps}$, the mean free path is $8\ \mathrm{nm}$.

**2. Energy and momentum.** The two phonons have equal frequencies, so each needs $6.62\ \mathrm{THz}$. The acoustic branch runs continuously from zero to $8.30\ \mathrm{THz}$. The required pair exists at reduced wavevectors near $\pm0.347$. In general, the squared optical angular frequency at $\Gamma$ is $2K(1/m_1+1/m_2)$. The square of twice the maximum acoustic angular frequency is $4\cdot2K/m_2=8K/m_2$. The first exceeds the second when $m_2>3m_1$. Energy conservation then forbids the decay.

**Symmetry.** Reflection reverses the $\Gamma$ optical displacement. It exchanges the two acoustic waves. Reflecting twice restores each wave, so any phase factors acquired in the exchange multiply to one. The product of the two acoustic amplitudes is even. Multiplying by the odd optical amplitude makes the whole cubic term odd. Its coefficient must vanish. **This decay is forbidden in the chain**, even when the energies match.

Chapter 0 nevertheless found a nonzero cubic derivative. Its two zone-boundary patterns belong to *different* branches, one light and one heavy. Their product is odd, which is exactly what the optical pattern needs.

**3.** No. The parameter $\gamma$ describes the effect of a change in volume, which is excluded at fixed volume. What remains is the shift by bubble, tadpole and loop, and the loop can be positive.

</details>

**Further reading.** J. M. Ziman, *Electrons and Phonons* (Oxford University Press, 1960), for the Boltzmann equation. A. A. Maradudin and A. E. Fein, Phys. Rev. **128**, 2589 (1962), for the self-energy. A. Togo, L. Chaput and I. Tanaka, Phys. Rev. B **91**, 094306 (2015), for the formulas as they are used in phono3py.
