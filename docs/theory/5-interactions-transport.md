# 5. Interactions and transport

In a harmonic crystal phonons live forever. The cubic and quartic terms make them scatter. They acquire a finite linewidth, a shifted frequency and a finite thermal conductivity.

## Phonon operators

Quantization replaces the amplitude of each branch by creation and annihilation operators. On a mesh of $N_q$ integration points,

$$
u_{q\kappa\alpha}=\frac1{\sqrt{N_q}}\sum_j L_{\kappa\alpha,j}(q)\,\big(a_{qj}+a^\dagger_{-qj}\big),\qquad
L_{\kappa\alpha,j}(q)=\sqrt{\frac{\hbar}{2m_\kappa\,\omega_{qj}}}\;e_{\kappa\alpha,j}(q).
$$

$L$ is a zero-point displacement in Å. Inserting this in the energy expansion gives the interaction of $r$ phonons with the strength

$$
\Psi_{1\cdots r}=\frac{N_q^{1-r/2}}{r!}\;D_{q_1\cdots q_r}[L_1,\ldots,L_r],
$$

an energy in eV. The number $1/r!$ is part of $\Psi$. Other texts place it elsewhere, which changes the prefactors below. The mean occupation in thermal equilibrium is the Bose–Einstein function

$$
n_f=\frac1{e^{hf/k_BT}-1},\qquad f=\frac{\omega}{2\pi}.
$$

## Linewidth

At lowest order two processes limit the lifetime of a phonon $\lambda=(q,j)$ with frequency $f$. It can **decay** into two phonons, or **absorb** a thermal phonon and form a third one. Momentum is conserved up to a reciprocal vector. Fermi's golden rule gives the half width at half maximum in cyclic THz,

$$
\begin{aligned}
\Gamma_\lambda=\frac{18\pi}{h^2}\sum_{p,ab}|\Psi_{-\lambda,ab}|^2\Big\{&(1+n_a+n_b)\,\delta(f-f_a-f_b)\\
&+(n_a-n_b)\,\big[\delta(f+f_a-f_b)-\delta(f-f_a+f_b)\big]\Big\}.
\end{aligned}
$$

Phonon $a$ has the wavevector $p$ and phonon $b$ has $q-p$. All legs of $\Psi$ point inwards, so $-\lambda=(-q,j)$ makes the three wavevectors add up to zero. The first line is the `decay` part and the second the `collision` part of [`linewidth`](../SELF_ENERGY.md). At zero temperature only decay remains. At high temperature $n\approx k_BT/hf$, and $\Gamma$ grows linearly with $T$.

The delta functions are integrated with linear tetrahedra or replaced by Gaussians. A computed width must be converged with respect to the integration mesh, and with Gaussians also with respect to their width.

Factors of two are a frequent source of confusion.

| Quantity | In terms of $\Gamma$ (THz) |
|---|---|
| Full width at half maximum | $2\Gamma$ |
| Half width in angular frequency | $2\pi\Gamma$ rad/ps |
| Decay rate of the phonon *population* | $4\pi\Gamma$ in 1/ps |
| Lifetime | $\tau=1/(4\pi\Gamma)$ in ps |

## Frequency shift

The real part of the self-energy shifts the frequency. Three diagrams contribute at the same order in the displacement amplitude:

* the **bubble**, from two cubic vertices, usually negative,
* the **tadpole**, also from two cubic vertices, which describes the mean displacement of atoms with free coordinates,
* the **loop**, from one quartic vertex.

With $P(x)=x/(x^2+\epsilon^2)$ the bubble is

$$
\begin{aligned}
\Delta_\lambda^{\rm bubble}=\frac{18}{h^2}\sum_{p,ab}|\Psi_{-\lambda,ab}|^2\Big\{&(1+n_a+n_b)\big[P(f-f_a-f_b)-P(f+f_a+f_b)\big]\\
&+(n_a-n_b)\big[P(f+f_a-f_b)-P(f-f_a+f_b)\big]\Big\},
\end{aligned}
$$

The tadpole joins two cubic vertices by an optical mode $\nu$ at Γ,

$$
\Delta_\lambda^{\rm tadpole}=-\frac{36}{h^2}\sum_\nu\frac{\Psi_{-\lambda,\lambda,\nu}}{f_\nu}\Big[\sum_{pb}(2n_b+1)\,\Psi_{-b,b,\nu}\Big]^* .
$$

The bracket is proportional to the thermal force on the mode $\nu$. It vanishes when symmetry fixes all atomic positions, as in rocksalt and diamond. In both sums phonon $b$ has the wavevector $p$. The loop is

$$
\Delta_\lambda^{\rm loop}=\frac{12}{h}\sum_{pb}\Psi_{-\lambda,\lambda,-b,b}\,(2n_b+1).
$$

A single oscillator at zero temperature is a useful check. Its two cubic terms are $-24\Psi_3^2/(h^2f)$ and $-36\Psi_3^2/(h^2f)$, and the quartic term is $+12\Psi_4/h$, as in textbook perturbation theory. Fu's thesis prints $2n-1$ in the loop term of Eq. (5.5) and $\tau=1/\Gamma$ in Eq. (5.7). The formulas here differ from those on purpose. [The guide](../SELF_ENERGY.md) lists the differences.

These are shifts at a fixed cell. Thermal expansion changes the frequency as well, by about $-\gamma f\,\Delta\Omega/\Omega$. Bubble and loop often cancel in large part. A shift computed without the quartic term can therefore have the wrong sign.

## Thermal conductivity

A temperature gradient drives phonons with group velocity $v_\lambda=\partial\omega_\lambda/\partial k$. Each mode carries heat in proportion to its heat capacity,

$$
C_\lambda=k_B\,\frac{x^2e^x}{(e^x-1)^2},\qquad x=\frac{hf_\lambda}{k_BT}.
$$

The linearized Boltzmann equation balances drift and collisions. Its simplest solution, the **relaxation-time approximation** (RTA), treats every scattering event as a loss,

$$
\kappa^{\rm RTA}_{\alpha\beta}=\frac{1}{N_q\Omega}\sum_\lambda C_\lambda\,v_{\lambda\alpha}\,v_{\lambda\beta}\,\tau_\lambda .
$$

In reality a scattered phonon reappears in other modes. *Normal* processes, whose wavevectors add up to zero, conserve crystal momentum. They redistribute heat without resisting it. The full solution accounts for this with a symmetric **collision matrix** $M$,

$$
\kappa_{\alpha\beta}=\frac{1}{N_q\Omega}\sum_{\lambda\lambda'}B_{\lambda\alpha}\,(M^{+})_{\lambda\lambda'}\,B_{\lambda'\beta},\qquad B_\lambda=\sqrt{C_\lambda}\,v_\lambda ,\qquad M=\mathrm{diag}(4\pi\Gamma)+A .
$$

The rates $4\pi\Gamma_\lambda$ are added to the diagonal, and the symmetric matrix $A$ couples modes. $A$ can have diagonal elements of its own, because a mode also couples to itself when the third phonon has the wavevector $2q$. $M^+$ is the pseudoinverse. It leaves out modes without a scattering rate, and the code raises an error if one of them would carry heat. Without $A$ the RTA is recovered. The difference is small in many crystals at room temperature and large in crystals with strong bonds, such as diamond and graphene. [Transport](../TRANSPORT.md) explains the treatment of degenerate branches, symmetry and boundaries.

```python
import numpy as np
from irrephon.transport import heat_capacity

boltzmann = 8.617333262e-5
print((heat_capacity(np.array([1.0, 6.25, 25.0]), 300) / boltzmann).round(3))
```

```text
[0.998 0.921 0.304]
```

At 300 K the thermal energy $k_BT$ corresponds to 6.25 THz. Modes well below it carry the classical value $k_B$, and modes well above it hardly contribute.

## Range of validity

* Perturbation theory requires $\Gamma_\lambda\ll f_\lambda$. Strongly anharmonic crystals and those near a phase transition need renormalized frequencies.
* Unstable harmonic modes have no phonon operators. The code raises an error when it meets one.
* The conductivity contains three-phonon and optional boundary scattering. Isotopes, defects, electrons, four-phonon processes and coherence between branches of different frequency are not included.
* Force constants are taken at one volume and do not depend on temperature.
