# A3. Phonon diagrams

**What do propagator, self-energy, loop, bubble and tadpole mean?**

*This appendix supplements [chapter 6](6-interactions-transport.md). You need it to read papers and manuals that use the language of many-body theory.*

Perturbation theory of anharmonic crystals produces many terms. A **Feynman diagram** is a drawing that stands for one of them. This appendix explains the drawings with a driven oscillator and a few springs.

## Propagator

Take one normal mode with the angular frequency $\omega_0$ and a normal coordinate that includes the mass. A small periodic force of frequency $\omega$ drives it. The equation of motion gives

$$
\text{amplitude}=\frac{\text{force}}{\omega_0^2-\omega^2}.
$$

The **propagator**, or **Green function**, is this response up to the sign:

$$
\mathcal G_0(\omega)=\frac{1}{\omega^2-\omega_0^2}.
$$

It diverges at $\omega=\omega_0$. The poles of the propagator are the frequencies of the phonons. In a crystal with several branches $\omega_0^2$ becomes the dynamical matrix $\mathcal D(q)$, and the propagator is a matrix.

## Self-energy

Interactions change the response. Everything that they add to $\omega_0^2$ is called the **self-energy** $\Pi(\omega)$:

$$
\mathcal G(\omega)=\frac{1}{\omega^2-\omega_0^2-\Pi(\omega)} .
$$

This is the **Dyson equation**. Expanded in powers of $\Pi$ it is a geometric series,

$$
\mathcal G=\mathcal G_0+\mathcal G_0\,\Pi\,\mathcal G_0+\mathcal G_0\,\Pi\,\mathcal G_0\,\Pi\,\mathcal G_0+\cdots .
$$

![A thick line equals a thin line plus a thin line with one, two and more self-energies](../_static/dyson.svg)

*The Dyson equation as a drawing. A thin line is the harmonic propagator $\mathcal G_0$ and a thick line the full propagator $\mathcal G$, also called the **dressed** propagator.*

For a small self-energy the pole moves to $\omega\approx\omega_0+\Pi/2\omega_0$. The self-energy is complex, and its two parts are the quantities of chapter 6:

$$
\frac{\Pi(\omega_0)}{2\omega_0}=2\pi\,(\Delta-i\Gamma).
$$

* The **real part** is the shift $\Delta$ of the frequency.
* The **imaginary part** is the half width $\Gamma$, which gives the lifetime.

Papers differ in the definition. Many write $\Sigma$ for the self-energy, include the factor $1/2\omega_0$ in it, or use the opposite sign.

## How to read a diagram

![A line, a cubic vertex, a quartic vertex and a closed line](../_static/diagram_parts.svg)

*The parts of a diagram.*

* A **line** is a phonon, that is, a propagator with a wavevector and a branch. Some papers draw wavy lines.
* A **vertex** is an interaction. Three lines meet at a cubic vertex $\Phi_3$ and four at a quartic vertex $\Phi_4$. The wavevectors at a vertex add up to a reciprocal lattice vector.
* The two **external legs** belong to the phonon whose self-energy is calculated.
* **Internal lines** stand for all other phonons. Their wavevectors and branches are summed over.
* A line that **starts and ends at the same vertex** is a correlation $\langle uu\rangle$ of the displacements. For each mode it is proportional to $2n+1$.

A numerical prefactor counts the ways to connect the lines. Take $V=\frac1{24}\Phi_4x^4$ and close two of the four legs. The first external leg can be any of the 4 legs and the second any of the remaining 3, so the prefactor is $\frac{4\cdot3}{24}=\frac12$. The result is $\frac12\Phi_4\langle x^2\rangle$, which is also the average of the second derivative of $V$.

## Loop, tadpole and bubble

![The loop, the tadpole, the bubble and the sunset](../_static/diagrams.svg)

*Self-energy diagrams. The first three contain one closed circuit and the last one contains two.*

The meaning of the first three can be derived with springs. Take the classical oscillator

$$
V(x)=\tfrac12kx^2+\tfrac16\Phi_3x^3+\tfrac1{24}\Phi_4x^4
$$

at high temperature, where $\langle x^2\rangle=k_BT/k$. How stiff is it against a slow displacement of its average position?

**Loop.** The quartic term changes the curvature by $\frac12\Phi_4x^2$. On average the spring constant changes by

$$
\tfrac12\Phi_4\langle x^2\rangle=\frac{\Phi_4k_BT}{2k}.
$$

**Tadpole.** The cubic term exerts the average force $-\frac12\Phi_3\langle x^2\rangle$. It moves the average position to $\bar x=-\Phi_3k_BT/2k^2$. At the new position the curvature differs by

$$
\Phi_3\,\bar x=-\frac{\Phi_3^2k_BT}{2k^2}.
$$

**Bubble.** Displace the average position by a small $\delta$. The curvature changes by $\Phi_3\delta$, and therefore $\langle x^2\rangle$ changes by $-\Phi_3\delta\,k_BT/k^2$. The average cubic force changes with it. This changes the spring constant by

$$
\tfrac12\Phi_3\left(-\frac{\Phi_3k_BT}{k^2}\right)=-\frac{\Phi_3^2k_BT}{2k^2}.
$$

All three are proportional to $k_BT$. They must therefore be calculated together. The exact spring constant is $k_BT$ divided by the variance of $x$, which a numerical integral confirms:

```python
import numpy as np

k, cubic, quartic, kT = 5.0, 4.0, 30.0, 0.005
x = np.linspace(-2, 2, 100001)
p = np.exp(-(k * x**2 / 2 + cubic * x**3 / 6 + quartic * x**4 / 24) / kT)
p /= p.sum()
variance = (p * x**2).sum() - (p * x).sum() ** 2
loop = quartic * kT / (2 * k)
tadpole = bubble = -(cubic**2) * kT / (2 * k**2)
print(f"exact {kT / variance - k:.5f}, diagrams {loop + tadpole + bubble:.5f}")
```

```text
exact 0.01179, diagrams 0.01180
```

In a crystal the diagrams have the same meaning.

| Diagram | Vertices | Meaning | Contributes to |
|---|---|---|---|
| Loop | one $\Phi_4$ | curvature averaged over the vibrations of all phonons | shift |
| Tadpole | two $\Phi_3$ | the atoms move to new average positions | shift, if symmetry leaves positions free |
| Bubble | two $\Phi_3$ | the phonon turns into two others and back, or is scattered by a thermal phonon | shift and three-phonon linewidth |
| Sunset | two $\Phi_4$ | the same with three other phonons | shift and four-phonon linewidth |

**Only some diagrams give a width.** In the loop and the tadpole the frequency $\omega$ of the external phonon does not pass through the closed line. They are real and do not depend on $\omega$. In the bubble $\omega$ is shared by two lines. If two real phonons can take over the energy and the wavevector, the bubble has an imaginary part, and the phonon decays. The golden rule of [chapter 6](6-interactions-transport.md#linewidth) is this imaginary part.

**Counting circuits.** At high temperature each closed circuit contributes a factor $T$. The sunset has two, so the four-phonon linewidth grows as $T^2$ and the three-phonon linewidth as $T$.

## Self-consistent phonons in diagrams

In first-order perturbation theory the closed line of the loop is a harmonic phonon. In [self-consistent phonons](6-interactions-transport.md#self-consistent-phonons) it is the dressed phonon itself:

$$
\Phi^{\rm eff}=\Phi+\tfrac12\,\Phi_4\langle uu\rangle_{\rm eff}.
$$

Inserting the equation into itself gives loops on loops, to all orders.

![A loop with a thick line is a sum of loops on loops, and bubbles joined by quartic vertices form a chain](../_static/dressed.svg)

*Top: the self-consistent loop. Bottom: the chain of bubbles in the curvature of the free energy.*

The same idea for electrons is the Hartree–Fock method: each particle moves in the average field of all others.

Self-consistent phonons contain neither the bubble nor the sunset. They have no linewidth. Both are added afterwards, with dressed lines. For the [stability of a structure](6-interactions-transport.md#stability-and-the-measured-spectrum), the bubbles also form a chain with quartic vertices between them. This is again a geometric series, and its sum is the factor $[1-\frac12\mathcal L\Phi_4]^{-1}$ in chapter 6.

## Avoiding double counting

Each diagram may be included once. Before you add a correction, ask what the phonons already contain.

| Phonons from | Contain already | May be added |
|---|---|---|
| harmonic force constants | none | loop, tadpole, bubble |
| `scph_from_force_constants` | loop | tadpole, bubble |
| `scph_from_forces` | loop, and the same average of all higher orders | tadpole, bubble |
| self-consistent phonons at relaxed average positions | loop, tadpole | bubble |
| a fit to molecular dynamics at its average positions | loop, tadpole, static bubble | bubble minus its value at $\omega=0$ |

The last row follows from the distribution of the atoms. In molecular dynamics the atoms feel the cubic forces, so their displacements already contain the static effect of the bubble, as [Monacelli](https://doi.org/10.1103/8611-5k5v) shows. The [guide](../THERMAL_PHONONS.md#methods-for-self-consistent-phonons) compares the methods and programs.

## Summary

* A line is a phonon and a vertex is an anharmonic force constant. Internal lines are summed over.
* The self-energy is what the interactions add to $\omega_0^2$. Its real part shifts the frequency, and its imaginary part gives the linewidth.
* The loop averages the curvature, the tadpole moves the atoms, and the bubble couples a phonon to pairs of others.
* Self-consistent phonons contain the loop to all orders.

## Exercises

1. Which of the diagrams loop, tadpole and bubble contribute to the frequencies of diamond at a fixed cell?
2. Find the prefactor of the term $\frac1{720}\Phi_6x^6$ in the averaged curvature by counting legs. For a Gaussian distribution $\langle x^4\rangle=3\langle x^2\rangle^2$. Which diagram is it?

<details>
<summary>Solutions</summary>

**1.** Loop and bubble. Symmetry fixes the positions of the atoms, so the average force on them vanishes, and with it the tadpole.

**2.** The two external legs can be chosen in $6\cdot5=30$ ways, which gives $\frac{30}{720}\Phi_6\langle x^4\rangle=\frac1{24}\Phi_6\langle x^4\rangle=\frac18\Phi_6\langle x^2\rangle^2$. The remaining four legs are closed in pairs, so the diagram is one vertex with two loops.

</details>

**Further reading.** [Cowley (1963)](https://doi.org/10.1080/00018736300101333) derives the diagrams for crystals. [Tadano and Tsuneyuki (2015)](https://doi.org/10.1103/PhysRevB.92.054301) derive self-consistent phonons from the Dyson equation, and [Monacelli and co-workers (2021)](https://arxiv.org/abs/2103.03973) from the free energy.
