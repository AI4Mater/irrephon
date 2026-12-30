# 5. Strain and thermal expansion

**Why does a crystal expand when it is heated, and why does it become softer?**

Both effects are anharmonic: the phonon frequencies depend on the strain. The free energy of the phonons therefore also depends on the strain, and its minimum shifts with temperature. This chapter first calculates how the frequencies change with strain. Then it determines the strain at which the free energy is smallest.

## Strain

A **strain** is a symmetric $3\times3$ matrix $\varepsilon$ that changes the lattice $A$ to $(1+\varepsilon)A$.

| Strain | Example | Effect |
|---|---|---|
| Volume change | $\varepsilon_{xx}=\varepsilon_{yy}=\varepsilon_{zz}=0.01$ | Every length grows by $1\%$ and the volume by about $3\%$. |
| Stretch of one axis | $\varepsilon_{zz}=0.01$ | Lengths along $z$ grow by $1\%$. |
| Shear | $\varepsilon_{xy}=\varepsilon_{yx}=0.01$ | The angle between $x$ and $y$ shrinks by about $0.02$ radians. |

The matrix is symmetric because an antisymmetric part describes, to first order, a rotation of the crystal, which costs no energy. For larger deformations every change of the lattice can be written as a symmetric matrix $1+\varepsilon$ followed by a rotation.

### Strain as a displacement

Under a strain, an atom at $r$ moves by $\varepsilon r$. A strain is thus a displacement proportional to the position. Cubic force constants are the derivatives of the harmonic ones with respect to displacements, so they also give the derivative with respect to strain. For $\varepsilon=sE$ with a fixed symmetric matrix $E$ and an amplitude $s$,

$$
\frac{d\Phi_{1,2}}{ds}\bigg|_0=\sum_{3}\Phi_{1,2,3}\,v_3 ,\qquad v_{R\kappa}=E\,(r_{R\kappa}-r_1)+z_\kappa-z_1 .
$$

This is the chain rule, with $v_3$ the derivative of the displacement of atom 3 with respect to $s$. Positions are measured from atom 1. The acoustic sum rule permits this choice.

The vectors $z_\kappa$ describe **internal relaxation**. In a strained cell the atoms may no longer be in equilibrium, and they shift until the forces vanish:

$$
\sum_{2}\Phi_{1,2}\,v_2=0 \quad\text{for every atom 1}.
$$

Symmetry often makes $z=0$, for example under a volume change of rocksalt or diamond.

<div class="lab" data-lab="relaxation">
<img src="../_static/relaxation.svg" alt="Elastic energy versus internal atomic shift and clamped versus relaxed optical frequency curves on a dimerized chain.">
</div>

*A chain with alternating stiff ($K_1$) and soft ($K_2$) springs. Top: the internal forces $F_{\mathrm{int}}$ in the strained chain. Bottom left: energy against the internal shift $z$. Bottom right: optical frequency for clamped (dashed) and relaxed atoms.*

**Try it.** At $z=0$ both bonds stretch equally and a force remains on every atom. Click **Relax**. The stiff bond becomes shorter and the soft bond longer, until both have the same tension. The stiffness of the chain decreases, from the arithmetic mean $\frac12(K_1+K_2)$ to the harmonic mean $\frac{2K_1K_2}{K_1+K_2}$.

### Grüneisen parameters

At fixed reduced $q$ the phases $e^{2\pi iq\cdot R}$ do not change with strain. First-order perturbation theory then gives the change of a nondegenerate mode,

$$
\frac{d\omega_j^2}{ds}=e_j^\dagger\,\frac{d\mathcal D}{ds}\,e_j .
$$

In a degenerate set, diagonalize the matrix $e_i^\dagger\,(d\mathcal D/ds)\,e_j$ first. The **mode Grüneisen parameter** is the relative change of the frequency with the volume,

$$
\gamma_j=-\frac{d\ln\omega_j}{d\ln\Omega}.
$$

If $\gamma_j=2$, a volume increase of $1\%$ lowers the frequency by about $2\%$. For a general strain, each mode has one parameter per strain component, $\gamma_{j,kl}=-\partial\ln\omega_j/\partial\varepsilon_{kl}$.

<div class="lab" data-lab="strain">
<img src="../_static/strain.svg" alt="A stretched anharmonic spring has a shallower tension curve and a lower optical frequency.">
</div>

*The chain of chapter 0 with a period of $4\ \mathrm{Å}$. Left: the tension of a bond. The orange tangent is its stiffness. Right: the optical frequency at $\Gamma$. Dashed lines show a harmonic spring. In one dimension $\gamma$ refers to the length.*

**Try it.** A stretch by $1\%$ lowers the stiffness from $5$ to $4.4\ \mathrm{eV/Å^2}$. The frequency is proportional to its square root. Choose **Harmonic**, then reverse the sign of $g$. Which spring becomes stiffer under tension?

## Elastic energy

For atoms at rest in the strained crystal, the energy per cell of volume $\Omega$ is

$$
V(\varepsilon)=V_0+\frac{\Omega}{2}\sum_{ijkl}C_{ijkl}\,\varepsilon_{ij}\,\varepsilon_{kl}+\cdots
$$

The **elastic constants** $C$ are second derivatives with respect to strain, as force constants are second derivatives with respect to displacements. Symmetry reduces them in the same way: classify the strains by irreps and count the products that contain the identity. The strains of a cubic crystal belong to three different irreps, so three independent constants remain.

| Strain | Irrep | Stiffness for a strain of unit norm |
|---|---|---|
| Volume change | $A_{1g}$ | $C_{11}+2C_{12}=3B$ |
| One axis longer, the others shorter, same volume | $E_g$, two partners | $C_{11}-C_{12}$ |
| Shear | $T_{2g}$, three partners | $2C_{44}$ |

Here $B$ is the bulk modulus, and the two indices stand for pairs: $1=xx$, $2=yy$, $3=zz$, $4=yz$, $5=xz$, $6=xy$. The terms of third order in the strain, the elastic counterparts of cubic force constants, contain six numbers for crystals with all rotations and mirrors of the cube, such as rocksalt and diamond. Cubic crystals of lower symmetry can have eight.

## The quasiharmonic approximation

At a temperature, the crystal minimizes its *free* energy. The **quasiharmonic approximation** treats the phonons as harmonic at every strain, with frequencies that depend on the strain:

$$
F(T,\varepsilon)=V(\varepsilon)+\frac1{N_q}\sum_{qj}\left[\frac{hf_{qj}(\varepsilon)}2+k_BT\ln\left(1-e^{-hf_{qj}(\varepsilon)/k_BT}\right)\right].
$$

The first term has its minimum at zero strain. The second is smaller for lower frequencies, and thus usually for a larger volume. The minimum of the sum is therefore at a strain that depends on temperature.

<div class="lab" data-lab="expansion">
<img src="../_static/expansion.svg" alt="Free energy of the chain against strain at three temperatures, with minima that move to larger strain, and the strain at the minimum against temperature.">
</div>

*The chain of chapter 0 with $g=-15\ \mathrm{eV/Å^3}$. The minimum of the free energy moves to larger strain as the temperature rises.*

**Try it.** Raise the temperature and follow the minimum. Set $T=0$: why is the strain not zero? Then set $g=0$. The free energy of the vibrations no longer depends on the strain, and the length of the chain does not change with temperature.

The following code calculates the minimum. A strain $s$ stretches every spring of the chain by $sa/2$ and changes its stiffness to $K+g\,sa/2$. All frequencies are proportional to the square root of the stiffness.

```python
import numpy as np

K, g, a = 5.0, -15.0, 4.0            # eV/Å², eV/Å³, Å
light, heavy = 23.0, 35.5            # amu
h, kB = 4.135667696e-3, 8.617333e-5  # eV/THz, eV/K

q = (np.arange(100) + 0.5) / 100
total, product = K * (1 / light + 1 / heavy), K / np.sqrt(light * heavy)
root = np.sqrt(total**2 - 4 * product**2 * np.sin(np.pi * q) ** 2)
rest = 15.633302 * np.sqrt(np.concatenate([total - root, total + root]))  # both branches, THz

s = np.linspace(-0.005, 0.02, 2501)  # trial strains
stretch = s * a / 2                  # of each spring, Å
static = K * stretch**2 + g * stretch**3 / 3


def equilibrium(t):
    """Strain at the minimum of the free energy, and the curvature there."""
    f = rest[:, None] * np.sqrt(1 + g * stretch / K)
    modes = h * f / 2
    if t:
        modes = modes + kB * t * np.log(1 - np.exp(-h * f / (kB * t)))
    slope = np.gradient(static + modes.sum(axis=0) / len(q), s)
    strain = np.interp(0, slope, s)
    return strain, np.interp(strain, s, np.gradient(slope, s))


for t in (0, 100, 300, 600):
    strain, stiffness = equilibrium(t)
    print(f"{t:3d} K  length {a * (1 + strain):.4f} Å  stiffness {stiffness:.1f} eV")
```

```text
  0 K  length 4.0106 Å  stiffness 39.0 eV
100 K  length 4.0116 Å  stiffness 38.9 eV
300 K  length 4.0190 Å  stiffness 37.9 eV
600 K  length 4.0351 Å  stiffness 35.8 eV
```

At $0\ \mathrm{K}$ the chain is already longer than $4\ \mathrm{Å}$, because of the zero-point motion. It expands when it is heated, and its stiffness decreases from the static value $Ka^2/2=40\ \mathrm{eV}$.

## Thermal expansion

At the minimum the derivative of $F$ with respect to the strain is zero. To first order in the strain,

$$
\Omega\sum_{mn}C_{klmn}\,\varepsilon_{mn}=\frac1{N_q}\sum_{qj}hf_{qj}\left(\bar n_{qj}+\tfrac12\right)\gamma_{qj,kl}.
$$

The left side is the elastic stress, multiplied by the cell volume. On the right, each mode contributes its mean energy times its Grüneisen parameter. For a first estimate, take $f$ and $\gamma$ from the unstrained crystal. Only $\bar n$ then depends on the temperature, and the derivative gives the **thermal expansion** $\alpha_{mn}=\partial\varepsilon_{mn}/\partial T$, with the heat capacity $C_{qj}$ of each mode:

$$
\Omega\sum_{mn}C_{klmn}\,\alpha_{mn}=\frac1{N_q}\sum_{qj}C_{qj}\,\gamma_{qj,kl}.
$$

In a cubic crystal only the volume changes, and the equations reduce to one:

$$
\alpha_V=\frac{1}{N_q\,\Omega\,B}\sum_{qj}C_{qj}\,\gamma_{qj}=\frac{\bar\gamma\,C_V}{\Omega B}.
$$

Here $C_V$ is the heat capacity per cell and $\bar\gamma$ the average of the mode parameters, weighted by the heat capacities. The chain obeys the same rule, with $\gamma=-ga/4K=3$ for every mode and the static stiffness of $40\ \mathrm{eV}$ in place of $\Omega B$:

```python
for t in (50, 100, 200, 300):
    x = h * rest / (kB * t)
    capacity = kB * (x**2 * np.exp(x) / (np.exp(x) - 1) ** 2).sum() / len(q)
    exact = (equilibrium(t + 5)[0] - equilibrium(t - 5)[0]) / 10
    print(f"{t:3d} K  formula {1e6 * 3 * capacity / 40:4.1f}  from the minimum {1e6 * exact:4.1f} per 10^6 K")
```

```text
 50 K  formula  2.3  from the minimum  2.4 per 10^6 K
100 K  formula  4.9  from the minimum  5.2 per 10^6 K
200 K  formula  9.0  from the minimum  9.7 per 10^6 K
300 K  formula 10.9  from the minimum 11.9 per 10^6 K
```

* **The expansion is proportional to the heat capacity.** It vanishes at $T=0$ and becomes constant when all modes are excited.
* **The formula is of first order.** The expansion found from the minimum is larger, because the stretched chain is softer.
* **Crystals that are not cubic can also change their shape.** The elastic constants couple the axes, so a crystal such as graphite can shrink along one direction while it expands along another.

## Elastic constants at finite temperature

The elastic constants at a temperature are the second derivatives of $F$, taken at the new equilibrium. They differ from the static ones for two reasons: the crystal has expanded, and the phonon part of $F$ has a curvature of its own.

There are two kinds. In a slow deformation the temperature stays constant, and the **isothermal** elastic constants apply. In a sound wave the deformation is too fast for heat to flow. The temperature then changes with the strain, and the **adiabatic** elastic constants apply. The crystal is then at least as stiff against every strain:

$$
C^{\rm ad}_{ijkl}=C^{\rm iso}_{ijkl}+\frac{T}{\Omega\,C_\varepsilon}\,b_{ij}\,b_{kl},\qquad b_{ij}=\frac1{N_q}\sum_{\lambda}C_\lambda\,\gamma_{\lambda,ij},
$$

where $\lambda$ runs over all modes $(q,j)$ and $C_\varepsilon$ is the heat capacity per cell at fixed strain. In a cubic crystal $b$ has only equal diagonal elements, so $C_{11}$ and $C_{12}$ grow by the same amount and $C_{44}$ stays the same. Compare calculated values with ultrasound measurements in the adiabatic form.

The heat capacity also has two kinds. At constant pressure the crystal expands when it is heated, which requires additional energy. In a cubic crystal $C_p-C_V=T\,\Omega\,B\,\alpha_V^2\ge0$.

## What has to be calculated

The order of a term is the number of its displacements and strains together.

| Term | Order | Needed for |
|---|---|---|
| $\Phi$, $C$ | 2 | Phonons and static elastic constants |
| $\partial\Phi/\partial\varepsilon$, third-order elastic terms | 3 | Expansion and softening to first order |
| $\partial^2\Phi/\partial\varepsilon^2$, fourth-order elastic terms | 4 | Expansion and elastic constants at higher temperature |

The strain derivatives of $\Phi$ can be found in two ways.

* **From anharmonic force constants.** The first derivative follows from the cubic ones, as above. For atoms that do not relax, the second is $\Phi_4[v,v]$ and the third $\Phi_5[v,v,v]$. See [Grüneisen parameters](../GRUNEISEN.md) and [higher strain derivatives](../HIGHER_STRAIN.md).
* **From strained cells.** Repeat the harmonic calculation at a few strains. Symmetry tells which ones are needed: seven cells for all derivatives up to the second in a cubic crystal. See [thermal expansion and elastic constants](../QUASIHARMONIC.md).

A comparison of the two results tests both calculations.

If only the volume changes, a few volumes are enough. This gives the expansion of cubic crystals. Elastic constants, and the expansion of most other crystals, need more strains. The general form is due to Mathis, Khanolkar, Fu and coworkers, [Phys. Rev. B **106**, 014314 (2022)](https://doi.org/10.1103/PhysRevB.106.014314).

## Limits of the approximation

Phonon frequencies change with temperature for two reasons: the crystal expands, and the phonons interact with one another. The quasiharmonic approximation contains only the first. The second, the subject of [chapter 6](6-interactions-transport.md), becomes more important as the temperature rises. It also changes the free energy. If this [anharmonic free energy](6-interactions-transport.md#anharmonic-free-energy) is known at several strains, it can be added to $F(T,\varepsilon)$, and the minimum then contains both effects. The [guide](../QUASIHARMONIC.md#interactions-between-phonons) explains how. The approximation also fails when a mode is unstable at one of the strains in question. Then the free energy at each strain can come from [self-consistent phonons or from sampling](7-self-consistent-phonons.md), see the [guide](../QUASIHARMONIC.md#crystals-with-unstable-phonons).

## Summary

* A strain is a displacement proportional to the position, so cubic force constants give the Grüneisen parameters.
* Elastic constants are second derivatives of the energy with respect to strain. Symmetry reduces them as it reduces force constants.
* In the quasiharmonic approximation the crystal minimizes $V(\varepsilon)$ plus the free energy of phonons that depend on $\varepsilon$.
* Every mode contributes its energy times its Grüneisen parameter to the thermal stress, and its heat capacity times its Grüneisen parameter to the thermal expansion.
* Sound waves measure the adiabatic elastic constants.

## Exercises

1. A mode has the frequency $10\ \mathrm{THz}$ and $\gamma=1.5$. What is its frequency after the lattice constant of a cubic crystal has grown by $0.5\%$?
2. Suppose that no frequency of a crystal depends on the strain. What are its thermal expansion and the temperature dependence of its elastic constants? Does it have zero-point motion?
3. At high temperature every mode has the heat capacity $k_B$. Find the first-order expansion coefficient of the chain and compare it with the table above.
4. A cubic crystal has $\bar\gamma=2$, a heat capacity of $7k_B$ per cell and a cell volume of $42\ \mathrm{Å^3}$. By how much do the adiabatic and isothermal $C_{11}$ differ at $300\ \mathrm{K}$? Use $1\ \mathrm{eV/Å^3}=160.2\ \mathrm{GPa}$.

<details>
<summary>Solutions</summary>

**1.** The volume grows by $1.5\%$, so the frequency falls by about $1.5\times1.5\%=2.25\%$, to $9.78\ \mathrm{THz}$.

**2.** The free energy of the phonons does not depend on the strain. The crystal does not expand, and its elastic constants keep their static values at every temperature. It still has zero-point motion, which adds a constant to the energy.

**3.** The chain has two modes per cell, so $\alpha=2k_B\gamma/40\ \mathrm{eV}=2\cdot8.617\times10^{-5}\cdot3/40=12.9\times10^{-6}\ \mathrm{K^{-1}}$. The formula approaches this value from below as more modes are excited.

**4.** For a cubic crystal $b_{11}=\bar\gamma\,C_V$, so the difference is $T\bar\gamma^2C_V/\Omega$. This is $300\cdot4\cdot7\cdot8.617\times10^{-5}/42=0.0172\ \mathrm{eV/Å^3}=2.8\ \mathrm{GPa}$.

</details>
