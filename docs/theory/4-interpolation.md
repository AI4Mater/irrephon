# 4. Interpolation

**How do we obtain phonons at arbitrary wavevectors from calculations on a coarse mesh?**

## From the mesh to real space

The force constants on a mesh of $n$ wavevectors are equivalent to the real-space force constants of a periodic supercell of $n$ cells. The two are related by an inverse Fourier transform,

$$
\Phi_{0,R_2\cdots R_N}=\frac1{n^{N-1}}\sum_{q_2\cdots q_N}D_{q_1\cdots q_N}\;e^{-2\pi i(q_2\cdot R_2+\cdots+q_N\cdot R_N)},\qquad q_1=-(q_2+\cdots+q_N).
$$

From the real-space force constants, $\Phi(q)$ follows at *any* wavevector. This is **Fourier interpolation**. It assumes that the interaction between distant atoms is negligible.

**The inverse is not unique.** In a supercell of two cells, a force constant between cell 0 and cell 1 has the same phase factor at $q=0$ and $q=\frac12$ as one between cell 0 and cell 3. At $q=\frac14$ the factors are $+i$ and $-i$. The example uses a force constant of 5:

```python
import numpy as np

for q in (0, 0.5, 0.25):
    phases = np.exp(2j * np.pi * q * np.array([1, 3]))
    print(q, "imaginary parts:", np.rint(5 * phases.imag).astype(int))
```

```text
0 imaginary parts: [0 0]
0.5 imaginary parts: [0 0]
0.25 imaginary parts: [ 5 -5]
```

The mesh determines only the **sum** of the force constants over all periodic copies. The interpolation has to distribute this sum over the copies. The values on the mesh do not depend on the choice and cannot test it.

### Nearest periodic copies

Force constants decrease with distance, so the sum is assigned to the *closest* copy of the atom. If several copies are equally close, each receives an equal share. This preserves the symmetry of the crystal.

At second order the interpolated matrix is

$$
\Phi(q)=\sum_{R}\Phi_{0,R}\,\frac1{|\mathcal I_R|}\sum_{R'\in\mathcal I_R}e^{2\pi i\,q\cdot R'},
$$

where $\mathcal I_R$ is the set of closest copies for the pair of atoms in question. At mesh points all copies have the same phase, so the interpolation returns the measured value exactly. Between them it is accurate if interactions beyond this distance are negligible.

<div class="lab" data-lab="wignerseitz">
<img src="../_static/wignerseitz.svg" alt="Two-dimensional Wigner-Seitz cells for a 4x4 square supercell and a 3x3 hexagonal supercell showing tied shortest images on the cell boundary.">
</div>

*Blue shaded region: the Wigner–Seitz cell of the supercell around anchor $0$. White circles: periodic copies $R + Sm$ of the chosen cell shift $R$. Orange arrows: the shortest image set $\mathcal{I}_R$.*

**Try it.** Click **Interior**, **Boundary tie** and **Corner tie**, and switch between the square $4\times 4$, hexagonal $3\times 3$ and sheared $4\times 4$ lattices. On a boundary or corner, several copies are at the same distance, and each has the weight $1/|\mathcal{I}_R|$. When the copies form opposite pairs, their combined factor is real. A single copy would give a wrong imaginary part. Now try $R=(2,1)$ on the square lattice, where the two copies are not opposite. On the sheared lattice the shortest images are determined by the Cartesian distance $\|AR'\|$, not by the integer coordinates.

![Interpolated branches of the chain from supercells of 2, 4 and 8 cells](../_static/folding.svg)

*The chain of [chapter 0](0-chain.md#between-the-mesh-points) with long springs. All measured points are exact. The curves between them become correct when the supercell is large enough.*

<div class="lab" data-lab="interpolation">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*The same chain. The table lists the force constants that the inverse transform returns. A cross marks a wrong one.*

**Try it.** Start with three cells and the longest spring. The dots lie on the exact curve, but the blue curve is wrong. The table shows to which shorter force constant the missing one was added. The acoustic branch even has imaginary frequencies, drawn below zero. The chain is stable, so this instability is an artefact of the small supercell. Then add cells until every cross disappears. For comparison, set the longest spring to $1\tfrac{1}{2}$ cells. Without the longer springs the exact chain itself is unstable, and a larger supercell does not change this.

In practice, calculate the dispersion with two meshes and compare. Do this in particular before you trust an unstable mode between mesh points. Agreement is evidence of convergence, although both meshes can miss the same long-range interaction.

### Third order and higher

An interaction of three atoms needs a reference atom, the *anchor*, from which the nearest images of the other two are determined. If the interactions reach the supercell boundary, the tensor between mesh points depends on which atom is the anchor. There are three ways to combine the results for the $N$ possible anchors.

| Combination | Exchange of legs | Acoustic sum rule | Remark |
|---|---|---|---|
| Equal average over the $N$ anchors | exact | can be violated | |
| *Weighted* average | exact | exact | Weights depend on the wavevectors. A leg at $\Gamma$ gets no weight as anchor when another leg is away from $\Gamma$ |
| *Symmetric* packing | exact | exact | Averages equally and then projects uniform translations out of every leg. This also changes long-wavelength acoustic terms |

When one acoustic wavevector approaches $\Gamma$ and the others stay finite, the weighted average preserves the leading coupling that the symmetric projection can remove. If all wavevectors approach $\Gamma$ together, the weights depend on the direction of approach. The [cubic](../GRUNEISEN.md) and [general](../ORDER_INTERPOLATION.md) guides describe the options.

<div class="lab" data-lab="anchors">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*Incoming wavevectors $(0.30,\,-0.30-\varepsilon,\,\varepsilon)$. The bar is the anchor weight of that leg for one shortest lattice vector, $w_i\propto\sin^2(\pi q_i)$.*

**Try it.** At $\varepsilon=0$ the third leg is at $\Gamma$ and its weighted anchor weight is exactly zero. The other two share the average equally. An equal average would still give the $\Gamma$ leg the weight $1/3$. Fu's first anchor uses only the first leg, with weights $1,0,0$. In this example that leg is not at $\Gamma$. The symmetric packing is not another set of weights: after the equal average, it subtracts the phased rigid displacement from every leg, and that subtraction also removes the change that is linear in a small momentum.

## Polar crystals

In polar insulators such as NaCl the interaction between distant atoms is *not* negligible. A displaced ion creates an electric dipole, and the force constants between dipoles decrease only as $1/r^3$.

### Why longitudinal modes are higher

![Transverse and longitudinal waves in an ionic crystal](../_static/loto.svg)

*Positive and negative ions move against each other. The wave runs to the right.*

Consider a cubic crystal with isotropic effective charges. In a transverse optical wave the ions move perpendicular to the direction of propagation, and no charge density appears. In a longitudinal wave the polarization changes along the direction of propagation. This creates layers of positive and negative charge and an electric field. The field increases the restoring force on the ions, so the longitudinal optical (LO) frequency is higher than the transverse (TO) one. This is the **LO–TO splitting**.

<div class="lab" data-lab="loto">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*Small blue ions are positive and large orange ions negative. The shading shows the sign of the charge density. The frequencies are those of the model crystal in exercise 2.*

**Try it.** Compare the shading of the two waves. Then change the Born charge and the electronic dielectric constant. Only the LO frequency changes. A large $\varepsilon_\infty$ means strong screening, which weakens the field and reduces the splitting.

The effect remains for arbitrarily long waves. The limit of $\Phi(q)$ for $q\to0$ therefore depends on the *direction* in which $\Gamma$ is approached. Such a function is called **nonanalytic**. A finite supercell with periodic boundaries has no macroscopic field, and misses it.

### The formula

Two quantities are needed, and density functional codes compute both. The **Born effective charge** tensor $Z_\kappa$ gives the dipole per unit displacement of atom $\kappa$. The high-frequency **dielectric tensor** $\varepsilon_\infty$ describes how the electrons screen the field. For a Cartesian direction $\hat k$ of approach,

$$
\Phi^{\rm NA}_{\kappa\alpha,\kappa'\beta}(\hat k)=\frac{4\pi e^2}{\Omega}\,
\frac{(\hat k\cdot Z_\kappa)_\alpha\,(\hat k\cdot Z_{\kappa'})_\beta}{\hat k\cdot\varepsilon_\infty\,\hat k},
\qquad e^2=14.39965\ \mathrm{eV\,Å},
$$

with the volume $\Omega$ of the primitive cell. The numerator contains the dipoles along $\hat k$ that the two displacements create. The denominator describes the screening.

```python
import numpy as np
from irrephon import Crystal, HarmonicModel
from irrephon.harmonic.dynamical import central_force_model
from irrephon.harmonic.nac import NonanalyticCorrection

crystal = Crystal(
    lattice=2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    species=["Na", "Cl"],
    frac=[[0, 0, 0], [0.5, 0.5, 0.5]],
    masses=[22.99, 35.45],
)
springs = central_force_model(crystal, bond=2.83, stiffness=0.6)
born = [1.1 * np.eye(3), -1.1 * np.eye(3)]
nac = NonanalyticCorrection(crystal, np.array(born), dielectric=2.5 * np.eye(3))
polar = HarmonicModel(crystal, springs, nac)
print("zero field ", polar.frequencies([0, 0, 0])[3:].round(3))
print("along [100]", polar.frequencies([0, 0, 0], q_direction=[1, 0, 0])[3:].round(3))
```

```text
zero field  [3.473 3.473 3.473]
along [100] [3.473 3.473 6.777]
```

Without a direction the three optical modes at $\Gamma$ are degenerate. With a direction, the longitudinal mode has a higher frequency. Exercise 2 derives the value $6.777$ by hand.

### Between the mesh points

Force constants of such long range cannot be interpolated from a small supercell. They are split into two parts. The dipole part is known analytically and is evaluated at any $q$. Only the short-range remainder is interpolated. The dipole part is the reciprocal Ewald sum of Gonze and Lee over $K=A^{-T}(q+G)$,

$$
C_{\kappa\alpha,\kappa'\beta}(q)=\frac{4\pi e^2}{\Omega}\sum_{K\ne0}
\frac{(K\cdot Z_\kappa)_\alpha\,(K\cdot Z_{\kappa'})_\beta}{K\cdot\varepsilon_\infty\,K}\;
e^{-K\cdot\varepsilon_\infty K/4\Lambda^2}\;e^{2\pi i\,K\cdot(r_\kappa-r_{\kappa'})}
-\text{on-site term}.
$$

* The on-site term restores the acoustic sum rule.
* The width $\Lambda$ moves short-range contributions between the two parts and does not affect a converged result. The formula shows only the reciprocal part of the Ewald sum. The real-space part is short ranged and is interpolated with the remainder, so it must fit inside the supercell.
* The sum must contain *every* $K$ below its cutoff. In strongly elongated cells phonopy before version 4.15 left some out, so compare such crystals with a newer version.
* At $\Gamma$ the user supplies the direction. Without one, the term $K=0$ is left out, which describes zero macroscopic field.

## Summary

* Interpolation assigns each force constant of the supercell to the closest copy of the atom. It is exact on the mesh and converges with the range of the forces.
* In polar insulators the dipole forces are treated analytically. They raise the longitudinal optical modes.

## Exercises

1. In a ring of 4 cells a spring connects an atom to its copy two cells away. To which wavevector-dependent term does it contribute? Why must both copies, at $+2$ and $-2$, get half of it?
2. For two atoms with charges $\pm Z$ and isotropic screening, show that $\omega_{LO}^2-\omega_{TO}^2=\dfrac{4\pi e^2Z^2}{\Omega\,\varepsilon_\infty\,\mu}$ with the reduced mass $\mu$. Insert the numbers of the example.

<details>
<summary>Solutions</summary>

**1.** The copies at $+2$ and $-2$ are equally close, and the calculation determines only their sum. Giving the full value to one of them would yield a term $e^{4\pi iq}$, which is complex and breaks the mirror symmetry between $q$ and $-q$. Sharing gives $\cos4\pi q$. At the mesh points $q=0,\frac14,\frac12,\frac34$ both choices agree.

**2.** For the optical pattern the masses move with $m_1u_1=-m_2u_2$. The normalized eigenvector is $e=(\sqrt{m_2},-\sqrt{m_1})/\sqrt{m_1+m_2}$. The field adds $\frac{4\pi e^2}{\Omega\varepsilon_\infty}\big(\sum_\kappa Z_\kappa e_\kappa/\sqrt{m_\kappa}\big)^2$ to $\omega^2$. The sum is $Z\,\frac{m_2+m_1}{\sqrt{m_1m_2(m_1+m_2)}}=Z/\sqrt\mu$. With $\Omega=2\cdot2.83^3=45.33\ \mathrm{Å^3}$, $\mu=13.95\ \mathrm{amu}$, $Z=1.1$ and $\varepsilon_\infty=2.5$ the right side is $0.1385\ \mathrm{eV/(Å^2\,amu)}$. In $\mathrm{THz}^2$, this is $0.1385\times15.633^2=33.9$, and $\sqrt{3.473^2+33.9}=6.78\ \mathrm{THz}$.

</details>
