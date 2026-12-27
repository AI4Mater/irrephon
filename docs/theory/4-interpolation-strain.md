# 4. Interpolation and strain

**What can measurements at a few wavevectors tell us about the waves in between? How do their frequencies change when we stretch the crystal?**

## From the mesh to real space

The force constants on a mesh contain the same information as the real-space force constants folded into its periodic supercell. An inverse Fourier transform takes us from one to the other. On a mesh with $n$ points,

$$
\Phi_{0,R_2\cdots R_N}=\frac1{n^{N-1}}\sum_{q_2\cdots q_N}D_{q_1\cdots q_N}\;e^{-2\pi i(q_2\cdot R_2+\cdots+q_N\cdot R_N)},\qquad q_1=-(q_2+\cdots+q_N).
$$

Once we have springs between atoms, we can compute $\Phi(q)$ at *any* wavevector. This is **Fourier interpolation**. It rests on a physical assumption: distant atoms hardly interact.

**What does the inverse recover?** In a two-cell chain, the transform of a spring in cell 1 is identical on the mesh to that of one in cell 3. At a quarter of a reciprocal lattice vector their phases are $+i$ and $-i$. Try placing a stiffness of 5 entirely in one cell, then entirely in the other.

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

This is one directed matrix entry. Its reverse bond supplies the complex conjugate. The inverse transform determines the **sum** over copies, and the interpolation has to decide how to distribute it. Agreement at every sampled wavevector cannot test that decision.

### Which copy of the atom?

The formula gives the same value for $R$ and for $R$ plus a supercell vector. In a periodic supercell, atom 1 interacts with atom 2 and with all periodic copies of atom 2, and the calculation returns only the sum. To which copy does the spring belong? The natural answer is the *closest* one. If several copies are equally close, they share the value equally. This keeps the symmetry of the crystal.

At second order the interpolated matrix is

$$
\Phi(q)=\sum_{R}\Phi_{0,R}\,\frac1{|\mathcal I_R|}\sum_{R'\in\mathcal I_R}e^{2\pi i\,q\cdot R'},
$$

where $\mathcal I_R$ is the set of closest copies for the pair of atoms in question. At mesh points all copies have the same phase, so the interpolation returns the measured value exactly. Between them it is accurate if interactions beyond the supercell boundary are negligible.

<div class="lab" data-lab="wignerseitz">
<img src="../_static/wignerseitz.svg" alt="Two-dimensional Wigner-Seitz cells for a 4x4 square supercell and a 3x3 hexagonal supercell showing tied shortest images on the cell boundary.">
</div>

*Blue shaded region: the Wigner–Seitz cell of the supercell around anchor $0$. White circles: periodic copies $R + Sm$ of the chosen cell shift $R$. Orange arrows: the shortest image set $\mathcal{I}_R$.*

**Try it.** Click **Interior**, **Boundary tie** and **Corner tie**, and switch between the square $4\times 4$, hexagonal $3\times 3$ and sheared $4\times 4$ lattices. On a boundary or corner, several copies sit at the same distance. Sharing the weight $1/|\mathcal{I}_R|$ equally avoids an arbitrary choice between them. When the tied copies come in opposite pairs, the shared factor is real, and picking a single copy would add a spurious imaginary part. Now try $R=(2,1)$ on the square lattice, where the two copies are not opposite. Notice on the sheared lattice that shortest images follow Cartesian distance $\|AR'\|$, not integer coordinates.

![Interpolated branches of the chain from supercells of 2, 4 and 8 cells](../_static/folding.svg)

*The chain of [chapter 0](0-chain.md#between-the-mesh-points) with long springs. All measured points are exact. The curves between them become correct when the supercell is large enough.*

<div class="lab" data-lab="interpolation">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*The same chain. The table lists the stiffnesses that the inverse transform returns. A cross marks a wrong one.*

**Try it.** Start with three cells and the longest spring. The dots lie on the exact curve, and yet the blue curve is wrong. Find in the table where the missing stiffness went. The acoustic branch even drops below zero, the usual way of plotting an imaginary frequency. The chain is stable, so this instability is an artefact of the small supercell. Before you believe a soft mode between mesh points, repeat the calculation with a larger one. Then add cells until every cross disappears. For comparison, set the longest spring to $1\tfrac{1}{2}$ cells. Removing the longer stabilizing springs makes the reference chain itself unstable. Increasing the supercell size cannot fix that.

A practical test follows: compute the dispersion with two meshes and compare. Agreement is evidence of convergence. Both meshes can still miss the same long-range interaction.

### Third order and higher

For a three-atom interaction, which atom should serve as the reference when we choose the nearest images of the other two? The package measures the images of each leg from the first atom, the *anchor*. If interactions are folded back at the supercell boundary, changing the anchor can change the tensor between mesh points. There are three ways to combine the anchors.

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

In one class of materials distant atoms *do* interact. In an insulator such as NaCl a displaced ion carries an electric dipole, and dipole forces fall off only as $1/r^3$.

### Why longitudinal modes are higher

![Transverse and longitudinal waves in an ionic crystal](../_static/loto.svg)

*Positive and negative ions move against each other. The wave runs to the right.*

In a cubic crystal with isotropic effective charges, a transverse optical wave has a simple interpretation. The ions move across the direction of propagation, and no charge builds up. In a longitudinal wave the ions crowd together in some places and move apart in others. Layers of positive and negative charge appear and create an electric field. The field pulls the ions back, so the longitudinal optical (LO) frequency is higher than the transverse (TO) one. This is the **LO–TO splitting**.

<div class="lab" data-lab="loto">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*Small blue ions are positive and large orange ions negative. The shading shows the sign of the charge that builds up. The frequencies are those of the model crystal in exercise 2.*

**Try it.** Switch between the two waves and look only at the shading. Then change the Born charge and the electronic dielectric constant. One level moves and the other stays. Electrons that screen well (large $\varepsilon$) weaken the field and reduce the splitting.

The effect survives for arbitrarily long waves. The limit of $\Phi(q)$ for $q\to0$ therefore depends on the *direction* in which $\Gamma$ is approached. Such a function is called **nonanalytic**. A finite supercell with periodic boundaries has no macroscopic field, and misses it.

### The formula

Two quantities are needed, and density functional codes compute both. The **Born effective charge** tensor $Z_\kappa$ gives the dipole per unit displacement of atom $\kappa$. The high-frequency **dielectric tensor** $\varepsilon$ describes how the electrons screen the field. For a Cartesian direction $\hat k$ of approach,

$$
\Phi^{\rm NA}_{\kappa\alpha,\kappa'\beta}(\hat k)=\frac{4\pi e^2}{\Omega}\,
\frac{(\hat k\cdot Z_\kappa)_\alpha\,(\hat k\cdot Z_{\kappa'})_\beta}{\hat k\cdot\varepsilon\,\hat k},
\qquad e^2=14.39965\ \mathrm{eV\,Å},
$$

with the volume $\Omega$ of the primitive cell. The numerator is the product of the charges that the two displacements pile up along $\hat k$, and the denominator is the screening.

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

Without a direction the three optical modes at $\Gamma$ are degenerate. With a direction, one of them becomes the longitudinal mode and rises. Exercise 2 reproduces the number $6.777$ by hand.

### Between the mesh points

Interpolating forces of such long range from a small supercell fails. The remedy is to split them. The dipole part is known analytically and is evaluated exactly at any $q$. Only the short-range remainder is interpolated. The dipole part is the reciprocal Ewald sum of Gonze and Lee over $K=A^{-T}(q+G)$,

$$
C_{\kappa\alpha,\kappa'\beta}(q)=\frac{4\pi e^2}{\Omega}\sum_{K\ne0}
\frac{(K\cdot Z_\kappa)_\alpha\,(K\cdot Z_{\kappa'})_\beta}{K\cdot\varepsilon\,K}\;
e^{-K\cdot\varepsilon K/4\Lambda^2}\;e^{2\pi i\,K\cdot(r_\kappa-r_{\kappa'})}
-\text{on-site term}.
$$

* The on-site term restores the acoustic sum rule.
* The width $\Lambda$ moves short-range contributions between the two parts and does not affect a converged result. The formula shows only the reciprocal part of the Ewald sum. The real-space part is short ranged and is interpolated with the remainder, so it must fit inside the supercell.
* The sum must contain *every* $K$ below its cutoff. In strongly elongated cells phonopy before version 4.15 left some out, so compare such crystals with a newer version.
* At $\Gamma$ the user supplies the direction. Without one, the term $K=0$ is left out, which describes zero macroscopic field.

## Strain

Most crystals expand when heated, and their phonons usually soften. Both facts have the same origin: the springs are not ideal. For the chain we found $\gamma=-ga/4K$, a ratio of cubic to harmonic constants. The same connection holds in any crystal.

### Strain is a displacement

A homogeneous deformation $F=\mathbf 1+sE$ with a symmetric tensor $E$ changes the lattice to $FA$. If the fractional coordinates stay fixed, an atom at $r$ moves by $sEr$. A strain is therefore nothing new. It is a displacement of all atoms that grows linearly with position, and the cubic force constants tell how the harmonic ones change:

$$
\frac{d\Phi_{1,2}}{ds}\bigg|_0=\sum_{3}\Phi_{1,2,3}\,v_3 ,\qquad v_{R\kappa}=E\,(r_{R\kappa}-r_1)+z_\kappa-z_1 .
$$

To see the chain rule, imagine changing just one bond length. The harmonic stiffness is the second derivative of its energy with respect to length. Its change per unit strain is the third derivative times the change of length per unit strain. In the chain, a bond spans half a cell, so stretching the cell by $1\%$ stretches the bond by $1\%$ of half the cell length. The sum above does the same calculation for every atom and Cartesian direction.

The position is measured from the first atom, which the acoustic sum rule permits.

The vectors $z_\kappa$ describe **internal relaxation**. In a strained cell the atoms are generally no longer in equilibrium at the old fractional coordinates, and they shift until the forces vanish. Force balance at $\Gamma$ gives the shift per unit strain,

$$
\sum_{2}\Phi_{1,2}\,v_2=0 \quad\text{for every atom 1}.
$$

By symmetry $z=0$ when no internal coordinate is free, as for a volume change of rocksalt or diamond.

<div class="lab" data-lab="relaxation">
<img src="../_static/relaxation.svg" alt="Elastic energy versus internal atomic shift and clamped versus relaxed optical frequency curves on a dimerized chain.">
</div>

*A dimerized chain with alternating stiff ($K_1$) and soft ($K_2$) springs. Top: strained chain with net internal force arrows $F_{\mathrm{int}}$ on each atom. Bottom left: elastic energy $V(s, z)$ as a function of the internal shift $z$. Bottom right: optical frequency $f_{\mathrm{opt}}(s)$ for clamped ($z=0$, dashed) versus relaxed ($F_{\mathrm{int}}=0$, teal) ions.*

**Try it.** Keep $z=0$ (clamped) with $K_1/K_2 = 3.5$ and strain $s = +2\%$: the stiff and soft bonds stretch equally, leaving a large internal force on every atom. Click **Relax** (or drag $z$ to the bottom of the parabola). The stiff bond gives back part of its stretch and the soft bond takes it over, lowering the macroscopic stiffness from the arithmetic mean $\frac{1}{2}(K_1+K_2)$ to the harmonic mean $\frac{2K_1K_2}{K_1+K_2}$ and reducing the Grüneisen parameter $\gamma$.

### Grüneisen parameters

At fixed reduced $q$ the phases $e^{2\pi iq\cdot R}$ do not change with strain. The change of a nondegenerate branch follows from first-order perturbation theory, as in quantum mechanics:

$$
\frac{d\omega_j^2}{ds}=e_j^\dagger\,\frac{d\mathcal D}{ds}\,e_j .
$$

In a degenerate set the matrix $e_i^\dagger\mathcal D'e_j$ has to be diagonalized first. The **mode Grüneisen parameter** is the relative change of frequency with volume,

$$
\gamma_j=-\frac{d\ln\omega_j}{d\ln\Omega}=-\frac{1}{2\omega_j^2}\,\frac{d\omega_j^2}{ds},\qquad s=\ln(\Omega/\Omega_0) .
$$

If $\gamma_j=2$, an expansion of the volume by $1\%$ lowers the frequency by about $2\%$. `StrainResponse` uses $E=\mathbf 1/3$ by default, which stretches each axis by one third of the fractional volume change to first order. Here the reference volume is the unstrained one. For a sheet set `dimensions=2` and use the logarithm of the area ratio instead. Stretching both in-plane axes by $1\%$ increases the area by $2.01\%$. Dividing a frequency change by $1\%$ instead would give nearly twice the area response.

Why does the crystal expand? A larger volume costs elastic energy, but it lowers the frequencies of modes with positive $\gamma$ and thereby the free energy of the vibrations. The balance shifts with temperature. In the quasiharmonic approximation the volume expansion coefficient of a cubic crystal is

$$
\alpha_V=\frac{1}{N_q\,\Omega\,B}\sum_{qj}C_{qj}\,\gamma_{qj},
$$

with the bulk modulus $B$, the mode heat capacity $C_{qj}$ and the number of wavevectors $N_q$. The package supplies $\gamma$ and $C$. The bulk modulus follows from the stresses of strained cells, see [thermal expansion](../QUASIHARMONIC.md).

The sum is often written with the average $\bar\gamma$ of the mode parameters, weighted by the heat capacities, and the total heat capacity $C_V$ per cell:

$$
\alpha_V=\frac{\bar\gamma\,C_V}{\Omega B}.
$$

If $\bar\gamma$ depends little on temperature, the thermal expansion follows the shape of the heat capacity: it vanishes at $T=0$ and levels off when all modes are excited. Expansion also explains why experiments at constant pressure measure a larger heat capacity than the one calculated at constant volume. Heating then does work as well, and $C_p-C_V=T\,\Omega\,B\,\alpha_V^2$.

**Other crystals** expand differently along different axes. The expansion is then a tensor, $\alpha_{mn}=\partial\varepsilon_{mn}/\partial T$ at constant stress, and each mode has a parameter for every strain component, $\gamma_{qj,kl}=-\partial\ln\omega_{qj}/\partial\varepsilon_{kl}$. The balance of forces becomes

$$
\Omega\sum_{mn}C_{klmn}\,\alpha_{mn}=\frac{1}{N_q}\sum_{qj}C_{qj}\,\gamma_{qj,kl} ,
$$

where $C_{klmn}$ are the elastic constants and $C_{qj}$ is the heat capacity of a mode. The elastic constants couple the axes. A crystal such as graphite can therefore shrink along one direction while it expands along another. `Quasiharmonic` solves this balance without the assumption of small strains, for any crystal and stress. The [guide](../QUASIHARMONIC.md) has an example.

<div class="lab" data-lab="strain">
<img src="../_static/strain.svg" alt="A stretched anharmonic spring has a shallower tension curve and a lower optical frequency.">
</div>

**Measure a slope on the chain.** Give the chain of chapter 0 a reference period of $4\ \mathrm{Å}$. A $1\%$ stretch adds $0.02\ \mathrm{Å}$ to each bond. The left plot shows the tension required to hold a bond at that extension. Its orange tangent gives the stiffness for a small vibration about the stretched state. The right plot follows the optical frequency at $\Gamma$. Dashed lines show the harmonic spring with the same initial stiffness.

**Try it.** With the initial cubic coefficient, a $1\%$ stretch lowers the stiffness from $5$ to $4.4\ \mathrm{eV/Å^2}$. The frequency changes by the square root of that ratio. The displayed Grüneisen parameter is the slope at zero strain expressed as a fractional softening per fractional length increase. Choose **Harmonic**, then reverse the sign of the cubic coefficient. Which spring gets harder under tension? This local cubic model describes only small extensions.

### Higher strain derivatives

Repeating the argument gives, for clamped atoms and $F=\mathbf 1+sE$,

$$
\Phi_2''=\Phi_4[v,v],\qquad \Phi_2'''=\Phi_5[v,v,v].
$$

Relaxation and other strain paths, such as $F=e^{sE}$, add terms with lower-order tensors. The second and third derivatives of $\omega_j^2$ also contain the coupling between branches from perturbation theory. See [higher strain derivatives](../HIGHER_STRAIN.md).

### Direct alternative

One can also repeat the harmonic calculation at a few strains and take differences. `write_strain_inputs` and `read_strain` support this. Agreement with the cubic route tests both.

## Summary

* Interpolation assigns each folded spring to the closest copy. It is exact on the mesh and converges with the range of the forces.
* In polar insulators the dipole forces are treated analytically. They raise the longitudinal optical modes.
* A strain is a displacement that grows with position, so cubic force constants give the Grüneisen parameters.

## Exercises

1. In a ring of 4 cells a spring connects an atom to its copy two cells away. To which wavevector-dependent term does it contribute? Why must both copies, at $+2$ and $-2$, get half of it?
2. For two atoms with charges $\pm Z$ and isotropic screening, show that $\omega_{LO}^2-\omega_{TO}^2=\dfrac{4\pi e^2Z^2}{\Omega\,\varepsilon\,\mu}$ with the reduced mass $\mu$. Insert the numbers of the example.
3. A mode has the frequency $10\ \mathrm{THz}$ and $\gamma=1.5$. What is its frequency after the lattice constant of a cubic crystal has grown by $0.5\%$?

<details>
<summary>Solutions</summary>

**1.** The copies at $+2$ and $-2$ are equally close, and the calculation sees only their sum. Giving the full value to one of them would yield a term $e^{4\pi iq}$, which is complex and breaks the mirror symmetry between $q$ and $-q$. Sharing gives $\cos4\pi q$. At the mesh points $q=0,\frac14,\frac12,\frac34$ both choices agree.

**2.** For the optical pattern the masses move with $m_1u_1=-m_2u_2$. The normalized eigenvector is $e=(\sqrt{m_2},-\sqrt{m_1})/\sqrt{m_1+m_2}$. The field adds $\frac{4\pi e^2}{\Omega\varepsilon}\big(\sum_\kappa Z_\kappa e_\kappa/\sqrt{m_\kappa}\big)^2$ to $\omega^2$. The sum is $Z\,\frac{m_2+m_1}{\sqrt{m_1m_2(m_1+m_2)}}=Z/\sqrt\mu$. With $\Omega=2\cdot2.83^3=45.33\ \mathrm{Å^3}$, $\mu=13.95\ \mathrm{amu}$, $Z=1.1$ and $\varepsilon=2.5$ the right side is $0.1385\ \mathrm{eV/(Å^2\,amu)}$. In $\mathrm{THz}^2$, this is $0.1385\times15.633^2=33.9$, and $\sqrt{3.473^2+33.9}=6.78\ \mathrm{THz}$.

**3.** The volume grows by $1.5\%$, so the frequency falls by about $1.5\times1.5\%=2.25\%$, to $9.78\ \mathrm{THz}$.

</details>
