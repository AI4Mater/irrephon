# 4. Interpolation and strain

A measurement gives the tensors $D$ on a mesh. This chapter extends them to every wavevector, treats the long-range forces of polar crystals and derives the response to strain.

## From the mesh to real space

On a mesh with $n$ points, the inverse Fourier transform returns real-space force constants,

$$
\Phi_{0,R_2\cdots R_N}=\frac1{n^{N-1}}\sum_{q_2\cdots q_N}D_{q_1\cdots q_N}\;e^{-2\pi i(q_2\cdot R_2+\cdots+q_N\cdot R_N)},\qquad q_1=-(q_2+\cdots+q_N).
$$

The result is periodic in the supercell. It cannot distinguish $R$ from $R$ plus a supercell vector, so each value belongs to a whole set of images. **Fourier interpolation** assigns it to the *shortest* one, measured between the two atoms. If several images have the same length, they share the value equally. This keeps the symmetry of the crystal. The harmonic matrix at any wavevector is then

$$
\Phi(q)=\sum_{R}\Phi_{0,R}\,\frac1{|\mathcal I_R|}\sum_{R'\in\mathcal I_R}e^{2\pi i\,q\cdot R'},
$$

where $\mathcal I_R$ is the set of tied shortest images for the pair of atoms in question. At mesh points all images have the same phase, and the interpolation returns the measured value exactly. Between them it is accurate if interactions beyond the supercell boundary are negligible.

At order $N$ the package measures the images of each leg from the first atom, the *anchor*. If interactions are folded back at the supercell boundary, a different anchor gives a slightly different tensor between mesh points. An equal average over the $N$ anchors restores the permutation symmetry, but it can violate the acoustic sum rule. The *weighted* average restores both. Its weights depend on the wavevectors, and a leg at Γ gets no weight as anchor when another leg is away from Γ. The *symmetric* packing averages equally and then projects uniform translations out of every leg. This also changes long-wavelength acoustic terms, so prefer the weighted average for those. The [cubic](../GRUNEISEN.md) and [general](../ORDER_INTERPOLATION.md) guides describe the options.

## Polar crystals

In an insulator, a displaced ion carries a dipole. The **Born effective charge** tensor $Z_\kappa$ gives the dipole per unit displacement, and the high-frequency **dielectric tensor** $\varepsilon$ screens the field. Dipole forces fall off as $1/r^3$. Their Fourier transform is not continuous at Γ. For a Cartesian direction $\hat k$ of approach,

$$
\Phi^{\rm NA}_{\kappa\alpha,\kappa'\beta}(\hat k)=\frac{4\pi e^2}{\Omega}\,
\frac{(\hat k\cdot Z_\kappa)_\alpha\,(\hat k\cdot Z_{\kappa'})_\beta}{\hat k\cdot\varepsilon\,\hat k},
\qquad e^2=14.3996\ \mathrm{eV\,Å},
$$

with the volume $\Omega$ of the primitive cell. This **nonanalytic** term raises longitudinal optical modes above transverse ones, the **LO–TO splitting**. A finite supercell with periodic boundaries has no macroscopic field and misses it.

The package splits the force constants into a dipole part, evaluated exactly at any $q$, and a short-range remainder that is interpolated. The dipole part is the reciprocal Ewald sum of Gonze and Lee over $K=A^{-T}(q+G)$,

$$
C_{\kappa\alpha,\kappa'\beta}(q)=\frac{4\pi e^2}{\Omega}\sum_{K\ne0}
\frac{(K\cdot Z_\kappa)_\alpha\,(K\cdot Z_{\kappa'})_\beta}{K\cdot\varepsilon\,K}\;
e^{-K\cdot\varepsilon K/4\Lambda^2}\;e^{2\pi i\,K\cdot(r_\kappa-r_{\kappa'})}
-\text{on-site term}.
$$

The on-site term restores the acoustic sum rule. The width $\Lambda$ moves short-range contributions between the two parts and does not affect a converged result. The sum must contain *every* $K$ below its cutoff. In strongly elongated cells phonopy before version 4.15 left some out, so compare such crystals with a newer version. At Γ the user supplies the direction. Without one, the term $K=0$ is left out, which describes zero macroscopic field.

```python
import numpy as np
from irrephon import Crystal, HarmonicModel
from irrephon.dynamical import central_force_model
from irrephon.nac import NonanalyticCorrection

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

The highest mode in the second line is the longitudinal one.

## Strain

A homogeneous deformation $F=\mathbf 1+sE$ with a symmetric tensor $E$ changes the lattice to $FA$. The fractional coordinates stay fixed at first, so an atom at $r$ moves by $sEr$. A strain is therefore a displacement of all atoms that grows linearly with position. The next-order force constants tell how the harmonic ones change,

$$
\frac{d\Phi_{1,2}}{ds}\bigg|_0=\sum_{3}\Phi_{1,2,3}\,v_3 ,\qquad v_{R\kappa}=E\,(r_{R\kappa}-r_1)+z_\kappa-z_1 .
$$

The position is measured from the first atom, which the acoustic sum rule permits. The vectors $z_\kappa$ describe **internal relaxation**. In a strained cell the atoms are generally no longer in equilibrium at the old fractional coordinates. Force balance at Γ gives the shift per unit strain,

$$
\sum_{2}\Phi_{1,2}\,v_2=0 \quad\text{for every atom 1}.
$$

By symmetry $z=0$ when no internal coordinate is free, as for a volume change of rocksalt or diamond.

At fixed reduced $q$ the phases $e^{2\pi iq\cdot R}$ do not change. The eigenvalue derivative of a nondegenerate branch follows from first-order perturbation theory,

$$
\frac{d\omega_j^2}{ds}=e_j^\dagger\,\frac{d\mathcal D}{ds}\,e_j .
$$

In a degenerate set the matrix $e_i^\dagger\mathcal D'e_j$ has to be diagonalized first. The **mode Grüneisen parameter** is the relative change of frequency with volume,

$$
\gamma_j=-\frac{d\ln\omega_j}{d\ln\Omega}=-\frac{1}{2\omega_j^2}\,\frac{d\omega_j^2}{ds},\qquad s=\ln\Omega .
$$

`StrainResponse` uses $E=\mathbf 1/3$ by default, so that $s$ is the logarithm of the volume. For a two-dimensional sheet set `dimensions=2`, and $s$ becomes the logarithm of the area.

A positive $\gamma$ means that the mode softens on expansion. In the quasiharmonic approximation the volume expansion coefficient of a cubic crystal is

$$
\alpha_V=\frac{1}{N_q\,\Omega\,B}\sum_{qj}C_{qj}\,\gamma_{qj},
$$

with the bulk modulus $B$, the mode heat capacity $C_{qj}$ and the number of wavevectors $N_q$. The package supplies $\gamma$ and $C$. The bulk modulus has to come from elsewhere.

### Higher strain derivatives

Repeating the argument gives, for clamped atoms and $F=\mathbf 1+sE$,

$$
\Phi_2''=\Phi_4[v,v],\qquad \Phi_2'''=\Phi_5[v,v,v].
$$

Relaxation and other strain paths, such as $F=e^{sE}$, add terms with lower-order tensors. The second and third derivatives of $\omega_j^2$ also contain the coupling between branches from perturbation theory. See [higher strain derivatives](../HIGHER_STRAIN.md).

### Direct alternative

One can also repeat the harmonic calculation at a few strains and take differences. `write_strain_inputs` and `read_strain` support this. Agreement with the cubic route tests both.
