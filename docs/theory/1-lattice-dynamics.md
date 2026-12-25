# 1. Lattice dynamics

This chapter defines the crystal, the energy expansion and the phonon problem, with the conventions used everywhere in the package.

## Crystal, supercell and wavevector

A crystal repeats a **primitive cell**. The matrix $A$ holds the three primitive vectors in its *columns*, in Å. Atom $\kappa$ sits at the fractional position $x_\kappa$, so its copy in cell $R\in\mathbb Z^3$ has the Cartesian position

$$
r_{R\kappa}=A\,(R+x_\kappa).
$$

A **supercell** is described by an integer matrix $S$. Its lattice vectors are the columns of $AS$, and it contains $n=|\det S|$ primitive cells.

A **reduced wavevector** $q$ lists the components along the reciprocal primitive vectors. The phase between cells is $e^{2\pi i\,q\cdot R}$, and the Cartesian wavevector is $k=2\pi A^{-T}q$. Adding an integer vector $G$ to $q$ changes nothing, because $G\cdot R$ is an integer.

A supercell with periodic boundaries supports only the wavevectors that fit in it. They satisfy

$$
S^T q\in\mathbb Z^3 ,
$$

and there are exactly $n$ of them, up to integer vectors. We call this set the **mesh** of $S$. PRB describes the same object as a finite translation group. For $S=2\cdot\mathbf 1$ in a face-centred cubic crystal, the mesh holds Γ, four L points and three X points.

```python
import numpy as np
from irrephon.interpolate import mesh_points

mesh = 2 * np.eye(3, dtype=int)
print(len(mesh_points(mesh)))
```

```text
8
```

## Energy expansion

Let $u_{R\kappa\alpha}$ be the displacement of an atom along the Cartesian axis $\alpha$. The Born–Oppenheimer energy $V$ is expanded about the reference structure,

$$
V=V_0+\sum_{N\ge1}\frac{1}{N!}\sum_{1\cdots N}\Phi_{1\cdots N}\,u_1\cdots u_N,\qquad
\Phi_{1\cdots N}=\frac{\partial^N V}{\partial u_1\cdots\partial u_N},
$$

where each number stands for a triple $(R\kappa\alpha)$. The derivatives $\Phi$ are the **force constants** of order $N$, in eV/Å$^N$. Order 2 gives harmonic phonons. Orders 3 and higher are **anharmonic** and make phonons interact. The first-order term is minus the force and vanishes in an equilibrium structure.

Three rules restrict the force constants of any crystal.

* **Permutation.** The order of differentiation does not matter, so $\Phi$ is symmetric under exchange of its legs. A *leg* is one of the $N$ indices.
* **Translation.** Force constants depend only on differences between cells, so the first leg can be placed in cell 0.
* **Acoustic sum rule.** Moving the whole crystal costs no energy. The sum over all atoms on any one leg is therefore zero.

[Chapter 2](2-symmetry.md) adds the rules that follow from the space group.

## Fourier convention

The package expands displacements in Bloch waves with the phase attached to the *cell*, not to the atom,

$$
u_{R\kappa\alpha}=\sum_q e^{2\pi i\,q\cdot R}\,u_{q\kappa\alpha},\qquad
u_{q\kappa\alpha}=\frac1n\sum_R e^{-2\pi i\,q\cdot R}\,u_{R\kappa\alpha}.
$$

Real displacements require $u_{-q}=u_q^*$. In these variables the energy per primitive cell is

$$
\frac {V}{n}=\sum_N\frac1{N!}\sum_{q_1+\cdots+q_N\in\mathbb Z^3}
D_{q_1\cdots q_N}[u_{q_1},\ldots,u_{q_N}].
$$

The bracket means contraction of the $N$ legs with the amplitudes. The restriction on the sum is **conservation of crystal momentum** and follows from translation symmetry. The tensor $D$ is the Fourier transform of the force constants with the first leg in cell 0,

$$
D_{q_1\cdots q_N}
=\sum_{R_2\cdots R_N}\Phi_{0,R_2,\ldots,R_N}\;e^{2\pi i(q_2\cdot R_2+\cdots+q_N\cdot R_N)}.
$$

PRB calls $D$ the dynamical tensor. No leg is complex conjugated, so all wavevectors are *incoming*. Every leg has $3n_a$ components for $n_a$ atoms, ordered by atom and then by $x,y,z$. If the sum of the wavevectors is a nonzero integer vector, the term is called **Umklapp**.

## Harmonic phonons

At second order momentum conservation leaves the pair $(-q,q)$, and one wavevector labels the matrix

$$
\Phi(q)=D_{-q,q}=\sum_R \Phi_{0,R}\,e^{2\pi i\,q\cdot R}.
$$

It is Hermitian. Newton's equation $m_\kappa\ddot u=-\partial V/\partial u$ with $u\propto e^{-i\omega t}$ becomes an eigenvalue problem for the **dynamical matrix** $\mathcal D$,

$$
\mathcal D_{\kappa\alpha,\kappa'\beta}(q)=\frac{\Phi_{\kappa\alpha,\kappa'\beta}(q)}{\sqrt{m_\kappa m_{\kappa'}}},\qquad
\mathcal D(q)\,e_j=\omega_j^2\,e_j .
$$

Each $q$ has $3n_a$ **branches** $j$ with frequency $\omega_j$ and eigenvector $e_j$. Atom $\kappa$ moves in proportion to $e_{j,\kappa}/\sqrt{m_\kappa}$. At Γ the acoustic sum rule gives three zero frequencies, the uniform translations. The other $3n_a-3$ branches at Γ are optical.

The code returns the cyclic frequency $f=\omega/2\pi$ in THz. A negative value stands for $\omega^2<0$. The energy then falls along that displacement and the structure is unstable.

```python
from irrephon import HarmonicModel
from irrephon.dynamical import central_force_model
from irrephon.structure import diamond

crystal = diamond(3.57)
springs = central_force_model(crystal, bond=2.53, stiffness=8.0)
model = HarmonicModel(crystal, springs)

q = np.array([0.5, 0.5, 0.0])
phi = model.force_constants(q)
masses = np.repeat(crystal.masses, 3)
eigenvalues = np.linalg.eigvalsh(phi / np.sqrt(np.outer(masses, masses)))
print(np.allclose(phi, phi.conj().T))
print((15.633302 * np.sqrt(eigenvalues)).round(3))
print(model.frequencies(q).round(3))
```

```text
True
[25.517 25.517 32.943 32.943 38.978 38.978]
[25.517 25.517 32.943 32.943 38.978 38.978]
```

The factor 15.633302 converts $\sqrt{\mathrm{eV/(Å^2\,amu)}}$ to cyclic THz.

### Comparing eigenvectors with phonopy

Phonopy attaches the phase to the atomic position $R+x_\kappa$. Frequencies are identical, but matrices and eigenvectors differ by phases on each atom,

$$
e^{\rm phonopy}_\kappa=e^{-2\pi i\,q\cdot x_\kappa}\,e_\kappa,\qquad
\mathcal D^{\rm phonopy}_{\kappa\kappa'}=e^{-2\pi i\,q\cdot x_\kappa}\,\mathcal D_{\kappa\kappa'}\,e^{2\pi i\,q\cdot x_{\kappa'}} .
$$

With the cell phase, the matrices at $q$ and $q+G$ are equal, which simplifies the symmetry analysis.

## What is left out

The theory assumes that the electrons follow the nuclei adiabatically and that displacements are small enough for the expansion. The energy itself comes from elsewhere. Force constants from density functional theory inherit the errors of its functional, cutoff, $k$-point mesh and smearing.
