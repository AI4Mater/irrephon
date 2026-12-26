# 1. Lattice dynamics

**Question of this chapter:** given the energy of a crystal as a function of its atomic positions, how do the atoms vibrate?

The steps are the same as for the [chain](0-chain.md): expand the energy, use waves, diagonalize a small matrix for each wavevector. What is new is the bookkeeping in three dimensions. This chapter also fixes the conventions of the manual and the code. When a formula from a paper disagrees with a result here, suspect a convention first.

## Crystal, supercell and wavevector

### The crystal

A crystal repeats a **primitive cell**. The matrix $A$ holds the three primitive vectors in its *columns*, in $\mathrm{Å}$. Atom $\kappa$ has the fractional position $x_\kappa$. Its copy in the cell $R$, a triple of integers, sits at

$$
r_{R\kappa}=A\,(R+x_\kappa).
$$

### The wavevector

A **reduced wavevector** $q$ has three components, one along each reciprocal lattice vector. From one cell to another the wave changes by the phase $e^{2\pi i\,q\cdot R}$, just as in the chain. Many textbooks use the Cartesian wavevector $k$ and write $e^{ik\cdot r}$. The two are related by $k=2\pi A^{-T}q$.

To derive the conversion, take a step along the first column of the lattice matrix. The wave must advance by $2\pi q_1$, where $q_1$ is the first reduced component. Its Cartesian phase advance is the dot product of the Cartesian wavevector with that column. Repeat for all three columns. The three dot products form the vector obtained by multiplying the wavevector by the **transpose** of the lattice matrix. Solving these three equations gives the inverse transpose above.

For example, a reduced component of $\frac14$ advances the phase by $90^\circ$ in one step. A cosine sampled along this direction gives $1, 0, -1, 0, 1$. This sequence makes sense even if the primitive vectors meet at oblique angles.

Adding a vector of integers $G$ to $q$ changes nothing, because $G\cdot R$ is an integer. Two wavevectors that differ by such a **reciprocal lattice vector** describe the same wave.

Special points carry letters. These are the ones used most in this manual, for a face-centred cubic crystal in its primitive basis:

| Point | Reduced $q$ | Motion of the cells |
|---|---|---|
| $\Gamma$ | $(0,0,0)$ | all move alike |
| $X$ | $(\frac12,\frac12,0)$ | alternates along a cube axis |
| $L$ | $(\frac12,0,0)$ | alternates along a cube diagonal |

### The supercell

A **supercell** is described by an integer matrix $S$. Its lattice vectors are the columns of $AS$, and it contains $n=|\det S|$ primitive cells. The familiar $2\times2\times2$ supercell is $S=2\cdot\mathbf 1$. Matrices with elements off the diagonal give other shapes. The cube with 8 atoms that is usually drawn for rocksalt, for instance, is a supercell of 4 primitive cells.

Crossing a periodic boundary means taking a step along one column of the supercell matrix in primitive coordinates. The wave must return to exactly the same value. Its phase advance along **each** column must therefore be a whole number of cycles. Taking the three dot products gives the transpose in the following test.

A supercell with periodic boundaries supports only the waves that fit in it. For the chain the condition was that $nq$ is an integer. Now it reads

$$
S^T q\in\mathbb Z^3 ,
$$

and exactly $n$ different wavevectors satisfy it. This set is the **mesh** of $S$. For $S=2\cdot\mathbf 1$ in a face-centred cubic crystal it has eight points: $\Gamma$, four $L$ points and three $X$ points.

```python
import numpy as np
from irrephon.interpolate import mesh_points

mesh = 2 * np.eye(3, dtype=int)
print(len(mesh_points(mesh)))
```

```text
8
```

The paper and the thesis describe the same object as a finite translation group. The [reading companion](../reading-fu.md) translates their symbols.

## Energy expansion

Hold the nuclei at prescribed positions and let the electrons settle into their ground state. Add the repulsion between nuclei to the electronic energy. Repeating this for nearby positions gives a potential energy surface for the nuclei. Treating the electrons as following the nuclei this way is the **Born–Oppenheimer approximation**. A density functional theory (DFT) calculation approximates this surface and its slopes, the negatives of the atomic forces.

Let $u_{R\kappa\alpha}$ be the displacement of an atom along the Cartesian axis $\alpha$. We expand $V$ about the reference structure:

$$
V=V_0+\sum_{N\ge1}\frac{1}{N!}\sum_{1\cdots N}\Phi_{1\cdots N}\,u_1\cdots u_N,\qquad
\Phi_{1\cdots N}=\frac{\partial^N V}{\partial u_1\cdots\partial u_N}.
$$

This is an ordinary Taylor series in many variables. Each number under the sum stands for a triple $(R\kappa\alpha)$: which cell, which atom, which direction. The derivatives $\Phi$ are the **force constants** of order $N$, in $\mathrm{eV}/\mathrm{Å}^N$.

| Order | What it describes |
|---|---|
| $1$ | Minus the force. Zero in an equilibrium structure |
| $2$ | Harmonic springs, and hence phonons |
| $3$ | Collisions of three phonons, thermal expansion |
| 4 and higher | Further frequency shifts, stability of soft modes |

Everything beyond second order is called **anharmonic**.

**Why the factorial?** For two different coordinates, the second-order sum contains the same mixed term twice, once in each order. Dividing by two counts it once. For a repeated coordinate there is just one term and the factor of $\frac12$ remains, as in the energy of a spring. Taking two derivatives recovers the same stiffness convention in both cases.

Three rules restrict the force constants of any crystal, whatever its symmetry.

* **Permutation.** The order of differentiation does not matter, so $\Phi$ stays the same when two of its indices are exchanged. We call the $N$ indices **legs**.
* **Translation.** All cells are alike, so only differences between cells matter. The first leg can always be placed in cell 0.
* **Acoustic sum rule.** Moving the whole crystal costs no energy. The sum over all atoms on any one leg is therefore zero.

<div class="lab" data-lab="acoustic">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*Two atoms joined by one spring. $s$ moves both atoms together. A positive $r$ moves them apart.*

**Try it.** Leave $r$ at zero and drag $s$. The spring does not change length, and both forces stay zero. Then set $s=0$ and drag $r$. The forces appear, equal and opposite, and their sum remains zero. A uniform translation is therefore an eigenvector of the force-constant matrix with eigenvalue zero.

[Chapter 2](2-symmetry.md) adds the rules that follow from rotations and reflections.

## Fourier convention

We write the displacements as a sum of waves:

$$
u_{R\kappa\alpha}=\sum_q e^{2\pi i\,q\cdot R}\,u_{q\kappa\alpha},\qquad
u_{q\kappa\alpha}=\frac1n\sum_R e^{-2\pi i\,q\cdot R}\,u_{R\kappa\alpha}.
$$

Two choices are hidden here. The phase depends on the *cell* $R$ and not on the position of the atom inside the cell. And the factor $\frac1n$ stands in the second formula only, so a wave of a given height has the same amplitude $u_q$ in every supercell. The displacements are real, which requires $u_{-q}=u_q^*$.

Insert this in the energy. Each leg contributes a phase $e^{2\pi iq\cdot R}$. Shifting a cluster of atoms by one cell multiplies its term by the phases of all legs together. In the sum over all cells these phases cancel, unless the wavevectors add up to a vector of integers. What remains is the change in energy per primitive cell

$$
\frac {V-V_0}{n}=\sum_{N\ge 1}\frac1{N!}\sum_{q_1+\cdots+q_N\in\mathbb Z^3}
D_{q_1\cdots q_N}[u_{q_1},\ldots,u_{q_N}].
$$

The bracket means: multiply each leg of the tensor $D$ by its amplitude and sum over atoms and directions. The restriction on the wavevectors is **conservation of crystal momentum**. In the chain it told us that $q=\frac12$ must occur an even number of times.

<div class="lab" data-lab="phases">
<img src="../_static/phases.svg" alt="Six arrows point in the same direction when the three wavevectors add to one.">
</div>

**Why do the phases cancel?** Consider three waves on a ring of six cells. Each arrow represents the product of their three phase factors in one cell. Right means $1$, up means $i$, and left means $-1$. Multiplying phases adds their angles.

**Try it.** Start with $\frac16$, $\frac26$ and $\frac36$. Each step advances the product by a full turn. Change just the last numerator to 2. The six arrows now form a regular hexagon when placed head to tail, so their sum is zero. Can you make the sum survive with three identical waves?

The **dynamical tensor** $D$ is the Fourier transform of the force constants with the first leg in cell 0,

$$
D_{q_1\cdots q_N}
=\sum_{R_2\cdots R_N}\Phi_{0,R_2,\ldots,R_N}\;e^{2\pi i(q_2\cdot R_2+\cdots+q_N\cdot R_N)}.
$$

Every leg has $3n_a$ components for $n_a$ atoms per cell, ordered by atom and then by $x,y,z$. No leg is complex conjugated, so all wavevectors count as *incoming*. If they add up to a nonzero vector of integers, the term is called **Umklapp**.

## Harmonic phonons

At second order momentum conservation leaves the pairs $(-q,q)$, and one wavevector labels a matrix of size $3n_a\times3n_a$:

$$
\Phi(q)=D_{-q,q}=\sum_R \Phi_{0,R}\,e^{2\pi i\,q\cdot R}.
$$

It is Hermitian because $\Phi$ is real and symmetric. Newton's equation $m_\kappa\ddot u=-\partial V/\partial u$ with $u\propto e^{-i\omega t}$ becomes the eigenvalue problem of the **dynamical matrix** $\mathcal D$,

$$
\mathcal D_{\kappa\alpha,\kappa'\beta}(q)=\frac{\Phi_{\kappa\alpha,\kappa'\beta}(q)}{\sqrt{m_\kappa m_{\kappa'}}},\qquad
\mathcal D(q)\,e_j=\omega_j^2\,e_j .
$$

An infinite set of coupled equations has become one small matrix for each $q$. Its size is 6 for rocksalt, silicon or graphene.

**Branches.** Each $q$ has $3n_a$ solutions $j$, with frequency $\omega_j$ and eigenvector $e_j$. The eigenvector tells how the atoms move: atom $\kappa$ is displaced in proportion to $e_{j,\kappa}/\sqrt{m_\kappa}$. A plot of $\omega_j(q)$ along a path through the Brillouin zone is the **phonon dispersion**.

**Acoustic and optical.** At $\Gamma$, three solutions are uniform translations along $x$, $y$ and $z$. The acoustic sum rule gives them zero frequency. In a stable bulk crystal their slopes near $\Gamma$ give the sound speeds in the chosen direction. A freely suspended sheet can also bend. Its out-of-plane acoustic branch can be quadratic near $\Gamma$ in the absence of tension. The other $3n_a-3$ branches at $\Gamma$ are optical.

**Unstable modes.** If an eigenvalue $\omega^2$ is negative, the energy *falls* along that displacement and the structure is unstable. The code reports such a frequency as a negative number.

The code returns the cyclic frequency $f=\omega/2\pi$ in $\mathrm{THz}$. Multiply by $4.13567$ for $\mathrm{meV}$ and by $33.3564$ for $\mathrm{cm}^{-1}$.

### Example: diamond with springs

Two carbon atoms per cell give six branches. This code builds $\Phi(q)$ at $X$, applies the mass factors by hand and compares with the function of the package.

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

The factor $15.633302$ converts $\sqrt{\mathrm{eV/(Å^2\,amu)}}$ to cyclic $\mathrm{THz}$. The frequencies come in pairs. This is no accident of the springs. [Chapter 2](2-symmetry.md#nonsymmorphic-groups) shows that symmetry forces it for any crystal with the diamond structure.

### Comparing eigenvectors with phonopy

Phonopy attaches the phase to the atomic position $R+x_\kappa$. Frequencies are identical, but matrices and eigenvectors differ by phases on each atom,

$$
e^{\rm phonopy}_\kappa=e^{-2\pi i\,q\cdot x_\kappa}\,e_\kappa,\qquad
\mathcal D^{\rm phonopy}_{\kappa\kappa'}=e^{-2\pi i\,q\cdot x_\kappa}\,\mathcal D_{\kappa\kappa'}\,e^{2\pi i\,q\cdot x_{\kappa'}} .
$$

Both conventions are common in textbooks. With the cell phase, the matrices at $q$ and $q+G$ are equal, which simplifies the symmetry analysis.

## What is left out

The theory assumes that the electrons follow the nuclei without delay and that displacements are small enough for the expansion. The energy itself comes from elsewhere. Force constants from density functional theory inherit the errors of its functional, cutoff, $k$-point mesh and smearing.

## Summary

* Force constants are derivatives of the energy. Permutation, translation and the acoustic sum rule restrict them in every crystal.
* A supercell $S$ holds the $|\det S|$ wavevectors with $S^Tq$ integral.
* For each $q$, a matrix of size $3n_a$ has the squared frequencies as eigenvalues.

## Exercises

1. A crystal has five atoms per primitive cell. How many branches does it have, and how many are acoustic?
2. Show that the supercell $S=\begin{pmatrix}1&-1&0\\1&1&0\\0&0&1\end{pmatrix}$ holds the wavevector $X$. How many cells does it have, and how much cheaper is it than $2\times2\times2$ if the cost grows as the second to third power of the number of atoms?
3. PRB Table I lists the second derivative $113.986\ \mathrm{eV/Å^2}$ for the optical $E_{2g}$ mode of graphene at $\Gamma$, for a normalized pattern. Both atoms are carbon with $12.011\ \mathrm{amu}$. What is the frequency in $\mathrm{THz}$ and in $\mathrm{cm}^{-1}$?

<details>
<summary>Solutions</summary>

**1.** Fifteen branches, of which three are acoustic.

**2.** $S^Tq=(1,0,0)$ is integral. The determinant is 2, so two cells are enough instead of eight. The $2\times2\times2$ cell costs $4^2=16$ to $4^3=64$ times as much.

**3.** With equal masses $\omega^2=d/m$, so $f=15.633\sqrt{113.986/12.011}=48.16\ \mathrm{THz}$, or $1606\ \mathrm{cm}^{-1}$. This mode is the one seen as the $G$ line in Raman spectra of graphene, at about $1580\ \mathrm{cm}^{-1}$.

</details>

**Further reading.** G. Eckold, *Phonons*, International Tables for Crystallography Vol. D, chapter 2.1 (2013), [doi:10.1107/97809553602060000911](https://doi.org/10.1107/97809553602060000911). Section 2.1.2 derives the same equations at a slower pace and continues to heat capacity and thermal expansion.
