# 2. Symmetry

**Which force constants does symmetry relate, and how many independent numbers remain?**

In the [chain](0-chain.md), the mirror either kept a displacement wave or reversed its sign, and only products even under the mirror appeared in the energy. A rotation can do more: it can turn one displacement into a linear combination of several. The theory of group representations handles this general case.

The chapter has three parts.

1. A **triangle** of three atoms, which introduces irreps and characters.
2. A **crystal**, which adds wavevectors. This part covers the phonons at one $q$.
3. **Several waves together**: anharmonic terms of any order, and distortions of unstable crystals.

Operations that contain fractions of a lattice vector are the subject of [appendix A2](nonsymmorphic.md). It can wait until you need it.

## Part I: a triangle

A finite group of atoms shows all the ideas without wavevectors. Our example is a molecule of three equal atoms at the corners of an equilateral triangle, moving in the plane. The six displacement components form a vector $u$.

### Operations become matrices

A **symmetry operation** $g$ maps the molecule at rest onto itself. The triangle has six: the identity, rotations by $120^\circ$ and $240^\circ$, and three mirrors. They form the point group $C_{3v}$.

Apply $g$ to the displaced molecule. Atom $\kappa$ goes to the site of an equivalent atom, written $g\kappa$, and its displacement is rotated by the $2\times2$ matrix $\mathsf R$ of the operation. The new displacement vector is $\Gamma(g)u$. The matrix $\Gamma(g)$ has one $2\times2$ block for every pair of atoms:

$$
\Gamma(g)_{\kappa',\kappa}=\begin{cases}\mathsf R&\text{if }\kappa'=g\kappa,\\0&\text{otherwise.}\end{cases}
$$

If $gg'$ denotes $g'$ followed by $g$, then $\Gamma(g)\Gamma(g')=\Gamma(gg')$. Matrices that multiply like the operations are a **representation** of the group. This one, built on the atomic displacements, is the **mechanical representation**.

### Irreducible representations

A **displacement pattern** is a normalized vector $p$ that gives every atom a displacement. Six orthonormal patterns form a basis, and any displacement is a sum $u=\sum_jh_jp_j$ with amplitudes $h_j$. We look for the basis in which all six matrices $\Gamma(g)$ are as simple as possible.

A set of patterns is **invariant** if every operation turns each of them into a linear combination of the same set. It is **irreducible** if no basis splits it into smaller invariant sets. For an irreducible set $p_1,\ldots,p_\ell$,

$$
\Gamma(g)\,p_\nu=\sum_{\mu=1}^{\ell}p_\mu\,\rho_{\mu\nu}(g).
$$

The matrices $\rho(g)$ are an **irreducible representation**, or **irrep**, of dimension $\ell$, and the patterns are its **partners**. Two sets that transform with the same matrices belong to the same irrep.

The six displacements of the triangle split into four irreducible sets:

| Set | Irrep | $\ell$ | Behaviour |
|---|---|---|---|
| Breathing | $A_1$ | 1 | Unchanged by all operations |
| Rotation of the molecule | $A_2$ | 1 | Unchanged by rotations, reversed by mirrors |
| Vibration | $E$ | 2 | The partners mix under rotations, like the components $(x,y)$ of a vector |
| Translation | $E$ | 2 | The same |

![Breathing, rotation and the two partners of the E vibration of a triangle](../_static/triangle.svg)

*Breathing, rotation and the two partners of the $E$ vibration. The translations are not drawn. The mirror along the dotted line reverses the first partner and keeps the second.*

In this basis every $\Gamma(g)$ is block diagonal with blocks of size 1, 1, 2 and 2. [Appendix A1](linear-algebra.md#the-triangle-step-by-step) lists the patterns and shows the matrices.

<div class="lab" data-lab="triangle">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*An operation moves every atom to its new corner and rotates its displacement. The numbers are the amplitudes $h_j$ before and after.*

**Try it.** Apply each operation to breathing, to rotation and to a partner of $E$. Then start from one displaced atom. The amplitudes of the two partners mix, but nothing is exchanged between different irreps.

### Counting with characters

The irreps in a representation can be counted without finding the patterns. The **character** of an irrep is the trace $\chi_\alpha(g)=\mathrm{Tr}\,\rho^{(\alpha)}(g)$. Traces do not depend on the basis, and operations of the same kind have equal characters. Characters are tabulated for all point groups. For $C_{3v}$:

| | identity | 2 rotations | 3 mirrors |
|---|---|---|---|
| $A_1$ | $1$ | $1$ | $1$ |
| $A_2$ | $1$ | $1$ | $-1$ |
| $E$ | $2$ | $-1$ | $0$ |
| $\mathrm{Tr}\,\Gamma$ | $6$ | $0$ | $0$ |

The last row follows from the formula for $\Gamma(g)$: only atoms that stay in place contribute to the trace. The rotations move all atoms. A mirror keeps one atom and contributes $1-1=0$.

Let irrep $\alpha$ occur $m_\alpha$ times. This number is its **multiplicity**. In the block-diagonal basis the trace is the sum over the blocks, $\mathrm{Tr}\,\Gamma(g)=\sum_\alpha m_\alpha\chi_\alpha(g)$. Characters of different irreps are orthogonal,

$$
\frac1{|G|}\sum_g\chi_\alpha(g)^*\chi_\beta(g)=\delta_{\alpha\beta},
$$

where $|G|$ is the number of operations. Multiply the trace by $\chi_\alpha^*$ and average over the group to obtain

$$
m_\alpha=\frac1{|G|}\sum_g\chi_\alpha(g)^*\,\mathrm{Tr}\,\Gamma(g).
$$

Here only the identity contributes: $m_{A_1}=\frac66=1$, $m_{A_2}=\frac66=1$ and $m_E=\frac{2\cdot6}6=2$. The dimensions add up, $1+1+2\cdot2=6$. The same calculation in Python:

```python
import numpy as np

corners = np.array([[0, 1], [-np.sqrt(3) / 2, -0.5], [np.sqrt(3) / 2, -0.5]])


def turn(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s], [s, c]])


mirror = np.diag([-1, 1])
group = [turn(t) for t in (0, 120, 240)] + [turn(t) @ mirror for t in (0, 120, 240)]


def displacement_matrix(operation):
    gamma = np.zeros((6, 6))
    for atom, corner in enumerate(corners):
        image = np.argmin(np.linalg.norm(corners - operation @ corner, axis=1))
        gamma[2 * image:2 * image + 2, 2 * atom:2 * atom + 2] = operation
    return gamma


traces = np.array([np.trace(displacement_matrix(g)) for g in group])
table = {"A1": [1, 1, 1, 1, 1, 1], "A2": [1, 1, 1, -1, -1, -1], "E": [2, -1, -1, 0, 0, 0]}
print({name: int(round(traces @ row / 6)) for name, row in table.items()})
```

```text
{'A1': 1, 'A2': 1, 'E': 2}
```

### What symmetry does to the springs

The harmonic energy is $V=\frac12u^T\Phi u$. It is the same for $u$ and $\Gamma(g)u$, so $\Phi$ commutes with every $\Gamma(g)$. By [Schur's lemma](linear-algebra.md#symmetries-that-do-not-commute), a matrix that commutes with all operations

* has no elements between different irreps,
* has no elements between different partners,
* has the same elements for every partner of an irrep.

One symmetric $m_\alpha\times m_\alpha$ block is left per irrep. In the triangle, $A_1$ has one number, $A_2$ one and $E$ three, five instead of the 21 of a general symmetric matrix. A free molecule has fewer still, because translations and rotations cost no energy. Only breathing and the $E$ vibration remain, with *one number each*.

For springs of stiffness $K$ between the atoms, these numbers follow from the bond lengths. In the normalized breathing pattern each atom moves outwards by $1/\sqrt3$, and each of the three bonds becomes longer by 1. The second derivative of the energy is $3K$, so $\omega^2_{A_1}=3K/m_\kappa$ for atoms of mass $m_\kappa$. In the same way $\omega^2_E=3K/2m_\kappa$. The second frequency occurs twice. In general, the **degeneracy** of a level is the dimension of its irrep. With $K=m_\kappa=1$:

```python
springs = np.zeros((6, 6))
for i, j in ((0, 1), (1, 2), (0, 2)):
    bond = (corners[j] - corners[i]) / np.linalg.norm(corners[j] - corners[i])
    stretch = np.zeros(6)
    stretch[2 * j:2 * j + 2], stretch[2 * i:2 * i + 2] = bond, -bond
    springs += np.outer(stretch, stretch)
print(np.linalg.eigvalsh(springs).round(6) + 0)
```

```text
[0.  0.  0.  1.5 1.5 3. ]
```

### Cubic terms

The cubic energy is a sum of products of three amplitudes. Only combinations that no operation changes can appear. In the language of irreps, these are the combinations that transform as $A_1$, the **identity irrep**.

**How many are there?** Let an operation multiply the amplitudes by $\lambda_1,\lambda_2,\ldots$ in the basis of its eigenvectors. The product of three amplitudes is multiplied by $\lambda_i\lambda_j\lambda_k$. The order of the factors does not matter, so the trace on all cubic products is the sum over $i\le j\le k$. It can be written with characters alone:

$$
\chi_{[3]}(g)=\sum_{i\le j\le k}\lambda_i\lambda_j\lambda_k=\tfrac16\big[\chi(g)^3+3\,\chi(g)\,\chi(g^2)+2\,\chi(g^3)\big],
$$

because $\chi(g^n)=\sum_i\lambda_i^n$. The average of $\chi_{[3]}$ over the group is the multiplicity of $A_1$, that is, the number of independent cubic terms. For the vibrations $A_1\oplus E$:

```python
def chi(operation):
    """Character of the three vibrations, A1 + E."""
    i = next(i for i, g in enumerate(group) if np.allclose(g, operation))
    return table["A1"][i] + table["E"][i]


cube = [(chi(g) ** 3 + 3 * chi(g) * chi(g @ g) + 2 * chi(g @ g @ g)) / 6 for g in group]
print(cube, "average", sum(cube) / 6)
```

```text
[10.0, 1.0, 1.0, 2.0, 2.0, 2.0] average 3.0
```

**What are they?** Let $b$ be the amplitude of breathing and $(x,y)$ those of the two $E$ partners in the figure. A rotation by $120^\circ$ multiplies $x+iy$ by $e^{2\pi i/3}$, and the mirror along the dotted line changes $x$ to $-x$. The invariant products are

* $b^3$,
* $b\,(x^2+y^2)$, which contains the squared length $|x+iy|^2$,
* $3x^2y-y^3$, the imaginary part of $(x+iy)^3$. The rotation leaves the cube unchanged. The mirror keeps its imaginary part and reverses its real part.

A term such as $b^2x$ is absent, because no combination of $x$ and $y$ alone is invariant under the rotation. The cubic energy of the triangle has exactly three free numbers:

$$
V_3=\tfrac16\,d_{1}\,b^3+\tfrac12\,d_{2}\,b\,(x^2+y^2)+\tfrac16\,d_{3}\,(3x^2y-y^3).
$$

The combination $3x^2y-y^3$ is also the first term in Eq. (24) of Fu's paper on graphene. The optical vibration of graphene at $\Gamma$ transforms in the same way under rotations by $120^\circ$.

The second derivatives $m_\kappa\omega^2_{A_1}$ and $m_\kappa\omega_E^2$ and the third derivatives $d_1$, $d_2$ and $d_3$ are the **irreducible derivatives** of the triangle. They are found in two steps: *sort the patterns by irrep, then count the products that contain the identity irrep.* A crystal is treated in the same way.

## Part II: a crystal

### Space-group operations

A **space-group operation** $g=\{W|w\}$ maps a fractional position $x$ to $Wx+w$ and leaves the crystal unchanged. $W$ is a rotation or reflection, written as an integer matrix in lattice coordinates. Its Cartesian form is $\mathsf R=AWA^{-1}$. The operation carries each atom onto an equivalent one,

$$
Wx_\kappa+w=x_{g\kappa}+L_\kappa ,
$$

where $g\kappa$ is the equivalent atom and the integer vector $L_\kappa$ is the *cell* that contains the image.

Acting on a displacement wave, $g$ moves the atoms and rotates their displacements, as in the triangle. It also changes the wavevector to $gq=W^{-T}q$. In the basis of waves with the final wavevector $q$, the matrix of $g$ is

$$
\Gamma_q(g)_{g\kappa,\kappa}=e^{-2\pi i\,q\cdot L_\kappa}\;\mathsf R ,
$$

with zeros in all other atom blocks. Compared with the triangle only the phase factor is new. It is the phase difference of the wave between cell 0 and the cell $L_\kappa$.

![A quarter turn about the cell corner sends an atom into the neighbouring cell](../_static/cell_phase.svg)

*A quarter turn about the corner of the cell. The image of the blue atom lies in cell $(-1,0)$. It is a copy of the dashed atom of cell $(0,0)$. The displacement is rotated as well.*

In the figure the atom at $(0.8,0.3)$ goes to $(-0.3,0.8)$. This is the atom at $(0.7,0.8)$, shifted by $L_\kappa=(-1,0)$. The factor is $e^{2\pi i\,q_1}$. At $\Gamma$ all factors are one.

The mirror of the chain is another example. The light atom is at the fractional position 0 and the heavy atom at $\frac12$. The mirror sends $\frac12$ to $-\frac12$, the heavy atom in cell $-1$. At $q=\frac12$ the phase factor is $-1$, and the reflection of the displacement gives another $-1$. The heavy pattern is even, as found in chapter 0.

The force constants transform accordingly. In real space the operation maps a pair of atoms to another pair, and the $3\times3$ block is rotated:

$$
\Phi_{\rm image\ pair}=\mathsf R\,\Phi_{\rm pair}\,\mathsf R^T .
$$

![An operation turns a pair of atoms and its force constants, and can send two atoms of one cell into different cells](../_static/bond_symmetry.svg)

*Left: the block of the image pair is the rotated block of the original pair. Right: the images of two atoms of cell $(0,0)$ can lie in different cells.*

For waves the block also acquires the phase $e^{2\pi i\,gq\cdot(L_{\kappa'}-L_\kappa)}$, because the images of two atoms $\kappa$ and $\kappa'$ can lie in different cells. In matrix form,

$$
\Phi(gq)=\Gamma_{gq}(g)\,\Phi(q)\,\Gamma_{gq}(g)^\dagger .
$$

This can be tested for all 48 operations of diamond, listed without lattice translations:

```python
from irrephon import HarmonicModel, symmetry_report
from irrephon.harmonic.dynamical import central_force_model
from irrephon.symmetry.mechanical import mechanical_matrix
from irrephon.symmetry.structure import diamond
from irrephon.symmetry.operations import space_group_operations

crystal = diamond(3.57)
model = HarmonicModel(crystal, central_force_model(crystal, bond=2.53, stiffness=8.0))
operations = space_group_operations(crystal)
q = np.array([0.13, 0.21, -0.30])

errors = []
for g in operations:
    image = np.linalg.inv(g.rotation).T @ q
    gamma = mechanical_matrix(crystal, g, image)
    expected = gamma @ model.force_constants(q) @ gamma.conj().T
    errors.append(np.linalg.norm(model.force_constants(image) - expected))
print(len(operations), max(errors) < 1e-10)
```

```text
48 True
```

The function `mechanical_matrix` returns $\Gamma$ with an additional factor $e^{2\pi i\,q\cdot w}$, the usual convention for tables of irreps. This factor is common to all atoms and cancels here.

### Star and little group

An operation of the space group either changes a given wavevector $q$ or leaves it unchanged.

![Stars of a general point, M and K in a hexagonal Brillouin zone](../_static/stars.svg)

*Stars in the hexagonal zone of graphene, with 12 operations in the plane. Points of the same colour on the boundary differ by a reciprocal lattice vector and count once.*

The different images $gq$ form the **star** of $q$. Only one member of a star has to be measured, since the equation above gives $\Phi$ at the others. One representative of every star makes up the irreducible Brillouin zone.

The operations that leave $q$ unchanged, up to a reciprocal lattice vector, form the **little group** $G_q$. For them the equation restricts a single matrix,

$$
\Gamma_q(g)\,\Phi(q)=\Phi(q)\,\Gamma_q(g),
$$

as in the triangle. The number of points in the star times the number of operations in the little group is the number of all operations (without lattice translations). A point of high symmetry has a large little group and few independent force constants.

<div class="lab" data-lab="star">
<img src="../_static/star.svg" alt="Eight operations send a general point to eight distinct points of a square Brillouin zone.">
</div>

*A square lattice in two dimensions. The table shows the transformed coordinates before folding, and the dots count distinct wavevectors after folding.*

**Try it.** Go from a general point to the diagonal, then to $X$ and $M$. At $X$ a half-turn takes $(\frac12,0)$ to $(-\frac12,0)$. Why does this row belong to the little group? At $M$ all four corners represent a single wavevector. Check that the number of points in the star times the number of highlighted operations is always eight.

**The frequencies have the symmetry of the star.** Matrices related by $\Phi(gq)=\Gamma\,\Phi(q)\,\Gamma^\dagger$ have the same eigenvalues, so

$$
\omega_j(gq)=\omega_j(q),\qquad \omega_j(-q)=\omega_j(q).
$$

The second relation holds in every crystal, even without a centre of inversion. The force constants are real, so $\Phi(-q)=\Phi(q)^*$, and a Hermitian matrix has the same eigenvalues as its conjugate.

![A sheet with a threefold axis and the sixfold frequency contours of one of its branches](../_static/surface.svg)

*Left: a sheet of two kinds of atoms. A rotation by $60^\circ$ would exchange them, so the axis is only threefold. Right: contours of its highest acoustic branch in the Brillouin zone. The relation between $q$ and $-q$ makes them sixfold.*

### Irreps at a wavevector

The results for the triangle now apply to the little group. The mechanical representation at $q$ contains irrep $\alpha$ with the multiplicity $m_\alpha$,

$$
\Gamma_q\cong\bigoplus_\alpha m_\alpha\,\alpha,\qquad
m_\alpha=\frac1{|G_q|}\sum_{g\in G_q}\chi_\alpha(g)^*\,\mathrm{Tr}\,\Gamma_q(g),\qquad
\sum_\alpha m_\alpha\ell_\alpha=3n_a .
$$

The first formula means that $\Gamma_q$ is block diagonal in a suitable basis, with $m_\alpha$ copies of irrep $\alpha$. The last one counts the displacement components.

By [Schur's lemma](linear-algebra.md#symmetries-that-do-not-commute), the force-constant matrix in a symmetry-adapted basis is

$$
\Phi(q)\cong\bigoplus_\alpha \phi^{(\alpha)}\otimes \mathbf 1_{\ell_\alpha},
$$

with one Hermitian block $\phi^{(\alpha)}$ of size $m_\alpha\times m_\alpha$ per irrep, repeated for each of the $\ell_\alpha$ partners. Three facts follow.

* Every phonon belongs to an irrep and is at least $\ell_\alpha$-fold degenerate.
* If $m_\alpha=1$, symmetry alone determines the space of the $\ell_\alpha$ patterns of the mode. For $\ell_\alpha=1$ this is a single pattern. For $\ell_\alpha>1$ every combination of the partners is also a mode.
* If $m_\alpha>1$, the mode is a combination of the $m_\alpha$ copies. The combination depends on the force constants and, after division by $\sqrt{m_\kappa m_{\kappa'}}$, on the masses. At $\Gamma$ the uniform translations are fixed in advance.

The entries of the blocks are the second-order irreducible derivatives.

**Time reversal.** The equations of motion do not change when time is reversed. Time reversal maps $q$ to $-q$ and conjugates the amplitudes. Combined with a spatial operation that maps $-q$ to $q$, it can make the block $\phi^{(\alpha)}$ real. The block then has $m_\alpha(m_\alpha+1)/2$ parameters instead of the $m_\alpha^2$ of a complex Hermitian matrix. Time reversal can also join two irreps into one degenerate set, as in the [screw axis](nonsymmorphic.md#unfolding-a-screw-axis). The code handles these cases.

<details>
<summary>How time reversal acts, in more detail (can be skipped on first reading)</summary>

Let $g$ be an operation that takes $-q$ to $q$, and let $K_0$ denote complex conjugation. From $\Phi(-q)=\Phi(q)^*$ follows

$$
\Gamma_q(g)\,\Phi(q)^*\,\Gamma_q(g)^\dagger=\Phi(q) .
$$

So $\Gamma_q(g)\,K_0$ commutes with $\Phi(q)$, in addition to the operations of the little group. Two examples:

* **Every atom is a centre of inversion,** as in rocksalt. Take $g$ to be the inversion. It moves no atom to another site, and the matrix with the phase at the atomic positions, $e^{-2\pi i\,q\cdot x_\kappa}\,\Phi_{\kappa\kappa'}(q)\,e^{2\pi i\,q\cdot x_{\kappa'}}$, is real at *every* $q$.
* **The tetragonal crystal of the [example below](#example-a-crystal-by-hand)** at $q=(\xi,0,0)$. The mirror $m_y$ keeps $q$ and forbids the $xy$ and $yz$ entries for atom 1. The $xz$ entry may still be any complex number. The half turn takes $-q$ to $q$ and reverses the sign of this entry. Together with the conjugation it requires $\Phi_{xz}=-\Phi_{xz}^*$, so the entry is purely imaginary:

$$
\Phi_{11}(\xi,0,0)=\begin{pmatrix}a & 0 & ib \\ 0 & c & 0 \\ -ib & 0 & d\end{pmatrix},\qquad a,b,c,d\ \text{real}.
$$

The effect on an irrep $\alpha$ can be read from its characters. Sum over all operations $g$ that take $q$ to $-q$ (**Herring's criterion**):

$$
\frac{1}{|G_q|}\sum_{gq=-q}\varphi(g)\,\chi_\alpha(g^2)=\begin{cases}
+1 & \text{the block is real, no additional degeneracy,}\\
-1 & \text{the irrep is paired with a copy of itself,}\\
\phantom{+}0 & \text{the irrep is paired with a different one.}
\end{cases}
$$

The phase $\varphi(g)$ is one for symmorphic groups. In the last two cases two sets of modes share one frequency.

</details>

### Example: rocksalt

`symmetry_report` lists each irrep as (name, dimension, multiplicity). The names are those of the tables by Cracknell, Davies, Miller and Love (CDML). A letter stands for the wavevector, with `GM` for $\Gamma$. A number counts its irreps, and a sign gives the parity under inversion, if there is one.

```python
from irrephon import Crystal
from irrephon.harmonic.dynamical import eigenvalues_to_thz

a = 5.66
nacl = Crystal(
    lattice=a / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    species=["Na", "Cl"],
    frac=[[0, 0, 0], [0.5, 0.5, 0.5]],
    masses=[22.99, 35.45],
)
for name, point in {"Γ": [0, 0, 0], "L": [0.5, 0, 0], "X": [0.5, 0.5, 0]}.items():
    report = symmetry_report(nacl, point)
    print(name, sorted(report["irreps"]), report["n_irreducible_derivatives"])
```

```text
Γ [('GM4-', 3, 2)] 1
L [('L1+', 1, 1), ('L2-', 1, 1), ('L3+', 2, 1), ('L3-', 2, 1)] 4
X [('X3-', 1, 2), ('X5-', 2, 2)] 6
```

The products of dimension and multiplicity add up to $3n_a=6$. The last number counts the irreducible derivatives.

* **$\Gamma$.** The displacements of Na and of Cl each transform like a vector. In a cubic crystal $x$, $y$ and $z$ are partners of a three-dimensional irrep. Its CDML name is $\Gamma_4^-$. Spectroscopists write $T_{1u}$, the Mulliken name of the same irrep. It occurs twice, once per atom. One combination is the uniform translation, which costs no energy. *One* derivative remains, the optical force constant.
* **$L$.** Four different irreps occur once each. Inversion through a Na atom reverses the Na pattern and keeps the Cl pattern, so the two sublattices are not coupled, as in the chain at $q=\frac12$. There are *four* derivatives, for motion along and perpendicular to the wavevector and for each atom.
* **$X$.** Longitudinal motion belongs to a one-dimensional irrep and transverse motion to a two-dimensional one. Each occurs twice, once per atom, and the two sublattices are coupled. A real symmetric $2\times2$ block has three parameters, so there are *six* derivatives.

A $2\times2\times2$ mesh of rocksalt therefore needs $1+4+6=11$ numbers at second order. Together, the three representative matrices at $\Gamma$, $L$ and $X$ contain $108$ entries. The full mesh has eight such matrices.

<div class="lab" data-lab="schur">
<img src="../_static/schur.svg" alt="Rocksalt force-constant matrix at X in the Cartesian basis versus the block-diagonal symmetry-adapted basis.">
</div>

*Left: the $6\times 6$ Cartesian force-constant matrix $\Phi(q)$ of rocksalt. Middle: the same matrix in the symmetry-adapted basis $U^\dagger\Phi(q)U = \bigoplus_\alpha \phi^{(\alpha)}\otimes\mathbf{1}_{\ell_\alpha}$. Right: frequencies and $\mathrm{Na}/\mathrm{Cl}$ eigenvector shares.*

**Try it.** At $L$ every multiplicity is one. Changing $d_1$ or $d_2$ changes the frequencies but not the patterns. At $X$ the multiplicities are two. The coupling $d_{12}$ mixes Na and Cl in the longitudinal block. The two transverse blocks (teal) stay identical.

### Example: real forces for NaCl

Forces from an electronic-structure code have the symmetry of the crystal only within numerical errors. This example determines the derivatives at $X$ from such forces and measures the error.

The numbers below are from a DFT calculation (VASP, PBE, $a=5.66\ \mathrm{Å}$). The supercell holds two primitive cells, so it contains the waves at $\Gamma$ and at one arm of $X$, $q=(0,\frac12,\frac12)$, which points along the Cartesian $x$ axis. We displaced all four atoms along a pattern without any symmetry and calculated the forces, once with $+h$ and once with $-h$. We did the same for a second pattern. `response` is the difference of the two forces divided by $2h$, in $\mathrm{eV/Å^2}$. Both arrays are ordered as (pattern, cell, atom, axis):

```python
u = np.array([
    [[[-0.6387, -0.4572, -0.6190], [ 0.0239, -0.0028, -0.3278]],
     [[ 0.6133,  0.0746,  0.0703], [ 0.1618, -0.0113,  0.3953]]],
    [[[-0.4843,  0.7104, -0.2438], [-0.5757, -0.6062,  0.2293]],
     [[-0.6351,  0.6752,  0.3753], [ 0.2614,  0.6415,  0.6944]]],
])
response = np.array([
    [[[ 1.3234,  0.6023,  1.2245], [-0.2290,  0.0332,  0.7330]],
     [[-1.0716, -0.1625, -0.4873], [-0.0229, -0.4731, -1.4703]]],
    [[[ 0.1037, -0.2206,  1.1535], [ 1.0152,  2.1031,  0.3178]],
     [[ 0.8570, -1.3937, -0.2030], [-1.9760, -0.4888, -1.2683]]],
])
```

At $X$ the two cells move in opposite directions. Half their difference is therefore the part at $X$. In general, a $6\times6$ matrix needs six patterns. At $X$, however, the mirrors perpendicular to $y$ and to $z$ belong to the little group, so motions along $x$, $y$ and $z$ are not coupled. Each axis has its own $2\times2$ matrix for Na and Cl, and two patterns are sufficient:

```python
u_x, f_x = (array[:, 0] - array[:, 1] for array in (u / 2, response / 2))
for axis, name in enumerate("xyz"):
    phi = np.linalg.solve(u_x[:, :, axis], -f_x[:, :, axis]).T
    print(name, phi.round(2).tolist())
```

```text
x [[1.97, -0.54], [-0.55, 3.47]]
y [[1.45, 0.98], [0.99, 2.11]]
z [[1.45, 0.98], [0.96, 2.13]]
```

The solution did not assume that these matrices are symmetric or that $y$ and $z$ are equivalent. Both are true to about $0.03\ \mathrm{eV/Å^2}$, which is the numerical error of the forces.

Now we impose the symmetry. Six irreducible derivatives must describe all twelve force components at $X$:

```python
X = [0, 0.5, 0.5]
basis = [b.real for b in symmetry_report(nacl, X)["derivative_basis"]]
design = np.array([-(u_x.reshape(2, 6) @ b.T).ravel() for b in basis]).T
numbers = np.linalg.lstsq(design, f_x.ravel())[0]
misfit = np.linalg.norm(design @ numbers - f_x.ravel()) / np.linalg.norm(f_x)
print(len(numbers), "numbers for", f_x.size, "force components")
print("misfit below 0.3 %:", misfit < 0.003)

phi = sum(c * b for c, b in zip(numbers, basis))
root = np.sqrt(np.repeat(nacl.masses, 3))
print(eigenvalues_to_thz(np.linalg.eigvalsh(phi / np.outer(root, root))).round(2))
```

```text
6 numbers for 12 force components
misfit below 0.3 %: True
[2.56 2.56 4.19 4.84 4.84 5.23]
```

The six numbers reproduce the forces to a fraction of a percent. The rest is numerical noise and the small effect of higher-order terms. The frequencies, in $\mathrm{THz}$, contain two exact doublets, the transverse modes.

Symmetry thus reduces the number of unknowns, so a few forces determine them, and the remaining forces test the calculation. [Chapter 3](3-measurement.md) makes this a systematic procedure.

### Example: a crystal by hand

The irreps can be counted by hand even for a large cell. Take a tetragonal crystal with the symmetry $P4mm$ and ten atoms per cell, an example due to [Eckold](https://doi.org/10.1107/97809553602060000911). The symmetry consists of a fourfold axis along $z$ and four mirrors that contain it. Atom 1 is at the corner of the cell. Atom 2 is on the axis through the centre of the cell. The other eight are equivalent to each other.

![Ten atoms in the cell, and their force constants before and after sorting by irrep](../_static/by_hand.svg)

*Left: the cell seen along the axis. The mirrors are dotted. Middle: the $30\times30$ force-constant matrix at $\Gamma$. Blue entries may be nonzero. Right: the same matrix after sorting the patterns by irrep.*

**Step 1. Find the atoms that stay.** At $\Gamma$ there are no phases, so an atom stays if its image is a copy of itself in any cell. Atoms 1 and 2 lie on fourfold axes and stay under every operation. The eight others stay only under the identity.

**Step 2. Add up the traces.** Each atom that stays contributes the trace of the $3\times3$ rotation matrix. This is $3$ for the identity, $1$ for a quarter turn, $-1$ for a half turn and $1$ for a mirror.

| $4mm$ | identity | 2 quarter turns | half turn | 2 mirrors $\perp x,y$ | 2 diagonal mirrors |
|---|---|---|---|---|---|
| atoms that stay | $10$ | $2$ | $2$ | $2$ | $2$ |
| **displacements** | $30$ | $2$ | $-2$ | $2$ | $2$ |
| $A_1$ | $1$ | $1$ | $1$ | $1$ | $1$ |
| $A_2$ | $1$ | $1$ | $1$ | $-1$ | $-1$ |
| $B_1$ | $1$ | $-1$ | $1$ | $1$ | $-1$ |
| $B_2$ | $1$ | $-1$ | $1$ | $-1$ | $1$ |
| $E$ | $2$ | $0$ | $-2$ | $0$ | $0$ |

**Step 3. Average over the eight operations.** For $A_1$ this is $(30+2\cdot2-2+2\cdot2+2\cdot2)/8=5$, and for $E$ it is $(2\cdot30+2\cdot2)/8=8$. The remaining three irreps occur three times each. Check: $5+3+3+3+2\cdot8=30$.

**Step 4. Count the constants.** Each irrep has one real symmetric block, which the two partners of $E$ have in common. This gives $15+6+6+6+36=69$ numbers instead of the $30\cdot31/2=465$ of a symmetric matrix. The uniform translation along $z$ belongs to $A_1$, and those along $x$ and $y$ to $E$. Removing them shrinks these blocks from 5 to 4 and from 8 to 7, and leaves $10+6+6+6+28=56$.

```python
ring = [(0.2, 0.1), (0.8, 0.9), (0.9, 0.8), (0.1, 0.8), (0.2, 0.9), (0.8, 0.1), (0.9, 0.2), (0.1, 0.2)]
tetragonal = Crystal(
    lattice=np.diag([6.0, 6.0, 5.0]),
    species=["Ba", "Ti"] + 8 * ["O"],
    frac=[[0, 0, 0], [0.5, 0.5, 0.6]] + [[x, y, 0] for x, y in ring],
    masses=[137.33, 47.87] + 8 * [16.0],
)
report = symmetry_report(tetragonal, [0, 0, 0])
print(sorted((d, m) for _, d, m in report["irreps"]), report["n_irreducible_derivatives"])
```

```text
[(1, 3), (1, 3), (1, 3), (1, 5), (2, 8)] 56
```

**The patterns.** The displacements of atoms 1 and 2 alone transform as $A_1$ (along $z$) and $E$ (along $x$ and $y$). In every $A_2$, $B_1$ or $B_2$ mode these two atoms are therefore at rest, whatever the force constants are. In an $A_1$ mode they can move only along $z$.

The patterns are found with a **projection operator**. It applies all operations to a displacement and adds the results with the characters as weights:

$$
P^{(\alpha)}=\frac{\ell_\alpha}{|G_q|}\sum_{g\in G_q}\chi_\alpha(g)^*\,\Gamma_q(g) .
$$

The result contains only the part that belongs to irrep $\alpha$. For example, let $x_3$ be a unit displacement of atom 3 along $x$. The projection onto $A_1$ is

$$
P^{(A_1)}x_3=\tfrac18\,(x_3-x_4-y_5-y_6+x_7-x_8+y_9+y_{10}).
$$

Repeat this with other displacements until all $m_\alpha\ell_\alpha$ patterns are found, and orthonormalize them. These patterns are the **symmetry coordinates**. In this basis the force-constant matrix has the blocks shown above.

<div class="lab" data-lab="projection">
<img src="../_static/projection.svg" alt="Projected patterns of A1, A2 and B1 in the ten-atom cell, starting from atom 3 moving along x">
</div>

*Projection of a single displacement in the ten-atom cell.*

**Try it.** Start from $z_1$ and go through all irreps: only $A_1$ survives. Start from $x_1$: only $E$ survives. Then start from $x_3$ and compare $A_1$, $A_2$, $B_1$ and $B_2$. All of them leave atoms 1 and 2 at rest.

For a two-dimensional irrep the characters do not separate the partners. Replacing $\chi_\alpha(g)$ by the diagonal matrix element $\rho^{(\alpha)}_{\mu\mu}(g)$ gives partner $\mu$ alone. The figure does this for $E$.

### Following a branch

A calculation returns the frequencies at each $q$ in ascending order. To draw branches, one has to decide which frequency at one $q$ continues to which frequency at the next. Symmetry determines how the irreps at a special point split along a line, and which branches can cross.

**From a point to a line.** The little group of a line is a subgroup of the little group of its end point. An irrep $\alpha$ of the point can therefore split into several irreps $\beta$ of the line. The multiplicity of $\beta$ follows from the characters of the smaller group:

$$
m_\beta=\frac1{|G_{\rm line}|}\sum_{g\in G_{\rm line}}\chi_\beta(g)^*\,\chi_\alpha(g).
$$

These rules are called **compatibility relations**. For rocksalt they can be read from the dimensions alone:

```python
for name, point in {"Γ": [0, 0, 0], "Γ–X": [0.2, 0.2, 0], "Γ–L": [0.2, 0, 0], "L": [0.5, 0, 0]}.items():
    print(name, [(d, m) for _, d, m in symmetry_report(nacl, point)["irreps"]])
```

```text
Γ [(3, 2)]
Γ–X [(1, 2), (2, 2)]
Γ–L [(1, 2), (2, 2)]
L [(1, 1), (1, 1), (2, 1), (2, 1)]
```

At $\Gamma$ the directions $x$, $y$ and $z$ are partners. Along a line only rotations about the wavevector and mirrors that contain it remain, so the triplet splits into one longitudinal mode and a transverse pair, $3\to1+2$. At $L$ the operations that reverse $q$ also belong to the little group. The two longitudinal branches, which have the same irrep along the line, have different irreps at $L$, one for each atom.

In the $P4mm$ crystal above, a wavevector along $x$ keeps only the mirror $m_y$ besides the identity. Its two irreps are $\Delta_1$ (even) and $\Delta_2$ (odd). The mirror column of the character table gives the splitting:

![Each irrep of the P4mm crystal at the zone centre continues into even or odd branches](../_static/compatibility.svg)

*$A_1$ and $B_1$ are even under the mirror and continue as $\Delta_1$. $A_2$ and $B_2$ are odd and continue as $\Delta_2$. The pair $E$ has the character $0$ and splits into one of each. The curves are sketches.*

**Crossing or not.** Two branches with *different* irreps are not coupled and can cross. Two branches with the *same* irrep belong to the same block. For a real $2\times2$ block of the dynamical matrix,

$$
\begin{pmatrix}a&c\\c&b\end{pmatrix},\qquad
\omega_\pm^2=\frac{a+b}2\pm\sqrt{\left(\frac{a-b}2\right)^2+c^2}.
$$

The two frequencies are equal only if $a=b$ and $c=0$. Along a line only one parameter varies, so both conditions are fulfilled only by coincidence. Usually the branches approach each other, exchange their displacement patterns and separate again. This is an **avoided crossing** or anticrossing.

![Two branches cross on the symmetry line and repel on a tilted path](../_static/crossing.svg)

*Upper three branches of a rocksalt spring model without electric fields. Left: on the line $\Gamma$–$X$ the longitudinal and transverse branches have different irreps. Right: a path tilted away from the line, inside a mirror plane. Only this mirror remains. Modes with motion inside the plane are even, those with motion perpendicular to it are odd.*

On the tilted path the longitudinal mode and one transverse mode are both even, and a gap opens between them. The other transverse mode is odd and still crosses. The lines of a plot must therefore be connected by irreps and not by the apparent smoothness of the curves.

In the next figure the coupling $c$ increases with the tilt of the path.

<div class="lab" data-lab="crossing">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

**Try it.** Set $c=0$ and move $q$ through the crossing. The longitudinal mode (blue) stays longitudinal. Then choose $c=8$ and repeat. The branches no longer meet, and the upper one turns gradually from transverse (orange) to longitudinal. The two modes exchange their patterns.

**Connecting a whole line.** Sort the modes by irrep first and by frequency second. Within one irrep the order does not change, so the first mode at one point continues to the first mode at the next, and so on. `band_structure` does this. For the left panel of the figure above it gives:

```python
from irrephon import band_structure
from irrephon.harmonic.dynamical import central_force_model

springs = central_force_model(nacl, 2.83, 0.7) + central_force_model(nacl, 4.01, 0.9)
line, = band_structure(nacl, springs, [[0, 0, 0], [0.5, 0.5, 0]], points=6)
print(line.irreps)
print(line.frequencies.round(2) + 0.0)
print("at Γ:", line.start)
```

```text
['DT1', 'DT1', 'DT5', 'DT5', 'DT5', 'DT5']
[[ 0.    7.49  0.    0.    7.49  7.49]
 [ 3.28  7.58  1.69  1.69  7.7   7.7 ]
 [ 6.02  7.96  3.21  3.21  8.22  8.22]
 [ 7.23  9.29  4.4   4.4   8.83  8.83]
 [ 7.51 10.67  5.16  5.16  9.3   9.3 ]
 [ 7.59 11.17  5.42  5.42  9.48  9.48]]
at Γ: {'GM4-': {'DT1': 1, 'DT5': 1}}
```

The second column is the longitudinal optical branch. It starts below the transverse pair in the last two columns and ends above it, without changing its column. `start` and `end` hold the compatibility relations at the two ends. The points between $\Gamma$ and $X$ form the line $\Delta$, written `DT`. The triplet $\Gamma_4^-$ contains the longitudinal irrep $\Delta_1$ and the transverse pair $\Delta_5$ once each.

`phonon_spectrum` also returns the irrep of each mode at single wavevectors.

### Infrared and Raman activity

The wavelength of infrared or visible light is hundreds to thousands of times larger than a unit cell. In processes with one phonon, light therefore couples only to phonons close to $\Gamma$. Symmetry determines which modes are active.

* **Infrared absorption.** The electric field couples to the electric dipole of the crystal. A mode can absorb light if its displacement changes the dipole, which is a vector. Its irrep must occur in the representation of the vector $(x,y,z)$, whose character $\chi_v(g)$ is the trace of the $3\times3$ rotation matrix.
* **Raman scattering.** Light is scattered with a change of frequency. The mode must change the polarizability, a symmetric tensor. Its irrep must occur among the products $xx,xy,\ldots,zz$, with the character $\chi_T(g)=\frac12[\chi_v(g)^2+\chi_v(g^2)]$.
* **Silent modes** are neither infrared nor Raman active.

![The optical mode of rocksalt creates a dipole and absorbs light, that of diamond changes the polarizability and scatters it](../_static/light.svg)

*The same motion in two crystals. Left: ions of opposite charge create a dipole and absorb light. Right: equal atoms create no dipole, but they change the polarizability. The scattered light has a frequency lowered or raised by that of the phonon.*

The counting formula with these characters gives the active irreps. For the $P4mm$ crystal:

| $4mm$ | identity | 2 quarter turns | half turn | 2 mirrors $\perp x,y$ | 2 diagonal mirrors | decomposition |
|---|---|---|---|---|---|---|
| $\chi_v$ (IR) | $3$ | $1$ | $-1$ | $1$ | $1$ | $A_1\oplus E$ |
| $\chi_T$ (Raman) | $6$ | $0$ | $2$ | $2$ | $2$ | $2A_1\oplus B_1\oplus B_2\oplus E$ |

Modes with the irreps $A_1$ and $E$ appear in both kinds of spectra, $B_1$ and $B_2$ only in Raman scattering, and $A_2$ in neither. At $\Gamma$, `symmetry_report` performs the test and lists (name, number of optical modes, infrared, Raman). A degenerate set counts as one mode:

```python
from irrephon.symmetry.structure import diamond, perovskite

for name, cell in {"rocksalt": nacl, "diamond": diamond(), "perovskite": perovskite(), "P4mm": tetragonal}.items():
    print(name, sorted(mode[1:] for mode in symmetry_report(cell, [0, 0, 0])["optical_modes"]))
```

```text
rocksalt [(1, True, False)]
diamond [(1, False, True)]
perovskite [(1, False, False), (3, True, False)]
P4mm [(3, False, False), (3, False, True), (3, False, True), (4, True, True), (7, True, True)]
```

The last line agrees with the count by hand. The multiplicities were $5,3,3,3,8$, and the translations take one from $A_1$ and one from $E$.

Rocksalt absorbs infrared light: the two ions carry opposite charges and move against each other. The same motion in diamond involves two equal atoms and creates no dipole, but it changes the polarizability. In a crystal with a centre of inversion a vector is odd and a symmetric tensor is even, so no mode can be both infrared and Raman active. The cubic perovskite has three infrared modes and one silent mode.

Symmetry does not determine the intensity. An allowed line can be too weak to be observed. In a polar crystal, the infrared modes also split into transverse and longitudinal ones, see [chapter 4](4-interpolation.md#polar-crystals).

## Part III: several waves together

Anharmonic terms contain products of three or more waves, and an unstable crystal can distort along several modes at once. The methods of Part II apply to both.

### Any order

At order $N$ the operation acts on every leg of the dynamical tensor $D$,

$$
D_{gq_1\cdots gq_N}=\big[\Gamma_{gq_1}(g)^*\otimes\cdots\otimes\Gamma_{gq_N}(g)^*\big]\,D_{q_1\cdots q_N}.
$$

This formula requires $\Gamma_q(g)$ without the additional factor $e^{2\pi iq\cdot w}$ mentioned above. In an Umklapp tuple the wavevectors add up to a nonzero integer vector, and the factors of the legs would not cancel for a fractional $w$.

Four kinds of operation relate or restrict the tensors:

1. space-group operations,
2. permutations of the legs,
3. time reversal, $D_{-q_1\cdots-q_N}=D_{q_1\cdots q_N}^*$,
4. uniform translations, which remove the acoustic displacements from every leg at $\Gamma$.

Two concepts generalize the star and the little group. Wavevector tuples connected by the first three kinds form an **orbit**, and one representative of each orbit is enough. The operations that return the representative to itself form its **stabilizer** $H$. The average over the stabilizer is a projection onto the invariant tensors. Its trace over the real numbers is the number of independent parameters,

$$
n_{\rm ID}=\frac1{|H|}\sum_{g\in H}\mathrm{Tr}_{\mathbb R}\,g .
$$

Here $\mathrm{Tr}_{\mathbb R}\,g$ is the trace of the matrix with which $g$ acts on the tensors. This is the formula for the multiplicity of the identity irrep, as in the triangle. Equivalently, decompose the product of the irreps on the legs: each occurrence of the identity irrep gives one irreducible derivative. If legs share a wavevector, only their *symmetrized* product counts. For example, $[T_{1u}\otimes T_{1u}]=A_{1g}\oplus E_g\oplus T_{2g}$ contains the identity $A_{1g}$ once. This is $x^2+y^2+z^2$, the single derivative found at $\Gamma$ above.

`OrderMesh` performs this construction for every orbit of a mesh. `invariant_counts` obtains the same totals independently from real-space characters.

```python
from irrephon import OrderMesh, invariant_counts

mesh = 2 * np.eye(3, dtype=int)
print([OrderMesh(nacl, mesh, order).count for order in (2, 3)])
print(invariant_counts(nacl, mesh, 3))
```

```text
[11, 33]
[11, 33]
```

The supercell has 16 atoms and 48 displacement components, so its cubic tensor has $48^3=110\,592$ entries. Symmetry reduces them to 33 numbers.

### Choice of coordinates

The invariant tensors of an orbit form a real vector space. In a basis $\Theta_i$ of it,

$$
D_{q_1\cdots q_N}=\sum_i d_i\,\Theta_i .
$$

The real numbers $d_i$ are the coefficients that the package fits. Their *number* is fixed by symmetry. Their *values* depend on the basis. In the triangle, for example, $d_3$ changes its sign if both $E$ partners are reversed.

`OrderMesh` uses an orthonormal basis that is convenient for computing but otherwise arbitrary. Only the tensor, not a single coefficient, has a physical meaning. To print values that can be compared with a paper, name the partners and use [`SymmetryCoordinates`](../IRREDUCIBLE.md). Signs and rotations of the partners are still a convention that both sides have to share.

### Requirements on the mesh

The mesh must map onto itself under the space group. An equal multiple of the three primitive vectors always qualifies. For other shapes the code checks and raises an error.

The symmetry that is found depends on the tolerance `symprec` in $\mathrm{Å}$. Coordinates rounded to a few decimals can hide symmetry, and the mesh classes warn when a ten times larger tolerance finds more operations.

### Freezing in a mode

A mode with $\omega^2<0$ lowers the energy when the crystal is displaced along it. The structure is unstable and distorts until higher-order terms balance the gain in energy. Symmetry does not give the size of the distortion, but it gives a short list of possible structures.

For a single mode only the sign of the distortion can vary. For a degenerate set any linear combination of the partners is also a mode. Take a cubic perovskite $ABX_3$. The octahedra around the $B$ atoms can tilt about $x$, $y$ or $z$, alternating from cell to cell. At $R=(\frac12,\frac12,\frac12)$ these three tilts are partners of one irrep, so the tilt axis can have any direction.

![A layer of alternately tilted octahedra, and special directions of the tilt axis on a cube](../_static/tilt.svg)

*Left: one layer of octahedra seen along the tilt axis. In the layers above and below, the tilts are reversed. Right: the special directions of the axis. They point to the faces, edges and corners of a cube.*

The operations that leave the distorted crystal unchanged form the **isotropy subgroup** of the pattern. A general direction has a small isotropy subgroup, special directions have larger ones. They are found in three steps:

1. Each operation $g$, including shifts by a lattice vector, acts as a matrix on the possible patterns.
2. The patterns that $g$ leaves unchanged form a line, a plane or a larger space, the solutions of $(\Gamma(g)-1)\,v=0$.
3. Every intersection of these spaces belongs to one isotropy subgroup.

`distortions` does this. In the model below, stiff springs hold the octahedra together and weak ones resist the tilts, so the tilts are the softest modes at $R$. In an unstable crystal they would have $\omega^2<0$, which the package prints as a negative frequency. The analysis is the same:

```python
from irrephon import distortions, mode_patterns

a, cubic = 5.763, perovskite(5.763)
soft = HarmonicModel(cubic, central_force_model(cubic, a / 2, 10.0) + central_force_model(cubic, 0.87 * a, 0.05))
R = [0.5, 0.5, 0.5]
print(soft.frequencies(R)[:4].round(2))
tilts = mode_patterns(cubic, soft, R)  # the lowest mode and its partners
for d in distortions(cubic, [(R, tilts)]):
    print(d.number, d.symbol, "free amplitudes:", d.dimension, "variants:", d.variants)
```

```text
[0.44 0.44 0.44 0.57]
140 I4/mcm free amplitudes: 1 variants: 6
167 R-3c free amplitudes: 1 variants: 8
74 Imma free amplitudes: 1 variants: 12
15 C2/c free amplitudes: 2 variants: 24
12 C2/m free amplitudes: 2 variants: 24
2 P-1 free amplitudes: 3 variants: 48
```

The first three lines are the special directions of the figure. The number of variants counts equivalent choices: 6 faces, 8 corners and 12 edges of the cube. In a real crystal they appear as domains. In the next two lines the axis lies anywhere in a certain plane, and the last line is a general direction.

`d.structure(0.1)` returns the distorted supercell, with a largest displacement of $0.1\ \mathrm{Å}$, as input for a relaxation. Only such a calculation shows which candidate has the lowest energy.

**Several wavevectors.** A mode at $q$ has equal partners at all points of its star, and they can freeze in together. `distortions` includes them unless `star=False`. Different modes can also be combined by listing them. The tilts at $R$ and those at $M=(\frac12,\frac12,0)$, where neighbouring layers tilt alike, together give the structure $Pnma$ of many real perovskites, with a tilt of the second kind about one axis and of the first kind about the other two.

## Summary

* Displacement patterns are classified by irreps. Patterns of different irreps are not coupled, and partners have the same frequency.
* Operations that change $q$ generate its star. Operations that keep $q$ form its little group. The irreps of the little group classify the phonons at $q$.
* Branches with different irreps can cross. Branches with the same irrep usually repel.
* The frequencies at $q$, at $-q$ and at all points of the star are equal.
* Irreducible derivatives are the coefficients of the products that symmetry allows. Characters count them.
* Freezing in a mode lowers the symmetry. For a degenerate mode the remaining space group depends on the direction chosen among the partners.
* In a [nonsymmorphic group](nonsymmorphic.md), fractional translations can force degeneracies on the zone boundary.

## Exercises

1. Three equal atoms at the corners of an equilateral triangle may also move *out of the plane*. Find the irreps of these three displacements under $C_{3v}$. How many of them are vibrations?
2. A two-dimensional irrep occurs three times at some $q$. How many second-order irreducible derivatives belong to it if its block is real, and how many if it is complex? How many different frequencies does it give?
3. In the triangle, why is there no cubic term $b\,xy$?
4. The five irreps of the point group $4mm$ have the dimensions $1,1,1,1,2$. On the line $\Gamma$–$X$ of a square lattice only the mirror that contains the line survives, besides the identity. Into what does the two-dimensional irrep, with the character $0$ for this mirror, split?

<details>
<summary>Solutions</summary>

**1.** None of the six operations changes the direction of a displacement out of the plane, so the character counts the atoms that stay in place: 3, 0, 1. This gives $m_{A_1}=(3+0+3)/6=1$, $m_{A_2}=(3+0-3)/6=0$ and $m_E=(6+0+0)/6=1$. The $A_1$ pattern is a translation. The $E$ pair consists of two rotations about axes in the plane. None is a vibration, as expected for three atoms.

**2.** Real: $m(m+1)/2=3\cdot4/2=6$. Complex: $m^2=3^2=9$. There are three frequencies, each occurring twice.

**3.** The mirror reverses $x$ and keeps $b$ and $y$, so $b\,xy$ changes sign.

**4.** The two irreps of the line are even ($+1$) and odd ($-1$) under the mirror. The counting gives $m_\pm=\frac12(1\cdot2\pm1\cdot0)=1$, so the pair splits into one even and one odd branch.

</details>

**Further reading.** G. Eckold, *Phonons*, International Tables for Crystallography Vol. D, chapter 2.1 (2013), [doi:10.1107/97809553602060000911](https://doi.org/10.1107/97809553602060000911), Sec. 2.1.3, applies the same tools to phonons. It continues the $P4mm$ example to explicit symmetry coordinates. J. L. Birman, *Theory of Crystal Space Groups and Lattice Dynamics* (Springer, 1984), is the comprehensive source. M. S. Dresselhaus, G. Dresselhaus and A. Jorio, *Group Theory* (Springer, 2008), is a good first course. C. J. Howard and H. T. Stokes, Acta Cryst. B **54**, 782 (1998), work out all combinations of octahedral tilts in perovskites. The program ISODISTORT finds the distortions of a parent structure for any irrep.
