# 2. Symmetry

**Which force constants does symmetry relate, and how many independent numbers remain?**

In the [chain](0-chain.md), a mirror took each of our patterns into itself or its negative. Only even products survived in the energy. A rotation can instead turn one pattern into a mixture of several. To use symmetry in that case, we need to identify which patterns transform together.

The chapter has four parts.

1. A **triangle** of three atoms, where every step can be drawn.
2. A **crystal**, which adds wavevectors. This part covers the phonons at one $q$.
3. **Several waves together**: anharmonic terms of any order, and distortions of unstable crystals.
4. **Nonsymmorphic groups**, whose operations contain fractions of a lattice vector.

## Part I: a triangle

Three equal atoms sit at the corners of an equilateral triangle and move in the plane. Six operations map the triangle onto itself: the identity, rotations by $120^\circ$ and $240^\circ$, and three mirrors. This group is called $C_{3v}$.

### Operations become matrices

The triangle has $3\times2=6$ displacement components. Let one of the operations act on a displaced triangle. It does two things at once: it *moves* each atom to another corner, and it *turns* the arrow attached to the atom. Both are linear, so each operation is a $6\times6$ matrix $\Gamma(g)$.

Doing $h$ first and $g$ afterwards is the operation $gh$, and the matrices multiply in the same way, $\Gamma(g)\Gamma(h)=\Gamma(gh)$. Such a set of matrices is a **representation** of the group. This particular one, which acts on atomic displacements, is the **mechanical representation**.

### Patterns that stay among themselves

In the basis of $x$ and $y$ components of each atom, the matrices mix everything. A better basis exists:

![Breathing, rotation and the two partners of the E vibration of a triangle](../_static/triangle.svg)

*The patterns of the triangle. The two uniform translations are not drawn.*

* The **breathing** pattern turns into itself under every operation. Such a pattern is called $A_1$.
* The **rotation** pattern is unchanged by rotations and reversed by every mirror. This is $A_2$.
* The last two patterns, called $E$, are different. A mirror along the dotted line reverses the first and keeps the second, but a rotation by $120^\circ$ turns each into a *mixture of the two*. No choice of two patterns avoids this. They form an inseparable pair of **partners**.
* The two uniform translations are also a pair of type $E$.

<div class="lab" data-lab="triangle">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*An operation carries every atom to its new corner and turns its arrow. The numbers say how much of each pattern the displacement contains.*

**Try it.** Apply each operation to breathing, to rotation and to a partner. Watch the last column. Then start from one displaced atom. Its content moves between partners but never from one type to another. This separation is what makes irreps useful.

In this basis every $\Gamma(g)$ is block diagonal, with blocks of size 1, 1, 2 and 2. The [linear algebra toolbox](linear-algebra.md#the-triangle-step-by-step) shows these matrices and how to get there. Blocks that cannot be reduced further are **irreducible representations**, or **irreps**. The dimension $d_\alpha$ of an irrep is the number of its partners.

Think of an irrep as a *type of behaviour*. Breathing and rotation are two types. The $E$ vibration and the translation are two different patterns of the *same* type: when the triangle is rotated, both pairs mix in the same way.

### Counting with characters

It is not necessary to find the patterns in order to count them. The trace of a matrix does not depend on the basis. The trace of an irrep matrix is its **character** $\chi_\alpha(g)$, and tables of characters exist for all groups. This is the one for $C_{3v}$:

| | identity | 2 rotations | 3 mirrors |
|---|---|---|---|
| $A_1$ | $1$ | $1$ | $1$ |
| $A_2$ | $1$ | $1$ | $-1$ |
| $E$ | $2$ | $-1$ | $0$ |
| **displacements** | **6** | **0** | **0** |

The last row is quick to find. An atom that moves to another corner contributes nothing to the trace. A rotation moves all three atoms. A mirror keeps one atom, whose arrow components contribute $+1$ and $-1$. The sum is zero again.

**Read the table as three simultaneous equations.** Suppose the displacement space contains $a$ copies of the breathing type, $b$ of the rotation type and $c$ of the two-dimensional type. The trace of a block diagonal matrix is the sum of the traces of its blocks.

| Operation | Equation | What it tells us |
|---|---|---|
| Mirror | $a-b=0$ | The two one-dimensional types occur equally often. |
| Rotation by $120^\circ$ | $a+b-c=0$ | The pair occurs twice as often as either singlet. |
| Identity | $a+b+2c=6$ | There is one copy of each singlet and two copies of the pair. |

There is a shortcut. Multiply two rows of the character table entry by entry, weight the columns by 1, 2 and 3 (the numbers of operations), then divide the sum by six. Different irrep rows give zero. A row paired with itself gives one. For instance the squared length of the $E$ row is $(1\cdot 2^2+2\cdot(-1)^2+3\cdot 0)/6=1$. Taking this inner product with the displacement row therefore extracts just the desired coefficient. For complex characters we conjugate the first row, as in a complex vector inner product.

The number of times that irrep $\alpha$ occurs, its **multiplicity** $m_\alpha$, is an average over the group:

$$
m_\alpha=\frac1{|G|}\sum_g\chi_\alpha(g)^*\,\mathrm{Tr}\,\Gamma(g).
$$

Here only the identity contributes, so $m_{A_1}=\frac{1\cdot6}{6}=1$, $m_{A_2}=1$ and $m_E=\frac{2\cdot 6}6=2$. Check: $1+1+2\cdot2=6$.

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

The energy does not change when the displaced triangle is rotated or reflected. For the $6\times6$ matrix $\Phi$ of second derivatives this means that $\Phi$ commutes with every $\Gamma(g)$. **Schur's lemma** says what such a matrix looks like in the new basis:

* it does not connect patterns of different type,
* it does not connect different partners,
* it acts in the same way on all partners of an irrep.

You can see the reason in the figure. A term (breathing) $\cdot$ (rotation) in the energy would change sign under a mirror, so it is absent. And if one $E$ partner had a lower energy than the other, a rotation would mix them and give a contradiction.

A symmetric $6\times6$ matrix has 21 elements. Translations and rotations of the whole triangle cost no energy, so the vibrations are $A_1$ and one $E$ pair. *Two numbers* are left. With springs of stiffness $K$ between the atoms they are $\omega^2_{A_1}=3K/m$ and $\omega^2_E=3K/2m$, and the second frequency occurs twice. The **degeneracy** is the dimension of the irrep.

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

A cubic term is a product of three patterns. It is allowed if it is unchanged by all operations. Let $b$ be the amplitude of the breathing pattern and $x,y$ those of the two $E$ partners in the figure. Under rotations $(x,y)$ behaves like a vector in the plane, and the mirror reverses $x$.

* $b^3$ is allowed.
* $b^2x$ and $b^2y$ are not, because no combination of $x$ and $y$ survives a rotation by $120^\circ$.
* $b\,(x^2+y^2)$ is allowed. It contains the squared length of the vector.
* With three factors of $x$ and $y$, try $(x+iy)^3$. A rotation by $120^\circ$ multiplies $x+iy$ by $e^{2\pi i/3}$, so the cube is unchanged. Its imaginary part $3x^2y-y^3$ is also even under the mirror $x\to-x$, and its real part is not.

The cubic energy of the triangle therefore has exactly three free numbers:

$$
V_3=\tfrac16\,d_{1}\,b^3+\tfrac12\,d_{2}\,b\,(x^2+y^2)+\tfrac16\,d_{3}\,(3x^2y-y^3).
$$

The same combination $3x^2y-y^3$ is the first term in Eq. (24) of Fu's paper on graphene. The optical vibration of graphene is a pair of partners with the same behaviour under rotations by $120^\circ$.

The count can again be made with characters. For a product of three patterns from the same set, the order of the factors does not matter. The character of this *symmetrized* cube is

$$
\chi_{[3]}(g)=\tfrac16\big[\chi(g)^3+3\,\chi(g)\,\chi(g^2)+2\,\chi(g^3)\big],
$$

and the average over the group counts the invariants.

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

The numbers $\omega^2_{A_1}$, $\omega_E^2$, $d_1$, $d_2$, $d_3$ (the first two up to the mass) are the **irreducible derivatives** of the triangle up to third order. The recipe was: *sort the patterns by irrep, then count the products that contain the identity irrep.* The recipe for a crystal is the same.

## Part II: a crystal

### Space-group operations

A **space-group operation** $g=\{W|w\}$ maps a fractional position $x$ to $Wx+w$ and leaves the crystal unchanged. $W$ is a rotation or reflection, written as an integer matrix in lattice coordinates. Its Cartesian form is $\mathsf R=AWA^{-1}$. The operation carries each atom onto an equivalent one,

$$
Wx_\kappa+w=x_{g\kappa}+L_\kappa ,
$$

where the integer vector $L_\kappa$ records the *cell* in which the image lands.

Take the mirror of the chain as a check. Put the light atom at fractional position 0 and the heavy atom at $\frac12$. The mirror sends $\frac12$ to $-\frac12$, which is the heavy atom in cell $-1$. At the zone boundary this change of cell gives a minus sign. Reflection of the displacement arrow gives a second minus sign. The heavy pattern is therefore even, just as we found by drawing it.

Acting on a displacement wave, $g$ turns the arrows and moves the atoms, as in the triangle. It also turns the wavevector, to $gq=W^{-T}q$. For an operation that ends at the wavevector $q$, the matrix is

$$
\Gamma_q(g)_{g\kappa,\kappa}=e^{-2\pi i\,q\cdot L_\kappa}\;\mathsf R ,
$$

with zeros in all other atom blocks. The phase is the only new ingredient. It appears because an atom that lands in another cell meets the wave at another phase.

![A quarter turn about the cell corner sends an atom into the neighbouring cell](../_static/cell_phase.svg)

*A quarter turn about the corner of the cell. The blue atom lands in cell $(-1,0)$. Its image is a copy of the dashed atom of cell $(0,0)$. The arrow is turned as well.*

In the figure the atom at $x_\kappa=(0.8,0.3)$ goes to $Wx_\kappa=(-0.3,0.8)$. This is the atom at $x_{g\kappa}=(0.7,0.8)$, shifted by $L_\kappa=(-1,0)$. The matrix is indexed by the atoms of cell 0, so we have to ask what the wave does there. One cell to the right it has advanced by $e^{2\pi i\,q_1}$, and this is the factor $e^{-2\pi i\,q\cdot L_\kappa}$. At $\Gamma$ all cells move alike and the factor is one.

The force constants follow. In real space the operation moves a pair of atoms to another pair, and the $3\times3$ block turns with it:

$$
\Phi_{\rm image\ pair}=\mathsf R\,\Phi_{\rm pair}\,\mathsf R^T .
$$

![An operation turns a pair of atoms and its force constants, and can send two atoms of one cell into different cells](../_static/bond_symmetry.svg)

*Left: the block of the image pair is the turned block of the original pair. Right: two atoms of cell $(0,0)$ land in different cells.*

For waves the phases enter as well. Two atoms $\kappa$ and $\kappa'$ of the same cell may land in different cells, as on the right. Their block in $\Phi(gq)$ is then $\mathsf R\,\Phi_{\kappa\kappa'}(q)\,\mathsf R^T$ times the phase $e^{2\pi i\,gq\cdot(L_{\kappa'}-L_\kappa)}$, where the *new* wavevector $gq$ counts. All blocks together form one equation,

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

The operations of the crystal now play two different roles.

![Stars of a general point, M and K in a hexagonal Brillouin zone](../_static/stars.svg)

*Stars in the hexagonal zone of graphene, with 12 operations in the plane. Points of the same colour on the boundary differ by a reciprocal lattice vector and count once.*

**Some operations move $q$.** The images $gq$ form the **star** of $q$. Only one member has to be measured, since the equation above gives the others. One representative of every star makes up the irreducible Brillouin zone.

**Some operations leave $q$ in place,** up to a reciprocal lattice vector. They form the **little group** $G_q$. For them the relation restricts a single matrix,

$$
\Gamma_q(g)\,\Phi(q)=\Phi(q)\,\Gamma_q(g),
$$

exactly as in the triangle. The number of points in the star times the number of operations in the little group is the number of all operations. The more special the point, the larger its little group and the fewer free numbers are left.

<div class="lab" data-lab="star">
<img src="../_static/star.svg" alt="Eight operations send a general point to eight distinct points of a square Brillouin zone.">
</div>

**Count the images yourself.** For this example switch from graphene to a square lattice in two dimensions. The table shows the transformed coordinates before folding. The dots count distinct wavevectors after folding. A point on the right edge and the corresponding point on the left differ by one reciprocal lattice vector.

**Try it.** Go from a general point to the diagonal, then to $X$ and $M$. At $X$ a half-turn takes $(\frac12,0)$ to $(-\frac12,0)$. Why does that row still count as the same wave? At $M$ all four corners represent a single wavevector. Check that the number of arms times the number of highlighted operations stays at eight.

**The frequencies have the symmetry of the star.** Matrices related by $\Phi(gq)=\Gamma\,\Phi(q)\,\Gamma^\dagger$ have the same eigenvalues, so

$$
\omega_j(gq)=\omega_j(q),\qquad \omega_j(-q)=\omega_j(q).
$$

The second relation holds in every crystal, even without a centre of inversion. The force constants are real, so changing the sign of $q$ turns $\Phi(q)$ into its complex conjugate. The eigenvalues of a Hermitian matrix are real and stay the same.

![A sheet with a threefold axis and the sixfold frequency contours of one of its branches](../_static/surface.svg)

*Left: a sheet of two kinds of atoms. A turn by $60^\circ$ would exchange them, so the axis is only threefold. Right: contours of its highest acoustic branch in the Brillouin zone. The relation between $q$ and $-q$ makes them sixfold.*

Seeing equal frequencies at $q$ and $-q$ is therefore no sign of a centre of inversion.

### Irreps at a wavevector

From here on, everything found for the triangle applies to the little group. The mechanical representation at $q$ contains irrep $\alpha$ with the multiplicity $m_\alpha$,

$$
\Gamma_q\cong\bigoplus_\alpha m_\alpha\,\alpha,\qquad
m_\alpha=\frac1{|G_q|}\sum_{g\in G_q}\chi_\alpha(g)^*\,\mathrm{Tr}\,\Gamma_q(g),\qquad
\sum_\alpha m_\alpha d_\alpha=3n_a .
$$

The first formula says "block diagonal, with $m_\alpha$ copies of irrep $\alpha$". The last one counts the displacement components. The operator $\frac{d_\alpha}{|G_q|}\sum_g\chi_\alpha(g)^*\Gamma_q(g)$ projects any displacement onto the copies of $\alpha$.

By [Schur's lemma](linear-algebra.md#symmetries-that-do-not-commute), the force-constant matrix in a symmetry-adapted basis is

$$
\Phi(q)\cong\bigoplus_\alpha \phi^{(\alpha)}\otimes \mathbf 1_{d_\alpha},
$$

with one Hermitian block $\phi^{(\alpha)}$ of size $m_\alpha\times m_\alpha$ per irrep, repeated for each of the $d_\alpha$ partners. Three facts follow.

* Every phonon belongs to an irrep and is at least $d_\alpha$-fold degenerate.
* If $m_\alpha=1$, symmetry alone fixes the displacement pattern. No calculation of forces is needed to know how the atoms move.
* If $m_\alpha>1$, patterns of the same type mix, and the forces decide how. The entries of the block are the second-order irreducible derivatives.

**Time reversal.** A film of the vibrating crystal can be run backwards. This maps $q$ to $-q$ and conjugates the amplitudes. When combined with a spatial operation that returns $-q$ to $q$, it can make the block $\phi^{(\alpha)}$ real. The block then has $m_\alpha(m_\alpha+1)/2$ parameters instead of the $m_\alpha^2$ of a complex Hermitian matrix. Time reversal can also join two irreps into one degenerate set, as in the [screw axis below](#unfolding-a-screw-axis). The code handles these cases.

<details>
<summary>How time reversal acts, in more detail (can be skipped on first reading)</summary>

Let $S$ be an operation that takes $-q$ to $q$, and let $K_0$ denote complex conjugation. From $\Phi(-q)=\Phi(q)^*$ follows

$$
\Gamma_q(S)\,\Phi(q)^*\,\Gamma_q(S)^\dagger=\Phi(q) .
$$

In words, $\Gamma_q(S)\,K_0$ commutes with $\Phi(q)$: first conjugate, then apply $S$. This is one more symmetry, on top of the little group. Two examples show what it does.

* **Every atom is a centre of inversion,** as in rocksalt. Take $S$ to be the inversion. It moves no atom to another site, and the matrix with the phase at the atomic positions, $e^{-2\pi i\,q\cdot x_\kappa}\,\Phi_{\kappa\kappa'}(q)\,e^{2\pi i\,q\cdot x_{\kappa'}}$, is real at *every* $q$.
* **The tetragonal crystal of the [example below](#example-a-crystal-by-hand)** at $q=(h,0,0)$. The mirror $m_y$ keeps $q$ and forbids the $xy$ and $yz$ entries for atom 1. The $xz$ entry may still be any complex number. The half turn takes $-q$ to $q$ and reverses the sign of this entry. Together with the conjugation it requires $\Phi_{xz}=-\Phi_{xz}^*$, so the entry is purely imaginary:

$$
\Phi_{11}(h,0,0)=\begin{pmatrix}a & 0 & ib \\ 0 & c & 0 \\ -ib & 0 & d\end{pmatrix},\qquad a,b,c,d\ \text{real}.
$$

The effect on an irrep $\alpha$ can be read from its characters. Sum over all operations $A$ that take $q$ to $-q$ (**Herring's criterion**):

$$
\frac{1}{|G_q|}\sum_{A}\varphi(A)\,\chi_\alpha(A^2)=\begin{cases}
+1 & \text{the block is real, no additional degeneracy,}\\
-1 & \text{the irrep is paired with a copy of itself,}\\
\phantom{+}0 & \text{the irrep is paired with a different one.}
\end{cases}
$$

The phase $\varphi(A)$ is one for symmorphic groups. In the last two cases two sets of modes share one frequency.

</details>

### Example: rocksalt

`symmetry_report` lists each irrep as (label, dimension, multiplicity). The labels are serial numbers and not the standard symbols such as $T_{1u}$.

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
    irreps = [(d, m) for _, d, m in report["irreps"]]
    print(name, irreps, report["n_irreducible_derivatives"])
```

```text
Γ [(3, 2)] 1
L [(1, 1), (1, 1), (2, 1), (2, 1)] 4
X [(1, 2), (2, 2)] 6
```

Read the output line by line. Each pair is (dimension, multiplicity), and dimension times multiplicity adds up to 6.

* **$\Gamma$.** The arrows of Na and of Cl each behave like an ordinary vector. In a cubic crystal $x$, $y$ and $z$ are partners of a three-dimensional irrep, $T_{1u}$. It occurs twice, once per atom. One combination is the uniform translation, which costs no energy. *One* derivative remains, the optical force constant.
* **$L$.** Four different irreps occur once each. Inversion through a Na atom reverses the Na pattern and keeps the Cl pattern, so the two atoms do not mix. The same happened in the chain at $q=\frac12$. *Four* numbers: motion along the wavevector or across it, for each atom.
* **$X$.** Motion along the wavevector and motion across it are two types. Each occurs twice, once per atom, and now the atoms do mix. Each real symmetric $2\times2$ block has three parameters, so there are *six*.

A $2\times2\times2$ mesh of rocksalt therefore needs $1+4+6=11$ numbers at second order. Together, the three representative matrices at $\Gamma$, $L$ and $X$ contain $108$ entries. The full mesh has eight such matrices.

<div class="lab" data-lab="schur">
<img src="../_static/schur.svg" alt="Rocksalt force-constant matrix at X in the Cartesian basis versus the block-diagonal symmetry-adapted basis.">
</div>

*Left: the $6\times 6$ Cartesian force-constant matrix $\Phi(q)$ of rocksalt. Middle: the same matrix in the symmetry-adapted basis $U^\dagger\Phi(q)U = \bigoplus_\alpha \phi^{(\alpha)}\otimes\mathbf{1}_{d_\alpha}$. Right: frequencies and $\mathrm{Na}/\mathrm{Cl}$ eigenvector shares.*

**Try it.** Switch between $\Gamma$, $L$ and $X$. At $L$, every irrep has multiplicity $m_\alpha=1$: changing $d_1$ or $d_2$ shifts the frequencies without ever changing the $\mathrm{Na}/\mathrm{Cl}$ motion patterns. At $X$, both irreps have multiplicity $m_\alpha=2$: drag the off-diagonal coupling $d_{12}$ and watch $\mathrm{Na}$ and $\mathrm{Cl}$ mix inside the longitudinal block while the two teal transverse partner blocks remain identical and strictly degenerate.

### Example: real forces for NaCl

So far the matrices came from springs, which obey the symmetry by construction. Forces from an electronic-structure code obey it only within numerical errors. NaCl shows how close they come.

The numbers below are from our own DFT calculation (VASP, PBE, $a=5.66\ \mathrm{Å}$). The supercell holds two primitive cells, so it contains the waves at $\Gamma$ and at one arm of $X$, $q=(0,\frac12,\frac12)$, which points along the Cartesian $x$ axis. We moved all four atoms by a pattern without any symmetry and calculated the forces, once with $+h$ and once with $-h$. A second pattern was treated in the same way. `response` is the difference of the two forces divided by $2h$, in $\mathrm{eV/Å^2}$. Both arrays are ordered as (pattern, cell, atom, axis):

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

At $X$ the two cells move in opposite directions. Half their difference is therefore the part at $X$. In general, a $6\times6$ matrix needs six patterns. But at $X$ motion along $x$, $y$ and $z$ cannot mix: mirrors perpendicular to $y$ and to $z$ keep $q$. Each axis then has its own $2\times2$ matrix for Na and Cl, and two patterns are just enough:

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

We never told the calculation that these matrices are symmetric, nor that $y$ and $z$ are equivalent. Both come out, to about $0.03\ \mathrm{eV/Å^2}$. The matrix for $z$ is the least accurate, because the two patterns are nearly parallel along $z$, which magnifies small errors.

Now impose the symmetry. Six numbers must describe all twelve force components at $X$:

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

This is the idea of the whole method. Symmetry reduces the unknowns, so a few forces suffice. The forces left over test the calculation. A large misfit points to unconverged forces, too large a displacement or a wrong structure. [Chapter 3](3-measurement.md) turns this into a systematic procedure.

### Example: a crystal by hand

The count needs no computer, even for a cell that looks complicated. Take a tetragonal crystal with the symmetry $P4mm$ and ten atoms per cell, an example due to [Eckold](https://doi.org/10.1107/97809553602060000911). The symmetry consists of a fourfold axis along $z$ and four mirrors that contain it. Atom 1 sits at the corner of the cell and atom 2 above its centre. The other eight are equivalent to each other.

![Ten atoms in the cell, and their force constants before and after sorting by irrep](../_static/by_hand.svg)

*Left: the cell seen along the axis. The mirrors are dotted. Middle: the $30\times30$ force-constant matrix at $\Gamma$. Blue entries may be nonzero. Right: the same matrix after sorting the patterns by irrep.*

**Step 1. Which atoms stay?** At $\Gamma$ there are no phases, and an atom counts as staying if it lands on a copy of itself in any cell. Atoms 1 and 2 lie on the axis and always stay. A turn or a mirror moves every one of the eight others.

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

**Step 4. Count the constants.** Each irrep has one real symmetric block, and the two partners of $E$ share theirs. This gives $15+6+6+6+36=69$ numbers instead of the $30\cdot31/2=465$ of a symmetric matrix. The uniform translation along $z$ belongs to $A_1$, and those along $x$ and $y$ to $E$. Removing them shrinks these blocks from 5 to 4 and from 8 to 7, and leaves $10+6+6+6+28=56$.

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

**What the patterns look like.** The table tells more than numbers. Apply the count to atoms 1 and 2 alone. Their arrows are ordinary vectors, which contain only $A_1$ (along $z$) and $E$ (along $x$ and $y$). In every $A_2$, $B_1$ or $B_2$ mode the two atoms on the axis are therefore at rest, whatever the forces are. In an $A_1$ mode they can move only along $z$.

The patterns themselves come from a **projection operator**. Take any displacement, apply all operations to it, and add the results with the characters as weights:

$$
P^{(\alpha)}=\frac{d_\alpha}{|G_q|}\sum_{g\in G_q}\chi_\alpha(g)^*\,\Gamma_q(g) .
$$

Everything that does not belong to $\alpha$ cancels. For example, start with atom 3 moving along $x$. Written with $x_3$ for this displacement, $A_1$ gives

$$
P^{(A_1)}x_3=\tfrac18\,(x_3-x_4-y_5-y_6+x_7-x_8+y_9+y_{10}).
$$

The eight atoms move together, each arrow being the image of the first. Repeat this with other starting displacements until there are no new patterns, and make the results orthonormal. These are the **symmetry coordinates**. In them the matrix has the blocks shown above.

<div class="lab" data-lab="projection">
<img src="../_static/projection.svg" alt="Projected patterns of A1, A2 and B1 in the ten-atom cell, starting from atom 3 moving along x">
</div>

*Projection of a single displacement in the ten-atom cell.*

**Try it.** Start from $z_1$ and go through all irreps: only $A_1$ survives. Start from $x_1$: only $E$ survives. Then start from $x_3$ and compare $A_1$, $A_2$, $B_1$ and $B_2$. All of them leave atoms 1 and 2 at rest.

For a two-dimensional irrep the characters do not separate the partners. Replacing $\chi_\alpha(g)$ by the diagonal matrix element $\tau^{(\alpha)}_{\lambda\lambda}(g)$ gives partner $\lambda$ alone. The figure does this for $E$.

### Following a branch

A calculation returns the frequencies at each $q$ in ascending order. To draw branches, you have to decide which dot at one $q$ continues to which dot at the next. Symmetry settles two questions: how the irreps at a special point split along a line, and which branches may cross.

**From a point to a line.** A step away from $\Gamma$ breaks some of the operations. The little group of the line is a subgroup of that of the point, and one irrep $\alpha$ of the point can fall apart into several irreps $\beta$ of the line. The number of times each occurs is found by counting with characters over the smaller group:

$$
c_\beta=\frac1{|G_{\rm line}|}\sum_{g\in G_{\rm line}}\chi_\beta(g)^*\,\chi_\alpha(g).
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

At $\Gamma$ the directions $x$, $y$ and $z$ are partners. Along a line the wavevector singles out one direction, so the triplet splits into one longitudinal mode and a transverse pair, $3\to1+2$. At $L$ the operations that reverse $q$ join the little group. The two longitudinal branches, which could mix along the line, now fall into different irreps, one for each atom.

In the $P4mm$ crystal above, a wavevector along $x$ keeps only the mirror $m_y$ besides the identity. Its two irreps are $\Delta_1$ (even) and $\Delta_2$ (odd). The mirror column of the character table then decides where each branch goes:

![Each irrep of the P4mm crystal at the zone centre continues into even or odd branches](../_static/compatibility.svg)

*$A_1$ and $B_1$ are even under the mirror and continue as $\Delta_1$. $A_2$ and $B_2$ are odd and continue as $\Delta_2$. The pair $E$ has the character $0$ and splits into one of each. The curves are sketches.*

**Crossing or not.** Two branches with *different* irreps do not interact and can cross freely. Two branches with the *same* irrep share a block of the matrix. Take the simplest case,

$$
\begin{pmatrix}A&C\\C&B\end{pmatrix},\qquad
\omega_\pm^2=\frac{A+B}2\pm\sqrt{\left(\frac{A-B}2\right)^2+C^2}.
$$

They meet only if $A=B$ and $C=0$ hold at once. Moving along a line changes only one parameter, so both conditions are met only by coincidence. Usually the branches approach, exchange their characters and turn away again. This is an **avoided crossing** or anticrossing.

![Two branches cross on the symmetry line and repel on a tilted path](../_static/crossing.svg)

*Upper three branches of a rocksalt spring model without electric fields. Left: on the line $\Gamma$–$X$ the longitudinal and transverse branches have different irreps. Right: a path tilted away from the line, inside a mirror plane. Only this mirror remains. It sorts the modes into even ones, with motion inside the plane, and odd ones, with motion across it.*

On the tilted path the longitudinal mode and one transverse mode are both even, and a gap opens between them. The other transverse mode is odd and still crosses the lower even branch. So whether two lines on a plot should be joined through a crossing is a question about irreps and not about how smooth the curves look.

The next figure shows the $2\times2$ matrix itself. Its coupling $C$ measures how far the path is tilted.

<div class="lab" data-lab="crossing">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

**Try it.** Set $C=0$ and move $q$ through the crossing. The longitudinal mode (blue) stays longitudinal. Then choose $C=8$ and repeat. The branches no longer meet, and the upper one turns gradually from transverse (orange) to longitudinal. The two modes exchange their patterns.

**Connecting a whole line.** Both rules together give a simple recipe. Sort the modes by irrep first and by frequency second. Within one irrep the order never changes, so the $n$-th mode at one point continues to the $n$-th mode at the next. `band_structure` does this. The left panel of the rocksalt figure above in numbers:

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
['Δ1', 'Δ1', 'Δ2', 'Δ2', 'Δ2', 'Δ2']
[[ 0.    7.49  0.    0.    7.49  7.49]
 [ 3.28  7.58  1.69  1.69  7.7   7.7 ]
 [ 6.02  7.96  3.21  3.21  8.22  8.22]
 [ 7.23  9.29  4.4   4.4   8.83  8.83]
 [ 7.51 10.67  5.16  5.16  9.3   9.3 ]
 [ 7.59 11.17  5.42  5.42  9.48  9.48]]
at Γ: {'Λ1': {'Δ1': 1, 'Δ2': 1}}
```

The second column is the longitudinal optical branch. It starts below the transverse pair in the last two columns and ends above it, without changing its column. `start` and `end` hold the compatibility relations at the two ends. Here the triplet of $\Gamma$ contains `Δ1` and `Δ2` once each. The names are serial numbers, valid for one segment. To compare with published tables, use `characters`.

`phonon_spectrum` also returns the irrep of each mode, but it numbers them separately at each $q$, so its labels cannot be used to connect points.

### Modes that light can see

The wavelength of infrared or visible light is hundreds to thousands of times larger than a unit cell, so in the simplest process light meets only phonons close to $\Gamma$. Symmetry decides which ones.

* **Infrared absorption.** The electric field pulls on an electric dipole. A mode can absorb light if its pattern may create a dipole, which is a vector. Its irrep must occur in the representation of the vector $(x,y,z)$, whose character $\chi_v(g)$ is the trace of the $3\times3$ rotation matrix.
* **Raman scattering.** Light comes in and leaves with another frequency. The mode must change the polarizability, a symmetric tensor. Its irrep must occur among the products $xx,xy,\ldots,zz$, with the character $\frac12[\chi_v(g)^2+\chi_v(g^2)]$.
* **Silent modes** do neither.

![The optical mode of rocksalt creates a dipole and absorbs light, that of diamond changes the polarizability and scatters it](../_static/light.svg)

*The same motion in two crystals. Left: ions of opposite charge create a dipole, and the light loses intensity. Right: equal atoms create no dipole, but they modulate the response of the crystal. Some light leaves with its frequency lowered or raised by that of the phonon.*

The test uses the same counting formula as before, with the character $\chi_v$ of a vector or $\chi_T(g)=\frac12[\chi_v(g)^2+\chi_v(g^2)]$ of a symmetric tensor in place of the displacements. For the $P4mm$ crystal this can be done by hand:

| $4mm$ | identity | 2 quarter turns | half turn | 2 mirrors $\perp x,y$ | 2 diagonal mirrors | decomposition |
|---|---|---|---|---|---|---|
| $\chi_v$ (IR) | $3$ | $1$ | $-1$ | $1$ | $1$ | $A_1\oplus E$ |
| $\chi_T$ (Raman) | $6$ | $0$ | $2$ | $2$ | $2$ | $2A_1\oplus B_1\oplus B_2\oplus E$ |

Modes of type $A_1$ and $E$ appear in both kinds of spectra, $B_1$ and $B_2$ only in Raman scattering, and $A_2$ in neither. At $\Gamma$, `symmetry_report` performs the test and lists (label, number of optical modes, infrared, Raman). A degenerate set counts as one mode:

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

Symmetry gives permission and says nothing about strength. An allowed line can be too weak to see. In a polar crystal, the infrared modes also split into transverse and longitudinal ones, see [chapter 4](4-interpolation-strain.md#polar-crystals).

## Part III: several waves together

Anharmonic terms couple two or more waves, and an unstable crystal can distort along several modes at once. The tools of Part II carry over.

### Any order

At order $N$ the operation acts on every leg of the tensor $D$ at once,

$$
D_{gq_1\cdots gq_N}=\big[\Gamma_{gq_1}(g)^*\otimes\cdots\otimes\Gamma_{gq_N}(g)^*\big]\,D_{q_1\cdots q_N}.
$$

The extra factor $e^{2\pi iq\cdot w}$ mentioned above must be left out in this formula. In an Umklapp tuple the wavevectors add up to a nonzero integer vector, and the factors of the legs would not cancel for a fractional $w$.

Four kinds of operation relate or restrict the tensors:

1. space-group operations,
2. permutations of the legs,
3. time reversal, $D_{-q_1\cdots-q_N}=D_{q_1\cdots q_N}^*$,
4. uniform translations, which remove the acoustic displacements from every leg at $\Gamma$.

Star and little group have their counterparts here. Wavevector tuples connected by the first three kinds form an **orbit**, and one representative of each orbit is enough. The operations that return the representative to itself form its **stabilizer** $H$. The average over the stabilizer is a projection onto the invariant tensors. Its trace over the real numbers is the number of independent parameters,

$$
n_{\rm ID}=\frac1{|H|}\sum_{h\in H}\mathrm{Tr}_{\mathbb R}\,h .
$$

This is the character formula of the triangle once more. In the language of irreps: decompose the product of the irreps on the legs. Each appearance of the identity irrep gives one irreducible derivative. If legs share a wavevector, only their *symmetrized* product counts. For example, $[T_{1u}\otimes T_{1u}]=A_{1g}\oplus E_g\oplus T_{2g}$ contains the identity $A_{1g}$ once. This is $x^2+y^2+z^2$, the single derivative found at $\Gamma$ above.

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

The real numbers $d_i$ are the coefficients that the package fits. Their *number* is fixed by symmetry. Their *values* depend on the basis, as the components of a vector depend on the axes. In the triangle we could have rotated the two $E$ partners or reversed a sign, and $d_3$ would have changed its sign.

`OrderMesh` uses an orthonormal basis that is convenient for computing but otherwise arbitrary. A single coefficient has no physical meaning by itself, while the tensor built from all of them does. To print values that can be compared with a paper, name the partners and use [`SymmetryCoordinates`](../IRREDUCIBLE.md). Signs and rotations of the partners are still a convention that both sides have to share.

### Requirements on the mesh

The mesh must map onto itself under the space group. An equal multiple of the three primitive vectors always qualifies. For other shapes the code checks and raises an error.

The symmetry that is found depends on the tolerance `symprec` in $\mathrm{Å}$. Coordinates rounded to a few decimals can hide symmetry, and the mesh classes warn when a ten times larger tolerance finds more operations.

### Freezing in a mode

A mode with $\omega^2<0$ lowers the energy when the crystal is displaced along it. The structure is unstable and distorts until higher-order terms stop the motion. Which structure comes out? Symmetry cannot say how far the atoms go, but it gives a short list of candidates.

A single mode offers no choice except the sign. A degenerate set does, since any mixture of its partners is also a mode. Take a cubic perovskite $ABX_3$. The octahedra around the $B$ atoms can tilt about $x$, $y$ or $z$, alternating from cell to cell. At $R=(\frac12,\frac12,\frac12)$ these three tilts are partners of one irrep, so the tilt axis can point anywhere.

![A layer of alternately tilted octahedra, and special directions of the tilt axis on a cube](../_static/tilt.svg)

*Left: one layer of octahedra seen along the tilt axis. In the layers above and below, the tilts are reversed. Right: the special directions of the axis. They point to the faces, edges and corners of a cube.*

The operations that leave the distorted crystal unchanged form the **isotropy subgroup** of the pattern. For a general direction few operations survive. Special directions keep more of them. We can find these directions with the tools we have:

1. Each operation $g$, including shifts by a lattice vector, acts as a matrix on the possible patterns.
2. The patterns that $g$ leaves unchanged form a line, a plane or a larger space, the solutions of $(\Gamma(g)-1)\,v=0$.
3. Intersect these spaces in all possible ways. Every space that appears has its own isotropy subgroup.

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

The first three lines are the special directions of the figure. The number of variants counts equivalent choices: 6 faces, 8 corners and 12 edges of the cube. In a real crystal they appear as domains. In the next two lines the axis may point anywhere within a certain plane, and the last line is a general direction.

`d.structure(0.1)` returns the distorted supercell, with a largest displacement of $0.1\ \mathrm{Å}$, as input for a relaxation. Only such a calculation can tell which candidate has the lowest energy.

**Several wavevectors.** A mode at $q$ has equal partners at all points of its star, and they can freeze in together. `distortions` includes them unless `star=False`. Different modes can also be combined by listing them. The tilts at $R$ and those at $M=(\frac12,\frac12,0)$, where neighbouring layers tilt alike, together give the structure $Pnma$ of many real perovskites, with a tilt of the second kind about one axis and of the first kind about the other two.

## Part IV: nonsymmorphic groups

*This part can be skipped on first reading.*

A space group is **symmorphic** if, for some choice of origin, every translation $w$ is a lattice vector. In a nonsymmorphic group some operations contain a fractional translation that no choice of origin removes, as in a screw axis or a glide plane. Rocksalt is symmorphic and diamond is not.

Do a glide twice. The reflections cancel, but the two half steps add up to a full lattice vector $T$. For a wave at $q$ this is not the identity but the phase $e^{-2\pi iq\cdot T}$. In general

$$
\Gamma_q(g)\,\Gamma_q(h)=e^{-2\pi iq\cdot T(g,h)}\,\Gamma_q(gh) .
$$

The matrices multiply like the operations only up to a phase. Such a representation is called **projective**. Books on lattice dynamics often say **multiplier representation** or ray representation, and call the phase the **multiplier**.

The phases can force degeneracies. Suppose that two operations of the little group commute except for a lattice translation with the phase $-1$. Then

$$
\Gamma_q(g)\,\Gamma_q(h)=-\Gamma_q(h)\,\Gamma_q(g).
$$

Two ordinary numbers other than zero cannot satisfy $ab=-ba$, so no irrep of dimension one exists. Every level is at least doubly degenerate. This happens at $X$ in diamond:

```python
x = np.array([0.5, 0.5, 0])
little = []
for g in operations:
    difference = np.linalg.inv(g.rotation).T @ x - x
    if np.allclose(difference, difference.round()):
        little.append(mechanical_matrix(crystal, g, x, translation_phase="cell"))
anticommute = any(np.allclose(m @ n, -n @ m) for m in little for n in little)
print(len(little), "operations, some anticommute:", anticommute)

report = symmetry_report(crystal, x)
print([(d, m) for _, d, m in report["irreps"]], report["n_irreducible_derivatives"])
print(model.frequencies(x).round(3))
```

```text
16 operations, some anticommute: True
[(2, 1), (2, 1), (2, 1)] 3
[25.517 25.517 32.943 32.943 38.978 38.978]
```

All irreps are two-dimensional and every branch is doubly degenerate, as seen in [chapter 1](1-lattice-dynamics.md#example-diamond-with-springs). Rocksalt has the same rotations and reflections, but its irreps at $X$ include one-dimensional ones.

### Seeing the sign change

<div class="lab" data-lab="nonsymmorphic">
<img src="../_static/nonsymmorphic.svg" alt="Glide-protected band sticking at the zone boundary versus a gap opened when glide symmetry is broken, alongside the complex phase circle of glide eigenvalues.">
</div>

*A zigzag chain with the glide $g=\{m_y\mid\frac12\}$, which reflects the chain in the dashed line and shifts it by half a cell. Top: a wave on the chain. Grey arrows show the wave before the glide, coloured arrows after it, and the ring follows one atom. Bottom left: the two branches. Bottom right: the factors of the wave in the complex plane.*

**Try it.**

1. Set $q=0$ and apply the glide once, then twice. The lower branch does not change at all.
2. Set $q=\frac12$ and apply the glide twice. The ring has moved by one cell, to an equivalent atom, and every arrow points the other way. This is the factor $e^{-2\pi i q}=-1$. A single glide gives $-i$ or $+i$, a shift by a quarter of a period.
3. Look at the two branches at $q=\frac12$. They touch, because the glide and the inversion about the middle of a bond anticommute there.
4. Raise $\Delta K$. Strong and weak bonds now alternate, and the glide exchanges them. It is no longer a symmetry, and the branches separate.

The commutation relation, Schur's lemma and the counting still hold for nonsymmorphic groups, provided that the atom-dependent vectors $L_\kappa$ are kept on every leg.

### Example: why rutile has only doublets at $X$

Rutile ($\mathrm{TiO_2}$) has six atoms and the space group $P4_2/mnm$. Eight operations keep $X=(\frac12,0,0)$. Without their translations they form the point group $mmm$. Its operations commute, so all its irreps are one-dimensional. Yet every phonon at $X$ is doubly degenerate. The translations are the reason, and two operations are enough to see it:

* the inversion $\mathcal I$, which takes $(x,y,z)$ to $(-x,-y,-z)$,
* the glide $g$, which takes $(x,y,z)$ to $(-x+\frac12,\,y+\frac12,\,z+\frac12)$.

Do both, in either order:

![Inversion and glide of rutile applied in the two possible orders end one cell diagonal apart](../_static/rutile_orders.svg)

*Rutile seen along $z$. The same atom is moved by the inversion and the glide. The two orders end at equivalent atoms that differ by the lattice vector $T=(1,1,1)$.*

First $\mathcal I$, then $g$ gives $(x+\frac12,\,-y+\frac12,\,-z+\frac12)$. The other order gives $(x-\frac12,\,-y-\frac12,\,-z-\frac12)$. The difference is $T=(1,1,1)$, and a wave at $X$ changes by $e^{-2\pi i\,X\cdot T}=-1$ over this distance. The two matrices anticommute, and by the argument above no irrep of dimension one exists. At $\Gamma$ the phase is $+1$ and one-dimensional irreps are allowed.

How many different doublets are there? The mirror $m_z$ has no translation here and commutes with all eight operations at $X$. By Schur's lemma it is $+1$ or $-1$ on a whole irrep. All atoms lie on mirror planes, at $z=0$ or $z=\frac12$. Motion in the plane is therefore even, and motion along $z$ is odd:

$$
\underbrace{6\times2}_{\text{in the plane}}=12=6\ \text{doublets},\qquad
\underbrace{6\times1}_{\text{along }z}=6=3\ \text{doublets}.
$$

`symmetry_report` finds the same. Its entry `characters` tells the two doublets apart. A character is listed for each operation in `operations`:

```python
u = 0.305
rutile = Crystal(
    lattice=np.diag([4.594, 4.594, 2.959]),
    species=["Ti", "Ti", "O", "O", "O", "O"],
    frac=[[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [-u, -u, 0],
          [0.5 - u, 0.5 + u, 0.5], [0.5 + u, 0.5 - u, 0.5]],
    masses=[47.87, 47.87, 16.0, 16.0, 16.0, 16.0],
)
report = symmetry_report(rutile, [0.5, 0, 0])
for op in report["operations"]:
    print(np.diag(op.rotation), op.translation.round(2))
for label, dimension, copies in report["irreps"]:
    characters = report["characters"][label].real.round().astype(int)
    print("dimension", dimension, "copies", copies, "characters", characters)
```

```text
[1 1 1] [0. 0. 0.]
[-1 -1 -1] [0. 0. 0.]
[-1 -1  1] [0. 0. 0.]
[ 1  1 -1] [0. 0. 0.]
[ 1 -1 -1] [0.5 0.5 0.5]
[-1  1  1] [0.5 0.5 0.5]
[-1  1 -1] [0.5 0.5 0.5]
[ 1 -1  1] [0.5 0.5 0.5]
dimension 2 copies 6 characters [2 0 0 2 0 0 0 0]
dimension 2 copies 3 characters [ 2  0  0 -2  0  0  0  0]
```

Each line of the first part shows the signs of $x$, $y$ and $z$ and the translation. The fourth operation is $m_z$. Its character is $+2$ for the in-plane doublets and $-2$ for the others. All operations that anticommute with another one have the character $0$.

This also saves calculations. In-plane motion and motion along $z$ never mix at $X$. The force constants consist of a $6\times6$ block with 21 numbers and a $3\times3$ block with 6.

### Unfolding a screw axis

A threefold screw axis turns the crystal by $120^\circ$ and moves it by $c/3$ along the axis. Tellurium has such chains. A cell holds three atoms, but they are copies of one another under the screw. Seen from the screw, the repeating unit is one atom and its period is $c/3$, not $c$. A period three times shorter means a Brillouin zone three times longer.

![Nine branches along a screw axis unfold into three smooth curves in a zone three times as long](../_static/screw.svg)

*Springs between the atoms of threefold helices. Wavevectors lie along the axis, with $\Gamma=0$ and $A=\frac12$. Left: the ordinary zone. Colours mark the three irreps. Right: the same branches drawn one irrep after the other.*

Along the axis there are three one-dimensional irreps, one for each of the three phases that the screw can give. Drawn one behind the other they join into *three* smooth curves instead of nine. This is an **extended zone scheme**. It is the easiest way to see which branches belong together, and it explains two features of the left panel.

* **At $A$ the blue and orange branches meet,** with slopes that are not zero. In the unfolded picture nothing happens there. A single curve passes through, and the meeting point is only the place where we chose to fold it.
* **At $\Gamma$ the orange and green branches meet.** They have the characters $1,\varepsilon,\varepsilon^*$ and $1,\varepsilon^*,\varepsilon$ with $\varepsilon=e^{2\pi i/3}$. One is the complex conjugate of the other: one pattern turns clockwise along the helix, the other anticlockwise. No operation of this crystal turns one into the other. Running the film backwards does, because it exchanges the irreps and maps $\Gamma$ onto itself. This is **time-reversal degeneracy**. Away from $\Gamma$ time reversal also changes $q$ to $-q$, and the two branches separate.

The same idea explains the neutron intensities of [chapter 1](1-lattice-dynamics.md#seeing-phonons-with-neutrons). Along $(h,0,0)$, diamond scatters as if its zone were twice as long.

### Multiplier representations and corepresentations

*This section connects the chapter to the older literature. It can be skipped on first reading.*

Maradudin and Vosko, Warren and Worlton, and Eckold describe nonsymmorphic crystals with **irreducible multiplier representations**. This is the same theory as ours. Only one phase is placed differently. Their matrix of an operation $g=\{W\vert w\}$ contains the fractional translation $w$ in an additional factor. In our notation it is

$$
T_q(g)=e^{2\pi i\,q\cdot w}\,\Gamma_q(g),\qquad
T_q(g)\,T_q(h)=e^{2\pi i\,(q-W_g^{\mathsf T}q)\cdot w_h}\;T_q(gh) .
$$

The factor in the second equation is the multiplier. It is one in two cases. In a symmorphic group all $w$ vanish for a suitable origin. And for $q$ *inside* the Brillouin zone every operation of the little group returns exactly $q$, so $q-W_g^{\mathsf T}q=0$. Only on the zone boundary can this difference be a reciprocal lattice vector. The result is a useful rule: **multipliers matter only for nonsymmorphic groups on the zone boundary.** Elsewhere the irreps are those of an ordinary point group, times the factor $e^{-2\pi i\,q\cdot w}$.

`mechanical_matrix` returns $T_q(g)$ by default and $\Gamma_q(g)$ with `translation_phase="cell"`. We can collect all multipliers of diamond, first inside the zone and then at $X$:

```python
def multipliers(q):
    """Size of the little group and all phases in T(g) T(h) = phase * T(gh)."""
    little = []
    for g in operations:
        difference = g.rotation.T @ q - q
        if np.allclose(difference, difference.round()):
            little.append(g)
    matrix = {g.rotation.tobytes(): mechanical_matrix(crystal, g, q) for g in little}
    phases = set()
    for g in little:
        for h in little:
            product = matrix[g.rotation.tobytes()] @ matrix[h.rotation.tobytes()]
            combined = matrix[(g.rotation @ h.rotation).tobytes()]
            phases.add(round((np.trace(product @ combined.conj().T) / len(product)).real))
    return len(little), sorted(phases)


print("inside:", multipliers(np.array([0.2, 0.2, 0])))
print("at X:", multipliers(np.array([0.5, 0.5, 0])))
```

```text
inside: (8, [1])
at X: (16, [-1, 1])
```

**Corepresentations.** Time reversal adds operations that take $-q$ to $q$ and conjugate the amplitudes. The little group together with them has a **multiplier corepresentation**. For the degeneracies one question about each irrep is enough: how is it related to its time-reversed partner? The literature distinguishes three kinds. They are the three cases of [Herring's criterion](#irreps-at-a-wavevector):

| Kind | Herring sum | Consequence |
|---|---|---|
| First | $+1$ | No additional degeneracy. The block can be made real. |
| Second | $-1$ | The irrep is paired with a copy of itself. The degeneracy doubles. |
| Third | $0$ | Two different irreps share one frequency. |

**What differs in practice.** The classical programs first determine the irreducible multiplier representations of the group and then project displacements onto them. irrephon starts from the matrices of the displacements and splits these numerically. It therefore finds only irreps that occur in the crystal, and it gives them serial numbers instead of the names in published tables. The subspaces are the same. A [comparison with spgrep](../recipes.md#compare-irreps-with-spgrep), which also determines the irreps first, agrees for all 230 space groups.

## Summary

* Patterns of atomic motion are sorted by irreps. Patterns of different type do not mix, and partners share one frequency.
* In a crystal, operations either move $q$ (star) or keep it (little group). The irreps of the little group classify the phonons at $q$.
* Branches with different irreps can cross. Branches with the same irrep usually repel.
* The frequencies at $q$, at $-q$ and at all points of the star are equal.
* Irreducible derivatives are the coefficients of the products that symmetry allows. Characters count them.
* Freezing in a mode lowers the symmetry. For a degenerate mode the remaining space group depends on the direction chosen among the partners.
* In a nonsymmorphic group, fractional translations can force degeneracies on the zone boundary.

## Exercises

1. Three equal atoms at the corners of an equilateral triangle may also move *out of the plane*. Find the irreps of these three displacements under $C_{3v}$. How many of them are vibrations?
2. A two-dimensional irrep occurs three times at some $q$. How many second-order irreducible derivatives belong to it if its block is real, and how many if it is complex? How many different frequencies does it give?
3. In the triangle, why is there no cubic term $b\,xy$?
4. Show that $ab=-ba$ for invertible matrices $a,b$ requires an even dimension.
5. The five irreps of the point group $4mm$ have the dimensions $1,1,1,1,2$. On the line $\Gamma$–$X$ of a square lattice only the mirror that contains the line survives, besides the identity. Into what does the two-dimensional irrep, with the character $0$ for this mirror, split?

<details>
<summary>Solutions</summary>

**1.** Arrows out of the plane are not turned by any of the six operations, so the character counts the atoms that stay in place: 3, 0, 1. This gives $m_{A_1}=(3+0+3)/6=1$, $m_{A_2}=(3+0-3)/6=0$ and $m_E=(6+0+0)/6=1$. The $A_1$ pattern is a translation. The $E$ pair consists of two rotations about axes in the plane. None is a vibration, as expected for three atoms.

**2.** Real: $m(m+1)/2=3\cdot4/2=6$. Complex: $m^2=3^2=9$. There are three frequencies, each occurring twice.

**3.** The mirror reverses $x$ and keeps $b$ and $y$, so $b\,xy$ changes sign.

**4.** Take determinants: $\det a\det b=(-1)^d\det b\det a$. This requires $(-1)^d=1$, so $d$ is even.

**5.** The two irreps of the line are even ($+1$) and odd ($-1$) under the mirror. The counting gives $c_\pm=\frac12(1\cdot2\pm1\cdot0)=1$, so the pair splits into one even and one odd branch.

</details>

**Further reading.** G. Eckold, *Phonons*, International Tables for Crystallography Vol. D, chapter 2.1 (2013), [doi:10.1107/97809553602060000911](https://doi.org/10.1107/97809553602060000911), Sec. 2.1.3, applies the same tools to phonons. It continues the $P4mm$ example to explicit symmetry coordinates and shows an extended zone scheme with measured branches of $\mathrm{KLiSO_4}$. In its figure 2.1.3.10 the labels $\tau^+$ and $\tau^-$ of the two uppermost curves are exchanged. J. L. Birman, *Theory of Crystal Space Groups and Lattice Dynamics* (Springer, 1984), is the comprehensive source: Secs. 27–51 for irreps of space groups, Sec. 109 for invariants of any order, and Appendix C for the X point of diamond. M. S. Dresselhaus, G. Dresselhaus and A. Jorio, *Group Theory* (Springer, 2008), is a good first course. C. J. Howard and H. T. Stokes, Acta Cryst. B **54**, 782 (1998), work out all combinations of octahedral tilts in perovskites. The program ISODISTORT finds the distortions of a parent structure for any irrep.
