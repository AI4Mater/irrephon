# Linear algebra toolbox

**How does symmetry break one large matrix into several small ones?**

Almost every step of this manual is one of three matrix operations: writing a matrix in a better basis, finding its eigenvectors, or solving more equations than there are unknowns. This page explains the three with matrices small enough to check by hand. Most of it is about the first, because that is where symmetry enters.

You need matrix multiplication and the idea of an eigenvector. Read this page before [chapter 2](2-symmetry.md), or come back to it when a step there is unclear. All matrices are real until we reach the crystal, where they become complex.

## A basis is a list of patterns

Two equal masses move along a line. Each is tied to a wall by a spring of stiffness $a-b$, and a spring of stiffness $b$ joins them. With $u_1$ and $u_2$ the two displacements, the energy is $V=\frac12u^T\Phi u$ with

$$
\Phi=\begin{pmatrix}a&-b\\-b&a\end{pmatrix}.
$$

A diagonal entry says how hard it is to move one mass alone. The entry $-b$ says that moving mass 2 also pulls on mass 1.

The displacements $u_1,u_2$ are only one way to describe the motion. We can also use two *patterns*: both masses move together, or they move against each other. Write each pattern as a column of length one and place the columns side by side:

$$
U=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix},\qquad u=Uc .
$$

The number $c_1$ is the amount of "together" in the displacement and $c_2$ the amount of "against". Insert $u=Uc$ into the energy:

$$
V=\tfrac12\,c^T\,(U^T\Phi U)\,c,\qquad U^T\Phi U=\begin{pmatrix}a-b&0\\0&a+b\end{pmatrix}.
$$

The same springs are now described by a diagonal matrix. Moving together does not stretch the middle spring, and moving against each other stretches it by twice the displacement.

**How to read an entry.** The entry in row $i$ and column $j$ of $U^T\Phi U$ is $p_i^T\Phi\,p_j$, with $p_i$ the pattern in column $i$ of $U$. On the diagonal it is the stiffness of a pattern. Off the diagonal it is the *coupling*: how strongly pattern $j$ pushes along pattern $i$. A zero means that the two patterns do not feel each other.

The columns of $U$ have length one and are perpendicular to each other, so $U^TU=\mathbf 1$. Such a matrix is **orthogonal**. A change to another orthonormal basis alters the entries of $\Phi$ but not its eigenvalues, its trace or its determinant. Physics cannot depend on our choice of patterns.

## Why symmetry produces zeros

We found the good patterns by looking. Symmetry finds them without looking. Exchange the two masses:

$$
S=\begin{pmatrix}0&1\\1&0\end{pmatrix}.
$$

The energy does not change when the masses are exchanged, so $S^T\Phi S=\Phi$. Multiply by $S$ from the left. The result is $\Phi S=S\Phi$: *the matrices commute*. This is the form in which every symmetry in this manual is used.

The two patterns are eigenvectors of $S$. "Together" has the eigenvalue $s_1=1$ and "against" has $s_2=-1$. Now take the coupling between them and let $S$ act first to the right, then to the left:

$$
p_1^T\Phi S\,p_2=s_2\;p_1^T\Phi\,p_2,\qquad
p_1^TS\Phi\,p_2=s_1\;p_1^T\Phi\,p_2 .
$$

The left-hand sides are equal, so

$$
(s_1-s_2)\;p_1^T\Phi\,p_2=0 .
$$

If two patterns have different eigenvalues of a symmetry, their coupling is zero. We did not need the values of $a$ and $b$. *This is the whole mechanism.* The rest of the page deals with patterns that share an eigenvalue and with symmetries that do not commute with one another.

## What a block diagonal matrix buys

If several patterns behave in the same way, symmetry allows couplings among them. The matrix is then not diagonal but **block diagonal**: square blocks along the diagonal, zeros everywhere else.

$$
\begin{pmatrix}
A&0&0\\0&B&0\\0&0&C
\end{pmatrix}
\begin{pmatrix}x\\y\\z\end{pmatrix}
=\begin{pmatrix}Ax\\By\\Cz\end{pmatrix}.
$$

Here $A$, $B$ and $C$ are matrices and $x$, $y$ and $z$ are pieces of the vector. Each piece stays by itself, and one problem has become three independent ones:

* The eigenvalues of the large matrix are those of $A$, $B$ and $C$ taken together.
* An eigenvector of $A$, filled up with zeros, is an eigenvector of the large matrix.
* The large matrix has no other numbers to determine. A symmetric $6\times6$ matrix has 21 independent entries. With blocks of size 2, 2 and 2 only $3+3+3=9$ remain.

The last point matters most to us. *Every zero is a number that need not be computed with an electronic-structure code.*

## Symmetries that do not commute

One symmetry gives a list of eigenvalues to sort the patterns by. A triangle has rotations and mirrors, and the order in which they are applied matters. No basis makes all of them diagonal. The best we can do is to make all of them block diagonal at once, with blocks that are as small as possible. These blocks are the **irreps**.

What can a matrix that commutes with an irreducible block look like? For the triangle the answer takes two lines. The two partners of the $E$ irrep transform like $x$ and $y$. A mirror and a rotation by $120^\circ$ act on them as

$$
\begin{pmatrix}-1&0\\0&1\end{pmatrix}\quad\text{and}\quad
\begin{pmatrix}c&-s\\s&c\end{pmatrix},\qquad c=-\tfrac12,\quad s=\tfrac{\sqrt3}2 .
$$

Let $M=\begin{pmatrix}m_{11}&m_{12}\\m_{21}&m_{22}\end{pmatrix}$ commute with both.

1. *Mirror.* The two partners have different eigenvalues, $-1$ and $1$. By the argument above, $m_{12}=m_{21}=0$.
2. *Rotation.* Compare the upper right entry of both products. It is $-s\,m_{11}$ in one order and $-s\,m_{22}$ in the other. Since $s\ne0$, $m_{11}=m_{22}$.

So $M$ is a number times the unit matrix. This is **Schur's lemma**: a matrix that commutes with all operations of an irrep is a multiple of the identity. Symmetry leaves *one* number, where a $2\times2$ matrix has four. Between two *different* irreps it leaves none.

## The triangle, step by step

Take the triangle of [chapter 2](2-symmetry.md#part-i-a-triangle). Springs of stiffness 2 join its atoms. To make it more interesting, we also tie each atom to its own corner by a spring of stiffness 1 that acts only along the line to the centre. The matrix $\Phi$ is $6\times6$.

```python
import numpy as np

angles = np.radians([90, 210, 330])
corners = np.stack([np.cos(angles), np.sin(angles)], axis=1)

phi = np.zeros((6, 6))
for i, j in ((0, 1), (1, 2), (0, 2)):  # springs between atoms
    bond = (corners[j] - corners[i]) / np.linalg.norm(corners[j] - corners[i])
    stretch = np.zeros(6)
    stretch[2 * j:2 * j + 2], stretch[2 * i:2 * i + 2] = bond, -bond
    phi += 2 * np.outer(stretch, stretch)
for i in range(3):  # springs towards the centre
    stretch = np.zeros(6)
    stretch[2 * i:2 * i + 2] = corners[i]
    phi += 1 * np.outer(stretch, stretch)
print(phi.round(2) + 0)
```

```text
[[ 1.    0.   -0.5  -0.87 -0.5   0.87]
 [ 0.    4.   -0.87 -1.5   0.87 -1.5 ]
 [-0.5  -0.87  3.25  1.3  -2.    0.  ]
 [-0.87 -1.5   1.3   1.75  0.    0.  ]
 [-0.5   0.87 -2.    0.    3.25 -1.3 ]
 [ 0.87 -1.5   0.    0.   -1.3   1.75]]
```

Nothing in this matrix looks simple. Now follow it through four bases. In each one we look at two matrices: $\Gamma$, which says what a mirror does, and $\Phi$, which contains the springs.

![The matrices of a mirror and of the springs of a triangle in four bases](../_static/blocks.svg)

*Upper row: the mirror through the second atom. Lower row: the springs. Blue entries are positive, red ones negative, white ones zero. Orange frames mark the blocks. The physics is the same in all four columns.*

**1. Atoms.** The basis consists of the $x$ and $y$ displacements of each atom. The mirror exchanges atoms, and the springs couple almost everything.

**2. Split.** The patterns are sorted so that *every* operation is block diagonal, with blocks 1, 1, 2 and 2. This is the reduction to irreps. $\Phi$ has already lost its couplings between different types. The two $E$ blocks of $\Gamma$ do not look alike, although they describe the same behaviour: each pair uses its own pair of axes.

**3. Aligned.** We turn the axes of the second pair until its block of $\Gamma$ equals that of the first. Now Schur's lemma applies to each $2\times2$ piece of $\Phi$: it is a number times the unit matrix. In this basis the first pair is a shift of the whole triangle and the second the vibration.

**4. Sorted.** The last step only changes the order of the patterns. Instead of (shift $x$, shift $y$, vibration $x$, vibration $y$) we take (shift $x$, vibration $x$, shift $y$, vibration $y$). $\Phi$ falls into two *equal* $2\times2$ blocks.

The order is worth a second look. The irreps make $\Gamma$ block diagonal, with one block per *copy* of the irrep. The springs become block diagonal in the other order, with one block per *partner*:

$$
\Gamma_E(g)=\begin{pmatrix}\rho(g)&0\\0&\rho(g)\end{pmatrix}=\mathbf 1_2\otimes\rho(g),
\qquad
\Phi_E=\begin{pmatrix}\phi_{11}\mathbf 1&\phi_{12}\mathbf 1\\\phi_{21}\mathbf 1&\phi_{22}\mathbf 1\end{pmatrix}=\phi\otimes\mathbf 1_2 .
$$

The symbol $\otimes$ is the **Kronecker product**: replace every entry of the first matrix by that entry times the second matrix. So $\phi\otimes\mathbf 1_2$ is a $4\times4$ matrix that contains the four numbers of $\phi$, each repeated twice.

In code, steps 3 and 4 are a matter of writing down the patterns:

```python
def pattern(directions):
    """One arrow per atom with the given direction angles, normalized."""
    return np.stack([np.cos(directions), np.sin(directions)], axis=1).ravel() / np.sqrt(3)


quarter = np.pi / 2
breathing, rotation = pattern(angles), pattern(angles + quarter)
shift = [pattern(0 * angles), pattern(0 * angles + quarter)]
vibration = [pattern(3 * quarter - angles), pattern(2 * quarter - angles)]

aligned = np.array([breathing, rotation, *shift, *vibration]).T
print((aligned.T @ phi @ aligned).round(3) + 0)
```

```text
[[7.  0.  0.  0.  0.  0. ]
 [0.  0.  0.  0.  0.  0. ]
 [0.  0.  0.5 0.  0.5 0. ]
 [0.  0.  0.  0.5 0.  0.5]
 [0.  0.  0.5 0.  3.5 0. ]
 [0.  0.  0.  0.5 0.  3.5]]
```

```python
by_partner = aligned[:, [0, 1, 2, 4, 3, 5]]
blocks = by_partner.T @ phi @ by_partner
print(blocks.round(3) + 0)
print("whole matrix:", np.linalg.eigvalsh(phi).round(4) + 0)
print("one E block: ", np.linalg.eigvalsh(blocks[2:4, 2:4]).round(4))
```

```text
[[7.  0.  0.  0.  0.  0. ]
 [0.  0.  0.  0.  0.  0. ]
 [0.  0.  0.5 0.5 0.  0. ]
 [0.  0.  0.5 3.5 0.  0. ]
 [0.  0.  0.  0.  0.5 0.5]
 [0.  0.  0.  0.  0.5 3.5]]
whole matrix: [0.     0.4189 0.4189 3.5811 3.5811 7.    ]
one E block:  [0.4189 3.5811]
```

The 21 entries of a symmetric $6\times6$ matrix have become five numbers: 7 for breathing, 0 for rotation and the three numbers $0.5$, $0.5$ and $3.5$ of the $E$ block. They answer three questions at once.

* *Which frequencies are equal?* The $E$ block occurs twice, so each of its eigenvalues does too. A degeneracy is a repeated block.
* *What does symmetry decide?* Breathing is alone in its type. It is an eigenvector whatever the springs are.
* *What do the forces decide?* Shift and vibration are of the same type and couple through the off-diagonal $0.5$. The true modes are mixtures, and only the values of the springs tell in which proportion. For this we still have to diagonalize a $2\times2$ matrix.

The five numbers are the **irreducible derivatives** of this model at second order. A calculation has to determine them and nothing else.

<div class="lab" data-lab="blocks">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*The same two matrices in five bases. The fifth basis consists of the eigenvectors of $\Phi$.*

**Try it.** Go through the steps from left to right and watch where zeros appear. In step 4, set the springs towards the centre to zero. The coupling inside the $E$ block vanishes, because shifting the triangle as a whole now costs nothing. Finally compare the operations in step 3. Which of them make $\Gamma$ diagonal?

## How the program finds the basis

For the triangle we wrote the patterns down. The program must find them for any crystal. It uses commuting matrices in the opposite direction.

Take *any* symmetric matrix $R$, for example one filled with random numbers, and average it over all operations of the group:

$$
A=\frac1{|G|}\sum_{g}\Gamma(g)\,R\,\Gamma(g)^T .
$$

Applying one more operation only changes the order of the terms in the sum, so $A$ commutes with every $\Gamma(g)$. By Schur's lemma it is made of blocks just like $\Phi$. Since $R$ was random, no two eigenvalues of $A$ agree by accident. Eigenvectors with equal eigenvalues are therefore the partners of one copy of an irrep. *Diagonalizing one random matrix reveals the blocks.* (For a crystal, the package takes a complex Hermitian $R$, because irreps can be complex.)

```python
def displacement_matrix(operation):
    gamma = np.zeros((6, 6))
    for atom, corner in enumerate(corners):
        image = np.argmin(np.linalg.norm(corners - operation @ corner, axis=1))
        gamma[2 * image:2 * image + 2, 2 * atom:2 * atom + 2] = operation
    return gamma


def turn(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s], [s, c]])


group = [displacement_matrix(turn(t) @ m) for m in (np.eye(2), np.diag([-1, 1])) for t in (0, 120, 240)]

random = np.random.default_rng(0).normal(size=(6, 6))
average = sum(g @ (random + random.T) @ g.T for g in group) / len(group)
values, split = np.linalg.eigh(average)

# Neighbouring eigenvalues that agree belong to one irrep.
edges = [0, *np.flatnonzero(np.diff(values) > 1e-8) + 1, 6]
sizes = np.diff(edges)
print("sizes of the blocks:", sorted(sizes.tolist()))

inside = np.zeros((6, 6), dtype=bool)
for start, stop in zip(edges, edges[1:]):
    inside[start:stop, start:stop] = True
outside = max(abs(split.T @ g @ split)[~inside].max() for g in group)
print("largest entry outside the blocks below 1e-12:", outside < 1e-12)
```

```text
sizes of the blocks: [1, 1, 2, 2]
largest entry outside the blocks below 1e-12: True
```

This is column 2 of the figure. The program then compares characters to see which blocks are copies of the same irrep. For each pair of copies it solves the linear equations $\rho(g)W=W\rho'(g)$ for a matrix $W$ that turns one set of axes into the other. This gives column 3. The function `symmetry_adapted_basis` returns the result, with the columns ordered by copy and then by partner, and `block_diagonalize` picks one partner to obtain $\phi$.

There is a second route when the characters are known. The matrix

$$
P_\alpha=\frac{d_\alpha}{|G|}\sum_g\chi_\alpha(g)^*\,\Gamma(g)
$$

keeps the part of a displacement that belongs to irrep $\alpha$ and removes everything else. It is a **projector**: applying it twice is the same as applying it once. [Chapter 2](2-symmetry.md#counting-with-characters) uses characters to count, and [a crystal by hand](2-symmetry.md#example-a-crystal-by-hand) uses a projector to find the patterns.

## From a supercell to small blocks

A crystal has two kinds of symmetry, and each produces blocks of its own.

**First the translations.** They commute with one another, so one basis makes all of them diagonal. The patterns are waves $u(R)=e^{2\pi i\,q\cdot R}$. Shift such a wave by a lattice vector $T$. The value now found in cell $R$ is the one that was in cell $R-T$, so

$$
u(R-T)=e^{-2\pi i\,q\cdot T}\,u(R) .
$$

The wave is an eigenvector of the translation with the eigenvalue $e^{-2\pi i\,q\cdot T}$. For example, a wave with $q=\frac14$ has the values $1,i,-1,-i$ in successive cells. Shifted by one cell to the right they read $-i,1,i,-1$, which is $-i$ times the original.

Waves with different $q$ have different eigenvalues for some $T$, and by the argument [above](#why-symmetry-produces-zeros) they do not couple. This is Bloch's theorem, seen as linear algebra. The result is one block of size $3n_a$ per wavevector.

**Then the rotations and mirrors.** Those that keep $q$ sort the patterns inside each block by irrep.

The waves are complex numbers, which changes two words. The transpose becomes the conjugate transpose, $U^\dagger$, and an orthogonal matrix becomes a **unitary** one, $U^\dagger U=\mathbf 1$. Instead of a symmetric matrix we have a **Hermitian** one, $\Phi^\dagger=\Phi$. Its eigenvalues are still real.

As an example, take rocksalt with springs in a $2\times2\times2$ supercell. It has 16 atoms and a $48\times48$ matrix.

```python
from itertools import product

from irrephon import Crystal
from irrephon.harmonic.dynamical import central_force_model, symmetry_adapted_basis

d = 2.82
crystal = Crystal(d * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
                  ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
pairs = (central_force_model(crystal, bond=d, stiffness=2.0)
         + central_force_model(crystal, bond=d * np.sqrt(2), stiffness=0.5))

cells = list(product(range(2), repeat=3))
large = np.zeros((48, 48))
for a, cell in enumerate(cells):
    for pair in pairs:
        b = cells.index(tuple((np.array(cell) + pair.cell) % 2))
        row, column = 6 * a + 3 * pair.kappa, 6 * b + 3 * pair.kappa_prime
        large[row:row + 3, column:column + 3] += pair.phi

# Step 1: waves
waves = [np.array(cell) / 2 for cell in cells]
fourier = np.array([[np.exp(2j * np.pi * q @ cell) for q in waves] for cell in cells]) / np.sqrt(8)
bloch = np.kron(fourier, np.eye(6))
print("supercell:", large.shape, " one wavevector:", (6, 6))

# Step 2: irreps, ordered by partner and then by copy
local, sizes = np.zeros((48, 48), dtype=complex), []
for n, q in enumerate(waves):
    columns = []
    for irrep in symmetry_adapted_basis(crystal, q):
        for partner in range(irrep.dimension):
            columns.append(irrep.basis[:, partner::irrep.dimension])
            sizes.append(irrep.multiplicity)
    local[6 * n:6 * n + 6, 6 * n:6 * n + 6] = np.column_stack(columns)
basis = bloch @ local
small = basis.conj().T @ large @ basis

inside = np.zeros((48, 48), dtype=bool)
start = 0
for size in sizes:
    inside[start:start + size, start:start + size] = True
    start += size
print("largest block:", max(sizes))
print("largest entry outside the blocks below 1e-12:", abs(small[~inside]).max() < 1e-12)
print("same eigenvalues:", np.allclose(np.linalg.eigvalsh(large), np.linalg.eigvalsh(small)))
```

```text
supercell: (48, 48)  one wavevector: (6, 6)
largest block: 2
largest entry outside the blocks below 1e-12: True
same eigenvalues: True
```

![A 48 by 48 matrix of force constants in three bases](../_static/two_steps.svg)

*Force constants of a rocksalt supercell with 16 atoms. Left: displacements of the atoms. Middle: waves, one $6\times6$ block for each of the eight wavevectors. Right: irreps at each wavevector. A darker shade means a larger absolute value.*

No block is larger than $2\times2$. The eight wavevectors are $\Gamma$, three points $X$ and four points $L$. The three $X$ points are rotated copies of one another and so are the four $L$ points, so it is enough to study one of each. The $48\times48$ matrix, with 1176 entries on and above its diagonal, comes down to 1 number at $\Gamma$, where shifting the whole crystal costs no energy, 4 at $L$ and 6 at $X$. These eleven derivatives are what we have to measure. [Chapter 2](2-symmetry.md#example-rocksalt) counts them.

## Eigenvectors and masses

Newton's equation for a vibration is $\Phi u=\omega^2Mu$, with a diagonal matrix $M$ of masses. This is not quite an eigenvalue problem, because of $M$ on the right. Set $u=M^{-1/2}e$ and multiply by $M^{-1/2}$ from the left:

$$
\mathcal D\,e=\omega^2e,\qquad \mathcal D=M^{-1/2}\,\Phi\,M^{-1/2}.
$$

$\mathcal D$ is Hermitian, so its eigenvectors $e$ are perpendicular to each other. The displacements $u$ in general are not. Atoms related by symmetry have equal masses, so $M$ commutes with every symmetry operation and the blocks of $\mathcal D$ are in the same places as those of $\Phi$.

Two facts about eigenvectors explain most disagreements between programs.

* An eigenvector has no fixed sign or, for complex numbers, no fixed phase. If $e$ is a solution, $-e$ and $e^{i\theta}e$ are too.
* If an eigenvalue occurs twice, any orthonormal mixture of its two eigenvectors is as good as the original pair. Compare the *plane* they span, for example through the projector $e_1e_1^\dagger+e_2e_2^\dagger$, and not the vectors.

## More equations than unknowns

Symmetry has left us with a list $d$ of unknown numbers. Each calculated force is a known combination of them, so all forces together give a linear system

$$
C\,d=y .
$$

Every row belongs to one force component and every column to one unknown. There are more rows than columns, and the forces contain small errors, so no $d$ fulfils all equations. We take the $d$ with the smallest sum of squared errors, $\|Cd-y\|^2$. This is **least squares**.

Is the answer reliable? Imagine all vectors $d$ of length one. In two dimensions they form a circle. The matrix $C$ maps it to an ellipse.

![A good and a poor design matrix map the unit circle to ellipses](../_static/ellipse.svg)

*Orange: the unknowns, with length one. Blue: the forces they cause. Left: both combinations of the unknowns produce large forces. Right: one combination hardly shows in the forces.*

The half axes of the ellipse are the **singular values** $s_1\ge s_2$ of $C$. They say how strongly a combination of the unknowns shows up in the forces. Two cases need attention.

* If $s_2=0$, the ellipse is a line. One combination of the unknowns produces no force at all, and no fit can find it. The number of nonzero singular values is the **rank**. A design is complete if its rank equals the number of unknowns.
* If $s_2$ is small, that combination is hidden in the noise. An error $\delta$ in the forces becomes an error of up to $\delta/s_2$ in the unknowns. The ratio $s_1/s_2$ is the **condition number**.

```python
unknown = np.array([2.0, 1.0])
designs = {"good": np.array([[1, 1], [1, -1]]), "poor": np.array([[1, 1], [1, 0.9]])}
error = np.array([0.01, -0.01])
for name, C in designs.items():
    singular = np.linalg.svd(C, compute_uv=False)
    fitted = np.linalg.lstsq(C, C @ unknown + error, rcond=None)[0]
    print(name, "singular values", singular.round(3), "fitted", fitted.round(3))
```

```text
good singular values [1.414 1.414] fitted [2.   1.01]
poor singular values [1.951 0.051] fitted [1.81 1.2 ]
```

The same force errors change the good answer by $0.01$ and the poor one by $0.2$. All of this is known before any force is calculated, because $C$ depends only on the displacements we choose. [Chapter 3](3-measurement.md) uses it to design the calculations.

## Which tool answers which question?

| Question | Tool | In the package |
|---|---|---|
| Which patterns belong together? | average over the group, eigenvectors | `symmetry_adapted_basis` |
| Which numbers does symmetry allow? | Schur's lemma, blocks $\phi\otimes\mathbf 1$ | `symmetry_report`, `block_diagonalize` |
| Which frequencies and patterns do the springs give? | eigenvalues of a Hermitian matrix | `phonon_spectrum`, `HarmonicModel` |
| Do my displacements determine all numbers? | rank and singular values of $C$ | `design_order` |
| What are the numbers? | least squares | `fit_order_manifest` |

## Summary

* A basis is a list of patterns. An entry of $U^\dagger\Phi U$ is the stiffness of a pattern or the coupling between two.
* A symmetry is a matrix that commutes with $\Phi$. Patterns with different symmetry eigenvalues do not couple.
* If the symmetries do not commute, irreps take the place of eigenvalues. One block $\phi$ of size $m_\alpha$ remains per irrep, repeated for each of its $d_\alpha$ partners.
* Translations give one block per wavevector, and the little group splits it further.
* Small singular values of the design matrix show which numbers a set of displacements determines poorly.

## Exercises

1. Three equal masses on a ring are joined by springs of stiffness 1, so that $\Phi=\begin{pmatrix}2&-1&-1\\-1&2&-1\\-1&-1&2\end{pmatrix}$. The rotation moves mass 1 to 2, 2 to 3 and 3 to 1. Find its three eigenvectors and the eigenvalues of $\Phi$ without solving a cubic equation.
2. An irrep of dimension 3 occurs twice, and its block is real. How large is its part of $\Phi$? How many independent numbers does it contain, and how many different eigenvalues?
3. In the basis "aligned", exchange the names of the partners in the second pair only. Is $\Gamma$ still block diagonal? Does $\Phi$ still consist of multiples of the unit matrix?
4. A design matrix has the singular values 3, 2 and 0. The fit reproduces all forces perfectly. What do you conclude?

<details>
<summary>Solutions</summary>

**1.** The rotation $S$ satisfies $S^3=\mathbf 1$, so its eigenvalues are $1$, $w$ and $w^2$ with $w=e^{2\pi i/3}$. The eigenvectors are $(1,1,1)$, $(1,w,w^2)$ and $(1,w^2,w)$, divided by $\sqrt3$. The three eigenvalues of $S$ are different, so $\Phi$ is diagonal in this basis. Multiply the first row of $\Phi$ with each vector: $2-1-1=0$, $2-w-w^2=3$ and again 3. These are waves on a chain of three cells.

**2.** It is $6\times6$. The block $\phi$ is $2\times2$ and symmetric with three independent numbers. It has two eigenvalues, each of which occurs three times.

**3.** $\Gamma$ stays block diagonal, because the exchange happens inside one block. The two $E$ blocks are no longer equal, though. The coupling between the pairs becomes $\phi_{12}$ times $\begin{pmatrix}0&1\\1&0\end{pmatrix}$, which is not a multiple of the unit matrix. Copies must be aligned before their numbers can be read off.

**4.** The rank is 2 but there are three unknowns. One combination of the unknowns causes no force in this set of displacements, so a perfect fit says nothing about it. Add a displacement that makes the third singular value large.

</details>
