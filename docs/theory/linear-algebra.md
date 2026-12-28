# A1. Linear algebra toolbox

**How does symmetry turn one large eigenvalue problem into several small ones?**

This appendix collects the linear algebra behind the manual: change of basis, matrices that commute, irreducible representations, and least squares. You should know matrix products, eigenvalues and orthonormal vectors. Group theory is not assumed. The symbols are those of the [glossary](../glossary.md#notation).

## Force constants in a chosen basis

Collect the Cartesian displacement components of all atoms in one column vector $u$. A supercell of $n$ primitive cells with $n_a$ atoms each has $3nn_a$ components. Near equilibrium the energy is a quadratic form,

$$
V=\tfrac12\sum_{ij}\Phi_{ij}u_iu_j=\tfrac12\,u^T\Phi u,\qquad \Phi_{ij}=\frac{\partial^2V}{\partial u_i\,\partial u_j}=\Phi_{ji}.
$$

$\Phi$ is the matrix of force constants. In chemistry it is called the Hessian.

Cartesian components are one choice of coordinates. For another, take orthonormal vectors $p_1,p_2,\ldots$, as many as there are components, with $p_i^Tp_j=\delta_{ij}$. Each $p_j$ has one entry for every displacement component, so it describes a collective displacement of the atoms. We call such a vector a **displacement pattern**. Any displacement is a sum of patterns with amplitudes $h_j$:

$$
u=\sum_jh_j\,p_j=Uh,\qquad U=(p_1\;p_2\;\cdots),\qquad U^TU=\mathbf 1 .
$$

A matrix with $U^TU=\mathbf 1$ is **orthogonal**. Here $h$ is the column of the amplitudes. Substituting $u=Uh$ gives the energy in the new coordinates:

$$
V=\tfrac12\,h^T\Phi'h,\qquad \Phi'=U^T\Phi U,\qquad \Phi'_{ij}=p_i^T\Phi\,p_j .
$$

The element $\Phi'_{ii}$ is the second derivative of the energy along $p_i$. The element $\Phi'_{ij}$ with $i\ne j$ is the **coupling** of $p_i$ and $p_j$: the force along $p_i$ caused by a unit displacement along $p_j$, with the sign reversed. Since $U^T=U^{-1}$, the matrices $\Phi$ and $\Phi'$ have the same eigenvalues, trace and determinant.

For example, let two atoms move along a line. Each is bound to a fixed site by a spring of stiffness $K_{\rm s}$, and a spring of stiffness $K$ joins them. In the basis $p_\pm=\frac1{\sqrt2}(1,\pm1)^T$ the couplings vanish:

$$
\Phi=\begin{pmatrix}K_{\rm s}+K&-K\\-K&K_{\rm s}+K\end{pmatrix},\qquad
\Phi'=\begin{pmatrix}K_{\rm s}&0\\0&K_{\rm s}+2K\end{pmatrix}.
$$

## Why symmetry produces zeros

Let $g$ be an operation, such as a rotation, that maps the crystal at rest onto itself. It moves atoms to equivalent sites and rotates their displacements. Both actions are linear, so $g$ is represented by a square matrix $\Gamma(g)$ that takes $u$ to $\Gamma(g)u$. This matrix is orthogonal, because lengths do not change.

The displaced crystal and its image have the same energy, $V(\Gamma(g)u)=V(u)$ for every $u$. Therefore $\Gamma(g)^T\Phi\,\Gamma(g)=\Phi$, and multiplying by $\Gamma(g)$ from the left gives

$$
\Phi\,\Gamma(g)=\Gamma(g)\,\Phi .
$$

**The force-constant matrix commutes with every symmetry operation.** All zeros in this manual follow from this equation.

Take two patterns that are eigenvectors of the same operation, $\Gamma(g)p_i=\lambda_ip_i$ and $\Gamma(g)p_j=\lambda_jp_j$. The real eigenvalues of an orthogonal matrix are $\pm1$, and $p_i^T\Gamma(g)=\lambda_ip_i^T$ also holds. Evaluate $p_i^T\Phi\,\Gamma(g)\,p_j$ in two ways:

$$
\lambda_j\;p_i^T\Phi\,p_j=p_i^T\Phi\,\Gamma(g)\,p_j=p_i^T\,\Gamma(g)\,\Phi\,p_j=\lambda_i\;p_i^T\Phi\,p_j
\quad\Longrightarrow\quad(\lambda_i-\lambda_j)\,\Phi'_{ij}=0 .
$$

**Patterns with different eigenvalues of a symmetry operation do not couple.** In quantum mechanics the same argument shows that a Hamiltonian with inversion symmetry has no matrix element between even and odd states. In the example above, exchanging the atoms leaves $p_+$ unchanged and reverses $p_-$. Their coupling is zero for any values of $K$ and $K_{\rm s}$.

## Block diagonal matrices

Patterns with *equal* eigenvalues may still couple. Sorted by eigenvalue, $\Phi'$ has square blocks $\phi^{(1)},\phi^{(2)},\ldots$ on the diagonal and zeros elsewhere. Such a matrix is **block diagonal**, written $\Phi'=\phi^{(1)}\oplus\phi^{(2)}\oplus\cdots$.

* Each block is a separate eigenvalue problem. The eigenvalues of $\Phi'$ are those of all its blocks.
* A symmetric block of size $m$ contains $m(m+1)/2$ independent numbers. A full $6\times6$ matrix has 21, and three blocks of size 2 have $3\cdot3=9$.

The second point reduces the number of force calculations: *a zero that follows from symmetry need not be calculated.*

## Symmetries that do not commute

Matrices that do not commute have no complete set of common eigenvectors. A $120^\circ$ rotation and a mirror that contains its axis are an example. Invariant subspaces replace the eigenvectors.

A subspace is **invariant** if every $\Gamma(g)$ maps its vectors to vectors of the same subspace. It is **irreducible** if it contains no smaller invariant subspace except zero. Choose an orthonormal basis $p_1,\ldots,p_\ell$ of an irreducible subspace of dimension $\ell$. Each operation then acts by an $\ell\times\ell$ matrix $\rho(g)$,

$$
\Gamma(g)\,p_\nu=\sum_{\mu=1}^{\ell} p_\mu\,\rho_{\mu\nu}(g).
$$

The set of matrices $\rho(g)$ is an **irreducible representation**, or **irrep**, of dimension $\ell$. The basis vectors $p_\nu$ are its **partners**. A second subspace may transform with the same matrices $\rho(g)$ in a suitable basis. It is then another **copy** of the same irrep. The number of copies is the **multiplicity** $m$. If several irreps occur, an index tells them apart: $\ell_\alpha$, $m_\alpha$, $\rho^{(\alpha)}(g)$.

**Schur's lemma** says which matrices commute with irreps.

1. *A matrix $X$ that commutes with all $\rho(g)$ of one irrep is a multiple of the unit matrix, $X=\lambda\mathbf 1$.* Proof: over the complex numbers $X$ has an eigenvector $v$, with $Xv=\lambda v$. Then $X\rho(g)v=\rho(g)Xv=\lambda\,\rho(g)v$, so every $\rho(g)v$ belongs to the same eigenvalue. The eigenspace is invariant. An irreducible space has no smaller invariant subspace, so the eigenspace is the whole space.
2. *If $\rho(g)X=X\rho'(g)$ for two different irreps, then $X=0$.* The proof is similar: the null space and the range of $X$ are invariant subspaces.

Apply this to $\Phi$. Let $p_{\alpha i\mu}$ be partner $\mu$ of copy $i$ of irrep $\alpha$, with all copies of $\alpha$ in bases that give the same matrices $\rho(g)$. The couplings between two copies form an $\ell_\alpha\times\ell_\alpha$ matrix that commutes with $\rho(g)$. Hence

$$
p_{\alpha i\mu}^T\,\Phi\;p_{\beta j\nu}=\delta_{\alpha\beta}\,\delta_{\mu\nu}\,\phi^{(\alpha)}_{ij} .
$$

This is the central result of the page. Different irreps do not couple, and different partners do not couple. The coupling of equal partners is the same for every partner. One symmetric $m_\alpha\times m_\alpha$ matrix $\phi^{(\alpha)}$ is left per irrep, repeated $\ell_\alpha$ times:

$$
\Phi'=\bigoplus_\alpha\phi^{(\alpha)}\otimes\mathbf 1_{\ell_\alpha},\qquad
\phi\otimes\mathbf 1_2=\begin{pmatrix}\phi_{11}\mathbf 1_2&\phi_{12}\mathbf 1_2\\\phi_{21}\mathbf 1_2&\phi_{22}\mathbf 1_2\end{pmatrix}\ \text{for }m_\alpha=\ell_\alpha=2 .
$$

The symbol $\otimes$ is the **Kronecker product**. The formula has three consequences.

| Question | Answer |
|---|---|
| Degeneracy | Every eigenvalue of $\phi^{(\alpha)}$ occurs $\ell_\alpha$ times. |
| Eigenvectors | For $m_\alpha=1$ symmetry fixes them. For $m_\alpha>1$ they depend on the force constants. |
| Independent numbers | $m_\alpha(m_\alpha+1)/2$ per irrep if $\phi^{(\alpha)}$ is real. |

These independent numbers are the second-order **irreducible derivatives** $d_i$.

## The triangle, step by step

Three equal atoms at the corners of an equilateral triangle move in the plane, so $u$ has six components. Springs of stiffness $K$ join them. A spring of stiffness $K_{\rm s}$ binds each atom to its site. It acts along the direction $(\cos\theta_\kappa,\sin\theta_\kappa)$ from the centre to atom $\kappa$, with $\theta_\kappa=90^\circ,210^\circ,330^\circ$.

The symmetry group has six operations: the identity, two rotations and three mirrors. The displacements contain three of its irreps. [Chapter 2](2-symmetry.md#counting-with-characters) derives this count.

| Irrep | $\ell_\alpha$ | $m_\alpha$ | Displacement of atom $\kappa$, times $\sqrt3$ |
|---|---|---|---|
| $A_1$ | 1 | 1 | breathing: $(\cos\theta_\kappa,\ \sin\theta_\kappa)$ |
| $A_2$ | 1 | 1 | rotation: $(-\sin\theta_\kappa,\ \cos\theta_\kappa)$ |
| $E$, copy 1 | 2 | 2 | translation: $(1,0)$ and $(0,1)$ |
| $E$, copy 2 | | | vibration: $(-\sin\theta_\kappa,\,-\cos\theta_\kappa)$ and $(-\cos\theta_\kappa,\ \sin\theta_\kappa)$ |

In each $E$ copy the mirror $x\to-x$ reverses the first partner and keeps the second. The elements of $\Phi'$ follow from the energy. For the translation along $x$ the springs between the atoms keep their length, and the springs to the sites are stretched by $\cos\theta_\kappa/\sqrt3$. The second derivative of the energy is $\phi^{(E)}_{11}=\frac{K_{\rm s}}3\sum_\kappa\cos^2\theta_\kappa=\frac{K_{\rm s}}2$. The other elements are found in the same way:

$$
\phi^{(A_1)}=3K+K_{\rm s},\qquad\phi^{(A_2)}=0,\qquad
\phi^{(E)}=\frac12\begin{pmatrix}K_{\rm s}&K_{\rm s}\\K_{\rm s}&3K+K_{\rm s}\end{pmatrix}.
$$

The 21 numbers of a symmetric $6\times6$ matrix are reduced to $1+1+3=5$. A numerical check for $K=2$ and $K_{\rm s}=1$ starts from the Cartesian matrix:

```python
import numpy as np

angles = np.radians([90, 210, 330])
corners = np.stack([np.cos(angles), np.sin(angles)], axis=1)


def spring(stiffness, arrows):
    """Force constants of one spring. arrows[i] is the gradient of its length with respect to atom i."""
    gradient = np.zeros((3, 2))
    for atom, vector in arrows.items():
        gradient[atom] = vector
    return stiffness * np.outer(gradient, gradient)


phi = sum(spring(1, {i: corners[i]}) for i in range(3))
for i, j in ((0, 1), (1, 2), (0, 2)):
    bond = (corners[j] - corners[i]) / np.sqrt(3)
    phi += spring(2, {i: -bond, j: bond})

c, s, one, zero = corners[:, 0], corners[:, 1], np.ones(3), np.zeros(3)
columns = [(c, s), (-s, c), (one, zero), (-s, -c), (zero, one), (-c, s)]  # E sorted by partner
U = np.stack([np.stack(p, axis=1).ravel() for p in columns], axis=1) / np.sqrt(3)
blocks = U.T @ phi @ U
print(blocks.round(3) + 0)
print("eigenvalues:", np.linalg.eigvalsh(phi).round(3) + 0)
```

```text
[[7.  0.  0.  0.  0.  0. ]
 [0.  0.  0.  0.  0.  0. ]
 [0.  0.  0.5 0.5 0.  0. ]
 [0.  0.  0.5 3.5 0.  0. ]
 [0.  0.  0.  0.  0.5 0.5]
 [0.  0.  0.  0.  0.5 3.5]]
eigenvalues: [0.    0.419 0.419 3.581 3.581 7.   ]
```

The two $E$ blocks are equal, so their eigenvalues are doubly degenerate. The coupling $K_{\rm s}/2$ mixes translation and vibration. For $K_{\rm s}=0$ it vanishes, and a translation of the whole triangle costs no energy.

The figure separates the change of basis into steps. It shows the matrices of one mirror and of the springs.

![The matrices of a mirror and of the springs of a triangle in four bases](../_static/blocks.svg)

*Upper row: $U^T\Gamma(g)U$ for the mirror through the second atom. Lower row: $U^T\Phi U$. Orange frames mark the blocks.*

1. **Atoms.** Cartesian components of each atom.
2. **Split.** A basis of irreducible subspaces. $\Gamma(g)$ has blocks of size 1, 1, 2 and 2 for every operation. The two copies of $E$ still use different partners, so their blocks in $\Gamma(g)$ differ.
3. **Aligned.** The partners of the second copy are rotated until both blocks of $\Gamma(g)$ are equal. Each $2\times2$ piece of $\Phi$ is now a multiple of the unit matrix, as Schur's lemma requires.
4. **Sorted.** The $E$ vectors are ordered by partner instead of by copy. $\Phi$ has two equal blocks $\phi^{(E)}$.

<div class="lab" data-lab="blocks">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*The same matrices in five bases. The fifth consists of the eigenvectors of $\Phi$.*

**Try it.** Go through the steps for each operation. Then set the springs towards the centre to zero in step 4. The coupling in $\phi^{(E)}$ vanishes.

## How the program finds the basis

For a crystal the basis is constructed numerically. Take a random symmetric matrix $Y$ and average it over the group:

$$
X=\frac1{|G|}\sum_{g\in G}\Gamma(g)\,Y\,\Gamma(g)^T .
$$

$|G|$ is the number of operations in the group $G$. Then $\Gamma(g')X\,\Gamma(g')^T=X$ for every $g'$, because $g'g$ runs over the whole group when $g$ does. So $X$ commutes with all operations and has the form given by Schur's lemma. Because $Y$ is random, eigenvalues of $X$ are equal only when symmetry requires it. Each eigenspace of $X$ is therefore one copy of an irrep. This is step 2 of the figure. `symmetry_adapted_basis` also aligns the copies, and `block_diagonalize` returns the matrices $\phi^{(\alpha)}$. (For a crystal, $Y$ is complex and Hermitian.)

If the **characters** $\chi_\alpha(g)=\mathrm{Tr}\,\rho^{(\alpha)}(g)$ are known, the matrix

$$
P^{(\alpha)}=\frac{\ell_\alpha}{|G|}\sum_{g\in G}\chi_\alpha(g)^*\,\Gamma(g)
$$

projects any displacement onto the part that belongs to irrep $\alpha$. [Chapter 2](2-symmetry.md#example-a-crystal-by-hand) uses it by hand.

## From a supercell to small blocks

In a crystal we first use the translations. They commute with one another, so they have common eigenvectors. These are the waves $u_R=e^{2\pi i\,q\cdot R}\,u_0$. A translation by the lattice vector $L$ moves the displacement of cell $R-L$ to cell $R$:

$$
u_{R-L}=e^{-2\pi i\,q\cdot L}\,u_R .
$$

The eigenvalue is $e^{-2\pi i\,q\cdot L}$. Waves with different $q$ have different eigenvalues for some $L$, so they do not couple. $\Phi$ splits into one block $\Phi(q)$ of size $3n_a$ per wavevector. This is Bloch's theorem.

The waves are complex. The transpose is replaced by the conjugate transpose, $U^\dagger=(U^*)^T$. Orthogonal matrices become **unitary**, $U^\dagger U=\mathbf 1$, and symmetric matrices become **Hermitian**, $\Phi^\dagger=\Phi$, with real eigenvalues. All results above keep their form.

The rotations and mirrors that keep $q$ then split $\Phi(q)$ by irreps.

![A 48 by 48 matrix of force constants in three bases](../_static/two_steps.svg)

*Force constants of rocksalt in a $2\times2\times2$ supercell with 16 atoms. Left: atoms. Middle: waves, eight blocks of size 6. Right: irreps at each wavevector. A darker shade means a larger absolute value.*

In this example no block is larger than $2\times2$. The symmetric $48\times48$ matrix has 1176 independent entries. Symmetry leaves [eleven](2-symmetry.md#example-rocksalt): one at the zone centre $\Gamma$, four at $L$ and six at $X$.

## Eigenvectors and masses

Let index $i$ belong to an atom of mass $m_i$. Newton's equation for a vibration of angular frequency $\omega$ is $\sum_j\Phi_{ij}u_j=\omega^2m_iu_i$. The substitution $u_i=e_i/\sqrt{m_i}$ makes it an ordinary eigenvalue problem:

$$
\mathcal D\,e=\omega^2e,\qquad \mathcal D_{ij}=\frac{\Phi_{ij}}{\sqrt{m_im_j}}.
$$

This is the dynamical matrix of [chapter 1](1-lattice-dynamics.md#harmonic-phonons). It is Hermitian, so its eigenvectors $e$ can be chosen orthonormal. The displacements $u$ are in general not orthogonal. Atoms related by symmetry have equal masses, so $\mathcal D$ also commutes with all $\Gamma(g)$ and has the same blocks as $\Phi$.

Eigenvectors are not unique. If $e$ is a solution, so is $e^{i\theta}e$, and in a degenerate set any orthonormal combination is allowed. To compare two programs, compare the projector $\sum_je_je_j^\dagger$ over a degenerate set.

## More equations than unknowns

Let the column $d$ contain the unknown irreducible derivatives $d_i$, and the column $y$ the calculated force components. There are more forces than unknowns. The forces are linear in the unknowns, $y=Cd$. The matrix $C$, with one row per force and one column per unknown, is the **design matrix**. It depends on the chosen displacements and not on the forces. Because $y$ contains small errors, no $d$ solves all equations exactly. **Least squares** minimizes $\|Cd-y\|^2$. Setting the gradient to zero gives the normal equations

$$
C^TC\,d=C^Ty .
$$

The effect of errors in the forces on $d$ follows from the eigenvalues of $C^TC$. Let $v_i$ be the orthonormal eigenvectors of $C^TC$ and $s_i^2$ its eigenvalues. The numbers $s_i\ge0$ are the **singular values** of $C$. Since $\|Cv_i\|=s_i$, they measure how much force the combination $v_i$ of unknowns produces. An error $\delta y$ changes the solution by

$$
\delta d=\sum_i\frac{\hat y_i^T\,\delta y}{s_i}\,v_i,\qquad \hat y_i=\frac{Cv_i}{s_i}.
$$

* **Rank.** If some $s_i=0$, the combination $v_i$ produces no force and cannot be determined. The number of nonzero singular values is the rank. It must equal the number of unknowns.
* **Condition number.** If $s_i$ is small, errors along the unit vector $\hat y_i$ are multiplied by $1/s_i$. The ratio $s_{\max}/s_{\min}$ bounds the amplification of *relative* errors.

![A good and a poor design matrix map the unit circle to ellipses](../_static/ellipse.svg)

*All vectors $d$ of length one (orange) and their images $Cd$ (blue) for the two matrices below. The half axes of the ellipse are the singular values.*

```python
unknown = np.array([2.0, 1.0])
error = np.array([0.01, -0.01])
for name, C in {"good": np.array([[1, 1], [1, -1]]), "poor": np.array([[1, 1], [1, 0.9]])}.items():
    singular = np.linalg.svd(C, compute_uv=False)
    fitted = np.linalg.lstsq(C, C @ unknown + error)[0]
    print(name, "singular values", singular.round(3), "fitted", fitted.round(3))
```

```text
good singular values [1.414 1.414] fitted [2.   1.01]
poor singular values [1.951 0.051] fitted [1.81 1.2 ]
```

The exact solution is $(2,1)$. The same errors change it by $0.01$ in the first case and by $0.2$ in the second. The singular values are known before any force is calculated. [Chapter 3](3-measurement.md) uses them to choose the displacements.

## Summary

* In a basis of displacement patterns $p_i$, the force constants are $\Phi'_{ij}=p_i^T\Phi\,p_j$.
* $\Phi$ commutes with every symmetry operation. Patterns that belong to different irreps or different partners do not couple.
* An irrep of dimension $\ell_\alpha$ and multiplicity $m_\alpha$ leaves one $m_\alpha\times m_\alpha$ block, repeated $\ell_\alpha$ times.
* Translations give one block per wavevector. The operations that keep $q$ split it further.
* The singular values of the design matrix show whether the displacements determine all unknowns, and how accurately.

## Exercises

1. Three equal masses on a ring are joined by springs of force constant 1, so $\Phi=\begin{pmatrix}2&-1&-1\\-1&2&-1\\-1&-1&2\end{pmatrix}$. The rotation moves mass 1 to 2, 2 to 3 and 3 to 1. Use its eigenvectors to find the eigenvalues of $\Phi$.
2. An irrep of dimension 3 occurs twice, and its block is real. How large is its part of $\Phi'$? How many independent numbers and how many different eigenvalues does it have?
3. In step 3 of the triangle, exchange the two partners of the second $E$ copy only. Is $\Gamma(g)$ still block diagonal? Is each $2\times2$ piece of $\Phi'$ still a multiple of the unit matrix?
4. A design matrix has the singular values 3, 2 and 0. The fit reproduces all forces exactly. What do you conclude?

<details>
<summary>Solutions</summary>

**1.** The rotation satisfies $\Gamma(g)^3=\mathbf 1$, so its eigenvalues are $1$, $\zeta$ and $\zeta^2$ with $\zeta=e^{2\pi i/3}$. Its eigenvectors are $(1,1,1)$, $(1,\zeta,\zeta^2)$ and $(1,\zeta^2,\zeta)$, divided by $\sqrt3$. The eigenvalues of $\Gamma(g)$ are different, so $\Phi$ is diagonal in this basis. The first row of $\Phi$ gives its eigenvalues: $2-1-1=0$, $2-\zeta-\zeta^2=3$ and $2-\zeta^2-\zeta=3$.

**2.** The part is $6\times6$. The block $\phi$ is a symmetric $2\times2$ matrix with three independent numbers. It has two eigenvalues, each of which occurs three times.

**3.** $\Gamma(g)$ stays block diagonal, because the exchange happens inside one block. The two blocks are no longer equal. The coupling of the copies becomes $\phi_{12}\begin{pmatrix}0&1\\1&0\end{pmatrix}$, which is not a multiple of the unit matrix.

**4.** The rank is 2, but there are three unknowns. The combination $v_3$ produces no force, so the exact fit says nothing about it. Add a displacement that makes the third singular value large.

</details>
