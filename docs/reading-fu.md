# Reading Fu's paper and thesis

The method of this package comes from two sources:

* **PRB**: L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303), with its supplement,
* **the thesis**: L. Fu, [PhD dissertation, Columbia University](https://doi.org/10.7916/d8-wkbr-m336).

Both are precise and compact, and most readers find them hard. They define dozens of symbols, treat every order at once, and state many results without an example. This page is a companion. Read [chapters 0 to 3](theory/index.md) first, then keep this page open next to the paper.

## A reading plan

1. **PRB Sec. I B and I D**, for the motivation. Skip the rest of the introduction at first.
2. **PRB Sec. II A–D** together with the [graphene example](#graphene-step-by-step) below. The example is the key to the notation.
3. **PRB Table I and Eq. (24)**. If you can explain each term of Eq. (24), you understand Sec. II.
4. **PRB Sec. III C–E**: finite differences, LID and BID. Look at Fig. 4 for the error tails.
5. **PRB Sec. III B and III F**: smallest supercells and HS-BID.
6. **PRB Sec. II H and IV B**: interpolation and strain. Leave Fig. 2 and Eqs. (27)–(29) for a second reading.
7. **Thesis chapter 5**, for linewidths, shifts and conductivity, which the paper does not contain. Then chapter 7 for materials.

Thesis chapters 2 to 4 cover the same ground as PRB Secs. II and III, often with the same words. Where one is unclear, look at the other.

## The central ideas in plain words

| Fu writes | In plain words |
|---|---|
| Finite translation group (FTG) | The crystal in a supercell with periodic boundaries, and the wavevectors that fit in it |
| Identity representation of the translation group | A product of waves whose wavevectors add up to a reciprocal lattice vector |
| Space group irreducible derivatives | The independent numbers that symmetry leaves in the Taylor series of the energy |
| Perturbative derivatives $PD_\eta$ | What the electronic code returns without finite differences. $PD_1$ means forces |
| Measurement | One set of directions, computed at several amplitudes and extrapolated to zero amplitude |
| Quadratic error tail | The straight line that central differences follow against $\Delta^2$ |
| Chain rule matrix $\hat C$ | The design matrix, from irreducible derivatives to forces |
| Bundled basis | Irregular displacement patterns that excite many modes together |
| Minimum supercell multiplicity (MSM) | The number of cells in the smallest supercell that holds a set of waves |
| Repacking into the Wigner–Seitz cell | Assigning each folded spring to the closest copy of the atom |
| Identity strain | The same relative stretch in all directions |

## Dictionary of symbols

Fu marks matrices with a hat, sets with a tilde and ordered tuples with calligraphic letters. Vectors are *rows* and stand to the left of a matrix. This manual uses columns, so its matrices are the transposes of Fu's.

| Fu | Meaning | This manual |
|---|---|---|
| $\hat a$, $\hat b$ | Real and reciprocal lattice vectors, in rows | $A^T$, $2\pi A^{-1}$ |
| $\mathbf A_i$ | Cartesian position of basis atom $i$ | $Ax_\kappa$ |
| $d$ (a number) | Dimension of the crystal | 3, or 2 for a sheet |
| $n_a$, $n_p$ | Atoms per cell, displacement directions per atom | $n_a$, 3 |
| $\mathbf t$ | Lattice translation in lattice coordinates | $R$ |
| $\mathbf q$ | Wavevector in lattice coordinates | $q$ |
| $\hat S_{BZ}$ | Supercell matrix | $S^T$ |
| $\tilde t_{BZ}$, $\tilde q_{BZ}$ | Cells and wavevectors of the supercell | cells, mesh |
| $\tilde q_{IBZ}$ | One wavevector per star | irreducible wavevectors |
| $n_q$ | Number of cells in the supercell | $n$ |
| $\tilde G$, $h$ | Point group and its order | the matrices $W$ |
| $\tilde G_q$ | Little group | $G_q$ |
| $\tilde s_q$ | Star of $q$ | star |
| $\mathcal N$ | Order of the derivative | $N$ |
| $\mathcal Q$ | *Ordered* tuple $(q_1,\ldots,q_N)$ | tuple |
| $Q$ | *Unordered* collection $[q_1,\ldots,q_N]$, a multiset | sorted tuple |
| $\tilde S_Q$ | All $Q$ related by symmetry | orbit |
| $\mathcal T$ | Tuple of cells $(0,t_1,\ldots,t_{N-1})$ | $(0,R_2,\ldots,R_N)$ |
| $u_t^{(b,\beta)}$ | Displacement of atom $b$ along $\beta$ | $u_{R\kappa\alpha}$ |
| $u_q^{(\alpha,a)}$ | Amplitude of partner $a$ of irrep $\alpha$ at $q$ | symmetry-adapted amplitude |
| $\mathcal U_q$ | List of the irreps at $q$ | output of `symmetry_report` |
| $\Phi$ | Force tensor in real space | $\Phi$, force constants |
| $D_{\mathcal Q}$ | Dynamical tensor | $D_{q_1\cdots q_N}$ |
| ${}^jd_Q^{\alpha}$ | Irreducible derivative, copy $j$ | $d_i$ |
| $\theta$ | Clebsch–Gordan coefficients | elements of $\Theta_i$ |
| $n_{ir}$ | Number of irreducible derivatives | `model.count` |
| $\Delta$ | Displacement amplitude | $h$ |
| $\eta$ | Order of the derivative that the code supplies | `derivative` |

Three pairs are easily confused.

* **$D$ and $d$.** $D$ depends on the partners $a_i$ of the irreps, $d$ does not. A few $d$ generate all $D$ through $D=\sum_j\theta_jd_j$, Eq. (22). In the triangle of [chapter 2](theory/2-symmetry.md#cubic-terms), $d_3$ is one number, and the derivatives with respect to $xxy$ and $yyy$ are $d_3$ and $-d_3$.
* **$\mathcal Q$ and $Q$.** Round brackets keep the order, square brackets do not.
* **$\alpha$** labels an irrep in most of the text, and a direction or a list of irreps in some equations.

## Graphene step by step

The paper spreads one example over many pages: graphene in the supercell $\hat S_K$ with three primitive cells. Here it is in one piece.

**The supercell, Eqs. (5)–(12).** The matrix $\hat S_K=\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$ has the determinant 3. Three wavevectors fit in it: $\Gamma=(0,0)$, $K=(\frac23,\frac13)$ and $\bar K=(\frac13,\frac23)$. $K$ and $\bar K$ are opposite to each other.

**Stars.** Graphene has the point group $D_{6h}$. Some of its operations exchange $K$ and $\bar K$, so these two form a star. $\Gamma$ is alone.

**Triples of wavevectors, Eqs. (13)–(17).** For cubic terms choose $q_1$ and $q_2$ freely, and $q_3$ follows from momentum conservation. That gives $3\times3=9$ ordered triples. Without regard to order only four are left: $[\Gamma,\Gamma,\Gamma]$, $[\Gamma,\bar K,K]$, $[K,K,K]$ and $[\bar K,\bar K,\bar K]$. The triple $[K,K,K]$ is allowed because $3\cdot(\frac23,\frac13)=(2,1)$ is a vector of integers. The last two are related by symmetry. *Three* cases remain.

**Patterns.** At $\Gamma$ the displacements are the translations, the in-plane optical pair $E_{2g}$ and the out-of-plane optical mode $B_{2g}$. At $K$ they are $A_1'$, $A_2'$ and the pairs $E'$ and $E''$. No irrep occurs twice, apart from the translations. Each therefore gives one harmonic derivative, six in total: the first six entries of Table I.

**Products, Eqs. (20)–(24).** For each of the three cases, count the invariant products of the patterns. The package does this for in-plane and out-of-plane motion together:

```python
import numpy as np
from irrephon import Crystal, OrderMesh

x, y = 2.44994 * np.sqrt(3) / 2, 2.44994 / 2
graphene = Crystal(
    lattice=np.array([[x, x, 0], [y, -y, 0], [0, 0, 15]]),
    species=["C", "C"],
    frac=[[1 / 3, 1 / 3, 0.5], [2 / 3, 2 / 3, 0.5]],
    masses=[12.011, 12.011],
)
S_K = np.array([[2, -1, 0], [-1, 2, 0], [0, 0, 1]])
print("harmonic:", OrderMesh(graphene, S_K, 2).count)

names = {(0, 0): "Γ", (2, 1): "K", (1, 2): "K̄"}
cubic = OrderMesh(graphene, S_K, 3)
for orbit in cubic.orbits:
    thirds = (3 * cubic.points[list(orbit.indices)]).round().astype(int)
    label = [names[a, b] for a, b, _ in thirds]
    print(label, orbit.count, "from", orbit.multiplicity, "ordered triples")
print("cubic:", cubic.count)
```

```text
harmonic: 6
['Γ', 'Γ', 'Γ'] 1 from 1 ordered triples
['Γ', 'K̄', 'K'] 5 from 6 ordered triples
['K̄', 'K̄', 'K̄'] 6 from 2 ordered triples
cubic: 12
```

The multiplicities add up to nine, the number of ordered triples. The package picks $\bar K$ instead of K as the representative of the last case, which makes no difference.

**The energy, Eq. (24).** The eight in-plane derivatives multiply eight polynomials. The first line of the equation,

$$
\tfrac16\,d^{E_2E_2E_2}_{\Gamma\Gamma\Gamma}\,\big(3\,u^{E^0}u^{E^0}u^{E^1}-u^{E^1}u^{E^1}u^{E^1}\big),
$$

is the form $3x^2y-y^3$ of the triangle. The other lines contain waves at $K$ and $\bar K$. The abbreviation "c.c." adds the complex conjugate, which exchanges $K$ and $\bar K$ and makes the energy real.

**In-plane count.** Of the twelve cubic derivatives, eight contain in-plane patterns only. The remaining four contain two out-of-plane patterns: the reflection in the plane of the sheet forbids products with one or three of them.

## Places where readers get stuck

**Symmetric direct products of stars (Sec. II E).** Some operations exchange $K$ and $\bar K$. To represent all those operations, include both sets of patterns and count invariant products in the combined space. An individual product can contain $K$ three times. The corresponding $\bar K$ product then enters the real energy as its complex conjugate. Averaging over the operations that keep a triple of wavevectors gives the same count. The second way is the one in [chapter 2](theory/2-symmetry.md#any-order) and in the package.

**The Smith normal form (Sec. III B).** Eqs. (31)–(36) solve a simple problem: find the smallest cell in which all given waves repeat. For one wave the answer is the common denominator of its components. The matrices are needed for several waves. Appendix C of the paper works out an example.

**Avoiding the full supercell (Eq. 37).** For a mesh $n\times n\times n$ phonons need at most $n$ cells and cubic terms at most $n^2$, not $n^3$. This is the reason for HS-BID.

**Real and complex amplitudes (Eq. 41).** Atoms move by real amounts, while $u_q$ is complex. The cosine and sine combinations $u_{q^c}$ and $u_{q^s}$ are real waves that can be frozen into a supercell. A real wave contains both $q$ and $-q$. This is why LID sometimes measures several derivatives at once.

**One measurement for 33 derivatives.** For rocksalt with $\hat S_{BZ}=2\hat 1$ the paper states that a single measurement determines all 33 cubic derivatives. A supercell with 16 atoms returns 45 independent force components, more than 33. [Chapter 3](theory/3-measurement.md#designs) reproduces the numbers.

**Why the acoustic sum rule needs no enforcement (Sec. II F).** The uniform translations at $\Gamma$ are left out of the list of patterns. No derivative with respect to them ever appears.

**Data points and lines (Fig. 3).** The points are measured, and the lines are interpolated. Points of a small supercell are reliable, but its lines may be far off. Compare the [figure in chapter 4](theory/4-interpolation-strain.md#from-the-mesh-to-real-space).

## Conventions and known differences

* **Transposed matrices.** Transpose a nonsymmetric $\hat S$ from the paper before you use it in the package.
* **Sign of the phase.** Eqs. (9) and (10) define $u_t=\sum_qu_qe^{2\pi it\cdot q}$. With the chain rule this gives $D=\sum\Phi\,e^{+2\pi iq\cdot t}$, which the package uses. Eqs. (26) and (30) are printed with the opposite signs. This amounts to exchanging $q$ and $-q$. Frequencies do not change, but complex tensors are conjugated.
* **Signs of partners.** Signs of irreducible derivatives depend on the choice of partners. The paper does not print all signs of its coupling coefficients. See [named derivatives](IRREDUCIBLE.md).
* **Formulas in thesis chapter 5.** Eq. (5.5) is printed with $2n-1$ and Eq. (5.7) with $\tau=1/\Gamma$. The package uses $2n+1$ and $\tau=1/(4\pi\Gamma)$ for its definition of $\Gamma$, for the reasons given in [linewidths and shifts](SELF_ENERGY.md) and [transport](TRANSPORT.md#quantities-and-units).
* **Symmorphic groups.** Graphene, rocksalt and cubic $\mathrm{ZrO_2}$, the three materials of the paper, have symmorphic groups. The package also handles [nonsymmorphic ones](theory/2-symmetry.md#nonsymmorphic-groups).

The [coverage table](FU_COVERAGE.md) lists every figure and table of both works and how far the package reproduces it.
