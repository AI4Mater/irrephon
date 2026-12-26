# 2. Symmetry

Force constants have many components, but few are independent. This chapter explains how the space group selects them. The independent real numbers that remain are the **irreducible derivatives**, and they are what the package fits.

## What an operation does to a displacement

A **space-group operation** $g=\{W|w\}$ maps a fractional position $x$ to $Wx+w$ and leaves the crystal unchanged. $W$ is an integer matrix, the rotation or reflection in lattice coordinates. Its Cartesian form is $\mathsf R=AWA^{-1}$. The operation carries each atom onto an equivalent one,

$$
Wx_\kappa+w=x_{g\kappa}+L_\kappa ,
$$

where the integer vector $L_\kappa$ records the cell in which the image lands.

Acting on a displacement wave, $g$ rotates the vectors, permutes the atoms and changes the wavevector to $gq=W^{-T}q$. For an operation that ends at the wavevector $q$, the matrix that does this is

$$
\Gamma_q(g)_{g\kappa,\kappa}=e^{-2\pi i\,q\cdot L_\kappa}\;\mathsf R ,
$$

with zeros in all other atom blocks. It is called the **mechanical representation**. The energy does not change under $g$, which relates the force constants at two wavevectors,

$$
\Phi(gq)=\Gamma_{gq}(g)\,\Phi(q)\,\Gamma_{gq}(g)^\dagger .
$$

The function `mechanical_matrix` returns $\Gamma$ with an additional factor $e^{2\pi i\,q\cdot w}$, the usual convention for tables of irreps. This factor is common to all atoms and cancels here.

```python
import numpy as np
from irrephon import HarmonicModel, symmetry_report
from irrephon.dynamical import central_force_model
from irrephon.mechanical import mechanical_matrix
from irrephon.structure import diamond
from irrephon.symmetry import space_group_operations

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

## Star and little group

The images $gq$ form the **star** of $q$. Only one member has to be measured, since the equation above gives the others. One representative of every star makes up the irreducible Brillouin zone.

The operations with $gq=q+G$ form the **little group** of $q$. For them the relation restricts a single matrix,

$$
\Gamma_q(g)\,\Phi(q)=\Phi(q)\,\Gamma_q(g).
$$

A matrix that commutes with a whole group has a simple structure. Irreducible representations describe it.

## Irreducible representations

A **representation** assigns a matrix to each operation so that products of operations give products of matrices. If one change of basis turns all the matrices into the same block-diagonal form, the representation is reducible. The smallest possible blocks are **irreducible representations**, or irreps. The basis vectors of one block transform only among themselves. We call them **partners**, and their number is the dimension $d_\alpha$ of the irrep.

The mechanical representation contains irrep $\alpha$ a number of times $m_\alpha$, its **multiplicity**,

$$
\Gamma_q\cong\bigoplus_\alpha m_\alpha\,\alpha,\qquad
m_\alpha=\frac1{|G_q|}\sum_{g\in G_q}\chi_\alpha(g)^*\,\mathrm{Tr}\,\Gamma_q(g),\qquad
\sum_\alpha m_\alpha d_\alpha=3n_a .
$$

The **character** $\chi_\alpha(g)$ is the trace of the irrep matrix, and $|G_q|$ is the number of operations in the little group. The operator $\frac{d_\alpha}{|G_q|}\sum_g\chi_\alpha(g)^*\Gamma_q(g)$ projects any displacement onto the copies of $\alpha$.

Now use **Schur's lemma**. A matrix that commutes with the group cannot couple different irreps or different partners, and it acts equally on all partners. In a symmetry-adapted basis the force-constant matrix is therefore block diagonal,

$$
\Phi(q)\cong\bigoplus_\alpha \phi^{(\alpha)}\otimes \mathbf 1_{d_\alpha},
$$

with one Hermitian $m_\alpha\times m_\alpha$ block $\phi^{(\alpha)}$ per irrep. Three facts follow.

* Every phonon belongs to an irrep and is at least $d_\alpha$-fold degenerate.
* If $m_\alpha=1$, symmetry alone fixes the displacement pattern.
* The entries of the blocks are all that remains to be determined. They are the second-order irreducible derivatives.

A complex Hermitian block has $m_\alpha^2$ real parameters. **Time reversal** maps $q$ to $-q$ and conjugates amplitudes. When combined with a spatial operation that returns $-q$ to $q$, it can make the block real and symmetric, with $m_\alpha(m_\alpha+1)/2$ parameters. It can also join two irreps into one degenerate set. The code handles these cases.

### Example: rocksalt

`symmetry_report` lists each irrep as (label, dimension, multiplicity). The labels are serial numbers, not Mulliken symbols.

```python
from irrephon import Crystal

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

* **Γ.** The six displacements form two copies of a three-dimensional irrep ($T_{1u}$). One combination is the uniform translation, which costs no energy. One derivative remains, the optical force constant.
* **L.** Four different irreps occur once each, so there are four derivatives. The two atoms do not mix, and symmetry fixes every displacement pattern.
* **X.** Two irreps occur twice, once for each atom. Each block is real, symmetric and 2×2, with three parameters. Together they give six.

A 2×2×2 mesh of rocksalt therefore needs $1+4+6=11$ numbers at second order. The three matrices at Γ, L and X have 108 entries.

## Any order

At order $N$ the operation acts on every leg of the tensor $D$ at once,

$$
D_{gq_1\cdots gq_N}=\big[\Gamma_{gq_1}(g)^*\otimes\cdots\otimes\Gamma_{gq_N}(g)^*\big]\,D_{q_1\cdots q_N}.
$$

The extra factor $e^{2\pi iq\cdot w}$ mentioned above must be left out in this formula. In an Umklapp tuple the wavevectors add up to a nonzero integer vector, and the factors of the legs would not cancel for a fractional $w$.

Four kinds of operation relate or restrict the tensors:

1. space-group operations,
2. permutations of the legs,
3. time reversal, $D_{-q_1\cdots-q_N}=D_{q_1\cdots q_N}^*$,
4. uniform translations, which remove the acoustic displacements from every leg at Γ.

Wavevector tuples connected by the first three form an **orbit**, and one representative of each orbit is enough. The operations that return the representative to itself form its **stabilizer** $H$. Averaging over the stabilizer is a projection onto the invariant tensors. Its trace over the real numbers is the number of independent parameters,

$$
n_{\rm ID}=\frac1{|H|}\sum_{h\in H}\mathrm{Tr}_{\mathbb R}\,h .
$$

In the language of irreps, decompose the product of the irreps on the legs. Each appearance of the identity irrep gives one irreducible derivative. If legs share a wavevector, only their *symmetric* product counts, because the order of differentiation does not matter. For example, $[T_{1u}\otimes T_{1u}]=A_{1g}\oplus E_g\oplus T_{2g}$ contains the identity $A_{1g}$ once. This is the single derivative found at Γ above.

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

### Choice of coordinates

The invariant tensors of an orbit form a real vector space. In a basis $\Theta_i$ of it,

$$
D_{q_1\cdots q_N}=\sum_i d_i\,\Theta_i .
$$

The real numbers $d_i$ are the coefficients that the package fits. `OrderMesh` uses an orthonormal basis that is convenient for computing but otherwise arbitrary. A single coefficient has no physical meaning by itself, while the tensor built from all of them does. To print values that can be compared with a paper, name the partners and use [`SymmetryCoordinates`](../IRREDUCIBLE.md). Signs and rotations of the partners are still a convention that both sides have to share.

## Nonsymmorphic groups

A space group is **symmorphic** if, for some choice of origin, every translation $w$ is a lattice vector. In a nonsymmorphic group some operations contain a fractional translation that no choice of origin removes, as in a screw axis or a glide plane. Diamond is an example.

Combining two operations $g$ and $h$ of a nonsymmorphic group can give the listed operation $gh$ plus a lattice translation $T$. This translation multiplies a wave at $q$ by $e^{-2\pi iq\cdot T}$, so

$$
\Gamma_q(g)\,\Gamma_q(h)=e^{-2\pi iq\cdot T(g,h)}\,\Gamma_q(gh) .
$$

This holds for $\Gamma_q$ as defined above, which `mechanical_matrix` returns with `translation_phase="cell"`. Its default includes the factor $e^{2\pi i\,q\cdot w}$, and the phase is then $e^{2\pi i\,(q-W_g^{\mathsf T}q)\cdot w_h}$.

A representation up to phases is called **projective**. On the zone boundary the phases can rule out all ordinary irreps. The commutation relation, Schur's lemma and the counting still hold, provided that the atom-dependent vectors $L_\kappa$ are kept on every leg. The package decomposes the matrices $\Gamma_q(g)$ directly and needs no tables of irreps, so both kinds of group follow the same path.

At X in diamond all irreps are two-dimensional and every branch is doubly degenerate. In a symmorphic crystal with the same point group, X has one-dimensional irreps as well, as in the rocksalt example.

```python
report = symmetry_report(crystal, [0.5, 0.5, 0])
print([(d, m) for _, d, m in report["irreps"]], report["n_irreducible_derivatives"])
print(model.frequencies([0.5, 0.5, 0]).round(3))
```

```text
[(2, 1), (2, 1), (2, 1)] 3
[25.517 25.517 32.943 32.943 38.978 38.978]
```

## Requirements on the mesh

The mesh must map onto itself under the space group. An equal multiple of the three primitive vectors always qualifies. For other shapes the code checks and raises an error. The symmetry that is found depends on the tolerance `symprec` in Å. Coordinates rounded to a few decimals can hide symmetry, and the mesh classes warn when a ten times larger tolerance finds more operations.
