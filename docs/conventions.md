# Conventions

Two correct phonon programs can print different matrices for the same crystal. The usual reasons are exchanged rows and columns, or a different definition of the phase. This page lists the conventions of irrephon.

**In short.** Lattice vectors are columns. Wavevectors are fractions of the reciprocal vectors, without $2\pi$. The phase of a wave belongs to the cell, not to the atom.

## Cells and positions

| Quantity | Convention | In the code |
|---|---|---|
| Lattice $A$ | Primitive vectors in **columns**, in $\mathrm{Å}$ | `crystal.lattice` |
| Atomic positions $x_\kappa$ | Fractions of the primitive vectors, one atom per row | `crystal.frac` |
| Cartesian position | $A(R+x_\kappa)$ with an integer vector $R$ | `crystal.cartesian` for $R=0$ |
| Supercell $S$ | Integer matrix. The columns of $AS$ are the supercell vectors | `mesh`, `supercell` |
| Symmetry operation | $x\to Wx+w$ on fractional positions | `op.rotation`, `op.translation` |

Always use the **primitive** cell. The conventional cell of rocksalt contains four primitive cells, so each of its wavevectors combines the branches of four wavevectors of the primitive cell.

Rows and columns are the most common source of errors. Fu, phonopy's Python interface, spgrep and VASP files list lattice vectors in rows. Transpose the lattice when you exchange it with them. `Crystal.from_poscar` does this for you.

## Wavevectors and phases

A wavevector $q$ has three components, the fractions of the reciprocal vectors. The Cartesian wavevector is $k=2\pi A^{-T}q$. A wave takes the form

$$
u_{R\kappa}=u_\kappa\,e^{2\pi i\,q\cdot R},\qquad
\Phi(q)=\sum_R\Phi_{0,R}\,e^{2\pi i\,q\cdot R} .
$$

* **Place of the phase.** Only the cell index $R$ enters. All atoms of one cell share the phase. Then $\Phi(q)$ and $\Phi(q+G)$ are the same matrix for a reciprocal lattice vector $G$. Phonopy uses the position $R+x_\kappa$ instead. The [conversion](theory/1-lattice-dynamics.md#comparing-eigenvectors-with-phonopy) multiplies each atom by a phase. The frequencies do not change.
* **Sign of the phase.** The opposite sign exchanges $q$ and $-q$ and conjugates all matrices. The frequencies are again the same.
* **Lattice translation.** A translation of the wave by the lattice vector $L$ multiplies it by $e^{-2\pi i\,q\cdot L}$.
* **Points with fractions.** Write $\frac13$ as `1/3` and not as `0.333`. A rounded point has fewer symmetries, and the package warns about it.

## Order of the entries

The $3n_a$ components of a displacement run over the axes first and then over the atoms: $x,y,z$ of atom 0, then $x,y,z$ of atom 1, and so on. Atoms count from zero. The axes are Cartesian, not the lattice directions.

A displacement of a supercell has the shape `(cells, atoms, 3)`. The cells follow `cells_in_supercell(S)`.

This example uses these rules:

```python
import numpy as np
from irrephon import Crystal, HarmonicModel
from irrephon.harmonic.dynamical import central_force_model

a1, a2, a3 = [3.0, 0, 0], [-1.5, 2.6, 0], [0, 0, 5.0]
crystal = Crystal(np.column_stack([a1, a2, a3]), ["B", "N"], [[0, 0, 0], [1 / 3, 2 / 3, 0]], [10.81, 14.007])
print(crystal.cartesian.round(3))  # one atom per row

model = HarmonicModel(crystal, central_force_model(crystal, 1.74, 20.0))
phi = model.force_constants([0.2, 0.1, 0])
print(phi.shape, "xx entry between B and N:", phi[3 * 0 + 0, 3 * 1 + 0].round(3))
print("same matrix at q + G:", np.allclose(phi, model.force_constants([1.2, 0.1, -1])))
```

```text
[[0.    0.    0.   ]
 [0.    1.733 0.   ]]
(6, 6) xx entry between B and N: (-7.497+23.074j)
same matrix at q + G: True
```

## Units and signs

Units are listed in the [glossary](glossary.md#units). Four points deserve attention:

* Frequencies are cyclic, $f=\omega/2\pi$, in $\mathrm{THz}$.
* A **negative frequency** stands for $\omega^2<0$. The mode is unstable, and the number is $-\sqrt{\lvert\omega^2\rvert}/2\pi$.
* $\Phi$ contains no masses. In the dynamical matrix $\mathcal D$ each entry is divided by $\sqrt{m_\kappa m_{\kappa'}}$.
* Force constants are derivatives of the energy. The force has the opposite sign, $F=-\Phi u$.

## Arbitrary choices

Some results can differ between two correct programs, or between two versions of the same one. Compare the quantities in the right column instead.

| Arbitrary | Independent of the choice |
|---|---|
| Names and order of irreps (`Λ1`, `Λ2`, …) | Dimension, number of copies and [characters](theory/nonsymmorphic.md#example-rutile) |
| Phase or sign of an eigenvector | The projector $e\,e^\dagger$ |
| Eigenvectors inside a degenerate set | The projector on the whole set, $\sum_j e_j e_j^\dagger$ |
| Partners of a degenerate irrep, and with them the signs of some cubic derivatives | [Named coordinates](IRREDUCIBLE.md) |
| Global phase of the matrix $\Gamma_q(g)$ | $\Gamma_q(g)\,\Phi(q)\,\Gamma_q(g)^\dagger$ |

The [phonopy recipe](recipes.md#start-from-a-phonopy-calculation) shows how to compare matrices with another program.

**Two kinds of characters.** An operation $\{W|w\}$ can contain a fraction $w$ of a lattice vector, and the package offers its character with and without the phase of this fraction:

* `symmetry_report(...)["characters"]` belongs to the operation $\{W|w\}$ itself. Use it to compare with other programs.
* `phonon_spectrum(...)[i].derivatives[j].character` belongs to the matrices $\Gamma_q(g)$ of the theory chapters and is $e^{2\pi i\,q\cdot w}$ times the other one.

The two agree at $\Gamma$ and for operations without a fraction.
