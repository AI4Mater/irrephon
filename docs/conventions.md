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

## Standard cell

irrephon calculates in the primitive cell that you provide, with its lattice vectors and Cartesian axes. The names of irreps and the standard path work with every primitive cell.

If you start from a conventional cell or a supercell, or want the usual coordinates of the special points, convert the crystal to the primitive cell of [seekpath](https://seekpath.readthedocs.io). Call `crystal.standardized()`, or read the file with `Crystal.from_poscar("POSCAR", standardize=True)`. `standard_cells(crystal)` also returns the conventional cell of spglib.

* **Convert first.** The conversion can rotate the crystal and reorder its lattice vectors. Convert before you calculate forces, Born charges or a dielectric tensor, and look at `crystal.lattice` before you choose a mesh such as $6\times6\times1$.
* **Precision.** Lattice and positions get the exact symmetry of the space group. If the file has only a few digits, increase the tolerance, for example `symprec=1e-3`.

## Names of irreps

Irreps have the names of Cracknell, Davies, Miller and Love (CDML), at $\Gamma$ as at every other wavevector. The Bilbao Crystallographic Server and the ISOTROPY programs use the same system.

| Text in irrephon | Symbol | Meaning |
|---|---|---|
| `GM4-` | $\Gamma_4^-$ | Fourth odd irrep at $\Gamma$ |
| `X3` | $X_3$ | Third irrep at $X$, in a group where inversion does not divide the irreps |
| `DT5`, `LD3`, `SM1` | $\Delta_5$, $\Lambda_3$, $\Sigma_1$ | Irreps on the lines $\Delta$, $\Lambda$ and $\Sigma$ |
| `1X3` | | Second copy of `X3`, in [named derivatives](IRREDUCIBLE.md) only |

`latex_symbol` turns the text into the symbol. The option `labels` of `symmetry_report`, `phonon_spectrum` and `band_structure` selects another system:

* `labels="Mulliken"` writes `T1u` for `GM4-` in a cubic crystal. Other wavevectors keep their CDML names.
* `labels="BC"` gives the names in the book of C. J. Bradley and A. P. Cracknell, *The Mathematical Theory of Symmetry in Solids*.
* `labels="Kovalev"` gives the names in the tables of O. V. Kovalev, *Representations of the Crystallographic Space Groups*.

**Bradley and Cracknell.** This system often has the same letters as CDML and another order of the numbers. Diamond has an example at $X$: the optical mode $X_3$ of CDML is $X_2$ in the book. Some letters differ too. The point $M$ of a body-centred tetragonal crystal becomes $Z$, and `band_structure` then writes `Z` at this corner of the standard path.

The book also divides some lines at the boundary of the Brillouin zone. In a face-centred cubic crystal the CDML line $\Sigma$ runs from $\Gamma$ through $K$ to $X$. In the book it ends at $K$, and the part on the boundary, from $U$ to $X$, is the line $S$. irrephon finds the part from the shape of your cell. Planes and general points have no name in the book. Their irreps are written `UN1` or `GP1`.

The table of these names comes from the supplement of G.-B. Liu, M. Chu, Z. Zhang, Z.-M. Yu and Y. Yao, [Comput. Phys. Commun. **265**, 107993 (2021)](https://doi.org/10.1016/j.cpc.2021.107993), which covers all wavevectors of the 230 groups. The names depend on how the axes and origin of the book are placed in the standard cell, and this paper and the ISOTROPY programs choose them differently in some groups. Monoclinic groups have such a case, where the letters $B$ and $Y$ change places. Please cite the paper if you publish these names.

**Kovalev.** These tables number the wavevectors and then the irreps at each of them. The name `k11t10`, or $k_{11}\tau_{10}$, stands for the tenth irrep of the wavevector $k_{11}$, which is $\Gamma$ in a face-centred cubic crystal. Some points appear twice under two numbers, and irrephon uses the lower one. Kovalev also orders the axes of 14 space groups in two ways. The names refer to those of the International Tables. The line from $(\tfrac12,0,0)$ to $(\tfrac12,\tfrac12,0)$ is missing for the groups 195, 198, 200, 201 and 205, so its irreps are written `#1`, `#2`, …

The table comes from ISO-KOV by H. T. Stokes and B. J. Campbell, part of the ISOTROPY Software Suite, [iso.byu.edu](https://iso.byu.edu). Please cite it if you publish these names.

**Setting.** The letters and numbers refer to the standard conventional cell of the space group. irrephon takes this cell from spglib and transforms your crystal itself, so you can use any primitive cell. `standard_setting(crystal)` shows the transformation. Some space groups have two origins in the International Tables. The names then refer to the second one, which lies on an inversion centre.

**Choice of the origin.** The standard cell can fit a crystal in more than one way, and the names can depend on the choice. In $\mathrm{NaCl}$ either ion may sit at the origin. At $L$ the acoustic and optical modes exchange their parity between the two choices: the longitudinal motion of $\mathrm{Cl}$ is $L_1^+$ with $\mathrm{Na}$ at the origin and $L_2^-$ with $\mathrm{Cl}$ at the origin. State the origin when you publish such names. The entry `origin` of `standard_setting` contains it.

**Signs of the phase.** In the tables a lattice translation $t$ has the character $e^{2\pi i\,k\cdot t}$, and in irrephon a wave $e^{2\pi i\,q\cdot r}$ has $e^{-2\pi i\,q\cdot t}$. irrephon therefore compares the complex conjugate of its characters with the table at $k=q$. The choice matters only for complex irreps, for example along a screw axis.

**Serial numbers.** Irreps are numbered `#1`, `#2`, … where no name applies. This happens if the cell is not primitive, and at $\Gamma$ with a `q_direction` in a polar crystal, where the electric field lowers the symmetry.

The characters come from the ISO-IR tables of H. T. Stokes and B. J. Campbell, [iso.byu.edu](https://iso.byu.edu/irtables.php). Please cite H. T. Stokes, B. J. Campbell and R. Cordes, [Acta Cryst. A **69**, 388 (2013)](https://doi.org/10.1107/S0108767313007538) if you publish the names.

## Standard path

`band_path(crystal)` returns the path of [seekpath](https://seekpath.readthedocs.io) through the Brillouin zone, and `band_structure` follows it by default. The wavevectors refer to the reciprocal basis of your own primitive cell, so you need not change the cell first.

The points have the text form of the irreps: `GM` for $\Gamma$ and `SM_0` for $\Sigma_0$. At every point of high symmetry the letter agrees with the CDML names of its irreps. A subscript, as in `V_2`, marks another point equivalent to $V$. In triclinic crystals seekpath orders the axes differently, and irrephon uses the CDML letters. Points such as $K$ and $U$ of a face-centred cubic crystal are different: they are only the places where a line meets the zone boundary. Their irreps carry the name of the line, for example `SM1` at $K$.

Please cite Y. Hinuma, G. Pizzi, Y. Kumagai, F. Oba and I. Tanaka, [Comput. Mater. Sci. **128**, 140 (2017)](https://doi.org/10.1016/j.commatsci.2016.10.015) if you publish bands along this path.

## Arbitrary choices

Some results can differ between two correct programs, or between two versions of the same one. Compare the quantities in the right column instead.

| Arbitrary | Independent of the choice |
|---|---|
| Names of irreps that depend on the [origin](#names-of-irreps) | Dimension, number of copies and [characters](theory/nonsymmorphic.md#example-rutile) |
| Phase or sign of an eigenvector | The projector $e\,e^\dagger$ |
| Eigenvectors inside a degenerate set | The projector on the whole set, $\sum_j e_j e_j^\dagger$ |
| Partners of a degenerate irrep, and with them the signs of some cubic derivatives | [Named coordinates](IRREDUCIBLE.md) |
| Global phase of the matrix $\Gamma_q(g)$ | $\Gamma_q(g)\,\Phi(q)\,\Gamma_q(g)^\dagger$ |

The [phonopy recipe](recipes.md#start-from-a-phonopy-calculation) shows how to compare matrices with another program.

**Two kinds of characters.** An operation $\{W|w\}$ can contain a fraction $w$ of a lattice vector, and the package offers its character with and without the phase of this fraction:

* `symmetry_report(...)["characters"]` belongs to the operation $\{W|w\}$ itself. Use it to compare with other programs.
* `phonon_spectrum(...)[i].derivatives[j].character` belongs to the matrices $\Gamma_q(g)$ of the theory chapters and is $e^{2\pi i\,q\cdot w}$ times the other one.

The two agree at $\Gamma$ and for operations without a fraction.
