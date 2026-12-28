# A2. Nonsymmorphic groups

**Why are all phonons of diamond doubly degenerate at $X$, although rocksalt has the same rotations and reflections?**

*This appendix supplements [chapter 2](2-symmetry.md). You can skip it on first reading.*

A space group is **symmorphic** if, for some choice of origin, every translation $w$ is a lattice vector. In a nonsymmorphic group some operations contain a fractional translation that no choice of origin removes, as in a screw axis or a glide plane. Rocksalt is symmorphic and diamond is not.

A glide applied twice is a translation by a lattice vector $L$: the two reflections cancel, and the two half translations add up. A translation by $L$ multiplies a wave at $q$ by the phase $e^{-2\pi iq\cdot L}$. In general, the product of two operations is a third operation and a lattice translation, and

$$
\Gamma_q(g)\,\Gamma_q(g')=e^{-2\pi iq\cdot L(g,g')}\,\Gamma_q(gg') .
$$

where $gg'$ is taken from the list of operations without lattice translations and $L(g,g')$ is the lattice translation left over. The matrices multiply like the operations only up to a phase. Such a representation is called **projective**. Books on lattice dynamics often say **multiplier representation** or ray representation, and call the phase the **multiplier**.

The phases can force degeneracies. Suppose that two operations of the little group commute except for a lattice translation with the phase $-1$. Then

$$
\Gamma_q(g)\,\Gamma_q(g')=-\Gamma_q(g')\,\Gamma_q(g).
$$

In an irrep of dimension one the matrices are nonzero numbers $a$ and $b$, which cannot satisfy $ab=-ba$. All irreps therefore have at least dimension two, and every frequency is at least doubly degenerate. This happens at $X$ in diamond:

```python
import numpy as np
from irrephon import Crystal, HarmonicModel, symmetry_report
from irrephon.harmonic.dynamical import central_force_model
from irrephon.symmetry.mechanical import mechanical_matrix
from irrephon.symmetry.operations import space_group_operations
from irrephon.symmetry.structure import diamond

crystal = diamond(3.57)
model = HarmonicModel(crystal, central_force_model(crystal, bond=2.53, stiffness=8.0))
operations = space_group_operations(crystal)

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

All irreps are two-dimensional and every frequency is doubly degenerate, as seen in [chapter 1](1-lattice-dynamics.md#example-diamond-with-springs). Rocksalt has the same rotations and reflections, but its irreps at $X$ include one-dimensional ones.

## Example: a zigzag chain

<div class="lab" data-lab="nonsymmorphic">
<img src="../_static/nonsymmorphic.svg" alt="Glide-protected band sticking at the zone boundary versus a gap opened when glide symmetry is broken, alongside the complex phase circle of glide eigenvalues.">
</div>

*A zigzag chain with the glide $g=\{m_y\mid\frac12\}$, which reflects the chain in the dashed line and shifts it by half a cell. Top: a wave on the chain. Grey arrows show the wave before the glide, coloured arrows after it, and the ring follows one atom. Bottom left: the two branches. Bottom right: the factors of the wave in the complex plane.*

**Try it.**

1. Set $q=0$ and apply the glide once, then twice. The lower branch does not change at all.
2. Set $q=\frac12$ and apply the glide twice. The ring has moved by one cell, to an equivalent atom, and every arrow is reversed. This is the factor $e^{-2\pi i q}=-1$. A single glide gives $-i$ or $+i$, a shift by a quarter of a period.
3. Compare the two branches at $q=\frac12$. They touch, because the glide and the inversion about the middle of a bond anticommute there.
4. Increase $\Delta K$. Strong and weak bonds now alternate, and the glide exchanges them. It is no longer a symmetry, and the branches separate.

The other results of chapter 2, such as the block form of $\Phi(q)$ and the counting of derivatives, also hold for nonsymmorphic groups. The matrices only have to contain the phases with the vectors $L_\kappa$.

## Example: rutile

Rutile ($\mathrm{TiO_2}$) has six atoms and the space group $P4_2/mnm$. Eight operations keep $X=(\frac12,0,0)$. Without their translations they form the point group $mmm$. Its operations commute, so all its irreps are one-dimensional. Nevertheless every phonon at $X$ is doubly degenerate. The fractional translations are the reason. Two operations are sufficient to show this:

* the inversion $\mathcal I$, which takes $(x,y,z)$ to $(-x,-y,-z)$,
* the glide $g$, which takes $(x,y,z)$ to $(-x+\frac12,\,y+\frac12,\,z+\frac12)$.

Apply both, in the two possible orders:

![Inversion and glide of rutile applied in the two possible orders end one cell diagonal apart](../_static/rutile_orders.svg)

*Rutile seen along $z$. The same atom is moved by the inversion and the glide. The two orders end at equivalent atoms that differ by the lattice vector $L=(1,1,1)$.*

First $\mathcal I$, then $g$ gives $(x+\frac12,\,-y+\frac12,\,-z+\frac12)$. The other order gives $(x-\frac12,\,-y-\frac12,\,-z-\frac12)$. The difference is $L=(1,1,1)$, and a wave at $X$ changes by $e^{-2\pi i\,X\cdot L}=-1$ over this distance. The two matrices anticommute, and by the argument above no irrep of dimension one exists. At $\Gamma$ the phase is $+1$ and one-dimensional irreps are allowed.

The doublets belong to two different irreps. The mirror $m_z$ has no translation here and commutes with all eight operations at $X$. By Schur's lemma it is $+1$ or $-1$ for all partners of an irrep. All atoms lie on mirror planes, at $z=0$ or $z=\frac12$. Motion in the plane is therefore even, and motion along $z$ is odd:

$$
\underbrace{6\times2}_{\text{in the plane}}=12=6\ \text{doublets},\qquad
\underbrace{6\times1}_{\text{along }z}=6=3\ \text{doublets}.
$$

`symmetry_report` gives the same result. Its entry `characters` distinguishes the two irreps. It lists one character for each operation in `operations`:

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
    print(label, "dimension", dimension, "copies", copies, "characters", characters)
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
X2 dimension 2 copies 6 characters [2 0 0 2 0 0 0 0]
X1 dimension 2 copies 3 characters [ 2  0  0 -2  0  0  0  0]
```

Each line of the first part shows the signs of $x$, $y$ and $z$ and the translation. The fourth operation is $m_z$. Its character is $+2$ for in-plane motion and $-2$ for motion along $z$. All operations that anticommute with another one have the character $0$.

The force constants at $X$ therefore consist of a $6\times6$ block with 21 numbers and a $3\times3$ block with 6.

## Unfolding a screw axis

A threefold screw axis rotates the crystal by $120^\circ$ and translates it by $c/3$ along the axis. Tellurium has such helical chains. The cell contains three atoms, which the screw operation maps onto one another. With respect to the screw operation the repeating unit is one atom, and its period is $c/3$ instead of $c$. The corresponding Brillouin zone is three times longer.

![Nine branches along a screw axis unfold into three smooth curves in a zone three times as long](../_static/screw.svg)

*Springs between the atoms of threefold helices. Wavevectors lie along the axis, with $\Gamma=0$ and $A=\frac12$. Left: the ordinary zone. Colours mark the three irreps. Right: the same branches drawn one irrep after the other.*

Along the axis there are three one-dimensional irreps, one for each of the three possible phases of the screw operation. If their branches are drawn one after the other, they form *three* smooth curves instead of nine. This is an **extended zone scheme**. It explains two features of the left panel.

* **At $A$ the blue and orange branches meet,** with slopes that are not zero. In the extended zone they are parts of a single smooth curve, which is folded back at $A$.
* **At $\Gamma$ the orange and green branches meet.** They have the characters $1,\zeta,\zeta^*$ and $1,\zeta^*,\zeta$ with $\zeta=e^{2\pi i/3}$. The two irreps are complex conjugates: in one pattern the displacements rotate clockwise along the helix, in the other anticlockwise. No operation of this crystal maps one to the other. Time reversal does, because it exchanges the irreps and maps $\Gamma$ onto itself. This is **time-reversal degeneracy**. Away from $\Gamma$ time reversal also changes $q$ to $-q$, and the two branches separate.

The [neutron intensities of diamond](1-lattice-dynamics.md#seeing-phonons-with-neutrons) also follow an extended zone scheme.

## Multiplier representations and corepresentations

This section relates the notation of this page to the older literature.

Maradudin and Vosko, Warren and Worlton, and Eckold describe nonsymmorphic crystals with **irreducible multiplier representations**. The theory is the same as here, but one phase factor is defined differently. Their matrix of an operation $g=\{W\vert w\}$ contains the fractional translation $w$ in an additional factor. In our notation it is

$$
T_q(g)=e^{2\pi i\,q\cdot w}\,\Gamma_q(g),\qquad
T_q(g)\,T_q(g')=e^{2\pi i\,(q-W_g^{\mathsf T}q)\cdot w_{g'}}\;T_q(gg') .
$$

The factor in the second equation is the multiplier. It equals one in two cases. In a symmorphic group all $w$ vanish for a suitable origin. For $q$ *inside* the Brillouin zone every operation of the little group returns exactly $q$, so $q-W_g^{\mathsf T}q=0$. Only on the zone boundary can this difference be a reciprocal lattice vector. It follows that **multipliers matter only for nonsymmorphic groups on the zone boundary.** Elsewhere the irreps are those of an ordinary point group, times the factor $e^{-2\pi i\,q\cdot w}$.

`mechanical_matrix` returns $T_q(g)$ by default and $\Gamma_q(g)$ with `translation_phase="cell"`. The following code collects all multipliers of diamond, first inside the zone and then at $X$:

```python
def multipliers(q):
    """Size of the little group and all phases in T(g) T(g') = phase * T(gg')."""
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

**Corepresentations.** Time reversal adds operations that take $-q$ to $q$ and conjugate the amplitudes. The little group together with them has a **multiplier corepresentation**. The degeneracies depend only on the relation between each irrep and its time-reversed partner. The literature distinguishes three kinds, which are the three cases of [Herring's criterion](2-symmetry.md#irreps-at-a-wavevector):

| Kind | Herring sum | Consequence |
|---|---|---|
| First | $+1$ | No additional degeneracy. The block can be made real. |
| Second | $-1$ | The irrep is paired with a copy of itself. The degeneracy doubles. |
| Third | $0$ | Two different irreps share one frequency. |

**What differs in practice.** The classical programs first determine the irreducible multiplier representations of the group and then project displacements onto them. irrephon starts from the matrices that act on the displacements and block diagonalizes them numerically. It therefore finds only irreps that occur in the crystal, and it gives them serial numbers instead of the names in published tables. The resulting subspaces are the same. A [comparison with spgrep](../ORDER.md#checks-of-the-symmetry-analysis), which also determines the irreps first, agrees for all 230 space groups.

## Summary

* A fractional translation makes the matrices multiply like the operations only up to a phase.
* On the zone boundary the phase can be $-1$. Two operations can then anticommute, and every frequency is at least doubly degenerate.
* Along a screw axis or glide direction the branches of different irreps join into one curve in a longer zone.

## Exercise

Show that $ab=-ba$ for invertible matrices $a,b$ requires an even dimension.

<details>
<summary>Solution</summary>

Take determinants: $\det a\det b=(-1)^\ell\det b\det a$ for matrices of dimension $\ell$. This requires $(-1)^\ell=1$, so $\ell$ is even.

</details>
