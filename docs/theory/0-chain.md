# 0. Warm-up: the whole method on a chain

Consider a line of alternating light and heavy atoms joined by springs. We can solve its vibrations directly. We can also pretend that the springs are unknown and infer their stiffnesses from a few measured forces. Do the two routes give the same frequencies?

The direct route introduces the force constants and the dynamical matrix. The inverse problem introduces supercells, irreducible derivatives and the design matrix. Finally we ask what happens between measured wavevectors and what changes when the springs become anharmonic.

**Try this first.** If you double every mass but keep all the springs, which changes — the force on a displaced atom, the frequency of a vibration, or both? Keep this question in mind when we divide by the masses below.

## The model

Light atoms of mass $m_1$ and heavy atoms of mass $m_2$ alternate along a line. Neighbours are joined by identical springs of stiffness $K$. The repeating unit, the **cell**, has length $a$ and holds one atom of each kind.

![Displacement patterns of the chain and its two phonon branches](../_static/chain.svg)

*Left: the chain at rest and four of its vibration patterns. Right: the frequencies for all wavevectors, computed below.*

Call $u_{R1}$ and $u_{R2}$ the displacements of the two atoms in cell $R$. The energy is the sum over all springs. A spring sees only the *difference* of the displacements at its ends:

$$
V=\frac K2\sum_R\Big[(u_{R2}-u_{R1})^2+(u_{R+1,1}-u_{R2})^2\Big].
$$

The first term is the spring inside cell $R$, the second is the spring to the next cell.

## Force constants

Imagine holding the atoms still while you move one of them. The **force** is minus the slope of the energy with respect to position. The **force constant** is the curvature of the energy, or equivalently minus the slope of the force. A spring with the energy $\frac12K\delta^2$ gives the restoring force $-K\delta$ when it is stretched by $\delta$. A positive stiffness pulls the spring back toward equilibrium.

Move atom 1 of cell 0 by a small amount $h$ and hold all others. Both of its springs change length, so it feels the force $-2Kh$. Each of its two neighbours is pulled along with the force $+Kh$. Hence

$$
\Phi_{01,01}=2K,\qquad \Phi_{01,02}=\Phi_{01,(-1)2}=-K .
$$

The three numbers add up to zero. They must: if every atom moves by the same distance, no spring changes length and no force appears. This is the **acoustic sum rule**.

## Waves turn many equations into two

An infinite chain has infinitely many coupled equations of motion. Because all cells are alike, we can look for solutions in which neighbouring cells do the same thing up to a phase,

$$
u_{R\kappa}(t)=u_\kappa\,e^{2\pi i\,qR}\,e^{-i\omega t}.
$$

The displacement you see is the real part of this expression. The complex exponential keeps track of the timing. Here $i$ is the imaginary unit, and $\omega$ is the angular frequency in radians per second. At a fixed instant the pattern across cells is a cosine if the amplitude is real. After half a period every arrow reverses.

The number $q$ is the **wavevector** in units of the reciprocal lattice vector $2\pi/a$. It says what fraction of a full cycle the wave advances from one cell to the next. For $q=0$ all cells move alike. For $q=\frac12$ neighbouring cells move oppositely. Replacing $q$ by $q+1$ changes nothing, since $e^{2\pi iR}=1$, so the range $-\frac12<q\le\frac12$ is enough. This range is the **Brillouin zone**.

Put the wave into Newton's equation $m_\kappa\ddot u=-\partial V/\partial u$. For atom 1, whose neighbours sit in the same cell and in cell $-1$, this gives

$$
m_1\omega^2u_1=2K\,u_1-K\,(1+e^{-2\pi iq})\,u_2 ,
$$

and similarly for atom 2. In matrix form,

$$
\Phi(q)=K\begin{pmatrix}2&-(1+e^{-2\pi iq})\\-(1+e^{2\pi iq})&2\end{pmatrix},\qquad
\omega^2\begin{pmatrix}m_1u_1\\m_2u_2\end{pmatrix}=\Phi(q)\begin{pmatrix}u_1\\u_2\end{pmatrix}.
$$

**Where does the minus sign in the phase come from?** The neighbour to the left of atom 1 belongs to cell $-1$. Relative to cell 0 its wave carries the phase $e^{-2\pi iq}$ of a step backwards. The neighbour to the right belongs to cell 0 and carries the phase 1. Their sum gives the upper right entry, $-K(1+e^{-2\pi iq})$. Looking from atom 2 reverses the step, so the lower left entry is its complex conjugate.

To get an ordinary eigenvalue problem, divide each row and column by the square root of the mass. The result is the **dynamical matrix** $\mathcal D_{\kappa\kappa'}=\Phi_{\kappa\kappa'}/\sqrt{m_\kappa m_{\kappa'}}$. Its eigenvalues are $\omega^2$.

Equivalently, multiply each displacement by the square root of its mass to form the new unknown. Doubling both masses leaves all forces at fixed displacement unchanged and halves the eigenvalues. Frequencies therefore fall by a factor of $\sqrt2$.

**Units.** One cycle is $2\pi$ radians. Take the square root of the eigenvalue, convert the energy, length and mass to joules, metres and kilograms, then divide by $2\pi$ and by $10^{12}$ to obtain cycles per picosecond ($\mathrm{THz}$). Here is the conversion for a unit eigenvalue.

```python
from math import pi, sqrt

joule_per_eV = 1.602176634e-19
metre_per_angstrom = 1e-10
kg_per_amu = 1.66053906660e-27
to_THz = sqrt(joule_per_eV / (metre_per_angstrom**2 * kg_per_amu)) / (2 * pi * 1e12)
print(round(to_THz, 4))
```

```text
15.6333
```

```python
import numpy as np

K = 5.0                         # eV/Å²
masses = np.array([23.0, 35.5])  # amu


def phi(q):
    off = -K * (1 + np.exp(-2j * np.pi * q))
    return np.array([[2 * K, off], [off.conjugate(), 2 * K]])


def frequencies(matrix):
    dynamical = matrix / np.sqrt(np.outer(masses, masses))
    squared = np.linalg.eigvalsh(dynamical)
    assert squared.min() >= -1e-12  # only roundoff below zero for these springs
    return to_THz * np.sqrt(np.maximum(squared, 0))


for q in (0, 0.25, 0.5):
    print(q, frequencies(phi(q)).round(2))
```

```text
0 [ 0.   13.23]
0.25 [ 4.92 12.28]
0.5 [ 8.3  10.31]
```

There are two frequencies for each $q$, because a cell has two atoms. The two curves in the figure are the **branches**.

* The lower branch starts at zero. At $q=0$ all atoms move together, which costs no energy. For small $q$ this is a sound wave, so the branch is called **acoustic**.
* The upper branch is **optical**. At $q=0$ the two kinds of atom move against each other. If they carry opposite charges, light can drive this motion.

<div class="lab" data-lab="modes">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*Blue atoms are light and orange atoms are heavy. The arrows show the displacements at each moment. The motion is slowed down, but the ratios between the frequencies are right.*

**Try it.**

1. Move $q$ towards zero on the acoustic branch. Neighbouring cells move more and more alike, the springs hardly stretch, and the motion becomes slow.
2. Go to $q=\frac12$ on each branch. One kind of atom stands still. Which one belongs to the lower frequency?
3. Set the mass ratio to 1 and look at $q=\frac12$ again. Exercise 2 asks you to explain what happens to the gap.

## Which numbers does a finite sample know?

A computer cannot treat an infinite chain. It takes a **supercell** of $n$ cells and joins the ends. Only waves that fit survive, those that return to their starting value after $n$ cells. This requires $nq$ to be an integer.

![Waves with q = 1/2, 1/3 and 1/4 and the smallest supercell for each](../_static/waves.svg)

*Displacements of one kind of atom in successive cells. A wave with $q=1/n$ repeats after $n$ cells, which are shaded.*

<div class="lab" data-lab="supercell">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*Grey arrows: the wave. Coloured arrows: the supercell repeated over and over, blue where it agrees with the wave and orange where it does not.*

**Try it.** Choose $q=\frac13$ and increase the number of cells from one. Which sizes work? Then keep four cells and find all the waves that fit. Compare them with the dots.

A supercell with two cells knows $q=0$ and $q=\frac12$ and nothing else. We call this set of wavevectors the **mesh**. The figure also shows the converse, which will save much computer time later: to study one given wave, take the *smallest* supercell in which it fits.

## Symmetry removes most of the unknowns

Suppose we do not know that the chain is made of springs. We only know its symmetry. How many numbers do we need to describe it on the mesh $\{0,\frac12\}$?

A supercell of two cells has four atoms, and hence $4\times4=16$ force constants. The chain has a mirror: reflect every position through one of the light atoms. The reflected chain looks the same, so its energy is the same. A term in the energy that changes sign under the mirror must therefore be absent.

Look at the patterns in the figure and reflect each one through the leftmost light atom. Reflection reverses arrows and exchanges left and right.

| Pattern | Under the mirror |
|---|---|
| Both patterns at $q=0$ | all arrows reverse: **odd** |
| Light atoms, $q=\frac12$ | the central arrow reverses: **odd** |
| Heavy atoms, $q=\frac12$ | the arrows reverse, and neighbours that moved oppositely trade places: **even** |

At second order the energy contains products of two patterns.

* Patterns with different $q$ cannot be combined, because the product would not be the same in every cell.
* At $q=\frac12$ the product of the light and the heavy pattern is odd $\cdot$ even $=$ odd. It is forbidden. The two kinds of atom do not mix at $q=\frac12$. This is why one sublattice stands still in each of the last two rows of the figure.
* At $q=0$ the uniform translation costs no energy, so only the optical pattern counts.

**A coordinate and a vibration serve different purposes.** To measure a stiffness we may pull the two atoms equally far in opposite directions. That changes their separation without adding a uniform shift in our coordinate basis. In a free optical vibration, however, the centre of mass stays still. The lighter atom travels farther. With unequal masses the two patterns differ by a uniform translation after matching their relative displacement. This translation costs no spring energy.

Three numbers remain. With the normalized optical pattern $(u_1,u_2)=(1,-1)\,x/\sqrt2$ the energy per cell is

$$
\frac Vn=\tfrac12\,d_{\rm opt}\,x^2+\tfrac12\,d_{\rm light}\,y^2+\tfrac12\,d_{\rm heavy}\,z^2 ,
$$

where $y$ and $z$ are the amplitudes of the two patterns at $q=\frac12$. These three coefficients are the **irreducible derivatives** of the chain on this mesh. "Derivative" because each is a second derivative of the energy. "Irreducible" because symmetry leaves no relation between them: any three values belong to some chain with this symmetry.

For the spring model you can read them off $\Phi(q)$: $d_{\rm opt}=4K$ and $d_{\rm light}=d_{\rm heavy}=2K$. In a real crystal they come from a calculation, and that is the next step.

## Measuring them

Call one choice of displacement pattern a **measurement**. We will calculate forces twice per pattern, once for each sign, and divide their difference by twice the step size. Measuring the optical, light and heavy patterns separately would take three measurements and six force calculations. This is the idea of lone irreducible derivative measurements (LID).

There is a cheaper plan. One calculation returns the force on *every* atom, so it can carry information about several unknowns at the same time. Displace the atoms by an irregular pattern that contains all three waves, and untangle the result with linear algebra. This is a **bundled** measurement, BID.

Read the four entries of a pattern in cell order, light atom first. The light atoms in the example below move by $1.0$ and $-0.2$ in units of the step. Their alternating amplitude is half the difference, $0.6$. The heavy atoms give $0.45$. The remaining cell averages are $0.4$ and $-0.15$. Only their difference stretches the springs at zero wavevector.

To extract any one amplitude, take the dot product with its pattern and divide by the pattern's squared length. This works because the patterns are mutually perpendicular. Differentiating the two-cell energy with respect to the four displacements then gives one column of the design matrix for each unknown stiffness.

```python
def spring_forces(u, cubic=0.0):
    """Forces on a ring of cells. u has the shape (cells, 2)."""
    x = u.ravel()
    stretch = np.roll(x, -1) - x                 # spring to the right of each atom
    tension = K * stretch + cubic * stretch**2 / 2
    return (tension - np.roll(tension, 1)).reshape(u.shape)


# The three allowed patterns in a supercell of two cells
waves = np.array([
    [[1, -1], [1, -1]],     # optical, divided by sqrt(2) below
    [[1, 0], [-1, 0]],      # light atoms, q = 1/2
    [[0, 1], [0, -1]],      # heavy atoms, q = 1/2
]) / np.array([np.sqrt(2), 1, 1])[:, None, None]

pattern = np.array([[1.0, 0.3], [-0.2, -0.6]])   # nothing special about it
h = 0.01
response = (spring_forces(h * pattern) - spring_forces(-h * pattern)) / (2 * h)

# With u = sum of a_i * wave_i, the energy of both cells is V = 2 * sum of d_i a_i² / 2.
# Column i of C is the force pattern for d_i = 1 and all others 0.
amplitudes = np.array([(w * pattern).sum() / (w * w).sum() for w in waves])
C = np.stack([-a * w.ravel() / (w * w).sum() * 2 for a, w in zip(amplitudes, waves)], axis=1)
d, *_ = np.linalg.lstsq(C, response.ravel(), rcond=None)
print("rank", np.linalg.matrix_rank(C), "of", len(d))
print("opt, light, heavy:", d.round(6))
```

```text
rank 3 of 3
opt, light, heavy: [20. 10. 10.]
```

One bundled measurement (two force calculations) gave an optical stiffness of $20$ and two zone-boundary stiffnesses of $10\ \mathrm{eV/Å^2}$ each. The matrix $C$ is the **design matrix**. It follows from symmetry and from the pattern we chose, before any force is computed. Its **rank** tells in advance whether the plan will work. If we had displaced only a light atom, the heavy pattern would never have been excited, the rank would have been 2, and one number would have stayed unknown.

## Between the mesh points

We now know $\Phi$ at $q=0$ and $q=\frac12$ and want it everywhere. The idea is to go back to force constants between atoms, assume that distant atoms do not interact, and sum the waves again for any $q$. This is **Fourier interpolation**. For springs between neighbours it is exact, already with two cells.

You can reconstruct the upper right entry by hand. Its two sampled values are $-2K$ and 0. Half their sum gives the spring in the same cell, $-K$. Half their difference gives the spring in the other cell, also $-K$. The nearest copy of that second atom is in cell $-1$. Putting its phase back gives exactly the entry we derived from Newton's law. The two samples alone cannot distinguish cell $-1$ from cell $+1$. The choice of nearest neighbour supplied that information.

Real forces reach further. The next figure uses a chain with springs up to three and a half cells long.

![Interpolated branches from supercells of 2, 4 and 8 cells](../_static/folding.svg)

*Grey: exact branches of a chain with long springs. Orange: values measured in a supercell. Blue: interpolation between them.*

Notice two things. The orange points are exact in every panel, however small the supercell is. The lines between them are wrong until the supercell is about twice as long as the longest spring. A shorter supercell cannot tell a spring to the right neighbour's copy from a spring to the left one, and it adds their stiffnesses together. No fit residual reveals this error. Only a larger supercell does.

## When springs are not ideal

Real springs stiffen when compressed. Add a cubic term, so that a spring stretched by $\delta$ has the energy $\frac K2\delta^2+\frac g6\delta^3$. A negative $g$ describes the usual case.

How many cubic irreducible derivatives are there on our mesh? A product of three patterns must be the same in every cell, so $q=\frac12$ has to occur an even number of times. It must also be even under the mirror.

| Product | Mirror | Allowed? |
|---|---|---|
| opt $\cdot$ opt $\cdot$ opt | odd | no |
| opt $\cdot$ light $\cdot$ light | odd | no |
| opt $\cdot$ heavy $\cdot$ heavy | odd | no |
| opt $\cdot$ light $\cdot$ heavy | odd $\cdot$ odd $\cdot$ even $=$ even | **yes** |

Out of $4^3=64$ cubic force constants of the four atoms, *one* number is independent. Inserting the patterns in the spring energy gives $d_{\rm opt,light,heavy}=2\sqrt2\,g$. (Exercise 3 asks you to check this.)

To measure it, displace along two of the patterns at the same time and look at the force along the third. The **central difference** over the four sign combinations removes the harmonic part.

```python
g = -30.0  # eV/Å³
opt, light, heavy = waves
h = 0.01
mixed = sum(
    s * t * spring_forces(h * (s * opt + t * light), cubic=g)
    for s in (1, -1)
    for t in (1, -1)
) / (2 * h) ** 2
d3 = -(mixed * heavy).sum() / 2        # per cell: divide by the two cells
print(d3.round(4), (2 * np.sqrt(2) * g).round(4))
```

```text
-84.8528 -84.8528
```

## What the cubic term does

**Frequencies change when the crystal expands.** Stretch the chain by the small fraction $s$. Every spring becomes longer by $as/2$, and its stiffness changes from $K$ to $K+g\,as/2$. All squared frequencies are proportional to the stiffness, so every nonzero frequency gives the same **Grüneisen parameter**

$$
\gamma=-\frac{d\ln\omega}{ds}=-\frac{g\,a}{4K}.
$$

With $g<0$ it is positive: the chain softens when it expands. This is the origin of thermal expansion.

**Which waves can exchange energy?** The mixed cubic term means that moving two patterns together can exert a force along a third. For a decay to occur, the frequencies must also match. On our two-cell mesh the three frequencies are 13.23, 10.31 and $8.30\ \mathrm{THz}$. No one of them equals the sum of the other two. In [chapter 5, exercise 2](5-interactions-transport.md#exercises) we will find the converse in the infinite chain, where the frequencies match but symmetry forbids the coupling.

**Check both conditions in Python.** Find the acoustic wave whose frequency is half the optical frequency at $\Gamma$. The acoustic frequency rises from the zone centre to the boundary, so we can repeatedly bisect that interval. Then compare the stretches of the two bonds in one cell.

```python
target = frequencies(phi(0))[1] / 2
lo, hi = 0.0, 0.5
for _ in range(45):
    q = (lo + hi) / 2
    if frequencies(phi(q))[0] < target:
        lo = q
    else:
        hi = q

_, vectors = np.linalg.eigh(phi(q) / np.sqrt(np.outer(masses, masses)))
light, heavy = vectors[:, 0] / np.sqrt(masses)  # acoustic displacements
inside = heavy - light
across = np.exp(2j * np.pi * q) * light - heavy
print("q, acoustic THz:", round(q, 5), round(target, 3))
print("equal squared stretches:", bool(np.isclose(abs(inside)**2, abs(across)**2)))
```

```text
q, acoustic THz: 0.34687 6.616
equal squared stretches: True
```

Why compare squared stretches? The acoustic waves with opposite wavevectors have complex conjugate stretches. Their product on each bond is the squared magnitude tested above. The optical wave at $\Gamma$ lengthens one bond by exactly as much as it shortens the other. In the cubic energy each bond contributes the product of the three stretches times the same coefficient. The two contributions cancel.

## What changes in a real crystal

| In the chain | In three dimensions | Chapter |
|---|---|---|
| $q$ is one number | $q$ has three components, supercells are matrices | [1](1-lattice-dynamics.md) |
| One mirror, patterns are even or odd | Up to 48 rotations and reflections, patterns form irreducible representations | [2](2-symmetry.md) |
| Three unknowns, one pattern | Hundreds of unknowns, planned patterns in several supercells | [3](3-measurement.md) |
| Shortest path around a ring | Shortest images in a supercell, and electric fields in ionic crystals | [4](4-interpolation-strain.md) |
| One cubic number | All three-phonon collisions, linewidths and conductivity | [5](5-interactions-transport.md) |

The logic stays the same: *find the numbers that symmetry leaves free, measure them in small supercells, and build everything else from them.*

## Exercises

1. Show that the frequencies at $q=\frac12$ are $\sqrt{2K/m_1}$ and $\sqrt{2K/m_2}$. Which sublattice moves in the lower one?
2. Give both atoms the same mass. The gap at $q=\frac12$ closes. Why?
3. Derive $d_{\rm opt,light,heavy}=2\sqrt2\,g$.
4. How many harmonic irreducible derivatives does a mesh with three cells have? At $q=\frac13$ the mirror sends $q$ to $-q$.

<details>
<summary>Solutions</summary>

**1.** At $q=\frac12$ the factor $1+e^{\pm2\pi iq}$ vanishes. The matrix is diagonal with the entries $2K/m_1$ and $2K/m_2$. The heavy atoms move in the lower mode.

**2.** It is then a monatomic chain, with cell length $a/2$. The two branches are one branch, folded at the boundary of the smaller zone. Nothing distinguishes the sublattices, so the two modes at $q=\frac12$ have equal frequency.

**3.** Take $u_{R1}=x/\sqrt2+(-1)^Ry$ and $u_{R2}=-x/\sqrt2+(-1)^Rz$. With $x'=x/\sqrt2$ the spring inside the cell stretches by $-2x'\pm(z-y)$ and the one to the next cell by $2x'\mp(y+z)$. In the sum of the cubes the terms with $x'^3$ cancel, and the average over the two signs leaves $6x'\,[(y+z)^2-(z-y)^2]=24\,x'yz$. Multiplying by $g/6$ gives $4g\,x'yz=2\sqrt2\,g\,xyz$. For three different patterns the $3!$ orders in the Taylor series cancel the factor $1/3!$, so this third derivative is the coefficient of $xyz$.

**4.** There is one at $q=0$. The points $\pm\frac13$ are equivalent by the mirror, so one matrix is needed. It is Hermitian, with two real diagonal elements and one complex off-diagonal entry. The mirror combined with time reversal returns $q$ to itself and fixes the phase of that entry, leaving one real parameter in its place. Those three parameters, plus the one at $q=0$, give $1+3=4$.

</details>
