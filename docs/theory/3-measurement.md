# 3. Measurement

**Which atoms should we displace, in which supercell and by how much, to measure the independent derivatives reliably and at low cost?**

Three terms are used throughout this chapter. A **displacement pattern** gives the direction and relative size of the displacement of every atom. A **force calculation** returns the forces on all atoms for one displaced structure. A **measurement** combines several force calculations into one derivative of the forces along a pattern. In the chain, one pattern with a positive and a negative amplitude gave two force calculations and one measurement.

## Smallest supercell

The time of a density functional calculation grows roughly as the second to third power of the number of atoms. The first rule is therefore to use the smallest supercell that contains the waves of interest.

A displacement with wavevector $q$ needs a supercell with $S^Tq\in\mathbb Z^3$. Write $q$ with a common denominator $\mathcal L$, the smallest integer that makes $\mathcal Lq$ integral. The smallest supercell has exactly

$$
|\det S|_{\min}=\mathcal L
$$

cells. A wave with the denominator $\mathcal L$ has $\mathcal L$ different phases, and the supercell needs one cell for each. At $X$, with $q=(\frac12,\frac12,0)$, the two phases are $+1$ and $-1$. Two cells are sufficient, whereas doubling all three axes would give eight.

For two waves, each cell has a **pair** of phases. The waves $(\frac12,0,0)$ and $(0,\frac12,0)$ change sign independently, so all four pairs of signs occur. The supercell needs four cells, although the largest denominator is 2.

<div class="lab" data-lab="shape">
<img src="../_static/shape.svg" alt="A tilted two-cell parallelogram repeats the checkerboard pattern of one wave.">
</div>

*The dots are primitive cells in a plane of lattice indices, and the signs give the direction of the displacement. The parallelogram is drawn in lattice coordinates, so its area counts primitive cells even for a skew crystal.*

**Try it.** Select one wave and compare the square with the tilted cell. Then keep the tilted cell and switch to two waves. The supercell has to reproduce each wave separately, not only their product.

A cubic term involves two independent wavevectors, since the third follows from momentum conservation. Both must fit in the same cell. In general, a tuple of order $N$ has $N-1$ independent wavevectors. Stack the integers $\mathcal Lq$ as rows of a matrix and let $s_1,s_2,s_3$ be its invariant factors, the diagonal of its Smith normal form, with zeros for missing ones. Then

$$
|\det S|_{\min}=\prod_{i=1}^3\frac{\mathcal L}{\gcd(\mathcal L,s_i)} ,
$$

where a missing factor contributes 1, because $\gcd(\mathcal L,0)=\mathcal L$. The Smith normal form is a diagonal form of an integer matrix, obtained by integer row and column operations. The package computes it:

```python
import numpy as np
from irrephon.symmetry.supercell import minimum_supercell_waves

for waves in ([[0.5, 0.5, 0]], [[0.25, 0.25, 0]], [[0.5, 0, 0], [0, 0.5, 0]]):
    print(waves, round(abs(np.linalg.det(minimum_supercell_waves(waves)))))
```

```text
[[0.5, 0.5, 0]] 2
[[0.25, 0.25, 0]] 4
[[0.5, 0, 0], [0, 0.5, 0]] 4
```

## Forces as linear equations

**Second order.** Displace the atoms by $h\,u_{R\kappa}$, with a pattern $u$ and an amplitude $h$. The derivative of the force at $h=0$ is a sum over the waves in the pattern,

$$
\frac{\partial F_{R\kappa\alpha}}{\partial h}=-\sum_q\big[\Phi(q)\,u_q\big]_{\kappa\alpha}\,e^{2\pi i\,q\cdot R}.
$$

The displacements and the forces are known. The unknown $\Phi(q)$ enters *linearly*. By [chapter 2](2-symmetry.md#choice-of-coordinates) it is $\sum_id_i\Theta_i$ with a few irreducible derivatives $d_i$. Each force component thus gives one linear equation for the $d_i$.

**Order $N$.** Differentiate the force $N-1$ times along patterns $u^{(1)},\ldots,u^{(N-1)}$. With the Fourier convention of [chapter 1](1-lattice-dynamics.md#fourier-convention),

$$
\frac{\partial^{N-1}F_{R\kappa\alpha}}{\partial h_1\cdots\partial h_{N-1}}
=-\sum_{q_1+\cdots+q_N\in\mathbb Z^3} D_{q_1\cdots q_N}\big[u^{(1)}_{q_1},\ldots,u^{(N-1)}_{q_{N-1}},\,\cdot\,\big]_{\kappa\alpha}\;e^{-2\pi i\,q_N\cdot R} .
$$

The dot marks the leg that belongs to the force. The unknown $D$ again enters linearly. Stacking all force components of all patterns gives

$$
y=C\,d .
$$

The **design matrix** $C$ depends only on symmetry and on the chosen patterns. Fu's paper derives it with the chain rule. It can be computed before any force is known. The derivatives can be determined if the rank of $C$ equals their number, and the code verifies this before any calculation is run.

One supercell force calculation returns $3n_an$ numbers, so a single pattern can determine many derivatives at once.

## Designs

A **design** is a set of supercells and displacement patterns for which $C$ has full rank. The patterns can probe the derivatives one at a time or many together. A pattern that contains many waves is efficient because one calculation returns the forces on all atoms.

<div class="lab" data-lab="bundle">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*The four atoms of the two-cell chain from [chapter 0](0-chain.md#measuring-them), with its three unknown stiffnesses. The errors assume a step of $0.01\ \mathrm{Å}$ and a random force error of $0.001\ \mathrm{eV/Å}$.*

**Try it.** Displace one atom. Which stiffness is not determined, and why? Then find displacements that determine all three with similar errors. A design can have full rank and still be poor: set one amplitude to 0.05 and look at its error.

| Name | Idea | Trade-off |
|---|---|---|
| **LID**, lone irreducible derivatives | Each measurement probes as few derivatives as possible | Transparent and well conditioned, but many calculations |
| **SS-BID**, single supercell, bundled | General patterns in the full mesh supercell probe all derivatives together | Fewest patterns, but every run is large |
| **HS-BID**, hierarchical supercells, bundled | Bundled patterns in the smallest cell of each group of orbits | Usually much cheaper than SS-BID. Recommended for DFT |
| **Overbundled HS-BID** | Larger cells also measure what fits in smaller ones | Fewest calculations, sometimes with worse conditioning |

Fu et al. (2019) introduced these names. In `design_order` the option is `overbundle`. It is on for harmonic force constants and off at higher orders unless you ask for it. [Bandi and Marianetti (2023)](https://doi.org/10.1103/PhysRevB.107.174302) write BID for HS-BID, and LID$_0$ or LID$_1$ for LID with energies or forces, which are `derivative=0` and `derivative=1` here.

For phonons they also give the smallest number of patterns. Suppose an irrep $\alpha$ of dimension $\ell_\alpha$ occurs $m_\alpha$ times at $q$. Different irreps are not coupled, so one pattern can contain all of them. Copies of the same irrep are coupled, but one pattern can contain $\ell_\alpha$ copies if each is displaced along a different partner. The wavevector therefore needs

$$
N_m=\max_\alpha\left\lceil\frac{m_\alpha}{\ell_\alpha}\right\rceil
$$

patterns, where $\lceil x\rceil$ rounds up to an integer. If a symmetry operation takes $q$ to a different wavevector $-q$, the cosine and sine waves act as two more partners and $\ell_\alpha$ becomes $2\ell_\alpha$. At $\Gamma$ the three uniform translations are left out of $m_\alpha$. Adding the counts of all wavevectors in the irreducible zone gives plain HS-BID.

LID patterns are real standing waves made from a wave and its complex conjugate. They excite single partners of the irreps.

```python
from irrephon import Crystal, OrderMesh, design_order

nacl = Crystal(
    lattice=2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    species=["Na", "Cl"],
    frac=[[0, 0, 0], [0.5, 0.5, 0.5]],
    masses=[22.99, 35.45],
)
cubic = OrderMesh(nacl, 2 * np.eye(3, dtype=int), 3)
for method in ("SS-BID", "HS-BID"):
    design = design_order(cubic, method)
    cells = [(m.cell.shape[0], len(m.directions)) for m in design.measurements]
    print(method, design.rank, "derivatives, (cells, patterns):", cells)
```

```text
SS-BID 33 derivatives, (cells, patterns): [(8, 1)]
HS-BID 33 derivatives, (cells, patterns): [(2, 1), (4, 2)]
```

Both designs determine all 33 cubic derivatives. SS-BID needs one pattern in 8 cells, HS-BID three patterns in at most 4 cells. Which costs less depends on how the cost of a force calculation grows with the number of atoms.

<div class="lab" data-lab="hierarchy">
<img src="../_static/hierarchy.svg" alt="Minimum supercells of cubic ZrO2 in Fu Table II and relative DFT cost of SS-BID, HS-LID and overbundled HS-BID.">
</div>

*Left: the minimum supercells of cubic $\mathrm{ZrO}_2$ (PRB Table II, $52$ harmonic derivatives on a $32$-point mesh) compared with the $96$-atom full cell of SS-BID. Right: relative DFT cost assuming each force run scales as $N_{\mathrm{atoms}}^{\,p}$.*

**Try it.** Toggle **Overbundling**. $\Gamma$ fits inside the $L$ supercell and $X$ inside that of $A$, so HS-BID needs $12$ runs instead of $16$. Then increase the scaling exponent $p$ from $1.5$ to $3.0$. The advantage of HS-BID over SS-BID grows from below ten to more than a hundred.

## Finite differences

A calculation gives the force at a finite displacement, but the derivative at zero is needed. The simplest estimate of a first derivative is the **central difference**

$$
\frac{F(h)-F(-h)}{2h}=F'(0)+\tfrac16F'''(0)\,h^2+\cdots
$$

Using both signs removes the error of order $h$. For a higher derivative along $r$ directions $u_1,\ldots,u_r$, repeated or not, do this for each direction:

$$
\Delta_h F=\frac1{(2h)^r}\sum_{s_1,\ldots,s_r=\pm1}s_1\cdots s_r\;F\big(h\,[s_1u_1+\cdots+s_ru_r]\big)
=F^{(r)}+b\,h^2+O(h^4).
$$

Order $N$ of the energy needs $r=N-1$ derivatives of the force: $r=1$ for phonons and $r=2$ for cubic terms. Two different directions need four calculations. For one repeated direction only $r+1$ of the $2^r$ structures are different. The atoms then move by up to $rh$, not $h$.

**Check the largest displacement before a calculation.** For the cubic energy, one repeated direction gives the signed sums $+2,0,0,-2$. With $h=0.01\ \mathrm{Å}$ and a pattern whose largest atomic displacement is one, this atom moves by $0.02\ \mathrm{Å}$.

### Choosing the amplitude

There are two errors, which depend on $h$ in opposite ways.

* **Truncation.** The term $bh^2$ comes from derivatives of order $N+2$. It grows with $h$.
* **Noise.** A force error $\sigma$ from incomplete electronic convergence is divided by $h^r$. It grows as $h$ shrinks.

![Truncation and noise errors against the displacement amplitude](../_static/error.svg)

*The two errors for a second derivative of the force. Their sum has a minimum.*

The sum is smallest near $h\sim(\sigma/|b|)^{1/(r+2)}$. Higher orders need larger displacements and more accurate forces.

<div class="lab" data-lab="step">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*A single Morse spring. This is the simplest case, a first derivative of the force, so $r=1$ and the noise grows as $1/h$. Left: the force (grey), its true slope at zero (pale) and the slope estimated from two points (blue). The orange bars show the force error, not a random sample. Right: the two errors and their sum.*

**Try it.** For small $h$ the error bars become as large as the forces. For large $h$ the blue line deviates from the pale one. Then reduce the force error by a factor of 1000. The best $h$ decreases only by a factor of 10. Why? Compare with the formula above.

### The error tail

With several amplitudes the leading error can be removed. Its form is known, so fit $a+bh^2$ to the estimates and take the value $a$ at $h=0$. The term $bh^2$ is called the quadratic **error tail**.

![Central differences against h squared, extrapolated to zero](../_static/tail.svg)

*Third derivative of $\sin x$ at $x=0$, which is exactly $-1$. The estimates lie on a straight line against $h^2$. Its value at $h=0$ is the correct derivative.*

```python
from irrephon import central_difference, quadratic_tail

steps = np.array([0.1, 0.2, 0.3, 0.4])
x = np.array([1.0])
values = np.array([central_difference(np.sin, [x, x, x], h) for h in steps])
tail = quadratic_tail(steps, values)
print(values.ravel().round(4))       # third derivative of sin at 0 is -1
print(tail.intercept.round(3))
```

```text
[-0.995  -0.9802 -0.9559 -0.9227]
[-1.]
```

If the values of a real calculation follow a straight line against $h^2$, the amplitudes are in the right range. Scatter at small $h$ usually comes from noise, which the division by $h^r$ amplifies. A smooth curvature at large $h$ indicates terms of order $h^4$ and higher. A single point far from the line can also be a failed calculation. `quadratic_tail` can also select a subset of the steps by the criterion of Fu's paper. It keeps the subset of at least four steps that fits a line best, but does not know why a point deviates. Look at the discarded steps yourself.

## Fitting and its quality

There are usually more equations than unknowns. The coefficients solve the [least-squares problem](linear-algebra.md#more-equations-than-unknowns) $\min_d\|Cd-y\|$. Three quantities measure the quality of the result. All three are needed.

* **Residual.** $\|Cd-y\|/\|y\|$ measures how well symmetry-allowed derivatives of order $N$ describe the data. A large value points to wrong forces, too few steps or a wrong crystal.
* **Condition number.** The ratio $c=s_{\max}/s_{\min}$ of the singular values of $C$ bounds the amplification of relative errors, $\|\delta d\|/\|d\|\lesssim c\,\|\delta y\|/\|y\|$. It is large if a combination of the derivatives has almost no effect on the forces. A coefficient can be poorly determined even if the residual is small.
* **Noise gain.** For independent force errors of standard deviation $\sigma$, coefficient $i$ has the standard deviation $\sigma\,g_i$. The code reports $g_i$ as `noise_gain`, including the factor $h^{-r}$.

A **holdout** measurement is not used in the fit. Comparing it with the prediction of the fit tests all steps together. `write_order_inputs` includes one in the full supercell by default, and `holdout_seed=None` leaves it out.

## Truncation of the mesh

One error does not appear in any of these quantities. A mesh determines the tensors only at its own wavevectors. This is equivalent to knowing the *sum* of a real-space force constant over all its periodic images in the supercell. Interactions longer than about half the supercell are therefore added to shorter ones. A fit can be exact on the mesh and wrong elsewhere. Only a comparison of meshes, or a displacement in a larger cell, tests this. [Chapter 4](4-interpolation.md) explains the interpolation between the mesh points.

## Summary

* Use the smallest supercell that contains the wavevectors.
* Forces depend linearly on the irreducible derivatives. The rank of the design matrix shows in advance whether a design determines all of them.
* Use central differences at several amplitudes and extrapolate to zero.
* Check residual, condition number, noise gain and a holdout. Compare meshes to test the range of the forces.

## Exercises

1. How many cells does the smallest supercell for $q=(\frac13,\frac13,0)$ have? This is the point $K$ of graphene. And for $q=(\frac12,\frac14,0)$?
2. The error of a derivative is $bh^2+\sigma/h^r$. Find the amplitude with the smallest error. Take $r=2$, $b=40\ \mathrm{eV/Å^5}$ and $\sigma=10^{-4}\ \mathrm{eV/Å}$.
3. How many force calculations does the HS-BID design above need for five amplitudes? Each pattern stands for one repeated direction.
4. A colleague fits a $2\times2\times2$ mesh with a residual of $10^{-6}$ and concludes that the dispersion is converged. What is missing?

<details>
<summary>Solutions</summary>

**1.** Three cells, and four cells.

**2.** Setting the derivative $2bh-r\sigma h^{-r-1}$ to zero gives $h=(r\sigma/2b)^{1/(r+2)}$. With the numbers, $h=(2.5\times10^{-6})^{1/4}=0.040\ \mathrm{Å}$. This is the case drawn in the figure.

**3.** A cubic term needs $r=2$ derivatives. A repeated direction has three distinct structures, $+2h$, $0$ and $-2h$, and the undisplaced one is shared by all amplitudes in the same cell. Three patterns with five amplitudes and two displaced structures give 30 calculations. The undisplaced crystal adds one for each of the two supercells, so the total is 32.

**4.** The residual only shows that the forces in this supercell are described well. Force constants longer than half the supercell are added to shorter ones, which the residual does not show. A larger mesh or a holdout in a larger cell is needed.

</details>
