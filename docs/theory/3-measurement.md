# 3. Measurement

**Which atoms should we displace, in which supercell and by how much, to measure the independent derivatives reliably and at low cost?**

A **pattern** tells us which way each atom moves and by what relative amount. A **force calculation** returns all the atomic forces for one arrangement. A **measurement** combines calculations to estimate one directional derivative of those forces. In the chain, one pattern measured at a positive and a negative amplitude gave two force calculations and one measurement. Repeating the pair at a smaller amplitude checks how close we are to the derivative at zero.

## Smallest supercell

Density functional calculations become expensive quickly. The time grows roughly as the second to third power of the number of atoms. The first rule is therefore to use the smallest supercell that holds the waves of interest.

A displacement with wavevector $q$ needs a supercell with $S^Tq\in\mathbb Z^3$. Write $q$ with a common denominator $\mathcal L$, the smallest integer that makes $\mathcal Lq$ integral. The smallest supercell has exactly

$$
|\det S|
$$

cells. To see why, label each primitive cell by the phase of the wave there. Translations that preserve the phase form the smallest repeating lattice for the wave. A reduced wavevector with least common denominator $\mathcal L$ generates exactly $\mathcal L$ distinct phases. One representative of each phase is needed.

At $X$, with reduced components $(\frac12,\frac12,0)$, the sign of the wave depends only on whether the sum of the first two cell indices is even or odd. The translations $(1,1,0)$, $(1,-1,0)$ and $(0,0,1)$ preserve this sign. Their determinant has magnitude 2. Thus two primitive cells suffice even though doubling all three axes would give eight.

For two waves, label each cell by a **pair** of phases. The waves $(\frac12,0,0)$ and $(0,\frac12,0)$ can independently change sign, so all four sign pairs occur. Taking only the largest denominator would give two cells and lose half the information.

<div class="lab" data-lab="shape">
<img src="../_static/shape.svg" alt="A tilted two-cell parallelogram repeats the checkerboard pattern of one wave.">
</div>

**Start at any dot and move by one of the two steps.** The dots are primitive cells in a plane of lattice indices. A sign tells you whether a displacement points along or against the starting arrow. The parallelogram is drawn in lattice coordinates, so its area counts primitive cells even for a skew crystal.

**Try it.** Select one wave and compare the square with the tilted cell. Then keep the tilted cell and switch to two waves. Read each sign separately. A step that reverses both signs preserves their product, but the supercell has to reproduce each wave individually.

A cubic term involves two independent wavevectors, since the third follows from momentum conservation. Both must fit in the same cell. In general, a tuple of order $N$ has $N-1$ independent wavevectors. Stack the integers $\mathcal Lq$ as rows of a matrix and let $s_1,s_2,s_3$ be its invariant factors, the diagonal of its Smith normal form, with zeros for missing ones. Then

$$
|\det S|
$$

where a missing factor contributes 1, because $\gcd(\mathcal L,0)=\mathcal L$. The Smith normal form is the integer version of diagonalizing a matrix. You do not have to compute it by hand:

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

Start with second order. Displace the atoms by the pattern $h\,u_{R\kappa}$. To first order in $h$ the force is the sum over all waves in the pattern,

$$
\frac{\partial F_{R\kappa\alpha}}{\partial h}=-\sum_q\big[\Phi(q)\,u_q\big]_{\kappa\alpha}\,e^{2\pi i\,q\cdot R}.
$$

The displacements are known because we chose them. The forces are known because we computed them. The unknown is $\Phi(q)$, and it enters *linearly*. Chapter 2 wrote it as $\sum_id_i\Theta_i$ with a few unknown numbers $d_i$. Each force component is thus one linear equation for the $d_i$.

At order $N$, differentiate the force $N-1$ times along patterns $u^{(1)},\ldots,u^{(N-1)}$. With the Fourier convention of [chapter 1](1-lattice-dynamics.md#fourier-convention),

$$
\frac{\partial^{N-1}F_{R\kappa\alpha}}{\partial h_1\cdots\partial h_{N-1}}
=-\sum_{q_1+\cdots+q_N\in\mathbb Z^3} D_{q_1\cdots q_N}\big[u^{(1)}_{q_1},\ldots,u^{(N-1)}_{q_{N-1}},\,\cdot\,\big]_{\kappa\alpha}\;e^{-2\pi i\,q_N\cdot R} .
$$

The dot marks the leg that belongs to the force. The formula is longer, but the message is the same: the unknown $D$ enters linearly. Stacking all force components of all patterns gives

$$
y=C\,d .
$$

The **design matrix** $C$ depends only on symmetry and on the chosen patterns. Fu's paper derives it with the chain rule. It can be computed before any force is known. The derivatives can be determined if the rank of $C$ equals their number, and the code verifies this before any calculation is run.

One supercell force calculation returns $3n_an$ numbers, so a single pattern can determine many derivatives at once.

## Designs

How should the patterns be chosen? Suppose you want the weights of three coins. You can weigh them one at a time, or weigh several combinations and solve for the single weights. For forces the second way has a great advantage, because one "weighing" returns not one number but the force on every atom.

<div class="lab" data-lab="bundle">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*The four atoms of the two-cell chain from [chapter 0](0-chain.md#measuring-them), with its three unknown stiffnesses. The errors assume a step of $0.01\ \mathrm{Å}$ and a random force error of $0.001\ \mathrm{eV/Å}$.*

**Try it.** Move one atom. Which stiffness stays unknown, and why? Then find displacements that determine all three numbers with similar errors. A plan can have full rank and still be poor: set one amplitude to 0.05 and look at its error.

| Name | Idea | Trade-off |
|---|---|---|
| **LID**, lone irreducible derivatives | Each measurement probes as few derivatives as possible | Transparent and well conditioned, but many calculations |
| **SS-BID**, single supercell, bundled | Generic patterns in the full mesh supercell probe all derivatives together | Fewest patterns, but every run is large |
| **HS-BID**, hierarchical supercells, bundled | Bundled patterns in the smallest cell of each group of orbits | Usually much cheaper than SS-BID. Recommended with DFT |
| **Overbundled HS-BID** | Larger cells also measure what fits in smaller ones | Fewest calculations, sometimes with worse conditioning |

Fu et al. (2019) introduced these names. In cubic $\mathrm{ZrO}_2$ their plain HS-BID needs $8$ harmonic patterns, and overbundling reduces them to $6$. In `design_order` the option is `overbundle`. It is on for harmonic force constants and off at higher orders unless you ask for it. [Bandi and Marianetti (2023)](https://doi.org/10.1103/PhysRevB.107.174302) write BID for HS-BID, and LID$_0$ or LID$_1$ for LID with energies or forces, which are `derivative=0` and `derivative=1` here.

For phonons they also predict the number of patterns without a computer search. Suppose an irrep $\alpha$ of dimension $\ell_\alpha$ occurs $a_\alpha$ times at $\mathbf q$. Different irreps do not couple, so one pattern can contain all of them. Copies of the same irrep do couple, but copies placed on different partners can still share a pattern. The wavevector therefore needs

$$N_m=\max_\alpha\left\lceil\frac{a_\alpha}{\ell_\alpha}\right\rceil$$

patterns. If a symmetry operation takes $\mathbf q$ to a different wavevector $-\mathbf q$, the cosine and sine waves act as two more partners and $\ell_\alpha$ becomes $2\ell_\alpha$. At $\Gamma$ the three uniform translations are left out of $a_\alpha$. Adding the counts of all wavevectors in the irreducible zone gives plain HS-BID.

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
    plan = design_order(cubic, method)
    cells = [(m.cell.shape[0], len(m.directions)) for m in plan.measurements]
    print(method, plan.rank, "derivatives, (cells, patterns):", cells)
```

```text
SS-BID 33 derivatives, (cells, patterns): [(8, 1)]
HS-BID 33 derivatives, (cells, patterns): [(2, 1), (4, 2)]
```

Both plans find all 33 cubic derivatives of rocksalt on the $2\times2\times2$ mesh. SS-BID needs a single pattern in the supercell of 8 cells. The HS-BID plan shown here uses three patterns. Its largest supercell contains only four primitive cells. Which plan costs less depends on how the cost of a force calculation grows with the number of atoms.

<div class="lab" data-lab="hierarchy">
<img src="../_static/hierarchy.svg" alt="Minimum supercells of cubic ZrO2 in Fu Table II and relative DFT cost of SS-BID, HS-LID and overbundled HS-BID.">
</div>

*Left: the minimum supercells of cubic $\mathrm{ZrO}_2$ (PRB Table II, $52$ harmonic derivatives on a $32$-point mesh) compared with the $96$-atom full cell of SS-BID. Right: relative DFT cost assuming each force run scales as $N_{\mathrm{atoms}}^{\,p}$.*

**Try it.** Toggle **Overbundling** off and on: $\Gamma$ ($3$ atoms) fits inside the $L$ supercell ($6$ atoms), and $X$ ($6$ atoms) fits inside $A$ ($12$ atoms), cutting HS-BID from $16$ to $12$ runs at zero extra cost. Slide the DFT scaling exponent $p$ from $1.5$ to $3.0$ and watch the advantage of HS-BID over SS-BID grow from below ten to more than a hundred. At $p=2$ it is 14, which agrees with the order of magnitude quoted in the paper.

## Finite differences

A calculation gives the force at a finite displacement, and we need a derivative at zero. The simplest estimate for a first derivative is the **central difference**

$$
\frac{F(h)-F(-h)}{2h}=F'(0)+\tfrac16F'''(0)\,h^2+\cdots
$$

Using both signs removes the error of order $h$. For a higher derivative along $r$ directions $u_1,\ldots,u_r$, repeated or not, do this for each direction:

$$
\Delta_h F=\frac1{(2h)^r}\sum_{s_1,\ldots,s_r=\pm1}s_1\cdots s_r\;F\big(h\,[s_1u_1+\cdots+s_ru_r]\big)
=F^{(r)}+b\,h^2+O(h^4).
$$

Order $N$ of the energy needs $r=N-1$ derivatives of the force: $r=1$ for phonons and $r=2$ for cubic terms. Two different directions need four calculations. For one repeated direction the $2^r$ corners collapse to $r+1$ distinct structures. The atoms then move by up to $rh$, not $h$.

**Check the displacement before running a calculation.** For the cubic energy we need a second force derivative. Repeating the same direction gives the four signed sums $+2, 0, 0, -2$ in units of the step. The two zero entries have negative weights. For a step of $0.01\ \mathrm{Å}$ and a pattern whose longest atomic arrow has length one, the outer structures displace that atom by $0.02\ \mathrm{Å}$. The denominator is the square of $0.02\ \mathrm{Å}$. The resulting force derivative has units of $\mathrm{eV/Å^3}$. Its negative is the corresponding contraction of the cubic energy derivative.

### Choosing the amplitude

Two errors compete.

* **Truncation.** The term $bh^2$ comes from derivatives of order $N+2$. It grows with $h$.
* **Noise.** A force error $\sigma$ from incomplete electronic convergence is divided by $h^r$. It grows as $h$ shrinks.

![Truncation and noise errors against the displacement amplitude](../_static/error.svg)

*The two errors for a second derivative of the force. Their sum has a minimum.*

The sum is smallest near $h\sim(\sigma/|b|)^{1/(r+2)}$. Higher orders need larger displacements and more accurate forces.

<div class="lab" data-lab="step">
Interactive figure. Build the manual and open this page in a browser to use it.
</div>

*A single Morse spring. This is the simplest case, a first derivative of the force, so $r=1$ and the noise grows as $1/h$. Left: the force (grey), its true slope at zero (pale) and the slope estimated from two points (blue). The orange bars show the force error, not a random sample. Right: the two errors and their sum.*

**Try it.** Make $h$ small and watch the error bars become as large as the forces. Make it large and watch the blue line leave the pale one. Then reduce the force error by a factor of 1000. The best $h$ shrinks only by a factor of 10. Why? Compare with the formula above.

### The error tail

With several amplitudes we can do better than pick the best one. The form of the leading error is known, so fit $a+bh^2$ and read off the value at $h=0$. This is the quadratic **error tail**.

![Central differences against h squared, extrapolated to zero](../_static/tail.svg)

*Third derivative of $\sin x$ at $x=0$, which is exactly $-1$. The estimates lie on a straight line against $h^2$ and the line leads to the correct value.*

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

If the values of a real calculation follow a straight line against $h^2$, the amplitudes are in the right range. A curve that bends away at small $h$ shows noise. One that bends at large $h$ shows even higher orders. `quadratic_tail` can also select a subset of the steps by the criterion of Fu's paper, which discards amplitudes that are too small or too large.

## Fitting and its quality

There are usually more equations than unknowns. The coefficients solve the [least-squares problem](linear-algebra.md#more-equations-than-unknowns) $\min_d\|Cd-y\|$. How far can the result be trusted? Three diagnostics matter, and none replaces the others.

* **Residual.** $\|Cd-y\|/\|y\|$ measures how well symmetry-allowed derivatives of order $N$ describe the data. A large value points to wrong forces, too few steps or a wrong crystal.
* **Condition number.** The ratio $c=s_{\max}/s_{\min}$ of the singular values of $C$ bounds the amplification of relative errors, $\|\delta d\|/\|d\|\lesssim c\,\|\delta y\|/\|y\|$. In the picture of the coins, it is large if two weighings are nearly the same combination. A small residual does not exclude a poorly determined coefficient.
* **Noise gain.** For independent force errors of standard deviation $\sigma$, coefficient $i$ has the standard deviation $\sigma\,g_i$. The code reports $g_i$ as `noise_gain`, including the factor $h^{-r}$.

A **holdout** measurement is not used in the fit. Predicting it tests everything together. `write_order_inputs` always includes one.

## Truncation of the mesh

One error is invisible in all of these diagnostics. A mesh determines the tensors only at its own wavevectors. This is equivalent to knowing the *sum* of a real-space force constant over all its periodic images in the supercell. Interactions longer than about half the supercell fold back onto shorter ones. A fit can therefore be perfect on the mesh and wrong elsewhere. Only a comparison of meshes, or a displacement in a larger cell, tests this. [Chapter 4](4-interpolation-strain.md) continues from here.

## Summary

* Use the smallest supercell that holds the wavevectors.
* Forces depend linearly on the irreducible derivatives. The rank of the design matrix shows in advance whether a plan is complete.
* Use central differences at several amplitudes and extrapolate to zero.
* Check residual, condition number, noise gain and a holdout. Compare meshes to test the range of the forces.

## Exercises

1. How many cells does the smallest supercell for $q=(\frac13,\frac13,0)$ have? This is the point $K$ of graphene. And for $q=(\frac12,\frac14,0)$?
2. The error of a derivative is $bh^2+\sigma/h^r$. Find the amplitude with the smallest error. Take $r=2$, $b=40\ \mathrm{eV/Å^5}$ and $\sigma=10^{-4}\ \mathrm{eV/Å}$.
3. How many force calculations does the HS-BID plan above need for five amplitudes? Each pattern stands for one repeated direction.
4. A colleague fits a $2\times2\times2$ mesh with a residual of $10^{-6}$ and concludes that the dispersion is converged. What is missing?

<details>
<summary>Solutions</summary>

**1.** Three cells, and four cells.

**2.** Setting the derivative $2bh-r\sigma h^{-r-1}$ to zero gives $h=(r\sigma/2b)^{1/(r+2)}$. With the numbers, $h=(2.5\times10^{-6})^{1/4}=0.040\ \mathrm{Å}$. This is the case drawn in the figure.

**3.** A cubic term needs $r=2$ derivatives. A repeated direction has three distinct structures, $+2h$, $0$ and $-2h$, and the undisplaced one is shared by all amplitudes in the same cell. Three patterns with five amplitudes and two displaced structures give 30 calculations. The undisplaced crystal adds one for each of the two supercells, so the total is 32.

**4.** The residual only shows that the forces in this supercell are described well. Force constants longer than half the supercell are folded back, which the residual cannot show. A larger mesh or a holdout in a larger cell is needed.

</details>
