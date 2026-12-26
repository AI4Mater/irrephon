# 3. Measurement

The irreducible derivatives are found by displacing atoms in supercells and computing forces. This chapter explains which supercells and displacements to use and how errors enter the result.

## Smallest supercell

A displacement with wavevector $q$ needs a supercell with $S^Tq\in\mathbb Z^3$. Let $\mathcal L$ be the smallest integer that makes $\mathcal Lq$ integral. The smallest supercell has

$$
|\det S|_{\min}=\frac{\mathcal L}{\gcd(\mathcal Lq_1,\mathcal Lq_2,\mathcal Lq_3,\mathcal L)}=\mathcal L
$$

cells. For example, $q=(\tfrac12,\tfrac12,0)$ needs 2 cells and not the 8 cells of a 2×2×2 supercell. A tuple of order $N$ has $N-1$ independent wavevectors. Stack the integers $\mathcal Lq$ as rows of a matrix and let $s_1,s_2,s_3$ be its invariant factors from the Smith normal form, with zeros for missing ones. With $\gcd(\mathcal L,0)=\mathcal L$, a missing factor contributes 1 to the product. Then

$$
|\det S|_{\min}=\prod_{i=1}^3\frac{\mathcal L}{\gcd(\mathcal L,s_i)} .
$$

```python
import numpy as np
from irrephon.supercell import minimum_supercell_waves

for waves in ([[0.5, 0.5, 0]], [[0.25, 0.25, 0]], [[0.5, 0, 0], [0, 0.5, 0]]):
    print(waves, round(abs(np.linalg.det(minimum_supercell_waves(waves)))))
```

```text
[[0.5, 0.5, 0]] 2
[[0.25, 0.25, 0]] 4
[[0.5, 0, 0], [0, 0.5, 0]] 4
```

The cost of a density functional calculation grows roughly as the second to third power of the number of atoms. Measuring each orbit in its own smallest cell can save much time.

## Forces as linear equations

Take a displacement pattern $u_{R\kappa}$ and scale it by an amplitude $h$. Differentiate the force on one atom $N-1$ times along patterns $u^{(1)},\ldots,u^{(N-1)}$. With the Fourier convention of [chapter 1](1-lattice-dynamics.md#fourier-convention) the result is

$$
\frac{\partial^{N-1}F_{R\kappa\alpha}}{\partial h_1\cdots\partial h_{N-1}}
=-\sum_{q_1+\cdots+q_N\in\mathbb Z^3} D_{q_1\cdots q_N}\big[u^{(1)}_{q_1},\ldots,u^{(N-1)}_{q_{N-1}},\,\cdot\,\big]_{\kappa\alpha}\;e^{-2\pi i\,q_N\cdot R} .
$$

The right side is linear in $D$ and hence in the irreducible derivatives $d$. Stacking all force components of all patterns gives

$$
y=C\,d .
$$

The **design matrix** $C$ depends only on symmetry and on the chosen patterns. PRB derives it with the chain rule. The derivatives are determined if the rank of $C$ equals their number, and the code verifies this before any calculation is run.

One supercell force calculation returns $3n_an$ numbers, so a single pattern can determine many derivatives at once.

## Designs

| Name | Idea | Trade-off |
|---|---|---|
| **LID**, lone irreducible derivatives | Each measurement probes as few derivatives as possible | Transparent and well conditioned, but many calculations |
| **SS-BID**, single supercell, bundled | Generic patterns in the full mesh supercell probe all derivatives together | Fewest patterns, but every run is large |
| **HS-BID**, hierarchical supercells, bundled | Bundled patterns in the smallest cell of each group of orbits | Usually much cheaper than SS-BID. Recommended with DFT |
| **MIN-BID** | Searches pattern counts for the lowest estimated cost | Cheapest estimate, sometimes with worse conditioning |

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

## Finite differences

The derivative with respect to $h$ is approximated by a **central difference**. For $r$ directions $u_1,\ldots,u_r$, repeated or not,

$$
\Delta_h F=\frac1{(2h)^r}\sum_{s_1,\ldots,s_r=\pm1}s_1\cdots s_r\;F\big(h\,[s_1u_1+\cdots+s_ru_r]\big)
=F^{(r)}+b\,h^2+O(h^4).
$$

Even orders in $h$ survive because the stencil is symmetric. For one repeated direction the $2^r$ corners collapse to $r+1$ distinct structures. The atoms then move by up to $rh$, not $h$.

Two errors compete.

* **Truncation.** The term $bh^2$ comes from derivatives of order $N+2$. It grows with $h$.
* **Noise.** A force error $\sigma$ from incomplete electronic convergence is divided by $h^r$. It grows as $h$ shrinks.

Their sum is smallest near $h\sim(\sigma/|b|)^{1/(r+2)}$. Higher orders need larger displacements and more accurate forces.

With several amplitudes, the known form $a+bh^2$ is fitted and extrapolated to $h=0$. This is the quadratic **error tail**. Seeing it in the data is good evidence that the amplitudes are in the right range. `quadratic_tail` can also select a subset of the steps by the criterion of PRB, which discards amplitudes that are too small or too large.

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

## Fitting and its quality

The coefficients solve the least-squares problem $\min_d\|Cd-y\|$. Three diagnostics matter, and none replaces the others.

* **Residual.** $\|Cd-y\|/\|y\|$ measures how well symmetry-allowed derivatives of order $N$ describe the data. A large value points to wrong forces, too few steps or a wrong crystal.
* **Condition number.** The ratio $c=s_{\max}/s_{\min}$ of the singular values of $C$ bounds the amplification of relative errors, $\|\delta d\|/\|d\|\lesssim c\,\|\delta y\|/\|y\|$. A small residual does not exclude a poorly determined coefficient.
* **Noise gain.** For independent force errors of standard deviation $\sigma$, coefficient $i$ has the standard deviation $\sigma\,g_i$. The code reports $g_i$ as `noise_gain`, including the factor $h^{-r}$.

A **holdout** measurement is not used in the fit. Predicting it tests everything together. `write_order_inputs` always includes one.

## Truncation of the mesh

A mesh determines the tensors only at its own wavevectors. This is equivalent to knowing the *sum* of a real-space force constant over all its periodic images in the supercell. Interactions longer than about half the supercell fold back onto shorter ones. Therefore a fit can be perfect on the mesh and wrong elsewhere. Only a comparison of meshes, or a displacement in a larger cell, tests this. [Chapter 4](4-interpolation-strain.md) continues from here.
