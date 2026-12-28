# Interpolation at any order

A fit gives the energy derivatives at the wavevectors of a mesh. This guide explains how to evaluate them at any other wavevector, for any order $N$.

**Before you start.** Read [From the mesh to real space](theory/4-interpolation.md#from-the-mesh-to-real-space). It explains why a force constant is assigned to the closest copy of an atom and what an anchor is.

**In short.** Create `OrderInterpolator(model, coefficients)` and call `tensor(points)` with $N$ wavevectors that add up to a vector of integers. If you need only a few displacement patterns, use `contract`, which avoids building the whole tensor. The interpolation is exact on the mesh. Between mesh points its error depends on the range of the forces, so compare two meshes.

## Usage

`model4` is an `OrderMesh` of order 4 and `coefficients4` the fitted vector, `fit.coefficients` after `plan.measure` or `result.fit.coefficients` after `fit_order_manifest`. In this example `u` is the displacement pattern of a mode at $q$, a vector of length $3n_a$, and `engine` is a [`SelfEnergy`](SELF_ENERGY.md) object.

```python
import numpy as np
from irrephon import OrderInterpolator

fc4 = OrderInterpolator(model4, coefficients4)
q = np.array([0.13, -0.07, 0.0])
p = np.array([0.21, 0.06, 0.0])
incoming = [-q, q, -p, p]
phi = fc4.tensor(incoming, packing="weighted")
block = fc4.contract(incoming, [u.conj(), u], packing="weighted")
shift = engine.shifts(q, 300, epsilon=0.1, quartic=fc4)
```

* `tensor` returns the energy derivatives per primitive cell in $\mathrm{eV}/\mathrm{Å}^N$. The Cartesian indices run over $x,y,z$ within each atom. Masses, eigenvectors and the factor $1/N!$ are not included.
* `contract` multiplies the first legs by the given vectors, in order, and leaves the other legs free. It does not conjugate the vectors, so pass the conjugates where you need them.
* `packing` selects one of the methods [below](#choice-of-the-anchor). `"weighted"` is the default of `SelfEnergy`.
* `OrderInterpolator.from_tensors(model, data)` takes a tensor from another source. `data` maps every ordered tuple of the mesh to its tensor. The code checks permutation symmetry, time reversal and the acoustic sum rule, but not the space group.

## Unfolded force constants

`real_space` returns the force constants of one cluster of atoms as an array with one Cartesian axis per atom:

```python
fc4.real_space([0, 1, 0, 1], [[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]])  # shape (3, 3, 3, 3)
```

The first argument lists the atoms, counted from zero, and the second their cells. The shares of equally close copies are included. A common translation of all atoms does not change the result. The function is meant for looking up single clusters and is slow for many.

## Choice of the anchor

The interpolation needs a reference atom, the anchor, from which the closest copies of the other atoms are determined. All choices agree on the mesh. Between the mesh points they differ if the interactions reach the boundary of the supercell.

| `packing` | Method | Permutation symmetry | Acoustic sum rule | `real_space` |
|---|---|---|---|---|
| `"first"` | The first atom is the anchor, as in Fu's paper | can be violated | can be violated | yes |
| `"mean"` | Average over the $N$ possible anchors | exact | can be violated | no |
| `"weighted"` | Average with weights that depend on the wavevectors | exact | exact | no |
| `"projected"` | Average, then projection of the uniform translations | exact | exact | yes |
| `"symmetric"` | Like `"first"` if the anchor does not matter, otherwise like `"projected"`. The default | exact | exact | yes |

**Which one to use.** For phonon interactions use `"weighted"`, the default of `SelfEnergy`. It keeps the leading coupling of long acoustic waves, which the projection can remove. In a [test on graphene](../dft/graphene/packing_comparison/README.md) the projection removed the first area derivative along the symmetric path. For force constants in real space use the default, `"symmetric"`. To add contributions from several models use `"projected"`, which is the same linear operation for every input. `"mean"` is useful for finding out what the projection changes.

**Weighted average.** The weight of leg $i$ is proportional to $\sum_L\sin^2(\pi q_i\cdot L)$. To choose the lattice vectors $L$, count two of them as equivalent if they differ by twice a lattice vector. Besides the class that contains zero there are seven classes, and the sum runs over the shortest vectors of each. A leg at $\Gamma$ has the weight zero if another leg is away from $\Gamma$, and the acoustic sum rule follows. If all wavevectors approach $\Gamma$ together, the weights depend on the direction of approach. The weights have no finite range in real space, so `real_space` does not support them.

**Projection.** Let atom $b$ be the reference, and let $w_{b\kappa}(q)$ be the phase of atom $\kappa$, averaged over all $n$ cells with the closest copies relative to $b$. Every leg of the tensor is multiplied by

$$
P_b(q)=\Bigl[\mathbf 1-\frac{w_b(q)\,w_b(q)^\dagger}{n_a}\Bigr]\otimes\mathbf 1_3 ,
$$

and the results are averaged over the $n_a$ reference atoms. At mesh points other than $\Gamma$ the phases add up to zero and $P_b=\mathbf 1$. At $\Gamma$ all $w_{b\kappa}=1$ and $P_b$ removes the uniform translations, which the fitted tensor does not contain. The values on the mesh therefore do not change. Between mesh points the projection enforces the acoustic sum rule for any wavevectors of the other legs. It extends the range of the force constants by a difference of two closest copies per leg.

The `"symmetric"` packing ignores force constants below $10^{-13}$ of the largest when it decides whether the anchor matters.

## Real-space representation

The inverse Fourier transform fixes the first atom in cell 0 and transforms the other $N-1$ legs, with a factor $1/n$ for each. The result is real and has $n^{N-1}(3n_a)^N$ entries.

| Attribute | Content |
|---|---|
| `blocks` | Force constants, with alternating site and Cartesian axes. A site index is the cell index times $n_a$ plus the atom index |
| `cells` | Lattice vectors of the cells |
| `images`, `offsets`, `counts` | Closest copies for each pair of atoms. The list of a pair starts at `offsets` and has the length `counts` |

The copies are stored for pairs and not for whole clusters, which keeps the lists short.

## Large meshes

By default an array may have up to 50 million entries, set by `max_elements`. For larger tensors `backend="auto"` changes from the dense to the blocked storage. The results are the same.

* `backend="dense"` stores the complete array described above.
* `backend="blocked"` stores each unordered list of the $N-1$ free cells only once, with all atoms and directions. A permutation of the cells gives the same force constants with permuted axes. This leaves $\binom{n+N-2}{N-1}(3n_a)^N$ entries. In this mode `blocks` has a different layout, so use `real_space` to read force constants.

The limit applies to single arrays. The process needs additional memory for work arrays and for the symmetry basis, which can be the larger part. The blocked mode deletes each basis after use, which saves memory and costs time if it is needed again. For a separate projection, `model.project(representatives, cache_basis=False)` does the same.

The table shows the construction of interpolators for graphene from an analytic bond model, each in a separate process on macOS. The error is the largest deviation from the exact tensor at one random set of wavevectors between the mesh points.

| Order | Mesh | Storage | Dense entries | Stored real entries | Peak memory ($\mathrm{MiB}$) | Time ($\mathrm{s}$) | Largest error |
|---:|---|---|---:|---:|---:|---:|---:|
| $4$ | $3\times3$ | dense | $944{,}784$ | $944{,}784$ | $105.5$ | $0.10$ | $8.90\times10^{-16}$ |
| $4$ | $3\times3$ | blocked | $944{,}784$ | $213{,}840$ | $87.5$ | $0.06$ | $5.39\times10^{-16}$ |
| $5$ | $3\times3$ | auto, then blocked | $51{,}018{,}336$ | $3{,}849{,}120$ | $284.9$ | $1.77$ | $5.80\times10^{-16}$ |
| $5$ | twice $K$ | auto, then blocked | $161{,}243{,}136$ | $10{,}614{,}240$ | $556.3$ | $6.35$ | $1.29\times10^{-15}$ |

These runs start from tensors. Starting from all $16{,}355$ coefficients of the fifth-order $3\times3$ mesh takes $2{,}743\ \mathrm{MiB}$, nearly all of it for the symmetry basis. To repeat the measurements, run these commands one at a time in a copy of the repository:

```sh
python -m benchmarks.check_order_memory --order 4 --backend dense
python -m benchmarks.check_order_memory --order 4 --backend blocked
python -m benchmarks.check_order_memory
python -m benchmarks.check_order_memory --mesh 2K
python -m benchmarks.check_order_memory --source model
python -m benchmarks.check_order_memory --source random
```

## Tests and limits

```sh
python -m unittest tests.test_order_interpolate tests.test_self_energy
```

* **Resolved interactions.** For springs between nearest neighbours on the $K$ mesh of graphene, the interpolated fourth and fifth derivatives agree with the exact ones to $4.4\times10^{-15}$ and $8.0\times10^{-15}$. The tests also cover a skew cell, three-body forces and nonsymmorphic crystals.
* **Unresolved interactions.** The next table uses a random tensor with the allowed symmetry, whose interactions reach the supercell boundary. It lists the largest violation of permutation symmetry and of the acoustic sum rule between the mesh points.

| Order | Packing | Permutation | Acoustic sum rule |
|---|---|---:|---:|
| $4$ | `"first"` | $0.1313$ | $0.2197$ |
| $4$ | `"symmetric"` | $3.11\times10^{-17}$ | $7.0\times10^{-18}$ |
| $5$ | `"first"` | $0.2698$ | $0.2056$ |
| $5$ | `"symmetric"` | $3.11\times10^{-17}$ | $7.0\times10^{-18}$ |

Exact symmetry does not mean that the interpolated values are accurate. If the supercell is too small, they depend on the packing, and only a larger supercell helps. Compare supercells before you use the interpolated values. The interpolation does not enforce rotational invariance and does not treat dipole interactions separately.
