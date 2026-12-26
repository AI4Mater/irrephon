# Interpolation at any order and compact real-space packing

A fit gives the energy derivatives at the wavevectors of a mesh. This guide shows how to evaluate them at any other wavevector, for any order $N$.

**Before you start.** Read [From the mesh to real space](theory/4-interpolation-strain.md#from-the-mesh-to-real-space). It explains why a spring is assigned to the closest copy of an atom and what an anchor is. For cubic terms only, the [cubic guide](GRUNEISEN.md) is simpler.

**In short.** Create `OrderInterpolator(model, coefficients)` and call `tensor(points)` with $N$ wavevectors that add up to a vector of integers. If you need only a few displacement patterns, use `contract`, which avoids building the whole tensor. The interpolation is exact on the mesh. Between mesh points its error depends on the range of the forces, so compare two meshes.

## Usage

Use fitted real coefficients with the same `OrderMesh` that defined their basis. Each of the $N$ legs has one incoming reduced wavevector. The sum must be integral. Cartesian indices run over $x,y,z$ within each atom. Values are energy derivatives per primitive cell in $\mathrm{eV}/\mathrm{Å}^N$ with the positive Fourier sign on displacements. Supply masses, normal-coordinate factors and energy factorials separately. The example specifies weighted anchors to match the default quartic loop in `SelfEnergy`. Here `u` is a displacement pattern at $q$ and `engine` is the [self-energy calculator](SELF_ENERGY.md).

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

Here `u` is a Cartesian vector of length three times the number of atoms. The contraction consumes the first $k$ vectors in order and leaves the other axes free. All products are bilinear. Choose any needed conjugations explicitly. The example's `engine` is a compatible `SelfEnergy` object. The exact mesh tuple interface remains available for larger models.

## Unfolded force constants

Use `fc4.real_space([0,1,0,1], [[0,0,0],[1,0,0],[0,0,0],[1,0,0]])` for the Cartesian block on a particular four-site cluster. Atom indices are zero-based. Cell indices are signed primitive translations. The result has shape $(3,3,3,3)$ and contains the image weights. A common lattice translation leaves the block unchanged. For one selected cluster this evaluates the filter by convolving differences of image lists on demand, so the calculation is independent of any reciprocal sampling grid used to query the interpolator. Each extra filter leg can move its original site by a difference of two shortest images. The explicit cluster lookup prioritizes low memory over throughput.

## Real-space representation

For $m$ mesh points, fix the first leg at cell zero. Fourier invert the $N-1$ free legs with one factor of $1/m$ each. The resulting real `blocks` have alternating site and Cartesian axes. The anchor site ranges over the primitive basis. Every free site index is cell index times atom count plus basis index. The `cells` array uses integer translations. Each pair shares a shortest-image list in `images`, starting at `offsets` with length `counts`. Ties share equal weight. This factorization avoids expanding the Cartesian product of tied positions.

* `packing="first"` evaluates this anchored expansion and reproduces the existing cubic first-anchor convention.
* `packing="weighted"` uses the reciprocal-space weighting of `CubicInterpolator.tensor(..., average=True)` extended to all $N$ legs. Each anchor receives a normalized sum of squared sines over the shortest vectors of every nonzero lattice parity class. A $\Gamma$ leg has zero anchor weight when any other leg is away from $\Gamma$. The non-anchor acoustic sum then vanishes. This preserves exchange and translations. Simultaneous approach of all legs to $\Gamma$ can yield direction-dependent slopes. The weights generally have infinite Fourier support, so `real_space` rejects this mode.
* `packing="mean"` averages the $N$ choices equally with no acoustic filter. It preserves permutation symmetry and can violate the translation sum off mesh. Use it to diagnose the projection separately. `real_space` accepts `"first"`, `"symmetric"` and `"projected"`, and rejects `"mean"` and `"weighted"`.
* `packing="symmetric"` is the default for finite-support real-space replay and its matching Fourier transform. Consistent unique shortest images on all significant clusters let every leg serve as anchor with identical output. Otherwise the code averages the $N$ anchor choices, puts the output axes back in input order and applies the acoustic correction below.
* `packing="projected"` always applies the symmetric construction. Use this fixed linear map for comparing or summing separate contributions to a model. Automatic detection in symmetric mode ignores blocks below a relative threshold of $10^{-13}$ and can choose different packing for different inputs.

For long-wavelength acoustic vertices select `packing="weighted"` explicitly. On the [archived graphene test](../dft/graphene/packing_comparison/README.md) the finite projection removed the physical first area slope along the symmetric phonon path. Compare mesh sizes before using interpolated derivatives. The following finite-support construction applies to symmetric and projected modes.

For reference site $b$, let $w_{bi}(q)$ be the mean phase over all $m$ cells for free atom $i$, using the tied images relative to $b$. With a primitive basis of size $a$, apply the following operator independently to every leg, using the same $b$ on all legs. Average the resulting tensors over $b$.

$$
P_b(q)=\bigl[I-w_b(q) w_b(q)^\dagger/a\bigr]\otimes I_3.
$$

At nonzero mesh points the characters sum to zero. At $\Gamma$ the weights are all one, so the operator removes a uniform translation. Every fitted mesh value already satisfies this condition. The operation therefore preserves the entire input mesh and enforces the acoustic sum rule for arbitrary momenta on the other legs. It is an orthogonal projection at $\Gamma$. At generic $q$ it is a finite Fourier filter. Because each phase product uses only differences of two finite image vectors, the result has finite real-space support. The correction can extend the range beyond the original shortest images. The stored blocks and image lists together with these filters define the packed tensor.

Averaging the anchors preserves exchange of incoming legs and their Cartesian axes. Averaging over reference sites preserves the symmetry of the crystal compatible with the measurement supercell. Choosing a different primitive basis or wrapping atoms requires transforming reduced momenta and the corresponding cell phases. Image ties use physical Cartesian distances.

## Scope and cost

The symmetric correction is a package extension. Off-mesh values depend on image assignments when the supercell folds multiple interactions together. Compare supercells to establish convergence. This construction enforces translations and permutations. Rotational sum rules and long-range electrostatic derivatives require separate treatment.

For $m$ mesh points and $d$ Cartesian coordinates the dense inverse uses $m^{N-1}d^N$ entries per grid. The default ceiling is 50 million entries per transform array. The blocked algorithm described below takes over automatically at this threshold. Allow additional memory for complex work arrays and the symmetry basis. For two-atom graphene on the three-point $K$ mesh the stored quintic real array occupies $5{,}038{,}848$ bytes. Large meshes can exceed the limit even if their irreducible derivative count is modest. Use `OrderInterpolator.from_tensors(model, data)` for a mapping containing every ordered momentum tuple. The reader checks the momentum grid, permutation symmetry, time reversal and acoustic sum rule. Imported tensors are assumed to obey space-group covariance.

Run `python -m unittest tests.test_order_interpolate tests.test_self_energy`. These tests include a skew cell, exact bond models, nonsymmorphic operations, Cartesian tensor contractions and a direct real-space symmetry check by Fourier inversion.

## Bounded inverse for large arrays

With $m$ momenta, $d$ Cartesian coordinates and $N$ legs, the old dense grid has $m^{N-1}d^N$ entries. `backend="auto"` retains dense ordering for small inputs and switches to `"blocked"` when this exceeds `max_elements`. Pass `backend="dense"` to require the original array layout. Use `backend="blocked"` explicitly for early compression. These are storage choices. Both support the same packing conventions and all tensor, mode and cluster queries.

1. Store only sorted momentum tuples including the anchor. Repeated labels must be symmetric in the associated Cartesian axes. The fitted path requests these representatives directly. Full external tensor mappings still undergo checks for all permutations.
2. Expand component batches using the inverse leg shuffle and evaluate one finite Fourier transform per free axis. Each complex work grid has at most $524{,}288$ elements unless a single component already exceeds that number. The chunk size also respects the user limit.
3. Keep one real tensor for each sorted tuple of free cells. Exchanging cells also exchanges the corresponding Cartesian axes. This leaves $\binom{m+N-2}{N-1}d^N$ stored real entries. Incoming and outgoing sorting use the same physical leg symmetry with different anchor rules.
4. Reconstruct one anchor atom and one first free translation at a time. The method checks the size of the persistent array, each expanded slab and a one-component transform before starting. `max_elements` bounds array length. Total resident memory includes additional NumPy and symmetry workspaces. The real-space `blocks` array in blocked mode is indexed by the sorted free-cell combination followed by $N$ primitive Cartesian indices. Use `real_space` for image-weighted force constants.

The blocked coefficient path requests `OrderMesh.tensors(..., cache_basis=False)`. It releases newly built QR bases between orbits. Previously cached bases remain owned by the caller. For a separate projection use `model.project(representatives, cache_basis=False)`. Rebuilding a discarded basis costs time. Large orbit QR workspaces, dense measurement designs, existing caller-owned tensors and full Cartesian output can independently dominate memory.

### Memory and time

Separate local Python processes on macOS, reported by getrusage, including interpreter, model, input generation and queries. The analytic source generates ordered arrays as views of unique blocks from a graphene bond polynomial. Each probe checks one representative from every space-group orbit and one random momentum-conserving point away from the grid. Timings below cover construction of the interpolator only.

| Order | Mesh | Algorithm | Dense entries | Stored real entries | Peak RSS MiB | Build seconds | Largest off-mesh component error |
|---:|---|---|---:|---:|---:|---:|---:|
| $4$ | $3\times3$ | dense | $944{,}784$ | $944{,}784$ | $105.5$ | $0.10$ | $8.90\times10^{-16}$ |
| $4$ | $3\times3$ | blocked | $944{,}784$ | $213{,}840$ | $87.5$ | $0.06$ | $5.39\times10^{-16}$ |
| $5$ | $3\times3$ | auto, then blocked | $51{,}018{,}336$ | $3{,}849{,}120$ | $284.9$ | $1.77$ | $5.80\times10^{-16}$ |
| $5$ | twice $K$ | auto, then blocked | $161{,}243{,}136$ | $10{,}614{,}240$ | $556.3$ | $6.35$ | $1.29\times10^{-15}$ |

The fitted-coordinate $3\times3$ quintic run exercised all $16{,}355$ parameters on 27 orbits. Projection and reconstruction together peaked at 2,743 MiB, including 2,711 MiB already seen during preparation. This run recovered the off-mesh analytic tensor within $5.3\times10^{-13}$. Independent random coefficients replayed the orbit samples within $2.42\times10^{-13}$. The 12-point example uses analytic ordered input. The larger fitted QR problem remains a separate scaling challenge.

Run the following commands one process at a time. Timings vary with BLAS threads and hardware.

```sh
python -m benchmarks.check_order_memory --order 4 --backend dense
python -m benchmarks.check_order_memory --order 4 --backend blocked
python -m benchmarks.check_order_memory
python -m benchmarks.check_order_memory --mesh 2K
python -m benchmarks.check_order_memory --source model
python -m benchmarks.check_order_memory --source random
```

## Numerical checks

Using independent nearest-neighbour bond polynomials on graphene's three-point $K$ mesh, the off-mesh maximum absolute errors in the fourth and fifth derivatives were $4.4\times10^{-15}$ and $8.0\times10^{-15}$. These are analytic tests.

For a deliberately image-aliased allowed tensor (NumPy seed 1, standard normal coordinates, momentum seed 528 as in the tests), the following are maximum absolute component errors. Permutation cycles change both $q$ and output axes. The acoustic column sums over sites on the first leg at $\Gamma$.

| Order | Packing | Permutation | Acoustic |
|---|---|---:|---:|
| $4$ | First | $0.1313$ | $0.2197$ |
| $4$ | Symmetric | $3.11\times10^{-17}$ | $7.0\times10^{-18}$ |
| $5$ | First | $0.2698$ | $0.2056$ |
| $5$ | Symmetric | $3.11\times10^{-17}$ | $7.0\times10^{-18}$ |

Replaying all ordered mesh tuples on those two models gave maximum errors of $6.70\times10^{-16}$ for quartic and $1.50\times10^{-14}$ for quintic. The aliased test checks identities. The bond and three-site tests use explicit analytic tensors and check absolute off-mesh accuracy for resolved interactions.
