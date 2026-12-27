# Cubic ZrO₂ measurement benchmark

This is a symmetry and synthetic force benchmark for third-order energy derivatives on the 32-point fluorite mesh. No cubic values were fitted from VASP. The input geometry uses the dimensionless primitive lattice of `reproduce_prb.fluorite()`. A uniform lattice rescaling does not affect these counts.

Run from the workspace root.

```sh
python -m benchmarks.reproduce_cubic
python -m unittest tests.test_third_order
```

[Per-cell and per-triplet results](cubic_counts.txt) use the labels from Supplementary Tables IV–VI of [Fu et al.](https://doi.org/10.1103/PhysRevB.100.014303), pp. 10–11. G denotes Γ, D denotes Δ, and a minus sign denotes the negative arm. The source numbers are reference columns. The designs use computed tensor spaces and force maps. The HS-LID calculation uses the published ordered triplets to choose which leg to read as a force.

## Counting and tensor convention

The 1,024 ordered momentum-conserving triplets form 20 classes under spatial symmetry, permutations and simultaneous reversal. Two independent counts give **2,589 real parameters**.

1. [OrderMesh](../../irrephon/derivatives/order.py) at order 3 works with integer residues modulo the mesh determinant. It removes uniform translations on each Γ leg. Each little-group operation acts on all three tensor factors with the atom-dependent cell phases. Reversing all wavevectors conjugates the tensor. The real dimension is the trace of the stabilizer average on the real and imaginary components together. A projected, orthonormal basis is constructed for each representative and checked against that trace.
2. [real_space_count](../../benchmarks/reproduce_cubic.py) permutes the 96 sites for each of the 1,536 finite space-group operations, removes the rigid translation representation, then averages the symmetric-cube character $(\chi(g)^3 + 3\chi(g)\chi(g^2) + 2\chi(g^3))/6$.

Coordinates are Cartesian and unweighted. With $M$ primitive cells and $u_q=M^{-1}\sum_R e^{-2\pi i q\cdot R}u_R$, the cubic energy per primitive cell is

$$
E_3/M=\frac{1}{6}\sum_{q_1+q_2+q_3=G} T_{abc}(q_1,q_2,q_3)u_{q_1a}u_{q_2b}u_{q_3c}.
$$

The sum includes all ordered triplets, and repeated Cartesian indices are summed. Tensor entries are in eV/Å³. The basis coordinates can rotate within invariant spaces. Compare reconstructed tensors when conventions differ. The current mesh must be closed under the crystal point group.

## Force measurements

[Design and fitting code](../../irrephon/derivatives/design.py) uses forces ordered by cell, atom and Cartesian component. The mixed observable uses the four signed corners $h(\pm u\pm v)$ with the sign product and denominator $4h^2$. For a repeated direction $u=v$ it reduces to $[F(2hu)+F(-2hu)-2F(0)]/4h^2$. The two-evaluation budget assumes known equilibrium forces. All counts refer to one step before reuse. Multiple amplitudes and a zero-step extrapolation would be needed to assess finite-displacement bias.

| Method | Computed measurements | Supplement | Force evaluations for this design |
|---|---:|---:|---:|
| SS-BID | 10 | 10 | 20 |
| HS-BID | 55 | 54 | 110 |
| HS-LID | 850 | 900 | 3,400 mixed stencil corners |

SS-BID attains the counting bound $\lceil2589/(288-3)\rceil=10$. HS-BID assigns each class of triplets to the smallest supercell that holds it and groups equivalent cells. All patterns are then fitted together, so a large cell also constrains the coefficients of the smaller ones it contains. With the best of three random seeds the joint design matrix has condition number about 2,000. See [noise](#noise-and-extra-patterns) before choosing production displacements.

### The seven-pattern discrepancy

Thirteen of fourteen HS-BID rows match. For $(\Delta,\bar A,L_1)$, use the transpose of the printed Table VI cell in the package's column convention. Its eight points include six active arms, grouped in three distinct stars. Each repeated-direction force response has at most $6\times9=54$ real components. The energy restricted to this class is linear in each of the three star displacement groups separately. Contracting each group's force with its own displacement gives the same scalar by homogeneity. This gives two independent constraints for generic probes, so the rank is at most 52 per pattern. Rank cannot increase at a special choice of pattern since the matrix entries are polynomial in the displacements.

Seven repeated probes therefore give at most 364 of 378 unknowns. Three seeds reach exactly 364, and eight probes reach 378. Seven mixed probes also reach 378 but cost 28 evaluations using the four-corner stencil. This discrepancy applies to the specified separate-cell repeated-direction method. It does not rule out different measurement or reuse schemes.

### Lone probes

The [HS-LID selector](../../benchmarks/reproduce_cubic.py) of this benchmark uses the [fluorite partners](../../benchmarks/fluorite_modes.py) from the harmonic comparison, transported to each arm. It takes independent real standing waves on the second and third legs in basis order, retains a pair if it adds rank and projects the response onto the first leg and its negative. This removes contamination at other output wavevectors. Its 850 pairs are a constructive result, not a proof of optimality or a reproduction of Fu's exact probe ordering. Table IV gives 23 measurements and 80 evaluations for Γ,L,L. The source does not specify the reuse behind that row. The printed HS-LID evaluation column sums to 3,588.

## Using a force callback

```python
from benchmarks.reproduce_cubic import zirconia
from irrephon import design_order

model = zirconia()
plan = design_order(model, "HS-BID", trials=3, extra_patterns=1)
# The user-supplied callback takes the supercell matrix and a displacement array in Å
# and returns forces in eV/Å of the same shape.
fit = plan.measure(forces, (.01, .02, .03), select=False)
for indices, tensor in model.tensors(fit.coefficients):
    q_triplet = model.points[list(indices)]
```

The example amplitudes are trial values. Inspect the fitted slope and residual against the force precision. The [tests](../../tests/test_third_order.py) use a separate direct contraction of the ordered tensors to recover every ZrO₂ coefficient with each method. An independent diamond bond model checks all tensor entries against analytic derivatives, including nonsymmorphic phases and normalization. Additional checks cover rocksalt (33), graphene (12 on the K mesh and 121 on the in-plane 3 by 3 grid), and triclinic P1.

## Noise and extra patterns

`design_order(model, "HS-BID", extra_patterns=1)` adds one pattern to every cell beyond the smallest full-rank set. Run `python -m dft.zirconia.noise` to see the effect on this mesh. Each cell receives independent Gaussian noise scaled to the root mean square of its own differentiated response. The benchmark uses one synthetic coefficient vector and six draws at each noise level, the best of three design seeds, and a prediction for one random pattern on the full 96-atom cell. These figures do not measure VASP force noise.

| Patterns | Condition number | Response noise | Coefficient error | Predicted force error |
|---:|---:|---:|---:|---:|
| 55 | 2,026 | 0.1% | 2.406% | 2.494% |
| 55 | 2,026 | 0.3% | 7.218% | 7.481% |
| 69 | 89 | 0.1% | 0.322% | 0.329% |
| 69 | 89 | 0.3% | 0.967% | 0.986% |

The 14 extra patterns cost 25% more calculations and reduce the error by a factor of seven.

## Static VASP files

`write_order_inputs(plan, directory, steps)` writes one folder for every displaced structure of all cells, together with one independent pattern on the full mesh. `fit_order_manifest(plan, directory, steps)` reads the forces, fits the training patterns together and predicts that pattern. Geometries that occur more than once share a folder, including the undisplaced structure. The amplitude multiplies each direction separately, so the peak combined motion can exceed the step.
