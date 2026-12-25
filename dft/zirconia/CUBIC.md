# Cubic ZrO₂ measurement benchmark

This is a symmetry and synthetic force benchmark for third-order energy derivatives on the 32-point fluorite mesh. No cubic values were fitted from VASP. The input geometry uses the dimensionless primitive lattice of `reproduce_prb.fluorite()`. A uniform lattice rescaling does not affect these counts.

Run from the workspace root.

```sh
python -m benchmarks.reproduce_cubic
python -m tests.test_cubic
```

[Per-cell and per-triplet results](cubic_counts.txt) use the labels from Supplementary Tables IV–VI of [Fu et al.](https://doi.org/10.1103/PhysRevB.100.014303), pp. 10–11. G denotes Γ, D denotes Δ, and a minus sign denotes the negative arm. The source numbers are reference columns. The designs use computed tensor spaces and force maps. The HS-LID calculation uses the published ordered triplets to choose which leg to read as a force.

## Counting and tensor convention

The 1,024 ordered momentum-conserving triplets form 20 classes under spatial symmetry, permutations and simultaneous reversal. Two independent counts give **2,589 real parameters**.

1. [CubicMesh](../../irrephon/cubic.py) works with integer residues modulo the mesh determinant. It removes uniform translations on each Γ leg. Each little-group operation acts on all three tensor factors with the atom-dependent cell phases. Reversing all wavevectors conjugates the tensor. The real dimension is the trace of the stabilizer average on the real and imaginary components together. A projected, orthonormal basis is constructed for each representative and checked against that trace.
2. [real_space_count](../../benchmarks/reproduce_cubic.py) permutes the 96 sites for each of the 1,536 finite space-group operations, removes the rigid translation representation, then averages the symmetric-cube character $(\chi(g)^3 + 3\chi(g)\chi(g^2) + 2\chi(g^3))/6$.

Coordinates are Cartesian and unweighted. With $M$ primitive cells and $u_q=M^{-1}\sum_R e^{-2\pi i q\cdot R}u_R$, the cubic energy per primitive cell is

$$
E_3/M=\frac{1}{6}\sum_{q_1+q_2+q_3=G} T_{abc}(q_1,q_2,q_3)u_{q_1a}u_{q_2b}u_{q_3c}.
$$

The sum includes all ordered triplets, and repeated Cartesian indices are summed. Tensor entries are in eV/Å³. The basis coordinates can rotate within invariant spaces. Compare reconstructed tensors when conventions differ. The current mesh must be closed under the crystal point group.

## Force measurements

[Design and fitting code](../../irrephon/cubic_design.py) uses forces ordered by cell, atom and Cartesian component. The repeated-direction observable is $[F(hu)+F(-hu)-2F(0)]/h^2$. The two-evaluation budget assumes known equilibrium forces. The callback measures them once per design when omitted. The mixed observable uses the four signed corners $h(\pm u\pm v)$ with the sign product and denominator $4h^2$. All counts refer to one step before reuse. Multiple amplitudes and a zero-step extrapolation would be needed to assess finite-displacement bias.

| Method | Computed measurements | Supplement | Force evaluations for this design |
|---|---:|---:|---:|
| SS-BID | 10 | 10 | 20 |
| HS-BID | 55 | 54 | 110 |
| HS-LID | 850 | 900 | 3,400 mixed stencil corners |

SS-BID attains the counting bound $\lceil2589/(288-3)\rceil=10$. HS-BID groups equivalent minimum cells and subtracts contributions from previously fitted smaller cells. It tries six seeded designs per group, preferring fewer patterns and then better conditioning. It makes no cross-volume overbundling assumption. The reported condition numbers are basis dependent. Even after this search the printed-cell design for $\bar W_2,L_2$ has condition number about 1,206. A noise study is needed before choosing production displacements.

### The seven-pattern discrepancy

Thirteen of fourteen HS-BID rows match. For $(\Delta,\bar A,L_1)$, use the transpose of the printed Table VI cell in the package's column convention. Its eight points include six active arms, grouped in three distinct stars. Each repeated-direction force response has at most $6\times9=54$ real components. The energy restricted to this class is linear in each of the three star displacement groups separately. Contracting each group's force with its own displacement gives the same scalar by homogeneity. This gives two independent constraints for generic probes, so the rank is at most 52 per pattern. Rank cannot increase at a special choice of pattern since the matrix entries are polynomial in the displacements.

Seven repeated probes therefore give at most 364 of 378 unknowns. Three seeds reach exactly 364, and eight probes reach 378. Seven mixed probes also reach 378 but cost 28 evaluations using the four-corner stencil. This discrepancy applies to the specified separate-cell repeated-direction method. It does not rule out different measurement or reuse schemes.

### Lone probes

The HS-LID selector uses the [fluorite partners](../../benchmarks/fluorite_modes.py) from the harmonic comparison, transported to each arm. It takes independent real standing waves on the second and third legs in basis order, retains a pair if it adds rank and projects the response onto the first leg and its negative. This removes contamination at other output wavevectors. Its 850 pairs are a constructive result, not a proof of optimality or a reproduction of Fu's exact probe ordering. Table IV gives 23 measurements and 80 evaluations for Γ,L,L. The source does not specify the reuse behind that row. The printed HS-LID evaluation column sums to 3,588.

## Using a force callback

```python
from benchmarks.reproduce_cubic import zirconia
from irrephon.cubic_design import bundled_design, hierarchical_designs, fit_hierarchy

model = zirconia()
plan = bundled_design(model)
# Each user-supplied force callback accepts a displacement array in Å
# and returns forces in eV/Å of the same shape.
steps = (.02, .04, .06)
y = plan.extrapolate(forces, steps).intercept
x, residual = plan.fit(y)
for indices, tensor in model.tensors(x):
    q_triplet = model.points[list(indices)]

designs = hierarchical_designs(model)
responses = [d.extrapolate(callback_for(d.cell.cell), steps).intercept for d, group in designs]
x_hs, residuals = fit_hierarchy(model, designs, responses)
```

The example amplitudes are trial values. Inspect the fitted slope and residual against the force precision. The [tests](../../tests/test_cubic.py) use a separate direct contraction of the ordered tensors to recover every ZrO₂ coefficient with each method. An independent diamond bond model checks all tensor entries against analytic derivatives, including nonsymmorphic phases and normalization. Additional checks cover rocksalt (33), graphene (12 on the K mesh and 121 on the in-plane 3 by 3 grid), and triclinic P1.

## Optional noise reduction

Run `python -m dft.zirconia.cubic_noise` for the augmented hierarchy. The 55-pattern baseline remains the default. The optional design uses 59 patterns, or 118 signed evaluations **per amplitude**, plus equilibrium forces where needed. In a three-step run this is 354 signed evaluations.

| Group | Patterns | RMS amplification before | After |
|---|---:|---:|---:|
| L | 2 → 4 | 49.34 | 2.93 |
| $\bar W_2 L_2$ | 7 → 8 | 45.46 | 4.93 |
| $\bar W_2\bar W$ | 7 → 8 | 35.16 | 6.01 |

The RMS measure is $\sqrt{\sum_i s_i^{-2}/p}$ for $p$ singular values of the local full-rank design. This assumes independent, equal-variance noise in the differentiated responses. With known equilibrium forces and independent raw force uncertainty $\sigma_F$, the response uncertainty at a single step is $\sqrt2\sigma_F/h^2$. Reusing a noisy equilibrium or subtracting earlier hierarchical estimates introduces correlations omitted by this metric. The extra patterns are selected by repeating the six-seed search with a longer prefix, so the winning seed may change.

Use `bundled_design(model, extra_patterns=1)` or `hierarchical_designs(model, extra_patterns=callback)`, where the callback takes the cell and group and returns the extra count. The [ZrO₂ policy](cubic_noise.py) identifies the three cells by their triplet orbits. For static VASP files, `write_cubic_inputs(design, directory, steps)` and `read_cubic_responses(design, directory)` in [cubic_io.py](../../irrephon/cubic_io.py) take the same design. Each directory represents one cell. Repeated probes include one equilibrium calculation. For mixed probes the steps multiply each direction separately, so the peak combined motion can exceed the step.

The workflow regression in `tests.test_cubic_workflow` recovers all 2,589 coefficients from synthetic nonlinear forces on the 59-pattern design. The reader checks the step fit globally and per pattern. It checks symmetry for complete designs and isolated output modes. For partial hierarchical fits, `fit_hierarchy` checks symmetry after subtracting the earlier contributions. Relative residuals above 1% warn and above 10% raise by default. Two steps exactly determine the intercept and slope, so use at least three to test the amplitude dependence. Optional `weight_h4=True` weights the differentiated responses by $h^4$ during fitting, keeping the diagnostics unweighted.

## Independent validation

Use the 59-pattern hierarchy returned by `noise_plans(model)` in [cubic_noise.py](cubic_noise.py). For a separate prediction test, generate `validation_probe(model)` on the 96-atom mesh. This adds one pattern per amplitude, plus its equilibrium if needed. Keep this probe out of the training list.

Read each training design with `read_cubic_responses(design, directory, residual_raise=.02)`. For the held-out probe use `read_cubic_stencil(probe, directory, residual_raise=.02)` to check the geometry and step fit without fitting coefficients. Pass the training intercepts in plan order and the held-out intercept to `fit_validated(model, plans, responses, holdout)`. The sequential fit warns above 2% per cell or pattern to help locate suspect runs. The final coefficients and cell residual norms come from a joint least-squares fit of all training responses. Each cell contributes columns for every measurable orbit, including those present in smaller cells. The independent prediction warns above 1% and rejects above 2%. These are benchmark settings. A common scale error shared by every run can still escape detection.

For LID, exactly repeated displacements share one directory and force table. The zero displacement uses `equilibrium` even when it occurs at multiple mixed corners. Each occurrence retains its signed stencil weight. Distinct displacements within twice the OUTCAR position tolerance still raise. Published nominal stencil counts count every corner before reuse.

## Joint fit noise benchmark

Run `python -m dft.zirconia.cubic_noise --compare-noise`. The 59-pattern training matrix has 4,041 rows, rank 2,589 and condition number 103.13. Each cell receives independent Gaussian noise scaled to its own RMS differentiated response. The benchmark uses one synthetic coefficient vector and six paired draws at each noise level. It reports mean relative Euclidean errors against the known coefficients and the clean 96-atom holdout. These figures do not measure VASP force noise.

| Response noise | Sequential coefficient error | Joint coefficient error | Sequential holdout error | Joint holdout error |
|---|---:|---:|---:|---:|
| 0.1% | 1.407% | 0.371% | 1.586% | 0.455% |
| 0.3% | 4.222% | 1.112% | 4.757% | 1.366% |
