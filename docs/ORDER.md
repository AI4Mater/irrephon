# General-order energy derivatives

This guide is about steps 2 to 4 of a calculation: count the unknown derivatives, choose displaced supercells, and turn forces into derivatives. It applies to phonons ($N=2$), cubic terms ($N=3$) and higher orders.

**Before you start.** Read [Measurement](theory/3-measurement.md) for the ideas behind designs, amplitudes and error tails. The [tutorial](tutorial.md) shows the same steps on a small model.

**In short.** The calculation has three stages.

1. `model = OrderMesh(crystal, mesh, N)` finds the independent derivatives. `model.count` is their number.
2. `plan = design_order(model, "HS-BID")` chooses the displacements. HS-BID is the recommended design for density functional calculations.
3. With VASP, LAMMPS or Quantum ESPRESSO, `write_order_inputs` writes the structures and `fit_order_manifest` reads the results. See [calculations with files](#calculations-with-vasp-lammps-or-quantum-espresso). With a force function in Python, call `plan.measure`.

For ordinary phonons use `OrderMesh(crystal, mesh, 2)` with `design_order(model, "HS-BID")`. One signed pair of displacements per pattern is usually enough. Pass `holdout_seed=None` to both VASP functions to leave out the validation runs, and `select=False` to `fit_order_manifest` when there are fewer than four steps. `model.pairs(result.fit.coefficients)` gives the force constants for `HarmonicModel`.

Check `plan.condition` before running the calculations. After fitting, inspect `fit.relative_residual` and the noise gain for each coefficient, `fit.noise_gain`. If you reserved a displacement pattern, compare its measured forces with the prediction from the fit. [Diagnosing a fit](#diagnosing-an-accepted-fit) explains what these checks tell you.

Run the independent count and nonlinear force examples from the project root.

```sh
python -m unittest tests.test_order tests.test_order_design
python -m benchmarks.reproduce_order
```

See the [paper and thesis coverage audit](FU_COVERAGE.md) for the experimental and numerical evidence behind individual figures and tables.

## Symmetry and coordinates

`OrderMesh(crystal, S, N)` accepts integer orders $N\ge2$ and a nonsingular integer supercell matrix. The primitive lattice has column vectors and the supercell lattice is $AS$. The complete mesh must be closed under the space group. Every incoming reduced wavevector obeys $S^T q\in\mathbb Z^3$, and the sum over the legs is reciprocal.

The engine groups identical legs into normalized symmetric powers. It combines permutations, the cell-phase mechanical action (including the atom-dependent cell shifts for nonsymmorphic operations), and complex conjugation at reversed momenta. Each $\Gamma$ leg excludes uniform translations. The real trace of the stabilizer projector gives the rank. An independent real-space character sum in `invariant_counts` acts on the supercell sites, including primitive translations. It removes the three rigid displacements before taking symmetric powers.

`model.count` needs no tensor bases. `model.orbits` stores sorted representatives and their arms. `orbit.multiplicity` counts ordered tuples. `model.slices` maps representative index tuples to coefficient slices. Projected random vectors with a fixed seed and real QR give independent basis coordinates. Compare Cartesian tensors across conventions, since signs and rotations of these coordinates are arbitrary.

`model.tensors(x)` yields ordered index tuples into `model.points` and Cartesian energy derivatives of shape $(3n_a)^N$, in $\mathrm{eV}/\mathrm{Å}^N$. The energy per primitive cell uses a factor $1/N!$ in the ordered sum. `model.project(mapping)` reads the representative blocks of an already invariant tensor. It assumes permutation symmetry and does not average contradictory arms.

## Force measurements

This runnable example fits a fourth-order bond model on the graphene $K$ mesh.

```python
import numpy as np
from irrephon import OrderMesh, design_order
from benchmarks.reproduce_order import bond_model
from benchmarks.reproduce_prb import graphene

c = graphene()
S = np.array([[2,-1,0],[1,1,0],[0,0,1]])
model = OrderMesh(c, S, 4)
plan = design_order(model, "SS-BID")
forces, _ = bond_model(c, np.array([[0,0,0],[0,-1,0],[-1,-1,0]]), 4)
fit = plan.measure(forces, [.015, .020, .025, .030, .035])
print(plan.rank, plan.condition, fit.relative_residual, fit.evaluations)
print(fit.coefficients, fit.noise_gain)
```

The callback receives the probe cell matrix and Cartesian displacements in $\mathrm{Å}$. Return real forces in $\mathrm{eV}/\mathrm{Å}$ with the same shape (cell, primitive atom, Cartesian component), ordered by `cells_in_supercell`. The force sign is included in the design. `plan.fit(response)` accepts an already differentiated flat vector ordered by measurement cell, pattern, cell, site and component. The default per-pattern residual limits warn above $1\%$ and raise above $10\%$.

* SS-BID uses repeated real directions on the full cell. HS-BID groups orbits by symmetry-equivalent minimum cells. Both grow each cell to full target rank. For $N\ge4$ they then add $25\%$ more patterns per cell (rounded up) and choose the lowest joint condition number across three consecutive seeds. These are practical defaults. The selected seed is `plan.seed`. Use `extra_patterns=0, trials=1` for the first full-rank design, also the default at orders two and three. Explicit `extra_patterns` is an integer per cell.
* LID (alias HS-LID) selects mixed single-partner standing waves on the hierarchy. The selector first takes strongly independent singular directions, then revisits weaker ones down to a cutoff of $10^{-9}$. All resulting force components are retained, including contributions from opposite wavevectors. The partner choices and measurement counts can differ from Fu's printed designs.
* All cells enter a joint least-squares solve. Rank uses a relative singular-value cutoff of $10^{-10}$. A joint condition above `condition_warn=1e4` raises a warning. Pattern counts depend on the design and give upper bounds.

* With `overbundle=True`, HS-BID drops the patterns that its larger cells make redundant. No cell gets more patterns than plain HS-BID gives it, and patterns are dropped from the smallest cells first. Above $N=2$ a search over all full-rank choices then looks for a lower cost, quadratic in the number of atoms as in PRB Fig. 5(b). It adds no extra patterns, so its condition number is often higher. Set `extra_patterns` to overmeasure. This is the default at $N=2$. At higher orders the default is plain HS-BID.

`basis="SBB"` replaces the random patterns by Fu's simple bundled basis, $\cos(2\pi j_n n)$ with $j=0,\frac12,\frac13,\frac23,\dots$. The text does not say where $n$ starts or how the atoms are ordered. We count from one, with components fastest, then atoms, then cells, and restart the sequence in each cell. A random design with many `trials` is his condition-number-optimized basis.

At $N=2$ with forces, `basis="CNO"` builds the patterns directly, following Sec. II of [Bandi and Marianetti (2023)](https://doi.org/10.1103/PhysRevB.107.174302). Every irrep in a pattern has the same weight, and copies of one irrep go to different patterns, partners, arms of the star or phases. The default compares this design with the best of $50$ random ones and keeps the lower condition number. A few irreps have no real standing waves of their own, for example in wurtzite and pyrite. They get random weights, and random patterns can then be the better choice.

| Mesh | Patterns | Condition number, random | Condition number, `"CNO"` |
|---|---:|---:|---:|
| Fluorite, $32$ wavevectors | 6 | 7.0 | 1.9 |
| Diamond, $4\times4\times4$ | 6 | 7.6 | 2.3 |
| Fluorite, $4\times4\times4$ | 9 | 10.2 | 3.2 |
| Wurtzite, $2\times2\times2$ | 10 | 7.7 | 10.8 |
| Graphene, $6\times6$ | 4 | 11.8 | 1.9 |

`measurement.pattern_bound` is the counting bound of PRB Sec. III E for the coefficients assigned to that cell, and `plan.cost()` gives the relative cost per amplitude. A design that meets the bound has the fewest patterns possible for that assignment. The overbundling search is exact for repeated random patterns on the listed cells. It does not consider other cells or mixed directions.

### Energies and force constants

`design_order(..., derivative=eta)` states which derivative the electronic code supplies. All methods accept every $\eta<N$.

| `derivative` | Callback returns | Displaced legs |
|---|---|---:|
| $0$ | supercell energy, a scalar in $\mathrm{eV}$ | $N$ |
| 1 (default) | forces in $\mathrm{eV}/\mathrm{Å}$, `cell.shape` | $N-1$ |
| $2$ | second energy derivatives in $\mathrm{eV}/\mathrm{Å}^2$, `cell.shape + cell.shape` | $N-2$ |

An energy fixes one number per pattern, so an energy design needs at least as many patterns as coefficients. These counts are for first full-rank designs (`extra_patterns=0`) on NaCl, as atoms $\times$ patterns. Costs compare structures of the same kind only, since a linear-response run costs more than a static one.

| Mesh and order | Supplied | SS-BID | HS-BID | HS-BID, overbundled | Relative cost, in the same order |
|---|---|---|---|---|---:|
| $2\times2\times2$, $N=3$, 33 coefficients | forces | $16\times1$ | $4\times1$, $8\times2$ | $8\times2$ | 512 / 288 / 256 |
| $3\times3\times3$, $N=3$, 546 coefficients | forces | $54\times4$ | $6\times6$, $18\times12$ | $18\times12$ | 23,328 / 8,208 / 7,776 |
| $2\times2\times2$, $N=4$, 693 coefficients | forces | $16\times16$ | $2\times1$, $4\times10$, $8\times20$, $16\times6$ | $4\times8$, $8\times17$, $16\times6$ | 16,384 / 11,920 / 11,008 |
| $2\times2\times2$, $N=3$, 33 coefficients | force constants | $16\times1$ | $4\times1$, $8\times1$ | $8\times1$ | 512 / 160 / 128 |

The single pattern at $2\times2\times2$ agrees with PRB Appendix A.

### Measuring sensitive derivatives again

A bundled fit spreads its force errors over all derivatives. A small derivative, such as that of a soft mode, can then have a large relative error. [Bandi and Marianetti (2023)](https://doi.org/10.1103/PhysRevB.107.174302) measure such derivatives again, one at a time, and put them in place of the bundled values. They call this the hybrid LID-BID approach. The second measurement uses energies, which converge faster than forces with the settings of a first-principles calculation.

`design_lone` plans the second measurement for the derivatives you select. Its patterns involve no other derivative. `OrderPlan.replace` puts the results into the complete fit. The example takes the $\mathrm{AuZn}$ structure with invented force constants and adds an error of $0.02\ \mathrm{eV}/\mathrm{Å}^2$ to the bundled result.

```python
from irrephon import Crystal, SymmetryCoordinates, design_lone, little_group_partners
from irrephon.derivatives.design import OrderCell, repeat_pattern

crystal = Crystal(3.13 * np.eye(3), ["Au", "Zn"], [[0, 0, 0], [0.5, 0.5, 0.5]], [196.97, 65.38])
model = OrderMesh(crystal, 3 * np.eye(3, dtype=int), 2)
names = SymmetryCoordinates(model, little_group_partners(model))
exact = np.random.default_rng(0).normal(size=model.count)
bundled = exact + 0.02 * np.random.default_rng(1).normal(size=model.count)

def energy(cell, u):
    return OrderCell(model, cell).observable(repeat_pattern(u[None], 2), 0)[0] @ exact / 2

chosen = [7, 8, 9]
for i in chosen:
    d = names.derivatives[i]
    print(i, model.points[d.points[0]].round(3), d.irreps)
again = design_lone(names, chosen)
fit = again.measure(energy, [0.01, 0.02], select=False)
hybrid = again.replace(bundled, fit)
print("atoms", [int(np.prod(m.cell.shape[:2])) for m in again.measurements])
print("largest error before", abs(names.values(bundled - exact)[chosen]).max().round(3))
print("largest error after ", abs(names.values(hybrid - exact)[chosen]).max().round(3))
```

```text
7 [0.    0.333 0.333] ('Λ1', 'Λ1')
8 [0.    0.333 0.333] ('Λ1', '1Λ1')
9 [0.    0.333 0.333] ('1Λ1', '1Λ1')
atoms [6]
largest error before 0.009
largest error after  0.0
```

The other derivatives keep their bundled values. Write the calculations with `write_order_inputs(again, folder, holdout_seed=None)`. They are static runs, since only the energy is needed. Some derivatives share every energy with others of the same wavevector. `design_lone` then stops and names the ones to select as well.

Separately, `central_difference(callback, directions, step)` implements PRB Eq. (40) for scalar or array observables, including energy and higher perturbative derivatives. For $r=N-\eta$ directions the offsets are $h\sum_i s_i u_i$ and weights are $\prod_i s_i/(2h)^r$, with $s_i=\pm1$. A repeated unit pattern reaches **$rh$** maximum displacement. Repeated directions give only $r+1$ offsets. The force workflow matches opposite-wavevector standing waves up to sign, combines stencil offsets that cancel to roundoff and reuses displacements across steps within each cell. The comparison uses a relative tolerance of $10^{-12}$ on the largest absolute component. This numerical tolerance does not check file precision.

Following PRB Sec. III C, `quadratic_tail` fits $a+b h^2$ per real response component over every subset with at least four steps. We interpret the score as residual standard error divided by subset size, $\sqrt{\mathrm{SSE}/(n-2)}/n$. Larger subsets win numerical ties. `fit.tail` records masks, intercept weights, slopes, RMS errors and scores. With `select=False` all supplied steps are used. A single step gives a finite-step estimate. For a fixed grid use `plan.measure(forces, steps, select=False, weight_by_step=True)` to weight squared residuals by $h^{2r}$, which is $h^{2(N-1)}$ for forces. This approximates inverse variance under constant raw force noise. It does not model correlations in the regression weights.

Pass `force_atol` to `measure` as an absolute uncertainty per raw force component in $\mathrm{eV}/\mathrm{Å}$ (default zero). Each differentiated component gets an allowance equal to this tolerance times the sum of the absolute stencil and extrapolation coefficients, combining signed contributions from each shared geometry first. Per-pattern relative thresholds apply only when the residual norm also exceeds the norm of these allowances. `fit.pattern_residuals` retains the ratios, including noisy zero channels. For already differentiated data, pass `response_atol` directly to `fit` in $\mathrm{eV}/\mathrm{Å}^N$. The allowance gates diagnostics and leaves the least-squares solution unchanged.

## Calculations with VASP, LAMMPS or Quantum ESPRESSO

Use the same plan, amplitude grid and holdout seed when exporting and fitting. Each design contains a separate repeated-direction probe on the full mesh cell, including for hierarchical and mixed LID training. The full cell can dominate the DFT cost. Inspect the manifest before running any jobs.

```python
from irrephon import OrderMesh, design_order, write_order_inputs, fit_order_manifest

plan = design_order(OrderMesh(crystal, mesh, 4), method="HS-BID")
steps = [0.006, 0.008, 0.018, 0.024]
data = write_order_inputs(plan, "quartic", steps, holdout_seed=718, max_displacement=0.072)
print(plan.rank, plan.condition, len(data["records"]))
# Add INCAR, KPOINTS and POTCAR to every folder and run VASP there.
result = fit_order_manifest(plan, "quartic", steps, holdout_seed=718, force_atol=5e-7)
print(result.fit.coefficients, result.fit.coefficient_noise_ratio)
print(result.holdout_relative, result.step_residuals, result.max_displacement)
```

This example uses VASP, the default. The other programs need a template, and irrephon then writes complete inputs:

```python
write_order_inputs(plan, "quartic", steps, code="lammps", template="potential.lmp")
write_order_inputs(plan, "quartic", steps, code="qe", template="primitive.in")
```

| Program | Template | Written to each folder | Run in each folder | Read back |
|---|---|---|---|---|
| VASP | none | `POSCAR` | VASP, after you add `INCAR`, `KPOINTS` and `POTCAR` | `OUTCAR`, also `vasprun.xml` for force constants |
| LAMMPS | commands that define the potential | `structure.data`, `run.lmp` | `lmp -in run.lmp` | `forces.dump`, `values.txt` |
| Quantum ESPRESSO | `pw.x` input of the primitive cell | `pw.in` | `pw.x -in pw.in > pw.out` | `pw.out` |

The manifest records the program, so `fit_order_manifest` needs no extra argument. Write absolute paths to potential files, because every run starts in its own folder.

* **LAMMPS.** The template holds commands such as `pair_style` and `pair_coeff`, in `metal` units. Atom types are numbered in the order in which the species first appear in `crystal.species`. LAMMPS accepts only cells whose first vector lies along $x$ and whose second lies in the $xy$ plane. irrephon rotates the cell to fit and rotates the forces and stresses back.
* **Quantum ESPRESSO.** Your cutoffs, smearing, pseudopotentials and convergence thresholds are kept. irrephon replaces the cell, the atoms, `calculation` and the number of atoms. It divides the k-point grid by the size of a diagonal supercell. For other supercells, or if the division leaves a remainder, it chooses a grid at least as dense as yours. Leave out settings that depend on the number of atoms, such as `nbnd`. Forces are printed with eight decimals in $\mathrm{Ry}/\mathrm{bohr}$, so choose a tight `conv_thr`.

The Quantum ESPRESSO files have been tested with version 7.2 on silicon. The LAMMPS files have so far been tested only against a small stand-in for the program, so check your first run with extra care.

Both supply energies and forces. For designs with `derivative=2`, use VASP or your own Python function.

The example steps are illustrative. A repeated order-$N$ stencil can move an atom by up to $N-1$ times the step. The optional `max_displacement` in $\mathrm{Å}$ checks the actual maximum Cartesian displacement over all training and holdout corners before writing. Choose a material-specific limit and check it again when changing derivative order. The writer creates a new directory with one folder per structure and a JSON manifest of the primitive structure, directions, signed weights and unique Cartesian shifts. It rejects unresolved periodic geometries and any shared nonzero training and validation displacement. A common zero corner is evaluated once per cell. The reader validates the expected manifest and file inventory, checks that each calculation finished, and compares its lattice and positions with the generated displacement. The electronic settings and pseudopotentials are yours to choose.

For harmonic force constants one step without a validation run is enough. Pass `steps=[0.01]` and `holdout_seed=None` to both functions and `select=False` to the reader. `read_order_plan(directory)` recovers the plan from the manifest when the fit happens in a later session.

The same functions handle plans with `derivative=0` and `derivative=2`. `force_atol` then has the units of that quantity.

* VASP energies come from the free energy `TOTEN`, whose **negative** derivatives with respect to atomic positions give the VASP forces. The holdout uses four patterns because each gives one number. `TOTEN` has eight decimals, so check `fit.coefficient_noise_ratio` with `force_atol=5e-9` or larger.
* VASP force constants come from the Hessian in `vasprun.xml`, next to the `OUTCAR` that supplies the positions. The input structure in that file must match the displaced cell, and every electronic loop in the `OUTCAR` must converge. The reader also checks symmetry under exchange and the acoustic sum rule. It has been tested on synthetic files only, since no linear-response output is archived here.

Fu subset selection is the default and requires at least four steps. Use `select=False, weight_by_step=True` for all-step weighting. Training and validation use separate extrapolations. Use `fit_steps=steps[:-1], select=False` to repeat the fit without the largest step on an ascending grid. Keep the complete original `steps` argument. The reader validates every file, including force balance, even for explicitly omitted amplitudes. `evaluations` counts archived geometries and `fit.evaluations` counts training geometries used by this fit.

At three or more fitted steps, `step_residuals` checks each pattern over the selected components. Fu selection is component-specific. Automatically excluded entries have separate warning-only `excluded_residuals`. A finite-step higher-order contribution need not lie in the target-order design space. The force balance test catches a net force at any step but cannot detect every balanced error. Weighted fits also report `weighted_step_residuals` with the same weights used for extrapolation. Relative residuals warn above $1\%$ and raise above $10\%$ by default when they exceed the raw-force allowance. The holdout allowance covers the measured response only. Inspect fitted coefficient uncertainty separately. A large step residual can reflect truncation as well as an incorrect force file.

See the [graphene pilot](../dft/graphene/QUARTIC_GAMMA.md) for a complete example with settings and an independent analytic force model.

See [order-$N$ interpolation](ORDER_INTERPOLATION.md) for off-mesh tensor evaluation and compact real-space packing.

## Validation and limits

Independent real-space and reciprocal counts on graphene agree.

| Mesh | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|
| Primitive | $2$ | $1$ | $3$ | $2$ |
| $K$ | $6$ | $12$ | $61$ | $175$ |
| $2\times2$ | $8$ | $21$ | $152$ | $570$ |
| $3\times3$ | $15$ | $121$ | $1{,}617$ | $16{,}355$ |
| Twice the in-plane $K$ cell vectors | $20$ | $215$ | $3{,}845$ | $52{,}727$ |

The $2\times2$ synthetic benchmark mixes bond energies of orders $N-2,N,N+2$ and uses the five steps of the [first example](#force-measurements). Calls include shared equilibrium evaluations. All six fits recover the target within $10^{-12}$ in coefficient units on the development machine.

| Order | Method | Patterns | Calls | Condition | RMS noise gain |
|---|---|---:|---:|---:|---:|
| $4$ | SS-BID | $10$ | $200$ | $65.0$ | $9.75\times10^{5}$ |
| $4$ | HS-BID | $18$ | $360$ | $50.7$ | $6.14\times10^{5}$ |
| $4$ | LID | $129$ | $3{,}990$ | $6.93$ | $3.66\times10^{4}$ |
| $5$ | SS-BID | $35$ | $631$ | $76.6$ | $3.53\times10^{7}$ |
| $5$ | HS-BID | $45$ | $813$ | $75.2$ | $3.79\times10^{7}$ |
| $5$ | LID | $475$ | $29{,}233$ | $12.7$ | $1.40\times10^{6}$ |

Multiply `fit.noise_gain` by the standard deviation of independent raw force errors to estimate each coefficient's standard deviation. This accounts for shared geometries, conditional on the selected subsets. It excludes selection uncertainty, correlated electronic errors and truncation bias. These steps illustrate numerical recovery. Choose production amplitudes using force precision, conditioning and independent holdouts.

The number of subsets grows exponentially with the number of steps. Mixed stencils may need $2^r$ corners. Symmetric-power matrices, bases and the joint least-squares matrix are dense. Large-mesh counts alone do not establish practical fit cost. The callback and VASP paths share stencil evaluation and uncertainty propagation.

### Diagnosing an accepted fit

When `force_atol` is positive, `fit.coefficient_noise_ratio` reports

$$
\rho=\frac{\|\mathtt{noise\_gain}\|_2\,\mathtt{force\_atol}}{\|\mathtt{coefficients}\|_2}.
$$

A value above $0.1$ emits a warning independently of the residual check. A zero coefficient norm gives infinity for a nonempty design. With no noise scale the ratio is undefined (`None`). The ratio estimates relative RMS noise if the supplied scale is a raw component standard deviation. A larger tolerance used to bound individual errors gives a more conservative diagnostic. The ratio is conditional on the selected steps and does not capture systematic force errors. Check independent held-out forces as well.

For higher strain derivatives, see [Higher strain response](HIGHER_STRAIN.md).
