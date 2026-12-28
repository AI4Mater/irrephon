# Force constants of any order

This guide explains how to obtain irreducible derivatives of any order $N$ from forces: phonons ($N=2$), cubic terms ($N=3$) and higher orders.

**Before you start.** Read [Measurement](theory/3-measurement.md) for designs, amplitudes and error tails. The [tutorial](tutorial.md) shows the same steps for a small model.

**In short.** A calculation has three steps.

1. `model = OrderMesh(crystal, mesh, N)` finds the independent derivatives. `model.count` is their number.
2. `plan = design_order(model, "HS-BID")` chooses the supercells and displacement patterns. HS-BID is the recommended design for density functional calculations.
3. `plan.measure(forces, steps)` calls a Python force function and fits the derivatives. With VASP, LAMMPS or Quantum ESPRESSO, use `write_order_inputs` and `fit_order_manifest` instead, see [calculations with files](#calculations-with-vasp-lammps-or-quantum-espresso).

**Settings for ordinary phonons.** Use $N=2$ and one step, for example `steps=[0.01]`. Pass `holdout_seed=None` to both file functions and `select=False` to `fit_order_manifest`. `model.pairs(result.fit.coefficients)` gives the force constants for `HarmonicModel`.

**What to check.** Look at `plan.condition` before the calculations. After the fit look at `fit.relative_residual`, at the noise gain `fit.noise_gain` of each coefficient, and at the prediction of the holdout. [Diagnosing an accepted fit](#diagnosing-an-accepted-fit) explains these numbers.

```{toctree}
:hidden:

IRREDUCIBLE
ORDER_INTERPOLATION
```

## Symmetry and coordinates

`OrderMesh(crystal, S, N)` accepts any order $N\ge2$ and any supercell matrix $S$ whose mesh is mapped onto itself by the space group. The mesh consists of the wavevectors with $S^Tq\in\mathbb Z^3$. The $N$ wavevectors of a tuple add up to a vector of integers.

The class uses space-group operations, including nonsymmorphic ones, permutations of the legs and time reversal. It removes the uniform translations at $\Gamma$. The number of derivatives is the real trace of a projector, as derived in [chapter 2](theory/2-symmetry.md#any-order). `invariant_counts` calculates the same number independently from characters in real space.

| Attribute | Content |
|---|---|
| `model.count` | Number of irreducible derivatives |
| `model.points` | Wavevectors of the mesh |
| `model.orbits` | One representative tuple per orbit. `orbit.multiplicity` is the number of ordered tuples |
| `model.slices` | Position of the coefficients of each representative in the vector of all coefficients |
| `model.tensors(x)` | Dynamical tensors for all ordered tuples of indices into `model.points`, for the coefficients `x` |
| `model.project(mapping)` | Coefficients of a given tensor. The tensor must already have the full symmetry |

Each tensor has the shape $(3n_a)^N$ and the unit $\mathrm{eV}/\mathrm{Å}^N$. The energy per primitive cell is the sum over ordered tuples with the factor $1/N!$. The basis of the coefficients is orthonormal but otherwise arbitrary. Compare tensors, or [named derivatives](IRREDUCIBLE.md), and not single coefficients.

## Force measurements

This example fits a fourth-order bond model on the $K$ mesh of graphene. Run it in a copy of the repository.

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

The force function receives the supercell matrix and the Cartesian displacements in $\mathrm{Å}$. It returns the forces in $\mathrm{eV}/\mathrm{Å}$ in an array of the same shape, (cell, atom, axis), with the cells in the order of `cells_in_supercell`. If you have already differentiated the forces, `plan.fit(response)` takes the derivatives as one vector, ordered by supercell, pattern, cell, atom and axis.

### Designs

[Chapter 3](theory/3-measurement.md#designs) explains the three methods. `design_order` implements them as follows.

* **SS-BID** displaces along random patterns in the full supercell. With forces each pattern is repeated $N-1$ times.
* **HS-BID** assigns the orbits to their smallest supercells and does the same in each of them. With `overbundle=True` it leaves out patterns that the larger supercells make redundant, starting with the smallest cells. This is the default at $N=2$. At higher orders the option also searches for the cheapest set of patterns, with a cost quadratic in the number of atoms as in PRB Fig. 5(b).
* **LID** uses standing waves of single partners. It chooses them in the order in which they add independent information. All force components enter the fit. The number of measurements can differ from Fu's printed designs.

All supercells enter one least-squares fit. The rank of the design must equal the number of derivatives, with a relative cutoff of $10^{-10}$ for the singular values. A condition number above `condition_warn=1e4` gives a warning.

For $N\ge4$ a bundled design is the best of three random choices. Unless overbundling is on, it also contains $25\%$ more patterns than necessary. The arguments `extra_patterns`, an integer per supercell, and `trials` change this. `extra_patterns=0, trials=1` gives the first design of full rank. `plan.seed` is the seed of the chosen design. An overbundled design often has a higher condition number, which `extra_patterns` can lower.

`plan.cost()` is the relative cost per amplitude. `measurement.pattern_bound` is the lower bound of PRB Sec. III E for the number of patterns in a supercell. The overbundling search is exact for repeated random patterns in the given supercells. It does not try other supercells or mixed directions.

### Choice of patterns

The argument `basis` replaces the random patterns.

* `basis="SBB"` is Fu's simple bundled basis, $\cos(2\pi j\,i)$ for component $i$ and pattern $j=0,\frac12,\frac13,\frac23,\dots$ The paper does not state where $i$ starts or how the components are ordered. We count from one, over the axes first, then the atoms, then the cells, and start the sequence again in each supercell.
* A random design with many `trials` is Fu's condition number optimized (CNO) basis.
* `basis="CNO"`, for $N=2$ with forces, constructs the patterns directly, following Sec. II of [Bandi and Marianetti (2023)](https://doi.org/10.1103/PhysRevB.107.174302). Every irrep in a pattern has the same weight. Copies of one irrep are placed on different patterns, partners, wavevectors of the star or phases.

By default the harmonic design compares this construction with the best of up to $50$ random ones and keeps the lower condition number. A few irreps, for example in wurtzite and pyrite, have no real standing waves of their own. They get random weights, and random patterns can then be better.

| Mesh | Patterns | Condition number, random | Condition number, `"CNO"` |
|---|---:|---:|---:|
| Fluorite, $32$ wavevectors | 6 | 7.0 | 1.9 |
| Diamond, $4\times4\times4$ | 6 | 7.6 | 2.3 |
| Fluorite, $4\times4\times4$ | 9 | 10.2 | 3.2 |
| Wurtzite, $2\times2\times2$ | 10 | 7.7 | 10.8 |
| Graphene, $6\times6$ | 4 | 11.8 | 1.9 |

### Energies and force constants

`design_order(..., derivative=eta)` states which derivative of the energy the calculator supplies. All methods accept every $\eta<N$. The remaining $N-\eta$ differentiations are finite differences.

| `derivative` | The function returns | Finite differences |
|---|---|---:|
| $0$ | energy of the supercell in $\mathrm{eV}$ | $N$ |
| $1$ (default) | forces in $\mathrm{eV}/\mathrm{Å}$, shape `cell.shape` | $N-1$ |
| $2$ | second derivatives of the energy in $\mathrm{eV}/\mathrm{Å}^2$, shape `cell.shape + cell.shape` | $N-2$ |

An energy is one number per pattern, so a design with energies needs at least as many patterns as derivatives. The next table lists atoms $\times$ patterns for NaCl with `extra_patterns=0`. The costs compare calculations of the same kind only, since a linear-response calculation is more expensive than a static one.

| Mesh and order | Supplied | SS-BID | HS-BID | HS-BID, overbundled | Relative cost, in the same order |
|---|---|---|---|---|---:|
| $2\times2\times2$, $N=3$, 33 coefficients | forces | $16\times1$ | $4\times1$, $8\times2$ | $8\times2$ | 512 / 288 / 256 |
| $3\times3\times3$, $N=3$, 546 coefficients | forces | $54\times4$ | $6\times6$, $18\times12$ | $18\times12$ | 23,328 / 8,208 / 7,776 |
| $2\times2\times2$, $N=4$, 693 coefficients | forces | $16\times16$ | $2\times1$, $4\times10$, $8\times20$, $16\times6$ | $4\times8$, $8\times17$, $16\times6$ | 16,384 / 11,920 / 11,008 |
| $2\times2\times2$, $N=3$, 33 coefficients | force constants | $16\times1$ | $4\times1$, $8\times1$ | $8\times1$ | 512 / 160 / 128 |

The single pattern at $2\times2\times2$ agrees with PRB Appendix A.

### Measuring sensitive derivatives again

A bundled fit distributes the errors of the forces over all derivatives. A small derivative, such as that of a soft mode, can then have a large relative error. [Bandi and Marianetti (2023)](https://doi.org/10.1103/PhysRevB.107.174302) measure such derivatives again, one at a time, and replace the bundled values. They call this the hybrid LID-BID approach. The second measurement uses energies, which converge faster than forces with the settings of a first-principles calculation.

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
7 [0.    0.333 0.333] ('SM3', 'SM3')
8 [0.    0.333 0.333] ('SM3', '1SM3')
9 [0.    0.333 0.333] ('1SM3', '1SM3')
atoms [6]
largest error before 0.009
largest error after  0.0
```

The other derivatives keep their bundled values. With a DFT program, use the same functions as for any other plan. `holdout_seed=None` is required, because the other derivatives would also contribute to a holdout, and two steps need `select=False`:

```python
from irrephon import fit_order_manifest, write_order_inputs

steps = [0.01, 0.02]
write_order_inputs(again, "again", steps, holdout_seed=None)
# Run a static calculation in every folder.
result = fit_order_manifest(again, "again", steps, holdout_seed=None, select=False)
hybrid = again.replace(bundled, result.fit)
```

Only the energies are needed. Some derivatives contribute to every energy together with others of the same wavevector. `design_lone` then stops and names the ones to select as well.

### Finite differences and extrapolation

`plan.measure` and the file functions use the [central difference](theory/3-measurement.md#finite-differences) of PRB Eq. (40) for $r=N-\eta$ directions. A direction repeated $r$ times needs $r+1$ structures, and the largest displacement is $r$ times the step. A structure that occurs in several differences is calculated once. `central_difference(callback, directions, step)` applies the same formula to any function.

With four or more steps, `quadratic_tail` fits $a+bh^2$ to each component of the response, for every subset of at least four steps. It keeps the subset with the lowest score of PRB Sec. III C. We interpret this score as $\sqrt{\mathrm{SSE}/(k-2)}/k$ for $k$ steps, where SSE is the sum of squared errors. `fit.tail` records the chosen steps, slopes, errors and scores.

| Setting | Effect |
|---|---|
| default | The best subset of at least four steps, for each component |
| `select=False` | All steps. Required with fewer than four steps. A single step is used without extrapolation |
| `select=False, weight_by_step=True` | All steps, with squared residuals weighted by $h^{2r}$. This suits a force error that does not depend on the step |

**Tolerances.** The fit warns if the relative residual of a pattern exceeds $1\%$ and raises an error above $10\%$. Forces that vanish by symmetry contain only noise, and their relative residual is large. To avoid false alarms, pass `force_atol`, the uncertainty of one input value: a force component in $\mathrm{eV}/\mathrm{Å}$, an energy in $\mathrm{eV}$ or a force constant in $\mathrm{eV}/\mathrm{Å}^2$. The code calculates how this uncertainty propagates through the differences and the extrapolation, and applies the limits only to residuals above it. For `plan.fit`, pass `response_atol` in $\mathrm{eV}/\mathrm{Å}^N$. The tolerances do not change the fitted values.

## Calculations with VASP, LAMMPS or Quantum ESPRESSO

Write the structures, run the calculations, then fit. Use the same plan, steps and holdout seed for writing and fitting.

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

The writer creates a new directory with one folder per structure and a JSON manifest that describes them. The steps above are only an example. At order $N$ an atom can move by $N-1$ times the step. With `max_displacement` in $\mathrm{Å}$ the writer stops if any atom would move farther.

**The holdout.** By default the directory also contains a measurement in the full supercell that is not used in the fit. It can be the most expensive part of the work, so look at the manifest before you start. `holdout_seed=None` leaves it out.

### Programs

The example above uses VASP, the default. The other programs need a template, and irrephon then writes complete inputs:

```python
write_order_inputs(plan, "quartic", steps, code="lammps", template="potential.lmp")
write_order_inputs(plan, "quartic", steps, code="qe", template="primitive.in")
```

| Program | Template | Written to each folder | Run in each folder | Read back |
|---|---|---|---|---|
| VASP | none | `POSCAR` | VASP, after you add `INCAR`, `KPOINTS` and `POTCAR` | `OUTCAR`, also `vasprun.xml` for force constants |
| LAMMPS | commands that define the potential | `structure.data`, `run.lmp` | `lmp -in run.lmp` | `forces.dump`, `values.txt` |
| Quantum ESPRESSO | `pw.x` input of the primitive cell | `pw.in` | `pw.x -in pw.in > pw.out` | `pw.out` |

The manifest records the program, so `fit_order_manifest` needs no extra argument. Write absolute paths to potential files, because every calculation starts in its own folder.

* **LAMMPS.** The template contains commands such as `pair_style` and `pair_coeff`, in `metal` units. Atom types are numbered in the order in which the species first appear in `crystal.species`. LAMMPS accepts only cells whose first vector lies along $x$ and whose second lies in the $xy$ plane. irrephon rotates the cell accordingly and rotates the forces and stresses back.
* **Quantum ESPRESSO.** Your cutoffs, smearing, pseudopotentials and convergence thresholds are kept. irrephon replaces the cell, the atoms, `calculation` and the number of atoms. It divides the k-point grid by the size of a diagonal supercell. For other supercells, or if the division leaves a remainder, it chooses a grid at least as dense as yours. Leave out settings that depend on the number of atoms, such as `nbnd`. Forces are printed with eight decimals in $\mathrm{Ry}/\mathrm{bohr}$, so choose a tight `conv_thr`.

The Quantum ESPRESSO files have been tested with version 7.2 on silicon.

All three programs supply energies and forces. For designs with `derivative=2`, use VASP or your own Python function.

### Reading the results

`fit_order_manifest` checks that every calculation finished and that its lattice and positions agree with the manifest. If you fit in a later session, `read_order_plan(directory)` recovers the plan from the manifest. The electronic settings and pseudopotentials are your choice and are not checked. Keep them the same in all folders.

* **Energies.** For VASP the code reads the free energy `TOTEN`, whose negative derivatives are the VASP forces. The holdout uses four patterns, because each gives one number. `TOTEN` has eight decimals, so check `fit.coefficient_noise_ratio` with `force_atol=5e-9` or larger. `force_atol` has the unit of the supplied quantity.
* **Force constants.** For VASP the code reads the Hessian in `vasprun.xml` and the positions in `OUTCAR`. It checks the symmetry under exchange of two displacements and the acoustic sum rule.
* **Leaving out the largest step.** `fit_steps=steps[:-1], select=False` repeats the fit without it. Keep the complete list in the argument `steps`. All files are still checked.
* **Residuals per step.** With three or more steps, `step_residuals` lists the misfit at each step. Steps that the selection left out are in `excluded_residuals` and only give warnings. A large residual can mean a wrong force file or a step that is too large.

The [graphene pilot](../dft/graphene/QUARTIC_GAMMA.md) is a complete example with settings and an independent model of the forces. [Interpolation at any order](ORDER_INTERPOLATION.md) explains how to use the result at other wavevectors, and [Higher strain derivatives](HIGHER_STRAIN.md) how to calculate strain derivatives from it.

## Validation and limits

The counts of irreducible derivatives of graphene from reciprocal and real space agree:

| Mesh | $N=2$ | $N=3$ | $N=4$ | $N=5$ |
|---|---:|---:|---:|---:|
| Primitive | $2$ | $1$ | $3$ | $2$ |
| $K$ | $6$ | $12$ | $61$ | $175$ |
| $2\times2$ | $8$ | $21$ | $152$ | $570$ |
| $3\times3$ | $15$ | $121$ | $1{,}617$ | $16{,}355$ |
| Twice the in-plane $K$ cell vectors | $20$ | $215$ | $3{,}845$ | $52{,}727$ |

The next table tests complete fits on the $2\times2$ mesh with the five steps of the [first example](#force-measurements). The bond energies contain terms of the orders $N-2$, $N$ and $N+2$. All six fits recover the exact derivatives within $10^{-12}$ in the units of the coefficients.

| Order | Method | Patterns | Force calculations | Condition number | RMS noise gain |
|---|---|---:|---:|---:|---:|
| $4$ | SS-BID | $10$ | $200$ | $65.0$ | $9.75\times10^{5}$ |
| $4$ | HS-BID | $18$ | $360$ | $50.7$ | $6.14\times10^{5}$ |
| $4$ | LID | $129$ | $3{,}990$ | $6.93$ | $3.66\times10^{4}$ |
| $5$ | SS-BID | $35$ | $631$ | $76.6$ | $3.53\times10^{7}$ |
| $5$ | HS-BID | $45$ | $813$ | $75.2$ | $3.79\times10^{7}$ |
| $5$ | LID | $475$ | $29{,}233$ | $12.7$ | $1.40\times10^{6}$ |

To run the tests, use a copy of the repository:

```sh
python -m unittest tests.test_order tests.test_order_design
python -m benchmarks.reproduce_order
```

**Cost of the fit.** All matrices are dense, so memory limits the size of the mesh at high order, even where the counting is fast. The number of subsets in the selection of steps grows exponentially with the number of steps. The [coverage table](FU_COVERAGE.md) lists the comparisons with published results.

### Checks of the symmetry analysis

Two benchmarks check the symmetry analysis for all kinds of space groups. Run them in a copy of the repository:

```sh
python -m pip install spgrep
python -m benchmarks.check_spgrep
python -m benchmarks.check_nonsymmorphic
```

* **Irreps.** [spgrep](https://spglib.github.io/spgrep/) constructs the irreps of a little group from its operations alone. `check_spgrep` compares the projectors of both programs in all 230 space groups. For your own crystal call `compare(crystal, q)` from `benchmarks.check_spgrep`.
* **Counts.** `check_nonsymmorphic` counts the irreducible derivatives a second time from the permutations of the atoms in a $2\times2\times2$ supercell. It does this for all 157 nonsymmorphic space groups and for orders two to four.
* **Forces.** The same program obtains the derivatives of eleven crystals from the forces of springs, among them tellurium, rutile and pyrite. The frequencies must agree with those of the full supercell matrix. For nine crystals the cubic derivatives must also predict the forces of other displacements.

### Diagnosing an accepted fit

Multiply `fit.noise_gain` by the standard deviation of the force error to estimate the standard deviation of each coefficient. The estimate assumes independent errors and the chosen steps. It does not contain the truncation error of the finite differences or systematic errors of the electronic calculation.

When `force_atol` is positive, `fit.coefficient_noise_ratio` compares the noise with the size of the coefficients:

$$
\text{ratio}=\frac{\|\mathtt{noise\_gain}\|_2\;\mathtt{force\_atol}}{\|\mathtt{coefficients}\|_2}.
$$

If `force_atol` is the standard deviation of independent errors, this estimates the root mean square error of the coefficients due to noise, relative to their size. The error of a particular fit can be larger or smaller. A value above $0.1$ gives a warning, even if the residual is small. Without `force_atol` it is `None`.

A small residual, a small noise ratio and a good prediction of the holdout together show that the fit describes the forces in this supercell. To test the [range of the interactions](theory/3-measurement.md#truncation-of-the-mesh), use a second mesh.
