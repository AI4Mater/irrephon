# Lattice thermal conductivity

This guide shows how to compute the heat that phonons carry through a crystal.

**Before you start.** You need everything that a [linewidth calculation](SELF_ENERGY.md) needs. [Thermal conductivity](theory/6-interactions-transport.md#thermal-conductivity) introduces the relaxation-time approximation (RTA) and the linearized Boltzmann transport equation (LBTE).

**In short.** Start with `result = Transport(calc).solve(temperature)`. The tensor `result.rta` gives the RTA conductivity in $\mathrm{W}/(\mathrm{m\,K})$. Refine the integration mesh until the components of interest stabilize. Then repeat with `lbte=True` and compare `result.kappa` with `result.rta`. A large difference means that coupling between the deviations of different mode populations matters for heat flow.

## What it computes

`Transport` implements the relaxation-time approximation (RTA) and direct linearized Boltzmann transport equation (LBTE) in [Fu's thesis](https://doi.org/10.7916/d8-wkbr-m336) §5.4. It uses the same cubic vertices, frequency cutoff and energy integration as [SelfEnergy](SELF_ENERGY.md).

## Example

Run the synthetic central-force silicon model from the repository root.

```python
from irrephon import Transport
from benchmarks.check_transport import engine, radial

calc = Transport(engine([5, 5, 5], model=radial))
result = calc.solve(300, lbte=True)
print(result.rta, result.kappa)   # W/(m K)
print(result.spectral.discarded, result.spectral.null_fraction)
```

For existing force constants, construct `Transport(SelfEnergy(cubic, pairs, mesh))`. The mesh gives the three integration-grid divisions. `solve(T)` returns RTA by default. `solve(T, lbte=True)` computes both tensors. Set `sigma` in $\mathrm{THz}$ for Gaussian integration or omit it for linear tetrahedra. The temperature must be positive.

The primitive volume defaults to the absolute lattice determinant in $\mathrm{Å}^3$. For a 2D material, the default therefore includes the supercell vacuum. Supply `volume=area*thickness` in $\mathrm{Å}^3$ and report the chosen thickness, or multiply the vacuum-normalized in-plane conductivity by the supercell height in metres for sheet conductance.

## Temperature sweeps and symmetry

`calc.sweep(temperatures, ...)` takes the same options as `solve` and returns one result per temperature. It computes the vertices and energy weights once per external point, so extra temperatures cost little for RTA. LBTE keeps one collision matrix per temperature in memory and diagonalizes each.

`Transport(engine, symmetry=True)` evaluates only symmetry-distinct external points. It uses the space group, including nonsymmorphic operations, and time reversal. The LBTE is solved for vector fields with $Y(gq)=R_g Y(q)$, which contain the conductivity response. Each representative contributes the vector components allowed by its little group. The internal momentum sum still runs over the full grid.

| Fluorite grid | External points | Full LBTE matrix | Reduced LBTE matrix |
|---|---:|---:|---:|
| $10^3$ | 47 of 1000 | 9000, 0.65 GB | 702, 4 MB |
| $20^3$ | 256 of 8000 | 72000, 41 GB | 5121, 0.21 GB |

Sizes are matrix dimensions and storage in double precision. For Gaussian integration the reduced and full tensors agree to rounding. Linear tetrahedra split each cell along one diagonal and can break the point group. On coarse wurtzite test grids the conductivity tensors differed by up to $0.2\%$ for LBTE. Individual mode contributions can differ more. The difference should vanish with mesh convergence. The default is the full grid, which keeps earlier numbers unchanged.

The constructor compares every real-space harmonic and cubic block with its symmetry images and rejects a model that lacks the crystal symmetry. `symmetry_rtol` sets the [harmonic limit](HARMONIC.md), which is global and should be tightened when soft modes matter. With `symmetry=True`, `result.collision` and the eigenvalues of `result.spectral` belong to the reduced system. `result.spectral.solution`, rates and per-mode arrays remain on the full grid.

## Four-phonon scattering

Three-phonon processes are not always enough. In boron arsenide, and in many crystals at high temperature, the direct interaction of four phonons lowers the conductivity noticeably. Feng and Ruan worked out [the rates](https://arxiv.org/pdf/1510.00706). They need the fourth-order force constants, which irrephon measures [like those of any order](ORDER.md).

```python
from irrephon import FourPhonon, OrderInterpolator, SelfEnergy, Transport

calc = SelfEnergy(cubic, pairs, mesh)
quartic = OrderInterpolator(model4, coefficients4)   # an OrderMesh of order 4 and its fit
four = FourPhonon(calc, quartic, symmetry=True)
result = Transport(calc, symmetry=True, four_phonon=four).solve(1000, sigma=0.3)
print(result.rta)
print(result.hwhm, result.four_phonon)   # half widths from three and from four phonons, in THz
```

Three processes contribute. A phonon can split into three. It can meet a thermal phonon and turn into two others. Or it can merge with two thermal phonons into one. `FourPhonon.linewidth` returns the three parts separately, and `FourPhonon` states the formula. The rates are second order in the fourth-order force constants and grow roughly as $T^2$ at high temperature. Three-phonon rates grow as $T$.

Keep four limits in mind:

* **A Gaussian width is required.** Symmetry lets a pair of phonons scatter into an equivalent pair with exactly the same energy. Linear tetrahedra give such a process an infinite weight, so pass `sigma` in $\mathrm{THz}$ and check how the conductivity changes with it.
* **The full solution treats the two processes differently.** `result.kappa` returns phonons scattered by three-phonon processes to the modes they enter. Four-phonon rates only remove phonons, as in the relaxation-time approximation.
* **Frequencies stay harmonic.** The fourth-order force constants also [shift the frequencies](SELF_ENERGY.md), which `Transport` does not include.
* **The effort grows quickly.** The sum runs over pairs of wavevectors, so doubling each mesh division makes one linewidth 64 times as expensive. Start with a coarse mesh, and check how the conductivity changes with it.

The rates were compared with the [FourPhonon](https://arxiv.org/pdf/2104.04895) code for silicon described by the Stillinger–Weber potential. Both codes received the same force constants, a $4\times4\times4$ mesh, a temperature of 300 K and a fixed Gaussian width of 0.3 THz. FourPhonon was modified for this test to use the fixed width and to keep every process. The three-phonon rates agree to four decimals. The four-phonon rates from FourPhonon are up to 1.3% higher, because it gives full weight to processes in which two partners are the same mode, where irrephon gives them half. With FourPhonon's weights in irrephon, every mode agrees within 0.04%. The difference comes from a few terms of the sum and shrinks on a finer mesh. The conductivities in the relaxation-time approximation are 335 W/(m K) from irrephon and 318 W/(m K) from FourPhonon. Nearly all of that gap comes from the velocities of degenerate modes, for which irrephon uses the full velocity matrix.

`python -m benchmarks.compare_fourth_order` measures the fourth-order force constants of a silicon potential in two ways, with waves that move every atom and with triples of single displaced atoms. It prints the number of force calculations and the errors that random noise in the forces causes.

## Polar crystals

Pass a `HarmonicModel` with a [nonanalytic correction](HARMONIC.md) to `SelfEnergy`. Frequencies, eigenvectors and analytic velocities then include the dipole term. At $\Gamma$ the grid point uses zero macroscopic field.

## Quantities and units

With frequency $f$ in cyclic $\mathrm{THz}$, $x=hf/(k_B T)$ and $C=k_B[x/(2\sinh(x/2))]^2$, the heat capacity is in $\mathrm{eV}/\mathrm{K}$. The code evaluates the decaying exponential form. Cartesian group velocities are analytic derivatives of the harmonic dynamical matrix in the cell-phase convention. They are in $\mathrm{m}/\mathrm{s}$. For a multiplet of size $d$ within $10^{-7}\ \mathrm{THz}$ of its first frequency, the code projects each velocity operator onto the whole subspace. The diagnostic function `group_velocities(engine, q, direction=...)` resolves branches by diagonalizing along a Cartesian ray. At a cone, the slopes depend on the ray. The transport solvers need no ray choice. They retain all within-multiplet matrix elements and omit coherence between distinct frequencies.

We use the linewidth convention of thesis §5.2 throughout. The half width is $\Gamma$, the full width is $2\Gamma$, and the **population** relaxation rate in $\mathrm{ps}^{-1}$ is $4\pi\Gamma$ when $\Gamma$ is in $\mathrm{THz}$. In using Eq. (5.7), distinguish this rate from a half width in angular frequency. Optional diffuse boundaries add $|v|/L$, with `boundary_mfp_um` expressed in $\mathrm{\mu m}$. For a multiplet we assign the common RMS speed $\sqrt{\sum_\alpha \mathrm{Tr}(V_\alpha^2)/d}$. This is a basis-invariant boundary model. No boundary scattering is assumed by default.

For mode index $i=(q,j)$, let $B_i=\sqrt{C_i}\,v_i$. Here the velocity is the subspace mean. The mean contribution is

$$
\kappa_{\alpha\beta}=\frac{1}{N_q\Omega}
 \sum_i B_{i\alpha}Y_{i\beta},\qquad
 Y_{i\beta}^{\rm RTA}=B_{i\beta}/r_i,\qquad
 Y^{\rm LBTE}=M^+ B .
$$

Both solvers add the following term once per multiplet with common heat capacity and rate.

$$
\Delta\kappa_{\alpha\beta}=\frac{C}{N_q\Omega r}
 \left[\mathrm{Re}\,\mathrm{Tr}(V_\alpha V_\beta)
 -\frac{\mathrm{Tr}(V_\alpha)\mathrm{Tr}(V_\beta)}{d}\right].
$$

Averaging the coupling rows and columns within multiplets leaves the traceless current subject only to the diagonal rate in this model. This explains why the same term enters both solutions. It recovers opposite slopes at crossings even when the mean vanishes. Per-mode arrays share this term equally among partners.

Here $r$ contains the population rates, including any boundary contribution, and $M^+$ is the spectral pseudoinverse of the symmetric collision operator in $\mathrm{ps}^{-1}$. In the notation of [chapter 6](theory/6-interactions-transport.md#beyond-the-rta), $M=\mathrm{diag}(r)+A$. For the ordered triplet $(-q,p,q-p)$, the coupling $A$ connects the row at $q$ to the column at $-p$. Its weight sums all three energy delta functions with positive signs, times $1/\sinh(x/2)$ for the third mode, where $x=hf/k_BT$. We average inside degenerate subspaces, symmetrize over the row and column, and add the population rates on the diagonal. The RTA uses the independent linewidth rates. The comparison therefore uses phono3py's standalone RTA calculation, since its reducible LBTE diagnostic can include extra diagonal contributions from coupling.

* `calc.frequencies`, `calc.velocities` and `calc.engine.points` follow the same full-grid order. `calc.velocities` holds the trace means, `calc.velocity_covariance` the traceless contribution per partner and `calc.speeds` the RMS speeds.
* `result.hwhm` is the intrinsic three-phonon half width. `result.rates` includes optional [four-phonon](#four-phonon-scattering) and boundary rates. `result.capacities` is per mode.
* `result.mode_kappa` and `result.mode_rta` are symmetric Cartesian contributions of shape (points, branches, 3, 3). Sum over both leading axes to obtain the tensors.
* With LBTE, `result.collision` has flattened (point, branch) indices. `result.spectral` provides eigenvalues, the solution for all three drives, the number of discarded eigenmodes and the relative drive norm in that subspace.

The default relative rate cutoff is $10^{-10}$. The solver rejects unresolved rates of heat-carrying modes, negative collision eigenspaces with appreciable drive overlap, or a discarded subspace containing more than $10^{-7}$ of the drive norm. Dropping such a component would silently hide a divergence or an insufficiently resolved grid. Check the force model, grid and integration parameters before interpreting those cases.

A materially negative mode with negligible drive overlap is discarded with a warning. `result.collision_asymmetry` reports $\max|A-A^T|/\max|A|$ for the coupling before it is symmetrized and before the population rates are added, or `None` for RTA. A Gaussian value above $0.1\%$ warns. Aliased first-anchor cubic interpolation can break permutation symmetry off the force-constant mesh. Check mesh convergence and compare the weighted default with `SelfEnergy(..., average=False)`. Linear tetrahedron integration can introduce asymmetry even for symmetric vertices, so its diagnostic has no fixed warning threshold.

## Reproduction

Run `python -m tests.test_transport` for kinetic, velocity, boundary, spectral and lattice-rebasing checks. Run `python -m benchmarks.check_transport` in the optional [phono3py comparison environment](SELF_ENERGY.md) for an independent comparison of all six tensor components.

The synthetic silicon comparison uses phono3py 4.15.0. For intrinsic RTA the reference is `kappa_intra` with `transport_type="NJC23"` and `degenerate_intraband="intra-set"`. The total would include separate interband coherence. For the coupled correction compare LBTE minus standalone RTA using phono3py's population solver for both. This isolates the collision contribution because the traceless term cancels. The comparison checks both terms independently, without assuming the default directional velocities reproduce the full intraband current.

The table gives native $xx$ values in $\mathrm{W}/(\mathrm{m\,K})$. Intrinsic rows include transverse cubic derivatives of a radial interaction. The boundary rows use a longitudinal cubic model with a $0.1\ \mathrm{\mu m}$ mean free path. That model has unresolved heat-carrying modes without boundaries.

| Model | Grid | $T$ ($\mathrm{K}$) | Integration | RTA | LBTE |
|---|---:|---:|---|---:|---:|
| Intrinsic | $4^3$ | $300$ | Gaussian $0.35\ \mathrm{THz}$ | $81.43805$ | $78.95429$ |
| Intrinsic | $4^3$ | $300$ | Tetrahedra | $84.76036$ | $81.58604$ |
| Intrinsic | $5^3$ | $300$ | Gaussian $0.35\ \mathrm{THz}$ | $87.33905$ | $88.10113$ |
| Intrinsic | $5^3$ | $300$ | Tetrahedra | $88.30676$ | $85.59716$ |
| Intrinsic | $5^3$ | $600$ | Gaussian $0.35\ \mathrm{THz}$ | $40.45392$ | $41.45432$ |
| Intrinsic | $5^3$ | $600$ | Tetrahedra | $41.24168$ | $40.60682$ |
| Boundary | $5^3$ | $300$ | Gaussian $0.35\ \mathrm{THz}$ | $84.90084$ | $85.64341$ |
| Boundary | $5^3$ | $300$ | Tetrahedra | $84.15725$ | $83.54254$ |

For the boundary comparison only, the script also reruns the package with the directional speeds returned by each phono3py solver. This checks the conversion and collision solve at common boundary rates. Native RMS speeds change the example RTA by up to $0.22\ \mathrm{W}/(\mathrm{m\,K})$ relative to those directional speeds. A separate kinetic test checks RMS speeds against one-sided finite differences.

This comparison tests implementations on shared interaction models. It does not establish mesh convergence or validate experimental conductivity. Converge both the force-constant meshes and the transport integration mesh. The dense full-grid LBTE matrix alone requires $8(3n_a N_q)^2$ bytes, with additional arrays during diagonalization. RTA avoids that matrix. The current scope excludes isotope disorder and temperature-renormalized modes.

`python -m benchmarks.check_polar` repeats the comparison for a synthetic rocksalt crystal with Born charges $\pm1.1$ and dielectric constant $2.3$ on a $4^3$ grid. Both codes include the Gonze dipole term. At $300\ \mathrm{K}$ the $xx$ values in $\mathrm{W}/(\mathrm{m\,K})$ are below. The largest difference in any component is $2.2\times10^{-5}$.

| Integration | RTA | LBTE minus RTA |
|---|---:|---:|
| Gaussian $0.35\ \mathrm{THz}$ | $57.31981$ | $12.15105$ |
| Tetrahedra | $40.85499$ | $7.23728$ |
