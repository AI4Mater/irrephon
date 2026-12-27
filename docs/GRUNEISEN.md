# Cubic interpolation and mode Grüneisen parameters

This guide shows how to use fitted cubic derivatives at wavevectors outside the mesh, and how to get the change of phonon frequencies with volume from them.

**Before you start.** You need a harmonic model and a cubic fit. [Interpolation and strain](theory/4-interpolation-strain.md) explains why cubic terms determine Grüneisen parameters. [Step 6 of the tutorial](tutorial.md) computes them and checks them against a direct calculation.

**In short.** `OrderInterpolator(model, x)` evaluates the cubic tensor anywhere. `StrainResponse` combines it with the harmonic model and returns $\gamma$ for each mode. If the strained crystal allows internal motion by symmetry, decide whether to hold fractional coordinates fixed or let the atoms relax. For polar crystals read the section on [other strains and polar crystals](#other-strains-and-polar-crystals) first. As an independent test, [direct strain calculations](#direct-strain-calculations) give the same quantity from phonons at two volumes.

## How it works

First transform the fitted cubic tensor from the wavevector mesh to real space. Then contract one of its three displacement indices with the motion of each atom under a uniform dilation. The two remaining indices describe the change in harmonic force constants. See Fu et al., PRB 100, 014303 (2019), Sec. II H, Eqs. (25)–(30), (50)–(51), and [Fu's thesis](https://doi.org/10.7916/d8-wkbr-m336) §§3.2 and 5.1.

## Usage

Given `model = OrderMesh(crystal, mesh, 3)`, a fitted vector `x`, and harmonic `Pair` objects in the same primitive cell and site order:

```python
from irrephon import OrderInterpolator, StrainResponse

fc3 = OrderInterpolator(model, x)
tensor = fc3.tensor([[.1, .2, 0], [.2, .1, 0], [-.3, -.3, 0]], packing="weighted")
response = StrainResponse(fc3, pairs, dimensions=2, relax=False)
modes = response.modes([1/3, 1/3, 0])
print(modes.frequencies, modes.gamma)
```

Use the fitted coefficients in `model.orbits` order. The printed graphene invariants use a different basis. See [named derivatives](IRREDUCIBLE.md). For an external Cartesian tensor use `OrderInterpolator.from_tensors(model, blocks)`, where `model.ordered_keys()` lists the required keys. Each is an ordered triple of indices into `model.points`. The complete tensor must obey permutation, time reversal and the acoustic sum rule.

## Fourier convention

Each of the three legs is an incoming reduced wavevector. Their sum must be reciprocal. With cell-phase displacements $u(R)=\sum_q e^{2\pi i q\cdot R}u(q)$, the Cartesian energy tensor has positive Fourier phases. The inverse uses negative phases and normalization $1/N_q^2$ on the two free legs. This follows the package energy convention. The output has shape $(3n,3n,3n)$ in atom-major Cartesian order and units $\mathrm{eV}/\mathrm{Å}^3$, without masses or a factorial.

`fc3.real_space(atoms, cells)` returns the real block of one cluster of three atoms. [Real-space representation](ORDER_INTERPOLATION.md#real-space-representation) describes how the blocks are stored. For each leg relative to the first atom, the anchor, all shortest interatomic images share equal weight. Taking the product of the two mean phases implements the image multiplicities of Eq. (29).

Fu's construction anchors the first atom. Request it with `tensor(Q, packing="first")`. `StrainResponse` uses it too. It has finite real-space support. When the mesh aliases interactions, changing the anchor can change an off-mesh result even after permuting tensor indices back. The default, `packing="symmetric"`, removes this ambiguity with a [projection](ORDER_INTERPOLATION.md#real-space-representation) that can also change the tensor away from the mesh.

To average over the three choices of anchor with momentum-dependent weights, request `tensor(Q, packing="weighted")`. The weight for leg $i$ is proportional to $\sum_R\sin^2(\pi q_i\cdot R)$. We use all shortest translations in each of the seven nonzero parity classes of the direct lattice modulo twice that lattice. A unimodular basis change permutes these classes. Including all ties retains point symmetry, and the classes span even a highly anisotropic lattice.

This optional average preserves leg permutations and suppresses a $\Gamma$ anchor so that translations on that leg sum to zero. All of these choices agree on the mesh. The weights can depend on the approach direction at simultaneous $\Gamma$, where the interpolated tensor may lack a linear derivative. Avoid using the average as a compact real-space model or where all three wavevectors approach $\Gamma$ together.

## Strain and normalization

At fixed reduced $q$, $s=\ln(V_d/V_{d,0})$ for length, area or volume. The infinitesimal deformation is $P_d/d$, where $P_d$ projects onto the first $d$ lattice columns. Use `dimensions=2` for a sheet spanned by the first two columns. This keeps a perpendicular vacuum direction fixed. A tilted third vector also strains through its in-plane projection. The default is 3. For uniform in-plane linear strain the log-frequency slope is twice the area slope.

With $r_{ac}(U)=A(U+\tau_c-\tau_a)$, the ordered unweighted derivative from Eq. (50) is

$$
H_{a i,b j}(q)=\sum_{T,U,c,k}\Phi^{(3)}_{0a i,Tb j,Uc k}
 e^{2\pi i q\cdot T}
 [P_d r_{ac}(U)/d + z_c-z_a]_k .
$$

The uniform acoustic eigenvector cancels the atom-count normalization. Subtracting the anchor motion uses the acoustic sum rule. For clamped fractional coordinates $z=0$. With `relax=True`, the code solves static harmonic force balance for the additional Cartesian shift per unit $s$ in the optical subspace. This requires equilibrated, reciprocal harmonic constants satisfying the acoustic rule and positive optical stiffness. `response.internal` stores the shifts in $\mathrm{Å}$ per unit $s$ with zero mean. Internal relaxation is a static extension beyond the fixed-basis example in the paper.

For relaxation the equilibrium atomic forces must vanish. Residual stress is allowed. The response is at zero macroscopic field, as in a periodic DFT cell. The solver removes the uniform component of the affine drive and reports its norm divided by the drive norm as `affine_imbalance`. When symmetry cancels the drive, this ratio can be large even for negligible forces. Warnings and rejection require a removed norm above both $10^{-10}\ \mathrm{eV}/\mathrm{Å}$ and $10^{-8}$ times the root sum of squared individual bond contributions. Above that floor, fractions over $10^{-8}$ warn and fractions over $10\%$ raise. Check internal shifts across mesh sizes to assess convergence.

`force_derivative(q, raw=True)` returns $H$. The default takes its Hermitian part, averaging the two phonon anchors. For finite meshes the $\Gamma$ result may couple translations to optical modes. By default the code reports the size of a possible correction without applying it. `acoustic_correction_norm` is the Frobenius norm in $\mathrm{eV}/\mathrm{Å}^2$ and `acoustic_correction_relative` compares it with the Hermitian $\Gamma$ matrix. Above $0.1\%$ the code warns, subject to a numerical floor. A small correction alone cannot establish convergence.

With `repair_asr=True` the code replaces the Hermitian $\Gamma$ derivative by $P^T H_{\rm herm}P$, where $P$ subtracts the mass-weighted mean displacement. This preserves the mass-weighted $\Gamma$ optical block for unequal masses. The difference is distributed over shortest bonds, changing derivatives at finite $q$ independently of the cubic tensor. Use this option to assess sensitivity.

`derivative(q)` applies both inverse square-root mass factors. In a degenerate eigenspace of the mass-weighted dynamical matrix, diagonalize the projected derivative to obtain slopes and the corresponding eigenvectors. For positive eigenvalues $\lambda$, $\gamma=-\lambda'/(2\lambda)$. The returned frequencies are signed $\mathrm{THz}$. Zero, unresolved and unstable modes have NaN $\gamma$. Enforce the harmonic acoustic sum rule on the input pairs. Tiny positive translation eigenvalues above `atol` can give spurious large $\gamma$. Set `response.modes(q, atol=...)` in eigenvalue units ($\mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})$). Use `mode_derivatives(D, Dprime)` for matching externally computed mass-weighted matrices, including finite-strain comparisons.

## Other strains and polar crystals

`StrainResponse(..., strain=E)` replaces the isotropic choice by a symmetric Cartesian tensor per unit $s$, such as `np.diag([0, 0, 1])` for an axial strain.

For a polar crystal pass a [`HarmonicModel`](HARMONIC.md) as `pairs`. We call this model `harmonic` below. Its dipole term enters the frequencies and eigenvectors. The strain derivative of that term needs Born charges and dielectric tensors from two strained cells.

```python
from irrephon.harmonic.nac import NacStrainDerivative

dipole = NacStrainDerivative(nac_minus, nac_plus, step)
response = StrainResponse(fc3, harmonic, nac_strain=dipole)
response.modes([0, 0, 0], q_direction=[1, 0, 0])
```

By default the code assumes that the fitted forces include the dipole contribution. The code subtracts the dipole part of the mesh contraction and adds the exact derivative. For a tensor fitted after removing the dipole, pass `full_tensors=False`. Without `nac_strain` the code warns and the dipole part stays as the mesh contraction gives it.

The subtraction changes values at mesh points too. A fit on a mesh sums all periodic images of a bond, and the contraction assigns them the shortest bond vector. A dipole force constant decays as $1/r^3$ and its gradient times the bond length does as well, so the misassigned images leave a contribution at $\Gamma$ that no mesh size removes. In a point-charge test it was $4$ to $5\%$ of the dynamical-matrix derivative on $2\times2\times2$ through $5\times5\times5$ meshes. The code evaluates the same contraction for the dipole alone and removes it. The far part needs only the measured Born charges and dielectric tensor. Strain dependence of these tensors is interpolated on the mesh and converges with it.

The model dipole is a reciprocal Ewald sum. Its short-range remainder stays in the cubic tensor and must fit inside the mesh. A larger `n_g` in `NonanalyticCorrection` or `HarmonicModel.from_full` makes the remainder shorter. In the $2\times2\times2$ point-charge test the default `n_g=300` left relative errors of $0.4\%$ at a general wavevector and $1\%$ at $X$, `n_g=1000` about $10^{-5}$ and `n_g=3000` $10^{-6}$. $\Gamma$ was accurate to $10^{-6}$ in all cases. On small meshes repeat the result with a larger `n_g`, and use the same value for all strained cells.

[Second and third derivatives](HIGHER_STRAIN.md) treat polar crystals in the same way.

### Internal relaxation in polar crystals

Some strains free internal coordinates, such as [111] in fluorite. The dipole cells must then carry the same atomic shifts as the cubic contraction, so compute the shifts first and run the dielectric calculations on relaxed cells.

```python
from irrephon import internal_response, relaxed_crystal

z = internal_response(crystal, model, E)               # Å per unit s, zero mean
cells = [relaxed_crystal(crystal, s, E, z) for s in (-step, step)]
# LEPSILON on both cells, one NonanalyticCorrection each, then
dipole = NacStrainDerivative(nac_minus, nac_plus, step)
response = StrainResponse(fc3, model, strain=E, relax=True, nac_strain=dipole)
```

`relax=z` uses a given array of shifts instead of solving for them. The code raises if the dipole cells follow other shifts, up to $10^{-5}\ \mathrm{Å}$ per unit $s$. It cannot tell from the cubic tensor whether the harmonic mesh is converged, so check `response.internal` against a larger mesh.

A lattice sum of bond moments converges only conditionally for dipoles. The solver takes the dipole part of the force from strain as the slope of the dipole matrix at $\Gamma$ without its singular shell. The archived $2\times2\times2$ conventional-cell constants of $\mathrm{ZrO_2}$ give an oxygen shift of $\pm0.264\ \mathrm{Å}$ per component and unit [111] strain with $E_{ij}=1/3$. This is a harmonic prediction without a strained DFT check.

## Direct strain calculations

`write_strain_inputs` prepares an independent finite-strain reference for any crystal.

```python
from irrephon import read_strain, write_strain_inputs

write_strain_inputs(crystal, mesh, "strain", steps=(0.01, 0.02), polar=True)
# Add INCAR, KPOINTS and POTCAR, then run VASP in every folder with a POSCAR.
direct = read_strain("strain", reference=model)
direct.modes(q).gamma
direct.step_derivatives(q)      # one central difference per amplitude
response = StrainResponse(fc3, harmonic, nac_strain=direct.nac_strain())
```

Each amplitude has the cells $e^{\pm sE}A$ at fixed reduced coordinates, and each cell has its own harmonic design in a folder such as `s00_plus/harmonic`, written by [`write_order_inputs`](ORDER.md#calculations-with-vasp-lammps-or-quantum-espresso). With `polar=True` every cell also gets `s00_plus/dielectric/POSCAR` for a `LEPSILON` run on the primitive cell. With `code="lammps"` or `code="qe"` and a template, the harmonic inputs are written for those programs. The dielectric runs need VASP. The reader needs full output files, not bare force tables. It checks lattice vectors, positions and force residuals, and restores the site order. The derivative is a central difference, extrapolated linearly in $s^2$ when there are several amplitudes. Without a reference the zero-strain matrix comes from the even part in the same way. A single amplitude requires a reference. `nac_strain()` is the central difference of one amplitude, by default the smallest, without extrapolation.

Reduced coordinates stay clamped by default, and the writer warns when the symmetry of the strained cell allows internal relaxation. Pass `internal=z` to write the relaxed response instead. No ionic relaxation in DFT is needed, since the second-order motion is even in $s$ and cancels in the central difference. Read the result with the same `read_strain`, and use `relax=direct.internal` together with `direct.nac_strain()` in `StrainResponse`. Keep the cutoff energy and k-point divisions equal in all strained cells.

## Verification

```sh
python -m tests.test_gruneisen
python -m dft.graphene.gruneisen
```

The analytic graphene test uses a radial nearest-neighbour potential with balanced tension. The nonlinear forces are evaluated at the actual displaced bond lengths. Five bundled directions and three steps on a $3\times3\times1$ mesh determine 121 coefficients. The independent reference recomputes the harmonic Hessian at area strains $\pm0.00001$. At three generic wavevectors the largest difference across the 18 mode parameters was $3.6\times10^{-9}$. A three-body dot-product potential on an oblique unequal-mass cell checks clamped and relaxed derivatives against finite strain. [Polar relaxation](../tests/test_polar_relax.py) is checked with point charges and springs in wurtzite and fluorite. The reference relaxes finitely strained cells with separate Ewald forces and matches the internal shifts to $2\times10^{-5}\ \mathrm{Å}$ per unit strain and the phonon derivatives to a relative $10^{-5}$, at a general wavevector and at $\Gamma$ along two directions. [Higher polar derivatives](../tests/test_polar_higher.py) also use exact cubic tensors with the long-range dipole. Other tests cover primitive shears, tied images, complex off-mesh phases, wurtzite symmetry, internal relaxation, bulk normalization and degeneracies.

The [archived-data example](../dft/graphene/gruneisen.py) uses the harmonic fit at $\Gamma$ and $K$ and the measured HS-BID coefficients. It gives the following **small-mesh predictions**.

| Point | Frequency ($\mathrm{THz}$) | Area $\gamma$ | Multiplicity |
|---|---:|---:|---:|
| $\Gamma$ | $26.867$ | $-0.785$ | $1$ |
| $\Gamma$ | $47.576$ | $1.689$ | $2$ |
| $K$ | $16.161$ | $-1.205$ | $2$ |
| $K$ | $29.951$ | $-0.258$ | $1$ |
| $K$ | $37.044$ | $1.403$ | $2$ |
| $K$ | $39.376$ | $2.613$ | $1$ |

The three $\Gamma$ translations have undefined $\gamma$. $K$ and $\bar K$ agree. Even at mesh points the strain moment depends on real-space image assignments. The small mesh cannot establish convergence of this moment. Reproducing Fig. 6(a) requires larger meshes and independent strained DFT data.
