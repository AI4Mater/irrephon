# Grüneisen parameters

This guide explains how to calculate the change of phonon frequencies with volume or strain from cubic force constants, and how to check it with strained cells.

**Before you start.** You need a harmonic model and a cubic fit. [Strain](theory/5-strain.md) explains why cubic terms determine Grüneisen parameters. [Step 6 of the tutorial](tutorial.md) is a complete small example.

**In short.** `StrainResponse(cubic, pairs)` combines the interpolated cubic force constants with the harmonic model. `response.modes(q).gamma` contains the Grüneisen parameter of each mode at $q$. Three questions need an answer first:

* **Which strain?** The default is a change of volume. Use `dimensions=2` for a sheet, or give a strain tensor.
* **Do the atoms relax?** If the strain allows internal shifts of the atoms, choose between fixed fractional coordinates and `relax=True`.
* **Is the crystal polar?** Then the strain derivative of the dipole term is needed as well, see [polar crystals](#polar-crystals).

## Usage

`model` is `OrderMesh(crystal, mesh, 3)`, `x` the coefficients of its fit, and `pairs` the harmonic force constants of the same primitive cell.

```python
from irrephon import OrderInterpolator, StrainResponse

fc3 = OrderInterpolator(model, x)
response = StrainResponse(fc3, pairs, dimensions=2, relax=False)
modes = response.modes([1/3, 1/3, 0])
print(modes.frequencies, modes.gamma)
```

`modes.frequencies` are in $\mathrm{THz}$, negative for unstable modes. $\gamma$ is NaN for modes with zero, unresolved or imaginary frequency. For a tensor from another source use `OrderInterpolator.from_tensors(model, blocks)`, where `model.ordered_keys()` lists the required tuples of wavevectors.

## Definition of the strain

The lattice changes from $A$ to $(1+sE)A$, or $e^{sE}A$, which is the same to first order. The reduced wavevector $q$ is fixed.

| Argument | $E$ | $s$ | $\gamma$ |
|---|---|---|---|
| `dimensions=3` (default) | $\mathbf 1/3$ | $\ln(\Omega/\Omega_0)$, volume relative to the unstrained cell | $-\partial\ln\omega/\partial\ln\Omega$ |
| `dimensions=2` | $P/2$, where $P$ projects onto the plane of the first two lattice vectors | logarithm of the area ratio | $-\partial\ln\omega/\partial\ln(\text{area})$ |
| `dimensions=1` | $P$ onto the first lattice vector | logarithm of the length ratio | $-\partial\ln\omega/\partial\ln(\text{length})$ |
| `strain=E` | any symmetric Cartesian matrix, such as `np.diag([0, 0, 1])` | amplitude | $-\partial\ln\omega/\partial s$ |

For a sheet, put the vacuum direction last and perpendicular to the plane, so that the strain does not change it. If you define $s$ as the linear strain along both axes of a sheet, $\gamma$ is twice as large.

## What it computes

The strain derivative of the harmonic force constants is a sum over the cubic ones, [PRB](https://doi.org/10.1103/PhysRevB.100.014303) Eq. (50):

$$
\frac{\partial\Phi_{\kappa\alpha,\kappa'\beta}(q)}{\partial s}=\sum_{R,R''\kappa''\lambda}\Phi_{0\kappa\alpha,\,R\kappa'\beta,\,R''\kappa''\lambda}\;e^{2\pi i\,q\cdot R}\,
\bigl[E\,r+z_{\kappa''}-z_\kappa\bigr]_\lambda ,\qquad r=A(R''+x_{\kappa''}-x_\kappa).
$$

The indices $\alpha$, $\beta$ and $\lambda$ are Cartesian directions. The vector $r$ points from atom $\kappa$ in cell 0 to atom $\kappa''$ in cell $R''$. The bracket is the relative displacement of the two atoms per unit of $s$, with the internal shifts $z$ of the next section. `force_derivative(q)` returns this matrix in $\mathrm{eV}/\mathrm{Å}^2$. `derivative(q)` divides it by $\sqrt{m_\kappa m_{\kappa'}}$ and returns $\partial\mathcal D/\partial s$. For an eigenvalue $\omega_j^2$ with the eigenvector $e_j$,

$$
\gamma_j=-\frac1{2\omega_j^2}\,e_j^\dagger\,\frac{\partial\mathcal D}{\partial s}\,e_j .
$$

In a degenerate set the code diagonalizes the matrix $e_i^\dagger(\partial\mathcal D/\partial s)e_j$. `mode_derivatives(D, Dprime)` does the last step for matrices from another source.

The cubic force constants use the closest copies of the atoms, seen from atom $\kappa$. This is the `"first"` packing of the [interpolation guide](ORDER_INTERPOLATION.md#choice-of-the-anchor), as in Fu's paper. The code then takes the Hermitian part of the result, which averages over the two choices $\kappa$ and $\kappa'$. `raw=True` returns the bare sum, without this average, without `repair_asr` and without the replacement of the [dipole part](#polar-crystals).

## Internal relaxation

With `relax=False` the fractional coordinates stay fixed, $z=0$. With `relax=True` the atoms shift until the harmonic forces vanish:

$$
\sum_{R'\kappa'\beta}\Phi_{0\kappa\alpha,R'\kappa'\beta}\,\bigl[E\,r+z_{\kappa'}-z_\kappa\bigr]_\beta=0\quad\text{for every }\kappa,\alpha .
$$

`response.internal` contains the shifts $z_\kappa$ in $\mathrm{Å}$ per unit of $s$, with zero mean. `relax=z` uses given shifts instead. The calculation assumes that the forces on the atoms vanish at $s=0$ and that all optical modes at $\Gamma$ are stable. The cell may be under stress. As in a periodic DFT cell, there is no macroscopic electric field. Fu's paper keeps the fractional coordinates fixed. The relaxation is an addition of irrephon.

## Checks

Repeat the calculation with a larger cubic mesh. The strain derivative weights each force constant with a distance, so it converges more slowly than the frequencies. In addition the code reports two numbers that should be small.

* **`response.acoustic_correction_relative`.** At $\Gamma$ the strain derivative must not couple uniform translations to optical modes. A finite mesh can violate this. The number is the relative size of the correction that would remove the coupling. Above $0.1\%$ the code warns. `repair_asr=True` applies the correction and distributes it over the shortest bonds, which also changes the result at other wavevectors. Use this option only to estimate the size of the error.
* **`response.affine_imbalance`.** With `relax=True`, the total force on the cell must vanish. The number is the relative size of the part that does not. If it is not negligible, the code warns above $10^{-8}$ and raises an error above $10\%$.

Small numbers do not prove convergence with the mesh. The harmonic force constants must obey the acoustic sum rule. Otherwise acoustic modes at $\Gamma$ get small positive frequencies and meaningless large values of $\gamma$. `response.modes(q, atol=...)`, in $\mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})$, sets the limit below which $\omega^2$ counts as zero.

## Polar crystals

Pass a polar [`HarmonicModel`](HARMONIC.md), called `harmonic` below, in place of `pairs`. The dipole term then enters the frequencies and eigenvectors. Its strain derivative needs Born charges and dielectric tensors from two strained cells:

```python
from irrephon.harmonic.nac import NacStrainDerivative

dipole = NacStrainDerivative(nac_minus, nac_plus, step)
response = StrainResponse(fc3, harmonic, nac_strain=dipole)
response.modes([0, 0, 0], q_direction=[1, 0, 0])
```

`nac_minus` and `nac_plus` are `NonanalyticCorrection` objects of the cells with $s=\mp$`step`. Without `nac_strain` the code warns, and the derivatives of longitudinal modes are incomplete.

**Why the dipole part is replaced.** The fitted cubic force constants contain the dipole interaction, summed over all periodic copies. The formula above assigns this sum to the closest copy and multiplies it by the wrong distance. The cubic dipole force constants decay as $1/r^4$. Multiplied by a distance they decay only as $1/r^3$, too slowly for the error to vanish on a large mesh. In a test with point charges it was $4$ to $5\%$ of $\partial\mathcal D/\partial s$ for all meshes from $2\times2\times2$ to $5\times5\times5$. The code therefore subtracts the dipole part of the sum and adds its exact derivative. This also changes the values at mesh points. If you removed the dipole part before the cubic fit, pass `full_tensors=False`.

**Small meshes.** The dipole term is a reciprocal Ewald sum. Its short-range remainder stays in the cubic force constants and must fit in the supercell. A larger `n_g` in `NonanalyticCorrection` or `HarmonicModel.from_full` shortens it. In the test on the $2\times2\times2$ mesh, the default `n_g=300` gave relative errors of $0.4\%$ at a general wavevector and $1\%$ at $X$. They were about $10^{-5}$ with `n_g=1000` and $10^{-6}$ with `n_g=3000`. At $\Gamma$ the error was always $10^{-6}$. Use the same `n_g` for all strained cells.

### Internal relaxation in polar crystals

Some strains cause internal shifts, for example a strain along $[111]$ in fluorite. The strained cells for the dielectric calculations must then contain the same shifts. Calculate the shifts first:

```python
from irrephon import internal_response, relaxed_crystal

z = internal_response(crystal, harmonic, E)            # Å per unit s, zero mean
cells = [relaxed_crystal(crystal, s, E, z) for s in (-step, step)]
# LEPSILON on both cells, one NonanalyticCorrection each, then
dipole = NacStrainDerivative(nac_minus, nac_plus, step)
response = StrainResponse(fc3, harmonic, strain=E, relax=True, nac_strain=dipole)
```

The code raises an error if the shifts in the dielectric cells differ from its own by more than $10^{-5}\ \mathrm{Å}$ per unit of $s$. The shifts depend on the harmonic mesh, so compare `response.internal` with a larger one.

For example, the archived force constants of $\mathrm{ZrO_2}$ on a $2\times2\times2$ mesh of conventional cells predict an oxygen shift of $\pm0.264\ \mathrm{Å}$ per component and unit strain along $[111]$, with $E_{ij}=1/3$. No calculation with a strained cell has tested this value yet.

## Direct strain calculations

As an independent test, `write_strain_inputs` prepares harmonic calculations in strained cells.

```python
from irrephon import read_strain, write_strain_inputs

write_strain_inputs(crystal, mesh, "strain", steps=(0.01, 0.02), polar=True)
# Add INCAR, KPOINTS and POTCAR, then run VASP in every folder with a POSCAR.
direct = read_strain("strain", reference=harmonic)
direct.modes(q).gamma
direct.step_derivatives(q)      # one central difference per amplitude
response = StrainResponse(fc3, harmonic, nac_strain=direct.nac_strain())
```

* **Files.** For each amplitude there are two cells, $e^{\pm sE}A$, each with its own harmonic design in a folder such as `s00_plus/harmonic`. With `polar=True` each cell also gets `s00_plus/dielectric/POSCAR` for a `LEPSILON` calculation of the primitive cell. `code="lammps"` and `code="qe"` with a template write the harmonic inputs for these programs, as in [`write_order_inputs`](ORDER.md#calculations-with-vasp-lammps-or-quantum-espresso). The dielectric calculations need VASP. Keep the cutoff energy and the k-point divisions the same in all cells.
* **Result.** `read_strain` checks the output files and returns central differences, extrapolated linearly in $s^2$ if there are several amplitudes. `reference` is the harmonic model at $s=0$. It is required with a single amplitude. With several amplitudes and no reference, the code extrapolates it from the strained cells.
* **Dipole term.** `direct.nac_strain()` is the central difference of the smallest amplitude, without extrapolation.
* **Internal shifts.** The fractional coordinates stay fixed by default, and the writer warns if the strain allows internal shifts. `internal=z` writes cells with the shifts $sz$. A relaxation with DFT is not needed, because the next term is even in $s$ and cancels in the central difference. For the comparison use `relax=direct.internal` and `direct.nac_strain()` in `StrainResponse`.

[Higher strain derivatives](HIGHER_STRAIN.md) continues with second and third derivatives.

## Tests and an example

```sh
python -m tests.test_gruneisen
python -m dft.graphene.gruneisen
```

Run these commands in a copy of the repository. The tests compare `StrainResponse` with harmonic force constants of strained model crystals, calculated independently.

| Model | Quantity | Largest difference |
|---|---|---:|
| Graphene with springs between neighbours, $3\times3$ mesh, three wavevectors | $\gamma$ | $3.6\times10^{-9}$ |
| Point charges and springs in wurtzite and fluorite | internal shifts per unit strain | $2\times10^{-5}\ \mathrm{Å}$ |
| The same | $\partial\mathcal D/\partial s$, relative | $10^{-5}$ |

Other tests cover three-body forces on an oblique cell, equally close copies, degenerate modes and different choices of the primitive cell.

The second command calculates $\gamma$ for graphene from [archived DFT forces](../dft/graphene/gruneisen.py) on the smallest mesh that contains $K$. This mesh is too small for converged values. Fig. 6(a) of the paper requires larger meshes.

| Point | Frequency ($\mathrm{THz}$) | $\gamma$ for the area | Multiplicity |
|---|---:|---:|---:|
| $\Gamma$ | $26.867$ | $-0.785$ | $1$ |
| $\Gamma$ | $47.576$ | $1.689$ | $2$ |
| $K$ | $16.161$ | $-1.205$ | $2$ |
| $K$ | $29.951$ | $-0.258$ | $1$ |
| $K$ | $37.044$ | $1.403$ | $2$ |
| $K$ | $39.376$ | $2.613$ | $1$ |

The three translations at $\Gamma$ have no $\gamma$.
