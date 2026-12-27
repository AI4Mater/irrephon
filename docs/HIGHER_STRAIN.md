# Strain derivatives through third order

The volume Grüneisen parameter $\gamma=-\partial\ln\omega/\partial\ln V$ measures the fractional change in a mode frequency $\omega$ as the volume $V$ changes. How quickly does that slope change? This guide computes derivatives of $\omega$ and $\omega^2$ through third order and shows how to specify the strain path.

**Before you start.** Read [Strain](theory/4-interpolation-strain.md#strain) and the guide on [Grüneisen parameters](GRUNEISEN.md). The $r$-th strain derivative needs the energy derivatives up to order $r+2$: cubic terms for the first, quartic for the second, quintic for the third.

**In short.** An *identity strain* stretches the crystal equally in all directions. Two questions have to be settled before numbers can be compared: which strain variable is used (`"trace"` or `"log"`), and whether the atoms relax inside the strained cell. The first section answers the first question, and [contraction and relaxation](#contraction-and-relaxation) the second.

Fu et al., Phys. Rev. B **100**, 014303 (2019), Eq. (50) gives the identity-strain derivative of an unweighted force matrix. The [thesis](https://doi.org/10.7916/d8-wkbr-m336), §5.1, gives the first-order connection to the Grüneisen parameter. The code uses the paper's affine contraction and extends it to static internal relaxation and perturbative mode derivatives.

## Convention and output

At fixed reduced wavevector, let $P$ project onto the space of the first $d$ lattice columns. For graphene, choose $d=2$ and put the vacuum axis last. The default `variable="trace"` uses

$$
F(t)=I+tP/d,\qquad t=\epsilon_A .
$$

For a biaxial linear expansion of $0.5\%$, $t=0.01$. The factors $d^{-r}$ in the order-$r$ contraction follow Eq. (50). The alternate `variable="log"` uses $s=\ln(A/A_0)$ in two dimensions and the corresponding log length or volume in one or three dimensions. At the origin, $t=d(\exp(s/d)-1)$, hence

$$
H_s'=H_t',\quad H_s''=H_t''+H_t'/d,\quad
 H_s'''=H_t'''+3H_t''/d+H_t'/d^2 .
$$

The first-order convention alone cannot distinguish these paths.

### General strain tensor

Pass a symmetric Cartesian tensor $E$ as `strain=E` instead of `dimensions`. The two variables then mean

* `variable="trace"`: $F(t)=I+tE$. The name is kept from the isotropic case, and $t$ is just the path parameter.
* `variable="log"`: $F(s)=\exp(sE)$, the path of `strained_crystal(crystal, s, E)`.

```python
import numpy as np
from irrephon import HigherStrainResponse

E = np.array([[0, 0, 0.5], [0, 0, 0], [0.5, 0, 0]])  # shear
response = HigherStrainResponse(cubic, pairs, (model4, x4), (model5, x5), strain=E, relax=True)
response.derivative(q, 2, variable="log")
```

First derivatives agree. When $E^2=kE$, as for a length, area or volume ($k=1/d$) and an axial strain $nn^T$ ($k=1$), both variables describe one path and the formulas above apply with $1/d$ replaced by $k$. Otherwise $\exp(sE)$ contains the additional strain $s^2E^2/2$, so the paths pass through different cells and their second derivatives describe different deformations. The code contracts each path separately.

Each call gives derivatives along one direction. The mixed derivative for two strains follows from three directions on the linear path,

$$
\partial_a\partial_b H=\tfrac12\left(H''_{E_a+E_b}-H''_{E_a}-H''_{E_b}\right).
$$

Pass the existing harmonic pairs, a third-order `OrderInterpolator` and pairs of `(OrderMesh, coefficients)` from the [order workflow](ORDER.md). The cubic and higher orders must share the same primitive structure, site ordering, origins and supercell matrix. Omit the quintic argument to stop at the second derivative.

```python
from irrephon import HigherStrainResponse

response = HigherStrainResponse(
    cubic, pairs, (model4, x4), (model5, x5), dimensions=2, relax=False
)
q = [1/3, 1/3, 0]
phi2 = response.force_derivative(q, 2, raw=True)
D2 = response.derivative(q, 2)
modes = response.modes(q, variable="trace")
print(modes.variable, modes.stiffness_derivatives[1])  # Fig. 6(b) quantity
print(modes.stiffness_derivatives[2])                 # Fig. 6(c) quantity
```

Rows 0, 1 and 2 are actual first, second and third derivatives. Columns are modes.

* `force_derivative` returns Cartesian derivatives in $\mathrm{eV}/\mathrm{Å}^2$. The default takes the Hermitian part. `raw=True` exposes the first-anchor result for checking aliasing.
* `derivative` returns mass-weighted derivatives in $\mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})$. `modes.eigenvalue_derivatives` includes intermode coupling. For a common atomic mass, `stiffness_derivatives` multiplies those rows by that mass to obtain derivatives of $m\omega^2$ in $\mathrm{eV}/\mathrm{Å}^2$ as labelled in Fig. 6(b–c). Unequal masses give `None` for this field.
* `frequency_derivatives` gives $\mathrm{THz}$ per strain power. Nonpositive and unresolved modes give NaN. At a degeneracy, the solver diagonalizes the first-order perturbation within the eigenspace, then the effective second-order operator within each remaining tie, then the third-order operator within any further ties. It includes coupling through other eigenvalues and through branches split at first order. Branches are ordered by their successive derivatives. Sorting the negative-strain frequencies independently can interchange branches.

## Contraction and relaxation

The inverse transform contracts each strain leg against the mean shortest-image motion relative to the first site. Contributions from tied images are shared equally. Only the surviving two-leg blocks are stored after contraction. The unweighted matrix derivatives along the trace path are

$$
H'=\Phi_3[v],\quad
 H''=\Phi_4[v,v]+\Phi_3[w],\quad
 H'''=\Phi_5[v,v,v]+3\Phi_4[v,w]+\Phi_3[z].
$$

Here $v$ is the affine displacement plus the first internal shift. On the path $\exp(sE)$ the motions $w$ and $z$ also contain the affine terms $E^2r$ and $E^3r$, and the force balance below gains the matching drives. With clamped ions on the linear path $w=z=0$. For `relax=True`, the static force balance on the optical subspace at $\Gamma$ gives the second and third internal shifts

$$
\Phi_2 w=-\Phi_3[v,v],\qquad
 \Phi_2 z=-\Phi_4[v,v,v]-3\Phi_3[v,w].
$$

The shifts have zero arithmetic mean. `internal_derivatives()` returns their Cartesian values in $\mathrm{Å}$ per strain power, including the first-order shift. The calculation assumes equilibrium, translational invariance and a stable optical stiffness.

Inspect `imbalances` and `acoustic_residuals` and compare multiple meshes. Higher moments weight distant interactions more strongly. A small acoustic residual cannot establish mesh convergence. No acoustic repair is applied. The input basis and ordered blocks can still be expensive for large meshes.

## Polar crystals

Pass a polar `HarmonicModel` and the dipole tensors of several strained cells. Second derivatives need at least two nonzero strains and third derivatives three. Use pairs $\pm s$.

```python
from irrephon import NacStrainPath

path = NacStrainPath([nac_m2, nac_m1, nac_p1, nac_p2], [-0.02, -0.01, 0.01, 0.02])
response = HigherStrainResponse(cubic, model, (model4, x4), (model5, x5), nac_path=path)
response.derivative([0, 0, 0], 2, q_direction=[0, 0, 1])
```

The strains are $s$ in the cells $\exp(sE)A$ of `strained_crystal`, a log length, area or volume by default. For a general tensor pass the same $E$ to `strained_crystal`, `relaxed_crystal`, `internal_response` and the response. Unless $E^2=kE$, these cells determine only `variable="log"`. The default variable then raises an error, so name the variable in every call. For a [direct strain run](GRUNEISEN.md) use `nac_path=direct.nac_path()`. The code interpolates the Born charges and dielectric tensor through all strains. It then differentiates the exact dipole matrix along the same path. The dipole part of each contracted tensor is subtracted, as explained for the [first order](GRUNEISEN.md). Pass `full_tensors=False` if the dipole was removed before the fits.

With `relax=True` the higher internal shifts include the dipole drive at zero macroscopic field. The dipole tensors must come from cells that follow the internal shifts. Clamped cells raise an error at first order. Start from the first-order shift and refine:

1. Build cells with `relaxed_crystal(crystal, s, dimensions, z1)`, where `z1 = internal_response(crystal, model, dimensions)`, and compute their tensors.
2. `z = response.internal_derivatives(variable="log")` then holds every derivative of the internal shift. The code warns that the cells, which were built from the first-order shift, do not follow it.
3. Recompute the tensors at `relaxed_crystal(crystal, s, dimensions, z)`. For third derivatives repeat this once more.

Cells relaxed directly in DFT also work and need no repetition. The code uses its own shifts for the geometry and warns if the measured ones differ by more than $2\%$, or $10^{-3}r!$ $\mathrm{Å}$ at order $r$.

## Verification

Run `python -m tests.test_higher_strain`. The tests compare two graphene meshes, a skewed angular three-body model, a wurtzite axial model, a relaxed two-species chain and a degenerate Hermitian problem. The [polar tests](../tests/test_polar_higher.py) use a tetragonal crystal of point charges and springs with one free coordinate. Cells at finite strain are relaxed with independent Ewald forces. With exact tensors that contain the long-range dipole on a $2\times2\times2$ mesh, first and second derivatives agree to a relative $10^{-6}$ at general, zone-boundary and $\Gamma$ wavevectors, clamped and relaxed. Third derivatives are tested with springs and strain-dependent dipole tensors to $3\times10^{-5}$. A strain with shear and axial parts, which frees all three relative coordinates, is compared with finite strain on both paths for clamped springs and along $\exp(sE)$ for the polar crystal, clamped and relaxed. An oblique three-body crystal checks relaxation on both paths through second order. These are synthetic validation cases. A numerical reproduction of the graphene curves in Fig. 6(b–c) requires electronic forces for the fourth and fifth orders.
