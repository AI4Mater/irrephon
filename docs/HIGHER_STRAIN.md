# Higher strain derivatives

A [Grüneisen parameter](GRUNEISEN.md), $\gamma=-\partial\ln\omega/\partial s$, contains the first derivative of a frequency with respect to a strain $s$, for example $s=\ln(\Omega/\Omega_0)$ for a change of the volume from $\Omega_0$ to $\Omega$. This guide explains how to calculate the second and third derivatives of $\omega$ and $\omega^2$ from quartic and quintic force constants.

**Before you start.** Read [Strain](theory/5-strain.md#strain) and the guide on [Grüneisen parameters](GRUNEISEN.md). The $r$-th strain derivative needs energy derivatives up to the order $r+2$: cubic terms for the first, quartic for the second, quintic for the third.

**In short.** `HigherStrainResponse` takes the force constants of all orders, and `response.modes(q)` returns the derivatives of every mode. Second and third derivatives depend on details that do not matter for the first. State which strain variable you use, and whether the atoms relax.

## Usage

`cubic` is a third-order `OrderInterpolator` and `pairs` the harmonic force constants. The higher orders are pairs of an `OrderMesh` and its fitted coefficients, from the [general workflow](ORDER.md). All orders need the same primitive cell, and the cubic and higher orders the same supercell matrix. Without the quintic argument the calculation stops at the second derivative.

```python
from irrephon import HigherStrainResponse

response = HigherStrainResponse(
    cubic, pairs, (model4, x4), (model5, x5), dimensions=2, relax=False
)
q = [1/3, 1/3, 0]
phi2 = response.force_derivative(q, 2)
D2 = response.derivative(q, 2)
modes = response.modes(q, variable="trace")
print(modes.variable, modes.stiffness_derivatives[1])  # PRB Fig. 6(b)
print(modes.stiffness_derivatives[2])                  # PRB Fig. 6(c)
```

| Result | Content | Unit |
|---|---|---|
| `force_derivative(q, r)` | $r$-th derivative of $\Phi(q)$ | $\mathrm{eV}/\mathrm{Å}^2$ |
| `derivative(q, r)` | $r$-th derivative of $\mathcal D(q)$ | $\mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})$ |
| `modes.eigenvalue_derivatives` | Derivatives of $\omega^2$ | $\mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})$ |
| `modes.stiffness_derivatives` | Derivatives of $m\omega^2$, if all atoms have the same mass $m$, otherwise `None` | $\mathrm{eV}/\mathrm{Å}^2$ |
| `modes.frequency_derivatives` | Derivatives of the frequency. NaN for unstable and unresolved modes | $\mathrm{THz}$ |

Rows 0 and 1 of the mode arrays are the first and second derivatives. With quintic force constants, row 2 is the third. No factorials are included. The columns are the modes. The derivatives of the modes include the coupling between different modes that the strain causes. In a degenerate set the code first diagonalizes the first derivative. If modes remain degenerate, it continues with the second and then the third.

`force_derivative` returns the Hermitian part. `raw=True` returns the sum with the first atom as the anchor. In nonpolar crystals the difference is a measure of the error of a small mesh. In polar crystals `raw=True` also omits the replacement of the dipole part.

## Strain variables

The argument `variable` selects how the lattice depends on the strain.

| `variable` | Lattice | Meaning for `dimensions=d` |
|---|---|---|
| `"trace"` (default) | $(1+tE)A$ with $E=P/d$ | $t$ is the sum of the strains along $d$ axes, Fu's $\epsilon_A$ |
| `"log"` | $e^{sE}A$ with $E=P/d$ | $s$ is the logarithm of the length, area or volume, divided by its value without strain |

$P$ projects onto the space of the first $d$ lattice vectors. For a sheet use `dimensions=2` and put the vacuum direction last. An expansion of $0.5\%$ along both axes is then $t=0.01$. This is the variable of PRB Eq. (50).

The two variables are related by $t=d\,(e^{s/d}-1)$. Their first derivatives at zero strain are equal, the higher ones are not:

$$
\frac{\partial^2\Phi}{\partial s^2}=\frac{\partial^2\Phi}{\partial t^2}+\frac1d\,\frac{\partial\Phi}{\partial t},\qquad
\frac{\partial^3\Phi}{\partial s^3}=\frac{\partial^3\Phi}{\partial t^3}+\frac3d\,\frac{\partial^2\Phi}{\partial t^2}+\frac1{d^2}\,\frac{\partial\Phi}{\partial t}.
$$

### General strain tensor

Pass a symmetric Cartesian matrix as `strain=E` instead of `dimensions`:

```python
import numpy as np
from irrephon import HigherStrainResponse

E = np.array([[0, 0, 0.5], [0, 0, 0], [0.5, 0, 0]])  # shear
response = HigherStrainResponse(cubic, pairs, (model4, x4), (model5, x5), strain=E, relax=True)
response.derivative(q, 2, variable="log")
```

The lattices are $(1+tE)A$ and $e^{sE}A$ as before. If $E^2=bE$ with a number $b$, both variables describe the same series of cells, and the relations above hold with $1/d$ replaced by $b$. This is true for a length, an area, a volume and an axial strain. Otherwise $e^{sE}$ contains the additional strain $s^2E^2/2$. The two variables then describe different cells, and the code calculates each separately.

Each object gives derivatives along one strain $E$. The mixed derivative for two strains $E_1$ and $E_2$ follows from three calculations with `variable="trace"`:

$$
\frac{\partial^2\Phi}{\partial t_1\,\partial t_2}=\frac12\left(\Phi''_{E_1+E_2}-\Phi''_{E_1}-\Phi''_{E_2}\right).
$$

Here $\Phi''_E$ is the second derivative along the strain $E$.

## Contraction and relaxation

A strain moves each atom, relative to the first atom of the cluster, by

$$
t\,v^{(1)}+\frac{t^2}2\,v^{(2)}+\frac{t^3}6\,v^{(3)}+\cdots
$$

The chain rule gives the derivatives of the harmonic force constants,

$$
\begin{aligned}
\Phi'&=\Phi_3[v^{(1)}],\\
\Phi''&=\Phi_4[v^{(1)},v^{(1)}]+\Phi_3[v^{(2)}],\\
\Phi'''&=\Phi_5[v^{(1)},v^{(1)},v^{(1)}]+3\,\Phi_4[v^{(1)},v^{(2)}]+\Phi_3[v^{(3)}].
\end{aligned}
$$

$\Phi_N$ are the force constants of order $N$, and the square brackets contain the displacements by which the legs beyond the second are multiplied.

* **Fixed fractional coordinates,** `relax=False`. For `"trace"`, $v^{(1)}=E\,\Delta r$ and $v^{(2)}=v^{(3)}=0$, where $\Delta r$ is the vector from the first atom. This is the case in Fu's paper. For `"log"`, $v^{(2)}=E^2\Delta r$ and $v^{(3)}=E^3\Delta r$.
* **Relaxed atoms,** `relax=True`. The displacements also contain internal shifts $z^{(1)}_\kappa$, $z^{(2)}_\kappa$ and $z^{(3)}_\kappa$ of the atoms in the cell. The shifts follow from the condition that the forces vanish at every strain. For `"trace"`, the second and third shifts obey

$$
\Phi_2[v^{(2)}]=-\Phi_3[v^{(1)},v^{(1)}],\qquad
\Phi_2[v^{(3)}]=-\Phi_4[v^{(1)},v^{(1)},v^{(1)}]-3\,\Phi_3[v^{(1)},v^{(2)}].
$$

`internal_derivatives()` returns $z^{(1)}$, $z^{(2)}$ and, with quintic force constants, $z^{(3)}$ in $\mathrm{Å}$, with zero mean over the atoms. The calculation assumes that the forces vanish at zero strain and that the optical modes at $\Gamma$ are stable.

**Checks.** `response.acoustic_residuals` and `response.imbalances` measure violations of the acoustic sum rule and of the balance of forces. Both should be small. They do not show whether the mesh is large enough. Higher derivatives contain higher powers of the distance and need larger meshes than the first, so compare two meshes.

## Polar crystals

Pass a polar `HarmonicModel` and the dipole tensors of several strained cells. Second derivatives need at least two nonzero strains, and third derivatives three. Use pairs $\pm s$.

```python
from irrephon import NacStrainPath

path = NacStrainPath([nac_m2, nac_m1, nac_p1, nac_p2], [-0.02, -0.01, 0.01, 0.02])
response = HigherStrainResponse(cubic, harmonic, (model4, x4), (model5, x5), nac_path=path)
response.derivative([0, 0, 0], 2, q_direction=[0, 0, 1])
```

* **Cells.** The strains are the values of $s$ in the cells $e^{sE}A$. `strained_crystal(crystal, s, E)` from `irrephon.anharmonic.gruneisen` builds them. Use the same $E$ in all functions. After a [direct strain calculation](GRUNEISEN.md#direct-strain-calculations), `direct.nac_path()` returns the path.
* **Variable.** Unless $E^2=bE$, these cells give derivatives only for `variable="log"`. The default then raises an error, so name the variable in every call.
* **Method.** The code interpolates the Born charges and dielectric tensors in the strain and differentiates the exact dipole matrix. It replaces the dipole part of each contracted tensor, as for the [first derivative](GRUNEISEN.md#polar-crystals). If you removed the dipole part before the fits, pass `full_tensors=False`.

**Relaxed polar crystals.** With `relax=True`, the cells for the dielectric calculations must contain the internal shifts. They are not known in advance beyond first order, so iterate:

1. Calculate `z1 = internal_response(crystal, harmonic, dimensions)`, build the cells with `relaxed_crystal(crystal, s, dimensions, z1)`, and calculate their dipole tensors.
2. Create the response. `z = response.internal_derivatives(variable="log")` contains the shifts of all orders. The code warns that the cells do not follow the higher ones.
3. Calculate the tensors again in the cells `relaxed_crystal(crystal, s, dimensions, z)`. For third derivatives, repeat this step once more.

Cells relaxed with DFT are also possible and need no iteration. The code uses its own shifts for the positions. It compares them with the shifts in the cells. The allowed difference at order $r$ is $2\%$ of the largest component or $10^{-3}\,r!\ \mathrm{Å}$, whichever is larger. Beyond it the first order raises an error and higher orders give a warning.

## Tests

Run `python -m tests.test_higher_strain` in a copy of the repository. The tests use model crystals, whose derivatives are known from independent calculations at finite strain.

* **Nonpolar crystals.** Graphene on two meshes, a skew cell with three-body forces, wurtzite under axial strain and a relaxed chain with two atoms.
* **[Polar crystals](../tests/test_polar_higher.py).** A tetragonal crystal of point charges and springs with one free coordinate, on a $2\times2\times2$ mesh. First and second derivatives agree within a relative $10^{-6}$ with fixed and with relaxed atoms. Third derivatives, with springs and dipole tensors that depend on the strain, agree within $3\times10^{-5}$.
* **General strain.** A strain with shear and axial parts, for both variables with springs and for `"log"` with point charges.

The curves of PRB Fig. 6(b) and (c) have not been reproduced, because they need fourth- and fifth-order forces of graphene on converged meshes.
