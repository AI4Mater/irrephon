# Lattice thermal conductivity

This guide explains how to calculate the thermal conductivity due to phonons.

**Before you start.** You need everything that a [linewidth calculation](SELF_ENERGY.md) needs. [Thermal conductivity](theory/6-interactions-transport.md#thermal-conductivity) introduces the relaxation-time approximation (RTA) and the linearized Boltzmann transport equation (LBTE).

**In short.** Start with `result = Transport(calc).solve(temperature)`, where `calc` is a `SelfEnergy` object. `result.rta` is the RTA conductivity tensor in $\mathrm{W}/(\mathrm{m\,K})$. Refine the integration mesh until it converges. Then repeat with `lbte=True` and compare the full solution `result.kappa` with `result.rta`. A large difference means that the scattering into other modes matters. This is typical when most collisions conserve the crystal momentum.

## Usage

### Example

This example uses a spring model on the silicon lattice. Run it in a copy of the repository.

```python
from irrephon import Transport
from benchmarks.check_transport import engine, radial

calc = Transport(engine([5, 5, 5], model=radial))
result = calc.solve(300, lbte=True)
print(result.rta, result.kappa)   # W/(m K)
print(result.spectral.discarded, result.spectral.null_fraction)
```

For your own force constants use `Transport(SelfEnergy(cubic, pairs, mesh))`.

### Options

`solve` takes the temperature in $\mathrm{K}$ and these options:

| Argument | Effect |
|---|---|
| `lbte=True` | Also solves the LBTE. The default is the RTA only |
| `sigma` | Width of Gaussians in $\mathrm{THz}$. The default is linear tetrahedra, see [linewidths](SELF_ENERGY.md#linewidths) |
| `boundary_mfp_um` | Mean free path in $\mathrm{\mu m}$ for scattering at boundaries. The default is no boundary scattering |
| `rtol` | Relative limit up to which rates and eigenvalues of the collision matrix count as zero, by default $10^{-10}$ |

`calc.sweep(temperatures, ...)` takes the same options and returns one result per temperature. It calculates the interactions only once, so additional temperatures cost little in the RTA. The LBTE needs one collision matrix per temperature.

### Frequencies at a temperature

The frequencies are those of the harmonic model in `SelfEnergy`. To include their shifts with temperature, or for a crystal with unstable harmonic modes, pass a model from [phonons at high temperature](THERMAL_PHONONS.md#shifted-frequencies-in-linewidths-and-conductivity).

### Sheets

The conductivity is divided by the volume of the primitive cell, which contains the vacuum for a sheet. Pass `volume=area*thickness` in $\mathrm{Å}^3$ and state the thickness you chose. The product of conductivity and thickness, the sheet conductance, does not depend on this choice.

### Polar crystals

Pass a polar [`HarmonicModel`](HARMONIC.md) to `SelfEnergy`. Frequencies, eigenvectors and velocities then include the dipole term. The mesh point $\Gamma$ uses zero macroscopic field.

### Symmetry

`Transport(engine, symmetry=True)` calculates linewidths only at wavevectors that symmetry does not relate, and reduces the LBTE accordingly. It uses time reversal and all operations of the space group that map the integration mesh onto itself. This saves time and memory. The table shows the numbers for fluorite, with matrices in double precision.

| Mesh | Wavevectors | Full LBTE matrix | Reduced LBTE matrix |
|---|---:|---:|---:|
| $10^3$ | 47 of 1000 | 9000, 0.65 GB | 702, 4 MB |
| $20^3$ | 256 of 8000 | 72000, 41 GB | 5121, 0.21 GB |

With Gaussians, the results with and without symmetry are identical. Linear tetrahedra divide each cell along one diagonal and can break the point group. On coarse meshes of wurtzite the LBTE conductivities differed by up to $0.2\%$. The difference vanishes as the mesh converges. The default is `symmetry=False`.

The code checks that the force constants have the symmetry of these operations and raises an error otherwise. `symmetry_rtol` sets the [tolerance](HARMONIC.md#density-of-states) for the harmonic and quartic ones. Decrease it if the crystal has soft modes.

## Formulas

### Conductivity

`Transport` implements §5.4 of [Fu's thesis](https://doi.org/10.7916/d8-wkbr-m336) with the interactions of [`SelfEnergy`](SELF_ENERGY.md). For the mode $\lambda=(q,j)$ with the frequency $f_\lambda$ and $x_\lambda=hf_\lambda/k_BT$:

| Quantity | Formula | In the code |
|---|---|---|
| Heat capacity | $C_\lambda=k_B\left[\dfrac{x_\lambda}{2\sinh(x_\lambda/2)}\right]^2$ | `result.capacities`, $\mathrm{eV}/\mathrm{K}$ |
| Group velocity | $v_\lambda=\partial\omega_\lambda/\partial k$ | `calc.velocities`, $\mathrm{m}/\mathrm{s}$ |
| Relaxation rate of the population | $1/\tau_\lambda=4\pi\Gamma_\lambda+\lvert v_\lambda\rvert/\Lambda_{\rm b}$ | `result.rates`, $\mathrm{ps}^{-1}$ |

The formulas hold in consistent units. With $v$ in $\mathrm{m}/\mathrm{s}$ and $\Lambda_{\rm b}$ in $\mathrm{\mu m}$, the boundary rate is $10^{-6}\,\lvert v\rvert/\Lambda_{\rm b}$ in $\mathrm{ps}^{-1}$. $\Lambda_{\rm b}$ is the mean free path for boundary scattering. $\Gamma_\lambda$ includes the four-phonon part if there is one. The velocities are analytic derivatives of the dynamical matrix. With $B_\lambda=\sqrt{C_\lambda}\,v_\lambda$,

$$
\kappa_{\alpha\beta}=\frac1{N_q\Omega}\sum_\lambda B_{\lambda\alpha}\,Y_{\lambda\beta},\qquad
Y^{\rm RTA}_{\lambda\beta}=\tau_\lambda B_{\lambda\beta},\qquad
Y^{\rm LBTE}_{\lambda\beta}=\sum_{\lambda'}(M^+)_{\lambda\lambda'}B_{\lambda'\beta} .
$$

$M^+$ is the pseudoinverse of the [collision matrix](theory/6-interactions-transport.md#beyond-the-rta) $M=\mathrm{diag}(1/\tau)+A$. The matrix $A$ contains the scattering into other modes. The three phonons have the wavevectors $-q$, $p$ and $q-p$, and the element couples the modes at $q$ and $-p$. The code averages $A$ over degenerate modes and symmetrizes it.

### Degenerate modes

The velocity of a single mode in a degenerate set depends on the choice of the eigenvectors. For a set of $\ell$ modes the velocity is therefore an $\ell\times\ell$ matrix $v_\alpha$ for each direction $\alpha$. The average velocity $\mathrm{Tr}(v_\alpha)/\ell$ enters the formula above. The rest of the matrix contributes

$$
\Delta\kappa_{\alpha\beta}=\frac{C\,\tau}{N_q\Omega}
 \left[\mathrm{Re}\,\mathrm{Tr}(v_\alpha v_\beta)
 -\frac{\mathrm{Tr}(v_\alpha)\,\mathrm{Tr}(v_\beta)}{\ell}\right]
$$

per set. The sum does not depend on the eigenvectors. At a crossing of two branches with opposite slopes, the average velocity vanishes and $\Delta\kappa$ contains the entire contribution. The term is the same in the RTA and the LBTE, because $A$ is averaged over the set. Boundary scattering uses the root mean square speed of the set. Contributions between modes of different frequency are not included.

`group_velocities(engine, q, direction=...)` from `irrephon.anharmonic.transport` gives the slopes of the separate branches along a Cartesian direction.

## Results and warnings

### Results per mode

* `calc.frequencies`, `calc.velocities` and `calc.speeds` belong to the points `calc.engine.points`. `velocities` are averages over degenerate sets and `speeds` root mean squares.
* `result.hwhm` is the three-phonon half width. `result.rates` also contains four-phonon and boundary scattering.
* `result.mode_rta` and `result.mode_kappa` have the shape (points, branches, 3, 3). Their sum over the first two axes is the conductivity.
* With `lbte=True`, `result.collision` is the collision matrix, and `result.spectral` contains its `eigenvalues` and the `solution` $Y$. In the RTA both are `None`. With `symmetry=True` the matrix and the eigenvalues belong to the reduced problem.

### Warnings and errors

Modes with a vanishing relaxation rate would give an infinite conductivity. The RTA and the LBTE therefore raise an error if a mode with nonzero heat capacity and velocity has a rate of at most `rtol` times the largest rate. The LBTE also discards the eigenvectors of $M$ whose eigenvalues are at most $\delta$, which is `rtol` times the largest absolute eigenvalue. It raises an error if the norm of the discarded part of $B$ exceeds $10^{-7}$ of the norm of $B$. Otherwise an eigenvalue below $-\delta$ only gives a warning. In all these cases check the force constants, the mesh and `sigma`.

`result.collision_asymmetry` is the relative asymmetry of $A$ before the code symmetrizes it. With Gaussians a value above $0.1\%$ gives a warning. It indicates that the supercell of the cubic force constants is too small, or that `average=False` was used. With tetrahedra some asymmetry is normal.

## Four-phonon scattering

In some crystals three-phonon processes are not sufficient. In boron arsenide, and in many crystals at high temperature, the direct interaction of four phonons lowers the conductivity noticeably. Feng and Ruan derived [the rates](https://arxiv.org/pdf/1510.00706). They need quartic force constants.

### Quartic force constants

irrephon determines quartic force constants [like those of any order](ORDER.md). `python -m benchmarks.compare_fourth_order` compares two ways to determine the quartic force constants of a silicon potential: patterns that displace every atom, and displacements of single atoms. It prints the number of force calculations and the errors due to noise in the forces.

### Example

```python
from irrephon import FourPhonon, OrderInterpolator, SelfEnergy, Transport

calc = SelfEnergy(cubic, pairs, mesh)
quartic = OrderInterpolator(model4, coefficients4)   # an OrderMesh of order 4 and its fitted vector
four = FourPhonon(calc, quartic, symmetry=True)
result = Transport(calc, symmetry=True, four_phonon=four).solve(1000, sigma=0.3)
print(result.rta)
print(result.hwhm, result.four_phonon)   # half widths from three and from four phonons, in THz
```

### Processes

There are three processes. A phonon can decay into three others, it can scatter with one thermal phonon into two others, or it can combine with two thermal phonons into one. `FourPhonon.linewidth` returns the three parts separately. At high temperature the four-phonon rates grow roughly as $T^2$ and the three-phonon rates as $T$.

### Restrictions

* **A Gaussian width is required.** Two phonons can scatter into an equivalent pair with exactly the same energy. Linear tetrahedra give such a process an infinite weight. Pass `sigma` in $\mathrm{THz}$ and check how the conductivity depends on it.
* **The LBTE treats the two interactions differently.** It includes the scattering into other modes only for three-phonon processes. Four-phonon processes only remove phonons from a mode, as in the RTA.
* **The frequencies stay harmonic.** Quartic force constants also [shift the frequencies](SELF_ENERGY.md#frequency-shifts). `Transport` does not include this.
* **The cost grows quickly.** The sum contains pairs of wavevectors, so doubling each mesh division makes one linewidth 64 times as expensive. Start with a coarse mesh.

## Limits

* Converge the supercell of the force constants and the integration mesh separately.
* The full LBTE matrix needs $8(3n_aN_q)^2$ bytes, and its diagonalization more. The RTA does not need it.
* Scattering by isotopes and defects, temperature-dependent frequencies and coherence between branches of different frequency are not included.

## Tests

`python -m tests.test_transport` runs the internal tests.

### Comparison with phono3py

Install the [additional packages](SELF_ENERGY.md#tests) and run:

```sh
python -m benchmarks.check_transport
python -m benchmarks.check_polar
```

The table shows the $xx$ component in $\mathrm{W}/(\mathrm{m\,K})$ for the spring model of silicon. The benchmark compares all six components with phono3py 4.15.0.

| Model | Mesh | $T$ ($\mathrm{K}$) | Integration | RTA | LBTE |
|---|---:|---:|---|---:|---:|
| Intrinsic | $4^3$ | $300$ | Gaussian $0.35\ \mathrm{THz}$ | $81.43805$ | $78.95429$ |
| Intrinsic | $4^3$ | $300$ | Tetrahedra | $84.76036$ | $81.58604$ |
| Intrinsic | $5^3$ | $300$ | Gaussian $0.35\ \mathrm{THz}$ | $87.33905$ | $88.10113$ |
| Intrinsic | $5^3$ | $300$ | Tetrahedra | $88.30676$ | $85.59716$ |
| Intrinsic | $5^3$ | $600$ | Gaussian $0.35\ \mathrm{THz}$ | $40.45392$ | $41.45432$ |
| Intrinsic | $5^3$ | $600$ | Tetrahedra | $41.24168$ | $40.60682$ |
| Boundary | $5^3$ | $300$ | Gaussian $0.35\ \mathrm{THz}$ | $84.90084$ | $85.64341$ |
| Boundary | $5^3$ | $300$ | Tetrahedra | $84.15725$ | $83.54254$ |

The boundary rows use a simpler cubic model and a mean free path of $0.1\ \mathrm{\mu m}$. Without boundaries, some modes of this model would have no relaxation rate.

The comparison needs matching definitions.

* **RTA.** The reference is `kappa_intra` with `transport_type="NJC23"` and `degenerate_intraband="intra-set"`. phono3py's total would also include coherence between branches.
* **LBTE.** The benchmark compares the difference between LBTE and RTA, with phono3py's population solver for both. The contribution of degenerate modes cancels in this difference.
* **Boundary scattering.** phono3py uses the speeds of single branches along a direction instead of the root mean square. The benchmark therefore repeats this calculation with phono3py's speeds. The choice changes the RTA conductivity in the example by up to $0.22\ \mathrm{W}/(\mathrm{m\,K})$.

For a polar rocksalt model with Born charges $\pm1.1$ and the dielectric constant $2.3$ on a $4^3$ mesh at $300\ \mathrm{K}$, the largest difference in any component is $2.2\times10^{-5}\ \mathrm{W}/(\mathrm{m\,K})$. The $xx$ values are:

| Integration | RTA | LBTE minus RTA |
|---|---:|---:|
| Gaussian $0.35\ \mathrm{THz}$ | $57.31981$ | $12.15105$ |
| Tetrahedra | $40.85499$ | $7.23728$ |

### Comparison with FourPhonon

The rates were compared with the [FourPhonon](https://arxiv.org/pdf/2104.04895) code for silicon described by the Stillinger–Weber potential. Both codes used the same force constants, a $4\times4\times4$ mesh, $300\ \mathrm{K}$ and Gaussians of $0.3\ \mathrm{THz}$. FourPhonon was modified for this test to use this fixed width and to keep every process.

* **Three-phonon rates** agree to four decimals.
* **Four-phonon rates** from FourPhonon are up to $1.3\%$ higher. It gives full weight to processes in which two partners are the same mode, where irrephon gives them half. With FourPhonon's weights in irrephon, every mode agrees within $0.04\%$. The difference decreases on finer meshes.
* **RTA conductivities** are $335\ \mathrm{W}/(\mathrm{m\,K})$ from irrephon and $318\ \mathrm{W}/(\mathrm{m\,K})$ from FourPhonon. Nearly all of this difference comes from the velocities of [degenerate modes](#degenerate-modes).
