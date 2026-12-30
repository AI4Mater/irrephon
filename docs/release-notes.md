# Release notes

## Version 0.2.0

This version adds thermal expansion and elastic constants, four-phonon scattering, and input files for LAMMPS and Quantum ESPRESSO. Harmonic, cubic and higher orders now share one set of functions.

### New features

* **Thermal expansion and elastic constants.** `Quasiharmonic` gives the lattice, the thermal expansion tensor, isothermal and adiabatic elastic constants, heat capacities and sound velocities at any temperature and stress. `design_strains` chooses the strained cells from symmetry. See the [guide](QUASIHARMONIC.md).
* **Phonons at any small strain.** `StrainExpansion` expands the harmonic force constants, Born charges, dielectric tensor and atomic positions in a [general strain](QUASIHARMONIC.md#expansion-of-the-force-constants-in-the-strain).
* **Four-phonon scattering.** `FourPhonon` calculates linewidths from quartic force constants, and `Transport(..., four_phonon=...)` includes them in the thermal conductivity. See [thermal conductivity](TRANSPORT.md).
* **Thermal expansion of crystals with unstable phonons.** `Quasiharmonic` accepts free energies of self-consistent phonons or from sampling in place of harmonic phonons, as `VibrationalFreeEnergy`, and gives the lattice, the expansion and the elastic constants at any strain. See the [guide](QUASIHARMONIC.md#crystals-with-unstable-phonons).
* **Anharmonic free energy.** `anharmonic_properties` adds the interactions of phonons to the free energy, entropy and heat capacity, from cubic and quartic force constants. `Quasiharmonic` can include it in the [thermal expansion and elastic constants](QUASIHARMONIC.md#interactions-between-phonons). See the [guide](SELF_ENERGY.md#free-energy-entropy-and-heat-capacity).
* **Phonons at high temperature.** Two functions calculate self-consistent phonons, also for crystals with unstable harmonic modes. `scph_from_force_constants` uses harmonic and quartic force constants. `shifted_phonons` puts the frequency shifts into linewidths and thermal conductivity. `scph_from_forces` uses the forces of a few supercells with thermal displacements. One least-squares fit gives the irreducible derivatives of second, third and fourth order together. See the [guide](THERMAL_PHONONS.md).
* **Effective force constants from many supercells.** `fit_force_constants` fits the irreducible derivatives of second order to the forces of any number of displaced supercells, with standard errors. It solves one small least-squares problem per star of wavevectors. See the [guide](THERMAL_PHONONS.md#second-order-only).
* **Third and fourth order from many large supercells.** `fit_anharmonic_force_constants` fits second to fourth order together by least squares without storing the matrix. Each order has its own wavevector mesh, and the result can be evaluated at any wavevector. See the [guide](THERMAL_PHONONS.md#third-and-fourth-order-from-many-supercells).
* **Corrected free energy.** `corrected_free_energy` corrects the free energy of self-consistent phonons with the energies of displaced supercells, from DFT or any other calculator. It contains all orders of the potential and gives a standard error. See the [guide](THERMAL_PHONONS.md#corrected-free-energy).
* **Sampled free energy.** `sampled_free_energy` samples the true distribution of the atoms, also with several wells, with quantum nuclei by path integrals, and with a fluctuating cell under pressure. `switched_free_energy` transfers the result from a fast potential to DFT with a few energies. See the [guide](THERMAL_PHONONS.md#sampled-free-energy).
* **Free energy along a distortion.** `free_energy_landscape` gives the free energy for held amplitudes of symmetry modes and strains. It shows barriers and first-order transitions. See the [guide](THERMAL_PHONONS.md#free-energy-along-a-distortion).
* **Stability at a temperature.** `free_energy_curvature` calculates the second derivative of the free energy with respect to the atomic positions. It shows at which temperature and wavevector a structure becomes unstable. See the [guide](THERMAL_PHONONS.md#stability-of-the-structure).
* **LAMMPS and Quantum ESPRESSO.** `write_order_inputs`, `write_strain_inputs` and `write_elastic_inputs` accept `code="lammps"` and `code="qe"` with a template of your settings. The Quantum ESPRESSO files were tested with version 7.2 of `pw.x`.
* **Standard names of irreps.** All functions name irreps after Cracknell, Davies, Miller and Love (CDML), such as `GM4-` and `DT5`, for all wavevectors of the 230 space groups. Mulliken names at $\Gamma$ and the names of Bradley and Cracknell or Kovalev are options. See [names of irreps](conventions.md#names-of-irreps).
* **Standard cells.** `Crystal.standardized` converts any cell to the primitive cell of seekpath, also directly with `Crystal.from_poscar(..., standardize=True)`, and `standard_cells` also returns the conventional cell of spglib. See [standard cell](conventions.md#standard-cell).
* **Standard path.** `band_structure` follows the path of seekpath by default, and `band_path` returns its points for any primitive cell. [seekpath](https://seekpath.readthedocs.io) is a new dependency.
* **Sensitive derivatives.** `design_lone` measures chosen irreducible derivatives again from energies, and `OrderPlan.replace` puts them into a [complete fit](ORDER.md#measuring-sensitive-derivatives-again).
* **Plans from folders.** `read_order_plan` recovers a design from the folder of its calculations.

### Manual

* A new chapter explains [strain and thermal expansion](theory/5-strain.md). [Nonsymmorphic groups](theory/nonsymmorphic.md) are now in appendix A2. All other pages have been revised, with terms defined before they are used and the same symbols everywhere.

### Better displacement patterns

* Harmonic patterns give every irrep the same weight by default where this lowers the condition number. On the larger test meshes it falls from between $7$ and $12$ to between $2$ and $3$, so errors in the forces matter less.
* HS-BID leaves out patterns that larger cells make redundant. This is the default for harmonic force constants and an option, `overbundle=True`, at higher orders.
* LID plans no longer differ between macOS and Linux.

### Changes to existing scripts

Names imported with `from irrephon import ...` stay the same, except for `CubicInterpolator`.

* **Cubic force constants.** Use `OrderMesh(crystal, mesh, 3)` with `design_order`, and `OrderInterpolator` in place of `CubicInterpolator`. The modules `cubic`, `cubic_design`, `cubic_interpolate` and `cubic_io` are gone.
* **Harmonic force constants.** Use `OrderMesh(crystal, mesh, 2)` with the same functions. `OrderMesh.pairs` turns the fit into the pairs that `HarmonicModel` takes. The modules `joint`, `joint_io`, `measurements` and `fitting` are gone.
* **`design_order`.** The method `"MIN-BID"` is now `"HS-BID"` with `overbundle=True`. The argument `cost_exponent` is gone.
* **Labels of irreps.** The serial labels `Λ1`, `Δ1`, … of version 0.1.0 are replaced by [CDML names](conventions.md#names-of-irreps). Change scripts that select modes by the old labels.
* **Module paths.** The modules are grouped in the folders `symmetry`, `harmonic`, `derivatives`, `anharmonic` and `io`. For example, `irrephon.dynamical` is now `irrephon.harmonic.dynamical`. The [module list](modules.md) shows the new places.

### Calculations written by version 0.1.0

* Read a folder of `write_order_inputs` with `plan = read_order_plan(folder)` and pass this plan to `fit_order_manifest`. A new call of `design_order` can choose other patterns, which the folder then refuses.
* Finish and read folders of `write_strain_inputs`, and folders written by the removed modules `joint_io` and `cubic_io`, with version 0.1.0. You can install it in a separate environment with `python -m pip install irrephon==0.1.0`.

## Version 0.1.0

First release.
