# Public API

Import the public classes and functions listed here from `irrephon`. Call methods on the indicated class or instance. Units are $\mathrm{Å}$, $\mathrm{eV}$, $\mathrm{amu}$, $\mathrm{THz}$ and $\mathrm{K}$. See the [glossary](glossary.md). Helper functions and all result classes are described under [modules](modules.md).

## Which function do I need?

**Crystal and symmetry**

| I want to | Use | Explanation |
|---|---|---|
| Load a crystal | {py:meth}`Crystal.from_poscar <irrephon.Crystal.from_poscar>` | [Lattice dynamics](theory/1-lattice-dynamics.md) |
| Convert any cell to the standard primitive cell | {py:meth}`Crystal.standardized <irrephon.Crystal.standardized>` | [Standard cell](conventions.md#standard-cell) |
| See the irreps at a wavevector | {py:func}`~irrephon.symmetry_report` | [Symmetry](theory/2-symmetry.md) |
| Compare irreps with another program | {py:func}`~irrephon.symmetry_report`, entries `operations` and `characters` | [Rutile](theory/nonsymmorphic.md#example-rutile) |
| Write the name of an irrep or wavevector as a formula | {py:func}`~irrephon.latex_symbol` | [Names of irreps](conventions.md#names-of-irreps) |
| Get the standard conventional and primitive cells | {py:func}`~irrephon.standard_cells` | [Standard cell](conventions.md#standard-cell) |
| Find infrared and Raman active modes | {py:func}`~irrephon.symmetry_report` at $\Gamma$, entry `optical_modes` | [Optical modes](theory/2-symmetry.md#infrared-and-raman-activity) |
| Count irreducible derivatives | {py:class}`~irrephon.OrderMesh`, {py:func}`~irrephon.invariant_counts` | [Any order](theory/2-symmetry.md#any-order) |
| Compare derivatives with a published table | {py:class}`~irrephon.SymmetryCoordinates` | [Coordinates](theory/2-symmetry.md#choice-of-coordinates) |

**Force constants**

| I want to | Use | Explanation |
|---|---|---|
| Plan displaced supercells | {py:func}`~irrephon.design_order` | [Designs](theory/3-measurement.md#designs) |
| Exchange files with VASP, LAMMPS or Quantum ESPRESSO | {py:func}`~irrephon.write_order_inputs`, {py:func}`~irrephon.fit_order_manifest` | [Fitting](theory/3-measurement.md#fitting-and-its-quality) |
| Start from a phonopy calculation | [Recipe](recipes.md#start-from-a-phonopy-calculation) | [Conventions](conventions.md) |
| Check or restore rotational invariance | {py:func}`~irrephon.invariance_residual`, {py:func}`~irrephon.enforce_invariance` | [Rotations](theory/1-lattice-dynamics.md#turning-the-crystal) |

**Harmonic phonons**

| I want to | Use | Explanation |
|---|---|---|
| Compute phonon frequencies | {py:class}`~irrephon.HarmonicModel` | [Phonons](theory/1-lattice-dynamics.md#harmonic-phonons) |
| Get the standard path through the Brillouin zone | {py:func}`~irrephon.band_path` | [Standard path](conventions.md#standard-path) |
| Follow branches along a path | {py:func}`~irrephon.band_structure` | [Branches](theory/2-symmetry.md#following-a-branch) |
| Include LO–TO splitting | {py:meth}`HarmonicModel.from_full <irrephon.HarmonicModel.from_full>` | [Polar crystals](theory/4-interpolation.md#polar-crystals) |
| Compute a density of states | {py:func}`~irrephon.density_of_states` | [Phonons](theory/1-lattice-dynamics.md#harmonic-phonons) |
| Get free energy, heat capacity and atomic displacements | {py:func}`~irrephon.thermal_properties` | [Temperature](theory/1-lattice-dynamics.md#vibrations-at-a-temperature) |
| Predict neutron intensities | {py:func}`~irrephon.phonon_scattering` | [Neutrons](theory/1-lattice-dynamics.md#seeing-phonons-with-neutrons) |
| Find the structures that an unstable mode can lead to | {py:func}`~irrephon.mode_patterns`, then {py:func}`~irrephon.distortions` | [Freezing in](theory/2-symmetry.md#freezing-in-a-mode) |

**Strain and interactions**

| I want to | Use | Explanation |
|---|---|---|
| Get Grüneisen parameters | {py:class}`~irrephon.StrainResponse` | [Strain](theory/5-strain.md#strain) |
| Get thermal expansion, elastic constants and sound velocities | {py:class}`~irrephon.Quasiharmonic` | [Guide](QUASIHARMONIC.md) |
| Get linewidths and lifetimes | {py:meth}`SelfEnergy.linewidth <irrephon.SelfEnergy.linewidth>`, then `.hwhm` and `.lifetime_ps` for one temperature | [Linewidth](theory/6-interactions-transport.md#linewidth) |
| Correct free energy, entropy and heat capacity for interactions | {py:func}`~irrephon.anharmonic_properties` | [Anharmonic free energy](theory/6-interactions-transport.md#anharmonic-free-energy) |
| Get phonons at a temperature | {py:func}`~irrephon.scph_from_force_constants`, {py:func}`~irrephon.shifted_phonons` or {py:func}`~irrephon.scph_from_forces` | [Guide](THERMAL_PHONONS.md) |
| Fit harmonic force constants to many displaced supercells | {py:func}`~irrephon.fit_force_constants` | [Guide](THERMAL_PHONONS.md#second-order-only) |
| Fit second, third and fourth order to many displaced supercells | {py:func}`~irrephon.fit_anharmonic_force_constants` | [Guide](THERMAL_PHONONS.md#third-and-fourth-order-from-many-supercells) |
| Test the stability of a structure at a temperature | {py:func}`~irrephon.free_energy_curvature` | [Guide](THERMAL_PHONONS.md#stability-of-the-structure) |
| Get thermal conductivity | {py:meth}`Transport.solve <irrephon.Transport.solve>` | [Conductivity](theory/6-interactions-transport.md#thermal-conductivity) |

The [tutorial](tutorial.md) builds two models from the same force calculator.

1. Fit harmonic force constants with `OrderMesh(crystal, mesh, 2)` and `design_order`. Pass `OrderMesh.pairs(coefficients)` to `HarmonicModel` for frequencies and the density of states.
2. Fit cubic derivatives the same way with order 3. Pass the mesh and the fitted coefficients to `OrderInterpolator`.
3. Combine the harmonic and cubic models in `StrainResponse` for Grüneisen parameters or in `SelfEnergy` for linewidths. Pass the latter to `Transport` for thermal conductivity.

## Crystals and symmetry

`Crystal` describes the crystal. `symmetry_report` gives the irreps and the number of second-order derivatives at one wavevector, and `OrderMesh` the derivatives of any order on a mesh.

```{eval-rst}
.. currentmodule:: irrephon

.. autoclass:: Crystal
   :exclude-members: lattice, species, frac, masses

.. autofunction:: symmetry_report

.. autofunction:: latex_symbol

.. autofunction:: standard_cells

.. autofunction:: standard_setting

.. autoclass:: OrderMesh

.. autofunction:: invariant_counts

.. autoclass:: SymmetryCoordinates

.. autofunction:: little_group_partners
```

## Displacement designs and fits

`design_order` returns an {py:class}`~irrephon.derivatives.design.OrderPlan`. Its method `measure` calls a Python force function and returns an {py:class}`~irrephon.derivatives.design.OrderFit`. For VASP, LAMMPS and Quantum ESPRESSO use the writer and reader below. The reader returns an {py:class}`~irrephon.io.order.OrderValidation`, which contains the fit and the prediction of the holdout. Harmonic force constants use the same functions with order 2.

```{eval-rst}
.. currentmodule:: irrephon

.. autofunction:: design_order

.. autofunction:: design_lone

.. autofunction:: write_order_inputs

.. autofunction:: read_order_plan

.. autofunction:: fit_order_manifest

.. autofunction:: central_difference

.. autofunction:: quadratic_tail
```

## Force constants and phonons

These functions calculate phonons and their properties from fitted force constants. `density_of_states` returns a {py:class}`~irrephon.harmonic.dos.DensityOfStates`, `thermal_properties` a {py:class}`~irrephon.harmonic.thermal.ThermalProperties`, `phonon_scattering` a {py:class}`~irrephon.harmonic.scattering.PhononScattering`, `band_structure` a list of {py:class}`~irrephon.harmonic.bands.BandSegment`, and `distortions` a list of {py:class}`~irrephon.harmonic.distortion.Distortion`. For a polar crystal pass a {py:class}`~irrephon.harmonic.nac.NonanalyticCorrection` to `HarmonicModel`.

```{eval-rst}
.. currentmodule:: irrephon

.. autoclass:: HarmonicModel

.. autofunction:: phonon_spectrum

.. autofunction:: band_path

.. autofunction:: band_structure

.. autofunction:: mode_patterns

.. autofunction:: distortions

.. autofunction:: invariance_residual

.. autofunction:: enforce_invariance

.. autofunction:: density_of_states

.. autofunction:: thermal_properties

.. autofunction:: phonon_scattering

.. autoclass:: OrderInterpolator
```

## Strain

There are two ways to calculate strain derivatives. `StrainResponse` and `HigherStrainResponse` use anharmonic force constants. `write_strain_inputs` and `read_strain` repeat the harmonic calculation at several strains. The method `StrainResponse.modes` returns {py:class}`~irrephon.anharmonic.gruneisen.ModeDerivatives`, and `HigherStrainResponse.modes` returns {py:class}`~irrephon.anharmonic.higher_strain.ModeStrain`.

```{eval-rst}
.. currentmodule:: irrephon

.. autoclass:: StrainResponse

.. autoclass:: HigherStrainResponse

.. autoclass:: NacStrainPath

.. autofunction:: mode_strain

.. autofunction:: internal_response

.. autofunction:: relaxed_crystal

.. autofunction:: write_strain_inputs

.. autofunction:: read_strain
```

## Thermal expansion and elasticity

`design_strains` chooses strained cells and `fit_strain_energy` returns a {py:class}`~irrephon.anharmonic.elastic.StrainEnergy`. The method `Quasiharmonic.state` returns a {py:class}`~irrephon.anharmonic.quasiharmonic.QuasiharmonicState`. The [guide](QUASIHARMONIC.md) has a complete example.

```{eval-rst}
.. currentmodule:: irrephon

.. autofunction:: design_strains

.. autofunction:: fit_strain_energy

.. autoclass:: VibrationalFreeEnergy

.. autoclass:: Quasiharmonic

.. autoclass:: StrainedPhonons

.. autoclass:: StrainExpansion

.. autofunction:: write_elastic_inputs

.. autofunction:: read_elastic
```

## Phonons at high temperature

`scph_from_force_constants` returns {py:class}`~irrephon.anharmonic.renormalized.SelfConsistentPhonons`, `scph_from_forces` returns {py:class}`~irrephon.anharmonic.thermal_average.SelfConsistentFit`, `fit_force_constants` returns {py:class}`~irrephon.anharmonic.effective.ForceConstantFit`, `fit_anharmonic_force_constants` {py:class}`~irrephon.anharmonic.joint_fit.AnharmonicFit`, `shifted_phonons` a `HarmonicModel`, and `corrected_free_energy` returns {py:class}`~irrephon.anharmonic.corrected.CorrectedFreeEnergy`, and `sampled_free_energy` {py:class}`~irrephon.anharmonic.sampling.SampledFreeEnergy`, and `free_energy_landscape` {py:class}`~irrephon.anharmonic.sampling.FreeEnergyLandscape`. The [guide](THERMAL_PHONONS.md) has a complete example.

```{eval-rst}
.. currentmodule:: irrephon

.. autofunction:: scph_from_force_constants

.. autofunction:: shifted_phonons

.. autofunction:: scph_from_forces

.. autofunction:: fit_force_constants

.. autofunction:: fit_anharmonic_force_constants

.. autofunction:: thermal_displacements

.. autofunction:: corrected_free_energy

.. autofunction:: sampled_free_energy

.. autofunction:: switched_free_energy

.. autofunction:: free_energy_landscape

.. autofunction:: free_energy_curvature
```

## Linewidths and transport

`SelfEnergy` holds the force constants and the integration mesh. Its methods return {py:class}`~irrephon.anharmonic.self_energy.Widths` and {py:class}`~irrephon.anharmonic.self_energy.Shifts`. `anharmonic_properties` uses it for the free energy and returns {py:class}`~irrephon.anharmonic.free_energy.AnharmonicProperties`. `Transport` uses it for the conductivity and returns a {py:class}`~irrephon.anharmonic.transport.Conductivity`. `FourPhonon` adds the rates of four-phonon processes.

```{eval-rst}
.. currentmodule:: irrephon

.. autoclass:: SelfEnergy

.. autofunction:: anharmonic_properties

.. autoclass:: FourPhonon

.. autoclass:: Transport
```
