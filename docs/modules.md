# Modules

Use this index to look up a function by its source module. If you know the calculation you want to perform, start with the [public API](api.md#which-function-do-i-need).

## Crystals and symmetry

Folder `irrephon/symmetry`. Crystals, space groups and supercells. `operations` finds the space group and the little group of a wavevector, and `reduce` splits a representation into irreps.

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.symmetry.mechanical
   irrephon.symmetry.operations
   irrephon.symmetry.reduce
   irrephon.symmetry.structure
   irrephon.symmetry.supercell
```

## Harmonic phonons

Folder `irrephon/harmonic`. Phonons and other harmonic properties. `model` holds `HarmonicModel`. `modes` holds the physical constants and Bose factors that other modules use.

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.harmonic.bands
   irrephon.harmonic.distortion
   irrephon.harmonic.dos
   irrephon.harmonic.dynamical
   irrephon.harmonic.interpolate
   irrephon.harmonic.invariance
   irrephon.harmonic.model
   irrephon.harmonic.modes
   irrephon.harmonic.nac
   irrephon.harmonic.realspace
   irrephon.harmonic.scattering
   irrephon.harmonic.spectra
   irrephon.harmonic.tetrahedron
   irrephon.harmonic.thermal
```

## Measuring derivatives

Folder `irrephon/derivatives`. These modules work for any order. Harmonic force constants correspond to `OrderMesh(crystal, mesh, 2)`, cubic ones to `OrderMesh(crystal, mesh, 3)`. `order` finds the irreducible derivatives, `design` chooses the displacement patterns and fits them, and `differences` holds the finite-difference formulas. `interpolate` gives the force constants at any wavevector. `irreducible` names the symmetry coordinates, and `lone` measures a few of them alone from energies. `wave_mesh`, `probes` and `irrep_patterns` hold shared parts.

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.derivatives.design
   irrephon.derivatives.differences
   irrephon.derivatives.interpolate
   irrephon.derivatives.irreducible
   irrephon.derivatives.irrep_patterns
   irrephon.derivatives.lone
   irrephon.derivatives.order
   irrephon.derivatives.probes
   irrephon.derivatives.wave_mesh
```

## Phonon interactions, transport and strain

Folder `irrephon/anharmonic`. `self_energy` covers three-phonon processes and `four_phonon` covers four-phonon processes. `free_energy` corrects the free energy for the interactions. `renormalized` gives self-consistent phonons from force constants and shifted phonons, `thermal_average` gives self-consistent phonons from the forces in displaced supercells, `effective` fits harmonic force constants to them one star at a time, `joint_fit` fits second to fourth order with a mesh for each order, `corrected` and `sampling` the free energy with all orders of the potential, and `curvature` the stability of the structure. `gruneisen` gives the first strain derivatives and `higher_strain` those up to third order. `elastic` fits the elastic energy and `quasiharmonic` gives thermal expansion and elastic constants. `strain_expansion` expands the force constants in a general strain.

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.anharmonic.corrected
   irrephon.anharmonic.effective
   irrephon.anharmonic.elastic
   irrephon.anharmonic.four_phonon
   irrephon.anharmonic.gruneisen
   irrephon.anharmonic.higher_strain
   irrephon.anharmonic.joint_fit
   irrephon.anharmonic.quasiharmonic
   irrephon.anharmonic.free_energy
   irrephon.anharmonic.renormalized
   irrephon.anharmonic.sampling
   irrephon.anharmonic.curvature
   irrephon.anharmonic.self_energy
   irrephon.anharmonic.strain_expansion
   irrephon.anharmonic.thermal_average
   irrephon.anharmonic.transport
```

## Files of force calculations

Folder `irrephon/io`. `order` writes the displaced structures of a design and fits the finished calculations. `strain` does the same for phonons of strained cells and `elastic` for their stresses. `vasp`, `lammps` and `qe` write and read the files of one program, and `codes` selects among them.

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.io.codes
   irrephon.io.elastic
   irrephon.io.lammps
   irrephon.io.order
   irrephon.io.qe
   irrephon.io.strain
   irrephon.io.vasp
```
