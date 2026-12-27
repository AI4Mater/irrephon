# Modules

Use this index to look up a function by its source module. If you know the calculation you want to perform, start with the [public API](api.md#which-function-do-i-need).

## Crystals and symmetry

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.structure
   irrephon.symmetry
   irrephon.mechanical
   irrephon.supercell
   irrephon.reduce
   irrephon.irreducible
```

## Harmonic phonons

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.spectra
   irrephon.dynamical
   irrephon.harmonic
   irrephon.interpolate
   irrephon.nac
   irrephon.realspace
   irrephon.invariance
   irrephon.bands
   irrephon.dos
   irrephon.tetrahedron
   irrephon.thermal
   irrephon.distortion
```

## Measuring second order

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.fitting
   irrephon.measurements
   irrephon.joint
   irrephon.joint_io
   irrephon.differences
```

## Third and higher order

These modules work for any order. Cubic force constants are the case `OrderMesh(crystal, mesh, 3)` and quartic ones `OrderMesh(crystal, mesh, 4)`. `order` finds the irreducible derivatives, `order_design` chooses the displacement patterns and fits them, `order_io` writes and reads the VASP files, and `order_interpolate` gives the force constants at any wavevector. `wave_mesh` and `probes` hold the parts they share.

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.order
   irrephon.order_design
   irrephon.order_interpolate
   irrephon.order_io
   irrephon.wave_mesh
   irrephon.probes
   irrephon.irrep_patterns
```

## Phonon interactions and transport

`self_energy` covers three-phonon processes and `four_phonon` covers four-phonon processes.

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.self_energy
   irrephon.four_phonon
   irrephon.transport
   irrephon.scattering
```

## Strain

```{eval-rst}
.. autosummary::
   :toctree: generated

   irrephon.gruneisen
   irrephon.higher_strain
   irrephon.strain_io
```
