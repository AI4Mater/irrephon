# Guides

Each guide covers one kind of calculation in full: all options, the formulas behind them, and the limits. For a first calculation the [recipes](recipes.md) are quicker.

| You want to | Guide |
|---|---|
| obtain force constants of second, third or higher order from forces | [Force constants of any order](ORDER.md) |
| calculate dispersions, densities of states, thermal properties or neutron intensities | [Harmonic properties](HARMONIC.md) |
| know how the frequencies change with volume or strain | [Grüneisen parameters](GRUNEISEN.md) |
| calculate the crystal and its elastic constants at a temperature and pressure | [Thermal expansion and elastic constants](QUASIHARMONIC.md) |
| calculate lifetimes, linewidths, frequency shifts or the anharmonic part of the free energy | [Linewidths and frequency shifts](SELF_ENERGY.md) |
| calculate phonons that depend on temperature, also for crystals with unstable harmonic modes | [Phonons at high temperature](THERMAL_PHONONS.md) |
| find the temperature at which a structure becomes unstable | [Stability of the structure](THERMAL_PHONONS.md#stability-of-the-structure) |
| calculate the thermal conductivity, with three- or four-phonon scattering | [Lattice thermal conductivity](TRANSPORT.md) |

Three guides treat special questions. In the sidebar they appear below the guide that they extend.

| You want to | Guide |
|---|---|
| compare irreducible derivatives with a published table | [Named irreducible derivatives](IRREDUCIBLE.md) |
| evaluate anharmonic derivatives between the points of the mesh | [Interpolation at any order](ORDER_INTERPOLATION.md) |
| calculate second and third derivatives of a frequency with respect to strain | [Higher strain derivatives](HIGHER_STRAIN.md) |

```{toctree}
:hidden:

ORDER
HARMONIC
GRUNEISEN
QUASIHARMONIC
SELF_ENERGY
THERMAL_PHONONS
TRANSPORT
```
