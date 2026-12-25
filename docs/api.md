# Public API

These names can be imported directly from `irrephon`. Helpers and result classes are listed under [modules](modules.md).

## Crystals and symmetry

```{eval-rst}
.. currentmodule:: irrephon

.. autoclass:: Crystal

.. autofunction:: symmetry_report

.. autoclass:: OrderMesh

.. autofunction:: invariant_counts

.. autoclass:: SymmetryCoordinates

.. autofunction:: little_group_partners
```

## Displacement designs and fits

```{eval-rst}
.. currentmodule:: irrephon

.. autofunction:: design_order

.. autofunction:: write_order_inputs

.. autofunction:: fit_order_manifest

.. autofunction:: central_difference

.. autofunction:: quadratic_tail
```

## Force constants and phonons

```{eval-rst}
.. currentmodule:: irrephon

.. autoclass:: HarmonicModel

.. autofunction:: phonon_spectrum

.. autofunction:: density_of_states

.. autoclass:: CubicInterpolator

.. autoclass:: OrderInterpolator
```

## Strain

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

## Linewidths and transport

```{eval-rst}
.. currentmodule:: irrephon

.. autoclass:: SelfEnergy

.. autoclass:: Transport
```
