# irrephon

Phonons and phonon interactions from first principles, computed with space-group irreducible derivatives. The package implements the method of L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303). Symmorphic and nonsymmorphic space groups are supported.

New here? Install the package as described in the [README](../README.md), then follow the [tutorial](tutorial.md). It goes from forces to thermal conductivity in a few seconds, without an electronic-structure code.

* **[Theory](theory/index.md)** defines the concepts and derives the main equations, starting from the crystal lattice.
* **[Glossary](glossary.md)** lists symbols, units and terms.
* **Guides** cover single topics in depth: options, conventions, checks and limits.
* **[Public API](api.md)** has a table that leads from a task to the right function.

```{toctree}
:caption: Learn
:maxdepth: 2

tutorial
theory/index
glossary
```

```{toctree}
:caption: Guides
:maxdepth: 1

ORDER
ORDER_INTERPOLATION
HARMONIC
IRREDUCIBLE
GRUNEISEN
HIGHER_STRAIN
SELF_ENERGY
TRANSPORT
FU_COVERAGE
```

```{toctree}
:caption: Reference
:maxdepth: 2

api
modules
```
