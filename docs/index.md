# irrephon

Displace one atom in a crystal. Which other atoms feel a force? Which frequencies make up the resulting motion? How much heat can those vibrations carry?

**irrephon** starts from forces and uses the symmetry of the crystal to find the independent derivatives of its energy. You can supply forces from an electronic-structure calculation or from a model you can solve by hand. The method follows L. Fu, M. Kornbluth, Z. Cheng and C. A. Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303).

For a first calculation, you need Python and NumPy for the [chain](theory/0-chain.md). The [tutorial](tutorial.md) then uses irrephon on a three-dimensional crystal. Both examples run on a laptop.

## Where to start

| You | Start with |
|---|---|
| are new to phonons or to this method | [Warm-up: the method on a chain](theory/0-chain.md), then the [theory chapters](theory/index.md) in order |
| know phonons and want to see the package at work | the [tutorial](tutorial.md), from forces to thermal conductivity in a few seconds, without an electronic-structure code |
| are trying to read Fu's paper or thesis | the [reading companion](reading-fu.md) |
| want to see how symmetry makes a matrix block diagonal | the [linear algebra toolbox](theory/linear-algebra.md) |
| have a phonopy calculation or an unstable branch | the [recipes](recipes.md) |
| get other numbers than another program | the [conventions](conventions.md) |
| have a task and need the right function | the [task table](api.md#which-function-do-i-need) |

Installation is described in the [README](../README.md).

## What is in this manual

* **[Theory](theory/index.md)** teaches the method step by step, with worked examples and exercises.
* **[Reading Fu](reading-fu.md)** translates the notation of the original paper and thesis and explains difficult passages.
* **[Recipes](recipes.md)** solve single tasks from beginning to end, such as starting from a phonopy calculation.
* **[Conventions](conventions.md)** cover rows and columns, phases, signs and what is arbitrary in a result.
* **[Glossary](glossary.md)** lists symbols, units and terms.
* **Guides** cover single topics in depth: options, conventions, checks and limits. Each begins with what it is for and the shortest way to a result.
* **[Public API](api.md)** has a table that leads from a task to the right function.

```{toctree}
:caption: Learn
:maxdepth: 2

tutorial
theory/index
recipes
conventions
reading-fu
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
