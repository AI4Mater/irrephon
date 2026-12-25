# Theory

These chapters build the method from basic definitions. They assume linear algebra, basic quantum mechanics and an introduction to solid-state physics. For group theory, the idea of a symmetry operation is enough.

| Chapter | Question it answers |
|---|---|
| [1. Lattice dynamics](1-lattice-dynamics.md) | What are force constants, dynamical matrices and phonons? |
| [2. Symmetry](2-symmetry.md) | Which force constants are independent? |
| [3. Measurement](3-measurement.md) | How do displaced supercells determine them? |
| [4. Interpolation and strain](4-interpolation-strain.md) | How do we reach any wavevector, polar crystals and strained cells? |
| [5. Interactions and transport](5-interactions-transport.md) | How do anharmonic terms give linewidths, shifts and conductivity? |

The Python examples of a chapter run in order as printed. The test suite executes them and compares the output. Symbols, code names and units are collected in the [glossary](../glossary.md).

The method is that of Fu, Kornbluth, Cheng and Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303), called PRB below, and of Fu's Columbia dissertation. The package extends it to [nonsymmorphic groups](2-symmetry.md#nonsymmorphic-groups).

```{toctree}
:hidden:

1-lattice-dynamics
2-symmetry
3-measurement
4-interpolation-strain
5-interactions-transport
```
