# Theory

```{toctree}
:hidden:

0-chain
1-lattice-dynamics
2-symmetry
3-measurement
4-interpolation
5-strain
6-interactions-transport
linear-algebra
nonsymmorphic
```

How can a few force calculations predict the vibrations of a macroscopic crystal? Start with a chain you can solve by hand. By the end you should be able to turn a table of forces into a phonon dispersion, identify which measurements determine it and design an independent check.

**What you already know.** Start from a spring. A small change in length produces a restoring force. For many atoms the stiffness becomes a matrix, and a vibration is a pattern that repeats in time at a single frequency. Several courses introduce this same calculation under different names.

| If you have studied | Start from this familiar object | What changes in a crystal |
|---|---|---|
| Mechanics | The stiffness and mass matrices of a structure | A wave fixes how neighbouring cells move relative to one another. We solve one small vibration problem per wavevector. |
| Chemistry | The Hessian, the matrix of second derivatives of molecular energy | A molecule has finitely many normal modes. In a crystal each mode extends into a branch as the wavevector varies. |
| Physics | Coupled oscillators and plane waves | Several atoms can move differently inside each repeating cell. |
| Materials science | Elasticity and stress under a change of shape | We resolve the relative motion of atoms inside the cell as well as the change of the lattice. |

For chapters 0–5 you need derivatives, matrix multiplication, eigenvectors and complex exponentials. Chapter 6 uses the quantum harmonic oscillator. You can work through the force calculations before studying quantization.

The chapters contain interactive figures, which work in the built manual. Move the sliders before you read the explanation, and try to predict what will happen.

![The steps of a calculation](../_static/workflow.svg)

*The steps of a calculation and the chapters that explain them. The electronic-structure code does only the orange step.*

| Chapter | Question it answers |
|---|---|
| [0. The method on a chain](0-chain.md) | How does the whole method work in one dimension, by hand? |
| [1. Lattice dynamics](1-lattice-dynamics.md) | What are force constants, dynamical matrices and phonons? |
| [2. Symmetry](2-symmetry.md) | Which force constants are independent? |
| [3. Measurement](3-measurement.md) | How do displaced supercells determine them? |
| [4. Interpolation](4-interpolation.md) | How do we reach any wavevector, also in polar crystals? |
| [5. Strain and the quasiharmonic approximation](5-strain.md) | Why do crystals expand and soften when they are heated? |
| [6. Interactions and transport](6-interactions-transport.md) | How do anharmonic terms give linewidths, shifts and conductivity? |
| [Linear algebra toolbox](linear-algebra.md) | How does a matrix become block diagonal, and what do the blocks mean? |
| [Nonsymmorphic groups](nonsymmorphic.md) | What do screw axes and glide planes change? |

**How to read them.** Everyone should start with chapter 0. If matrices in a new basis or least squares are unfamiliar, read the [linear algebra toolbox](linear-algebra.md) before chapter 2. If you know phonons well, continue with chapter 2. If you only want harmonic phonons, chapters 1, 3 and 4 are enough. For thermal expansion and elastic constants, add chapter 5. If you want to read the original literature, continue with the [companion to Fu's paper and thesis](../reading-fu.md).

The Python examples of a chapter run in order as printed. Type them in and change the numbers. The test suite executes them and compares the output. Symbols, code names and units are collected in the [glossary](../glossary.md).

The method is that of Fu, Kornbluth, Cheng and Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303), called PRB in this manual, and of [Fu's Columbia dissertation](https://doi.org/10.7916/d8-wkbr-m336). The package extends it to [nonsymmorphic groups](nonsymmorphic.md).
