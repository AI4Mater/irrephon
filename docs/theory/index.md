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

These chapters explain how a few force calculations determine the phonons of a crystal and the interactions between them. They start with a chain that can be solved by hand. At the end you can plan the calculations for a crystal, turn the forces into a phonon dispersion and test the result.

**What you already know.** Lattice dynamics extends calculations that appear in many courses:

| Field | Familiar problem | What is new in a crystal |
|---|---|---|
| Mechanics | The stiffness and mass matrices of a structure | A wave fixes how neighbouring cells move relative to one another. There is one small eigenvalue problem per wavevector. |
| Chemistry | The Hessian, the matrix of second derivatives of molecular energy | A molecule has finitely many normal modes. In a crystal each mode extends into a branch as the wavevector varies. |
| Physics | Coupled oscillators and plane waves | Each cell contains several atoms, so there are several branches. |
| Materials science | Elasticity and stress under a change of shape | The atoms inside the cell can also move relative to one another. |

For chapters 0–5 you need derivatives, matrix multiplication, eigenvectors and complex exponentials. Chapters 1, 5 and 6 also use the quantum harmonic oscillator. The chapters contain interactive figures, which work in the built manual.

![The steps of a calculation](../_static/workflow.svg)

*The steps of a calculation and the chapters that explain them. The force calculator does only the orange step.*

| Chapter or appendix | Question it answers |
|---|---|
| [0. The method on a chain](0-chain.md) | How does the whole method work in one dimension, by hand? |
| [1. Lattice dynamics](1-lattice-dynamics.md) | What are force constants, dynamical matrices and phonons? |
| [2. Symmetry](2-symmetry.md) | Which force constants are independent? |
| [3. Measurement](3-measurement.md) | How do displaced supercells determine them? |
| [4. Interpolation](4-interpolation.md) | How do we reach any wavevector, also in polar crystals? |
| [5. Strain and the quasiharmonic approximation](5-strain.md) | Why do crystals expand and soften when they are heated? |
| [6. Interactions and transport](6-interactions-transport.md) | How do anharmonic terms give linewidths, shifts and conductivity? |
| [A. Linear algebra toolbox](linear-algebra.md) | How does a matrix become block diagonal, and what do the blocks mean? |
| [B. Nonsymmorphic groups](nonsymmorphic.md) | What do screw axes and glide planes change? |

**How to read them.** Everyone should start with chapter 0. If matrices in a new basis or least squares are unfamiliar, read [appendix A](linear-algebra.md) before chapter 2. If you know phonons well, continue with chapter 2. If you only want harmonic phonons, chapters 1, 3 and 4 are enough. For thermal expansion and elastic constants, add chapter 5. If you want to read the original literature, continue with the [companion to Fu's paper and thesis](../reading-fu.md).

The Python examples of a chapter run in order as printed. Type them in and change the numbers. The test suite executes them and compares the output. Symbols, code names and units are collected in the [glossary](../glossary.md).

The method is that of Fu, Kornbluth, Cheng and Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303), called PRB in this manual, and of [Fu's Columbia dissertation](https://doi.org/10.7916/d8-wkbr-m336). The package extends it to nonsymmorphic groups, see [appendix B](nonsymmorphic.md).
