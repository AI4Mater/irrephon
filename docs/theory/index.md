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
7-self-consistent-phonons
linear-algebra
nonsymmorphic
diagrams
```

These chapters explain how the forces in a few displaced structures determine the phonons of a crystal, its thermal expansion and its thermal conductivity.

```{rubric} The problem
:heading-level: 2
```

Let $u_1,u_2,\ldots$ be small displacements of the atoms, where each index stands for one atom and one direction. The potential energy of a crystal in equilibrium is a Taylor series in the displacements,

$$
V=V_0+\frac12\sum_{ij}\Phi_{ij}\,u_iu_j+\frac16\sum_{ijk}\Phi_{ijk}\,u_iu_ju_k+\cdots .
$$

The linear term is absent because the forces vanish in equilibrium. The derivatives $\Phi$ are the **force constants**. Those of second order, the harmonic ones, determine the vibrations of the crystal. These are waves, and the quanta of their energy are the **phonons**. The terms of third and higher order are called **anharmonic**. Because of them the frequencies change with strain, and phonons exchange energy.

A crystal has a vast number of force constants. Three facts make it possible to calculate them.

* **Waves.** The crystal is periodic, so every vibration has a wavevector $q$. In the harmonic approximation, waves with different $q$ are independent. We calculate on a finite **mesh** of wavevectors and interpolate between its points.
* **Symmetry.** The operations of the space group relate the force constants to one another. The independent numbers that remain are the **irreducible derivatives**. In a graphene supercell of six atoms, the $18\times18=324$ second derivatives follow from only six numbers.
* **Linear equations.** When a structure is displaced by known amounts, its forces are linear in the irreducible derivatives. Enough displaced structures therefore give a linear system that determines them all.

![The steps of a calculation](../_static/workflow.svg)

*The steps of a calculation and the chapters that explain them. An external program or your own function does the orange step, and irrephon does the others.*

```{rubric} Chapters
:heading-level: 2
```

| Chapter | Question it answers |
|---|---|
| [0. The method on a chain](0-chain.md) | How does the whole method work in one dimension? |
| [1. Lattice dynamics](1-lattice-dynamics.md) | How do force constants determine the phonons? |
| [2. Symmetry](2-symmetry.md) | Which force constants are independent? |
| [3. Measurement](3-measurement.md) | Which atoms should be displaced, and by how much? |
| [4. Interpolation](4-interpolation.md) | How do we obtain phonons at wavevectors between the mesh points? |
| [5. Strain and thermal expansion](5-strain.md) | Why does a crystal expand and become softer when it is heated? |
| [6. Interactions and transport](6-interactions-transport.md) | How long do phonons live, and how well does the crystal conduct heat? |
| [7. Self-consistent phonons](7-self-consistent-phonons.md) | How can a crystal be stable when its harmonic phonons are not? |

| Appendix | Question it answers |
|---|---|
| [A1. Linear algebra toolbox](linear-algebra.md) | How does symmetry split one large eigenvalue problem into small ones? |
| [A2. Nonsymmorphic groups](nonsymmorphic.md) | What changes when a crystal has screw axes or glide planes? |
| [A3. Phonon diagrams](diagrams.md) | What do propagator, self-energy, loop, bubble and tadpole mean? |

```{rubric} What you need to know
:heading-level: 2
```

You need partial derivatives, matrix products, eigenvectors and complex exponentials. Chapters 1, 5, 6 and 7 also use the energy levels of the quantum harmonic oscillator and their thermal occupation. Group theory is not assumed. Chapter 2 introduces what is needed.

You probably know part of the subject from another course:

| Field | Familiar problem | What is new in a crystal |
|---|---|---|
| Chemistry | Normal modes of a molecule from the Hessian, the matrix of second derivatives of the energy | There is one such eigenvalue problem for every wavevector. Each mode becomes a branch, a frequency that depends on $q$. |
| Physics | Waves on a chain of masses and springs | The displacements have three directions, and a cell can contain several atoms. With $n_a$ atoms per cell there are $3n_a$ branches. |
| Materials science | Elastic constants from stress and strain | Elasticity describes waves much longer than a unit cell. Lattice dynamics covers all wavelengths. |
| Mechanics | Vibrations of a structure from its stiffness and mass matrices | The structure is periodic, so the large problem separates into a small one for each wavevector. |

```{rubric} Reading paths
:heading-level: 2
```

Start with chapter 0, which goes through the whole method on a problem you can solve by hand. Then choose by your goal:

| Goal | Read |
|---|---|
| Harmonic phonons | Chapters 1–4. Part III of chapter 2 can wait. |
| Thermal expansion and elastic constants | Chapters 1–5 |
| Linewidths and thermal conductivity | Chapters 1–4 and 6 |
| Phonons at high temperature | Chapters 1–4 and 7 |
| Fu's paper and thesis | Chapters 1–3, then the [reading companion](../reading-fu.md) |

Read [appendix A1](linear-algebra.md) before chapter 2 if a change of basis or least squares is unfamiliar. Read [appendix A2](nonsymmorphic.md) after chapter 2 if your crystal has screw axes or glide planes. Read [appendix A3](diagrams.md) with chapter 6 or 7 if you want to follow papers that use Feynman diagrams.

The Python examples of a chapter build on one another, so run them in order. Paragraphs marked **Try it** belong to interactive figures. The [glossary](../glossary.md) lists all symbols, terms and units.

```{rubric} Origin of the method
:heading-level: 2
```

The method was developed by Fu, Kornbluth, Cheng and Marianetti, [Phys. Rev. B **100**, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303). This manual refers to the paper as PRB. [Fu's dissertation](https://doi.org/10.7916/d8-wkbr-m336) at Columbia University describes it in more detail. irrephon extends it to nonsymmorphic groups.
