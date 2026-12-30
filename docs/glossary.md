# Glossary, notation and units

## Notation

| Symbol | Meaning | In the code |
|---|---|---|
| $A$ | Primitive vectors in columns, $\mathrm{Å}$ | `crystal.lattice` |
| $x_\kappa$ | Fractional position of atom $\kappa$ | `crystal.frac[k]` |
| $n_a$ | Atoms per primitive cell | `crystal.n_atoms` |
| $S$ | Integer supercell matrix, vectors in columns | `mesh`, `supercell` |
| $R$ | Lattice vector of a cell, in units of $A$ | `cells_in_supercell(S)` |
| $n$ | Primitive cells in the supercell, $\lvert\det S\rvert$ | `len(model.points)` |
| $q$ | Reduced wavevector | `q`, rows of `model.points` |
| $u$ | Displacement, $\mathrm{Å}$ | `u`, `pattern`, `directions` |
| $p_j$ | Displacement pattern, a normalized displacement of all atoms | `pattern` |
| $h$, $h_j$ | Displacement amplitude that multiplies a pattern, $\mathrm{Å}$ | `step`, `steps` |
| $V$ | Potential energy of the periodic sample, $\mathrm{eV}$ | |
| $N$ | Order of the derivative | `model.order` |
| $\Phi(q)$ | Harmonic force constants, $\mathrm{eV}/\mathrm{Å}^2$ | `model.force_constants(q)` |
| $\Phi^{\rm eff}$ | Self-consistent force constants at a temperature, $\mathrm{eV}/\mathrm{Å}^2$ | `scph_from_force_constants`, `scph_from_forces` |
| $\mathcal R$ | Average positions of the atoms at a temperature, $\mathrm{Å}$ | |
| $\mathcal L$ | Change of the displacement correlations $\langle uu\rangle$ per change of the force constants, $\mathrm{Å}^4/\mathrm{eV}$ | |
| $a$, $b$ | Weights of the potential and of the effective phonons in a window of the sampling | `windows` |
| $\delta V$ | Potential energy of a displaced supercell minus that of its effective phonons, $\mathrm{eV}$ | |
| $w_s$, $N_{\rm eff}$ | Weight of the displaced supercell $s$, and the effective number of supercells in a weighted average | `effective_samples` |
| $\mathcal G_0(\omega)$, $\mathcal G(\omega)$ | Harmonic and full propagator of a phonon | |
| $\Pi(\omega)$ | Self-energy, the change of $\omega_0^2$ by the interactions | |
| $\Delta$ | Shift of the frequency, $\mathrm{THz}$ | `shifts` |
| $m_\kappa$ | Mass of atom $\kappa$, $\mathrm{amu}$ | `crystal.masses` |
| $\omega$, $f$ | Angular and cyclic frequency, $\omega=2\pi f$ | frequencies are $f$ in $\mathrm{THz}$ |
| $e_j$ | Eigenvector of $\mathcal D(q)$ for branch $j$ | |
| $\eta_{qj}$ | Normal coordinate of mode $qj$ | |
| $\mathcal D(q)$ | Dynamical matrix, $\mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})$ | `model.dynamical(q)` |
| $D_{q_1\cdots q_N}$ | Dynamical tensor of order $N$, $\mathrm{eV}/\mathrm{Å}^N$ | `interpolator.tensor(points)` |
| $d_i$ | Irreducible derivatives, $\mathrm{eV}/\mathrm{Å}^N$ | `fit.coefficients` |
| $y$ | Measured responses, $y=Cd$ | |
| $C$ | Design matrix | `plan.matrix` |
| $s_i$ | Singular values of $C$ | |
| $\{W\vert w\}$ | Space-group operation | `Operation.rotation`, `.translation` |
| $Z_\kappa$ | Born effective charge, units of $e$ | `born` |
| $\varepsilon_\infty$ | High-frequency dielectric tensor | `dielectric` |
| $s$, $E$ | Strain amplitude and the symmetric matrix it multiplies, $\varepsilon=sE$ | `s`, `strain` |
| $z_\kappa$ | Internal shift of atom $\kappa$ per unit of strain, $\mathrm{Å}$ | `internal` |
| $N_q$ | Points of the integration mesh | |
| $\gamma$ | Mode Grüneisen parameter | `modes.gamma` |
| $\Gamma$ | Half width at half maximum, $\mathrm{THz}$. Also the zone centre | `widths.hwhm` |
| $\Psi$ | Phonon interaction energy, $\mathrm{eV}$ | `SelfEnergy` |
| $\Omega$ | Volume of the primitive cell, $\mathrm{Å}^3$ | `transport.volume` |

### Symmetry

| Symbol | Meaning | In the code |
|---|---|---|
| $g$, $G$, $\lvert G\rvert$ | Symmetry operation, group, number of operations | `Operation` |
| $G_q$ | Little group of $q$ | |
| $\mathsf R$ | Rotation or reflection in Cartesian form, $AWA^{-1}$ | |
| $\Gamma(g)$, $\Gamma_q(g)$ | Matrix of $g$ acting on displacements | |
| $U$ | Matrix with the patterns $p_j$ in columns | |
| $\alpha$, $\beta$ | Irrep | |
| $\ell_\alpha$ | Dimension of irrep $\alpha$ | `dimension` |
| $m_\alpha$ | Multiplicity of irrep $\alpha$ | `multiplicity` |
| $\mu$, $\nu$ | Partner of an irrep | |
| $\rho^{(\alpha)}(g)$ | Matrix of $g$ in irrep $\alpha$ | |
| $\chi_\alpha(g)$ | Character, the trace of $\rho^{(\alpha)}(g)$ | |
| $\phi^{(\alpha)}$ | Block of $\Phi$ for irrep $\alpha$, of size $m_\alpha\times m_\alpha$ | `block_diagonalize` |

Some letters have a second meaning in one part of the manual. The text says so where it happens.

| Symbol | Second meaning | Where |
|---|---|---|
| $\alpha$, $\beta$ | Cartesian directions | Chapters 1, 4, 5 and 6 |
| $V$ | Energy per primitive cell | Chapter 5, strain guides |
| $M$ | Christoffel matrix, collision matrix | Chapters 1 and 6 |
| $n$ | Number of phonons in a mode | Chapters 1, 5 and 6 |
| $h$ | Planck's constant | Chapters 1, 5 and 6 |
| $F$, $S$ | Free energy, entropy | Chapters 1, 5 and 6 |
| $G$ | Reciprocal lattice vector | Chapters 1 and 4 |
| $W_\kappa$ | Exponent of the Debye–Waller factor | Chapter 1 |
| $\rho$ | Mass density | Chapter 1 |
| $L$ | Zero-point displacement of a mode | Chapter 6 |
| $\Lambda$ | Mean free path | Chapter 6, transport guide |
| $\ell$ | Number of modes in a degenerate set | Transport guide |
| $\lambda$ | Phonon mode $(q,j)$ | Chapter 6, transport guide |
| $C$ | Elastic constants, heat capacity | Chapters 1, 5 and 6 |
| $\varepsilon$ | Strain tensor | Chapter 5, strain guides |
| $\kappa$ | Thermal conductivity | Chapter 6 |

## Units

| Quantity | Unit |
|---|---|
| Length, displacement | $\mathrm{Å}$ |
| Energy | $\mathrm{eV}$ |
| Force | $\mathrm{eV}/\mathrm{Å}$ |
| Mass | $\mathrm{amu}$ |
| Frequency, width, shift | cyclic $\mathrm{THz}$. Multiply by $4.13567$ for $\mathrm{meV}$ and by $33.3564$ for $\mathrm{cm}^{-1}$ |
| Temperature | $\mathrm{K}$ |
| Lifetime | $\mathrm{ps}$ |
| Scattering rate | $\mathrm{ps}^{-1}$ |
| Conductivity | $\mathrm{W}/(\mathrm{m\,K})$ |

A supercell displacement array has shape `(cells, atoms, 3)`. Cells follow `cells_in_supercell(S)`. Within one cell, each tensor leg lists the three Cartesian components of atom 0, then those of atom 1, and so on. With zero-based indexing, component `3*k + a` refers to atom `k` and axis `a`, where `0, 1, 2` denote $x,y,z$.

## Terms

**Acoustic branch.** A branch whose long-wavelength motion approaches a rigid translation. Its frequency vanishes at $\Gamma$. The dispersion of sound waves is linear near $\Gamma$, that of the bending mode of a free sheet is quadratic.

**Acoustic sum rule.** Force constants summed over all atoms on one leg vanish, because a uniform translation costs no energy. See [chapter 1](theory/1-lattice-dynamics.md#energy-expansion).

**Adiabatic elastic constants.** Stiffness when no heat flows, as in a sound wave. At least as large as the isothermal ones. See [chapter 5](theory/5-strain.md#elastic-constants-at-finite-temperature).

**Anchor.** The first atom of a real-space force constant, from which images of the other atoms are measured.

**Anharmonic.** Coming from the terms of the energy beyond second order.

**Avoided crossing.** Two branches with the same irrep approach each other and separate again without crossing. Also called anticrossing. See [chapter 2](theory/2-symmetry.md#following-a-branch).

**BC.** Names of space-group irreps by Bradley and Cracknell. irrephon offers them, and those of Kovalev, as an option. See [names of irreps](conventions.md#names-of-irreps).

**Born effective charge.** Dipole moment created per unit displacement of an ion, as a tensor.

**Born–Oppenheimer energy.** The electronic ground-state energy for fixed nuclear positions, including the repulsion between nuclei. As a function of these positions it is the potential energy of the nuclei.

**Branch.** One of the $3n_a$ phonon frequencies at each wavevector, followed through the Brillouin zone.

**Brillouin zone.** The first Brillouin zone consists of wavevectors as close to the reciprocal origin as to any other reciprocal lattice point, or closer. Points on its boundary that differ by a reciprocal lattice vector describe the same wave on the lattice.

**Bubble.** Self-energy diagram with two cubic vertices joined by two lines. It gives the three-phonon linewidth and part of the frequency shift. See [appendix A3](theory/diagrams.md).

**Bundled measurement (BID).** A displacement that probes many irreducible derivatives together. A linear system separates them.

**CDML.** Names of space-group irreps by Cracknell, Davies, Miller and Love, such as $\Gamma_4^-$ or $\Delta_5$. See [names of irreps](conventions.md#names-of-irreps).

**Character.** Trace of a representation matrix. Characters count irreps without a choice of basis.

**Christoffel tensor.** Matrix that gives the speeds and directions of motion of the three sound waves along a given direction. See [chapter 1](theory/1-lattice-dynamics.md#the-slope-is-the-speed-of-sound).

**Compatibility relations.** Rules that tell into which irreps of a line an irrep of a special point splits.

**Condition number.** Ratio of the largest to the smallest singular value of the design matrix. It limits how much relative errors can grow in the fit.

**Corepresentation.** Representation of a group that also contains operations which conjugate the amplitudes, such as time reversal. See [Multiplier representations](theory/nonsymmorphic.md#multiplier-representations-and-corepresentations).

**Debye model.** All branches are replaced by sound waves of constant speed, cut off at the frequency $f_D$ that gives $3n_a$ modes per cell. The Debye temperature is $hf_D/k_B$.

**Degeneracy.** Number of modes that share one frequency. Symmetry forces it to be at least the dimension of the irrep.

**Design matrix.** The matrix $C$ in $y=Cd$. Each column gives the predicted measurement responses when one independent derivative is set to unity and the others to zero.

**Debye–Waller factor.** The factor $e^{-W}$ by which thermal and zero-point motion weakens the scattering of an atom.

**Dynamical tensor.** Fourier transform of the force constants for a tuple of wavevectors.

**Dyson equation.** Relation between the harmonic propagator, the self-energy and the full propagator. See [appendix A3](theory/diagrams.md).

**Einstein model.** All modes have the same frequency. A simple description of flat optical branches. See [chapter 1](theory/1-lattice-dynamics.md#vibrations-at-a-temperature).

**Elastic constants.** Second derivatives of the energy with respect to strain, per volume. See [chapter 5](theory/5-strain.md#elastic-energy).

**Error tail.** Dependence of a finite-difference result on the amplitude, quadratic for central differences.

**Extended zone scheme.** Branches drawn over several zones, so that pieces joined by a screw axis or a glide plane form one curve. See [Unfolding a screw axis](theory/nonsymmorphic.md#unfolding-a-screw-axis).

**Feynman diagram.** Drawing that stands for one term of perturbation theory. Lines are phonons and vertices are interactions. See [appendix A3](theory/diagrams.md).

**Force constant.** A derivative of the energy with respect to atomic displacements. If $F_i$ is a force component, the harmonic force constant $\Phi_{ij}=-\partial F_i/\partial u_j$ tells how that force changes when component $j$ moves.

**Grüneisen parameter.** Relative decrease of a frequency per relative increase of the volume.

**Holdout.** A measurement that is left out of the fit and then predicted.

**Huang conditions.** Relations between force constants that hold in a crystal without stress. For a free sheet they make the bending branch quadratic. See [chapter 1](theory/1-lattice-dynamics.md#turning-the-crystal).

**Infrared active.** A mode at $\Gamma$ whose symmetry allows an electric dipole, so that it can absorb light.

**Irreducible derivative.** One of the independent real numbers that remain in the dynamical tensors after all symmetries are used. For the chain in [chapter 0](theory/0-chain.md#symmetry-removes-most-of-the-unknowns) there are three.

**Irrep.** Irreducible representation. A set of matrices, one for each operation of a group, that describes how a smallest set of patterns, the partners, transform among themselves. The triangle in [chapter 2](theory/2-symmetry.md#part-i-a-triangle) shows examples.

**Isotropy subgroup.** The operations that leave a displacement pattern unchanged. They form the space group of the distorted crystal. See [chapter 2](theory/2-symmetry.md#freezing-in-a-mode).

**LBTE.** Linearized Boltzmann transport equation. For a small temperature gradient, it relates the deviations of the phonon populations from equilibrium to the collisions that couple them.

**Leg.** One index of a force constant or dynamical tensor, with its wavevector.

**Little group.** The symmetry operations that leave a wavevector unchanged up to a reciprocal lattice vector.

**Lone measurement (LID).** A displacement that probes as few irreducible derivatives as possible.

**Loop.** Self-energy diagram with one quartic vertex and one closed line. It is the average change of the curvature due to the vibrations. See [appendix A3](theory/diagrams.md).

**LO–TO splitting.** Difference between longitudinal and transverse optical frequencies near $\Gamma$, caused by the electric field in polar crystals.

**Mean-square displacement.** Thermal average $\langle u_\alpha u_\beta\rangle$ of the motion of an atom about its site.

**Measurement.** One estimate of a directional derivative, often assembled from several force calculations. For example, a central difference uses two calculations for one pattern at one step size. A calculation at the equilibrium geometry can be shared between several measurements.

**Mesh.** The wavevectors that a supercell contains. PRB speaks of the finite translation group (FTG) of $\hat S_{BZ}$.

**Multiplicity.** How often an irrep occurs in the displacements at a wavevector.

**Multiplier representation.** Matrices that multiply like the operations up to a phase, the multiplier. Also called projective or ray representation. Needed on the zone boundary of nonsymmorphic crystals. See [Multiplier representations](theory/nonsymmorphic.md#multiplier-representations-and-corepresentations).

**Nonsymmorphic.** A space group with fractional translations that no choice of origin removes.

**Normal coordinate.** Amplitude $\eta_{qj}$ of one phonon mode in the displacement of the crystal. In the harmonic approximation each one is an independent oscillator.

**Normal process.** A collision whose wavevectors add up without a reciprocal lattice vector.

**Optical branch.** A branch whose atoms move relative to one another at $\Gamma$. Its frequency there is usually nonzero, but it can soften to zero at a structural instability.

**Orbit.** Wavevector tuples connected by symmetry. A star is the orbit of a single wavevector.

**Partner.** One of the basis patterns of an irreducible representation. A two-dimensional irrep has two partners that symmetry operations can mix.

**Projection operator.** Weighted sum over all operations of a group. It extracts from any displacement the part that belongs to one irrep. See [chapter 2](theory/2-symmetry.md#example-a-crystal-by-hand).

**Propagator.** Response of a phonon to a small periodic force. Its poles are the phonon frequencies. Also called Green function. See [appendix A3](theory/diagrams.md).

**Quasiharmonic approximation.** Harmonic phonons at every strain, with frequencies that depend on the strain. The free energy then gives the thermal expansion and the elastic constants at any temperature. See [chapter 5](theory/5-strain.md#the-quasiharmonic-approximation).

**Raman active.** A mode at $\Gamma$ whose symmetry allows a change of the polarizability, so that it can scatter light. A **silent** mode is neither Raman nor infrared active.

**Rotational invariance.** A rotation of the whole crystal costs no energy. This restricts the force constants beyond the space group.

**RTA.** Relaxation-time approximation. Each mode population returns to equilibrium at its own rate, independently of the deviations of the other populations.

**Scattering length.** Strength with which a nucleus scatters neutrons, in $\mathrm{fm}$. It can be negative.

**Self-consistent phonons.** Harmonic phonons whose force constants are the second derivatives of the potential, averaged over the vibrations of the same phonons. See [chapter 7](theory/7-self-consistent-phonons.md).

**Self-energy.** Everything that the interactions add to the squared frequency of a phonon. The real part shifts the frequency and the imaginary part gives the linewidth. See [appendix A3](theory/diagrams.md).

**Stabilizer.** Operations that return a wavevector tuple to itself.

**Star.** All wavevectors that symmetry operations generate from one.

**Symmorphic.** A space group whose operations need no fractional translations if the origin is chosen well.

**Symmetry coordinates.** Orthonormal displacement patterns, each belonging to one partner of one irrep. In these coordinates the force-constant matrix has one block per irrep. See [chapter 2](theory/2-symmetry.md#example-a-crystal-by-hand).

**Tadpole.** Self-energy diagram with two cubic vertices, one of which carries a closed line. It describes the shift of the average atomic positions. See [appendix A3](theory/diagrams.md).

**Thermal expansion.** Change of the strain at the minimum of the free energy with temperature. See [chapter 5](theory/5-strain.md#thermal-expansion).

**Time-reversal degeneracy.** Equal frequencies of two sets of modes that time reversal exchanges. See [Unfolding a screw axis](theory/nonsymmorphic.md#unfolding-a-screw-axis).

**Umklapp.** A process whose wavevectors add up to a nonzero reciprocal vector.

**Vertex.** Point of a diagram where phonons interact. Its strength is an anharmonic force constant. See [appendix A3](theory/diagrams.md).
