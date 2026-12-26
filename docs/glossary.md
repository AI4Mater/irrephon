# Glossary, notation and units

## Notation

| Symbol | Meaning | In the code |
|---|---|---|
| $A$ | Primitive vectors in columns, $\mathrm{Å}$ | `crystal.lattice` |
| $x_\kappa$ | Fractional position of atom $\kappa$ | `crystal.frac[k]` |
| $n_a$ | Atoms per primitive cell | `crystal.n_atoms` |
| $S$ | Integer supercell matrix, vectors in columns | `mesh`, `supercell` |
| $n$ | Primitive cells in the supercell, $\lvert\det S\rvert$ | `len(model.points)` |
| $q$ | Reduced wavevector | `q`, rows of `model.points` |
| $u$ | Displacement, $\mathrm{Å}$ | `u`, `pattern`, `directions` |
| $h$ | Displacement amplitude that multiplies a pattern, $\mathrm{Å}$ | `step`, `steps` |
| $N$ | Order of the derivative | `model.order` |
| $\Phi(q)$ | Harmonic force constants, $\mathrm{eV}/\mathrm{Å}^2$ | `model.force_constants(q)` |
| $\mathcal D(q)$ | Dynamical matrix, $\mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})$ | `model.dynamical(q)` |
| $D_{q_1\cdots q_N}$ | Dynamical tensor of order $N$, $\mathrm{eV}/\mathrm{Å}^N$ | `interpolator.tensor(points)` |
| $d_i$ | Irreducible derivatives, $\mathrm{eV}/\mathrm{Å}^N$ | `fit.coefficients` |
| $C$ | Design matrix | `plan.matrix` |
| $\{W\vert w\}$ | Space-group operation | `Operation.rotation`, `.translation` |
| $Z_\kappa$ | Born effective charge, units of $e$ | `born` |
| $\varepsilon$ | High-frequency dielectric tensor | `dielectric` |
| $s$, $E$ | Strain amplitude and strain direction | `s`, `strain` |
| $\gamma$ | Mode Grüneisen parameter | `modes.gamma` |
| $\Gamma$ | Half width at half maximum, $\mathrm{THz}$. Also the zone centre | `widths.hwhm` |
| $\Psi$ | Phonon interaction energy, $\mathrm{eV}$ | `SelfEnergy` |
| $\Omega$ | Volume of the primitive cell, $\mathrm{Å}^3$ | `transport.volume` |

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

Arrays over displacements have the shape (cells, atoms, 3). Matrices and tensor legs flatten it to atom and then $x,y,z$, so component `3*k + a` is atom `k` along axis `a`. Cells follow `cells_in_supercell(S)`.

## Terms

**Acoustic branch.** One of the three branches whose frequency goes to zero at $\Gamma$. For long waves they are sound.

**Acoustic sum rule.** Force constants summed over all atoms on one leg vanish, because a uniform translation costs no energy. See [chapter 1](theory/1-lattice-dynamics.md#energy-expansion).

**Anchor.** The first atom of a real-space force constant, from which images of the other atoms are measured.

**Anharmonic.** Coming from the terms of the energy beyond second order.

**Born effective charge.** Dipole moment created per unit displacement of an ion, as a tensor.

**Born–Oppenheimer energy.** Energy of the electrons and nuclei as a function of the nuclear positions. A density functional code computes it.

**Branch.** One of the $3n_a$ phonon frequencies at each wavevector, followed through the Brillouin zone.

**Brillouin zone.** The set of all different wavevectors.

**Bundled measurement (BID).** A displacement that probes many irreducible derivatives together. A linear system separates them.

**Character.** Trace of a representation matrix. Characters count irreps without a choice of basis.

**Condition number.** Ratio of the largest to the smallest singular value of the design matrix. It limits how much relative errors can grow in the fit.

**Degeneracy.** Number of modes that share one frequency. Symmetry forces it to be at least the dimension of the irrep.

**Design matrix.** Matrix $C$ in $y=Cd$, which leads from irreducible derivatives to forces.

**Dynamical tensor.** Fourier transform of the force constants for a tuple of wavevectors.

**Error tail.** Dependence of a finite-difference result on the amplitude, quadratic for central differences.

**Force constant.** Derivative of the energy with respect to displacements. At second order it is the stiffness of a spring between two atoms.

**Grüneisen parameter.** Relative decrease of a frequency per relative increase of the volume.

**Holdout.** A measurement that is left out of the fit and then predicted.

**Irreducible derivative.** One of the independent real numbers that remain in the dynamical tensors after all symmetries are used. For the chain in [chapter 0](theory/0-chain.md#symmetry-removes-most-of-the-unknowns) there are three.

**Irrep.** Irreducible representation, a type of behaviour under the operations of a group. Its partners are the smallest set of patterns that transform among themselves. The triangle in [chapter 2](theory/2-symmetry.md#part-i-a-triangle) shows examples.

**LBTE.** Linearized Boltzmann transport equation. It includes the phonons that collisions put back into the heat flow.

**Leg.** One index of a force constant or dynamical tensor, with its wavevector.

**Little group.** Operations that leave a wavevector unchanged up to a reciprocal vector. A larger little group means more degeneracy and fewer free numbers.

**Lone measurement (LID).** A displacement that probes as few irreducible derivatives as possible.

**LO–TO splitting.** Difference between longitudinal and transverse optical frequencies near $\Gamma$, caused by the electric field in polar crystals.

**Measurement.** One estimate of a directional derivative, often assembled from several force calculations. For example, a central difference uses two calculations for one pattern at one step size. A calculation at the equilibrium geometry can be shared between several measurements.

**Mesh.** The wavevectors that fit in a supercell. PRB speaks of the finite translation group (FTG) of $\hat S_{BZ}$.

**Multiplicity.** How often an irrep occurs in the displacements at a wavevector.

**Nonsymmorphic.** A space group with fractional translations that no choice of origin removes.

**Normal process.** A collision whose wavevectors add up without a reciprocal lattice vector.

**Optical branch.** A branch with a nonzero frequency at $\Gamma$, where the atoms of a cell move against each other.

**Orbit.** Wavevector tuples connected by symmetry. A star is the orbit of a single wavevector.

**Partner.** One basis vector of an irrep with dimension above one.

**RTA.** Relaxation-time approximation. Every collision counts as a loss of heat flow.

**Stabilizer.** Operations that return a wavevector tuple to itself.

**Star.** All wavevectors that symmetry operations generate from one.

**Symmorphic.** A space group whose operations need no fractional translations if the origin is chosen well.

**Umklapp.** A process whose wavevectors add up to a nonzero reciprocal vector.
