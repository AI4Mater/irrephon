# Glossary, notation and units

## Notation

| Symbol | Meaning | In the code |
|---|---|---|
| $A$ | Primitive vectors in columns, Å | `crystal.lattice` |
| $x_\kappa$ | Fractional position of atom $\kappa$ | `crystal.frac[k]` |
| $n_a$ | Atoms per primitive cell | `crystal.n_atoms` |
| $S$ | Integer supercell matrix, vectors in columns | `mesh`, `supercell` |
| $n$ | Primitive cells in the supercell, $\lvert\det S\rvert$ | `len(model.points)` |
| $q$ | Reduced wavevector | `q`, rows of `model.points` |
| $u$ | Displacement, Å | `u`, `pattern`, `directions` |
| $h$ | Displacement amplitude that multiplies a pattern, Å | `step`, `steps` |
| $N$ | Order of the derivative | `model.order` |
| $\Phi(q)$ | Harmonic force constants, eV/Å² | `model.force_constants(q)` |
| $\mathcal D(q)$ | Dynamical matrix, eV/(Å² amu) | `model.dynamical(q)` |
| $D_{q_1\cdots q_N}$ | Dynamical tensor of order $N$, eV/Å$^N$ | `interpolator.tensor(points)` |
| $d_i$ | Irreducible derivatives, eV/Å$^N$ | `fit.coefficients` |
| $C$ | Design matrix | `plan.matrix` |
| $\{W\vert w\}$ | Space-group operation | `Operation.rotation`, `.translation` |
| $Z_\kappa$ | Born effective charge, units of $e$ | `born` |
| $\varepsilon$ | High-frequency dielectric tensor | `dielectric` |
| $s$, $E$ | Strain amplitude and strain direction | `s`, `strain` |
| $\gamma$ | Mode Grüneisen parameter | `modes.gamma` |
| $\Gamma$ | Half width at half maximum, THz. Also the zone centre | `widths.hwhm` |
| $\Psi$ | Phonon interaction energy, eV | internal |
| $\Omega$ | Volume of the primitive cell, Å³ | `transport.volume` |

## Units

| Quantity | Unit |
|---|---|
| Length, displacement | Å |
| Energy | eV |
| Force | eV/Å |
| Mass | amu |
| Frequency, width, shift | cyclic THz. Multiply by 4.13567 for meV and by 33.3564 for cm⁻¹ |
| Temperature | K |
| Lifetime | ps |
| Scattering rate | 1/ps |
| Conductivity | W/(m K) |

Arrays over displacements have the shape (cells, atoms, 3). Matrices and tensor legs flatten it to atom and then $x,y,z$, so component `3*k + a` is atom `k` along axis `a`. Cells follow `cells_in_supercell(S)`.

## Terms

**Acoustic sum rule.** Force constants summed over all atoms on one leg vanish, because a uniform translation costs no energy.

**Anchor.** The first atom of a real-space force constant, from which images of the other atoms are measured.

**Bundled measurement (BID).** A displacement that probes many irreducible derivatives together. A linear system separates them.

**Condition number.** Ratio of the largest to the smallest singular value of the design matrix. It limits how much relative errors can grow in the fit.

**Dynamical tensor.** Fourier transform of the force constants for a tuple of wavevectors.

**Error tail.** Dependence of a finite-difference result on the amplitude, quadratic for central differences.

**Holdout.** A measurement that is left out of the fit and then predicted.

**Irreducible derivative.** One of the independent real numbers that remain in the dynamical tensors after all symmetries are used.

**Irrep.** Irreducible representation, the smallest set of displacements that transform among themselves under a group.

**Leg.** One index of a force constant or dynamical tensor, with its wavevector.

**Little group.** Operations that leave a wavevector unchanged up to a reciprocal vector.

**Lone measurement (LID).** A displacement that probes as few irreducible derivatives as possible.

**Mesh.** The wavevectors that fit in a supercell. PRB speaks of the finite translation group $\hat S_{BZ}$.

**Multiplicity.** How often an irrep occurs in the displacements at a wavevector.

**Nonsymmorphic.** A space group with fractional translations that no choice of origin removes.

**Orbit.** Wavevector tuples connected by symmetry. A star is the orbit of a single wavevector.

**Partner.** One basis vector of an irrep with dimension above one.

**Stabilizer.** Operations that return a wavevector tuple to itself.

**Umklapp.** A process whose wavevectors add up to a nonzero reciprocal vector.
