# Cubic zirconia harmonic benchmark

For third-order energy derivatives, see the [cubic symmetry and measurement benchmark](CUBIC.md).

The HS-BID inputs in [hs_bid](hs_bid) use the fluorite primitive cell at a conventional lattice parameter of 5.0303 Å, with masses 91.224 and 15.9994 amu. The root POSCAR is the undisplaced primitive reference. Six real patterns give twelve signed POSCARs, with a maximum atomic displacement of 0.01 Å. Each pattern is stored in cell-major order in manifest.json. Lattice vectors are columns internally and rows in POSCAR.

The [SS-BID holdout](ss_bid) has two signed 96-atom structures. Keep these forces out of the HS-BID fit. The holdout check predicts their central difference directly from the HS-BID pair constants.

## Reference calculation

Fu et al., Appendix B, p. 22, reports LDA PAW, 700 eV, a Γ-centered 4 × 4 × 4 mesh and tetrahedron integration with Blöchl corrections. The mesh reference cell is unspecified. The archived INCARs use those integration and cutoff settings, with Accurate precision, EDIFF of $10^{-8}$ eV and real-space projectors disabled. The primitive hs_bid/INCAR enables LEPSILON. The potentials are absent. Use the same LDA PAW datasets in Zr, O order throughout. Compare with Fig. 10 using the calculation without LO–TO splitting.

## Matched grids and convergence

The proposed sampling is a primitive Γ-centered $8^3$ grid, pending convergence. For a column supercell $A_s=A S$, the supercell reciprocal basis is $B_s=B S^{-T}$. The rows of $S/N$ in [generalized reciprocal KPOINTS](https://vasp.at/wiki/KPOINTS#Generalized_regular_meshes) therefore generate the primitive grid folded into the supercell. Each point has $|\det S|$ primitive preimages. The full counts at $N=8$ are 512 for the primitive cell, 256 for p000 and p001 of HS-BID, 128 for the remaining HS-BID cells and 16 for SS-BID.

The p005 convergence comparison uses both signs from hs_bid and convergence_n12. The latter contains identical POSCARs with 432 points before symmetry. With time reversal alone the expected counts are 68 and 218. The offline check uses synthetic files. The second command requires actual IBZKPT and OUTCAR files from the four p005 calculations.

```sh
python -m dft.zirconia.check_sampling
python -m dft.zirconia.convergence
```

The convergence check compares the maximum Euclidean force change per atom against 1 meV/Å for each sign and their half-difference. Check electronic convergence and actual potential selection separately. This tests one pattern. It does not establish convergence of the dielectric tensor or every other cell. The input generator checks archived decks by default. Add `--write` to `python -m dft.zirconia.vasp_inputs` to create missing files. Existing different contents raise an error.

## Local checks

Run from the workspace root. The first command computes the Table II counts. The second uses synthetic forces in a temporary copy of the archived inputs, including a phonopy comparison with and without synthetic polar tensors.

```sh
python -m benchmarks.reproduce_prb
python -m dft.zirconia.check_inputs
```

To create a separate design, specify a new directory. Available methods are SS-BID, HS-BID, HS-BID-alone and HS-LID. HS-BID-alone does not let larger supercells stand in for smaller ones.

```sh
python -m dft.zirconia.benchmark prepare dft/zirconia/new_ss_bid --method SS-BID
```

Each signed directory needs an OUTCAR with the static forces and positions for its POSCAR. The reader checks positions modulo supercell translations and undoes the species grouping. It uses the last TOTAL-FORCE block. Check electronic convergence separately. The reader warns above 1% and raises above 10% for the global fit and each pattern separately. The relative residual is the Euclidean norm of the prediction error divided by the measured response norm. A vanishing observed pattern with a nonzero prediction fails the check. For diagnostic inspection, pass `residual_warn=None, residual_raise=None` to the fit.

The pair ratio $\lVert F_+ + F_-\rVert / \lVert F_+ - F_-\rVert$ is reported separately. It is undefined for identical forces. A large ratio can indicate residual equilibrium forces, nonlinear effects or inconsistent runs. It has no automatic cutoff. A uniform scaling error can still fit perfectly.

```sh
python -m dft.zirconia.benchmark fit dft/zirconia/hs_bid
python -m dft.zirconia.benchmark fit dft/zirconia/hs_bid --tensors tensors.npz --holdout dft/zirconia/ss_bid
```

The optional NumPy archive contains Born charges under `born` (3 by 3 by 3, Zr/O/O, phonopy convention) and the electronic dielectric tensor under `dielectric` (3 by 3). The benchmark projects the tensors onto the crystal symmetry, removes the net Born charge, reports the original imbalance and maximum edits, then supplies the corrected tensors to both solvers. The extra comparison approaches Γ along reduced (1,0,0). Both comparisons use the same fitted pair constants for the six irreducible points and one point off the mesh. They check interpolation and diagonalization. An independent force prediction requires a separate displacement data set.

The archived folders have the layout of irrephon 0.1.0, and new designs use `write_order_inputs`. The `fit` command reads both. In Python, `archive = dft.joint_archive.read_archive(directory)` followed by `archive.pairs(archive.fit())` gives the pair force constants for interpolation. The real coefficients depend on the chosen symmetry basis and cannot be compared element by element to Table III without matching conventions.
