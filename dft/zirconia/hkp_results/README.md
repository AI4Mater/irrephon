# Cubic zirconia results

The 16 static force calculations in fu_zirconia reached EDIFF. The primitive dielectric rerun completed. The original harmonic data omit NAC for comparison with Fig. 10. The archived POSCARs, KPOINTS and manifests match the prepared inputs. POTCARs remain on the cluster.

[Analysis log](analysis.txt) includes the p005 grid check, fit quality, SS-BID prediction, spectra and phonopy comparison. [Harmonic data](harmonic.npz) contains the six IBZ points in primitive reciprocal coordinates, unweighted force matrices in cell phase, and sorted THz frequencies with negative entries for imaginary modes. The lattice vectors are columns.

Run from the workspace root.

```sh
python -m dft.zirconia.benchmark fit dft/zirconia/hkp_results/hs_bid --holdout dft/zirconia/hkp_results/ss_bid
```

## Figure 10 and all 52 Table III entries

[Dispersion PDF](figure_10.pdf) · [PNG](figure_10.png) · [Frequencies CSV](dispersion.csv) · [Table III PDF](table_iii.pdf) · [Full precision CSV](table_iii.csv) · [Basis archive](partners.npz)

Run these commands from the workspace root after the real force files and dielectric tensors are available.

```sh
python -m dft.zirconia.table_iii
MPLBACKEND=Agg python -m dft.zirconia.dispersion
MPLBACKEND=Agg python -m dft.zirconia.results_pdf
```

The left panel reconstructs Fu's Fig. 10 from the rounded Table III numbers using the chosen partner convention. Dots are the independent HS-BID fit evaluated at mesh points. The right panel uses that same fit for both curves. It subtracts the mesh dipole before adding the nonanalytic correction. The reference curve is a reconstruction, not digitized data. The three spectra in the CSV are sorted separately by frequency at each point, so column indices do not track mode identity across crossings.

The path in conventional Cartesian coordinates in units of $2\pi/a$ goes through $(0,0,0)$, $(0,0,1)$, $(1/2,0,1)$, $(1/2,1/2,1/2)$, and $(0,0,0)$. The CSV gives primitive reciprocal coordinates. At the first Γ the limit is along [001] and at the last along [111]. The X imaginary frequencies are 5.716i THz from the published coefficients and 5.592i THz from the measured fit. A is outside this path.

### Repeated copies

Fu's thesis §7.4, Eqs. 7.9–7.10 and Table 7.4 specify representatives, multiplicities and species assignments. The [explicit bases](../../../benchmarks/fluorite_modes.py) use the unnumbered copy as 0. Zr comes first where present, followed by oxygen copies. Γ translations are removed. Each oxygen receives its site phase $\exp(2\pi i q\cdot r_\kappa)$. The symmetric and antisymmetric oxygen combinations have coefficients $(1,1)/\sqrt{2}$ and $i(1,-1)/\sqrt{2}$ before this phase. Axis permutations and sums or differences give equivalent partners. For instance at Δ, E uses Zr along x and y, symmetric oxygen along x and y, then antisymmetric oxygen along y and x.

Copy signs and the order of the oxygen copies were selected with reference to Table III. This is a compatible convention inferred for these six points. Agreement of signed entries is convention-dependent. The procedure does not adjust force constants, fit continuous rotations to Fu's numbers, or define general Mulliken labels. Mean absolute, RMS and maximum differences are 0.0774, 0.0962 and 0.2399 eV/Å², respectively. The largest difference is X A1g.

In partners.npz each point key holds its reduced coordinates. Each point_irrep key has axes (copy, atom-major Cartesian component, partner). For a matrix of columns $B_i$ for copy $i$, the contribution is $\sum_{ij} F_{ij} B_i B_j^\dagger$, using both triangles of the real symmetric copy block. The script checks orthonormality, the action of each group element on all copies, character orthogonality, and full matrix reconstruction. The exported basis and CSV recover all six unweighted matrices to within $10^{-12}$ eV/Å².

## Polar benchmark

The completed run ([excerpt of its OUTCAR](dielectric/OUTCAR_excerpt)) gives the electronic dielectric tensor including local fields (5.813705 times the identity) and isotropic Born charges of +5.74078 e on Zr and −2.87039 e per O. The printed charge sum vanishes. The [tensors](dielectric/tensors.npz) follow the primitive POSCAR order.

```sh
python -m dft.zirconia.benchmark fit dft/zirconia/hkp_results/hs_bid --holdout dft/zirconia/hkp_results/ss_bid --tensors dft/zirconia/hkp_results/dielectric/tensors.npz
```

The [comparison log](dielectric/analysis.txt) covers six irreducible points and one off-mesh point. The largest absolute eigenvalue difference from phonopy with NAC was 9.23e-8 eV/Å²/amu. Both solvers use the same fitted pairs. The held-out force error was 0.0851%.

The [directional Γ limits](dielectric/gamma.npz) along Cartesian [100], [110] and [111] all give two transverse modes at 8.003424 THz and one longitudinal mode at 19.915357 THz. The nonpolar triplet stays at 17.431577 THz. The analytic longitudinal shift agrees within 1e-8 THz. At a reduced wavevector norm of 1e-6 the largest optical frequency change from these limits was 2.66e-11 THz.
