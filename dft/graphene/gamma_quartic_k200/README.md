# Graphene Γ sampling check

These four static calculations repeat the original training direction p001 for signed C1 amplitudes ±0.008 Å and ±0.024 Å. Each C2 shift is the opposite of C1. The 200×200×1 Γ-centered grid gives 20,002 irreducible points. The earlier 100×100×1 grid has 5,002.

Initial KPAR 16 starts 768057 and 768058 terminated during setup with MPI errors. Jobs 768055 and 768056 stalled on unresponsive nodes before the first iteration and were cancelled. All four replacements use KPAR 4 for memory. Carbon POTCAR files matched their original counterparts on hk. The different parallel layouts may also influence numerical rounding.

Run `python -m dft.graphene.quartic_k200` at the project root. The script compares signed positions, electronic inputs, output force tables and k-point counts. The force extraction uses eight decimals. The third difference in the comparison is the Cartesian restoring force evaluated along p001, before the h² intercept or the optical coordinate transformation.

Only the 0.008 Å stencil has both of its pairs at the denser grid. The 0.024 Å pair also enters the largest stencil as its inner displacement. The two-pair substitution quantifies sensitivity of the existing extrapolation. A fully converged denser-grid extrapolation would require forces at the other amplitudes and directions.

## Measured comparison

All four force tables passed the electronic and position checks. The largest component change was 0.84 µeV/Å. The p001 x third derivative at step 0.008 Å changed by −0.01465 eV/Å⁴. Substituting both measured pairs changes the xxxx extrapolation gap from 115.142 to 115.182 eV/Å⁴. These data exclude a large sampling contribution from these two pairs at the tested grids. The extrapolation remains sensitive to the other amplitudes. The 100-point baseline here uses the archived XML precision.

See [all shifts](comparison.txt).
