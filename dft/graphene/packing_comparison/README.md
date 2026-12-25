# Graphene cubic interpolation along Γ–M–K–Γ

The two fits use the same original training and held-out split as the graphene Γ/K and 3×3 area benchmarks. The smaller mesh has three points and twelve fitted coefficients. The larger mesh has nine points and 121 coefficients. Each model supplies the same ordered blocks to all methods. The path plot compares first and symmetric. The force table adds two other methods. The first-anchor result was checked against the original cubic implementation at every sampled triplet. Mesh replay reproduced all components within 8 × 10⁻¹³ eV/Å³.

The path uses 60 subdivisions per segment. The table uses the 177 interior points, so each segment has the same weight. The CSV and plot also show the vertices. For each mesh and probe, divide the RMS Frobenius norm of a tensor difference by the RMS Frobenius norm of the first-anchor tensor. Permutation error uses the largest norm over the five nontrivial permutations after matching Cartesian axes. The acoustic test sums both carbon sites for each Cartesian translation at Γ. Placing Γ first tests the anchor where its own translation sum can fail. The second probe fixes $p=(0.137,0.076,0)$ in reduced coordinates. All momenta are incoming.

| Probe | Mesh | Packing difference | First-anchor permutation error | First-anchor translation error |
|---|---|---:|---:|---:|
| Γ, −q, q | Sₖ | 13.91% | 5.02% | 3.86% |
| Γ, −q, q | 3×3 | 7.43% | 4.84% | 1.70% |
| −q, p, q−p | Sₖ | 25.39% | 7.23% | — |
| −q, p, q−p | 3×3 | 12.23% | 6.61% | — |

The largest normalized symmetric permutation and translation errors are below 4 × 10⁻¹⁶. The inter-mesh difference for the Γ probe is 8.88% with first-anchor and 12.98% with symmetric packing. For the general probe these values are 11.80% and 20.39%. Both comparisons use the 3×3 first-anchor RMS as denominator. Mesh sensitivity includes differences between the two force fits. The tests establish symmetry and mesh consistency. The force test below uses the independently measured 3×3 forces to assess extrapolation from the smaller mesh.

Reproduce with `python -m dft.graphene.packing_comparison`. The command writes [plots](comparison.pdf) and [pointwise norms](path.csv). The [summary](summary.txt) gives the normalizations and maximum absolute errors.

## Prediction from the three-point fit

The archived 3×3 pattern p005 was held out from both fits. I predicted its extrapolated second force difference by Fourier transforming the displacement, summing over all 81 ordered incoming pairs, setting the force leg by momentum conservation, then transforming back to the 18-atom cell. The full metric is the Euclidean norm of the force-response error divided by the measured norm. The restricted metric includes only the six outgoing wavevectors absent from the smaller mesh.

| Input | All force components | Six new wavevectors |
|---|---:|---:|
| Three-point first anchor | 12.36% | 13.36% |
| Three-point symmetric packing | 25.56% | 27.97% |
| Three-point average over permutations only | 11.96% | 13.21% |
| Three-point periodic anchor weights | 12.30% | 13.77% |
| Nine-point fit, all four choices | 1.63% | 1.91% |

The same ordering between first-anchor and symmetric packing holds for all five additional 3×3 patterns, each independent of the small mesh fit. In this benchmark the main loss comes from the finite acoustic correction. Averaging permutations alone gives similar prediction errors to first-anchor. The nine-point comparison probes the fitted mesh itself and validates the independent force contraction against the package design matrix.

Use the nine-point data wherever measured. Use weighted anchors for cubic scattering between grid points. This choice retains permutation and translation symmetry, with 10.08–17.88% error on p000–p004 from the three-point model. The six new momenta have slightly higher errors with weighting than with the first anchor. Performance beyond the nine-point grid remains open.

[Held-out and individual errors](holdout.csv)

## Long-wavelength slope

Run `python -m dft.graphene.anchor_limit` to reproduce [the mode table](area_limit.csv). For each in-plane Cartesian direction, contract a leg at k with the same unit displacement on both atoms including the basis phase. The two other legs carry −q−k/2 and q−k/2. Sum the two signed vertex differences over x and y and divide by $8\pi i h$. The centered difference supplies $2h$, the Cartesian phase supplies $2\pi i$ and the log-area convention supplies the remaining factor of two. This gives the Hermitian dilation response for this centrosymmetric model. The script halves the step from 0.00001 to 0.000005 cycles/Å and checks the weighted result against the real-space moment. It uses the same cubic fit for both operations. The [direct strain values](../area_3x3/direct.txt) come from separate VASP force measurements.

| Area Grüneisen parameter | Weighted 3×3 | Projected 3×3 limit | Direct strain |
|---|---:|---:|---:|
| Γ B₂g | −0.15508 | 0 | −0.12162 |
| Γ E₂g | 1.82525 | 0 | 1.85925 |
| K E″ | −1.56185 | 0 | −1.33198 |
| K A₂′ | 0.29293 | 0 | 0.49512 |
| K E′ | 1.80106 | 0 | 1.71049 |
| K A₁′ | 2.76378 | 0 | 2.77555 |

All four constructions give the same slopes as the real-space moment here except for the symmetric filter. At these grid triplets the reference-centered image phase on the acoustic leg follows the rigid displacement including its linear basis phase. Applying the finite acoustic filter suppresses that linear term too. The small-step optical values are zero to five decimals along this path on both grids. This test does not establish a universal triple-Γ derivative. The weighted method can have direction-dependent slopes there. First-anchor and equal-mean results here rely on graphene symmetry and these particular momenta.
