# Graphene Γ quartic pilot — amplitude sensitivity

**Disposition** — Retain the 36 calculations for diagnostics. No zero-step coefficient set passes the pilot criteria. Keep the ordinary `quartic_gamma fit` rejection in place.

## Independent replay

For the direction $a$ of C1, C2 moves along $-a$. Define $g(t)$ as half the difference between the restoring forces at opposite displacements, after antisymmetrizing the two atoms. In terms of the actual Cartesian forces,

$$
g(t)=[F_1(-t)-F_2(-t)-F_1(t)+F_2(t)]/4.
$$

The directly evaluated third derivative is $[g(3h)-3g(h)]/(4h^3)$. The diagnostic uses the analytic derivative of the Γ invariant in [the pilot definition](../QUARTIC_GAMMA.md). It bypasses the symmetry-adapted coefficient basis and fits the two training directions only. The full and reduced extrapolations agree with the original solver to within $10^{-7}$ eV/Å⁴. A separate analytic test checks sign, normalization, shared corners and the free-energy relation.

| Input and estimate | xxxx | xxzz | zzzz | Holdout |
|---|---:|---:|---:|---:|
| OUTCAR, four steps | 161.22 | −909.20 | 62.16 | 0.395% |
| OUTCAR, omit 0.024 Å | 45.93 | −894.77 | 43.85 | 1.155% |
| XML, four steps | 161.24 | −909.20 | 62.13 | 0.391% |
| XML, omit 0.024 Å | 46.09 | −895.02 | 44.60 | 1.168% |
| OUTCAR, four steps, correlated errors | 161.39 | −909.23 | 62.10 | 0.405% |
| OUTCAR, four steps, equal weights | 77.93 | −898.86 | 47.61 | 1.116% |

All tensor entries are in eV/Å⁴. The correlated fit uses the covariance proportional to $LL^T$, where $L$ maps six odd force vectors to four third differences. This assumes independent, equal-variance raw errors and includes shared displacement files. No model of systematic electronic error is assumed.

## What changes

The raw 8.38% step residual is concentrated in p001, the more in-plane training direction. The XML third differences in its x component are −90.20, −125.52, +45.51 and +92.61 eV/Å⁴ in ascending step order. A single straight line in squared step cannot explain this series at printing precision. The corresponding z components are 1249.50, 1241.93, 1270.64 and 1278.61. That larger scale matters when reading aggregate relative errors.

The difference between the full and reduced xxxx estimates is 115.29 eV/Å⁴. By linearity p001 accounts for 115.23. Its 0.008 Å pair (g00013 and g00014) has the largest contribution after removing the best odd polynomial through fifth degree. The 0.024 Å pair (g00012 and g00015) is shared by the 0.008 and 0.024 Å stencils. Omitting the 0.024 Å step retains the 0.024 Å geometry and removes the 0.072 Å pair. The reduced fit increases the absolute weight of the 0.008 Å force by a factor of 28. The decomposition by geometry depends on the trend subtracted and cannot identify an erroneous file by itself.

On p001, dropping any one signed pair and refitting the remaining five amplitudes to linear, cubic and quintic forces still leaves at least one residual of 24.6 micro-eV/Å or more. The holdout shows similar behavior. The data do not single out one bad pair. The holdout response is also weakly sensitive to zzzz. Its column norm is 0.157 compared with 2.323 for xxzz.

## Numerical checks

Every calculation took 23 or 24 electronic iterations, with 5,002 irreducible k points, final absolute energy changes below 7.11e−9 eV and zero printed net force. The XML force components differ from OUTCAR by at most 4.90e−7 eV/Å. Propagating the worst possible six-decimal rounding through the difference of both fits gives bounds of 1.47, 1.18 and 2.45 eV/Å⁴. The printed convergence-correction terms contribute magnitudes of 0.12, 0.40 and 0.44 to the same contrast. The latter is a sensitivity check, not a bound on all electronic errors.

An independent local energy check uses $s=t^2$ and the mean TOTEN of opposite displacements. Its derivative with respect to $s$ is $a\cdot g(t)/t$. [Local curvatures](curvature.csv) compare six times the second divided difference of the energies with three times the slope of a quadratic interpolant to that force ratio at the mean of three consecutive squared amplitudes. The two agree exactly for energy through degree six in displacement. They measure finite-window directional curvature, not individual zero-step tensor elements. On p000 the four pairs of estimates track within 3.1 eV/Å⁴. On p001 they disagree by up to 66.6 eV/Å⁴. Eight-decimal energy output also limits the smallest intervals. The previous pure-x runs, using half the C1-only displacement for the equivalent opposite-atom coordinate, give 124.51 from forces and 140.90 from energies over one interval. They do not resolve the zero-step limit.

## Completed grid and translation checks

The initial proposal was to repeat only p001 g00013, g00014, g00012 and g00015 first, preserving the positions, PAW dataset, cutoff, smearing and electronic tolerance. Change the Γ-centered in-plane k grid from 100×100 to 200×200. Compare the raw odd forces and the 0.008 Å stencil directly. If that changes materially, test k-point convergence before adding amplitudes. If stable, repeat at tighter electronic tolerance and check grid sensitivity by translating both atoms together. A common translation preserves all physical relative coordinates. The [four-point grid check](../gamma_quartic_k200/README.md) subsequently completed. Its measured effect on the xxxx window difference was +0.040 eV/Å⁴. A transition in the electronic structure is unconfirmed.

## Reproduce

Run `python -m dft.graphene.quartic_diagnosis` from the project root. The diagnostic reads the full manifest, checked OUTCARs, [eight-decimal force extract](../gamma_quartic/xml_forces.tsv) and prior cubic Γ x pairs. It disables residual rejection only for inspection. See [file audit](files.csv), [fits](fits.csv), [window contrast](window_shift.csv), [pair omissions](omit_pair.csv) and [replay](replay.txt).


## Signed energies and electronic components

Run `python -m dft.graphene.quartic_components` from the root. It reads free energy TOTEN, both PAW double-counting terms and the archived high-precision forces. [Interval errors](energy_windows.csv) use the signed-pair mean energy as a function of squared amplitude and subtract the trapezoidal integral of its force-derived slope. A smooth term proportional to the cube of squared amplitude already produces a trapezoid error proportional to the cube of the interval width. The test detects poor local resolution and cannot by itself prove energy-force inconsistency.

An unweighted fit through degree six in the displacement gives the following directional coefficients of the fourth power in eV/Å⁴. The force fit uses the derivative of the same polynomial. These coefficients include the two opposite atomic motions and exclude any factorial conversion to derivative components.

| Direction | Energy | Force |
|---|---:|---:|
| p000 | −165.073 | −165.020 |
| p001 | −25.143 | −24.862 |
| Holdout | −116.927 | −115.411 |

The p001 interval errors are −0.587 and +0.380 µeV on 0.008–0.018 and 0.018–0.024 Å. The corresponding p000 values are −0.011 and +0.006 µeV. The energy curve independently shows sensitivity to the displacement window.

[Electronic terms](paw_terms.csv) show an excursion in the sum of the two PAW double-counting terms. At g00012 the sum relative to the primitive equilibrium reference changes from −1.291 meV at iteration six to +3.826 meV at termination. The two terms change separately by +0.73315 and −0.73316 meV in the final iteration, a combined change of −0.01 µeV. At g00015 the final difference from equilibrium is +4.497 meV. Both final values repeat within 0.03 µeV for the denser k grid and rigid translation using the same equilibrium baseline. Only four signed geometries were repeated in each check. An individual energy contribution can vary with the self-consistent density while compensating terms keep the total stationary. The common amplitude window warrants testing. These archives leave its cause unresolved.

### Signed PAW comparison

[Signed pairs](paw_pairs.csv) use the converged sum of PAW double-counting terms relative to equilibrium, averaged over opposite displacements and divided by squared amplitude. The amplitude is half the relative displacement of the two atoms. The earlier carbon-only x runs therefore enter at half their recorded shift. A constant baseline would follow from a quadratic dependence in the even part. The PAW terms alone have no requirement to be quadratic.

| Direction | Amplitudes in Å | Even contrast in eV/Å², same order |
|---|---|---|
| p000 | 0.006, 0.008, 0.018, 0.024, 0.054, 0.072 | 0.305, 0.307, 0.310, 0.311, 0.313, 0.316 |
| p001 | same | −4.506, −4.504, 3.220, 7.225, −4.536, −5.588 |
| Holdout | same | −3.643, −3.640, 0.849, 4.683, −3.653, −3.672 |
| Pure x | 0.010, 0.020, 0.030 | −4.930, 6.097, −1.746 |

The p001 pair returns close to its low-amplitude baseline at 0.054 Å. The point at 0.072 Å deviates again. The early electronic iterations and individual last-term changes have limited diagnostic value. The signed, converged data show a common excursion in the two problematic directions and in pure x. These data do not identify a cause.

For the two p001 intervals above, fitting the odd restoring force up to fifth degree gives estimated integration errors of +2.36 and +2.15 neV. Giving equal weight to the restoring force divided by amplitude gives −0.957 and −0.872 neV. Both use a sixth-degree energy and the exact trapezoidal remainder for that polynomial. The observed errors are −587 and +380 neV. This rules out the global low-order polynomial as an explanation. A sharper local change could still produce that discrepancy even for conservative forces.

### Next control

The archived carbon calculations use LDA (LEXCH=CA, GGA=--). VASP includes nonspherical LDA terms regardless of [LASPH](https://vasp.at/wiki/LASPH), which controls gradient contributions. Keep the electronic functional fixed. First compare equilibrium, g00013 (+0.008 Å) and g00012 (+0.024 Å) with only [ADDGRID](https://vasp.at/wiki/ADDGRID) switched off. Keep the standard fine FFT grid, carbon PAW data, 100×100×1 sampling, Gaussian smearing and convergence settings unchanged. This tests the supplementary augmentation grid. The rigid-translation test varied the origin while retaining that grid.

For the positive-only screen compare each PAW sum to its own equilibrium divided by squared amplitude. The original positive displacements give −4.446 and +6.643 eV/Å². The reference contrast is +11.09 eV/Å². Use the signed-pair table only when both signs are available. A change in this component motivates a check of the four signed geometries and force curvature. A smooth PAW component alone cannot validate any quartic derivative. Keep the pilot rejected pending stable force extrapolation and an independent holdout.

