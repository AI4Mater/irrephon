# Rigid translation of graphene p001

All four jobs converged. The calculations moved both atoms together by (0.37/20, 0.23/20, 0.41/168) in direct coordinates. The Cartesian shift was (0.03123673, 0.02439967, 0.04880952) Å. Periodic wrapping preserves relative positions to within 7 × 10⁻¹⁶ Å. The original and translated OUTCARs agree on the coarse, fine and support grids, 20×20×168, 40×40×336 and 80×80×672. The INCAR, KPOINTS and PAW dataset matched the 100×100×1 references. KPAR was 16 throughout. The largest absolute free energy change was 0.10 µeV per cell.

Run `python -m dft.graphene.quartic_translation` from the workspace root. The comparison checks the two-atom positions and converged OUTCAR force tables against the eight-decimal XML forces. The maximum raw force-component change was 8.80 µeV/Å. Opposite signs were paired before forming the third difference. Its x component at h = 0.008 Å moved from −125.515 to −119.551 eV/Å⁴.

| Estimate of xxxx in eV/Å⁴ | Original | Four translated forces substituted |
|---|---:|---:|
| Full window | 161.235 | 161.458 |
| Short window | 46.093 | 49.361 |
| Gap | 115.142 | 112.097 |

The 0.024 Å geometry enters two stencils and the comparison propagates both appearances. Changing the integration-grid alignment for these two pairs accounts for a 2.64% reduction in the gap. The remaining amplitudes and directions use the archived inputs. A single translation measures one grid-phase sensitivity. Other translations and grid densities may give different results.

[Full force shifts](comparison.txt) · [K-point check](../gamma_quartic_k200/README.md) · [Pilot analysis](../quartic_diagnostics/README.md)
