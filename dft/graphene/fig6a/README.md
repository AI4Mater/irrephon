# Graphene dispersion and area response

Open **graphene.pdf** for the dispersion, six branch comparisons and a reconstruction of [Fu et al., Phys. Rev. B 100, 014303 (2019)](https://doi.org/10.1103/PhysRevB.100.014303), Fig. 6(a). The dispersion is computed here. The source panel contains Grüneisen parameters only. All γ values are area derivatives at fixed reduced wavevector and fixed vacuum height.

## Numerical files

- `path_comparison.csv` aligns the six branches at 901 path positions with Fu’s measured points, four sets of curves, our mesh predictions and the available strain measurements. Empty entries indicate unavailable data. Compare like meshes using the 3I column when our 3×3 data are available. Fu did not plot the three-point Sₖ mesh.
- `comparison.csv` gives the signed differences at Γ and K, including the BID curves at K. Missing measurements appear as nan. Doublets are averaged. The two upper Γ circles in the artwork give 1.913 and 1.936. An additional circle at 1.636 is retained in the marker file and excluded from optical comparisons.
- `predictions.csv` contains all calculated branches, including the unreliable near-Γ ZA region for diagnostics. Γ translations have undefined γ. A positive ZA frequency on the coarse grid does not establish the physical low-q slope.
- `fu_markers.csv` contains symbol centers with duplicate draws collapsed within a branch. The repeated Γ path endpoint is retained. `fu_curves.csv` contains resampled line paths. The keys strain_FT, 2I, 3I and 2SK denote strain interpolation and the three BID meshes in legend order.

The path follows Γ, M at (1/2,0), K at (1/3,1/3), Γ in the 120° primitive basis. The distance s is in units of Γ–M. Z1 and Z2 denote out-of-plane modes. P1 through P4 denote in-plane modes. Frequency order is local within each sector. At crossings the labels can exchange character. Our plotted lines break at the sharp P2/P3 rank exchange. The overview and branch panels omit our Z1 γ within 0.15 path units of Γ. The small mesh cannot resolve flexural behavior there.

## Extraction and checks

The extraction script reads vector drawing commands on page 17 of the local APS PDF. It fits the upper scale to ten ticks and the lower scale to −10 and −20. It evaluates cubic Béziers at fixed horizontal coordinates, using 300 subdivisions of each segment. The source lines are split by color and drawing order. Clipped paths fall back to the lower panel where visible. The first interval bordering each Γ is excluded to avoid vertical strokes linking different branches or singular acoustic values. The source marker values at Γ are retained. The labels in the comparison are inferred from symmetry and branch order.

The coordinates quantify the published artwork. They do not recover Fu’s original numerical arrays. At the 30 interior marker positions the blue line and symbols differ by up to 0.0014 on the upper scale and 0.016 on the lower scale. These checks measure plotting consistency, not the uncertainty of DFT. Use roughly two to three decimals for upper-panel comparisons.

## Reproduction

From the workspace root, run `python -m dft.graphene.plot_area` to refresh the figures from cached reference CSVs and local calculations. The command adds the in-plane reference once all eight strain OUTCARs are present and the 3×3 prediction once all 37 mesh OUTCARs are present. It checks force fits and the independent holdout via benchmark_3x3. The earlier z-only path solves the two observable coefficients, one at Γ and one at K. No in-plane values are inferred from those forces. See [the measurement protocol](../AREA_3X3.md).

To re-extract the reference from the original PDF, install PyMuPDF in a separate environment with NumPy and run `python -m dft.graphene.digitize_fig6a` before replotting. The path indices refer to this particular APS PDF and drawing order. The plotter validates the interpolated blue traces against the marker positions. Cached reference files require no PDF library.
