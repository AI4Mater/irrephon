# Fu reproduction audit

**The strongest material-level comparisons are the zirconia harmonic tables and graphene’s first area derivative.** The new Fourier transform addresses an implementation limit for higher orders. The second and third strain curves still need spatially resolved fourth- and fifth-order VASP measurements. A second large gap is the NaCl sequence from measured cubic forces to conductivity.

There are **73 distinct numbered targets** across the three works. The thesis contributes 44 figures and seven tables. The article contributes 10 figures and three tables, and its supplement contributes three figures and six tables. Several show the same calculations. This is a count of captions.

The inventory uses PDF viewer page numbers. It covers every numbered figure and table in the [article](https://doi.org/10.1103/PhysRevB.100.014303), its supplement and L. Fu's dissertation (Columbia University). A single entry may cover several identifiers when the evidence is identical. Captions identify the target. Claims about implementation come from the linked files.

| Evidence | Meaning |
|---|---|
| DFT | Local electronic-structure outputs support a numerical comparison. Deviations from Fu are retained. |
| Partial | Selected points, a different mesh or a subset of the quantities have been measured. |
| Model | The method has analytic, synthetic or third-party checks. The corresponding material calculation remains open. |
| Count | Symmetry, rank or cost comparison only. |
| Reference | A definition, schematic, workflow or input specification. |
| Open | The project lacks the evidence to claim this result. |

A number printed in a comparison script, an imported curve or a digitized marker alone earns no DFT credit. Equivalence of the methods and numerical reproduction of a dataset are separate questions.

## Main text and appendices

The symmetry and translation construction is implemented through [mechanical representations](../irrephon/mechanical.py), [order-N orbit reduction](../irrephon/order.py), [supercells](../irrephon/supercell.py) and the [independent character count](../benchmarks/reproduce_order.py). Measurement design covers energies, forces and force constants as the supplied derivative, with mixed displacements, hierarchy, Fu's simple bundled basis, cost minimization over cells and subset extrapolation. Material evidence so far uses forces. Derivatives convert to and from [named symmetry coordinates](IRREDUCIBLE.md), with the graphene partners of the supplement included. The package also handles nonsymmorphic operations. The mesh must be closed under the imposed group.

| Target | PDF page | Evidence | Extent and remaining work |
|---|---:|---|---|
| Fig. 1 | 5 | Reference | Graphene translation cells and reciprocal labelling. [Mesh construction](../benchmarks/reproduce_prb.py) |
| Fig. 2 | 10 | Reference | Basis, cells and q sets. [Graphene convention audit](../dft/graphene/CUBIC_K.md) |
| Table I | 8 | DFT | Graphene harmonic and cubic Γ/K comparisons. The archive gives 382.059 versus 425.751 eV/Å³ for the Γ cubic invariant. Preserve partner conventions in comparisons. [Harmonic](../dft/graphene/compare_table_i.py) · [Cubic](../dft/graphene/CUBIC_K.md) |
| Fig. 3 | 10 | Partial | Graphene dispersion from the available meshes. The complete 12-point force fit and direct checks along the path are outstanding. [Paths](../dft/graphene/fig6a/path_comparison.csv) |
| Fig. 4 | 13 | Partial | Actual cubic step extrapolations and a rejected quartic window. The selected fourth- and fifth-order derivative series are open. [Steps](../dft/graphene/CUBIC.md) · [Quartic audit](../dft/graphene/quartic_diagnostics/README.md) |
| Fig. 5 | 15 | Count | Rocksalt counting and rank tests. Reproduce each competing program's published settings and scaling curves. [Counting](../benchmarks/reproduce_prb.py) |
| Fig. 6(a) | 17 | Partial | The 45-job benchmark includes new 3×3 forces and direct strain at Γ and K. The direct path between markers is interpolated. Additional meshes are required for the complete panel. [Comparison](../dft/graphene/fig6a/comparison.csv) |
| Fig. 6(b), 6(c) | 17 | Model | Analytic second and third derivatives including mode mixing. Missing converged graphene FC4 and FC5 meshes and independent higher strain slopes. [Derivatives](HIGHER_STRAIN.md) |
| Fig. 7 | 18 | Partial | Finite-difference error analysis exists for individual series. The full N=2–5 distribution needs the corresponding SBB measurements. [Tail rule](../irrephon/differences.py) |
| Fig. 8 | 18 | Partial | Grüneisen parameters from several amplitudes. A controlled comparison of single-step and selected-step curves on Fu's common mesh remains. [Area study](../dft/graphene/AREA_3X3.md) |
| Fig. 9 | 19 | Model | SS-BID and LID recover analytic forces. Full LID versus SS-BID DFT errors at orders 3–5 remain open. [Recovery](../benchmarks/reproduce_order.py) |
| Fig. 10 | 22 | DFT | Cubic-phase zirconia dispersion compared with the printed harmonic data. Compare the branch without LO–TO splitting for this figure. [Figure](../dft/zirconia/hkp_results/figure_10.pdf) |
| Table II | 22 | Count | Harmonic zirconia HS-BID and HS-LID require 12 and 72 signed evaluations. The fitted design has 52 coefficients. [Joint plans](../irrephon/joint.py) |
| Table III | 23 | DFT | All 52 force-derived entries, mean absolute deviation 0.0774 and maximum 0.2399 eV/Å². Partner signs and copy order used the printed table. [Rows](../dft/zirconia/hkp_results/table_iii.csv) |

* Appendix A, pp. 20–21. The rocksalt symmetry example has a computational counterpart. Its individual higher-order material values need a matching basis and force dataset. [Order tests](../tests/test_order.py)
* Appendix B, pp. 21–23. Harmonic zirconia has archived VASP data and independent force prediction. The cubic comparison is a synthetic calculation. [Harmonic evidence](../dft/zirconia/hkp_results/README.md) · [Cubic design](../dft/zirconia/CUBIC.md)
* Appendix C, p. 22. The printed example and the general integer supercell implementation have separate checks. [Paper example](../benchmarks/reproduce_prb.py) · [Supercells](../irrephon/supercell.py)
* Appendix D, p. 23. The code generates ordered momentum tuples, reduces by permutations, point operations and simultaneous reversal, and checks counts independently. This verifies the resulting classification. [Cubic](../irrephon/cubic.py) · [General order](../irrephon/order.py)

## Supplemental material

| Target | PDF page | Evidence | Extent and remaining work |
|---|---:|---|---|
| Table I | 2 | Reference | Notation. [Coordinate conventions](ORDER.md) |
| Fig. 1 | 3 | Partial | Graphene 3×3 SS-BID strain response. LID and HS-BID curves on precisely this mesh remain open. [Fit](../dft/graphene/area_3x3/compare.txt) |
| Fig. 2 | 4 | Partial | Error tails and amplitude sensitivity for selected probes. The published basis-specific examples remain open. [Window analysis](../dft/graphene/quartic_diagnostics/README.md) |
| Fig. 3 | 4 | Model | The identity strain curvature is implemented. Recreate CNO and SBB curves on the same quartic force data. [Higher strain](../irrephon/higher_strain.py) |
| Table II | 5 | Model | All graphene partners at Γ, K, M, Δ and Σ, checked for completeness and little-group closure. [Partners](../dft/graphene/fu_modes.py) · [Method](IRREDUCIBLE.md) |
| Table III | 8 | Partial | All 324 entries form complete sets on the five meshes. The 121 entries of the 3×3 mesh are compared with archived forces, 8.35% apart and 2.41% after one common scale. Two coupling-sign rules are inferred. The 2×2 and 2K forces are missing. [Rows](../dft/graphene/area_3x3/table_iii.csv) · [Comparison](IRREDUCIBLE.md) |
| Table IV | 10 | Count | 2,589 fluorite cubic IDs and ten SS-BID patterns. Repeated-direction HS-BID needs 55 versus 54 printed. HS-LID gives 850 versus 900 with the current partners. [Counts](../dft/zirconia/cubic_counts.txt) |
| Table V | 10 | Count | q labels and reciprocal signs used to construct triplets. [Labels](../benchmarks/reproduce_cubic.py) |
| Table VI | 11 | Count | Hierarchical cells and rank verification. In the disputed cell, seven repeated probes have rank at most 364 for 378 parameters. Eight work. The bound applies to that stencil and separate-cell allocation. [Rank analysis](../dft/zirconia/CUBIC.md) |

## Dissertation theory and implementation

| Chapter or appendix | PDF pages | Coverage |
|---|---:|---|
| 1 | 12–23 | Background and comparison of approaches. The calculation workflow starts in Chapter 2. |
| 2 | 24–37 | Symmetric powers, space-group operations, translation invariance, acoustic displacements and tensor recovery. [Order-N](ORDER.md) · [Named derivatives](IRREDUCIBLE.md) |
| 3 | 38–44 | Fourier transforms, shortest images, phonons and DOS. Use first-anchor for the thesis convention. Symmetric packing adds a finite acoustic filter and needs a mesh-convergence check. [DOS](HARMONIC.md) · [Interpolation](ORDER_INTERPOLATION.md) · [Independent force test](../dft/graphene/packing_comparison/README.md) |
| 4 | 45–66 | Minimum cells, central derivatives, LID, BID, HS-BID and tail selection. Pattern counts are minimized over the hierarchy cells. Complete partner-by-partner reproduction remains open. [Design](ORDER.md) · [File replay](../irrephon/order_io.py) |
| 5 | 67–73 | Area and volume response, on-shell cubic linewidth, bubble, loop, tadpole and RTA/direct LBTE. See the frequency-shift sign and denominator choices and the population lifetime conversion in the implementation notes. Symmetry reduces the external points and the collision matrix. Polar crystals, internal relaxation, direct strain inputs and strain derivatives through third order for a general strain tensor are supported. [Strain](GRUNEISEN.md) · [Self-energy](SELF_ENERGY.md) · [Transport](TRANSPORT.md) |
| 6 | 74–108 | Python implementations of the phonon workflow. The general electronic Hamiltonian, Hubbard examples, and original software API have different scope. |
| 7 | 109–134 | Material-by-material evidence below. Matching the program to phono3py on synthetic interactions does not reproduce a material's DFT inputs. |
| 8 | 135–137 | Conclusions and research directions. |
| A–D | 147–153 | A defines symbols, B contains SCAN data, C covers the tuple algorithm, D lists publications. |

### Chapters 2–5

| Target | PDF page | Evidence | Extent and remaining work |
|---|---:|---|---|
| Fig. 2.1 | 26 | Reference | Rocksalt cells and reciprocal stars. [Rocksalt model](../benchmarks/reproduce_prb.py) |
| Table 2.1 | 34 | Count | Rocksalt invariant dimensions. Compare all harmonic and cubic values after a NaCl force fit. [Dual counts](../tests/test_order.py) |
| Fig. 3.1 | 41 | Model | Site-centered Wigner–Seitz images and tied distances. [Images](../irrephon/interpolate.py) |
| Fig. 3.2 | 41 | Open | NaCl three-cell dispersion and its mesh dependence. [Harmonic engine](../irrephon/spectra.py) |
| Fig. 4.1 | 58 | Count | Related to article Fig. 5. Published competitor cost curves remain open. [Cost methods](../irrephon/order_design.py) |
| Fig. 4.2 | 65 | Partial | Article Fig. 4. Archived lower-order series plus a quartic sensitivity study. [Pilot](../dft/graphene/QUARTIC_GAMMA.md) |
| Fig. 4.3 | 66 | Partial | Article Fig. 7. Individual tail tests and incomplete distribution. [Selection](../irrephon/differences.py) |
| Fig. 4.4 | 66 | Partial | Article Fig. 8. The single-amplitude comparison is pending. [Area fit](../dft/graphene/benchmark_3x3.py) |
| Fig. 5.1 | 69 | Model | NaCl direct and predicted strain derivative. The agreement on analytic models needs the numerical NaCl counterpart. [Strain tests](../tests/test_gruneisen.py) |
| Fig. 5.2 | 70 | Model | NaCl linewidths at 300 K. The phono3py scattering comparison uses synthetic Si and a synthetic polar rocksalt. [Linewidth check](../benchmarks/check_self_energy.py) · [Polar check](../benchmarks/check_polar.py) |
| Fig. 5.3 | 73 | Model | NaCl conductivity versus temperature and experiment. The population comparison uses synthetic silicon and a synthetic polar rocksalt. [Conductivity check](../benchmarks/check_transport.py) · [Polar check](../benchmarks/check_polar.py) |

### Chapter 6

The workflow diagrams specify operations. The benchmark plots require additional material data.

| Target | PDF page | Evidence | Extent and remaining work |
|---|---:|---|---|
| Fig. 6.1 | 75 | Reference | CO₂ molecular illustration. Periodic atomic structure and representation tools cover a subset of the example. [Crystal](../irrephon/structure.py) |
| Fig. 6.2 | 88 | Open | One-dimensional Hubbard electronic DOS. The thesis includes an electronic model demonstration beyond the phonon implementation. |
| Fig. 6.3 | 90 | Model | Square lattice model phonons. [Analytic harmonic checks](../tests/test_phonons.py) |
| Fig. 6.4 | 91 | Model | Finite displacements, amplitudes and force evaluation. [Finite differences](../irrephon/differences.py) |
| Fig. 6.5 | 94 | Model | Quadratic strain-error tail. Recreate the particular electronic energy series. [Step tests](../tests/test_order_design.py) |
| Fig. 6.6 | 95 | Model | Phonon interaction symmetry analysis, orbit reduction and sum rules. [Symmetry](../tests/test_order.py) |
| Fig. 6.7 | 100 | Model | LID generation and measurement. [Design](../irrephon/order_design.py) |
| Fig. 6.8 | 102 | Open | NaCl 4×4×4 phonons and DOS with LO–TO splitting. The polar DOS is implemented. The material force constants, polar inputs and DOS comparison are missing. [Harmonic model](HARMONIC.md) |
| Fig. 6.9 | 103 | Model | BID rank selection, oversampling and force recovery. [Finite measurement benchmark](../benchmarks/reproduce_order.py) |
| Fig. 6.10 | 107 | Open | NaCl optical and acoustic branches and DOS from two independent methods on the same force settings. [Harmonic design](../irrephon/joint.py) |
| Fig. 6.11 | 108 | Model | ThO₂ linewidth. The corresponding material cubic forces and path are open. [Bubble code](../irrephon/self_energy.py) |
| Fig. 6.12 | 108 | Model | ThO₂ thermal conductivity. The primitive heat-current and collision solvers are available. The material temperature sweep is open. [Solver](../irrephon/transport.py) |

### Chapter 7 and end matter

| Target | PDF page | Evidence | Extent and remaining work |
|---|---:|---|---|
| Table 7.1 | 109 | Reference | DFT settings by material. Local input archives document actual settings. See [graphene](../dft/graphene/AREA_3X3.md) and [zirconia](../dft/zirconia/README.md). |
| Fig. 7.1 | 111 | Open | PbTe phonons and DOS. Need the material dataset and corresponding model choices. |
| Fig. 7.2 | 111 | Open | PbTe linewidth at 300 K. |
| Fig. 7.3 | 112 | Open | PbTe conductivity and comparison to experimental data. |
| Table 7.2 | 113 | DFT | Graphene Γ/K harmonic and cubic derivatives. See [article Table I comparison](../dft/graphene/CUBIC_K.md). |
| Fig. 7.4 | 115 | Partial | Graphene dispersion including 12-point mesh. Same missing mesh as article Fig. 3. [Data](../dft/graphene/fig6a/path_comparison.csv) |
| Fig. 7.5 | 116 | Partial | Graphene area Grüneisen parameters. The article's direct references were digitized separately. [Our direct and predicted points](../dft/graphene/area_3x3/compare.txt) |
| Fig. 7.6 | 116 | Open | Graphene linewidths at 300 K. The archived cubic forces permit a first estimate. Show mesh, broadening and flexural-branch sensitivity. |
| Fig. 7.7 | 119 | Open | Al phonons and DOS. |
| Fig. 7.8 | 120 | Open | Al phonon derivatives with respect to volumetric strain. [Inputs](GRUNEISEN.md) |
| Fig. 7.9 | 121 | Open | Al linewidths at 300 K. |
| Fig. 7.10 | 121 | Open | Lattice thermal conductivity of Al. |
| Table 7.3 | 124 | Count | Same harmonic fluorite cell accounting as article Table II. [Tables](../benchmarks/reproduce_prb.py) |
| Table 7.4 | 125 | DFT | Same zirconia comparison as article Table III. [Fitted values](../dft/zirconia/hkp_results/table_iii.csv) |
| Fig. 7.11 | 126 | DFT | Same zirconia dispersion as article Fig. 10. [Numerical paths](../dft/zirconia/hkp_results/dispersion.csv) |
| Fig. 7.12 | 127 | Open | ThO₂ dispersion and DOS with experimental comparison. |
| Fig. 7.13 | 128 | Open | ThO₂ Grüneisen parameters under volumetric strain. This strain moves no internal coordinate in fluorite, so the clamped-ion polar response suffices. [Inputs](GRUNEISEN.md) |
| Fig. 7.14 | 129 | Open | ThO₂ 300 K linewidth with the same integration conditions. |
| Fig. 7.15 | 130 | Open | ThO₂ RTA and LBTE versus temperature. Reuse the inputs needed for Figs. 6.11–12. |
| Fig. 7.16 | 130 | Open | NbSe₂ band structure and DOS. |
| Fig. 7.17 | 131 | Open | AuZn functional comparison. The body caption names AuZn, while the contents list uses a different formula. |
| Fig. 7.18 | 132 | Open | α-Pu dispersion and experimental data. |
| Fig. 7.19 | 133 | Open | α-Pu DOS. |
| Fig. 7.20 | 134 | Open | α-U dispersion and DOS, including the dependence on U. |
| Fig. 7.21 | 134 | Open | γ-U dispersion and DOS for two mesh sizes. |
| Table A.1 | 147 | Reference | Glossary cross-reference. [Definitions](ORDER.md) |
| Fig. B.1 | 149 | Open | GGA and SCAN rocksalt dispersion. Reuse the NaCl structure and sampling. |
| Table B.1 | 150 | Open | Rocksalt SCAN harmonic and cubic values. Compare against Table 2.1 in the same partners. |

## What would change the evidence

1. **Graphene PRB Fig. 6(b–c)**. Require stable quartic and quintic extrapolations, independent displacements for both orders, at least two interaction ranges, and direct strain curvature and third derivatives. A rigid translation of one signed pair changes the fitted window comparison by only a few percent. The Γ pilot alone cannot determine the strain moments. [Pilot](../dft/graphene/gamma_quartic_translation/README.md)
2. **Thesis Chapter 5**. Recover a common NaCl dataset, verify dielectric and Born tensors, then compare strain, linewidth and conductivity at the original settings, including the distinction between half width and full width. Archive q and temperature convergence and static force residuals. This would also cover the related Chapter 6 examples.
3. **Convergence and finite differences**. Figures 7–9 of the article require per-derivative measurements at multiple amplitudes. Reusing one global fit to generate both sides would discard the independence of that test.
4. **Published software scope**. Match Table I of the supplement and Appendix A as notation. Retain material properties and implementation-only checks as different evidence categories. Four-phonon scattering, grid-scalable iterative transport and isotopic extensions remain possible future work. The existence of these ideas elsewhere in the literature does not establish a missing numbered Fu figure.

## Verification

Run `python -m benchmarks.check_fu_coverage` at the workspace root with Poppler installed. The checker compares the identifiers and caption pages against each source and validates evidence paths. It verifies the inventory and paths. The scientific status of each comparison requires the method-specific checks linked above.
