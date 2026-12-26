# Graphene Γ cubic pilot

The archived primitive x pair in [forces.json](forces.json) provides a single-step estimate. At both signs of a 0.01 Å displacement on C1, the y force on C1 is +0.006755 eV/Å and the y force on C2 is −0.006755 eV/Å. The equilibrium force is assumed zero by site symmetry for this estimate. The fitted derivative is **382.121 eV/Å³**, 10.25% below Table I's 425.751 eV/Å³. The harmonic results also fall below Table I for in-plane bond stretching. The Γ E2g value is 111.193 versus 113.986, K A1′ is 76.196 versus 80.806, and K E′ is 67.438 versus 69.174 eV/Å². If a single correction proportional to $h^2$ explained the entire cubic gap, it would predict about 251 eV/Å³ at 0.02 Å and −272 at 0.04 Å. A difference in electronic structure settings is plausible. The cause remains unverified.

## Measured result

The equal-weight fit gives **382.059 eV/Å³** at zero amplitude, 10.26% below Fu. Weighting by $h^4$ gives 382.011 eV/Å³. The archived 0.01 Å estimate differs from the default intercept by only 0.062 eV/Å³. Finite step size does not explain the Table I gap in these data. The underlying cause remains unresolved.

| C1 displacement | Cubic estimate (eV/Å³) |
|---|---:|
| x, 0.02 Å | 382.361 |
| x, 0.04 Å | 383.171 |
| x, 0.06 Å | 384.633 |
| y, 0.04 Å, held out | 383.869 |

The relative step residual is 0.0052% and the symmetry residual is 0.0018%. The y prediction residual is 0.472%. At equal amplitude the y estimate exceeds x by 0.182%. The odd x stiffness at 0.02 Å is 111.196 eV/Å². See the [fit output](gamma_cubic/fit.txt).

All nine jobs reached EDIFF. Equilibrium job 767710 gave −20.18602767 eV and zero printed forces. Jobs 767712–767717 ran x pairs in increasing amplitude, minus then plus. Jobs 767718–767719 ran y minus then plus. The jobs used the archived K-cell launch script, VASP 6.4.0 and `potpaw_LDA.64/C` (PAW C 22Mar2012, POTCAR SHA256 `c17cb2d9e374b6fd95a16b4053248eab477607b16c43c5727b746a6fef6d957d`).

## Normalization

Use Fu et al. Eq. (1), Supplement Table II and Fu thesis Eq. (7.4). Fu's x axis points from C1 to C2, along the archived cell's positive y direction. Fu's y axis is along negative x. In archived Cartesian coordinates the normalized Γ partners are

$$
e_0=(-1,0,0,1,0,0)/\sqrt2,\qquad e_1=(0,-1,0,0,1,0)/\sqrt2.
$$

For $u_i=e_i\cdot u$, the cubic term per primitive cell is $d(3u_0^2u_1-u_1^3)/6$. The [analysis](cubic_gamma.py) reconstructs the unweighted tensor and averages the three permutations of $T_{001}$ and $-T_{111}$. For C1 x displacement $h$, the leading even part of the C1 y force is $dh^2/(4\sqrt2)$. The direct force estimate and tensor projection agree.

## Files

[gamma_cubic](gamma_cubic) contains nine static inputs. The manifest covers equilibrium and six signed C1 x displacements at 0.02, 0.04 and 0.06 Å. The analysis separately checks C1 y displacements of ±0.04 Å in `y_plus` and `y_minus`. The predicted even y force on C1 for this pair is $-dh^2/(4\sqrt2)$ to leading order. This pair never enters the x fit. The single-step y estimate can include higher-order terms.

All nine use the primitive Γ-centered 100×100×1 KPOINTS from [forces.json](forces.json). The INCAR comes from [the archived K-cell run](k_cell/xp/INCAR) with only SYSTEM renamed. The original primitive INCAR was unavailable for comparison. The nine local OUTCARs contain the measured forces. POTCAR files are not included.

The fit uses the measured equilibrium forces and extrapolates the three x responses linearly in $h^2$. Add `--weight-h4` for weights $h^4$ on the differentiated responses. By default the weights are equal. Relative residuals above 1% warn and above 10% raise for the step fit, symmetry fit and y prediction. A common scale error can evade all three checks. This pilot measures one of twelve Γ/K coefficients.

```sh
python -m dft.graphene.cubic_gamma
python -m dft.graphene.check_cubic_gamma
python -m dft.graphene.cubic_gamma --prepare /tmp/new_graphene_gamma
python -m dft.graphene.cubic_gamma --fit dft/graphene/gamma_cubic
```

The second command uses synthetic force tables in a temporary copy. The third creates a fresh directory. The fourth needs the real OUTCARs.

## Pilot diagnostics

After equilibrium, run `python -m dft.graphene.cubic_gamma --energy dft/graphene/gamma_cubic`. Compare the final free energy (TOTEN) with the estimated −20.18603 eV per primitive cell. Inspect the settings and carbon dataset if it differs appreciably. Agreement alone cannot establish which dataset was used.

The fit also reports the odd x stiffness at 0.02 Å against the archived 111.19 eV/Å² and compares the y estimate with x at the same 0.04 Å step. A single finite displacement can retain higher-order terms, so inspect both differences when interpreting a holdout warning.
