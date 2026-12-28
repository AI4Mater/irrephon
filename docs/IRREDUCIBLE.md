# Named irreducible derivatives

The program chooses the basis in which it lists the coefficients of a fit. This guide explains how to convert them to named derivatives, such as that of three $E_{2g}$ modes at $\Gamma$, and how to compare these with a published table.

**Before you start.** Read [Choice of coordinates](theory/2-symmetry.md#choice-of-coordinates). The [companion to Fu's paper and thesis](reading-fu.md) explains Fu's notation.

**In short.** You supply the displacement pattern of every partner, or let `little_group_partners` choose them. A comparison with a table needs the same partners, the same combinations of repeated copies and the same normalization. If the partners differ only by a sign or a phase, the magnitudes still agree. Otherwise compare the Cartesian tensors.

## Usage

`SymmetryCoordinates` expresses a tensor of any order in symmetry coordinates that you name, as in Fu's Tables I and III.

```python
from irrephon import SymmetryCoordinates, little_group_partners

partners = little_group_partners(model)          # or a published table
table = SymmetryCoordinates(model, partners)     # an OrderMesh of any order
d = table.values(x)                              # eV/Å^N, ordered as table.derivatives
x = table.coefficients(d)                        # exact inverse
```

**Partners.** `partners` is a dictionary. For each index `q` into `model.points`, `partners[q]` maps the label of an irrep to an array with one partner pattern per row, with $3n_a$ components in the [usual order](conventions.md#order-of-the-entries). Copies of one irrep need different labels. The patterns must be orthonormal and complete, and the little group must transform them among themselves. Otherwise the code raises an error. The uniform translations at $\Gamma$ may be left out.

`little_group_partners` constructs the patterns for any crystal. Their phases, and the combinations of several copies, are arbitrary. Compare such values only between calculations that use the same patterns.

**Derivatives.** The derivative of the energy per primitive cell with respect to the amplitudes of $N$ partners is $D=\sum_i\theta_i d_i$, with known coefficients $\theta_i$ and the named derivatives $d_i$. `table.couplings` contains $\theta_i$ for every combination of irreps. An imaginary derivative has the value $i\,d$ and is marked in `table.derivatives`. `write_table` saves a CSV file. The optional argument `listing` sets the wavevectors and the order of the irreps as in a published table. The code raises an error if two listed derivatives are not independent.

**Normalization.** The smallest nonzero $|\theta|$ is one, over all orderings of the irreps on equivalent legs. This agrees with Fu's Supplementary Table III, including the factor of two in entries with two independent $E$ derivatives. The first independent component has $\theta>0$. Fu does not print the signs of the coefficients. If the values of $|\theta|$ differ by more than a factor of ten, which can happen with arbitrary partners, the first component has $\theta=1$ instead.

## Graphene Tables II and III

[`fu_modes.py`](../dft/graphene/fu_modes.py) contains the partner patterns of Supplementary Table II and all 324 values of Supplementary Table III. The entries form a complete independent set on each of Fu's five meshes, with 1, 12, 21, 121 and 215 derivatives on $1\times1$, $K$, $2\times2$, $3\times3$ and $2K$. Every printed factor $i$ is reproduced.

```sh
python -B -m dft.graphene.compare_table_iii
```

This compares the archived $3\times3$ forces with Fu entry by entry and writes [the rows](../dft/graphene/area_3x3/table_iii.csv).

- The relative difference over 121 signed values is $8.35\%$. Our values are smaller by a common factor of $0.919$, and $2.41\%$ remains after that scaling. We have not identified the origin of the factor.
- Fu's table, converted to Cartesian force constants, predicts our third-order training forces to $8.61\%$ and the holdout to $7.88\%$. Our own fit gives $0.54\%$ and $1.63\%$.
- 21 entries need the opposite sign of the coefficients. They are the nine $(\sqrt3,-1)$ couplings of $E_{2g}$ at $\Gamma\Delta_1\Delta_4$ and the twelve couplings that are antisymmetric under exchange of two legs from one star. Both rules were inferred from this comparison.
- With these two rules, 119 of 121 signs agree. The exceptions are small, $\Delta_5\Delta_0K$ with $A_1\,{}^1\!A_1\,A_2'$ (1.822 against $-3.898\ \mathrm{eV}/\mathrm{Å}^3$) and $\Delta_2\Delta_0\Delta_4$ with $A_1B_1B_1$ ($-0.807$ against $0.789$).

The $2\times2$ mesh is compared with its own bundled forces by `python -B -m dft.graphene.compare_table_iii_2x2`.

- All 21 values agree in sign and differ by $8.07\%$. The common factor is $0.920$, as on the $3\times3$ mesh, and $1.43\%$ remains after that scaling.
- The agreement needs one further convention, inferred from the comparison. For $\Gamma M_aM_a$ with two different $M$ modes, Fu prints twice our derivative. This applies to four entries. The table then reproduces our force constants to $8.92\%$, against $48.57\%$ if these entries are used as printed.
- The six $E_{2g}$ entries of $\Gamma M_aM_a$ with two equal modes need the opposite sign, like the $(\sqrt3,-1)$ couplings above.

The values for the $2K$ mesh are complete but have not been tested with forces yet.

## Tests

```sh
python -m tests.test_irreducible
```

The tests compare every projected component of a random tensor with its expansion in the derivatives. They cover Fu's five graphene meshes, wurtzite and diamond at third order, and diamond and graphene at fourth order.
