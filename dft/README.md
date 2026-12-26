# DFT reference data

VASP inputs, extracted results and the scripts that compare them with Fu et al.

| Folder | Content |
|---|---|
| [graphene](graphene) | Cubic derivatives, [area strain on the 3×3 mesh](graphene/AREA_3X3.md), [cubic terms at Γ](graphene/CUBIC.md) and [at K](graphene/CUBIC_K.md), and a [quartic pilot at Γ](graphene/QUARTIC_GAMMA.md) |
| [zirconia](zirconia/README.md) | Harmonic derivatives and dispersion of the cubic phase, and [cubic designs](zirconia/CUBIC.md) |
| [silicon](silicon) | Comparison of a small harmonic calculation with phonopy |
| [thesis](thesis) | VASP inputs for the materials of the dissertation and for the larger graphene sets |

Run scripts from the repository root, for example `python -m dft.zirconia.table_iii`. Plots need matplotlib.

Raw `OUTCAR`, `OSZICAR` and `vasprun.xml` files are not in the repository. The `FORCES_*` files of silicon and the dielectric `OUTCAR_excerpt` of zirconia hold the results of such files without their POTCAR headers, made with `python -m dft.outcar_excerpt`. To rerun the fits, download them (10 MB) and extract them in the repository root:

```bash
curl -LO https://github.com/ai4mater/irrephon/releases/download/v0.1.0/dft-raw-output.tar.xz
tar -xJf dft-raw-output.tar.xz
```

Pseudopotentials are licensed by VASP and are not included.
