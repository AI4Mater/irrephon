"""Static calculations of strained cells for the elastic energy."""

import json
from pathlib import Path

import numpy as np

from ..anharmonic.elastic import deformed_crystal, design_strains, fit_strain_energy
from ..symmetry.structure import Crystal
from .vasp import check_converged, check_lattice, read_energy, read_stress


def write_elastic_inputs(crystal, directory, order=4, amplitudes=(0.02, 0.04), *, source="stress", symmetric=False):
    """Write one POSCAR folder for every strained cell that the elastic energy needs.

    Add INCAR, KPOINTS and POTCAR and run VASP in every folder. Relax the
    atoms at fixed lattice (ISIF = 2), or keep them fixed for the clamped-ion
    energy. Use the same cutoff energy and k-point divisions in all cells. The
    stress needs a high cutoff energy, since the plane waves change with the cell.

    Parameters
    ----------
    crystal
        Relaxed primitive cell.
    directory
        New folder. An existing one is refused.
    order
        Highest order of the elastic energy.
    amplitudes
        Positive norms of the strain tensors.
    source
        "stress" or "energy", the result that `read_elastic` will use.
    symmetric
        Only strains that preserve all symmetry.

    Returns
    -------
    list of ndarray
        The strains, in the order of the folders.
    """
    strains = design_strains(crystal, order, amplitudes, source=source, symmetric=symmetric)
    root = Path(directory)
    root.mkdir(parents=True)
    for i, strain in enumerate(strains):
        (root / f"e{i:03d}").mkdir()
        deformed_crystal(crystal, strain).write_poscar(root / f"e{i:03d}/POSCAR")
    data = dict(
        format="elastic-1",
        lattice=crystal.lattice.tolist(),
        species=list(crystal.species),
        frac=crystal.frac.tolist(),
        masses=crystal.masses.tolist(),
        order=int(order),
        source=source,
        symmetric=bool(symmetric),
        strains=[s.tolist() for s in strains],
    )
    (root / "elastic.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return strains


def read_elastic(directory):
    """Fit the elastic energy to the finished calculations of `write_elastic_inputs`.

    Parameters
    ----------
    directory
        Folder with elastic.json and one OUTCAR per strained cell.

    Returns
    -------
    StrainEnergy
        Energy as a polynomial of the strain. Look at its `residual`.
    """
    root = Path(directory)
    data = json.loads((root / "elastic.json").read_text())
    if data["format"] != "elastic-1":
        raise ValueError("expected an elastic-1 folder")
    crystal = Crystal(np.array(data["lattice"]), data["species"], np.array(data["frac"]), np.array(data["masses"]))
    strains, values = np.array(data["strains"]), []
    read = read_stress if data["source"] == "stress" else read_energy
    for i, strain in enumerate(strains):
        path = root / f"e{i:03d}/OUTCAR"
        if not path.is_file():
            raise ValueError(f"{path} is missing")
        check_lattice(path, deformed_crystal(crystal, strain).lattice)
        check_converged(path)
        values.append(read(path.read_text(errors="replace"), path.parent.name))
    key = "stresses" if data["source"] == "stress" else "energies"
    return fit_strain_energy(crystal, strains, order=data["order"], symmetric=data["symmetric"], **{key: values})
