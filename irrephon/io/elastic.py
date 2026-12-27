"""Static calculations of strained cells for the elastic energy."""

import json
from pathlib import Path

import numpy as np

from ..anharmonic.elastic import deformed_crystal, design_strains, fit_strain_energy
from ..symmetry.structure import Crystal
from .codes import get_code, template_text


def write_elastic_inputs(crystal, directory, order=4, amplitudes=(0.02, 0.04), *, source="stress", symmetric=False,
                         code="vasp", template=None):  # fmt: skip
    """Write one input folder for every strained cell that the elastic energy needs.

    For VASP add INCAR, KPOINTS and POTCAR to every folder. Relax the atoms at
    fixed lattice (ISIF = 2), or keep them fixed for the clamped-ion energy.
    The LAMMPS and Quantum ESPRESSO inputs relax the atoms themselves. Use the
    same cutoff energy and k-point divisions in all cells. The stress needs a
    high cutoff energy, since the plane waves change with the cell.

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
    code, template
        Program and its template, as in `write_order_inputs`.

    Returns
    -------
    list of ndarray
        The strains, in the order of the folders.
    """
    program = get_code(code)
    text = program.prepare(crystal, template_text(template))
    strains = design_strains(crystal, order, amplitudes, source=source, symmetric=symmetric)
    root = Path(directory)
    root.mkdir(parents=True)
    for i, strain in enumerate(strains):
        (root / f"e{i:03d}").mkdir()
        cell = deformed_crystal(crystal, strain)
        program.write_folder(root / f"e{i:03d}", cell, text, primitive=cell, relax=True)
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
        code=code,
    )
    (root / "elastic.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return strains


def read_elastic(directory):
    """Fit the elastic energy to the finished calculations of `write_elastic_inputs`.

    Parameters
    ----------
    directory
        Folder with elastic.json and the results of every strained cell.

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
    program = get_code(data.get("code", "vasp"))
    for i, strain in enumerate(strains):
        folder = root / f"e{i:03d}"
        if not (folder / program.OUTPUT).is_file():
            raise ValueError(f"{folder / program.OUTPUT} is missing")
        values.append(program.read_strained(folder, deformed_crystal(crystal, strain), data["source"]))
    key = "stresses" if data["source"] == "stress" else "energies"
    return fit_strain_energy(crystal, strains, order=data["order"], symmetric=data["symmetric"], **{key: values})
