"""The programs that irrephon writes inputs for. Each module offers the same functions.

`OUTPUT` names the result file. `prepare` checks the template of the caller,
`write_folder` writes one calculation, `read_response` returns the energy,
forces or force constants of a displaced cell, and `read_strained` the stress
or energy of a strained one.
"""

from pathlib import Path

from . import lammps, qe, vasp

CODES = {"vasp": vasp, "lammps": lammps, "qe": qe}


def get_code(name):
    """Module of a supported program."""
    if name not in CODES:
        raise ValueError(f"unknown code {name!r}, expected one of {', '.join(CODES)}")
    return CODES[name]


def template_text(template):
    """Text of a template given as a path."""
    return None if template is None else Path(template).read_text()
