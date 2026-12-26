"""Direct strain derivatives of phonons from force calculations on strained cells.

Each strain amplitude has a compressed and an expanded cell. Every cell carries
a complete harmonic measurement in the `joint_io` layout. Polar crystals also
need Born charges and the dielectric tensor of each strained primitive cell.
"""

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fitting import _OUTCAR_TOLERANCE, _cartesian_mismatch, vasp_site_permutation
from .gruneisen import _shifts, mode_derivatives, relaxed_crystal, strain_tensor, strained_crystal
from .harmonic import HarmonicModel, as_harmonic, same_crystal
from .joint import design_measurements
from .joint_io import fit_joint_manifest, write_joint_manifest
from .nac import NacStrainDerivative, NacStrainPath
from .realspace import check_converged, check_lattice, check_response_loops, read_force_table
from .structure import Crystal
from .symmetry import space_group_operations

_SIGNS = (("minus", -1), ("plus", 1))


def _free_coordinates(crystal):
    """Number of internal displacements allowed by the symmetry of this cell."""
    from .mechanical import mechanical_matrix

    ops = space_group_operations(crystal)
    average = np.mean([mechanical_matrix(crystal, op, np.zeros(3)) for op in ops], axis=0)
    uniform = np.tile(np.eye(3), (crystal.n_atoms, 1)) / np.sqrt(crystal.n_atoms)
    return int(np.rint((np.trace(average) - np.trace(uniform.T @ average @ uniform)).real))


def write_strain_inputs(
    crystal,
    mesh,
    directory,
    steps=(0.01, 0.02),
    *,
    strain=3,
    method="HS-BID",
    maximum_displacement=0.01,
    polar=False,
    internal=None,
):
    """Write harmonic calculations at several strains, for direct differences.

    A new directory receives two harmonic measurements per amplitude, one for
    each sign.

    `strain` is 1, 2 or 3 for log length, area or volume in the first lattice
    directions, or a symmetric Cartesian tensor. `steps` are the amplitudes s
    in exp(s E).
    With `polar=True` each cell gains a `dielectric/POSCAR` for a static
    LEPSILON calculation. Reduced atomic coordinates stay fixed unless
    `internal` gives the Cartesian shift of each atom in Å per unit s, from
    `internal_response` or a measurement. The first-order shift is enough,
    since second-order motion cancels in the central difference. INCAR,
    KPOINTS and POTCAR are left to the caller. Keep the cutoff energy and the
    k-point divisions equal in every strained cell.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    mesh
        Integer supercell matrix of the harmonic mesh.
    directory
        New folder.
    steps
        Positive strain amplitudes.
    strain
        Strain direction.
    method
        Harmonic measurement design.
    maximum_displacement
        Largest atomic displacement in Å.
    polar
        Prepare dielectric calculations.
    internal
        Shifts in Å per unit strain.
    """
    steps = _steps(steps)
    root = Path(directory)
    if root.exists():
        raise FileExistsError(f"{root} exists")
    tensor = strain_tensor(crystal, strain)
    # An axial strain lowers the symmetry and can free more coordinates.
    clamped = strained_crystal(crystal, steps[-1], tensor)
    if internal is not None:
        internal = _shifts(crystal, internal)
        moved = relaxed_crystal(crystal, steps[-1], tensor, internal)
        if len(space_group_operations(moved)) < len(space_group_operations(clamped)):
            raise ValueError("internal shifts break the symmetry of the strained cell")
    free = _free_coordinates(clamped)
    if free and internal is None:
        warnings.warn(
            f"{free} internal coordinates may relax under strain, these inputs give the clamped response",
            stacklevel=2,
        )
    plans = {}
    for i, h in enumerate(steps):
        for name, sign in _SIGNS:
            cell = relaxed_crystal(crystal, sign * h, tensor, internal)
            plans[f"s{i:02d}_{name}"] = design_measurements(cell, mesh, method)
    data = dict(
        format="strain-1",
        lattice=crystal.lattice.tolist(),
        species=list(crystal.species),
        frac=crystal.frac.tolist(),
        masses=crystal.masses.tolist(),
        mesh=np.asarray(mesh).tolist(),
        strain=tensor.tolist(),
        steps=steps.tolist(),
        polar=bool(polar),
    )
    if internal is not None:
        data["internal"] = internal.tolist()
    text = json.dumps(data, indent=2, allow_nan=False)
    root.mkdir(parents=True)
    for label, plan in plans.items():
        write_joint_manifest(plan, root / label, maximum_displacement)
        if polar:
            (root / label / "dielectric").mkdir()
            plan.crystal.write_poscar(root / label / "dielectric/POSCAR")
    (root / "strain.json").write_text(text + "\n")


def _steps(steps):
    h = np.sort(np.array(steps, float).ravel())
    if not len(h) or not np.isfinite(h).all() or h[0] <= 0 or h[-1] > 0.2 or np.any(np.diff(h) < 1e-9):
        raise ValueError("expected distinct positive strain steps, at most 0.2")
    return h


def read_dielectric(path, crystal):
    """Born charges in package layout and atom order, and the ion-clamped dielectric tensor.

    Reads the last tensors of a VASP LEPSILON or LCALCEPS OUTCAR for this primitive cell.
    """
    text = Path(path).read_text(errors="replace")
    order = vasp_site_permutation(crystal.species)
    positions, _ = read_force_table(path, crystal.n_atoms)
    expected = crystal.cartesian[order]
    if positions is None or _cartesian_mismatch(positions, expected, crystal.lattice) > _OUTCAR_TOLERANCE:
        raise ValueError(f"{path} positions missing or from another cell")
    check_lattice(path, crystal.lattice)
    check_converged(path)
    check_response_loops(text, path)
    number = r"\s+[-+0-9.Ee]+"
    dielectric = re.findall(
        r"MACROSCOPIC STATIC DIELECTRIC TENSOR \(including local field effects(?: in DFT)?\)\s*\n\s*-+\s*\n"
        rf"((?:(?:{number}){{3}}\s*\n){{3}})",
        text,
    )
    charges = re.findall(
        r"BORN EFFECTIVE CHARGES \(including local field effects\)[^\n]*\n\s*-+\s*\n"
        rf"((?:\s*ion\s+\d+\s*\n(?:\s*[123](?:{number}){{3}}\s*\n){{3}}){{{crystal.n_atoms}}})",
        text,
    )
    if not dielectric or not charges:
        raise ValueError(f"{path} lacks a dielectric tensor or Born charges with local fields")
    epsilon = np.array(dielectric[-1].split(), float).reshape(3, 3)
    rows = [line.split()[1:] for line in charges[-1].splitlines() if line.strip() and "ion" not in line]
    born = np.empty((crystal.n_atoms, 3, 3))
    born[order] = np.array(rows, float).reshape(-1, 3, 3)
    return born, epsilon


@dataclass
class DirectStrain:
    """Harmonic models at strains ∓steps[i], stored as `models[i] = (minus, plus)`.

    `reference` is the unstrained model. Without it, the zero-strain matrix
    comes from the even part of at least two amplitudes. `internal` holds the
    atomic shifts in Å per unit strain carried by the cells, None if clamped.
    """

    crystal: Crystal
    strain: np.ndarray
    steps: np.ndarray
    models: list
    reference: HarmonicModel | None = None
    internal: np.ndarray | None = None

    def __post_init__(self):
        self.steps = np.array(self.steps, float)
        self.strain = strain_tensor(self.crystal, self.strain)
        if len(self.steps) != len(self.models) or not np.array_equal(self.steps, _steps(self.steps)):
            raise ValueError("expected one pair of models per increasing strain step")
        if self.reference is not None:
            self.reference = as_harmonic(self.crystal, self.reference)
        elif len(self.steps) == 1:
            raise ValueError("one strain step requires a reference model")
        for h, pair in zip(self.steps, self.models, strict=True):
            for model, sign in zip(pair, (-1, 1), strict=True):
                target = relaxed_crystal(self.crystal, sign * h, self.strain, self.internal)
                if not same_crystal(model.crystal, target):
                    raise ValueError("harmonic model does not match its strained cell")
        polar = {m.nac is not None for pair in self.models for m in pair}
        if self.reference is not None:
            polar.add(self.reference.nac is not None)
        if len(polar) != 1:
            raise ValueError("either all or none of the models need a nonanalytic correction")

    def _extrapolate(self, values):
        """Intercept of a line in the squared step."""
        if len(values) == 1:
            return values[0]
        basis = np.column_stack([np.ones(len(values)), (self.steps / self.steps[-1]) ** 2])
        return np.tensordot(np.linalg.pinv(basis)[0], values, axes=1)

    def _matrices(self, q, q_direction):
        return np.array([[m.dynamical(q, q_direction) for m in pair] for pair in self.models])

    def step_derivatives(self, q, *, q_direction=None):
        """Central difference dD/ds for each amplitude, for inspecting the error tail."""
        d = self._matrices(q, q_direction)
        return (d[:, 1] - d[:, 0]) / (2 * self.steps[:, None, None])

    def derivative(self, q, *, q_direction=None):
        """Mass-weighted dD/ds at fixed reduced q, extrapolated to zero strain."""
        return self._extrapolate(self.step_derivatives(q, q_direction=q_direction))

    def dynamical(self, q, *, q_direction=None):
        """Mass-weighted zero-strain dynamical matrix, from the reference or by extrapolation."""
        if self.reference is not None:
            return self.reference.dynamical(q, q_direction)
        return self._extrapolate(self._matrices(q, q_direction).mean(axis=1))

    def modes(self, q, *, q_direction=None, **tolerances):
        """Frequencies, eigenvalue slopes and Grüneisen parameters, as `StrainResponse.modes`."""
        return mode_derivatives(
            self.dynamical(q, q_direction=q_direction),
            self.derivative(q, q_direction=q_direction),
            **tolerances,
        )

    def nac_strain(self, index=0):
        """Dipole strain derivative of one amplitude, for `StrainResponse`.

        This is a plain central difference with an O(s²) error, not the
        extrapolation of `derivative`. The default is the smallest step.
        """
        minus, plus = self.models[index]
        if minus.nac is None:
            raise ValueError("these strain models have no nonanalytic correction")
        return NacStrainDerivative(minus.nac, plus.nac, self.steps[index])

    def nac_path(self):
        """Dipole tensors of every amplitude, for `HigherStrainResponse`."""
        if self.models[0][0].nac is None:
            raise ValueError("these strain models have no nonanalytic correction")
        signed = [(sign * h, m.nac) for h, pair in zip(self.steps, self.models) for sign, m in zip((-1, 1), pair)]
        return NacStrainPath([nac for _, nac in signed], [s for s, _ in signed])


def read_strain(directory, *, reference=None, residual_warn=0.01, residual_raise=0.10):
    """Read the calculations of `write_strain_inputs` and fit every strained cell.

    Residual limits are those of `fit_joint_manifest`. Polar tensors are
    projected onto the symmetry of their strained cell.

    Parameters
    ----------
    directory
        Folder from `write_strain_inputs` with finished calculations.
    reference
        Unstrained `HarmonicModel`.
    residual_warn, residual_raise
        Relative residual limits. None disables a limit.

    Returns
    -------
    DirectStrain
        Harmonic models of all strained cells.
    """
    root = Path(directory)
    data = json.loads((root / "strain.json").read_text())
    if data["format"] != "strain-1":
        raise ValueError("unsupported strain manifest format")
    crystal = Crystal(np.array(data["lattice"]), data["species"], np.array(data["frac"]), np.array(data["masses"]))
    mesh = np.array(data["mesh"])
    internal = data.get("internal")
    models = []
    for i, h in enumerate(data["steps"]):
        pair = []
        for name, sign in _SIGNS:
            folder = root / f"s{i:02d}_{name}"
            target = relaxed_crystal(crystal, sign * h, data["strain"], internal)
            plan, fit = fit_joint_manifest(folder, residual_warn=residual_warn, residual_raise=residual_raise)
            if not same_crystal(plan.crystal, target) or not np.array_equal(plan.mesh, mesh):
                raise ValueError(f"{folder} manifest does not match its strained cell")
            for j, probe in enumerate(plan.probes):
                for side in ("plus", "minus"):
                    check_lattice(folder / f"p{j:03d}_{side}/OUTCAR", target.lattice @ probe.supercell)
            pairs = plan.pairs(fit)
            if data["polar"]:
                born, dielectric = read_dielectric(folder / "dielectric/OUTCAR", target)
                pair.append(
                    HarmonicModel.from_full(target, pairs, mesh, born, dielectric, symmetrize_tensors=True)
                )
            else:
                pair.append(HarmonicModel(target, pairs))
        models.append(tuple(pair))
    return DirectStrain(crystal, data["strain"], np.array(data["steps"]), models, reference, internal)
