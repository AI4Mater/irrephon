"""Prepare or analyze cubic ZrO2 measurements for Fu et al., Appendix B."""
import argparse
import json
from pathlib import Path

import numpy as np

from irrephon.harmonic.interpolate import irreducible_mesh
from irrephon.harmonic.nac import prepare_tensors
from irrephon.derivatives.order import OrderMesh
from irrephon.derivatives.design import design_order
from irrephon.io.order import fit_order_manifest, read_order_plan, write_order_inputs
from benchmarks.reproduce_prb import fluorite
from dft.joint_archive import read_archive
from irrephon.harmonic.spectra import phonon_spectrum
from irrephon.symmetry.structure import Crystal


def zirconia():
    unit = fluorite()
    return Crystal(5.0303 * unit.lattice, unit.species, unit.frac, np.array([91.224, 15.9994, 15.9994]))


def prepare(directory, method="HS-BID"):
    crystal = zirconia()
    mesh = 2 * np.ones((3, 3), dtype=int) - 4 * np.eye(3, dtype=int)
    # HS-BID-alone gives every supercell its own full set of patterns.
    base = method.removesuffix("-alone")
    plan = design_order(OrderMesh(crystal, mesh, 2), base, overbundle=base == method if base == "HS-BID" else None)
    write_order_inputs(plan, directory, (0.01,), holdout_seed=None)
    crystal.write_poscar(Path(directory) / "POSCAR")
    print(f"{method} rank {plan.rank} condition {plan.condition:.4g}, {2 * plan.pattern_count} displacements")


def load(directory):
    """Plan and fit of an archived or a new calculation, with the pair ratios of an archived one."""
    data = json.loads((Path(directory) / "manifest.json").read_text())
    if data["format"] == "joint-1":
        archive = read_archive(directory)
        return archive.plan, archive.fit(), archive.labels, archive.ratios
    plan = read_order_plan(directory)
    result = fit_order_manifest(plan, directory, data["steps"], holdout_seed=data["holdout_seed"], select=False)
    return plan, result.fit, [f"p{i:03d}" for i in range(plan.pattern_count)], {}


def compare(model, pairs, tensors=None):
    """Compare mass-weighted eigenvalues using the same fitted IFCs in phonopy."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from phonopy.harmonic.dynamical_matrix import DynamicalMatrix, DynamicalMatrixGL
    from phonopy.physical_units import get_physical_units

    crystal = model.crystal
    atoms = PhonopyAtoms(symbols=crystal.species, cell=crystal.lattice.T,
                         scaled_positions=crystal.frac, masses=crystal.masses)
    ph = Phonopy(atoms, supercell_matrix=model.mesh, primitive_matrix="P")
    # Compact FC rows are primitive atoms, columns are phonopy supercell sites.
    fc = np.zeros((crystal.n_atoms, len(ph.supercell), 3, 3))
    for pair in pairs:
        site = np.linalg.solve(model.mesh, crystal.frac[pair.kappa_prime] + pair.cell)
        offset = ph.supercell.scaled_positions - site
        matches = np.flatnonzero(np.max(abs(offset - np.rint(offset)), axis=1) < 1e-8)
        if len(matches) != 1:
            raise ValueError("ambiguous phonopy site")
        fc[pair.kappa, matches[0]] += pair.phi

    options = {}
    direction = None
    if tensors is None:
        reference = DynamicalMatrix(ph.supercell, ph.primitive, fc)
    else:
        units = get_physical_units()
        born, dielectric, change = prepare_tensors(
            crystal, tensors["born"], tensors["dielectric"], symmetrize_tensors=True)
        print("Input net Born charge (e)", change["charge"])
        print("Maximum component changes, Born (e)", change["born"], "dielectric", change["dielectric"])
        params = dict(born=born, dielectric=dielectric, factor=units.Hartree * units.Bohr)
        reference = DynamicalMatrixGL(ph.supercell, ph.primitive, fc, nac_params=params, with_full_terms=False)
        direction = np.array([1., 0., 0.])
        options = dict(born=params["born"], dielectric=params["dielectric"], supercell=model.mesh,
                       q_direction=direction, nac_factor=params["factor"])
    points = irreducible_mesh(crystal, model.points) + [np.array([.13, -.07, .04])]
    results = phonon_spectrum(crystal, pairs, points, **options)
    errors = []
    for result in results:
        if direction is not None and np.all(result.q == 0):
            reference.run(result.q, q_direction=direction)
        else:
            reference.run(result.q)
        difference = np.linalg.eigvalsh(result.dynamical) - np.linalg.eigvalsh(reference.dynamical_matrix)
        errors.append(float(np.max(abs(difference))))
        print(result.q, "THz", np.round(np.sort(result.frequencies), 6))
    print("max eigenvalue difference (eV/Å²/amu)", max(errors))
    return max(errors)


def predict_holdout(plan, fit, directory):
    """Test HS-BID on independently measured SS-BID central differences without refitting."""
    other = read_archive(directory)
    a, b = plan.model.crystal, other.plan.model.crystal
    if (plan.method != "HS-BID" or other.plan.method != "SS-BID"
            or not np.array_equal(plan.model.mesh, other.plan.model.mesh) or a.species != b.species
            or not np.allclose(a.lattice, b.lattice, rtol=0, atol=1e-9)
            or not np.allclose(a.frac, b.frac, rtol=0, atol=1e-9)):
        raise ValueError("expected matching HS-BID and SS-BID measurements")
    if any(not np.array_equal(m.cell.cell, plan.model.mesh) for m in other.plan.measurements):
        raise ValueError("SS-BID holdout must use the full mesh cell")
    shape = (len(other.labels), -1)
    responses = other.response.reshape(shape)
    predictions = (other.plan.matrix @ fit.coefficients).reshape(shape)
    errors = []
    for label, response, prediction in zip(other.labels, responses, predictions, strict=True):
        scale = np.linalg.norm(response)
        if scale <= 1e-8:
            raise ValueError("no measurable holdout response")
        error = np.linalg.norm(prediction - response) / scale
        print(f"SS-BID {label} relative prediction error {error:.6g}, pair ratio {other.ratios[label]}")
        errors.append(error)
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare_cmd = commands.add_parser("prepare")
    prepare_cmd.add_argument("folder", type=Path)
    prepare_cmd.add_argument("--method", choices=["HS-BID", "HS-BID-alone", "SS-BID", "HS-LID"], default="HS-BID")
    fit_cmd = commands.add_parser("fit")
    fit_cmd.add_argument("folder", type=Path)
    fit_cmd.add_argument("--tensors", type=Path)
    fit_cmd.add_argument("--holdout", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.folder, args.method)
    else:
        plan, fit, labels, ratios = load(args.folder)
        print("rank", plan.rank, "condition", plan.condition, "relative residual", fit.relative_residual)
        for label, residual in zip(labels, fit.pattern_residuals, strict=True):
            print(f"{label} relative residual {residual}, pair ratio {ratios.get(label)}")
        if args.holdout:
            predict_holdout(plan, fit, args.holdout)
        pairs = plan.model.pairs(fit.coefficients)
        compare(plan.model, pairs)
        if args.tensors:
            with np.load(args.tensors) as tensors:
                compare(plan.model, pairs, tensors)


if __name__ == "__main__":
    main()
