"""Prepare or analyze cubic ZrO2 measurements for Fu et al., Appendix B."""
import argparse
from pathlib import Path

import numpy as np

from irrephon.joint import design_measurements
from irrephon.joint_io import fit_joint_manifest, read_joint_responses, write_joint_manifest
from irrephon.nac import prepare_tensors
from irrephon.fitting import supercell_force_function
from benchmarks.reproduce_prb import fluorite
from irrephon.spectra import phonon_spectrum
from irrephon.structure import Crystal


def zirconia():
    unit = fluorite()
    return Crystal(5.0303 * unit.lattice, unit.species, unit.frac, np.array([91.224, 15.9994, 15.9994]))


def prepare(directory, method="HS-BID"):
    crystal = zirconia()
    mesh = 2 * np.ones((3, 3), dtype=int) - 4 * np.eye(3, dtype=int)
    plan = design_measurements(crystal, mesh, method)
    write_joint_manifest(plan, directory)
    crystal.write_poscar(Path(directory) / "POSCAR")
    print(f"{method} rank {plan.rank} condition {plan.condition:.4g}, {2 * len(plan.probes)} displacements")


def compare(plan, fit, tensors=None):
    """Compare mass-weighted eigenvalues using the same fitted IFCs in phonopy."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from phonopy.harmonic.dynamical_matrix import DynamicalMatrix, DynamicalMatrixGL
    from phonopy.physical_units import get_physical_units

    crystal = plan.crystal
    atoms = PhonopyAtoms(symbols=crystal.species, cell=crystal.lattice.T,
                         scaled_positions=crystal.frac, masses=crystal.masses)
    ph = Phonopy(atoms, supercell_matrix=plan.mesh, primitive_matrix="P")
    pairs = plan.pairs(fit)
    # Compact FC rows are primitive atoms, columns are phonopy supercell sites.
    fc = np.zeros((crystal.n_atoms, len(ph.supercell), 3, 3))
    for pair in pairs:
        site = np.linalg.solve(plan.mesh, crystal.frac[pair.kappa_prime] + pair.cell)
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
        options = dict(born=params["born"], dielectric=params["dielectric"], supercell=plan.mesh,
                       q_direction=direction, nac_factor=params["factor"])
    points = list(plan.points) + [np.array([.13, -.07, .04])]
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
    other, responses, ratios = read_joint_responses(directory)
    a, b = plan.crystal, other.crystal
    if (plan.method != "HS-BID" or other.method != "SS-BID" or not responses
            or not np.array_equal(plan.mesh, other.mesh) or a.species != b.species
            or not np.allclose(a.lattice, b.lattice, rtol=0, atol=1e-9)
            or not np.allclose(a.frac, b.frac, rtol=0, atol=1e-9)):
        raise ValueError("expected matching HS-BID and SS-BID measurements")
    pairs = plan.pairs(fit)
    errors = []
    for i, (probe, response) in enumerate(zip(other.probes, responses, strict=True)):
        if not np.array_equal(probe.supercell, plan.mesh):
            raise ValueError("SS-BID holdout must use the full mesh cell")
        force = supercell_force_function(a, pairs, probe.supercell)
        prediction = force(probe.pattern)
        scale = np.linalg.norm(response)
        if scale <= 1e-8:
            raise ValueError("no measurable holdout response")
        error = np.linalg.norm(prediction - response) / scale
        print(f"SS-BID p{i:03d} relative prediction error {error:.6g}, pair ratio {ratios[i]}")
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
        plan, fit = fit_joint_manifest(args.folder)
        print("rank", plan.rank, "condition", plan.condition, "relative residual", fit.relative_residual)
        for i, (residual, ratio) in enumerate(zip(fit.pattern_residuals, fit.pair_ratios, strict=True)):
            print(f"p{i:03d} relative residual {residual}, pair ratio {ratio}")
        if args.holdout:
            predict_holdout(plan, fit, args.holdout)
        compare(plan, fit)
        if args.tensors:
            with np.load(args.tensors) as tensors:
                compare(plan, fit, tensors)


if __name__ == "__main__":
    main()
