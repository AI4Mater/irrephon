"""Checks for the little-group phonon reduction.

Diamond (Fd-3m) is nonsymmorphic. At X every branch is doubly degenerate, and
a little-group matrix that drops the fractional translation does not leave
the dynamical matrix invariant. Cubic perovskite (Pm-3m) is symmorphic: at
Γ the fifteen branches form five triplets.
"""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from irrephon.dynamical import central_force_model, dynamical_matrix, eigenvalues_to_thz, force_constant_matrix, little_group_matrices
from irrephon.mechanical import mechanical_matrix
from irrephon.realspace import outcar_header
from irrephon.spectra import phonon_spectrum, symmetry_report
from irrephon.structure import Crystal, diamond, perovskite
from irrephon.supercell import minimum_supercell
from irrephon.symmetry import factor_system, little_group, space_group_operations


needs_phonopy = unittest.skipUnless(importlib.util.find_spec("phonopy"), "needs phonopy")


def _diamond_bond() -> float:
    crystal = diamond()
    return float(np.linalg.norm(crystal.cartesian[1] - crystal.cartesian[0]))


def test_diamond_x_degeneracy():
    crystal = diamond()
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=10.0)
    # Primitive-cell X: (0, 1/2, 1/2) in reciprocal-lattice units.
    q = np.array([0.0, 0.5, 0.5])
    result = phonon_spectrum(crystal, pairs, [q])[0]
    freqs = result.frequencies.reshape(3, 2)
    assert np.allclose(freqs[:, 0], freqs[:, 1], atol=1e-6), result.frequencies
    assert all(b.dimension == 2 for b in result.blocks), [(b.label, b.dimension, b.multiplicity) for b in result.blocks]
    assert sum(b.dimension * b.multiplicity for b in result.blocks) == 6


def test_nonsymmorphic_phase_is_required():
    crystal = diamond()
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=10.0)
    q = np.array([0.0, 0.5, 0.5])
    dynamical = dynamical_matrix(crystal, pairs, q)
    ops, matrices = little_group_matrices(crystal, q)
    nonsymmorphic = [op for op in ops if np.max(np.abs(op.translation)) > 1e-8]
    assert nonsymmorphic, "diamond little group at X must contain fractional translations"
    for op, matrix in zip(ops, matrices):
        folded = matrix @ dynamical @ matrix.conj().T
        assert np.allclose(folded, dynamical, atol=1e-6), op.translation
    # v is a global phase, so dropping only v leaves Γ D Γ† invariant.
    # Dropping the atom-dependent cell phase −L does not.
    op = nonsymmorphic[0]
    cell_only = mechanical_matrix(crystal, op, q, translation_phase="cell")
    assert np.allclose(cell_only @ dynamical @ cell_only.conj().T, dynamical, atol=1e-6)
    bare = mechanical_matrix(crystal, op, q, translation_phase=False)
    assert not np.allclose(bare @ dynamical @ bare.conj().T, dynamical, atol=1e-4)


def test_perovskite_gamma_triplets():
    crystal = perovskite()
    # Pb–I bond is a/2.
    pairs = central_force_model(crystal, bond=crystal.lattice[0, 0] / np.sqrt(2), stiffness=5.0, cutoff_pad=0.05)
    q = np.zeros(3)
    result = phonon_spectrum(crystal, pairs, [q])[0]
    assert all(b.dimension == 3 for b in result.blocks)
    assert sum(b.dimension * b.multiplicity for b in result.blocks) == 15
    # Three acoustic branches at zero, each triplet degenerate.
    chunks = result.frequencies.reshape(-1, 3)
    for triplet in chunks:
        assert np.allclose(triplet, triplet[0], atol=1e-6), result.frequencies
    assert any(abs(triplet[0]) < 1e-4 for triplet in chunks), result.frequencies


def test_minimum_supercell_at_x():
    cell = minimum_supercell(np.array([0.0, 0.5, 0.5]))
    assert abs(int(round(np.linalg.det(cell)))) == 2
    assert np.allclose(cell.T @ np.array([0.0, 0.5, 0.5]), np.rint(cell.T @ np.array([0.0, 0.5, 0.5])))
    gamma = minimum_supercell(np.zeros(3))
    assert abs(int(round(np.linalg.det(gamma)))) == 1


def test_thz_matches_phonopy_factor():
    # Simple cubic, a = 2 Å, m = 10 amu, one nearest-neighbor spring k = 10 eV/Å².
    # At q = (1/2, 0, 0) the longitudinal eigenvalue is 4k/m = 4.
    frequency = float(eigenvalues_to_thz(np.array([4.0]))[0])
    assert abs(frequency - 31.266604) < 1e-4, frequency


def test_graphene_lattice_convention():
    from benchmarks.reproduce_prb import graphene

    crystal = graphene()
    q = np.zeros(3)
    _ops, matrices = little_group_matrices(crystal, q)
    eye = np.eye(matrices[0].shape[0])
    assert max(np.linalg.norm(m @ m.conj().T - eye) for m in matrices) < 1e-8
    blocks = phonon_spectrum(crystal, central_force_model(crystal, bond=1.42, stiffness=10.0, cutoff_pad=0.05), [q])[0].blocks
    assert sorted(b.dimension for b in blocks) == [1, 1, 2, 2]


def test_modes_match_full_diagonalization():
    crystal = diamond()
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=10.0)
    q = np.array([0.0, 0.5, 0.5])
    result = phonon_spectrum(crystal, pairs, [q])[0]
    raw = np.sort(np.linalg.eigvalsh(result.dynamical).real)
    back = np.sign(result.frequencies) * result.frequencies**2 / (15.633302**2)
    assert np.allclose(np.sort(back), raw, atol=1e-8)


def test_minimum_supercell_is_primitive():
    q = np.array([0.5, 0.25, 0.75])
    cell = minimum_supercell(q)
    assert abs(int(round(np.linalg.det(cell)))) == 4
    assert np.allclose(cell.T @ q, np.rint(cell.T @ q))
    other = np.array([2.0 / 3.0, 1.0 / 3.0, 0.5])
    cell = minimum_supercell(other)
    assert abs(int(round(np.linalg.det(cell)))) == 6


def test_factor_system_matches_mechanical_representation():
    crystal = diamond()
    q = np.array([0.0, 0.5, 0.5])
    ops = little_group(space_group_operations(crystal), q)
    alpha = factor_system(ops, q)
    matrices = [mechanical_matrix(crystal, op, q) for op in ops]
    from irrephon.symmetry import _key

    index = {_key(op): i for i, op in enumerate(ops)}
    worst = 0.0
    for i, gi in enumerate(ops):
        for j, gj in enumerate(ops):
            product, _lattice = gi @ gj
            k = index[_key(product)]
            worst = max(worst, np.linalg.norm(matrices[i] @ matrices[j] - alpha[i, j] * matrices[k]))
    assert worst < 1e-6, worst


def test_complex_blocks_are_not_counted_as_real():
    # Zincblende. Along Λ no space-group element sends q to −q, so the
    # quadratic blocks are complex Hermitian: two copies of a 1-d irrep and
    # two of a 2-d irrep contribute 4 + 4 = 8 real parameters, not 6.
    lattice = 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    crystal = Crystal(lattice, ["Ga", "As"], np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]), np.array([69.7, 74.9]))
    report = symmetry_report(crystal, np.array([0.2, 0.2, 0.2]))
    assert report["n_irreducible_derivatives"] == 8, report
    report = symmetry_report(crystal, np.array([0.0, 0.25, 0.25]))
    assert report["n_irreducible_derivatives"] == 7, report


def test_nonsymmorphic_time_reversal_count():
    # Diamond Δ is not a time-reversal invariant point. The conjugator phase
    # has to be evaluated at −q; the wrong sign reports 2 instead of 5.
    report = symmetry_report(diamond(), np.array([0.0, 0.25, 0.25]))
    assert report["n_irreducible_derivatives"] == 5, report
    report = symmetry_report(diamond(), np.array([0.1, 0.2, 0.3]))
    assert report["n_irreducible_derivatives"] == 12, report


def test_acoustic_translations_are_not_derivatives():
    lattice = 2.0 * np.eye(3)
    crystal = Crystal(lattice, ["X"], np.zeros((1, 3)), np.array([10.0]))
    assert symmetry_report(crystal, np.zeros(3))["n_irreducible_derivatives"] == 0


def test_derivatives_do_not_depend_on_mass():
    lattice = 2.0 * np.eye(3)
    light = Crystal(lattice, ["X"], np.zeros((1, 3)), np.array([1.0]))
    heavy = Crystal(lattice, ["X"], np.zeros((1, 3)), np.array([4.0]))
    q = np.array([0.5, 0.5, 0.5])
    pairs_l = central_force_model(light, bond=2.0, stiffness=1.0, cutoff_pad=0.01)
    pairs_h = central_force_model(heavy, bond=2.0, stiffness=1.0, cutoff_pad=0.01)
    from irrephon.dynamical import force_constant_matrix

    phi_l = force_constant_matrix(light, pairs_l, q)
    phi_h = force_constant_matrix(heavy, pairs_h, q)
    assert np.allclose(phi_l, phi_h)
    assert abs(phi_l[0, 0] - 4.0) < 1e-8


def test_isotope_does_not_open_an_acoustic_gap():
    crystal = diamond()
    crystal.masses = crystal.masses.copy()
    crystal.masses[1] = 13.0
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=10.0)
    freqs = phonon_spectrum(crystal, pairs, [np.zeros(3)])[0].frequencies
    assert abs(freqs[0]) < 1e-4, freqs[:3]


def test_neighbor_search_follows_the_cartesian_cutoff():
    cubic = Crystal(np.eye(3), ["X"], np.zeros((1, 3)), np.array([1.0]))
    skewed = Crystal(np.array([[1.0, 3.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), ["X"], np.zeros((1, 3)), np.array([1.0]))
    # Lattice vectors are columns. The second basis is unimodularly equivalent,
    # so the Cartesian nearest neighbours are the same six.
    left = central_force_model(cubic, bond=1.0, stiffness=1.0, cutoff_pad=0.01)
    right = central_force_model(skewed, bond=1.0, stiffness=1.0, cutoff_pad=0.01)
    assert sum(not (p.kappa == p.kappa_prime and np.allclose(p.cell, 0)) for p in left) == 6
    assert sum(not (p.kappa == p.kappa_prime and np.allclose(p.cell, 0)) for p in right) == 6


def test_low_symmetry_gamma_count():
    # P1 has one operation. After removing three translations the optical
    # Hessian is an unconstrained real symmetric matrix. A reduced SVD of a
    # wide constraint reports 0.
    two = Crystal(
        [[3.0, 0.3, 0.2], [0.0, 3.5, 0.4], [0.0, 0.0, 4.0]],
        ["C", "Si"],
        [[0.0, 0.0, 0.0], [0.37, 0.51, 0.63]],
        [12.011, 28.085],
    )
    three = Crystal(
        [[3.0, 0.2, 0.4], [0.0, 4.0, 0.15], [0.0, 0.0, 5.0]],
        ["C", "Si", "O"],
        [[0.0, 0.0, 0.0], [0.1, 0.23, 0.35], [0.4, 0.12, 0.31]],
        [12.011, 28.085, 15.999],
    )
    assert symmetry_report(two, np.zeros(3))["n_irreducible_derivatives"] == 6
    assert symmetry_report(three, np.zeros(3))["n_irreducible_derivatives"] == 21


def test_gamma_derivatives_exclude_acoustic_modes():
    from benchmarks.reproduce_prb import fluorite

    crystal = fluorite()
    bond = float(np.linalg.norm(crystal.cartesian[1] - crystal.cartesian[0]))
    pairs = central_force_model(crystal, bond=bond, stiffness=1.0, cutoff_pad=0.05)
    result = phonon_spectrum(crystal, pairs, [np.zeros(3)])[0]
    # Fluorite at Γ is 2 T1u ⊕ T2g. Dropping the acoustic T1u leaves two
    # 1×1 optical blocks, not the 2×2 block that still contains the zero mode.
    assert [block.matrix.shape for block in result.derivatives] == [(1, 1), (1, 1)]
    assert [block.label for block in result.derivatives] == [block.label for block in result.blocks]
    by_label = {block.label: block.matrix[0, 0].real for block in result.derivatives}
    doubled = next(block.label for block in result.blocks if block.multiplicity == 2)
    singlet = next(block.label for block in result.blocks if block.multiplicity == 1)
    assert abs(by_label[doubled] - 4.0) < 1e-6
    assert abs(by_label[singlet] - 4.0 / 3.0) < 1e-6
    assert symmetry_report(crystal, np.zeros(3))["n_irreducible_derivatives"] == 2
    values = np.concatenate([np.linalg.eigvalsh(block.matrix).real for block in result.derivatives])
    assert np.min(np.abs(values)) > 1e-6
    phi = force_constant_matrix(crystal, pairs, np.zeros(3))
    assert np.linalg.norm(phi - _rebuild_phi(result.derivatives, phi.shape[0])) < 1e-8


def test_derivative_basis_rebuilds_phi_away_from_gamma():
    # At X every diamond irrep is two-dimensional. A basis that keeps only
    # the first partner of each copy misses half of Φ.
    crystal = diamond()
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0)
    q = np.array([0.0, 0.5, 0.5])
    result = phonon_spectrum(crystal, pairs, [q])[0]
    for deriv, block in zip(result.derivatives, result.blocks):
        assert deriv.basis.shape[1] == deriv.multiplicity * block.dimension
        assert block.dimension == 2
    phi = force_constant_matrix(crystal, pairs, q)
    residual = np.linalg.norm(phi - _rebuild_phi(result.derivatives, phi.shape[0]))
    assert residual < 1e-8, residual


def _rebuild_phi(derivatives, dimension: int) -> np.ndarray:
    """Assemble Φ from multiplicity blocks repeated across aligned partners."""
    rebuilt = np.zeros((dimension, dimension), dtype=complex)
    for deriv in derivatives:
        width = deriv.basis.shape[1]
        multiplicity = deriv.multiplicity
        irrep_dimension = width // multiplicity
        embedded = np.zeros((width, width), dtype=complex)
        for partner in range(irrep_dimension):
            index = [copy * irrep_dimension + partner for copy in range(multiplicity)]
            embedded[np.ix_(index, index)] = deriv.matrix
        rebuilt += deriv.basis @ embedded @ deriv.basis.conj().T
    return rebuilt


def test_poscar_scale_applies_to_cartesian_positions(tmp_path=None):
    import os
    import tempfile

    text = """scale
2.0
1 0 0
0 1 0
0 0 1
C
1
Cartesian
0.25 0.25 0.25
"""
    negative = """volume
-8.0
1 0 0
0 1 0
0 0 1
C
1
Cartesian
0.25 0.25 0.25
"""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "POSCAR")
        with open(path, "w") as handle:
            handle.write(text)
        crystal = Crystal.from_poscar(path)
        assert np.allclose(crystal.frac[0], 0.25)
        assert abs(np.linalg.det(crystal.lattice) - 8.0) < 1e-8
        with open(path, "w") as handle:
            handle.write(negative)
        crystal = Crystal.from_poscar(path)
        assert abs(abs(np.linalg.det(crystal.lattice)) - 8.0) < 1e-8
        assert np.allclose(crystal.frac[0], 0.25)
        anisotropic = """ortho
2 3 4
1 0 0
0 1 0
0 0 1
C
1
Cartesian
0.25 0.25 0.25
"""
        with open(path, "w") as handle:
            handle.write(anisotropic)
        crystal = Crystal.from_poscar(path)
        assert np.allclose(np.linalg.norm(crystal.lattice, axis=0), [2.0, 3.0, 4.0])
        assert abs(abs(np.linalg.det(crystal.lattice)) - 24.0) < 1e-8
        assert np.allclose(crystal.frac[0], 0.25)


def test_noisy_coordinates_use_the_cartesian_tolerance():
    # A negative shift folds an atom through the cell boundary. The periodic
    # distance is ~1e-4 Å; a non-periodic comparison sees almost a full cell.
    for atom, sign in ((0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)):
        crystal = diamond()
        crystal.frac = crystal.frac.copy()
        crystal.frac[atom, 0] += sign * 1e-4
        ops = space_group_operations(crystal, symprec=0.01)
        assert len(ops) == 48, (atom, sign, len(ops))


def test_perturbed_nonsymmorphic_phase_still_reduces():
    crystal = diamond()
    crystal.frac = crystal.frac.copy()
    crystal.frac[1, 0] += 1e-4
    for q in (np.array([0.5, 0.5, 0.0]), np.array([1.0, 0.5, 0.5]), np.array([0.0, 0.5, 0.5])):
        report = symmetry_report(crystal, q, symprec=0.01)
        dimensions = sorted(dim for _label, dim, _mult in report["irreps"])
        assert dimensions == [2, 2, 2], (q, report["irreps"])
        ops = little_group(space_group_operations(crystal, symprec=0.01), q)
        matrices = [mechanical_matrix(crystal, op, q, symprec=0.01) for op in ops]
        alpha = factor_system(ops, q)
        worst = 0.0
        for i, gi in enumerate(ops):
            for j, gj in enumerate(ops):
                product, _lattice = gi @ gj
                k = next(n for n, op in enumerate(ops) if np.array_equal(op.rotation, product.rotation) and np.allclose(op.translation, product.translation))
                residual = matrices[i] @ matrices[j] - alpha[i, j] * matrices[k]
                worst = max(worst, np.linalg.norm(residual))
        assert worst < 1e-8, (q, worst)


def test_irrational_q_still_has_a_little_group():
    report = symmetry_report(diamond(), np.array([np.sqrt(2) / 10, 0.0, 0.0]))
    assert report["minimum_supercell"] is None
    assert report["n_irreducible_derivatives"] == len(report["derivative_basis"])
    assert report["n_irreducible_derivatives"] > 0


def test_derivative_basis_matches_the_count():
    cases = [
        (diamond(), np.array([0.0, 0.25, 0.25]), 5),
        (diamond(), np.zeros(3), 1),
    ]
    for crystal, q, expected in cases:
        report = symmetry_report(crystal, q)
        assert report["n_irreducible_derivatives"] == expected
        assert len(report["derivative_basis"]) == expected


def test_projecting_the_acoustic_sum_rule_removes_the_gap():
    lattice = 2.0 * np.eye(3)
    crystal = Crystal(lattice, ["X"], np.zeros((1, 3)), np.array([1.0]))
    pairs = central_force_model(crystal, bond=2.0, stiffness=1.0, cutoff_pad=0.01)
    # A spurious on-site term leaves a finite acoustic frequency while the
    # derivative count, which already drops translations, stays zero.
    pairs.append(type(pairs[0])(0, 0, np.zeros(3), 1e-4 * np.eye(3)))
    kept = phonon_spectrum(crystal, pairs, [np.zeros(3)], asr="keep")[0]
    assert abs(kept.frequencies[0]) > 1e-3
    projected = phonon_spectrum(crystal, pairs, [np.zeros(3)], asr="project")[0]
    assert abs(projected.frequencies[0]) < 1e-8
    try:
        phonon_spectrum(crystal, pairs, [np.zeros(3)], asr="strict")
    except ValueError:
        return
    raise AssertionError("strict acoustic sum rule accepted a broken force constant")


def test_time_reversal_quartet_at_the_zone_corner():
    # P2_12_12_1 at R. The unitary little-group irreps are two-dimensional and
    # complex; time reversal makes each frequency four-fold degenerate.
    crystal = _p212121()
    bond = float(np.min([np.linalg.norm(crystal.cartesian[i] - crystal.cartesian[0]) for i in range(1, 4)]))
    pairs = central_force_model(crystal, bond=bond, stiffness=1.0, cutoff_pad=0.2)
    result = phonon_spectrum(crystal, pairs, [np.array([0.5, 0.5, 0.5])])[0]
    assert any(block.corep_dimension == 4 for block in result.blocks)
    frequencies = result.frequencies
    folded = frequencies.reshape(-1, 4)
    for quartet in folded:
        assert np.allclose(quartet, quartet[0], atol=1e-6), frequencies


def test_force_fit_recovers_diamond_and_pnma():
    from irrephon.fitting import bundled_probes, fit_coefficients, forces_from_phi, reconstruct_phi

    for crystal, q in (
        (diamond(), np.array([0.0, 0.5, 0.5])),
        (_pnma(), np.array([0.0, 0.5, 0.0])),
    ):
        bond = _nearest_bond(crystal)
        pairs = central_force_model(crystal, bond=bond, stiffness=1.0, cutoff_pad=0.05)
        phi = force_constant_matrix(crystal, pairs, q)
        basis = symmetry_report(crystal, q)["derivative_basis"]
        probes = bundled_probes(basis)
        coefficients, rank, residual = fit_coefficients(basis, probes, forces_from_phi(phi, probes))
        assert rank == len(basis)
        assert residual < 1e-6
        assert np.linalg.norm(reconstruct_phi(basis, coefficients) - phi) < 1e-6


def test_central_difference_removes_the_cubic_error():
    from irrephon.fitting import central_difference

    stiffness = 2.0
    cubic = 0.4
    displacement = np.array([0.3, -0.1, 0.2])

    def force_at(step):
        return -stiffness * step + cubic * step ** 3

    recovered = central_difference(force_at, displacement)
    assert np.allclose(recovered, -stiffness * displacement, atol=1e-8)


def test_fourier_interpolation_round_trip():
    from irrephon.interpolate import interpolate_phi, mesh_points, pairs_from_mesh

    crystal = Crystal(np.eye(3), ["X"], np.zeros((1, 3)), np.array([1.0]))
    pairs = central_force_model(crystal, bond=1.0, stiffness=1.0, cutoff_pad=0.01)
    supercell = 4 * np.eye(3, dtype=int)
    mesh = mesh_points(supercell)
    blocks = [force_constant_matrix(crystal, pairs, q) for q in mesh]
    recovered = pairs_from_mesh(crystal, supercell, blocks, mesh)
    sample = np.array([0.2, 0.1, 0.3])
    direct = force_constant_matrix(crystal, pairs, sample)
    interpolated = interpolate_phi(crystal, recovered, sample)
    assert np.allclose(direct, interpolated, atol=1e-8)


def test_symmetrize_and_idealize_accept_a_distorted_diamond():
    crystal = diamond()
    crystal.lattice = crystal.lattice.copy()
    crystal.lattice[0, 0] += 1e-4
    crystal.frac = crystal.frac.copy()
    crystal.frac[1, 0] += 1e-4
    pairs = central_force_model(diamond(), bond=_diamond_bond(), stiffness=1.0)
    pairs[0].phi = pairs[0].phi + 1e-4 * np.eye(3)
    result = phonon_spectrum(crystal, pairs, [np.zeros(3)], symprec=0.02, symmetrize=True, idealize=True)[0]
    assert result.frequencies.shape == (6,)


def test_acoustic_projection_is_continuous():
    lattice = 2.0 * np.eye(3)
    crystal = Crystal(lattice, ["X"], np.zeros((1, 3)), np.array([1.0]))
    pairs = central_force_model(crystal, bond=2.0, stiffness=1.0, cutoff_pad=0.01)
    pairs.append(type(pairs[0])(0, 0, np.zeros(3), 1e-4 * np.eye(3)))
    clean = central_force_model(crystal, bond=2.0, stiffness=1.0, cutoff_pad=0.01)
    projected = phonon_spectrum(crystal, pairs, [np.zeros(3), np.array([1e-4, 0.0, 0.0])], asr="project")
    reference = phonon_spectrum(crystal, clean, [np.zeros(3), np.array([1e-4, 0.0, 0.0])])
    assert abs(projected[0].frequencies[0]) < 1e-6
    assert np.allclose(projected[1].frequencies, reference[1].frequencies, atol=1e-6)


def test_outcar_forces_and_blank_poscar_title():
    import os
    import tempfile

    from irrephon.realspace import read_forces

    outcar = """
 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.00000         0.10000      0.20000     -0.30000
 -----------------------------------------------------------------------------------
    total drift:                                 0.00000      0.00000      0.00000
"""
    poscar = """
1.0
1 0 0
0 1 0
0 0 1
C
1
Direct
0 0 0
"""
    with tempfile.TemporaryDirectory() as folder:
        force_path = os.path.join(folder, "OUTCAR")
        with open(force_path, "w") as handle:
            handle.write(outcar)
        forces = read_forces(force_path, 1)
        assert np.allclose(forces, [[0.1, 0.2, -0.3]])
        path = os.path.join(folder, "POSCAR")
        with open(path, "w") as handle:
            handle.write(poscar)
        parsed = Crystal.from_poscar(path)
        assert parsed.n_atoms == 1


def _p212121() -> Crystal:
    frac = np.array(
        [
            [0.11, 0.22, 0.33],
            [0.39, -0.22, 0.83],
            [-0.11, 0.72, 0.17],
            [0.61, 0.28, -0.33],
        ]
    )
    return Crystal(np.diag([4.0, 5.0, 6.0]), ["C", "C", "C", "C"], frac, np.full(4, 12.011))


def _pnma() -> Crystal:
    # One 4c orbit of Pnma.
    x, z = 0.12, 0.34
    frac = np.array(
        [
            [x, 0.25, z],
            [-x + 0.5, 0.75, z + 0.5],
            [-x, 0.75, -z],
            [x + 0.5, 0.25, -z + 0.5],
        ]
    )
    return Crystal(np.diag([4.2, 5.1, 6.3]), ["Si", "Si", "Si", "Si"], frac, np.full(4, 28.085))


def _nearest_bond(crystal: Crystal) -> float:
    distances = []
    origin = crystal.cartesian[0]
    for atom in range(crystal.n_atoms):
        if atom == 0:
            continue
        distances.append(np.linalg.norm(crystal.cartesian[atom] - origin))
    return float(min(distances))


def test_several_wave_vectors_share_one_supercell():
    from irrephon.supercell import minimum_supercell_waves

    points = [np.array([0.0, 0.5, 0.5]), np.array([0.5, 0.0, 0.0])]
    supercell = minimum_supercell_waves(points)
    assert abs(round(np.linalg.det(supercell))) == 4
    for q in points:
        image = supercell.T @ q
        assert np.allclose(image, np.rint(image))
    printed = np.array([[1, 3, 2], [1, 1, 0]])
    from irrephon.supercell import _smith_normal_form

    _left, diagonal, right = _smith_normal_form(printed)
    assert np.allclose(np.diag(diagonal), [1, 2])
    kernel = right @ np.diag([4, 2, 1])
    assert np.all((printed @ kernel) % 4 == 0)


def _degeneracies(values, tol=1e-5):
    ordered = np.sort(np.real(values))
    groups = []
    for value in ordered:
        if groups and abs(value - groups[-1][0]) <= tol:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [len(group) for group in groups]


def _hnf_bases(index):
    """Column bases of every index-`index` sublattice of Z^3, in Hermite form."""
    bases = []
    for diagonal in range(1, index + 1):
        if index % diagonal:
            continue
        rest = index // diagonal
        for middle in range(1, rest + 1):
            if rest % middle:
                continue
            last = rest // middle
            for upper in range(diagonal):
                for corner in range(diagonal):
                    for side in range(middle):
                        bases.append(np.array([[diagonal, upper, corner], [0, middle, side], [0, 0, last]], dtype=int))
    return bases


def _minimum_index(q_points, limit=64):
    points = [np.asarray(q, dtype=float) for q in q_points]
    for index in range(1, limit + 1):
        for basis in _hnf_bases(index):
            if all(np.allclose(basis.T @ q, np.rint(basis.T @ q), atol=1e-8) for q in points):
                return index
    raise AssertionError(f"no commensurate cell of index ≤ {limit}")


def test_smith_reduction_terminates_on_the_euclidean_remainder():
    from irrephon.supercell import _smith_normal_form, minimum_supercell_waves

    matrix = np.array([[2, 3, 0]])
    left, diagonal, right = _smith_normal_form(matrix)
    assert abs(round(np.linalg.det(left))) == 1
    assert abs(round(np.linalg.det(right))) == 1
    assert np.array_equal(left @ matrix @ right, diagonal)
    cases = [
        ([np.array([0.5, 0.75, 0.0])], 4),
        ([np.array([0.5, 0.75, 0.0]), np.array([0.0, 0.0, 0.25])], 16),
        ([np.array([0.5, 0.0, 0.0]), np.array([0.0, 0.75, 0.0])], 8),
        ([np.array([0.5, 1.0 / 3.0, 0.0]), np.array([1.0 / 3.0, 0.5, 0.0])], None),
        ([np.array([0.25, 0.5, 0.0]), np.array([1.0 / 6.0, 1.0 / 3.0, 0.0])], None),
        ([np.array([1.0 / 3.0, 0.5, 0.0]), np.array([0.0, 1.0 / 3.0, 0.5])], None),
    ]
    for points, expected in cases:
        cell = minimum_supercell_waves(points)
        det = abs(int(round(np.linalg.det(cell))))
        assert det == _minimum_index(points)
        if expected is not None:
            assert det == expected
        for q in points:
            image = cell.T @ q
            assert np.allclose(image, np.rint(image))


def test_idealize_reindexes_an_atom_that_wraps_through_zero():
    from irrephon.symmetry import idealize_crystal

    q = np.array([0.13, 0.22, 0.34])
    crystal = diamond()
    crystal.frac = crystal.frac.copy()
    crystal.frac[1, 0] -= 1e-4
    pairs = central_force_model(crystal, bond=1.55, stiffness=1.0, cutoff_pad=0.01)
    result = phonon_spectrum(crystal, pairs, [q], symprec=0.01, idealize=True, symmetrize=True)[0]
    ideal, shifts = idealize_crystal(crystal, 0.01)
    assert np.array_equal(shifts[0], [-1, -1, -1])
    rebuilt = central_force_model(ideal, bond=1.55, stiffness=1.0, cutoff_pad=0.01)
    reference = phonon_spectrum(ideal, rebuilt, [q])[0]
    assert np.allclose(result.frequencies, reference.frequencies, atol=2e-3)
    assert result.frequencies[0] < 0.05
    assert len(space_group_operations(ideal, 1e-7)) == 48
    positive = diamond()
    positive.frac = positive.frac.copy()
    positive.frac[1, 0] += 1e-4
    positive_pairs = central_force_model(positive, bond=1.55, stiffness=1.0, cutoff_pad=0.01)
    positive_result = phonon_spectrum(positive, positive_pairs, [q], symprec=0.01, idealize=True, symmetrize=True)[0]
    assert positive_result.frequencies[0] < 0.05


def test_even_mesh_interpolation_splits_tied_images():
    from irrephon.interpolate import interpolate_phi, mesh_points, pairs_from_mesh
    from benchmarks.reproduce_prb import fluorite

    crystal = Crystal(np.eye(3), ["X"], np.zeros((1, 3)), np.array([1.0]))
    pairs = central_force_model(crystal, bond=1.0, stiffness=1.0, cutoff_pad=0.01)
    supercell = 2 * np.eye(3, dtype=int)
    mesh = mesh_points(supercell)
    blocks = [force_constant_matrix(crystal, pairs, q) for q in mesh]
    recovered = pairs_from_mesh(crystal, supercell, blocks, mesh)
    interpolated = interpolate_phi(crystal, recovered, np.array([0.25, 0.0, 0.0]))
    assert np.allclose(interpolated, np.diag([2.0, 0.0, 0.0]), atol=1e-8)
    host = diamond()
    bond = _diamond_bond()
    pairs = central_force_model(host, bond=bond, stiffness=1.0, cutoff_pad=0.01)
    blocks = [force_constant_matrix(host, pairs, q) for q in mesh]
    recovered = pairs_from_mesh(host, supercell, blocks, mesh)
    sample = np.array([0.13, 0.27, 0.31])
    assert np.allclose(interpolate_phi(host, recovered, sample), force_constant_matrix(host, pairs, sample), atol=1e-8)
    host = fluorite()
    bond = min(np.linalg.norm(host.cartesian[i] - host.cartesian[0]) for i in range(1, host.n_atoms))
    pairs = central_force_model(host, bond=bond, stiffness=1.0, cutoff_pad=0.01)
    supercell = 3 * np.eye(3, dtype=int)
    mesh = mesh_points(supercell)
    blocks = [force_constant_matrix(host, pairs, q) for q in mesh]
    recovered = pairs_from_mesh(host, supercell, blocks, mesh)
    sample = np.array([0.14, 0.22, 0.31])
    assert np.allclose(interpolate_phi(host, recovered, sample), force_constant_matrix(host, pairs, sample), atol=1e-8)


def test_time_reversal_degeneracy_uses_the_cell_phase():
    from benchmarks.reproduce_prb import graphene

    pairs = central_force_model(diamond(), bond=_diamond_bond(), stiffness=1.0)
    x_point = phonon_spectrum(diamond(), pairs, [np.array([0.0, 0.5, 0.5])])[0]
    assert [block.corep_dimension for block in x_point.blocks] == [2, 2, 2]
    l_point = phonon_spectrum(diamond(), pairs, [np.array([0.5, 0.5, 0.5])])[0]
    assert sorted(block.dimension for block in l_point.blocks) == [1, 1, 2, 2]
    assert sorted(block.corep_dimension for block in l_point.blocks) == [1, 1, 2, 2]
    mesh = phonon_spectrum(graphene(), central_force_model(graphene(), bond=1.42, stiffness=1.0, cutoff_pad=0.05), [np.array([0.5, 0.0, 0.0])])[0]
    assert all(block.dimension == 1 and block.corep_dimension == 1 for block in mesh.blocks)
    assert sum(block.dimension * block.multiplicity for block in mesh.blocks) == 6
    crystal = _p21()
    report_blocks = phonon_spectrum(crystal, _springs(crystal), [np.array([0.0, 0.5, 0.0])])[0].blocks
    assert all(block.dimension == 1 and block.corep_dimension == 2 for block in report_blocks)
    pnma = phonon_spectrum(_pnma(), _springs(_pnma()), [np.array([0.5, 0.5, 0.2])])[0]
    assert [block.corep_dimension for block in pnma.blocks] == [4]
    assert all(size % 4 == 0 for size in _degeneracies(pnma.frequencies, tol=1e-4))


def test_acoustic_projection_cancels_an_antisymmetric_row_sum():
    from irrephon.dynamical import Pair
    from irrephon.realspace import enforce_acoustic_sum_rule, pair_acoustic_residual

    coupling = np.array([[2.0, 0.5, 0.0], [-0.3, 2.0, 0.0], [0.0, 0.0, 2.0]])
    pairs = [
        Pair(0, 1, np.zeros(3), -coupling),
        Pair(1, 0, np.zeros(3), -coupling.T),
    ]
    corrected = enforce_acoustic_sum_rule(pairs, 2)
    assert pair_acoustic_residual(corrected, 2) < 1e-8


def test_symmetrize_enforces_reciprocity_under_noise():
    from irrephon.dynamical import Pair
    from benchmarks.reproduce_prb import fluorite, graphene

    rng = np.random.default_rng(1)
    crystals = [diamond(), fluorite(), graphene(), _pnma(), perovskite()]
    for crystal in crystals:
        pairs = _springs(crystal)
        noisy = [
            Pair(pair.kappa, pair.kappa_prime, np.array(pair.cell, dtype=float), np.array(pair.phi, dtype=float) + 1e-4 * rng.normal(size=(3, 3)))
            for pair in pairs
        ]
        q = np.array([0.2, 0.1, 0.0]) if crystal.n_atoms == 2 and crystal.lattice[2, 2] > 10 else np.array([0.13, 0.21, 0.34])
        phonon_spectrum(crystal, noisy, [q], symmetrize=True)


def test_central_difference_keeps_complex_forces():
    from irrephon.fitting import central_difference

    crystal = diamond()
    q = np.array([0.0, 0.25, 0.25])
    phi = force_constant_matrix(crystal, central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0), q)
    displacement = np.zeros(phi.shape[0])
    displacement[0] = 1.0
    recovered = central_difference(lambda step: -(phi @ step), displacement)
    assert np.allclose(recovered, -(phi @ displacement), atol=1e-8)


def test_bundled_probe_can_be_a_single_displacement():
    from irrephon.fitting import bundled_probes, fit_coefficients, forces_from_phi, reconstruct_phi

    crystal = diamond()
    q = np.array([0.0, 0.25, 0.25])
    phi = force_constant_matrix(crystal, central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0), q)
    basis = symmetry_report(crystal, q)["derivative_basis"]
    probes = bundled_probes(basis)
    assert len(probes) == 1
    coefficients, rank, residual = fit_coefficients(basis, probes, forces_from_phi(phi, probes))
    assert rank == len(basis)
    assert residual < 1e-8
    assert np.linalg.norm(reconstruct_phi(basis, coefficients) - phi) < 1e-8


def test_fit_rejects_a_missing_force_and_an_empty_basis():
    from irrephon.fitting import fit_coefficients

    basis = symmetry_report(diamond(), np.array([0.0, 0.5, 0.5]))["derivative_basis"]
    displacement = np.zeros(6)
    displacement[0] = 1.0
    force = np.zeros(6)
    try:
        fit_coefficients(basis, [displacement, displacement, displacement], [force, force])
    except ValueError:
        pass
    else:
        raise AssertionError("a missing force measurement was accepted")
    _coefficients, rank, residual = fit_coefficients([], [], [np.array([3.0, 4.0])])
    assert rank == 0
    assert abs(residual - 5.0) < 1e-12


def test_read_forces_rejects_a_truncated_or_mismatched_block():
    import os
    import tempfile

    from irrephon.realspace import read_forces

    complete = """
 TOTAL-FORCE
 ----
 0 0 0 0.1 0.2 0.3
 0 0 0 0.0 0.1 0.2
 total drift: 0 0 0
"""
    truncated = complete + """
 TOTAL-FORCE
 ----
 0 0 0 9 9 9
"""
    longer = """
 TOTAL-FORCE
 ----
 0 0 0 0.1 0.2 0.3
 0 0 0 0.0 0.1 0.2
 0 0 0 0.3 0.3 0.3
 total drift: 0 0 0
"""
    junk = "energy 1.2 3.4 5.6\nvolume 7 8 9\n"
    with tempfile.TemporaryDirectory() as folder:
        good = os.path.join(folder, "good")
        with open(good, "w") as handle:
            handle.write(complete)
        assert read_forces(good, 2).shape == (2, 3)
        for name, body, count in (("short", truncated, 2), ("long", longer, 2), ("junk", junk, 1)):
            path = os.path.join(folder, name)
            with open(path, "w") as handle:
                handle.write(body)
            try:
                read_forces(path, count)
            except ValueError:
                continue
            raise AssertionError(f"{name} was accepted")


def test_supercell_forces_recover_the_mesh_without_seeing_phi():
    from irrephon.fitting import phi_from_force_callback, supercell_force_function
    from irrephon.interpolate import interpolate_phi, mesh_points, pairs_from_mesh

    for crystal in (diamond(), _pnma()):
        pairs = _springs(crystal)
        supercell = 2 * np.eye(3, dtype=int)
        # The callback closes over the pairs. The fitter receives only forces.
        callback = supercell_force_function(crystal, pairs, supercell)
        mesh = mesh_points(supercell)
        blocks = []
        for q in mesh:
            phi, _rank, residual = phi_from_force_callback(crystal, q, callback, supercell)
            assert residual < 1e-8
            assert np.linalg.norm(phi - force_constant_matrix(crystal, pairs, q)) < 1e-8
            blocks.append(phi)
        sample = np.array([0.11, 0.17, 0.23])
        recovered = pairs_from_mesh(crystal, supercell, blocks, mesh)
        assert np.linalg.norm(interpolate_phi(crystal, recovered, sample) - force_constant_matrix(crystal, pairs, sample)) < 1e-8


def _springs(crystal: Crystal):
    if crystal.n_atoms == 1:
        return central_force_model(crystal, bond=1.0, stiffness=1.0, cutoff_pad=0.01)
    distances = [
        np.linalg.norm(crystal.cartesian[j] - crystal.cartesian[i])
        for i in range(crystal.n_atoms)
        for j in range(crystal.n_atoms)
        if i != j
    ]
    return central_force_model(crystal, bond=min(distances), stiffness=1.0, cutoff_pad=0.05)


def _p21() -> Crystal:
    lattice = np.array([[4.0, 0.0, -1.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]]).T
    frac = np.array(
        [
            [0.11, 0.20, 0.33],
            [-0.11, 0.70, -0.33],
            [0.22, 0.15, 0.41],
            [-0.22, 0.65, -0.41],
        ]
    )
    return Crystal(lattice, ["C", "C", "C", "C"], frac, np.full(4, 12.011))


def test_noisy_coordinates_match_squared_operations():
    q = np.array([0.0, 0.0, 0.5])
    cases = ((diamond(), 1.55, 1e-5), (_wurtzite(), 1.9, 1e-4))
    for crystal, bond, symprec in cases:
        reference = phonon_spectrum(crystal, central_force_model(crystal, bond=bond, stiffness=1.0, cutoff_pad=0.3), [q], symprec=symprec)[0]
        expected = sorted((block.dimension, block.corep_dimension) for block in reference.blocks)
        for seed in (0, 1, 2, 6, 11):
            rng = np.random.default_rng(seed)
            noisy = Crystal(
                crystal.lattice.copy(),
                list(crystal.species),
                crystal.frac + rng.normal(scale=1e-8, size=crystal.frac.shape),
                crystal.masses.copy(),
            )
            pairs = central_force_model(noisy, bond=bond, stiffness=1.0, cutoff_pad=0.3)
            for idealize in (False, True):
                result = phonon_spectrum(noisy, pairs, [q], symprec=symprec, idealize=idealize)[0]
                got = sorted((block.dimension, block.corep_dimension) for block in result.blocks)
                assert got == expected


def test_force_callback_requires_the_supercell_shape():
    from irrephon.fitting import (
        bloch_force,
        callback_from_forces,
        cosine_pattern,
        displaced_supercells,
        phi_from_force_callback,
        reshape_supercell_forces,
        supercell_crystal,
        supercell_force_function,
    )
    from irrephon.supercell import cells_in_supercell

    crystal = diamond()
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0)
    q_delta = np.array([0.0, 0.25, 0.25])
    supercell = minimum_supercell(q_delta)
    callback = supercell_force_function(crystal, pairs, supercell)
    stored = []
    requested = []

    def recording(displacement):
        force = callback(displacement)
        stored.append(np.array(force, copy=True))
        requested.append(np.array(displacement, copy=True))
        return force

    direct = force_constant_matrix(crystal, pairs, q_delta)
    phi, _rank, residual = phi_from_force_callback(crystal, q_delta, recording, supercell)
    assert residual < 1e-8
    assert np.linalg.norm(phi - direct) < 1e-8
    assert len(stored) == 2
    try:
        callback_from_forces(stored)
    except ValueError:
        pass
    else:
        raise AssertionError("forces without their displacements were accepted")
    reversed_forces = list(reversed(stored))
    reversed_steps = list(reversed(requested))
    replayed, _rank, residual = phi_from_force_callback(
        crystal, q_delta, callback_from_forces(reversed_forces, reversed_steps), supercell
    )
    assert residual < 1e-8
    assert np.linalg.norm(replayed - direct) < 1e-8
    try:
        bloch_force(crystal, supercell, q_delta, np.ones(6), callback_from_forces(stored, requested), deltas=(0.02,))
    except ValueError:
        pass
    else:
        raise AssertionError("a force recorded at one step was reused at another")

    def extra_rows(displacement):
        force = callback(displacement)
        return np.concatenate([np.zeros_like(force), force], axis=0)

    def flat_rows(displacement):
        return callback(displacement).reshape(-1, 3)

    for bad in (extra_rows, flat_rows):
        try:
            bloch_force(crystal, supercell, q_delta, np.ones(6), bad)
        except ValueError:
            continue
        raise AssertionError("a malformed force array was accepted")
    n_cells = len(cells_in_supercell(supercell))

    def adapted(displacement):
        return reshape_supercell_forces(callback(displacement).reshape(-1, 3), n_cells, crystal.n_atoms)

    recovered = bloch_force(crystal, supercell, q_delta, np.ones(6), adapted)
    probe = np.ones(6)
    assert np.linalg.norm(recovered + direct @ probe) < 1e-8
    host = supercell_crystal(crystal, supercell)
    assert host.n_atoms == n_cells * crystal.n_atoms
    pattern = cosine_pattern(crystal, supercell, q_delta, np.ones(6)).reshape(host.n_atoms, 3)
    plus, minus = displaced_supercells(crystal, supercell, q_delta, np.ones(6), delta=0.01)

    def image(moved):
        delta = moved.frac - host.frac
        delta -= np.rint(delta)
        return delta @ host.lattice.T

    assert np.allclose(image(plus), 0.01 * pattern, atol=1e-8)
    assert np.allclose(image(minus), -0.01 * pattern, atol=1e-8)


def test_mesh_rejects_gaps_and_the_star_expands():
    from irrephon.interpolate import expand_mesh, mesh_points, pairs_from_mesh

    crystal = diamond()
    pairs = _springs(crystal)
    supercell = 2 * np.eye(3, dtype=int)
    mesh = mesh_points(supercell)
    blocks = [force_constant_matrix(crystal, pairs, q) for q in mesh]
    for points, matrices in ((mesh[:-1], blocks[:-1]), ([np.zeros(3)] * len(mesh), [blocks[0]] * len(mesh))):
        try:
            pairs_from_mesh(crystal, supercell, matrices, points)
        except ValueError:
            continue
        raise AssertionError("an incomplete mesh was accepted")
    sample = np.array([0.13, 0.21, 0.07])
    star, star_blocks = expand_mesh(crystal, [sample], [force_constant_matrix(crystal, pairs, sample)])
    assert len(star) == 48
    for q, phi in zip(star, star_blocks):
        assert np.linalg.norm(phi - force_constant_matrix(crystal, pairs, q)) < 1e-8
    expanded, expanded_blocks = expand_mesh(crystal, mesh, blocks)
    assert len(expanded) == len(mesh)
    for q, phi in zip(expanded, expanded_blocks):
        assert np.linalg.norm(phi - force_constant_matrix(crystal, pairs, q)) < 1e-8


def test_skewed_supercell_is_reduced_before_the_image_search():
    from itertools import product

    from irrephon.interpolate import _shortest_images
    from irrephon.supercell import cells_in_supercell, minimum_supercell_waves

    first = np.array([5.0, 2.0, 3.0]) / 6.0
    second = np.array([0.0, 4.0, 5.0]) / 6.0
    reduced = minimum_supercell_waves([first, second])
    assert abs(int(round(np.linalg.det(reduced)))) == 36
    assert len(cells_in_supercell(reduced)) == 36
    assert max(np.linalg.norm(reduced, axis=0)) < 8.0
    for q in (first, second):
        image = reduced.T @ q
        assert np.allclose(image, np.rint(image))
    raw = np.array([[6, 6, 2], [-12, 66, 25], [0, -54, -20]], dtype=int)
    change = np.linalg.solve(reduced.astype(float), raw.astype(float))
    assert np.allclose(change, np.rint(change), atol=1e-8)
    assert abs(int(round(np.linalg.det(change)))) == 1
    crystal = Crystal(np.eye(3), ["C"], np.zeros((1, 3)), np.array([12.011]))
    cell = np.array([1.0, 0.0, 0.0])
    best = min(np.linalg.norm(cell + reduced @ np.array(offset)) for offset in product(range(-3, 4), repeat=3))
    found = _shortest_images(crystal, raw, cell, 0, 0)
    assert found
    assert abs(np.linalg.norm(found[0]) - best) < 1e-6


def test_one_amplitude_is_the_central_difference():
    from irrephon.fitting import central_difference, reconstruct_phi

    def linear(displacement):
        return -np.asarray(displacement, dtype=float)

    direction = np.ones(3)
    for deltas in ((0.1,), (0.1, 0.1), (0.1, 0.2)):
        assert np.allclose(central_difference(linear, direction, deltas), -direction)
    try:
        reconstruct_phi([np.eye(2), 2.0 * np.eye(2)], [1.0])
    except ValueError:
        pass
    else:
        raise AssertionError("a short coefficient list was accepted")
    try:
        reconstruct_phi([], [])
    except ValueError:
        pass
    else:
        raise AssertionError("an empty basis was accepted")


def test_bundled_probe_uses_the_best_conditioned_pattern():
    from irrephon.fitting import _design_condition, _probe_pool, bundled_probes

    q = np.array([0.0, 0.25, 0.25])
    basis = symmetry_report(diamond(), q)["derivative_basis"]
    probes = bundled_probes(basis)
    pool = _probe_pool(basis[0].shape[0])
    assert len(pool) <= 20
    best = min(_design_condition(basis, [probe]) for probe in pool)
    assert len(probes) == 1
    assert abs(_design_condition(basis, probes) - best) < 1e-8
    dense = np.arange(1, basis[0].shape[0] + 1, dtype=float)
    dense /= np.linalg.norm(dense)
    assert _design_condition(basis, probes) < _design_condition(basis, [dense])


def test_species_order_is_mapped_back_from_a_poscar():
    import os
    import tempfile

    from irrephon.fitting import reshape_supercell_forces, vasp_site_permutation

    species = ["C", "Si", "C", "Si"]
    permutation = vasp_site_permutation(species)
    assert list(permutation) == [0, 2, 1, 3]
    crystal = Crystal(3.0 * np.eye(3), species, np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.15, 0.25, 0.35], [0.45, 0.55, 0.65]]), np.array([12.011, 28.085, 12.011, 28.085]))
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "POSCAR")
        crystal.write_poscar(path)
        read = Crystal.from_poscar(path)
    assert np.allclose(read.frac, crystal.frac[permutation], atol=1e-8)
    cell_major = np.arange(12, dtype=float).reshape(4, 3)
    restored = reshape_supercell_forces(cell_major[permutation], 2, 2, permutation)
    assert np.allclose(restored.reshape(4, 3), cell_major)


def _wurtzite() -> Crystal:
    a, c, u = 3.2, 5.2, 0.375
    rows = np.array([[a, 0.0, 0.0], [-a / 2.0, a * np.sqrt(3) / 2.0, 0.0], [0.0, 0.0, c]])
    frac = np.array([[1.0 / 3.0, 2.0 / 3.0, 0.0], [2.0 / 3.0, 1.0 / 3.0, 0.5], [1.0 / 3.0, 2.0 / 3.0, u], [2.0 / 3.0, 1.0 / 3.0, u + 0.5]])
    return Crystal(rows.T, ["Zn", "Zn", "O", "O"], frac, np.array([65.38, 65.38, 15.999, 15.999]))


def test_duplicate_mesh_points_are_rejected():
    from irrephon.interpolate import mesh_points, pairs_from_mesh

    crystal = Crystal(np.eye(3), ["C"], np.zeros((1, 3)), np.array([12.011]))
    pairs = central_force_model(crystal, bond=1.0, stiffness=1.0, cutoff_pad=0.01)
    supercell = 2 * np.eye(3, dtype=int)
    mesh = mesh_points(supercell)
    corner = np.array([0.5, 0.5, 0.5])
    assert np.allclose(force_constant_matrix(crystal, pairs, corner), 4.0 * np.eye(3), atol=1e-8)
    blocks = [force_constant_matrix(crystal, pairs, q) for q in mesh]
    rebuilt = pairs_from_mesh(crystal, supercell, blocks, mesh)
    assert np.allclose(force_constant_matrix(crystal, rebuilt, corner), 4.0 * np.eye(3), atol=1e-8)
    for extra in (np.zeros(3), np.ones(3)):
        try:
            pairs_from_mesh(crystal, supercell, blocks + [blocks[0]], list(mesh) + [extra])
        except ValueError as exc:
            assert "duplicate" in str(exc).lower()
            continue
        raise AssertionError("an extra mesh point was accepted")


def test_time_reversal_completes_a_noncentrosymmetric_mesh():
    from irrephon.interpolate import expand_mesh, irreducible_mesh, mesh_points, pairs_from_mesh

    def cover(crystal, supercell):
        mesh = mesh_points(supercell)
        representatives = irreducible_mesh(crystal, mesh)
        blocks = [force_constant_matrix(crystal, _springs(crystal), q) for q in representatives]
        expanded, expanded_blocks = expand_mesh(crystal, representatives, blocks, supercell=supercell)
        assert len(expanded) == len(mesh)
        for q, phi in zip(expanded, expanded_blocks):
            assert np.linalg.norm(phi - force_constant_matrix(crystal, _springs(crystal), q)) < 1e-8
        pairs_from_mesh(crystal, supercell, expanded_blocks, expanded)
        try:
            expand_mesh(crystal, representatives, blocks, supercell=supercell, time_reversal=False)
        except ValueError:
            return representatives
        raise AssertionError("a mesh reduced by time reversal was covered without it")

    wurtzite = _wurtzite()
    chain = np.diag([1, 1, 3]).astype(int)
    representatives = cover(wurtzite, chain)
    folded = [np.mod(np.round(q, 8), 1.0) for q in representatives]
    assert any(np.allclose(q, 0.0) for q in folded)
    assert any(np.allclose(q, [0.0, 0.0, 1.0 / 3.0]) for q in folded)
    mesh = mesh_points(chain)
    blocks = [force_constant_matrix(wurtzite, _springs(wurtzite), q) for q in representatives]
    expanded, _expanded_blocks = expand_mesh(wurtzite, representatives, blocks, supercell=chain)
    assert any(np.allclose(np.mod(q, 1.0), [0.0, 0.0, 2.0 / 3.0]) for q in expanded)
    assert len(mesh) == 3

    zincblende = Crystal(
        diamond().lattice.copy(),
        ["Zn", "S"],
        diamond().frac.copy(),
        np.array([65.38, 32.065]),
    )
    cover(zincblende, 3 * np.eye(3, dtype=int))
    cover(wurtzite, 3 * np.eye(3, dtype=int))

    crystal = diamond()
    slab = np.diag([1, 1, 3]).astype(int)
    mesh = mesh_points(slab)
    representatives = irreducible_mesh(crystal, mesh)
    blocks = [force_constant_matrix(crystal, _springs(crystal), q) for q in representatives]
    expanded, expanded_blocks = expand_mesh(crystal, representatives, blocks, supercell=slab)
    assert len(expanded) == 3
    pairs_from_mesh(crystal, slab, expanded_blocks, expanded)
    star, _star_blocks = expand_mesh(crystal, representatives, blocks)
    assert len(star) > 3


def test_factor_system_matches_noisy_products():
    from irrephon.symmetry import match_operation

    q = np.array([0.0, 0.0, 0.5])
    for crystal, symprec in ((diamond(), 1e-5), (_wurtzite(), 1e-4)):
        clean = space_group_operations(crystal, symprec)
        for seed in range(12):
            rng = np.random.default_rng(seed)
            noisy = Crystal(
                crystal.lattice.copy(),
                list(crystal.species),
                crystal.frac + rng.normal(scale=1e-8, size=crystal.frac.shape),
                crystal.masses.copy(),
            )
            operations = space_group_operations(noisy, symprec)
            assert len(operations) == len(clean)
            little = little_group(operations, q)
            alpha = factor_system(little, q)
            matrices = [mechanical_matrix(noisy, op, q, symprec=symprec) for op in little]
            worst = 0.0
            for i, gi in enumerate(little):
                for j, gj in enumerate(little):
                    product, _lattice = gi @ gj
                    matched, _nearest = match_operation(product, little)
                    k = next(index for index, op in enumerate(little) if op is matched)
                    worst = max(worst, np.linalg.norm(matrices[i] @ matrices[j] - alpha[i, j] * matrices[k]))
            assert worst < 1e-8, (seed, worst)


def test_manifest_ties_each_force_to_its_displacement():
    import os
    import tempfile

    from irrephon.fitting import (
        bloch_force,
        callback_from_manifest,
        phi_from_manifest,
        supercell_force_function,
        write_displacement_manifest,
    )

    crystal = diamond()
    q = np.array([0.0, 0.25, 0.25])
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0)
    direct = force_constant_matrix(crystal, pairs, q)
    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder)
        manifest = json_load(os.path.join(folder, "manifest.json"))
        supercell = np.array(manifest["supercell"], dtype=int)
        permutation = np.array(manifest["permutation"], dtype=int)
        callback = supercell_force_function(crystal, pairs, supercell)
        for record in manifest["records"]:
            displacement = np.array(record["displacement"], dtype=float)
            flat = callback(displacement).reshape(-1, 3)
            path = os.path.join(folder, record["forces"])
            np.savetxt(path, flat[permutation])
        phi, _rank, residual = phi_from_manifest(crystal, folder)
        assert residual < 1e-8
        assert np.linalg.norm(phi - direct) < 1e-8
        step = float(manifest["records"][0]["delta"])
        wrong = 0.01 if abs(step - 0.01) > 1e-8 else 0.02
        probe = np.array(manifest["records"][0]["probe"], dtype=float)
        try:
            bloch_force(crystal, supercell, q, probe, callback_from_manifest(folder), deltas=(wrong,))
        except ValueError:
            pass
        else:
            raise AssertionError("forces from one step were accepted at another")
        replay = callback_from_manifest(folder)
        try:
            replay.assert_complete()
        except ValueError:
            pass
        else:
            raise AssertionError("unread force records were accepted")
        with open(os.path.join(folder, "FORCES_extra"), "w") as handle:
            handle.write("0 0 0\n")
        try:
            callback_from_manifest(folder)
        except ValueError:
            pass
        else:
            raise AssertionError("an extra force file was accepted")
    try:
        from irrephon.fitting import displaced_supercells

        displaced_supercells(crystal, np.eye(3), q, np.ones(6))
    except ValueError as exc:
        assert "commensurate" in str(exc)
    else:
        raise AssertionError("an incommensurate supercell was displaced")


def test_manifest_rejects_stale_files_and_a_short_fit():
    import json
    import os
    import tempfile

    from irrephon.fitting import phi_from_manifest, write_displacement_manifest
    from benchmarks.reproduce_prb import fluorite

    crystal = diamond()
    q = np.array([0.0, 0.25, 0.25])
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0)
    direct = force_constant_matrix(crystal, pairs, q)
    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder, maximum_displacement=0.01)
        _write_manifest_forces(folder, crystal, pairs)
        phi, _rank, residual = phi_from_manifest(crystal, folder)
        assert residual < 1e-8 and np.linalg.norm(phi - direct) < 1e-8
        original = open(os.path.join(folder, "manifest.json")).read()
        try:
            write_displacement_manifest(crystal, q, folder, maximum_displacement=0.02)
        except ValueError:
            pass
        else:
            raise AssertionError("a new step reused the old force files")
        assert open(os.path.join(folder, "manifest.json")).read() == original
        write_displacement_manifest(crystal, q, folder, maximum_displacement=0.01)
        phi, _rank, residual = phi_from_manifest(crystal, folder)
        assert np.linalg.norm(phi - direct) < 1e-8
        changed = Crystal(crystal.lattice * 1.01, list(crystal.species), crystal.frac.copy(), crystal.masses.copy())
        reordered = Crystal(crystal.lattice.copy(), list(crystal.species), crystal.frac[::-1].copy(), crystal.masses.copy())
        for other in (changed, reordered):
            try:
                phi_from_manifest(other, folder)
            except ValueError:
                continue
            raise AssertionError("a different crystal was accepted")
        manifest = json_load(os.path.join(folder, "manifest.json"))
        manifest["records"][1]["sign"] *= -1
        with open(os.path.join(folder, "manifest.json"), "w") as handle:
            json.dump(manifest, handle)
        try:
            phi_from_manifest(crystal, folder)
        except ValueError:
            pass
        else:
            raise AssertionError("a record sign that contradicts its displacement was accepted")

    structure = fluorite()
    point = np.array([0.5, 0.5, 0.5])
    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(structure, point, folder)
        manifest = json_load(os.path.join(folder, "manifest.json"))
        assert len({record["probe_index"] for record in manifest["records"]}) >= 2
        kept = [record for record in manifest["records"] if int(record["probe_index"]) == 0]
        manifest["records"] = kept
        with open(os.path.join(folder, "manifest.json"), "w") as handle:
            json.dump(manifest, handle)
        for record in kept:
            rows = np.zeros((manifest["n_cells"] * manifest["n_atoms"], 3))
            np.savetxt(os.path.join(folder, record["forces"]), rows)
        try:
            phi_from_manifest(structure, folder)
        except ValueError as exc:
            assert "rank" in str(exc).lower()
        else:
            raise AssertionError("an underdetermined manifest returned force constants")


def test_outcar_positions_have_to_match_the_displacement():
    import os
    import tempfile

    from irrephon.fitting import phi_from_manifest, write_displacement_manifest

    crystal = diamond()
    q = np.array([0.0, 0.25, 0.25])
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0)
    direct = force_constant_matrix(crystal, pairs, q)
    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder)
        _write_manifest_forces(folder, crystal, pairs, outcar=True)
        phi, _rank, residual = phi_from_manifest(crystal, folder)
        assert residual < 1e-8 and np.linalg.norm(phi - direct) < 1e-8
        manifest = json_load(os.path.join(folder, "manifest.json"))
        first, second = manifest["records"]
        first_path = os.path.join(folder, first["forces"])
        second_path = os.path.join(folder, second["forces"])
        first_text = open(first_path).read()
        second_text = open(second_path).read()
        open(first_path, "w").write(second_text)
        open(second_path, "w").write(first_text)
        try:
            phi_from_manifest(crystal, folder)
        except ValueError:
            pass
        else:
            raise AssertionError("swapped OUTCAR files were accepted")


def test_a_large_force_residual_is_rejected():
    from irrephon.fitting import phi_from_force_callback

    crystal = diamond()
    q = np.array([0.0, 0.25, 0.25])
    supercell = minimum_supercell(q)

    def callback(displacement):
        flat = np.array(displacement, dtype=float).reshape(-1)
        return np.roll(flat, 1).reshape(displacement.shape)

    try:
        phi_from_force_callback(crystal, q, callback, supercell)
    except ValueError as exc:
        assert "residual" in str(exc).lower()
    else:
        raise AssertionError("an inconsistent force was fit without an error")


def test_manifest_geometry_is_rebuilt_from_the_probe():
    import json
    import os
    import tempfile

    from irrephon.fitting import phi_from_manifest, supercell_force_function, write_displacement_manifest

    crystal = diamond()
    q = np.array([0.0, 0.25, 0.25])
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0)
    direct = force_constant_matrix(crystal, pairs, q)

    def save(folder, manifest):
        with open(os.path.join(folder, "manifest.json"), "w") as handle:
            json.dump(manifest, handle)

    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder)
        _write_manifest_forces(folder, crystal, pairs, outcar=True, position_decimals=5, force_decimals=6)
        phi, _rank, _residual = phi_from_manifest(crystal, folder)
        assert np.linalg.norm(phi - direct) < 1e-3
        manifest = json_load(os.path.join(folder, "manifest.json"))
        for record in manifest["records"]:
            record["delta"] *= 2.0
            record["displacement"] = (2.0 * np.array(record["displacement"], dtype=float)).tolist()
        save(folder, manifest)
        try:
            phi_from_manifest(crystal, folder)
        except ValueError as exc:
            assert "displaced" in str(exc).lower()
        else:
            raise AssertionError("a doubled step with the old coordinates was accepted")

    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder)
        _write_manifest_forces(folder, crystal, pairs, outcar=True)
        manifest = json_load(os.path.join(folder, "manifest.json"))
        first, second = manifest["records"]
        first["displaced_frac"], second["displaced_frac"] = second["displaced_frac"], first["displaced_frac"]
        save(folder, manifest)
        first_path = os.path.join(folder, first["forces"])
        second_path = os.path.join(folder, second["forces"])
        first_text = open(first_path).read()
        second_text = open(second_path).read()
        open(first_path, "w").write(second_text)
        open(second_path, "w").write(first_text)
        try:
            phi_from_manifest(crystal, folder)
        except ValueError:
            pass
        else:
            raise AssertionError("swapped force files and coordinates were accepted")

    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder)
        _write_manifest_forces(folder, crystal, pairs, outcar=True)
        manifest = json_load(os.path.join(folder, "manifest.json"))
        path = os.path.join(folder, manifest["records"][0]["forces"])
        lines = open(path).read().splitlines()
        table = next(index for index, line in enumerate(lines) if "TOTAL-FORCE" in line)
        for index, line in enumerate(lines):
            parts = line.split()
            if index > table and len(parts) >= 6:
                parts[0] = "nan"
                lines[index] = " ".join(parts)
                break
        open(path, "w").write("\n".join(lines) + "\n")
        try:
            phi_from_manifest(crystal, folder)
        except ValueError as exc:
            assert "finite" in str(exc).lower()
        else:
            raise AssertionError("a non-finite OUTCAR coordinate was accepted")

    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder)
        manifest = json_load(os.path.join(folder, "manifest.json"))
        supercell = np.array(manifest["supercell"], dtype=int)
        permutation = np.array(manifest["permutation"], dtype=int)
        lattice = np.array(manifest["primitive"]["lattice"], dtype=float) @ supercell.astype(float)
        callback = supercell_force_function(crystal, pairs, supercell)
        for record in manifest["records"]:
            displacement = np.array(record["displacement"], dtype=float).reshape(-1, 3)
            reference = np.array(record["reference_frac"], dtype=float).reshape(-1, 3) @ lattice.T
            cartesian = (reference + 1.009 * displacement)[permutation]
            cartesian += lattice[:, 0]
            rows = callback(1.009 * displacement).reshape(-1, 3)[permutation]
            lines = [outcar_header(lattice) + " POSITION                                       TOTAL-FORCE (eV/Angst)", "-" * 80]
            for position, force in zip(cartesian, rows):
                lines.append(" ".join(f"{value: .16f}" for value in list(position) + list(force)))
            lines += [" total drift: 0 0 0", " Elapsed time (sec): 1"]
            with open(os.path.join(folder, record["forces"]), "w") as handle:
                handle.write("\n".join(lines) + "\n")
        try:
            phi_from_manifest(crystal, folder)
        except ValueError as exc:
            assert "position" in str(exc).lower()
        else:
            raise AssertionError("a 0.9 percent amplitude error was accepted")

    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder, maximum_displacement=1e-6)
        _write_manifest_forces(folder, crystal, pairs, outcar=True)
        try:
            phi_from_manifest(crystal, folder)
        except ValueError as exc:
            assert "cannot be told apart" in str(exc)
        else:
            raise AssertionError("a step below the coordinate tolerance was treated as checked")

    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder, maximum_displacement=1e-6)
        _write_manifest_forces(folder, crystal, pairs)
        phi, _rank, _residual = phi_from_manifest(crystal, folder)
        assert np.linalg.norm(phi - direct) < 1e-6

    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder)
        manifest = json_load(os.path.join(folder, "manifest.json"))
        manifest["permutation"][0], manifest["permutation"][1] = manifest["permutation"][1], manifest["permutation"][0]
        save(folder, manifest)
        try:
            phi_from_manifest(crystal, folder)
        except ValueError as exc:
            assert "permutation" in str(exc).lower()
        else:
            raise AssertionError("a rewritten species permutation was accepted")

    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, q, folder)
        manifest = json_load(os.path.join(folder, "manifest.json"))
        poscar = os.path.join(folder, manifest["records"][0]["poscar"])
        lines = open(poscar).read().splitlines()
        direct_line = next(index for index, line in enumerate(lines) if line.strip().lower().startswith("direct"))
        coords = lines[direct_line + 1].split()
        coords[0] = str(float(coords[0]) + 0.2)
        lines[direct_line + 1] = " ".join(coords)
        open(poscar, "w").write("\n".join(lines) + "\n")
        try:
            phi_from_manifest(crystal, folder)
        except ValueError as exc:
            assert "poscar" in str(exc).lower()
        else:
            raise AssertionError("an edited POSCAR was accepted")


def test_noisy_forces_stay_within_a_raised_limit():
    import warnings

    from irrephon.fitting import phi_from_force_callback, supercell_force_function

    crystal = diamond()
    q = np.array([0.0, 0.25, 0.25])
    supercell = minimum_supercell(q)
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=10.0)
    direct = force_constant_matrix(crystal, pairs, q)
    exact = supercell_force_function(crystal, pairs, supercell)
    rng = np.random.default_rng(0)

    def noisy(displacement, scale, generator):
        force = np.array(exact(displacement), dtype=float)
        return force + generator.normal(scale=scale, size=force.shape)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = phi_from_force_callback(crystal, q, lambda displacement: noisy(displacement, 1e-4, rng), supercell)
    phi, _rank, _residual = fit
    assert fit.relative_residual < 0.10
    assert fit.diagnostics["force_norm"] > 0.0
    assert fit.diagnostics["smallest_singular_value"] is not None
    assert np.linalg.norm(phi - direct) / np.linalg.norm(direct) < 0.05
    assert not any(issubclass(item.category, UserWarning) for item in caught)

    warn_rng = np.random.default_rng(1)

    def warn_callback(displacement):
        return noisy(displacement, 1e-3, warn_rng)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warned = phi_from_force_callback(
            crystal, q, warn_callback, supercell, residual_warn=0.0, residual_raise=None
        )
    assert warned.relative_residual > 0.0
    assert any(issubclass(item.category, UserWarning) for item in caught)

    tight_rng = np.random.default_rng(2)
    try:
        phi_from_force_callback(
            crystal,
            q,
            lambda displacement: noisy(displacement, 1e-3, tight_rng),
            supercell,
            residual_warn=None,
            residual_raise=1e-6,
        )
    except ValueError as exc:
        assert "residual" in str(exc).lower()
    else:
        raise AssertionError("a tight residual limit accepted noisy forces")

    def rolled(displacement):
        flat = np.array(displacement, dtype=float).reshape(-1)
        return np.roll(flat, 1).reshape(displacement.shape)

    allowed = phi_from_force_callback(crystal, q, rolled, supercell, residual_warn=None, force_atol=1e6)
    assert allowed.relative_residual > 0.10
    assert allowed.diagnostics["raw_force_norm"] > 0.0
    assert allowed.diagnostics["response_norm"] > allowed.diagnostics["raw_force_norm"]


def test_raw_force_tolerance_and_distinct_force_files():
    import json
    import os
    import tempfile
    import warnings

    from irrephon.fitting import phi_from_force_callback, phi_from_manifest, supercell_force_function, write_displacement_manifest

    crystal = diamond()
    q = np.zeros(3)
    supercell = minimum_supercell(q)
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0)
    exact = supercell_force_function(crystal, pairs, supercell)

    def shifted(displacement):
        return exact(displacement) + 1e-5 * np.sign(displacement)

    fit = phi_from_force_callback(
        crystal, q, shifted, supercell, residual_warn=None, residual_raise=0.0, force_atol=1e-5
    )
    allowance = fit.diagnostics["response_allowance"]
    assert allowance > 1e-5 * np.sqrt(12)
    assert fit.diagnostics["residual"] <= allowance
    assert fit.diagnostics["raw_force_norm"] > 0.0
    try:
        phi_from_force_callback(crystal, q, shifted, supercell, residual_warn=None, residual_raise=0.0, force_atol=0.0)
    except ValueError as exc:
        assert "residual" in str(exc).lower()
    else:
        raise AssertionError("a raw force error was judged against the differentiated response")

    def rolled(displacement):
        flat = np.array(displacement, dtype=float).reshape(-1)
        return np.roll(flat, 1).reshape(displacement.shape)

    try:
        phi_from_force_callback(crystal, q, rolled, supercell, residual_warn=None, force_atol=1e-5)
    except ValueError as exc:
        assert "residual" in str(exc).lower()
    else:
        raise AssertionError("a scrambled force was covered by a 1e-5 eV/Å tolerance")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quiet = phi_from_force_callback(
            crystal, q, lambda displacement: np.zeros_like(displacement), supercell, residual_warn=None, residual_raise=None
        )
    assert quiet.relative_residual is None
    assert quiet.diagnostics["below_resolution"]
    assert any("undefined" in str(item.message) for item in caught)

    point = np.array([0.0, 0.25, 0.25])
    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, point, folder)
        _write_manifest_forces(folder, crystal, pairs)
        manifest = json_load(os.path.join(folder, "manifest.json"))
        manifest["records"][1]["forces"] = "./" + manifest["records"][0]["forces"]
        with open(os.path.join(folder, "manifest.json"), "w") as handle:
            json.dump(manifest, handle)
        try:
            phi_from_manifest(crystal, folder)
        except ValueError as exc:
            assert "share" in str(exc).lower()
        else:
            raise AssertionError("two records were allowed to use one force file")

    with tempfile.TemporaryDirectory() as folder:
        write_displacement_manifest(crystal, point, folder, maximum_displacement=1e-4)
        manifest = json_load(os.path.join(folder, "manifest.json"))
        supercell_matrix = np.array(manifest["supercell"], dtype=int)
        permutation = np.array(manifest["permutation"], dtype=int)
        lattice = np.array(manifest["primitive"]["lattice"], dtype=float) @ supercell_matrix.astype(float)
        callback = supercell_force_function(crystal, pairs, supercell_matrix)
        for record in manifest["records"]:
            displacement = np.array(record["displacement"], dtype=float).reshape(-1, 3)
            reference = np.array(record["reference_frac"], dtype=float).reshape(-1, 3) @ lattice.T
            cartesian = (reference + displacement + 0.1 * displacement)[permutation]
            rows = callback(displacement).reshape(-1, 3)[permutation]
            lines = [outcar_header(lattice) + " POSITION                                       TOTAL-FORCE (eV/Angst)", "-" * 80]
            for position, force in zip(cartesian, rows):
                lines.append(" ".join(f"{value: .16f}" for value in list(position) + list(force)))
            lines += [" total drift: 0 0 0", " Elapsed time (sec): 1"]
            with open(os.path.join(folder, record["forces"]), "w") as handle:
                handle.write("\n".join(lines) + "\n")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            small = phi_from_manifest(crystal, folder, residual_warn=None)
        assert small.diagnostics["position_mismatch"] > 5e-6
        assert small.diagnostics["amplitude_resolution"] > 0.01
        assert any("not known to 1%" in str(item.message) for item in caught)


def test_imaginary_gamma_probe_uses_the_sine_pattern():
    from irrephon.fitting import bloch_force, supercell_force_function

    crystal = diamond()
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=1.0)
    q = np.zeros(3)
    probe = 1j * np.arange(6)
    direct = force_constant_matrix(crystal, pairs, q)
    calls = []

    def callback(displacement):
        calls.append(np.asarray(displacement))
        return supercell_force_function(crystal, pairs, np.eye(3))(displacement)

    recovered = bloch_force(crystal, np.eye(3), q, probe, callback)
    assert len(calls) == 2
    assert np.linalg.norm(recovered + direct @ probe) < 1e-8


def _write_manifest_forces(folder, crystal, pairs, outcar=False, position_decimals=None, force_decimals=None):
    import os

    from irrephon.fitting import supercell_force_function

    manifest = json_load(os.path.join(folder, "manifest.json"))
    supercell = np.array(manifest["supercell"], dtype=int)
    permutation = np.array(manifest["permutation"], dtype=int)
    callback = supercell_force_function(crystal, pairs, supercell)
    lattice = np.array(manifest["primitive"]["lattice"], dtype=float) @ supercell.astype(float)
    for record in manifest["records"]:
        displacement = np.array(record["displacement"], dtype=float)
        flat = callback(displacement).reshape(-1, 3)
        rows = flat[permutation]
        path = os.path.join(folder, record["forces"])
        if not outcar:
            np.savetxt(path, rows)
            continue
        cartesian = np.array(record["displaced_frac"], dtype=float).reshape(-1, 3) @ lattice.T
        cartesian = cartesian[permutation]
        cartesian += lattice[:, 0]
        if position_decimals is not None:
            cartesian = np.round(cartesian, position_decimals)
        if force_decimals is not None:
            rows = np.round(rows, force_decimals)
        position_format = ".16f" if position_decimals is None else f".{position_decimals}f"
        force_format = ".16f" if force_decimals is None else f".{force_decimals}f"
        lines = [outcar_header(lattice) + " POSITION                                       TOTAL-FORCE (eV/Angst)", "-" * 80]
        for position, force in zip(cartesian, rows):
            values = [f"{value: {position_format}}" for value in position] + [f"{value: {force_format}}" for value in force]
            lines.append(" ".join(values))
        lines += [" total drift: 0 0 0", " Elapsed time (sec): 1"]
        with open(path, "w") as handle:
            handle.write("\n".join(lines) + "\n")


def json_load(path):
    import json

    with open(path) as handle:
        return json.load(handle)


def test_elongated_lattice_keeps_both_shortest_images():
    from irrephon.interpolate import _shortest_images

    crystal = Crystal(np.diag([1.0, 1.0, 40.0]), ["A", "B"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]]), np.array([1.0, 1.0]))
    images = _shortest_images(crystal, np.eye(3), np.zeros(3), 0, 1)
    assert len(images) == 2
    shift = crystal.frac[1] - crystal.frac[0]
    for image in images:
        distance = np.linalg.norm(crystal.lattice @ (image + shift))
        assert abs(distance - 20.0) < 1e-6


def test_report_counts_derivatives():
    report = symmetry_report(diamond(), np.array([0.0, 0.5, 0.5]))
    # Three copies of a 2-dimensional irrep would be one block of multiplicity 3,
    # or several irreps. Either way the mode count is 6 and the derivative
    # count is sum m(m+1)/2 over blocks.
    assert report["supercell_multiplicity"] == 2
    assert sum(dim * mult for _label, dim, mult in report["irreps"]) == 6


def test_one_graphene_pattern_determines_six_derivatives():
    from irrephon.fitting import derivative_basis
    from irrephon.measurements import best_planar_pattern, reconstruction_error, select_patterns
    from benchmarks.reproduce_prb import graphene
    from irrephon.supercell import cells_in_supercell

    crystal = graphene()
    supercell = np.array([[2, -1, 0], [1, 1, 0], [0, 0, 1]])
    groups = [
        (np.zeros(3), derivative_basis(crystal, np.zeros(3))),
        (np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]), derivative_basis(crystal, np.array([1.0 / 3.0, 1.0 / 3.0, 0.0]))),
    ]
    assert sum(len(basis) for _q, basis in groups) == 6
    cells = cells_in_supercell(supercell.astype(float))
    found = select_patterns(groups, cells)
    assert len(found.patterns) == 1
    assert found.rank == 6
    assert np.isfinite(found.condition)
    assert reconstruction_error(groups, cells, list(found.patterns)) < 1e-8
    planar = best_planar_pattern(groups, cells)
    assert planar.rank == 6 and len(planar.patterns) == 1
    assert reconstruction_error(groups, cells, list(planar.patterns)) < 1e-8
    from irrephon.measurements import weighted_condition

    # Equal real-space force noise weights K by both K and K̄. The reciprocal
    # condition of this pattern is about 1.48; the Parseval condition is 2.
    assert abs(weighted_condition(groups, cells, list(planar.patterns)) - 2.0) < 0.05


def test_zirconia_overbundling_matches_table_ii():
    from irrephon.measurements import cover_wavevectors, reconstruction_error
    from benchmarks.reproduce_prb import _ibz, fluorite, mesh_q
    from irrephon.supercell import cells_in_supercell

    crystal = fluorite()
    conventional = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=int)
    waves, chosen = cover_wavevectors(crystal, _ibz(crystal, mesh_q(2 * conventional)))
    assert sum(wave.n_derivatives for wave in waves) == 52
    assert sorted(len(wave.alone.patterns) for wave in waves) == [1, 1, 1, 1, 2, 2]
    assert sum(2 * len(wave.alone.patterns) for wave in waves) == 16
    assert sorted(len(waves[index].bundled.patterns) for index in chosen) == [1, 1, 2, 2]
    assert sum(2 * len(waves[index].bundled.patterns) for index in chosen) == 12
    covered = set()
    for index in chosen:
        covered.update(waves[index].partners)
        cells = cells_in_supercell(waves[index].supercell.astype(float))
        group = [(arm, derivative_basis_of(crystal, arm)) for arm in waves[index].arms]
        assert reconstruction_error(group, cells, list(waves[index].bundled.patterns)) < 1e-8
        assert realspace_error(crystal, waves[index].supercell, group, list(waves[index].bundled.patterns)) < 1e-8
    assert covered == set(range(len(waves)))


def realspace_error(crystal, supercell, group, patterns):
    from irrephon.measurements import realspace_recovery_error

    return realspace_recovery_error(crystal, supercell, group, patterns)


def test_overbundling_is_unchanged_for_every_x_arm():
    from irrephon.interpolate import _same_star
    from irrephon.measurements import cover_wavevectors
    from benchmarks.reproduce_prb import _ibz, fluorite, mesh_q
    from irrephon.symmetry import space_group_operations

    crystal = fluorite()
    operations = space_group_operations(crystal)
    canonical = np.array([0.5, 0.5, 0.0])
    conventional = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=int)
    ibz = _ibz(crystal, mesh_q(2 * conventional))
    for arm in (np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.5]), np.array([0.5, 0.0, 0.5])):
        points = [arm if _same_star(q, canonical, operations) else q for q in ibz]
        _waves, chosen = cover_wavevectors(crystal, points)
        evaluations = sum(2 * len(_waves[index].bundled.patterns) for index in chosen)
        assert evaluations == 12


def test_triclinic_gamma_needs_three_displacements():
    from irrephon.measurements import select_patterns
    from irrephon.structure import Crystal
    from irrephon.supercell import cells_in_supercell, minimum_supercell
    from irrephon.symmetry import space_group_operations

    lattice = np.array([[1.0, 0.2, 0.1], [0.0, 1.3, 0.15], [0.0, 0.0, 0.8]])
    crystal = Crystal(lattice.T, ["A", "B"], np.array([[0.0, 0.0, 0.0], [0.17, 0.31, 0.44]]), np.array([12.0, 16.0]))
    assert len(space_group_operations(crystal)) == 1
    q = np.zeros(3)
    basis = derivative_basis_of(crystal, q)
    assert len(basis) == 6
    found = select_patterns([(q, basis)], cells_in_supercell(minimum_supercell(q).astype(float)))
    assert len(found.patterns) == 3
    assert found.rank == 6


def test_monatomic_gamma_is_an_empty_measurement():
    from irrephon.measurements import cover_wavevectors
    from irrephon.structure import Crystal

    crystal = Crystal(np.eye(3), ["Na"], np.array([[0.0, 0.0, 0.0]]), np.array([22.99]))
    waves, chosen = cover_wavevectors(crystal, [np.zeros(3), np.array([0.5, 0.0, 0.0])])
    gamma = next(wave for wave in waves if np.max(np.abs(wave.q)) < 1e-8)
    assert gamma.n_derivatives == 0
    assert gamma.alone.patterns == ()
    assert chosen


def test_rutile_mesh_has_a_finite_cover():
    from irrephon.measurements import cover_wavevectors
    from benchmarks.reproduce_prb import _ibz, mesh_q
    from irrephon.structure import Crystal

    u = 0.305
    lattice = np.diag([4.594, 4.594, 2.959])
    frac = np.mod(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [u, u, 0.0],
                [-u, -u, 0.0],
                [0.5 + u, 0.5 - u, 0.5],
                [0.5 - u, 0.5 + u, 0.5],
            ]
        ),
        1.0,
    )
    crystal = Crystal(lattice, ["Ti", "Ti", "O", "O", "O", "O"], frac, np.array([47.867, 47.867, 15.999, 15.999, 15.999, 15.999]))
    waves, chosen = cover_wavevectors(crystal, _ibz(crystal, mesh_q(2 * np.eye(3, dtype=int))))
    assert waves and chosen
    assert all(wave.bundled.rank == wave.bundled.expected for wave in waves)


def test_recovery_accepts_an_empty_gamma_and_a_partial_mesh():
    from irrephon.measurements import realspace_recovery_error, reconstruction_error, select_patterns
    from irrephon.structure import Crystal
    from irrephon.supercell import cells_in_supercell, minimum_supercell

    lattice = np.array([[3.0, 0.3, 0.4], [0.0, 4.0, 0.6], [0.0, 0.0, 5.0]])
    crystal = Crystal(lattice, ["Na"], np.array([[0.0, 0.0, 0.0]]), np.array([22.99]))
    points = [np.zeros(3), np.array([0.5, 0.0, 0.0]), np.array([0.25, 0.0, 0.0])]
    waves, chosen = cover_from_points(crystal, points)
    assert sum(2 * len(waves[index].bundled.patterns) for index in chosen) == 10
    for wave in waves:
        if not wave.bundled.patterns:
            continue
        group = [(arm, derivative_basis_of(crystal, arm)) for arm in wave.arms]
        cells = cells_in_supercell(wave.supercell.astype(float))
        assert reconstruction_error(group, cells, list(wave.bundled.patterns)) < 1e-8
        assert realspace_recovery_error(crystal, wave.supercell, group, list(wave.bundled.patterns)) < 1e-8
    supercell = minimum_supercell(points[2])
    assert abs(round(np.linalg.det(supercell))) == 4
    joint = select_patterns(
        [(q, derivative_basis_of(crystal, q)) for q in points],
        cells_in_supercell(supercell.astype(float)),
    )
    assert len(joint.patterns) == 3 and joint.rank == 12
    assert realspace_recovery_error(
        crystal,
        supercell,
        [(q, derivative_basis_of(crystal, q)) for q in points],
        list(joint.patterns),
    ) < 1e-8
    try:
        reconstruction_error([(points[1], derivative_basis_of(crystal, points[1]))], cells_in_supercell(supercell.astype(float)), [])
    except ValueError as error:
        assert "nonempty" in str(error)
    else:
        raise AssertionError("an empty displacement list reported a successful recovery")


def test_pool_patterns_have_unit_maximum_displacement():
    from irrephon.measurements import _pool

    for vector in _pool(18, 12):
        peak = float(np.max(np.linalg.norm(vector.reshape(-1, 3), axis=1)))
        assert abs(peak - 1.0) < 1e-8


def cover_from_points(crystal, points):
    from irrephon.measurements import cover_wavevectors

    return cover_wavevectors(crystal, points)


def derivative_basis_of(crystal, q):
    from irrephon.fitting import derivative_basis

    return derivative_basis(crystal, q)


@needs_phonopy
def test_stored_graphene_forces_superpose_onto_the_joint_pattern():
    import json
    from pathlib import Path

    from irrephon.fitting import derivative_basis
    from irrephon.measurements import best_planar_pattern
    from irrephon.supercell import cells_in_supercell

    root = Path(__file__).resolve().parents[1] / "dft" / "graphene"
    if not (root / "forces.json").is_file() or not (root / "k_forces.json").is_file():
        return
    import sys

    sys.path.insert(0, str(root))
    import fit_derivatives as direct

    crystal = direct.reference._load(json.loads((root / "forces.json").read_text())["cells"]["p"])["crystal"]
    k_cell = direct.reference._load(json.loads((root / "k_forces.json").read_text())["cells"]["k"])
    groups = [
        (direct.GAMMA, derivative_basis(crystal, direct.GAMMA)),
        (direct.K_POINT, derivative_basis(crystal, direct.K_POINT)),
    ]
    cells = cells_in_supercell(direct.K_MATRIX.astype(float))
    pattern = best_planar_pattern(groups, cells).patterns[0]
    origin = next(index for index, cell in enumerate(cells) if np.all(cell == 0))
    weights = (float(pattern[origin, 0, 0]), float(pattern[origin, 0, 2]))
    sites = direct._sites(crystal, k_cell["crystal"].cartesian)
    response = weights[0] * direct._central_difference(k_cell, "xp", "xm")
    response = response + weights[1] * direct._central_difference(k_cell, "zp", "zm")
    stored = {
        "x": direct._central_difference(k_cell, "xp", "xm"),
        "z": direct._central_difference(k_cell, "zp", "zm"),
    }
    for q in (direct.GAMMA, direct.K_POINT):
        separate = direct._fit_one(
            crystal,
            q,
            [direct._extract(direct._unit_pattern(len(sites), axis), sites, q, 3) for axis in (0, 2)],
            [direct._extract(stored[name], sites, q, 3) for name in ("x", "z")],
        )
        combined_pattern = weights[0] * direct._unit_pattern(len(sites), 0) + weights[1] * direct._unit_pattern(len(sites), 2)
        combined = direct._fit_one(
            crystal,
            q,
            [direct._extract(combined_pattern, sites, q, 3)],
            [direct._extract(response, sites, q, 3)],
        )
        assert combined["rank"] == separate["rank"]
        for (name, value), (other, reference) in zip(combined["derivatives"], separate["derivatives"]):
            assert name == other
            assert abs(value - reference) < 1e-4

@needs_phonopy
def test_lo_to_matches_phonopy_gonze():
    from phonopy import Phonopy
    from phonopy.harmonic.dynamical_matrix import DynamicalMatrixGL
    from phonopy.physical_units import get_physical_units
    from phonopy.structure.atoms import PhonopyAtoms

    from irrephon.dynamical import Pair
    from irrephon.nac import NAC_FACTOR_VASP

    units = get_physical_units()
    assert abs(NAC_FACTOR_VASP - units.Hartree * units.Bohr) < 1e-12
    edge = 5.64
    lattice = 0.5 * edge * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    masses = np.array([22.989769, 35.453])
    crystal = Crystal(lattice=lattice.T, species=["Na", "Cl"], frac=frac, masses=masses)
    born = np.zeros((2, 3, 3))
    born[0] = 1.1 * np.eye(3)
    born[1] = -born[0]
    dielectric = 2.3 * np.eye(3)
    spring = 3.0 * np.eye(3)
    pairs = [Pair(0, 0, np.zeros(3), spring), Pair(1, 1, np.zeros(3), spring)]
    supercell = 2 * np.eye(3, dtype=int)
    atoms = PhonopyAtoms(symbols=["Na", "Cl"], cell=lattice, scaled_positions=frac, masses=masses)
    phonopy_cell = Phonopy(atoms, supercell_matrix=supercell, primitive_matrix="P")
    count = len(phonopy_cell.supercell)
    force_constants = np.zeros((count, count, 3, 3))
    for atom, index in enumerate(phonopy_cell.primitive.p2s_map):
        force_constants[int(index), int(index)] = spring
    reference = DynamicalMatrixGL(
        phonopy_cell.supercell,
        phonopy_cell.primitive,
        force_constants,
        nac_params={"born": born, "dielectric": dielectric, "factor": units.Hartree * units.Bohr},
        num_G_points=3000,
    )
    points = [
        np.zeros(3),
        np.array([0.13, -0.07, 0.04]),
        np.array([0.5, 0.0, 0.0]),
        np.array([0.25, 0.25, 0.0]),
        np.array([0.001, 0.0, 0.0]),
    ]
    direction = np.array([1.0, 0.0, 0.0])
    spectrum = phonon_spectrum(
        crystal,
        pairs,
        points,
        born=born,
        dielectric=dielectric,
        q_direction=direction,
        supercell=supercell,
        n_g=3000,
    )
    for point, result in zip(points, spectrum):
        reference.run(point, direction if np.max(np.abs(point)) < 1e-8 else None)
        theirs = np.sort(np.linalg.eigvalsh(reference.dynamical_matrix).real)
        ours = np.sort(np.linalg.eigvalsh(result.dynamical).real)
        assert np.max(np.abs(theirs - ours)) < 1e-8, (point, theirs, ours)
    along_y = phonon_spectrum(
        crystal, pairs, [np.zeros(3)], born=born, dielectric=dielectric,
        q_direction=np.array([0.0, 1.0, 0.0]), supercell=supercell,
    )[0]
    assert np.max(np.abs(np.sort(spectrum[0].frequencies) - np.sort(along_y.frequencies))) < 1e-8
    # No direction: the mesh dipole cancels and Γ is the original force constants.
    plain = phonon_spectrum(crystal, pairs, [np.zeros(3)])[0]
    cancelled = phonon_spectrum(
        crystal, pairs, [np.zeros(3)], born=born, dielectric=dielectric, supercell=supercell,
    )[0]
    assert np.max(np.abs(np.sort(plain.frequencies) - np.sort(cancelled.frequencies))) < 1e-8
    # Charge-neutral Born charges, no short-range spring: five branches stay at zero
    # and the longitudinal optic branch is the direction term.
    split = phonon_spectrum(
        crystal, [], [np.zeros(3)], born=born, dielectric=dielectric,
        q_direction=direction, supercell=np.eye(3, dtype=int),
    )[0]
    ordered = np.sort(np.linalg.eigvalsh(split.dynamical).real)
    assert np.max(np.abs(ordered[:5])) < 1e-8
    volume = abs(np.linalg.det(crystal.lattice))
    prefactor = NAC_FACTOR_VASP * 4.0 * np.pi / volume / 2.3
    charges = np.array([1.1, -1.1])
    longitudinal = prefactor * np.outer(charges, charges) / np.sqrt(np.outer(masses, masses))
    assert abs(ordered[5] - np.max(np.linalg.eigvalsh(longitudinal))) < 1e-8
    try:
        phonon_spectrum(crystal, pairs, [np.zeros(3)], dielectric=dielectric)
    except ValueError as error:
        assert "born" in str(error)
    else:
        raise AssertionError("a dielectric without Born charges was accepted")


@needs_phonopy
def test_lo_to_on_a_low_symmetry_cell():
    from phonopy import Phonopy
    from phonopy.harmonic.dynamical_matrix import DynamicalMatrixGL
    from phonopy.physical_units import get_physical_units
    from phonopy.structure.atoms import PhonopyAtoms

    from irrephon.dynamical import Pair

    lattice = np.array([[3.2, 0.15, 0.0], [0.05, 4.1, 0.2], [0.0, -0.1, 5.3]])
    frac = np.array([[0.02, 0.01, 0.0], [0.21, 0.33, 0.44], [0.55, 0.12, 0.71]])
    masses = np.array([20.0, 24.0, 16.0])
    species = ["Na", "Mg", "O"]
    crystal = Crystal(lattice=lattice.T, species=species, frac=frac, masses=masses)
    born = np.zeros((3, 3, 3))
    born[0] = np.array([[1.2, 0.05, 0.0], [0.02, 1.0, 0.01], [0.0, 0.0, 0.8]])
    born[1] = np.array([[0.4, 0.0, 0.0], [0.0, 0.5, -0.03], [0.01, 0.0, 0.6]])
    born[2] = -(born[0] + born[1])
    dielectric = np.array([[2.2, 0.1, 0.0], [0.1, 2.5, 0.05], [0.0, 0.05, 3.1]])
    springs = [np.diag([3.0, 1.5, 0.7]), np.diag([2.0, 2.2, 0.4]), np.diag([1.0, 0.8, 2.5])]
    pairs = [Pair(atom, atom, np.zeros(3), spring) for atom, spring in enumerate(springs)]
    supercell = np.diag([2, 1, 2])
    atoms = PhonopyAtoms(symbols=species, cell=lattice, scaled_positions=frac, masses=masses)
    phonopy_cell = Phonopy(atoms, supercell_matrix=supercell, primitive_matrix="P")
    count = len(phonopy_cell.supercell)
    force_constants = np.zeros((count, count, 3, 3))
    for atom, index in enumerate(phonopy_cell.primitive.p2s_map):
        force_constants[int(index), int(index)] = springs[atom]
    units = get_physical_units()
    reference = DynamicalMatrixGL(
        phonopy_cell.supercell,
        phonopy_cell.primitive,
        force_constants,
        nac_params={"born": born, "dielectric": dielectric, "factor": units.Hartree * units.Bohr},
        num_G_points=3000,
    )
    point = np.array([0.17, -0.11, 0.23])
    result = phonon_spectrum(
        crystal, pairs, [point, np.zeros(3)], born=born, dielectric=dielectric,
        q_direction=np.array([0.2, -0.5, 0.7]), supercell=supercell, n_g=3000,
    )
    for index, q in enumerate((point, np.zeros(3))):
        reference.run(q, np.array([0.2, -0.5, 0.7]) if index else None)
        theirs = np.sort(np.linalg.eigvalsh(reference.dynamical_matrix).real)
        ours = np.sort(np.linalg.eigvalsh(result[index].dynamical).real)
        assert np.max(np.abs(theirs - ours)) < 1e-6, (q, np.max(np.abs(theirs - ours)))


def test_dipole_sum_is_complete_in_elongated_cells():
    """Phonopy before 4.15 lost reciprocal vectors in such face-centred cells."""
    from irrephon.nac import _wavevectors

    for a, b, c in ((3.0, 18.0, 18.0), (3.0, 6.0, 33.0), (4.0, 4.0, 4.0)):
        lattice = 0.5 * np.array([[0.0, a, a], [b, 0.0, b], [c, c, 0.0]])
        reciprocal = np.linalg.inv(lattice.T)
        for q in (np.zeros(3), np.array([0.4, 0.1, -0.3])):
            cutoff = 1.2
            # The conventional reciprocal lattice is orthogonal, so its box is exhaustive.
            box = [np.arange(-np.ceil(2 * x), np.ceil(2 * x) + 1) for x in (a, b, c)]
            hkl = np.stack(np.meshgrid(*box, indexing="ij"), axis=-1).reshape(-1, 3)
            hkl = hkl[np.all(hkl % 2 == hkl[:, :1] % 2, axis=1)]
            wave = hkl / np.array([a, b, c]) + reciprocal @ q
            expected = np.sum(np.sum(wave**2, axis=1) < cutoff**2)
            found = np.rint((_wavevectors(q, reciprocal, lattice, cutoff) - reciprocal @ q) @ lattice).astype(int)
            assert len(np.unique(found, axis=0)) == len(found) == expected, (a, b, c, q)


def _rutile():
    u = 0.305
    lattice = np.diag([4.594, 4.594, 2.959])
    frac = np.mod(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [u, u, 0.0],
                [-u, -u, 0.0],
                [0.5 + u, 0.5 - u, 0.5],
                [0.5 - u, 0.5 + u, 0.5],
            ]
        ),
        1.0,
    )
    masses = np.array([47.867, 47.867, 15.999, 15.999, 15.999, 15.999])
    return Crystal(lattice, ["Ti", "Ti", "O", "O", "O", "O"], frac, masses)


def _neutral_diagonal(crystal, longitudinal, transverse=None):
    if transverse is None:
        transverse = longitudinal
    counts = {}
    for name in crystal.species:
        counts[name] = counts.get(name, 0) + 1
    # One independent charge for the first species; the other species share the opposite.
    names = list(dict.fromkeys(crystal.species))
    charge = np.diag([transverse, transverse, longitudinal])
    born = np.zeros((crystal.n_atoms, 3, 3))
    per_other = counts[names[0]] / (crystal.n_atoms - counts[names[0]])
    for atom, name in enumerate(crystal.species):
        born[atom] = charge if name == names[0] else -per_other * charge
    return born


def test_directional_gamma_on_polar_and_nonsymmorphic_crystals():
    from benchmarks.reproduce_prb import fluorite

    cases = [
        (_wurtzite(), np.diag([3.7, 3.7, 3.8]), [0.0, 0.0, 1.0], np.diag([2.0, 2.0, 2.1])),
        (_rutile(), np.diag([6.0, 6.0, 7.5]), [0.0, 0.0, 1.0], np.diag([2.2, 2.2, 2.6])),
        (_rutile(), np.diag([6.0, 6.0, 7.5]), [1.0, 0.0, 0.0], np.diag([2.2, 2.2, 2.6])),
        (fluorite(), 2.5 * np.eye(3), [1.0, 1.0, 0.0], 2.2 * np.eye(3)),
        (fluorite(), 2.5 * np.eye(3), [1.0, 0.0, 0.0], 2.2 * np.eye(3)),
    ]
    # The fourth and fifth entries pass an isotropic tensor; _neutral_diagonal builds it per species.
    built = []
    for crystal, dielectric, direction, prototype in cases:
        if prototype.shape == (3, 3) and np.allclose(prototype, prototype[0, 0] * np.eye(3)):
            born = _neutral_diagonal(crystal, float(prototype[0, 0]))
        else:
            born = _neutral_diagonal(crystal, float(prototype[2, 2]), float(prototype[0, 0]))
        built.append((crystal, born, dielectric, direction))
    for crystal, born, dielectric, direction in built:
        result = phonon_spectrum(
            crystal, [], [np.zeros(3)], born=born, dielectric=dielectric,
            q_direction=direction, supercell=np.eye(3, dtype=int),
        )[0]
        acoustic = []
        for axis in range(3):
            vector = np.zeros(3 * crystal.n_atoms)
            vector[axis::3] = 1.0
            acoustic.append(vector / np.linalg.norm(vector))
        for block in result.derivatives:
            for column in range(block.basis.shape[1]):
                vector = block.basis[:, column]
                assert max(abs(np.vdot(mode, vector)) for mode in acoustic) < 1e-6


def test_nac_mesh_is_real_for_large_and_polar_cells():
    from irrephon.nac import NonanalyticCorrection

    lattice = np.array([[3.2, 0.15, 0.0], [0.05, 4.1, 0.2], [0.0, -0.1, 5.3]]).T
    frac = np.array([[0.02, 0.01, 0.0], [0.21, 0.33, 0.44], [0.55, 0.12, 0.71]])
    born = np.zeros((3, 3, 3))
    born[0] = np.array([[1.2, 0.05, 0.0], [0.02, 1.0, 0.01], [0.0, 0.0, 0.8]])
    born[1] = np.array([[0.4, 0.0, 0.0], [0.0, 0.5, -0.03], [0.01, 0.0, 0.6]])
    born[2] = -(born[0] + born[1])
    dielectric = np.array([[2.2, 0.1, 0.0], [0.1, 2.5, 0.05], [0.0, 0.05, 3.1]])
    crystal = Crystal(lattice, ["Na", "Mg", "O"], frac, np.array([20.0, 24.0, 16.0]))
    correction = NonanalyticCorrection(crystal, born, dielectric)
    assert correction.translation_residual(np.array([0.2, -0.5, 0.7])) < 1e-8
    q = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
    forward = correction.matrix(q)
    assert np.linalg.norm(correction.matrix(-q) - forward.conj()) < 1e-8
    assert np.linalg.norm(correction.matrix(np.array([2.0 / 3.0, 2.0 / 3.0, 0.0])) - forward.conj()) < 1e-8
    assert np.linalg.norm(correction.matrix(q + np.array([1.0, -2.0, 3.0])) - forward) < 1e-8
    for supercell in (3 * np.eye(3), 4 * np.eye(3)):
        correction.remove_from_pairs([], supercell)
    wurtzite = _wurtzite()
    zinc = _neutral_diagonal(wurtzite, 2.1, 2.0)
    polar = NonanalyticCorrection(wurtzite, zinc, np.diag([3.7, 3.7, 3.8]))
    k = np.array([1.0 / 3.0, 1.0 / 3.0, 0.0])
    block = polar.matrix(k)
    assert np.linalg.norm(polar.matrix(np.array([2.0 / 3.0, 2.0 / 3.0, 0.0])) - block.conj()) < 1e-8
    phonon_spectrum(
        wurtzite, [], [np.zeros(3), k], born=zinc, dielectric=np.diag([3.7, 3.7, 3.8]),
        q_direction=[0.0, 0.0, 1.0], supercell=np.diag([3, 3, 2]),
    )


def test_lo_branch_approaches_gamma_without_a_gap():
    edge = 5.64
    lattice = 0.5 * edge * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    crystal = Crystal(lattice.T, ["Na", "Cl"], np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), np.array([22.989769, 35.453]))
    born = np.zeros((2, 3, 3))
    born[0] = 1.1 * np.eye(3)
    born[1] = -born[0]
    dielectric = 2.3 * np.eye(3)
    limit = phonon_spectrum(
        crystal, [], [np.zeros(3)], born=born, dielectric=dielectric,
        q_direction=[1.0, 0.0, 0.0], supercell=np.eye(3, dtype=int),
    )[0]
    target = float(np.max(np.linalg.eigvalsh(limit.dynamical).real))
    for qx in (1e-4, 3e-5, 1e-5, 1e-6):
        result = phonon_spectrum(
            crystal, [], [[qx, 0.0, 0.0]], born=born, dielectric=dielectric, supercell=np.eye(3, dtype=int),
        )[0]
        assert abs(float(np.max(np.linalg.eigvalsh(result.dynamical).real)) - target) < 1e-5


def test_nac_rejects_bad_charges_and_a_missing_supercell():
    edge = 5.64
    lattice = 0.5 * edge * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    crystal = Crystal(lattice.T, ["Na", "Cl"], np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), np.array([22.989769, 35.453]))
    born = np.zeros((2, 3, 3))
    born[0] = 1.1 * np.eye(3)
    born[1] = -born[0]
    dielectric = 2.3 * np.eye(3)
    try:
        phonon_spectrum(crystal, [], [np.zeros(3)], born=born, dielectric=dielectric)
    except ValueError as error:
        assert "supercell" in str(error)
    else:
        raise AssertionError("Born charges without a supercell or short_range were accepted")
    try:
        phonon_spectrum(crystal, [], [np.zeros(3)], q_direction=[1.0, 0.0, 0.0])
    except ValueError as error:
        assert "q_direction" in str(error)
    else:
        raise AssertionError("a direction without Born charges was accepted")
    tilted = born.copy()
    tilted[0] = 1.12 * np.eye(3)
    tilted[1] = -1.10 * np.eye(3)
    try:
        phonon_spectrum(crystal, [], [np.zeros(3)], born=tilted, dielectric=dielectric, short_range=True)
    except ValueError as error:
        assert "neutral" in str(error)
    else:
        raise AssertionError("non-neutral Born charges were accepted")
    anisotropic = born.copy()
    anisotropic[0] = np.diag([1.1, 1.1, 1.2])
    anisotropic[1] = -anisotropic[0]
    try:
        phonon_spectrum(crystal, [], [np.zeros(3)], born=anisotropic, dielectric=dielectric, short_range=True)
    except ValueError as error:
        assert "Born" in str(error)
    else:
        raise AssertionError("cubic-symmetry-breaking Born charges were accepted")


def test_reciprocal_shells_do_not_follow_the_lattice_basis():
    from irrephon.nac import NonanalyticCorrection

    lattice = np.array([[3.2, 0.15, 0.0], [0.05, 4.1, 0.2], [0.0, -0.1, 5.3]]).T
    frac = np.array([[0.02, 0.01, 0.0], [0.21, 0.33, 0.44], [0.55, 0.12, 0.71]])
    born = np.zeros((3, 3, 3))
    born[0] = np.array([[1.2, 0.05, 0.0], [0.02, 1.0, 0.01], [0.0, 0.0, 0.8]])
    born[1] = np.array([[0.4, 0.0, 0.0], [0.0, 0.5, -0.03], [0.01, 0.0, 0.6]])
    born[2] = -(born[0] + born[1])
    dielectric = np.array([[2.2, 0.1, 0.0], [0.1, 2.5, 0.05], [0.0, 0.05, 3.1]])
    masses = np.array([20.0, 24.0, 16.0])
    reference = NonanalyticCorrection(Crystal(lattice, ["Na", "Mg", "O"], frac, masses), born, dielectric)
    gamma = reference.matrix(np.zeros(3))
    for shear in (4, 8):
        transform = np.array([[1.0, shear, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        moved = Crystal(
            lattice @ transform,
            ["Na", "Mg", "O"],
            np.mod(np.linalg.solve(transform, frac.T).T, 1.0),
            masses,
        )
        other = NonanalyticCorrection(moved, born, dielectric).matrix(np.zeros(3))
        assert np.linalg.norm(other - gamma) < 1e-8


def test_default_dipole_sum_is_converged_on_a_4x4x4_supercell():
    from irrephon.dynamical import force_constant_matrix
    from irrephon.nac import NonanalyticCorrection

    lattice = 2.82 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    crystal = Crystal(lattice, ["Na", "Cl"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    born = np.array([1.1 * np.eye(3), -1.1 * np.eye(3)])
    q = np.array([0.13, -0.07, 0.04])
    results = {}
    for cells in (2, 4):
        for n_g in (300, 3000):
            nac = NonanalyticCorrection(crystal, born, 2.3 * np.eye(3), n_g=n_g)
            remainder = nac.remove_from_pairs([], cells * np.eye(3, dtype=int))
            results[cells, n_g] = nac.matrix(q) + force_constant_matrix(crystal, remainder, q)
    error = {n: np.abs(results[n, 300] - results[n, 3000]).max() for n in (2, 4)}
    # The part missing from a short sum must fit inside the supercell.
    assert error[4] < 1e-8 < 1e-6 < error[2], error


@needs_phonopy
def test_gamma_nac_matrix_matches_phonopy_after_the_cell_phase():
    from phonopy import Phonopy
    from phonopy.harmonic.dynamical_matrix import DynamicalMatrixGL
    from phonopy.physical_units import get_physical_units
    from phonopy.structure.atoms import PhonopyAtoms

    edge = 5.64
    lattice = 0.5 * edge * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    masses = np.array([22.989769, 35.453])
    crystal = Crystal(lattice.T, ["Na", "Cl"], frac, masses)
    born = np.zeros((2, 3, 3))
    born[0] = 1.1 * np.eye(3)
    born[1] = -born[0]
    dielectric = 2.3 * np.eye(3)
    supercell = 2 * np.eye(3, dtype=int)
    atoms = PhonopyAtoms(symbols=["Na", "Cl"], cell=lattice, scaled_positions=frac, masses=masses)
    phonopy_cell = Phonopy(atoms, supercell_matrix=supercell, primitive_matrix="P")
    count = len(phonopy_cell.supercell)
    force_constants = np.zeros((count, count, 3, 3))
    units = get_physical_units()
    reference = DynamicalMatrixGL(
        phonopy_cell.supercell,
        phonopy_cell.primitive,
        force_constants,
        nac_params={"born": born, "dielectric": dielectric, "factor": units.Hartree * units.Bohr},
        num_G_points=3000,
    )
    q = np.array([0.13, -0.07, 0.04])
    ours = phonon_spectrum(
        crystal, [], [np.zeros(3), q], born=born, dielectric=dielectric,
        q_direction=[1.0, 0.0, 0.0], supercell=supercell, n_g=3000,
    )
    for point, result, direction in ((np.zeros(3), ours[0], np.array([1.0, 0.0, 0.0])), (q, ours[1], None)):
        reference.run(point, direction)
        phase = np.exp(2j * np.pi * frac @ point)
        gauge = np.repeat(phase, 3)
        aligned = result.dynamical * np.conj(gauge)[:, None] * gauge[None, :]
        assert np.linalg.norm(aligned - reference.dynamical_matrix) < 1e-8


def test_asr_repair_follows_the_space_group_and_the_origin():
    from irrephon.nac import NonanalyticCorrection, _symmetrize_tensors

    crystal = _p21()
    seed = np.zeros((4, 3, 3))
    seed[0] = np.array([[1.4, 0.35, 0.1], [0.05, 0.8, 0.2], [0.0, 0.15, 1.3]])
    dielectric = np.diag([3.2, 2.7, 4.1])
    # Filling a whole orbit from one atom changes charges by about 1 e.
    # symmetrize_tensors rejects that; the symmetry check uses the projection.
    try:
        NonanalyticCorrection(crystal, seed, dielectric, symmetrize_tensors=True)
    except ValueError as error:
        assert "atom order" in str(error)
    else:
        raise AssertionError("a one-atom Born seed was accepted")
    born, dielectric, _adjustment = _symmetrize_tensors(crystal, seed, dielectric, 1e-5)
    phonon_spectrum(
        crystal, [], [[0.0, 0.2, 0.0]], born=born, dielectric=dielectric,
        short_range=True, symmetrize_tensors=True,
    )
    lattice = np.array([[3.2, 0.15, 0.0], [0.05, 4.1, 0.2], [0.0, -0.1, 5.3]]).T
    frac = np.array([[0.02, 0.01, 0.0], [0.21, 0.33, 0.44], [0.55, 0.12, 0.71]])
    born = np.zeros((3, 3, 3))
    born[0] = np.array([[1.2, 0.05, 0.0], [0.02, 1.0, 0.01], [0.0, 0.0, 0.8]])
    born[1] = np.array([[0.4, 0.0, 0.0], [0.0, 0.5, -0.03], [0.01, 0.0, 0.6]])
    born[2] = -(born[0] + born[1])
    dielectric = np.array([[2.2, 0.1, 0.0], [0.1, 2.5, 0.05], [0.0, 0.05, 3.1]])
    masses = np.array([20.0, 24.0, 16.0])
    q = np.array([0.17, -0.11, 0.23])
    original = Crystal(lattice, ["Na", "Mg", "O"], frac, masses)
    wrapped = Crystal(lattice, ["Na", "Mg", "O"], np.mod(frac + np.array([0.6, 0.0, 0.0]), 1.0), masses)
    for kwargs in ({"short_range": True}, {"supercell": np.eye(3, dtype=int)}):
        first = phonon_spectrum(original, [], [q], born=born, dielectric=dielectric, **kwargs)[0]
        second = phonon_spectrum(wrapped, [], [q], born=born, dielectric=dielectric, **kwargs)[0]
        gap = np.max(np.abs(np.sort(np.linalg.eigvalsh(first.dynamical).real) - np.sort(np.linalg.eigvalsh(second.dynamical).real)))
        assert gap < 1e-8
    assert NonanalyticCorrection(original, born, dielectric).translation_residual() < 1e-8


def test_nonzero_q_does_not_use_the_gamma_direction():
    from benchmarks.reproduce_prb import fluorite

    wurtzite = _wurtzite()
    born = _neutral_diagonal(wurtzite, 2.1, 2.0)
    dielectric = np.diag([3.7, 3.7, 3.8])
    bare = phonon_spectrum(
        wurtzite, [], [[5e-6, 0.0, 0.0]], born=born, dielectric=dielectric, supercell=np.eye(3, dtype=int),
    )[0]
    directed = phonon_spectrum(
        wurtzite, [], [[5e-6, 0.0, 0.0]], born=born, dielectric=dielectric,
        q_direction=[0.0, 0.0, 1.0], supercell=np.eye(3, dtype=int),
    )[0]
    assert np.max(np.abs(np.sort(bare.frequencies) - np.sort(directed.frequencies))) < 1e-8
    edge = 5.64
    lattice = 0.5 * edge * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    crystal = Crystal(lattice.T, ["Na", "Cl"], np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), np.array([22.989769, 35.453]))
    sodium = np.zeros((2, 3, 3))
    sodium[0] = 1.1 * np.eye(3)
    sodium[1] = -sodium[0]
    limit = phonon_spectrum(
        crystal, [], [np.zeros(3)], born=sodium, dielectric=2.3 * np.eye(3),
        q_direction=[1.0, 0.0, 0.0], supercell=np.eye(3, dtype=int),
    )[0]
    target = float(np.max(np.linalg.eigvalsh(limit.dynamical).real))
    for qx in (1e-6, 1e-8, 1e-9):
        result = phonon_spectrum(
            crystal, [], [[qx, 0.0, 0.0]], born=sodium, dielectric=2.3 * np.eye(3),
            q_direction=[0.0, 0.0, 1.0], supercell=np.eye(3, dtype=int),
        )[0]
        assert abs(float(np.max(np.linalg.eigvalsh(result.dynamical).real)) - target) < 1e-6
        assert sum(block.basis.shape[1] for block in result.derivatives) == 6
    host = fluorite()
    springs = central_force_model(host, bond=float(np.linalg.norm(host.cartesian[1] - host.cartesian[0])), stiffness=1.0, cutoff_pad=0.2)
    charges = _neutral_diagonal(host, 2.2)
    for direction in (np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])):
        phonon_spectrum(host, springs, [9e-6 * direction], born=charges, dielectric=2.5 * np.eye(3), supercell=np.eye(3, dtype=int))
        phonon_spectrum(host, springs, [9e-6 * direction])


def test_axis_selection_uses_the_cartesian_direction():
    from irrephon.spectra import _axis_representation

    lattice = 4.0 * np.eye(3)
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    masses = np.array([132.905, 35.453])
    born = np.zeros((2, 3, 3))
    born[0] = 1.2 * np.eye(3)
    born[1] = -born[0]
    for shear in (0, 5, 10):
        transform = np.array([[1.0, float(shear), 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        crystal = Crystal(lattice @ transform, ["Cs", "Cl"], np.mod(np.linalg.solve(transform, frac.T).T, 1.0), masses)
        operations, _matrices = _axis_representation(crystal, np.array([1.0, 0.0, 0.0]), 1e-5)
        reference = np.linalg.inv(crystal.lattice.T) @ np.array([1.0, 0.0, 0.0])
        reference = reference / np.linalg.norm(reference)
        for operation in operations:
            image = np.linalg.inv(crystal.lattice.T) @ (operation.rotation.T @ np.array([1.0, 0.0, 0.0]))
            image = image / np.linalg.norm(image)
            assert np.linalg.norm(image - reference) < 1e-8 or np.linalg.norm(image + reference) < 1e-8
        phonon_spectrum(
            crystal, [], [np.zeros(3)], born=born, dielectric=2.4 * np.eye(3),
            q_direction=[1.0, 0.0, 0.0], supercell=np.eye(3, dtype=int),
        )


def test_small_charge_imbalance_can_be_projected_out():
    from irrephon.nac import NonanalyticCorrection

    edge = 5.64
    lattice = 0.5 * edge * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    crystal = Crystal(lattice.T, ["Na", "Cl"], np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), np.array([22.989769, 35.453]))
    born = np.zeros((2, 3, 3))
    born[0] = 1.11 * np.eye(3)
    born[1] = -1.10 * np.eye(3)
    dielectric = 2.3 * np.eye(3)
    try:
        NonanalyticCorrection(crystal, born, dielectric)
    except ValueError as error:
        assert "0.01" in str(error)
    else:
        raise AssertionError("a 0.01 e charge imbalance was accepted")
    correction = NonanalyticCorrection(crystal, born, dielectric, symmetrize_tensors=True)
    assert np.linalg.norm(correction.adjustment["charge"]) > 1e-4
    assert correction.adjustment["charge"].shape == (3, 3)
    assert correction.translation_residual([1.0, 0.0, 0.0]) < 1e-8


def _nacl():
    edge = 5.64
    lattice = 0.5 * edge * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    crystal = Crystal(lattice.T, ["Na", "Cl"], np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), np.array([22.989769, 35.453]))
    born = np.zeros((2, 3, 3))
    born[0] = 1.1 * np.eye(3)
    born[1] = -born[0]
    return crystal, born, 2.3 * np.eye(3)


def test_oblique_approach_to_gamma_keeps_the_little_group():
    from irrephon.spectra import _axis_representation

    crystal, born, dielectric = _nacl()
    bond = float(np.linalg.norm(crystal.cartesian[1] - crystal.cartesian[0]))
    springs = central_force_model(crystal, bond=bond, stiffness=1.0, cutoff_pad=0.05)
    previous = None
    for scale in (9e-6, 1e-5, 2e-5, 6e-5, 1.1e-3):
        q = scale * np.array([1.0, 0.02, 0.0])
        operations, _matrices = _axis_representation(crystal, q, 1e-5, both_signs=False, wavevector=q)
        assert len(operations) == 2
        result = phonon_spectrum(
            crystal, [], [q], born=born, dielectric=dielectric, supercell=np.eye(3, dtype=int),
        )[0]
        phonon_spectrum(crystal, springs, [q])
        values = np.sort(np.linalg.eigvalsh(result.dynamical).real)
        assert sum(block.basis.shape[1] for block in result.derivatives) == 6
        if previous is not None:
            assert np.max(np.abs(values - previous)) < 1e-4
        previous = values


def test_acoustic_repair_follows_the_lattice_and_tied_bonds():
    from irrephon.interpolate import _shortest_images

    lattice = np.array([[3.2, 0.15, 0.0], [0.05, 4.1, 0.2], [0.0, -0.1, 5.3]]).T
    frac = np.array([[0.02, 0.01, 0.0], [0.21, 0.33, 0.44], [0.55, 0.12, 0.71]])
    born = np.zeros((3, 3, 3))
    born[0] = np.array([[1.2, 0.05, 0.0], [0.02, 1.0, 0.01], [0.0, 0.0, 0.8]])
    born[1] = np.array([[0.4, 0.0, 0.0], [0.0, 0.5, -0.03], [0.01, 0.0, 0.6]])
    born[2] = -(born[0] + born[1])
    dielectric = np.array([[2.2, 0.1, 0.0], [0.1, 2.5, 0.05], [0.0, 0.05, 3.1]])
    masses = np.array([20.0, 24.0, 16.0])
    q = np.array([0.13, 0.21, 0.17])
    reference = None
    for shear in (0, 8, 12, 16):
        transform = np.array([[1.0, float(shear), 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        moved = Crystal(lattice @ transform, ["Na", "Mg", "O"], np.mod(np.linalg.solve(transform, frac.T).T, 1.0), masses)
        images = _shortest_images(moved, np.eye(3), np.zeros(3), 0, 1)
        assert len(images) == 1
        bond = moved.lattice @ (images[0] + moved.frac[1] - moved.frac[0])
        assert abs(float(np.linalg.norm(bond)) - 2.794835281371695) < 1e-8
        # M^T q is the same Cartesian wave vector. The reduced label alone is not.
        result = phonon_spectrum(
            moved, [], [transform.T @ q], born=born, dielectric=dielectric, short_range=True,
        )[0]
        values = np.sort(np.linalg.eigvalsh(result.dynamical).real)
        if reference is None:
            reference = values
        else:
            assert np.max(np.abs(values - reference)) < 1e-8
    assert abs(float(images[0][0])) > 4

    orthorhombic = np.diag([4.0, 5.0, 6.0])
    positions = np.array([[0.0, 0.0, 0.0], [0.5, 0.1, 0.2], [0.2, 0.7, 0.4]])
    original = Crystal(orthorhombic, ["A", "B", "C"], positions, masses)
    tied = _shortest_images(original, np.eye(3), np.zeros(3), 0, 1)
    assert len(tied) == 2
    swapped = Crystal(orthorhombic, ["B", "A", "C"], positions[[1, 0, 2]], masses[[1, 0, 2]])
    point = np.array([0.17, -0.11, 0.23])
    first = phonon_spectrum(original, [], [point], born=born, dielectric=dielectric, short_range=True)[0]
    second = phonon_spectrum(
        swapped, [], [point], born=born[[1, 0, 2]], dielectric=dielectric, short_range=True,
    )[0]
    gap = np.max(np.abs(np.sort(np.linalg.eigvalsh(first.dynamical).real) - np.sort(np.linalg.eigvalsh(second.dynamical).real)))
    assert gap < 1e-8


def test_direction_scale_does_not_change_the_gamma_limit():
    crystal, born, dielectric = _nacl()
    plain = phonon_spectrum(crystal, [], [np.array([0.2, 0.1, 0.0])])[0]
    assert plain.tensor_adjustment is None
    unit = phonon_spectrum(
        crystal, [], [np.zeros(3)], born=born, dielectric=dielectric,
        q_direction=[1.0, 0.0, 0.0], supercell=np.eye(3, dtype=int),
    )[0]
    tiny = phonon_spectrum(
        crystal, [], [np.zeros(3)], born=born, dielectric=dielectric,
        q_direction=[1e-9, 0.0, 0.0], supercell=np.eye(3, dtype=int),
    )[0]
    unit_eigenvalue = float(np.max(np.linalg.eigvalsh(unit.dynamical).real))
    tiny_eigenvalue = float(np.max(np.linalg.eigvalsh(tiny.dynamical).real))
    assert abs(unit_eigenvalue - tiny_eigenvalue) < 1e-12
    assert abs(unit_eigenvalue - 0.152189697) < 1e-8
    assert unit.tensor_adjustment["charge"].shape == (3, 3)
    try:
        phonon_spectrum(
            crystal, [], [np.zeros(3)], born=born, dielectric=dielectric,
            q_direction=[0.0, 0.0, 0.0], supercell=np.eye(3, dtype=int),
        )
    except ValueError as error:
        assert "zero" in str(error)
    else:
        raise AssertionError("a zero q_direction was accepted")


def test_large_tensor_edits_are_not_silent():
    import warnings

    from benchmarks.reproduce_prb import fluorite

    crystal = fluorite()
    born = _neutral_diagonal(crystal, 2.2)
    dielectric = 2.5 * np.eye(3)
    quiet = born.copy()
    quiet[0] = quiet[0] + 0.02 * np.eye(3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = phonon_spectrum(
            crystal, [], [np.zeros(3)], born=quiet, dielectric=dielectric,
            q_direction=[1.0, 0.0, 0.0], supercell=np.eye(3, dtype=int), symmetrize_tensors=True,
        )[0]
    assert not [item for item in caught if "Born charge" in str(item.message)]
    assert result.tensor_adjustment["born"] < 0.05
    assert result.tensor_adjustment["charge"].shape == (3, 3)
    mild = born.copy()
    mild[0] = mild[0] + 0.2 * np.eye(3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warned = phonon_spectrum(
            crystal, [], [np.zeros(3)], born=mild, dielectric=dielectric,
            q_direction=[1.0, 0.0, 0.0], supercell=np.eye(3, dtype=int), symmetrize_tensors=True,
        )[0]
    messages = [str(item.message) for item in caught if "Born charge" in str(item.message)]
    assert len(messages) == 1
    assert warned.tensor_adjustment["born"] > 0.05
    assert warned.tensor_adjustment["born"] < 0.3
    added = born.copy()
    added[0] = added[0] + np.eye(3)
    try:
        phonon_spectrum(
            crystal, [], [np.zeros(3)], born=added, dielectric=dielectric,
            q_direction=[1.0, 0.0, 0.0], supercell=np.eye(3, dtype=int), symmetrize_tensors=True,
        )
    except ValueError as error:
        assert "0.333" in str(error)
    else:
        raise AssertionError("a 1 e charge edit was accepted")
    exchanged = born[[1, 0, 2]]
    try:
        phonon_spectrum(
            crystal, [], [np.zeros(3)], born=exchanged, dielectric=dielectric,
            q_direction=[1.0, 0.0, 0.0], supercell=np.eye(3, dtype=int), symmetrize_tensors=True,
        )
    except ValueError as error:
        assert "atom order" in str(error)
    else:
        raise AssertionError("Born charges in the wrong atom order were accepted")


def _check_wavevector_paths(crystal, q, result, order):
    from irrephon.fitting import derivative_basis

    ops, matrices = little_group_matrices(crystal, q)
    assert len(ops) == order, (q, len(ops))
    report = symmetry_report(crystal, q)
    assert report["irreps"] == [(b.label, b.dimension, b.multiplicity) for b in result.blocks]
    assert all(len(b.character) == order for b in result.blocks)
    assert sum(b.basis.shape[1] for b in result.derivatives) == 3 * crystal.n_atoms
    basis = derivative_basis(crystal, q)
    assert len(basis) == report["n_irreducible_derivatives"]
    for h in basis:
        assert all(np.linalg.norm(u @ h @ u.conj().T - h) < 1e-7 for u in matrices)
    direct = eigenvalues_to_thz(np.linalg.eigvalsh(result.dynamical))
    assert np.max(np.abs(np.sort(result.frequencies) - direct)) < 2e-6
    return report


def test_shared_oblique_little_group():
    crystal, born, dielectric = _nacl()
    points = [x * np.array([1., tilt, 0.]) for tilt in (0.02, 0.0002)
              for x in (1e-9, 1e-5, 2e-5, 0.00099, 0.001, 0.0011, 0.002)]
    polar = phonon_spectrum(crystal, [], points, born=born, dielectric=dielectric,
                            supercell=np.eye(3, dtype=int))
    for q, result, plain in zip(points, polar, phonon_spectrum(crystal, [], points)):
        report = _check_wavevector_paths(crystal, q, result, 2)
        assert report["irreps"] == [(b.label, b.dimension, b.multiplicity) for b in plain.blocks]
        assert report["n_irreducible_derivatives"] == 13  # real symmetric 4x4 and 2x2
        assert report["minimum_supercell"] is None


def test_exact_and_adjacent_zone_boundaries():
    crystal = diamond()
    pairs = central_force_model(crystal, bond=_diamond_bond(), stiffness=10.)
    for point, order in (([0., .5, .5], 16), ([.5, .5, .5], 12)):
        q = np.array(point)
        for offset in (np.zeros(3), np.array([2., -1., 1.])):
            exact = q + offset
            result = phonon_spectrum(crystal, pairs, [exact])[0]
            report = _check_wavevector_paths(crystal, exact, result, order)
            assert report["supercell_multiplicity"] == 2
            for sign in (-1, 1):
                near = exact + sign * 1e-9 * np.array([1., 3., 7.])
                adjacent = phonon_spectrum(crystal, pairs, [near])[0]
                report = _check_wavevector_paths(crystal, near, adjacent, 1)
                assert report["n_irreducible_derivatives"] == 21
                assert report["minimum_supercell"] is None


def test_time_reversal_at_and_next_to_a_half_integer():
    from irrephon.measurements import _row_weight

    # P1 has only the identity. It takes q to -q only at a TRIM.
    crystal = Crystal(
        [[3.0, 0.3, 0.2], [0.0, 3.5, 0.4], [0.0, 0.0, 4.0]],
        ["C", "Si"], [[0., 0., 0.], [0.37, 0.51, 0.63]], [12.011, 28.085],
    )
    for x in (0.5, 0.5 + 1e-10, 1e-9):
        q = np.array([x, 0., 0.])
        result = phonon_spectrum(crystal, [], [q])[0]
        report = _check_wavevector_paths(crystal, q, result, 1)
        # A real symmetric 6x6 matrix has 21 parameters, a Hermitian one 36.
        assert report["n_irreducible_derivatives"] == (21 if x == 0.5 else 36)
        assert report["supercell_multiplicity"] == (2 if x == 0.5 else None)
        assert _row_weight(q, "parseval") == (1.0 if x == 0.5 else np.sqrt(2.0))


def test_tensor_adjustment_uses_original_inputs():
    import warnings

    crystal, born, dielectric = _nacl()
    for project in (False, True):
        z, eps = born.copy(), dielectric.copy()
        z[0] += (0.02 if project else 1e-5) * np.eye(3)
        eps[0, 1] = 0.2 if project else 1e-9
        eps[1, 0] = -eps[0, 1]
        before_z, before_eps = z.copy(), eps.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = phonon_spectrum(crystal, [], [np.zeros(3)], born=z, dielectric=eps,
                                     short_range=True, symmetrize_tensors=project)[0]
        assert any("dielectric component" in str(w.message) for w in caught) == project
        edit = result.tensor_adjustment
        assert np.array_equal(z, before_z) and np.array_equal(eps, before_eps)
        assert abs(edit["dielectric"] - eps[0, 1]) < 1e-13
        assert abs(edit["born"] - (0.01 if project else 5e-6)) < 1e-13
        assert np.allclose(edit["charge"], z.sum(axis=0), atol=1e-13)


def test_roundoff_at_gamma_preserves_nac_and_translation_kernel():
    from irrephon.symmetry import is_gamma, is_time_reversal_invariant

    dust = 0.1 + 0.2 - 0.3
    points = np.array([[0., 0., 0.], [0., 0., dust], [np.nextafter(1., 0.), 0., 0.],
                       [1. + 1e-15, 0., 0.]])
    crystal = _wurtzite()
    for direction in (None, [1., 0., 0.]):
        results = phonon_spectrum(
            crystal, [], points, born=_neutral_diagonal(crystal, 2.1, 2.0),
            dielectric=np.diag([3.7, 3.7, 3.8]), q_direction=direction,
            supercell=np.eye(3, dtype=int),
        )
        for q, result in zip(points, results):
            assert is_gamma(q) and is_time_reversal_invariant(q)
            assert np.linalg.norm(result.dynamical - results[0].dynamical) < 1e-12
            assert sum(b.basis.shape[1] for b in result.derivatives) == 9
            assert symmetry_report(diamond(), q)["n_irreducible_derivatives"] == 1
    salt, born, dielectric = _nacl()
    ops = space_group_operations(salt)
    sweep = [np.array([1 + i * np.finfo(float).eps, 0., 0.]) for i in range(-32, 33)]
    for q in sweep:
        assert len(little_group(ops, q)) == (48 if is_gamma(q) else 6)
    for origin in (0., 1., 10.):
        for offset in (-1e-15, 1e-15, 1e-14, 5e-13, 2e-12, 1e-9):
            q = np.array([origin + offset, 0., 0.])
            assert is_gamma(q) == (abs(offset) < 1e-12)
            assert len(little_group(ops, q)) == (48 if abs(offset) < 1e-12 else 6)
    phonon_spectrum(salt, [], [sweep[i] for i in (31, 33, 40, 44, 52, 64)],
                    born=born, dielectric=dielectric, supercell=np.eye(3, dtype=int))


def test_arange_endpoint_uses_directional_gamma_limit():
    crystal = _wurtzite()
    endpoint = np.arange(-1., 0.025, 0.05)[-1]
    points = [[0., 0., 0.], [0., 0., endpoint], [0., 0., 1e-9]]
    for direction in (None, [1., 0., 0.]):
        gamma, path_end, finite = phonon_spectrum(
            crystal, [], points, born=_neutral_diagonal(crystal, 2.1, 2.0),
            dielectric=np.diag([3.7, 3.7, 3.8]), q_direction=direction,
            supercell=np.eye(3, dtype=int),
        )
        assert np.linalg.norm(path_end.dynamical - gamma.dynamical) < 1e-12
        assert np.linalg.norm(finite.dynamical - gamma.dynamical) > 1e-3


def test_nac_gamma_floor_is_periodic():
    crystal = _wurtzite()
    points = [[x + shift, 0., 0.] for x in (-1e-15, 1e-15, 1e-14, 1e-9) for shift in (0, 1, 10)]
    for direction in (None, [0., 0., 1.]):
        results = phonon_spectrum(
            crystal, [], points, born=_neutral_diagonal(crystal, 2.1, 2.0),
            dielectric=np.diag([3.7, 3.7, 3.8]), q_direction=direction,
            supercell=np.eye(3, dtype=int),
        )
        for i, result in enumerate(results):
            reference = results[0] if i < 9 else results[9]
            assert np.linalg.norm(result.dynamical - reference.dynamical) < 1e-12
            assert sum(b.basis.shape[1] for b in result.derivatives) == (9 if i < 9 else 12)


def test_supercell_integer_roundoff():
    from irrephon.supercell import minimum_supercell_waves
    from irrephon.symmetry import is_time_reversal_invariant

    for q, size in (([0.5, 0.1 + 0.2 - 0.3, 0.], 2), ([1e-13, .5, .5], 2),
                    ([np.nextafter(1., 0.), 0., 0.], 1)):
        assert is_time_reversal_invariant(q)
        for cell in (minimum_supercell(q), minimum_supercell_waves([q])):
            assert round(abs(np.linalg.det(cell))) == size
        assert symmetry_report(diamond(), q)["supercell_multiplicity"] == size


def test_tiny_direction_and_rounded_k_warning():
    import warnings

    crystal, born, dielectric = _nacl()
    results = [phonon_spectrum(crystal, [], [np.zeros(3)], born=born, dielectric=dielectric,
                               supercell=np.eye(3, dtype=int), q_direction=[s, 0., 0.])[0]
               for s in (1., 1e-15)]
    assert np.linalg.norm(results[0].dynamical - results[1].dynamical) < 1e-12
    host = _wurtzite()
    for value in (0.333333, 0.3333333333):
        point = np.array([value, value, 0.])
        for call in (lambda: symmetry_report(host, point), lambda: phonon_spectrum(host, [], [point])):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                call()
            assert any("1/3" in str(item.message) for item in caught)
        assert len(little_group(space_group_operations(host), point)) == 2
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Using the supplied q.*")
        assert symmetry_report(host, [1/3, 1/3, 0.])["supercell_multiplicity"] == 3


def test_large_dielectric_projection_is_visible():
    import warnings
    from irrephon.nac import NonanalyticCorrection

    crystal, born, dielectric = _nacl()
    for ratio in (1.06, 2.0):
        edited = dielectric.copy()
        edited[0, 0] *= ratio
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                NonanalyticCorrection(crystal, born, edited, symmetrize_tensors=True)
            except ValueError as exc:
                assert ratio == 2.0 and "dielectric" in str(exc)
            else:
                assert ratio == 1.06 and any("dielectric" in str(w.message) for w in caught)


if __name__ == "__main__":
    import inspect

    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and inspect.isfunction(value)]
    skipped = 0
    for test in tests:
        try:
            test()
        except unittest.SkipTest:
            skipped += 1
    print(f"ok {len(tests) - skipped}, skipped {skipped}")
