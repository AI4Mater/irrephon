"""Phonon spectrum at a list of wave vectors.

This is the N = 2 case of Fu et al.: each q in the irreducible zone is
reduced under its little group, the dynamical matrix becomes one Hermitian
block per irrep (the space-group irreducible derivatives), and the phonon
frequencies are the square roots of those blocks. The reported degeneracy
is the co-representation dimension whenever a space-group element sends q
to −q. That dimension is larger than the unitary irrep dimension when the
Herring indicator is 0 or −1.
"""

from __future__ import annotations

import numpy as np

from ..symmetry.labels import name_blocks
from ..symmetry.mechanical import cartesian_rotation, mechanical_matrix
from ..symmetry.operations import (
    clean_wavevector,
    is_gamma,
    space_group_operations,
    unit_direction,
    wavevector_operations,
)
from ..symmetry.reduce import assign_time_reversal, independent_quadratic_basis, reduce_representation
from ..symmetry.structure import Crystal
from ..symmetry.supercell import minimum_supercell
from .dynamical import (
    DerivativeBlock,
    Pair,
    QPointResult,
    assert_dynamical_symmetry,
    block_diagonalize,
    eigenvalues_to_thz,
    force_constant_matrix,
    little_group_matrices,
)


def phonon_spectrum(
    crystal: Crystal,
    pairs: list[Pair],
    q_points: np.ndarray,
    symprec: float = 1e-5,
    asr: str = "keep",
    symmetrize: bool = False,
    idealize: bool = False,
    born: np.ndarray | None = None,
    dielectric: np.ndarray | None = None,
    nac_factor: float | None = None,
    q_direction: np.ndarray | None = None,
    supercell: np.ndarray | None = None,
    short_range: bool = False,
    symmetrize_tensors: bool = False,
    n_g: int = 300,
    labels: str = "CDML",
) -> list[QPointResult]:
    """Phonons and their irreps at a list of wavevectors, with input checks.

    Use `HarmonicModel` for plain frequencies. This function also assigns
    irreps and can repair or reject imperfect force constants.

    `asr` is `keep`, `project`, or `strict`. Projection corrects the real-space
    on-site blocks so every wave vector, not only Γ, obeys the acoustic sum rule.
    `strict` rejects a nonzero real-space residual even when Γ is not requested.
    `symmetrize` averages the pairs over the space group and enforces
    Φ(κ, κ'; R) = Φ(κ', κ; −R)^T. `idealize` replaces a slightly distorted cell
    by the nearest symmetric lattice and Wyckoff positions, and moves pair
    cells by the integer wrap of each atom.

    `born` and `dielectric` add Gonze's reciprocal nonanalytic correction.
    Pass `supercell` when `pairs` are the full force constants of that cell.
    Pass `short_range=True` when the dipole was already removed. `q_direction`
    is the reduced-coordinate approach to Γ and is used only there. A nonzero
    q keeps its own direction. Labels at Γ then use the operations that preserve
    that axis and are serial numbers, with mechanical matrices evaluated at Γ, and the acoustic
    translations stay out of the derivative blocks. `symmetrize_tensors`
    projects the Born charges and the dielectric tensor onto the space group
    and removes the net charge. A Born component that moves by more than
    0.05 e warns; a move of more than 0.3 e raises, because that is no longer
    DFT noise. Dielectric edits above 2% of the input mean diagonal warn
    and edits above 10% raise. `tensor_adjustment` reports the maximum absolute component
    changes from the input tensors and the original Born sum. `nac_factor`
    defaults to the VASP value, Hartree times the Bohr radius.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    pairs
        List of `Pair` in eV/Å².
    q_points
        Reduced wavevectors, one per row.
    symprec
        Symmetry tolerance in Å.
    asr
        'keep', 'project' or 'strict'.
    symmetrize
        Average the force constants over the space group.
    idealize
        Remove small distortions of the cell.
    born, dielectric
        Tensors of a polar crystal.
    nac_factor
        Unit factor of the dipole term.
    q_direction
        Reduced approach direction to Γ. Polar crystals only, ignored at other points.
    supercell
        Supercell of full force constants.
    short_range
        True if the dipole was already removed.
    symmetrize_tensors
        Project the polar tensors onto the space group.
    n_g
        Approximate number of reciprocal vectors in the dipole sum. Raise it for
        small supercells, as explained in `NonanalyticCorrection`.
    labels
        Names of the irreps: 'CDML', 'Mulliken' for CDML names with Mulliken
        names at Γ such as 'T1u', 'BC' for the names of Bradley and Cracknell, or
        'Kovalev'.

    Returns
    -------
    list of QPointResult
        One entry per wavevector.
    """
    from ..symmetry.operations import idealize_crystal
    from .nac import NAC_FACTOR_VASP, NonanalyticCorrection
    from .realspace import enforce_acoustic_sum_rule, pair_acoustic_residual, reindex_pairs, symmetrize_force_constants

    if asr not in ("keep", "project", "strict"):
        raise ValueError("asr must be keep, project, or strict")
    if q_direction is not None and born is None:
        raise ValueError("q_direction requires born charges")
    if born is None and dielectric is not None:
        raise ValueError("dielectric was set without born charges")
    if idealize:
        crystal, shifts = idealize_crystal(crystal, symprec)
        pairs = reindex_pairs(pairs, shifts)
    if symmetrize:
        pairs = symmetrize_force_constants(crystal, pairs, symprec)
    residual = pair_acoustic_residual(pairs, crystal.n_atoms)
    if asr == "project":
        pairs = enforce_acoustic_sum_rule(pairs, crystal.n_atoms)
        residual = pair_acoustic_residual(pairs, crystal.n_atoms)
    correction = None
    if born is not None:
        if dielectric is None:
            raise ValueError("dielectric is required when born charges are set")
        if supercell is None and not short_range:
            raise ValueError("pass supercell, or short_range=True when the dipole was already removed")
        factor = NAC_FACTOR_VASP if nac_factor is None else nac_factor
        correction = NonanalyticCorrection(
            crystal, born, dielectric, factor, n_g=n_g, symprec=symprec, symmetrize_tensors=symmetrize_tensors
        )
        if supercell is not None:
            pairs = correction.remove_from_pairs(pairs, supercell)
        nac_residual = correction.translation_residual(q_direction)
        residual = max(residual, nac_residual)
    if asr == "strict" and residual > 1e-6:
        raise ValueError(f"acoustic sum rule residual is {residual}")
    q_points = np.atleast_2d(np.asarray(q_points, dtype=float))
    results = []
    for q in q_points:
        gamma = is_gamma(q)
        q_label = np.zeros(3) if gamma else clean_wavevector(q)
        phi = force_constant_matrix(crystal, pairs, q_label)
        direction = q_direction if gamma else None
        if correction is not None:
            phi = phi + correction.matrix(q_label, direction)
            phi = 0.5 * (phi + phi.conj().T)
        # Only a directional Γ limit restricts the parent group. At finite
        # q, time reversal must also see operations outside the little group.
        herring_group = None
        if direction is not None:
            herring_group, matrices = _axis_representation(crystal, direction, symprec)
        else:
            operations, matrices = little_group_matrices(crystal, q_label, symprec=symprec)
        dynamical = _mass_weight(crystal, phi)
        assert_dynamical_symmetry(dynamical, matrices)
        blocks = reduce_representation(matrices)
        if direction is None:
            name_blocks(blocks, crystal, q_label, operations, labels=labels, symprec=symprec)
        blocks = assign_time_reversal(
            blocks,
            matrices,
            q_label,
            crystal=crystal,
            operations=herring_group,
            symprec=symprec,
        )
        derivatives = _derivative_blocks(crystal, q_label, phi, matrices, blocks)
        reduced = block_diagonalize(dynamical, blocks)
        eigenvalues, names, vectors = _modes(reduced, blocks)
        results.append(
            QPointResult(
                q=q,
                frequencies=eigenvalues_to_thz(eigenvalues),
                eigenvectors=vectors,
                irreps=names,
                blocks=blocks,
                derivatives=derivatives,
                dynamical=dynamical,
                asr_residual=residual,
                tensor_adjustment=None if correction is None else correction.adjustment,
            )
        )
    return results


def symmetry_report(crystal: Crystal, q: np.ndarray, symprec: float = 1e-5, labels: str = "CDML") -> dict:
    """Irreps and number of irreducible derivatives at one wavevector.

    `irreps` lists (label, dimension, multiplicity) for the displacements at q.
    Labels are serial numbers. `n_irreducible_derivatives` counts the real
    parameters of the harmonic force constants at q. Other members of the star
    of q follow by symmetry and add none.

    `operations` lists the little group of q as `Operation` objects. For each
    label, `characters` holds the trace of the irrep matrix of every operation
    in the same order. The characters distinguish irreps of equal dimension.
    They include the phase exp(−2πi q·T) of a lattice translation T.

    At Γ, `optical_modes` lists (label, count, infrared, raman) for the irreps
    that hold optical modes. `count` is the number of optical frequencies. The
    flags tell whether symmetry allows first-order absorption and scattering.
    They say nothing about intensity. The entry is None at other wavevectors.

    Parameters
    ----------
    crystal
        Primitive cell as a `Crystal`.
    q
        Reduced wavevector, three numbers in units of the reciprocal primitive vectors.
    symprec
        Symmetry tolerance in Å.
    labels
        Names of the irreps: 'CDML', 'Mulliken' for CDML names with Mulliken
        names at Γ such as 'T1u', 'BC' for the names of Bradley and Cracknell, or
        'Kovalev'.

    Returns
    -------
    dict
        Irreps, operations and characters, derivative count, derivative basis
        and optical activity.

    Notes
    -----
    Force constants at q commute with the little group. By Schur's lemma an
    irrep of multiplicity m contributes one Hermitian m×m block. It holds
    m(m + 1)/2 real parameters if it can be chosen real. At Γ
    the uniform translations are removed first.

    The characters are those of the operations {W|w} themselves. The characters
    in `phonon_spectrum(...)[i].derivatives` contain the additional phase exp(2πi q·w).

    Examples
    --------
    >>> import numpy as np
    >>> from irrephon import Crystal, symmetry_report
    >>> nacl = Crystal(2.83 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    ...                ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]], [22.99, 35.45])
    >>> report = symmetry_report(nacl, [0.5, 0.5, 0])  # the X point
    >>> report["irreps"]  # name, dimension, multiplicity
    [('X3-', 1, 2), ('X5-', 2, 2)]
    >>> report["n_irreducible_derivatives"]
    6
    >>> len(report["operations"]), report["characters"]["X3-"].shape
    (16, (16,))
    """
    q = clean_wavevector(q)
    operations, matrices = little_group_matrices(crystal, q, symprec=symprec)
    blocks = name_blocks(
        reduce_representation(matrices), crystal, q, operations, labels=labels, symprec=symprec
    )
    blocks = assign_time_reversal(blocks, matrices, q, crystal=crystal, symprec=symprec)
    kernel = _acoustic_vectors(crystal) if is_gamma(q) else None
    hermitian_basis = independent_quadratic_basis(
        matrices,
        _q_to_minus_q(crystal, q, symprec),
        kernel_vectors=kernel,
    )
    # The matrices carry exp(2πi q·w). Without it the characters refer to {W|w} itself.
    phases = np.exp(-2j * np.pi * np.array([op.translation for op in operations]) @ q)
    try:
        cell = minimum_supercell(q)
        multiplicity = abs(int(round(np.linalg.det(cell))))
    except ValueError:
        cell = None
        multiplicity = None
    return {
        "q": np.asarray(q, dtype=float),
        "irreps": [(b.label, b.dimension, b.multiplicity) for b in blocks],
        "operations": operations,
        "characters": {b.label: b.character * phases for b in blocks},
        "n_irreducible_derivatives": len(hermitian_basis),
        "derivative_basis": hermitian_basis,
        "optical_modes": _optical_modes(crystal, operations, blocks) if is_gamma(q) else None,
        "minimum_supercell": cell,
        "supercell_multiplicity": multiplicity,
    }


def _optical_modes(crystal: Crystal, operations: list, blocks) -> list[tuple[str, int, bool, bool]]:
    """Optical copies of each irrep at Γ and whether they move like a vector or a symmetric tensor."""
    rotations = np.array([cartesian_rotation(crystal, op) for op in operations])
    vector = np.trace(rotations, axis1=1, axis2=2)
    tensor = (vector**2 + np.trace(rotations @ rotations, axis1=1, axis2=2)) / 2
    modes = []
    for block in blocks:
        # The character is that of a representation without phases, since q = 0.
        in_vector, in_tensor = (int(round(np.mean(block.character.conj() * c).real)) for c in (vector, tensor))
        # The acoustic modes are the vector itself.
        count = block.multiplicity - in_vector
        if count:
            modes.append((block.label, count, in_vector > 0, in_tensor > 0))
    return modes


def _mass_weight(crystal: Crystal, phi: np.ndarray) -> np.ndarray:
    weights = 1.0 / np.sqrt(np.repeat(crystal.masses, 3))
    return weights[:, None] * phi * weights[None, :]


def _axis_representation(
    crystal: Crystal,
    direction: np.ndarray,
    symprec: float,
    both_signs: bool = True,
    wavevector: np.ndarray | None = None,
) -> tuple[list, list[np.ndarray]]:
    """Operations whose Cartesian action preserves the axis of `direction`.

    The test is R q = ±q on Cartesian vectors, with no reciprocal-lattice
    translate. Folding an infinitesimal direction by a lattice vector accepts
    rotations that do not preserve the axis once the cell is sheared.
    At Γ both signs are symmetries of the directional dipole. A finite q
    keeps only the sign that leaves q itself fixed. Matrices are evaluated
    at `wavevector`, which is Γ unless the caller is labelling a tiny q.
    """
    if wavevector is not None and not both_signs:
        return little_group_matrices(crystal, wavevector, symprec)
    direction = unit_direction(direction)
    reciprocal = np.linalg.inv(crystal.lattice.T)
    reference = unit_direction(reciprocal @ direction)
    signs = (1.0, -1.0) if both_signs else (1.0,)
    evaluate = np.zeros(3) if wavevector is None else np.asarray(wavevector, dtype=float)
    kept = []
    matrices = []
    for operation in space_group_operations(crystal, symprec):
        image = unit_direction(reciprocal @ (operation.rotation.T @ direction))
        if not any(np.allclose(image, sign * reference, atol=1e-8) for sign in signs):
            continue
        kept.append(operation)
        matrices.append(mechanical_matrix(crystal, operation, evaluate, symprec=symprec))
    return kept, matrices


def _derivative_blocks(crystal, q, phi, matrices, blocks) -> list[DerivativeBlock]:
    """Unweighted Φ blocks, ordered and labelled as the full little-group irreps.

    At Γ the basis is the optical complement of the uniform translations.
    An irrep that lies entirely in that acoustic subspace is omitted.
    """
    q = np.asarray(q, dtype=float)
    at_gamma = is_gamma(q)
    if crystal.n_atoms == 1 and at_gamma:
        return []
    if not at_gamma:
        reduced = block_diagonalize(phi, blocks)
        # block_diagonalize returns only the first partner of each copy.
        # Reconstruction needs every partner column, which is block.basis.
        return [
            DerivativeBlock(block.label, block.character, block.multiplicity, matrix, block.basis)
            for block, (_label, matrix, _first_partner) in zip(blocks, reduced)
        ]
    optical = _optical_basis(crystal)
    restricted = [optical.T @ matrix @ optical for matrix in matrices]
    optical_blocks = reduce_representation(restricted)
    reduced = {
        id(block): item
        for block, item in zip(optical_blocks, block_diagonalize(optical.T @ phi @ optical, optical_blocks))
    }
    matched: list[DerivativeBlock] = []
    used: set[int] = set()
    for full in blocks:
        hit = None
        for index, optical_block in enumerate(optical_blocks):
            if index in used:
                continue
            if np.allclose(full.character, optical_block.character, atol=1e-5):
                hit = index
                break
        if hit is None:
            continue
        used.add(hit)
        optical_block = optical_blocks[hit]
        _label, matrix, _partners = reduced[id(optical_block)]
        matched.append(
            DerivativeBlock(
                label=full.label,
                character=full.character.copy(),
                multiplicity=optical_block.multiplicity,
                matrix=matrix,
                basis=optical @ optical_block.basis,
            )
        )
    if len(used) != len(optical_blocks):
        raise RuntimeError("an optical irrep did not match the full mechanical representation")
    return matched


def _optical_basis(crystal: Crystal) -> np.ndarray:
    """Orthonormal displacements orthogonal to the three uniform translations."""
    acoustic = np.column_stack(_acoustic_vectors(crystal))
    _u, singular, vh = np.linalg.svd(acoustic.T, full_matrices=True)
    rank = int(np.sum(singular > 1e-8))
    return vh[rank:].T


def _acoustic_vectors(crystal: Crystal) -> list[np.ndarray]:
    """Uniform Cartesian translations. Fu removes these from the Γ derivatives."""
    dim = 3 * crystal.n_atoms
    vectors = []
    for axis in range(3):
        vector = np.zeros(dim)
        vector[axis::3] = 1.0
        vectors.append(vector / np.linalg.norm(vector))
    return vectors


def _q_to_minus_q(crystal: Crystal, q: np.ndarray, symprec: float) -> np.ndarray | None:
    """Mechanical matrix of a space-group element with R q = −q + G, if one exists."""
    q = np.asarray(q, dtype=float)
    reversing = wavevector_operations(space_group_operations(crystal, symprec), q, reverse=True)
    if reversing:
        # The Bloch phase is evaluated at the destination wave vector.
        return mechanical_matrix(crystal, reversing[0], -q, symprec=symprec)
    return None


def _modes(reduced, blocks) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Frequencies, labels, and symmetry-adapted eigenvectors in the same order."""
    values: list[float] = []
    labels: list[str] = []
    vectors: list[np.ndarray] = []
    for block, (label, matrix, _partners) in zip(blocks, reduced):
        evals, evecs = np.linalg.eigh(matrix)
        dimension = block.dimension
        multiplicity = block.multiplicity
        for column, value in enumerate(evals):
            for partner in range(dimension):
                vector = np.zeros(block.basis.shape[0], dtype=complex)
                for copy in range(multiplicity):
                    vector += evecs[copy, column] * block.basis[:, copy * dimension + partner]
                norm = np.linalg.norm(vector)
                if norm > 0:
                    vector /= norm
                values.append(float(np.real(value)))
                labels.append(label)
                vectors.append(vector)
    order = np.argsort(values)
    stacked = np.column_stack([vectors[i] for i in order])
    return np.array(values)[order], [labels[i] for i in order], stacked
