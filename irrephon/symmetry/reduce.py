"""Reduce a unitary little-group representation.

The matrices may be an ordinary or a ray representation. The nonsymmorphic
phase is already inside them, so symmorphic and nonsymmorphic crystals take
the same path. A generic twirl

    H = Σ_g Γ(g) X Γ(g)†

commutes with every Γ(g). Its eigenspaces are irreducible (one copy each)
when X is generic: an eigenvalue belonging to an irrep of dimension d is
d-fold, because H acts as a scalar on the partner space of one copy.

Fu's second-order irreducible derivatives are the independent entries of the
m × m dynamical block of an irrep that occurs m times.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class IrrepBlock:
    """One irrep of a representation, with all its copies.

    Attributes
    ----------
    label
        Serial label '#1', '#2', … within this decomposition, or the standard
        name that `irrephon.symmetry.labels.name_blocks` finds.
    dimension
        Dimension of the irrep.
    multiplicity
        Number of copies.
    character
        Character for each input matrix.
    basis
        Orthonormal columns ordered by copy, then partner, in a fixed
        orientation that favours the Cartesian axes.
    corep_dimension
        Degeneracy including time reversal. 0 is replaced by `dimension`.
    """

    label: str
    dimension: int
    multiplicity: int
    character: np.ndarray
    basis: np.ndarray  # columns: copies concatenated, each copy has `dimension` partners
    corep_dimension: int = 0  # degeneracy including time reversal; 0 means `dimension`

    def __post_init__(self) -> None:
        if self.corep_dimension == 0:
            self.corep_dimension = self.dimension


def reduce_representation(matrices: list[np.ndarray], tol: float = 1e-6) -> list[IrrepBlock]:
    """Decompose a unitary, possibly projective, representation into irreps with aligned partners."""
    if not matrices:
        raise ValueError("empty little group")
    dim = matrices[0].shape[0]
    copies = _split(matrices, np.eye(dim, dtype=complex), tol, depth=0)
    characters = [np.array([np.trace(b.conj().T @ m @ b) for m in matrices]) for b in copies]
    copies = _align_partners(matrices, copies, characters)
    used = [False] * len(copies)
    blocks: list[IrrepBlock] = []
    serial = 1
    for i, chi in enumerate(characters):
        if used[i]:
            continue
        group = [copies[i]]
        used[i] = True
        for j in range(i + 1, len(copies)):
            if not used[j] and np.allclose(chi, characters[j], atol=1e-5):
                group.append(copies[j])
                used[j] = True
        group = _orient(matrices, _realify_copies(matrices, group))
        blocks.append(
            IrrepBlock(
                label=f"#{serial}",
                dimension=group[0].shape[1],
                multiplicity=len(group),
                character=chi,
                basis=np.concatenate(group, axis=1),
            )
        )
        serial += 1
    return blocks


def _split(matrices: list[np.ndarray], basis: np.ndarray, tol: float, depth: int) -> list[np.ndarray]:
    restricted = [basis.conj().T @ m @ basis for m in matrices]
    if depth > 12:
        raise RuntimeError("little-group representation did not reduce to irreps")
    twirl = _twirl(restricted, seed=depth + basis.shape[1])
    values, vectors = np.linalg.eigh(twirl)
    groups = _group(values, tol)
    children = [_orthonormalize(basis @ vectors[:, g]) for g in groups]
    if len(groups) == 1 or any(not _invariant(matrices, child, tol) for child in children):
        if _is_irreducible(restricted):
            return [basis]
        # Shared eigenvalue of two irreps, or several copies. Retwirl.
        if depth > 6:
            raise RuntimeError("little-group representation did not reduce to irreps")
        return _split(matrices, basis, tol, depth + 1)
    pieces: list[np.ndarray] = []
    for child in children:
        pieces.extend(_split(matrices, child, tol, depth + 1))
    return pieces


def _invariant(matrices: list[np.ndarray], basis: np.ndarray, tol: float) -> bool:
    """True when every little-group matrix maps the column space to itself."""
    projector = basis @ basis.conj().T
    for matrix in matrices:
        image = matrix @ basis
        leaked = image - projector @ image
        if np.linalg.norm(leaked) > 1e-5 * max(1.0, np.linalg.norm(image)):
            return False
    return True


def _align_partners(matrices: list[np.ndarray], copies: list[np.ndarray], characters: list[np.ndarray]) -> list[np.ndarray]:
    """Put every copy of one irrep in the same partner gauge.

    After this, column p of each copy transforms as the same row, which is
    what the Wigner–Eckart block of the dynamical matrix needs.
    """
    used = [False] * len(copies)
    aligned = list(copies)
    for i, chi in enumerate(characters):
        if used[i]:
            continue
        reference = copies[i]
        rho = [reference.conj().T @ m @ reference for m in matrices]
        used[i] = True
        for j in range(i + 1, len(copies)):
            if used[j] or not np.allclose(chi, characters[j], atol=1e-5):
                continue
            sigma = [copies[j].conj().T @ m @ copies[j] for m in matrices]
            gauge = _intertwiner(rho, sigma)
            aligned[j] = copies[j] @ gauge.conj().T
            used[j] = True
    return aligned


def _intertwiner(rho: list[np.ndarray], sigma: list[np.ndarray]) -> np.ndarray:
    """Unitary U with ρ(g) U = U σ(g). Exists when the two copies match."""
    dim = rho[0].shape[0]
    rows = []
    for r, s in zip(rho, sigma):
        rows.append(np.kron(np.eye(dim), r) - np.kron(s.T, np.eye(dim)))
    stacked = np.vstack(rows)
    real = np.vstack(
        [np.hstack([stacked.real, -stacked.imag]), np.hstack([stacked.imag, stacked.real])]
    )
    _u, singular, vh = _svd(real, full_matrices=True)
    rank = int(np.sum(singular > 1e-8 * max(singular[0], 1.0)))
    null = vh[rank:].T
    if null.shape[1] == 0:
        raise np.linalg.LinAlgError("no intertwiner")
    vec = null[: dim * dim, 0] + 1j * null[dim * dim :, 0]
    matrix = vec.reshape((dim, dim), order="F")
    u, _s, vh = _svd(matrix)
    return u @ vh


def _svd(matrix: np.ndarray, full_matrices: bool = True, compute_uv: bool = True):
    """SVD that zeros numerical dust. Accelerate can refuse a perfectly finite matrix."""
    array = np.asarray(matrix)
    if np.isrealobj(array):
        array = np.array(array, dtype=float, copy=True)
        tiny = np.abs(array) < 1e-14
        array[tiny] = 0.0
    try:
        return np.linalg.svd(array, full_matrices=full_matrices, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        jittered = np.array(array, copy=True)
        limit = min(jittered.shape)
        jittered[np.arange(limit), np.arange(limit)] += 1e-12
        return np.linalg.svd(jittered, full_matrices=full_matrices, compute_uv=compute_uv)


def _orient(matrices: list[np.ndarray], copies: list[np.ndarray]) -> list[np.ndarray]:
    """Fix the partners and copies, which symmetry leaves free up to a rotation.

    Unequal weights on the Cartesian components single out one orientation.
    Without this step, rounding in the linear algebra library chooses it, and
    the partners differ from one computer to another.
    """
    dim, size = copies[0].shape
    stack = np.array(copies)  # copy, component, partner
    real = all(np.linalg.norm((copies[0].conj().T @ m @ copies[0]).imag) <= 1e-6 for m in matrices)
    partners = _weighted_axes(lambda w: np.einsum("cip,ij,cjq->pq", stack.conj(), w, stack, optimize=True), dim, size, real)
    stack = stack @ partners
    first = stack[:, :, 0]
    mix = _weighted_axes(lambda w: first.conj() @ w @ first.T, dim, len(copies), False)
    stack = np.einsum("cd,cip->dip", mix, stack)
    for copy in stack:
        copy *= _pivot_phase(copy[:, 0]).conj()
    for partner in range(1, size):
        phase = _pivot_phase(stack[0, :, partner])
        if real:
            # Only a sign keeps the matrices of a real irrep real.
            phase = np.sign(phase.real if abs(phase.real) > 1e-6 else phase.imag)
        stack[:, :, partner] *= np.conj(phase)
    return list(stack)


def _weighted_axes(weigh, dim: int, size: int, real: bool) -> np.ndarray:
    """Eigenvectors of a weighted overlap, with weights that leave no degeneracy."""
    if size == 1:
        return np.eye(1)
    best = 0.0, None
    for weight in _weights(dim):
        matrix = weigh(weight)
        matrix = 0.5 * (matrix + matrix.conj().T)
        values, vectors = np.linalg.eigh(matrix.real if real else matrix)
        gap = np.min(np.diff(values)) / np.max(abs(values))
        if gap > 1e-2:
            return vectors[:, ::-1]
        if gap > best[0]:
            best = gap, vectors[:, ::-1]
    if best[0] < 1e-6:
        raise ValueError("cannot fix the orientation of the irrep partners")
    return best[1]


def _weights(dim: int):
    """Diagonal weights keep partners along the axes. Glides and screws can need the others."""
    index = np.arange(dim)
    diagonals = [np.diag((1.0 + index) ** -power) for power in (1.0, 0.7, 0.4, 1.3, 1.9)]
    yield from diagonals
    difference = index[:, None] - index
    for angle in (1.0, 2.0, 0.5):
        # Hermitian, with a phase that depends on the order of the components.
        yield diagonals[0] + np.exp(1j * angle * difference) / (1.0 + abs(difference) + np.minimum.outer(index, index))


def _pivot_phase(vector: np.ndarray) -> complex:
    """Phase of the first component that is not small."""
    value = vector[np.flatnonzero(abs(vector) > 0.37 * abs(vector).max())[0]]
    return value / abs(value)


def _realify_copies(matrices: list[np.ndarray], copies: list[np.ndarray]) -> list[np.ndarray]:
    """Put a real-type irrep in a real partner basis. Complex type is left unchanged."""
    if not copies:
        return copies
    rho = [copies[0].conj().T @ matrix @ copies[0] for matrix in matrices]
    transform = _realifying_unitary(rho)
    if transform is None:
        return copies
    return [copy @ transform for copy in copies]


def _realifying_unitary(rho: list[np.ndarray]) -> np.ndarray | None:
    dim = rho[0].shape[0]
    if all(np.linalg.norm(rep.imag) <= 1e-8 for rep in rho):
        return np.eye(dim, dtype=complex)
    try:
        intertwiner = _intertwiner(rho, [rep.conj() for rep in rho])
    except (np.linalg.LinAlgError, IndexError):
        return None
    product = intertwiner @ intertwiner.conj()
    scale = product[0, 0]
    if abs(scale) < 1e-8 or np.real(scale) <= 0:
        return None
    if not np.allclose(product, scale * np.eye(dim), atol=1e-5):
        return None
    symmetric = 0.5 * (intertwiner + intertwiner.T) / np.sqrt(scale)
    residual = max(np.linalg.norm(rep @ symmetric - symmetric @ rep.conj()) for rep in rho)
    if residual > 1e-5 or np.linalg.norm(symmetric) < 1e-8:
        return None
    unitary = _takagi_factor(symmetric)
    if unitary is None:
        return None
    realized = [unitary.conj().T @ rep @ unitary for rep in rho]
    if any(np.linalg.norm(rep.imag) > 1e-6 for rep in realized):
        return None
    return unitary


def _takagi_factor(symmetric: np.ndarray) -> np.ndarray | None:
    """Unitary U with S ≈ U Uᵀ for a complex symmetric S, when that factor is unitary."""
    dim = symmetric.shape[0]
    block = np.zeros((2 * dim, 2 * dim))
    block[:dim, :dim] = symmetric.real
    block[:dim, dim:] = symmetric.imag
    block[dim:, :dim] = symmetric.imag
    block[dim:, dim:] = -symmetric.real
    _values, vectors = np.linalg.eigh(block)
    order = np.argsort(_values)[::-1]
    vectors = vectors[:, order[:dim]]
    unitary = vectors[:dim, :] + 1j * vectors[dim:, :]
    for column in range(dim):
        norm = np.linalg.norm(unitary[:, column])
        if norm < 1e-10:
            return None
        unitary[:, column] /= norm
    if np.linalg.norm(unitary.conj().T @ unitary - np.eye(dim)) > 1e-5:
        return None
    return unitary


def assign_time_reversal(
    blocks: list[IrrepBlock],
    matrices: list[np.ndarray],
    q: np.ndarray,
    crystal=None,
    operations=None,
    symprec: float = 1e-5,
    tol: float = 1e-6,
) -> list[IrrepBlock]:
    """Record the degeneracy that includes time reversal.

    The Herring sum runs over every space-group element g that sends q to −q,
    including an element outside the little group when −q is not itself
    equivalent to q. Each term is the cell-phased character of g², multiplied
    by the Bloch phase of the lattice vector factored out of that square.
    The fractional translation left inside the mechanical matrices is only a
    projective gauge: it cancels in Γ D Γ†, and it does not cancel in
    tr(ρ(g)²). An indicator near +1 leaves the unitary dimension unchanged.
    An indicator near 0 or −1 doubles it. With no operation sending q to −q,
    the partner lives at a different wave vector and the degeneracy at q is
    the unitary dimension.
    """
    if crystal is None:
        raise ValueError("assign_time_reversal needs the crystal to drop the translation gauge")
    from .mechanical import mechanical_matrix
    from .operations import clean_wavevector, little_group, space_group_operations, wavevector_operations

    q = clean_wavevector(q)

    if operations is None:
        operations = space_group_operations(crystal, symprec)
    reversing = wavevector_operations(operations, q, reverse=True)
    if not reversing:
        for block in blocks:
            block.corep_dimension = block.dimension
        return blocks
    if len(reversing) != len(matrices):
        raise RuntimeError(
            f"found {len(reversing)} operations sending q to -q, but the little group has {len(matrices)}"
        )
    little = little_group(operations, q)
    cell_matrices = {
        id(operation): mechanical_matrix(crystal, operation, q, translation_phase="cell", symprec=symprec)
        for operation in little
    }
    # spglib can return a translation 1e-8 away from an integer. Squaring then
    # stores 0.99999999, whose 8-digit key is not the listed 0. Match modulo 1
    # and keep the integer as part of the Bloch phase.
    match_tol = max(tol, min(float(symprec), 1e-3))
    order = len(little)
    for block in blocks:
        indicator = _herring_indicator(block, reversing, little, cell_matrices, q, match_tol)
        block.corep_dimension = _corep_dimension(block.dimension, indicator, order)
    return blocks


def _corep_dimension(dimension: int, indicator: float, order: int) -> int:
    value = indicator / max(order, 1)
    nearest = min((-1.0, 0.0, 1.0), key=lambda candidate: abs(candidate - value))
    if abs(value - nearest) > 0.25:
        raise RuntimeError(f"Frobenius-Schur indicator {value} is not -1, 0, or 1")
    return dimension if nearest > 0.5 else 2 * dimension


def _herring_indicator(block: IrrepBlock, operations, little, cell_matrices: dict, q: np.ndarray, tol: float) -> float:
    """Sum of e^{-2π i q·t} χ(g²) over elements that send q to −q.

    g² = {E|t} g_reduced. The translation phase is required: χ of the reduced
    square alone is the dimension whenever g² is a lattice translation, and
    that is not the Herring indicator. χ is the cell-phased little-group character.
    g_reduced is the listed little-group element whose translation agrees modulo
    1. The integer that relates the two representatives is added to t.
    """
    partner = block.basis[:, : block.dimension]
    total = 0j
    for operation in operations:
        matched, lattice = _match_reduced_square(operation, little, tol)
        character = np.trace(partner.conj().T @ cell_matrices[id(matched)] @ partner)
        phase = np.exp(-2j * np.pi * np.dot(q, np.asarray(lattice, dtype=float)))
        total += phase * character
    return float(np.real(total))


def _match_reduced_square(operation, little, tol: float):
    """Listed little-group representative of g², and the lattice vector in g² = {E|t} g_reduced."""
    from .operations import match_operation

    square, lattice = operation @ operation
    try:
        matched, nearest = match_operation(square, little, tol)
    except KeyError:
        raise RuntimeError("the square of an operation sending q to -q is not in the little group") from None
    return matched, np.asarray(lattice, dtype=int) + nearest


def _twirl(matrices: list[np.ndarray], seed: int) -> np.ndarray:
    """Deterministic probe. The same little group always splits the same way."""
    dim = matrices[0].shape[0]
    seed_matrix = np.zeros((dim, dim), dtype=complex)
    state = int(seed) + 1
    for i in range(dim):
        for j in range(i, dim):
            state = (1103515245 * state + 12345) % 2**31
            real = ((state % 1000) - 500) / 500.0
            state = (1103515245 * state + 12345) % 2**31
            imag = ((state % 1000) - 500) / 500.0
            seed_matrix[i, j] = real + 1j * imag
            if i != j:
                seed_matrix[j, i] = np.conjugate(seed_matrix[i, j])
    seed_matrix = 0.5 * (seed_matrix + seed_matrix.conj().T)
    twirl = np.zeros((dim, dim), dtype=complex)
    for matrix in matrices:
        twirl += matrix @ seed_matrix @ matrix.conj().T
    twirl /= len(matrices)
    return 0.5 * (twirl + twirl.conj().T)


def _is_irreducible(matrices: list[np.ndarray]) -> bool:
    """Mean of |χ|² over the group, which is Σ m² and equals one for a single irrep."""
    return float(np.mean([abs(np.trace(m)) ** 2 for m in matrices])) < 1.5


def independent_quadratic_basis(
    matrices: list[np.ndarray],
    conjugator: np.ndarray | None = None,
    kernel_vectors: list[np.ndarray] | None = None,
    tol: float = 1e-7,
) -> list[np.ndarray]:
    """Real basis of Φ(q) = Σ c_a H_a(q) allowed by the little group.

    Each H_a is Hermitian. `conjugator` is Γ(g, −q) for an operation that
    sends q to −q, enforcing Γ(g, −q) H Γ(g, −q)† = H*. Vectors in
    `kernel_vectors` are forced into the kernel, which removes uniform
    translations at Γ. Generators start in the multiplicity space of each
    irrep, so the constraint matrix is sized by Σ m² rather than (3n)².
    """
    blocks = reduce_representation(matrices, tol=max(tol, 1e-6))
    basis = _isotypic_generators(blocks)
    if conjugator is not None and basis:
        basis = _restrict_basis(
            basis,
            lambda element: conjugator @ element @ conjugator.conj().T - element.conj(),
            tol,
        )
    for vector in kernel_vectors or []:
        if basis:
            basis = _restrict_basis(basis, lambda element, vector=vector: element @ vector, tol)
    return basis


def _isotypic_generators(blocks: list[IrrepBlock]) -> list[np.ndarray]:
    """Hermitian matrices B (F ⊗ I_d) B† for every real parameter of each F."""
    generators: list[np.ndarray] = []
    for block in blocks:
        dimension = block.dimension
        multiplicity = block.multiplicity
        for row in range(multiplicity):
            generators.append(_lift_multiplicity(block.basis, _hermitian_unit(multiplicity, row, row, real=True), dimension))
        for row in range(multiplicity):
            for col in range(row + 1, multiplicity):
                generators.append(_lift_multiplicity(block.basis, _hermitian_unit(multiplicity, row, col, real=True), dimension))
                generators.append(_lift_multiplicity(block.basis, _hermitian_unit(multiplicity, row, col, real=False), dimension))
    return generators


def _hermitian_unit(multiplicity: int, row: int, col: int, real: bool) -> np.ndarray:
    matrix = np.zeros((multiplicity, multiplicity), dtype=complex)
    if row == col:
        matrix[row, row] = 1.0
        return matrix
    if real:
        matrix[row, col] = matrix[col, row] = 1.0
    else:
        matrix[row, col] = 1j
        matrix[col, row] = -1j
    return matrix


def _lift_multiplicity(basis: np.ndarray, block: np.ndarray, dimension: int) -> np.ndarray:
    """Embed a multiplicity matrix as the same block on every partner."""
    multiplicity = block.shape[0]
    width = basis.shape[1]
    embedded = np.zeros((width, width), dtype=complex)
    for partner in range(dimension):
        index = [copy * dimension + partner for copy in range(multiplicity)]
        embedded[np.ix_(index, index)] = block
    lifted = basis @ embedded @ basis.conj().T
    return 0.5 * (lifted + lifted.conj().T)


def _restrict_basis(basis: list[np.ndarray], residual, tol: float) -> list[np.ndarray]:
    columns = []
    for element in basis:
        value = np.asarray(residual(element))
        columns.append(np.concatenate([np.real(value).ravel(), np.imag(value).ravel()]))
    stacked = np.column_stack(columns)
    # A wide constraint matrix has a right nullspace larger than min(m, n).
    # full_matrices=False drops those vectors and can report zero derivatives.
    _u, singular, vh = _svd(stacked, full_matrices=stacked.shape[0] < stacked.shape[1])
    if singular.size == 0:
        return basis
    rank = int(np.sum(singular > tol * max(float(singular[0]), 1.0)))
    kept = []
    for row in vh[rank:]:
        element = sum(coeff * generator for coeff, generator in zip(row, basis))
        kept.append(0.5 * (element + element.conj().T))
    return kept


def _group(values: np.ndarray, tol: float) -> list[np.ndarray]:
    order = np.argsort(values.real)
    groups: list[list[int]] = []
    for idx in order:
        if not groups or abs(values[idx] - values[groups[-1][0]]) > 10 * tol:
            groups.append([int(idx)])
        else:
            groups[-1].append(int(idx))
    return [np.array(g, dtype=int) for g in groups]


def _orthonormalize(basis: np.ndarray) -> np.ndarray:
    q, _r = np.linalg.qr(basis)
    return q[:, : basis.shape[1]]
