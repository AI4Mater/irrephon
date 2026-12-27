"""Phonons and anharmonicity from space-group irreducible derivatives.

Implements Fu et al., Phys. Rev. B 100, 014303 (2019), at harmonic, cubic and
general order. Little-group representations carry the phases of nonsymmorphic
translations, so every space group is supported.
"""

from .anharmonic.four_phonon import FourPhonon
from .anharmonic.gruneisen import StrainResponse, internal_response, relaxed_crystal
from .anharmonic.higher_strain import HigherStrainResponse, mode_strain
from .anharmonic.self_energy import SelfEnergy
from .anharmonic.transport import Transport
from .derivatives.design import design_order
from .derivatives.differences import central_difference, quadratic_tail
from .derivatives.interpolate import OrderInterpolator
from .derivatives.irreducible import SymmetryCoordinates, little_group_partners
from .derivatives.order import OrderMesh, invariant_counts
from .harmonic.bands import band_structure
from .harmonic.distortion import distortions, mode_patterns
from .harmonic.dos import density_of_states
from .harmonic.invariance import enforce_invariance, invariance_residual
from .harmonic.model import HarmonicModel
from .harmonic.nac import NacStrainPath
from .harmonic.scattering import phonon_scattering
from .harmonic.spectra import phonon_spectrum, symmetry_report
from .harmonic.thermal import thermal_properties
from .io.order import fit_order_manifest, read_order_plan, write_order_inputs
from .io.strain import read_strain, write_strain_inputs
from .symmetry.structure import Crystal

__version__ = "0.1.0"

__all__ = [
    "Crystal",
    "FourPhonon",
    "HarmonicModel",
    "HigherStrainResponse",
    "NacStrainPath",
    "OrderInterpolator",
    "OrderMesh",
    "SelfEnergy",
    "StrainResponse",
    "SymmetryCoordinates",
    "Transport",
    "band_structure",
    "central_difference",
    "density_of_states",
    "design_order",
    "distortions",
    "enforce_invariance",
    "fit_order_manifest",
    "internal_response",
    "invariance_residual",
    "invariant_counts",
    "little_group_partners",
    "mode_patterns",
    "mode_strain",
    "phonon_scattering",
    "phonon_spectrum",
    "quadratic_tail",
    "read_order_plan",
    "read_strain",
    "relaxed_crystal",
    "symmetry_report",
    "thermal_properties",
    "write_order_inputs",
    "write_strain_inputs",
]
