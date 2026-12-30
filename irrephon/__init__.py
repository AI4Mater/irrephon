"""Phonons and anharmonicity from space-group irreducible derivatives.

Implements Fu et al., Phys. Rev. B 100, 014303 (2019), at harmonic, cubic and
general order. Little-group representations carry the phases of nonsymmorphic
translations, so every space group is supported.
"""

from .anharmonic.corrected import corrected_free_energy
from .anharmonic.curvature import free_energy_curvature
from .anharmonic.effective import fit_force_constants
from .anharmonic.elastic import design_strains, fit_strain_energy
from .anharmonic.four_phonon import FourPhonon
from .anharmonic.free_energy import anharmonic_properties
from .anharmonic.gruneisen import StrainResponse, internal_response, relaxed_crystal
from .anharmonic.higher_strain import HigherStrainResponse, mode_strain
from .anharmonic.joint_fit import fit_anharmonic_force_constants
from .anharmonic.quasiharmonic import Quasiharmonic, StrainedPhonons, VibrationalFreeEnergy
from .anharmonic.renormalized import scph_from_force_constants, shifted_phonons
from .anharmonic.sampling import free_energy_landscape, sampled_free_energy, switched_free_energy
from .anharmonic.self_energy import SelfEnergy
from .anharmonic.strain_expansion import StrainExpansion
from .anharmonic.thermal_average import scph_from_forces, thermal_displacements
from .anharmonic.transport import Transport
from .derivatives.design import design_order
from .derivatives.differences import central_difference, quadratic_tail
from .derivatives.interpolate import OrderInterpolator
from .derivatives.irreducible import SymmetryCoordinates, little_group_partners
from .derivatives.lone import design_lone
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
from .io.elastic import read_elastic, write_elastic_inputs
from .io.order import fit_order_manifest, read_order_plan, write_order_inputs
from .io.strain import read_strain, write_strain_inputs
from .symmetry.labels import latex_symbol, standard_setting
from .symmetry.path import BandPath, band_path, standard_cells
from .symmetry.structure import Crystal

__version__ = "0.2.0"

__all__ = [
    "Crystal",
    "FourPhonon",
    "HarmonicModel",
    "HigherStrainResponse",
    "NacStrainPath",
    "OrderInterpolator",
    "OrderMesh",
    "Quasiharmonic",
    "SelfEnergy",
    "StrainExpansion",
    "StrainResponse",
    "StrainedPhonons",
    "SymmetryCoordinates",
    "Transport",
    "VibrationalFreeEnergy",
    "BandPath",
    "anharmonic_properties",
    "band_path",
    "band_structure",
    "central_difference",
    "corrected_free_energy",
    "density_of_states",
    "design_lone",
    "design_order",
    "design_strains",
    "distortions",
    "enforce_invariance",
    "fit_anharmonic_force_constants",
    "fit_force_constants",
    "fit_order_manifest",
    "fit_strain_energy",
    "free_energy_curvature",
    "free_energy_landscape",
    "internal_response",
    "invariance_residual",
    "invariant_counts",
    "latex_symbol",
    "little_group_partners",
    "mode_patterns",
    "mode_strain",
    "phonon_scattering",
    "phonon_spectrum",
    "quadratic_tail",
    "read_elastic",
    "read_order_plan",
    "read_strain",
    "relaxed_crystal",
    "sampled_free_energy",
    "scph_from_force_constants",
    "scph_from_forces",
    "shifted_phonons",
    "standard_cells",
    "standard_setting",
    "switched_free_energy",
    "symmetry_report",
    "thermal_displacements",
    "thermal_properties",
    "write_elastic_inputs",
    "write_order_inputs",
    "write_strain_inputs",
]
