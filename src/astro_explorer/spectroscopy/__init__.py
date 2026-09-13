"""Atmospheric spectroscopy: IPAC parsing, spectrum objects, evidence."""

from .identity import PlanetKey, resolve_planet_key
from .ipac import (
    COLUMN_OBSERVABLES,
    REQUIRED_COLUMNS,
    SpectrumParseError,
    read_ipac_spectrum,
    read_planet_spectra,
    spectrum_files_for_planet,
)
from .models import Spectrum, SpectrumCollection, SpectrumParseFailure
from .molecular_evidence import (
    EVIDENCE_COLUMNS,
    DetectionStatus,
    EvidenceTable,
    MolecularEvidence,
    load_evidence,
)
from .normalization import (
    BAND_OVERLAY_CAVEAT,
    MolecularBand,
    Normalization,
    band_overlays,
    load_signatures,
    normalize,
)
from .observable import PPM, ObservableKind
from .planet_spectra import (
    INCOMPATIBLE_SERIES,
    NO_LOCAL_SPECTRUM,
    SPECTRUM_PARSE_FAILED,
    UNSUPPORTED_OBSERVABLE,
    PlanetSpectra,
    planet_spectra,
)

__all__ = [
    "BAND_OVERLAY_CAVEAT",
    "COLUMN_OBSERVABLES",
    "EVIDENCE_COLUMNS",
    "INCOMPATIBLE_SERIES",
    "NO_LOCAL_SPECTRUM",
    "PPM",
    "REQUIRED_COLUMNS",
    "SPECTRUM_PARSE_FAILED",
    "UNSUPPORTED_OBSERVABLE",
    "DetectionStatus",
    "EvidenceTable",
    "MolecularBand",
    "MolecularEvidence",
    "Normalization",
    "ObservableKind",
    "PlanetKey",
    "PlanetSpectra",
    "Spectrum",
    "SpectrumCollection",
    "SpectrumParseError",
    "SpectrumParseFailure",
    "band_overlays",
    "load_evidence",
    "load_signatures",
    "normalize",
    "planet_spectra",
    "read_ipac_spectrum",
    "read_planet_spectra",
    "resolve_planet_key",
    "spectrum_files_for_planet",
]
