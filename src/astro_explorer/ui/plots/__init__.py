"""Matplotlib plot builders shared by the 2D app and future Qt UI."""

from .atmosphere import draw_orbit, draw_spectra, spectra_for
from .blackbody import draw_blackbody, spectrum_for
from .hr import draw_hr_diagram, draw_temperature_radius_diagram, population_arrays

__all__ = [
    "draw_blackbody",
    "spectrum_for",
    "draw_hr_diagram",
    "draw_orbit",
    "draw_spectra",
    "spectra_for",
    "draw_temperature_radius_diagram",
    "population_arrays",
]
