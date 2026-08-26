"""Blackbody radiation, explicitly labelled as an approximation.

Roadmap sections 3.7 and 14.2.  Planck's law and Wien's displacement law are
kept from the original program; what changes is that the result carries a
label saying it is an *ideal* blackbody, because a real stellar spectrum has
line absorption and atmosphere-dependent structure.

Explorer C4b hardened the domain. Three of the functions here were happy to
accept inputs that have no physical meaning and return numbers that look
entirely ordinary:

* ``stefan_boltzmann_flux(-100 K)`` returned **+5.67 W/m^2**. The fourth
  power is even, so a negative temperature produces a positive flux, and
  nothing in the answer says it came from an impossible star. Planck's law
  and Wien's law both refused such a temperature already, which meant the
  three disagreed about what a temperature *is*;
* a wavelength grid starting at zero produced ``inf`` radiance, because
  ``B_lambda`` divides by ``lambda^5``. It propagated as a non-finite value
  rather than as an error;
* a grid with ``max <= min``, or a single sample, was accepted and produced
  a curve that cannot be integrated or plotted meaningfully. ``samples=0``
  failed deep inside numpy with a message about ``fmax``.

Normalized is not physical
--------------------------

:class:`BlackbodyCurve` carries the physical spectral radiance *and* a
display curve normalised to a peak of one. They are different quantities and
the second must never be integrated: the answer would be a dimensionless
number with the shape of a flux. :func:`integrated_flux_from_radiance`
therefore requires real radiance units and refuses a dimensionless array,
which makes the mistake impossible rather than merely discouraged.

Integrated is not bolometric
----------------------------

*Bolometric* means integrated over the whole electromagnetic spectrum, and
only :func:`stefan_boltzmann_flux` returns that. What
:func:`integrated_flux_from_radiance` returns is the integral of the finite
window it was handed, which truncates both tails - so it is named for the
window rather than for the spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import astropy.units as u
import numpy as np

from .constants import B_WIEN, C_LIGHT, H_PLANCK, K_BOLTZMANN, SIGMA_SB

__all__ = [
    "SpectrumModel",
    "BlackbodyCurve",
    "planck_spectral_radiance",
    "wien_peak_wavelength",
    "stefan_boltzmann_flux",
    "blackbody_curve",
    "integrated_flux_from_radiance",
    "PLANCK_EXPONENT_LIMIT",
    "TEMPERATURE_MUST_BE_POSITIVE",
    "WAVELENGTH_MUST_BE_POSITIVE",
    "WAVELENGTH_RANGE_MUST_INCREASE",
    "WAVELENGTH_GRID_MUST_INCREASE",
    "SAMPLES_MUST_RESOLVE_A_CURVE",
    "RADIANCE_MUST_BE_FINITE",
    "NORMALIZED_IS_NOT_PHYSICAL",
]

#: Above this value of ``hc / (lambda k T)`` the Planck function is set to
#: exactly zero.
#:
#: This is a float64 fact, not a physical cutoff. ``exp(709)`` is the last
#: finite double, and ``B_lambda`` at that exponent is already ~10^-300 of
#: its peak - far below any number this program will ever add it to. Letting
#: ``expm1`` overflow instead would give the same zero *and* a RuntimeWarning
#: from deep inside the Wien tail, which is noise a caller learns to ignore.
PLANCK_EXPONENT_LIMIT = 700.0

TEMPERATURE_MUST_BE_POSITIVE = (
    "an effective temperature must be positive; a non-positive one has no "
    "Planck spectrum, no Wien peak and no meaningful sigma T^4 - the fourth "
    "power would return a plausible positive flux for an impossible star"
)
WAVELENGTH_MUST_BE_POSITIVE = (
    "every wavelength must be positive and finite; B_lambda divides by "
    "lambda^5, so a zero wavelength is an infinity rather than a bright point"
)
WAVELENGTH_RANGE_MUST_INCREASE = (
    "the wavelength range must increase: max <= min describes no interval, "
    "and a curve sampled over it cannot be integrated or plotted"
)
WAVELENGTH_GRID_MUST_INCREASE = (
    "a wavelength grid must be strictly increasing before it is integrated; "
    "a decreasing grid integrates backwards and returns a negative flux for "
    "a star that is radiating perfectly normally"
)
SAMPLES_MUST_RESOLVE_A_CURVE = (
    "a sampled spectrum needs at least two points; one point is a value and "
    "zero points fails later, inside numpy, with a message about fmax"
)
RADIANCE_MUST_BE_FINITE = (
    "every radiance sample must be finite; a NaN poisons the whole integral "
    "and an inf returns one, and neither is a flux"
)
NORMALIZED_IS_NOT_PHYSICAL = (
    "the normalised display curve is dimensionless and must never be "
    "integrated for a flux; it would give a number shaped like an energy "
    "that depends on the plot's y-scaling. Integrate the physical radiance"
)


class SpectrumModel(str, Enum):
    """Which stellar spectrum model produced a curve (roadmap 3.7)."""

    IDEAL_BLACKBODY = "IDEAL_BLACKBODY"
    OBSERVED_STELLAR_SPECTRUM = "OBSERVED_STELLAR_SPECTRUM"
    SYNTHETIC_STELLAR_ATMOSPHERE = "SYNTHETIC_STELLAR_ATMOSPHERE"

    @property
    def label(self) -> str:
        return {
            SpectrumModel.IDEAL_BLACKBODY: "Ideal blackbody approximation",
            SpectrumModel.OBSERVED_STELLAR_SPECTRUM: "Observed stellar spectrum",
            SpectrumModel.SYNTHETIC_STELLAR_ATMOSPHERE: "Synthetic stellar atmosphere",
        }[self]

    @property
    def caveat(self) -> str:
        if self is SpectrumModel.IDEAL_BLACKBODY:
            return (
                "Ideal blackbody approximation: a real stellar spectrum contains "
                "absorption lines and atmosphere-dependent structure. This is "
                "radiation leaving the stellar surface, not the spectrum "
                "received at Earth - that needs the star's radius, its "
                "distance and the interstellar extinction along the line of "
                "sight."
            )
        return ""


def _require_positive_temperature(temperature) -> u.Quantity:
    """The one temperature check, so the three laws cannot disagree.

    Before C4b, Planck's law and Wien's law rejected a non-positive
    temperature and Stefan-Boltzmann accepted it - which meant the module
    held two different answers to "is this a temperature".
    """
    temp = u.Quantity(temperature, u.K)
    values = np.atleast_1d(temp.value)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(TEMPERATURE_MUST_BE_POSITIVE)
    return temp


def _require_positive_wavelength(wavelength) -> u.Quantity:
    """Wavelengths must be positive and finite before they reach lambda^-5."""
    lam = u.Quantity(wavelength, u.m)
    values = np.atleast_1d(lam.value)
    if values.size == 0 or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(WAVELENGTH_MUST_BE_POSITIVE)
    return lam


def planck_spectral_radiance(wavelength, temperature):
    """Planck's law ``B_lambda(T)`` in W m^-3 sr^-1.

    .. math::
        B_\\lambda(T) = \\frac{2hc^2}{\\lambda^5}
                        \\frac{1}{e^{hc/\\lambda k T} - 1}

    Parameters
    ----------
    wavelength:
        A :class:`~astropy.units.Quantity` of length, or a plain array in
        metres.
    temperature:
        A Quantity in kelvin, or a plain value in kelvin.

    ``numpy.expm1`` is used for the denominator so the long-wavelength
    Rayleigh-Jeans tail does not lose precision to cancellation, and the
    deep short-wavelength Wien tail is set to exactly zero above
    :data:`PLANCK_EXPONENT_LIMIT` rather than being left to overflow.
    """
    lam = _require_positive_wavelength(wavelength)
    temp = _require_positive_temperature(temperature)

    exponent = (H_PLANCK * C_LIGHT / (lam * K_BOLTZMANN * temp)).decompose().value
    exponent = np.asarray(exponent, dtype=np.float64)

    # Past the limit the true value is below float64's smallest normal, so
    # the answer is zero either way - but evaluating it there would overflow
    # expm1 and emit a warning from a part of the curve nobody is looking at.
    deep_wien_tail = exponent > PLANCK_EXPONENT_LIMIT
    safe = np.where(deep_wien_tail, 1.0, exponent)
    denominator = np.expm1(safe)

    # The steradian is implicit in the classical form; make it explicit so
    # downstream unit conversions cannot silently mix radiance with flux.
    radiance = (2.0 * H_PLANCK * C_LIGHT**2) / (lam**5 * denominator * u.sr)
    radiance = radiance.to(u.W / u.m**3 / u.sr)
    if np.any(deep_wien_tail):
        radiance = u.Quantity(
            np.where(deep_wien_tail, 0.0, radiance.value), radiance.unit
        )
    return radiance


def wien_peak_wavelength(temperature):
    """Wien's displacement law ``lambda_max = b / T``.

    ``b`` is derived from h, c and k_B in :mod:`.constants` rather than
    quoted as a literal.
    """
    return (B_WIEN / _require_positive_temperature(temperature)).to(u.m)


def stefan_boltzmann_flux(temperature):
    """Total bolometric surface flux ``sigma T^4`` in W/m^2.

    The one bolometric quantity in this module: energy over the *whole*
    electromagnetic spectrum, per unit area of the stellar surface. Anything
    integrated over a finite wavelength window is named for that window
    instead - see :func:`integrated_flux_from_radiance`.

    Rejects a non-positive temperature like the other two laws. It used not
    to, and the fourth power is even, so ``stefan_boltzmann_flux(-100 K)``
    returned a perfectly ordinary +5.67 W/m^2 for a star that cannot exist.
    """
    return (SIGMA_SB * _require_positive_temperature(temperature) ** 4).to(
        u.W / u.m**2
    )


def integrated_flux_from_radiance(wavelength, radiance):
    """``F = pi * integral B_lambda dlambda`` over the sampled window.

    **Not bolometric.** The answer is the integral of the finite wavelength
    grid it was handed, so it truncates whatever the grid leaves out. Only
    :func:`stefan_boltzmann_flux` returns the whole spectrum; widen the grid
    far enough either side of the Wien peak and this converges on it, which
    is exactly the independent check on Planck's law - a numerical integral
    and ``sigma T^4`` agreeing while sharing no code.

    **It refuses a dimensionless array.** The normalised display curve has
    the same shape as the physical one and no units, so integrating it would
    return a number that looks like a flux and actually depends on the
    plot's y-scaling. Requiring real radiance units makes that impossible
    rather than merely discouraged - see :data:`NORMALIZED_IS_NOT_PHYSICAL`.

    This is a public, reusable entry point, so it validates the grid it is
    given rather than trusting a caller: matching lengths, at least two
    samples, positive finite wavelengths, a **strictly increasing** grid,
    and finite radiance. A decreasing grid would otherwise integrate
    backwards and hand back a negative flux for an ordinary star.
    """
    lam = _require_positive_wavelength(wavelength)
    values = u.Quantity(radiance)
    if values.unit.physical_type == "dimensionless":
        raise ValueError(NORMALIZED_IS_NOT_PHYSICAL)

    spectral = values.to(u.W / u.m**3 / u.sr)
    if spectral.shape != lam.shape:
        raise ValueError("the wavelength and radiance grids must have one shape")
    if lam.size < 2:
        raise ValueError(SAMPLES_MUST_RESOLVE_A_CURVE)
    if np.any(np.diff(lam.value) <= 0.0):
        raise ValueError(WAVELENGTH_GRID_MUST_INCREASE)
    if not np.all(np.isfinite(spectral.value)):
        raise ValueError(RADIANCE_MUST_BE_FINITE)

    integral = np.trapezoid(spectral.value, lam.value) * spectral.unit * lam.unit
    return (np.pi * u.sr * integral).to(u.W / u.m**2)


@dataclass(frozen=True)
class BlackbodyCurve:
    """A sampled Planck curve plus the labels the UI must display."""

    wavelength: u.Quantity
    radiance: u.Quantity
    normalized: np.ndarray
    temperature: u.Quantity
    peak_wavelength: u.Quantity
    model: SpectrumModel = SpectrumModel.IDEAL_BLACKBODY

    @property
    def label(self) -> str:
        return self.model.label

    @property
    def caveat(self) -> str:
        return self.model.caveat


def blackbody_curve(
    temperature,
    *,
    wavelength_min=100.0 * u.nm,
    wavelength_max=3000.0 * u.nm,
    samples: int = 1000,
) -> BlackbodyCurve:
    """Sample an ideal Planck curve over a wavelength range.

    Every part of the domain is checked before anything is evaluated, so an
    unusable request fails with a sentence rather than with ``inf`` values,
    a one-point "curve", or a numpy error about ``fmax``.

    The peak wavelength on the result is the **analytic** Wien value, not
    the sampled ``argmax``. A coarse grid moves an argmax and does not move
    Wien's law, and the number beside the curve should be the physics rather
    than the sampling.
    """
    temp = _require_positive_temperature(temperature)

    low = float(u.Quantity(wavelength_min, u.m).value)
    high = float(u.Quantity(wavelength_max, u.m).value)
    if not np.isfinite(low) or not np.isfinite(high) or low <= 0.0 or high <= 0.0:
        raise ValueError(WAVELENGTH_MUST_BE_POSITIVE)
    if high <= low:
        raise ValueError(WAVELENGTH_RANGE_MUST_INCREASE)
    if int(samples) < 2:
        raise ValueError(SAMPLES_MUST_RESOLVE_A_CURVE)

    lam = np.linspace(low, high, int(samples)) * u.m

    radiance = planck_spectral_radiance(lam, temp)
    peak = float(np.nanmax(radiance.value))
    normalized = radiance.value / peak if peak > 0 else np.zeros_like(radiance.value)

    return BlackbodyCurve(
        wavelength=lam,
        radiance=radiance,
        normalized=normalized,
        temperature=temp,
        peak_wavelength=wien_peak_wavelength(temp),
        model=SpectrumModel.IDEAL_BLACKBODY,
    )
