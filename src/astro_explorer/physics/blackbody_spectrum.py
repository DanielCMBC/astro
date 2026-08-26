"""Explorer C4b: the selected host's blackbody spectrum, with provenance.

C4a put a model between the stellar physics and the HR diagram. C4b does the
same for the Planck curve, and the gap was the same shape:

    the plot reduced the star to a float at the scientific boundary, and
    everything the :class:`~astro_explorer.provenance.Parameter` knew - the
    uncertainty, the status, where the number came from - stopped there.

``draw_blackbody`` took ``record.host.effective_temperature.value_in(u.K)``
and then had nothing left to say about it. A temperature that had been
*assumed for visualisation* drew exactly the same curve as one measured to
three significant figures, and the figure's title reported both as
``T_eff = 5565 K``.

Physical and displayed are different products
---------------------------------------------

:class:`BlackbodySpectrum` keeps four quantities apart on purpose:

``radiance``
    the physical :math:`B_\\lambda(T)` in W m^-3 sr^-1. This is what may be
    integrated, compared, or quoted.

``normalized``
    the same curve divided by its own peak, dimensionless, for drawing.
    It exists because a plot needs a y-axis from 0 to 1 and the physical
    values span sixty orders of magnitude across the temperatures involved.
    It is **not** a flux, and
    :func:`~astro_explorer.physics.radiation.integrated_flux_from_radiance`
    refuses to integrate it.

``peak_wavelength``
    Wien's law, :math:`\\lambda_{max} = b/T`, evaluated **analytically**.
    Deliberately not the sampled ``argmax``: a coarse grid moves an argmax
    and does not move Wien's law, so a displayed peak taken from the samples
    would be a property of the plot's resolution.

``surface_flux``
    :math:`\\sigma T^4`, the **total bolometric** flux at the stellar
    surface - the whole electromagnetic spectrum, and the only bolometric
    number here. Not the flux at Earth: that needs a radius, a distance and
    the extinction along the line of sight, and calling this one
    "brightness" is how a surface quantity becomes an apparent one.

Which is which
--------------

.. code-block:: text

    B_lambda(T)                     stellar-surface spectral radiance
    pi * B_lambda                   spectral surface flux
    pi * integral_window B dlambda  finite-window integrated surface flux
    sigma T^4                       total bolometric surface flux
    normalized                      dimensionless display shape

None of them is the flux received at Earth, and only ``sigma T^4`` is
bolometric. :meth:`BlackbodySpectrum.integrated_window_flux` is named for
its window for that reason.

What it is not
--------------

An ideal blackbody is a model of a stellar *continuum*. A real spectrum has
absorption lines, molecular bands in cool stars, and structure that depends
on the atmosphere's composition and gravity. The model identity travels on
the object as :attr:`SpectrumModel.IDEAL_BLACKBODY` and its caveat is
available from every consumer, so a curve cannot be presented as an
observation by a figure that simply forgot to mention it.
"""

from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
import numpy as np

from ..provenance import Parameter, Status, combined_status, unknown
from .radiation import (
    BlackbodyCurve,
    SpectrumModel,
    blackbody_curve,
    integrated_flux_from_radiance,
    stefan_boltzmann_flux,
    wien_peak_wavelength,
)

__all__ = [
    "TEFF_NOT_PUBLISHED",
    "TEFF_NOT_POSITIVE",
    "DEFAULT_WAVELENGTH_MIN",
    "DEFAULT_WAVELENGTH_MAX",
    "DEFAULT_SAMPLES",
    "VISIBLE_BAND",
    "BlackbodySpectrum",
    "blackbody_spectrum",
    "SpectrumModel",
]

TEFF_NOT_PUBLISHED = (
    "no effective temperature is published for this star, so it has no "
    "blackbody spectrum - a curve drawn at an invented temperature would "
    "look exactly like a measured one"
)
TEFF_NOT_POSITIVE = (
    "the published effective temperature is not positive, so it has no "
    "Planck spectrum and no Wien peak"
)

#: The default sampled window. Wide enough to hold the Wien peak of every
#: host in the catalogue - roughly 2500 K to 10000 K, so 290 nm to 1160 nm -
#: with the near-ultraviolet and near-infrared shoulders either side.
DEFAULT_WAVELENGTH_MIN = 100.0 * u.nm
DEFAULT_WAVELENGTH_MAX = 3000.0 * u.nm
DEFAULT_SAMPLES = 1000

#: Approximate edges of human vision, drawn as orientation for a reader.
#: It is an annotation and nothing computes from it.
VISIBLE_BAND = (380.0 * u.nm, 750.0 * u.nm)


@dataclass(frozen=True)
class BlackbodySpectrum:
    """One star's ideal Planck spectrum, or the reason it has none.

    Holds the star's own ``effective_temperature``
    :class:`~astro_explorer.provenance.Parameter` rather than a float, so a
    caller can ask the spectrum anything it could have asked the star and
    get the answer the info panel gives - the same contract
    :class:`~astro_explorer.physics.hr_diagram.HRPlacement` has for the HR
    diagram.

    A spectrum that cannot be produced is still a spectrum object. It
    carries the reasons in :attr:`blockers`, which is what lets a figure say
    "no published temperature" rather than drawing an empty panel.
    """

    name: str
    effective_temperature: Parameter
    curve: BlackbodyCurve | None = None
    peak_wavelength: Parameter = unknown(u.nm, provenance="wien(T)")
    surface_flux: Parameter = unknown(u.W / u.m**2, provenance="sigma T^4")
    model: SpectrumModel = SpectrumModel.IDEAL_BLACKBODY
    blockers: tuple[str, ...] = ()

    # -- availability ----------------------------------------------------
    @property
    def is_available(self) -> bool:
        """True when a curve was produced."""
        return not self.blockers and self.curve is not None

    @property
    def status(self) -> Status:
        """What the spectrum may claim, inherited from the temperature.

        A curve drawn from an ``ASSUMED_FOR_VISUALIZATION`` temperature is a
        perfectly smooth, perfectly definite Planck curve, and nothing about
        its shape says the temperature was invented.
        """
        return combined_status(self.effective_temperature)

    @property
    def is_scientific(self) -> bool:
        return self.is_available and self.status.is_scientific

    # -- the two curves, kept apart --------------------------------------
    @property
    def wavelength(self) -> u.Quantity | None:
        return None if self.curve is None else self.curve.wavelength

    @property
    def radiance(self) -> u.Quantity | None:
        """Physical spectral radiance. Integrable, quotable."""
        return None if self.curve is None else self.curve.radiance

    @property
    def normalized(self) -> np.ndarray | None:
        """Dimensionless display curve, peaking at 1. Never a flux."""
        return None if self.curve is None else self.curve.normalized

    def integrated_window_flux(self) -> Parameter:
        """``pi * integral B_lambda dlambda`` over the sampled window.

        **Not bolometric, and not named as though it were.** Bolometric
        means the whole electromagnetic spectrum; this is the integral of
        the window that happened to be sampled, which truncates both tails.
        ``sigma T^4`` on :attr:`surface_flux` is the total bolometric
        surface flux, and for a cool star sampled over 100-3000 nm the two
        differ by most of the energy. Widening the window moves this number
        towards ``sigma T^4``; the caller can compare them.
        """
        if self.curve is None:
            return unknown(
                u.W / u.m**2, provenance="pi*integral(B dlambda) over the window"
            )
        flux = integrated_flux_from_radiance(self.curve.wavelength, self.curve.radiance)
        return Parameter(
            float(flux.to_value(u.W / u.m**2)),
            u.W / u.m**2,
            status=self.status,
            provenance="pi*integral(B_lambda dlambda) over the sampled window",
            note=(
                "the sampled window only, so not bolometric; sigma T^4 is "
                "the total bolometric surface flux and is on surface_flux"
            ),
        )

    # -- labels the UI must show -----------------------------------------
    @property
    def label(self) -> str:
        return self.model.label

    @property
    def caveat(self) -> str:
        return self.model.caveat

    def title(self) -> str:
        """One line naming the star, the model and the temperature.

        The temperature is rendered through
        :meth:`~astro_explorer.provenance.Parameter.format`, so an assumed
        one says so here rather than being printed as a bare number.
        """
        name = self.name or "unknown star"
        if not self.is_available:
            return "{0} - no {1}".format(name, self.model.label.lower())
        return "{0} - {1} (T_eff = {2})".format(
            name, self.model.label, self.effective_temperature.to(u.K).format()
        )

    def describe(self) -> list[str]:
        """Lines that never hide a substitution or a missing measurement."""
        lines = [
            "Star:               {0}".format(self.name or "unknown"),
            "Model:              {0}".format(self.model.label),
            "Effective temp.:    {0}".format(self.effective_temperature.format()),
        ]
        if self.is_available:
            lines += [
                "Wien peak:          {0}".format(self.peak_wavelength.format()),
                "Surface flux:       {0}".format(self.surface_flux.format()),
                "                    total bolometric, at the stellar "
                "surface - not at Earth",
            ]
        for reason in self.blockers:
            lines.append("Unavailable:        {0}".format(reason))
        lines.append("Caveat:             {0}".format(self.caveat))
        return lines


def blackbody_spectrum(
    name: str,
    effective_temperature: Parameter | None,
    *,
    wavelength_min=DEFAULT_WAVELENGTH_MIN,
    wavelength_max=DEFAULT_WAVELENGTH_MAX,
    samples: int = DEFAULT_SAMPLES,
) -> BlackbodySpectrum:
    """Build the selected star's spectrum, or say why there is none.

    Takes the star's own temperature parameter - the same object
    :func:`~astro_explorer.app.panel.build_star_panel` puts in the info
    panel and :func:`~astro_explorer.physics.hr_diagram.hr_placement` places
    on the HR diagram - so all three views cannot disagree about what the
    star's temperature is.

    Nothing here re-implements Planck's law, Wien's law or
    Stefan-Boltzmann. They live in
    :mod:`astro_explorer.physics.radiation` and are called.
    """
    teff = effective_temperature if effective_temperature is not None else unknown(u.K)

    if not teff.is_known:
        return BlackbodySpectrum(
            name=name, effective_temperature=teff, blockers=(TEFF_NOT_PUBLISHED,)
        )

    kelvin = teff.value_in(u.K)
    if kelvin is None or not np.isfinite(kelvin) or kelvin <= 0.0:
        return BlackbodySpectrum(
            name=name, effective_temperature=teff, blockers=(TEFF_NOT_POSITIVE,)
        )

    temperature = kelvin * u.K
    curve = blackbody_curve(
        temperature,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        samples=samples,
    )

    status = combined_status(teff)
    peak = wien_peak_wavelength(temperature)
    flux = stefan_boltzmann_flux(temperature)

    return BlackbodySpectrum(
        name=name,
        effective_temperature=teff,
        curve=curve,
        peak_wavelength=Parameter(
            float(peak.to_value(u.nm)),
            u.nm,
            status=status,
            provenance="wien(b / T_eff)",
            note="analytic Wien displacement law, not the sampled maximum",
        ),
        surface_flux=Parameter(
            float(flux.to_value(u.W / u.m**2)),
            u.W / u.m**2,
            status=status,
            provenance="stefan-boltzmann(sigma T_eff^4)",
            note=(
                "total bolometric flux at the stellar surface, over the "
                "whole spectrum; not the flux received at Earth"
            ),
        ),
        model=SpectrumModel.IDEAL_BLACKBODY,
    )
