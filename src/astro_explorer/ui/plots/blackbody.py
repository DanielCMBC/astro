"""Blackbody plot, labelled as an approximation (roadmap sections 3.7, 14.2).

Explorer C4b moved the science out of this module, the same way C4a did for
the HR diagram. The curve, the Wien peak and every label now come from a
:class:`~astro_explorer.physics.blackbody_spectrum.BlackbodySpectrum`, which
holds the star's own ``effective_temperature``
:class:`~astro_explorer.provenance.Parameter` rather than a float.

Before that, this module reduced the star to
``record.host.effective_temperature.value_in(u.K)`` and then had nothing
left to say about it: a temperature assumed for visualisation drew exactly
the same curve as one measured to three significant figures, and the title
reported both as a bare ``T_eff = 5565 K``.

What is drawn is the **normalised** curve, because the physical radiance
spans many orders of magnitude across the temperatures involved and a plot
needs a y-axis. That is a display choice, and the axis says so: "Relative
spectral radiance", never a flux. The physical radiance is on the model for
anything that needs to integrate or quote it, and
:func:`~astro_explorer.physics.radiation.integrated_flux_from_radiance`
refuses the normalised array outright.

What the panel is not
---------------------

Nothing on this figure is the spectrum received at Earth. The curve is
radiation leaving the stellar *surface*, before the star's radius, its
distance and the interstellar extinction along the line of sight have been
applied - so the words "observed" and "flux at Earth" belong to a quantity
this module does not compute. The caveat drawn in the corner says so, on
both branches.
"""

from __future__ import annotations

import astropy.units as u

from ...physics.blackbody_spectrum import VISIBLE_BAND, blackbody_spectrum

__all__ = ["draw_blackbody", "spectrum_for", "NORMALIZED_AXIS_LABEL"]

#: The y-axis label. It says *relative* because the curve drawn is divided
#: by its own peak: calling it a flux would turn a display normalisation
#: into a physical quantity that happens to depend on the plot's scaling.
NORMALIZED_AXIS_LABEL = "Relative spectral radiance (normalised to peak = 1)"


def spectrum_for(record, *, temperature_k: float | None = None):
    """The selected host's blackbody spectrum, from its own parameter.

    The whole crossing point: this module asks the physics layer for the
    star's spectrum and is told, rather than reading a temperature off the
    record and building a curve itself.

    ``temperature_k`` remains for callers that genuinely have only a number
    - a demo, a comparison curve. It is wrapped as an
    ``ASSUMED_FOR_VISUALIZATION`` parameter rather than being passed through
    as though it were a measurement, because that is what a bare float
    handed to a plot is.
    """
    from ...provenance import Parameter, Status, unknown

    if record is not None and temperature_k is None:
        star = record.host
        return blackbody_spectrum(star.name, star.effective_temperature)

    if temperature_k is None:
        return blackbody_spectrum("star", unknown(u.K))

    return blackbody_spectrum(
        record.host.name if record is not None else "star",
        Parameter(
            float(temperature_k),
            u.K,
            status=Status.ASSUMED_FOR_VISUALIZATION,
            provenance="caller-supplied temperature",
            note="a bare temperature passed to the plot, not a catalogue value",
        ),
    )


def draw_blackbody(axes, record=None, *, temperature_k: float | None = None):
    """Plot the Planck curve for a star, with Wien's peak marked.

    The title, the on-axes note and the model identity all say "ideal
    blackbody", because a real stellar spectrum has absorption lines and
    atmosphere-dependent structure this curve cannot show.
    """
    axes.clear()
    spectrum = spectrum_for(record, temperature_k=temperature_k)

    if not spectrum.is_available:
        # The reasons go on the figure. An empty panel reads as a broken
        # selection; a stated reason reads as missing data.
        axes.text(
            0.5,
            0.5,
            "{0}\n\n{1}".format(spectrum.name, "\n".join(spectrum.blockers)),
            ha="center",
            va="center",
            color="crimson",
            fontsize=8,
            wrap=True,
            transform=axes.transAxes,
        )
        axes.set_title(spectrum.title())
        axes.text(
            0.99,
            0.02,
            spectrum.caveat,
            transform=axes.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            color="0.35",
            wrap=True,
        )
        return axes

    wavelength_nm = spectrum.wavelength.to_value(u.nm)
    # The normalised curve is what is drawn; the physical radiance stays on
    # the model, where anything that integrates it can reach it.
    normalized = spectrum.normalized

    axes.axvspan(
        VISIBLE_BAND[0].to_value(u.nm),
        VISIBLE_BAND[1].to_value(u.nm),
        color="0.85",
        alpha=0.35,
        zorder=0,
        label="Visible band",
    )
    # An assumed temperature draws a dashed curve, the same distinction the
    # orientation overlay and the HR marker make: the shape of a Planck
    # curve says nothing about whether its temperature was measured.
    solid = spectrum.is_scientific
    axes.plot(
        wavelength_nm,
        normalized,
        color="orange",
        linewidth=2.0,
        linestyle="-" if solid else "--",
        zorder=3,
    )
    if solid:
        axes.fill_between(wavelength_nm, normalized, color="orange", alpha=0.25, zorder=2)

    peak_nm = spectrum.peak_wavelength.value_in(u.nm)
    axes.axvline(
        peak_nm,
        color="crimson",
        linestyle="--",
        zorder=4,
        label="Wien peak: {0:.1f} nm".format(peak_nm),
    )

    axes.set_title(spectrum.title())
    axes.set_xlabel("Wavelength (nm)")
    axes.set_ylabel(NORMALIZED_AXIS_LABEL)
    axes.set_xlim(wavelength_nm.min(), wavelength_nm.max())
    axes.set_ylim(0.0, 1.08)
    axes.grid(True, linestyle=":", alpha=0.5)
    axes.legend(loc="upper right", fontsize=8)

    axes.text(
        0.99,
        0.02,
        spectrum.caveat,
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        color="0.35",
        wrap=True,
    )
    return axes
