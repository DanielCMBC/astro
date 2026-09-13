"""Atmospheric spectra plot (roadmap sections 3.1 and 13).

Each spectrum is drawn as its own series with its own legend entry naming
the instrument, facility and publication.  Nothing is merged, so a Hubble
WFC3 measurement and a JWST NIRSpec measurement of the same planet remain
visibly distinct observations.

Explorer C4c moved the science out of this module, the same way C4a did for
the HR diagram and C4b for the Planck curve. Everything drawn now comes
from a :class:`~astro_explorer.spectroscopy.planet_spectra.PlanetSpectra`,
and three decisions this figure used to make on its own moved with it:

* **the y-axis wording.** It was ``"Transit depth ({0})".format(...)``, a
  literal, with the unit read off whichever spectrum happened to be first.
  A series of an eclipse depth or a radius ratio would have been labelled a
  transit depth, and the first series decided the label for the rest. The
  quantity is now typed - see
  :class:`~astro_explorer.spectroscopy.observable.ObservableKind` - and
  series of different kinds never reach one axis;
* **what a missing uncertainty looks like.** ``yerr_array()`` returned
  zeros for unknown errors, so a point with no published precision drew as
  a claim of perfect precision. Points whose uncertainty is unpublished are
  now drawn hollow, with no bar, and named in the legend;
* **whether a file failed to parse.** The old code asked
  ``getattr(collection, "errors", None)``, which answers the same thing for
  "no failures" and "this object never had the attribute". Load state is
  structural now and the figure states it.

What this module still may not do
---------------------------------

It formats and it draws. It does not infer a
:class:`~astro_explorer.spectroscopy.molecular_evidence.DetectionStatus`,
merge origins, convert units, or turn a band overlay near a feature into
evidence of a molecule. The band guides are annotation and the figure
carries :attr:`PlanetSpectra.band_caveat` whenever it draws them.
"""

from __future__ import annotations

import textwrap

import numpy as np

from ...spectroscopy.planet_spectra import (
    SEPARATE_ORIGINS_NOTE,
    SEPARATE_ORIGINS_NOTE_WHEN_ABSENT,
    PlanetSpectra,
    planet_spectra,
)

__all__ = [
    "draw_spectra",
    "draw_orbit",
    "spectra_for",
    "UNKNOWN_UNCERTAINTY_LABEL",
    "PARTIAL_UNCERTAINTY_LABEL",
    "MORE_MEASUREMENTS_LABEL",
    "CAVEAT_COLOR",
    "CAVEAT_BOX",
]

#: Distinct colours for overlaid spectra.
_PALETTE = (
    "#4C78A8", "#F58518", "#54A24B", "#E45756",
    "#B279A2", "#9D755D", "#72B7B2", "#EECA3B",
)

#: The legend entry for points drawn without an error bar because none was
#: published. A published +-0 also draws without a visible bar, so the two
#: are separated by the marker: filled with caps for a measured
#: uncertainty, hollow for an absent one.
UNKNOWN_UNCERTAINTY_LABEL = "uncertainty not published"

#: Exactly one side published. Not the same claim as neither side.
#:
#: Drawing these as "uncertainty not published" would discard a real
#: measured error, and mirroring the known side onto the unknown one would
#: invent a symmetric uncertainty the authors did not publish. The bar is
#: drawn on the known side only, uncapped, with its own marker.
PARTIAL_UNCERTAINTY_LABEL = "uncertainty published on one side only"

#: What the legend says when there are more origins than it can list.
#:
#: WASP-39 b has 27 committed measurements. The old code drew no legend at
#: all past the cap, which is the worst of the three options: the series
#: are still visibly separate colours and nothing on the figure says whose
#: they are. Naming the first few and counting the rest keeps the promise
#: that origins are identifiable, and the panel lists every one.
MORE_MEASUREMENTS_LABEL = "... and {0} more measurement{1}; see the panel"

#: The caveats are the safeguard against the figure overstating a detection
#: or implying merged measurements, so they are typeset to be read.
#:
#: They were pale grey on the plot's own background, one line above the
#: axis, which is present-but-invisible - and an unreadable disclosure is
#: the same as no disclosure. Near-black on an opaque card, in space
#: reserved for it below the data, is the whole fix.
CAVEAT_COLOR = "#141414"
CAVEAT_BOX = {
    "boxstyle": "round,pad=0.45",
    "facecolor": "#fbf9f2",
    "edgecolor": "#8d8677",
    "linewidth": 0.7,
    "alpha": 0.97,
}


def spectra_for(collection, **kwargs):
    """The selected planet's spectra model, from a reader's collection.

    The crossing point: this module asks the spectroscopy layer for the
    planet's spectra and is told, rather than reading units and labels off
    whichever measurement came first.

    A :class:`~astro_explorer.spectroscopy.planet_spectra.PlanetSpectra` is
    returned unchanged, so a caller that has already built one - with a
    normalisation, or with an evidence table - keeps it.
    """
    if isinstance(collection, PlanetSpectra):
        return collection
    return planet_spectra(collection.planet, collection, **kwargs)


def _draw_unavailable(axes, model):
    """State the reason. An empty panel reads as a broken selection."""
    reasons = list(model.blockers)
    for failure in model.parse_errors:
        reasons.append(failure.message)

    wrapped = "\n\n".join(
        "\n".join(textwrap.wrap(reason, width=72)) for reason in reasons
    )
    axes.text(
        0.5,
        0.55,
        "{0}\n\n{1}".format(model.name, wrapped),
        ha="center",
        va="center",
        color="crimson",
        fontsize=8,
        transform=axes.transAxes,
    )
    # A blank 0-1 grid would imply there is something to read off it. The
    # orbit view's unavailable branch strips its ticks for the same reason.
    axes.set_xticks([])
    axes.set_yticks([])
    axes.set_title(model.title())
    # "Each series is one instrument" describes nothing on an empty panel.
    # The rule still holds; it is stated in the tense that matches what the
    # reader is looking at.
    axes.text(
        0.5,
        0.04,
        "\n".join(textwrap.wrap(SEPARATE_ORIGINS_NOTE_WHEN_ABSENT, width=64)),
        transform=axes.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=CAVEAT_COLOR,
        bbox=dict(CAVEAT_BOX),
    )
    return axes


def _half_bandwidth(spectrum, unit):
    """Half the band width, in ``unit``, as the x error bar.

    NaN where no width was published: the band is drawn without a
    horizontal bar rather than with a zero-width one, which would claim the
    measurement was monochromatic.
    """
    if spectrum.bandwidth is None:
        return None
    half = 0.5 * spectrum.bandwidth.to_value(unit)
    if not np.any(np.isfinite(half)):
        return None
    return half


def draw_spectra(axes, collection, *, bands=(), max_legend_entries: int = 8, **kwargs):
    """Plot every spectrum in a collection as a separate series."""
    axes.clear()
    model = spectra_for(collection, **kwargs) if collection is not None else None

    if model is None or not model.is_available:
        if model is None:
            axes.text(
                0.5,
                0.5,
                "No planet selected.",
                ha="center",
                va="center",
                color="crimson",
                transform=axes.transAxes,
            )
            axes.set_title("Atmospheric spectra")
            return axes
        return _draw_unavailable(axes, model)

    wavelength_unit = model.wavelength_unit
    drew_partial_uncertainty = False
    drew_absent_uncertainty = False
    # Legend entries are collected rather than left to matplotlib's own
    # ordering, so the measurements can be truncated while the annotations
    # - the band guides, the uncertainty markers - always survive.
    series_entries: list[tuple[object, str]] = []
    annotation_entries: list[tuple[object, str]] = []
    extents: list[np.ndarray] = []

    for index, (spectrum, legend) in enumerate(zip(model, model.legend_labels())):
        color = _PALETTE[index % len(_PALETTE)]
        wavelength = spectrum.wavelength.to_value(wavelength_unit)
        values = spectrum.value.value

        # The bandwidth is the x error bar, not the signal. Confusing the two
        # was the original parser bug.
        xerr = _half_bandwidth(spectrum, wavelength_unit)
        yerr = spectrum.yerr_array()

        # Three states of uncertainty, drawn as three marks. Both sides
        # published (zero included) gets a capped bar; one side published
        # gets an uncapped bar on that side only, because mirroring it would
        # invent a symmetry the authors did not publish; neither side gets a
        # hollow marker and no bar at all.
        complete = spectrum.uncertainty_complete
        partial = spectrum.uncertainty_partial
        absent = spectrum.uncertainty_absent
        if yerr is None:
            complete = np.zeros(len(spectrum), dtype=bool)
            partial = np.zeros(len(spectrum), dtype=bool)
            absent = np.ones(len(spectrum), dtype=bool)
            low_edge = high_edge = values
        else:
            low_edge = np.where(spectrum.error_minus_known, values - yerr[0], values)
            high_edge = np.where(spectrum.error_plus_known, values + yerr[1], values)
        extents.append(np.concatenate([low_edge, high_edge]))

        def subset(array, mask):
            return None if array is None else np.asarray(array)[..., mask]

        handle = None
        if np.any(complete):
            handle = axes.errorbar(
                wavelength[complete],
                values[complete],
                yerr=subset(yerr, complete),
                xerr=subset(xerr, complete),
                fmt="o",
                markersize=3.5,
                linewidth=1.0,
                capsize=2,
                alpha=0.85,
                color=color,
            )

        if np.any(partial):
            drew_partial_uncertainty = True
            axes.vlines(
                wavelength[partial],
                low_edge[partial],
                high_edge[partial],
                color=color,
                linewidth=1.0,
                alpha=0.85,
            )
            one_sided = axes.errorbar(
                wavelength[partial],
                values[partial],
                yerr=None,
                xerr=subset(xerr, partial),
                fmt="D",
                markersize=3.5,
                linewidth=1.0,
                alpha=0.85,
                color=color,
            )
            handle = handle if handle is not None else one_sided

        if np.any(absent):
            drew_absent_uncertainty = True
            hollow = axes.errorbar(
                wavelength[absent],
                values[absent],
                yerr=None,
                xerr=subset(xerr, absent),
                fmt="s",
                markersize=4.0,
                markerfacecolor="none",
                linewidth=1.0,
                alpha=0.85,
                color=color,
            )
            handle = handle if handle is not None else hollow

        if handle is not None:
            series_entries.append((handle, legend))

    span_range = model.wavelength_range()
    if span_range is not None:
        low, high = span_range
        span = max(high - low, 1e-3)
        axes.set_xlim(low - 0.05 * span, high + 0.05 * span)

    caveats = [SEPARATE_ORIGINS_NOTE]

    if bands and span_range is not None:
        from ...spectroscopy.normalization import band_overlays

        for band, positions in band_overlays(bands, span_range, unit=wavelength_unit):
            for position in positions:
                axes.axvline(
                    position, color=band.color, alpha=0.22, linewidth=1.0, zorder=0
                )
            # "indicative band", never the molecule's bare name: a legend
            # entry reading "CO2" beside a spectrum is a detection claim.
            proxy = axes.plot([], [], color=band.color, alpha=0.5)[0]
            annotation_entries.append(
                (proxy, "{0} indicative band".format(band.molecule))
            )
        caveats.insert(0, model.band_caveat)

    if drew_partial_uncertainty:
        proxy = axes.plot(
            [], [], linestyle="none", marker="D", color="0.35", markersize=3.5
        )[0]
        annotation_entries.append((proxy, PARTIAL_UNCERTAINTY_LABEL))
        caveats.append(
            "Diamonds: one uncertainty side published; the bar is drawn on "
            "that side only and the other side is not mirrored."
        )

    if drew_absent_uncertainty:
        proxy = axes.plot(
            [],
            [],
            linestyle="none",
            marker="s",
            markerfacecolor="none",
            color="0.35",
            markersize=4.0,
        )[0]
        annotation_entries.append((proxy, UNKNOWN_UNCERTAINTY_LABEL))
        caveats.append(
            "Hollow squares: no uncertainty published for that point. "
            "Not a published zero."
        )

    axes.set_title(model.title())
    axes.set_xlabel(model.wavelength_axis_label)
    axes.set_ylabel(model.axis_label)
    axes.grid(True, linestyle=":", alpha=0.5)

    caveat_text = "\n".join(
        "\n".join(textwrap.wrap(line, width=76)) for line in caveats
    )
    # Reserve a band under the data for the caveat card, so it is read
    # against empty axes rather than laid over the spectrum. Doing it with
    # the y limits rather than with a figure-level annotation keeps the card
    # inside the axes, where no embedding can clip it away.
    _reserve_caveat_band(axes, extents, lines=caveat_text.count("\n") + 1)

    shown = series_entries[:max_legend_entries]
    hidden = len(series_entries) - len(shown)
    entries = list(shown)
    if hidden > 0:
        entries.append(
            (
                axes.plot([], [], linestyle="none")[0],
                MORE_MEASUREMENTS_LABEL.format(hidden, "" if hidden == 1 else "s"),
            )
        )
    entries.extend(annotation_entries)
    if entries:
        handles, labels = zip(*entries)
        # Outside the axes. With 27 origins a "best" legend lands in the
        # middle of the spectrum, and on WASP-39 b that is the 3-6 micron
        # region the figure exists to show.
        axes.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            fontsize=7,
            framealpha=0.95,
        )

    axes.text(
        0.5,
        0.015,
        caveat_text,
        transform=axes.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=CAVEAT_COLOR,
        bbox=dict(CAVEAT_BOX),
        zorder=12,
    )
    return axes


def _reserve_caveat_band(axes, extents, *, lines: int) -> None:
    """Pad the y axis downward so the caveat card sits below the data.

    The caveats are part of the figure's contract, so they may not be laid
    over the measurements and they may not be pushed outside the axes where
    an embedding can clip them. Reserving axis space is the one option that
    is neither.
    """
    if not extents:
        return
    combined = np.concatenate(extents)
    finite = combined[np.isfinite(combined)]
    if finite.size == 0:
        return
    low, high = float(np.min(finite)), float(np.max(finite))
    span = high - low if high > low else max(abs(high), 1.0) * 0.1
    reserved = span * (0.05 + 0.05 * max(lines, 1))
    axes.set_ylim(low - reserved, high + 0.06 * span)

def draw_orbit(axes, record, mean_anomaly=None, *, time_label: str = ""):
    """Top-down orbit view with an honest treatment of unknown elements."""
    from ...physics.orbital_elements import (
        position_at_eccentric_anomaly,
        position_at_mean_anomaly,
    )

    axes.clear()
    # The orbit view is the one dark panel; carry the dark ground onto the
    # figure too, or the title and tick labels sit unreadable on white.
    axes.set_facecolor("#05070d")
    if axes.figure is not None:
        axes.figure.set_facecolor("#05070d")

    elements = record.elements
    if not elements.semimajor_axis.is_known:
        axes.text(
            0.5,
            0.5,
            "No semimajor axis published, and none derivable from the period\n"
            "and stellar mass. The orbit is not drawn rather than assumed.",
            ha="center",
            va="center",
            color="#ff8080",
            transform=axes.transAxes,
        )
        axes.set_title(
            "Orbit unavailable for {0}".format(record.name), color="0.85", fontsize=10
        )
        # An empty 0-1 grid would imply there is something to read off it.
        axes.set_xticks([])
        axes.set_yticks([])
        for spine in axes.spines.values():
            spine.set_color("0.25")
        return axes

    display = elements.for_display()
    path = position_at_eccentric_anomaly(display, np.linspace(0.0, 2.0 * np.pi, 720))

    assumed = display.eccentricity.is_assumed or display.semimajor_axis.status.value == "DERIVED"
    axes.plot(
        path[:, 0],
        path[:, 1],
        linestyle="--" if assumed else "-",
        color="#9fb4d8",
        alpha=0.75,
        linewidth=1.2,
    )

    axes.plot(0, 0, "o", color="#ffd257", markersize=13, label=record.host.name)

    # Periapsis marker makes the orientation of an eccentric orbit readable.
    periapsis = position_at_eccentric_anomaly(display, 0.0)
    axes.plot(
        [periapsis[0]], [periapsis[1]], "^", color="#7fd4c1", markersize=6, label="Periapsis"
    )

    subtitle = []
    if mean_anomaly is not None:
        position = position_at_mean_anomaly(display, float(mean_anomaly))
        radius = float(np.linalg.norm(position))
        axes.plot(
            [position[0]], [position[1]], "o", color="#ff6b6b", markersize=9, label=record.name
        )
        subtitle.append("r = {0:.4g} AU".format(radius))
    else:
        subtitle.append("orbital phase not constrained; no current position shown")

    if time_label:
        subtitle.append(time_label)

    limit = float(np.max(np.abs(path[:, :2]))) * 1.2 or 0.02
    axes.set_xlim(-limit, limit)
    axes.set_ylim(-limit, limit)
    axes.set_aspect("equal")
    axes.set_xlabel("AU", color="0.75")
    axes.set_ylabel("AU", color="0.75")
    axes.tick_params(colors="0.75")
    for spine in axes.spines.values():
        spine.set_color("0.3")

    axes.set_title(
        "{0} - {1}".format(record.name, " | ".join(subtitle)), color="0.85", fontsize=10
    )
    axes.legend(loc="upper right", fontsize=7, facecolor="#11151f", labelcolor="0.8")

    notes = []
    if display.eccentricity.is_assumed:
        notes.append("Eccentricity unknown; drawn as a circle.")
    if display.semimajor_axis.status.value == "DERIVED":
        notes.append("Semimajor axis derived from period and stellar mass.")
    if notes:
        axes.text(
            0.02,
            0.02,
            "\n".join(notes),
            transform=axes.transAxes,
            fontsize=7,
            color="#ffb86b",
            va="bottom",
        )
    return axes
