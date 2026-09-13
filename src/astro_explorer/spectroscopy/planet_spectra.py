"""Explorer C4c: the selected planet's atmospheric spectra, with provenance.

C4a put a model between the stellar physics and the HR diagram; C4b did the
same for the Planck curve. C4c does it for the one panel that shows a real
*measurement* rather than a computed curve, and the gap was the same shape
again - the figure held the science.

``draw_spectra`` took a :class:`SpectrumCollection` and decided, on the
figure, four things it had no basis to decide:

* what the y axis measures. It read ``first.value.unit`` from whichever
  spectrum happened to be first and printed ``"Transit depth (%)"``. The
  words were a literal in the plot, so any series of anything else was
  labelled a transit depth, and a second series of something else was
  labelled by the first;
* whether an uncertainty exists. ``yerr_array()`` returned ``0.0`` for a
  missing error, so a point nobody had ever measured the precision of drew
  exactly like a point published at +-0;
* whether a local file had failed to parse. It asked
  ``getattr(collection, "errors", None)`` - a fallback that answers "no
  errors" both when there are none and when the attribute was never
  attached;
* what molecules are present. Nothing in the old figure inferred one, but
  nothing stopped it either: the band overlays and the evidence table were
  both loose data the figure drew as it liked.

So this module is the crossing point, and it produces a
:class:`PlanetSpectra`. The plot draws what it is given.

Measurement, interpretation, annotation
---------------------------------------

Three layers, and C4c's whole job is that they do not leak into each other::

    MEASUREMENT     wavelength + value + asymmetric uncertainty + unit
                    + origin (facility, instrument, publication, file)

    INTERPRETATION  MolecularEvidence: a published statement about a
                    molecule, with a DetectionStatus and its source

    ANNOTATION      indicative band centres drawn as vertical guides

A band centre near a measured feature is a coincidence of the x axis. It is
not evidence, it cannot become evidence by being drawn, and only a
:class:`~astro_explorer.spectroscopy.molecular_evidence.DetectionStatus` of
``DETECTED`` may be phrased as presence. :attr:`PlanetSpectra.band_caveat`
is on the model so the figure cannot render overlays without it.

Origins are not merged
----------------------

One spectrum is one measurement origin: one planet, one spectrum type, one
facility, one instrument, one publication, one file.
:meth:`SpectrumCollection.concatenated` still raises. This model keeps the
series as a tuple and converts each one *individually* into the display
unit; it never averages, stitches, rebins or interleaves them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import astropy.units as u
import numpy as np

from .identity import PlanetKey, resolve_planet_key
from .models import Spectrum, SpectrumCollection, SpectrumParseFailure
from .molecular_evidence import DetectionStatus, EvidenceTable, MolecularEvidence
from .normalization import BAND_OVERLAY_CAVEAT, Normalization, normalize
from .observable import ObservableKind

__all__ = [
    "NO_LOCAL_SPECTRUM",
    "SPECTRUM_PARSE_FAILED",
    "UNSUPPORTED_OBSERVABLE",
    "INCOMPATIBLE_SERIES",
    "DEFAULT_WAVELENGTH_UNIT",
    "SEPARATE_ORIGINS_NOTE",
    "PlanetSpectra",
    "planet_spectra",
]

NO_LOCAL_SPECTRUM = (
    "no local atmospheric spectrum is committed for this planet; a flat "
    "line, a nearby planet's spectrum or a generic example would all look "
    "like a measurement of this one"
)
SPECTRUM_PARSE_FAILED = (
    "a local spectrum file exists for this planet and did not survive "
    "strict parsing; that is a different state from having no measurement, "
    "and the file names are listed rather than the panel left blank"
)
UNSUPPORTED_OBSERVABLE = (
    "this spectrum's values cannot be expressed in the display unit for "
    "their observable, so they are not drawn; relabelling the axis would "
    "change what the numbers mean without changing the numbers"
)
INCOMPATIBLE_SERIES = (
    "these spectra do not all measure the same observable quantity, so they "
    "cannot share one y axis; a transit depth, an eclipse depth and a "
    "radius ratio are all dimensionless and none of them is another"
)

#: Wavelength axis unit. Microns are the convention for these tables and
#: the conversion from the source unit is a real one.
DEFAULT_WAVELENGTH_UNIT = u.micron

SEPARATE_ORIGINS_NOTE = (
    "Each series is one instrument, one publication, one file. Measurements "
    "are never merged, averaged or stitched."
)

#: The same contract, phrased for a panel that has no series to point at.
#:
#: "Each series is one instrument" on an empty panel describes nothing that
#: is on screen. The rule still holds and is still worth stating, in the
#: tense that matches what the reader is looking at.
SEPARATE_ORIGINS_NOTE_WHEN_ABSENT = (
    "When a spectrum is present, each series is one instrument, one "
    "publication and one file. Measurements are never merged, averaged or "
    "stitched."
)


@dataclass(frozen=True)
class PlanetSpectra:
    """The selected planet's spectra, or the reason there are none.

    Holds :class:`~astro_explorer.spectroscopy.models.Spectrum` objects -
    the same objects the reader produced, converted into one display unit
    and nothing else - so a caller can ask the model anything it could have
    asked the measurement: the facility, the publication, which points have
    a published uncertainty and which do not.

    A planet with no spectrum is still a :class:`PlanetSpectra`. It carries
    the reasons in :attr:`blockers`, which is what lets a figure say "no
    local spectrum" or "a local file failed to parse" instead of drawing an
    empty panel that reads as a broken selection.
    """

    planet: PlanetKey
    series: tuple[Spectrum, ...] = ()
    observable: ObservableKind = ObservableKind.UNKNOWN
    display_unit: u.UnitBase | None = None
    wavelength_unit: u.UnitBase = DEFAULT_WAVELENGTH_UNIT
    normalization: Normalization = Normalization.NONE
    blockers: tuple[str, ...] = ()
    parse_errors: tuple[SpectrumParseFailure, ...] = ()
    evidence: tuple[MolecularEvidence, ...] = ()
    metadata: dict = field(default_factory=dict)

    # -- availability ----------------------------------------------------
    @property
    def name(self) -> str:
        return self.planet.display_name or "unknown planet"

    @property
    def is_available(self) -> bool:
        return not self.blockers and bool(self.series)

    @property
    def has_parse_errors(self) -> bool:
        return bool(self.parse_errors)

    def __len__(self) -> int:
        return len(self.series)

    def __iter__(self):
        return iter(self.series)

    @property
    def point_count(self) -> int:
        """Total measurement points across every series.

        One source row is one point; nothing here creates or drops one, so
        this is the number a one-to-one check compares against the files.
        """
        return sum(len(spectrum) for spectrum in self.series)

    # -- the axes, typed rather than assumed -----------------------------
    @property
    def axis_label(self) -> str:
        """The y-axis string, derived from the observable, never guessed."""
        return self.observable.axis_label(
            self.display_unit,
            normalization_label=(
                self.normalization.label if self.normalization.is_display_only else ""
            ),
        )

    @property
    def wavelength_axis_label(self) -> str:
        return "Wavelength ({0})".format(u.Unit(self.wavelength_unit).to_string())

    def wavelength_range(self) -> tuple[float, float] | None:
        """``(low, high)`` in :attr:`wavelength_unit`, or ``None``."""
        if not self.series:
            return None
        values = [s.wavelength.to_value(self.wavelength_unit) for s in self.series]
        combined = np.concatenate(values)
        finite = combined[np.isfinite(combined)]
        if not finite.size:
            return None
        return float(np.min(finite)), float(np.max(finite))

    # -- uncertainty, still three states ---------------------------------
    @property
    def has_unknown_uncertainty(self) -> bool:
        return any(s.has_unknown_uncertainty for s in self.series)

    @property
    def points_partial_uncertainty(self) -> int:
        """Points with exactly one published side.

        Counted apart from the absent ones: a point whose upper error is
        published and whose lower one is not has a real measured
        uncertainty, and describing it as unpublished discards it.
        """
        return sum(
            int(np.count_nonzero(s.uncertainty_partial)) for s in self.series
        )

    @property
    def points_missing_uncertainty(self) -> int:
        """Points with neither side published."""
        return sum(
            int(np.count_nonzero(s.uncertainty_absent)) for s in self.series
        )

    # -- legend entries, distinct even when the origin repeats -----------
    def legend_labels(self) -> tuple[str, ...]:
        """One compact entry per series, never two reading the same.

        One publication often ships several reductions with the same
        instrument - WASP-39 b has three Powell et al. 2024 MIRI LRS
        tables. Three identical legend entries would put back exactly the
        collapse that adding ``source_file`` to
        :attr:`Spectrum.origin_key` was meant to prevent, so a repeated
        label is numbered and :meth:`describe` names the file.
        """
        base = [spectrum.legend_label for spectrum in self.series]
        totals = Counter(base)
        seen: Counter = Counter()
        labels = []
        for text in base:
            if totals[text] == 1:
                labels.append(text)
                continue
            seen[text] += 1
            labels.append("{0} [{1} of {2}]".format(text, seen[text], totals[text]))
        return tuple(labels)

    # -- interpretation, kept separate -----------------------------------
    @property
    def band_caveat(self) -> str:
        """The sentence a figure must show whenever it draws band overlays."""
        return BAND_OVERLAY_CAVEAT

    def detected_molecules(self) -> tuple[MolecularEvidence, ...]:
        """Only entries whose recorded status actually asserts presence."""
        return tuple(
            e for e in self.evidence if e.detection_status.asserts_presence
        )

    def evidence_for(self, molecule: str) -> tuple[MolecularEvidence, ...]:
        target = str(molecule).strip().casefold()
        return tuple(
            e for e in self.evidence if e.molecule.strip().casefold() == target
        )

    def status_for(self, molecule: str) -> DetectionStatus:
        """The strongest recorded status for a molecule, else UNKNOWN.

        There is no path from a band overlay to this method. A molecule with
        a guide line at 4.3 micron and no published statement is UNKNOWN,
        which is what an annotation is worth as evidence.
        """
        entries = self.evidence_for(molecule)
        for status in (
            DetectionStatus.DETECTED,
            DetectionStatus.TENTATIVE,
            DetectionStatus.DISPUTED,
            DetectionStatus.UPPER_LIMIT,
            DetectionStatus.NOT_DETECTED,
        ):
            if any(e.detection_status is status for e in entries):
                return status
        return DetectionStatus.UNKNOWN

    def evidence_lines(self) -> list[str]:
        """Interpretation lines, each naming its status and its source."""
        if not self.evidence:
            return [
                "No published molecular evidence recorded for {0}.".format(self.name)
            ]
        return [entry.summary_line() for entry in self.evidence]

    # -- labels the UI must show -----------------------------------------
    def title(self) -> str:
        if not self.is_available:
            return "{0} - no atmospheric spectrum".format(self.name)
        count = len(self.series)
        return "{0} - {1}, {2} measurement{3} ({4} point{5})".format(
            self.name,
            self.observable.label,
            count,
            "" if count == 1 else "s",
            self.point_count,
            "" if self.point_count == 1 else "s",
        )

    def describe(self) -> list[str]:
        """Lines that never hide a substitution or a missing measurement."""
        lines = [
            "Planet:             {0}".format(self.name),
            "Observable:         {0}".format(self.observable.axis_name),
            "Display unit:       {0}".format(
                "source units" if self.display_unit is None
                else u.Unit(self.display_unit).to_string()
            ),
            "Normalisation:      {0}".format(self.normalization.label),
            "Series:             {0}".format(len(self.series)),
            "Points:             {0}".format(self.point_count),
        ]
        for spectrum, legend in zip(self.series, self.legend_labels()):
            lines.append(
                "  - {0} [{1} point(s), {2}]".format(
                    spectrum.label, len(spectrum), spectrum.source_file
                )
            )
            if legend != spectrum.legend_label:
                lines.append("      legend: {0}".format(legend))
        if self.points_partial_uncertainty:
            lines.append(
                "Uncertainty:        one side only on {0} point(s); the "
                "published side is kept".format(self.points_partial_uncertainty)
            )
        if self.points_missing_uncertainty:
            lines.append(
                "Uncertainty:        unpublished on {0} point(s); shown as "
                "unknown, not as zero".format(self.points_missing_uncertainty)
            )
        for failure in self.parse_errors:
            lines.append("Parse failure:      {0}".format(failure.message))
        for reason in self.blockers:
            lines.append("Unavailable:        {0}".format(reason))
        lines.append("Origins:            {0}".format(SEPARATE_ORIGINS_NOTE))
        lines.append("Band overlays:      {0}".format(self.band_caveat))
        return lines


def planet_spectra(
    planet_name,
    collection: SpectrumCollection | None,
    *,
    evidence: EvidenceTable | None = None,
    normalization: Normalization = Normalization.NONE,
    wavelength_unit=DEFAULT_WAVELENGTH_UNIT,
) -> PlanetSpectra:
    """Build the selected planet's spectra view, or say why there is none.

    Takes the collection the reader produced, so this function does no I/O
    and reaches no network: whatever
    :func:`~astro_explorer.spectroscopy.ipac.read_planet_spectra` found on
    disk is all there is, and "nothing" stays "nothing".

    The order of operations matters. Compatibility is checked *before* any
    conversion, so an eclipse depth is refused rather than converted into a
    transit depth's unit and drawn beside one.
    """
    key = (
        planet_name
        if isinstance(planet_name, PlanetKey)
        else resolve_planet_key(planet_name)
    )
    failures = tuple(collection.errors) if collection is not None else ()
    evidence_rows = (
        tuple(evidence.for_planet(key.display_name)) if evidence is not None else ()
    )

    def unavailable(*reasons: str) -> PlanetSpectra:
        return PlanetSpectra(
            planet=key,
            normalization=normalization,
            wavelength_unit=wavelength_unit,
            blockers=tuple(reasons),
            parse_errors=failures,
            evidence=evidence_rows,
        )

    if collection is None or collection.is_empty:
        # Two different states, and the difference is the whole point: a
        # planet nobody has observed, versus a file that exists and would
        # not read.
        return unavailable(SPECTRUM_PARSE_FAILED if failures else NO_LOCAL_SPECTRUM)

    kinds = collection.observable_kinds()
    observable = kinds[0]
    if len(kinds) > 1:
        return unavailable(INCOMPATIBLE_SERIES)
    if not observable.is_known and len(collection) > 1:
        # Two unlabelled columns are not known to be the same measurement,
        # and stacking them on one axis would assert that they are.
        return unavailable(INCOMPATIBLE_SERIES)

    target_unit = observable.default_unit
    if target_unit is None:
        target_unit = collection.spectra[0].value.unit

    converted: list[Spectrum] = []
    for spectrum in collection:
        try:
            in_unit = spectrum.to_unit(target_unit)
        except u.UnitConversionError:
            return unavailable(UNSUPPORTED_OBSERVABLE)
        in_axis = in_unit.with_wavelength_unit(wavelength_unit)
        converted.append(normalize(in_axis, normalization))

    display_unit = converted[0].value.unit if converted else target_unit

    return PlanetSpectra(
        planet=key,
        series=tuple(converted),
        observable=observable,
        display_unit=display_unit,
        wavelength_unit=wavelength_unit,
        normalization=normalization,
        parse_errors=failures,
        evidence=evidence_rows,
    )
