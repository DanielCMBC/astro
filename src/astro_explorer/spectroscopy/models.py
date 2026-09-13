"""The :class:`Spectrum` object (roadmap section 13).

An atmospheric spectrum is not "all points for a planet".  It is one
measurement, by one instrument, on one facility, published in one paper.
Merging two of them because they share a planet name destroys the science.
:class:`Spectrum` therefore keeps its metadata and refuses to concatenate
with a spectrum from a different origin.

Explorer C4c: unknown is not zero
---------------------------------

``yerr_array()`` used to end like this::

    np.where(np.isfinite(minus), minus, 0.0)

which turns three different states into one number. A point whose
uncertainty was never published, a point whose lower error is masked in the
source table, and a point the authors really did publish at +-0 all came out
as a zero-length error bar. The first two are *unknown* and the third is a
claim; drawing them identically asserts the claim for all three, and a
reader has no way to tell which is which.

The values are no longer flattened. An absent uncertainty *column* is
``None``, an absent uncertainty *value* is ``NaN``, and a published zero is
``0.0`` - three distinguishable states, exposed through
:attr:`Spectrum.uncertainty_known` so a plot can draw them differently
rather than a model pretending they are the same.

Explorer C4c: the observable is typed
-------------------------------------

:attr:`Spectrum.observable` records *what the values are*. A transit depth,
an eclipse depth and a radius ratio are all dimensionless numbers plotted
against wavelength, and no amount of looking at the array distinguishes
them - see :mod:`astro_explorer.spectroscopy.observable`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import astropy.units as u
import numpy as np

from .observable import ObservableKind, convert_values

__all__ = [
    "Spectrum",
    "SpectrumCollection",
    "SpectrumParseFailure",
    "LEGEND_REFERENCE_LIMIT",
]

#: How much of a publication name a legend entry keeps.
#:
#: "JWST Transiting Exoplanet Community ERS Team 2022" is 49 characters
#: before the instrument is added, and a legend of those is wider than the
#: spectrum it labels. The full name is on :attr:`Spectrum.label` and in
#: :meth:`Spectrum.describe`, so nothing is lost - only the legend is short.
LEGEND_REFERENCE_LIMIT = 28

#: ``Mid-Infrared Instrument (MIRI) - LRS`` -> ``MIRI - LRS``.
_INSTRUMENT_ACRONYM = re.compile(r"^.*?\(([^)]+)\)")


def _short_instrument(name: str) -> str:
    """The instrument's acronym plus whatever qualifies it.

    NASA spells instruments out and then gives the acronym in brackets, so
    the first half is the same words on every row and the discriminating
    part - ``- LRS``, ``- G395H``, ``- PRISM`` - is at the end.
    """
    match = _INSTRUMENT_ACRONYM.match(name)
    if match:
        return "{0}{1}".format(match.group(1), name[match.end():]).strip()
    return name.strip()


def _meaningful(text: str) -> str:
    """A metadata string, or "" for the archive's spellings of absent."""
    value = (text or "").strip()
    return "" if value.lower() in ("", "none", "null") else value


@dataclass(frozen=True)
class Spectrum:
    """One atmospheric spectrum with its full provenance.

    Attributes
    ----------
    wavelength:
        Band centres, as a :class:`~astropy.units.Quantity`.
    bandwidth:
        Band widths; the x error bar, not the y value.  Confusing these two
        was the original parser bug (roadmap section 3.1).
    value:
        The measured quantity. What quantity it is lives in
        :attr:`observable`, not in a plot's label.
    error_plus, error_minus:
        Asymmetric uncertainties, stored as non-negative magnitudes.
        ``None`` means the source published no such column at all; ``NaN``
        in an entry means that one point has no published value on that
        side. Neither is ever collapsed to zero.
    observable:
        Which measured quantity :attr:`value` holds.
    """

    planet: str
    spectrum_type: str
    facility: str
    instrument: str
    wavelength: u.Quantity
    value: u.Quantity
    bandwidth: u.Quantity | None = None
    error_plus: u.Quantity | None = None
    error_minus: u.Quantity | None = None
    reference: str = ""
    source_file: str = ""
    note: str = ""
    observable: ObservableKind = ObservableKind.UNKNOWN
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(np.size(self.wavelength))

    @property
    def is_empty(self) -> bool:
        return len(self) == 0

    @property
    def origin_key(self) -> tuple[str, str, str, str, str, str]:
        """Identity of the measurement, used to keep spectra separate.

        The source file is part of the identity (Explorer C4c). One
        publication often ships several reductions of the same planet with
        the same instrument - WASP-39 b has 27 committed tables and only 19
        distinct publication/instrument pairs - and without the filename
        those collapse into one "origin", which is the first step of
        treating them as one measurement.
        """
        return (
            self.planet,
            self.spectrum_type,
            self.facility,
            self.instrument,
            self.reference,
            self.source_file,
        )

    @property
    def label(self) -> str:
        """Full origin: publication, instrument and facility."""
        parts = [p for p in (self.instrument, self.facility) if _meaningful(p)]
        origin = " / ".join(parts) if parts else "unknown instrument"
        if _meaningful(self.reference):
            return "{0} ({1})".format(self.reference, origin)
        return "{0} - {1}".format(origin, self.source_file or "local file")

    @property
    def legend_label(self) -> str:
        """Compact legend entry: the publication and the instrument.

        :attr:`label` names the facility too, which for JWST runs past
        sixty characters and pushes a legend across the spectrum it is
        labelling. Dropping it here is a layout decision, not a loss of
        provenance: the facility stays on :attr:`label`, in
        :meth:`describe` and in the information panel.
        """
        reference = _meaningful(self.reference)
        instrument = _short_instrument(_meaningful(self.instrument))
        if len(reference) > LEGEND_REFERENCE_LIMIT:
            reference = reference[: LEGEND_REFERENCE_LIMIT - 1].rstrip() + "…"
        if reference and instrument:
            return "{0} ({1})".format(reference, instrument)
        if reference:
            return reference
        if instrument:
            return instrument
        return self.source_file or "unknown origin"

    # -- uncertainty: three states, kept apart ---------------------------
    @property
    def has_errors(self) -> bool:
        """True when the source published an uncertainty column at all."""
        return self.error_plus is not None or self.error_minus is not None

    def _side_known(self, side: u.Quantity | None) -> np.ndarray:
        if side is None:
            return np.zeros(len(self), dtype=bool)
        return np.isfinite(np.asarray(side.value, dtype=np.float64))

    @property
    def error_plus_known(self) -> np.ndarray:
        """Per-point mask: does this point have a published upper error?"""
        return self._side_known(self.error_plus)

    @property
    def error_minus_known(self) -> np.ndarray:
        """Per-point mask: does this point have a published lower error?"""
        return self._side_known(self.error_minus)

    @property
    def uncertainty_known(self) -> np.ndarray:
        """``(2, N)`` mask, lower row first, matching :meth:`yerr_array`."""
        return np.vstack([self.error_minus_known, self.error_plus_known])

    @property
    def uncertainty_complete(self) -> np.ndarray:
        """Per-point mask: both sides published."""
        return self.error_minus_known & self.error_plus_known

    @property
    def uncertainty_partial(self) -> np.ndarray:
        """Per-point mask: exactly one side published.

        A distinct state from both and from neither. The published side is
        a real measurement and must not be described as absent, and the
        unpublished side must not be mirrored from it - an asymmetric
        uncertainty is asymmetric for a reason.
        """
        return self.error_minus_known ^ self.error_plus_known

    @property
    def uncertainty_absent(self) -> np.ndarray:
        """Per-point mask: neither side published."""
        return ~(self.error_minus_known | self.error_plus_known)

    @property
    def has_unknown_uncertainty(self) -> bool:
        """True when at least one point is missing at least one side."""
        return bool(np.any(~self.uncertainty_complete))

    def yerr_array(self) -> np.ndarray | None:
        """``(2, N)`` array for matplotlib ``errorbar``, lower row first.

        ``None`` when the source published no uncertainty column at all.
        Otherwise every entry is one of three *distinguishable* things:

        ``0.0``
            a published zero - the authors' claim, drawn as a zero bar;
        ``NaN``
            unknown - no value was published for that point and side;
        anything else
            the published magnitude.

        The NaN is the point of the method. Before C4c this returned zeros
        for the unknown case, which drew a missing uncertainty as a claim of
        perfect precision. Pair it with :attr:`uncertainty_known` and draw
        the unknown points differently rather than filling the gap in.
        """
        if not self.has_errors:
            return None
        unit = self.value.unit
        unknown = np.full(len(self), np.nan)

        def side(quantity):
            if quantity is None:
                return unknown
            return np.abs(np.asarray(quantity.to_value(unit), dtype=np.float64))

        return np.vstack([side(self.error_minus), side(self.error_plus)])

    # -- units: converted, never relabelled ------------------------------
    def to_unit(self, unit) -> "Spectrum":
        """A copy whose values and uncertainties are expressed in ``unit``.

        The numbers change with the unit - percent to ppm multiplies by
        10^4 - because the alternative is a spectrum whose label says ppm
        and whose values are still percent. Uncertainties convert with the
        signal, so an asymmetric pair stays the same fraction of it.

        Raises :class:`astropy.units.UnitConversionError` when the two units
        are not the same physical quantity.
        """
        if unit is None or self.value.unit == u.Unit(unit):
            return self
        return self._replace(
            value=convert_values(self.value, unit),
            error_plus=convert_values(self.error_plus, unit),
            error_minus=convert_values(self.error_minus, unit),
        )

    def with_wavelength_unit(self, unit) -> "Spectrum":
        """A copy whose wavelength axis - centres and widths - is in ``unit``."""
        if unit is None or self.wavelength.unit == u.Unit(unit):
            return self
        return self._replace(
            wavelength=convert_values(self.wavelength, unit),
            bandwidth=convert_values(self.bandwidth, unit),
        )

    def _replace(self, **changes) -> "Spectrum":
        fields = dict(
            planet=self.planet,
            spectrum_type=self.spectrum_type,
            facility=self.facility,
            instrument=self.instrument,
            wavelength=self.wavelength,
            value=self.value,
            bandwidth=self.bandwidth,
            error_plus=self.error_plus,
            error_minus=self.error_minus,
            reference=self.reference,
            source_file=self.source_file,
            note=self.note,
            observable=self.observable,
            metadata=dict(self.metadata),
        )
        fields.update(changes)
        return Spectrum(**fields)

    def sorted_by_wavelength(self) -> "Spectrum":
        """A copy ordered by wavelength, for line plots."""
        order = np.argsort(self.wavelength.value)

        def reorder(quantity):
            return None if quantity is None else quantity[order]

        return self._replace(
            wavelength=self.wavelength[order],
            value=self.value[order],
            bandwidth=reorder(self.bandwidth),
            error_plus=reorder(self.error_plus),
            error_minus=reorder(self.error_minus),
        )

    def describe(self) -> list[str]:
        """Provenance lines for the information panel."""
        lines = [
            "Planet:     {0}".format(self.planet or "unknown"),
            "Type:       {0}".format(self.spectrum_type or "unknown"),
            "Observable: {0}".format(self.observable.axis_name),
            "Facility:   {0}".format(self.facility or "unknown"),
            "Instrument: {0}".format(self.instrument or "unknown"),
            "Reference:  {0}".format(self.reference or "unknown"),
            "Points:     {0}".format(len(self)),
            "File:       {0}".format(self.source_file or "unknown"),
        ]
        partial = int(np.count_nonzero(self.uncertainty_partial))
        absent = int(np.count_nonzero(self.uncertainty_absent))
        if not self.has_errors:
            lines.append("Uncertainty: none published")
        else:
            if partial:
                lines.append(
                    "Uncertainty: one side only on {0} of {1} point(s); the "
                    "published side is kept".format(partial, len(self))
                )
            if absent:
                lines.append(
                    "Uncertainty: unpublished on {0} of {1} point(s); those "
                    "are not drawn as zero".format(absent, len(self))
                )
        return lines


@dataclass(frozen=True)
class SpectrumParseFailure:
    """One local file that exists and could not be read strictly.

    A structural type rather than a string bolted on with ``setattr``: the
    difference between "this planet has no local spectrum" and "this planet
    has a local spectrum that failed to parse" is scientific load state, and
    a view must be able to ask for it without a ``getattr`` fallback that
    silently answers ``None`` when the attribute was never attached.
    """

    source_file: str
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass
class SpectrumCollection:
    """Several spectra for one planet, deliberately kept apart.

    Roadmap section 13: the user may choose to overlay spectra, but the
    application must never silently merge instruments, facilities, epochs,
    publications or reductions into a single curve.
    """

    planet: str
    spectra: list[Spectrum] = field(default_factory=list)
    errors: list[SpectrumParseFailure] = field(default_factory=list)

    def add(self, spectrum: Spectrum) -> None:
        if spectrum.is_empty:
            return
        self.spectra.append(spectrum)

    def add_error(self, failure: SpectrumParseFailure) -> None:
        self.errors.append(failure)

    def __len__(self) -> int:
        return len(self.spectra)

    def __iter__(self):
        return iter(self.spectra)

    @property
    def is_empty(self) -> bool:
        return not self.spectra

    @property
    def has_parse_errors(self) -> bool:
        return bool(self.errors)

    def observable_kinds(self) -> list[ObservableKind]:
        """Distinct observable kinds present, in first-seen order."""
        seen: list[ObservableKind] = []
        for spectrum in self.spectra:
            if spectrum.observable not in seen:
                seen.append(spectrum.observable)
        return seen

    def origins(self) -> list[tuple[str, str, str, str, str, str]]:
        """Distinct measurement origins present in the collection."""
        seen: list[tuple[str, str, str, str, str, str]] = []
        for spectrum in self.spectra:
            if spectrum.origin_key not in seen:
                seen.append(spectrum.origin_key)
        return seen

    def by_type(self, spectrum_type: str) -> "SpectrumCollection":
        return SpectrumCollection(
            planet=self.planet,
            spectra=[s for s in self.spectra if s.spectrum_type == spectrum_type],
            errors=list(self.errors),
        )

    def concatenated(self) -> None:
        """Deliberately unavailable.

        Merging spectra from different instruments into one array is the
        anti-pattern roadmap section 13 forbids.  Iterate and plot each
        spectrum separately instead.
        """
        raise NotImplementedError(
            "spectra from different instruments, facilities, epochs or "
            "publications must not be merged; iterate the collection instead"
        )
