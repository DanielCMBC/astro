"""Explorer C4c: what quantity a spectrum's y axis actually holds.

Before C4c the atmosphere plot labelled its ordinate::

    axes.set_ylabel("Transit depth ({0})".format(first.value.unit))

taken from the *first* spectrum in the collection. That is a guess dressed
as a fact in two separate ways:

* the first series decided the wording for every later series, so an
  eclipse depth or a radius ratio overlaid on a transit depth would be
  labelled "Transit depth" and read as one;
* nothing had ever recorded what the first series was either. The label was
  a hard-coded string, so a table of something else entirely still came out
  of the reader as a transit depth on the screen.

Transit depth, eclipse depth, planet/star flux ratio and radius ratio are
all dimensionless and all plotted against wavelength. They are not the same
measurement, they are not interchangeable, and for a transiting planet the
first and the last differ by a square. A plot cannot tell them apart from
the numbers, which is exactly why the *type* has to travel with the data.

So :class:`ObservableKind` is carried on every
:class:`~astro_explorer.spectroscopy.models.Spectrum`, the axis wording is
derived from it, and two series may share one axis only when
:meth:`ObservableKind.compatible_with` says so.

Units are converted, never relabelled
-------------------------------------

Percent and parts-per-million are two spellings of the same dimensionless
quantity, so a percent series and a ppm series of the same observable may
share an axis - *after* :func:`convert_values`, which multiplies. Rewriting
the unit string without touching the numbers would move a 2.1% transit
depth to 2.1 ppm, four orders of magnitude away, and the curve would look
entirely plausible in both places.
"""

from __future__ import annotations

from enum import Enum

import astropy.units as u
from astropy.units import cds

__all__ = [
    "ObservableKind",
    "PPM",
    "INCOMPATIBLE_OBSERVABLE_KINDS",
    "UNKNOWN_OBSERVABLE_IS_NOT_TRANSIT_DEPTH",
    "UNIT_IS_NOT_CONVERTIBLE",
    "convert_values",
]

#: Parts per million. Astropy has no ``u.ppm``; the CDS unit set does, and
#: it converts against ``u.percent`` by a real factor of 10^4 rather than by
#: a string substitution.
PPM = cds.ppm

INCOMPATIBLE_OBSERVABLE_KINDS = (
    "these spectra measure different observable quantities and cannot share "
    "one y axis; a transit depth, an eclipse depth and a radius ratio are "
    "all dimensionless and none of them is another"
)
UNKNOWN_OBSERVABLE_IS_NOT_TRANSIT_DEPTH = (
    "the observable quantity of this spectrum was never recorded, so it is "
    "labelled unknown; assuming transit depth because that is the common "
    "case is how an unlabelled column becomes a measurement"
)
UNIT_IS_NOT_CONVERTIBLE = (
    "this spectrum's unit cannot be converted to the display unit, and "
    "relabelling it would change the numbers' meaning without changing the "
    "numbers"
)


class ObservableKind(str, Enum):
    """Which measured quantity a spectrum's values are.

    The enum is the contract. Adding a kind here and nowhere else leaves it
    labelled by :attr:`axis_name` and incompatible with every other kind,
    which is the safe default.
    """

    TRANSIT_DEPTH = "TRANSIT_DEPTH"
    """(R_p/R_*)^2 during transit: the fraction of starlight blocked."""

    ECLIPSE_DEPTH = "ECLIPSE_DEPTH"
    """The drop at secondary eclipse: planetary emission plus reflection."""

    PLANET_STAR_FLUX_RATIO = "PLANET_STAR_FLUX_RATIO"
    """F_p/F_*, the flux contrast, not a transit geometry."""

    RADIUS_RATIO = "RADIUS_RATIO"
    """R_p/R_*: the square root of a transit depth, and not a depth."""

    EMISSION_FLUX = "EMISSION_FLUX"
    """An absolute planetary flux, which carries real physical units."""

    UNKNOWN = "UNKNOWN"
    """No observable was recorded. Never silently promoted to a depth."""

    @property
    def is_known(self) -> bool:
        return self is not ObservableKind.UNKNOWN

    @property
    def axis_name(self) -> str:
        """The words that may appear on a y axis for this kind."""
        return {
            ObservableKind.TRANSIT_DEPTH: "Transit depth",
            ObservableKind.ECLIPSE_DEPTH: "Eclipse depth",
            ObservableKind.PLANET_STAR_FLUX_RATIO: "Planet/star flux ratio",
            ObservableKind.RADIUS_RATIO: "Radius ratio R_p/R_*",
            ObservableKind.EMISSION_FLUX: "Planetary emission flux",
            ObservableKind.UNKNOWN: "Unrecorded observable quantity",
        }[self]

    @property
    def label(self) -> str:
        return self.axis_name.lower()

    @property
    def default_unit(self):
        """The unit this kind is conventionally displayed in, if any.

        ``None`` means "keep whatever the source published", which is the
        right answer for an absolute flux and for an unrecorded observable:
        there is nothing to convert *to* without knowing what the number is.
        """
        return {
            ObservableKind.TRANSIT_DEPTH: u.percent,
            ObservableKind.ECLIPSE_DEPTH: u.percent,
            ObservableKind.PLANET_STAR_FLUX_RATIO: u.percent,
            ObservableKind.RADIUS_RATIO: u.dimensionless_unscaled,
            ObservableKind.EMISSION_FLUX: None,
            ObservableKind.UNKNOWN: None,
        }[self]

    def compatible_with(self, other: "ObservableKind") -> bool:
        """May two series of these kinds share one y axis?

        Only when they are the same *known* kind. Two spectra whose
        observable was never recorded are not known to agree either - they
        are two unlabelled columns, and stacking them on one axis asserts
        that they measure the same thing.
        """
        return self.is_known and self is other

    def axis_label(self, unit=None, *, normalization_label: str = "") -> str:
        """The full y-axis string: the quantity, then how it is expressed."""
        text = self.axis_name
        if unit is not None:
            rendered = u.Unit(unit).to_string()
            if rendered and rendered != "":
                text = "{0} ({1})".format(text, rendered)
        if normalization_label:
            text = "{0} - {1}".format(text, normalization_label)
        return text

    @classmethod
    def parse(cls, text: str | None) -> "ObservableKind":
        """Map a recorded observable name onto the enum, or UNKNOWN.

        Deliberately conservative: anything unrecognised is UNKNOWN rather
        than the most likely kind.
        """
        if not text:
            return cls.UNKNOWN
        key = str(text).strip().upper().replace(" ", "_").replace("-", "_")
        try:
            return cls(key)
        except ValueError:
            return cls.UNKNOWN


def convert_values(quantity, unit):
    """Convert a quantity to ``unit``, or raise a stated error.

    A thin wrapper so every unit change in this package goes through one
    place that multiplies rather than renames. ``None`` passes through, so
    an absent uncertainty stays absent instead of becoming a zero array.
    """
    if quantity is None:
        return None
    if unit is None:
        return quantity
    try:
        return quantity.to(unit)
    except u.UnitConversionError as exc:
        raise u.UnitConversionError(
            "{0}: {1} -> {2}".format(UNIT_IS_NOT_CONVERTIBLE, quantity.unit, unit)
        ) from exc
