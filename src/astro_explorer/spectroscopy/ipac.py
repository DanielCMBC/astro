"""IPAC atmospheric table reader (roadmap section 3.1, P0).

The original parser split each row on whitespace and assumed the first three
fields were wavelength, transit depth and error.  In the NASA atmospheric
tables shipped with this repository the real column order is::

    CENTRALWAVELNG  BANDWIDTH  PL_TRANDEP  PL_TRANDEPERR1  PL_TRANDEPERR2 ...

so the program plotted CENTRALWAVELNG against BANDWIDTH - the band width,
not the signal - and treated the transit depth as the error bar.

This module reads the tables with :func:`astropy.table.Table.read` using the
``ascii.ipac`` format, addresses columns by name, and keeps the header
metadata (planet, spectrum type, instrument, facility, reference) attached to
the resulting :class:`~astro_explorer.spectroscopy.models.Spectrum`.

Positional parsing is never used, not even as a fallback: a table whose
columns cannot be identified by name is rejected rather than guessed at.

Explorer C4c added two things and removed one.

The reader now records *what the value column is*. ``PL_TRANDEP`` is a
transit depth because the NASA column is defined as one, so the resulting
:class:`~astro_explorer.spectroscopy.models.Spectrum` carries
:attr:`~astro_explorer.spectroscopy.observable.ObservableKind.TRANSIT_DEPTH`
and a plot no longer has to assume it - see
:data:`COLUMN_OBSERVABLES`.

Which files belong to a planet is decided by
:class:`~astro_explorer.spectroscopy.identity.PlanetKey`, so the anchoring
that keeps ``K2-18 b`` away from ``K2-180 b`` is one rule shared with every
other consumer rather than a private regex in this module.

And :func:`read_planet_spectra` no longer attaches its failures with
``setattr``: they are a declared field of the collection, because whether a
local file failed to parse is scientific load state and a view must not have
to discover it through a ``getattr`` fallback.
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.table import Table

from .identity import PlanetKey, resolve_planet_key
from .models import Spectrum, SpectrumCollection, SpectrumParseFailure
from .observable import ObservableKind

__all__ = [
    "read_ipac_spectrum",
    "read_planet_spectra",
    "spectrum_files_for_planet",
    "REQUIRED_COLUMNS",
    "COLUMN_OBSERVABLES",
    "SpectrumParseError",
]


class SpectrumParseError(ValueError):
    """Raised when a table cannot be interpreted without guessing."""


#: Columns the reader needs by name.  Absence is an error, not a fallback.
REQUIRED_COLUMNS = ("CENTRALWAVELNG", "PL_TRANDEP")

#: Optional columns, used when present.
OPTIONAL_COLUMNS = ("BANDWIDTH", "PL_TRANDEPERR1", "PL_TRANDEPERR2")

#: Which measured quantity each value column holds (Explorer C4c).
#:
#: The reader is what knows this. ``PL_TRANDEP`` is a transit depth because
#: the NASA column is defined as one, and a plot downstream should not have
#: to guess from the numbers - a transit depth, an eclipse depth and a
#: radius ratio are all dimensionless and all plotted against wavelength.
COLUMN_OBSERVABLES = {
    "PL_TRANDEP": ObservableKind.TRANSIT_DEPTH,
    "PL_OCCDEP": ObservableKind.ECLIPSE_DEPTH,
    "PL_RATROR": ObservableKind.RADIUS_RATIO,
}

#: Header keywords carrying provenance.
_METADATA_KEYS = ("PL_NAME", "SPEC_TYPE", "INSTRUMENT", "FACILITY", "REFERENCE", "NOTE")


def _read_header_keywords(path: Path) -> dict[str, str]:
    """Read the backslash-prefixed IPAC keyword block.

    Astropy exposes these through ``table.meta['keywords']``, but reading
    them directly keeps the values available even for tables that fail the
    strict parse, so an error message can still name the planet.
    """
    keywords: dict[str, str] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line.startswith("\\"):
                if line.startswith("|"):
                    break
                continue
            if "=" not in line:
                continue
            key, value = line[1:].split("=", 1)
            keywords[key.strip().upper()] = value.strip()
    return keywords


def _keyword(keywords: dict[str, str], meta: dict, name: str, default: str = "") -> str:
    value = keywords.get(name)
    if value is None:
        raw = (meta or {}).get("keywords", {}).get(name)
        if isinstance(raw, dict):
            value = raw.get("value")
        elif raw is not None:
            value = raw
    if value is None:
        return default
    text = str(value).strip()
    return "" if text.lower() in ("none", "null", "") else text


def _column_unit(table: Table, name: str, fallback: u.UnitBase) -> u.UnitBase:
    """Unit declared in the table header, or ``fallback``.

    IPAC tables write units such as ``microns`` and ``%`` in the third
    header row; honouring them means the reader does not assume microns.
    """
    column = table[name]
    unit = getattr(column, "unit", None)
    if unit is None:
        return fallback
    try:
        return u.Unit(str(unit))
    except (ValueError, TypeError):
        return fallback


def _masked_to_nan(table: Table, name: str) -> np.ndarray:
    """Column as float64 with masked/null entries turned into NaN."""
    column = table[name]
    data = np.asarray(column.filled(np.nan) if hasattr(column, "filled") else column)
    return data.astype(np.float64)


def read_ipac_spectrum(path) -> Spectrum:
    """Read one ``.tbl`` atmospheric table into a :class:`Spectrum`.

    Raises
    ------
    SpectrumParseError
        If the file is not a readable IPAC table, or does not contain the
        columns this reader needs by name.
    """
    path = Path(path)
    keywords = _read_header_keywords(path)

    try:
        table = Table.read(str(path), format="ascii.ipac")
    except Exception as exc:  # astropy raises a variety of parse errors
        raise SpectrumParseError("{0}: not a readable IPAC table ({1})".format(path.name, exc)) from exc

    missing = [name for name in REQUIRED_COLUMNS if name not in table.colnames]
    if missing:
        raise SpectrumParseError(
            "{0}: missing required column(s) {1}; refusing to guess column "
            "positions".format(path.name, ", ".join(missing))
        )

    wavelength_unit = _column_unit(table, "CENTRALWAVELNG", u.micron)
    depth_unit = _column_unit(table, "PL_TRANDEP", u.percent)

    wavelength = _masked_to_nan(table, "CENTRALWAVELNG")
    depth = _masked_to_nan(table, "PL_TRANDEP")

    def optional(name: str, unit: u.UnitBase):
        if name not in table.colnames:
            return None
        return _masked_to_nan(table, name) * unit

    bandwidth = optional("BANDWIDTH", wavelength_unit)
    err_plus = optional("PL_TRANDEPERR1", depth_unit)
    err_minus = optional("PL_TRANDEPERR2", depth_unit)

    # Keep only rows where both axes are real numbers.  Rows are dropped
    # together so the arrays stay aligned.
    keep = np.isfinite(wavelength) & np.isfinite(depth)

    def apply(quantity):
        if quantity is None:
            return None
        return np.abs(quantity[keep])

    return Spectrum(
        observable=COLUMN_OBSERVABLES.get("PL_TRANDEP", ObservableKind.UNKNOWN),
        planet=_keyword(keywords, table.meta, "PL_NAME"),
        spectrum_type=_keyword(keywords, table.meta, "SPEC_TYPE"),
        facility=_keyword(keywords, table.meta, "FACILITY"),
        instrument=_keyword(keywords, table.meta, "INSTRUMENT"),
        wavelength=wavelength[keep] * wavelength_unit,
        value=depth[keep] * depth_unit,
        bandwidth=None if bandwidth is None else bandwidth[keep],
        error_plus=apply(err_plus),
        error_minus=apply(err_minus),
        reference=_keyword(keywords, table.meta, "REFERENCE"),
        source_file=path.name,
        note=_keyword(keywords, table.meta, "NOTE"),
        metadata={key: keywords[key] for key in _METADATA_KEYS if key in keywords},
    )


def spectrum_files_for_planet(planet_name: str | PlanetKey, directories) -> list[Path]:
    """Local ``.tbl`` files belonging to ``planet_name``.

    Matching is anchored on the ``<stub>_<number>`` pattern so that
    ``K2-18 b`` does not also pick up ``K2-180 b``. The rule itself lives on
    :class:`~astro_explorer.spectroscopy.identity.PlanetKey` rather than
    here, so the selected-planet model and this reader cannot drift into
    two different answers about which files are a planet's.
    """
    key = (
        planet_name
        if isinstance(planet_name, PlanetKey)
        else resolve_planet_key(planet_name)
    )
    if key.is_empty:
        return []

    found: list[Path] = []
    seen: set[Path] = set()
    for directory in directories:
        directory = Path(directory)
        if not directory.exists():
            continue
        for candidate in sorted(directory.glob(key.glob_pattern)):
            if not key.matches_filename(candidate.name):
                continue
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return found


def read_planet_spectra(planet_name: str | PlanetKey, directories) -> SpectrumCollection:
    """Read every local spectrum for a planet, keeping them separate.

    Unreadable files are skipped and recorded as
    :class:`~astro_explorer.spectroscopy.models.SpectrumParseFailure`
    entries on the collection rather than raising, so one malformed table
    cannot hide every other measurement for that planet.

    The failures are a declared field, not an attribute attached with
    ``setattr`` afterwards. A view asking "did a local file fail to parse?"
    gets a list either way, so "no local spectrum" and "a local spectrum
    that would not read" stay two different answers instead of collapsing
    into whatever ``getattr(collection, "errors", None)`` happens to return.
    """
    key = (
        planet_name
        if isinstance(planet_name, PlanetKey)
        else resolve_planet_key(planet_name)
    )
    collection = SpectrumCollection(planet=key.display_name)

    for path in spectrum_files_for_planet(key, directories):
        try:
            collection.add(read_ipac_spectrum(path))
        except SpectrumParseError as exc:
            collection.add_error(
                SpectrumParseFailure(source_file=path.name, message=str(exc))
            )

    return collection
