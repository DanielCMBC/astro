"""Explorer C4c: one resolver from a selected planet to its dataset key.

Selecting data by loose name matching is how ``K2-18 b`` acquires
``K2-180 b``'s atmosphere. The two names share a prefix, the NASA filenames
share it too - ``K2_18_b_...`` and ``K2_180_b_...`` - and a
``startswith`` or an unanchored ``glob`` returns both. The resulting figure
is a real spectrum of a real planet, labelled with the wrong one.

Before C4c the anchoring existed but lived inside
:func:`~astro_explorer.spectroscopy.ipac.spectrum_files_for_planet` as a
private regex, so anything else that wanted to reach the spectroscopy
dataset - the selected-planet model, the evidence table, a future importer
- had to re-derive the same rule and could re-derive it differently.

:class:`PlanetKey` is that rule, once. A caller resolves the selected
planet's display name into a key and asks the key its questions; nothing
matches a filename or an evidence row by hand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["PlanetKey", "resolve_planet_key"]


@dataclass(frozen=True)
class PlanetKey:
    """A selected planet's stable identity in the spectroscopy dataset.

    Attributes
    ----------
    display_name:
        The catalogue name as the rest of the application spells it, e.g.
        ``"K2-18 b"``. This is what a title or a legend shows.
    file_stub:
        The NASA filename prefix, e.g. ``"K2_18_b"``. Spaces and hyphens
        become underscores; nothing else is altered, so two planets that
        differ by one character still differ by one character.
    """

    display_name: str
    file_stub: str

    @property
    def is_empty(self) -> bool:
        return not self.file_stub

    @property
    def filename_pattern(self) -> re.Pattern:
        """``<stub>_<digit>``, anchored at the start.

        The trailing ``_<digit>`` is the load: NASA's files are
        ``<stub>_<version>_<id>_<n>.tbl``, so requiring a digit immediately
        after the stub's underscore is what stops ``K2_18_b`` matching
        ``K2_180_b_...``. Without it the stub is a prefix, and a prefix of a
        planet name is another planet.
        """
        return re.compile(r"^{0}_[0-9]".format(re.escape(self.file_stub)))

    @property
    def glob_pattern(self) -> str:
        """A cheap filesystem prefilter. The regex still decides."""
        return "{0}*.tbl".format(self.file_stub)

    def matches_filename(self, filename: str) -> bool:
        """True when a ``.tbl`` filename belongs to this planet."""
        return bool(self.filename_pattern.match(str(filename)))

    def matches_planet_name(self, name: str) -> bool:
        """True when a recorded planet name is this planet.

        Exact after case folding and whitespace collapse - never a prefix
        or a substring test, for the same reason as the filenames.
        """
        return _canonical_name(name) == _canonical_name(self.display_name)

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return self.display_name


def _canonical_name(name: str) -> str:
    """Case-folded, whitespace-collapsed name. Nothing else is normalised."""
    return " ".join(str(name or "").split()).casefold()


def resolve_planet_key(planet_name: str) -> PlanetKey:
    """The one place a planet name becomes a spectroscopy dataset key."""
    display = " ".join(str(planet_name or "").split())
    return PlanetKey(display_name=display, file_stub=re.sub(r"[ \-]", "_", display))
