"""The coordinator demo, without a window.

MVP freeze. Everything the demo shell shows is decided here, so the route can
be tested without Tk, a GL context or a display: which system opens, what is
selected, which instant the clock stands at, and which planet the science
views describe. The shell in :mod:`astro_explorer.ui.demo_shell` only draws.

One selection drives every view. The 3D scene, the information panel, the
H-R diagram, the blackbody curve and the atmospheric spectrum all read the
explorer's current selection at the clock's current epoch, so none of them
can be showing a different planet or a different instant from the others.

Runtime is offline: the reference snapshot, the full catalogue used as the
H-R background population, the spectra tables and the evidence table are all
committed files.
"""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import pandas as pd

from ..assets.manager import ResourceManager
from ..spectroscopy.ipac import read_planet_spectra
from ..spectroscopy.molecular_evidence import EvidenceTable, load_evidence
from ..spectroscopy.normalization import load_signatures
from ..spectroscopy.planet_spectra import planet_spectra
from .explorer import UnknownSystemPositionError, ViewState
from .explorer_demo import build_explorer
from .time_controls import TimeControls
from .vertical_slice import build_slice, load_reference_catalog

__all__ = ["DEMO_ROUTE", "DemoSession", "DemoStop", "FULL_CATALOG"]


@dataclass(frozen=True)
class DemoStop:
    """One stop on the presenter's route."""

    host: str
    planet: str | None
    point: str


#: The coordinator route, in presenting order. The last stop is the fallback
#: kept for demo resilience.
DEMO_ROUTE = (
    DemoStop(
        "Kepler-11",
        None,
        "Six planets in one system frame: select bodies and navigate at system scale.",
    ),
    DemoStop(
        "HD 80606",
        "HD 80606 b",
        "e = 0.93: play physical time and compare the rush through periapsis "
        "with the slow crawl at apoapsis.",
    ),
    DemoStop(
        "WASP-39",
        "WASP-39 b",
        "Real transmission spectra, one series per measurement. Band guides are "
        "annotations, not detections.",
    ),
    DemoStop(
        "TRAPPIST-1",
        "TRAPPIST-1 e",
        "Fallback system: seven planets. The committed reference snapshot has no "
        "usable distance for this host, so it opens detached rather than inventing "
        "an absolute position.",
    ),
)

#: The committed full archive table. Used only as the H-R diagram's background
#: population; the systems themselves come from the reference snapshot.
FULL_CATALOG = Path("exoplanet_data_full.csv")

#: Width the scene disclosures are wrapped to in the information panel.
DISCLOSURE_WIDTH = 96

#: Presentation framing on arrival in a system. Only the viewing angle and
#: the standoff are chosen here: which frame is active, and every value the
#: panels report, follow from the real camera position as always. Fixing
#: them means a system looks the same whichever stop the presenter came from.
ARRIVAL_PITCH = 0.55
ARRIVAL_YAW = 0.35

#: The outermost apoapsis fills about 1/FRAMING_MARGIN of the view height.
FRAMING_MARGIN = 1.8
MIN_STANDOFF_AU = 0.05
DEFAULT_STANDOFF_AU = 3.0


class DemoSession:
    """The demo's state: one explorer, one clock, one selection."""

    def __init__(self, catalog: pd.DataFrame | None = None, *, resources=None):
        self.resources = resources or ResourceManager()
        self.catalog = (
            catalog
            if catalog is not None
            else load_reference_catalog(resources=self.resources)
        )
        self.explorer = build_explorer(self.catalog)
        self.system = None
        self.time = TimeControls()
        self.evidence = self._load_evidence()
        self.signatures = self._load_signatures()

        self._hosts = sorted(self.catalog["hostname"].dropna().unique().tolist())
        self._slices: dict = {}
        self._spectra: dict = {}
        self._hr_catalog: pd.DataFrame | None = None

    # -- resources -------------------------------------------------------
    def _load_evidence(self) -> EvidenceTable:
        path = self.resources.find("molecular_evidence") or self.resources.find(
            "legacy_molecules"
        )
        return load_evidence(path) if path is not None else EvidenceTable()

    def _load_signatures(self) -> list:
        path = self.resources.find("signatures")
        return load_signatures(path) if path is not None else []

    def hr_catalog(self) -> pd.DataFrame:
        """The H-R background population: the full archive's default rows.

        Falls back to the reference snapshot when the full table is absent,
        which still draws a diagram, only a sparse one.
        """
        if self._hr_catalog is None:
            self._hr_catalog = self._load_hr_catalog()
        return self._hr_catalog

    def _load_hr_catalog(self) -> pd.DataFrame:
        for root in self.resources.roots():
            path = Path(root) / FULL_CATALOG
            if not path.exists():
                continue
            # The archive export opens with a block of "#" metadata lines.
            # Only that leading block is skipped: comment="#" would also cut
            # any data field that happens to contain the character.
            with path.open(encoding="utf-8", errors="replace") as handle:
                header_lines = 0
                for line in handle:
                    if not line.startswith("#"):
                        break
                    header_lines += 1
            frame = pd.read_csv(path, skiprows=header_lines, low_memory=False)
            if "default_flag" in frame:
                frame = frame[frame["default_flag"] == 1]
            frame.attrs["path"] = str(path)
            return frame
        return self.catalog

    # -- systems ---------------------------------------------------------
    def hosts(self) -> list[str]:
        """Every host in the snapshot, the route's systems first."""
        route = [stop.host for stop in DEMO_ROUTE if stop.host in self._hosts]
        return route + [host for host in self._hosts if host not in route]

    def planets_of(self, host: str) -> list[str]:
        return [record.name for record in self._slice(host).planets]

    def _slice(self, host: str):
        if host not in self._slices:
            self._slices[host] = build_slice(host, self.catalog)
        return self._slices[host]

    @property
    def detached(self) -> bool:
        return self.explorer.detached

    @property
    def can_fly(self) -> bool:
        """Whether the focused system has a position to fly in and out of."""
        return self.system is not None and not self.explorer.detached

    def open_system(self, host: str, planet: str | None = None):
        """Open a host's system, inside its frame, with a body selected.

        A host with no usable distance opens detached rather than being
        placed somewhere convenient. The clock restarts at an epoch the
        system publishes, anchored on the chosen planet when there is one.
        """
        system = self._slice(host)
        explorer = self.explorer
        explorer.clear_selection()
        standoff = self.arrival_standoff_au(system)
        try:
            explorer.focus(host, system.planets, system.star)
        except UnknownSystemPositionError:
            explorer.open_detached(host, system.planets, system.star)
            explorer.move_to_local([0.0, 0.0, standoff])
        else:
            explorer.enter_system(standoff_au=standoff)
        self._face_arrival()
        self.system = system

        chosen = system.planet(planet) if planet else None
        rate = self.time.rate_days_per_second
        self.time = TimeControls.for_system(
            system.planets, selected_name=chosen.name if chosen is not None else None
        )
        self.time.set_rate(rate)

        if chosen is not None:
            self.select_planet(chosen.name)
        else:
            self.select_star()
        return system

    def arrival_standoff_au(self, system) -> float:
        """How far from the host to arrive, from the system's own orbits.

        A fixed standoff shows TRAPPIST-1, whose orbits all lie inside
        0.07 AU, as a dot. The outermost apoapsis sets the distance instead;
        an unknown eccentricity frames the semimajor axis, since this is a
        viewing distance and not a claim about the orbit.
        """
        extents = []
        for record in system.planets:
            elements = record.elements
            semimajor = elements.semimajor_axis.value_in(u.au)
            if semimajor is None:
                continue
            eccentricity = elements.eccentricity.value if elements.eccentricity.is_known else 0.0
            extents.append(semimajor * (1.0 + float(eccentricity)))
        if not extents:
            return DEFAULT_STANDOFF_AU
        half_fov = 0.5 * self.explorer.camera.fov_y_rad
        return max(MIN_STANDOFF_AU, FRAMING_MARGIN * max(extents) / math.tan(half_fov))

    def _face_arrival(self) -> None:
        camera = self.explorer.camera
        camera.pitch = ARRIVAL_PITCH
        camera.yaw = ARRIVAL_YAW

    def enter_system(self) -> None:
        if self.can_fly:
            self.explorer.enter_system(standoff_au=self.arrival_standoff_au(self.system))
            self._face_arrival()

    def leave_system(self) -> None:
        if self.can_fly:
            self.explorer.leave_system()

    # -- selection -------------------------------------------------------
    def select_planet(self, name: str):
        record = self.system.planet(name) if self.system is not None else None
        if record is None or record.entity_id is None:
            return None
        return self.explorer.select(str(record.entity_id), "planet")

    def select_star(self):
        star = self.system.star if self.system is not None else None
        if star is None or star.entity_id is None:
            self.explorer.clear_selection()
            return None
        return self.explorer.select(str(star.entity_id), "star")

    def pick(self, scene, x: float, y: float, width: int, height: int):
        """Select what is under a pixel.

        In the neighbourhood view a host star is a destination, so picking
        one opens its system.
        """
        in_universe = self.explorer.view is ViewState.UNIVERSE
        selection = self.explorer.pick_at(scene, x, y, width, height)
        if in_universe and selection is not None and selection.entity_id in self._hosts:
            self.open_system(selection.entity_id)
            return self.explorer.selection
        return selection

    @property
    def selected_planet(self):
        return self.explorer.selected_record

    @property
    def science_record(self):
        """The record the host-star views describe.

        The selected planet, or with the host star selected, any planet of
        that host: the H-R and blackbody views read only ``record.host``.
        """
        record = self.explorer.selected_record
        if record is not None:
            return record
        if self.system is not None and self.system.planets:
            return self.system.planets[0]
        return None

    # -- time ------------------------------------------------------------
    def tick(self, real_seconds: float) -> float:
        return self.time.advance(real_seconds)

    def period_days(self, record=None) -> float | None:
        """The orbital period of ``record``, or of the selected planet.

        Deliberately not :attr:`science_record`: with the host star selected
        that is a stand-in planet for the host views, and stepping by its
        period would step by a planet nobody chose.
        """
        record = record if record is not None else self.selected_planet
        if record is None:
            return None
        period = record.elements.period.value_in(u.day)
        if period is None or not math.isfinite(period) or period <= 0.0:
            return None
        return float(period)

    @property
    def can_step_quarter(self) -> bool:
        """Whether a planet with a known period is selected."""
        return self.period_days() is not None

    def step_quarter(self, direction: int = 1) -> float:
        """Step a quarter of the selected planet's own period.

        With no planet selected, or a planet whose period is unknown, the
        clock does not move.
        """
        period = self.period_days()
        if period is None:
            return self.time.epoch_jd
        return self.time.step_days(0.25 * period * (1 if direction >= 0 else -1))

    def restart_clock(self) -> TimeControls:
        """Back to the published starting epoch, keeping the rate."""
        if self.system is None:
            return self.time
        record = self.explorer.selected_record
        rate, playing = self.time.rate_days_per_second, self.time.playing
        self.time = TimeControls.for_system(
            self.system.planets, selected_name=record.name if record is not None else None
        )
        self.time.set_rate(rate)
        self.time.playing = playing
        return self.time

    # -- views -----------------------------------------------------------
    def scene(self):
        return self.explorer.scene(self.time.epoch_jd)

    def info_lines(self) -> list[str]:
        """Selection, time, provenance, orbit and coordinates, as text."""
        epoch = self.time.epoch_jd
        lines = list(self.explorer.describe())
        lines += [""] + self.time.describe()

        panel = self.explorer.panel(epoch)
        if panel is not None:
            lines += [""] + panel.render()

        record = self.explorer.selected_record
        if record is not None and self.system is not None:
            lines += [""] + self.system.describe_orbit(record, epoch)
            lines += [""] + self.system.describe_coordinates(record, epoch)

        lines += ["", "SCENE DISCLOSURES"]
        for annotation in self.scene().annotations:
            wrapped = textwrap.wrap(annotation, width=DISCLOSURE_WIDTH)
            lines += ["  " + wrapped[0]] + ["    " + part for part in wrapped[1:]]
        return lines

    def planet_spectra(self):
        """The selected planet's spectra model, or None with no planet selected."""
        record = self.explorer.selected_record
        if record is None:
            return None
        if record.name not in self._spectra:
            self._spectra[record.name] = planet_spectra(
                record.name,
                read_planet_spectra(record.name, self.resources.spectra_directories()),
                evidence=self.evidence,
            )
        return self._spectra[record.name]

    def evidence_lines(self, model) -> list[str]:
        """Published evidence above, measurements below, never the reverse."""
        record = self.explorer.selected_record
        if record is None or model is None:
            return ["Select a planet to see its molecular evidence and local spectra."]

        lines = ["Molecular evidence for {0}".format(record.name), ""]
        lines += self.evidence.describe_planet(record.name)
        lines += ["", "Local spectra ({0} measurement(s)):".format(len(model))]
        if not model.is_available:
            lines.extend("  " + reason for reason in model.blockers)
        else:
            for spectrum in model:
                lines.append("")
                lines.extend("  " + line for line in spectrum.describe())
        if model.has_parse_errors:
            lines += ["", "Files that could not be parsed:"]
            lines += ["  " + failure.message for failure in model.parse_errors]
        return lines
