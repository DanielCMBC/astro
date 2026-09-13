"""MVP freeze: the coordinator demo route, tested without a window.

The shell only draws; :class:`DemoSession` decides what is on screen. These
tests walk the presenter's route through the session - open each showcase
system, select, move physical time, read the panels and the science views -
and pin that one selection and one clock drive all of them.
"""

from __future__ import annotations

import socket
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from astro_explorer.app.demo_session import DEMO_ROUTE, DemoSession  # noqa: E402
from astro_explorer.app.explorer import ViewState  # noqa: E402
from astro_explorer.app.vertical_slice import load_reference_catalog  # noqa: E402
from astro_explorer.physics.epoch import EpochKind  # noqa: E402
from astro_explorer.provenance import measured, unknown  # noqa: E402
from astro_explorer.rendering.gl_backend import moderngl_available  # noqa: E402
from astro_explorer.ui.plots.hr import population_for  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "astro_explorer"


@pytest.fixture(scope="module")
def catalog():
    try:
        return load_reference_catalog()
    except FileNotFoundError:  # pragma: no cover
        pytest.skip("reference snapshot not committed")


@pytest.fixture(scope="module")
def session(catalog):
    return DemoSession(catalog)


def _distance(position) -> float:
    return float(np.linalg.norm(np.asarray(position, dtype=np.float64)))


# ==========================================================================
# The route
# ==========================================================================


def test_every_route_stop_is_in_the_offline_snapshot(session):
    hosts = set(session.hosts())
    for stop in DEMO_ROUTE:
        assert stop.host in hosts, stop.host
        if stop.planet is not None:
            assert stop.planet in session.planets_of(stop.host), stop.planet


def test_the_route_systems_are_listed_first(session):
    assert session.hosts()[: len(DEMO_ROUTE)] == [stop.host for stop in DEMO_ROUTE]


def test_the_route_opens_the_multi_planet_system_first(session):
    first = DEMO_ROUTE[0]
    session.open_system(first.host, first.planet)
    assert len(session.system.planets) >= 6
    assert session.explorer.view is ViewState.SYSTEM


def test_every_stop_opens_with_something_selected(session):
    for stop in DEMO_ROUTE:
        session.open_system(stop.host, stop.planet)
        assert session.explorer.selection is not None, stop.host
        if stop.planet is not None:
            assert session.selected_planet.name == stop.planet


# ==========================================================================
# HD 80606 b: why 3D and physical time matter
# ==========================================================================


def test_hd80606_opens_inside_its_system_with_the_planet_selected(session):
    session.open_system("HD 80606", "HD 80606 b")

    assert session.explorer.view is ViewState.SYSTEM
    assert not session.detached
    assert session.selected_planet.name == "HD 80606 b"


def test_the_clock_starts_at_the_planets_published_periastron(session):
    session.open_system("HD 80606", "HD 80606 b")
    assert session.time.source_kind is EpochKind.PERIASTRON


def test_a_quarter_step_is_a_quarter_of_the_selected_planets_period(session):
    session.open_system("HD 80606", "HD 80606 b")
    period = session.period_days()
    before = session.time.epoch_jd
    assert session.can_step_quarter

    session.step_quarter(+1)
    assert session.time.epoch_jd - before == pytest.approx(0.25 * period)
    session.step_quarter(-1)
    assert session.time.epoch_jd == pytest.approx(before)


def test_with_the_host_star_selected_a_quarter_step_does_not_move_the_clock(session):
    """Kepler-11 opens on its star. The host views borrow a planet record to
    reach the star, but no planet was chosen, so there is no period to step."""
    session.open_system("Kepler-11")
    assert session.selected_planet is None
    assert session.science_record is not None
    before = session.time.epoch_jd

    assert not session.can_step_quarter
    session.step_quarter(+1)
    assert session.time.epoch_jd == before
    session.step_quarter(-1)
    assert session.time.epoch_jd == before


@pytest.mark.parametrize("period", [unknown(u.day), measured(float("nan"), u.day)])
def test_a_planet_with_no_usable_period_gives_no_quarter_step(session, period):
    record = SimpleNamespace(elements=SimpleNamespace(period=period))
    assert session.period_days(record) is None


def test_half_a_period_later_the_planet_is_at_apoapsis_distance(session):
    """``r_apo / r_peri = (1 + e) / (1 - e)``, about 28 for e = 0.93.

    Read off the render primitives the 3D view actually draws, so a display
    exaggeration or a frame-number clock would show up here.
    """
    session.open_system("HD 80606", "HD 80606 b")
    record = session.selected_planet
    eccentricity = record.elements.eccentricity.value
    period = session.period_days()

    at_periastron = _distance(session.scene().planets[0].position_local)
    session.time.step_days(0.5 * period)
    at_apoastron = _distance(session.scene().planets[0].position_local)
    session.restart_clock()

    expected = (1.0 + eccentricity) / (1.0 - eccentricity)
    assert at_apoastron / at_periastron == pytest.approx(expected, rel=1e-3)


def test_playing_time_moves_only_while_playing(session):
    session.open_system("HD 80606", "HD 80606 b")
    start = session.time.epoch_jd

    session.tick(1.0)
    assert session.time.epoch_jd == start

    session.time.play()
    session.tick(2.0)
    session.time.pause()
    assert session.time.epoch_jd == pytest.approx(start + 2.0 * session.time.rate_days_per_second)


def test_the_rate_survives_a_system_switch(session):
    session.open_system("HD 80606", "HD 80606 b")
    session.time.set_rate(7.0)
    session.open_system("WASP-39", "WASP-39 b")
    assert session.time.rate_days_per_second == 7.0
    session.time.set_rate(1.0)


# ==========================================================================
# One selection drives every view
# ==========================================================================


def test_switching_systems_makes_the_old_selection_stale(session):
    session.open_system("HD 80606", "HD 80606 b")
    old = session.explorer.selection

    session.open_system("WASP-39", "WASP-39 b")
    assert not session.explorer.is_current(old)


def test_the_science_views_describe_the_selected_planet(session):
    session.open_system("WASP-39", "WASP-39 b")

    assert session.science_record is session.selected_planet
    assert session.planet_spectra().name == "WASP-39 b"


def test_with_the_host_star_selected_the_host_views_stay_on_that_star(session):
    session.open_system("Kepler-11")

    assert session.explorer.selection.kind == "star"
    assert session.selected_planet is None
    assert session.science_record.host.name == "Kepler-11"
    # A star has no transmission spectrum; nothing is borrowed from a planet.
    assert session.planet_spectra() is None


def test_the_information_panel_names_time_selection_and_coordinates(session):
    session.open_system("HD 80606", "HD 80606 b")
    text = "\n".join(session.info_lines())

    assert "Epoch:" in text
    assert "HD 80606 b" in text
    assert "COORDINATES AND DISTANCES" in text
    assert "SCENE DISCLOSURES" in text
    assert "not to scale" in text


# ==========================================================================
# Spectroscopy and the H-R background
# ==========================================================================


def test_wasp39_b_shows_real_spectroscopy(session):
    session.open_system("WASP-39", "WASP-39 b")
    model = session.planet_spectra()

    assert model.is_available
    assert model.point_count > 0


def test_a_planet_without_local_spectra_gets_a_stated_reason(session):
    session.open_system("HD 80606", "HD 80606 b")
    model = session.planet_spectra()

    assert not model.is_available
    assert model.blockers
    assert any("Molecular evidence" in line for line in session.evidence_lines(model))


def test_the_hr_population_comes_from_the_full_offline_catalogue(session):
    population = population_for(session.hr_catalog())
    assert len(population.effective_temperature_k) > 1000


# ==========================================================================
# The fallback system and navigation
# ==========================================================================


def test_trappist1_opens_detached_and_offers_no_route(session):
    session.open_system("TRAPPIST-1", "TRAPPIST-1 e")

    assert session.detached
    assert not session.can_fly
    session.leave_system()  # a no-op, not an error
    assert session.explorer.view is ViewState.SYSTEM


def test_leaving_and_re_entering_a_system_switches_the_frame(session):
    session.open_system("WASP-39", "WASP-39 b")

    session.leave_system()
    assert session.explorer.view is ViewState.UNIVERSE
    session.enter_system()
    assert session.explorer.view is ViewState.SYSTEM


def test_picking_a_neighbourhood_star_opens_its_system(session):
    session.open_system("WASP-39", "WASP-39 b")
    session.leave_system()

    width, height = 1400, 900
    camera = session.explorer.camera
    camera.aspect = width / height
    scene = session.scene()
    placements = scene.project_labels(camera, width, height, priority=set())
    target = next(p for p in placements if p[0] == "WASP-39")

    session.pick(scene, target[1], target[2], width, height)
    assert session.explorer.view is ViewState.SYSTEM
    assert session.system.frame.host_name == "WASP-39"


@pytest.mark.parametrize("stop", DEMO_ROUTE, ids=lambda stop: stop.host)
def test_no_route_planet_is_drawn_inside_its_star(session, stop):
    """The star's exaggeration is capped by the tightest drawn orbit.

    WASP-39 b and every TRAPPIST-1 planet have no eccentricity in the
    committed reference snapshot, so no periapsis; before the cap fell back to the semimajor axis, WASP-39
    was drawn 12x with a radius larger than its planet's orbit.
    """
    session.open_system(stop.host, stop.planet)
    scene = session.scene()
    star = scene.stars[0]
    centre = np.asarray(star.position_local, dtype=np.float64)

    assert scene.planets
    for planet in scene.planets:
        separation = float(
            np.linalg.norm(np.asarray(planet.position_local, dtype=np.float64) - centre)
        )
        assert separation > star.radius_display + planet.radius_display, planet.label


# ==========================================================================
# Arrival framing: presentation only
# ==========================================================================


def _camera_state(session):
    camera = session.explorer.camera
    return (camera.distance, camera.pitch, camera.yaw)


def test_arrival_framing_does_not_depend_on_the_previous_stop(session):
    session.open_system("Kepler-11")
    session.open_system("HD 80606", "HD 80606 b")
    after_a_located_system = _camera_state(session)

    session.open_system("TRAPPIST-1", "TRAPPIST-1 e")
    session.open_system("HD 80606", "HD 80606 b")
    after_a_detached_system = _camera_state(session)

    assert after_a_detached_system == pytest.approx(after_a_located_system)


def test_a_compact_system_is_framed_by_its_own_orbits(session):
    session.open_system("TRAPPIST-1", "TRAPPIST-1 e")
    outermost = max(
        record.elements.semimajor_axis.value_in(u.au)
        for record in session.system.planets
        if record.elements.semimajor_axis.is_known
    )
    distance = session.explorer.camera.distance

    assert outermost < distance < 1.0


def test_the_arrival_distance_is_the_one_the_panel_reports(session):
    session.open_system("WASP-39", "WASP-39 b")
    local = _distance(session.explorer.camera_position.values)

    assert local == pytest.approx(session.arrival_standoff_au(session.system), rel=1e-9)


def test_framing_never_moves_a_planet(session):
    session.open_system("Kepler-11")
    session.open_system("HD 80606", "HD 80606 b")
    first = np.array(session.scene().planets[0].position_local, dtype=np.float64)

    session.explorer.camera.dolly(3.0)
    session.explorer.camera.orbit(1.0, -0.4)
    session.open_system("TRAPPIST-1", "TRAPPIST-1 e")
    session.open_system("HD 80606", "HD 80606 b")
    second = np.array(session.scene().planets[0].position_local, dtype=np.float64)

    assert np.array_equal(first, second)


# ==========================================================================
# Offline, layering and launch
# ==========================================================================


def test_the_whole_route_runs_with_the_network_disabled(catalog, monkeypatch):
    def forbidden(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("the demo attempted network access")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    offline = DemoSession(catalog)
    offline.hr_catalog()
    for stop in DEMO_ROUTE:
        offline.open_system(stop.host, stop.planet)
        offline.scene()
        offline.info_lines()
        offline.evidence_lines(offline.planet_spectra())


def test_the_session_needs_no_gui_toolkit():
    text = (SRC / "app" / "demo_session.py").read_text(encoding="utf-8")
    for name in ("tkinter", "matplotlib", "moderngl", "PIL"):
        assert "import {0}".format(name) not in text
        assert "from {0}".format(name) not in text


def test_the_launcher_is_declared():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'astro-explorer = "astro_explorer.app.main:demo"' in text


@pytest.mark.skipif(not moderngl_available(), reason="ModernGL not installed")
def test_the_renderer_follows_a_resized_viewport(session):
    from astro_explorer.rendering.gl_backend import GLRenderer, RenderSettings

    try:
        renderer = GLRenderer(RenderSettings(width=96, height=64, samples=1))
    except RuntimeError as exc:  # pragma: no cover - depends on the host
        pytest.skip(str(exc))

    session.open_system("HD 80606", "HD 80606 b")
    camera = session.explorer.camera
    try:
        programs = dict(renderer._programs)
        camera.aspect = 96 / 64
        assert renderer.render(session.scene(), camera).shape == (64, 96, 3)

        renderer.resize(120, 80)
        camera.aspect = 120 / 80
        image = renderer.render(session.scene(), camera)
        assert image.shape == (80, 120, 3)
        assert image.any()
        assert all(renderer._programs[name] is program for name, program in programs.items())
    finally:
        renderer.release()
