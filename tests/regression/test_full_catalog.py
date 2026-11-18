"""Every host: the full default-solution catalogue in the explorer.

The MVP explorer read a six-host reference snapshot. This loads every
default-solution planet the NASA archive publishes. The scientific path is
unchanged - same query, same columns, same record builder - so what these
tests pin is that scaling it up neither changed an answer nor made the view
unusable:

* the committed snapshot is the one its provenance sidecar describes;
* batched sky-to-cartesian conversion equals the per-star production path;
* a star shows the same parameters in the neighbourhood as in its system;
* hosts without a usable distance are left out, never placed;
* the frame-to-frame caches return what an uncached build would;
* the faster label projection and label drawing match the originals.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest

from astro_explorer.app.demo_session import DEMO_ROUTE, DemoSession
from astro_explorer.app.explorer import ViewState
from astro_explorer.app.explorer_demo import build_explorer
from astro_explorer.app.vertical_slice import (
    FULL_SNAPSHOT,
    build_slice,
    load_full_catalog,
    load_reference_catalog,
)
from astro_explorer.coordinates.frames import SkyPosition
from astro_explorer.coordinates.system_frame import FramedPosition
from astro_explorer.data.nasa_archive import CORE_COLUMNS, DEFAULT_ONLY_COLUMNS
from astro_explorer.rendering.labels import LabelStyle, draw_labels, resolve_collisions

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / FULL_SNAPSHOT


@pytest.fixture(scope="module")
def full():
    if not SNAPSHOT.exists():  # pragma: no cover
        pytest.skip("full snapshot not committed")
    return load_full_catalog()


@pytest.fixture(scope="module")
def explorer(full):
    return build_explorer(full)


# -- the snapshot ----------------------------------------------------------
def test_snapshot_matches_its_provenance_record():
    if not SNAPSHOT.exists():  # pragma: no cover
        pytest.skip("full snapshot not committed")
    sidecar = json.loads(SNAPSHOT.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    assert sidecar["sha256"] == hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
    assert sidecar["table"] == "ps"
    assert sidecar["solution_policy"] == "DEFAULT_SOLUTION"
    assert "where default_flag = 1" in sidecar["query"]


def test_snapshot_is_one_default_solution_per_planet(full):
    assert set(CORE_COLUMNS) | set(DEFAULT_ONLY_COLUMNS) <= set(full.columns)
    assert (full["default_flag"] == 1).all()
    assert not full["pl_name"].duplicated().any()
    assert full["hostname"].nunique() > 4000


def test_full_snapshot_contains_every_reference_planet(full):
    reference = load_reference_catalog()
    assert set(reference["pl_name"]) <= set(full["pl_name"])


def test_loader_carries_the_same_policy_as_the_reference(full):
    assert full.attrs["solution_policy"] == "DEFAULT_SOLUTION"
    assert full.attrs["source_table"] == "ps"
    assert full.attrs["offline_snapshot"] is True
    assert full.attrs.get("retrieved")


# -- placement -------------------------------------------------------------
def test_batched_cartesian_equals_the_per_star_path(full):
    stars = [build_slice(host, full).star for host in sorted(full["hostname"].unique())[::7]]
    batched = SkyPosition.cartesian_pc_many(star.position for star in stars)
    for star, row in zip(stars, batched):
        single = star.position.cartesian_pc() if star.position is not None else None
        if single is None:
            assert np.isnan(row).all()
        else:
            np.testing.assert_allclose(row, single, rtol=1e-12, atol=1e-12)


def test_every_host_is_either_placed_or_skipped_for_a_stated_reason(full, explorer):
    placed = {target.name for target in explorer.targets}
    skipped = set(explorer.skipped_hosts)
    assert placed.isdisjoint(skipped)
    assert placed | skipped == set(full["hostname"])
    for host in sorted(skipped)[:40]:
        position = build_slice(host, full).star.position
        assert position is None or not position.has_distance or position.cartesian_pc() is None


def test_route_hosts_keep_their_mvp_behaviour(explorer):
    placed = {target.name for target in explorer.targets}
    for stop in DEMO_ROUTE[:3]:
        assert stop.host in placed
    # Stop 4 is the deliberate fallback: still no usable distance.
    assert "TRAPPIST-1" in explorer.skipped_hosts


def test_neighbourhood_star_matches_the_opened_system(full, explorer):
    """Hosts whose rows cite different stellar papers are the hard case."""
    grouped = full.groupby("hostname")
    disagreeing = [
        host for host, rows in grouped
        if rows["st_teff"].nunique() > 1 or rows["st_rad"].nunique() > 1
    ]
    assert disagreeing, "expected some hosts with per-row stellar differences"
    targets = {target.name: target for target in explorer.targets}
    checked = 0
    for host in disagreeing[:60]:
        if host not in targets:
            continue
        system = build_slice(host, full)
        target = targets[host]
        assert target.temperature_k == system.star.effective_temperature.value_in(u.K)
        assert target.radius_solar == system.star.radius.value_in(u.R_sun)
        assert target.planet_count == len(system.planets)
        checked += 1
    assert checked > 10


# -- caches return what an uncached build would ----------------------------
def test_universe_scene_cache_is_transparent(explorer):
    first = explorer.scene()
    second = explorer.scene()
    assert len(first.stars) == len(explorer.targets)
    assert first.stars is not second.stars  # a fresh list each frame
    assert [s.identifier for s in first.stars] == [s.identifier for s in second.stars]

    explorer._universe_stars = None
    rebuilt = explorer.scene()
    for a, b in zip(first.stars, rebuilt.stars):
        assert a.identifier == b.identifier
        np.testing.assert_array_equal(a.position_local, b.position_local)
        assert a.color == b.color


def test_universe_scene_cache_follows_a_rebased_origin(explorer):
    before = explorer.scene().stars[0]
    original = explorer.universe
    try:
        explorer.universe = original.rebase_to(
            FramedPosition(np.array([10.0, 0.0, 0.0]), original)
        )
        after = explorer.scene().stars[0]
        np.testing.assert_allclose(
            after.position_local, before.position_local - np.float32([10.0, 0.0, 0.0]), atol=1e-4
        )
    finally:
        explorer.universe = original
        explorer._universe_stars = None


# -- labels ----------------------------------------------------------------
def _reference_project_labels(scene, camera, width, height, margin=4, priority=()):
    """The per-body loop project_labels used before it was vectorised."""
    vp = camera.view_projection()
    out = []
    for body in list(scene.stars) + list(scene.planets):
        if not body.label:
            continue
        clip = vp @ np.append(np.asarray(body.position_local, dtype=np.float64), 1.0)
        if clip[3] <= 0.0:
            continue
        ndc = clip[:3] / clip[3]
        if not (-1.0 <= ndc[0] <= 1.0 and -1.0 <= ndc[1] <= 1.0):
            continue
        x = (ndc[0] * 0.5 + 0.5) * width
        y = (1.0 - (ndc[1] * 0.5 + 0.5)) * height
        if not (margin <= x <= width - margin and margin <= y <= height - margin):
            continue
        r = body.radius_display / max(float(clip[3]), 1e-12) / np.tan(0.5 * camera.fov_y_rad) * (height * 0.5)
        out.append((body.label, float(x), float(y), float(clip[3]), float(r), body.identifier))
    wanted = set(priority)
    out.sort(key=lambda i: (i[5] not in wanted and i[0] not in wanted, i[3]))
    return out


@pytest.mark.parametrize("view", ["universe", "system"])
def test_vectorised_label_projection_matches_the_loop(full, view):
    session = DemoSession(full)
    session.open_system("Kepler-11")
    if view == "universe":
        session.leave_system()
        assert session.explorer.view is ViewState.UNIVERSE
    scene = session.scene()
    camera = session.explorer.camera
    priority = {session.explorer.selected_identifier} - {None}
    new = scene.project_labels(camera, 1280, 800, priority=priority)
    old = _reference_project_labels(scene, camera, 1280, 800, priority=priority)
    assert [p[5] for p in new] == [p[5] for p in old]
    np.testing.assert_allclose(
        np.array([p[1:5] for p in new]), np.array([p[1:5] for p in old]), rtol=1e-9
    )


def test_label_cap_keeps_priority_and_nearest_first():
    placements = [("p", 10.0, 10.0, 0.5, 0.0, "p")] + [
        ("s{0}".format(k), 50.0 + 40 * k, 100.0, 1.0 + k, 0.0, "s{0}".format(k)) for k in range(30)
    ]
    kept = resolve_collisions(placements, 26, limit=5)
    assert [p[5] for p in kept] == ["p", "s0", "s1", "s2", "s3"]
    assert resolve_collisions(placements, 26) == resolve_collisions(placements, 26, limit=None)


def test_cached_label_drawing_matches_direct_text_drawing():
    pytest.importorskip("PIL")
    from PIL import Image, ImageDraw

    from astro_explorer.rendering.labels import _font

    rng = np.random.default_rng(3)
    image = (rng.random((240, 360, 3)) * 255).astype(np.uint8)
    placements = [
        ("Kepler-11 b", 40.0, 50.0, 1.0, 0.0, "a"),
        ("HD 80606", 180.0, 120.0, 2.0, 4.0, "b"),
        ("TRAPPIST-1 e", 352.0, 236.0, 3.0, 0.0, "c"),  # clipped at the corner
    ]
    style = LabelStyle()
    new = draw_labels(image, placements, style)

    picture = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(picture)
    font = _font(style.font_size)
    for label, x, y, _, radius, _ in placements:
        tx = round(x + style.offset[0] + max(0.0, radius))
        ty = round(y + style.offset[1])
        draw.line(
            [(x, y), (x + style.offset[0] + max(0.0, radius) - 2, ty + style.font_size * 0.6)],
            fill=style.halo, width=1,
        )
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            draw.text((tx + dx, ty + dy), label, font=font, fill=style.halo)
        draw.text((tx, ty), label, font=font, fill=style.color)
    old = np.asarray(picture)
    assert np.abs(new.astype(int) - old.astype(int)).max() <= 1


def test_cached_header_drawing_matches_direct_text_drawing():
    pytest.importorskip("PIL")
    from PIL import Image, ImageDraw

    from astro_explorer.rendering.labels import _font

    image = np.full((120, 520, 3), 30, dtype=np.uint8)
    header = ["View: universe (pc)", "Epoch 2460000.25 TDB  x1 d/s  paused", "Kepler-11: 646.346 pc"]
    style = LabelStyle()
    new = draw_labels(image, [], style, header=header)

    picture = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(picture)
    small = _font(max(style.font_size - 2, 8))
    for index, line in enumerate(header):
        y = 10 + index * (style.font_size + 3)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            draw.text((12 + dx, y + dy), line, font=small, fill=style.halo)
        draw.text((12, y), line, font=small, fill=style.color)
    old = np.asarray(picture)
    assert np.abs(new.astype(int) - old.astype(int)).max() <= 2


# -- the session -----------------------------------------------------------
def test_demo_session_defaults_to_every_host(full):
    session = DemoSession()
    assert len(session.hosts()) == full["hostname"].nunique()
    # The route's systems still lead the picker.
    assert session.hosts()[: len(DEMO_ROUTE)] == [stop.host for stop in DEMO_ROUTE]


def test_any_host_opens(full):
    session = DemoSession(full)
    for host in sorted(full["hostname"].unique())[::500]:
        session.open_system(host)
        assert session.system.frame.host_name == host
        session.scene()
