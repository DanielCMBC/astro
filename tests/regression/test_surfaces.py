"""Planet surface textures and star glow, in the manner of Eyes on Exoplanets.

What is pinned here:

* the archetype a planet is drawn as follows from its size class (the same
  ``classify`` the rest of the application uses) and its temperature, and
  from nothing else;
* the renderer still receives no science: a surface is a pattern and numbers;
* the texture is aligned with the orbit actually drawn;
* the inspector says what the texture is and that it is not a picture;
* a baked surface is seamless, deterministic and banded where it should be;
* textured planets keep the one-draw-per-group batching rule;
* the star glow adds light and leaves the pass state as it found it.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from astro_explorer.assets.manifest import AssetType
from astro_explorer.assets.surfaces import (
    SUDARSKY_BOUNDARIES,
    SurfaceArchetype,
    SurfacePattern,
    surface_appearance,
    surface_for_record,
    surface_seed,
)
from astro_explorer.classification.traditional import SizeClass, classify
from astro_explorer.rendering.renderer import (
    SHADER_DIR,
    SURFACE_PATTERNS,
    RenderPlanet,
    RenderStar,
    RenderSurface,
    SceneDescription,
)
from astro_explorer.rendering.scene_builder import render_surface

A = SurfaceArchetype


# -- choosing the archetype --------------------------------------------------
@pytest.mark.parametrize(
    "radius, teq, archetype",
    [
        (11.0, 100.0, A.SUDARSKY_I),
        (11.0, 250.0, A.SUDARSKY_II),
        (11.0, 500.0, A.SUDARSKY_III),
        (11.0, 1100.0, A.SUDARSKY_IV),
        (11.0, 2500.0, A.SUDARSKY_V),
        (11.0, None, A.GIANT_UNKNOWN_T),
        (3.0, 120.0, A.ICE_GIANT),
        (5.0, 600.0, A.HAZY_SUBNEPTUNE),
        (2.5, 1500.0, A.HOT_SUBNEPTUNE),
        (3.0, None, A.NEPTUNE_UNKNOWN_T),
        (1.0, 100.0, A.FROZEN_ROCK),
        (1.0, 400.0, A.BARE_ROCK),
        (1.5, 900.0, A.SCORCHED_ROCK),
        (1.8, 1700.0, A.LAVA_WORLD),
        (1.4, 2500.0, A.MAGMA_OCEAN),
        (1.0, None, A.ROCK_UNKNOWN_T),
    ],
)
def test_archetype_follows_size_and_temperature(radius, teq, archetype):
    appearance = surface_appearance(radius, teq, identity="x")
    assert appearance.archetype is archetype
    assert appearance.asset_type is AssetType.SCIENTIFIC_PROCEDURAL


def test_sudarsky_boundaries_are_contiguous_and_used():
    bounds = [bound for bound, _ in SUDARSKY_BOUNDARIES]
    assert bounds == sorted(bounds)
    for bound, archetype in SUDARSKY_BOUNDARIES:
        assert surface_appearance(11.0, bound - 1.0).archetype is archetype
    assert surface_appearance(11.0, bounds[-1]).archetype is A.SUDARSKY_V


def test_unknown_size_is_a_generic_placeholder_not_a_guess():
    small_mass_only = surface_appearance(None, 500.0, mass_earth=20.0)
    assert small_mass_only.archetype is A.UNKNOWN
    assert small_mass_only.asset_type is AssetType.GENERIC_CLASS
    assert small_mass_only.pattern is SurfacePattern.PLAIN
    # A giant's mass alone is enough, exactly as for the traditional class.
    giant_mass_only = surface_appearance(None, 500.0, mass_earth=300.0)
    assert giant_mass_only.archetype is A.SUDARSKY_III


def test_size_family_agrees_with_the_traditional_classifier():
    families = {
        SizeClass.GAS_GIANT: {SurfacePattern.BANDED},
        SizeClass.NEPTUNE_LIKE: {SurfacePattern.ICE_GIANT, SurfacePattern.HAZE},
        SizeClass.SUB_NEPTUNE: {SurfacePattern.ICE_GIANT, SurfacePattern.HAZE},
        SizeClass.SUPER_EARTH: {SurfacePattern.ROCKY, SurfacePattern.ICY, SurfacePattern.LAVA},
        SizeClass.TERRESTRIAL: {SurfacePattern.ROCKY, SurfacePattern.ICY, SurfacePattern.LAVA},
        SizeClass.UNKNOWN: {SurfacePattern.PLAIN},
    }
    for radius in (0.5, 1.3, 1.9, 2.1, 3.9, 4.1, 7.9, 8.1, 15.0, None):
        for teq in (None, 90.0, 300.0, 900.0, 1600.0, 2600.0):
            size = classify(radius, teq).size
            assert surface_appearance(radius, teq).pattern in families[size], (radius, teq)


def test_only_hot_bodies_emit():
    for radius in (1.0, 3.0, 11.0):
        cold = surface_appearance(radius, 300.0)
        assert cold.emission == 0.0 and cold.night_glow == 0.0
    assert surface_appearance(1.5, 1700.0).emission > 0.0
    assert surface_appearance(11.0, 2500.0).night_glow > 0.0


def test_seed_is_stable_and_per_planet():
    # sha256-based: the same planet looks the same on every machine and run.
    assert surface_seed("Kepler-11 b") == 3157318365
    assert surface_seed("Kepler-11 b") != surface_seed("Kepler-11 c")
    a = surface_appearance(1.0, 400.0, identity="a")
    b = surface_appearance(1.0, 400.0, identity="b")
    assert a.archetype is b.archetype and a.seed != b.seed


def test_derived_temperature_is_named_in_the_basis():
    from astro_explorer.provenance import Status, derived

    teq = derived(900.0, "K", provenance="energy balance")
    assert teq.status is Status.DERIVED
    assert "(derived)" in surface_appearance(1.0, teq).basis


# -- the renderer's side -----------------------------------------------------
def test_render_surface_carries_no_science():
    forbidden = {
        "temperature", "equilibrium_temperature", "radius_earth", "mass", "archetype",
        "basis", "size_class", "status", "provenance",
    }
    assert not (set(RenderSurface.__dataclass_fields__) & forbidden)


def test_render_surface_validates_and_hashes():
    surface = render_surface(surface_appearance(11.0, 500.0, identity="p"))
    assert hash(surface) == hash(render_surface(surface_appearance(11.0, 500.0, identity="p")))
    with pytest.raises(ValueError):
        RenderSurface(pattern="marble", seed=1, palette=((0, 0, 0),) * 3)
    with pytest.raises(ValueError):
        RenderSurface(pattern="rocky", seed=1, palette=((0, 0, 0),) * 2)
    with pytest.raises(ValueError):
        RenderPlanet("p", [0, 0, 0], 1.0, pole_local=[0, 0, 0])


def test_every_pattern_has_a_branch_in_the_bake_shader():
    """SURFACE_PATTERNS order is the shader's u_pattern switch."""
    source = (SHADER_DIR / "surface_bake.frag").read_text(encoding="utf-8")
    branches = {int(k): name for k, name in re.findall(r"u_pattern == (\d+)\)\s+result = vec4\((\w+)", source)}
    branches |= {int(k): name for k, name in re.findall(r"u_pattern == (\d+)\)\s+result = (\w+)\(d\)", source)}
    assert "plain" in source and SURFACE_PATTERNS[0] == "plain"  # the else branch
    for index, name in branches.items():
        assert SURFACE_PATTERNS[index] == name
    assert set(branches) == set(range(1, len(SURFACE_PATTERNS)))
    assert {p.value for p in SurfacePattern} == set(SURFACE_PATTERNS)


# -- the scene builder -------------------------------------------------------
@pytest.fixture(scope="module")
def kepler11():
    from astro_explorer.app.vertical_slice import build_slice, load_reference_catalog
    from astro_explorer.rendering.scene_builder import build_frame_scene

    system = build_slice("Kepler-11", load_reference_catalog())
    scene = build_frame_scene(
        system.frame, system.star, system.planets,
        mean_anomalies=system.mean_anomalies(2455590.0),
    )
    return system, scene


def test_every_placed_planet_is_textured_with_its_own_appearance(kepler11):
    system, scene = kepler11
    assert scene.planets
    records = {str(r.entity_id) if r.entity_id else r.name: r for r in system.planets}
    for planet in scene.planets:
        assert planet.surface == render_surface(surface_for_record(records[planet.identifier]))


def test_texture_pole_is_the_drawn_orbit_normal(kepler11):
    _, scene = kepler11
    orbits = {orbit.identifier.removesuffix(":orbit"): orbit for orbit in scene.orbits}
    star = scene.stars[0].position_local.astype(np.float64)
    for planet in scene.planets:
        points = orbits[planet.identifier].points_local.astype(np.float64) - star
        pole = planet.pole_local.astype(np.float64)
        assert abs(np.linalg.norm(pole) - 1.0) < 1e-5
        scale = np.linalg.norm(points, axis=1).max()
        # In the plane of the drawn orbit ...
        assert np.abs(points @ pole).max() < 1e-4 * scale
        # ... and along its angular momentum.
        assert np.dot(np.cross(points[0], points[5]), pole) > 0


def test_inspector_names_the_archetype_and_the_badge(kepler11):
    from astro_explorer.app.panel import build_planet_panel

    system, _ = kepler11
    for record in system.planets:
        panel = build_planet_panel(record)
        section = next(s for s in panel.sections if s.heading == "Appearance")
        appearance = surface_for_record(record)
        values = {row.label: row.value_text for row in section.rows}
        assert values["Surface"] == appearance.label
        assert values["Imagery"] == appearance.badge
        assert all(row.is_assumption for row in section.rows)
        assert "not observed" in section.caveat


# -- GPU: the bake, the atlas and the glow ------------------------------------
moderngl = pytest.importorskip("moderngl")


@pytest.fixture(scope="module")
def context():
    from astro_explorer.rendering.gl_backend import create_standalone_context

    try:
        ctx, _ = create_standalone_context(require=330)
    except Exception as exc:  # pragma: no cover - depends on the host
        pytest.skip("no OpenGL 3.3 core context available: {0}".format(exc))
    yield ctx
    ctx.release()


def _renderer(context, **settings):
    from astro_explorer.rendering.gl_backend import GLRenderer, RenderSettings

    base = dict(width=320, height=240, samples=0, surface_texture_size=(256, 128))
    base.update(settings)
    return GLRenderer(RenderSettings(**base), context=context, lod=3)


SAMPLES = {
    "banded": surface_appearance(11.0, 120.0, identity="g"),
    "ice_giant": surface_appearance(3.0, 100.0, identity="n"),
    "haze": surface_appearance(3.0, 600.0, identity="h"),
    "rocky": surface_appearance(1.0, 400.0, identity="r"),
    "icy": surface_appearance(1.0, 100.0, identity="i"),
    "lava": surface_appearance(1.5, 2500.0, identity="l"),
    "plain": surface_appearance(None, 400.0, identity="u"),
}


@pytest.fixture(scope="module")
def baked(context):
    renderer = _renderer(context)
    try:
        yield {name: renderer.surface_texture(render_surface(a)) for name, a in SAMPLES.items()}
    finally:
        renderer.release()


def test_every_pattern_bakes_a_textured_map(baked):
    for name, image in baked.items():
        assert image.shape == (128, 256, 4)
        spread = image[..., :3].astype(float).std()
        assert spread > (1.0 if name == "plain" else 4.0), name


def test_only_lava_bakes_an_emission_mask(baked):
    for name, image in baked.items():
        if name == "lava":
            assert image[..., 3].max() > 128
        else:
            assert image[..., 3].max() == 0, name


def test_baked_maps_are_seamless_at_the_date_line(baked):
    for name, image in baked.items():
        rgb = image[..., :3].astype(float)
        seam = np.abs(rgb[:, 0] - rgb[:, -1]).mean()
        typical = np.abs(rgb[:, 1:] - rgb[:, :-1]).mean()
        assert seam <= 3.0 * typical + 1.0, (name, seam, typical)


def test_giant_bands_run_along_latitude(baked):
    rgb = baked["banded"][16:-16, :, :3].astype(float).mean(axis=2)
    across_latitude = rgb.mean(axis=1).std()  # row means differ between bands
    along_longitude = rgb.std(axis=1).mean()  # within a row, less
    assert across_latitude > along_longitude


def test_the_bake_is_deterministic(context, baked):
    renderer = _renderer(context)
    try:
        again = renderer.surface_texture(render_surface(SAMPLES["rocky"]))
        other = renderer.surface_texture(
            render_surface(surface_appearance(1.0, 400.0, identity="another"))
        )
    finally:
        renderer.release()
    assert np.array_equal(again, baked["rocky"])
    assert not np.array_equal(other, baked["rocky"])


def _system(n: int, star_x: float = -6.0):
    planets = [
        RenderPlanet(
            "p{0}".format(k), [k * 2.5 - 2.5, 0.0, 0.0], 0.8,
            surface=render_surface(surface_appearance(1.0 + k, 300.0, identity=str(k))),
            lod=3,
        )
        for k in range(n)
    ]
    return SceneDescription(stars=[RenderStar("S", [star_x, 0, 0], 0.2, (1, 0.9, 0.8))], planets=planets)


def test_textured_planets_batch_and_reuse_the_atlas(context):
    from astro_explorer.rendering.camera import Camera

    renderer = _renderer(context, surface_cache_size=2)
    camera = Camera(target=np.zeros(3), distance=9.0, aspect=320 / 240)
    try:
        scene = _system(3)
        image = renderer.render(scene, camera)
        assert renderer.surface_bakes == 3  # the atlas grew to fit one scene
        assert renderer.last_planet_draw_calls == 1  # three surfaces, one LOD
        renderer.render(scene, camera)
        assert renderer.surface_bakes == 3  # nothing rebaked
        assert int((image.sum(axis=2) > 24).sum()) > 500
    finally:
        renderer.release()


def test_textured_planet_is_lit_from_its_star(context):
    from astro_explorer.rendering.camera import Camera

    renderer = _renderer(context, star_glow=False)
    camera = Camera(target=np.zeros(3), distance=3.0, yaw=0.0, pitch=0.0, aspect=320 / 240)
    try:
        def lit_side(star_x):
            scene = SceneDescription(
                stars=[RenderStar("S", [star_x, 0, 0], 0.05, (1, 1, 1))],
                planets=[RenderPlanet("P", [0, 0, 0], 1.0, surface=render_surface(SAMPLES["icy"]))],
            )
            strip = renderer.render(scene, camera).sum(axis=2).astype(float)[110:130].mean(axis=0)
            return "LEFT" if strip[60:120].mean() > strip[200:260].mean() else "RIGHT"

        assert lit_side(-4.0) == "LEFT"
        assert lit_side(4.0) == "RIGHT"
    finally:
        renderer.release()


def test_textures_off_falls_back_to_the_material_shaders(context):
    from astro_explorer.rendering.camera import Camera

    renderer = _renderer(context, surface_textures=False)
    camera = Camera(target=np.zeros(3), distance=9.0, aspect=320 / 240)
    try:
        image = renderer.render(_system(3), camera)
        assert renderer.surface_bakes == 0
        assert int((image.sum(axis=2) > 24).sum()) > 500
    finally:
        renderer.release()


def test_star_glow_makes_a_distant_star_visible_and_restores_state(context):
    from astro_explorer.rendering.camera import Camera

    # A star far too small to cover a pixel on its own.
    scene = SceneDescription(stars=[RenderStar("S", [0, 0, 0], 1e-4, (1.0, 0.8, 0.6))])
    camera = Camera(target=np.zeros(3), distance=50.0, aspect=320 / 240)

    dark = _renderer(context, star_glow=False)
    lit = _renderer(context)
    try:
        without = int((dark.render(scene, camera).sum(axis=2) > 24).sum())
        image = lit.render(scene, camera)
        with_glow = int((image.sum(axis=2) > 24).sum())
        assert without < 3 < with_glow
        # The glow is the star's colour, warm here.
        centre = image[115:125, 155:165].reshape(-1, 3).astype(float).mean(axis=0)
        assert centre[0] > centre[2]
        # The overlay contract: a later frame's overlay passes find the
        # state they expect (check_pass_state raises otherwise).
        assert lit.check_pass_state
        lit.render(scene, camera)
    finally:
        dark.release()
        lit.release()
