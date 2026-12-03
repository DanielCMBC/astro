# Surfaces and star glow

NASA's Eyes on Exoplanets draws each planet with a texture for its type and
each star as a glowing, granulated disc. The explorer now does the same,
under this project's rule that a visualisation must never pass for a
measurement.

No exoplanet has been imaged in enough detail to map. Every texture here is
generated, and the inspector says so for every planet.

## How a planet's look is chosen

`assets/surfaces.py` takes two inputs and nothing else:

1. **Size class**, from the same `classify()` the rest of the application
   names planets with: terrestrial, super-Earth, sub-Neptune, Neptune-like
   and gas giant. Its boundaries are 1.25 / 2.0 / 4.0 / 8.0 R⊕, with the
   Fulton et al. (2017) radius valley as the rocky edge. A planet with no
   radius counts as a giant only if it has a giant's mass (≥ 0.3 M_J), as
   in `classify()`.
2. **Equilibrium temperature**, published or derived from the stellar
   luminosity and the orbit. The basis line names which one was used.

| size class | temperature | archetype | texture |
|---|---|---|---|
| gas giant | < 150 K | Sudarsky I: ammonia clouds | tan and brown belts and zones, storms |
| | 150–350 K | Sudarsky II: water clouds | bright white, low-contrast bands |
| | 350–800 K | Sudarsky III: cloudless | azure |
| | 800–1400 K | Sudarsky IV: alkali metals | dark blue-grey, broad bands |
| | ≥ 1400 K | Sudarsky V: silicate clouds | grey-tan; thermal glow, strongest on the day side |
| sub-Neptune / Neptune-like | < 250 K | methane-blue envelope | cyan or blue, bright cloud streaks, dark oval |
| | 250–1000 K | hazy envelope | pale, nearly featureless, polar hoods |
| | ≥ 1000 K | hot hazy envelope | darker haze, glowing past 1400 K |
| terrestrial / super-Earth | < 180 K | ice-covered | white ice, lineae, few craters |
| | 180–700 K | bare rock | highlands and basalt lowlands, craters |
| | 700–1400 K | scorched rock | dark rock |
| | 1400–2000 K | partly molten (lava world) | crust with glowing melt cracks and pools |
| | ≥ 2000 K | magma ocean | molten seas |
| unknown size | — | generic placeholder (`GENERIC_CLASS`) | smooth grey |

The giant classes are Sudarsky, Burrows & Pinto (2000, ApJ 538, 885) and
Sudarsky, Burrows & Hubeny (2003, ApJ 588, 1121). The papers give
characteristic ranges with gaps between them; the boundaries above sit in
those gaps, so every temperature gets exactly one class. That is a
published model, not an observation of any planet. The rocky rows are
display choices tied to physical thresholds: the cold limit of the
traditional classifier, and roughly where basalt melts.

Some things are deliberately never drawn: oceans, continents, vegetation
and water clouds on a rocky planet, and spots on a star. Nothing in the
catalogue says any of them exist. That is where this departs from Eyes,
which illustrates some habitable-zone planets as Earth-like.

Colours are indicative display colours, like those in
`assets/procedural.py`. Emission colours come from `blackbody_rgb` at the
planet's temperature.

## What the renderer receives

The renderer still never sees science
(`test_render_primitives_carry_no_scientific_fields`). The scene builder
reduces a `SurfaceAppearance` to a `RenderSurface`: a pattern name, a seed, a
palette and a few numbers. It also gives each `RenderPlanet` a `pole_local`:
the normal of the orbit as drawn, computed from two positions placed exactly
as the planet is. Bands therefore run parallel to the drawn orbit, which
assumes zero obliquity, and the inspector says so.

The seed is SHA-256 of the planet's identity, so a planet looks the same on
every run and machine, while two planets of one archetype still differ.

## How it is drawn

* **Bake.** On first sight, `surface_bake.frag` draws each surface once
  into a 1024×512 equirectangular map. It evaluates gradient noise, ridged
  noise and Worley craters on the unit sphere, so the map has no date-line
  seam. A bake takes a few milliseconds; opening KOI-351 bakes eight.
* **Atlas.** Baked maps are layers of one texture array, so every textured
  planet at a given LOD is still one instanced draw. The
  one-draw-per-group rule in `test_gl_backend.py` holds. The 24 layers are
  reused least-recently-drawn first, and the array grows if a scene ever
  needs more.
* **Shading.** `surface.frag` samples with Tarini's seam fix, so the mip
  level stays correct at the date line. Lighting:
  * **All planets:** Lambert, with a slightly softened terminator under an
    atmosphere, and a limb-haze rim.
  * **Melt:** glows where the texture says, on the star-facing side, as a
    tidally locked lava world would.
  * **The hottest giants:** glow day and night.
* **Stars.**
  * **Disc:** `star.frag` now has wavelength-dependent limb darkening (the
    limb is redder as well as dimmer, as on the Sun) and cellular
    granulation that slowly churns.
  * **Glow:** `star_glow` adds an additive halo billboard to every star:
    4.5× the disc, and never less than 5 px. In the neighbourhood view this
    is what makes 4,757 distant hosts visible as points of light. It is
    glare and carries no data.

`RenderSettings(surface_textures=False, star_glow=False)` restores the
previous look. The untextured material shaders are still used whenever a
planet carries no surface.

| | before | with surfaces and glow |
|---|---|---|
| KOI-351 (8 planets), first frame including bakes | 68 ms | 111 ms |
| KOI-351, steady frame | 4.0 ms | 4.8 ms |
| neighbourhood render, 4,757 stars | 32 ms | 36 ms |

## The inspector

Every planet's panel has an **Appearance** section with three rows, all
marked as display assumptions:

* the archetype, and why it was chosen (for example `chosen from radius
  1.88 R_earth; T_eq 1783 K (derived)`);
* the imagery badge (`Procedural visualisation - actual appearance unknown`);
* the texture pole.

The texture and the text both come from `surface_for_record()`, so they
cannot disagree.

## Tests

`tests/regression/test_surfaces.py` covers:

* **Archetypes:** the full archetype table, its boundaries, and agreement
  with `classify()`.
* **Inputs:** the placeholder for unknown sizes, the stable seed, and the
  derived-temperature note.
* **Renderer contract:** `RenderSurface` carries no science, and the bake
  shader's pattern switch matches `SURFACE_PATTERNS`.
* **Geometry:** the pole lies along the drawn orbit's angular momentum.
* **Inspector:** the panel names the archetype and the badge.
* **On a GPU:**
  * every pattern bakes a varied map;
  * only lava has an emission mask;
  * maps are seamless and giants are banded along latitude;
  * bakes are deterministic;
  * the atlas batches and is not rebaked;
  * textured planets are lit from their star;
  * textures can be switched off;
  * the glow makes a sub-pixel star visible and restores the overlay pass
    state.
