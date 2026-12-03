# Roadmap status

Tracks `EXOPLANET_2D_FIXES_AND_3D_OPENGL_ROADMAP.md` item by item.

## Section 23 - immediate action list, `main`

| Priority | Item | Status | Where |
|---|---|---|---|
| P0 | atmospheric `.tbl` parser | done | `spectroscopy/ipac.py` |
| P0 | NASA `ps` duplicate/reference handling | done | `data/nasa_archive.py` |
| P0 | fake semimajor-axis fallback | done | `physics/ephemeris.py`, `data/schema.py` |
| P0 | fake eccentricity fallback | done | `physics/orbital_elements.py` |
| P1 | physical-time orbital propagation | done | `physics/ephemeris.py` `TimeController` |
| P1 | correct HR terminology/physics | done | `physics/stellar.py`, `ui/plots/hr.py` |
| P1 | Astropy units/constants | done | `physics/constants.py`, `provenance.py` |
| P2 | packaging/assets | done | `assets/manager.py`, `exoplanet_analyzer.spec` |
| P2 | `pyproject.toml` | done | `pyproject.toml` |

## Section 4 - `3D-test` corrections

Implemented in the shared core, so porting the prototype is deletion rather
than rewriting.

| Priority | Item | Status | Where |
|---|---|---|---|
| P0 | real Kepler solver | done | `physics/kepler.py` |
| P0 | remove the 0.005 AU->pc scaling | done | `coordinates/system_frame.py` |
| P0 | hierarchical coordinate frames | done | `UniverseFrame` / `SystemFrame` / `PlanetFrame` |
| P0 | real 3D orbital orientation | done | `physics/orientation.py` |
| P0 | remove fake orbital defaults | done | `physics/orbital_elements.py` |
| P1 | epoch/phase model | done | `PhaseKnowledge`, `mean_anomaly_at` |
| P1 | Astropy coordinates | done | `coordinates/frames.py` |
| P1 | modern shader-based OpenGL | done | `rendering/gl_backend.py` |
| P1 | provenance-aware assets | done | `assets/manifest.py` |
| P2 | improved plot/UI embedding | not started | Phase 8 |

## Section 3 - detailed 2D corrections

All of 3.1 through 3.12 are implemented. See
[`original-2d-behaviour.md`](original-2d-behaviour.md) for the
item-by-item mapping from the old code to the new modules.

## Section 5 - production architecture

The `src/astro_explorer/` tree follows the roadmap's proposed layout. Two
modules were added that the roadmap did not name:

* `rendering/scene_builder.py` - the single, testable crossing point from
  science to render primitives, which the golden rule needs somewhere;
* `docs/roadmap-status.md` - this file.

`data/gaia.py` arrived with Explorer C3.6, which is the slice that
actually consumes it: astrometric epoch and space motion need a catalogue
that states a reference epoch, and the NASA archive does not. It is a real
provider - exact `gaia_dr3_id` cross-match, validation, an atomic offline
cache - rather than a placeholder, because that was the condition for adding
it at all.

`data/simbad.py` is still absent: nothing consumes it yet, and an empty
module that pretends to be an integration is worse than its absence.
`physics/gravity.py` is likewise deferred with Phase 10.

## Section 21 - development phases

| Phase | Status |
|---|---|
| 0 - freeze and document | done (`docs/original-2d-behaviour.md`, `legacy/`) |
| 1 - correct the 2D baseline | done |
| 2 - extract reusable scientific core | done |
| 3 - replace legacy OpenGL internals | done: `rendering/gl_backend.py` renders through VAO/VBO/EBO, GLSL 3.3 core programs and instanced draws, offscreen. No `glBegin`, `gluSphere` or matrix stack anywhere - asserted by test. Picking and the sphere meshes were already in place. |
| 4 - one correct star + one planet | done: see [`vertical-slice.md`](vertical-slice.md). HD 80606 b (`e = 0.93183`) end to end, verified against independently derivable values. |
| 4a - orbital-semantics pass (review section 14) | done |
| 5 - multi-planet SystemFrame rendering (review section 15) | done: see [`multi-planet.md`](multi-planet.md). Kepler-11, TRAPPIST-1 and HD 219134; batched orbits, per-system LOD, labels, system panel, physical time controls. |
| 6 - offline scientific database | partly: SQLite store, staging, validation and atomic replace exist; Parquet spectra and provenance queries pending |
| 6a - every host in the explorer | done: see [`full-catalog.md`](full-catalog.md). The full `ps` default-solution snapshot (6,470 planets, 4,862 hosts), validated and committed with a provenance record; neighbourhood and labels made fast enough to use. |
| 6b - surface textures and star glow | done: see [`textures.md`](textures.md). Per-planet surfaces baked on the GPU into a texture array from size class and T_eq (Sudarsky classes for giants), aligned with the drawn orbit, labelled in the inspector; star granulation, wavelength-dependent limb darkening and glow. |
| 7-11 | not started |

### Phase 4 acceptance criteria

| Criterion | Status |
|---|---|
| one star renders | yes, `test_a_star_actually_appears` |
| one planet renders | yes, `test_the_hd80606b_slice_renders` |
| orbital period is physical | yes, `TimeController`; equal-time steps sweep equal areas |
| Kepler equation is solved | yes, residual < 1e-13 to `e = 0.9999` |
| eccentric orbit is correct | yes, `\|r\|` matches `a(1-e)` and `a(1+e)` to 1e-9 |
| inclination is applied | yes, orbit normal tilt equals 89.24 deg |
| orbital orientation status visible | yes, `Omega: UNKNOWN` + display normalisation |
| no fake missing-data defaults | yes, `tests/test_missing_data.py` |
| distance units are correct | yes, `SystemFrame` in AU with no conversion at all |

Phases 3 and 4 are complete without touching `stellar_navigator_3d.py`: the
prototype is not in this checkout, and the replacements were built from the
formula reference rather than ported from it.

## Review section 14 - orbital-semantics pass

Gating task list from `CURRENT_3D_VERTICAL_SLICE_REVIEW.md`, all complete.
See [`orbital-semantics.md`](orbital-semantics.md).

| Task | Status | Where |
|---|---|---|
| preserve raw omega | done | `OrbitalElements.argument_of_periastron` |
| store periastron convention | done | `physics/orbital_semantics.py` |
| preserve publication/reference | done | `clean_reference`, `reference_url` |
| add `pl_orbtper` | done | `epoch_periastron` |
| preserve time-system/epoch metadata | done | `physics/epoch.py` |
| geometry-valid vs phase-valid | done | `OrbitValidity` |
| partial vs full orientation | done | `OrbitValidity` |
| test the 180-degree conversion | done | `tests/physics/test_orbital_semantics.py` |
| preserve unknown Omega | done | carried over, still tested |
| keep visualisation assumptions explicit | done | `describe_orbit`, dashed orbits |

Review section 6 (physical vs display radius) is enforced by
`test_display_radius_never_reaches_the_science_layers`.

## Review section 15 - multi-planet rendering

| Feature | Status |
|---|---|
| multiple planets | done |
| batched orbit geometry | done - N orbits, one indexed LINES draw |
| per-system local coordinates | done - `SystemFrame` |
| per-system LOD | done - `assign_lod`, mesh cache per level |
| labels | done - `project_labels` + `rendering/labels.py` |
| system information panel | done - `SystemSlice.describe_system` |
| physical time controls | done - `--frames`, `--periods` |
| display-scale disclosure | done - per-system factors in the header |
| provenance-aware orbital fields | done - review section 14 pass |

## Review sections 8-11 - phase vocabulary refinement

The one item the multi-planet review held back before the GitHub replay.

| Task | Where |
|---|---|
| `PhaseProvenance` enum | `physics/phase.py` |
| observed anchor vs assumed | `PhaseAnchor` |
| anomaly mapping recorded | `AnomalyMapping.CONJUNCTION_NORMALIZED` |
| three-valued phase status | `PhaseStatus` |
| conjunction caveat quantified | `conjunction_offset_scale` |
| physical clock kept as a regression | `test_the_physical_clock_gives_each_planet_its_own_period` |
| NaN / missing-string boundary utility | `astro_explorer/text.py` |

## Explorer A - navigation and selection

Review section 10, the immediate implementation target. See
[`explorer.md`](explorer.md).

| Criterion | Status |
|---|---|
| Universe/System view state machine | done - a pure function of camera position |
| `UniverseFrame -> SystemFrame` camera transition | done - engage radius derived from the float32 limit |
| production object picking | done - nothing behind the camera, nearest hit wins |
| screen-space labels + decluttering | done - selection is priority-pinned |
| LOD by projected screen size | done - not a world-distance threshold |

## Explorer B - information workflow

Review sections 5, 7 and 13. See [`explorer-b.md`](explorer-b.md).

| Criterion | Status |
|---|---|
| unknown absolute position never becomes the Sun | done - `UnknownSystemPositionError`, unlocated frames |
| detached system cannot claim a distance | done - `UnlocatedFrameError` in the coordinate layer |
| stable entity keys | done - `data/identity.py` |
| aliases do not invalidate selection | done - id and label are separate fields |
| UNKNOWN never a numeric placeholder | done - `app/panel.py` |
| every scientific row exposes provenance | done |
| selection does not mutate orbit state | done - panels are read-only |
| time control uses the physical propagator | done - `app/time_controls.py` |
| constrained vs assumed visually distinct | done - `Emphasis` |
| async updates carry a generation token | done - `Explorer.is_current` |

### Explorer B review follow-up

The Explorer B review passed the work with one scientific fix required: the
`TimeScale` metadata existed but the propagation path bypassed it.

| Item | Status |
|---|---|
| P0 `TimeControls` and `phase_at` honour `Epoch`/`TimeScale` | done - `Epoch.canonical_jd` is the only route in; the clock field is `epoch_jd`, with `source_scale` and `scale_uncertainty_days` alongside |
| P0 BKJD/BTJD regression tests | done - `tests/physics/test_time_scale.py` |
| P1 stop overloading `_camera_pc` in detached mode | done - `_camera_absolute_pc` and `_camera_local`, mutually exclusive |
| P1 forbid absolute navigation while detached | done - one `_require_located()` guard on every entry point |
| P2 remove duplicated detached guards | done - `approach()` had three identical guards; now none of its own |
| P2 document entity ids as catalogue-key-stable | done - `data/identity.py` module docstring |
| P2 define the starting-epoch policy | done - selected planet, then periastron, then transit, then fallback |

A second follow-up review corrected the time-uncertainty model itself and
asked for one rename:

| Item | Status |
|---|---|
| P0 split the HJD and JD reference-frame constants | done - `BARYCENTRIC_MINUS_HELIOCENTRIC_MAX_SECONDS` (8 s, the Sun's barycentric wobble) and `BARYCENTRIC_MINUS_GEOCENTRIC_MAX_SECONDS` (499 s, one AU of light travel) are separate; one shared 480 s constant had charged an HJD the Earth's orbital light time it had already removed |
| P0 scale-specific uncertainty tests | done - `HJD_UTC` is ~77 s, `JD_UTC` ~568 s, and `JD_UNSPECIFIED` takes the conservative `JD_UTC` bound |
| P1 rename `physics.TimeController` off the `_bjd` names | done - `epoch_jd`, `simulated_jd()`, `now_jd`; `epoch_bjd` and `simulated_bjd()` survive as deprecated aliases that warn |

A final time-layer review accepted the split and raised two more:

| Item | Status |
|---|---|
| P0 a mean anomaly needs the epoch it was quoted at | done - `MeanAnomalyAnchor` pairs `M0` with `t0`; an undated `M0` reports `REFERENCE_ANOMALY_UNDATED` and yields no position, where it previously returned `M0` verbatim at every requested date |
| P1 stop treating `TDB - UTC` as a permanent constant | done - `tdb_minus_utc_seconds(jd)` delegates to astropy's leap-second table and `TDB - TT` series; `Epoch.scale_uncertainty_seconds` evaluates it at the epoch's own date, and the literal survives only as a no-date fallback |
| P2 forbid new production callsites of `as_bjd()` | done - `test_no_new_production_callsite_uses_as_bjd` scans `src/` and allows only the definition |
| P2 keep the HJD bound at 8 s | kept - Eastman/Siverd/Gaudi quote errors as large as ~8 s, so the conservative bound stands rather than a 5.3 s displacement estimate |

### Explorer C

| Item | Status |
|---|---|
| C1 habitable-zone overlay | done - `RenderZone` + the `zone` shader program; the band is the physics layer's own boundaries, drawn as a cross-section of the shell in the system reference plane, with the two boundaries drawn as lines. See [`explorer-c.md`](explorer-c.md) |
| C2 orbital orientation overlay | done - `RenderGuide` + `GuideStyle`; plane, normal, line of nodes, periapsis and inclination for the selected orbit, all built from the production `R_z(Omega) R_x(i) R_z(omega)`. Measured draws solid, derived solid and labelled, assumed dashed, unknown not at all unless the normalisation is asked for. See [`explorer-c.md`](explorer-c.md) |
| C3 distance and coordinate inspector | done - `coordinates/inspector.py`; `InspectorRow` / `CoordinateRow` / `NoteRow`, where a triplet cannot be built without naming its frame. Astropy owns ICRS/Galactic, the host-planet separation is the norm of the propagated float64 state with `r = a(1 - e cos E)` kept only as an independent check, and periapsis/apoapsis inherit input provenance. Adversarial tests pin that exaggeration, LOD, orbit sampling and camera placement cannot move a scientific value. See [`explorer-c.md`](explorer-c.md) |
| C3.5 SystemFrame -> ICRS basis | done - `coordinates/tangent.py`; the local tangent triad and the rotation C3 lacked. Canonical frame is `+X` = East, `+Y` = North, `+Z` = away from the observer, because the ascending node is the receding crossing; a catalogued node is a position angle and reaches the rotation only through `theta = pi/2 - Omega_PA`. Publication is additionally gated on node convention, node sense (a measured value is only modulo 180), pole degeneracy and coordinate epoch. See [`explorer-c.md`](explorer-c.md) |
| C3.5.1 node semantics on the production path | done - `physics/node_semantics.py`; the PA -> azimuth conversion C3.5 defined but never wired in now gates all three production routes (`_display_angles`, `SystemSlice.state`, `orientation_guides`), so a normalised `Omega_PA = 0` is drawn North rather than East. `NodeSenseEvidence` makes the resolving evidence a closed set with `SYSTEMIC_RADIAL_VELOCITY` explicitly non-resolving |
| C3.6 astrometric epoch and space motion | done - `coordinates/astrometry.py` and `data/gaia.py`; the `epoch_resolved` boolean is deleted and replaced by `AstrometricState` / `PropagatedAstrometry`. Gaia DR3 is the astrometric authority, reached through the archive's own `gaia_dr3_id` rather than a cone search, with `ref_epoch` stored and `pmra` mapped directly to `pm_ra_cosdec`. Three knowledge tiers keep a propagated *direction* from being published as a 3D position, a missing proper motion or radial velocity stays UNKNOWN while a measured zero stays zero, and Astropy owns the propagation. The validated cache is committed, so runtime is offline and a failed refresh keeps the old data. Three clocks - host, target star and planet - are compared as instants through one shared tolerance, and the planet's is structural: a bare AU offset carries no epoch and cannot open the gate. `DIRECTION_ONLY` is documented and enforced as a zero-RV realization rather than a measured direction. Publication additionally requires a complete physical orientation - inclination, planet-frame argument of periapsis under a stated convention, and the node's convention and sense - because the node gates alone are necessary and not sufficient. See [`explorer-c36.md`](explorer-c36.md) |
| C4a HR diagram integration | done - `physics/hr_diagram.py`; `HRPlacement` is the single crossing point from stellar physics to the figure, holding the star's own `Parameter` objects rather than copies of their numbers, so the marker and the info panel cannot disagree. The axis conventions are stated (`TEFF_AXIS` hot-to-the-left, `LUMINOSITY_AXIS` log10 L/L_sun) so a colour-magnitude diagram cannot be substituted quietly. An unknown temperature or luminosity produces no coordinate and is annotated rather than silently omitted, a non-positive luminosity is refused rather than clamped, and `ui/plots/hr.py` no longer carries its own Stefan-Boltzmann identity. The background population is an `HRPopulation` rather than bare arrays, so a published `st_lum` and a derived luminosity are drawn with different markers instead of as one cloud, and the hand-entered main-sequence line is labelled an illustrative guide with no catalogue provenance. See [`explorer-c4a.md`](explorer-c4a.md) |
| C4b blackbody spectrum integration | done - `physics/blackbody_spectrum.py`; `BlackbodySpectrum` holds the star's own Teff `Parameter`, so the panel, the HR marker and the curve cannot disagree about a temperature, and an assumed one draws dashed. The radiation core's domain is closed: `stefan_boltzmann_flux(-100 K)` used to return a positive 5.67 W/m^2 because the fourth power is even, and a zero wavelength produced `inf`. Physical radiance and the normalised display curve are distinct products - `integrated_flux_from_radiance` refuses a dimensionless array - and the displayed peak is analytic Wien rather than the sampled argmax. `pi*integral(B_lambda dlambda)` reproduces `sigma T^4` by an independent route. Bolometric names only the whole spectrum: the finite-window integrals are `integrated_window_flux()` / `integrated_flux_from_radiance()`, the guards are finite-and-positive rather than `<= 0`, and the caveat states the curve is surface radiation, not a spectrum received at Earth. See [`explorer-c4b.md`](explorer-c4b.md) |
| C4c atmospheric spectroscopy integration | done - `spectroscopy/planet_spectra.py`; `PlanetSpectra` is the crossing point from the measurement layer to the figure. Unknown uncertainty is no longer zero: `yerr_array()` returned `0.0` for a missing error, so a point nobody measured the precision of drew exactly like one published at +-0, and the three states (no column / `NaN` / a published zero) are now distinct and drawn differently. The observable is typed - `ObservableKind` - so the y axis is no longer the literal "Transit depth" with a unit read off whichever series came first, and incompatible kinds refuse one axis instead of sharing it. Percent and ppm convert by a real factor rather than a relabel. Parse failures are a declared field of typed `SpectrumParseFailure` records, so "no local spectrum" and "a local file that would not read" stay two answers instead of one `getattr` fallback. `PlanetKey` is the one planet-to-dataset resolver and keeps `K2-18 b` away from `K2-180 b`. Measurement, published evidence and indicative band overlays stay three layers: only `DETECTED` asserts presence, the overlay caveat is on the model, and the plot module is scanned for any detection-inference path. WASP-39 b's MIRI table maps source rows to plotted points one-to-one. See [`explorer-c4c.md`](explorer-c4c.md) |
| planet -> selected star distance | implemented, gated - rests on a real absolute planet vector and is blocked by the same gates, so nothing in the current snapshot publishes one. Never falls back to the host-to-star separation |
| coordinate epoch and space motion | not started - `SkyPosition` has no obstime, proper motion or radial velocity, so instantaneous absolute positions stay withheld. Opening that gate is the next coordinate-physics slice |
| C4 scientific plot integration (HR diagram, blackbody, spectra) | done - C4a, C4b and C4c together; this is the coordinator-facing science MVP boundary |

### MVP freeze / coordinator demo

No new science subsystem in this pass; only launch, integration,
readability, navigation, documentation and smoke tests.

| Item | Status |
|---|---|
| one launch path | done - `astro-explorer` / `python -m astro_explorer.ui.demo_shell`; see [`mvp-demo.md`](mvp-demo.md) |
| 3D application as the shell | done - `ui/demo_shell.py`; production `GLRenderer` onto a Tk canvas, orbit/pan/zoom/click-select |
| science views follow the 3D selection | done - `app/demo_session.py`; one selection and one clock feed the panel, H-R, blackbody and spectrum |
| showcase route | done - Kepler-11, HD 80606 b, WASP-39 b, TRAPPIST-1 e fallback |
| resilient without GL | done - the 3D pane states why; science tabs still work |
| star exaggeration bound for unknown eccentricity | fixed - `build_frame_scene` falls back to the semimajor axis, so WASP-39 is no longer drawn larger than WASP-39 b's orbit |
| spectrum readability in the side tab | done - **Open larger** window per science tab; C4c figure layout unchanged |
| smoke tests | done - `tests/regression/test_mvp_demo.py`, windowless and offline; named CI lines in the Python matrix and in the Mesa job, where the resize test executes |
| quarter-period step | selected planet's own period only; no step and disabled buttons with the host star selected or no usable period |
| C4c follow-up: mixed parse-failure wording | open |
| C4c follow-up: IPAC unit fallback provenance | open |

Deferred by review section 6: separating `active_coordinate_frame` from a
`presentation_state`, which is wanted before the final timed free-flight
camera and explicitly does not block Explorer B. A persistent internal
entity id with catalogue aliases (SIMBAD, and others) is deferred to the
database/synchronisation work, which is the layer that can store it. The
Gaia `source_id` half of that is now real: C3.6 keys astrometry on the
archive's own `gaia_dr3_id` and keeps the committed host map beside the
cache, so a host's Gaia identity survives a scene rebuild without being
re-derived from a position.

## Legacy prototype

`stellar_navigator_3d.py` is preserved, documented and quarantined.
`tests/regression/test_legacy_isolation.py` asserts that no production
module imports or even names it, that the entry points and CI never run it,
and that each of its sixteen audited defects is fixed in the current code.

## Continuous integration

The suite is large enough to act as the project's scientific specification,
so it no longer depends on anyone remembering to run it.
[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every push
to every branch.

| Job | Contents |
|---|---|
| `tests` (3.11, 3.12) | architecture tests, full suite, offline snapshot check |
| `opengl` | Mesa software GL under Xvfb: context verification, shader compilation, GL and multi-planet tests, both demos rendered and uploaded |

`scripts/verify_gl.py` runs before the GL tests and fails hard when no
context can be created. `GLRenderer`, the verifier and the test fixture all
create their context through one factory
(`rendering.gl_backend.create_standalone_context`), so verification cannot
succeed on a backend the tests never try.

`tests/regression/test_ci_workflow.py` tests the workflow definition itself.

## Formula reference coverage

`ORBITAL_MECHANICS_FORMULAS_3D_EXOPLANET.md`, section by section.

| Section | Where |
|---|---|
| 1-3 mean motion, `M(t)`, Kepler's equation | `physics/ephemeris.py`, `physics/kepler.py` |
| 4-5 perifocal position, orbital distance | `physics/orientation.py` |
| 6 periapsis / apoapsis | `OrbitalElements.periapsis` / `.apoapsis` |
| 7 true anomaly | `physics/kepler.py` |
| 8-11 3D orientation, rotations, expanded form | `physics/orientation.py` |
| 12 Kepler's third law | `physics/ephemeris.py` |
| 13 Kepler's second law | `swept_area`, `swept_area_binned` |
| 14 specific angular momentum | `specific_angular_momentum` |
| 15 perifocal velocity | `perifocal_velocity` |
| 16 vis-viva | `vis_viva_speed` |
| 17 specific orbital energy | `specific_orbital_energy` |
| 18 distance between objects | `coordinates/frames.separation_pc` |
| 19 spherical to Cartesian | `coordinates/frames.cartesian_pc` (via Astropy) |
| 20 pc/AU and hierarchical frames | `coordinates/system_frame.py` |
| 21 unknown orientation | `Status.ASSUMED_FOR_VISUALIZATION` |
| 22 suggested unit tests | all implemented; see the table below |
| 23 science-to-render boundary | `rendering/renderer.py` + architecture tests |
| 24 recommended milestone | done; [`vertical-slice.md`](vertical-slice.md) |

## Section 22 - minimum scientific test suite

| Group | Tests | File |
|---|---|---|
| Orbital mechanics | circular, low e, Mercury-like, high e, near-parabolic, period consistency, axis derivation, inclination transform, unknown node, periapsis/apoapsis | `tests/physics/test_kepler.py` |
| 3D orientation | i = 0, i = 90 deg, omega = 90 deg, Omega = 90 deg, combined vs the expanded reference equations | `tests/physics/test_orientation.py` |
| Conservation | Kepler's second law, areal velocity, specific energy, vis-viva, angular momentum | `tests/physics/test_conservation.py` |
| Hierarchical frames | frame mixing refused, conversions, float32 precision guard | `tests/coordinates/test_system_frame.py` |
| Vertical slice | catalogue to float32 primitives for HD 80606 b | `tests/regression/test_vertical_slice.py` |
| OpenGL | real GL 3.3 context, pixels, lighting, instancing, depth | `tests/regression/test_gl_backend.py` |
| Stellar physics | Sun blackbody, Wien peak, luminosity derivation, unit consistency | `tests/physics/test_stellar.py` |
| Coordinates | known RA/Dec/distance object, ICRS round-trip, pc/ly, AU/pc, floating origin | `tests/coordinates/test_frames.py` |
| Spectroscopy | column mapping, asymmetric uncertainties, metadata, spectra kept separate | `tests/spectroscopy/test_ipac.py` |
| Missing data | unknown e, unknown a, unknown stellar mass, unreliable parallax, unknown node | `tests/test_missing_data.py` |
| Architecture | the golden rule, the render contract, shader hygiene | `tests/regression/test_architecture.py` |
| End to end | the section 27 acceptance criteria | `tests/regression/test_end_to_end.py` |

The section 22 requirement that "no missing-data test should silently create
Earth-like values" is enforced by
`test_no_record_field_silently_equals_an_earth_like_default`.

## Section 27 - acceptance criteria

| Criterion | Test |
|---|---|
| No value shown as measured may actually be a visualization fallback | `test_no_value_shown_as_measured_is_a_visualisation_fallback` |
| No orbital distance may depend on an arbitrary scale factor | `test_no_orbital_distance_depends_on_an_arbitrary_scale_factor` |
| No atmospheric spectrum may rely on positional column guesses | `test_columns_are_addressed_by_name`, `test_a_well_formed_table_with_wrong_columns_is_rejected` |
| Must work from a validated local snapshot with the network disabled | `test_the_program_runs_from_a_snapshot_with_the_network_disabled` |

## Not applicable in this checkout

* **Section 1, branch strategy and tagging.** This directory is not a git
  repository, so `main` and `3D-test` cannot be created or tagged here.
* **`stellar_navigator_3d.py` itself.** The prototype file is absent from
  this checkout, so its code cannot be deleted here; the replacements all
  exist (see the Section 4 table above).
* **Section 17, N-body.** REBOUND is declared as the `dynamics` extra and
  nothing else. Phase 10.
* **Section 11 remote sources.** NASA TAP and Gaia DR3 are both
  implemented - the second by C3.6, with its own validation and atomic
  cache in `data/gaia.py`. SIMBAD synchronisation is still designed for
  (`SolutionPolicy`, the staging pipeline) and not written.
