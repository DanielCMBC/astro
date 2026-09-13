# Coordinator MVP Freeze — Audit of `e212031`

**Repository:** `DanielCMBC/astro`  
**Baseline:** `d291ec363376ef78d183d5661699f86c04436a21` (closed C4c)  
**Audited MVP commit:** `e21203101166c4a05a001baf1a6a4172c284da8c`  
**Audit branch:** `audit/mvp-e212031`  
**Remote CI run:** `34773203159`  
**Current decision:** **HOLD PUSH — small amendment required before `3D-test`.**

## What passed

The commit is exactly one fast-forward commit on top of C4c:

```text
base        d291ec363376ef78d183d5661699f86c04436a21
head        e21203101166c4a05a001baf1a6a4172c284da8c
ahead_by    1
behind_by   0
```

The branch architecture is strong:

- `DemoSession` owns route, selection, time, arrival framing and science-model decisions.
- `DemoShell` is presentation/input wiring.
- the 3D selection drives the provenance, H-R, blackbody, spectrum and evidence views.
- spectroscopy remains the audited C4c plotting/model path.
- the route is offline.
- the display-radius fix stays in the rendering boundary.
- `GLRenderer.resize()` rebuilds framebuffer resources without rebuilding shader programs/meshes.
- the C4c approval/closure notes are archived with the MVP commit.

The temporary-branch CI run is now fully green:

```text
Tests (Python 3.11)              PASS
Tests (Python 3.12)              PASS
OpenGL 3.3 core (software Mesa)  PASS
```

The previous C3/C3.5/C3.6/C4a/C4b/C4c, full-suite and offline checks remain green.

## P1 — quarter-period control has a silent semantic mismatch

`DemoSession.step_quarter()` says it steps a quarter of the **selected planet's** period, but `period_days()` defaults to `science_record`, not `selected_planet`.

When the host star is selected, `science_record` deliberately becomes the system's first planet so the host H-R/blackbody views still have a `PlanetRecord.host` to read. Therefore the active `±1/4 P` buttons silently step by the **first planet's period even though no planet is selected**.

This occurs at the very first route stop, Kepler-11, which intentionally opens with the host star selected.

### Required fix

Make quarter-period stepping planet-specific:

```text
selected planet with known period -> step ±1/4 of that period
host star selected                -> no step
selected planet with no period    -> no step
```

Prefer also disabling the two quarter-period buttons when no usable selected-planet period exists.

Add a regression such as:

```python
session.open_system("Kepler-11")
assert session.selected_planet is None
before = session.time.epoch_jd
session.step_quarter(+1)
assert session.time.epoch_jd == before
```

and retain the existing HD 80606 b quarter-period test.

## P1 — the new OpenGL resize regression is not actually exercised by remote GL CI

`test_the_renderer_follows_a_resized_viewport` is correctly written and conditionally skips when ModernGL is absent.

However:

- the Python 3.11/3.12 jobs install `.[dev]`, not `.[render]`, so that resize test is skipped there;
- the Mesa job installs `.[dev,render]`, but does **not** run `tests/regression/test_mvp_demo.py`.

Therefore the exact branch has green CI, but the commit's new `GLRenderer.resize()` behavior is not remotely exercised under the Mesa GL context.

### Required fix

Add a named MVP step to the Python matrix:

```yaml
- name: Coordinator MVP demo integration tests
  run: pytest tests/regression/test_mvp_demo.py -q
```

and run the MVP test file (or at minimum its resize regression) in the Mesa job:

```yaml
- name: Coordinator MVP renderer integration tests
  run: xvfb-run -a --server-args="-screen 0 1280x1024x24"        pytest tests/regression/test_mvp_demo.py -q
```

The latter is important because it makes the resize test execute instead of skip.

This also gives the coordinator MVP its own visible CI line, consistent with the named C3/C4 milestone steps.

## P1 documentation/UI wording — TRAPPIST-1

The committed reference snapshot has blank `sy_dist`/parallax values for the TRAPPIST-1 rows, so opening detached is correct for **this snapshot**.

But the live route text and `docs/mvp-demo.md` say:

```text
opened detached because no distance is published
```

That reads as a broad astronomical claim, which is stronger than the application can support.

### Required wording

Use something like:

```text
Fallback system: seven planets. The committed reference snapshot has no
usable distance for this host, so it opens detached rather than inventing
an absolute position.
```

Make the same change in the route UI and the demo documentation.

This preserves the project's core rule: describe what the committed data support, not what astronomy in general has or has not published.

## P2 / bundle with the amendment

Since this MVP commit is being amended anyway, correct the already-known C4c documentation sentence about mixed valid + parse-failed spectroscopy:

```text
current docs: parse failure is named on the figure
actual behavior: with valid spectra present, the failure is retained in
                 the model and named in the panel/provenance view
```

This is documentation only and is exactly the sort of polish the MVP freeze pass is for.

## Keep deferred

Do **not** expand this amendment into a new spectroscopy hardening project.

The `_column_unit()` schema fallback remains a non-blocker for the coordinator MVP. Handle it after the demo unless a new real-data failure appears.

## Other reviewed items

### Display scale

The WASP-39 star-size fix is acceptable. When eccentricity/periapsis is unknown, semimajor axis is used only to bound **display sphere exaggeration**. It does not flow back into orbital science.

### Arrival framing

Using the system's known apoapsides, with semimajor-axis fallback where eccentricity is unknown, is a presentation decision and does not move the scientific planet state. Existing tests explicitly pin camera independence from planet position.

### Offline path

`DemoSession` contains no GUI imports and the route test forbids network sockets around the full session route.

### OpenGL failure fallback

The shell catches renderer/context creation failure and leaves the science tabs available.

### "Open larger"

The pop-out plots call the same audited plot functions and follow the same session selection; C4c itself is not reimplemented.

## Verdict

The MVP is **very close**, but I would not push `e212031` to `3D-test` as-is.

Amend the temporary audit branch for:

1. selected-planet-only quarter-period stepping;
2. explicit MVP CI step, including execution under Mesa so resize is really tested;
3. precise TRAPPIST-1 detached wording;
4. the small C4c parse-failure documentation correction.

Then send the **new SHA** and let the audit branch CI run again.

If that run is green and the patch is limited to these fixes, the next audit should be short and this should be ready for the coordinator-facing MVP.
