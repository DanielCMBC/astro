# MVP freeze - coordinator demo

The coordinator-facing shell. One launch path, one window: the 3D system on
the left, the science views of whatever is selected on the right.

```bash
pip install -e ".[render]"
astro-explorer                          # or: python -m astro_explorer.ui.demo_shell
astro-explorer --stop 2                 # open at a later route stop
```

Runtime is offline. The reference snapshot, the full archive table used as
the H-R background, the spectra tables and the evidence table are committed
files, and `test_the_whole_route_runs_with_the_network_disabled` walks the
route with sockets forbidden.

## Structure

| Module | Role |
|---|---|
| `app/demo_session.py` | `DemoSession`: every decision - route, selection, clock, framing, panel text, spectra model, H-R population. No GUI imports (asserted by test). |
| `ui/demo_shell.py` | `DemoShell`: Tk widgets, mouse and keys, drawing. The 3D view is the production `GLRenderer` rendering offscreen onto a canvas. |
| `rendering/gl_backend.py` | `GLRenderer.resize()` rebuilds framebuffers when the window changes size, keeping compiled programs and meshes. |

One selection drives every view. The 3D scene, the information panel, the
H-R diagram, the blackbody curve and the spectrum all read the explorer's
current selection at the clock's current epoch. The science figures depend
only on the host and the selected planet, so playing time never redraws them.

If no OpenGL context can be created, the 3D pane states the reason and the
science tabs keep working.

## Route

| Stop | System | Point |
|---|---|---|
| 1 | Kepler-11 | six planets in one system frame; selection and navigation |
| 2 | HD 80606 b | `e = 0.93`: play physical time, periapsis rush against apoapsis crawl |
| 3 | WASP-39 b | real transmission spectra; band guides are annotations, not detections |
| 4 | TRAPPIST-1 e | fallback; the committed reference snapshot has no usable distance for this host, so it opens detached rather than inventing an absolute position |

Suggested 7-10 minute pass: launch offline, stop 1 (click planets, orbit the
view), stop 2 (Play, then `+1/4 P` steps; the panel's orbital distance goes
from `a(1-e)` towards `a(1+e)`), habitable zone and orientation toggles and
the provenance panel, the H-R and blackbody tabs, stop 3 and its spectrum
and evidence tabs, then the research roadmap.

## Controls

| Input | Action |
|---|---|
| left drag / click | orbit the view / select a body; clicking empty space clears the selection (in the neighbourhood view, a host star opens its system) |
| right drag, wheel | pan, zoom |
| space | play or pause physical time |
| Left / Right | step a quarter of the selected planet's period; no step, and the `±1/4 P` buttons disabled, with the host star selected or a period unknown |
| 1-4 | route stops |

The time rate presets, the habitable-zone, orientation-guide,
unpublished-orientation and label toggles, the system and planet pickers and
Enter/Leave system are on the toolbar.

Keys act only while the 3D view has focus. The science tabs and the toolbar
widgets take keyboard focus when used, and the canvas draws no visible focus
ring. A stationary right-click restores viewport focus without picking; do
not use a bare left-click just to focus, because it is a pick gesture and a
miss clears the selection. Space while a toolbar widget has focus activates
that widget instead of play/pause.

## Arrival framing

Arriving in a system fixes the viewing angle and sets the standoff from the
system's own outermost apoapsis. Before this, the angle depended on the
previous stop - HD 80606 b arrived edge-on after TRAPPIST-1 - and a fixed
3 AU standoff drew TRAPPIST-1, whose orbits lie inside 0.07 AU, as a dot.

The standoff is a real camera move, so the "N AU from the host" disclosure
stays true; `test_framing_never_moves_a_planet` pins that no render
position changes with it.

## Display-scale fix: a star swallowing its planet

`DisplayScale` caps the star's exaggeration at a fraction of the tightest
periapsis, so a planet cannot appear to orbit inside its host. The bound
was built only from planets with a *known* periapsis. WASP-39 b and every
TRAPPIST-1 planet have no eccentricity in the committed reference snapshot,
so for WASP-39 no bound existed: the star was drawn 12x, radius 0.052 AU, around a 0.048 AU orbit,
and stop 3 showed a grey sphere with the planet inside it.

`build_frame_scene` now bounds the star with the semimajor axis when the
periapsis is unknown - the distance the planet is actually drawn at. WASP-39
is drawn 3.87x and TRAPPIST-1 7.29x, both disclosed in the scene header as
before. Only the size of a sphere on screen changes; no scientific value
reads it. `test_no_route_planet_is_drawn_inside_its_star` pins it for every
route stop.

## Tests

`tests/regression/test_mvp_demo.py`, without a window or a display:

* every route stop is in the offline snapshot and opens with a selection;
* HD 80606 b's clock starts at its published periastron, and half a period
  later the rendered planet is `(1+e)/(1-e)` times further from the star;
* a quarter step uses the selected planet's own period, and does nothing
  with the host star selected or with no usable period;
* switching systems makes the old selection stale; a selected host star has
  no borrowed planet spectrum;
* WASP-39 b's spectroscopy is available; a planet with none states why;
* the H-R population comes from the full offline catalogue;
* TRAPPIST-1 opens detached and offers no route;
* picking a neighbourhood star opens its system;
* arrival framing is independent of the previous stop and never moves a
  planet;
* the renderer follows a resized viewport without recompiling (skipped
  without a GL context).

CI runs the file twice, on named lines: **Coordinator MVP demo integration
tests** in the Python matrix, where the resize test skips because the
render extra is not installed, and **Coordinator MVP renderer integration
tests** in the Mesa job, where it executes against a real GL 3.3 context.

## Known limits

* The 3D view is rendered offscreen and read back each frame, which caps it
  at roughly 30 frames per second at the default window size.
* In the side tab the spectrum's legend - every instrument and band guide,
  outside the axes - leaves little room for the plot. Each science tab has
  **Open larger**, a separate window that follows the selection; use it for
  WASP-39 b. The C4c figure layout itself is unchanged in this pass.
