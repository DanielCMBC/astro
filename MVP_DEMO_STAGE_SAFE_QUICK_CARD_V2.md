# MVP Demo — Stage-Safe Quick Card v2

## Launch

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m astro_explorer.ui.demo_shell
```

For targeted checks only:

```powershell
python -m astro_explorer.ui.demo_shell --stop 3
```

Use a clean launch with no `--stop` for the recorded rehearsal.

## Route controls

Toolbar buttons:

```text
1. Kepler-11
2. HD 80606 b
3. WASP-39 b
4. TRAPPIST-1 e
```

Keyboard shortcuts:

```text
Space        play / pause
Left/Right   -/+ 1/4 P
1–4          route stops
```

### Important keyboard-focus rule

These shortcuts work **only while the 3D viewport has focus**.

Clicking any science tab moves focus away from the 3D canvas. After that, the keyboard shortcuts can appear to “stop working” even though the application is fine.

Safe stage rule:

```text
While working only in the 3D view:
    keyboard shortcuts are convenient.

After clicking H-R, blackbody, spectrum, Evidence, or another UI control:
    use the toolbar Route buttons,
    OR right-click once inside the 3D view before using keyboard shortcuts again.
```

For the later half of the presentation, toolbar route buttons are the safer default.

## Exact tab names

```text
Selection & provenance
H-R diagram
Host blackbody
Atmospheric spectrum
Evidence
```

`Open larger` exists only on:

```text
H-R diagram
Host blackbody
Atmospheric spectrum
```

It is not present on the two text tabs.

## Important stage trap: Host star

The toolbar also has a `Host star` button next to the planet selector.

If `Host star` is clicked during the HD 80606 b segment:

```text
±1/4 P becomes disabled
```

That is correct behavior: quarter-period stepping only applies to a selected planet with a usable period.

### Focus-independent recovery

Use either:

```text
Planet dropdown -> HD 80606 b
```

or:

```text
toolbar button: 2. HD 80606 b
```

Do **not** rely on pressing `2` unless the 3D viewport is already focused.

## Toggle defaults on a clean launch

```text
Habitable zone                 ON
Orientation guides             ON
Unpublished orientation        OFF
Labels                         ON
```

For the provenance section:

1. leave `Orientation guides` ON;
2. enable `Unpublished orientation (dashed)`;
3. point to the dashed guide;
4. explain that the dashed guide is a display normalization rather than an observation.

For screenshots, turn `Labels` OFF temporarily if the frame is crowded.

## WASP-39 b segment

Use:

```text
Atmospheric spectrum
```

for the measured series, then:

```text
Evidence
```

to show that literature-backed detection evidence is stored separately from the plotted measurements and molecular-band guides.

After using these tabs, assume the keyboard no longer controls the 3D view until you right-click the viewport again.

## Fallback rule

If you need TRAPPIST-1 e after working in science tabs, use:

```text
toolbar button: 4. TRAPPIST-1 e
```

This avoids the focus trap during an already-stressful recovery.

## Rehearsal rule

Do not change science code during rehearsal unless there is a reproducible demo-blocking correctness problem.

Locked MVP state:

```text
3D-test   035cfc1b81965f663f3d2889cf288cdfe0308dbd
CI        green
audit/*   none
```
