# MVP Demo — Final Focus/Keyboard Hazard Note v2

The three focus-related cases remain correct, but the recovery action is now corrected.

## Critical correction: do not left-click merely to restore focus

A stationary left click inside the 3D viewport is also the selection gesture.

`_on_press()` gives the viewport focus, but `_on_release()` treats a press/release with less than the click-slop threshold as a pick. A miss clears the current selection; a hit selects the body under the cursor.

So this is **not** stage-safe:

```text
left-click once inside the 3D viewport to restore focus
```

It can silently change or clear the scientific subject driving the panels.

## Safe focus recovery

Use:

```text
right-click once inside the 3D viewport
```

Why it is safe in the current MVP:

```text
ButtonPress-3 -> _on_press() -> focus_set()
ButtonRelease-3 -> no binding
B3-Motion     -> pan only if you actually drag
```

A stationary right-click restores keyboard focus without selecting a body, clearing selection, moving the camera, or advancing the clock.

A deliberate left-drag larger than the click threshold also avoids picking, but it changes the camera, so right-click is the preferred recovery.

---

# Case 1 — shortcut appears dead

Cause:

```text
The 3D viewport does not have focus.
```

Possible symptoms:

```text
1–4 do nothing
Space does nothing
Left/Right do nothing
```

Recovery:

```text
right-click once inside the 3D viewport
```

or use the toolbar controls directly.

---

# Case 2 — Left/Right do nothing with the host star selected

Cause:

```text
No selected planet with a usable orbital period.
```

This is correct behavior.

The quarter-period action leaves the epoch unchanged when no selected-planet period is available. The toolbar communicates the same state by disabling the `±1/4 P` buttons.

Recovery if HD 80606 b should be selected:

```text
Planet dropdown -> HD 80606 b
```

or:

```text
toolbar button: 2. HD 80606 b
```

If keyboard focus is also needed afterward:

```text
right-click once inside the 3D viewport
```

---

# Case 3 — Space performs the wrong visible action

Cause:

```text
A toolbar widget has keyboard focus.
```

After clicking a focusable Tk toolbar control, Space activates that focused widget rather than the viewport's play/pause shortcut.

Examples:

```text
click Habitable zone
press Space
-> Habitable zone toggles again
```

```text
click a Route button
press Space
-> that route stop opens again
```

Recovery:

```text
right-click once inside the 3D viewport
```

then use Space.

Even safer on stage: use the Play button immediately after toolbar interaction.

---

# Stage-safe rule

After clicking **any toolbar control or science tab**, do not assume the next keyboard event targets the 3D viewport.

Use either:

```text
toolbar controls for the next action
```

or:

```text
right-click once inside the 3D viewport
```

before using:

```text
Space
Left / Right
1–4
```

Do **not** use a stationary left click only to restore focus.

---

# Recommended recorded-pass sequence

For Kepler-11 -> HD 80606 b:

1. demonstrate `Habitable zone` OFF;
2. turn `Habitable zone` back ON;
3. **right-click once inside the 3D viewport**;
4. move to HD 80606 b;
5. use Space for Play if desired.

Alternatively, use the Play button and toolbar Route buttons and avoid focus-dependent keyboard control during transitions.

For the fallback after science-tab work:

```text
toolbar button: 4. TRAPPIST-1 e
```

is the least ambiguous recovery path.

---

# Locked MVP state

```text
3D-test   035cfc1b81965f663f3d2889cf288cdfe0308dbd
CI        green
audit/*   none
```

This is a presenter-documentation correction, not a science or rendering defect. No code change is warranted before rehearsal.
