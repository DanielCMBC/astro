# Astro `3D-test` Recovery Gap Analysis

Repository: `DanielCMBC/astro`
Remote branch: `3D-test`

## Remote anchor

Current remote head:

`035cfc1b81965f663f3d2889cf288cdfe0308dbd`
MVP freeze: coordinator demo shell

Parent:

`d291ec363376ef78d183d5661699f86c04436a21`
Explorer C4c: atmospheric spectroscopy integration

This is the same MVP SHA that was the verified local HEAD before the disk loss.

## Critical conclusion

There were no known local commits after `035cfc1`.

The last verified local state was:

- HEAD: `035cfc1b81965f663f3d2889cf288cdfe0308dbd`
- `docs/mvp-demo.md`: modified, unstaged
- staged changes: none
- commits added: none

Therefore the scientific implementation through C4a, C4b, C4c and the coordinator MVP is recoverable directly from GitHub.

## Missing tracked-but-uncommitted edit

File:

`docs/mvp-demo.md`

Known diff size:

`9 insertions, 2 deletions`

The edits were confined to the Controls section:

1. The `left drag / click` row was corrected to state that clicking empty space clears the current selection.
2. The focus paragraph was expanded to document:
   - keyboard shortcuts require 3D viewport focus;
   - stationary right-click is the safe way to restore viewport focus;
   - never use a bare left-click only for focus because it is a pick gesture and can change/clear selection;
   - toolbar controls can take keyboard focus;
   - Space while a toolbar widget has focus activates that widget instead of viewport play/pause;
   - the canvas has no useful visible focus ring.

This file had been staged once for inspection, verified as exactly 9 insertions / 2 deletions with a clean `git diff --cached --check`, then deliberately unstaged because the coordinator demo had not yet happened.

## Missing untracked MVP closure records

These existed locally at the repository root and are absent from the current GitHub root and `docs/reviews/archive/`:

- `MVP_FREEZE_035CFC1_PUSH_APPROVAL.md`
- `MVP_FINAL_REMOTE_CLOSURE_DELETE_AUDIT_BRANCH.md`
- `MVP_REMOTE_CLOSURE_CONFIRMED.md`

They were intended to be moved after the demo into `docs/reviews/archive/` and committed together with the corrected `docs/mvp-demo.md`.

The remote archive does contain the older `MVP_FREEZE_E212031_AUDIT.md` and `EXPLORER_C4C_FINAL_REMOTE_CLOSURE_AND_MVP_FREEZE.md`, but not the three final `035cfc1` closure records.

## Presenter-only notes that were untracked

The two authoritative final rehearsal notes were:

- `MVP_DEMO_STAGE_SAFE_QUICK_CARD_V2.md`
- `MVP_DEMO_FINAL_FOCUS_KEYBOARD_HAZARDS_V2.md`

They captured:
- Space = play/pause
- Left/Right = -/+ quarter period
- 1-4 = route stops
- shortcuts require viewport focus
- science tabs and toolbar widgets take focus
- stationary right-click restores viewport focus without picking
- stationary left-click is a selection gesture and a miss clears selection
- Host star selection intentionally disables quarter-period stepping
- Space on a focused toolbar widget can activate that widget
- toolbar route buttons are safest after science-tab interaction

## Superseded notes that do not need recovery

These had already been explicitly deleted or superseded:

- `MVP_DEMO_FINAL_FOCUS_KEYBOARD_HAZARDS.md`
- `MVP_DEMO_FINAL_STAGE_DIAGNOSIS.md`
- `MVP_DEMO_STAGE_SAFE_QUICK_CARD.md`

Other temporary decision/checkpoint notes were process chatter, not scientific source material.

## Recovery priority

Required:
1. Clone/check out `3D-test` at `035cfc1...`.
2. Restore the `docs/mvp-demo.md` 9/2 Controls correction.
3. Recreate the three final MVP closure records.
4. Leave them uncommitted if reconstructing the exact pre-demo state.

Optional presenter workspace:
5. Recreate the two V2 presenter notes.

## Scientific work already safe on GitHub

The branch already preserves:
- C4a H-R diagram
- C4b blackbody radiation
- C4c atmospheric spectroscopy
- Gaia / astrometric epoch and space motion
- coordinate and distance inspector
- SystemFrame -> ICRS orientation semantics
- habitable-zone overlays
- physical Kepler propagation
- multi-planet 3D rendering
- GL 3.3 renderer
- coordinator MVP demo shell

## Reconstruction baseline

```bash
git clone https://github.com/DanielCMBC/astro.git
cd astro
git switch 3D-test
git rev-parse HEAD
```

Expected:

`035cfc1b81965f663f3d2889cf288cdfe0308dbd`

Do not search for a later unpublished commit: the last verified local state had no later commit.
