# Coordinator Demo Recovery Checklist

## Current verified anchor

- Remote branch: `3D-test`
- Expected HEAD: `035cfc1b81965f663f3d2889cf288cdfe0308dbd`
- Scientific MVP code: already preserved on GitHub
- No known later local commit existed before the disk failure

## Already recovered from conversation history

- `MVP_FREEZE_035CFC1_PUSH_APPROVAL.md`
- `MVP_FINAL_REMOTE_CLOSURE_DELETE_AUDIT_BRANCH.md`
- `MVP_REMOTE_CLOSURE_CONFIRMED.md`
- `MVP_DEMO_STAGE_SAFE_QUICK_CARD_V2.md`
- `MVP_DEMO_FINAL_FOCUS_KEYBOARD_HAZARDS_V2.md`

## Still to restore for exact pre-loss local state

- `docs/mvp-demo.md` local correction:
  - exactly 9 insertions, 2 deletions
  - modified but unstaged
  - focus/selection wording only
  - no runtime/science code change

This is useful for exact state restoration, but it is not required for the application to run.

## Fresh-machine Git recovery

From PowerShell:

```powershell
git clone https://github.com/DanielCMBC/astro.git
cd astro
git switch 3D-test
git rev-parse HEAD
```

Expected:

```text
035cfc1b81965f663f3d2889cf288cdfe0308dbd
```

Then:

```powershell
git status --short
```

A fresh clone should initially be clean.

## Python environment

Create an isolated environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[render]"
```

This is environment setup only; it is not research-code modification.

## MVP validation

At minimum:

```powershell
python -m pytest tests/regression/test_mvp_demo.py -q
```

If the OpenGL environment is available, also run:

```powershell
python scripts/verify_gl.py
```

## Safe launch

From repository root:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m astro_explorer.ui.demo_shell
```

Do not use:

```powershell
python -m astro_explorer.app.main
```

That is the old 2D path.

Optional targeted launch:

```powershell
python -m astro_explorer.ui.demo_shell --stop 3
```

## Two live-window checks before recording

1. Stationary right-click inside the 3D viewport:
   - restores viewport keyboard focus
   - must not change selection
   - must not move camera
   - must not advance time

2. Click a science tab:
   - viewport shortcuts should stop responding
   - stationary right-click the viewport
   - Space / Left / Right / 1-4 should work again, subject to selection semantics

Never left-click merely to restore focus; left-click is a pick gesture and a miss can clear selection.

## Demo route

1. Kepler-11
   - six planets
   - selection
   - orbit/pan/zoom
   - habitable zone off/on

2. HD 80606 b
   - eccentricity about 0.93
   - Play briefly
   - +1/4 P
   - periapsis vs apoapsis behavior
   - provenance/orientation

3. H-R diagram / Host blackbody
   - shared stellar record
   - blackbody is a physical model, not a measured atmosphere

4. WASP-39 b
   - real atmospheric spectra
   - separate reductions stay separate
   - Evidence tab is separate from measurement curves and band guides

5. TRAPPIST-1 e
   - fallback route / final stop if desired

## Stage-safe focus rule

After using toolbar controls or science tabs:

- use toolbar controls directly, or
- stationary right-click once in the 3D viewport before using keyboard shortcuts.

## Backup material

Before meeting the coordinator, capture:

1. Kepler-11 screenshot
2. HD 80606 b near periapsis with provenance/orientation visible
3. H-R diagram or Host blackbody
4. WASP-39 b Atmospheric spectrum, preferably in the larger window
5. one short clean screen recording of the route

## Do not do before coordinator feedback

- no new science subsystem
- no N-body work
- no texture work
- no refactor
- no science/runtime changes unless a reproducible correctness or demo-blocking defect appears
- no history rewrite

## Post-demo only

After the coordinator demo, the documentation cleanup can happen:

- move the three closure records into `docs/reviews/archive/`
- stage those records plus corrected `docs/mvp-demo.md`
- inspect staged diff
- commit documentation only

Do not use `git add -A`.
