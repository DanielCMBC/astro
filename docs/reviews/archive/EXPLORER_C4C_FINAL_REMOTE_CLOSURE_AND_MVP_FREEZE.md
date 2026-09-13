# Explorer C4c — Final Remote Closure + MVP Freeze Handoff

**Repository:** `DanielCMBC/astro`  
**Branch:** `3D-test`  
**Final C4c SHA:** `d291ec363376ef78d183d5661699f86c04436a21`  
**Remote CI run:** `34767699034`  
**Status:** **C4c CLOSED — PASS**

## Remote verification

Independent GitHub verification confirms:

```text
3D-test HEAD
d291ec363376ef78d183d5661699f86c04436a21
```

The commit's parent is the closed C4b SHA:

```text
7687be08f0b88cf2730cdad62c552b7c494ef9d5
```

CI run `34767699034` is completed with conclusion `success` on the exact `3D-test` head.

All three jobs passed:

```text
Tests (Python 3.11)             PASS
Tests (Python 3.12)             PASS
OpenGL 3.3 core (software Mesa) PASS
```

Both Python jobs passed:

```text
Atmospheric spectroscopy integration tests (Explorer C4c)
Full test suite
Offline check
```

The Mesa job passed context creation, shader compilation, renderer/navigation/overlay tests, demos, frame checks and artifact upload.

The `rendered-frames` artifact:

```text
artifact id   10320542938
size          378617 bytes
head branch   3D-test
head SHA      d291ec363376ef78d183d5661699f86c04436a21
expired       false
digest        sha256:5d2f18c669af9f0cbc00dd9dba81ee743d14e0fd39d441562864cc956477d921
```

No `audit/*` branches remain.

## Cleanup of local untracked audit transport files

These are transport/scratch artifacts and should not be committed:

```text
C4C_ATTACHMENT_CHECK.md
C4C_AUDIT_TRANSFER_OPTIONS.md
C4C_AUDIT_TRANSFER_REQUIRED.md
EXPLORER_C4C_REVISED_AUDIT_INTAKE_STATUS.md
EXPLORER_C4C_LOCAL.patch
EXPLORER_C4C_AUDIT_BUNDLE.zip
EXPLORER_C4C_RENDER_WASP39B.png
EXPLORER_C4C_RENDER_UNAVAILABLE.png
```

Delete them locally.

Keep:

```text
EXPLORER_C4C_PUSH_APPROVAL.md
```

for archival under `docs/reviews/archive/` in the next normal MVP/demo commit, together with this final remote-closure note if desired. Do not rewrite C4c history merely to archive audit paperwork.

## Deferred C4c follow-ups

Non-blocking, suitable for the MVP polish pass:

1. **Mixed parse-failure wording**
   - documentation currently says a parse failure is named on the figure;
   - when valid spectra also exist, it is actually retained in the model and shown in the information/provenance panel;
   - either correct the documentation or add a compact plot warning.

2. **IPAC unit fallback**
   - `_column_unit()` falls back to schema units when a unit header is absent/unparseable;
   - later make that rule explicit/provenance-bearing or fail strict parsing;
   - do not turn this into another science subsystem before the coordinator demo.

# Next milestone: Coordinator MVP Freeze / Demo Pass

Do not start C4d, N-body gravity, texture work or another major science subsystem.

The goal now is not more scientific breadth. It is to make the already-built science easy to demonstrate in one reliable 3D workflow.

## Coordinator-facing MVP acceptance

The demo should provide one reliable launch path and let the presenter move through:

```text
3D exoplanet system
-> selection and physical time
-> eccentric orbital behavior
-> provenance / unknown-vs-derived information
-> habitable-zone and orientation guides
-> coordinate / distance inspector
-> H-R diagram
-> host-star blackbody view
-> real atmospheric spectroscopy
```

The 3D application should be the coordinator-facing shell. The scientific plots should feel like views of the selected 3D entity rather than a separate legacy application.

## Recommended showcase systems

```text
HD 80606 b
    very eccentric orbit; best "why 3D + physical time matters" example

Kepler-11 or TRAPPIST-1
    multi-planet system and system-scale navigation

WASP-39 b
    real atmospheric spectroscopy and measurement/evidence distinction
```

A fourth fallback system can be kept for demo resilience.

## Suggested 7–10 minute route

1. Launch the application offline.
2. Enter a multi-planet system and show selection/navigation.
3. Switch to HD 80606 b.
4. Advance physical time and show rapid periapsis motion versus slow apoapsis motion.
5. Show orientation/HZ/provenance/coordinate information.
6. Open the selected host's H-R and blackbody views.
7. Switch to WASP-39 b.
8. Open atmospheric spectroscopy.
9. Point out that molecular band guides are annotations, not automatic detections.
10. Finish with the research roadmap rather than another live feature.

## MVP freeze rule

During this pass, accept only changes that improve:

```text
launch reliability
3D-to-science-view integration
selection transitions
readability
demo navigation
provenance explanation
documentation
packaging
smoke-test reliability
```

Reject feature requests that introduce a new scientific subsystem unless they fix a demo-blocking correctness issue.

## Milestone decision

C4c is now remotely closed.

The next commit series should be named around:

```text
MVP freeze / coordinator demo
```

rather than `C4d`.
