# Explorer C4c Local Audit — Intake

**Target local commit:** `4016ae9d45f83c5d3f3e8e1b4daed0e1a8b0217a`  
**Parent:** `7687be08f0b88cf2730cdad62c552b7c494ef9d5`  
**Status:** unpushed — correct for the audit sequence.

## Send for audit

Please send either the complete C4c patch or a repository snapshot containing the local commit.

Preferred:

```bash
git format-patch -1 --stdout 4016ae9d45f83c5d3f3e8e1b4daed0e1a8b0217a > EXPLORER_C4C_LOCAL.patch
```

Upload `EXPLORER_C4C_LOCAL.patch`.

Also upload the rendered WASP-39 b atmospheric-spectroscopy panel you visually checked.

## Audit focus

The local audit will verify:

```text
1. unknown uncertainty is never converted to zero
2. published zero remains distinct from missing/NaN
3. asymmetric uncertainty survives parser -> model -> view
4. ObservableKind is structural, not renderer inference
5. percent <-> ppm conversion changes values correctly
6. incompatible/unknown observables cannot silently share one axis
7. origin identity includes source_file and no reductions are collapsed
8. parser failures are typed and structurally retained
9. stable planet identity prevents K2-18 b / K2-180 b collisions
10. band overlays remain annotation only
11. only DETECTED asserts molecular presence
12. normalization does not mutate source measurements
13. plot module does not infer detections or observable semantics
14. WASP-39 b source rows -> Spectrum -> plotted points are one-to-one
15. legend truncation remains scientifically identifiable
16. unavailable states do not imply data
17. ordinary runtime remains offline
18. named C4c CI step is wired into both Python jobs
19. archived C4b review files are included in C4c, not separately
20. C4c docs accurately describe the implemented contracts
```

## Current report assessment

The implementation report is internally coherent and addresses the two P0s identified in the C4c specification. No push should occur until the patch has been inspected and a local-audit verdict is issued.
