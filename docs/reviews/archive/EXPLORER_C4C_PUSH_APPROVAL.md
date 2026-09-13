# Explorer C4c — Final Source Audit and Push Approval

**Repository:** `DanielCMBC/astro`  
**Target branch:** `3D-test`  
**Closed C4b baseline:** `7687be08f0b88cf2730cdad62c552b7c494ef9d5`  
**Audited C4c commit:** `d291ec363376ef78d183d5661699f86c04436a21`  
**Temporary audit branch:** `audit/c4c-d291ec3`  
**Temporary-branch CI run:** `34765516680`  
**Verdict:** **PASS — APPROVED TO PUSH TO `3D-test` AS A NORMAL FAST-FORWARD**

## Remote state

GitHub compare reports the C4c commit is exactly one commit ahead of C4b and zero commits behind. The merge base is the closed C4b SHA. The temporary audit branch points exactly to the audited SHA, while `3D-test` still points to C4b.

## Remote CI on the exact audited SHA

Run `34765516680` is green on:

- Tests (Python 3.11)
- Tests (Python 3.12)
- OpenGL 3.3 core (software Mesa)

The named `Atmospheric spectroscopy integration tests (Explorer C4c)` step passed on both Python versions, along with the architecture tests, C3/C3.5/C3.6/C4a/C4b, full suite and offline check. Mesa verification, shaders, demos and frame assertions also passed. The rendered-frames artifact belongs to the exact C4c SHA.

## Scientific audit

### Unknown uncertainty is not zero — PASS

The implementation preserves:

```text
None   no uncertainty column
NaN    no value published for that point/side
0.0    a published zero
```

Independent upper/lower masks feed `uncertainty_complete`, `uncertainty_partial` and `uncertainty_absent`. `yerr_array()` preserves NaN rather than flattening it to zero.

### One-sided uncertainty — PASS

Complete uncertainty draws as a filled circle with capped bars. One-sided uncertainty draws as a diamond with a bar only on the published side. Missing uncertainty draws as a hollow square with no y bar. The unknown side is never mirrored.

### Observable semantics — PASS

`ObservableKind` is structural and includes transit depth, eclipse depth, planet/star flux ratio, radius ratio, emission flux and unknown. Only the same known kind may share a y axis. Two unknown kinds are conservatively refused.

### Units — PASS

Unit conversion changes values physically; it does not relabel strings. Percent/ppm and wavelength conversions are pinned by tests. Incompatible units fail into `UNSUPPORTED_OBSERVABLE`.

### IPAC mapping — PASS

The strict reader still uses named columns:

```text
CENTRALWAVELNG   wavelength
BANDWIDTH        x uncertainty / band width
PL_TRANDEP       y measurement
PL_TRANDEPERR1/2 asymmetric y uncertainty
```

Null uncertainty remains NaN.

### Origins and reductions — PASS

`source_file` is now part of `origin_key`, so separate reductions remain separate. WASP-39 b's 27 committed files remain 27 origins instead of collapsing to 19 publication/instrument pairs. Concatenation remains forbidden.

### Parse state — PASS

`SpectrumCollection.errors` is now a typed field of `SpectrumParseFailure`. No-data and parse-failed states remain distinct, and a malformed file does not erase valid measurements beside it.

### Planet identity — PASS

`PlanetKey` centralizes filename matching and prevents the K2-18 b / K2-180 b prefix collision.

### Measurement / interpretation / annotation — PASS

Measurements are `Spectrum` objects. Molecular evidence is `MolecularEvidence` / `DetectionStatus`. Molecular band guides remain annotation only. The plot contains no detection-inference path, and guides are labelled as indicative bands rather than detections.

### Caveat visibility — PASS

The two epistemic disclosures are now dark text on an opaque light card with axis space reserved below the data. Tests pin contrast, opacity, clipping and placement below the lowest measurement.

### Legend handling — PASS

The legend is outside the science axes. Only a bounded number of measurement entries are shown, with the remainder counted. Duplicate short labels are numbered so reductions do not visually collapse.

### Normalization — PASS

Normalization stays display-only, preserves source data, transforms uncertainty consistently and never writes back to source files.

### WASP-39 b acceptance — PASS

For the chosen MIRI table:

```text
31 source rows
28 finite wavelength+depth rows
28 Spectrum points
28 plotted points
```

Across the full local WASP-39 b set, all 27 source files remain separate measurements/origins.

### Offline contract — PASS

The C4c regression forbids `socket.socket` and `socket.create_connection` during local read -> model -> draw. The spectroscopy package is also scanned for ordinary network clients.

## Non-blocking follow-ups

1. `docs/explorer-c4c.md` says a parse failure beside valid data is named on the figure. In the current implementation it is preserved in the model and reported in the panel; the spectrum figure only shows the parse reason when the model is wholly unavailable. During MVP polish, either correct that sentence or add a compact plot warning.

2. `_column_unit()` still falls back to schema units when a required-column unit is missing or unparseable. This predates C4c and the bundled corpus is clean. A later hardening pass can make that fallback explicitly provenance-bearing or fail strict parsing.

Neither item blocks the coordinator MVP.

## Final decision

**C4c is approved to push exactly as `d291ec363376ef78d183d5661699f86c04436a21`. Do not amend it.**

Recommended:

```bash
git fetch origin
git rev-parse origin/3D-test
git merge-base --is-ancestor origin/3D-test d291ec363376ef78d183d5661699f86c04436a21
git push origin d291ec363376ef78d183d5661699f86c04436a21:3D-test
```

Expected pre-push `origin/3D-test`:

```text
7687be08f0b88cf2730cdad62c552b7c494ef9d5
```

No force push.

Keep `audit/c4c-d291ec3` until `3D-test` is remotely verified at the same SHA and its new CI run is green. Then delete the audit branch:

```bash
git push origin --delete audit/c4c-d291ec3
```

After C4c closes remotely, move into the coordinator-facing MVP freeze/demo pass rather than starting another major science subsystem.
