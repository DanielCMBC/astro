# Explorer C4c Local Audit — Visual/Contract Review

**Repository:** `DanielCMBC/astro`  
**Branch:** `3D-test`  
**Remote baseline independently verified:** `7687be08f0b88cf2730cdad62c552b7c494ef9d5`  
**Local C4c commit reported:** `4016ae9d45f83c5d3f3e8e1b4daed0e1a8b0217a`  
**Status:** local / unpushed  
**Verdict:** **Strong implementation evidence, but do not push yet. One visible C4c presentation/epistemic issue should be fixed, and the actual local patch still needs source-level inspection before push approval.**

## 1. Remote baseline — PASS

The public `3D-test` branch is still at the closed C4b SHA:

```text
7687be08f0b88cf2730cdad62c552b7c494ef9d5
```

so the reported C4c commit remains local and amendable.

## 2. P0 uncertainty semantics — design PASS, source inspection still required

The reported model now distinguishes:

```text
None   = uncertainty column absent
NaN    = uncertainty unavailable for this point/side
0.0    = a published zero
```

and exposes independent plus/minus knowledge.

This is the correct scientific contract.

The committed real corpus apparently does not exercise the missing-error path, so hand-written IPAC fixtures are the right way to pin the behavior.

Because no C4c patch was attached to this audit turn, I cannot yet verify the actual implementation of:

```text
yerr_array()
error_plus_known
error_minus_known
uncertainty_complete
has_unknown_uncertainty
```

or confirm that no later plotting adapter silently converts NaN/None back to zero.

That source check remains required before push approval.

## 3. Typed observable semantics — design PASS, source inspection still required

The reported `ObservableKind` model is correct in principle:

```text
TRANSIT_DEPTH
ECLIPSE_DEPTH
PLANET_STAR_FLUX_RATIO
RADIUS_RATIO
EMISSION_FLUX
UNKNOWN
```

The conservative rule that two `UNKNOWN` observables do not automatically share an axis is especially good.

The WASP-39 b render visibly supports the intended result:

```text
title: transit depth
y axis: Transit depth (%)
x axis: Wavelength (micron)
```

No string-level relabeling problem is visible in the output.

Source inspection is still needed for `COLUMN_OBSERVABLES`, compatibility checks, and real percent↔ppm conversion.

## 4. WASP-39 b one-to-one integration — output PASS

The rendered figure reports:

```text
WASP-39 b
27 measurements
2148 plotted points
```

with measurements visibly kept as separate series.

The stated MIRI regression:

```text
31 source rows
28 finite wavelength+depth rows
28 plotted points
```

is exactly the right one-to-one acceptance test.

## 5. Measurement provenance / reductions — PASS with one terminology note

Adding `source_file` to the dataset key is reasonable for the current committed offline corpus because one publication/instrument pair may ship multiple distinct reductions.

That correctly prevents:

```text
27 files -> 19 apparent datasets
```

from collapsing scientifically distinct local reductions.

Longer term, `source_file` is a local dataset identifier rather than a fundamental publication-level "origin". A future stable field such as:

```text
dataset_id
reduction_id
measurement_id
```

would be semantically stronger if the data are ever renamed or imported from another layout.

This is **not a C4c blocker**.

## 6. Molecular evidence separation — visual PASS

The figure correctly labels molecular lines as:

```text
H2O indicative band
CH4 indicative band
CO2 indicative band
CO indicative band
Na indicative band
K indicative band
```

rather than as detections.

That is exactly the required measurement / interpretation / annotation separation.

The evidence model should remain the only path allowed to assert molecular presence.

## 7. Legend truncation — functional PASS, layout needs one fix

The previous behavior of removing the legend entirely above eight series was scientifically poor.

The new:

```text
first 8 series
+ "... and 19 more measurements; see the panel"
```

is much better and keeps the datasets identifiable.

However, in the supplied WASP-39 b render the combined legend occupies a large central region of the science plot, approximately across the 3–6 micron area, obscuring part of the measured spectrum.

For a coordinator-facing MVP, the legend should not cover one of the most scientifically interesting wavelength regions.

Recommended options:

```text
move measurement legend outside the axes
keep only a compact origin summary in the plot
put the complete measurement list in the side panel
split measurement and molecular-band legends
```

Do not solve this by silently dropping provenance.

## 8. P1 before push — the two epistemic caveats are practically unreadable

This is the one visible issue I consider worth fixing before C4c is pushed.

At the bottom of the WASP-39 b plot the disclosures:

```text
Indicative molecular band centres for orientation only; overlaying them is not a detection.
Each series is one instrument, one publication, one file. Measurements are never merged, averaged or stitched.
```

are technically present, but they are rendered in extremely pale gray very close to the lower boundary and are difficult to read.

These are not decorative footnotes. They are the safeguards that prevent the visualization from overstating molecular detections or implying that heterogeneous measurements were merged.

### Required presentation fix

Make both disclosures plainly legible, for example:

```text
darker text
small opaque/translucent annotation box
more vertical padding
separate lines/positions
or move them to the panel immediately beside the plot
```

If the caveat is intentionally part of the figure contract, "present but effectively invisible" is not enough.

Add a visual/artist-object regression that at least pins:

```text
text exists
text is not clipped
alpha/color is above a defined readability threshold
```

A full pixel-perfect test is not necessary.

## 9. Unavailable states — PASS with one small wording cleanup

The two unavailable states are much clearer now:

```text
NO LOCAL DATA
```

is visibly different from:

```text
LOCAL FILE EXISTS BUT STRICT PARSE FAILED
```

Ticks are removed and the explanatory text is wrapped.

One minor wording issue remains in both empty panels:

```text
Each series is one instrument, one publication, one file...
```

There are no series in these states.

Prefer either:

```text
When present, each series represents one instrument, one publication and one file.
```

or suppress that footer in unavailable views.

This is minor, but since the C4c commit will likely be amended for the caveat readability fix, clean it at the same time.

## 10. Unknown-uncertainty glyphs — cannot be visually audited from the supplied real-data render

The committed real corpus has no null `PL_TRANDEPERR1/2` rows according to the survey, so the WASP-39 b screenshot cannot demonstrate:

```text
hollow square = uncertainty incomplete/unpublished
filled circle + capped bar = complete uncertainty
```

That is fine.

The fixture-based regression is therefore essential.

For partial one-sided uncertainty, preserving the known side in the model is mandatory. The UI may conservatively avoid drawing a misleading symmetric bar, but the panel/legend should not imply "no uncertainty published" if one side is actually known.

This should be checked in the source patch.

## 11. Offline and architecture claims — plausible, not source-verified here

The reported structural scans and socket-monkeypatch tests are the correct tests:

```text
plot does not import detection inference
plot does not reimplement unit conversion
selected/render path opens no socket
spectroscopy package imports no network client
```

But these are source-level claims. They cannot be certified from screenshots or the regression table alone.

## 12. Review-file handling

Because C4c now needs a small amendment for the visible caveat/layout issue, archive:

```text
EXPLORER_C4C_LOCAL_AUDIT_INTAKE.md
EXPLORER_C4C_LOCAL_AUDIT_VISUAL.md
```

under:

```text
docs/reviews/archive/
```

inside the amended C4c commit.

That is preferable to carrying C4c's own audit trail into C4d.

## 13. Source patch still required for final local approval

The actual `4016ae9d...` patch was not attached in this audit turn.

Before I issue **push approval**, send the revised local patch after the visual amendment:

```bash
git format-patch -1 --stdout <REVISED_C4C_SHA> > EXPLORER_C4C_LOCAL.patch
```

Then upload `EXPLORER_C4C_LOCAL.patch`.

The source-level audit will inspect:

```text
models.py uncertainty semantics
observable.py / ObservableKind
ipac.py column mapping and unit conversion
PlanetKey identity resolution
SpectrumCollection failure typing
normalization immutability
molecular evidence separation
plot architecture
WASP-39 b one-to-one path
CI wiring
offline guards
docs
```

## Current decision

```text
uncertainty model design                PASS conceptually
typed observable design                 PASS conceptually
WASP-39 output semantics                PASS
one-to-one measurement display          PASS
origin separation                       PASS
band overlay vs detection               PASS
legend truncation logic                 PASS
unavailable states                      PASS

caveat readability / plot obstruction   FIX BEFORE PUSH
empty-state footer wording              CLEAN UP WITH AMEND
actual local source patch inspection     REQUIRED BEFORE PUSH APPROVAL
```

**Do not push C4c yet.**
