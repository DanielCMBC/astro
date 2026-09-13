# Explorer C4b Final Remote Audit and C4c Specification

**Repository:** `DanielCMBC/astro`  
**Branch:** `3D-test`  
**Remote C4b HEAD:** `7687be08f0b88cf2730cdad62c552b7c494ef9d5`  
**CI run:** `34724880120`  
**Verdict:** **EXPLORER C4b CLOSED — PASS. START C4c NOW.**

## C4b remote closure

The public branch points exactly to the approved C4b SHA and C4a is its direct parent. CI is green on Python 3.11, Python 3.12, and OpenGL 3.3 core/software Mesa. The named C4b integration step, full suite, offline check, shader verification, four demos and frame assertion all passed. The rendered-frames artifact belongs to the same head SHA.

C4b's scientific contracts are therefore closed:

```text
B_lambda(T)                      stellar-surface spectral radiance
pi B_lambda                      spectral surface flux
finite-window integral           integrated surface flux over that window
sigma T^4                        total bolometric stellar-surface flux
normalized curve                 dimensionless display shape only
```

The domain guards, Wien-tail stability, finite-window terminology, surface-vs-Earth disclosure, provenance-aware selected temperature and offline behavior are all accepted.

# C4c — atmospheric spectroscopy integration

Do not rebuild spectroscopy from scratch. The repository already has:

```text
spectroscopy/models.py
spectroscopy/ipac.py
spectroscopy/molecular_evidence.py
spectroscopy/normalization.py
ui/plots/atmosphere.py
atmospheric_signatures.json
```

C4c is an integration, typing and epistemic-hardening slice.

The governing separation is:

```text
MEASUREMENT
    wavelength + value + asymmetric uncertainty + unit + origin

INTERPRETATION
    molecule / feature evidence + status + publication

VISUAL ANNOTATION
    indicative band centres / labels / styling
```

A molecular band near a measured feature must never become a detection by proximity alone.

## First action

Archive these three review files under `docs/reviews/archive/` as part of C4c:

```text
EXPLORER_C4B_LOCAL_AUDIT_COPY.md
EXPLORER_C4B_PUSH_APPROVAL.md
EXPLORER_C4B_FINAL_REMOTE_AUDIT_AND_C4C_SPEC.md
```

Do not create a standalone docs-only push.

## P0 — missing uncertainty must not become zero

The current `Spectrum.yerr_array()` converts missing error sides and non-finite errors to `0.0`. That collapses:

```text
uncertainty unknown
```

into:

```text
uncertainty exactly zero
```

which is scientifically false.

Preserve independently:

```text
known lower + known upper
known lower + unknown upper
unknown lower + known upper
both unknown
true published zero
```

Do not reshape the science object merely to satisfy Matplotlib.

Required regressions:

```text
[ ] no uncertainty -> None / unknown, not zero array
[ ] unknown upper stays unknown
[ ] unknown lower stays unknown
[ ] asymmetric errors survive parser -> model -> selected view
[ ] true zero remains distinguishable from missing
[ ] NaN error becomes unknown, never zero
```

## P0 — observable type must be explicit

The current atmosphere plot labels the y axis as:

```text
Transit depth (<unit>)
```

based on the first spectrum.

That is only valid if every displayed series is actually transit depth.

Introduce an explicit semantic type, for example:

```python
class ObservableKind(Enum):
    TRANSIT_DEPTH = ...
    ECLIPSE_DEPTH = ...
    PLANET_STAR_FLUX_RATIO = ...
    RADIUS_RATIO = ...
    EMISSION_FLUX = ...
    UNKNOWN = ...
```

Names may differ.

Spectra may share one axis only when observable kinds are compatible.

Allowed:

```text
percent transit depth
ppm transit depth
```

after real unit conversion.

Not allowed:

```text
transit depth
eclipse depth
radius ratio
emission flux
```

silently sharing one y axis.

Required regressions:

```text
[ ] transit-depth data gets transit-depth label
[ ] ppm <-> percent conversion is physical, not textual
[ ] incompatible observable kinds refuse one-axis overlay
[ ] UNKNOWN is labelled unknown, not guessed as transit depth
[ ] the first spectrum cannot dictate semantics for incompatible later series
```

## Preserve spectrum identity

One spectrum must remain one measurement origin:

```text
planet
spectrum type
facility
instrument
publication/reference
source file
```

Keep `SpectrumCollection.concatenated()` forbidden.

No averaging, stitching or silent merge in C4c.

## Formalize parser errors

`read_planet_spectra()` currently adds `collection.errors` dynamically with `setattr()`.

Make parser/load state structural, either:

```python
errors: list[str] = field(default_factory=list)
```

on `SpectrumCollection`, or a dedicated load-result type.

The selected view must distinguish:

```text
no local spectrum
```

from:

```text
a local file existed but failed strict parsing
```

Required tests:

```text
[ ] no files -> empty collection, no parse errors
[ ] malformed file -> typed parse error retained
[ ] malformed + valid -> valid data remains available and error is reported
[ ] plot/view does not use getattr fallback for scientific load state
```

## Molecular evidence — preserve the existing design

The existing evidence layer already separates:

```text
DETECTED
TENTATIVE
UPPER_LIMIT
NOT_DETECTED
DISPUTED
UNKNOWN
```

and only `DETECTED` asserts presence.

Keep that exact epistemic rule.

Required regressions:

```text
[ ] molecular overlay alone never creates evidence
[ ] legacy evidence remains UNKNOWN
[ ] TENTATIVE is never phrased as confirmed presence
[ ] NOT_DETECTED / UPPER_LIMIT remain non-presence claims
[ ] only DETECTED allows "present/detected" wording
```

## Molecular band overlays are annotation only

`atmospheric_signatures.json` contains indicative band centres such as CO2 near 4.3 micron. These are useful orientation guides, not line lists, retrievals, or detections.

Whenever overlays are shown, make the caveat visible:

```text
Indicative molecular band centres for orientation only; overlaying them is not a detection.
```

Do not allow the figure to drop that caveat.

## Units

Keep source units real.

Allowed:

```text
percent -> ppm
micron -> nm
```

through unit conversion.

Not allowed:

```text
relabel "%" as "ppm"
without changing values
```

Required tests:

```text
[ ] wavelength conversion preserves physical quantity
[ ] percent transit depth -> ppm uses correct factor
[ ] asymmetric errors convert with the signal
[ ] normalized values are visibly marked transformed
[ ] incompatible units fail explicitly
```

## Normalization remains display-only

The existing `MEAN_SUBTRACTED` and `MEDIAN_SCALED` transformations must never replace the source measurement.

Required tests:

```text
[ ] normalization leaves source Spectrum unchanged
[ ] normalization mode is visible
[ ] mean subtraction preserves uncertainty magnitudes
[ ] scaling changes uncertainty by the same factor
[ ] transformed values are never written back to source/cache
```

## Selected-planet identity

Do not select data by loose substring matching.

Use stable selected-planet identity and one explicit mapping/resolver to the spectroscopy dataset's planet key.

Keep an adversarial regression such as:

```text
K2-18 b != K2-180 b
```

## Missing-data blockers

No spectrum must mean no spectrum:

```text
no fake flat curve
no generic example substitution
no nearest-planet spectrum
```

Use typed blockers or equivalent, e.g.:

```text
NO_LOCAL_SPECTRUM
SPECTRUM_PARSE_FAILED
UNSUPPORTED_OBSERVABLE
INCOMPATIBLE_SERIES
```

## WASP-39 b acceptance case

Use WASP-39 b only if the committed local spectroscopy assets actually support it.

For one real source table, prove one-to-one preservation:

```text
valid source rows
=
Spectrum points
=
plotted measurement points
```

Preserve wavelength, value, upper/lower uncertainty, facility, instrument, publication/reference, source file, observable kind and units.

If literature-backed `MolecularEvidence` records CO2 as detected, display that evidence with its source.

If only the approximate 4.3 micron band overlay exists, say:

```text
indicative CO2 band
```

not:

```text
CO2 detected
```

Never special-case `if planet == "WASP-39 b": detected`.

## Plot semantics

Recommended output:

```text
each origin = separate series
x axis = wavelength in microns
y axis = typed observable
legend = instrument/facility/reference
asymmetric uncertainty stays honest
band overlays = optional visual annotation
molecular evidence = separate interpretation layer
```

The UI may format and draw. It may not infer `DetectionStatus`, merge origins, or turn wavelength proximity into scientific evidence.

## Offline contract

Normal spectroscopy runtime may read committed/local files only.

No HTTP, archive fallback, scrape or silent download during ordinary selection/rendering.

Any future spectroscopy sync/import tool must be an explicit separate operation.

## Minimum C4c regression set

```text
[ ] unknown uncertainty never becomes zero
[ ] true zero differs from missing uncertainty
[ ] asymmetric errors survive parser -> model -> view
[ ] bandwidth remains x uncertainty, never y signal/error

[ ] observable kind is typed
[ ] y-axis wording follows observable kind
[ ] percent/ppm conversion is physical
[ ] incompatible observable kinds cannot silently share an axis

[ ] source rows map one-to-one to plotted measurement points
[ ] instruments/publications remain separate
[ ] collection concatenation remains forbidden
[ ] parser errors are structurally retained

[ ] stable planet identity/resolver
[ ] K2-18 b cannot collide with K2-180 b
[ ] no data -> explicit unavailable state
[ ] malformed data -> explicit parse-failure state

[ ] band overlay does not create detection evidence
[ ] legacy evidence remains UNKNOWN
[ ] only DETECTED asserts presence
[ ] tentative/disputed/limit/non-detection wording remains honest
[ ] overlay caveat reaches the figure

[ ] normalization does not mutate source
[ ] normalization mode remains visible
[ ] uncertainty transforms consistently

[ ] WASP-39 b real local example is one-to-one, if available
[ ] spectroscopy runtime remains offline
[ ] UI contains no molecular-detection inference path
```

## CI

Add a named step on Python 3.11 and 3.12:

```text
Atmospheric spectroscopy integration tests (Explorer C4c)
```

Keep the existing C3/C3.5/C3.6/C4a/C4b, architecture, full-suite and offline checks.

Mesa/OpenGL must remain green.

## Docs

Create/update:

```text
docs/explorer-c4c.md
docs/roadmap-status.md
```

Explain:

```text
what Spectrum means
observable kinds
uncertainty semantics
why origins are not merged
measurement vs interpretation
band overlay vs detection
display-only normalization
offline data path
unavailable states
```

## Scope boundary

C4c includes atmospheric spectroscopy integration and epistemic hardening.

Keep out:

```text
radiative-transfer retrievals
abundance inference
line-by-line atmospheric modelling
stellar atmosphere grids
N-body / REBOUND
textures
camera polish
large classification redesign
```

## MVP consequence

Once C4c is remotely closed, the coordinator-facing science MVP boundary is reached:

```text
C4a  HR diagram
C4b  selected-host blackbody spectrum
C4c  real atmospheric spectroscopy
```

At that point, freeze feature growth briefly and do a demo/presentation pass before starting another major science subsystem.

# Immediate instruction

**START C4c NOW.**

Fix the uncertainty-zero collapse and typed-observable semantics first.

Follow:

```text
implement
-> local commit
-> local audit
-> push approval
-> push
-> remote audit
```

Do not push C4c before the local audit.
