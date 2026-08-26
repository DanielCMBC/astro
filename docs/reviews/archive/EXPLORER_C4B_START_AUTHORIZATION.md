# Explorer C4b Start Authorization

**Repository:** `DanielCMBC/astro`  
**Branch:** `3D-test`  
**Certified remote baseline:** `7fec0eebd68e222fb0b9ac8b72a0e84a65679feb`  
**C4a CI:** `32912206841` — green  
**Decision:** **START C4b NOW.**

## C4a status

Explorer C4a is already remotely closed and certified.

Keep the two deferred C4a items deferred:

- selected-marker uncertainty bars;
- one canonical `StarRecord` per host for the HR background population.

Do not reopen them inside C4b unless they become directly necessary.

## First action in C4b

Move:

```text
EXPLORER_C4A_PUSH_APPROVAL.md
```

from the repository root into:

```text
docs/reviews/archive/
```

and let it travel with the C4b feature commit.

Do not create a standalone documentation push.

---

# C4b — Selected-host blackbody spectrum

Use the existing radiation core as the single scientific authority:

```text
physics/radiation.py
    planck_spectral_radiance()
    wien_peak_wavelength()
    stefan_boltzmann_flux()
    blackbody_curve()
```

Do not duplicate Planck's law or Wien's law in the UI.

## Required architecture

Build a provenance-aware selected-star model between the stellar record and the plot.

Conceptually:

```text
selected StarRecord
    ↓
Teff Parameter
    ↓
BlackbodySpectrum model
    ↓
physical B_lambda
analytic Wien peak
surface flux sigma T^4
normalized display curve
    ↓
plot
```

The model must retain:

```text
star name
original Teff Parameter
physical spectral radiance
normalized radiance
analytic Wien peak
Stefan-Boltzmann surface flux
model identity = IDEAL_BLACKBODY
blockers / unavailable reason
```

## Required fixes

1. Preserve the original `effective_temperature` `Parameter` rather than reducing it to a float at the scientific boundary.
2. Unknown Teff -> no fake spectrum and an explicit reason.
3. Reject `T <= 0 K` consistently in:
   - Planck law;
   - Wien law;
   - Stefan-Boltzmann flux.
4. Reject invalid wavelength domains:
   - wavelength <= 0;
   - non-finite wavelength;
   - max <= min;
   - samples < 2.
5. Make extreme Wien-tail evaluation numerically stable.
6. Keep physical radiance and normalized radiance as distinct products.
7. Never use normalized radiance for physical integration or energy/flux calculations.
8. Use the analytic Wien law for the displayed peak, not sampled `argmax`.

## Required independent physics regression

Verify:

\[
\pi \int_0^\infty B_\lambda(T)\,d\lambda
=
\sigma T^4
\]

using a broad logarithmic wavelength grid.

Do not integrate the normalized display curve.

## Required tests

At minimum:

```text
[ ] selected spectrum uses same Teff Parameter as panel / HR
[ ] unknown Teff -> unavailable
[ ] T <= 0 rejected everywhere
[ ] invalid wavelengths rejected
[ ] invalid sample count rejected
[ ] Planck units are spectral radiance units
[ ] normalized max == 1
[ ] normalization does not mutate physical radiance
[ ] normalized values never feed physical flux
[ ] Wien lambda_max*T == b
[ ] Sun-like 5772 K peak ~502 nm
[ ] hotter star shifts blue
[ ] cooler star shifts red
[ ] sample density does not move analytic peak
[ ] pi*integral(B_lambda dlambda) agrees with sigma*T^4
[ ] extreme short-wavelength tail remains finite/zero, not NaN
[ ] visible-band overlay leaves science unchanged
[ ] selection change does not mutate StarRecord
[ ] model explicitly says IDEAL_BLACKBODY
[ ] blackbody caveat always visible
[ ] ordinary runtime remains offline
[ ] renderer does not import blackbody science
```

## UI wording

Always say something equivalent to:

```text
Ideal blackbody approximation
```

and disclose that real stellar spectra contain atmosphere-dependent structure and spectral lines.

Do not call the normalized y-axis a physical flux.

## CI

Add a named step:

```text
Blackbody spectrum integration tests (Explorer C4b)
```

for Python 3.11 and 3.12 before the full suite.

No new shader should be required.

## Scope boundary

Keep out of C4b:

- atmospheric observations;
- WASP-39 b molecular features;
- C4c spectroscopy;
- gravity;
- textures;
- free-flight camera work.

## Push rhythm

Implement -> local audit -> push approval.

Do **not** push C4b before the local audit.
