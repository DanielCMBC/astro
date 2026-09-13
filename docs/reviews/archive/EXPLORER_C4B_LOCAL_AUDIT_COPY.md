# Explorer C4b Local Audit — Blackbody Spectrum Integration

**Repository:** `DanielCMBC/astro`  
**Branch:** `3D-test`  
**Remote baseline verified:** `7fec0eebd68e222fb0b9ac8b72a0e84a65679feb`  
**Local C4b commit:** `3740e130291331091769aaa1b52372e69ce8c69c`  
**Reported full suite:** `1083 passed, 1 skipped`  
**Reported C4b suite:** `45 tests`  
**Verdict:** **C4b is scientifically strong, but do not push yet. One terminology bug is a real blocker, and two input/semantics contracts should be pinned before the remote checkpoint.**

## What already passes

- Shared temperature validation across Planck, Wien and Stefan-Boltzmann is the correct architecture.
- Rejecting non-positive wavelengths, invalid ranges and too-small sample counts is correct.
- Treating the deep Wien tail as numerically zero beyond the float64 exponential limit is physically appropriate.
- The independent check `pi * integral(B_lambda d lambda) = sigma T^4` at 2500, 3800, 5772 and 12000 K is excellent.
- Keeping physical radiance and normalized display radiance as separate products is correct.
- Rejecting dimensionless normalized arrays in physical integration is a strong structural guard.
- Treating a bare numeric temperature override as `ASSUMED_FOR_VISUALIZATION` is defensible if the override is clearly disclosed and does not inherit the real star's measurement provenance.

## P0/P1 before push — a finite-window integral is not bolometric

The main remaining issue is the naming of `bolometric_flux()`.

If the method integrates only the sampled wavelength window, it is **not bolometric**. Bolometric means integrated over the full electromagnetic spectrum.

Rename the finite-window result to something explicit such as:

```python
integrated_window_flux()
```

or:

```python
integrated_surface_flux_over_wavelength_range()
```

If `bolometric_flux_from_radiance(...)` accepts an arbitrary finite wavelength array, rename that too.

Reserve `bolometric_surface_flux` for:

```text
sigma * T^4
```

or for a convergence-controlled integration whose API contract explicitly approximates the full spectrum.

Add tests that prove:

```text
finite display-window integration is never called bolometric
sigma*T^4 remains the total bolometric surface flux
widening the sampled window approaches sigma*T^4
a truncated cool-star window remains below the total surface flux
```

This is a scientific terminology contract, not cosmetic naming.

## Required finite-value checks

Please explicitly verify that `_require_positive_temperature` means:

```text
finite AND > 0 K
```

and not only:

```python
if T <= 0:
    ...
```

because NaN can pass that comparison and positive infinity is still greater than zero.

Pin:

```text
T = NaN  -> reject
T = +inf -> reject
T = -inf -> reject
T = 0    -> reject
T < 0    -> reject
```

Do the same for wavelength arrays and range endpoints.

If those tests already exist, report their names rather than changing working code.

## Surface radiation is not observed flux at Earth

Keep these quantities distinct in code and UI:

```text
B_lambda(T)                         stellar-surface spectral radiance
pi * B_lambda                       spectral surface flux
pi * integral_window B_lambda dl    finite-window integrated surface flux
sigma*T^4                           total bolometric surface flux
normalized curve                    dimensionless display shape
```

None of these is automatically the flux received at Earth.

Before push, make sure the UI/docs never call the current amplitude `observed flux` or `flux at Earth`, and include a disclosure that the model describes ideal blackbody radiation at the stellar surface, not an observed Earth-received stellar spectrum.

## Bare temperature override — approved with one guard

If a real record and a numeric override are both supplied:

```text
record Teff = MEASURED
+ numeric override
```

the resulting spectrum should be:

```text
Teff status = ASSUMED_FOR_VISUALIZATION
note = explicit override
original measurement/reference/uncertainty not inherited
original StarRecord unchanged
```

The current dashed/assumed presentation is the right idea.

## Integration helper grid validation

If the radiance-integration helper is part of the public reusable physics API, also validate:

```text
wavelength/radiance lengths match
wavelengths finite
wavelengths positive
wavelengths strictly increasing
radiance finite
radiance has spectral-radiance units
```

A decreasing wavelength grid must not silently produce a negative physical flux.

If the helper is private and receives only already-validated `BlackbodyCurve` output, this is non-blocking.

## Current decision

```text
selected-star Teff provenance              PASS
unknown Teff behavior                      PASS
shared temperature validation              PASS conceptually
Planck numerical stability                 PASS
wavelength-domain checks                   PASS conceptually
physical-vs-normalized separation          PASS
analytic Wien peak                         PASS
Planck / Stefan-Boltzmann identity         PASS
assumed override disclosure                PASS
archive cleanup                            PASS

finite-window "bolometric" naming          FIX BEFORE PUSH
NaN/inf guards                             VERIFY / FIX BEFORE PUSH
surface-vs-observer wording                VERIFY / FIX BEFORE PUSH
```

**Do not push `3740e130...` yet.**

Amend the local C4b commit after closing or explicitly confirming those items, then rerun:

```text
C4b suite
full suite
verify_gl.py
four demos / frame assertion
```

and send the revised C4b SHA and counts.
