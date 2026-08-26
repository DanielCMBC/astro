# Explorer C4b: the selected host's blackbody spectrum

C4a put a model between the stellar physics and the HR diagram. C4b does the
same for the Planck curve — and on the way it found the radiation core
accepting inputs that have no physical meaning and returning numbers that
look entirely ordinary.

## The one that matters

```python
>>> stefan_boltzmann_flux(-100 * u.K)
<Quantity 5.67037442 W / m2>
```

A negative temperature returned a **positive** flux. The fourth power is
even, so `σT⁴` cannot tell the sign, and nothing in the answer says the star
cannot exist. Planck's law and Wien's law both rejected such a temperature
already — which meant the module held two different answers to "is this a
temperature".

Two more of the same shape:

* a wavelength grid starting at zero produced `inf` radiance, because
  `B_λ` divides by `λ⁵`. It propagated as a non-finite value rather than as
  an error;
* `max <= min` and a single sample were accepted and produced a "curve" that
  cannot be integrated or plotted; `samples=0` failed deep inside numpy with
  a message about `fmax`.

`_require_positive_temperature` is now the one temperature check the three
laws share, and `blackbody_curve` validates its whole domain before
evaluating anything.

### Positive means finite *and* greater than zero

`if T <= 0` is not enough and cannot be made enough. NaN compares false
against every operator, so it walks straight through and the whole spectrum
comes back NaN; `+inf` is greater than zero and gives `σT⁴ = inf`. The guard
is `np.isfinite(T) and T > 0`, applied to the temperature, to every
wavelength and to both range endpoints:

```text
T = NaN   reject      λ = NaN   reject
T = +inf  reject      λ = +inf  reject
T = -inf  reject      λ = 0     reject
T = 0     reject      λ < 0     reject
T < 0     reject
```

`Parameter` refuses to hold a non-finite measurement in the first place — it
stores `None` and reports `is_known` False — so a NaN catalogue row reaches
`blackbody_spectrum()` as an absent temperature and is blocked as one. The
finite check inside the model is the second line of defence, for a caller
that builds a `Parameter` some other way.

## The independent regression

The check the slice turns on, because it exercises Planck's law, its units
and the steradian bookkeeping at once:

```
π ∫₀^∞ B_λ(T) dλ  =  σT⁴
```

Two routes that share no code — a numerical integral on a broad logarithmic
grid, and a constant times the fourth power. They agree to about 1 part in
10⁸ at 2500 K, 3800 K, 5772 K and 12000 K.

## Physical and displayed are different products

`BlackbodySpectrum` keeps four quantities apart on purpose:

| product | what it is |
|---|---|
| `radiance` | physical `B_λ(T)` in W m⁻³ sr⁻¹ — integrable, quotable |
| `normalized` | the same curve over its own peak, dimensionless, for drawing |
| `peak_wavelength` | Wien's law `λ_max = b/T`, **analytic** |
| `surface_flux` | `σT⁴`, the **total bolometric** surface flux — not the flux at Earth |

The normalised curve has the physical curve's shape and none of its meaning.
Integrating it would return a number that looks like a flux and actually
depends on the plot's y-scaling, so
`integrated_flux_from_radiance()` **refuses a dimensionless array**. The
mistake is impossible rather than merely discouraged.

### Integrated is not bolometric

*Bolometric* means integrated over the **whole** electromagnetic spectrum.
Only `σT⁴` is that, so only `σT⁴` is named for it. Everything computed from a
finite wavelength grid is named for its window instead:

```text
B_λ(T)                          stellar-surface spectral radiance
π · B_λ                         spectral surface flux
π ∫_window B_λ dλ              finite-window integrated surface flux
σT⁴                            total bolometric surface flux
normalized                     dimensionless display shape
```

`BlackbodySpectrum.integrated_window_flux()` and
`radiation.integrated_flux_from_radiance()` carry those names for that
reason — they were `bolometric_flux()` and `bolometric_flux_from_radiance()`,
and both returned the integral of whatever grid they were handed. Widen the
window and the number converges on `σT⁴`; leave it at 100–3000 nm and a
2500 K star is missing about a sixth of its energy in the infrared, while a
visible-only window is missing over 95% of it.

None of these five is the flux received at Earth. That needs the star's
radius, its distance and the interstellar extinction along the line of
sight, and none of them is in this model — the `IDEAL_BLACKBODY` caveat
drawn on the figure says so in both branches.

### The grid is validated, not trusted

`integrated_flux_from_radiance()` is a public, reusable entry point, so it
checks matching lengths, at least two samples, positive finite wavelengths,
a **strictly increasing** grid and finite radiance. A decreasing grid would
otherwise integrate backwards and return a negative flux for a star that is
radiating perfectly normally.

### The peak is analytic, not sampled

A coarse grid moves an `argmax` and does not move Wien's law. The displayed
peak comes from `b/T`, so it is a property of the physics rather than of the
plot's resolution — `test_the_displayed_peak_does_not_move_with_sample_density`
holds it fixed across 12 to 4000 samples while the sampled argmax wanders by
tens of nanometres.

For the Sun, 5772 K gives 502 nm — green, and inside the visible band.

## The temperature survives the boundary

`draw_blackbody` used to take
`record.host.effective_temperature.value_in(u.K)` and have nothing left to
say about it. A temperature *assumed for visualisation* drew exactly the
same curve as one measured to three significant figures, and the title
reported both as a bare `T_eff = 5565 K`.

The model now holds the star's own `Parameter` — the same object the info
panel shows and `hr_placement` puts on the HR diagram, so all three views
cannot disagree about what the star's temperature is. An assumed temperature
draws a **dashed, unfilled** curve and says so in the title, the same
distinction the C2 orientation overlay and the C4a marker make.

A bare float handed to the plot is wrapped as `ASSUMED_FOR_VISUALIZATION`
rather than passed through as though it were a measurement — because that is
what a loose number arriving at a figure is.

## Unavailable is a result

```
unknown Teff   → no curve, TEFF_NOT_PUBLISHED
T ≤ 0          → no curve, TEFF_NOT_POSITIVE
```

Both produce a `BlackbodySpectrum` object carrying the reason, which the
figure annotates. An empty panel reads as a broken selection; a stated
reason reads as missing data.

## It always says what it is

An ideal blackbody is a model of a stellar *continuum*. A real spectrum has
absorption lines, molecular bands in cool stars, and structure that depends
on the atmosphere's composition and gravity.

`SpectrumModel.IDEAL_BLACKBODY` travels on the object, and its caveat is
reachable from every consumer — including the unavailable branch, so a
figure cannot drop the sentence by taking the other path. The y-axis is
labelled *"Relative spectral radiance (normalised to peak = 1)"* and the
word "flux" appears nowhere on it.

## Where it lives

| module | role |
|---|---|
| `physics/radiation.py` | Planck, Wien, Stefan-Boltzmann, the domain guards, `integrated_flux_from_radiance` |
| `physics/blackbody_spectrum.py` | `BlackbodySpectrum` — the provenance-aware selected-star model |
| `ui/plots/blackbody.py` | draws the spectrum; owns no science |
| `tests/regression/test_explorer_c4b.py` | the slice's specification |

## What comes after

C4c reconnects the corrected IPAC spectroscopy to the selected planet,
keeping measurement, interpretation and annotation in three separate layers.
A molecule label must never become a detected molecule because a wavelength
falls near a known band.
