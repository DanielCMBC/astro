# Explorer C4c: the selected planet's atmospheric spectroscopy

C4a put a model between the stellar physics and the HR diagram; C4b did the
same for the Planck curve. C4c does it for the one panel that shows a real
**measurement** rather than a computed curve — and the spectroscopy layer
already existed, so this slice is integration, typing and epistemic
hardening rather than new science.

Four decisions the figure was making, and no longer may.

## P0: an unknown uncertainty is not a zero uncertainty

`Spectrum.yerr_array()` ended like this:

```python
np.where(np.isfinite(minus), minus, 0.0)
```

which turns three different things into one number:

| source state | what it means | what it used to draw |
|---|---|---|
| no error column at all | nobody published a precision | `±0` |
| `null` in one row | no value for that point and side | `±0` |
| a published `0.0` | the authors' claim | `±0` |

The first two are the *absence* of a claim and the third is a claim.
Drawing them identically asserts the claim for all three, and a reader has
no way back.

Nothing is flattened now:

```text
None   the source published no such column
NaN    that point has no published value on that side
0.0    a published zero
```

`Spectrum.error_plus_known`, `error_minus_known`, `uncertainty_complete`,
`uncertainty_partial`, `uncertainty_absent` and `has_unknown_uncertainty`
expose the difference, and the figure draws **three** marks for it:

| state | mark | legend |
|---|---|---|
| both sides published (`±0` included) | filled circle, capped bar | the series |
| exactly one side published | diamond, uncapped bar on **that side only** | *"uncertainty published on one side only"* |
| neither side published | hollow square, no bar | *"uncertainty not published"* |

The middle row matters as much as the other two. A point whose lower error
is published and whose upper one is not has a real measured uncertainty:
calling it *"uncertainty not published"* discards it, and mirroring the
known side onto the unknown one invents a symmetry the authors did not
publish. `points_partial_uncertainty` and `points_missing_uncertainty` are
counted apart on the model for the same reason. A published `±0` stays a
filled circle whose bar happens to have zero length — visibly a claim.

The committed NASA corpus has no missing errors today (57 179 rows, zero
nulls in `PL_TRANDEPERR1/2`), so this is a contract held closed by
synthetic tables rather than a bug currently firing. That is the point:
the first table that does have a null must not silently become a table of
perfectly precise measurements.

## P0: the observable is typed

The old y-axis label:

```python
axes.set_ylabel("Transit depth ({0})".format(first.value.unit.to_string()))
```

Two guesses dressed as facts. The words were a literal, so a table of
anything else was still labelled a transit depth; and the unit came from
whichever spectrum happened to be **first**, so the first series decided
the wording for every later one.

Transit depth, eclipse depth, planet/star flux ratio and radius ratio are
all dimensionless and all plotted against wavelength. Nothing in the arrays
distinguishes them, and for a transiting planet the first and the last
differ by a square. So the type travels with the data:

```python
class ObservableKind(Enum):
    TRANSIT_DEPTH
    ECLIPSE_DEPTH
    PLANET_STAR_FLUX_RATIO
    RADIUS_RATIO
    EMISSION_FLUX
    UNKNOWN
```

The reader assigns it — `PL_TRANDEP` is a transit depth because the NASA
column is defined as one (`COLUMN_OBSERVABLES`) — the model derives the
axis wording from it, and the plot prints what it is given.

Two series may share one axis only when
`ObservableKind.compatible_with()` says so: the **same known kind**. Two
spectra whose observable was never recorded are not known to agree either,
so they are refused too. `UNKNOWN` is labelled *"Unrecorded observable
quantity"*, never guessed into the common case.

### Units are converted, never relabelled

Percent and ppm are two spellings of the same dimensionless quantity, so a
percent series and a ppm series of the same observable *may* share an axis
— after a real conversion. 2.1 % is 21 000 ppm; rewriting the label without
touching the numbers moves the curve four decades and it looks entirely
plausible in both places.

`Spectrum.to_unit()` multiplies, and the uncertainties convert with the
signal so the fractional error is invariant. An absent uncertainty stays
absent across the conversion instead of becoming a zero array. A unit that
is not the same physical quantity raises rather than being renamed, and the
model turns that into the `UNSUPPORTED_OBSERVABLE` blocker.

## Measurement, interpretation, annotation

The separation the whole slice is really about:

```text
MEASUREMENT     wavelength + value + asymmetric uncertainty + unit
                + origin (planet, type, facility, instrument,
                  publication, source file)

INTERPRETATION  MolecularEvidence: a published statement about one
                molecule, with a DetectionStatus and its source

ANNOTATION      indicative band centres drawn as vertical guides
```

A band centre near a measured feature is a coincidence of the x axis. It is
not evidence, it cannot become evidence by being drawn, and only a
`DetectionStatus.DETECTED` may be phrased as presence — `TENTATIVE`,
`UPPER_LIMIT`, `NOT_DETECTED`, `DISPUTED` and `UNKNOWN` all stay
non-presence claims, and a legacy `pl_name, molecule, ref_url` row carries
no status so it stays `UNKNOWN`.

The overlays are labelled *"CO2 indicative band"*, never *"CO2"*, and the
caveat is on the model so a figure cannot render guides without it:

> Indicative molecular band centres for orientation only; overlaying them
> is not a detection.

`ui/plots/atmosphere.py` is scanned by a test for `DetectionStatus`,
`MolecularEvidence`, `detected_molecules` and `asserts_presence`. It
contains none of them: it formats and it draws.

## The legend, and what it may leave out

With 27 origins the old figure drew **no legend at all** past its cap of
eight, which leaves the series visibly distinct and completely anonymous.
It now names the first eight and adds *"… and 19 more measurements; see the
panel"*; the band and uncertainty entries always survive the truncation,
because a guide line of unexplained colour is worse than no guide.

Three further layout rules, because a legend that covers the science is
also a legend that failed:

* it sits **outside the axes**. A `loc="best"` legend of 27 entries lands in
  the middle of the plot, and on WASP-39 b that is the 3–6 micron region the
  figure exists to show;
* entries use `Spectrum.legend_label` — publication and instrument, with the
  instrument reduced to its acronym and whatever qualifies it
  (`Mid-Infrared Instrument (MIRI) - LRS` → `MIRI - LRS`). The facility is
  dropped from the *legend*, not from the record: it stays on
  `Spectrum.label`, in `describe()` and in the panel;
* `PlanetSpectra.legend_labels()` numbers repeats. One paper often ships
  several reductions with the same instrument, and three identical entries
  reading "Powell et al. 2024 (MIRI - LRS)" would put back exactly the
  collapse that adding `source_file` to `origin_key` prevents. They read
  `[1 of 3]`, `[2 of 3]`, `[3 of 3]`, and the panel names the file.

## The caveats are typeset to be read

The two disclosures are the safeguard against the figure overstating a
detection or implying merged measurements. They were pale grey on the
plot's own background, one line above the axis — technically present,
effectively invisible, which discharges nothing.

They are now near-black (`CAVEAT_COLOR`) on an opaque card (`CAVEAT_BOX`),
in axis space reserved for them below the data by `_reserve_caveat_band`.
Reserving axis space rather than annotating the figure keeps the card
*inside* the axes, where no embedding can clip it. Regressions pin that the
text exists, that its luminance and alpha clear a readability threshold,
that it is not clipped by the axes, and that it sits below the lowest
plotted measurement rather than over it.

## Origins are not merged

One spectrum is one measurement origin, and the **source file is part of
the identity**:

```text
planet / spectrum type / facility / instrument / publication / source file
```

WASP-39 b has 27 committed tables and only 19 distinct
publication-and-instrument pairs, because one paper often ships several
reductions. Without the filename those collapse into one "origin", which is
the first step of treating them as one measurement.
`SpectrumCollection.concatenated()` still raises, and `PlanetSpectra`
converts each series individually — no averaging, stitching or rebinning.

## Load state is structural

`read_planet_spectra` attached its failures with `setattr`, and the figure
read them back with `getattr(collection, "errors", None)` — a fallback that
answers the same thing for *"no failures"* and *"the attribute was never
attached"*.

`SpectrumCollection.errors` is now a declared field of typed
`SpectrumParseFailure` records, so these two stay two different answers:

```text
NO_LOCAL_SPECTRUM       no committed spectrum for this planet
SPECTRUM_PARSE_FAILED   a local file exists and would not read strictly
```

A malformed table never hides the valid ones beside it: the valid
measurements stay available *and* the failure is kept in the model. With
valid spectra present, the figure draws those measurements and the failure
is named in the information/provenance panel ("Files that could not be
parsed"); only when no spectrum is usable does the figure itself state the
parse failure as its reason.

## Selected-planet identity

`PlanetKey` is the one resolver from a selected planet to its dataset key.
The anchoring rule — `<stub>_<digit>`, so `K2_18_b` cannot match
`K2_180_b_...` — lives on the key rather than in a private regex, and the
evidence lookup is exact after case folding rather than a prefix test.
`K2-18 b != K2-180 b` is held by an adversarial regression on both the
filenames and the evidence table.

## Normalisation stays display-only

`MEAN_SUBTRACTED` and `MEDIAN_SCALED` return a **copy**. The source
`Spectrum` is frozen and nothing is written back to a file or a cache;
a shift leaves the uncertainties alone, a scaling divides them by the same
factor, an absent uncertainty stays absent, and the observable kind
survives the transformation. The mode appears on the axis label and in
`describe()`, so a transformed curve is visibly transformed.

## Unavailable states

```text
NO_LOCAL_SPECTRUM       no committed spectrum for this planet
SPECTRUM_PARSE_FAILED   a local file exists and failed strict parsing
UNSUPPORTED_OBSERVABLE  the values will not convert to the display unit
INCOMPATIBLE_SERIES     the series do not measure the same quantity
```

Each is a sentence on the figure. No flat curve, no generic example, no
nearest planet's spectrum — a fabricated measurement is indistinguishable
from a real one once it is drawn. The panel drops its 0–1 tick grid, the
way the orbit view already did, and states the origins rule in the tense
that matches an empty panel: *"When a spectrum is present, each series is
one instrument, one publication and one file."* There are no series there
to say "each series" about.

## The offline data path

Ordinary selection and rendering read committed files and nothing else.
There is no archive fallback, no scrape and no download on the selection
path; `Controller.spectra_for` reads the bundled tables directory and
`planet_spectra` does no I/O at all. A test forbids `socket.socket` for the
whole read-model-draw cycle, and the spectroscopy package is scanned for
`requests`, `urllib.request`, `httpx`, `pyvo` and `astroquery`. Importing
new spectroscopy would be a separate, explicit operation.

## WASP-39 b: one real table, one-to-one

The acceptance case, on committed data:

```text
valid source rows  =  Spectrum points  =  plotted measurement points
```

`WASP_39_b_3.11466_5352_1.tbl` (JWST MIRI LRS, Powell et al. 2024) has 31
rows, 28 of which have both a finite wavelength and a finite depth, and the
figure draws 28 points. Wavelength, value, both uncertainty sides,
facility, instrument, publication, source file, observable kind and units
all survive the trip.

CO2 is *not* special-cased. Without an evidence row the model reports
`UNKNOWN` for it and the 4.3 micron guide is labelled an indicative band;
with a literature-backed `DETECTED` row the evidence layer says so and
names the publication. The overlay's wording does not change either way,
because the overlay was never the evidence.

## Where it lives

| module | role |
|---|---|
| `spectroscopy/observable.py` | `ObservableKind`, the compatibility rule, `ppm` |
| `spectroscopy/identity.py` | `PlanetKey` — the one planet-to-dataset resolver |
| `spectroscopy/models.py` | `Spectrum`, the three uncertainty states, `SpectrumParseFailure` |
| `spectroscopy/ipac.py` | strict IPAC reading, typed observable, structural load errors |
| `spectroscopy/planet_spectra.py` | `PlanetSpectra` — the selected-planet model |
| `spectroscopy/molecular_evidence.py` | interpretation: `DetectionStatus` and its sources |
| `spectroscopy/normalization.py` | display-only transforms, band overlays, the caveat |
| `ui/plots/atmosphere.py` | draws the spectra, the three uncertainty marks and the caveat card; owns no science |
| `tests/regression/test_explorer_c4c.py` | the slice's specification |

## Scope boundary

Out of C4c, deliberately: radiative-transfer retrievals, abundance
inference, line-by-line atmospheric modelling, stellar atmosphere grids.
This slice shows what was measured and what has been published about it,
and keeps the two apart.

## What comes after

C4a, C4b and C4c together are the coordinator-facing science MVP boundary.
Feature growth pauses there for a demo and presentation pass before another
major science subsystem starts.
