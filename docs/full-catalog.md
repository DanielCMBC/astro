# Every host: the full default-solution catalogue

The MVP explorer read a six-host reference snapshot. The demo window now
loads every planet the NASA Exoplanet Archive publishes a default solution
for: **6,470 planets around 4,862 hosts** (snapshot of 2026-11-18).

```bash
astro-explorer                       # every host (default)
astro-explorer --catalog reference   # the six-host snapshot the MVP froze on
```

## The data

`data/reference_systems/ps_default_full.csv` comes from the same query as the
vertical-slice snapshot - `ps` where `default_flag = 1`, the columns in
`data/nasa_archive.py` - so every row is one self-consistent published
solution and the loader needed no new code path. Only the scope differs.

It is written by `scripts/sync_full_catalog.py`, which validates the download
with `validate_catalog` (mandatory columns, no duplicate planets, no
non-default rows, unit-sanity ranges) before an atomic write, and records the
query, retrieval time, row counts, SHA-256 and validation warnings in
`ps_default_full.provenance.json`. Nothing in the application calls the
script: startup is offline, and a failed refresh leaves the committed
snapshot in place.

```bash
python scripts/sync_full_catalog.py      # then review the diff and commit
```

### Why not `exoplanet_data_full.csv`

That export has all the default-solution planets but omits inclination,
argument of periastron, transit and periastron epochs and parallax. Without
them every orbit would be drawn dashed at a display normalisation and no
planet would have a real position on its orbit. With the archive's columns:

| | count of 6,470 |
|---|---|
| has an epoch (`pl_tranmid` or `pl_orbtper`) - a real orbital phase | 5,115 |
| has a published inclination | 2,118 |
| has a published argument of periastron | 1,758 |
| has a usable distance - placed in the neighbourhood | 4,757 hosts |

Gaps follow [`data-provenance.md`](data-provenance.md): an unknown element
stays unknown, no planet is given a default orbit, and the 105 hosts without
a usable distance are left out of the neighbourhood view and open detached
(as TRAPPIST-1 always has), never placed somewhere convenient.

`exoplanet_data_full.csv` is still the H-R diagram's background population.

### Gaia astrometry

Only the six reference hosts are in the Gaia DR3 cache, so only they have
epoch-propagated absolute positions (Explorer C3.6). Every other host says
why that position is unavailable. `scripts/sync_gaia_astrometry.py` can
extend the cache.

## What scaling changed

Nothing scientific: the same record builder, the same star-selection rule
and the same coordinate conversions. What did change was the cost of doing
per object, in Python, things that were free for six:

| | six hosts | every host, before | after |
|---|---|---|---|
| place every host at startup | - | ~30 s | ~4.7 s |
| neighbourhood frame in the window | - | ~1.7 s | ~60 ms (of which ~38 ms is GPU readback) |

* **One star rule.** `host_records()` builds a host's planets and takes the
  star from the innermost planet's row; `build_slice()` and the
  neighbourhood both call it. About 200 hosts cite different stellar papers
  on different rows, so this is what keeps a star's temperature the same
  from afar and up close.
* **Grouped once.** The neighbourhood used to filter the catalogue once per
  host, and pandas 3 slices every column on each `to_dict`.
* **Batched coordinates.** `SkyPosition.cartesian_pc_many` makes one Astropy
  call for every host; a test pins it to the per-star path.
* **Cached star primitives.** Keyed on the universe frame, its origin and the
  target list; `RenderStar` is frozen, so sharing them is safe.
* **Vectorised label projection** and a vectorised star instance buffer.
* **Labels.** Text is rasterised once per string; the one-pixel halo is
  built from shifts of that mask, blended as the four draws it replaces.
  The window draws at most 40 labels, selection first, then nearest.

## The window

The system picker is editable: type part of a name and the list filters
(prefix matches first, case-insensitive); Enter opens an exact or single
match. Host names are the archive's own - Kepler-90 is `KOI-351`.

About thirty hosts publish epochs years ahead, and ERFA warns that UTC leap
seconds that far out are unknown. The window filters that one warning; the
library still raises it everywhere else.

## Tests

`tests/regression/test_full_catalog.py` pins the snapshot against its
provenance record, the batched conversion against the per-star one, the
neighbourhood star against the opened system for the hosts whose rows
disagree, the caches against uncached builds, and the faster label
projection and drawing against the code they replaced.
