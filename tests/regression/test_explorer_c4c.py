"""Explorer C4c: atmospheric spectroscopy integration.

C4a put a model between the stellar physics and the HR diagram, C4b did the
same for the Planck curve, and C4c does it for the one panel that shows a
real *measurement*. The spectroscopy layer already existed - the IPAC
reader, the evidence table, the normalisation, the band overlays - so this
slice is integration, typing and epistemic hardening rather than new
science.

Four things the figure used to decide, and no longer may:

* **what the y axis measures.** ``"Transit depth ({0})".format(...)`` was a
  literal in the plot, with the unit read off whichever spectrum came
  first. Transit depth, eclipse depth, planet/star flux ratio and radius
  ratio are all dimensionless and all plotted against wavelength; nothing
  in the numbers tells them apart, so the *type* has to travel with the
  data;
* **whether an uncertainty exists.** ``yerr_array()`` collapsed a missing
  error to ``0.0``, which draws a point nobody measured the precision of
  exactly like a point published at +-0. Unknown, masked and genuinely zero
  are three different states;
* **whether a local file failed to parse.** ``read_planet_spectra`` bolted
  its errors on with ``setattr`` and the figure read them back with
  ``getattr(collection, "errors", None)`` - a fallback that answers the
  same thing for "no failures" and "never attached";
* **which molecules are in the atmosphere.** A band centre near a measured
  feature is a coincidence of the x axis, and only a published
  ``DETECTED`` status may be phrased as presence.

The governing separation, and the thing every test below is really about::

    MEASUREMENT     wavelength + value + asymmetric uncertainty + unit
                    + origin (facility, instrument, publication, file)
    INTERPRETATION  MolecularEvidence with a DetectionStatus and a source
    ANNOTATION      indicative band centres drawn as vertical guides
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from astro_explorer.spectroscopy.identity import (  # noqa: E402
    PlanetKey,
    resolve_planet_key,
)
from astro_explorer.spectroscopy.ipac import (  # noqa: E402
    COLUMN_OBSERVABLES,
    SpectrumParseError,
    read_ipac_spectrum,
    read_planet_spectra,
    spectrum_files_for_planet,
)
from astro_explorer.spectroscopy.models import (  # noqa: E402
    Spectrum,
    SpectrumCollection,
    SpectrumParseFailure,
)
from astro_explorer.spectroscopy.molecular_evidence import (  # noqa: E402
    DetectionStatus,
    EvidenceTable,
    MolecularEvidence,
)
from astro_explorer.spectroscopy.normalization import (  # noqa: E402
    BAND_OVERLAY_CAVEAT,
    MolecularBand,
    Normalization,
    normalize,
)
from astro_explorer.spectroscopy.observable import (  # noqa: E402
    INCOMPATIBLE_OBSERVABLE_KINDS,
    PPM,
    ObservableKind,
)
from astro_explorer.spectroscopy.planet_spectra import (  # noqa: E402
    INCOMPATIBLE_SERIES,
    NO_LOCAL_SPECTRUM,
    SEPARATE_ORIGINS_NOTE,
    SEPARATE_ORIGINS_NOTE_WHEN_ABSENT,
    SPECTRUM_PARSE_FAILED,
    UNSUPPORTED_OBSERVABLE,
    PlanetSpectra,
    planet_spectra,
)
from astro_explorer.ui.plots.atmosphere import (  # noqa: E402
    CAVEAT_BOX,
    CAVEAT_COLOR,
    MORE_MEASUREMENTS_LABEL,
    PARTIAL_UNCERTAINTY_LABEL,
    UNKNOWN_UNCERTAINTY_LABEL,
    draw_spectra,
    spectra_for,
)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "astro_explorer"
TABLES = ROOT / "tables"

#: One real JWST/MIRI table for WASP-39 b: 27 files exist, and this is the
#: MIRI LRS reduction whose rows the one-to-one check counts. It has rows
#: with a null depth, so "valid source rows" is genuinely fewer than "rows".
WASP39_TABLE = TABLES / "WASP_39_b_3.11466_5352_1.tbl"

#: The NIRSpec PRISM reduction, which actually covers 4.3 micron - the
#: wavelength CO2's indicative band centre sits at. The MIRI table above
#: starts past 5 micron, so a CO2 guide would correctly not be drawn on it.
WASP39_PRISM_TABLE = TABLES / "WASP_39_b_3.11466_5087_1.tbl"

pytestmark = pytest.mark.skipif(
    not TABLES.is_dir(), reason="local tables directory absent"
)


# ==========================================================================
# Fixtures: synthetic IPAC tables, written the way NASA writes them
# ==========================================================================

_WIDTH = 16
_COLUMNS = ("CENTRALWAVELNG", "BANDWIDTH", "PL_TRANDEP", "PL_TRANDEPERR1", "PL_TRANDEPERR2")
_UNITS = ("microns", "microns", "%", "", "")


def _bar(cells) -> str:
    return "|" + "|".join(str(c).rjust(_WIDTH) for c in cells) + "|"


def _data(cells) -> str:
    return " " + " ".join(str(c).rjust(_WIDTH) for c in cells) + " "


def write_table(
    path: Path,
    rows,
    *,
    planet: str = "Test b",
    spec_type: str = "Transmission",
    instrument: str = "Test Instrument",
    facility: str = "Test Facility",
    reference: str = "Tester et al. 2026",
    columns=_COLUMNS,
    units=_UNITS,
) -> Path:
    """Write an IPAC table by hand, so ``null`` really means null.

    Astropy's writer quotes keyword values; the committed NASA tables do
    not. Emitting the bytes directly keeps the fixtures the same shape as
    the real files, which is the point of testing the reader at all.
    """
    lines = [
        "\\PL_NAME = {0}".format(planet),
        "\\SPEC_TYPE = {0}".format(spec_type),
        "\\INSTRUMENT = {0}".format(instrument),
        "\\FACILITY = {0}".format(facility),
        "\\REFERENCE = {0}".format(reference),
        _bar(columns),
        _bar(["double"] * len(columns)),
        _bar(units),
        _bar(["null"] * len(columns)),
    ]
    for row in rows:
        cells = [
            "null" if value is None else "{0:.5f}".format(value) for value in row
        ]
        lines.append(_data(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def axes():
    figure, ax = plt.subplots()
    yield ax
    plt.close(figure)


def _spectrum(**changes) -> Spectrum:
    """A small in-memory transit-depth spectrum."""
    base = dict(
        planet="Test b",
        spectrum_type="Transmission",
        facility="Test Facility",
        instrument="Test Instrument",
        wavelength=np.array([1.0, 1.2, 1.4]) * u.micron,
        value=np.array([2.0, 2.1, 2.2]) * u.percent,
        bandwidth=np.array([0.1, 0.1, 0.1]) * u.micron,
        error_plus=np.array([0.01, 0.02, 0.03]) * u.percent,
        error_minus=np.array([0.01, 0.02, 0.03]) * u.percent,
        reference="Tester et al. 2026",
        source_file="Test_b_1_1_1.tbl",
        observable=ObservableKind.TRANSIT_DEPTH,
    )
    base.update(changes)
    return Spectrum(**base)


def _collection(*spectra, planet="Test b", errors=()) -> SpectrumCollection:
    return SpectrumCollection(
        planet=planet, spectra=list(spectra), errors=list(errors)
    )


def _code_only(path: Path) -> str:
    """Source with comments and string literals removed.

    Docstrings are where the adversarial cases are *documented* - "K2-18 b
    must not pick up K2-180 b" belongs in a docstring - so a scan for a
    special case has to look at code, not at prose.
    """
    import tokenize

    kept = []
    with open(path, "rb") as handle:
        for token in tokenize.tokenize(handle.readline):
            if token.type in (tokenize.COMMENT, tokenize.STRING):
                continue
            kept.append(token.string)
    return " ".join(kept)


def _figure_text(axes) -> str:
    """Every text artist on the axes, with wrapping collapsed.

    The caveats are wrapped to fit their card, so a search for a sentence
    has to ignore where the line breaks landed.
    """
    return " ".join(" ".join(t.get_text().split()) for t in axes.texts)


def _plotted_points(axes) -> int:
    """How many measurement points the figure actually drew.

    Only ``errorbar`` containers count; the band-overlay legend proxies are
    bare ``plot`` calls with empty data and are not measurements.
    """
    return sum(len(container[0].get_xdata()) for container in axes.containers)


# ==========================================================================
# P0: an unknown uncertainty is not a zero uncertainty
# ==========================================================================


def test_a_missing_uncertainty_column_is_none_not_a_zero_array():
    """No column at all: ``yerr_array()`` has nothing to return."""
    spectrum = _spectrum(error_plus=None, error_minus=None)

    assert not spectrum.has_errors
    assert spectrum.yerr_array() is None
    assert not np.any(spectrum.error_plus_known)
    assert not np.any(spectrum.error_minus_known)
    assert not np.any(spectrum.uncertainty_complete)
    assert spectrum.has_unknown_uncertainty


def test_an_unknown_upper_error_stays_unknown():
    """NaN in, NaN out - never 0.0, which would be a claim of precision."""
    spectrum = _spectrum(
        error_plus=np.array([0.01, np.nan, 0.03]) * u.percent,
    )
    yerr = spectrum.yerr_array()

    assert np.isnan(yerr[1][1])
    assert list(spectrum.error_plus_known) == [True, False, True]
    # The lower side is untouched by the upper side's absence.
    assert list(spectrum.error_minus_known) == [True, True, True]
    assert list(spectrum.uncertainty_complete) == [True, False, True]


def test_an_unknown_lower_error_stays_unknown():
    spectrum = _spectrum(
        error_minus=np.array([np.nan, 0.02, 0.03]) * u.percent,
    )
    yerr = spectrum.yerr_array()

    assert np.isnan(yerr[0][0])
    assert list(spectrum.error_minus_known) == [False, True, True]
    assert list(spectrum.error_plus_known) == [True, True, True]


def test_one_side_missing_entirely_does_not_zero_that_side():
    """A published upper error with no lower column at all."""
    spectrum = _spectrum(error_minus=None)
    yerr = spectrum.yerr_array()

    assert spectrum.has_errors
    assert np.all(np.isnan(yerr[0]))
    assert np.allclose(yerr[1], [0.01, 0.02, 0.03])
    assert not np.any(spectrum.error_minus_known)


def test_a_published_zero_is_not_a_missing_uncertainty():
    """The distinction the old ``np.where(..., 0.0)`` destroyed.

    ``+-0`` is somebody's claim. ``unknown`` is the absence of one. They
    are drawn differently and they read differently, so they must not be
    the same array entry.
    """
    published_zero = _spectrum(
        error_plus=np.array([0.0, 0.0, 0.0]) * u.percent,
        error_minus=np.array([0.0, 0.0, 0.0]) * u.percent,
    )
    missing = _spectrum(
        error_plus=np.array([np.nan, np.nan, np.nan]) * u.percent,
        error_minus=np.array([np.nan, np.nan, np.nan]) * u.percent,
    )

    assert np.all(published_zero.yerr_array() == 0.0)
    assert np.all(np.isnan(missing.yerr_array()))

    assert np.all(published_zero.uncertainty_complete)
    assert not np.any(missing.uncertainty_complete)
    assert not published_zero.has_unknown_uncertainty
    assert missing.has_unknown_uncertainty


def test_a_nan_error_becomes_unknown_never_zero_through_the_parser(tmp_path):
    """Parser -> model: a ``null`` in the source table is not a zero."""
    path = write_table(
        tmp_path / "Test_b_1_1_1.tbl",
        rows=[
            (1.0, 0.1, 2.00, 0.010, -0.010),
            (1.2, 0.1, 2.10, None, -0.020),
            (1.4, 0.1, 2.20, 0.030, None),
            (1.6, 0.1, 2.30, 0.000, 0.000),
        ],
    )
    spectrum = read_ipac_spectrum(path)

    assert list(spectrum.error_plus_known) == [True, False, True, True]
    assert list(spectrum.error_minus_known) == [True, True, False, True]
    yerr = spectrum.yerr_array()
    assert np.isnan(yerr[1][1]) and np.isnan(yerr[0][2])
    # The published zero on the last row survives as a zero.
    assert yerr[0][3] == 0.0 and yerr[1][3] == 0.0
    assert spectrum.uncertainty_complete[3]


def test_asymmetric_errors_survive_parser_then_model_then_view(tmp_path):
    """The whole chain, with genuinely unequal sides."""
    path = write_table(
        tmp_path / "Test_b_1_1_1.tbl",
        rows=[
            (1.0, 0.1, 2.00, 0.010, -0.030),
            (1.2, 0.1, 2.10, 0.020, -0.005),
        ],
    )
    spectrum = read_ipac_spectrum(path)
    assert np.allclose(spectrum.error_plus.to_value(u.percent), [0.010, 0.020])
    assert np.allclose(spectrum.error_minus.to_value(u.percent), [0.030, 0.005])

    model = planet_spectra("Test b", _collection(spectrum))
    series = model.series[0]
    assert np.allclose(series.error_plus.to_value(u.percent), [0.010, 0.020])
    assert np.allclose(series.error_minus.to_value(u.percent), [0.030, 0.005])

    yerr = series.yerr_array()
    assert np.allclose(yerr[0], [0.030, 0.005])  # lower row first
    assert np.allclose(yerr[1], [0.010, 0.020])
    assert not np.allclose(yerr[0], yerr[1])


def test_the_bandwidth_is_still_the_x_uncertainty_not_the_signal(tmp_path):
    """Roadmap 3.1's original bug, held closed through the C4c model."""
    path = write_table(
        tmp_path / "Test_b_1_1_1.tbl",
        rows=[(1.0, 0.25, 2.00, 0.010, -0.010), (1.5, 0.25, 2.40, 0.020, -0.020)],
    )
    model = planet_spectra("Test b", _collection(read_ipac_spectrum(path)))
    series = model.series[0]

    assert np.allclose(series.value.to_value(u.percent), [2.0, 2.4])
    assert np.allclose(series.bandwidth.to_value(u.micron), [0.25, 0.25])
    assert not np.allclose(series.value.value, series.bandwidth.value)
    # And the bandwidth is nowhere near the uncertainty either.
    assert not np.allclose(
        series.bandwidth.to_value(u.micron), series.error_plus.to_value(u.percent)
    )


def test_the_figure_draws_the_three_uncertainty_states_differently(axes):
    """Capped bar, one-sided bar, no bar - and the legend says which."""
    spectrum = _spectrum(
        wavelength=np.array([1.0, 1.2, 1.4, 1.6]) * u.micron,
        value=np.array([2.0, 2.1, 2.2, 2.3]) * u.percent,
        bandwidth=np.array([0.1, 0.1, 0.1, 0.1]) * u.micron,
        #        complete   one side   neither   published zero
        error_plus=np.array([0.01, np.nan, np.nan, 0.0]) * u.percent,
        error_minus=np.array([0.01, 0.02, np.nan, 0.0]) * u.percent,
    )
    draw_spectra(axes, _collection(spectrum))

    labels = [text.get_text() for text in axes.get_legend().get_texts()]
    assert PARTIAL_UNCERTAINTY_LABEL in labels
    assert UNKNOWN_UNCERTAINTY_LABEL in labels

    texts = _figure_text(axes)
    assert "Not a published zero" in texts
    assert "not mirrored" in texts
    # Every point is still drawn, in one of the three groups.
    assert _plotted_points(axes) == 4


def test_a_one_sided_uncertainty_is_not_called_unpublished(axes):
    """The published side is a measurement, and it is kept and drawn."""
    spectrum = _spectrum(
        error_plus=np.array([np.nan, np.nan, np.nan]) * u.percent,
        error_minus=np.array([0.01, 0.02, 0.03]) * u.percent,
    )
    model = planet_spectra("Test b", _collection(spectrum))

    assert model.points_partial_uncertainty == 3
    assert model.points_missing_uncertainty == 0
    assert "one side only" in " ".join(model.describe())
    assert "unpublished on" not in " ".join(model.describe())

    draw_spectra(axes, model)
    labels = [text.get_text() for text in axes.get_legend().get_texts()]
    assert PARTIAL_UNCERTAINTY_LABEL in labels
    assert UNKNOWN_UNCERTAINTY_LABEL not in labels


def test_the_unpublished_side_is_never_mirrored_from_the_known_one(axes):
    """An asymmetric uncertainty is asymmetric for a reason."""
    spectrum = _spectrum(
        wavelength=np.array([1.0]) * u.micron,
        value=np.array([2.0]) * u.percent,
        bandwidth=None,
        error_plus=np.array([np.nan]) * u.percent,
        error_minus=np.array([0.05]) * u.percent,
    )
    draw_spectra(axes, _collection(spectrum))

    # The one-sided bar runs from the value down to value - 0.05 and no
    # further up than the value itself.
    segments = [seg for c in axes.collections for seg in c.get_segments()]
    bars = [seg for seg in segments if seg.shape == (2, 2)]
    assert bars
    lows = [float(np.min(seg[:, 1])) for seg in bars]
    highs = [float(np.max(seg[:, 1])) for seg in bars]
    assert min(lows) == pytest.approx(1.95, abs=1e-9)
    assert max(highs) == pytest.approx(2.0, abs=1e-9)


def test_the_model_counts_partial_and_absent_uncertainty_apart():
    """Two of them have a lower error; none of the three is "unpublished"."""
    partial = _spectrum(error_plus=np.array([0.01, np.nan, np.nan]) * u.percent)
    model = planet_spectra("Test b", _collection(partial))

    assert model.has_unknown_uncertainty
    assert model.points_partial_uncertainty == 2
    assert model.points_missing_uncertainty == 0

    absent = _spectrum(
        error_plus=np.array([0.01, np.nan, np.nan]) * u.percent,
        error_minus=np.array([0.01, np.nan, np.nan]) * u.percent,
    )
    both = planet_spectra("Test b", _collection(absent))
    assert both.points_partial_uncertainty == 0
    assert both.points_missing_uncertainty == 2
    assert "not as zero" in " ".join(both.describe())


# ==========================================================================
# P0: the observable is typed, not read off the first series
# ==========================================================================


def test_transit_depth_data_gets_a_transit_depth_label(axes):
    model = planet_spectra("Test b", _collection(_spectrum()))

    assert model.observable is ObservableKind.TRANSIT_DEPTH
    assert model.axis_label.startswith("Transit depth")

    draw_spectra(axes, model)
    assert axes.get_ylabel() == model.axis_label
    assert "Transit depth" in axes.get_ylabel()


def test_the_reader_records_the_observable_from_the_column(tmp_path):
    """``PL_TRANDEP`` is a transit depth because the column is defined as one."""
    path = write_table(tmp_path / "Test_b_1_1_1.tbl", rows=[(1.0, 0.1, 2.0, 0.01, -0.01)])

    assert read_ipac_spectrum(path).observable is ObservableKind.TRANSIT_DEPTH
    assert COLUMN_OBSERVABLES["PL_TRANDEP"] is ObservableKind.TRANSIT_DEPTH
    assert COLUMN_OBSERVABLES["PL_RATROR"] is ObservableKind.RADIUS_RATIO
    assert COLUMN_OBSERVABLES["PL_OCCDEP"] is ObservableKind.ECLIPSE_DEPTH


def test_an_unknown_observable_is_labelled_unknown_not_guessed(axes):
    """The common case is a transit depth. That is not a reason to say so."""
    model = planet_spectra(
        "Test b", _collection(_spectrum(observable=ObservableKind.UNKNOWN))
    )

    assert model.observable is ObservableKind.UNKNOWN
    assert "Unrecorded observable" in model.axis_label
    assert "transit depth" not in model.axis_label.lower()

    draw_spectra(axes, model)
    assert "transit depth" not in axes.get_ylabel().lower()


def test_incompatible_observable_kinds_refuse_one_axis():
    """A radius ratio is the square root of a transit depth, not a depth."""
    depth = _spectrum(observable=ObservableKind.TRANSIT_DEPTH)
    ratio = _spectrum(
        observable=ObservableKind.RADIUS_RATIO,
        value=np.array([0.14, 0.145, 0.15]) * u.dimensionless_unscaled,
        error_plus=None,
        error_minus=None,
        instrument="Other Instrument",
        reference="Other et al. 2026",
    )

    model = planet_spectra("Test b", _collection(depth, ratio))

    assert not model.is_available
    assert INCOMPATIBLE_SERIES in model.blockers
    assert model.series == ()


def test_the_first_spectrum_cannot_dictate_semantics_for_a_later_one(axes):
    """Order must not decide what the second series is called."""
    depth = _spectrum(observable=ObservableKind.TRANSIT_DEPTH)
    eclipse = _spectrum(
        observable=ObservableKind.ECLIPSE_DEPTH,
        instrument="Other Instrument",
        reference="Other et al. 2026",
    )

    for first, second in ((depth, eclipse), (eclipse, depth)):
        model = planet_spectra("Test b", _collection(first, second))
        assert not model.is_available
        assert INCOMPATIBLE_SERIES in model.blockers

        draw_spectra(axes, model)
        # Nothing was drawn, and nothing was labelled.
        assert _plotted_points(axes) == 0
        assert "depth" not in axes.get_ylabel().lower()


def test_two_unrecorded_observables_are_not_assumed_to_agree():
    """Two unlabelled columns are not known to be the same measurement."""
    one = _spectrum(observable=ObservableKind.UNKNOWN)
    two = _spectrum(
        observable=ObservableKind.UNKNOWN,
        instrument="Other Instrument",
        reference="Other et al. 2026",
    )

    model = planet_spectra("Test b", _collection(one, two))
    assert not model.is_available
    assert INCOMPATIBLE_SERIES in model.blockers

    # One of them alone is fine; it is labelled unknown.
    alone = planet_spectra("Test b", _collection(one))
    assert alone.is_available
    assert alone.observable is ObservableKind.UNKNOWN


def test_the_compatibility_rule_is_stated_on_the_type():
    assert ObservableKind.TRANSIT_DEPTH.compatible_with(ObservableKind.TRANSIT_DEPTH)
    assert not ObservableKind.TRANSIT_DEPTH.compatible_with(ObservableKind.ECLIPSE_DEPTH)
    assert not ObservableKind.TRANSIT_DEPTH.compatible_with(ObservableKind.RADIUS_RATIO)
    assert not ObservableKind.UNKNOWN.compatible_with(ObservableKind.UNKNOWN)
    assert "none of them is another" in INCOMPATIBLE_OBSERVABLE_KINDS


def test_an_unrecognised_observable_name_parses_to_unknown():
    assert ObservableKind.parse("transit depth") is ObservableKind.TRANSIT_DEPTH
    assert ObservableKind.parse("TRANSIT-DEPTH") is ObservableKind.TRANSIT_DEPTH
    assert ObservableKind.parse("something else") is ObservableKind.UNKNOWN
    assert ObservableKind.parse("") is ObservableKind.UNKNOWN
    assert ObservableKind.parse(None) is ObservableKind.UNKNOWN


# ==========================================================================
# Units are converted, never relabelled
# ==========================================================================


def test_percent_to_ppm_multiplies_rather_than_renames():
    """2.1% is 21000 ppm. Rewriting the label leaves it four decades out."""
    spectrum = _spectrum()
    in_ppm = spectrum.to_unit(PPM)

    assert np.allclose(in_ppm.value.to_value(PPM), [20000.0, 21000.0, 22000.0])
    assert not np.allclose(in_ppm.value.value, spectrum.value.value)
    # The physical quantity is unchanged.
    assert np.allclose(
        in_ppm.value.to_value(u.percent), spectrum.value.to_value(u.percent)
    )


def test_asymmetric_errors_convert_with_the_signal():
    spectrum = _spectrum(
        error_plus=np.array([0.01, 0.02, 0.03]) * u.percent,
        error_minus=np.array([0.03, 0.02, 0.01]) * u.percent,
    )
    in_ppm = spectrum.to_unit(PPM)

    assert np.allclose(in_ppm.error_plus.to_value(PPM), [100.0, 200.0, 300.0])
    assert np.allclose(in_ppm.error_minus.to_value(PPM), [300.0, 200.0, 100.0])
    # The fractional uncertainty is invariant, which is the real check.
    assert np.allclose(
        in_ppm.error_plus.value / in_ppm.value.value,
        spectrum.error_plus.value / spectrum.value.value,
    )


def test_a_missing_uncertainty_stays_missing_across_a_unit_change():
    spectrum = _spectrum(error_minus=None, error_plus=np.array([0.01, np.nan, 0.03]) * u.percent)
    in_ppm = spectrum.to_unit(PPM)

    assert in_ppm.error_minus is None
    assert list(in_ppm.error_plus_known) == [True, False, True]


def test_a_percent_series_and_a_ppm_series_share_one_axis_after_conversion():
    """Same observable, two spellings of the same dimensionless quantity."""
    in_percent = _spectrum()
    in_ppm = _spectrum(
        value=np.array([20500.0, 21500.0, 22500.0]) * PPM,
        error_plus=np.array([100.0, 100.0, 100.0]) * PPM,
        error_minus=np.array([100.0, 100.0, 100.0]) * PPM,
        instrument="Other Instrument",
        reference="Other et al. 2026",
    )

    model = planet_spectra("Test b", _collection(in_percent, in_ppm))

    assert model.is_available
    assert model.display_unit == u.percent
    # The ppm series really was converted, not relabelled.
    assert np.allclose(model.series[1].value.to_value(u.percent), [2.05, 2.15, 2.25])
    assert len(model.series) == 2


def test_wavelength_conversion_preserves_the_physical_quantity():
    spectrum = _spectrum()
    in_nm = spectrum.with_wavelength_unit(u.nm)

    assert np.allclose(in_nm.wavelength.to_value(u.nm), [1000.0, 1200.0, 1400.0])
    assert np.allclose(
        in_nm.wavelength.to_value(u.micron), spectrum.wavelength.to_value(u.micron)
    )
    # The band widths travel with the centres.
    assert np.allclose(in_nm.bandwidth.to_value(u.nm), [100.0, 100.0, 100.0])
    # ...and the y axis is untouched by an x-axis unit change.
    assert np.allclose(in_nm.value.value, spectrum.value.value)


def test_an_incompatible_unit_fails_explicitly_rather_than_being_relabelled():
    with pytest.raises(u.UnitConversionError):
        _spectrum().to_unit(u.m)

    absurd = _spectrum(
        value=np.array([1.0, 2.0, 3.0]) * u.m,
        error_plus=None,
        error_minus=None,
        observable=ObservableKind.TRANSIT_DEPTH,
    )
    model = planet_spectra("Test b", _collection(absurd))
    assert not model.is_available
    assert UNSUPPORTED_OBSERVABLE in model.blockers


# ==========================================================================
# One spectrum is one measurement origin
# ==========================================================================


def test_origins_are_never_merged():
    a = _spectrum(instrument="WFC3", reference="A et al. 2020")
    b = _spectrum(instrument="NIRSpec", reference="B et al. 2024")
    model = planet_spectra("Test b", _collection(a, b))

    assert len(model.series) == 2
    assert {s.instrument for s in model.series} == {"WFC3", "NIRSpec"}
    assert {s.reference for s in model.series} == {"A et al. 2020", "B et al. 2024"}
    # Every origin keeps its own points; nothing is stitched.
    assert model.point_count == len(a) + len(b)


def test_collection_concatenation_remains_forbidden():
    collection = _collection(_spectrum())
    with pytest.raises(NotImplementedError, match="must not be merged"):
        collection.concatenated()


def test_the_measurement_origin_survives_into_the_model():
    spectrum = _spectrum()
    model = planet_spectra("Test b", _collection(spectrum))
    series = model.series[0]

    for field in ("planet", "spectrum_type", "facility", "instrument", "reference", "source_file"):
        assert getattr(series, field) == getattr(spectrum, field)
    assert series.observable is spectrum.observable


def test_repeated_reductions_get_distinct_legend_entries(axes):
    """Three Powell et al. 2024 MIRI tables must not read as one.

    Collapsing them in the legend would put back exactly what adding
    ``source_file`` to ``origin_key`` was meant to prevent.
    """
    series = [
        _spectrum(source_file="Test_b_1_1_{0}.tbl".format(n)) for n in range(1, 4)
    ]
    model = planet_spectra("Test b", _collection(*series))
    labels = model.legend_labels()

    assert len(set(labels)) == 3
    assert labels[0].endswith("[1 of 3]")
    assert labels[2].endswith("[3 of 3]")

    draw_spectra(axes, model)
    drawn = [text.get_text() for text in axes.get_legend().get_texts()]
    assert len(set(drawn) & set(labels)) == 3

    # And the panel still names the file behind each one.
    described = " ".join(model.describe())
    for n in range(1, 4):
        assert "Test_b_1_1_{0}.tbl".format(n) in described


def test_a_legend_entry_is_compact_without_losing_provenance():
    """The facility leaves the legend, not the record."""
    spectrum = _spectrum(
        instrument="Mid-Infrared Instrument (MIRI) - LRS",
        facility="NASA 6.5m James Webb Space Telescope (JWST) Satellite Mission",
        reference="Powell et al. 2024",
    )

    assert spectrum.legend_label == "Powell et al. 2024 (MIRI - LRS)"
    # The full origin is still on the spectrum and in its description.
    assert "James Webb" in spectrum.label
    assert "James Webb" in " ".join(spectrum.describe())


def test_a_very_long_publication_name_is_shortened_not_the_instrument():
    """The instrument is the discriminator between reductions."""
    spectrum = _spectrum(
        instrument="Near Infrared Spectrograph (NIRSpec) - G395H",
        reference="JWST Transiting Exoplanet Community ERS Team 2022",
    )
    label = spectrum.legend_label

    assert "NIRSpec - G395H" in label
    assert len(label) < len(
        "JWST Transiting Exoplanet Community ERS Team 2022 "
        "(Near Infrared Spectrograph (NIRSpec) - G395H)"
    )


def test_a_crowded_legend_is_truncated_rather_than_dropped(axes):
    """27 measurements must not become an unlabelled rainbow.

    The old figure drew no legend at all past its cap, which leaves the
    series visibly distinct and anonymous - the worst of both. The
    annotations always survive the truncation, because a band guide with no
    legend entry is a vertical line of unexplained colour.
    """
    series = [
        _spectrum(instrument="Inst {0}".format(n), reference="Ref {0}".format(n))
        for n in range(12)
    ]
    model = planet_spectra("Test b", _collection(*series))
    bands = [MolecularBand("CO2", np.array([1.2]) * u.micron)]

    draw_spectra(axes, model, bands=bands, max_legend_entries=5)
    labels = [text.get_text() for text in axes.get_legend().get_texts()]

    assert sum(1 for label in labels if label.startswith("Ref ")) == 5
    assert any("and 7 more measurements" in label for label in labels)
    assert "CO2 indicative band" in labels
    # And every one of the 12 is still named somewhere the reader can reach.
    described = " ".join(model.describe())
    for n in range(12):
        assert "Ref {0}".format(n) in described


def test_a_legend_within_the_cap_lists_every_measurement(axes):
    series = [
        _spectrum(instrument="Inst {0}".format(n), reference="Ref {0}".format(n))
        for n in range(3)
    ]
    draw_spectra(axes, _collection(*series), max_legend_entries=8)
    labels = [text.get_text() for text in axes.get_legend().get_texts()]

    assert sum(1 for label in labels if label.startswith("Ref ")) == 3
    assert not any("more measurement" in label for label in labels)
    assert "{0}" not in MORE_MEASUREMENTS_LABEL.format(1, "")


def test_the_separate_origins_note_reaches_the_figure(axes):
    draw_spectra(axes, _collection(_spectrum()))
    texts = _figure_text(axes)
    assert "never merged" in texts
    assert "never merged" in SEPARATE_ORIGINS_NOTE


# ==========================================================================
# Parser errors are structural, not attached with setattr
# ==========================================================================


def test_no_files_gives_an_empty_collection_with_no_parse_errors(tmp_path):
    collection = read_planet_spectra("Nothing b", [tmp_path])

    assert collection.is_empty
    assert collection.errors == []
    assert not collection.has_parse_errors


def test_a_malformed_file_is_retained_as_a_typed_failure(tmp_path):
    (tmp_path / "Broken_b_1_1_1.tbl").write_text("not a table\n", encoding="utf-8")
    collection = read_planet_spectra("Broken b", [tmp_path])

    assert collection.is_empty
    assert collection.has_parse_errors
    failure = collection.errors[0]
    assert isinstance(failure, SpectrumParseFailure)
    assert failure.source_file == "Broken_b_1_1_1.tbl"
    assert "Broken_b_1_1_1.tbl" in failure.message


def test_a_malformed_file_does_not_hide_a_valid_one(tmp_path):
    write_table(tmp_path / "Mixed_b_1_1_1.tbl", rows=[(1.0, 0.1, 2.0, 0.01, -0.01)],
                planet="Mixed b")
    (tmp_path / "Mixed_b_1_1_2.tbl").write_text("not a table\n", encoding="utf-8")

    collection = read_planet_spectra("Mixed b", [tmp_path])
    assert len(collection) == 1
    assert collection.has_parse_errors

    model = planet_spectra("Mixed b", collection)
    # The valid measurement is still available *and* the failure is stated.
    assert model.is_available
    assert model.has_parse_errors
    assert "Mixed_b_1_1_2.tbl" in model.parse_errors[0].message


def test_the_errors_field_is_declared_rather_than_attached():
    """``setattr`` made load state invisible to a reader of the class."""
    import dataclasses

    names = {f.name for f in dataclasses.fields(SpectrumCollection)}
    assert "errors" in names
    # A freshly constructed collection already answers the question.
    assert SpectrumCollection(planet="X").errors == []
    assert not SpectrumCollection(planet="X").has_parse_errors


def test_the_view_does_not_use_a_getattr_fallback_for_load_state():
    """A ``getattr`` default answers "fine" for "never attached".

    ``getattr(collection, "errors", None)`` cannot distinguish a collection
    with no parse failures from one whose failures were never attached, so
    the view must reach the field directly and let an AttributeError be an
    AttributeError.
    """
    # Code only: the plot module's docstring quotes the old call as the
    # thing it stopped doing, and a description of a removed bug is not the
    # bug. In the code there is no getattr left at all.
    assert "getattr" not in _code_only(SRC / "ui" / "plots" / "atmosphere.py")

    # main_window keeps one getattr, for a Tk widget that may not have been
    # created yet. It is not near the load state.
    window = _code_only(SRC / "ui" / "main_window.py")
    assert window.count("getattr") == 1
    assert "parse_errors" in window and "has_parse_errors" in window

    # And the behaviour behind the rule: an object with no declared load
    # state must fail loudly rather than be read as "nothing went wrong".
    class NotACollection:
        planet = "Test b"
        spectra = []
        is_empty = False

    with pytest.raises(AttributeError):
        planet_spectra("Test b", NotACollection())


def test_no_local_spectrum_and_a_parse_failure_are_different_states(tmp_path):
    absent = planet_spectra("Nothing b", read_planet_spectra("Nothing b", [tmp_path]))
    assert absent.blockers == (NO_LOCAL_SPECTRUM,)

    (tmp_path / "Broken_b_1_1_1.tbl").write_text("not a table\n", encoding="utf-8")
    broken = planet_spectra("Broken b", read_planet_spectra("Broken b", [tmp_path]))
    assert broken.blockers == (SPECTRUM_PARSE_FAILED,)

    assert absent.blockers != broken.blockers


def test_both_unavailable_states_are_annotated_on_the_figure(axes, tmp_path):
    (tmp_path / "Broken_b_1_1_1.tbl").write_text("not a table\n", encoding="utf-8")

    for planet, fragment in (("Nothing b", "no local"), ("Broken b", "strict parsing")):
        model = planet_spectra(planet, read_planet_spectra(planet, [tmp_path]))
        draw_spectra(axes, model)
        # The reasons are wrapped to fit the panel, so compare on words.
        texts = " ".join(" ".join(t.get_text().split()) for t in axes.texts)
        assert fragment in texts
        assert planet in axes.get_title()
        assert _plotted_points(axes) == 0
        # No 0-1 grid implying there is something to read off it.
        assert list(axes.get_xticks()) == [] and list(axes.get_yticks()) == []


# ==========================================================================
# Stable planet identity: K2-18 b is not K2-180 b
# ==========================================================================


def test_the_planet_key_is_one_resolver():
    key = resolve_planet_key("K2-18 b")

    assert isinstance(key, PlanetKey)
    assert key.display_name == "K2-18 b"
    assert key.file_stub == "K2_18_b"
    assert key.matches_filename("K2_18_b_3.11500_1234_1.tbl")
    assert not key.matches_filename("K2_180_b_3.11500_1234_1.tbl")


def test_k2_18_b_cannot_collide_with_k2_180_b():
    """The adversarial case: one is a prefix of the other."""
    near = resolve_planet_key("K2-18 b")
    far = resolve_planet_key("K2-180 b")

    assert not near.matches_planet_name("K2-180 b")
    assert not far.matches_planet_name("K2-18 b")
    assert near.matches_planet_name("k2-18   b")  # spacing and case only

    matches = spectrum_files_for_planet("K2-18 b", [TABLES])
    assert matches
    for path in matches:
        assert path.name.startswith("K2_18_b_")
        assert not path.name.startswith("K2_180_b")


def test_the_reader_and_the_model_agree_on_which_files_are_the_planets():
    """One rule, so the two cannot drift into different answers."""
    key = resolve_planet_key("WASP-39 b")
    files = spectrum_files_for_planet(key, [TABLES])
    collection = read_planet_spectra("WASP-39 b", [TABLES])
    model = planet_spectra("WASP-39 b", collection)

    assert len(files) == len(collection)
    assert model.planet == key
    assert {s.source_file for s in model.series} == {p.name for p in files}


def test_an_empty_planet_name_selects_nothing(tmp_path):
    write_table(tmp_path / "Test_b_1_1_1.tbl", rows=[(1.0, 0.1, 2.0, 0.01, -0.01)])

    assert spectrum_files_for_planet("", [tmp_path]) == []
    assert read_planet_spectra("", [tmp_path]).is_empty


def test_evidence_lookup_is_exact_not_a_prefix():
    table = EvidenceTable(
        entries=[
            MolecularEvidence(planet="K2-18 b", molecule="CH4",
                              detection_status=DetectionStatus.DETECTED),
            MolecularEvidence(planet="K2-180 b", molecule="H2O",
                              detection_status=DetectionStatus.DETECTED),
        ]
    )
    near = planet_spectra("K2-18 b", _collection(_spectrum()), evidence=table)

    assert [e.molecule for e in near.evidence] == ["CH4"]
    assert "H2O" not in [e.molecule for e in near.evidence]


# ==========================================================================
# Interpretation: only DETECTED asserts presence
# ==========================================================================


def _evidence_table() -> EvidenceTable:
    return EvidenceTable(
        entries=[
            MolecularEvidence("Test b", "CO2", DetectionStatus.DETECTED,
                              publication="Real et al. 2023"),
            MolecularEvidence("Test b", "CH4", DetectionStatus.TENTATIVE),
            MolecularEvidence("Test b", "NH3", DetectionStatus.UPPER_LIMIT),
            MolecularEvidence("Test b", "TiO", DetectionStatus.NOT_DETECTED),
            MolecularEvidence("Test b", "SO2", DetectionStatus.DISPUTED),
            MolecularEvidence("Test b", "PH3", DetectionStatus.UNKNOWN),
        ]
    )


def test_only_detected_asserts_presence():
    model = planet_spectra(
        "Test b", _collection(_spectrum()), evidence=_evidence_table()
    )

    assert [e.molecule for e in model.detected_molecules()] == ["CO2"]
    for status in (
        DetectionStatus.TENTATIVE,
        DetectionStatus.UPPER_LIMIT,
        DetectionStatus.NOT_DETECTED,
        DetectionStatus.DISPUTED,
        DetectionStatus.UNKNOWN,
    ):
        assert not status.asserts_presence
    assert DetectionStatus.DETECTED.asserts_presence


def test_non_presence_statuses_are_never_phrased_as_presence():
    model = planet_spectra(
        "Test b", _collection(_spectrum()), evidence=_evidence_table()
    )
    lines = {line.split(":")[0]: line for line in model.evidence_lines()}

    assert "tentative" in lines["CH4"]
    assert "upper limit only" in lines["NH3"]
    assert "searched, not detected" in lines["TiO"]
    assert "disputed" in lines["SO2"]
    assert "status not recorded" in lines["PH3"]
    for molecule in ("CH4", "NH3", "TiO", "SO2", "PH3"):
        assert "detected" not in lines[molecule] or molecule == "TiO"


def test_the_strongest_recorded_status_is_the_one_reported():
    model = planet_spectra(
        "Test b", _collection(_spectrum()), evidence=_evidence_table()
    )

    assert model.status_for("CO2") is DetectionStatus.DETECTED
    assert model.status_for("CH4") is DetectionStatus.TENTATIVE
    assert model.status_for("NH3") is DetectionStatus.UPPER_LIMIT
    assert model.status_for("TiO") is DetectionStatus.NOT_DETECTED
    # A molecule nobody published anything about.
    assert model.status_for("H2O") is DetectionStatus.UNKNOWN


def test_legacy_evidence_rows_remain_unknown(tmp_path):
    """The original ``pl_name, molecule, ref_url`` list carries no status."""
    from astro_explorer.spectroscopy.molecular_evidence import load_evidence

    path = tmp_path / "legacy.csv"
    path.write_text(
        "pl_name,molecule,ref_url\nTest b,H2O,https://example.invalid/a\n",
        encoding="utf-8",
    )
    table = load_evidence(path)
    model = planet_spectra("Test b", _collection(_spectrum()), evidence=table)

    assert model.status_for("H2O") is DetectionStatus.UNKNOWN
    assert model.detected_molecules() == ()
    assert "status not recorded" in model.evidence_lines()[0]


# ==========================================================================
# Annotation: a band overlay is not evidence
# ==========================================================================


def test_a_band_overlay_alone_creates_no_evidence(axes):
    """CO2 near 4.3 micron, drawn across a spectrum with no CO2 statement."""
    spectrum = _spectrum(
        wavelength=np.array([4.0, 4.3, 4.6]) * u.micron,
        value=np.array([2.0, 2.3, 2.1]) * u.percent,
    )
    model = planet_spectra("Test b", _collection(spectrum))
    bands = [MolecularBand("CO2", np.array([4.3]) * u.micron)]

    draw_spectra(axes, model, bands=bands)

    assert model.status_for("CO2") is DetectionStatus.UNKNOWN
    assert model.detected_molecules() == ()
    labels = " ".join(t.get_text() for t in axes.get_legend().get_texts())
    assert "CO2 indicative band" in labels
    assert "CO2 detected" not in labels


def test_the_overlay_caveat_reaches_the_figure(axes):
    spectrum = _spectrum(wavelength=np.array([4.0, 4.3, 4.6]) * u.micron)
    bands = [MolecularBand("CO2", np.array([4.3]) * u.micron)]

    draw_spectra(axes, _collection(spectrum), bands=bands)
    texts = _figure_text(axes)

    assert BAND_OVERLAY_CAVEAT in texts
    assert "not a detection" in texts


def test_the_caveat_is_on_the_model_so_a_figure_cannot_drop_it():
    model = planet_spectra("Test b", _collection(_spectrum()))
    assert model.band_caveat == BAND_OVERLAY_CAVEAT
    assert "not a detection" in " ".join(model.describe())


def test_a_band_outside_the_plotted_range_is_not_drawn(axes):
    spectrum = _spectrum(wavelength=np.array([1.0, 1.2, 1.4]) * u.micron)
    bands = [MolecularBand("CO2", np.array([4.3]) * u.micron)]

    draw_spectra(axes, _collection(spectrum), bands=bands)
    labels = " ".join(t.get_text() for t in axes.get_legend().get_texts())
    assert "CO2" not in labels


def test_the_plot_module_contains_no_detection_inference_path():
    """It may format and draw. It may not decide what is in an atmosphere."""
    import tokenize

    path = SRC / "ui" / "plots" / "atmosphere.py"
    kept = []
    with open(path, "rb") as handle:
        for token in tokenize.tokenize(handle.readline):
            if token.type in (tokenize.COMMENT, tokenize.STRING):
                continue
            kept.append(token.string)
    code = " ".join(kept)

    for symbol in (
        "DetectionStatus",
        "detected_molecules",
        "asserts_presence",
        "MolecularEvidence",
        "load_evidence",
    ):
        assert symbol not in code, symbol


def test_the_plot_module_does_not_reimplement_unit_conversion_or_labels():
    """The observable's wording and the display unit belong to the model."""
    import tokenize

    path = SRC / "ui" / "plots" / "atmosphere.py"
    kept = []
    with open(path, "rb") as handle:
        for token in tokenize.tokenize(handle.readline):
            if token.type in (tokenize.COMMENT, tokenize.STRING):
                continue
            kept.append(token.string)
    code = " ".join(kept)

    assert "ObservableKind" not in code
    assert "to_unit" not in code
    # The forbidden operation is merging *origins*. The module does call
    # np.concatenate, on one spectrum's own lower and upper error edges to
    # size the y axis, which joins nothing across series.
    assert "concatenated" not in code


# ==========================================================================
# The caveats are safeguards, so they have to be readable
# ==========================================================================


def _caveat_artist(axes):
    """The text artist carrying the epistemic disclosures."""
    for text in axes.texts:
        if "never merged" in " ".join(text.get_text().split()):
            return text
    raise AssertionError("no caveat text on the figure")


def _luminance(color) -> float:
    """Relative luminance, 0 black to 1 white."""
    red, green, blue = matplotlib.colors.to_rgb(color)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def test_the_caveats_are_dark_enough_to_read(axes):
    """Present-but-invisible is the same as absent.

    These two sentences are what stop the figure from reading as a
    detection claim or as merged measurements, so "technically drawn in
    pale grey at the axis edge" does not discharge the contract.
    """
    spectrum = _spectrum(wavelength=np.array([4.0, 4.3, 4.6]) * u.micron)
    bands = [MolecularBand("CO2", np.array([4.3]) * u.micron)]
    draw_spectra(axes, _collection(spectrum), bands=bands)

    caveat = _caveat_artist(axes)
    text = " ".join(caveat.get_text().split())
    assert BAND_OVERLAY_CAVEAT in text
    assert SEPARATE_ORIGINS_NOTE in text

    # Near-black on a light card, not 35% grey on the plot's own ground.
    assert _luminance(caveat.get_color()) < 0.25
    assert _luminance(CAVEAT_COLOR) < 0.25
    assert (caveat.get_alpha() or 1.0) >= 0.9

    box = caveat.get_bbox_patch()
    assert box is not None, "the caveats need a card to sit on"
    assert box.get_alpha() >= 0.9
    assert CAVEAT_BOX["alpha"] >= 0.9
    # Real contrast between the text and the card it sits on.
    assert _luminance(CAVEAT_BOX["facecolor"]) - _luminance(CAVEAT_COLOR) > 0.5


def test_the_caveats_are_not_clipped_by_the_axes(axes):
    """Inside the axes, so no embedding can crop them away."""
    draw_spectra(axes, _collection(_spectrum()))
    axes.figure.canvas.draw()

    caveat = _caveat_artist(axes)
    box = caveat.get_window_extent(axes.figure.canvas.get_renderer())
    frame = axes.get_window_extent()

    assert box.x0 >= frame.x0 - 1 and box.x1 <= frame.x1 + 1
    assert box.y0 >= frame.y0 - 1 and box.y1 <= frame.y1 + 1


def test_the_caveats_sit_below_the_data_rather_than_over_it(axes):
    """Space is reserved for the card; it is not laid across the spectrum."""
    spectrum = _spectrum()
    draw_spectra(axes, _collection(spectrum))
    axes.figure.canvas.draw()

    lowest_measurement = float(
        np.min(spectrum.value.value - spectrum.error_minus.value)
    )
    caveat = _caveat_artist(axes)
    card = caveat.get_window_extent(axes.figure.canvas.get_renderer())
    top_of_card = axes.transData.inverted().transform((card.x0, card.y1))[1]

    assert axes.get_ylim()[0] < lowest_measurement
    assert top_of_card < lowest_measurement


def test_the_legend_does_not_cover_the_spectrum(axes):
    """27 origins used to put a legend across the 3-6 micron region."""
    series = [
        _spectrum(instrument="Inst {0}".format(n), reference="Ref {0}".format(n))
        for n in range(12)
    ]
    draw_spectra(axes, _collection(*series))
    axes.figure.canvas.draw()

    legend = axes.get_legend()
    box = legend.get_window_extent(axes.figure.canvas.get_renderer())
    frame = axes.get_window_extent()

    # Outside the data area entirely, not merely "somewhere sensible".
    assert box.x0 >= frame.x1 - 1


def test_the_unavailable_panel_states_the_rule_in_the_right_tense(axes, tmp_path):
    """There are no series on an empty panel to say "each series" about."""
    model = planet_spectra("Nothing b", read_planet_spectra("Nothing b", [tmp_path]))
    draw_spectra(axes, model)

    texts = _figure_text(axes)
    assert SEPARATE_ORIGINS_NOTE_WHEN_ABSENT in texts
    assert SEPARATE_ORIGINS_NOTE not in texts
    assert texts.count("Each series is one instrument") == 0

    caveat = None
    for text in axes.texts:
        if "never merged" in " ".join(text.get_text().split()):
            caveat = text
    assert caveat is not None
    assert _luminance(caveat.get_color()) < 0.25


# ==========================================================================
# Normalisation remains display-only
# ==========================================================================


def test_normalisation_leaves_the_source_spectrum_unchanged():
    spectrum = _spectrum()
    before = spectrum.value.copy()

    shifted = normalize(spectrum, Normalization.MEAN_SUBTRACTED)

    assert shifted is not spectrum
    assert np.allclose(spectrum.value.value, before.value)
    assert not np.allclose(shifted.value.value, spectrum.value.value)


def test_mean_subtraction_preserves_the_uncertainty_magnitudes():
    spectrum = _spectrum()
    shifted = normalize(spectrum, Normalization.MEAN_SUBTRACTED)

    assert np.allclose(shifted.error_plus.value, spectrum.error_plus.value)
    assert np.allclose(shifted.error_minus.value, spectrum.error_minus.value)


def test_scaling_changes_the_uncertainty_by_the_same_factor():
    spectrum = _spectrum()
    scaled = normalize(spectrum, Normalization.MEDIAN_SCALED)
    median = float(np.nanmedian(spectrum.value.value))

    assert np.allclose(scaled.error_plus.value, spectrum.error_plus.value / median)
    assert np.allclose(scaled.error_minus.value, spectrum.error_minus.value / median)


def test_normalisation_keeps_a_missing_uncertainty_missing():
    spectrum = _spectrum(error_minus=None, error_plus=np.array([0.01, np.nan, 0.03]) * u.percent)

    for mode in (Normalization.MEAN_SUBTRACTED, Normalization.MEDIAN_SCALED):
        result = normalize(spectrum, mode)
        assert result.error_minus is None
        assert list(result.error_plus_known) == [True, False, True]


def test_normalisation_survives_the_observable_kind():
    spectrum = _spectrum()
    for mode in Normalization:
        assert normalize(spectrum, mode).observable is ObservableKind.TRANSIT_DEPTH


def test_the_normalisation_mode_is_visible_on_the_model_and_the_axis(axes):
    model = planet_spectra(
        "Test b", _collection(_spectrum()), normalization=Normalization.MEAN_SUBTRACTED
    )

    assert "mean-subtracted" in model.axis_label
    assert "mean-subtracted" in " ".join(model.describe())

    draw_spectra(axes, model)
    assert "mean-subtracted" in axes.get_ylabel()


def test_normalising_the_view_does_not_touch_the_collection():
    spectrum = _spectrum()
    collection = _collection(spectrum)
    before = spectrum.value.value.copy()

    planet_spectra("Test b", collection, normalization=Normalization.MEDIAN_SCALED)

    assert collection.spectra[0] is spectrum
    assert np.allclose(spectrum.value.value, before)


def test_a_transformed_value_is_never_written_back_to_a_source_file(tmp_path):
    path = write_table(
        tmp_path / "Test_b_1_1_1.tbl",
        rows=[(1.0, 0.1, 2.0, 0.01, -0.01), (1.2, 0.1, 2.2, 0.01, -0.01)],
    )
    before = path.read_bytes()

    model = planet_spectra(
        "Test b",
        read_planet_spectra("Test b", [tmp_path]),
        normalization=Normalization.MEDIAN_SCALED,
    )
    assert model.is_available
    assert path.read_bytes() == before
    # And rereading the file gives the published values back.
    assert np.allclose(read_ipac_spectrum(path).value.to_value(u.percent), [2.0, 2.2])


# ==========================================================================
# WASP-39 b: one real table, one-to-one
# ==========================================================================


@pytest.mark.skipif(not WASP39_TABLE.exists(), reason="WASP-39 b table absent")
def test_wasp39b_source_rows_map_one_to_one_to_plotted_points(axes):
    """Valid source rows = Spectrum points = plotted measurement points.

    Nothing is dropped, nothing is invented, nothing is rebinned. The
    committed MIRI LRS table is read, modelled and drawn, and the three
    counts are the same number.
    """
    from astropy.table import Table

    table = Table.read(str(WASP39_TABLE), format="ascii.ipac")

    def column(name):
        data = table[name]
        return np.asarray(
            data.filled(np.nan) if hasattr(data, "filled") else data, dtype=float
        )

    valid_rows = int(
        np.count_nonzero(np.isfinite(column("CENTRALWAVELNG")) & np.isfinite(column("PL_TRANDEP")))
    )
    assert valid_rows > 0

    spectrum = read_ipac_spectrum(WASP39_TABLE)
    assert len(spectrum) == valid_rows

    model = planet_spectra("WASP-39 b", _collection(spectrum, planet="WASP-39 b"))
    assert model.point_count == valid_rows

    draw_spectra(axes, model)
    assert _plotted_points(axes) == valid_rows


@pytest.mark.skipif(not WASP39_TABLE.exists(), reason="WASP-39 b table absent")
def test_wasp39b_preserves_every_provenance_field():
    spectrum = read_ipac_spectrum(WASP39_TABLE)

    assert spectrum.planet == "WASP-39 b"
    assert spectrum.spectrum_type == "Transmission"
    assert "MIRI" in spectrum.instrument
    assert "James Webb" in spectrum.facility
    assert "Powell" in spectrum.reference
    assert spectrum.source_file == WASP39_TABLE.name
    assert spectrum.observable is ObservableKind.TRANSIT_DEPTH
    assert spectrum.value.unit == u.percent
    assert spectrum.wavelength.unit == u.micron
    assert spectrum.error_plus is not None and spectrum.error_minus is not None
    assert np.all(spectrum.error_minus.value >= 0.0)


@pytest.mark.skipif(not WASP39_TABLE.exists(), reason="WASP-39 b table absent")
def test_wasp39b_keeps_its_instruments_and_publications_apart():
    collection = read_planet_spectra("WASP-39 b", [TABLES])
    model = planet_spectra("WASP-39 b", collection)

    assert len(model.series) == len(collection)
    # 27 committed tables, and every one is its own origin because the
    # source file is part of the identity. Without it the count collapses
    # to the 19 distinct publication/instrument pairs and several separate
    # reductions start to look like one measurement.
    assert len(collection) == 27
    assert len(collection.origins()) == 27
    assert len({s.origin_key[:5] for s in model.series}) < len(model.series)
    assert len({s.instrument for s in model.series}) > 1
    assert len({s.reference for s in model.series}) > 1
    assert model.point_count == sum(len(s) for s in collection)


@pytest.mark.skipif(
    not WASP39_PRISM_TABLE.exists(), reason="WASP-39 b PRISM table absent"
)
def test_wasp39b_co2_is_an_indicative_band_unless_evidence_says_otherwise(axes):
    """No special case. The status comes from the evidence table or not at all."""
    spectrum = read_ipac_spectrum(WASP39_PRISM_TABLE)
    bands = [MolecularBand("CO2", np.array([4.3]) * u.micron)]

    without = planet_spectra("WASP-39 b", _collection(spectrum, planet="WASP-39 b"))
    assert without.status_for("CO2") is DetectionStatus.UNKNOWN
    assert without.detected_molecules() == ()

    table = EvidenceTable(
        entries=[
            MolecularEvidence(
                "WASP-39 b", "CO2", DetectionStatus.DETECTED,
                instrument="NIRSpec", facility="JWST",
                publication="JWST Transiting Exoplanet Community 2023",
            )
        ]
    )
    with_evidence = planet_spectra(
        "WASP-39 b", _collection(spectrum, planet="WASP-39 b"), evidence=table
    )
    assert with_evidence.status_for("CO2") is DetectionStatus.DETECTED
    assert [e.molecule for e in with_evidence.detected_molecules()] == ["CO2"]
    assert "JWST Transiting Exoplanet Community 2023" in " ".join(
        with_evidence.evidence_lines()
    )

    # The figure still calls the overlay indicative either way; presence is
    # the evidence layer's statement, never the annotation's.
    draw_spectra(axes, with_evidence, bands=bands)
    labels = " ".join(t.get_text() for t in axes.get_legend().get_texts())
    assert "CO2 indicative band" in labels


def test_no_planet_is_special_cased_in_the_source():
    """``if planet == "WASP-39 b": detected`` and its relatives.

    Code only: the adversarial cases are *documented* in the docstrings -
    "K2-18 b must not pick up K2-180 b" belongs there - and a prose mention
    is the opposite of a special case.
    """
    offenders = []
    for path in sorted((SRC / "spectroscopy").rglob("*.py")) + [
        SRC / "ui" / "plots" / "atmosphere.py"
    ]:
        code = _code_only(path)
        for name in ("WASP", "K2", "Cnc", "HD ", "TRAPPIST", "CO2", "H2O", "CH4"):
            if name in code:
                offenders.append("{0}: {1}".format(path.name, name))
    assert not offenders, offenders


# ==========================================================================
# Missing data is a stated reason, never a substitute
# ==========================================================================


def test_no_spectrum_means_no_spectrum(tmp_path):
    """No flat line, no example curve, no nearest planet's data."""
    model = planet_spectra("Nothing b", read_planet_spectra("Nothing b", [tmp_path]))

    assert not model.is_available
    assert model.series == ()
    assert model.point_count == 0
    assert model.wavelength_range() is None
    assert model.display_unit is None
    assert "would all look like a measurement" in NO_LOCAL_SPECTRUM


def test_an_unavailable_model_still_answers_every_question():
    model = planet_spectra("Nothing b", None)

    assert isinstance(model, PlanetSpectra)
    assert model.name == "Nothing b"
    assert model.blockers == (NO_LOCAL_SPECTRUM,)
    assert model.detected_molecules() == ()
    assert model.status_for("CO2") is DetectionStatus.UNKNOWN
    assert model.band_caveat
    assert any("Unavailable" in line for line in model.describe())


def test_every_blocker_names_a_distinct_state():
    reasons = (
        NO_LOCAL_SPECTRUM,
        SPECTRUM_PARSE_FAILED,
        UNSUPPORTED_OBSERVABLE,
        INCOMPATIBLE_SERIES,
    )
    assert len(set(reasons)) == len(reasons)
    for reason in reasons:
        assert len(reason) > 40  # a sentence, not a code


# ==========================================================================
# The offline contract
# ==========================================================================


def test_selecting_and_rendering_a_planet_performs_no_network_access(axes, monkeypatch):
    """Ordinary use reads committed files and nothing else."""
    import socket

    def forbidden(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("spectroscopy attempted network access")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    collection = read_planet_spectra("WASP-39 b", [TABLES])
    model = planet_spectra("WASP-39 b", collection)
    draw_spectra(axes, model)

    assert model.is_available
    assert _plotted_points(axes) == model.point_count


def test_the_spectroscopy_package_imports_no_network_client():
    forbidden = ("requests", "urllib.request", "httpx", "http.client", "pyvo", "astroquery")
    offenders = []
    for path in sorted((SRC / "spectroscopy").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for name in forbidden:
            if "import {0}".format(name) in text or "from {0}".format(name) in text:
                offenders.append("{0}: {1}".format(path.name, name))
    assert not offenders, offenders


# ==========================================================================
# The whole corpus still reads, and every planet gets a model or a reason
# ==========================================================================


def test_every_bundled_table_carries_a_typed_observable():
    missing = []
    for path in sorted(TABLES.glob("*.tbl")):
        try:
            spectrum = read_ipac_spectrum(path)
        except SpectrumParseError as exc:  # pragma: no cover - corpus is clean
            missing.append(str(exc))
            continue
        if spectrum.observable is not ObservableKind.TRANSIT_DEPTH:
            missing.append("{0}: {1}".format(path.name, spectrum.observable))
    assert not missing, missing[:5]


@pytest.mark.parametrize(
    "planet", ["WASP-39 b", "55 Cnc e", "K2-18 b", "HD 209458 b", "Nothing b"]
)
def test_every_planet_gets_a_model_or_a_stated_reason(planet):
    model = planet_spectra(planet, read_planet_spectra(planet, [TABLES]))

    assert model.name == planet
    if model.is_available:
        assert model.point_count > 0
        assert model.observable is ObservableKind.TRANSIT_DEPTH
        assert model.axis_label.startswith("Transit depth")
        assert model.wavelength_range() is not None
    else:
        assert model.blockers
        assert model.point_count == 0


def test_the_plot_accepts_a_collection_or_a_model(axes):
    """``spectra_for`` is the one crossing point, and it is idempotent."""
    collection = _collection(_spectrum())
    model = spectra_for(collection)

    assert isinstance(model, PlanetSpectra)
    assert spectra_for(model) is model

    draw_spectra(axes, collection)
    first = axes.get_ylabel()
    draw_spectra(axes, model)
    assert axes.get_ylabel() == first
