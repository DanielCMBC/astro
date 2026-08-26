"""Explorer C4b: the selected host's blackbody spectrum.

C4a put a model between the stellar physics and the HR diagram. C4b does the
same for the Planck curve, and it found the radiation core accepting three
kinds of input that have no physical meaning and returning numbers that look
entirely ordinary:

* ``stefan_boltzmann_flux(-100 K)`` returned **+5.67 W/m^2**. The fourth
  power is even, so a negative temperature produces a positive flux and
  nothing in the answer says the star cannot exist. Planck's law and Wien's
  law both rejected such a temperature already, so the module held two
  different answers to "is this a temperature";
* a wavelength grid starting at zero produced ``inf`` radiance, because
  ``B_lambda`` divides by ``lambda^5``, and it propagated as a non-finite
  value rather than as an error;
* ``max <= min`` and a single sample were accepted; ``samples=0`` failed
  deep inside numpy with a message about ``fmax``.

And the plot reduced the star to a float at the scientific boundary, so a
temperature *assumed for visualisation* drew exactly the same curve as one
measured to three significant figures.

The tests here are in three parts:

* the **physics** is right, checked against an independent route -
  ``pi * integral B_lambda dlambda`` must reproduce ``sigma T^4``, and the
  two share no code;
* the **domain** is closed - every input that has no meaning is refused
  with a sentence rather than with ``inf``, ``NaN``, or a numpy internal;
* the **presentation** is qualified - physical and normalised radiance stay
  distinct, the normalised curve cannot be integrated, the displayed peak is
  analytic rather than sampled, and the model always says what it is.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from astro_explorer.app.panel import build_star_panel  # noqa: E402
from astro_explorer.app.vertical_slice import (  # noqa: E402
    build_slice,
    load_reference_catalog,
)
from astro_explorer.physics.blackbody_spectrum import (  # noqa: E402
    DEFAULT_SAMPLES,
    TEFF_NOT_POSITIVE,
    TEFF_NOT_PUBLISHED,
    VISIBLE_BAND,
    BlackbodySpectrum,
    SpectrumModel,
    blackbody_spectrum,
)
from astro_explorer.physics.constants import B_WIEN, SIGMA_SB  # noqa: E402
from astro_explorer.physics.hr_diagram import hr_placement  # noqa: E402
from astro_explorer.physics.radiation import (  # noqa: E402
    NORMALIZED_IS_NOT_PHYSICAL,
    PLANCK_EXPONENT_LIMIT,
    RADIANCE_MUST_BE_FINITE,
    SAMPLES_MUST_RESOLVE_A_CURVE,
    TEMPERATURE_MUST_BE_POSITIVE,
    WAVELENGTH_GRID_MUST_INCREASE,
    WAVELENGTH_MUST_BE_POSITIVE,
    WAVELENGTH_RANGE_MUST_INCREASE,
    blackbody_curve,
    integrated_flux_from_radiance,
    planck_spectral_radiance,
    stefan_boltzmann_flux,
    wien_peak_wavelength,
)
from astro_explorer.provenance import (  # noqa: E402
    Status,
    assumed,
    measured,
    unknown,
)
from astro_explorer.ui.plots.blackbody import (  # noqa: E402
    NORMALIZED_AXIS_LABEL,
    draw_blackbody,
    spectrum_for,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "astro_explorer"

#: The Sun's effective temperature, and the peak it must produce.
SOLAR_TEFF_K = 5772.0


def _code_only(path: Path) -> str:
    """Source with comments and string literals removed."""
    import tokenize

    kept = []
    with open(path, "rb") as handle:
        for token in tokenize.tokenize(handle.readline):
            if token.type in (tokenize.COMMENT, tokenize.STRING):
                continue
            kept.append(token.string)
    return " ".join(kept)


@pytest.fixture(scope="module")
def catalog():
    try:
        return load_reference_catalog()
    except FileNotFoundError:  # pragma: no cover
        pytest.skip("reference snapshot not committed")


@pytest.fixture(scope="module")
def hd80606(catalog):
    return build_slice("HD 80606", catalog)


@pytest.fixture(scope="module")
def trappist1(catalog):
    """The coolest host in the snapshot: its peak is in the infrared."""
    return build_slice("TRAPPIST-1", catalog)


@pytest.fixture
def axes():
    figure, ax = plt.subplots()
    yield ax
    plt.close(figure)


def _spectrum(teff_k=SOLAR_TEFF_K, **kwargs) -> BlackbodySpectrum:
    return blackbody_spectrum(
        "probe", measured(teff_k, u.K, provenance="test"), **kwargs
    )


# ==========================================================================
# The selected star's own temperature, not a second reading of it
# ==========================================================================


def test_the_spectrum_uses_the_same_teff_parameter_as_the_panel(hd80606):
    """One temperature object, three views of it.

    The panel, the HR placement and the spectrum must not be able to
    disagree about what this star's temperature is - so they hold the same
    object rather than three readings of the same source.
    """
    record = hd80606.planets[0]
    star = record.host
    spectrum = spectrum_for(record)

    assert spectrum.effective_temperature is star.effective_temperature
    assert hr_placement(
        star.name, star.effective_temperature, star.luminosity
    ).effective_temperature is star.effective_temperature

    rows = {row.label: row for row in build_star_panel(star).rows}
    assert rows["Effective temp."].value == spectrum.effective_temperature.value_in(u.K)


def test_the_temperature_is_a_parameter_not_a_float(hd80606):
    """So the uncertainty and the provenance survive the boundary."""
    spectrum = spectrum_for(hd80606.planets[0])

    assert spectrum.effective_temperature.unit == u.K
    assert spectrum.effective_temperature.provenance
    assert spectrum.effective_temperature.status is Status.MEASURED
    # And the title renders it through Parameter.format, so a substitution
    # cannot be printed as a bare number.
    assert "K" in spectrum.title()


def test_a_bare_temperature_is_treated_as_an_assumption():
    """A float handed to a plot is not a catalogue value, and says so."""
    spectrum = spectrum_for(None, temperature_k=6000.0)

    assert spectrum.is_available
    assert spectrum.effective_temperature.status is Status.ASSUMED_FOR_VISUALIZATION
    assert not spectrum.is_scientific
    assert "assumed" in spectrum.title()


def test_an_assumed_temperature_does_not_produce_a_scientific_spectrum():
    """The shape of a Planck curve says nothing about its temperature."""
    spectrum = blackbody_spectrum(
        "probe", assumed(5000.0, u.K, provenance="display-normalisation")
    )

    assert spectrum.is_available  # it has a curve ...
    assert spectrum.status is Status.ASSUMED_FOR_VISUALIZATION
    assert not spectrum.is_scientific  # ... and may not be read as science
    assert spectrum.peak_wavelength.status is Status.ASSUMED_FOR_VISUALIZATION
    assert spectrum.surface_flux.status is Status.ASSUMED_FOR_VISUALIZATION


def test_selection_does_not_mutate_the_star_record(hd80606, trappist1):
    """Building a spectrum is read-only, and repeatable."""
    hot, cool = hd80606.planets[0], trappist1.planets[0]
    before = (hot.host.effective_temperature, cool.host.effective_temperature)

    first = spectrum_for(hot)
    second = spectrum_for(cool)
    again = spectrum_for(hot)

    assert (hot.host.effective_temperature, cool.host.effective_temperature) == before
    assert first.effective_temperature is again.effective_temperature
    assert first.peak_wavelength.value == again.peak_wavelength.value
    assert first.peak_wavelength.value != second.peak_wavelength.value


# ==========================================================================
# Unavailable is a result, not an empty panel
# ==========================================================================


def test_an_unknown_temperature_produces_no_spectrum():
    """No invented curve, and the reason travels."""
    spectrum = blackbody_spectrum("probe", unknown(u.K))

    assert not spectrum.is_available
    assert spectrum.curve is None
    assert spectrum.wavelength is None
    assert spectrum.radiance is None
    assert spectrum.normalized is None
    assert TEFF_NOT_PUBLISHED in spectrum.blockers
    assert not spectrum.peak_wavelength.is_known
    assert not spectrum.surface_flux.is_known
    assert not spectrum.integrated_window_flux().is_known


def test_a_non_positive_temperature_produces_no_spectrum():
    """A bad catalogue row is not a very cold star."""
    for bad in (0.0, -100.0):
        spectrum = blackbody_spectrum("probe", measured(bad, u.K, provenance="bad row"))
        assert not spectrum.is_available
        assert TEFF_NOT_POSITIVE in spectrum.blockers


def test_an_unavailable_spectrum_is_annotated_rather_than_left_blank(axes):
    """An empty panel reads as a broken selection; a reason reads as data."""
    draw_blackbody(axes, None)

    texts = " ".join(t.get_text() for t in axes.texts)
    assert "effective temperature" in texts
    assert not axes.lines


# ==========================================================================
# The domain is closed
# ==========================================================================


@pytest.mark.parametrize("bad", [0.0, -1.0, -5772.0])
def test_a_non_positive_temperature_is_rejected_by_all_three_laws(bad):
    """Planck, Wien and Stefan-Boltzmann must agree on what a temperature is.

    Stefan-Boltzmann used not to check, and ``sigma T^4`` is even: a
    negative temperature returned a perfectly ordinary positive flux.
    """
    with pytest.raises(ValueError, match="positive"):
        planck_spectral_radiance(500.0 * u.nm, bad * u.K)
    with pytest.raises(ValueError, match="positive"):
        wien_peak_wavelength(bad * u.K)
    with pytest.raises(ValueError, match="positive"):
        stefan_boltzmann_flux(bad * u.K)
    with pytest.raises(ValueError, match="positive"):
        blackbody_curve(bad * u.K)

    assert "positive" in TEMPERATURE_MUST_BE_POSITIVE


def test_the_even_fourth_power_trap_is_named():
    """The reason a negative temperature was dangerous is written down."""
    assert "fourth power" in TEMPERATURE_MUST_BE_POSITIVE
    # And the two signs no longer agree about anything.
    positive = stefan_boltzmann_flux(100.0 * u.K)
    assert positive.to_value(u.W / u.m**2) > 0
    with pytest.raises(ValueError):
        stefan_boltzmann_flux(-100.0 * u.K)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_temperature_is_rejected_by_all_three_laws(bad):
    """``T <= 0`` alone is not the check, and cannot be.

    NaN compares false against every operator, so ``if T <= 0`` lets it
    through and a whole spectrum comes back NaN. ``+inf`` is greater than
    zero and gives ``sigma T^4 = inf``. The guard is *finite and positive*,
    and these pin that it stays that way.
    """
    with pytest.raises(ValueError, match="positive"):
        planck_spectral_radiance(500.0 * u.nm, bad * u.K)
    with pytest.raises(ValueError, match="positive"):
        wien_peak_wavelength(bad * u.K)
    with pytest.raises(ValueError, match="positive"):
        stefan_boltzmann_flux(bad * u.K)
    with pytest.raises(ValueError, match="positive"):
        blackbody_curve(bad * u.K)


def test_the_temperature_guard_is_finite_and_positive_together():
    """One table, so the five rejected temperatures cannot drift apart."""
    for bad in (np.nan, np.inf, -np.inf, 0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            stefan_boltzmann_flux(bad * u.K)
    # And the boundary the guard does accept.
    assert stefan_boltzmann_flux(1e-6 * u.K).to_value(u.W / u.m**2) > 0.0


def test_a_non_finite_temperature_produces_no_spectrum():
    """The model layer rejects them too, with a reason rather than a NaN.

    ``Parameter`` already refuses to hold a non-finite measurement - it
    stores ``None`` and reports ``is_known`` False - so a NaN row arrives
    here as an absent temperature and is blocked as one. The finite check
    inside :func:`blackbody_spectrum` is the second line, for a caller that
    builds a Parameter some other way.
    """
    for bad in (np.nan, np.inf, -np.inf):
        teff = measured(bad, u.K, provenance="bad row")
        assert not teff.is_known
        assert teff.value is None

        spectrum = blackbody_spectrum("probe", teff)
        assert not spectrum.is_available
        assert spectrum.blockers == (TEFF_NOT_PUBLISHED,)
        assert not spectrum.integrated_window_flux().is_known

    # A negative one *is* held, and is blocked by the other reason.
    negative = blackbody_spectrum("probe", measured(-100.0, u.K, provenance="bad row"))
    assert negative.blockers == (TEFF_NOT_POSITIVE,)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_an_invalid_wavelength_is_rejected(bad):
    """B_lambda divides by lambda^5, so zero is an infinity."""
    with pytest.raises(ValueError, match="wavelength"):
        planck_spectral_radiance(np.array([bad]) * u.m, SOLAR_TEFF_K * u.K)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_wavelength_range_endpoint_is_rejected(bad):
    """The endpoints get the same finite-and-positive check as the grid."""
    with pytest.raises(ValueError, match="positive"):
        blackbody_curve(SOLAR_TEFF_K * u.K, wavelength_min=bad * u.nm)
    with pytest.raises(ValueError, match="positive"):
        blackbody_curve(SOLAR_TEFF_K * u.K, wavelength_max=bad * u.nm)


def test_an_invalid_wavelength_range_is_rejected():
    """max <= min describes no interval."""
    with pytest.raises(ValueError, match="positive"):
        blackbody_curve(SOLAR_TEFF_K * u.K, wavelength_min=0.0 * u.nm)
    with pytest.raises(ValueError, match="increase"):
        blackbody_curve(
            SOLAR_TEFF_K * u.K, wavelength_min=3000.0 * u.nm, wavelength_max=100.0 * u.nm
        )
    with pytest.raises(ValueError, match="increase"):
        blackbody_curve(
            SOLAR_TEFF_K * u.K, wavelength_min=500.0 * u.nm, wavelength_max=500.0 * u.nm
        )
    assert "lambda^5" in WAVELENGTH_MUST_BE_POSITIVE
    assert "max <= min" in WAVELENGTH_RANGE_MUST_INCREASE


@pytest.mark.parametrize("samples", [0, 1, -3])
def test_an_invalid_sample_count_is_rejected(samples):
    """One point is a value, and zero used to fail inside numpy."""
    with pytest.raises(ValueError, match="two points"):
        blackbody_curve(SOLAR_TEFF_K * u.K, samples=samples)
    assert "fmax" in SAMPLES_MUST_RESOLVE_A_CURVE


def test_the_extreme_wien_tail_is_finite_and_silent():
    """Zero, not NaN, and without a warning from a part nobody looks at.

    At 1 pm the exponent hc/(lambda k T) is of order 10^6, far past the
    largest finite double. The true radiance is below float64's smallest
    normal, so zero is the exact answer - but letting ``expm1`` overflow to
    get there emits a RuntimeWarning from the deep Wien tail.
    """
    lam = np.array([1e-12, 1e-11, 1e-10, 1e-9, 5e-7]) * u.m

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        radiance = planck_spectral_radiance(lam, SOLAR_TEFF_K * u.K)

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert np.all(np.isfinite(radiance.value))
    assert np.all(radiance.value >= 0.0)
    # The deep tail is exactly zero; the visible sample is not.
    assert np.all(radiance.value[:3] == 0.0)
    assert radiance.value[-1] > 0.0
    assert PLANCK_EXPONENT_LIMIT > 0.0


def test_the_long_wavelength_tail_keeps_its_precision():
    """expm1 is used so Rayleigh-Jeans does not cancel to zero."""
    lam = np.array([1e-3, 1e-2, 1e-1]) * u.m
    radiance = planck_spectral_radiance(lam, SOLAR_TEFF_K * u.K)

    assert np.all(radiance.value > 0.0)
    # In the Rayleigh-Jeans limit B ~ lambda^-4, so a decade in wavelength
    # is four decades in radiance.
    ratios = radiance.value[:-1] / radiance.value[1:]
    assert np.allclose(ratios, 1.0e4, rtol=0.02)


# ==========================================================================
# Planck's law, checked against an independent route
# ==========================================================================


def test_planck_has_spectral_radiance_units():
    """W m^-3 sr^-1: per area, per wavelength, per solid angle.

    The steradian is explicit so a later conversion cannot silently turn a
    radiance into a flux.
    """
    radiance = planck_spectral_radiance(500.0 * u.nm, SOLAR_TEFF_K * u.K)
    assert radiance.unit.is_equivalent(u.W / u.m**3 / u.sr)
    assert radiance.unit.physical_type != "dimensionless"


@pytest.mark.parametrize("temperature", [2500.0, 3800.0, SOLAR_TEFF_K, 12000.0])
def test_the_planck_integral_reproduces_stefan_boltzmann(temperature):
    """The independent physics regression the slice turns on.

    ``pi * integral B_lambda dlambda = sigma T^4`` over all wavelengths.
    The two sides share no code: one integrates Planck's law numerically on
    a broad logarithmic grid, the other is a constant times the fourth
    power. Agreement means Planck's law, its units and the steradian
    bookkeeping are all right at once.
    """
    lam = np.logspace(np.log10(1e-9), np.log10(1e-2), 60000) * u.m
    radiance = planck_spectral_radiance(lam, temperature * u.K)

    integrated = integrated_flux_from_radiance(lam, radiance)
    expected = (SIGMA_SB * (temperature * u.K) ** 4).to(u.W / u.m**2)

    assert integrated.to_value(u.W / u.m**2) == pytest.approx(
        expected.to_value(u.W / u.m**2), rel=1e-6
    )
    assert stefan_boltzmann_flux(temperature * u.K).to_value(
        u.W / u.m**2
    ) == pytest.approx(expected.to_value(u.W / u.m**2), rel=1e-12)


def test_the_normalized_curve_may_not_be_integrated():
    """It has the shape of the physical curve and none of its meaning.

    Integrating it would return a number that looks like a flux and
    actually depends on the plot's y-scaling. Requiring radiance units
    makes the mistake impossible rather than merely discouraged.
    """
    spectrum = _spectrum()

    with pytest.raises(ValueError, match="normalised"):
        integrated_flux_from_radiance(spectrum.wavelength, spectrum.normalized)

    assert "y-scaling" in NORMALIZED_IS_NOT_PHYSICAL
    # The physical one is accepted.
    assert integrated_flux_from_radiance(
        spectrum.wavelength, spectrum.radiance
    ).to_value(u.W / u.m**2) > 0.0


def test_the_integration_helper_validates_the_grid_it_is_given():
    """It is public and reusable, so it does not trust its caller.

    The one that matters is the ordering: ``trapezoid`` over a decreasing
    grid integrates backwards and returns a *negative* flux for a star
    radiating perfectly normally, which is a wrong number rather than an
    error.
    """
    spectrum = _spectrum()
    lam = spectrum.wavelength
    radiance = spectrum.radiance

    with pytest.raises(ValueError, match="increasing"):
        integrated_flux_from_radiance(lam[::-1], radiance[::-1])
    assert "negative flux" in WAVELENGTH_GRID_MUST_INCREASE

    # A repeated sample is not strictly increasing either.
    repeated = np.concatenate([lam.value[:3], lam.value[2:3]]) * lam.unit
    with pytest.raises(ValueError, match="increasing"):
        integrated_flux_from_radiance(repeated, radiance[:4])

    with pytest.raises(ValueError, match="shape"):
        integrated_flux_from_radiance(lam[:-1], radiance)
    with pytest.raises(ValueError, match="two points"):
        integrated_flux_from_radiance(lam[:1], radiance[:1])
    with pytest.raises(ValueError, match="wavelength"):
        integrated_flux_from_radiance(lam * 0.0, radiance)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_the_integration_helper_rejects_non_finite_radiance(bad):
    """A NaN poisons the integral; an inf returns one. Neither is a flux."""
    spectrum = _spectrum()
    values = spectrum.radiance.value.copy()
    values[10] = bad
    poisoned = values * spectrum.radiance.unit

    with pytest.raises(ValueError, match="finite"):
        integrated_flux_from_radiance(spectrum.wavelength, poisoned)
    assert "NaN" in RADIANCE_MUST_BE_FINITE


def test_a_decreasing_grid_never_silently_returns_a_negative_flux():
    """The failure mode the ordering check exists to prevent."""
    spectrum = _spectrum()
    backwards = np.trapezoid(
        spectrum.radiance.value[::-1], spectrum.wavelength.value[::-1]
    )
    assert backwards < 0.0  # what an unvalidated helper would have returned

    with pytest.raises(ValueError, match="increasing"):
        integrated_flux_from_radiance(
            spectrum.wavelength[::-1], spectrum.radiance[::-1]
        )


def test_normalizing_does_not_mutate_the_physical_radiance():
    """Two products, not one product and a view of it."""
    spectrum = _spectrum()

    assert spectrum.normalized.max() == pytest.approx(1.0, abs=1e-12)
    assert spectrum.radiance.max().to_value(u.W / u.m**3 / u.sr) > 1.0
    assert spectrum.normalized.max() != spectrum.radiance.max().value

    # The normalised array is dimensionless; the physical one is not.
    assert u.Quantity(spectrum.normalized).unit.physical_type == "dimensionless"
    assert spectrum.radiance.unit.is_equivalent(u.W / u.m**3 / u.sr)

    # And the shape is preserved exactly: same curve, different scale.
    ratio = spectrum.radiance.value / spectrum.normalized.max()
    assert np.allclose(
        spectrum.normalized,
        spectrum.radiance.value / spectrum.radiance.value.max(),
        rtol=1e-12,
    )
    assert ratio.max() > 0.0


def test_the_sampled_window_integral_is_not_called_the_bolometric_flux():
    """The window truncates both tails, and the model says so.

    Reporting the integral of a 100-3000 nm window as *the* bolometric flux
    would be wrong by whatever the tails hold - and for a cool star that is
    most of the energy.
    """
    hot = _spectrum(12000.0)
    windowed = hot.integrated_window_flux()
    whole = hot.surface_flux

    assert windowed.is_known and whole.is_known
    assert windowed.value < whole.value
    assert "sampled window" in windowed.note
    assert "not bolometric" in windowed.note
    assert "surface" in whole.note


def test_no_finite_window_integral_is_named_bolometric():
    """The terminology contract: bolometric means the *whole* spectrum.

    A finite-window integral is named for its window. Both of the old names
    - ``BlackbodySpectrum.bolometric_flux`` and
    ``radiation.bolometric_flux_from_radiance`` - returned the integral of
    whatever grid they were handed, so neither may come back.
    """
    from astro_explorer.physics import radiation

    assert not hasattr(BlackbodySpectrum, "bolometric_flux")
    assert not hasattr(radiation, "bolometric_flux_from_radiance")

    windowed = [
        (BlackbodySpectrum, "integrated_window_flux"),
        (radiation, "integrated_flux_from_radiance"),
    ]
    for owner, name in windowed:
        assert hasattr(owner, name)
        assert "bolometric" not in name

    # And the one name that does say bolometric is sigma T^4.
    assert "bolometric" in stefan_boltzmann_flux.__doc__.lower()
    assert "whole" in stefan_boltzmann_flux.__doc__.lower()


@pytest.mark.parametrize("temperature", [2500.0, SOLAR_TEFF_K, 12000.0])
def test_sigma_t4_is_the_total_bolometric_surface_flux(temperature):
    """``sigma T^4`` is the whole spectrum, by definition and by name."""
    spectrum = _spectrum(temperature)
    expected = (SIGMA_SB * (temperature * u.K) ** 4).to_value(u.W / u.m**2)

    assert spectrum.surface_flux.value == pytest.approx(expected, rel=1e-12)
    assert "bolometric" in spectrum.surface_flux.note
    assert "not the flux received at Earth" in spectrum.surface_flux.note
    assert stefan_boltzmann_flux(
        temperature * u.K
    ).to_value(u.W / u.m**2) == pytest.approx(expected, rel=1e-12)


def test_widening_the_window_approaches_sigma_t4():
    """The finite integral converges on the bolometric flux, monotonically.

    This is the whole reason the two names must differ: they are the same
    number only in the limit, and the default 100-3000 nm window is nowhere
    near it for a cool star.
    """
    total = stefan_boltzmann_flux(SOLAR_TEFF_K * u.K).to_value(u.W / u.m**2)

    windows = [
        (100.0 * u.nm, 3000.0 * u.nm),
        (10.0 * u.nm, 30000.0 * u.nm),
        (1.0 * u.nm, 300000.0 * u.nm),
    ]
    fractions = []
    for low, high in windows:
        spectrum = _spectrum(
            SOLAR_TEFF_K, wavelength_min=low, wavelength_max=high, samples=200000
        )
        fractions.append(spectrum.integrated_window_flux().value / total)

    assert fractions == sorted(fractions)
    assert all(f < 1.0 + 1e-6 for f in fractions)
    assert fractions[0] < 0.999
    assert fractions[-1] == pytest.approx(1.0, rel=1e-4)


def test_a_truncated_cool_star_window_stays_below_the_surface_flux():
    """A 2500 K star radiates most of its energy past 3000 nm.

    The default window keeps the visible, and the infrared it drops is not
    a rounding error - which is exactly what calling the window integral
    "bolometric" would hide.
    """
    cool = _spectrum(2500.0)
    windowed = cool.integrated_window_flux().value
    total = cool.surface_flux.value

    assert 0.0 < windowed < total
    # The dropped infrared is percent-scale, not a rounding error.
    assert windowed / total < 0.9

    # Narrow the window to the visible and most of the star disappears -
    # the number is still an integral, and still must not be called
    # bolometric.
    visible = _spectrum(
        2500.0, wavelength_min=VISIBLE_BAND[0], wavelength_max=VISIBLE_BAND[1]
    )
    assert visible.integrated_window_flux().value / visible.surface_flux.value < 0.05
    assert visible.surface_flux.value == pytest.approx(total, rel=1e-12)


# ==========================================================================
# Wien's law: analytic, not sampled
# ==========================================================================


def test_wien_law_holds_exactly():
    """``lambda_max * T = b``, at every temperature."""
    for temperature in (1000.0, SOLAR_TEFF_K, 40000.0):
        peak = wien_peak_wavelength(temperature * u.K)
        product = (peak * temperature * u.K).to(u.m * u.K)
        assert product.value == pytest.approx(B_WIEN.to_value(u.m * u.K), rel=1e-12)


def test_the_solar_peak_is_about_502_nanometres():
    """5772 K peaks in the green, which is the number to remember."""
    spectrum = _spectrum(SOLAR_TEFF_K)
    peak_nm = spectrum.peak_wavelength.value_in(u.nm)

    assert peak_nm == pytest.approx(502.0, abs=1.0)
    # And it is inside the visible band, as it must be for the Sun.
    assert VISIBLE_BAND[0].to_value(u.nm) < peak_nm < VISIBLE_BAND[1].to_value(u.nm)


def test_a_hotter_star_shifts_blue_and_a_cooler_one_red():
    """Wien's law is inverse, so the ordering is strict."""
    peaks = [_spectrum(t).peak_wavelength.value_in(u.nm) for t in (3000.0, SOLAR_TEFF_K, 12000.0)]

    assert peaks[0] > peaks[1] > peaks[2]
    # Doubling the temperature halves the peak wavelength.
    assert _spectrum(6000.0).peak_wavelength.value_in(u.nm) == pytest.approx(
        2.0 * _spectrum(12000.0).peak_wavelength.value_in(u.nm), rel=1e-12
    )


def test_the_displayed_peak_does_not_move_with_sample_density():
    """It is Wien's law, not the sampled argmax.

    A coarse grid moves an argmax and does not move the physics. If the
    displayed peak came from the samples, this is where it would wobble.
    """
    peaks = []
    argmaxes = []
    for samples in (12, 51, 200, DEFAULT_SAMPLES, 4000):
        spectrum = _spectrum(SOLAR_TEFF_K, samples=samples)
        peaks.append(spectrum.peak_wavelength.value_in(u.nm))
        argmaxes.append(
            float(spectrum.wavelength.to_value(u.nm)[np.argmax(spectrum.radiance.value)])
        )

    assert np.allclose(peaks, peaks[0], rtol=1e-12), peaks
    # The argmax really does move, which is why it is not what is shown.
    assert max(argmaxes) - min(argmaxes) > 10.0, argmaxes
    assert "analytic" in _spectrum().peak_wavelength.note


def test_the_curve_peaks_near_the_analytic_wien_wavelength():
    """The two must still agree once the grid is fine enough."""
    spectrum = _spectrum(SOLAR_TEFF_K, samples=20000)
    sampled = float(
        spectrum.wavelength.to_value(u.nm)[np.argmax(spectrum.radiance.value)]
    )
    assert sampled == pytest.approx(spectrum.peak_wavelength.value_in(u.nm), rel=1e-3)


# ==========================================================================
# It always says what it is
# ==========================================================================


def test_the_model_identity_is_ideal_blackbody():
    spectrum = _spectrum()
    assert spectrum.model is SpectrumModel.IDEAL_BLACKBODY
    assert spectrum.label == "Ideal blackbody approximation"
    assert "Ideal blackbody" in spectrum.title()


def test_the_caveat_is_available_even_when_the_spectrum_is_not():
    """A figure cannot drop the sentence by taking the unavailable branch."""
    for spectrum in (_spectrum(), blackbody_spectrum("probe", unknown(u.K))):
        assert "absorption lines" in spectrum.caveat
        assert "atmosphere-dependent" in spectrum.caveat
        assert any("Caveat" in line for line in spectrum.describe())


def test_the_caveat_reaches_the_figure_in_both_branches(axes, hd80606):
    for record in (hd80606.planets[0], None):
        draw_blackbody(axes, record)
        texts = " ".join(t.get_text() for t in axes.texts)
        assert "absorption lines" in texts


def test_the_caveat_says_surface_radiation_not_an_earth_observation():
    """A blackbody curve is what leaves the star, not what arrives here.

    Radius, distance and interstellar extinction all stand between the two,
    and none of them is in this model.
    """
    for spectrum in (_spectrum(), blackbody_spectrum("probe", unknown(u.K))):
        caveat = spectrum.caveat
        assert "stellar surface" in caveat
        assert "not the spectrum" in caveat and "received at Earth" in caveat
        assert "extinction" in caveat


def test_the_surface_disclosure_reaches_the_figure_in_both_branches(axes, hd80606):
    for record in (hd80606.planets[0], None):
        draw_blackbody(axes, record)
        texts = " ".join(t.get_text() for t in axes.texts)
        assert "received at Earth" in texts
        assert "stellar surface" in texts


def test_no_label_calls_the_curve_an_observed_or_earth_received_flux(axes, hd80606):
    """The words belong to a quantity this panel does not compute."""
    draw_blackbody(axes, hd80606.planets[0])

    labels = " ".join(
        [axes.get_title(), axes.get_xlabel(), axes.get_ylabel()]
        + [t.get_text() for t in axes.texts]
        + [t.get_text() for t in axes.get_legend().get_texts()]
    ).lower()

    assert "observed flux" not in labels
    assert "flux at earth" not in labels
    assert "apparent" not in labels
    # "received at Earth" appears only inside the sentence that denies it.
    for fragment in labels.split("received at earth")[:-1]:
        assert fragment.rstrip().endswith("not the spectrum")


def test_the_spectrum_description_separates_surface_from_observer():
    lines = " ".join(_spectrum().describe())

    assert "Surface flux" in lines
    assert "total bolometric" in lines
    assert "not at Earth" in lines


def test_the_y_axis_is_not_called_a_flux(axes, hd80606):
    """The drawn curve is normalised; naming it a flux would promote it."""
    draw_blackbody(axes, hd80606.planets[0])

    label = axes.get_ylabel()
    assert "Relative" in label
    assert "normalised" in label.lower()
    assert "flux" not in label.lower()
    assert label == NORMALIZED_AXIS_LABEL


def test_the_visible_band_overlay_changes_no_science(axes, hd80606):
    """It is an annotation, and nothing computes from it."""
    record = hd80606.planets[0]
    before = spectrum_for(record)
    draw_blackbody(axes, record)
    after = spectrum_for(record)

    assert before.peak_wavelength.value == after.peak_wavelength.value
    assert np.array_equal(before.radiance.value, after.radiance.value)
    assert np.array_equal(before.normalized, after.normalized)

    # The band is drawn, and its edges are not used by the model.
    code = _code_only(SRC / "physics" / "blackbody_spectrum.py")
    assert "VISIBLE_BAND" in code
    assert code.count("VISIBLE_BAND") == 1, "the model must only define it"


# ==========================================================================
# The plot owns no science, and the runtime opens no socket
# ==========================================================================


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = path.relative_to(SRC).parts[:-1]
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ["astro_explorer", *package]
                trimmed = base[: len(base) - node.level + 1]
                modules.add(".".join(trimmed + ([node.module] if node.module else [])))
            elif node.module:
                modules.add(node.module)
    return modules


def test_the_plot_does_not_reimplement_planck_or_wien():
    """One Planck's law, one Wien's law, both in the radiation core."""
    code = _code_only(SRC / "ui" / "plots" / "blackbody.py")

    for forbidden in ("expm1", "H_PLANCK", "K_BOLTZMANN", "B_WIEN", "SIGMA_SB"):
        assert forbidden not in code, forbidden
    assert "blackbody_spectrum" in code


def test_the_renderer_does_not_import_blackbody_science():
    """The 3D renderer draws; it does not own a stellar spectrum."""
    for path in sorted((SRC / "rendering").rglob("*.py")):
        for module in _imported_modules(path):
            assert "blackbody" not in module, path.name
            assert "radiation" not in module, path.name


def test_the_spectrum_model_stays_in_the_physics_layer():
    modules = _imported_modules(SRC / "physics" / "blackbody_spectrum.py")
    for module in modules:
        assert not module.startswith("astro_explorer.data"), module
        assert not module.startswith("astro_explorer.ui"), module
        assert not module.startswith("astro_explorer.rendering"), module


def test_the_spectrum_performs_no_network_access(monkeypatch, catalog):
    """Not "does not need" - cannot."""
    import socket

    def forbidden(*args, **kwargs):
        raise AssertionError("the spectrum path must not open a socket")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    figure, ax = plt.subplots()
    try:
        for host in ("HD 80606", "TRAPPIST-1", "Kepler-11"):
            record = build_slice(host, catalog).planets[0]
            assert spectrum_for(record).is_available
            draw_blackbody(ax, record)
    finally:
        plt.close(figure)


def test_every_snapshot_host_has_a_spectrum_or_says_why(catalog):
    """The whole snapshot, swept, with no silent blanks."""
    for host in ("HD 80606", "HD 219134", "K2-18", "Kepler-11", "TRAPPIST-1", "WASP-39"):
        record = build_slice(host, catalog).planets[0]
        spectrum = spectrum_for(record)
        assert spectrum.is_available or spectrum.blockers, host
        if spectrum.is_available:
            assert spectrum.peak_wavelength.value_in(u.nm) > 0.0, host
            assert spectrum.surface_flux.value_in(u.W / u.m**2) > 0.0, host
            assert np.all(np.isfinite(spectrum.radiance.value)), host
