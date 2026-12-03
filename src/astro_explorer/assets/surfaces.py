"""Surface appearance archetypes, in the manner of NASA's Eyes on Exoplanets.

No exoplanet in the catalogue has been imaged well enough to map, so every
texture drawn for one is a visualisation. What this module decides is
*which* visualisation, and it decides it from published or derived
parameters and nothing else:

1. **Size class** - :func:`astro_explorer.classification.traditional.classify`,
   the same terrestrial / super-Earth / sub-Neptune / Neptune-like / gas
   giant scheme the rest of the application names planets by (NASA's four
   planet types, with the Fulton et al. 2017 radius valley as the rocky
   boundary). A planet with no radius is a giant only on a giant's mass,
   exactly as there.
2. **Temperature** - the equilibrium temperature, published or derived
   from the stellar luminosity and the orbit (``PlanetRecord`` already
   chooses between the two and records which).

Giant planets follow the Sudarsky classes (Sudarsky, Burrows & Pinto 2000,
ApJ 538, 885; Sudarsky, Burrows & Hubeny 2003, ApJ 588, 1121), which predict
the dominant cloud deck - and with it the colour - from temperature. That
is a model, not an observation, but it is a published one. The rocky and
icy archetypes are display choices: rock that is dark when scorched, glows
where it is above the silicate solidus, and is ice-covered when cold. No
archetype adds oceans, continents, vegetation or clouds of water to a rocky
planet, because nothing in the catalogue says any of them exist.

The palette values are indicative display colours, chosen for legibility,
in the same spirit as :mod:`astro_explorer.assets.procedural`.

Every :class:`SurfaceAppearance` carries an :class:`AssetType` and a
``basis`` sentence, and the inspector shows both, so a texture can never be
read as a picture of the planet.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum

import astropy.units as u
import numpy as np

from ..classification.traditional import SizeClass, ThermalClass, classify
from ..provenance import Parameter
from .manifest import AssetType
from .procedural import blackbody_rgb

__all__ = [
    "SurfaceArchetype",
    "SurfacePattern",
    "SurfaceAppearance",
    "SUDARSKY_BOUNDARIES",
    "SILICATE_SOLIDUS_K",
    "surface_appearance",
    "surface_seed",
]


class SurfacePattern(str, Enum):
    """The texture generator a surface is baked with.

    These are the only names the renderer ever sees: a pattern and some
    numbers, never a temperature or a size class.
    """

    BANDED = "banded"
    ICE_GIANT = "ice_giant"
    HAZE = "haze"
    ROCKY = "rocky"
    ICY = "icy"
    LAVA = "lava"
    PLAIN = "plain"


class SurfaceArchetype(str, Enum):
    """What the texture is meant to represent, in words."""

    SUDARSKY_I = "Sudarsky class I giant - ammonia clouds"
    SUDARSKY_II = "Sudarsky class II giant - water clouds"
    SUDARSKY_III = "Sudarsky class III giant - cloudless"
    SUDARSKY_IV = "Sudarsky class IV giant - alkali metals"
    SUDARSKY_V = "Sudarsky class V giant - silicate clouds"
    GIANT_UNKNOWN_T = "Gas giant - temperature unknown"
    ICE_GIANT = "Neptune-like - methane-blue envelope"
    HAZY_SUBNEPTUNE = "Neptune-like - hazy envelope"
    HOT_SUBNEPTUNE = "Neptune-like - hot hazy envelope"
    NEPTUNE_UNKNOWN_T = "Neptune-like - temperature unknown"
    FROZEN_ROCK = "Rocky - ice-covered"
    BARE_ROCK = "Rocky - bare rock"
    SCORCHED_ROCK = "Rocky - scorched"
    LAVA_WORLD = "Rocky - partly molten (lava world)"
    MAGMA_OCEAN = "Rocky - magma ocean"
    ROCK_UNKNOWN_T = "Rocky - temperature unknown"
    UNKNOWN = "Unknown size - generic placeholder"


#: Upper equilibrium-temperature bounds (K) of Sudarsky classes I-IV. The
#: papers give characteristic ranges with gaps between them; these put the
#: boundaries in the gaps so every temperature has exactly one class.
SUDARSKY_BOUNDARIES = (
    (150.0, SurfaceArchetype.SUDARSKY_I),
    (350.0, SurfaceArchetype.SUDARSKY_II),
    (800.0, SurfaceArchetype.SUDARSKY_III),
    (1400.0, SurfaceArchetype.SUDARSKY_IV),
)

#: Roughly where basaltic rock starts to melt. Above it a rocky planet's
#: day side may be partly molten (55 Cancri e, Kepler-10 b, CoRoT-7 b).
SILICATE_SOLIDUS_K = 1400.0

#: Above this the substellar hemisphere of a rocky planet is expected to be
#: a magma ocean.
MAGMA_OCEAN_K = 2000.0

#: Below this a bare rocky surface is drawn ice-covered; it is the same cold
#: boundary the traditional classifier uses.
FROZEN_K = 180.0

#: Below this bare rock is drawn unscorched.
SCORCHED_K = 700.0

#: Neptune-like planets colder than this are drawn methane-blue, warmer ones
#: hazy (photochemical haze, as inferred for GJ 1214 b and K2-18 b).
METHANE_BLUE_K = 250.0


Color = tuple[float, float, float]


@dataclass(frozen=True)
class SurfaceAppearance:
    """How one planet's surface is drawn, and why.

    Everything after ``basis`` is a display parameter for the renderer.
    """

    archetype: SurfaceArchetype
    pattern: SurfacePattern
    asset_type: AssetType
    basis: str
    seed: int
    palette: tuple[Color, Color, Color]
    band_frequency: float = 0.0
    contrast: float = 0.5
    turbulence: float = 0.4
    features: float = 0.3
    emission_color: Color = (0.0, 0.0, 0.0)
    emission: float = 0.0
    haze_color: Color = (0.0, 0.0, 0.0)
    haze: float = 0.0
    night_glow: float = 0.0

    @property
    def badge(self) -> str:
        return self.asset_type.badge

    @property
    def label(self) -> str:
        return self.archetype.value


def surface_seed(identity: str) -> int:
    """A stable per-planet seed, independent of Python's hash randomisation.

    Two runs, two machines and two Python versions draw the same planet the
    same way; two planets of the same archetype still look different.
    """
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _numeric(value, unit):
    if isinstance(value, Parameter):
        return value.value_in(unit)
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _glow(temperature: float) -> Color:
    """Display colour of thermal emission at ``temperature``."""
    return blackbody_rgb(temperature)


# -- giants ---------------------------------------------------------------
_GIANT_PALETTES: dict[SurfaceArchetype, tuple[Color, Color, Color]] = {
    # zones, belts, storms
    SurfaceArchetype.SUDARSKY_I: ((0.86, 0.78, 0.63), (0.62, 0.46, 0.33), (0.78, 0.50, 0.34)),
    SurfaceArchetype.SUDARSKY_II: ((0.94, 0.94, 0.92), (0.78, 0.79, 0.80), (0.88, 0.86, 0.80)),
    SurfaceArchetype.SUDARSKY_III: ((0.30, 0.48, 0.80), (0.18, 0.30, 0.62), (0.46, 0.64, 0.88)),
    SurfaceArchetype.SUDARSKY_IV: ((0.22, 0.24, 0.32), (0.13, 0.14, 0.21), (0.36, 0.30, 0.32)),
    SurfaceArchetype.SUDARSKY_V: ((0.62, 0.55, 0.50), (0.42, 0.33, 0.30), (0.74, 0.60, 0.48)),
    SurfaceArchetype.GIANT_UNKNOWN_T: ((0.74, 0.70, 0.62), (0.56, 0.52, 0.46), (0.66, 0.60, 0.52)),
}


def _giant(teq, seed, basis) -> SurfaceAppearance:
    if teq is None:
        archetype = SurfaceArchetype.GIANT_UNKNOWN_T
    else:
        archetype = next(
            (cls for bound, cls in SUDARSKY_BOUNDARIES if teq < bound),
            SurfaceArchetype.SUDARSKY_V,
        )
    palette = _GIANT_PALETTES[archetype]
    # Close-in giants are expected to be tidally locked and slow rotators,
    # with a few broad jets rather than Jupiter's many narrow belts. This
    # changes the look, not any value.
    hot = teq is not None and teq >= 800.0
    emission = 0.0
    night_glow = 0.0
    emission_color: Color = (0.0, 0.0, 0.0)
    if teq is not None and teq >= 1400.0:
        emission_color = _glow(teq)
        night_glow = float(np.clip((teq - 1400.0) / 1600.0, 0.0, 1.0)) * 0.9
        emission = float(np.clip((teq - 2000.0) / 4000.0, 0.0, 0.3))
    return SurfaceAppearance(
        archetype=archetype,
        pattern=SurfacePattern.BANDED,
        asset_type=AssetType.SCIENTIFIC_PROCEDURAL,
        basis=basis,
        seed=seed,
        palette=palette,
        band_frequency=5.0 if hot else 13.0,
        contrast=0.35 if archetype is SurfaceArchetype.SUDARSKY_II else 0.65,
        turbulence=0.55 if not hot else 0.4,
        features=0.25 if hot else 0.6,
        emission_color=emission_color,
        emission=emission,
        haze_color=tuple(min(1.0, c * 1.1 + 0.05) for c in palette[0]),
        haze=0.45,
        night_glow=night_glow,
    )


# -- Neptune-like ---------------------------------------------------------
def _neptune(size, teq, seed, basis) -> SurfaceAppearance:
    small = size is SizeClass.SUB_NEPTUNE
    if teq is None:
        archetype = SurfaceArchetype.NEPTUNE_UNKNOWN_T
        palette = ((0.56, 0.66, 0.74), (0.46, 0.56, 0.66), (0.66, 0.74, 0.80))
        pattern = SurfacePattern.HAZE
    elif teq < METHANE_BLUE_K:
        archetype = SurfaceArchetype.ICE_GIANT
        palette = (
            ((0.48, 0.78, 0.86), (0.38, 0.68, 0.80), (0.86, 0.94, 0.96))
            if small
            else ((0.24, 0.44, 0.86), (0.16, 0.32, 0.70), (0.80, 0.88, 0.98))
        )
        pattern = SurfacePattern.ICE_GIANT
    elif teq < 1000.0:
        archetype = SurfaceArchetype.HAZY_SUBNEPTUNE
        palette = ((0.78, 0.74, 0.64), (0.66, 0.62, 0.54), (0.86, 0.82, 0.72))
        pattern = SurfacePattern.HAZE
    else:
        archetype = SurfaceArchetype.HOT_SUBNEPTUNE
        palette = ((0.52, 0.44, 0.40), (0.40, 0.33, 0.30), (0.62, 0.52, 0.46))
        pattern = SurfacePattern.HAZE
    glow = teq is not None and teq >= 1400.0
    return SurfaceAppearance(
        archetype=archetype,
        pattern=pattern,
        asset_type=AssetType.SCIENTIFIC_PROCEDURAL,
        basis=basis,
        seed=seed,
        palette=palette,
        band_frequency=7.0,
        contrast=0.4 if pattern is SurfacePattern.HAZE else 0.35,
        turbulence=0.3,
        features=0.35,
        emission_color=_glow(teq) if glow else (0.0, 0.0, 0.0),
        haze_color=tuple(min(1.0, c * 1.15 + 0.08) for c in palette[0]),
        haze=0.6,
        night_glow=float(np.clip((teq - 1400.0) / 1600.0, 0.0, 0.8)) if glow else 0.0,
    )


# -- rocky ----------------------------------------------------------------
def _rocky(teq, seed, basis) -> SurfaceAppearance:
    if teq is None:
        return SurfaceAppearance(
            archetype=SurfaceArchetype.ROCK_UNKNOWN_T,
            pattern=SurfacePattern.ROCKY,
            asset_type=AssetType.SCIENTIFIC_PROCEDURAL,
            basis=basis,
            seed=seed,
            palette=((0.52, 0.50, 0.48), (0.36, 0.35, 0.34), (0.66, 0.64, 0.60)),
            contrast=0.6,
            features=0.6,
        )
    if teq < FROZEN_K:
        return SurfaceAppearance(
            archetype=SurfaceArchetype.FROZEN_ROCK,
            pattern=SurfacePattern.ICY,
            asset_type=AssetType.SCIENTIFIC_PROCEDURAL,
            basis=basis,
            seed=seed,
            palette=((0.90, 0.92, 0.94), (0.70, 0.78, 0.86), (0.62, 0.50, 0.42)),
            contrast=0.5,
            features=0.5,
        )
    if teq < SCORCHED_K:
        return SurfaceAppearance(
            archetype=SurfaceArchetype.BARE_ROCK,
            pattern=SurfacePattern.ROCKY,
            asset_type=AssetType.SCIENTIFIC_PROCEDURAL,
            basis=basis,
            seed=seed,
            palette=((0.62, 0.52, 0.42), (0.40, 0.34, 0.30), (0.74, 0.66, 0.56)),
            contrast=0.65,
            features=0.7,
        )
    if teq < SILICATE_SOLIDUS_K:
        return SurfaceAppearance(
            archetype=SurfaceArchetype.SCORCHED_ROCK,
            pattern=SurfacePattern.ROCKY,
            asset_type=AssetType.SCIENTIFIC_PROCEDURAL,
            basis=basis,
            seed=seed,
            palette=((0.36, 0.30, 0.28), (0.20, 0.17, 0.16), (0.50, 0.42, 0.36)),
            contrast=0.6,
            features=0.5,
        )
    magma = teq >= MAGMA_OCEAN_K
    return SurfaceAppearance(
        archetype=SurfaceArchetype.MAGMA_OCEAN if magma else SurfaceArchetype.LAVA_WORLD,
        pattern=SurfacePattern.LAVA,
        asset_type=AssetType.SCIENTIFIC_PROCEDURAL,
        basis=basis,
        seed=seed,
        palette=((0.16, 0.13, 0.12), (0.08, 0.07, 0.07), (0.30, 0.24, 0.22)),
        # How much of the surface is melt.
        contrast=0.65 if magma else 0.3,
        turbulence=0.5,
        features=0.5,
        emission_color=_glow(max(teq, 1700.0)),
        emission=1.0 if magma else 0.8,
        night_glow=0.0,
    )


def surface_appearance(
    radius_earth: Parameter | float | None,
    equilibrium_temperature: Parameter | float | None,
    mass_earth: Parameter | float | None = None,
    *,
    identity: str = "",
) -> SurfaceAppearance:
    """Choose a surface archetype from size and temperature.

    ``identity`` (a stable planet id or name) seeds the pattern so the same
    planet always gets the same texture and two planets of one archetype
    still differ. It plays no part in choosing the archetype.
    """
    teq = _numeric(equilibrium_temperature, u.K)
    mass_e = _numeric(mass_earth, u.M_earth)
    mass_j = None if mass_e is None else float((mass_e * u.M_earth).to_value(u.M_jup))
    seed = surface_seed(identity)

    classification = classify(radius_earth, teq, mass_j)
    size = classification.size
    basis = classification.basis or "no basis recorded"
    if isinstance(equilibrium_temperature, Parameter) and equilibrium_temperature.is_known:
        status = getattr(equilibrium_temperature.status, "name", "")
        if status and status != "MEASURED":
            basis += " ({0})".format(status.lower().replace("_", " "))

    if size is SizeClass.UNKNOWN:
        return SurfaceAppearance(
            archetype=SurfaceArchetype.UNKNOWN,
            pattern=SurfacePattern.PLAIN,
            asset_type=AssetType.GENERIC_CLASS,
            basis=basis,
            seed=seed,
            palette=((0.55, 0.56, 0.58), (0.48, 0.49, 0.51), (0.60, 0.61, 0.63)),
            contrast=0.15,
            turbulence=0.1,
            features=0.0,
        )
    if size is SizeClass.GAS_GIANT:
        return _giant(teq, seed, basis)
    if size in (SizeClass.SUB_NEPTUNE, SizeClass.NEPTUNE_LIKE):
        return _neptune(size, teq, seed, basis)
    # Terrestrial and super-Earth.
    assert classification.thermal is ThermalClass.UNKNOWN or teq is not None
    return _rocky(teq, seed, basis)


def surface_for_record(record) -> SurfaceAppearance:
    """The appearance of a ``PlanetRecord``-like object.

    The scene builder and the inspector both call this, so the texture on
    screen and the sentence explaining it can never disagree.
    """
    identity = str(record.entity_id) if getattr(record, "entity_id", None) else record.name
    return surface_appearance(
        record.radius_earth,
        record.equilibrium_temperature,
        record.mass_earth,
        identity=identity,
    )


__all__ += ["surface_for_record"]
