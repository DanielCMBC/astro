"""Body labels composited onto a rendered frame (review section 15).

Placement is computed by
:meth:`~astro_explorer.rendering.renderer.SceneDescription.project_labels`,
which needs only the camera; this module turns those screen positions into
pixels. Drawing text is deliberately kept out of the GL backend: a text
atlas would tie the renderer to a font, and the same placements have to
serve a Qt overlay later.

Collision handling is intentionally simple - nearest label wins, farther
ones that would overlap are dropped. A crowded system like TRAPPIST-1 is
better read with three legible labels than seven illegible ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

__all__ = ["LabelStyle", "draw_labels", "resolve_collisions"]


@dataclass(frozen=True)
class LabelStyle:
    """How labels are drawn onto a frame."""

    color: tuple[int, int, int] = (222, 232, 248)
    halo: tuple[int, int, int] = (4, 6, 12)
    offset: tuple[int, int] = (9, -6)
    font_size: int = 13
    #: Minimum gap between two label anchors, in pixels.
    min_separation: int = 26
    #: Draw a short leader from the body to its text.
    leader: bool = True
    #: Most labels drawn after collision handling, priority first and then
    #: nearest. ``None`` draws every survivor. The full-archive
    #: neighbourhood leaves a few hundred non-overlapping candidates in
    #: view, which is unreadable as well as slow.
    max_labels: int | None = None


def resolve_collisions(placements, min_separation: int, limit: int | None = None):
    """Keep the nearest label wherever two would overlap.

    ``placements`` must already be sorted nearest-first, which is what
    ``project_labels`` returns. With ``limit``, stop once that many are
    kept: the input is in priority order, so nothing later could displace
    them.
    """
    kept: list = []
    for placement in placements:
        if limit is not None and len(kept) >= limit:
            break
        x, y = placement[1], placement[2]
        if any(
            abs(x - other[1]) < min_separation and abs(y - other[2]) < min_separation
            for other in kept
        ):
            continue
        kept.append(placement)
    return kept


@lru_cache(maxsize=16)
def _font(size: int):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_masks(text: str, size: int):
    """Coverage masks for one string's halo and body, rasterised once.

    Rasterising text costs milliseconds per call, and the halo used to take
    four more, so drawing every label and header line afresh each frame
    cost seconds with the full archive. The glyphs are rasterised once; the
    halo is the four one-pixel shifts of that same mask, combined the way
    four successive blended draws combine (``1 - prod(1 - m)``), so filling
    through these masks matches drawing the text directly, to rounding.
    """
    from PIL import Image, ImageDraw

    font = _font(size)
    left, top, right, bottom = font.getbbox(text)
    width, height = right - left + 2, bottom - top + 2

    body = Image.new("L", (width, height), 0)
    ImageDraw.Draw(body).text((1 - left, 1 - top), text, font=font, fill=255)

    coverage = np.asarray(body, dtype=np.float64) / 255.0
    padded = np.pad(coverage, 1)
    clear = np.ones_like(coverage)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        clear *= 1.0 - padded[1 - dy : 1 - dy + height, 1 - dx : 1 - dx + width]
    halo = Image.fromarray(np.rint((1.0 - clear) * 255.0).astype(np.uint8), mode="L")
    return halo, body, (left - 1, top - 1)


#: Body labels: short, and the same names recur frame after frame.
_label_masks = lru_cache(maxsize=8192)(_build_masks)

#: Header lines: wide, and a playing clock changes them every frame, so only
#: the recent few are kept rather than letting stale ones pile up.
_header_masks = lru_cache(maxsize=64)(_build_masks)


def _paste_text(
    picture, text: str, x: float, y: float, size: int, color, halo_color, masks=_label_masks
) -> None:
    """Draw haloed text at ``(x, y)`` through cached masks."""
    halo, body, (dx, dy) = masks(text, size)
    left, top = int(round(x)) + dx, int(round(y)) + dy
    box = (left, top, left + halo.width, top + halo.height)
    picture.paste(halo_color, box, halo)
    picture.paste(color, box, body)


def draw_labels(
    image: np.ndarray,
    placements,
    style: LabelStyle | None = None,
    *,
    header: list[str] | None = None,
) -> np.ndarray:
    """Composite labels, and an optional header block, onto a frame.

    Returns a new ``(H, W, 3)`` uint8 array; the input is not modified.
    Requires Pillow; raises ImportError if it is absent, because a caller
    asking for labels should be told rather than silently given none.
    """
    from PIL import Image, ImageDraw

    style = style or LabelStyle()
    picture = Image.fromarray(np.ascontiguousarray(image)).convert("RGB")
    draw = ImageDraw.Draw(picture)

    limit = None if style.max_labels is None else max(0, style.max_labels)
    kept = resolve_collisions(placements, style.min_separation, limit)
    for placement in kept:
        label, x, y = placement[0], placement[1], placement[2]
        screen_radius = placement[4] if len(placement) > 4 else 0.0
        # Clear the body itself, so a large host star is not written over.
        text_x = x + style.offset[0] + max(0.0, screen_radius)
        text_y = y + style.offset[1]

        if style.leader:
            draw.line(
                [(x, y), (text_x - 2, text_y + style.font_size * 0.6)],
                fill=style.halo,
                width=1,
            )
        # A one-pixel halo keeps text readable over both the black sky and a
        # bright limb, without needing an outline font.
        _paste_text(picture, label, text_x, text_y, style.font_size, style.color, style.halo)

    if header:
        small = max(style.font_size - 2, 8)
        for index, line in enumerate(header):
            y = 10 + index * (style.font_size + 3)
            _paste_text(picture, line, 12, y, small, style.color, style.halo, _header_masks)

    return np.asarray(picture, dtype=np.uint8)
