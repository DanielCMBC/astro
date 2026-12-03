"""Modern core-profile OpenGL backend (roadmap Phase 3).

Consumes a :class:`~astro_explorer.rendering.renderer.SceneDescription` and
draws it with a GL 3.3 core pipeline: VAOs, VBOs, an EBO, GLSL programs and
instanced draws. There is no ``glBegin``, no ``gluSphere``, no matrix stack
and no client-state vertex array anywhere in it.

The backend is deliberately ignorant. It receives float32 positions, radii,
colours and material ids, and it has no way to ask what the eccentricity was
or whether a value was measured - the scene type does not carry that. This
module is also forbidden by ``tests/regression/test_architecture.py`` from
importing the data layer.

It renders to an offscreen framebuffer, so the whole slice can be verified
in CI without a window. ModernGL is an optional dependency; import this
module only when it is installed.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from .camera import Camera
from .materials import MATERIALS
from .mesh import Mesh, icosphere
from .renderer import RenderSurface, SceneDescription, ShaderLibrary

__all__ = [
    "GLRenderer",
    "RenderSettings",
    "moderngl_available",
    "create_standalone_context",
    "GL_BACKENDS",
]


def moderngl_available() -> bool:
    """True when ModernGL is importable. Says nothing about a context."""
    try:
        import moderngl  # noqa: F401
    except ImportError:
        return False
    return True


#: Backends tried in order when the default context creation fails. A
#: headless Linux box (CI) normally has no GLX display but does have Mesa's
#: software EGL.
GL_BACKENDS = ("egl", "osmesa")


def create_standalone_context(require: int = 330):
    """A standalone GL context, trying each backend a headless box may offer.

    Returns ``(context, backend_name)``. Raises RuntimeError listing every
    attempt when none succeed.

    Both :class:`GLRenderer` and ``scripts/verify_gl.py`` go through this, so
    CI cannot end up in the state where the verification step succeeds on one
    backend while the test fixture skips on another.
    """
    import moderngl

    failures = []
    try:
        return moderngl.create_standalone_context(require=require), "default"
    except Exception as exc:  # pragma: no cover - depends on the host
        failures.append("default: {0}".format(exc))

    for backend in GL_BACKENDS:
        try:
            return (
                moderngl.create_context(standalone=True, require=require, backend=backend),
                backend,
            )
        except Exception as exc:  # pragma: no cover - depends on the host
            failures.append("{0}: {1}".format(backend, exc))

    raise RuntimeError(
        "no OpenGL {0} context could be created:\n  ".format(require)
        + "\n  ".join(failures)
    )


@dataclass
class RenderSettings:
    """Framebuffer and post-processing options."""

    width: int = 1280
    height: int = 800
    samples: int = 4
    background: tuple[float, float, float, float] = (0.012, 0.016, 0.031, 1.0)
    exposure: float = 1.6
    star_granulation: float = 0.25
    orbit_line_width: float = 1.6
    #: Screen-space dash period for an orbit drawn from assumed elements.
    dash_period: float = 0.035
    #: Line width of a zone's two boundary loops.
    zone_edge_width: float = 1.4
    draw_orbits: bool = True
    #: Scientific region overlays (the habitable zone).
    draw_zones: bool = True
    #: Orientation guides for the selected orbit (Explorer C2).
    draw_guides: bool = True
    guide_line_width: float = 1.5
    #: Screen-space dash period for a guide whose orientation was assumed.
    guide_dash_period: float = 0.02
    #: Draw planets that carry a :class:`RenderSurface` with their baked
    #: texture. Off falls back to the untextured material shaders.
    surface_textures: bool = True
    #: Baked texture size (equirectangular, so width = 2 x height).
    surface_texture_size: tuple[int, int] = (1024, 512)
    #: Layers in the surface atlas: distinct baked surfaces kept on the GPU
    #: before the least recently drawn is replaced. The largest system in
    #: the catalogue has eight planets; the atlas grows if a scene needs more.
    surface_cache_size: int = 24
    planet_exposure: float = 1.5
    #: Glow halo around stars (glare, not data).
    star_glow: bool = True
    glow_scale: float = 4.5
    glow_min_pixels: float = 5.0
    glow_max_pixels: float = 420.0
    glow_intensity: float = 0.9


class GLRenderer:
    """Draws a scene with a modern OpenGL pipeline.

    Buffers are built once and reused: the sphere mesh lives in a single
    VBO/EBO pair, and each frame uploads only the per-instance attributes.
    That is what roadmap section 25 means by avoiding per-object Python draw
    overhead - a thousand planets cost one draw call, not a thousand.
    """

    def __init__(self, settings: RenderSettings | None = None, *, context=None, lod: int = 4):
        import moderngl

        self.settings = settings or RenderSettings()
        if context is None:
            self.ctx, self.backend = create_standalone_context(require=330)
        else:
            self.ctx, self.backend = context, "supplied"
        self.library = ShaderLibrary()
        self._lod = lod
        self._default_lod = int(np.clip(lod, 0, 5))

        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)

        self._programs: dict[str, "moderngl.Program"] = {}
        self._meshes: dict[int, Mesh] = {}
        self._sphere_buffers: dict[int, tuple] = {}
        self._sphere = self._mesh_for(self._default_lod)
        self._build_framebuffer()

        #: Whether overlay passes verify their documented entry state.
        #: On by default: the check is two comparisons per pass, and the
        #: bug it catches - a leaked blend or depth-mask - is invisible in
        #: a single frame and obvious only several passes later.
        self.check_pass_state = True
        self._blend_enabled = False

        #: Surface -> atlas layer, least recently drawn first.
        self._surfaces: OrderedDict = OrderedDict()
        self._atlas = None
        self._atlas_capacity = 0
        self._bake_target = None
        #: Surfaces baked over this renderer's lifetime (for tests and timing).
        self.surface_bakes = 0

        #: Draw calls issued by the last frame, for the batching tests.
        self.last_planet_draw_calls = 0
        self.last_orbit_draw_calls = 0
        self.last_zone_draw_calls = 0
        self.last_guide_draw_calls = 0

    # -- setup -----------------------------------------------------------
    def _program(self, name: str):
        """Compile a declared program once and cache it."""
        if name not in self._programs:
            self._programs[name] = self.ctx.program(**self.library.program_sources(name))
        return self._programs[name]

    def _mesh_for(self, lod: int) -> Mesh:
        """Unit sphere at a subdivision level, built and uploaded once.

        Per-system LOD means several levels can be live simultaneously - a
        close planet at level 4, a distant one at level 1 - so meshes are
        cached by level rather than replaced.
        """
        level = int(np.clip(lod, 0, 5))
        if level not in self._meshes:
            mesh = icosphere(level)
            self._meshes[level] = mesh
            self._sphere_buffers[level] = (
                self.ctx.buffer(mesh.vertex_bytes),
                self.ctx.buffer(mesh.index_bytes),
            )
        return self._meshes[level]

    @property
    def _vbo(self):
        return self._sphere_buffers[self._default_lod][0]

    @property
    def _ebo(self):
        return self._sphere_buffers[self._default_lod][1]

    @property
    def _index_count(self) -> int:
        return self._meshes[self._default_lod].triangle_count * 3

    def _build_framebuffer(self) -> None:
        settings = self.settings
        size = (settings.width, settings.height)

        # A software rasteriser (llvmpipe, which is what CI has) supports
        # fewer samples than a discrete GPU, and asking for more fails with
        # "the number of samples is invalid". Clamp to what this context
        # actually reports; anti-aliasing is a quality knob, not a
        # correctness one, so degrading is right and silence is not.
        supported = int(getattr(self.ctx, "max_samples", 0) or 0)
        if settings.samples > 1 and supported and settings.samples > supported:
            self.samples = supported
        else:
            self.samples = settings.samples
        if self.samples != settings.samples:
            print(
                "GLRenderer: {0}x MSAA unsupported by this context, using {1}x".format(
                    settings.samples, self.samples
                )
            )

        if self.samples > 1:
            self._msaa = self.ctx.framebuffer(
                color_attachments=[self.ctx.renderbuffer(size, samples=self.samples)],
                depth_attachment=self.ctx.depth_renderbuffer(size, samples=self.samples),
            )
        else:
            self._msaa = None
        self._resolve = self.ctx.framebuffer(
            color_attachments=[self.ctx.texture(size, 4)],
            depth_attachment=self.ctx.depth_renderbuffer(size),
        )

    # -- instanced geometry ----------------------------------------------
    @staticmethod
    def _binding(program, fields: list[tuple[str, str, int]], per_instance: bool = False):
        """Build a ModernGL buffer format for whichever attributes survived.

        GLSL compilers strip attributes a shader never reads - ``star.frag``
        ignores the UVs, for instance - and binding a name that is not in the
        program is an error. Rather than dropping the field, which would
        shift every later attribute onto the wrong offset, the stride is kept
        intact by emitting explicit padding (``2x4``) in its place.

        Returns ``(format_string, attribute_names)``.
        """
        parts: list[str] = []
        names: list[str] = []
        for name, fmt, byte_size in fields:
            if name in program:
                parts.append(fmt)
                names.append(name)
            else:
                parts.append("{0}x1".format(byte_size))
        layout = " ".join(parts)
        if per_instance:
            layout += "/i"
        return layout, names

    #: Interleaved layout of the shared sphere VBO.
    _SPHERE_FIELDS = [
        ("in_position", "3f", 12),
        ("in_normal", "3f", 12),
        ("in_uv", "2f", 8),
    ]

    def _sphere_vao(self, program, instance_data: np.ndarray, instance_fields, lod=None):
        """VAO binding a shared sphere plus a per-instance buffer."""
        level = self._default_lod if lod is None else int(np.clip(lod, 0, 5))
        self._mesh_for(level)
        vbo, ebo = self._sphere_buffers[level]

        buffer = self.ctx.buffer(np.ascontiguousarray(instance_data, dtype="f4").tobytes())

        vertex_layout, vertex_names = self._binding(program, self._SPHERE_FIELDS)
        instance_layout, instance_names = self._binding(
            program, instance_fields, per_instance=True
        )

        content = [(vbo, vertex_layout, *vertex_names)]
        if instance_names:
            content.append((buffer, instance_layout, *instance_names))

        vao = self.ctx.vertex_array(program, content, ebo)
        return vao, buffer

    # -- overlay pass state contract -------------------------------------
    @property
    def _target(self):
        """The framebuffer currently being drawn into.

        Depth-mask state belongs to the framebuffer in ModernGL, not to the
        context, so state-scoping code has to reach it through here rather
        than through ``self.ctx``.
        """
        return self._msaa or self._resolve

    #: The state every overlay pass may assume on entry, and must leave
    #: behind on exit. The opaque passes - stars and planets - draw under
    #: exactly these settings, so an overlay that restores them has restored
    #: the frame's resting state rather than merely its own guess at it.
    #:
    #: Depth-mask state is a real framebuffer property and is snapshotted
    #: and restored. Blend enablement is not queryable through ModernGL, so
    #: for blending this stays a *precondition* rather than a snapshot, and
    #: is enforced by :meth:`_assert_overlay_entry_state` under
    #: ``check_pass_state`` so that a future pass which leaves blending on
    #: fails a test rather than silently tinting the next frame.
    OVERLAY_ENTRY_STATE = {"depth_mask": True, "blend": False}

    def _assert_overlay_entry_state(self, name: str) -> None:
        """Check the documented precondition before an overlay pass runs.

        The depth mask is read back from the framebuffer that owns it.
        Blend *enablement* is not exposed by ModernGL at all, so it is
        mirrored as it is written, and written only inside
        :meth:`_overlay_pass`. A pass that returned without restoring
        either is exactly the leak this check is looking for.
        """
        if not self.check_pass_state:
            return
        if bool(self._target.depth_mask) is not self.OVERLAY_ENTRY_STATE["depth_mask"]:
            raise AssertionError(
                "overlay pass {0!r} entered with depth writes disabled; "
                "a previous pass did not restore OVERLAY_ENTRY_STATE".format(name)
            )
        if self._blend_enabled is not self.OVERLAY_ENTRY_STATE["blend"]:
            raise AssertionError(
                "overlay pass {0!r} entered with blending enabled; "
                "a previous pass did not restore OVERLAY_ENTRY_STATE".format(name)
            )

    @contextmanager
    def _overlay_pass(self, name: str, *, line_width: float | None = None):
        """Scope one translucent overlay pass over the opaque frame.

        Overlays - zones, orbit paths, orientation guides - are all drawn
        the same way: blended, with depth writes off so that none of them
        occludes another, and with the pass's own line width. They also all
        owe the next pass the same thing, which is the state they were
        handed.

        Centralising that here is what makes the contract in
        :attr:`OVERLAY_ENTRY_STATE` real. Three passes restoring the
        defaults by hand is three chances to forget one; a single scope that
        restores on the way out - including when a draw raises - is one.
        """
        import moderngl

        self._assert_overlay_entry_state(name)

        target = self._target
        previous_line_width = self.ctx.line_width
        previous_depth_mask = target.depth_mask
        if line_width is not None:
            self.ctx.line_width = line_width
        self.ctx.enable(moderngl.BLEND)
        self._blend_enabled = True
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        target.depth_mask = False
        try:
            yield
        finally:
            self.ctx.line_width = previous_line_width
            target.depth_mask = previous_depth_mask
            self.ctx.disable(moderngl.BLEND)
            self._blend_enabled = False

    # -- drawing ---------------------------------------------------------
    def render(self, scene: SceneDescription, camera: Camera, *, time: float = 0.0) -> np.ndarray:
        """Draw one frame and return it as an ``(H, W, 3)`` uint8 array."""
        import moderngl

        # Bake any surface this frame needs before the frame target is
        # bound: a bake draws into its own framebuffer.
        if self.settings.surface_textures:
            self.prepare_surfaces(
                planet.surface for planet in scene.planets if planet.surface is not None
            )

        target = self._msaa or self._resolve
        target.use()
        self.ctx.clear(*self.settings.background)
        self.ctx.enable(moderngl.DEPTH_TEST)

        view_projection = np.ascontiguousarray(
            camera.view_projection().T.astype("f4")
        ).tobytes()
        camera_position = tuple(float(v) for v in camera.position)

        star_position = (
            tuple(float(v) for v in scene.stars[0].position_local)
            if scene.stars
            else (0.0, 0.0, 0.0)
        )

        self.last_planet_draw_calls = 0
        self.last_orbit_draw_calls = 0
        self.last_zone_draw_calls = 0
        self.last_guide_draw_calls = 0
        self._draw_stars(scene, view_projection, camera_position, time)
        self._draw_planets(scene, view_projection, camera_position, star_position)
        # Glare after the bodies, so a planet in front of its star still
        # gets the halo over its edge, and before the overlays, so orbit
        # lines and guides stay readable through it.
        if self.settings.star_glow:
            self._draw_star_glow(scene, view_projection, camera)
        # Zones first: they are translucent ground the orbits and bodies
        # are read against, so they must never paint over an orbit line.
        if self.settings.draw_zones:
            self._draw_zones(scene, view_projection)
        if self.settings.draw_orbits:
            self._draw_orbits(scene, view_projection)
        # Guides last: they annotate the orbit, so they are read on top of
        # it rather than through it.
        if self.settings.draw_guides:
            self._draw_guides(scene, view_projection)

        if self._msaa is not None:
            self.ctx.copy_framebuffer(self._resolve, self._msaa)

        data = self._resolve.read(components=3, alignment=1)
        image = np.frombuffer(data, dtype=np.uint8).reshape(
            self.settings.height, self.settings.width, 3
        )
        return np.flipud(image)

    def _draw_stars(self, scene, view_projection, camera_position, time) -> None:
        if not scene.stars:
            return
        program = self._program("star")
        program["u_view_projection"].write(view_projection)
        program["u_camera_position"].value = camera_position
        for name, value in (
            ("u_limb_darkening", MATERIALS["star"].uniforms["u_limb_darkening"]),
            ("u_granulation", self.settings.star_granulation),
            ("u_exposure", self.settings.exposure),
            ("u_time", float(time)),
        ):
            if name in program:
                program[name].value = value

        vao, buffer = self._sphere_vao(
            program,
            scene.star_instance_buffer(),
            [
                ("instance_position", "3f", 12),
                ("instance_radius", "1f", 4),
                ("instance_color", "3f", 12),
            ],
        )
        vao.render(instances=len(scene.stars))
        vao.release()
        buffer.release()

    def _draw_planets(self, scene, view_projection, camera_position, star_position) -> None:
        if not scene.planets:
            return

        textured = []
        untextured = []
        for planet in scene.planets:
            if planet.surface is not None and self.settings.surface_textures:
                textured.append(planet)
            else:
                untextured.append(planet)

        # Group by (material, LOD) so each shader family at each detail
        # level is a single instanced draw. A six-planet system where the
        # inner three are close and the outer three distant costs at most
        # two draws, not six.
        by_group: dict[tuple, list] = {}
        for planet in untextured:
            by_group.setdefault((planet.material_id, int(planet.lod)), []).append(planet)

        # Textured planets share one texture array, so they batch the same
        # way: one draw per LOD, whatever their surfaces.
        textured_draws = self._draw_textured_planets(
            textured, view_projection, camera_position, star_position
        )
        self.last_planet_draw_calls = len(by_group) + textured_draws

        for (material_id, lod), planets in by_group.items():
            definition = MATERIALS.get(material_id, MATERIALS["rocky"])
            program = self._program(definition.program)
            program["u_view_projection"].write(view_projection)
            program["u_camera_position"].value = camera_position
            program["u_star_position"].value = star_position
            for name, value in definition.uniforms.items():
                if name in program:
                    program[name].value = value

            instances = np.vstack(
                [
                    np.concatenate(
                        [p.position_local, [p.radius_display], p.base_color, [p.emissive]]
                    )
                    for p in planets
                ]
            )
            vao, buffer = self._sphere_vao(
                program,
                instances,
                [
                    ("instance_position", "3f", 12),
                    ("instance_radius", "1f", 4),
                    ("instance_color", "3f", 12),
                    ("instance_emissive", "1f", 4),
                ],
                lod=lod,
            )
            vao.render(instances=len(planets))
            vao.release()
            buffer.release()

    # -- surfaces --------------------------------------------------------
    #: Per-instance layout of a textured planet: where it is, which layer of
    #: the surface atlas it samples, how its texture is oriented and how it
    #: is lit. Everything the surface shader needs, so every textured planet
    #: at one LOD is a single instanced draw.
    _SURFACE_FIELDS = [
        ("instance_position", "3f", 12),
        ("instance_radius", "1f", 4),
        ("instance_layer", "1f", 4),
        ("instance_axis_x", "3f", 12),
        ("instance_axis_y", "3f", 12),
        ("instance_axis_z", "3f", 12),
        ("instance_emission_color", "3f", 12),
        ("instance_emission", "4f", 16),
        ("instance_haze_color", "3f", 12),
        ("instance_haze", "2f", 8),
    ]

    def _ensure_atlas(self, layers: int) -> None:
        """Allocate (or grow) the texture array baked surfaces live in."""
        import moderngl

        width, height = (int(v) for v in self.settings.surface_texture_size)
        capacity = max(int(self.settings.surface_cache_size), layers, 1)
        if self._atlas is not None and self._atlas_capacity >= layers:
            return
        if self._atlas is not None:
            # Growing loses the baked layers; rebaking is a few ms each.
            self._atlas.release()
            self._surfaces.clear()
        self._atlas = self.ctx.texture_array((width, height, capacity), 4, dtype="f1")
        self._atlas.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self._atlas.repeat_x = True
        self._atlas.repeat_y = False
        try:
            self._atlas.anisotropy = 8.0
        except Exception:  # pragma: no cover - driver without the extension
            pass
        self._atlas_capacity = capacity
        if self._bake_target is None:
            texture = self.ctx.texture((width, height), 4, dtype="f1")
            self._bake_target = (texture, self.ctx.framebuffer(color_attachments=[texture]))

    def _bake(self, surface: RenderSurface, layer: int) -> None:
        """Draw ``surface`` into the bake target and copy it into ``layer``.

        ModernGL cannot attach one layer of a texture array to a
        framebuffer, so the bake renders to a 2D target and is copied in.
        """
        import moderngl

        texture, framebuffer = self._bake_target
        program = self._program("surface_bake")
        values = {
            "u_pattern": surface.pattern_index,
            "u_seed": surface.seed_offset,
            "u_color_a": surface.palette[0],
            "u_color_b": surface.palette[1],
            "u_color_c": surface.palette[2],
            "u_band_frequency": float(surface.band_frequency),
            "u_contrast": float(surface.contrast),
            "u_turbulence": float(surface.turbulence),
            "u_features": float(surface.features),
        }
        for name, value in values.items():
            if name in program:
                program[name].value = value
        vao = self.ctx.vertex_array(program, [])
        try:
            framebuffer.use()
            self.ctx.disable(moderngl.DEPTH_TEST)
            vao.render(moderngl.TRIANGLES, vertices=3)
        finally:
            self.ctx.enable(moderngl.DEPTH_TEST)
            vao.release()
        width, height = texture.size
        self._atlas.write(texture.read(), viewport=(0, 0, layer, width, height, 1))
        self.surface_bakes += 1

    def prepare_surfaces(self, surfaces) -> dict:
        """Bake whatever of ``surfaces`` is not in the atlas; return the layers.

        A layer in use this frame is never evicted to make room for another
        surface of the same frame. The atlas grows if one scene needs more
        layers than it has.
        """
        wanted = list(dict.fromkeys(surfaces))
        if not wanted:
            return {}
        self._ensure_atlas(len(wanted))
        baked = False
        for surface in wanted:
            if surface in self._surfaces:
                self._surfaces.move_to_end(surface)
                continue
            used = set(self._surfaces.values())
            free = next((k for k in range(self._atlas_capacity) if k not in used), None)
            if free is None:
                victim = next(key for key in self._surfaces if key not in wanted)
                free = self._surfaces.pop(victim)
            self._bake(surface, free)
            self._surfaces[surface] = free
            baked = True
        if baked:
            self._atlas.build_mipmaps()
        return {surface: self._surfaces[surface] for surface in wanted}

    def surface_texture(self, surface: RenderSurface) -> np.ndarray:
        """The baked texture for ``surface`` as an ``(H, W, 4)`` uint8 array.

        For tests and tooling; drawing never reads a texture back.
        """
        layer = self.prepare_surfaces([surface])[surface]
        width, height = (int(v) for v in self.settings.surface_texture_size)
        data = self._atlas.read()
        layers = np.frombuffer(data, dtype=np.uint8).reshape(-1, height, width, 4)
        return layers[layer].copy()

    @staticmethod
    def _pole_basis(pole) -> tuple[tuple, tuple, tuple]:
        """Orthonormal axes with ``z`` along ``pole``; longitude zero is arbitrary."""
        z = np.asarray(pole, dtype=np.float64)
        z = z / (np.linalg.norm(z) or 1.0)
        reference = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = np.cross(reference, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return tuple(map(float, x)), tuple(map(float, y)), tuple(map(float, z))

    def _surface_instance(self, planet, layer: int) -> np.ndarray:
        surface = planet.surface
        axis_x, axis_y, axis_z = self._pole_basis(planet.pole_local)
        lava = surface.pattern == "lava"
        atmosphere = surface.pattern in ("banded", "ice_giant", "haze")
        return np.concatenate(
            [
                planet.position_local,
                [planet.radius_display, float(layer)],
                axis_x,
                axis_y,
                axis_z,
                surface.emission_color,
                # emission, texture-masked, day-side weighted, night glow
                [surface.emission, 1.0 if lava else 0.0, 1.0 if lava else 0.0, surface.night_glow],
                surface.haze_color,
                [surface.haze, 0.18 if atmosphere else 0.0],
            ]
        )

    def _draw_textured_planets(self, planets, view_projection, camera_position, star_position) -> int:
        """One instanced draw per LOD for every textured planet; returns the draw count."""
        if not planets:
            return 0
        layers = self.prepare_surfaces(planet.surface for planet in planets)

        program = self._program("surface")
        program["u_view_projection"].write(view_projection)
        program["u_camera_position"].value = camera_position
        program["u_star_position"].value = star_position
        for name, value in (
            ("u_exposure", float(self.settings.planet_exposure)),
            ("u_ambient", 0.02),
            ("u_surfaces", 0),
        ):
            if name in program:
                program[name].value = value
        self._atlas.use(location=0)

        by_lod: dict[int, list] = {}
        for planet in planets:
            by_lod.setdefault(int(planet.lod), []).append(planet)
        for lod, group in by_lod.items():
            instances = np.vstack(
                [self._surface_instance(planet, layers[planet.surface]) for planet in group]
            )
            vao, buffer = self._sphere_vao(program, instances, self._SURFACE_FIELDS, lod=lod)
            vao.render(instances=len(group))
            vao.release()
            buffer.release()
        return len(by_lod)

    # -- star glow -------------------------------------------------------
    def _draw_star_glow(self, scene, view_projection, camera) -> None:
        """Additive halo billboards for every star, in one instanced draw."""
        import moderngl

        if not scene.stars:
            return
        program = self._program("star_glow")
        program["u_view_projection"].write(view_projection)
        values = {
            "u_viewport": (float(self.settings.width), float(self.settings.height)),
            "u_projection_scale": float(1.0 / np.tan(0.5 * camera.fov_y_rad)),
            "u_glow_scale": float(self.settings.glow_scale),
            "u_min_pixels": float(self.settings.glow_min_pixels),
            "u_max_pixels": float(self.settings.glow_max_pixels),
            "u_intensity": float(self.settings.glow_intensity),
        }
        for name, value in values.items():
            if name in program:
                program[name].value = value

        data = scene.star_instance_buffer()
        buffer = self.ctx.buffer(np.ascontiguousarray(data, dtype="f4").tobytes())
        layout, names = self._binding(
            program,
            [
                ("instance_position", "3f", 12),
                ("instance_radius", "1f", 4),
                ("instance_color", "3f", 12),
            ],
            per_instance=True,
        )
        vao = self.ctx.vertex_array(program, [(buffer, layout, *names)])
        try:
            with self._overlay_pass("star_glow"):
                # Light adds: two overlapping halos are brighter, never darker.
                self.ctx.blend_func = moderngl.ONE, moderngl.ONE
                self.ctx.disable(moderngl.CULL_FACE)
                try:
                    vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(scene.stars))
                finally:
                    self.ctx.enable(moderngl.CULL_FACE)
                    self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        finally:
            vao.release()
            buffer.release()

    def _draw_orbits(self, scene, view_projection) -> None:
        """Every orbit in one indexed draw call.

        Orbit paths are concatenated into a single vertex buffer and drawn
        as ``LINES`` through an index buffer, so a six-planet system costs
        one draw call instead of six. ``LINE_STRIP`` cannot do this - the
        strips would join end to end - and GL 3.3 has no portable primitive
        restart in ModernGL, so the segments are indexed explicitly.

        Per-orbit style therefore travels as vertex attributes rather than
        uniforms: colour, and a dash period of zero meaning "solid".
        """
        import moderngl

        if not scene.orbits:
            return

        vertices, indices = self._batch_orbits(scene)
        if indices.size == 0:
            return

        program = self._program("orbit")
        program["u_view_projection"].write(view_projection)
        # Orbit paths are translucent overlays and must not occlude one
        # another, so depth writes are off while they are drawn.
        with self._overlay_pass("orbits", line_width=self.settings.orbit_line_width):
            buffer = self.ctx.buffer(vertices.tobytes())
            index_buffer = self.ctx.buffer(indices.tobytes())
            layout, names = self._binding(program, self._ORBIT_FIELDS)
            vao = self.ctx.vertex_array(
                program, [(buffer, layout, *names)], index_buffer
            )
            vao.render(moderngl.LINES)
            self.last_orbit_draw_calls = 1

            vao.release()
            buffer.release()
            index_buffer.release()

    def _draw_zones(self, scene, view_projection) -> None:
        """Every zone as one triangle draw plus one line draw.

        The band between a zone's two rings is triangulated here rather than
        in a geometry stage, so the GPU is handed finished vertices and has
        no say in where a boundary sits. The boundary loops are then drawn
        as lines in the zone's ``edge_color``, batched the same way: the
        edges are where the model's actual statement lies, and a fill that
        fades out with no visible limit would make a hard boundary look
        like a preference.

        Both draws happen inside one :meth:`_overlay_pass`. Depth writes
        stay off - a zone is an overlay lying in the reference plane, and
        orbits that pass through it must remain visible on both sides - and
        that scope restores :attr:`OVERLAY_ENTRY_STATE` on the way out, so
        nothing leaks into the orbit pass that follows.
        """
        import moderngl

        if not scene.zones:
            return

        vertices, indices = self._batch_zones(scene)
        edge_vertices, edge_indices = self._batch_zone_edges(scene)
        if indices.size == 0 and edge_indices.size == 0:
            return

        program = self._program("zone")
        program["u_view_projection"].write(view_projection)
        layout, names = self._binding(program, self._ZONE_FIELDS)

        draws = 0
        with self._overlay_pass("zones"):
            for data, index_data, primitive in (
                (vertices, indices, moderngl.TRIANGLES),
                (edge_vertices, edge_indices, moderngl.LINES),
            ):
                if index_data.size == 0:
                    continue
                if primitive is moderngl.LINES:
                    self.ctx.line_width = self.settings.zone_edge_width

                buffer = self.ctx.buffer(data.tobytes())
                index_buffer = self.ctx.buffer(index_data.tobytes())
                vao = self.ctx.vertex_array(
                    program, [(buffer, layout, *names)], index_buffer
                )
                vao.render(primitive)
                draws += 1

                vao.release()
                buffer.release()
                index_buffer.release()

        self.last_zone_draw_calls = draws

    #: Interleaved layout of the batched zone buffer.
    _ZONE_FIELDS = [
        ("in_position", "3f", 12),
        ("in_color", "4f", 16),
    ]

    def _batch_zones(self, scene):
        """Pack every zone into one vertex array and one index array.

        Each ring pair becomes a closed quad strip: inner[i], outer[i],
        inner[i+1], outer[i+1], wrapping at the end so the band has no seam.
        Written out as explicit triangles because GL 3.3 has no portable
        primitive restart in ModernGL, exactly as for orbits.
        """
        vertex_blocks = []
        index_blocks = []
        offset = 0

        for zone in scene.zones:
            count = zone.vertex_count
            if count < 3:
                continue

            block = np.empty((2 * count, 7), dtype=np.float32)
            block[0::2, 0:3] = zone.inner_points_local
            block[1::2, 0:3] = zone.outer_points_local
            block[:, 3:7] = zone.color
            vertex_blocks.append(block)

            # Pair index i with i+1 modulo count, so the last quad closes
            # the loop back onto the first vertex pair.
            i = np.arange(count, dtype=np.uint32)
            j = (i + 1) % count
            inner_i, outer_i = 2 * i + offset, 2 * i + 1 + offset
            inner_j, outer_j = 2 * j + offset, 2 * j + 1 + offset
            index_blocks.append(
                np.stack(
                    [inner_i, outer_i, outer_j, inner_i, outer_j, inner_j], axis=-1
                ).ravel()
            )
            offset += 2 * count

        if not vertex_blocks:
            return np.zeros((0, 7), dtype=np.float32), np.zeros(0, dtype=np.uint32)

        return (
            np.ascontiguousarray(np.vstack(vertex_blocks), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(index_blocks), dtype=np.uint32),
        )

    def _batch_zone_edges(self, scene):
        """Pack every zone's two boundary loops into one line batch.

        Same vertex layout as the fill, so one program and one binding serve
        both draws. Each ring is closed explicitly - segment ``i -> i+1``
        modulo the vertex count - because a LINE_STRIP would join the inner
        ring to the outer one and the two zones of different systems to each
        other.
        """
        vertex_blocks = []
        index_blocks = []
        offset = 0

        for zone in scene.zones:
            count = zone.vertex_count
            if count < 3:
                continue

            block = np.empty((2 * count, 7), dtype=np.float32)
            block[0:count, 0:3] = zone.inner_points_local
            block[count:, 0:3] = zone.outer_points_local
            block[:, 3:7] = zone.edge_color
            vertex_blocks.append(block)

            i = np.arange(count, dtype=np.uint32)
            j = (i + 1) % count
            for base in (0, count):
                index_blocks.append(
                    np.stack([i + base + offset, j + base + offset], axis=-1).ravel()
                )
            offset += 2 * count

        if not vertex_blocks:
            return np.zeros((0, 7), dtype=np.float32), np.zeros(0, dtype=np.uint32)

        return (
            np.ascontiguousarray(np.vstack(vertex_blocks), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(index_blocks), dtype=np.uint32),
        )

    #: Interleaved layout of the batched orbit buffer.
    _ORBIT_FIELDS = [
        ("in_position", "3f", 12),
        ("in_arclength", "1f", 4),
        ("in_color", "4f", 16),
        ("in_dash_period", "1f", 4),
    ]

    def _batch_orbits(self, scene):
        """Pack every orbit into one vertex array and one index array."""
        vertex_blocks = []
        index_blocks = []
        offset = 0

        for orbit in scene.orbits:
            points = orbit.points_local
            count = points.shape[0]
            if count < 2:
                continue

            # Cumulative arc length drives the dash pattern, so dashes stay
            # even along a highly eccentric path where the sample spacing
            # varies by orders of magnitude.
            segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
            arclength = np.concatenate([[0.0], np.cumsum(segments)])
            total = float(arclength[-1]) or 1.0
            dash = total * self.settings.dash_period if orbit.dashed else 0.0

            block = np.empty((count, 9), dtype=np.float32)
            block[:, 0:3] = points
            block[:, 3] = arclength
            block[:, 4:8] = orbit.color
            block[:, 8] = dash
            vertex_blocks.append(block)

            # One line segment per consecutive pair, indexed so the strips
            # never join across orbits.
            starts = np.arange(count - 1, dtype=np.uint32) + offset
            index_blocks.append(np.stack([starts, starts + 1], axis=-1).ravel())
            offset += count

        if not vertex_blocks:
            return np.zeros((0, 9), dtype=np.float32), np.zeros(0, dtype=np.uint32)

        return (
            np.ascontiguousarray(np.vstack(vertex_blocks), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(index_blocks), dtype=np.uint32),
        )

    def _draw_guides(self, scene, view_projection) -> None:
        """Every orientation guide in one indexed line draw.

        Guides are lines with a stroke style, which is exactly what the
        orbit program already draws, so they share it rather than
        duplicating a shader: position, cumulative arc length, colour, and a
        dash period of zero meaning solid. A guide's dash is the visible
        difference between an orientation that was measured and one that was
        normalised for display, so it travels per vertex and survives
        batching.

        The pass runs inside :meth:`_overlay_pass`, so it both assumes and
        restores :attr:`OVERLAY_ENTRY_STATE`.
        """
        import moderngl

        if not scene.guides:
            return

        vertices, indices = self._batch_guides(scene)
        if indices.size == 0:
            return

        program = self._program("orbit")
        program["u_view_projection"].write(view_projection)

        with self._overlay_pass("guides", line_width=self.settings.guide_line_width):
            buffer = self.ctx.buffer(vertices.tobytes())
            index_buffer = self.ctx.buffer(indices.tobytes())
            layout, names = self._binding(program, self._ORBIT_FIELDS)
            vao = self.ctx.vertex_array(
                program, [(buffer, layout, *names)], index_buffer
            )
            vao.render(moderngl.LINES)
            self.last_guide_draw_calls = 1

            vao.release()
            buffer.release()
            index_buffer.release()

    def _batch_guides(self, scene):
        """Pack every guide into one vertex array and one index array.

        Segments are indexed explicitly, as for orbits, so the polylines
        never join end to end - which matters more here, where one overlay
        is a ring, the next a two-point node line and the next an arrow.
        """
        vertex_blocks = []
        index_blocks = []
        offset = 0

        for guide in scene.guides:
            points = guide.points_local
            count = points.shape[0]
            if count < 2:
                continue

            segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
            arclength = np.concatenate([[0.0], np.cumsum(segments)])
            total = float(arclength[-1]) or 1.0
            dash = total * self.settings.guide_dash_period if guide.style.is_dashed else 0.0

            block = np.empty((count, 9), dtype=np.float32)
            block[:, 0:3] = points
            block[:, 3] = arclength
            block[:, 4:8] = guide.color
            block[:, 8] = dash
            vertex_blocks.append(block)

            starts = np.arange(count - 1, dtype=np.uint32) + offset
            index_blocks.append(np.stack([starts, starts + 1], axis=-1).ravel())
            offset += count

        if not vertex_blocks:
            return np.zeros((0, 9), dtype=np.float32), np.zeros(0, dtype=np.uint32)

        return (
            np.ascontiguousarray(np.vstack(vertex_blocks), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(index_blocks), dtype=np.uint32),
        )

    def resize(self, width: int, height: int) -> None:
        """Rebuild the framebuffers at a new size, keeping programs and meshes.

        An interactive viewport follows its window, and recompiling every
        shader for a resize would be the wrong price. The old attachments are
        released explicitly: releasing a framebuffer does not release them.
        """
        width, height = max(int(width), 1), max(int(height), 1)
        if (width, height) == (self.settings.width, self.settings.height):
            return
        for framebuffer in (self._msaa, self._resolve):
            if framebuffer is None:
                continue
            for attachment in framebuffer.color_attachments:
                attachment.release()
            if framebuffer.depth_attachment is not None:
                framebuffer.depth_attachment.release()
            framebuffer.release()
        self.settings.width = width
        self.settings.height = height
        self._build_framebuffer()

    # -- output ----------------------------------------------------------
    def save_png(self, image: np.ndarray, path) -> None:
        """Write a rendered frame to disk without pulling in a GUI toolkit."""
        try:
            from PIL import Image

            Image.fromarray(image).save(str(path))
            return
        except ImportError:
            pass

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.image as mpimg

        mpimg.imsave(str(path), image)

    def release(self) -> None:
        self._surfaces.clear()
        if self._atlas is not None:
            self._atlas.release()
            self._atlas = None
        if self._bake_target is not None:
            texture, framebuffer = self._bake_target
            framebuffer.release()
            texture.release()
            self._bake_target = None
        for program in self._programs.values():
            program.release()
        self._programs.clear()
        for vbo, ebo in self._sphere_buffers.values():
            vbo.release()
            ebo.release()
        self._sphere_buffers.clear()
        self._meshes.clear()
        if self._msaa is not None:
            self._msaa.release()
        self._resolve.release()

    def __enter__(self) -> "GLRenderer":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
