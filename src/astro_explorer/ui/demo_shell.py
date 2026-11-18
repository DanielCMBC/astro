"""Coordinator demo shell: the 3D system first, the science beside it.

MVP freeze. One window, one launch path::

    astro-explorer
    python -m astro_explorer.ui.demo_shell

The left pane is the 3D view, rendered offscreen by the production
:class:`~astro_explorer.rendering.gl_backend.GLRenderer` and shown on a Tk
canvas. The right pane holds the information panel and the science views,
all driven by whatever is selected in 3D. Every decision lives in
:class:`~astro_explorer.app.demo_session.DemoSession`; this module is widget
wiring, input and drawing.

Mouse: left-drag orbits, a left click selects, right-drag pans, the wheel
zooms. Keys (with the 3D view focused): space plays or pauses, Left/Right
step a quarter of the selected planet's period, 1-4 jump to a route stop.

If no OpenGL context can be created, the 3D pane says why and the science
tabs keep working, so a demo machine without a driver still has a demo.
"""

from __future__ import annotations

import argparse
import textwrap
import time
import tkinter as tk
from tkinter import ttk

import matplotlib

matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ..app.demo_session import DEMO_ROUTE, DemoSession  # noqa: E402
from ..app.explorer import ViewState  # noqa: E402
from ..app.time_controls import RATE_PRESETS  # noqa: E402
from .plots import draw_blackbody, draw_hr_diagram, draw_spectra  # noqa: E402

__all__ = ["DemoShell", "run"]

#: Frame interval in milliseconds, about 30 frames per second.
FRAME_INTERVAL_MS = 33

#: How often the information panel is rebuilt while time is playing.
INFO_REFRESH_SECONDS = 1.0

#: A press that moves less than this is a click, not a drag.
CLICK_SLOP_PX = 4

#: The longest wall-clock step fed to the clock, so a stalled frame does not
#: jump the simulation.
MAX_TICK_SECONDS = 0.25

#: Fraction of the window width given to the 3D view at startup.
VIEWPORT_SHARE = 0.6

#: Labels drawn per frame. The full-archive neighbourhood leaves hundreds of
#: non-overlapping names in view; past a few dozen they stop being readable.
#: The selection is always among them.
MAX_LABELS = 40

#: Most entries shown in the system picker's dropdown while filtering.
MAX_PICKER_MATCHES = 300

ORBIT_RADIANS_PER_PX = 0.008
PAN_FRACTION_PER_PX = 0.0015
ZOOM_STEP = 1.15


class DemoShell:
    """The Tk window around a :class:`DemoSession`."""

    def __init__(self, root: tk.Tk, session: DemoSession | None = None, *, start: int = 0):
        self.root = root
        self.root.title("Astro Explorer - coordinator demo")
        self.root.geometry("1600x960")

        self.session = session or DemoSession()
        # Loaded once at startup rather than on the first selection, so the
        # first system switch in front of an audience does not stall.
        self.session.hr_catalog()

        self.renderer = None
        self.render_error: str | None = None
        self._scene = None
        self._photo = None
        self._dirty = True
        self._drag = None
        self._last_tick = time.perf_counter()
        self._last_info = 0.0
        self._science_key = None
        self._popouts: list[dict] = []

        self.draw_zones = tk.BooleanVar(value=True)
        self.draw_guides = tk.BooleanVar(value=True)
        self.show_normalised = tk.BooleanVar(value=False)
        self.show_labels = tk.BooleanVar(value=True)

        self._build_controls()
        self._build_panes()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.open_stop(DEMO_ROUTE[min(max(start, 0), len(DEMO_ROUTE) - 1)])
        self.root.after(FRAME_INTERVAL_MS, self._frame)

    # -- layout ----------------------------------------------------------
    def _build_controls(self) -> None:
        bar = ttk.Frame(self.root, padding=(8, 6))
        bar.pack(side="top", fill="x")

        route = ttk.Frame(bar)
        route.pack(side="top", fill="x")
        ttk.Label(route, text="Route:").pack(side="left", padx=(0, 6))
        for index, stop in enumerate(DEMO_ROUTE):
            label = "{0}. {1}".format(index + 1, stop.planet or stop.host)
            ttk.Button(route, text=label, command=lambda s=stop: self.open_stop(s)).pack(
                side="left", padx=2
            )

        ttk.Label(route, text="System:").pack(side="left", padx=(18, 4))
        # Editable, because with the full archive a readonly list of ~4,800
        # hosts is unusable: typing filters it, Enter opens the match.
        self._all_hosts = self.session.hosts()
        self._host_set = set(self._all_hosts)
        self.system_var = tk.StringVar()
        self.system_combo = ttk.Combobox(
            route, textvariable=self.system_var, width=24,
            values=self._all_hosts[:MAX_PICKER_MATCHES],
        )
        self.system_combo.pack(side="left")
        self.system_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_system_chosen())
        self.system_combo.bind("<KeyRelease>", self._on_system_typed)
        self.system_combo.bind("<Return>", self._on_system_entered)
        ttk.Label(route, text="({0} hosts)".format(len(self._all_hosts))).pack(
            side="left", padx=(4, 0)
        )

        ttk.Label(route, text="Planet:").pack(side="left", padx=(12, 4))
        self.planet_var = tk.StringVar()
        self.planet_combo = ttk.Combobox(
            route, textvariable=self.planet_var, width=16, state="readonly"
        )
        self.planet_combo.pack(side="left")
        self.planet_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_planet_chosen())

        ttk.Button(route, text="Host star", command=self._on_star_chosen).pack(side="left", padx=6)
        self.fly_button = ttk.Button(route, text="Leave system", command=self._toggle_system)
        self.fly_button.pack(side="left", padx=2)

        clock = ttk.Frame(bar)
        clock.pack(side="top", fill="x", pady=(6, 0))
        self.play_button = ttk.Button(clock, text="Play", width=7, command=self._toggle_play)
        self.play_button.pack(side="left")
        self.step_buttons = []
        for text, direction in (("-1/4 P", -1), ("+1/4 P", 1)):
            button = ttk.Button(clock, text=text, command=lambda d=direction: self._step(d))
            button.pack(side="left", padx=2)
            self.step_buttons.append(button)
        ttk.Button(clock, text="Restart clock", command=self._restart_clock).pack(
            side="left", padx=(2, 10)
        )

        ttk.Label(clock, text="Rate:").pack(side="left", padx=(0, 4))
        self.rate_var = tk.StringVar(value=self.session.time.rate_label)
        rate_combo = ttk.Combobox(
            clock, textvariable=self.rate_var, width=10, state="readonly",
            values=[label for label, _rate in RATE_PRESETS],
        )
        rate_combo.pack(side="left")
        rate_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_rate_chosen())

        for text, variable in (
            ("Habitable zone", self.draw_zones),
            ("Orientation guides", self.draw_guides),
            ("Unpublished orientation (dashed)", self.show_normalised),
            ("Labels", self.show_labels),
        ):
            ttk.Checkbutton(
                clock, text=text, variable=variable, command=self._on_overlay_changed
            ).pack(side="left", padx=(12, 0))

        self.point_var = tk.StringVar()
        ttk.Label(bar, textvariable=self.point_var, foreground="#1f4e8c").pack(
            side="top", anchor="w", pady=(6, 0)
        )

    def _build_panes(self) -> None:
        self.panes = panes = ttk.PanedWindow(self.root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        # Pane weights only share out *extra* space; the science pane's
        # requested width would otherwise leave the 3D view the smaller half.
        # The divider is placed once the window has a real width.
        panes.bind("<Map>", lambda _e: self.root.after_idle(self._place_divider), add="+")

        self.viewport = tk.Canvas(panes, background="#03040a", highlightthickness=0)
        panes.add(self.viewport, weight=3)
        self.viewport.bind("<Configure>", lambda _e: self._mark_dirty())
        self.viewport.bind("<ButtonPress-1>", self._on_press)
        self.viewport.bind("<B1-Motion>", self._on_orbit_drag)
        self.viewport.bind("<ButtonRelease-1>", self._on_release)
        self.viewport.bind("<ButtonPress-3>", self._on_press)
        self.viewport.bind("<B3-Motion>", self._on_pan_drag)
        self.viewport.bind("<MouseWheel>", self._on_wheel)
        self.viewport.bind("<Button-4>", lambda e: self._zoom(1.0 / ZOOM_STEP))
        self.viewport.bind("<Button-5>", lambda e: self._zoom(ZOOM_STEP))
        self.viewport.bind("<space>", lambda _e: self._toggle_play())
        self.viewport.bind("<Left>", lambda _e: self._step(-1))
        self.viewport.bind("<Right>", lambda _e: self._step(1))
        for index, stop in enumerate(DEMO_ROUTE):
            self.viewport.bind(str(index + 1), lambda _e, s=stop: self.open_stop(s))

        notebook = ttk.Notebook(panes)
        panes.add(notebook, weight=2)
        self.info_text = self._text_tab(notebook, " Selection & provenance ")
        self.fig_hr, self.ax_hr, self.canvas_hr = self._figure_tab(notebook, " H-R diagram ", "hr")
        self.fig_bb, self.ax_bb, self.canvas_bb = self._figure_tab(notebook, " Host blackbody ", "bb")
        self.fig_sp, self.ax_sp, self.canvas_sp = self._figure_tab(
            notebook, " Atmospheric spectrum ", "sp"
        )
        self.evidence_text = self._text_tab(notebook, " Evidence ")

    def _place_divider(self) -> None:
        width = self.panes.winfo_width()
        if width > 1:
            self.panes.sashpos(0, int(width * VIEWPORT_SHARE))

    @staticmethod
    def _text_tab(notebook: ttk.Notebook, title: str) -> tk.Text:
        frame = ttk.Frame(notebook, padding=6)
        notebook.add(frame, text=title)
        widget = tk.Text(
            frame, wrap="none", font=("Consolas", 10), padx=8, pady=8, width=56, height=20
        )
        scroll = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
        widget.configure(yscrollcommand=scroll.set, state="disabled")
        widget.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        return widget

    def _figure_tab(self, notebook: ttk.Notebook, title: str, name: str):
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=title)
        bar = ttk.Frame(frame, padding=(4, 2))
        bar.pack(side="top", fill="x")
        ttk.Button(bar, text="Open larger", command=lambda: self._pop_out(name, title.strip())).pack(
            side="right"
        )
        figure = Figure(figsize=(5.0, 4.2), layout="constrained")
        axes = figure.add_subplot()
        canvas = FigureCanvasTkAgg(figure, master=frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return figure, axes, canvas

    def _pop_out(self, name: str, title: str) -> None:
        """The same view in its own large window, following the selection.

        The spectrum's legend names every instrument and band guide outside
        the axes, which leaves little plot in a side tab; a large window
        gives it the room the figure was designed for.
        """
        window = tk.Toplevel(self.root)
        window.geometry("1400x900")
        figure = Figure(figsize=(12.0, 7.5), layout="constrained")
        axes = figure.add_subplot()
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        entry = {"name": name, "title": title, "axes": axes, "canvas": canvas, "window": window}
        self._popouts.append(entry)

        def closed() -> None:
            if entry in self._popouts:
                self._popouts.remove(entry)
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", closed)
        self._draw_popout(entry)

    def _draw_popout(self, entry) -> None:
        self._draw_figure(entry["name"], entry["axes"])
        system = self.session.system
        entry["window"].title(
            "{0} - {1}".format(entry["title"], system.frame.host_name if system is not None else "")
        )
        entry["canvas"].draw_idle()

    def _draw_figure(self, name: str, axes) -> None:
        """Draw one science view of the current selection onto ``axes``."""
        session = self.session
        record = session.science_record
        if name == "hr":
            draw_hr_diagram(axes, session.hr_catalog(), record)
        elif name == "bb":
            draw_blackbody(axes, record)
        else:
            model = session.planet_spectra()
            if model is None:
                axes.clear()
                axes.set_axis_off()
                axes.text(
                    0.5, 0.5,
                    "Select a planet to see its atmospheric spectrum.\n"
                    "A star has no transmission spectrum of its own here.",
                    ha="center", va="center", transform=axes.transAxes,
                )
            else:
                axes.set_axis_on()
                draw_spectra(axes, model, bands=session.signatures)

    @staticmethod
    def _set_text(widget: tk.Text, lines: list[str]) -> None:
        top = widget.yview()[0]
        widget.config(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", "\n".join(lines))
        widget.config(state="disabled")
        widget.yview_moveto(top)

    # -- route and selection ---------------------------------------------
    def open_stop(self, stop) -> None:
        self.session.open_system(stop.host, stop.planet)
        self.point_var.set("{0}: {1}".format(stop.planet or stop.host, stop.point))
        self._after_change()

    def _host_matches(self, text: str) -> list[str]:
        needle = text.strip().casefold()
        if not needle:
            return self._all_hosts
        starts = [h for h in self._all_hosts if h.casefold().startswith(needle)]
        inside = [h for h in self._all_hosts if needle in h.casefold() and h not in starts]
        return starts + inside

    def _on_system_typed(self, event) -> None:
        if event.keysym in ("Return", "Up", "Down", "Escape", "Tab"):
            return
        matches = self._host_matches(self.system_var.get())
        self.system_combo["values"] = matches[:MAX_PICKER_MATCHES]

    def _on_system_entered(self, _event=None) -> None:
        text = self.system_var.get().strip()
        exact = next((h for h in self._all_hosts if h.casefold() == text.casefold()), None)
        matches = [exact] if exact else self._host_matches(text)
        if len(matches) == 1:
            self.system_var.set(matches[0])
            self._on_system_chosen()
        elif matches:
            self.system_combo["values"] = matches[:MAX_PICKER_MATCHES]
            self.system_combo.event_generate("<Down>")

    def _on_system_chosen(self) -> None:
        host = self.system_var.get()
        if host in self._host_set:
            self.session.open_system(host)
            self.point_var.set("")
            self.system_combo["values"] = self._all_hosts[:MAX_PICKER_MATCHES]
            self._after_change()

    def _on_planet_chosen(self) -> None:
        if self.planet_var.get():
            self.session.select_planet(self.planet_var.get())
            self._after_change()

    def _on_star_chosen(self) -> None:
        self.session.select_star()
        self._after_change()

    def _toggle_system(self) -> None:
        if self.session.explorer.view is ViewState.SYSTEM:
            self.session.leave_system()
        else:
            self.session.enter_system()
        self._after_change()

    def _after_change(self) -> None:
        """A selection, system or view changed: every pane follows."""
        self._refresh_controls()
        self._refresh_info()
        self._refresh_science()
        self._mark_dirty()

    def _refresh_controls(self) -> None:
        session = self.session
        system = session.system
        self.system_var.set(system.frame.host_name if system is not None else "")
        planets = [record.name for record in system.planets] if system is not None else []
        self.planet_combo["values"] = planets
        selected = session.selected_planet
        self.planet_var.set(selected.name if selected is not None else "")

        if not session.can_fly:
            self.fly_button.config(text="Detached: no route", state="disabled")
        elif session.explorer.view is ViewState.SYSTEM:
            self.fly_button.config(text="Leave system", state="normal")
        else:
            self.fly_button.config(text="Enter system", state="normal")
        self.play_button.config(text="Pause" if session.time.playing else "Play")
        # A quarter period only means something for a selected planet whose
        # period is known; the buttons say so rather than stepping silently.
        step_state = "normal" if session.can_step_quarter else "disabled"
        for button in self.step_buttons:
            button.config(state=step_state)
        self.rate_var.set(session.time.rate_label)

    def _refresh_info(self) -> None:
        self._last_info = time.perf_counter()
        try:
            lines = self.session.info_lines()
        except Exception as exc:  # shown, not swallowed: the pane says what failed
            lines = ["The information panel could not be built: {0}".format(exc)]
        self._set_text(self.info_text, lines)

    def _refresh_science(self) -> None:
        """Redraw the science views when what they describe has changed.

        None of them depends on the clock, so playing time never redraws
        them; only a different host or a different selected planet does.
        """
        session = self.session
        record = session.science_record
        planet = session.selected_planet
        key = (
            record.host.name if record is not None else None,
            planet.name if planet is not None else None,
        )
        if key == self._science_key:
            return
        self._science_key = key

        for name, axes, canvas in (
            ("hr", self.ax_hr, self.canvas_hr),
            ("bb", self.ax_bb, self.canvas_bb),
            ("sp", self.ax_sp, self.canvas_sp),
        ):
            self._draw_figure(name, axes)
            canvas.draw_idle()
        for entry in list(self._popouts):
            self._draw_popout(entry)
        self._set_text(self.evidence_text, session.evidence_lines(session.planet_spectra()))

    # -- time and overlays -----------------------------------------------
    def _toggle_play(self) -> None:
        self.session.time.toggle()
        self._last_tick = time.perf_counter()
        self._refresh_controls()
        self._refresh_info()
        self._mark_dirty()

    def _step(self, direction: int) -> None:
        self.session.step_quarter(direction)
        self._refresh_info()
        self._mark_dirty()

    def _restart_clock(self) -> None:
        self.session.restart_clock()
        self._refresh_info()
        self._mark_dirty()

    def _on_rate_chosen(self) -> None:
        rate = dict(RATE_PRESETS).get(self.rate_var.get())
        if rate is not None:
            self.session.time.set_rate(rate)
            self._refresh_info()

    def _on_overlay_changed(self) -> None:
        self.session.explorer.show_normalised_orientation = self.show_normalised.get()
        self._refresh_info()
        self._mark_dirty()

    # -- input -----------------------------------------------------------
    def _mark_dirty(self) -> None:
        self._dirty = True

    def _on_press(self, event) -> None:
        self.viewport.focus_set()
        self._drag = {"x": event.x, "y": event.y, "start": (event.x, event.y), "moved": False}

    def _drag_delta(self, event):
        if self._drag is None:
            return None
        start_x, start_y = self._drag["start"]
        if abs(event.x - start_x) > CLICK_SLOP_PX or abs(event.y - start_y) > CLICK_SLOP_PX:
            self._drag["moved"] = True
        dx, dy = event.x - self._drag["x"], event.y - self._drag["y"]
        self._drag["x"], self._drag["y"] = event.x, event.y
        return (dx, dy) if self._drag["moved"] else None

    def _on_orbit_drag(self, event) -> None:
        delta = self._drag_delta(event)
        if delta is not None:
            self.session.explorer.camera.orbit(
                -delta[0] * ORBIT_RADIANS_PER_PX, delta[1] * ORBIT_RADIANS_PER_PX
            )
            self._mark_dirty()

    def _on_pan_drag(self, event) -> None:
        delta = self._drag_delta(event)
        if delta is not None:
            camera = self.session.explorer.camera
            step = camera.distance * PAN_FRACTION_PER_PX
            camera.pan(-delta[0] * step, delta[1] * step)
            self._mark_dirty()

    def _on_release(self, event) -> None:
        clicked = self._drag is not None and not self._drag["moved"]
        self._drag = None
        if not clicked or self._scene is None:
            return
        width, height = self._viewport_size()
        self.session.pick(self._scene, event.x, event.y, width, height)
        self._after_change()

    def _on_wheel(self, event) -> None:
        self._zoom(1.0 / ZOOM_STEP if event.delta > 0 else ZOOM_STEP)

    def _zoom(self, factor: float) -> None:
        self.session.explorer.camera.dolly(factor)
        self._mark_dirty()

    # -- rendering -------------------------------------------------------
    def _viewport_size(self) -> tuple[int, int]:
        return max(self.viewport.winfo_width(), 64), max(self.viewport.winfo_height(), 64)

    def _frame(self) -> None:
        now = time.perf_counter()
        elapsed = min(now - self._last_tick, MAX_TICK_SECONDS)
        self._last_tick = now

        if self.session.time.playing:
            self.session.tick(elapsed)
            self._dirty = True
            if now - self._last_info >= INFO_REFRESH_SECONDS:
                self._refresh_info()

        if self._dirty:
            self._dirty = False
            self._render()
        self.root.after(FRAME_INTERVAL_MS, self._frame)

    def _ensure_renderer(self, width: int, height: int):
        if self.render_error is not None:
            return None
        try:
            if self.renderer is None:
                from ..rendering.gl_backend import GLRenderer, RenderSettings

                self.renderer = GLRenderer(RenderSettings(width=width, height=height, samples=4))
            else:
                self.renderer.resize(width, height)
        except Exception as exc:  # no driver, no context: say so and keep the science
            self.render_error = str(exc)
            self.renderer = None
        return self.renderer

    def _render(self) -> None:
        width, height = self._viewport_size()
        session = self.session
        scene = session.scene()
        self._scene = scene

        renderer = self._ensure_renderer(width, height)
        self.viewport.delete("all")
        if renderer is None:
            self.viewport.create_text(
                width / 2, height / 2, fill="#e6e9f2", width=width - 80, justify="center",
                text="3D view unavailable on this machine:\n{0}\n\n"
                "The science tabs on the right still work.".format(self.render_error),
            )
            return

        camera = session.explorer.camera
        camera.aspect = width / height
        scene.assign_lod(camera, height)
        renderer.settings.draw_zones = self.draw_zones.get()
        renderer.settings.draw_guides = self.draw_guides.get()
        image = renderer.render(scene, camera, time=time.perf_counter() % 1000.0)

        if self.show_labels.get():
            from ..rendering.labels import LabelStyle, draw_labels

            image = draw_labels(
                image,
                session.explorer.labels(scene, width, height),
                LabelStyle(max_labels=MAX_LABELS),
                header=self._header(scene, width),
            )

        from PIL import Image, ImageTk

        self._photo = ImageTk.PhotoImage(Image.fromarray(image))
        self.viewport.create_image(0, 0, image=self._photo, anchor="nw")

    def _header(self, scene, width: int) -> list[str]:
        """Clock and the first disclosures; the full list is in the panel."""
        clock = self.session.time
        lines = [
            "{0}   {1}   {2}".format(
                clock.epoch_label, clock.rate_label, "playing" if clock.playing else "paused"
            )
        ]
        count = 3 if self.session.detached else 2
        columns = max(40, width // 8)
        for annotation in scene.annotations[:count]:
            lines.extend(textwrap.wrap(annotation, width=columns))
        return lines

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.release()
            self.renderer = None
        self.root.destroy()


def run(argv=None) -> None:
    """Entry point for ``astro-explorer``."""
    parser = argparse.ArgumentParser(description="Astro Explorer coordinator demo")
    parser.add_argument(
        "--stop", type=int, default=1,
        help="route stop to open first, 1-{0}".format(len(DEMO_ROUTE)),
    )
    parser.add_argument(
        "--catalog", choices=("full", "reference"), default="full",
        help="every host from the full default-solution snapshot (default), "
        "or the six-host reference snapshot the MVP was frozen on",
    )
    args = parser.parse_args(argv)

    import warnings

    from erfa import ErfaWarning

    from ..app.vertical_slice import load_full_catalog, load_reference_catalog

    # About thirty hosts publish epochs years ahead (HAT-P-2 b's periastron
    # time is in 2034), and ERFA warns that UTC leap seconds that far out are
    # not known yet. That is seconds of uncertainty on a displayed date, not
    # a problem with the system - but in a terminal beside a live demo it
    # reads as an error. Filtered here, in the window, and nowhere else.
    warnings.filterwarnings("ignore", message=".*dubious year.*", category=ErfaWarning)

    root = tk.Tk()
    root.title("Astro Explorer")
    # Placing every host takes a few seconds; say so instead of showing
    # nothing, which reads as a hang.
    splash = ttk.Label(root, text="Loading the exoplanet catalogue ...", padding=40)
    splash.pack()
    root.update()
    loader = load_full_catalog if args.catalog == "full" else load_reference_catalog
    session = DemoSession(loader())
    splash.destroy()
    DemoShell(root, session, start=args.stop - 1)
    root.mainloop()


if __name__ == "__main__":
    run()
