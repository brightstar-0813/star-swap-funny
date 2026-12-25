"""Control panel: a small window with sliders for every effect and face feature.

It runs on the main thread next to the OpenCV preview. The live loop calls
`ControlPanel.update()` once per frame, which handles pending clicks and
slider moves without blocking. Every change is applied to the pipeline at
once, so the preview and the virtual camera show it on the next frame.
"""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import colorchooser, simpledialog, ttk

from facefx.config import PICTURE_KEYS, config_sections, load_config, save_config
from facefx.paths import APP_DIR

LOOKS_DIR = APP_DIR / "looks"

# (label, hex). The first entry of each list means "the color in target.png".
EYE_COLORS = [("Target", ""), ("Green", "#6a8a4a"), ("Blue", "#5b7fa6"), ("Gray", "#8a959b"),
              ("Hazel", "#8a7445"), ("Amber", "#a8752e"), ("Brown", "#5a3b22")]
HAIR_COLORS = [("Target", ""), ("Black", "#1c1a19"), ("Dark brown", "#3b2a1f"), ("Brown", "#5e4230"),
               ("Light brown", "#8a6a4c"), ("Dark blond", "#a8895c"), ("Blond", "#c9ac74"),
               ("Auburn", "#7a3b22")]
BEARD_COLORS = [("Target", ""), ("Black", "#1a1716"), ("Dark brown", "#2a1d16"), ("Brown", "#4a3424"),
                ("Light brown", "#76583c"), ("Blond", "#b8955f"), ("Ginger", "#9c6b3c"), ("Gray", "#8c8a86")]
LIP_COLORS = [("Target", ""), ("Natural", "#b77a74"), ("Pink", "#c9747f"), ("Rose", "#b5626c"),
              ("Red", "#a3303b"), ("Berry", "#7d2c44"), ("Pale", "#c79a90")]
SKIN_COLORS = [("Target", ""), ("Very fair", "#f0dbd0"), ("Fair", "#e6c7b4"), ("Light beige", "#d9b699"),
               ("Light olive", "#cbad88"), ("Golden", "#cf9f72"), ("Tan", "#b58058")]

# Shape sliders: (config name, label, low, high). Values are fractions, 0.1 = 10 percent.
SHAPE_ROWS = {
    "Eyes": [("eye_open", "Opening", -0.3, 0.5), ("eye_size", "Size", -0.2, 0.3),
             ("eye_tilt", "Tilt (outer corners)", -0.3, 0.3), ("upper_lid", "Upper lid height", -0.3, 0.3),
             ("lower_lid", "Lower lid height", -0.3, 0.3), ("inner_corner", "Inner corner", -0.3, 0.3),
             ("eye_spacing", "Spacing", -0.15, 0.15)],
    "Brows": [("brow_height", "Height", -0.4, 0.4), ("brow_arch", "Arch", -0.3, 0.3),
              ("brow_inner", "Inner ends", -0.3, 0.3), ("brow_thickness", "Thickness", -0.3, 0.5)],
    "Nose": [("nose_width", "Width (all)", -0.3, 0.3), ("bridge_width", "Bridge width", -0.3, 0.3),
             ("nostril_width", "Nostril width", -0.3, 0.3), ("tip_width", "Tip width", -0.3, 0.3),
             ("nose_length", "Length", -0.2, 0.2), ("tip_height", "Tip lift", -0.2, 0.2)],
    "Mouth": [("mouth_width", "Width", -0.2, 0.25), ("lips", "Lip fullness (both)", -0.3, 0.5),
              ("upper_lip", "Upper lip", -0.4, 0.5), ("lower_lip", "Lower lip", -0.4, 0.5),
              ("mouth_corners", "Corners up / down", -0.3, 0.3), ("philtrum", "Distance to nose", -0.3, 0.3)],
    "Face": [("face_width", "Lower face width", -0.25, 0.25), ("jaw_angle", "Jaw corners", -0.25, 0.25),
             ("chin_width", "Chin width", -0.3, 0.3), ("chin_length", "Chin length", -0.2, 0.3),
             ("cheekbones", "Cheekbones", -0.2, 0.25), ("temples", "Temples", -0.2, 0.2),
             ("forehead", "Forehead height", -0.2, 0.2), ("face_length", "Face length", -0.15, 0.2)],
}

# Depth shading sliders of the sculpt effect: (key, label), 0 to 1.5.
SCULPT_ROWS = {"crease": "Eyelid crease", "socket": "Eye socket depth",
               "bridge": "Nose bridge", "cheeks": "Cheek hollows"}

# Face swap sliders: (key, label), 0 to 1.
SWAP_ROWS = [("skin_detail", "Own skin texture"), ("live_lips", "Own lips"),
             ("live_nose", "Own nose")]

# Picture sliders: (key, label). All run from -1 to 1, 0 leaves the picture alone.
PICTURE_ROWS = [("brightness", "Brightness"), ("contrast", "Contrast"), ("warmth", "Warmth"),
                ("saturation", "Color saturation"), ("skin_detail", "Skin: smooth / sharp")]


class ControlPanel:
    def __init__(self, pipeline, title: str = "FaceFX controls"):
        self.pipeline = pipeline
        self.root = tk.Tk()
        self.root.title(title)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.hide)
        self.alive = True
        self._enabled: dict[str, tk.BooleanVar] = {}
        self._strength: dict[str, tk.DoubleVar] = {}
        self._shape: dict[str, tk.DoubleVar] = {}
        self._color: dict[str, tk.StringVar] = {}
        self._picture: dict[str, tk.DoubleVar] = {}
        self._sculpt: dict[str, tk.DoubleVar] = {}
        self._swap: dict[str, tk.DoubleVar] = {}
        self._swap_status = tk.StringVar()
        self._soften = tk.IntVar()
        self._look = tk.StringVar()
        self._master = tk.DoubleVar(value=pipeline.master)
        self._bypass = tk.BooleanVar(value=pipeline.bypass)
        self._status = tk.StringVar(value="Changes show at once. Save keeps them for next time.")
        self._build()
        self._saved = self._snapshot()
        self.sync()

    # ----- layout -----------------------------------------------------------

    def _build(self) -> None:
        outer = ttk.Frame(self.root, padding=8)
        outer.grid()
        tabs = self._tabs = ttk.Notebook(outer)
        tabs.grid(row=0, column=0, sticky="nsew")

        def tab(title: str):
            page = ttk.Frame(tabs, padding=(6, 6, 6, 0))
            tabs.add(page, text=title)
            left, right = ttk.Frame(page), ttk.Frame(page)
            left.grid(row=0, column=0, sticky="n", padx=(0, 8))
            right.grid(row=0, column=1, sticky="n")
            return left, right

        left, right = tab("Face swap")
        g = self._group(left, "Face swap")
        self._effect_row(g, "swap", "Swap toward target", 0, 1.2)
        for key, label in SWAP_ROWS:
            row = self._next_row(g)
            var = self._swap[key] = tk.DoubleVar()
            ttk.Label(g, text=label).grid(row=row, column=0, sticky="w")
            self._scale(g, row, var, 0.0, 1.0, 0.05, lambda _v, k=key: self._set_swap(k))
        g = self._group(right, "Status")
        ttk.Label(g, textvariable=self._swap_status, width=44, wraplength=300).grid(row=0, column=0, sticky="w")
        ttk.Label(g, foreground="#555", wraplength=300, justify="left", text=(
            "The swap changes the whole face: eyes, brows, nose, mouth and skin. "
            "The other tabs work on top of it. Moles, shading, shape and depth "
            "were made for use without the swap, so keep them low or off with it."
        )).grid(row=1, column=0, sticky="w", pady=(6, 0))

        left, right = tab("Colors and skin")
        g = self._group(left, "Eyes")
        self._effect_row(g, "eyes", "Eye and pupil effect", 0, 2.5)
        ttk.Label(g, text="Untick for your own eyes (key 1).", foreground="#555").grid(
            row=self._next_row(g), column=0, columnspan=3, sticky="w")
        self._color_row(g, "eyes", EYE_COLORS)
        g = self._group(left, "Hair and eyebrows")
        self._effect_row(g, "hair", "Hair color change", 0, 2.5)
        self._color_row(g, "hair", HAIR_COLORS)
        self._effect_row(g, "brows", "Eyebrow hairs", 0, 2.0)
        g = self._group(left, "Beard")
        self._effect_row(g, "beard", "Beard density", 0, 3.0)
        self._color_row(g, "beard", BEARD_COLORS)
        g = self._group(right, "Skin")
        self._effect_row(g, "skin", "Skin tone", 0, 1.5)
        self._color_row(g, "skin", SKIN_COLORS)
        self._effect_row(g, "contour", "Shading of target", 0, 2.0)
        self._effect_row(g, "marks", "Moles", 0, 2.0)
        g = self._group(right, "Lips")
        self._effect_row(g, "lip_color", "Lip color change", 0, 2.0)
        self._color_row(g, "lip_color", LIP_COLORS)

        left, right = tab("Eyes and brows")
        g = self._group(left, "Eye shape")
        self._shape_rows(g, "Eyes")
        g = self._group(right, "Eyebrow shape")
        self._shape_rows(g, "Brows")
        g = self._group(right, "Eye depth")
        self._sculpt_rows(g, ("crease", "socket"))

        left, right = tab("Nose and mouth")
        g = self._group(left, "Nose")
        self._shape_rows(g, "Nose")
        self._sculpt_rows(g, ("bridge",))
        g = self._group(right, "Mouth")
        self._shape_rows(g, "Mouth")

        left, right = tab("Face")
        g = self._group(left, "Face shape")
        self._shape_rows(g, "Face")
        self._sculpt_rows(g, ("cheeks",))
        g = self._group(right, "All shape and depth changes")
        self._effect_row(g, "shape", "Shape changes", 0, 2.0)
        self._effect_row(g, "sculpt", "Depth shading", 0, 2.0)
        row = self._next_row(g)
        ttk.Label(g, text="Soft skin around changes").grid(row=row, column=0, sticky="w")
        self._scale(g, row, self._soften, 0, 8, 1, lambda _v: self._set_soften())
        row = self._next_row(g)
        ttk.Button(g, text="Shapes and depth to 0", command=self.zero_shapes).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(4, 0))

        left, right = tab("Picture and looks")
        g = self._group(left, "Picture")
        for key, label in PICTURE_ROWS:
            row = self._next_row(g)
            var = self._picture[key] = tk.DoubleVar()
            ttk.Label(g, text=label).grid(row=row, column=0, sticky="w")
            self._scale(g, row, var, -1.0, 1.0, 0.05, lambda _v, k=key: self._set_picture(k))
        row = self._next_row(g)
        ttk.Button(g, text="Picture to 0", command=self.zero_picture).grid(row=row, column=0, sticky="w", pady=(4, 0))

        g = self._group(right, "Looks")
        row = self._next_row(g)
        ttk.Label(g, text="Saved look").grid(row=row, column=0, sticky="w")
        self._look_box = ttk.Combobox(g, textvariable=self._look, state="readonly", width=22,
                                      postcommand=self._refresh_looks)
        self._look_box.grid(row=row, column=1, columnspan=2, sticky="w")
        self._look_box.bind("<<ComboboxSelected>>", lambda _e: self.load_look(self._look.get()))
        row = self._next_row(g)
        looks = ttk.Frame(g)
        looks.grid(row=row, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Button(looks, text="Save as look...", command=self.save_look).grid(row=0, column=0, padx=(0, 4))
        ttk.Button(looks, text="Delete look", command=self.delete_look).grid(row=0, column=1)
        self._refresh_looks()

        # Always visible, below the tabs.
        g = ttk.LabelFrame(outer, text="Overall", padding=(8, 2, 8, 6))
        g.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(g, text="All effects").grid(row=0, column=0, sticky="w")
        self._scale(g, 0, self._master, 0.0, 1.5, 0.05, lambda _v: self._set_master())
        ttk.Checkbutton(g, text="Before / after (all effects off)", variable=self._bypass,
                        command=self._set_bypass).grid(row=0, column=3, sticky="w", padx=(16, 0))
        buttons = ttk.Frame(g)
        buttons.grid(row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Button(buttons, text="Save to config.toml", command=self.save).grid(row=0, column=0, padx=(0, 4))
        ttk.Button(buttons, text="Undo changes", command=self.revert).grid(row=0, column=1, padx=(0, 4))

        ttk.Label(outer, textvariable=self._status, foreground="#555").grid(
            row=2, column=0, sticky="w", pady=(6, 0))

    def _group(self, parent, title: str) -> ttk.LabelFrame:
        g = ttk.LabelFrame(parent, text=title, padding=(8, 2, 8, 6))
        g.grid(row=len(parent.grid_slaves()), column=0, sticky="ew", pady=(0, 6))
        g.columnconfigure(0, minsize=150)  # line the sliders up across groups
        g._rows = 0  # type: ignore[attr-defined]
        return g

    @staticmethod
    def _scale(g, row: int, var: tk.DoubleVar, low: float, high: float, step: float, command) -> None:
        """A slider with its value printed to the right, which keeps each row short."""
        tk.Scale(g, variable=var, from_=low, to=high, resolution=step, orient="horizontal", length=170,
                 showvalue=False, sliderlength=22, width=12, command=command).grid(row=row, column=1, sticky="w")
        text = tk.StringVar()
        fmt = "{:.0f}" if step >= 1 else "{:+.2f}" if low < 0 else "{:.2f}"
        var.trace_add("write", lambda *_: text.set(fmt.format(var.get())))
        text.set(fmt.format(var.get()))
        ttk.Label(g, textvariable=text, width=6, anchor="e").grid(row=row, column=2, sticky="e", padx=(4, 0))

    @staticmethod
    def _next_row(g) -> int:
        g._rows += 1
        return g._rows

    def _effect_row(self, g, name: str, label: str, low: float, high: float) -> None:
        row = self._next_row(g)
        on = self._enabled[name] = tk.BooleanVar()
        val = self._strength[name] = tk.DoubleVar()
        ttk.Checkbutton(g, text=label, variable=on, command=lambda: self._set_enabled(name)).grid(
            row=row, column=0, sticky="w")
        self._scale(g, row, val, low, high, 0.05, lambda _v: self._set_strength(name))

    def _shape_rows(self, g, group: str) -> None:
        for key, label, low, high in SHAPE_ROWS[group]:
            row = self._next_row(g)
            var = self._shape[key] = tk.DoubleVar()
            ttk.Label(g, text=label).grid(row=row, column=0, sticky="w")
            self._scale(g, row, var, low, high, 0.01, lambda _v, k=key: self._set_shape(k))

    def _sculpt_rows(self, g, keys) -> None:
        for key in keys:
            row = self._next_row(g)
            var = self._sculpt[key] = tk.DoubleVar()
            ttk.Label(g, text=SCULPT_ROWS[key]).grid(row=row, column=0, sticky="w")
            self._scale(g, row, var, 0.0, 1.5, 0.05, lambda _v, k=key: self._set_sculpt(k))

    def _color_row(self, g, name: str, presets) -> None:
        row = self._next_row(g)
        var = self._color[name] = tk.StringVar()
        ttk.Label(g, text="Color").grid(row=row, column=0, sticky="w")
        box = ttk.Combobox(g, values=[p[0] for p in presets] + ["Custom..."], state="readonly", width=14)
        box.grid(row=row, column=1, sticky="w")
        swatch = tk.Label(g, width=3, relief="solid", borderwidth=1)
        swatch.grid(row=row, column=2, sticky="w", padx=(6, 0))
        box._presets, box._swatch = presets, swatch  # type: ignore[attr-defined]
        box.bind("<<ComboboxSelected>>", lambda _e: self._pick_color(name, box))
        setattr(self, f"_{name}_box", box)

    # ----- changes from the panel ------------------------------------------

    def _effect(self, name: str):
        return self.pipeline.effects.get(name)

    def _set_enabled(self, name: str) -> None:
        e = self._effect(name)
        if e is not None:
            e.enabled = self._enabled[name].get()

    # Tk may also call a slider's command when sync() sets its variable. Those
    # calls carry the value the pipeline already has (rounded to the slider's
    # step), so a change smaller than half a step is ignored.

    def _set_strength(self, name: str) -> None:
        e = self._effect(name)
        new = float(self._strength[name].get())
        if e is None or abs(new - e.strength) < 0.026:
            return
        e.strength = new
        if new > 0 and not e.enabled:  # moving a slider means "I want this"
            e.enabled = True
            self._enabled[name].set(True)

    def _set_shape(self, key: str) -> None:
        sliders = self.pipeline.shape.sliders
        new = float(self._shape[key].get())
        if abs(new - getattr(sliders, key)) < 0.006:
            return
        setattr(sliders, key, new)
        if not self.pipeline.shape.enabled:
            self.pipeline.shape.enabled = True
            self._enabled["shape"].set(True)

    def _set_sculpt(self, key: str) -> None:
        sculpt = self.pipeline.sculpt
        new = float(self._sculpt[key].get())
        if abs(new - getattr(sculpt, key)) < 0.026:
            return
        setattr(sculpt, key, new)
        if new > 0 and not sculpt.enabled:
            sculpt.enabled = True
            self._enabled["sculpt"].set(True)

    def _set_soften(self) -> None:
        self.pipeline.shape.sliders.soften = int(self._soften.get())

    def _set_picture(self, key: str) -> None:
        pic = self.pipeline.picture
        new = float(self._picture[key].get())
        if abs(new - getattr(pic, key)) >= 0.026:
            setattr(pic, key, new)

    def _set_swap(self, key: str) -> None:
        swap = self.pipeline.swap
        new = float(self._swap[key].get())
        if abs(new - getattr(swap, key)) >= 0.026:
            setattr(swap, key, new)

    def _show_swap_status(self) -> None:
        swap = self.pipeline.swap
        text = swap.status if swap.enabled else "off"
        if text != self._swap_status.get():
            self._swap_status.set(text)

    def _set_master(self) -> None:
        new = float(self._master.get())
        if abs(new - self.pipeline.master) >= 0.026:
            self.pipeline.master = new

    def _set_bypass(self) -> None:
        self.pipeline.bypass = bool(self._bypass.get())

    def _pick_color(self, name: str, box: ttk.Combobox) -> None:
        choice = box.get()
        if choice == "Custom...":
            # The picker is modal: the video pauses until it closes.
            current = getattr(self.pipeline.cfg, name).color or "#806040"
            picked = colorchooser.askcolor(color=current, title=f"{name} color", parent=self.root)[1]
            if not picked:
                self._show_color(name)
                return
            color = picked
        else:
            color = dict(box._presets)[choice]
        self.pipeline.set_color(name, color)
        e = self._effect(name)
        if e is not None and not e.enabled:
            e.enabled = True
            self._enabled[name].set(True)
        if e is not None and e.strength <= 0:
            e.strength = 1.0
            self._strength[name].set(1.0)
        if e is not None and name == "skin" and color and e.strength < 0.8:
            e.strength = 0.8  # the default for the target's own tone is too faint to show a chosen one
            self._strength[name].set(0.8)
        self._show_color(name)

    def _show_color(self, name: str) -> None:
        box = getattr(self, f"_{name}_box")
        color = getattr(self.pipeline.cfg, name).color
        names = {hex_: label for label, hex_ in box._presets}
        box.set(names.get(color, "Custom..." if color else "Target"))
        box._swatch.configure(background=color or self.root.cget("background"))

    # ----- buttons ---------------------------------------------------------

    def save(self) -> None:
        try:
            cfg = self.pipeline.current_config(bake_master=True)
            path = save_config(cfg)
        except Exception as exc:  # read-only folder, file in use
            self._status.set(f"Could not save: {exc}")
            return
        # The overall strength is now part of each effect's strength.
        for name in self._strength:
            e = self._effect(name)
            if e is not None:
                e.strength = getattr(cfg, name).strength
        self.pipeline.master = 1.0
        self._saved = self._snapshot()
        self.sync()
        self._status.set(f"Saved to {path}")

    def revert(self) -> None:
        self._restore(self._saved)
        self._status.set("Back to the last saved settings.")

    def zero_shapes(self) -> None:
        for key in self._shape:
            setattr(self.pipeline.shape.sliders, key, 0.0)
        for key in self._sculpt:
            setattr(self.pipeline.sculpt, key, 0.0)
        self.sync()
        self._status.set("Shape and depth sliders at 0. The measured target shape still applies while 'Shape changes' is on.")

    def zero_picture(self) -> None:
        for key in PICTURE_KEYS:
            setattr(self.pipeline.picture, key, 0.0)
        self.sync()
        self._status.set("Picture adjustments off.")

    # ----- looks -------------------------------------------------------------

    @staticmethod
    def look_names() -> list[str]:
        if not LOOKS_DIR.is_dir():
            return []
        return sorted(p.stem for p in LOOKS_DIR.glob("*.toml"))

    def _refresh_looks(self) -> None:
        self._look_box.configure(values=self.look_names())

    def save_look(self) -> None:
        # The name dialog is modal: the video pauses until it closes.
        name = simpledialog.askstring("Save look", "Name for this look:", parent=self.root)
        if not name:
            return
        safe = re.sub(r'[\\/:*?"<>|]+', "_", name.strip()).strip(". ")
        if not safe:
            self._status.set("That name cannot be used for a file.")
            return
        try:
            LOOKS_DIR.mkdir(parents=True, exist_ok=True)
            path = save_config(self.pipeline.current_config(bake_master=True), LOOKS_DIR / f"{safe}.toml")
        except Exception as exc:
            self._status.set(f"Could not save the look: {exc}")
            return
        self._refresh_looks()
        self._look.set(safe)
        self._status.set(f"Saved look '{safe}' to {path}")

    def load_look(self, name: str) -> None:
        path = LOOKS_DIR / f"{name}.toml"
        try:
            cfg = load_config(path)
        except Exception as exc:  # hand-edited file with a mistake in it
            self._status.set(f"Could not load '{name}': {exc}")
            return
        self.pipeline.apply_config(cfg)
        self.sync()
        self._status.set(f"Look '{name}' loaded. Save keeps it as the start-up look.")

    def delete_look(self) -> None:
        name = self._look.get()
        if not name:
            self._status.set("Pick a saved look first.")
            return
        try:
            (LOOKS_DIR / f"{name}.toml").unlink()
        except OSError as exc:
            self._status.set(f"Could not delete '{name}': {exc}")
            return
        self._look.set("")
        self._refresh_looks()
        self._status.set(f"Deleted look '{name}'.")

    def _snapshot(self) -> dict:
        cfg = self.pipeline.current_config(bake_master=False)
        snap = {sec: dict(vals) for sec, vals in config_sections(cfg).items()}
        snap["_master"] = self.pipeline.master
        return snap

    def _restore(self, snap: dict) -> None:
        p = self.pipeline
        for name, values in snap.items():
            if name.startswith("_"):
                continue
            e = p.effects.get(name)
            if e is not None:
                e.enabled = values["enabled"]
                e.strength = values["strength"]
            if "color" in values:
                p.set_color(name, values["color"])
        for key in self._shape:
            setattr(p.shape.sliders, key, snap["shape"][key])
        p.shape.sliders.soften = int(snap["shape"]["soften"])
        for key in self._sculpt:
            setattr(p.sculpt, key, snap["sculpt"][key])
        for key in self._swap:
            setattr(p.swap, key, snap["swap"][key])
        for key in self._picture:
            setattr(p.picture, key, snap["picture"][key])
        p.master = snap["_master"]
        self.sync()

    # ----- loop hooks ------------------------------------------------------

    def sync(self) -> None:
        """Show the pipeline's current values (after keyboard shortcuts, for example)."""
        if not self.alive:
            return
        p = self.pipeline
        for name, var in self._enabled.items():
            e = p.effects.get(name)
            if e is not None:
                var.set(bool(e.enabled))
                self._strength[name].set(round(float(e.strength), 2))
        for key, var in self._shape.items():
            var.set(round(float(getattr(p.shape.sliders, key)), 2))
        for key, var in self._sculpt.items():
            var.set(round(float(getattr(p.sculpt, key)), 2))
        self._soften.set(int(p.shape.sliders.soften))
        for key, var in self._swap.items():
            var.set(round(float(getattr(p.swap, key)), 2))
        self._show_swap_status()
        for key, var in self._picture.items():
            var.set(round(float(getattr(p.picture, key)), 2))
        self._master.set(p.master)
        self._bypass.set(p.bypass)
        for name in self._color:
            self._show_color(name)

    def update(self) -> None:
        """Handle pending panel events. Call once per frame; never blocks."""
        if not self.alive:
            return
        try:
            self._show_swap_status()
            self.root.update()
        except tk.TclError:  # the window was destroyed
            self.alive = False

    def hide(self) -> None:
        self.root.withdraw()

    def show(self) -> None:
        if self.alive:
            self.root.deiconify()
            self.root.lift()

    def close(self) -> None:
        if self.alive:
            self.alive = False
            try:
                self.root.destroy()
            except tk.TclError:
                pass
