"""Local preferences for the camera, recognition and offline voice."""
import json
import tkinter as tk

import customtkinter as ui

from interface import PAPER, TEAL, button, card, label
from project import WORK
from speech import voices

PATH = WORK / "settings.json"
DEFAULTS = dict(camera=0, mode="Continuous", auto=False, confirm=False, overlay=True, voice="", rate=0, volume=100)


def read_options():
    options = DEFAULTS.copy()
    try:
        data = json.loads(PATH.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return options
    if isinstance(data, dict):
        for key, value in DEFAULTS.items():
            if type(data.get(key)) is type(value):
                options[key] = data[key]
    for name, valid in (("mode", ("Continuous", "Single sign")), ("camera", range(10)),
                        ("rate", range(-5, 6)), ("volume", range(101))):
        if options[name] not in valid:
            options[name] = DEFAULTS[name]
    return options


def save_options(options):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = PATH.with_suffix(".partial")
    temp.write_text(json.dumps(options, indent=2), encoding="utf-8")
    temp.replace(PATH)


class Preferences(ui.CTkToplevel):
    def __init__(self, parent, options, save, camera_on):
        super().__init__(parent, fg_color=PAPER)
        self.title("Settings")
        self.geometry("438x540+185+50")
        self.transient(parent)
        self.grab_set()
        self.save = save
        self.values = {}
        panel = card(self)
        panel.pack(fill="both", expand=True, padx=16, pady=16)
        label(panel, "Camera & recognition", 19, True).pack(anchor="w", padx=20, pady=(14, 6))
        for key, title in (("overlay", "Show hand points and lines"), ("confirm", "Review every sign before adding")):
            var = self.values[key] = tk.BooleanVar(self, options[key])
            ui.CTkSwitch(panel, text=title, variable=var, progress_color=TEAL).pack(anchor="w", padx=20, pady=6)
        label(panel, "Stop the camera to switch devices." if camera_on else "Camera number").pack(anchor="w", padx=20)
        self.camera = ui.CTkOptionMenu(panel, values=list(map(str, range(10))), fg_color=TEAL)
        self.camera.set(str(options["camera"]))
        self.camera.pack(fill="x", padx=20)
        if camera_on:
            self.camera.configure(state="disabled")
        label(panel, "Offline voice", 19, True).pack(anchor="w", padx=20, pady=(18, 6))
        try:
            installed = voices()
        except Exception:
            installed = []
        self.voice = ui.CTkOptionMenu(panel, values=["Windows default", *installed], fg_color=TEAL)
        self.voice.set(options["voice"] if options["voice"] in installed else "Windows default")
        self.voice.pack(fill="x", padx=20)
        for key, title, low, high in (("rate", "Speed", -5, 5), ("volume", "Volume", 0, 100)):
            var = self.values[key] = tk.IntVar(self, options[key])
            label(panel, title).pack(anchor="w", padx=20, pady=(8, 0))
            ui.CTkSlider(panel, from_=low, to=high, number_of_steps=high-low, variable=var,
                         button_color=TEAL, progress_color=TEAL).pack(fill="x", padx=20)
        button(panel, "Save settings", self.apply, True).pack(side="bottom", fill="x", padx=20, pady=16)

    def apply(self):
        values = {k: v.get() for k, v in self.values.items()}
        values["camera"] = int(self.camera.get())
        values["voice"] = "" if self.voice.get() == "Windows default" else self.voice.get()
        self.save(values)
        self.destroy()
