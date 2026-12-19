"""Local preferences for the camera, recognition and offline voice."""
import json
import tkinter as tk

import customtkinter as ui

from cameras import available_cameras, selected_camera
from interface import INK, MINT, PAPER, SOFT, TEAL, button, card, label
from project import WORK
from speech import voice_name

PATH = WORK / "settings.json"
DEFAULTS = dict(mode="Continuous", auto=False, confirm=False, overlay=True, rate=0, volume=100)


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
    for name, valid in (("mode", ("Continuous", "Single sign")),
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
    def __init__(self, parent, options, save, selection=None, camera_on=False):
        super().__init__(parent, fg_color=PAPER)
        self.title("Settings")
        self.geometry("438x525+185+35")
        self.minsize(410, 520)
        self.transient(parent)
        self.grab_set()
        self.save = save
        self.values = {}
        panel = card(self)
        panel.pack(fill="both", expand=True, padx=16, pady=16)
        label(panel, "Camera & recognition", 19, True).pack(anchor="w", padx=20, pady=(14, 6))
        self.selection = selection
        self.camera_on = camera_on
        self.devices = {}
        label(panel, "Stop the camera to switch devices." if camera_on else "Camera").pack(anchor="w", padx=20)
        row = ui.CTkFrame(panel, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=(0, 8))
        self.camera = ui.CTkOptionMenu(row, values=[""], dynamic_resizing=False, height=36,
                                       fg_color=SOFT, text_color=INK, text_color_disabled=INK,
                                       button_color=MINT, button_hover_color="#BDEADF")
        if not camera_on:
            button(row, "Refresh", self.refresh_cameras, width=84).pack(side="right", padx=(8, 0))
        self.camera.pack(side="left", fill="x", expand=True)
        self.refresh_cameras()
        for key, title in (("overlay", "Show hand points and lines"), ("confirm", "Review every sign before adding")):
            var = self.values[key] = tk.BooleanVar(self, options[key])
            ui.CTkSwitch(panel, text=title, variable=var, progress_color=TEAL).pack(anchor="w", padx=20, pady=6)
        label(panel, "Offline voice", 19, True).pack(anchor="w", padx=20, pady=(18, 6))
        try:
            voice = voice_name().removeprefix("Microsoft ").replace(" - ", "  ·  ")
        except Exception:
            voice = "Offline speech unavailable"
        label(panel, voice, 14, True, TEAL, fg_color=MINT, corner_radius=9,
              height=36, padx=12, wraplength=300).pack(fill="x", padx=20)
        for key, title, low, high in (("rate", "Speed", -5, 5), ("volume", "Volume", 0, 100)):
            var = self.values[key] = tk.IntVar(self, options[key])
            row = ui.CTkFrame(panel, fg_color="transparent")
            row.pack(fill="x", padx=20, pady=(8, 0))
            label(row, title).pack(side="left")
            value = label(row, color=TEAL, bold=True)
            value.pack(side="right")

            def refresh(*_, field=key, setting=var, display=value):
                n = setting.get()
                display.configure(text=f"{n}%" if field == "volume" else f"{n:+d}" if n else "Normal")

            var.trace_add("write", refresh)
            refresh()
            ui.CTkSlider(panel, from_=low, to=high, number_of_steps=high-low, variable=var,
                         button_color=TEAL, progress_color=TEAL).pack(fill="x", padx=20)
        button(panel, "Save settings", self.apply, True).pack(side="bottom", fill="x", padx=20, pady=16)

    def refresh_cameras(self):
        previous = self.devices.get(self.camera.get(), self.selection)
        cameras = available_cameras()
        self.devices = {device.name: device.key for device in cameras}
        current = selected_camera(cameras, previous)
        self.camera.configure(values=list(self.devices) or ["No camera detected"],
                              state="disabled" if self.camera_on or not cameras else "normal")
        if current:
            self.camera.set(current.name)
        elif not cameras:
            self.camera.set("No camera detected")
        else:
            self.camera.set("Choose a camera")

    def apply(self):
        values = {k: v.get() for k, v in self.values.items()}
        if not self.camera_on and self.camera.get() in self.devices:
            values["camera_selection"] = self.devices[self.camera.get()]
        self.save(values)
        self.destroy()
