"""Searchable offline demonstrations for the active vocabulary."""
import tkinter as tk
from types import SimpleNamespace

import customtkinter as ui
import numpy as np
from PIL import Image, ImageOps, ImageSequence, ImageTk

from camera_preview import draw_hands
from interface import INK, MINT, MUTED, PAPER, TEAL, WHITE, button, card, font, label
from project import ESSENTIALS, RECORDING_TIPS, ROOT, sign_name

SIGNS = ("HELLO", "THANK_YOU", "YES", "NO", "FINISHED")
CATEGORIES = {
    "Everyday": (*SIGNS, "I_LOVE_YOU", "AGAIN"),
    "Essentials": ESSENTIALS,
    "Gestures": ("HI", "THUMBS_UP", "THUMBS_DOWN", "COME_HERE", "STOP"),
    "Numbers": tuple("0123456789"),
}
ASSETS = ROOT / "assets" / "sign-guide"


def examples(sign):
    if sign in SIGNS:
        with Image.open(ASSETS / (sign + ".gif")) as clip:
            for frame in ImageSequence.Iterator(clip):
                yield frame.convert("RGB")
    else:
        with np.load(ASSETS / "illustrations.npz", allow_pickle=False) as samples:
            sequence = samples[sign]
        for frame in sequence:
            hands = [[SimpleNamespace(x=.09 + .82*x, y=.09 + .82*y) for x, y in hand]
                     for hand in frame if np.isfinite(hand).all()]
            if hands:
                canvas = np.full((340, 340, 3), [233, 246, 245], dtype=np.uint8)
                draw_hands(canvas, hands)
                yield Image.fromarray(canvas)


class SignGuide(ui.CTkToplevel):
    def __init__(self, parent, sign="HELLO", supported=None):
        super().__init__(parent, fg_color=PAPER)
        self.title("Sign guide")
        self.geometry("766x565+135+45")
        self.minsize(710, 540)
        self.transient(parent)
        self.timer = None
        self.supported = supported if supported is not None else [s for group in CATEGORIES.values() for s in group]
        left = card(self)
        left.pack(side="left", fill="y", padx=16, pady=16)
        label(left, "Sign guide", 22, True).pack(anchor="w", padx=16, pady=12)
        self.search = ui.CTkEntry(left, placeholder_text="Search signs", width=210, height=36, font=font())
        self.search.pack(padx=14, fill="x")
        self.search.bind("<KeyRelease>", self.filter)
        self.library = ui.CTkScrollableFrame(left, fg_color=WHITE, width=214)
        self.library.pack(fill="both", expand=True, padx=8, pady=10)
        right = card(self)
        right.pack(fill="both", expand=True, padx=(0, 16), pady=16)
        self.title_text = label(right, "", 21, True)
        self.title_text.pack(pady=(14, 6))
        self.image = tk.Label(right, bg=WHITE, fg=INK, bd=0)
        self.image.pack(fill="both", expand=True)
        self.credit = label(right, color=MUTED, size=12)
        self.credit.pack()
        self.tip = label(right, wraplength=365)
        self.tip.pack(padx=16, pady=6)
        row = ui.CTkFrame(right, fg_color="transparent")
        row.pack(pady=(4, 16))
        button(row, "Replay", self.replay, True, width=100).pack(side="left", padx=14)
        self.slow = ui.CTkSwitch(row, text="Slow motion", progress_color=TEAL)
        self.slow.pack(side="left")
        self.sign = sign
        self.filter()
        self.select(sign)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _: self.close())

    def filter(self, event=None):
        for child in self.library.winfo_children():
            child.destroy()
        self.buttons = {}
        query = self.search.get().strip().casefold()
        for group, signs in CATEGORIES.items():
            matches = [s for s in signs if s in self.supported and query in sign_name(s).casefold()]
            if matches:
                label(self.library, group.upper(), 12, True, MUTED).pack(anchor="w", padx=6, pady=(6, 0))
            for sign in matches:
                item = button(self.library, sign_name(sign), lambda s=sign: self.select(s), anchor="w")
                item.configure(fg_color=MINT if sign == self.sign else WHITE)
                item.pack(fill="x")
                self.buttons[sign] = item
        if not self.buttons:
            label(self.library, "No matching signs", color=MUTED).pack(pady=12)

    def select(self, sign):
        self.sign = sign
        for key, item in self.buttons.items():
            item.configure(fg_color=MINT if key == sign else WHITE)
        self.title_text.configure(text=sign_name(sign))
        self.tip.configure(text=RECORDING_TIPS.get(sign, ""))
        self.credit.configure(text="PopSign ASL v1.0 · Starner et al. · CC BY 4.0" if sign in SIGNS
                              else "Illustrated hand positions · Follow the tip below")
        try:
            scale = self._get_window_scaling()
            size = int(306 * scale)
            self.frames = [ImageTk.PhotoImage(ImageOps.contain(img, (size, size)), master=self)
                           for img in examples(sign)]
        except (OSError, KeyError, ValueError):
            self.frames = []
            self.credit.configure(text="")
        self.replay()

    def replay(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        if self.frames:
            self.display(0)
        else:
            self.image.configure(image="", text="Follow the instructions below.")

    def display(self, index):
        self.image.configure(image=self.frames[index], text="")
        following = (index + 1) % len(self.frames)
        self.timer = self.after(600 if not following else 180 if self.slow.get() else 90, self.display, following)

    def close(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
        self.destroy()
