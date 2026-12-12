import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageSequence, ImageTk

from project import ROOT, sign_name

SIGNS = ("HELLO", "THANK_YOU", "YES", "NO", "FINISHED")


class SignGuide(tk.Toplevel):
    def __init__(self, parent, sign="HELLO"):
        super().__init__(parent)
        self.title("Offline sign guide")
        self.transient(parent)
        self.timer = None
        self.choice = ttk.Combobox(self, state="readonly", values=[sign_name(s) for s in SIGNS])
        self.choice.pack(fill="x", padx=12, pady=8)
        self.choice.current(SIGNS.index(sign))
        self.image = ttk.Label(self, anchor="center")
        self.image.pack(fill="both", expand=True, padx=12)
        self.tip = ttk.Label(self, wraplength=320)
        self.tip.pack(padx=12)
        ttk.Label(self, text="PopSign ASL v1.0 · Starner et al. · CC BY 4.0").pack(padx=12, pady=8)
        self.choice.bind("<<ComboboxSelected>>", self.play)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.play()

    def play(self, _event=None):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        sign = SIGNS[self.choice.current()]
        self.tip.configure(text="In this app, Hello uses a salute. For Hi, wave side to side." if sign == "HELLO" else "")
        path = ROOT / "assets" / "sign-guide" / (sign + ".gif")
        try:
            with Image.open(path) as animation:
                self.frames = [ImageTk.PhotoImage(frame.convert("RGB"), master=self)
                               for frame in ImageSequence.Iterator(animation)]
        except OSError:
            self.image.configure(image="", text="This guide clip is unavailable.")
            return
        self.display(0)

    def display(self, index):
        self.image.configure(image=self.frames[index], text="")
        following = (index + 1) % len(self.frames)
        self.timer = self.after(500 if following == 0 else 100, self.display, following)

    def close(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
        self.destroy()
