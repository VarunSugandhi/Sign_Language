"""Desktop layout for recognition, recording and evaluation."""
import tkinter as tk

import customtkinter as ui
from PIL import Image, ImageDraw, ImageFont

from interface import INK, LINE, MINT, MUTED, PAPER, SOFT, TEAL, WHITE, button, card, font, label, tabs
from project import ROOT, LABELS, OTHER, sign_name
from sign_guide import CATEGORIES
from webcam_test import SIGNS


def icon(code, size=19, color=TEAL):
    face = ImageFont.truetype("segmdl2.ttf", size * 3)
    image = Image.new("RGBA", (size*4, size*4))
    draw = ImageDraw.Draw(image)
    draw.text((size*2, size*2), chr(code), fill=color, font=face, anchor="mm")
    return ui.CTkImage(image, size=(size, size))


def row(parent, **options):
    return ui.CTkFrame(parent, fg_color="transparent", **options)


class Workspace:
    def layout(self):
        root = self.root
        root.configure(fg_color=PAPER)
        scale = root._get_window_scaling()
        sw, sh = int(root.winfo_screenwidth()/scale), int(root.winfo_screenheight()/scale)
        root.after(300, lambda: root.iconbitmap(str(ROOT / "speech.ico")))
        fit = min(1, (sw-24)/1020, (sh-82)/650)
        if fit < 1:
            ui.set_widget_scaling(fit)
            ui.set_window_scaling(fit)
            sw, sh = int(sw/fit), int(sh/fit)
        root.bind("<F11>", lambda _: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
        w, h = min(1170, sw - 32), max(615, min(740, sh - 86))
        root.geometry(f"{w}x{h}+{max(0, (sw-w)//2)}+{max(0, (sh-h-36)//2)}")
        root.minsize(995, 615)
        sidebar = ui.CTkFrame(root, fg_color=WHITE, width=202, corner_radius=0)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        brand = row(sidebar)
        brand.pack(fill="x", padx=12, pady=(28, 34))
        label(brand, image=icon(0xE8F2, 32), width=30, height=44, corner_radius=14,
              fg_color=MINT, anchor="center").pack(side="left", padx=(0, 8))
        label(brand, "Sign Language", 15, True, height=22).pack(anchor="w")
        label(brand, "to Speech", 14, False, MUTED, height=19).pack(anchor="w")
        label(sidebar, "WORKSPACE", 12, True, MUTED).pack(anchor="w", padx=24, pady=(0, 6))
        self.nav_buttons = {}
        for title, code, action in [
                ("Sign & speak", 0xE720, lambda: self.navigate("Sign & speak")),
                ("Sign guide", 0xE82D, self.guide),
                ("Teach signs", 0xE710, lambda: self.navigate("Teach signs")),
                ("Team webcam test", 0xE9D9, lambda: self.navigate("Team webcam test"))]:
            item = button(sidebar, title, action, anchor="w", image=icon(code, 21), border_spacing=7)
            item.configure(fg_color=WHITE, height=46)
            item.pack(fill="x", padx=10, pady=3)
            self.nav_buttons[title] = item
        self.settings_button = button(sidebar, "Settings", self.settings, anchor="w", image=icon(0xE713, 22))
        self.settings_button.configure(fg_color=WHITE)
        self.settings_button.pack(side="bottom", fill="x", padx=16, pady=(4, 18))
        self.model_status = label(sidebar, "Loading model…", 13, True, TEAL)
        self.model_status.pack(side="bottom", anchor="w", padx=24)
        ui.CTkFrame(sidebar, height=1, fg_color=LINE).pack(side="bottom", fill="x", padx=20, pady=10)
        self.content = row(root)
        self.content.pack(fill="both", expand=True, padx=22, pady=(16, 18))
        header = row(self.content)
        header.pack(fill="x", pady=(0, 14))
        self.heading = label(header, "", 28, True)
        self.heading.pack(side="left")
        self.mode = tabs(header, ["Continuous", "Single sign"], self.change_mode)
        self.mode.set(self.options["mode"])
        self.library = card(self.content)
        top = row(self.library)
        top.pack(fill="x", padx=18, pady=(12, 6))
        label(top, "Signs you can try", 17, True).pack(side="left")
        self.categories = tabs(top, list(CATEGORIES), self.show_category)
        self.categories.pack(side="right")
        self.choices = row(self.library)
        self.choices.pack(fill="x", padx=14, pady=(0, 12))
        self.show_category(self.categories.get())
        body = row(self.content)
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=57, uniform="split")
        body.grid_columnconfigure(1, weight=43, uniform="split")
        body.grid_rowconfigure(0, weight=1)
        camera = card(body)
        camera.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        camera.grid_columnconfigure(0, weight=1)
        camera.grid_rowconfigure(1, weight=1)
        bar = row(camera)
        bar.grid(row=0, column=0, sticky="ew", padx=18, pady=(12, 8))
        self.camera_title = label(bar, "Camera", 17, True)
        self.camera_title.pack(side="left")
        label(bar, textvariable=self.tracking, size=12, bold=True, color=TEAL,
              fg_color=MINT, corner_radius=12, padx=12).pack(side="right")
        self.stage = ui.CTkFrame(camera, fg_color="#E8F4F4", corner_radius=12)
        self.stage.grid(row=1, column=0, sticky="nsew", padx=16)
        self.placeholder = row(self.stage)
        self.placeholder.place(relx=.5, rely=.5, anchor="center")
        label(self.placeholder, image=icon(0xE714, 52), height=68, width=48, anchor="center",
              fg_color=WHITE, corner_radius=24).pack(pady=8)
        label(self.placeholder, "Camera is off", 19, True).pack()
        label(self.placeholder, "Start your camera to see your hands.", 14, color=MUTED).pack()
        self.preview = tk.Label(self.stage, bg="#E8F4F4", bd=0)
        self.progress = ui.CTkProgressBar(camera, progress_color=TEAL, fg_color=SOFT, height=5)
        self.progress.grid(row=2, column=0, sticky="ew", padx=18, pady=(8, 0))
        self.progress.set(0)
        self.instruction = label(camera, textvariable=self.status, size=14, color=MUTED, height=44, wraplength=380)
        self.instruction.grid(row=3, column=0, sticky="ew", padx=18)
        controls = row(camera)
        controls.grid(row=4, column=0, sticky="ew", padx=16, pady=(4, 16))
        self.camera_icons = (icon(0xE714, 22, WHITE), icon(0xE714, 22))
        self.camera_button = button(controls, "Start camera", self.toggle_camera, True, image=self.camera_icons[0])
        self.camera_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.capture_button = button(controls, "Capture sign", self.capture)
        self.capture_button.pack(side="right", fill="x", expand=True, padx=(5, 0))
        self.panels = {}
        for page, build in (("Sign & speak", self.compose), ("Teach signs", self.teach),
                            ("Team webcam test", self.benchmark)):
            panel = self.panels[page] = card(body)
            panel.grid(row=0, column=1, sticky="nsew")
            inner = row(panel)
            inner.pack(fill="both", expand=True, padx=18, pady=15)
            build(inner)

    def show_category(self, group):
        for item in self.choices.winfo_children():
            item.destroy()
        signs = [s for s in CATEGORIES[group] if s in self.labels]
        for sign in signs:
            item = button(self.choices, sign_name(sign), lambda s=sign: self.guide(s), width=34)
            item.configure(font=font(13, True))
            item.pack(side="left", fill="x", expand=True, padx=3)

    def compose(self, panel):
        top = row(panel)
        top.pack(fill="x")
        label(top, "Your message", 18, True).pack(side="left")
        self.copy_button = button(top, "Copy", self.copy, width=60, image=icon(0xE8C8, 17))
        self.copy_button.pack(side="right")
        self.message = ui.CTkTextbox(panel, height=60, wrap="word", font=font(18),
                                     fg_color=SOFT, text_color=INK, undo=True, border_spacing=10)
        self.message.pack(fill="both", expand=True, pady=(12, 8))
        self.message.bind("<<Modified>>", self.message_changed)
        tools = row(panel)
        tools.pack(fill="x")
        self.undo_button = button(tools, "Undo", self.undo, width=70, image=icon(0xE7A7))
        self.undo_button.pack(side="left")
        self.clear_button = button(tools, "Clear", self.clear, width=66)
        self.clear_button.pack(side="left", padx=6)
        self.auto = ui.CTkSwitch(tools, text="Auto speak", variable=self.auto_speak, progress_color=TEAL,
                                  width=106, font=font(13))
        self.auto.pack(side="right")
        playback = row(panel)
        playback.pack(fill="x", pady=(8, 8))
        self.replay_button = button(playback, "Replay", lambda: self.play(self.last_spoken), width=75)
        self.replay_button.pack(side="right", padx=(6, 0))
        self.speak_button = button(playback, "Speak", self.say, True, image=icon(0xE767, 21, WHITE))
        self.speak_button.pack(side="left", fill="x", expand=True)
        ui.CTkFrame(panel, height=1, fg_color=LINE).pack(fill="x")
        self.result_title = label(panel, "LAST SIGN", 12, True, MUTED)
        self.result_title.pack(anchor="w", pady=(6, 0))
        self.result = label(panel, "Waiting for a sign", 16, True, TEAL)
        self.result.pack(anchor="w")
        self.review_bar = row(panel)
        for text, accept in [("Add", True), ("Try again", False), ("Dismiss", None)]:
            button(self.review_bar, text, lambda v=accept: self.review(v), accept is True, width=76).pack(
                side="left", padx=(0, 4))
        self.message_controls()

    def teach(self, panel):
        label(panel, "Record an example", 19, True).pack(anchor="w")
        label(panel, "1   Choose a sign", 14, True, MUTED).pack(anchor="w", pady=(14, 2))
        names = {sign_name(s): s for s in (*LABELS, OTHER)}
        menu = ui.CTkOptionMenu(panel, values=list(names), command=lambda name: self.label.set(names[name]),
                                fg_color=SOFT, button_color=TEAL, button_hover_color=INK, text_color=INK,
                                height=38, font=font(), dropdown_font=font())
        menu.set(sign_name(self.label.get()))
        menu.pack(fill="x")
        self.tip = label(panel, wraplength=250, height=72)
        self.tip.pack(fill="x")
        label(panel, "2   Who is signing?", 14, True, MUTED).pack(anchor="w", pady=(6, 2))
        self.capture_fields = [menu]
        fields = row(panel)
        fields.pack(fill="x")
        for title, var in (("Participant ID", self.signer), ("Session", self.session)):
            col = row(fields)
            col.pack(side="left", fill="x", expand=True, padx=(0, 5))
            label(col, title, 13, color=MUTED).pack(anchor="w")
            entry = ui.CTkEntry(col, textvariable=var, width=96, height=36, font=font())
            entry.pack(fill="x")
            self.capture_fields.append(entry)
        label(panel, "3   Record with the camera", 14, True, MUTED).pack(anchor="w", pady=(20, 2))
        label(panel, textvariable=self.counter_text, color=TEAL, bold=True, wraplength=250).pack(anchor="w")
        self.training_button = button(panel, "Review recordings & train", self.open_training, True)
        self.training_button.pack(fill="x", side="bottom")
        label(panel, "Recording saves hand points on this computer. Review your examples before training.",
              13, color=MUTED, wraplength=245).pack(anchor="w", side="bottom", pady=12)

    def benchmark(self, panel):
        label(panel, "Team progress", 19, True).pack(anchor="w")
        self.test_summary = label(panel, color=MUTED)
        self.test_summary.pack(anchor="w", pady=6)
        self.test_progress = ui.CTkProgressBar(panel, progress_color=TEAL, fg_color=SOFT)
        self.test_progress.pack(fill="x")
        self.test_prompt = label(panel, size=16, bold=True, color=TEAL)
        self.test_prompt.pack(anchor="w", pady=(16, 8))
        self.test_tip = label(panel, wraplength=252, height=65)
        self.test_tip.pack(anchor="w")
        self.confusions = label(panel, size=13, color=MUTED, wraplength=252)
        self.confusions.pack(anchor="w", pady=(8, 0))
        label(panel, "Correct / missed by sign", 14, True).pack(anchor="w", pady=(12, 4))
        table = ui.CTkScrollableFrame(panel, fg_color=SOFT, height=110)
        table.pack(fill="both", expand=True)
        self.stats = {}
        for sign in SIGNS:
            line = row(table)
            line.pack(fill="x")
            label(line, sign_name(sign), 13).pack(side="left")
            self.stats[sign] = label(line, color=TEAL, bold=True)
            self.stats[sign].pack(side="right", padx=6)
        label(panel, "Attempts are saved automatically.", 13, color=MUTED).pack(anchor="w", pady=(8, 0))
