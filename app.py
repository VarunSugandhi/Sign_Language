"""Sign Language to Speech. Start the offline desktop app with python app.py."""
import argparse
import math
import time
import tkinter as tk
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

import cv2
from PIL import Image, ImageTk

from features import extract_clip
from project import CLASSIFIER, LABELS, OTHER, phrase
from recognition import Recognizer
from speech import speak
from training.dataset import iter_samples, save_sample

INK, TEAL, PAPER = "#173b40", "#07665f", "#f3f7f6"
APP_NAME = "Sign Language to Speech"


class SignApp:
    def __init__(self, root, collect=False, camera_index=0):
        self.root = root
        self.camera_index = camera_index
        self.camera = None
        self.collect = collect
        self.state = "idle"
        self.frames = []
        self.entries = []
        self.recognizer = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.audio = ThreadPoolExecutor(max_workers=1)
        self.pending = self.speaking = None
        self.counts = Counter()
        self.signer = tk.StringVar()
        self.session = tk.StringVar(value=time.strftime("%Y-%m-%d"))
        self.label = tk.StringVar(value=LABELS[0])
        self.status = tk.StringVar()
        root.title(f"{APP_NAME} | BCG586 Mini Project")
        root.geometry("980x640")
        root.minsize(790, 565)
        root.configure(bg=PAPER)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", padding=(10, 7), font=("Segoe UI", 10))
        style.configure("Action.TButton", background=TEAL, foreground="white")
        style.map("Action.TButton", background=[("active", "#08544e")])

        header = tk.Frame(root, bg=INK, padx=20, pady=13)
        header.pack(fill="x")
        tk.Label(header, text=APP_NAME, font=("Segoe UI", 21, "bold"),
                 fg="white", bg=INK).pack(side="left")
        self.switch = ttk.Button(header, command=self.toggle_mode)
        self.switch.pack(side="right")
        body = tk.Frame(root, bg=PAPER, padx=16, pady=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg="white", padx=12, pady=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        ttk.Label(left, text="Webcam", font=("Segoe UI", 15, "bold"),
                  background="white").grid(sticky="w", pady=(0, 8))
        self.preview = tk.Label(left, text="Camera off", bg="#152f33", fg="white",
                                width=1, height=1, font=("Segoe UI", 14))
        self.preview.grid(row=1, column=0, sticky="nsew")
        controls = tk.Frame(left, bg="white")
        controls.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.camera_button = ttk.Button(controls, text="Start camera", command=self.toggle_camera)
        self.camera_button.pack(side="left", padx=(0, 6))
        self.capture_button = ttk.Button(controls, command=self.capture, style="Action.TButton")
        self.capture_button.pack(side="left")
        self.panel = tk.Frame(body, bg="white", width=300, padx=14, pady=12)
        self.panel.grid(row=0, column=1, sticky="nsew")
        tk.Label(root, textvariable=self.status, anchor="w", wraplength=755, bg=PAPER,
                 fg=INK, font=("Segoe UI", 11), padx=17, pady=8).pack(fill="x")
        self.render_panel()
        root.bind("<space>", self.shortcut)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.timer = root.after(30, self.tick)

    def heading(self, text):
        tk.Label(self.panel, text=text, bg="white", fg=INK,
                 font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(0, 8))

    def render_panel(self):
        for widget in self.panel.winfo_children():
            widget.destroy()
        self.switch.configure(text="Recognition mode" if self.collect else "Collect samples")
        self.capture_button.configure(text="Record sample" if self.collect else "Capture sign")
        self.collection_fields = []
        if self.collect:
            self.heading("Record training samples")
            for title, var in (("Participant ID", self.signer), ("Session", self.session)):
                tk.Label(self.panel, text=title, bg="white").pack(anchor="w")
                field = ttk.Entry(self.panel, textvariable=var)
                field.pack(fill="x", pady=(2, 9))
                self.collection_fields.append(field)
            tk.Label(self.panel, text="Sign to record", bg="white").pack(anchor="w")
            field = ttk.Combobox(self.panel, textvariable=self.label, state="readonly",
                                 values=[*LABELS, OTHER])
            field.pack(fill="x", pady=(2, 8))
            self.collection_fields.append(field)
            self.counter_text = tk.StringVar()
            tk.Label(self.panel, textvariable=self.counter_text, bg="white", fg=TEAL).pack(anchor="w")
            try:
                self.counts = Counter((s.signer, s.label) for s in iter_samples())
                self.status.set("Choose a label, then record one complete performance.")
            except (OSError, ValueError) as error:
                self.status.set(str(error))
        else:
            self.heading("Your message")
            self.message = ScrolledText(self.panel, height=5, width=22, wrap="word",
                                        bg="#edf5f2", fg=INK, font=("Segoe UI", 16),
                                        padx=10, pady=10, relief="flat", state="disabled")
            self.message.pack(fill="both", expand=True, pady=(0, 10))
            bar = tk.Frame(self.panel, bg="white")
            bar.pack(fill="x")
            ttk.Button(bar, text="Undo", command=self.undo).pack(side="left")
            ttk.Button(bar, text="Clear", command=self.clear).pack(side="left", padx=4)
            ttk.Button(bar, text="Speak", command=self.say, style="Action.TButton").pack(side="right")
            self.refresh_message()
            self.status.set("Start the camera to capture a sign." if CLASSIFIER.exists()
                            else "First run: collect samples and train the classifier to enable recognition.")

    def refresh_message(self):
        self.message.configure(state="normal")
        self.message.delete("1.0", "end")
        self.message.insert("end", " ".join(phrase(x) for x in self.entries) or "Your signs will appear here.")
        self.message.see("end")
        self.message.configure(state="disabled")

    def undo(self):
        if self.entries:
            self.entries.pop()
        self.refresh_message()

    def clear(self):
        self.entries.clear()
        self.refresh_message()

    def say(self):
        if self.entries and self.speaking is None:
            text = " ".join(phrase(x, spoken=True) for x in self.entries)
            self.speaking = self.audio.submit(speak, text)
            self.status.set("Speaking…")

    def toggle_mode(self):
        if self.state == "idle":
            self.collect = not self.collect
            self.render_panel()

    def release_camera(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.preview.configure(image="", text="Camera off")
        self.camera_button.configure(text="Start camera")
        self.frames = []

    def toggle_camera(self):
        if self.state != "idle":
            return
        if self.camera is not None:
            self.release_camera()
            self.status.set("Camera stopped.")
            return
        self.camera = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = cv2.VideoCapture(self.camera_index)
        if not self.camera.isOpened():
            self.release_camera()
            self.status.set("Camera unavailable. Check Windows camera access or try --camera 1.")
            return
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera_button.configure(text="Stop camera")
        self.root.focus_set()
        self.status.set("Camera ready.")

    def shortcut(self, event):
        if event.widget.winfo_class() in ("TEntry", "TCombobox", "TButton"):
            return
        self.capture()
        return "break"

    def capture(self):
        if self.state != "idle":
            return
        if self.camera is None:
            self.status.set("Start the camera first.")
            return
        self.target = (self.label.get(), self.signer.get().strip(), self.session.get().strip())
        if self.collect and not all(self.target):
            self.status.set("Enter a participant ID and session first.")
            return
        if not self.collect and not CLASSIFIER.exists():
            self.status.set("Collect examples and train the classifier first. See README.md.")
            return
        self.frames = []
        self.start = time.monotonic() + 1.5
        self.state = "capture"
        for field in self.collection_fields:
            field.state(["disabled"])
        self.switch.state(["disabled"])
        self.capture_button.state(["disabled"])
        self.camera_button.state(["disabled"])
        self.root.focus_set()

    def process(self, frames, target, collection):
        seq = extract_clip(frames)
        if collection:
            save_sample(seq, *target)
            return None
        if self.recognizer is None:
            self.recognizer = Recognizer()
        return self.recognizer.predict(seq)[0]

    def unlock(self):
        self.state = "idle"
        for field in self.collection_fields:
            field.state(["!disabled"])
        for button in (self.switch, self.capture_button, self.camera_button):
            button.state(["!disabled"])

    def check_worker(self):
        if self.pending is not None and self.pending.done():
            try:
                guess = self.pending.result()
                if self.collect:
                    label, signer, _ = self.target
                    self.counts[(signer.casefold(), label)] += 1
                    self.status.set(f"Saved {label} for {signer}.")
                else:
                    elapsed = time.monotonic() - self.capture_end
                    if guess is not None:
                        self.entries.append(guess)
                        self.refresh_message()
                    result = phrase(guess) if guess is not None else "Please try again."
                    self.status.set(f"{result}   ·   Result in {elapsed:.2f} s")
            except Exception as error:
                self.status.set(f"Capture failed: {error}")
            self.pending = None
            self.unlock()
        if self.speaking is not None and self.speaking.done():
            try:
                self.speaking.result()
                if self.state == "idle":
                    self.status.set("Speech complete.")
            except Exception as error:
                self.status.set(f"Speech unavailable: {error}")
            self.speaking = None

    def tick(self):
        self.check_worker()
        if self.collect:
            key = (self.signer.get().strip().casefold(), self.label.get())
            self.counter_text.set(f"{self.counts[key]} samples for this participant and sign")
        if self.camera is not None:
            try:
                ok, frame = self.camera.read()
            except cv2.error:
                ok, frame = False, None
            now = time.monotonic()
            if not ok or frame is None or frame.size == 0:
                self.release_camera()
                if self.state == "capture":
                    self.unlock()
                self.status.set("Camera disconnected. Reconnect and press Start camera.")
            else:
                if self.state == "capture":
                    delta = now - self.start
                    if delta < 0:
                        self.status.set(f"Get ready… {math.ceil(-delta)}")
                    elif delta < 2:
                        self.status.set(f"Sign now   ·   {2-delta:.1f} s")
                        if not self.frames or now - self.frames[-1][0] >= 0.05:
                            self.frames.append((now, frame.copy()))
                    else:
                        self.state = "processing"
                        self.capture_end = now
                        self.status.set("Reading hand movements…")
                        self.pending = self.executor.submit(self.process, self.frames, self.target, self.collect)
                        self.frames = []
                rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                image.thumbnail((max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height())))
                self.photo = ImageTk.PhotoImage(image)
                self.preview.configure(image=self.photo, text="")
        self.timer = self.root.after(20, self.tick)

    def close(self):
        self.root.after_cancel(self.timer)
        self.release_camera()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.audio.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main(collect=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", default=collect)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    root = tk.Tk()
    SignApp(root, args.collect, args.camera)
    root.mainloop()


if __name__ == "__main__":
    main()
