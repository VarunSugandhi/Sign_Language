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

from camera_preview import HandPreview
from features import extract_clip, mirrored_rgb
from project import CLASSIFIER, DEMO_LABELS, LABELS, OTHER, RECORDING_TIPS, phrase, sign_name
from recognition import Recognizer, needs_confirmation, read_config, rejection_reason
from sign_guide import SIGNS as GUIDE_SIGNS, SignGuide
from webcam_test import TRIALS, WebcamTest
from speech import speak
from training.dataset import iter_samples, save_sample
from training.dialog import TrainingDialog

INK, TEAL, PAPER = "#173b40", "#07665f", "#f3f7f6"
APP_NAME = "Sign Language to Speech"


class SignApp:
    def __init__(self, root, collect=False, camera_index=0):
        self.root = root
        self.camera_index = camera_index
        self.camera = None
        self.collect = collect
        self.test = None
        self.review_label = None
        self.confirm_every_sign = tk.BooleanVar(root, value=False)
        self.state = "idle"
        self.frames = []
        self.entries = []
        self.recognizer = None
        self.model_ready = False
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.audio = ThreadPoolExecutor(max_workers=1)
        self.preview_worker = ThreadPoolExecutor(max_workers=1)
        self.hand_preview = self.preview_job = None
        self.preview_has_result = False
        self.pending = self.speaking = None
        self.counts = Counter()
        self.signer = tk.StringVar()
        self.session = tk.StringVar(value=time.strftime("%Y-%m-%d"))
        self.label = tk.StringVar(value=DEMO_LABELS[0])
        self.status = tk.StringVar()
        self.tracking = tk.StringVar(value="Camera off")
        root.title(f"{APP_NAME} | BCG586 Mini Project")
        root.geometry("980x640")
        root.minsize(790, 565)
        root.configure(bg=PAPER)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", padding=(10, 7), font=("Segoe UI", 10))
        style.configure("Action.TButton", background=TEAL, foreground="white")
        style.map("Action.TButton", background=[("disabled", "#d8e3e1"), ("active", "#08544e")],
                  foreground=[("disabled", "#465c59")])
        style.configure("Nav.TButton", background=INK, foreground="white", borderwidth=0)
        style.map("Nav.TButton", background=[("selected", "#d7eee7"), ("active", "#285359")],
                  foreground=[("selected", INK)])

        header = tk.Frame(root, bg=INK, padx=20, pady=13)
        header.pack(fill="x")
        tk.Label(header, text=APP_NAME, font=("Segoe UI", 21, "bold"),
                 fg="white", bg=INK).pack(side="left")
        nav = tk.Frame(header, bg=INK)
        nav.pack(side="right")
        self.nav_buttons = []
        for collect_mode, title in ((False, "Sign & speak"), (True, "Teach signs")):
            button = ttk.Button(nav, text=title, style="Nav.TButton",
                                command=lambda mode=collect_mode: self.set_mode(mode))
            button.pack(side="left", padx=2)
            self.nav_buttons.append(button)
        body = tk.Frame(root, bg=PAPER, padx=16, pady=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3, uniform="body")
        body.columnconfigure(1, weight=2, uniform="body")
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg="white", padx=12, pady=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        camera_header = tk.Frame(left, bg="white")
        camera_header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        tk.Label(camera_header, text="Camera", font=("Segoe UI", 15, "bold"),
                 bg="white", fg=INK).pack(side="left")
        tk.Label(camera_header, textvariable=self.tracking, bg="white", fg=TEAL).pack(side="right")
        self.preview = tk.Label(left, text="Start your camera to see your hands", bg="#152f33", fg="white",
                                width=1, height=1, font=("Segoe UI", 14))
        self.preview.grid(row=1, column=0, sticky="nsew")
        controls = tk.Frame(left, bg="white")
        self.prompt = tk.Label(left, textvariable=self.status, anchor="w", justify="left", bg="white",
                               fg=INK, font=("Segoe UI", 11), wraplength=390)
        self.prompt.grid(row=2, column=0, sticky="ew", pady=(8, 4))
        self.prompt.bind("<Configure>", lambda event: self.prompt.configure(wraplength=max(80, event.width - 4)))
        controls.grid(row=3, column=0, sticky="ew")
        self.camera_button = ttk.Button(controls, text="Start camera", command=self.toggle_camera)
        self.capture_button = ttk.Button(controls, command=self.capture, style="Action.TButton")
        self.panel = tk.Frame(body, bg="white", width=300, padx=14, pady=12)
        self.panel.grid(row=0, column=1, sticky="nsew")
        self.render_panel()
        self.signer.trace_add("write", self.collection_changed)
        self.session.trace_add("write", self.collection_changed)
        root.bind("<space>", self.shortcut)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.timer = root.after(30, self.tick)

    def heading(self, text):
        tk.Label(self.panel, text=text, bg="white", fg=INK,
                 font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(0, 8))

    def render_panel(self):
        for widget in self.panel.winfo_children():
            widget.destroy()
        for mode, button in enumerate(self.nav_buttons):
            button.state(["selected"] if mode == self.collect else ["!selected"])
        self.capture_button.configure(text="Record attempt" if self.test else "Record example" if self.collect else "Capture sign")
        self.capture_fields = []
        if self.test:
            self.heading("Team webcam test")
            tk.Label(self.panel, text="Assign A, B, C and D to four different people. Each person signs "
                     "both thumb gestures and digits 0–9 twice. Progress saves after every capture.",
                     bg="white", wraplength=255, justify="left").pack(anchor="w")
            self.test_prompt = tk.Label(self.panel, bg="white", wraplength=250, justify="left")
            self.test_prompt.pack(anchor="w", pady=10)
            self.show_trial()
            self.test_back = ttk.Button(self.panel, text="Back to message", command=self.leave_test)
            self.test_back.pack(anchor="w")
            self.capture_fields.append(self.test_back)
        elif self.collect:
            self.heading("Teach a sign")
            for title, var in (("Participant ID (e.g. A)", self.signer), ("Recording session", self.session)):
                tk.Label(self.panel, text=title, bg="white").pack(anchor="w")
                field = ttk.Entry(self.panel, textvariable=var)
                field.pack(fill="x", pady=(2, 9))
                self.capture_fields.append(field)
            tk.Label(self.panel, text="Sign to record", bg="white").pack(anchor="w")
            options = (*LABELS, OTHER)
            field = ttk.Combobox(self.panel, state="readonly", values=[sign_name(label) for label in options])
            field.current(options.index(self.label.get()))
            field.pack(fill="x", pady=(2, 8))
            self.capture_fields.append(field)
            default_tip = "Perform this sign once during the recording."
            tip = tk.Label(self.panel, text=RECORDING_TIPS.get(self.label.get(), default_tip), bg="white",
                           wraplength=250, justify="left")
            tip.pack(anchor="w")

            def choose_sign(_event):
                self.label.set(options[field.current()])
                tip.configure(text=RECORDING_TIPS.get(self.label.get(), default_tip))
                self.collection_changed()

            field.bind("<<ComboboxSelected>>", choose_sign)
            self.counter_text = tk.StringVar()
            tk.Label(self.panel, textvariable=self.counter_text, bg="white", fg=TEAL).pack(anchor="w")
            train_button = ttk.Button(self.panel, text="Review recordings & train", command=self.open_training)
            train_button.pack(anchor="w", pady=(8, 0))
            self.capture_fields.append(train_button)
            try:
                self.counts = Counter((s.signer, s.label) for s in iter_samples())
                self.collection_changed()
            except (OSError, ValueError) as error:
                self.status.set(str(error))
        else:
            self.heading("Signs you can try")
            self.model_info = tk.Text(self.panel, bg="white", fg=INK, height=4, width=24, wrap="word",
                                      relief="flat", font=("Segoe UI", 10))
            self.model_info.pack(fill="x", pady=(0, 6))
            tools = ttk.Frame(self.panel)
            tools.pack(fill="x", pady=(0, 6))
            ttk.Button(tools, text="Sign guide", command=lambda: SignGuide(self.root)).pack(side="left")
            self.test_button = ttk.Button(tools, text="Team webcam test", command=self.start_test)
            self.test_button.pack(side="left", padx=4)
            self.heading("Your message")
            review_choice = ttk.Checkbutton(self.panel, text="Confirm every sign before adding it",
                                            variable=self.confirm_every_sign)
            review_choice.pack(anchor="w", pady=(0, 5))
            self.capture_fields.append(review_choice)
            self.message = ScrolledText(self.panel, height=3, width=22, wrap="word",
                                        bg="#edf5f2", fg=INK, font=("Segoe UI", 16),
                                        padx=10, pady=10, relief="flat", state="disabled")
            self.message.pack(fill="both", expand=True, pady=(0, 10))
            bar = tk.Frame(self.panel, bg="white")
            bar.pack(fill="x")
            self.undo_button = ttk.Button(bar, text="Undo", width=5, command=self.undo)
            self.clear_button = ttk.Button(bar, text="Clear", width=5, command=self.clear)
            self.speak_button = ttk.Button(bar, text="Speak", width=7, command=self.say, style="Action.TButton")
            self.undo_button.pack(side="left")
            self.clear_button.pack(side="left", padx=4)
            self.speak_button.pack(side="right")
            self.review_bar = ttk.Frame(self.panel)
            ttk.Button(self.review_bar, text="Add", command=lambda: self.review(True)).pack(side="left")
            ttk.Button(self.review_bar, text="Try again", command=lambda: self.review(False)).pack(side="left")
            self.refresh_message()
            self.show_model()
        self.update_controls()

    def collection_changed(self, *_):
        if not self.collect or self.state != "idle":
            return
        signer = self.signer.get().strip()
        label = self.label.get()
        count = self.counts[signer.casefold(), label]
        self.counter_text.set(f"{count} saved for {signer} · {sign_name(label)}" if signer else "")
        if not signer or not self.session.get().strip():
            self.status.set("Enter a participant ID and recording session to save examples.")
        elif self.camera is None:
            self.status.set("Start the camera to record an example.")
        else:
            self.status.set("Press Record example. Perform the selected sign after the countdown.")
        self.update_controls()

    def update_controls(self):
        idle = self.state == "idle"
        camera_on = self.camera is not None
        self.camera_button.configure(text="Stop camera" if camera_on else "Start camera",
                                     style="TButton" if camera_on else "Action.TButton")
        self.camera_button.grid(row=0, column=int(camera_on), padx=(6 if camera_on else 0, 0))
        if camera_on:
            self.capture_button.grid(row=0, column=0)
        else:
            self.capture_button.grid_remove()
        ready = bool(self.signer.get().strip() and self.session.get().strip()) if self.collect else self.model_ready
        if self.test:
            ready = self.trial is not None
        elif not self.collect:
            self.test_button.state(["!disabled"] if idle and ready else ["disabled"])
        self.capture_button.state(["!disabled"] if idle and camera_on and ready else ["disabled"])
        for button in (*self.nav_buttons, self.camera_button):
            button.state(["!disabled"] if idle else ["disabled"])

    def show_model(self):
        self.model_info.configure(state="normal")
        self.model_info.delete("1.0", "end")
        try:
            labels = read_config(CLASSIFIER)["labels"]
            for i, label in enumerate(labels):
                if i:
                    self.model_info.insert("end", ", ", ())
                self.model_info.insert("end", sign_name(label), (label,))
                if label in GUIDE_SIGNS:
                    self.model_info.tag_configure(label, foreground=TEAL, underline=True)
                    self.model_info.tag_bind(label, "<Button-1>", lambda _, s=label: SignGuide(self.root, s))
            self.status.set("Press Capture sign. Perform one listed sign when you see Sign now." if self.camera is not None
                            else "Press Start camera to begin. You can capture one sign at a time.")
            self.model_ready = True
        except (OSError, ValueError) as error:
            self.model_info.insert("end", str(error))
            self.status.set("Restore the trained classifier from your project copy and reopen the app.")
            self.model_ready = False
        self.model_info.configure(state="disabled")
        self.update_controls()

    def start_test(self):
        if self.state != "idle":
            return
        try:
            self.test = WebcamTest()
            self.recognizer = None
            self.render_panel()
        except Exception as error:
            self.test = None
            self.render_panel()
            self.status.set(f"Could not open the webcam test: {error}")

    def show_trial(self):
        results = self.test.results()
        self.trial = next((trial for trial in TRIALS if trial not in results), None)
        text = f"{len(results)}/96 attempts saved · {sum(k[1] == v for k, v in results.items())} correct"
        if self.trial:
            person, sign, attempt = self.trial
            text += f"\n\nParticipant {person} · Round {attempt}\nPerform {sign_name(sign)}"
        else:
            for name, labels in (("Thumbs Up", {"THUMBS_UP"}), ("Thumbs Down", {"THUMBS_DOWN"}),
                                 ("Digits", set("0123456789"))):
                matches = [k[1] == v for k, v in results.items() if k[1] in labels]
                text += f"\n{name}   {sum(matches)}/{len(matches)}"
        self.test_prompt.configure(text=text)
        self.status.set("Test complete." if not self.trial else
                        "Press Record attempt when the indicated teammate is ready." if self.camera else
                        "Start the camera when your teammate is ready.")

    def leave_test(self):
        if self.state == "idle":
            self.test = None
            self.render_panel()

    def review(self, accept):
        if self.state != "review":
            return
        if accept:
            self.entries.append(self.review_label)
            self.refresh_message()
        self.review_label = None
        self.review_bar.pack_forget()
        self.unlock()
        if accept:
            self.status.set("Sign added.")
        else:
            self.capture()

    def open_training(self):
        dialog = TrainingDialog(self.root, self.counts, self.executor, self.training_complete)
        if self.label.get() == "HELP_ME":
            dialog.plan.set(sign_name("HELP_ME"))

    def training_complete(self, labels):
        self.recognizer = None
        self.collect = False
        self.render_panel()
        self.status.set(f"Model ready for {len(labels)} signs. "
                        + ("Press Capture sign to try it." if self.camera is not None else "Press Start camera to try it."))

    def refresh_message(self):
        self.message.configure(state="normal")
        self.message.delete("1.0", "end")
        self.message.insert("end", " ".join(phrase(x) for x in self.entries) or "Your signs will appear here.")
        self.message.see("end")
        self.message.configure(state="disabled")
        for button in (self.undo_button, self.clear_button):
            button.state(["!disabled"] if self.entries else ["disabled"])
        self.speak_button.state(["!disabled"] if self.entries and self.speaking is None else ["disabled"])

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
            self.speak_button.state(["disabled"])
            self.status.set("Speaking…")

    def set_mode(self, collect):
        if self.state == "idle" and (self.test or self.collect != collect):
            self.test = None
            self.collect = collect
            self.render_panel()

    def release_camera(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        if self.hand_preview is not None:
            self.preview_worker.submit(self.hand_preview.close)
        self.hand_preview = self.preview_job = None
        self.preview_has_result = False
        self.preview.configure(image="", text="Start your camera to see your hands")
        self.photo = None
        self.tracking.set("Camera off")
        self.frames = []
        self.update_controls()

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
        self.hand_preview = HandPreview()
        self.tracking.set("Starting hand tracking…")
        self.update_controls()
        self.root.focus_set()
        if self.test:
            self.show_trial()
        elif self.collect:
            self.collection_changed()
        else:
            self.show_model()

    def shortcut(self, event):
        if event.widget.winfo_class() in ("TEntry", "TCombobox", "TButton"):
            return
        self.capture()
        return "break"

    def capture(self):
        if self.state != "idle" or (self.test and self.trial is None):
            return
        if not self.collect and not self.model_ready:
            self.show_model()
            return
        if self.camera is None:
            self.status.set("Start the camera first.")
            return
        self.target = (self.label.get(), self.signer.get().strip(), self.session.get().strip())
        if self.collect and not all(self.target):
            self.status.set("Enter a participant ID and session first.")
            return
        self.frames = []
        self.start = time.monotonic() + 1.5
        self.state = "capture"
        for field in self.capture_fields:
            field.state(["disabled"])
        self.update_controls()
        self.root.focus_set()

    def process(self, frames, target, collection, *, with_score=False):
        seq = extract_clip(frames)
        if collection:
            save_sample(seq, *target)
            return None
        if self.recognizer is None:
            recognizer = Recognizer(CLASSIFIER)
            if with_score and self.test:
                self.test.check_model()
            self.recognizer = recognizer
        guess, score = self.recognizer.predict(seq)
        if with_score and self.test:
            self.test.save(self.trial, guess, score, seq)
        return (guess, score) if with_score else guess

    def unlock(self):
        self.state = "idle"
        for field in self.capture_fields:
            field.state(["!disabled"])
        self.update_controls()

    def check_worker(self):
        if self.pending is not None and self.pending.done():
            try:
                result = self.pending.result()
                if self.test:
                    guess, score = result
                    self.show_trial()
                    outcome = sign_name(guess) + "." if guess else rejection_reason(score)
                    self.status.set("Last attempt: " + outcome + " " + self.status.get())
                elif self.collect:
                    label, signer, _ = self.target
                    self.counts[(signer.casefold(), label)] += 1
                    self.counter_text.set(f"{self.counts[signer.casefold(), label]} saved for {signer} · {sign_name(label)}")
                    self.status.set(f"Saved {sign_name(label)} for {signer}. Record again or choose another sign.")
                else:
                    guess, score = result
                    if guess is not None and (needs_confirmation(guess, score) or self.confirm_every_sign.get()):
                        self.review_label = guess
                        self.state = "review"
                        self.status.set(f"Did you mean {sign_name(guess)}?")
                        self.review_bar.pack(anchor="w", pady=(6, 0))
                    elif guess is not None:
                        self.entries.append(guess)
                        self.refresh_message()
                        self.status.set("Sign added. Capture another sign or press Speak to hear your message.")
                    else:
                        tip = ("Keep your whole hand inside the camera frame and capture again."
                               if score == 0.0 else "Capture again and perform one listed sign when you see ‘Sign now’.")
                        self.status.set(rejection_reason(score) + " " + tip)
            except Exception as error:
                self.status.set(f"Capture failed: {error}")
            self.pending = None
            if self.state != "review":
                self.unlock()
        if self.speaking is not None and self.speaking.done():
            try:
                self.speaking.result()
                if self.state == "idle":
                    self.status.set("Speech complete.")
            except Exception as error:
                self.status.set(f"Speech unavailable: {error}")
            self.speaking = None
            if not self.collect and not self.test:
                self.refresh_message()

    def update_preview(self, frame, now):
        rgb = None
        if self.preview_job is not None and self.preview_job.done():
            try:
                rgb, count = self.preview_job.result()
                self.tracking.set(("Looking for hands", "1 hand in view", "2 hands in view")[count])
            except Exception:
                # Keep the raw camera available if the optional overlay fails.
                self.preview_worker.submit(self.hand_preview.close)
                self.hand_preview = None
                self.tracking.set("Hand overlay unavailable")
            self.preview_job = None
        if self.hand_preview is not None and self.preview_job is None:
            self.preview_job = self.preview_worker.submit(self.hand_preview.render, frame, int(now * 1000))
        if rgb is None:
            if self.hand_preview is not None and self.preview_has_result:
                return
            rgb = mirrored_rgb(frame)
        else:
            self.preview_has_result = True
        image = Image.fromarray(rgb)
        image.thumbnail((max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height())))
        self.photo = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.photo, text="")

    def tick(self):
        self.check_worker()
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
                        self.status.set("Reading hand movements…")
                        self.pending = self.executor.submit(self.process, self.frames, self.target,
                                                            self.collect, with_score=True)
                        self.frames = []
                self.update_preview(frame, now)
        self.timer = self.root.after(20, self.tick)

    def close(self):
        self.root.after_cancel(self.timer)
        self.release_camera()
        self.preview_worker.shutdown(wait=False)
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
