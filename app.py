"""Sign Language to Speech. Start the offline desktop app with python app.py."""
import argparse
import math
import time
import tkinter as tk
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
from tkinter import messagebox, ttk

import customtkinter as ui
import cv2
from PIL import Image, ImageTk

from camera_preview import HandPreview
from continuous import ContinuousCapture
from features import HAND_WIDTH, extract_clip, mirrored_rgb
from interface import INK, MINT, MUTED, SOFT, TEAL, WHITE, active
from preferences import Preferences, read_options, save_options
from project import CLASSIFIER, DEMO_LABELS, GESTURE_NAMES, RECORDING_TIPS, append_token, phrase, sign_name
from recognition import Recognizer, needs_confirmation, read_config, rejection_reason
from sign_guide import SignGuide
from speech import speak
from training.dataset import iter_samples, save_sample
from training.dialog import TrainingDialog
from webcam_test import TRIALS, WebcamTest
from workspace import Workspace


class SignApp(Workspace):
    def __init__(self, root, collect=False, camera_index=None):
        self.root = root
        self.options = read_options()
        if camera_index is not None:
            self.options["camera"] = camera_index
        self.camera = self.test = self.trial = self.review_label = None
        self.collect = False
        self.confirm_every_sign = tk.BooleanVar(root, value=self.options["confirm"])
        self.auto_speak = tk.BooleanVar(root, value=self.options["auto"])
        self.state = "idle"
        self.streaming = False
        self.stream = ContinuousCapture()
        self.frames = []
        self.entries = []
        self.last_spoken = ""
        self.read_job = None
        self.read_failures = 0
        self.recognizer = self.live_job = self.opening = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.audio = ThreadPoolExecutor(max_workers=1)
        self.preview_worker = ThreadPoolExecutor(max_workers=1)
        self.camera_worker = ThreadPoolExecutor(max_workers=1)
        self.hand_preview = self.preview_job = None
        self.preview_has_result = False
        self.pending = self.speaking = None
        self.stop_audio = Event()
        self.counts = Counter()
        self.signer = tk.StringVar()
        self.session = tk.StringVar(value=time.strftime("%Y-%m-%d"))
        self.label = tk.StringVar(value=DEMO_LABELS[0])
        self.counter_text = tk.StringVar()
        self.status = tk.StringVar()
        self.tracking = tk.StringVar(value="Camera off")
        root.title("Sign Language to Speech")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=WHITE, foreground=INK, font=("Segoe UI", 10))
        style.configure("Treeview", rowheight=26, fieldbackground=WHITE)
        style.configure("Treeview.Heading", background=MINT, foreground=TEAL, font=("Segoe UI", 10, "bold"))
        style.configure("TButton", background=SOFT, padding=(10, 6))
        style.configure("Horizontal.TProgressbar", background=TEAL, troughcolor=SOFT)
        self.load_model()
        self.prepare_tracker()
        self.layout()
        for field in (self.signer, self.session, self.label):
            field.trace_add("write", self.collection_changed)
        self.navigate("Teach signs" if collect else "Sign & speak")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<space>", self.shortcut)
        root.bind("<Escape>", lambda _: self.stop_stream() if self.streaming else root.attributes("-fullscreen", False))
        self.tick()

    def load_model(self):
        self.model_ready = False
        self.recognizer = None
        try:
            self.labels = read_config(CLASSIFIER)["labels"]
        except (OSError, ValueError):
            self.labels = []
        self.loading = self.executor.submit(Recognizer, CLASSIFIER)

    def prepare_tracker(self):
        self.hand_preview = HandPreview()
        # MediaPipe also imports TensorFlow. Concurrent first imports can deadlock.
        if self.loading is not None:
            self.preview_worker.submit(wait, [self.loading])
        self.preview_worker.submit(self.hand_preview.warm_up)

    def guide(self, sign=None):
        if self.labels:
            SignGuide(self.root, sign or ("HELLO" if "HELLO" in self.labels else self.labels[0]), self.labels)

    def settings(self):
        Preferences(self.root, self.options, self.apply_options, self.camera is not None)

    def apply_options(self, changes):
        self.options.update(changes)
        self.confirm_every_sign.set(self.options["confirm"])
        self.persist()

    def persist(self):
        self.options.update(auto=self.auto_speak.get(), mode=self.mode.get())
        try:
            save_options(self.options)
        except OSError:
            self.status.set("Settings could not be saved on this computer.")

    def change_mode(self, mode):
        self.persist()
        self.prompt()
        self.update_controls()

    def continuous_mode(self):
        return not self.collect and not self.test and self.mode.get() == "Continuous"

    def prompt(self):
        if not self.camera:
            self.status.set("Start the camera to begin.")
        elif self.streaming:
            if self.loading or not self.preview_has_result:
                self.status.set("Getting ready… Capture will start automatically.")
            else:
                self.status.set("Show a sign. Lower your hands between signs.")
        elif self.loading:
            self.status.set("Click Capture sign to start when ready." if self.continuous_mode()
                            else "Camera ready. Loading recognition…")
        elif self.mode.get() == "Continuous":
            self.status.set("Click Capture sign once. Lower your hands between signs.")
        else:
            self.status.set("Click Capture sign and wait for the countdown.")

    def navigate(self, page):
        if self.state in ("capture", "processing"):
            return
        if self.streaming:
            self.stop_stream()
        if self.state == "review":
            self.review(None)
        try:
            if page == "Teach signs":
                self.counts = Counter((s.signer, s.label) for s in iter_samples())
            self.test = WebcamTest() if page == "Team webcam test" else None
        except Exception as error:
            self.status.set(f"Cannot open {page}. {error}")
            return
        self.collect = page == "Teach signs"
        self.heading.configure(text=page)
        self.panels[page].tkraise()
        self.heading.configure(text_color=TEAL)
        self.root.after(160, lambda: self.heading.configure(text_color=INK))
        for name, item in self.nav_buttons.items():
            item.configure(fg_color=MINT if name == page else WHITE, text_color=TEAL if name == page else INK)
        if self.collect or self.test:
            self.library.pack_forget()
            self.mode.pack_forget()
            if self.collect:
                self.collection_changed()
            else:
                self.show_trial()
        else:
            self.library.pack(side="bottom", fill="x", pady=(14, 0), before=self.panels[page].master)
            self.mode.pack(side="right")
            self.prompt()
        self.update_controls()

    def update_controls(self):
        idle = self.state == "idle"
        camera_on = self.camera is not None
        available = self.opening is None and (idle or self.streaming)
        preparing = self.streaming and (self.loading is not None or not self.preview_has_result)
        self.camera_title.configure(text="Getting ready" if preparing else "●  Capturing" if self.streaming
                                    else "Camera", text_color=TEAL if self.streaming else INK)
        reviewing = self.state in ("live_review", "review")
        self.result_title.configure(text="CONFIRM SIGN" if reviewing else "LAST SIGN",
                                    text_color="#96530D" if reviewing else MUTED)
        self.camera_button.configure(text="Opening…" if self.opening else "Stop camera" if camera_on else "Start camera",
                                     fg_color=SOFT if camera_on else TEAL, text_color=INK if camera_on else WHITE,
                                     hover_color=MINT if camera_on else "#065F58",
                                     image=self.camera_icons[int(camera_on)])
        active(self.camera_button, available)
        ready = (self.model_ready and (not self.test or self.trial is not None)
                 or self.loading is not None and self.continuous_mode())
        if self.collect:
            ready = bool(self.signer.get().strip() and self.session.get().strip())
        can_capture = available and camera_on and ready
        self.capture_button.configure(text="Cancel start" if preparing else "Stop capturing" if self.streaming
                                      else "Record example" if self.collect
                                      else "Record attempt" if self.test else "Capture sign",
                                      fg_color="#A64045" if self.streaming else TEAL if can_capture else SOFT,
                                      text_color=WHITE, hover_color="#843237" if self.streaming else "#065F58")
        active(self.capture_button, can_capture)
        active(self.mode, idle and not self.streaming)
        active(self.settings_button, idle and not self.streaming and self.opening is None)
        for item in self.nav_buttons.values():
            active(item, idle)
        for field in (*self.capture_fields, self.training_button):
            active(field, idle)

    def show_trial(self):
        results = self.test.results()
        self.trial = next((trial for trial in TRIALS if trial not in results), None)
        correct = sum(k[1] == v for k, v in results.items())
        self.test_summary.configure(text=f"{len(results)} of {len(TRIALS)} attempts   ·   {correct} correct")
        self.test_progress.set(len(results) / len(TRIALS))
        pairs = Counter((key[1], predicted) for key, predicted in results.items()
                        if predicted and key[1] != predicted)
        self.confusions.configure(text="\n".join(
            f"{sign_name(a)} → {sign_name(b)}  ×{n}" for (a, b), n in pairs.most_common(2))
            or "No sign mix-ups recorded.")
        for label, item in self.stats.items():
            matches = [k[1] == v for k, v in results.items() if k[1] == label]
            item.configure(text=f"{sum(matches)} / {len(matches)-sum(matches)}" if matches else "—")
        if self.trial:
            person, sign, attempt = self.trial
            self.test_prompt.configure(text=f"Participant {person}   ·   Round {attempt}\n{sign_name(sign)}")
            self.test_tip.configure(text=RECORDING_TIPS[sign])
            self.status.set("Press Record attempt when ready." if self.camera else "Start your camera to begin testing.")
        else:
            self.test_prompt.configure(text="Test complete")
            self.test_tip.configure(text=f"Overall accuracy   {correct / len(TRIALS):.1%}")
            self.status.set("All team attempts are saved.")

    def collection_changed(self, *_):
        if not self.collect or self.state != "idle":
            return
        signer = self.signer.get().strip()
        label = self.label.get()
        self.tip.configure(text=RECORDING_TIPS[label])
        count = self.counts[signer.casefold(), label]
        self.counter_text.set(f"{count} saved for {signer} · {sign_name(label)}" if signer else "Enter a participant ID first.")
        if not signer or not self.session.get().strip():
            self.status.set("Enter a participant ID and recording session to save examples.")
        elif self.camera is None:
            self.status.set("Start the camera to record an example.")
        else:
            self.status.set("Press Record example. Perform the selected sign after the countdown.")
        self.update_controls()

    def open_training(self):
        dialog = TrainingDialog(self.root, self.counts, self.executor, self.training_complete)
        if self.label.get() not in DEMO_LABELS and self.label.get() != "OTHER":
            dialog.plan.set(sign_name(self.label.get()))

    def training_complete(self, labels):
        self.load_model()
        self.model_status.configure(text="Updating…")
        self.show_category(self.categories.get())
        self.navigate("Sign & speak")

    def refresh_message(self):
        sign = self.entries.pop()
        box = self.message._textbox
        box.edit_separator()
        box.insert("end", append_token(box.get("1.0", "end-1c"), sign))
        box.edit_separator()
        box.see("end")
        self.message_controls()
        if self.auto_speak.get():
            self.play(phrase(sign, spoken=True))

    def text(self):
        return self.message.get("1.0", "end-1c").strip()

    def message_changed(self, event):
        if self.message._textbox.edit_modified():
            self.message._textbox.edit_modified(False)
            self.message_controls()

    def message_controls(self):
        has_text = bool(self.text())
        active(self.replay_button, bool(self.last_spoken) and self.speaking is None)
        active(self.copy_button, has_text)
        active(self.clear_button, has_text)
        active(self.speak_button, has_text or self.speaking is not None)
        self.speak_button.configure(text="Stop speech" if self.speaking else "Speak")

    def copy(self):
        if self.text():
            self.root.clipboard_clear()
            self.root.clipboard_append(self.text())
            self.status.set("Message copied.")

    def undo(self):
        try:
            self.message._textbox.edit_undo()
        except tk.TclError:
            pass
        self.message_controls()

    def clear(self):
        if messagebox.askyesno("Clear message", "Clear the whole message?", parent=self.root):
            self.message.delete("1.0", "end")
            self.message_controls()

    def say(self):
        if self.speaking:
            self.stop_audio.set()
        elif self.text():
            text = self.text()
            for key, name in GESTURE_NAMES.items():
                text = text.replace(name + ".", phrase(key, spoken=True))
            self.play(text)

    def play(self, text):
        self.last_spoken = text
        if not self.speaking:
            self.stop_audio = Event()
        self.speaking = self.audio.submit(speak, text, self.options["voice"], self.options["rate"],
                                          self.options["volume"], self.stop_audio)
        self.message_controls()

    @staticmethod
    def open_camera(index):
        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            camera = cv2.VideoCapture(index, backend)
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return camera
            camera.release()
        raise RuntimeError("Check camera access or select another camera in Settings.")

    def toggle_camera(self):
        if self.camera is not None:
            self.release_camera()
            self.status.set("Camera stopped.")
        elif self.opening is None:
            self.opening = self.camera_worker.submit(self.open_camera, self.options["camera"])
            self.tracking.set("Starting camera…")
            self.status.set("Opening camera…")
            self.update_controls()
            self.root.focus_set()

    def release_camera(self):
        self.stop_stream()
        if self.camera is not None:
            if self.read_job and not self.read_job.done():
                self.camera_worker.submit(self.camera.release)
            else:
                self.camera.release()
            self.read_job = None
            self.read_failures = 0
            self.camera = None
        if self.hand_preview is not None:
            self.preview_worker.submit(self.hand_preview.close)
        self.hand_preview = self.preview_job = None
        self.preview_has_result = False
        self.preview.place_forget()
        self.preview.configure(image="")
        self.photo = None
        self.tracking.set("Camera off")
        self.frames = []
        self.update_controls()

    def check_startup(self):
        if self.loading is not None and self.loading.done():
            try:
                self.recognizer = self.loading.result()
                self.model_ready = True
                self.model_status.configure(text=f"●   Offline   ·   {len(self.labels)} signs")
            except Exception as error:
                if self.streaming:
                    self.stop_stream()
                self.model_status.configure(text="Model unavailable")
                self.status.set(f"Could not load model. {error}")
            self.loading = None
            if self.camera and not self.test and not self.collect and self.model_ready:
                self.prompt()
            self.update_controls()
        if self.opening is not None and self.opening.done():
            try:
                self.camera = self.opening.result()
                if self.hand_preview is None:
                    self.prepare_tracker()
                self.preview.place(x=2, y=2, relwidth=1, relheight=1, width=-4, height=-4)
                self.tracking.set("Looking for hands")
                if self.test:
                    self.show_trial()
                elif self.collect:
                    self.collection_changed()
                else:
                    self.prompt()
            except Exception as error:
                self.tracking.set("Camera off")
                self.status.set(f"Camera unavailable. {error}")
            self.opening = None
            self.update_controls()

    def shortcut(self, event):
        if event.widget.winfo_toplevel() != self.root or event.widget.winfo_class() in ("Entry", "Text", "Button"):
            return
        self.capture()
        return "break"

    def capture(self):
        if self.streaming:
            self.stop_stream()
            return
        if self.state != "idle" or (self.test and self.trial is None):
            return
        if not self.collect and not self.model_ready and not (self.loading and self.continuous_mode()):
            self.status.set("Waiting for the sign model." if self.loading else "Sign model unavailable.")
            return
        if self.camera is None:
            self.status.set("Start the camera first.")
            return
        if self.continuous_mode():
            if self.hand_preview is None:
                self.status.set("Restart the camera to restore tracking, or choose Single sign.")
                return
            self.stream.reset()
            self.streaming = True
            self.stream_start = time.monotonic()
            self.prompt()
            self.update_controls()
            return
        self.target = (self.label.get(), self.signer.get().strip(), self.session.get().strip())
        if self.collect and not all(self.target):
            self.status.set("Enter a participant ID and session first.")
            return
        self.frames = []
        self.start = time.monotonic() + 1.5
        self.state = "capture"
        self.update_controls()
        self.root.focus_set()

    def stop_stream(self):
        self.streaming = False
        if self.live_job is not None:
            self.live_job.cancel()
            self.live_job = None
        self.stream.reset()
        self.review_bar.pack_forget()
        self.review_label = None
        self.progress.set(0)
        if self.state != "processing":
            self.state = "idle"
        self.status.set("Capture stopped. Your camera is still on.")
        self.update_controls()

    def feed_live(self, now, features):
        if not self.streaming or now < self.stream_start:
            return
        if self.state == "live_review":
            if self.confirm_every_sign.get():
                return
            # Keep the suggestion available until the next deliberate sign.
            if not (features[0] or features[HAND_WIDTH]):
                self.stream.feed(now, features)
                return
            if self.stream.last_seen is not None and not self.stream.final:
                self.stream.last_seen = now
                return
            self.review(None)
        completed = self.stream.final
        was_tracking = self.stream.last_seen is not None
        locked = self.stream.locked
        sample = self.stream.feed(now, features, self.live_job is not None)
        self.progress.set(self.stream.progress)
        if was_tracking and self.stream.last_seen is None:
            if locked:
                self.status.set("Ready for the next sign.")
            elif not completed:
                self.status.set("Tracking lost. Keep your hand in view longer.")
        elif not was_tracking and self.stream.last_seen is not None:
            self.status.set("Reading your sign…")
        if sample is not None:
            self.live_job = self.executor.submit(self.recognizer.predict_live, sample,
                                                 self.stream.timing_checks(), self.stream.candidate)

    def check_live(self):
        if self.live_job is None or not self.live_job.done():
            return
        job, self.live_job = self.live_job, None
        try:
            guess, score, review = job.result()
        except Exception as error:
            self.stop_stream()
            self.status.set(f"Capture interrupted. {error}")
            return
        result = self.stream.confirm(guess, score)
        if result:
            guess, score = result
            self.show_result(guess, score)
            if (self.stream.quick or review or needs_confirmation(guess, score)
                    or self.confirm_every_sign.get()):
                self.state = "live_review"
                self.review_label = guess
                self.review_bar.pack(anchor="w", pady=(6, 0))
                self.status.set(review_prompt(guess, self.confirm_every_sign.get()))
                self.update_controls()
            else:
                self.entries.append(guess)
                self.refresh_message()
                self.status.set("Added. Lower your hands briefly for the next sign.")
        elif guess is None or self.stream.quick:
            self.status.set("Unsure of this sign. Try again with your whole hand in view.")

    def show_result(self, guess, score):
        self.result.configure(text=f"{sign_name(guess)}   ·   {score:.0%}" if guess else "No clear match")

    def review(self, accept):
        live = self.state == "live_review"
        if not live and self.state != "review":
            return
        if accept:
            self.entries.append(self.review_label)
            self.refresh_message()
        self.review_label = None
        self.review_bar.pack_forget()
        self.unlock()
        if live:
            if accept is False:
                self.stream.reset()
                self.status.set("Try the sign again.")
            else:
                self.status.set("Lower your hands briefly for the next sign.")
        elif accept is False:
            self.capture()
        else:
            self.status.set("Sign added." if accept else "Sign dismissed.")

    def process(self, frames, target, collection, *, with_score=False):
        seq = extract_clip(frames)
        if collection:
            save_sample(seq, *target)
            return None
        if with_score and self.test:
            self.test.check_model()
        guess, score = self.recognizer.predict(seq)
        if with_score and self.test:
            self.test.save(self.trial, guess, score, seq)
        return (guess, score) if with_score else guess

    def unlock(self):
        self.state = "idle"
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
                    self.show_result(guess, score)
                    if guess is not None and (needs_confirmation(guess, score) or self.confirm_every_sign.get()):
                        self.review_label = guess
                        self.state = "review"
                        self.status.set(review_prompt(guess))
                        self.update_controls()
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
                if self.state == "idle" and not self.streaming:
                    self.status.set("Speech stopped." if self.stop_audio.is_set() else "Speech complete.")
            except Exception as error:
                self.status.set(f"Speech unavailable: {error}")
            self.speaking = None
            self.message_controls()

    def update_preview(self, frame, now):
        rgb = None
        if self.preview_job is not None and self.preview_job.done():
            try:
                rgb, count, features = self.preview_job.result()
                if not self.preview_has_result:
                    self.preview_has_result = True
                    if self.streaming:
                        self.prompt()
                        self.update_controls()
                if self.model_ready:
                    self.feed_live(self.preview_time, features)
                tracked = int(features[0]) + int(features[HAND_WIDTH])
                hint = ("Looking for hands", "1 hand in view", "2 hands in view")[tracked]
                if count > tracked or max(features[3], features[HAND_WIDTH + 3]) > .48:
                    hint = "Move back a little"
                if hint != self.tracking.get():
                    self.tracking.set(hint)
            except Exception:
                # Keep the raw camera available if the optional overlay fails.
                self.preview_worker.submit(self.hand_preview.close)
                self.hand_preview = None
                if self.streaming:
                    self.stop_stream()
                self.status.set("Hand tracker unavailable. Restart the camera or use Single sign.")
                self.tracking.set("Preview only")
            self.preview_job = None
        if self.hand_preview is not None and self.preview_job is None:
            self.preview_time = now
            self.preview_job = self.preview_worker.submit(self.hand_preview.track, frame, int(now * 1000),
                                                         self.options["overlay"])
        if rgb is None:
            if self.hand_preview is not None and self.preview_has_result:
                return
            rgb = mirrored_rgb(frame)
        image = Image.fromarray(rgb)
        image.thumbnail((max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height())))
        self.photo = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.photo, text="")

    def tick(self):
        self.check_startup()
        self.check_worker()
        self.check_live()
        if self.camera is not None:
            if self.read_job is None:
                self.read_job = self.camera_worker.submit(self.camera.read)
            if not self.read_job.done():
                self.timer = self.root.after(10, self.tick)
                return
            try:
                ok, frame = self.read_job.result()
            except (cv2.error, OSError):
                ok, frame = False, None
            self.read_job = None
            now = time.monotonic()
            if not ok or frame is None or frame.size == 0:
                self.read_failures += 1
                if self.read_failures < 4:
                    self.tracking.set("Retrying camera…")
                    self.timer = self.root.after(80, self.tick)
                    return
                self.release_camera()
                if self.state == "capture":
                    self.unlock()
                self.status.set("Camera disconnected. Reconnect and press Start camera.")
            else:
                if self.state == "capture":
                    delta = now - self.start
                    self.progress.set(max(0, min(1, delta / 2)))
                    if delta < 0:
                        self.status.set(f"Get ready… {math.ceil(-delta)}")
                    elif delta < 2:
                        self.status.set(f"Sign now   ·   {2-delta:.1f} s")
                        if not self.frames or now - self.frames[-1][0] >= 0.05:
                            self.frames.append((now, frame.copy()))
                    else:
                        self.progress.set(0)
                        self.state = "processing"
                        self.status.set("Reading hand movements…")
                        self.pending = self.executor.submit(self.process, self.frames, self.target,
                                                            self.collect, with_score=True)
                        self.frames = []
                self.read_failures = 0
                self.read_job = self.camera_worker.submit(self.camera.read)
                self.update_preview(frame, now)
        self.timer = self.root.after(20 if self.camera is not None else 80, self.tick)

    def close(self):
        self.persist()
        self.stop_audio.set()
        self.root.after_cancel(self.timer)
        if self.opening:
            self.opening.add_done_callback(self.release_opening)
        self.release_camera()
        self.camera_worker.shutdown(wait=False)
        self.preview_worker.shutdown(wait=False)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.audio.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    @staticmethod
    def release_opening(future):
        if not future.exception():
            future.result().release()


def review_prompt(guess, explicit=True):
    if guess == "HELP_ME":
        return "Help gesture detected. Add “I need help” to your message?"
    if explicit:
        return f"Did you mean {sign_name(guess)}?"
    return "Add this sign or lower your hands and sign again to skip it."


def main(collect=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", default=collect)
    parser.add_argument("--camera", type=int)
    args = parser.parse_args()
    ui.set_appearance_mode("light")
    root = ui.CTk()
    SignApp(root, args.collect, args.camera)
    root.mainloop()


if __name__ == "__main__":
    main()
