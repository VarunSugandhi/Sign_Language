"""Training controls for the desktop app."""
import tkinter as tk
from queue import SimpleQueue
import customtkinter as ui
from interface import TEAL, SOFT, INK, WHITE, button, active, font
from tkinter import ttk

from project import DEMO_LABELS, LABELS, OTHER, sign_name
from training.dataset import load_samples
from training.train_model import train


def recording_rows(counts, labels, validation, test):
    """Show the same participant split used by the trainer."""
    rows = []
    for label in (*labels, OTHER):
        training = sum(count for (signer, sign), count in counts.items()
                       if signer not in (validation, test) and sign == label)
        rows.append((label, training if label != OTHER else None,
                     counts[validation, label], counts[test, label]))
    return rows


class TrainingDialog(tk.Toplevel):
    def __init__(self, parent, counts, executor, on_trained):
        super().__init__(parent)
        self.title("Update the sign model")
        self.transient(parent)
        self.counts = counts
        self.executor = executor
        self.on_trained = on_trained
        self.future = None
        self.epochs = SimpleQueue()
        self.plan = tk.StringVar(self, value="Three signs")
        self.validation = tk.StringVar(self, value="C")
        self.test = tk.StringVar(self, value="D")
        self.status = tk.StringVar(self)

        panel = ttk.Frame(self, padding=16)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Update the sign model", font=("Segoe UI", 14, "bold")).pack(anchor="w")
        ttk.Label(panel, wraplength=480, text="Choose the signs you recorded. Your recordings update the same "
                  "model you use in Sign & speak.").pack(anchor="w", pady=4)
        self.fields = []
        plan = ui.CTkOptionMenu(panel, variable=self.plan, font=font(), fg_color=SOFT,
                                text_color=INK, button_color=TEAL, height=34,
                                values=["Three signs", "Full vocabulary", *map(sign_name, LABELS)])
        plan.pack(fill="x", pady=(4, 8))
        self.fields.append(plan)
        ids = ttk.Frame(panel)
        ids.pack(fill="x")
        for title, var in (("Validation participant", self.validation), ("Final test participant", self.test)):
            box = ttk.Frame(ids)
            box.pack(side="left", padx=(0, 14))
            ttk.Label(box, text=title).pack(anchor="w")
            entry = ui.CTkEntry(box, textvariable=var, width=180, fg_color=WHITE, font=font())
            entry.pack(anchor="w")
            self.fields.append(entry)
        ttk.Label(panel, wraplength=480, text="Your other teammates teach the signs. The validation participant "
                  "records examples to check learning. The final tester can record later.").pack(anchor="w", pady=8)

        table = ttk.Frame(panel)
        table.pack(fill="both", expand=True)
        columns = ("Sign", "Training", "Validation", "Final test")
        self.table = ttk.Treeview(table, columns=columns, show="headings", height=5)
        for col in columns:
            self.table.heading(col, text=col)
            self.table.column(col, width=172 if col == "Sign" else 85, anchor="center")
        scroll = ttk.Scrollbar(table, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True)
        ttk.Label(panel, textvariable=self.status, wraplength=480).pack(anchor="w", pady=10)
        self.progress = ui.CTkProgressBar(panel, progress_color=TEAL, fg_color=SOFT)
        buttons = ttk.Frame(panel)
        self.buttons = buttons
        buttons.pack(fill="x")
        self.back = button(buttons, "Back to recording", self.destroy)
        self.back.pack(side="left")
        self.start = button(buttons, "Train model", self.start_training, True)
        self.start.pack(side="right")
        for var in (self.plan, self.validation, self.test):
            var.trace_add("write", self.refresh)
        self.refresh()
        self.update_idletasks()
        x = max(0, parent.winfo_rootx() + (parent.winfo_width()-self.winfo_reqwidth())//2)
        y = max(0, parent.winfo_rooty() + (parent.winfo_height()-self.winfo_reqheight())//2)
        self.geometry(f"+{x}+{y}")
        self.grab_set()

    def selection(self):
        choice = self.plan.get()
        if choice == "Three signs":
            labels = DEMO_LABELS
        elif choice == "Full vocabulary":
            labels = LABELS
        else:
            labels = tuple(label for label in LABELS if sign_name(label) == choice)
        return labels, self.validation.get().strip().casefold(), self.test.get().strip().casefold()

    def refresh(self, *_):
        labels, validation, test = self.selection()
        rows = recording_rows(self.counts, labels, validation, test)
        self.table.delete(*self.table.get_children())
        for label, training, val, held_out in rows:
            self.table.insert("", "end", values=(sign_name(label), "—" if training is None else training, val, held_out))
        message = ""
        if not validation or not test or validation == test:
            message = "Enter different participant IDs for validation and final testing."
        else:
            for label, training, val, _ in rows:
                if training == 0:
                    message = (f"Next, record {sign_name(label)} with a training teammate "
                               f"(anyone except {self.validation.get().strip()} or {self.test.get().strip()}).")
                    break
                if val == 0:
                    message = f"Next, record {sign_name(label)} with participant {self.validation.get().strip()} for validation."
                    break
        self.status.set(message or "Ready to train. For a first demo, aim for 10 clips per sign per training participant and 5 per sign for validation.")
        active(self.start, not message)

    def start_training(self):
        labels, validation, test = self.selection()
        for field in (*self.fields, self.start, self.back):
            active(field, False)
        self.protocol("WM_DELETE_WINDOW", self.bell)
        self.status.set("Training on your recordings. This window will return to recognition when the model is ready.")

        def fit():
            return train(load_samples(), labels, validation, test,
                         progress=lambda step, total: self.epochs.put((step, total)))

        self.progress.pack(fill="x", pady=(0, 10), before=self.buttons)
        self.progress.set(0)
        self.future = self.executor.submit(fit)
        self.after(200, self.finish_training)

    def finish_training(self):
        while not self.epochs.empty():
            step, total = self.epochs.get()
            self.progress.set(step / total)
            self.status.set(f"Epoch {step} of {total}   ·   {step / total:.0%}   ·   May finish early")
        if not self.future.done():
            self.after(200, self.finish_training)
            return
        self.progress.pack_forget()
        try:
            labels = self.future.result()
        except Exception as error:
            self.protocol("WM_DELETE_WINDOW", self.destroy)
            for field in (*self.fields, self.start, self.back):
                active(field, True)
            self.status.set(f"Training failed. {error}")
            return
        self.destroy()
        self.on_trained(labels)
