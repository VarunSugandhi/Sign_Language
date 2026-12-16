"""Shared light desktop controls."""
import customtkinter as ui

PAPER = "#F3F6FB"
INK = "#18334A"
MUTED = "#516A7D"
TEAL = "#08786F"
MINT = "#DCF4EC"
LINE = "#DAE5ED"
SOFT = "#EFF4F9"
WHITE = "#FFFFFF"


def font(size=14, bold=False):
    return ("Segoe UI", size, "bold" if bold else "normal")


def label(parent, text="", size=14, bold=False, color=INK, **options):
    if options.get("image") and not text:
        options["compound"] = "center"
    return ui.CTkLabel(parent, text=text, text_color=color, font=font(size, bold),
                       anchor=options.pop("anchor", "w"), justify="left", **options)


def card(parent):
    return ui.CTkFrame(parent, fg_color=WHITE, border_color=LINE, border_width=1, corner_radius=18)


def button(parent, text, command, primary=False, **options):
    return ui.CTkButton(parent, text=text, command=command, font=font(14, True),
                        text_color=WHITE if primary else INK, text_color_disabled="#8CA1AE",
                        fg_color=TEAL if primary else SOFT, hover_color="#065F58" if primary else "#DEEAF3",
                        height=38, corner_radius=10, **options)


def tabs(parent, values, command):
    control = ui.CTkSegmentedButton(parent, values=values, command=command, font=font(13, True),
                                    height=33, fg_color=SOFT, unselected_color=SOFT,
                                    unselected_hover_color=LINE, text_color=INK,
                                    selected_color="#BDEADF", selected_hover_color="#AFE4D7")
    control.set(values[0])
    return control


def active(widget, enabled):
    widget.configure(state="normal" if enabled else "disabled")
