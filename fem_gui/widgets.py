"""Small Tk building blocks shared by the GUI tabs."""

import threading
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


class Form(ttk.Frame):
    """A column of labeled entry fields that read back as numbers.

    Parameters
    ----------
    master : tkinter widget
        Parent widget.
    fields : list of (name, label, default)
        One entry per field. ``name`` is the key used by :meth:`get`.
    """

    def __init__(self, master, fields, **kwargs):
        super().__init__(master, **kwargs)
        self.vars, self.labels = {}, {}
        for row, (name, label, default) in enumerate(fields):
            ttk.Label(self, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=str(default))
            ttk.Entry(self, textvariable=var, width=12).grid(
                row=row, column=1, sticky="ew", padx=(8, 0), pady=2)
            self.vars[name], self.labels[name] = var, label
        self.columnconfigure(1, weight=1)

    def get(self, name, kind=float):
        """Read one field as ``kind`` (``int`` or ``float``).

        Raises
        ------
        ValueError
            If the text is not a valid number of that kind. The message
            names the field.
        """
        text = self.vars[name].get().strip()
        try:
            return kind(text)
        except ValueError:
            what = "a whole number" if kind is int else "a number"
            raise ValueError(f"{self.labels[name]} must be {what}, got {text!r}") from None

    def set(self, name, value):
        """Replace the text of one field."""
        self.vars[name].set(str(value))


class PlotPanel(ttk.Frame):
    """A matplotlib figure with its zoom/pan/save toolbar, embedded in Tk."""

    def __init__(self, master, figsize=(6, 4), **kwargs):
        super().__init__(master, **kwargs)
        self.figure = Figure(figsize=figsize, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    def draw(self):
        """Redraw the canvas after the figure changed."""
        self.canvas.draw_idle()


def run_in_background(widget, func, on_done, on_error, poll_ms=50):
    """Run ``func()`` on a worker thread and report back on the Tk thread.

    Tk widgets may only be touched from the main thread, so the result is
    picked up by polling with ``widget.after`` instead of a callback from
    the worker.

    Parameters
    ----------
    widget : tkinter widget
        Any widget, used for ``after`` scheduling.
    func : callable
        Work to run, with no arguments.
    on_done : callable
        Called as ``on_done(result)`` on the Tk thread when ``func`` returns.
    on_error : callable
        Called as ``on_error(exception)`` on the Tk thread if ``func`` raises.
    poll_ms : int, optional
        How often to check whether the work has finished.

    Returns
    -------
    threading.Thread
        The worker thread (a daemon, so closing the window does not wait).
    """
    box = {}

    def work():
        try:
            box["result"] = func()
        except Exception as exc:  # reported in the GUI instead of crashing it
            box["error"] = exc

    def poll():
        if thread.is_alive():
            widget.after(poll_ms, poll)
        elif "error" in box:
            on_error(box["error"])
        else:
            on_done(box["result"])

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    widget.after(poll_ms, poll)
    return thread
