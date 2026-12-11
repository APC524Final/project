"""Main window of the FEM GUI, started by the ``fem-gui`` command."""

import sys
import tkinter as tk
from tkinter import ttk

import matplotlib

from .diffusion_tab import DiffusionTab
from .hertzian_tab import HertzianTab


class FemApp(ttk.Notebook):
    """Notebook with one tab per solver.

    Attributes
    ----------
    diffusion : DiffusionTab
        The diffusion solver tab.
    hertzian : HertzianTab
        The Hertzian contact solver tab.
    """

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.diffusion = DiffusionTab(self)
        self.hertzian = HertzianTab(self)
        self.add(self.diffusion, text="Diffusion")
        self.add(self.hertzian, text="Hertzian contact")


def build(root):
    """Set up ``root`` as the FEM GUI window and return the :class:`FemApp`."""
    root.title("2D FEM Solvers")
    # Size the window in screen-independent units, so it is not tiny on
    # high-DPI screens, but never larger than 90% of the screen.
    zoom = root.winfo_fpixels("1i") / 96
    width = min(int(1150 * zoom), int(0.9 * root.winfo_screenwidth()))
    height = min(int(700 * zoom), int(0.9 * root.winfo_screenheight()))
    root.geometry(f"{width}x{height}")
    # The minimum must fit on the screen too, or part of the window is lost.
    root.minsize(min(int(900 * zoom), width), min(int(560 * zoom), height))
    matplotlib.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    app = FemApp(root)
    app.pack(fill="both", expand=True)

    def on_close():
        app.diffusion.close()   # stop worker processes so the app really exits
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    return app


def main():
    """Open the GUI window and run it until it is closed."""
    if sys.platform == "win32":
        try:  # sharp text on high-DPI screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    build(root)
    root.mainloop()
