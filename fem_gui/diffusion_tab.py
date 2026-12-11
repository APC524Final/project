"""GUI tab for the 2D diffusion solver."""

import multiprocessing
import time
import tkinter as tk
from concurrent.futures import ProcessPoolExecutor
from tkinter import ttk

import matplotlib.tri as mtri
import numpy as np

from .models import run_diffusion, stop_pool
from .widgets import Form, PlotPanel, run_in_background


class DiffusionTab(ttk.Frame):
    """Inputs, run button and plots for :func:`~fem_gui.models.run_diffusion`.

    The left side holds the problem parameters. After a run, the right side
    shows the concentration field and a cut along the middle of the square
    compared with the exact solution, with a slider to move through time.
    """

    PLAY_MS = 60

    def __init__(self, master, **kwargs):
        super().__init__(master, padding=8, **kwargs)
        self.result = None
        self.busy = False
        self._steps_done = 0
        self._playing = False
        self._play_job = None   # pending ``after`` call of the playback loop
        self._pool = None       # worker processes of the current run, if any

        controls = ttk.Frame(self)
        controls.pack(side="left", fill="y", padx=(0, 10))

        box = ttk.LabelFrame(controls, text="Problem", padding=8)
        box.pack(fill="x")
        self.form = Form(box, [
            ("nx", "Elements per side", 64),
            ("D", "Diffusion coeff. D", 0.01),
            ("T", "Final time T", 1.0),
            ("steps", "Time steps", 100),
            ("workers", "Worker processes", 1),
        ])
        self.form.pack(fill="x")
        ttk.Label(
            box, wraplength="2.4i", foreground="gray35",
            text="Gaussian blob at the center of the unit square, u = 0 on "
                 "the walls.",
        ).pack(fill="x", pady=(8, 0))

        self.run_button = ttk.Button(controls, text="Run", command=self.run)
        self.run_button.pack(fill="x", pady=(10, 4))
        self.progress = ttk.Progressbar(controls, mode="determinate")
        self.progress.pack(fill="x")
        self.status = ttk.Label(controls, text="Set the parameters and press Run.",
                                wraplength="2.4i", justify="left")
        self.status.pack(fill="x", pady=(8, 0))

        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)
        # Pack the time bar first so the plot cannot squeeze it out.
        time_bar = ttk.Frame(right)
        time_bar.pack(side="bottom", fill="x", pady=(4, 0))
        self.plot = PlotPanel(right)
        self.plot.pack(side="top", fill="both", expand=True)
        self.play_button = ttk.Button(time_bar, text="Play", width=7,
                                      command=self.toggle_play, state="disabled")
        self.play_button.pack(side="left")
        self.frame_var = tk.IntVar(value=0)
        self.slider = ttk.Scale(time_bar, from_=0, to=0, orient="horizontal",
                                command=self._on_slide, state="disabled")
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.time_label = ttk.Label(time_bar, text="t = -", width=12)
        self.time_label.pack(side="left")

        self._draw_empty()

    # ----- running -----------------------------------------------------

    def run(self):
        """Read the inputs and start the solver on a background thread."""
        if self.busy:
            return
        try:
            params = dict(
                nx=self.form.get("nx", int), D=self.form.get("D"),
                T=self.form.get("T"), steps=self.form.get("steps", int),
                workers=self.form.get("workers", int),
            )
        except ValueError as exc:
            self._show_error(exc)
            return

        self._stop_play()
        self.busy = True
        self.run_button.configure(state="disabled")
        self.progress.configure(maximum=max(params["steps"], 1), value=0)
        self._steps_done = 0
        self._set_status(f"Solving on a {params['nx']} x {params['nx']} mesh...")
        self._started = time.perf_counter()

        def progress(n, steps):
            self._steps_done = n  # read by _poll_progress on the Tk thread

        # The tab owns the pool, so close() can stop the workers mid-run.
        if params["workers"] > 1:
            # Always start fresh worker processes ("spawn"). Forking a copy of
            # this process, the old Linux default, can deadlock because the
            # GUI and solver threads are running.
            self._pool = ProcessPoolExecutor(
                max_workers=params["workers"],
                mp_context=multiprocessing.get_context("spawn"))
        pool = self._pool
        run_in_background(
            self, lambda: run_diffusion(**params, progress=progress, executor=pool),
            self._on_done, self._on_error)
        self._poll_progress()

    def close(self):
        """Stop playback and any running worker processes (window closing)."""
        self._stop_play()
        if self._pool is not None:
            stop_pool(self._pool)
            self._pool = None
        self.busy = False

    def _release_pool(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def _poll_progress(self):
        if self.busy:
            self.progress.configure(value=self._steps_done)
            self.after(50, self._poll_progress)

    def _on_done(self, result):
        self._release_pool()
        self.busy = False
        self.result = result
        self.run_button.configure(state="normal")
        self.progress.configure(value=self.progress.cget("maximum"))
        elapsed = time.perf_counter() - self._started
        n_nodes = len(result.coord)
        self._set_status(
            f"Done in {elapsed:.2f} s ({n_nodes} nodes).\n"
            f"Max relative L2 error: {100 * result.max_error:.2f}%\n"
            f"Final peak: {result.frames[-1].max():.3f} "
            f"(exact {result.exact[-1].max():.3f})"
        )
        self._draw_result()
        last = len(result.times) - 1
        self.slider.configure(to=last, state="normal")
        self.play_button.configure(state="normal")
        self.show_frame(last)

    def _on_error(self, exc):
        self._release_pool()
        self.busy = False
        self.run_button.configure(state="normal")
        self.progress.configure(value=0)
        self._show_error(exc)

    def _set_status(self, text, error=False):
        self.status.configure(text=text, foreground="firebrick" if error else "")

    def _show_error(self, exc):
        self._set_status(f"Error: {exc}", error=True)

    # ----- plotting ----------------------------------------------------

    def _draw_empty(self):
        fig = self.plot.figure
        fig.clear()
        ax = fig.add_subplot()
        ax.text(0.5, 0.5, "Press Run to solve", ha="center", va="center",
                fontsize=14, color="gray")
        ax.set_axis_off()
        self.plot.draw()

    def _draw_result(self):
        r = self.result
        fig = self.plot.figure
        fig.clear()
        self.ax_field, self.ax_cut = fig.subplots(1, 2)

        quads = r.elemconn - 1
        triangles = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        triang = mtri.Triangulation(r.coord[:, 0], r.coord[:, 1], triangles)
        self.field = self.ax_field.tripcolor(triang, r.frames[0], shading="gouraud",
                                             cmap="viridis")
        self.colorbar = fig.colorbar(self.field, ax=self.ax_field, label="u", shrink=0.7)
        self.ax_field.set_aspect("equal")
        self.ax_field.set_xlabel("x")
        self.ax_field.set_ylabel("y")

        # Cut along the row of nodes closest to y = 0.5.
        y_mid = r.coord[np.argmin(np.abs(r.coord[:, 1] - 0.5)), 1]
        row = np.where(np.abs(r.coord[:, 1] - y_mid) < 1e-12)[0]
        self.cut_nodes = row[np.argsort(r.coord[row, 0])]
        x = r.coord[self.cut_nodes, 0]
        (self.exact_line,) = self.ax_cut.plot(x, r.exact[0, self.cut_nodes], "k-",
                                              label="exact")
        (self.fem_line,) = self.ax_cut.plot(x, r.frames[0, self.cut_nodes], "o",
                                            ms=3, color="tab:orange", label="FEM")
        self.ax_cut.set_xlabel("x")
        self.ax_cut.set_ylabel(f"u(x, {y_mid:.2f})")
        self.ax_cut.legend(loc="upper left", fontsize=8)
        self.ax_cut.set_xlim(0, 1)

    def show_frame(self, i):
        """Show stored frame ``i`` in both plots and move the slider there."""
        if self.result is None:
            return
        r = self.result
        i = int(min(max(i, 0), len(r.times) - 1))
        self.frame_var.set(i)
        self.slider.set(i)
        u = r.frames[i]
        self.field.set_array(u)
        self.field.set_clim(0, max(u.max(), 1e-12))
        self.colorbar.update_normal(self.field)
        self.ax_field.set_title(f"Concentration, max u = {u.max():.3f}")
        self.fem_line.set_ydata(u[self.cut_nodes])
        self.exact_line.set_ydata(r.exact[i, self.cut_nodes])
        top = max(u.max(), r.exact[i].max())
        self.ax_cut.set_ylim(-0.03 * top, 1.1 * top)
        self.ax_cut.set_title(f"Middle cut vs. exact, error {100 * r.errors[i]:.2f}%")
        self.time_label.configure(text=f"t = {r.times[i]:.3f}")
        self.plot.draw()

    def _on_slide(self, value):
        i = int(round(float(value)))
        if i != self.frame_var.get():
            self.show_frame(i)

    # ----- playback ----------------------------------------------------

    def toggle_play(self):
        """Start or pause stepping through the frames."""
        if self._playing:
            self._stop_play()
            return
        if self.frame_var.get() >= len(self.result.times) - 1:
            self.show_frame(0)
        self._playing = True
        self.play_button.configure(text="Pause")
        self._advance()

    def _advance(self):
        self._play_job = None
        if not self._playing:
            return
        i = self.frame_var.get() + 1
        if i >= len(self.result.times):
            self._stop_play()
            return
        self.show_frame(i)
        self._play_job = self.after(self.PLAY_MS, self._advance)

    def _stop_play(self):
        # Cancel the queued step too, or a quick pause and play would leave
        # two playback loops running and double the speed.
        if self._play_job is not None:
            self.after_cancel(self._play_job)
            self._play_job = None
        self._playing = False
        self.play_button.configure(text="Play")
