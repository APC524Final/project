"""GUI tab for the 2D elastic (Hertzian contact) solver."""

import time
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

from Hertzian_contact_model.fem.solver import DEFAULT_LOAD_SCALE

from .models import DEFAULT_DATA_DIR, FIELDS, run_hertzian
from .widgets import Form, PlotPanel, run_in_background

MESHES = {"Quarter disk": "disk", "Rectangle": "rect", "Legacy files": "file"}


class HertzianTab(ttk.Frame):
    """Inputs, run button and plot for :func:`~fem_gui.models.run_hertzian`.

    After a run, the deformed mesh is drawn over the undeformed one and
    colored by a stress component or the displacement. The coloring and the
    deformation scale can be changed without solving again.
    """

    def __init__(self, master, **kwargs):
        super().__init__(master, padding=8, **kwargs)
        self.result = None
        self.busy = False

        controls = ttk.Frame(self)
        controls.pack(side="left", fill="y", padx=(0, 10))

        model = ttk.LabelFrame(controls, text="Model", padding=8)
        model.pack(fill="x")
        self.plane_state = tk.StringVar(value="strain")
        self.quadrature = tk.StringVar(value="full")
        for col, (text, value) in enumerate([("Plane strain", "strain"),
                                             ("Plane stress", "stress")]):
            ttk.Radiobutton(model, text=text, value=value,
                            variable=self.plane_state).grid(row=0, column=col, sticky="w")
        for col, (text, value) in enumerate([("Full 2x2", "full"),
                                             ("Reduced 1-pt", "reduced")]):
            ttk.Radiobutton(model, text=text, value=value,
                            variable=self.quadrature).grid(row=1, column=col, sticky="w")

        mesh_box = ttk.LabelFrame(controls, text="Mesh", padding=8)
        mesh_box.pack(fill="x", pady=(8, 0))
        self.mesh_choice = tk.StringVar(value="Quarter disk")
        combo = ttk.Combobox(mesh_box, textvariable=self.mesh_choice,
                             values=list(MESHES), state="readonly")
        combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>", lambda e: self._show_mesh_options())
        self.mesh_options = ttk.Frame(mesh_box)
        self.mesh_options.pack(fill="x", pady=(6, 0))
        self.disk_form = Form(self.mesh_options, [
            ("r", "Radius r", 1.0), ("nr", "Radial elements", 4),
            ("ntheta", "Angular elements", 8)])
        self.rect_form = Form(self.mesh_options, [
            ("a", "Width a", 1.0), ("b", "Height b", 1.0),
            ("nx", "Elements in x", 8), ("ny", "Elements in y", 4)])
        self.file_frame = ttk.Frame(self.mesh_options)
        self.data_dir = tk.StringVar(value=str(DEFAULT_DATA_DIR))
        ttk.Label(self.file_frame, text="Folder with coord.txt etc.").pack(anchor="w")
        row = ttk.Frame(self.file_frame)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.data_dir, width=18).pack(
            side="left", fill="x", expand=True)
        ttk.Button(row, text="...", width=3, command=self._browse).pack(side="left")
        self._show_mesh_options()

        mat = ttk.LabelFrame(controls, text="Material and load", padding=8)
        mat.pack(fill="x", pady=(8, 0))
        self.material_form = Form(mat, [
            ("E", "Young's modulus E", "1e9"), ("nu", "Poisson's ratio", 0.3),
            ("thickness", "Thickness", 1.0), ("load_scale", "Load scale", DEFAULT_LOAD_SCALE)])
        self.material_form.pack(fill="x")

        self.run_button = ttk.Button(controls, text="Run", command=self.run)
        self.run_button.pack(fill="x", pady=(10, 4))
        self.status = ttk.Label(controls, text="Set the parameters and press Run.",
                                wraplength="2.6i", justify="left")
        self.status.pack(fill="x", pady=(4, 0))

        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)

        # Display options sit under the plot (packed first so the plot cannot
        # squeeze them out); changing them redraws without solving again.
        display = ttk.Frame(right)
        display.pack(side="bottom", fill="x", pady=(4, 0))
        self.plot = PlotPanel(right)
        self.plot.pack(side="top", fill="both", expand=True)
        ttk.Label(display, text="Color by").pack(side="left")
        self.field_choice = tk.StringVar(value=FIELDS[0])
        field_combo = ttk.Combobox(display, textvariable=self.field_choice,
                                   values=list(FIELDS), state="readonly", width=10)
        field_combo.pack(side="left", padx=(6, 16))
        field_combo.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        ttk.Label(display, text="Deformation scale").pack(side="left")
        self.deform_scale = tk.StringVar(value="auto")
        scale_entry = ttk.Entry(display, textvariable=self.deform_scale, width=10)
        scale_entry.pack(side="left", padx=(6, 16))
        scale_entry.bind("<Return>", lambda e: self.redraw())
        scale_entry.bind("<FocusOut>", lambda e: self.redraw())
        self.show_undeformed = tk.BooleanVar(value=True)
        ttk.Checkbutton(display, text="Show undeformed mesh", variable=self.show_undeformed,
                        command=self.redraw).pack(side="left")
        self._draw_empty()

    # ----- inputs ------------------------------------------------------

    def _show_mesh_options(self):
        for child in self.mesh_options.winfo_children():
            child.pack_forget()
        kind = MESHES[self.mesh_choice.get()]
        {"disk": self.disk_form, "rect": self.rect_form,
         "file": self.file_frame}[kind].pack(fill="x")

    def _browse(self):
        folder = filedialog.askdirectory(initialdir=self.data_dir.get() or ".")
        if folder:
            self.data_dir.set(folder)

    def read_params(self):
        """Collect the inputs as keyword arguments for :func:`run_hertzian`.

        Raises
        ------
        ValueError
            If a field does not hold a number.
        """
        kind = MESHES[self.mesh_choice.get()]
        f = self.material_form
        params = dict(mesh=kind, plane_state=self.plane_state.get(),
                      quadrature=self.quadrature.get(), E=f.get("E"), nu=f.get("nu"),
                      thickness=f.get("thickness"), load_scale=f.get("load_scale"))
        if kind == "disk":
            d = self.disk_form
            params.update(r=d.get("r"), nr=d.get("nr", int), ntheta=d.get("ntheta", int))
        elif kind == "rect":
            d = self.rect_form
            params.update(a=d.get("a"), b=d.get("b"), nx=d.get("nx", int),
                          ny=d.get("ny", int))
        else:
            params.update(data_dir=self.data_dir.get().strip() or None)
        return params

    # ----- running -----------------------------------------------------

    def run(self):
        """Read the inputs and start the solver on a background thread."""
        if self.busy:
            return
        try:
            params = self.read_params()
        except ValueError as exc:
            self._set_status(f"Error: {exc}", error=True)
            return
        self.busy = True
        self.run_button.configure(state="disabled")
        self._set_status("Solving...")
        self._started = time.perf_counter()
        run_in_background(self, lambda: run_hertzian(**params),
                          self._on_done, self._on_error)

    def _on_done(self, result):
        self.busy = False
        self.result = result
        self.run_button.configure(state="normal")
        elapsed = time.perf_counter() - self._started
        self._set_status(
            f"Done in {elapsed:.2f} s ({result.mesh.n_nodes} nodes, "
            f"{result.mesh.n_elements} elements).\n"
            f"Max displacement: {result.max_displacement:.4g}\n"
            f"Total reaction: {result.solution.total_reaction:.4g}\n"
            f"Max von Mises: {result.max_von_mises:.4g}"
        )
        self.redraw()

    def _on_error(self, exc):
        self.busy = False
        self.run_button.configure(state="normal")
        self._set_status(f"Error: {exc}", error=True)

    def _set_status(self, text, error=False):
        self.status.configure(text=text, foreground="firebrick" if error else "")

    # ----- plotting ----------------------------------------------------

    def _draw_empty(self):
        fig = self.plot.figure
        fig.clear()
        ax = fig.add_subplot()
        ax.text(0.5, 0.5, "Press Run to solve", ha="center", va="center",
                fontsize=14, color="gray")
        ax.set_axis_off()
        self.plot.draw()

    def deformation_scale(self):
        """Scale factor for drawing displacements.

        ``"auto"`` (or an empty field) picks a scale that makes the largest
        displacement a tenth of the mesh size.

        Raises
        ------
        ValueError
            If the field is neither ``"auto"`` nor a number.
        """
        text = self.deform_scale.get().strip().lower()
        if text in ("", "auto"):
            coords = self.result.mesh.coords
            size = np.ptp(coords, axis=0).max()
            biggest = self.result.max_displacement
            return 0.1 * size / biggest if biggest > 0 else 1.0
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"Deformation scale must be a number or 'auto', got {text!r}") from None

    def redraw(self):
        """Draw the current result with the chosen coloring and scale."""
        if self.result is None:
            return
        try:
            scale = self.deformation_scale()
        except ValueError as exc:
            self._set_status(f"Error: {exc}", error=True)
            return
        r = self.result
        name = self.field_choice.get()
        values = r.element_field(name)

        fig = self.plot.figure
        fig.clear()
        ax = fig.add_subplot()
        polys = r.mesh.coords[r.mesh.elemconn]
        moved = polys + scale * r.solution.u[r.mesh.elemconn]
        if self.show_undeformed.get():
            ax.add_collection(LineCollection(
                np.concatenate([polys, polys[:, :1]], axis=1),
                colors="gray", linestyles="--", linewidths=0.8))
        shapes = PolyCollection(moved, array=values, cmap="viridis",
                                edgecolors="k", linewidths=0.4)
        ax.add_collection(shapes)
        fig.colorbar(shapes, ax=ax, label=name)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{name}, displacements shown {scale:.3g}x")
        self.plot.draw()
