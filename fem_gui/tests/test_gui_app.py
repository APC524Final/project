"""Tests that build the real Tk window and press its buttons.

They need a display, so they are skipped when Tk cannot open one (for
example on a server without X; CI runs them under xvfb).
"""

import time
import tkinter as tk

import pytest

from fem_gui.app import FemApp, build
from fem_gui.models import FIELDS


@pytest.fixture
def root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display available: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def app(root):
    return build(root)


def wait_until(root, condition, timeout=60.0):
    """Process Tk events until ``condition()`` is true."""
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > end:
            raise TimeoutError("GUI did not finish in time")
        root.update()
        time.sleep(0.01)
    root.update()


def status(tab):
    return tab.status.cget("text")


def test_window_has_both_tabs(app, root):
    assert isinstance(app, FemApp)
    assert [app.tab(t, "text") for t in app.tabs()] == ["Diffusion", "Hertzian contact"]
    assert root.title() == "2D FEM Solvers"


# ----- diffusion tab ------------------------------------------------------

def run_diffusion_tab(app, root, **fields):
    tab = app.diffusion
    for name, value in {"nx": 8, "steps": 10, **fields}.items():
        tab.form.set(name, value)
    tab.run()
    wait_until(root, lambda: not tab.busy)
    return tab


def test_diffusion_run_fills_plots_and_slider(app, root):
    tab = run_diffusion_tab(app, root)
    assert tab.result is not None
    assert len(tab.result.times) == 11
    assert int(float(tab.slider.cget("to"))) == 10
    assert tab.frame_var.get() == 10           # shows the last frame first
    assert "Max relative L2 error" in status(tab)
    assert str(tab.run_button.cget("state")) == "normal"
    assert tab.progress.cget("value") == tab.progress.cget("maximum")


def test_diffusion_slider_moves_through_time(app, root):
    tab = run_diffusion_tab(app, root, T=0.5)
    tab.show_frame(0)
    assert tab.time_label.cget("text") == "t = 0.000"
    assert tab.ax_field.get_title().startswith("Concentration")
    tab.show_frame(99)                          # clamped to the last frame
    assert tab.frame_var.get() == 10
    assert tab.time_label.cget("text") == "t = 0.500"


def test_diffusion_play_reaches_the_end(app, root):
    tab = run_diffusion_tab(app, root)
    tab.show_frame(0)
    tab.toggle_play()
    assert tab.play_button.cget("text") == "Pause"
    wait_until(root, lambda: not tab._playing)
    assert tab.frame_var.get() == 10
    assert tab.play_button.cget("text") == "Play"


@pytest.mark.parametrize("field, value, message", [
    ("nx", "abc", "Elements per side must be a whole number"),
    ("D", "", "Diffusion coeff. D must be a number"),
    ("nx", "1", "nx must be a whole number of at least 2"),
    ("T", "-1", "T must be positive"),
])
def test_diffusion_bad_input_shows_error(app, root, field, value, message):
    tab = run_diffusion_tab(app, root, **{field: value})
    assert status(tab).startswith("Error:")
    assert message in status(tab)
    assert tab.result is None
    assert str(tab.run_button.cget("state")) == "normal"


# ----- Hertzian tab -------------------------------------------------------

def run_hertzian_tab(app, root, mesh="Quarter disk", **fields):
    tab = app.hertzian
    tab.mesh_choice.set(mesh)
    tab._show_mesh_options()
    for name, value in fields.items():
        tab.material_form.set(name, value)
    tab.run()
    wait_until(root, lambda: not tab.busy)
    return tab


@pytest.mark.parametrize("mesh", ["Quarter disk", "Rectangle", "Legacy files"])
def test_hertzian_run_each_mesh(app, root, mesh):
    tab = run_hertzian_tab(app, root, mesh)
    assert tab.result is not None
    assert "Total reaction: 500" in status(tab)
    assert "von Mises" in tab.plot.figure.axes[0].get_title()


def test_hertzian_mesh_options_follow_the_choice(app, root):
    tab = app.hertzian
    expected = {"Quarter disk": tab.disk_form, "Rectangle": tab.rect_form,
                "Legacy files": tab.file_frame}
    for choice, shown in expected.items():
        tab.mesh_choice.set(choice)
        tab._show_mesh_options()
        for widget in expected.values():
            assert (widget.winfo_manager() == "pack") == (widget is shown)


def test_hertzian_display_options_redraw(app, root):
    tab = run_hertzian_tab(app, root)
    for name in FIELDS:
        tab.field_choice.set(name)
        tab.redraw()
        ax, colorbar_ax = tab.plot.figure.axes
        assert ax.get_title().startswith(name)
        assert colorbar_ax.get_ylabel() == name
    tab.deform_scale.set("250")
    tab.redraw()
    assert "250x" in tab.plot.figure.axes[0].get_title()
    tab.deform_scale.set("big")
    tab.redraw()
    assert status(tab).startswith("Error: Deformation scale must be a number")


def test_hertzian_bad_input_shows_error(app, root):
    tab = run_hertzian_tab(app, root, nu="0.7")
    assert status(tab) == "Error: nu must be between -1 and 0.5"
    assert tab.result is None
    tab = run_hertzian_tab(app, root, E="stiff")
    assert "Young's modulus E must be a number" in status(tab)
