"""Helpers shared by the example scripts (not an example itself)."""

import argparse
import sys
from pathlib import Path

# Allow `python examples/xxx.py` without installing the project.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

LEGACY_MESH_DIR = ROOT / "Hertzian_contact_model" / "contact_geometry"
FEM_RESULTS = ROOT / "Hertzian_contact_model" / "fenics_results"


def make_parser(description):
    """Argument parser with the --save option every example supports."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--save", metavar="DIR", default=None,
        help="write figures as PNG files to DIR instead of opening windows",
    )
    return p


def finish(figs, save_dir):
    """Show the figures, or save them (name -> figure) when save_dir is given."""
    import matplotlib.pyplot as plt

    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
            print(f"saved {out / (name + '.png')}")
        plt.close("all")
    else:
        plt.show()


def use_headless_backend_if_saving(save_dir):
    """Call before importing pyplot so --save works without a display."""
    if save_dir:
        matplotlib.use("Agg")
