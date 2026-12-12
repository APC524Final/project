import sys
import os
import csv
from pathlib import Path
import numpy as np
from tempfile import TemporaryDirectory

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "fenics_results"

def run_fem(data_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../contact_geometry"), plane_stress=True, load_scale=500.0, out_dir='tmp_csvs'):
    """Solve the same problem as the pre-computed fenics results with the numpy fem package"""
    
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    
    from fem import (
        BoundaryConditions,
        Material,
        Mesh,
        PlaneState,
        assemble,
        element_stresses,
        solve as np_solve,
    )

    state = PlaneState.STRESS if plane_stress else PlaneState.STRAIN
    mesh = Mesh.from_files(data_dir)
    bc = BoundaryConditions.from_files(data_dir)
    material = Material.from_matprop_file(f"{data_dir}/matprop.txt", state)
    solution = np_solve(assemble(mesh, material), bc, load_scale=load_scale)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    solution.write_displacements_csv(out / "displacements_fem.csv", mesh)
    
    results = element_stresses(mesh, material, solution.u_flat)
    results.write_stresses_csv(out / "stresses_fem.csv")


def _read_fem_csv(path, columns):
    """Return numeric rows keyed by integer node or element ID."""
    rows = {}
    with path.open(newline="") as f:
        reader = csv.reader(f)
        assert next(reader, None) == columns, f"{path}: expected header {columns}"

        for row in reader:
            assert len(row) == len(columns), f"{path}:{reader.line_num}: malformed row"
            row_id = int(row[0])
            assert row_id not in rows, f"{path}: duplicate {columns[0]} {row_id}"
            rows[row_id] = np.array(row[1:], dtype=float)

    assert rows, f"{path}: no data rows"
    return rows


def _assert_csv_matches(actual_path, reference_path, columns, *, rtol, atol):
    actual = _read_fem_csv(actual_path, columns)
    expected = _read_fem_csv(reference_path, columns)

    assert actual.keys() == expected.keys(), (
        f"{actual_path.name}: missing IDs {sorted(expected.keys() - actual.keys())}; "
        f"unexpected IDs {sorted(actual.keys() - expected.keys())}"
    )

    for row_id, expected_values in expected.items():
        np.testing.assert_allclose(
            actual[row_id],
            expected_values,
            rtol=rtol,
            atol=atol,
            equal_nan=False,
            err_msg=f"{actual_path.name}: {columns[0]} {row_id}, columns {columns[1:]}",
        )


def test_fem_matches_fenics_reference(tmp_path):
    with TemporaryDirectory(dir=tmp_path) as work_dir:
        out = Path(work_dir)
        run_fem(plane_stress=True, load_scale=500.0, out_dir=out)

        _assert_csv_matches(
            out / "displacements_fem.csv",
            REFERENCE_DIR / "displacements.csv",
            ["node", "x", "y", "ux", "uy"],
            rtol=1e-6,
            atol=1e-12,
        )
        _assert_csv_matches(
            out / "stresses_fem.csv",
            REFERENCE_DIR / "stresses.csv",
            ["element", "S11", "S22", "S12", "s_max", "s_min", "von_mises"],
            rtol=1e-6,
            atol=1e-6,
        )