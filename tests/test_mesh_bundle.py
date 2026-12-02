"""Mesh persistence and solver/generator separation."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fem_eqcm_d import mesh
from fem_eqcm_d.config import SimulationConfig
from fem_eqcm_d.solver import _solve_field, solve


def test_bundle_reuse_and_validation(tmp_path, monkeypatch):
    config = SimulationConfig(
        radius_nm=5,
        cylinder_height_nm=10,
        box_width_nm=30,
        box_height_nm=30,
        mesh_spacing_nm=10,
        top_fourier_modes=1,
    )
    with pytest.raises(ValueError, match="qcm_mesh_spacing_nm"):
        config.with_updates(qcm_mesh_spacing_nm=-1)
    bundle = mesh.generate_bundle(config, tmp_path / "mesh")
    manifest_path = bundle / "mesh-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["geometry"]["box_depth_nm"]
    manifest_path.write_text(json.dumps(manifest))
    meshes, scale = mesh.load_bundle(bundle, config)
    original = _solve_field(config, mesh=meshes["loaded"], scale_m=scale)

    def forbidden(*args, **kwargs):
        raise AssertionError("solver must not generate meshes")

    monkeypatch.setattr(mesh, "build_mesh", forbidden)
    record = solve(config.with_updates(mesh_spacing_nm=20), mesh_bundle=bundle)
    assert record["loaded"]["resistance_scaled_pa_s"] == pytest.approx(
        original["resistance_scaled_pa_s"], rel=1e-12
    )
    assert record["loaded"]["residual_relative"] < config.residual_target
    with pytest.raises(ValueError, match="geometry mismatch"):
        mesh.load_bundle(bundle, config.with_updates(radius_nm=6))
    with pytest.raises(FileExistsError):
        mesh.generate_bundle(config, bundle)
    assert not list(bundle.glob("*.png"))
    manifest_path = bundle / "mesh-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["meshes"]["loaded"]["sha256"] = hashlib.sha256(b"invalid").hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checksum mismatch"):
        mesh.load_bundle(bundle, config)


def test_fem_v2_matches_umfpack_on_small_cylinder(tmp_path):
    config = SimulationConfig(
        radius_nm=5,
        cylinder_height_nm=10,
        box_width_nm=30,
        box_height_nm=30,
        mesh_spacing_nm=10,
        top_fourier_modes=1,
        residual_target=1e-7,
    )
    bundle = mesh.generate_bundle(config, tmp_path / "mesh")
    fem_v1 = solve(config, mesh_bundle=bundle)
    fem_v2 = solve(
        config.with_updates(
            linear_solver="fgmres",
            solver_threads=2,
            fgmres_tolerance=1e-12,
            fgmres_max_iterations=600,
            fgmres_restart=30,
        ),
        mesh_bundle=bundle,
    )
    assert fem_v2["loaded"]["solver_diagnostics"]["solver_label"] == "FEM v2"
    assert fem_v2["loaded"]["residual_relative"] < config.residual_target
    assert fem_v2["reference"]["residual_relative"] < config.residual_target
    assert fem_v2["fluid_excess_impedance_pa_s_per_m"] == pytest.approx(
        fem_v1["fluid_excess_impedance_pa_s_per_m"], rel=2e-6
    )


@pytest.mark.parametrize("radius_nm", [8, 19])
def test_rectangular_triangular_lattice(tmp_path, radius_nm):
    import numpy as np

    from fem_eqcm_d.results import export_solution

    width = 30
    depth = width * np.sqrt(3)
    geometry = tmp_path / "particles.json"
    geometry.write_text(json.dumps({
        "schema": "periodic-hemisphere-array-v1",
        "units": "nm",
        "box_xz_nm": [width, depth],
        "particles": [
            {"center_nm": [0, 0, depth], "radius_nm": radius_nm},
            {"center_nm": [width / 2, 0, depth / 2], "radius_nm": radius_nm},
        ],
    }))
    config = SimulationConfig(
        geometry="hemisphere-array-qcm-3d", geometry_file=str(geometry),
        radius_nm=radius_nm, cylinder_height_nm=radius_nm, box_width_nm=width,
        box_depth_nm=depth, box_height_nm=35, mesh_spacing_nm=8,
        cylinder_mesh_spacing_nm=4, sample_points=11, top_fourier_modes=1,
    )
    bundle = mesh.generate_bundle(config, tmp_path / "mesh")
    manifest = json.loads((bundle / "mesh-manifest.json").read_text())
    assert ("qcm" in manifest["meshes"]["loaded"]["boundaries"]) == (radius_nm == 8)
    with pytest.raises(ValueError, match="mesh geometry mismatch: box_depth_nm"):
        mesh.load_bundle(bundle, config.with_updates(box_depth_nm=depth + 1))
    record = solve(config, mesh_bundle=bundle)
    result = export_solution(record, tmp_path, "test-source", "test-command")
    assert result["workflow_acceptance_pass"]
    assert result["reference_relative_error"] < 1e-5
    assert abs(record["loaded"]["mean_top_normal_velocity_over_u0"]) < 1e-10
    with np.load(tmp_path / "fields.npz") as fields:
        assert np.ptp(fields["xz_x_nm"]) == pytest.approx(width)
        assert np.ptp(fields["xz_z_nm"]) == pytest.approx(depth)
