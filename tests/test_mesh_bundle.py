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
