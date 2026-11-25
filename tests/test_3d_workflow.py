import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from fem_eqcm_d.solver import (  # noqa: E402
    SimulationConfig,
    _solve_field,
    solve,
)
from fem_eqcm_d.config import adapt_config, load_config  # noqa: E402
from fem_eqcm_d.results import export_solution
from fem_eqcm_d.mesh import build_mesh, generate_bundle, load_bundle  # noqa: E402










def test_upright_3d_mesh_is_periodic_and_has_attached_moving_cylinder():
    config = SimulationConfig(
        radius_nm=5.0,
        cylinder_height_nm=10.0,
        box_width_nm=30.0,
        box_height_nm=30.0,
        mesh_spacing_nm=10.0,
        cylinder_mesh_spacing_nm=5.0,
    )
    mesh, scale_m = build_mesh(config)
    boundaries = set(mesh.GetBoundaries())
    assert {"xminus", "xplus", "zminus", "zplus", "qcm", "cylinder", "top"} <= boundaries
    assert len(mesh.ngmesh.GetIdentifications()) > 0
    assert scale_m == pytest.approx(10e-9)


def test_3d_reference_box_reproduces_exact_zero_mode_liquid_load():
    config = SimulationConfig(
        radius_nm=5.0,
        cylinder_height_nm=10.0,
        box_width_nm=30.0,
        box_height_nm=30.0,
        mesh_spacing_nm=10.0,
        top_fourier_modes=1,
    )
    mesh, scale_m = build_mesh(config, reference=True)
    reference = _solve_field(config, mesh=mesh, scale_m=scale_m, reference=True)
    impedance = reference["resistance_scaled_pa_s"] / (reference["coordinate_scale_m"] * 9)
    exact = np.sqrt(1j * config.omega_rad_s * config.liquid_density_kg_m3 * config.viscosity_pa_s)
    assert impedance == pytest.approx(exact, rel=1e-5)
    assert reference["residual_relative"] < config.residual_target
    assert abs(reference["mean_top_normal_velocity_over_u0"]) < 1e-10


def test_3d_result_exports_serializable_diagnostics_and_explicit_units(tmp_path):
    config = SimulationConfig(
        radius_nm=5.0,
        cylinder_height_nm=10.0,
        box_width_nm=30.0,
        box_height_nm=30.0,
        mesh_spacing_nm=10.0,
        top_fourier_modes=1,
        sample_points=5,
    )
    bundle = generate_bundle(config, tmp_path / "meshes")
    record = solve(config, mesh_bundle=bundle)
    result = export_solution(record, tmp_path, "test-source", "test-command")
    parsed = json.loads((tmp_path / "result.json").read_text())
    assert result["workflow_acceptance_pass"] is True
    assert parsed["units"]["pressure_per_u0"] == "Pa s / m"
    assert parsed["top_retained_nonzero_modes"] == 8
    assert parsed["reference_relative_error"] < 1e-5
    with np.load(tmp_path / "fields.npz") as fields:
        assert fields["xy_fluid_mask"].dtype == bool
        assert "xy_pressure_per_u0_pa_s_per_m" in fields
@pytest.mark.parametrize(
    "config",
    [
        SimulationConfig(top_fourier_modes=1.5),
    ],
)
def test_native_configs_reject_noninteger_discrete_controls(config):
    with pytest.raises(ValueError, match="integer"):
        config.validated()












def test_public_entrypoint_dispatches_one_3d_solve(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "run_simulation_3d", PROJECT / "run_simulation.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    from fem_eqcm_d import solver, results, provenance

    calls = []
    monkeypatch.setattr(solver, "solve", lambda config, **kwargs: calls.append(config) or object())
    monkeypatch.setattr(
        results,
        "export_solution",
        lambda solution, output, fingerprint, command, **kwargs: {
            "status": "completed",
            "workflow_acceptance_pass": True,
        },
    )
    monkeypatch.setattr(provenance, "environment_record", lambda root: {})
    request = load_config(PROJECT / "configs" / "cylinder.json")
    bundle = tmp_path / "mesh-manifest.json"
    bundle.write_text("{}")
    result, _ = module.run(request, output_dir=tmp_path / "one-3d-case", mesh_bundle=bundle)

    assert len(calls) == 1
    assert result["workflow_acceptance_pass"] is True
