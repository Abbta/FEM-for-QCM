"""Native FEM inputs are explicit and independent of any other solver."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fem_eqcm_d.config import adapt_config, load_config


def test_physical_inputs_and_numerical_override():
    request = adapt_config({"radius_nm": 10, "liquid_viscosity_mpas": 1.71,
                            "liquid_density_kg_m3": 1150, "f0_hz": 5e6,
                            "overtone": 3, "mesh_spacing_nm": 20},
                           fem_options={"mesh_spacing_nm": 10}, mesh_spacing_nm=5)
    assert request.parameters.radius_nm == 10
    assert request.parameters.viscosity_pa_s == pytest.approx(0.00171)
    assert request.parameters.liquid_density_kg_m3 == 1150
    assert request.parameters.omega_rad_s == pytest.approx(2 * 3.141592653589793 * 15e6)
    assert request.parameters.mesh_spacing_nm == 5
    assert request.folder == Path("results")
    assert request.provenance["resolved_config"]["overtone"] == 3


@pytest.mark.parametrize("values, message", [
    ({"ProblemType": "CylinderQCM3D"}, "unknown"),
    ({"Do_SavePlots": True}, "unknown"),
    ({"overtone": [1, 3]}, "scalar"),
    ({"radius_nm": -1}, "positive"),
    ({"overtone": 1.5}, "integer"),
    ({"folder": ""}, "folder"),
    ({"fname0": "../escape"}, "file-name"),
])
def test_rejects_invalid_inputs(values, message):
    with pytest.raises(ValueError, match=message):
        adapt_config(values)


def test_numerical_options_cannot_override_physics():
    with pytest.raises(ValueError, match="numerical options"):
        adapt_config({}, fem_options={"liquid_density_kg_m3": 900})


def test_relative_geometry_path_and_input_hash(tmp_path):
    (tmp_path / "particles.json").write_text("{}")
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"geometry": "hemisphere-array-qcm-3d",
                                "geometry_file": "particles.json"}))
    request = load_config(path)
    assert request.parameters.geometry_file == str(tmp_path / "particles.json")
    assert len(request.provenance["input_config_sha256"]) == 64
