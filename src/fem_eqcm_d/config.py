"""Native FEM configuration in explicit physical units."""

from dataclasses import asdict, dataclass, fields, replace
import hashlib
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    case: str = "single-cylinder-qcm-3d"
    geometry: str = "cylinder-qcm-3d"
    geometry_file: str | None = None
    radius_nm: float = 100.0
    cylinder_height_nm: float = 1000.0
    box_width_nm: float = 2000.0
    box_height_nm: float = 2000.0
    mesh_spacing_nm: float = 100.0
    cylinder_mesh_spacing_nm: float | None = None
    qcm_mesh_spacing_nm: float | None = None
    mesh_grading: float = 0.3
    mesh_curvature_safety: float = 2.0
    liquid_viscosity_mpas: float = 1.0
    liquid_density_kg_m3: float = 1000.0
    f0_hz: float = 5e6
    overtone: int = 1
    quartz_impedance_kg_m2_s: float = 8.8e6
    velocity_order: int = 2
    pressure_order: int = 1
    residual_target: float = 1e-8
    sample_points: int = 41
    top_boundary_model: str = "fourier-dtn"
    top_fourier_modes: int = 2
    linear_solver: str = "umfpack"
    solver_threads: int = 1
    fgmres_tolerance: float = 1e-8
    fgmres_max_iterations: int = 1000
    fgmres_restart: int = 40
    velocity_preconditioner: str = "bddc"
    box_depth_nm: float | None = None

    def validated(self):
        values = asdict(self)
        values["box_depth_nm"] = self.lateral_depth_nm
        positive = (
            "radius_nm",
            "cylinder_height_nm",
            "box_width_nm",
            "box_depth_nm",
            "box_height_nm",
            "mesh_spacing_nm",
            "liquid_viscosity_mpas",
            "liquid_density_kg_m3",
            "f0_hz",
            "overtone",
            "quartz_impedance_kg_m2_s",
            "velocity_order",
            "pressure_order",
            "residual_target",
            "sample_points",
        )
        invalid = [
            name
            for name in positive
            if isinstance(values[name], bool)
            or not isinstance(values[name], (int, float))
            or not np.isfinite(values[name])
            or values[name] <= 0
        ]
        if invalid:
            raise ValueError(f"inputs must be finite and positive: {', '.join(invalid)}")
        for name in (
            "overtone",
            "velocity_order",
            "pressure_order",
            "sample_points",
            "top_fourier_modes",
            "solver_threads",
            "fgmres_max_iterations",
            "fgmres_restart",
        ):
            if isinstance(values[name], bool) or not isinstance(values[name], int):
                raise ValueError(f"{name} must be an integer")
        if self.sample_points < 2:
            raise ValueError("sample_points must be at least two")
        for name in ("solver_threads", "fgmres_max_iterations", "fgmres_restart"):
            if values[name] < 1:
                raise ValueError(f"{name} must be positive")
        if not np.isfinite(self.mesh_grading) or not 0 < self.mesh_grading <= 1:
            raise ValueError("mesh_grading must lie in (0, 1]")
        if not np.isfinite(self.mesh_curvature_safety) or self.mesh_curvature_safety <= 0:
            raise ValueError("mesh_curvature_safety must be positive")
        if self.top_fourier_modes < 1:
            raise ValueError("top_fourier_modes must be positive")
        if (
            isinstance(self.fgmres_tolerance, bool)
            or not isinstance(self.fgmres_tolerance, (int, float))
            or not np.isfinite(self.fgmres_tolerance)
            or self.fgmres_tolerance <= 0
        ):
            raise ValueError("fgmres_tolerance must be finite and positive")
        for name in ("cylinder_mesh_spacing_nm", "qcm_mesh_spacing_nm"):
            size = getattr(self, name)
            if size is None:
                continue
            if (
                isinstance(size, bool)
                or not isinstance(size, (int, float))
                or not np.isfinite(size)
                or size <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if self.geometry not in {"cylinder-qcm-3d", "hemisphere-array-qcm-3d"}:
            raise ValueError("unsupported CylinderQCM3D geometry")
        if self.geometry == "cylinder-qcm-3d" and 2 * self.radius_nm >= min(
            self.box_width_nm, self.lateral_depth_nm
        ):
            raise ValueError("cylinder diameter must be smaller than the lateral period")
        if self.cylinder_height_nm >= self.box_height_nm:
            raise ValueError("obstacle top must lie below the FEM top boundary")
        if self.geometry == "hemisphere-array-qcm-3d":
            if not self.geometry_file or not Path(self.geometry_file).is_file():
                raise ValueError("hemisphere-array geometry_file must exist")
        if self.velocity_order <= self.pressure_order:
            raise ValueError("velocity order must exceed pressure order")
        if self.top_boundary_model not in {"fourier-dtn", "local-zero-mode-impedance"}:
            raise ValueError("unsupported top boundary model")
        if self.linear_solver not in {"umfpack", "fgmres"}:
            raise ValueError("linear_solver must be 'umfpack' or 'fgmres'")
        if self.velocity_preconditioner not in {"bddc", "local"}:
            raise ValueError("velocity_preconditioner must be 'bddc' or 'local'")
        return self

    @property
    def lateral_depth_nm(self):
        return self.box_width_nm if self.box_depth_nm is None else self.box_depth_nm

    @property
    def qcm_area_m2(self):
        return (self.box_width_nm * 1e-9) * (self.lateral_depth_nm * 1e-9)

    @property
    def omega_rad_s(self):
        return 2 * np.pi * self.f0_hz * self.overtone

    @property
    def viscosity_pa_s(self):
        return self.liquid_viscosity_mpas * 1e-3

    def to_dict(self):
        return asdict(self)

    def with_updates(self, **updates):
        return replace(self, **updates).validated()

NUMERICAL_OPTIONS = {
    "mesh_spacing_nm", "cylinder_mesh_spacing_nm", "qcm_mesh_spacing_nm",
    "mesh_grading", "mesh_curvature_safety", "velocity_order", "pressure_order",
    "sample_points", "residual_target", "linear_solver", "solver_threads",
    "fgmres_tolerance", "fgmres_max_iterations", "fgmres_restart",
    "velocity_preconditioner", "top_boundary_model", "top_fourier_modes",
}


@dataclass(frozen=True)
class FEMRequest:
    parameters: SimulationConfig
    folder: Path
    fname0: str
    provenance: dict


def adapt_config(overrides, *, mesh_spacing_nm=None, fem_options=None):
    """Validate one flat native configuration; all model fields are configurable."""
    if not isinstance(overrides, dict):
        raise ValueError("configuration root must be a JSON object")
    model_keys = {field.name for field in fields(SimulationConfig)}
    unknown = set(overrides) - model_keys - {"folder", "fname0"}
    if unknown:
        raise ValueError(f"unknown FEM configuration entries: {sorted(unknown)}")
    if any(isinstance(value, (dict, list)) for value in overrides.values()):
        raise ValueError("single-case configuration entries must be scalar")
    numerics = {} if fem_options is None else fem_options
    if not isinstance(numerics, dict):
        raise ValueError("FEM options must be a JSON object")
    unknown = set(numerics) - NUMERICAL_OPTIONS
    if unknown:
        raise ValueError(f"unsupported FEM numerical options: {sorted(unknown)}")
    if any(isinstance(value, (dict, list)) for value in numerics.values()):
        raise ValueError("FEM numerical options must be scalar")
    values = {key: value for key, value in overrides.items() if key in model_keys}
    values.update(numerics)
    if mesh_spacing_nm is not None:
        values["mesh_spacing_nm"] = mesh_spacing_nm
    config = SimulationConfig(**values).validated()
    folder, prefix = overrides.get("folder", "results"), overrides.get("fname0", "fem")
    if not isinstance(folder, str) or not folder:
        raise ValueError("folder must be a nonempty string")
    if not isinstance(prefix, str) or not prefix or Path(prefix).name != prefix or prefix in {".", ".."}:
        raise ValueError("fname0 must be a plain file-name component")
    return FEMRequest(config, Path(folder), prefix, {
        "resolved_config": config.to_dict(),
        "numerical_overrides": numerics,
        "mesh_spacing_cli_override_nm": mesh_spacing_nm,
    })


def load_config(path, *, fem_options_path=None, **options):
    path = Path(path).resolve()
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(values, dict) and values.get("geometry_file"):
        geometry_path = Path(values["geometry_file"])
        if not geometry_path.is_absolute():
            values["geometry_file"] = str((path.parent / geometry_path).resolve())
    if fem_options_path is not None:
        fem_options_path = Path(fem_options_path).resolve()
        options["fem_options"] = json.loads(fem_options_path.read_text(encoding="utf-8-sig"))
    request = adapt_config(values, **options)
    request.provenance.update(input_config_path=str(path),
                              input_config_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if fem_options_path is not None:
        request.provenance.update(fem_options_path=str(fem_options_path),
                                 fem_options_sha256=hashlib.sha256(fem_options_path.read_bytes()).hexdigest())
    return request
