"""Sample complex fields and export numerical results; no plotting."""

import hashlib
import json
from pathlib import Path

import numpy as np

def _sample_slice(record, *, plane):
    config = record["config"]
    loaded = record["loaded"]
    mesh = loaded["mesh"]
    velocity, pressure = loaded["solution"].components[:2]
    count = config.sample_points
    width_nm = config.box_width_nm
    depth_nm = config.lateral_depth_nm
    x_axis = np.linspace(-width_nm / 2, width_nm / 2, count)
    z_axis = np.linspace(-depth_nm / 2, depth_nm / 2, count)
    vertical = np.linspace(0, config.box_height_nm, count)
    first, second = (x_axis, vertical) if plane == "xy" else (x_axis, z_axis)
    values = np.full((count, count, 3), np.nan + 1j * np.nan)
    pressure_values = np.full((count, count), np.nan + 1j * np.nan)
    fluid_mask = np.ones((count, count), dtype=bool)
    hemispheres = None
    if config.geometry == "hemisphere-array-qcm-3d":
        from .particle_caps import read_particles
        _, particles = read_particles(config.geometry_file)
        hemispheres = tuple((cx-width_nm/2, cy, cz-depth_nm/2, radius)
                            for cx, cy, cz, radius, _ in particles)
    for i, a_nm in enumerate(first):
        for j, b_nm in enumerate(second):
            x_nm, y_nm, z_nm = (
                (a_nm, b_nm, 0.0) if plane == "xy" else (a_nm, config.cylinder_height_nm, b_nm)
            )
            if config.geometry == "hemisphere-array-qcm-3d":
                for cx_nm, cy_nm, cz_nm, radius_nm in hemispheres:
                    dx_nm = (x_nm - cx_nm + width_nm / 2) % width_nm - width_nm / 2
                    dz_nm = (z_nm - cz_nm + depth_nm / 2) % depth_nm - depth_nm / 2
                    if y_nm >= 0 and dx_nm**2 + (y_nm-cy_nm)**2 + dz_nm**2 <= radius_nm**2:
                        fluid_mask[i, j] = False
                        break
                if not fluid_mask[i, j]:
                    continue
            elif y_nm <= config.cylinder_height_nm and x_nm**2 + z_nm**2 <= config.radius_nm**2:
                fluid_mask[i, j] = False
                continue
            try:
                point = mesh(
                    x_nm * 1e-9 / loaded["coordinate_scale_m"],
                    y_nm * 1e-9 / loaded["coordinate_scale_m"],
                    z_nm * 1e-9 / loaded["coordinate_scale_m"],
                )
                values[i, j] = np.asarray(velocity(point), dtype=complex)
                pressure_values[i, j] = complex(pressure(point)) / loaded["coordinate_scale_m"]
            except Exception:
                continue
    return first, second, values, pressure_values, fluid_mask


def _sample_volume(record, grid_path, output):
    """Sample the solved field on an explicit physical-nanometre grid."""
    config, loaded = record["config"], record["loaded"]
    grid_path = Path(grid_path).resolve()
    axes = json.loads(grid_path.read_text(encoding="utf-8"))
    coordinates = [np.asarray(axes[key], dtype=float) for key in ("x_nm", "y_nm", "z_nm")]
    for axis in coordinates:
        if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or not np.all(np.diff(axis) > 0):
            raise ValueError("volume axes must be finite strictly increasing vectors")
    for axis, lower, upper in zip(coordinates,
                                  (-config.box_width_nm/2, 0, -config.lateral_depth_nm/2),
                                  (config.box_width_nm/2, config.box_height_nm, config.lateral_depth_nm/2)):
        if axis[0] < lower or axis[-1] > upper:
            raise ValueError("volume-sampling coordinates lie outside the FEM domain")
    shape = tuple(len(axis) for axis in coordinates)
    velocity = np.full((*shape, 3), np.nan + 1j*np.nan, dtype=np.complex128)
    pressure = np.full(shape, np.nan + 1j*np.nan, dtype=np.complex128)
    x_nm, y_nm, z_nm = coordinates
    solid = ((x_nm[:, None, None]**2 + z_nm[None, None, :]**2 <= config.radius_nm**2)
             & (y_nm[None, :, None] <= config.cylinder_height_nm))
    fluid = ~solid
    u, p = loaded["solution"].components[:2]
    coordinate_scale = 1e-9 / loaded["coordinate_scale_m"]
    for i, j, k in zip(*np.nonzero(fluid)):
        try:
            point = loaded["mesh"](float(x_nm[i]*coordinate_scale),
                                   float(y_nm[j]*coordinate_scale),
                                   float(z_nm[k]*coordinate_scale))
            velocity[i, j, k] = np.asarray(u(point), dtype=complex)
            pressure[i, j, k] = complex(p(point)) / loaded["coordinate_scale_m"]
        except Exception:
            continue
    complete = bool(np.isfinite(velocity[fluid]).all() and np.isfinite(pressure[fluid]).all())
    np.savez_compressed(output / "volume-fields.npz", x_nm=x_nm, y_nm=y_nm, z_nm=z_nm,
                        velocity_over_u0=velocity, pressure_per_u0_pa_s_per_m=pressure,
                        fluid_mask=fluid)
    loaded["solution"].Save(str(output / "loaded-solution.sol"))
    record["reference"]["solution"].Save(str(output / "reference-solution.sol"))
    return {"complete": complete, "grid_shape": list(shape),
            "fluid_points": int(np.count_nonzero(fluid)),
            "grid_sha256": hashlib.sha256(grid_path.read_bytes()).hexdigest(),
            "fields_sha256": hashlib.sha256((output / "volume-fields.npz").read_bytes()).hexdigest(),
            "grid_source": str(grid_path), "velocity_units": "u/U0"}


def export_solution(record, case_dir: Path, source_fingerprint: str, command: str, *, volume_grid=None):
    case_dir.mkdir(parents=True, exist_ok=True)
    config = record["config"]
    config_path = case_dir / "config.json"
    config_path.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    loaded_mesh_path = case_dir / "loaded-mesh.vol"
    reference_mesh_path = case_dir / "reference-mesh.vol"
    record["loaded"]["mesh"].ngmesh.Save(str(loaded_mesh_path))
    record["reference"]["mesh"].ngmesh.Save(str(reference_mesh_path))
    xy = _sample_slice(record, plane="xy")
    xz = _sample_slice(record, plane="xz")
    loaded = record["loaded"]
    fields_path = case_dir / "fields.npz"
    np.savez_compressed(
        fields_path,
        mesh_vertices_nm=np.asarray([p.p for p in loaded["mesh"].ngmesh.Points()])
        * loaded["coordinate_scale_m"]
        * 1e9,
        mesh_surface_triangles=np.asarray(
            [
                [v.nr - 1 for v in element.vertices]
                for element in loaded["mesh"].ngmesh.Elements2D()
            ],
            dtype=int,
        ),
        xy_x_nm=xy[0],
        xy_y_nm=xy[1],
        xy_velocity_over_u0=xy[2],
        xy_pressure_per_u0_pa_s_per_m=xy[3],
        xy_fluid_mask=xy[4],
        xz_x_nm=xz[0],
        xz_z_nm=xz[1],
        xz_velocity_over_u0=xz[2],
        xz_pressure_per_u0_pa_s_per_m=xz[3],
        xz_fluid_mask=xz[4],
        top_mode_indices=loaded["top_mode_indices"],
        top_mode_velocity_coefficients=loaded["top_mode_velocity_coefficients"],
    )
    reference = record["reference"]
    load = record["load_impedance_pa_s_per_m"]
    shift = record["shift_over_n_hz"]
    scale_m = loaded["coordinate_scale_m"]
    area_scaled = config.qcm_area_m2 / scale_m**2
    reference_impedance = reference["resistance_scaled_pa_s"] / (scale_m * area_scaled)
    reference_exact = np.sqrt(
        1j * config.omega_rad_s * config.liquid_density_kg_m3 * config.viscosity_pa_s
    )
    reference_error = abs(reference_impedance - reference_exact) / abs(reference_exact)
    xy_valid = (np.all(np.isfinite(xy[2]), axis=2) & np.isfinite(xy[3]))[xy[4]]
    xz_valid = (np.all(np.isfinite(xz[2]), axis=2) & np.isfinite(xz[3]))[xz[4]]
    fields_complete = bool(np.all(xy_valid) and np.all(xz_valid))
    finite = all(np.isfinite(value) for value in (load.real, load.imag, shift.real, shift.imag))
    workflow_pass = bool(
        finite
        and fields_complete
        and loaded["residual_relative"] < config.residual_target
        and reference["residual_relative"] < config.residual_target
        and loaded["periodic_identifications"] > 0
        and reference["periodic_identifications"] > 0
    )
    result = {
        "schema": "fem_eqcm_d.cylinder_qcm_3d.result.v3",
        "case": config.case,
        "frequency_hz": config.f0_hz * config.overtone,
        "status": "completed" if workflow_pass else "workflow_failed",
        "workflow_acceptance_pass": workflow_pass,
        "field_sampling_complete": fields_complete,
        "config": config.to_dict(),
        "solver_label": loaded["solver_diagnostics"]["solver_label"],
        "loaded_solver": loaded["solver_diagnostics"],
        "reference_solver": reference["solver_diagnostics"],
        "loaded_assembly_runtime_s": loaded["assembly_runtime_s"],
        "reference_assembly_runtime_s": reference["assembly_runtime_s"],
        "geometry": (
            "periodic union of rigid SEM-derived hemispheres or spherical caps, bases attached at y=0"
            if config.geometry == "hemisphere-array-qcm-3d"
            else "finite upright cylinder, axis y, base attached at y=0"
        ),
        "boundary_conditions": {
            "x_z": "periodic",
            "qcm_and_cylinder": "no-slip unit x velocity",
            "top": config.top_boundary_model,
        },
        "top_retained_nonzero_modes": loaded["top_retained_nonzero_modes"],
        "top_boundary_limitation": (
            "modes beyond the configured Fourier cutoff use local zero-mode impedance"
            if config.top_boundary_model == "fourier-dtn"
            else "nonzero horizontal modes are not treated by the exterior DtN map"
        ),
        "units": {
            "impedance": "Pa s / m = kg m^-2 s^-1",
            "frequency_shift": "Hz, divided by overtone",
            "velocity": "u/U0 with U0=1",
            "pressure_per_u0": "Pa s / m",
            "coordinates": "nm",
        },
        "fluid_excess_impedance_real_pa_s_per_m": record["fluid_excess_impedance_pa_s_per_m"].real,
        "fluid_excess_impedance_imag_pa_s_per_m": record["fluid_excess_impedance_pa_s_per_m"].imag,
        "cylinder_inertia": "intentionally excluded to match locked CylinderQCM3D hydrodynamic load",
        "load_impedance_real_pa_s_per_m": load.real,
        "direct_friction_per_height_real_pa_s": (
            loaded["cylinder_resistance_scaled_pa_s"] * scale_m / (config.cylinder_height_nm * 1e-9)
        ).real if config.geometry == "cylinder-qcm-3d" else None,
        "direct_friction_per_height_imag_pa_s": (
            loaded["cylinder_resistance_scaled_pa_s"] * scale_m / (config.cylinder_height_nm * 1e-9)
        ).imag if config.geometry == "cylinder-qcm-3d" else None,
        "load_impedance_imag_pa_s_per_m": load.imag,
        "frequency_shift_over_n_hz": shift.real,
        "half_bandwidth_shift_over_n_hz": shift.imag,
        "absolute_load_over_quartz_impedance": abs(load) / config.quartz_impedance_kg_m2_s,
        "reference_impedance_real_pa_s_per_m": reference_impedance.real,
        "reference_impedance_imag_pa_s_per_m": reference_impedance.imag,
        "loaded_impedance_real_pa_s_per_m": (
            loaded["resistance_scaled_pa_s"] / (scale_m * area_scaled)
        ).real,
        "loaded_impedance_imag_pa_s_per_m": (
            loaded["resistance_scaled_pa_s"] / (scale_m * area_scaled)
        ).imag,
        "reference_exact_real_pa_s_per_m": reference_exact.real,
        "reference_exact_imag_pa_s_per_m": reference_exact.imag,
        "reference_relative_error": reference_error,
        "loaded_relative_residual": loaded["residual_relative"],
        "reference_relative_residual": reference["residual_relative"],
        "loaded_traction_relative_difference": loaded["traction_relative_difference"],
        "reference_traction_relative_difference": reference["traction_relative_difference"],
        "loaded_reaction_scaled_real_pa_s": loaded["resistance_scaled_pa_s"].real,
        "loaded_reaction_scaled_imag_pa_s": loaded["resistance_scaled_pa_s"].imag,
        "loaded_traction_scaled_real_pa_s": loaded["traction_resistance_scaled_pa_s"].real,
        "loaded_traction_scaled_imag_pa_s": loaded["traction_resistance_scaled_pa_s"].imag,
        "reference_reaction_scaled_real_pa_s": reference["resistance_scaled_pa_s"].real,
        "reference_reaction_scaled_imag_pa_s": reference["resistance_scaled_pa_s"].imag,
        "reference_traction_scaled_real_pa_s": reference["traction_resistance_scaled_pa_s"].real,
        "reference_traction_scaled_imag_pa_s": reference["traction_resistance_scaled_pa_s"].imag,
        "loaded_divergence_l2_scaled": loaded["divergence_l2_scaled"],
        "reference_divergence_l2_scaled": reference["divergence_l2_scaled"],
        "loaded_mean_top_normal_velocity_abs_over_u0": abs(
            loaded["mean_top_normal_velocity_over_u0"]
        ),
        "reference_mean_top_normal_velocity_abs_over_u0": abs(
            reference["mean_top_normal_velocity_over_u0"]
        ),
        "xy_fluid_sample_coverage": float(np.mean(xy_valid)),
        "xz_fluid_sample_coverage": float(np.mean(xz_valid)),
        "loaded_dofs": loaded["dofs"],
        "reference_dofs": reference["dofs"],
        "loaded_elements": loaded["elements"],
        "reference_elements": reference["elements"],
        "runtime_s": loaded["runtime_s"] + reference["runtime_s"],
        "loaded_periodic_identifications": loaded["periodic_identifications"],
        "reference_periodic_identifications": reference["periodic_identifications"],
        "provenance": {
            "source_fingerprint_sha256": source_fingerprint,
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "loaded_mesh_sha256": hashlib.sha256(loaded_mesh_path.read_bytes()).hexdigest(),
            "reference_mesh_sha256": hashlib.sha256(reference_mesh_path.read_bytes()).hexdigest(),
            "fields_sha256": hashlib.sha256(fields_path.read_bytes()).hexdigest(),
            "command": command,
            "dataset": "not_applicable",
            "random_seed": "NR; no Netgen mesh seed control applied",
            "mesh_determinism": "not_verified",
        },
    }
    if volume_grid is not None:
        result["volume_export"] = _sample_volume(record, volume_grid, case_dir)
        result["workflow_acceptance_pass"] &= result["volume_export"]["complete"]
        result["status"] = "completed" if result["workflow_acceptance_pass"] else "workflow_failed"
    (case_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
