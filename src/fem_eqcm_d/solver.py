"""Harmonic Stokes assembly and paired loaded/reference QCM solves."""

from __future__ import annotations

import sys
import time

import numpy as np
from ngsolve import (
    BND,
    H1,
    BilinearForm,
    BoundaryFromVolumeCF,
    Conj,
    FESpace,
    GridFunction,
    Id,
    InnerProduct,
    Integrate,
    LinearForm,
    NumberSpace,
    Periodic,
    SetNumThreads,
    Sym,
    TaskManager,
    VectorH1,
    div,
    ds,
    dx,
    exp,
    grad,
    specialcf,
    x,
    z,
)

from .config import SimulationConfig
from .mesh import load_bundle
from .linear_solver import MixedBlockPreconditioner, fgmres
from .top_boundary import fourier_impedance_pa_s_per_m


def _solve_field(
    config: SimulationConfig, *, mesh, scale_m, reference=False, prescribed_velocity=(1, 0, 0)
):
    started = time.perf_counter()
    SetNumThreads(config.solver_threads)
    velocity_base = VectorH1(  # CRITICAL: define the mixed admissible FEM space.
        mesh,
        order=config.velocity_order,
        complex=True,
        dirichlet="qcm|cylinder",
        dirichlety="top" if config.top_boundary_model == "local-zero-mode-impedance" else "",
    )
    velocity_space = Periodic(velocity_base)
    pressure_space = Periodic(H1(mesh, order=config.pressure_order, complex=True))
    mean_space = NumberSpace(mesh, complex=True)  # Used to enforce pressure gauge
    components = [velocity_space, pressure_space, mean_space]
    modes = []
    if config.top_boundary_model == "fourier-dtn":
        components.append(NumberSpace(mesh, complex=True))  # zero-mode normal flux/gauge
        cutoff = (
            config.top_fourier_modes
        )  # How many fourier modes to retain in each horizontal direction.
        modes = [
            (i, j)
            for i in range(-cutoff, cutoff + 1)
            for j in range(-cutoff, cutoff + 1)
            if (i, j) != (0, 0)
        ]
        for _ in modes:
            components.extend([NumberSpace(mesh, complex=True) for _ in range(3)])
    space = FESpace(components)
    trials, tests = space.TnT()
    u, p, lam = trials[:3]  # Extra trial functions are for the top boundary Fourier modes
    v, q, mu = tests[:3]
    eta = config.viscosity_pa_s
    inertia = (
        1j * config.omega_rad_s * config.liquid_density_kg_m3 * scale_m**2
    )  # CRITICAL: scaled inertia.
    zero_mode_impedance = np.sqrt(1j * config.omega_rad_s * config.liquid_density_kg_m3 * eta)
    form = BilinearForm(space)  # CRITICAL: harmonic incompressible Stokes weak form.
    form += (
        2 * eta * InnerProduct(Sym(grad(u)), Sym(grad(v)))
        + inertia * InnerProduct(u, v)
        - p * div(v)
        - q * div(u)
        + p * mu
        + lam * q
    ) * dx
    if config.top_boundary_model == "fourier-dtn":
        # A local baseline supplies impedance to unresolved trace modes. Retained modes
        # get the exact Stokes DtN correction. Increase cutoff to check spectral convergence.
        form += zero_mode_impedance * scale_m * InnerProduct(u, v) * ds("top")
        gamma, chi = trials[3], tests[3]
        form += (gamma * v[1] + u[1] * chi) * ds("top")
        width_m = config.box_width_nm * 1e-9
        depth_m = config.lateral_depth_nm * 1e-9
        for index, (mx, mz) in enumerate(modes):
            qx, qz = 2 * np.pi * mx / width_m, 2 * np.pi * mz / depth_m
            phase = exp(1j * scale_m * (qx * x + qz * z))
            phase_inverse = exp(-1j * scale_m * (qx * x + qz * z))
            impedance = fourier_impedance_pa_s_per_m(
                qx,
                qz,
                omega_rad_s=config.omega_rad_s,
                density_kg_m3=config.liquid_density_kg_m3,
                viscosity_pa_s=eta,
            )
            correction = (impedance - zero_mode_impedance * np.eye(3)) * scale_m
            modal_trials = trials[4 + 3 * index : 7 + 3 * index]
            modal_tests = tests[4 + 3 * index : 7 + 3 * index]
            for row in range(3):
                form += (
                    (modal_trials[row] - phase_inverse * u[row])
                    * modal_tests[row]
                    * ds("top", bonus_intorder=6)
                )
                for column in range(3):
                    form += (
                        complex(correction[row, column])
                        * modal_trials[column]
                        * phase
                        * v[row]
                        * ds("top", bonus_intorder=6)
                    )
    else:
        form += zero_mode_impedance * scale_m * (u[0] * v[0] + u[2] * v[2]) * ds("top")
    assembly_started = time.perf_counter()
    with TaskManager():
        form.Assemble()
    assembly_runtime_s = time.perf_counter() - assembly_started
    # Zero RHS for bookkeeping: no body force; prescribed boundary velocities drive the flow.
    forcing = LinearForm(space)
    forcing.Assemble()
    solution = GridFunction(space, name="cylinder_qcm_3d_solution")
    moving_boundary = mesh.Boundaries("qcm|cylinder")
    solution.components[0].Set(prescribed_velocity, definedon=moving_boundary)
    effective_rhs = forcing.vec.CreateVector()
    effective_rhs.data = forcing.vec - form.mat * solution.vec
    rhs_values = np.array(effective_rhs.FV().NumPy(), dtype=complex, copy=True)
    free = np.asarray(list(space.FreeDofs()), dtype=bool)
    linear_started = time.perf_counter()
    solver_diagnostics = {
        "solver_label": "FEM v1" if config.linear_solver == "umfpack" else "FEM v2",
        "linear_solver": config.linear_solver,
        "threads": config.solver_threads,
        "iterations": 1 if config.linear_solver == "umfpack" else None,
        "preconditioner": "none",
        "preconditioner_setup_s": 0.0,
    }
    if config.linear_solver == "umfpack":
        with TaskManager():
            inverse = form.mat.Inverse(space.FreeDofs(), inverse="umfpack")
            solution.vec.data += inverse * effective_rhs
    else:
        velocity_range = slice(space.Range(0).start, space.Range(0).stop)
        pressure_range = slice(space.Range(1).start, space.Range(1).stop)
        scalar_indices = [space.Range(index).start for index in range(2, len(components))]
        with TaskManager():
            preconditioner = MixedBlockPreconditioner(
                matrix=form.mat,
                free=free,
                velocity_space=velocity_space,
                pressure_space=pressure_space,
                velocity_range=velocity_range,
                pressure_range=pressure_range,
                scalar_indices=scalar_indices,
                viscosity_pa_s=eta,
                inertia_magnitude_pa_s=abs(inertia),
                top_impedance_magnitude_pa_s=abs(zero_mode_impedance) * scale_m,
                velocity_preconditioner=config.velocity_preconditioner,
            )
            correction, iteration_data = fgmres(
                matrix=form.mat,
                rhs=rhs_values,
                free=free,
                preconditioner=preconditioner,
                relative_tolerance=config.fgmres_tolerance,
                max_iterations=config.fgmres_max_iterations,
                restart=config.fgmres_restart,
            )
        correction_vector = effective_rhs.CreateVector()
        correction_vector.FV().NumPy()[:] = correction
        solution.vec.data += correction_vector
        solver_diagnostics.update(
            iteration_data,
            preconditioner=(
                f"block-LDU({config.velocity_preconditioner} velocity, "
                "local pressure mass, dense constraint Schur)"
            ),
            preconditioner_setup_s=preconditioner.setup_runtime_s,
            constraint_schur_condition=preconditioner.constraint_condition,
        )
    solver_diagnostics["linear_solver_runtime_s"] = time.perf_counter() - linear_started
    try:
        import resource

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        solver_diagnostics["process_peak_rss_mb"] = peak_rss / (
            1024**2 if sys.platform == "darwin" else 1024
        )
    except (ImportError, AttributeError):
        solver_diagnostics["process_peak_rss_mb"] = None

    residual = forcing.vec.CreateVector()
    residual.data = form.mat * solution.vec - forcing.vec
    residual_values = np.array(residual.FV().NumPy(), dtype=complex, copy=True)
    residual_absolute = float(np.linalg.norm(residual_values[free]))
    rhs_norm = float(np.linalg.norm(rhs_values[free]))
    residual_relative = residual_absolute / max(rhs_norm, np.finfo(float).tiny)
    virtual_motion = GridFunction(space)
    virtual_motion.components[0].Set((1, 0, 0), definedon=moving_boundary)
    virtual_values = np.array(virtual_motion.vec.FV().NumPy(), dtype=complex, copy=False)
    # The scaled weak form was divided by one coordinate scale. This is F/(U*L).
    resistance_scaled_pa_s = complex(np.dot(residual_values, virtual_values))
    cylinder_motion = GridFunction(space)
    if not reference:
        cylinder_motion.components[0].Set((1, 0, 0), definedon=mesh.Boundaries("cylinder"))
    cylinder_resistance_scaled_pa_s = complex(
        np.dot(residual_values, cylinder_motion.vec.FV().NumPy())
    )
    velocity, pressure = solution.components[:2]
    stress = BoundaryFromVolumeCF(-pressure * Id(3) + 2 * eta * Sym(grad(velocity)))
    traction_resistance = complex(
        Integrate((stress * specialcf.normal(3))[0], mesh, BND, definedon=moving_boundary)
    )
    divergence = div(velocity)
    divergence_l2 = float(np.sqrt(abs(Integrate(divergence * Conj(divergence), mesh))))
    top_flux = complex(Integrate(velocity[1], mesh, BND, definedon=mesh.Boundaries("top")))
    modal_coefficients = np.empty((len(modes), 3), dtype=complex)
    for index in range(len(modes)):
        for component in range(3):
            modal_coefficients[index, component] = complex(
                solution.components[4 + 3 * index + component].vec[0]
            )
    return {
        "mesh": mesh,
        "solution": solution,
        "resistance_scaled_pa_s": resistance_scaled_pa_s,
        "cylinder_resistance_scaled_pa_s": cylinder_resistance_scaled_pa_s,
        "residual_absolute": residual_absolute,
        "residual_relative": residual_relative,
        "rhs_norm": rhs_norm,
        "dofs": space.ndof,
        "elements": mesh.ne,
        "runtime_s": time.perf_counter() - started,
        "assembly_runtime_s": assembly_runtime_s,
        "solver_diagnostics": solver_diagnostics,
        "coordinate_scale_m": scale_m,
        "periodic_identifications": len(mesh.ngmesh.GetIdentifications()),
        "traction_resistance_scaled_pa_s": traction_resistance,
        "traction_relative_difference": abs(traction_resistance - resistance_scaled_pa_s)
        / max(abs(resistance_scaled_pa_s), np.finfo(float).tiny),
        "divergence_l2_scaled": divergence_l2,
        "mean_top_normal_velocity_over_u0": top_flux / (config.qcm_area_m2 / scale_m**2),
        "top_retained_nonzero_modes": len(modes),
        "top_mode_indices": np.asarray(modes, dtype=int).reshape((-1, 2)),
        "top_mode_velocity_coefficients": modal_coefficients,
    }


def solve(config: SimulationConfig, *, mesh_bundle):
    config.validated()
    meshes, scale_m = load_bundle(mesh_bundle, config)
    loaded = _solve_field(config, mesh=meshes["loaded"], scale_m=scale_m)
    reference = _solve_field(config, mesh=meshes["reference"], scale_m=scale_m, reference=True)
    scale_m = loaded["coordinate_scale_m"]
    area_scaled = config.qcm_area_m2 / scale_m**2
    fluid_excess_impedance = (
        loaded["resistance_scaled_pa_s"] - reference["resistance_scaled_pa_s"]
    ) / (scale_m * area_scaled)
    # Report hydrodynamic support load only for the substrate-locked solid.
    # The solid cylinder inertia is intentionally excluded.
    load_impedance = fluid_excess_impedance
    shift_over_n = (
        1j
        * config.f0_hz
        * load_impedance
        / (np.pi * config.overtone * config.quartz_impedance_kg_m2_s)
    )
    return {
        "config": config,
        "loaded": loaded,
        "reference": reference,
        "fluid_excess_impedance_pa_s_per_m": fluid_excess_impedance,
        "load_impedance_pa_s_per_m": load_impedance,
        "shift_over_n_hz": shift_over_n,
    }


