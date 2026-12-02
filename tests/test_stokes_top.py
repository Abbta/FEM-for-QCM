import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from fem_eqcm_d.top_boundary import fourier_impedance_pa_s_per_m  # noqa: E402

OMEGA = 2 * np.pi * 5e6
RHO = 1000.0
ETA = 1e-3


def impedance(qx, qz):
    return fourier_impedance_pa_s_per_m(
        qx, qz, omega_rad_s=OMEGA, density_kg_m3=RHO, viscosity_pa_s=ETA
    )


def test_zero_mode_is_exact_stokes_shear_impedance():
    alpha = np.sqrt(1j * OMEGA * RHO / ETA)
    assert impedance(0, 0) == pytest.approx(np.diag([ETA * alpha, 0j, ETA * alpha]))


def test_nonzero_mode_has_longitudinal_normal_coupling_and_transverse_decay():
    wave_number = 2 * np.pi / 100e-9
    matrix = impedance(wave_number, 0)
    s = np.sqrt(wave_number**2 + 1j * OMEGA * RHO / ETA)
    assert matrix[0, 1] == pytest.approx(1j * ETA * (s - wave_number))
    assert matrix[1, 0] == pytest.approx(-matrix[0, 1])
    assert matrix[2, 2] == pytest.approx(ETA * s)


def test_reversing_wavevector_transposes_impedance():
    assert impedance(-2e7, 3e7) == pytest.approx(impedance(2e7, -3e7).T)


def test_impedance_rejects_invalid_physical_inputs():
    with pytest.raises(ValueError, match="positive"):
        fourier_impedance_pa_s_per_m(
            0, 0, omega_rad_s=OMEGA, density_kg_m3=RHO, viscosity_pa_s=-ETA
        )


def test_reference_fourier_mode_has_exact_longitudinal_normal_decay():
    from fem_eqcm_d.config import SimulationConfig
    from fem_eqcm_d.mesh import build_mesh
    from fem_eqcm_d.solver import _solve_field
    from ngsolve import CoefficientFunction, exp, x

    config = SimulationConfig(
        radius_nm=5.0,
        cylinder_height_nm=5.0,
        box_width_nm=60.0,
        box_height_nm=10.0,
        mesh_spacing_nm=5.0,
        top_fourier_modes=1,
    )
    wave_number = 2 * np.pi / (config.box_width_nm * 1e-9)
    s = np.sqrt(wave_number**2 + 1j * config.omega_rad_s * RHO / config.viscosity_pa_s)
    mesh, scale = build_mesh(config, reference=True)
    phase = exp(1j * wave_number * scale * x)
    boundary_velocity = CoefficientFunction((phase, 1j * wave_number / s * phase, 0))
    field = _solve_field(
        config, mesh=mesh, scale_m=scale, reference=True, prescribed_velocity=boundary_velocity
    )
    point = field["mesh"](0.3, 1.0, 0.2)
    values = np.asarray(field["solution"].components[0](point))
    exact = np.exp(1j * wave_number * 0.3 * scale - s * scale)
    assert values[0] == pytest.approx(exact, abs=0.015)
    assert values[1] == pytest.approx(1j * wave_number / s * exact, abs=0.015)
    assert values[2] == pytest.approx(0j, abs=0.015)
