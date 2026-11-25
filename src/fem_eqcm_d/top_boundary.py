"""Continuum Fourier traction map for an unbounded Newtonian liquid above a plane."""

from __future__ import annotations

import numpy as np


def fourier_impedance_pa_s_per_m(qx_per_m, qz_per_m, *, omega_rad_s, density_kg_m3, viscosity_pa_s):
    """Return resistance -sigma*n for a decaying exterior e^(i omega t) solution.

    In longitudinal/normal/transverse coordinates, k=|q| and
    s=sqrt(k^2+i*omega*rho/eta). The nonzero-mode matrix is
    eta * [[s+k, i(s-k), 0], [-i(s-k), s(s+k)/k, 0], [0, 0, s]].
    It follows by combining the vortical exp(-s*y) and pressure exp(-k*y)
    solutions of incompressible unsteady Stokes. Zero-mode normal velocity is
    constrained separately; its normal stress is an undetermined pressure gauge.
    """
    inputs = (qx_per_m, qz_per_m, omega_rad_s, density_kg_m3, viscosity_pa_s)
    if not all(np.isfinite(value) for value in inputs):
        raise ValueError("Fourier impedance inputs must be finite")
    if min(omega_rad_s, density_kg_m3, viscosity_pa_s) <= 0:
        raise ValueError("frequency, density and viscosity must be positive")
    k = np.hypot(qx_per_m, qz_per_m)
    s = np.sqrt(k**2 + 1j * omega_rad_s * density_kg_m3 / viscosity_pa_s)
    if k == 0:
        return np.diag([viscosity_pa_s * s, 0j, viscosity_pa_s * s])
    local = viscosity_pa_s * np.array(
        [[s + k, 1j * (s - k), 0], [-1j * (s - k), s * (s + k) / k, 0], [0, 0, s]],
        dtype=complex,
    )
    longitudinal = np.array([qx_per_m / k, 0, qz_per_m / k])
    normal = np.array([0, 1, 0])
    transverse = np.array([-qz_per_m / k, 0, qx_per_m / k])
    rotation = np.stack([longitudinal, normal, transverse])
    return rotation.T @ local @ rotation
