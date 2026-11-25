"""Linear solvers for the complex mixed CylinderQCM3D system."""

from __future__ import annotations

import time

import numpy as np
from ngsolve import (
    BilinearForm,
    InnerProduct,
    Preconditioner,
    Sym,
    TaskManager,
    ds,
    dx,
    grad,
)


def _vector_values(vector, *, copy=True):
    return np.array(vector.FV().NumPy(), dtype=complex, copy=copy)


def _set_vector(vector, values):
    vector.FV().NumPy()[:] = values


class MixedBlockPreconditioner:
    """Approximate block factorization with an exact small constraint Schur solve."""

    def __init__(
        self,
        *,
        matrix,
        free,
        velocity_space,
        pressure_space,
        velocity_range,
        pressure_range,
        scalar_indices,
        viscosity_pa_s,
        inertia_magnitude_pa_s,
        top_impedance_magnitude_pa_s,
        velocity_preconditioner,
    ):
        started = time.perf_counter()
        self.matrix = matrix
        self.free = free
        self.velocity_range = velocity_range
        self.pressure_range = pressure_range
        self.scalar_indices = np.asarray(scalar_indices, dtype=int)

        velocity_trial, velocity_test = velocity_space.TnT()
        self.velocity_form = BilinearForm(velocity_space)
        self.velocity_form += (
            2 * viscosity_pa_s * InnerProduct(Sym(grad(velocity_trial)), Sym(grad(velocity_test)))
            + inertia_magnitude_pa_s * InnerProduct(velocity_trial, velocity_test)
        ) * dx
        if top_impedance_magnitude_pa_s > 0:
            self.velocity_form += (
                top_impedance_magnitude_pa_s
                * InnerProduct(velocity_trial, velocity_test)
                * ds("top")
            )
        self.velocity_preconditioner = Preconditioner(self.velocity_form, velocity_preconditioner)

        pressure_trial, pressure_test = pressure_space.TnT()
        self.pressure_form = BilinearForm(pressure_space)
        self.pressure_form += pressure_trial * pressure_test / viscosity_pa_s * dx
        self.pressure_preconditioner = Preconditioner(self.pressure_form, "local")
        with TaskManager():
            self.velocity_form.Assemble()
            self.pressure_form.Assemble()

        self._velocity_rhs = self.velocity_form.mat.CreateColVector()
        self._velocity_result = self.velocity_form.mat.CreateRowVector()
        self._pressure_rhs = self.pressure_form.mat.CreateColVector()
        self._pressure_result = self.pressure_form.mat.CreateRowVector()
        self._full_input = matrix.CreateColVector()
        self._full_output = matrix.CreateRowVector()

        self.constraint_schur = self._build_constraint_schur()
        self.constraint_condition = float(np.linalg.cond(self.constraint_schur))
        if not np.isfinite(self.constraint_condition) or self.constraint_condition > 1e14:
            raise RuntimeError(
                "FGMRES constraint Schur block is singular or ill-conditioned "
                f"(condition={self.constraint_condition:.3g})"
            )
        self.constraint_schur_inverse = np.linalg.inv(self.constraint_schur)
        self.setup_runtime_s = time.perf_counter() - started

    def _matvec(self, values):
        _set_vector(self._full_input, values)
        self._full_output.data = self.matrix * self._full_input
        result = _vector_values(self._full_output)
        result[~self.free] = 0
        return result

    def _apply_field_blocks(self, values):
        result = np.zeros_like(values)
        _set_vector(self._velocity_rhs, values[self.velocity_range])
        self._velocity_result.data = self.velocity_preconditioner.mat * self._velocity_rhs
        result[self.velocity_range] = _vector_values(self._velocity_result, copy=False)
        # Lower block-triangular Stokes factorization.  The pressure Schur block
        # is negative for the sign convention used by the weak form.
        reduced_pressure = values[self.pressure_range] - self._matvec(result)[self.pressure_range]
        _set_vector(self._pressure_rhs, reduced_pressure)
        self._pressure_result.data = self.pressure_preconditioner.mat * self._pressure_rhs
        result[self.pressure_range] = -_vector_values(self._pressure_result, copy=False)
        result[~self.free] = 0
        return result

    def _build_constraint_schur(self):
        count = len(self.scalar_indices)
        schur = np.empty((count, count), dtype=complex)
        basis = np.zeros(self.matrix.width, dtype=complex)
        for column, dof in enumerate(self.scalar_indices):
            basis.fill(0)
            basis[dof] = 1
            matrix_column = self._matvec(basis)
            field_response = self._apply_field_blocks(matrix_column)
            schur[:, column] = (matrix_column - self._matvec(field_response))[self.scalar_indices]
        return schur

    def apply(self, values):
        """Apply an approximate inverse using one block-LDU sweep."""
        field_result = self._apply_field_blocks(values)
        reduced_rhs = values[self.scalar_indices] - self._matvec(field_result)[self.scalar_indices]
        scalar_result = self.constraint_schur_inverse @ reduced_rhs
        scalar_vector = np.zeros_like(values)
        scalar_vector[self.scalar_indices] = scalar_result
        correction_rhs = self._matvec(scalar_vector)
        result = field_result - self._apply_field_blocks(correction_rhs) + scalar_vector
        result[~self.free] = 0
        return result


def fgmres(
    *,
    matrix,
    rhs,
    free,
    preconditioner,
    relative_tolerance,
    max_iterations,
    restart,
):
    """Restarted right-preconditioned flexible GMRES on NGSolve vectors."""
    template = matrix.CreateColVector()
    output = matrix.CreateRowVector()

    def matvec(values):
        _set_vector(template, values)
        output.data = matrix * template
        result = _vector_values(output)
        result[~free] = 0
        return result

    rhs = np.array(rhs, dtype=complex, copy=True)
    rhs[~free] = 0
    rhs_norm = float(np.linalg.norm(rhs[free]))
    target = relative_tolerance * max(rhs_norm, np.finfo(float).tiny)
    solution = np.zeros_like(rhs)
    residual = rhs.copy()
    residual_norm = float(np.linalg.norm(residual[free]))
    history = [residual_norm / max(rhs_norm, np.finfo(float).tiny)]
    iterations = 0

    while residual_norm > target and iterations < max_iterations:
        cycle_size = min(restart, max_iterations - iterations)
        basis = [residual / residual_norm]
        preconditioned_basis = []
        hessenberg = np.zeros((cycle_size + 1, cycle_size), dtype=complex)
        right_hand_side = np.zeros(cycle_size + 1, dtype=complex)
        right_hand_side[0] = residual_norm
        used = 0

        for column in range(cycle_size):
            z = preconditioner.apply(basis[column])
            preconditioned_basis.append(z)
            work = matvec(z)
            for row, vector in enumerate(basis):
                coefficient = np.vdot(vector[free], work[free])
                hessenberg[row, column] = coefficient
                work -= coefficient * vector
            # A second pass limits loss of orthogonality on long restarted solves.
            for row, vector in enumerate(basis):
                coefficient = np.vdot(vector[free], work[free])
                hessenberg[row, column] += coefficient
                work -= coefficient * vector
            next_norm = float(np.linalg.norm(work[free]))
            hessenberg[column + 1, column] = next_norm
            if next_norm > np.finfo(float).eps:
                basis.append(work / next_norm)
            used = column + 1
            coefficients = np.linalg.lstsq(
                hessenberg[: used + 1, :used], right_hand_side[: used + 1], rcond=None
            )[0]
            estimate = float(
                np.linalg.norm(
                    right_hand_side[: used + 1] - hessenberg[: used + 1, :used] @ coefficients
                )
            )
            history.append(estimate / max(rhs_norm, np.finfo(float).tiny))
            iterations += 1
            if estimate <= target or next_norm <= np.finfo(float).eps:
                break

        coefficients = np.linalg.lstsq(
            hessenberg[: used + 1, :used], right_hand_side[: used + 1], rcond=None
        )[0]
        for coefficient, vector in zip(coefficients, preconditioned_basis, strict=True):
            solution += coefficient * vector
        residual = rhs - matvec(solution)
        residual_norm = float(np.linalg.norm(residual[free]))
        history[-1] = residual_norm / max(rhs_norm, np.finfo(float).tiny)

    relative_residual = residual_norm / max(rhs_norm, np.finfo(float).tiny)
    if relative_residual > relative_tolerance:
        raise RuntimeError(
            "FEM v2 FGMRES failed to converge: "
            f"iterations={iterations}, relative_residual={relative_residual:.3g}, "
            f"target={relative_tolerance:.3g}"
        )
    return solution, {
        "iterations": iterations,
        "relative_residual": relative_residual,
        "residual_history": history,
    }
