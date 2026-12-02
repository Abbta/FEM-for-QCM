# FEM for QCM simulations with rigid deposits
This is a finite element implementation of frequency-domain QCM loading using [NGSolve/Netgen](https://ngsolve.org/). It solves linear incompressible oscillatory Stokes flow around rigid deposits attached to a QCM, with periodic lateral boundaries and an open Fourier top boundary as described in (TODO link paper). OpenAI Codex and Claude Code were used as aids when designing and writing this code.

## Requirements
Python 3.11, NGSolve/Netgen and NumPy. Install the runtime dependencies with:

```bash
python -m pip install ngsolve numpy
```

The solver runs on CPUs; set `solver_threads` for shared-memory parallelism.

## How to run
Create `config.json` with your simulation settings (see Config), then generate the paired meshes and solve:

```bash
python generate_mesh.py config.json --output-dir meshes/run
python run_simulation.py config.json --mesh-bundle meshes/run --output-dir results/run
```

Use new output directories; existing directories are not overwritten. The mesh bundle contains loaded and bare-liquid reference meshes. The solver validates and reloads them; it never remeshes. `configs/cylinder.json` is a coarse workflow example, not a converged study.

Read `result.json` for `frequency_shift_over_n_hz` and `half_bandwidth_shift_over_n_hz` (Hz), impedance, residuals, timing and `workflow_acceptance_pass`. These are hydrodynamic excess shifts relative to bare liquid; deposit inertia is excluded. Read complex fields in `fields.npz` with `numpy.load(path)`; use `.files` to list arrays. Velocity is normalised by imposed amplitude; pressure is stored per unit velocity. Coordinates use nm. Configurations, mesh hashes and environment/source provenance are saved alongside results. Plotting is external.

## Config
The code supports an upright cylinder and periodic arrays of hemispheres or spherical caps in 3D. The cylinder axis is $y$, with its base at $y=0$; lateral periodicity is in $x,z$. The QCM and attached solids move together along $x$ with unit velocity amplitude.

Use a flat JSON object; omitted settings use defaults. Unknown keys are rejected. Numerical settings may also be supplied with `--fem-options options.json`; these override inline numerics, then `--mesh-spacing-nm` takes precedence.

### Simulation config

| Parameter | Default | Meaning |
| --- | --- | --- |
| `case` | `single-cylinder-qcm-3d` | Case identifier |
| `geometry` | `cylinder-qcm-3d` | Cylinder or `hemisphere-array-qcm-3d` |
| `geometry_file` | `null` | Required particle JSON for hemisphere/cap arrays; relative to config file |
| `folder` | `results` | Output parent when `--output-dir` is omitted |
| `fname0` | `fem` | Automatically generated output-directory name component |

Particle files use `periodic-hemisphere-array-v1` or `periodic-spherical-cap-array-v1`, with dimensions in nm. Particle positions and sizes define the periodic solid union.

For a rectangular cell, set `box_width_nm` (x) and `box_depth_nm` (z) and match both
values in the particle file's `box_xz_nm`. For a triangular lattice with pitch $p$,
use $(L_x,L_z)=(p,\sqrt{3}p)$ and particle centres $(0,0,0)$ and $(L_x/2,0,L_z/2)$.
Omitting the depth keeps the square cell. Existing square mesh bundles still load.
Fully covered particle arrays can have no exposed QCM face in the loaded mesh.

### Numerical parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `mesh_spacing_nm` | `100` | Bulk mesh target and coordinate scale (nm) |
| `cylinder_mesh_spacing_nm` | `null` | Cylinder/particle surface target (nm); no extra target if null |
| `qcm_mesh_spacing_nm` | `null` | QCM surface target (nm); no extra target if null |
| `mesh_grading` | `0.3` | Mesh-size transition control |
| `mesh_curvature_safety` | `2` | Curvature refinement control |
| `velocity_order` | `2` | Velocity polynomial and curved-mesh order |
| `pressure_order` | `1` | Pressure polynomial order; lower than velocity order |
| `sample_points` | `41` | Points per axis in exported slices; not mesh resolution |
| `top_boundary_model` | `fourier-dtn` | Fourier exterior operator or `local-zero-mode-impedance` |
| `top_fourier_modes` | `2` | Retained Fourier index cutoff |
| `linear_solver` | `umfpack` | Direct UMFPACK or iterative `fgmres` |
| `solver_threads` | `1` | CPU threads |
| `residual_target` | `1e-8` | Relative residual required for workflow acceptance |
| `fgmres_tolerance` | `1e-8` | FGMRES relative residual tolerance |
| `fgmres_max_iterations` | `1000` | Maximum iterations |
| `fgmres_restart` | `40` | Krylov restart length |
| `velocity_preconditioner` | `bddc` | Velocity block preconditioner: `bddc` or `local` |

FGMRES uses block velocity, pressure and constraint/Fourier preconditioning. UMFPACK and FGMRES are labelled FEM v1 and FEM v2 in saved results. Global constraints enforce the pressure gauge and mean top flux.

For cylinder volume sampling, add `--volume-grid grid.json` with increasing arrays `x_nm`, `y_nm`, `z_nm`. This exports `volume-fields.npz` and loaded/reference solution checkpoints.

### Physical parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `radius_nm` | `100` | Cylinder radius (nm) |
| `cylinder_height_nm` | `1000` | Cylinder height and horizontal-slice height (nm); must be below box top |
| `box_width_nm` | `2000` | Periodic width in x (nm) |
| `box_depth_nm` | `null` | Periodic depth in z (nm). Null uses the x width. |
| `box_height_nm` | `2000` | Domain height (nm) |
| `liquid_viscosity_mpas` | `1` | Newtonian dynamic viscosity (mPa s) |
| `liquid_density_kg_m3` | `1000` | Liquid density (kg/m?) |
| `f0_hz` | `5000000` | Fundamental frequency (Hz) |
| `overtone` | `1` | Positive integer $n$; simulation frequency is $nf_0$ |
| `quartz_impedance_kg_m2_s` | `8800000` | Quartz acoustic impedance ($\mathrm{kg\,m^{-2}\,s^{-1}}$) |
