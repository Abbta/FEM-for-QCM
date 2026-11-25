"""Solve one native FEM case using a saved paired-mesh bundle."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "src"))

from fem_eqcm_d.config import FEMRequest, load_config  # noqa: E402


def run(config: FEMRequest, *, output_dir=None, mesh_bundle=None, volume_grid=None):
    """Dispatch one case to the existing FEM model; no sweeps or smoke-test physics."""
    from fem_eqcm_d import solver, results
    from fem_eqcm_d.provenance import environment_record, hash_files, write_json

    if isinstance(config.parameters, solver.SimulationConfig) and mesh_bundle is None:
        raise ValueError("3D cylinder requires --mesh-bundle from generate_mesh.py")
    if volume_grid is not None and not isinstance(config.parameters, solver.SimulationConfig):
        raise ValueError("--volume-grid requires CylinderQCM3D")

    output = (
        Path(output_dir).resolve()
        if output_dir is not None
        else config.folder.resolve() / f"fem-{config.fname0}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    )
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), *sorted((PROJECT / "src" / "fem_eqcm_d").glob("*.py"))]
    fingerprint, hashes = hash_files(sources, PROJECT)
    write_json(output / "source-hashes.json", hashes)
    write_json(output / "configuration.json", config.provenance)
    environment = environment_record(PROJECT)
    environment["compute_job_id"] = os.environ.get("SLURM_JOB_ID", "local_process")
    environment["random_seed"] = "NR; no Netgen mesh seed control applied"
    environment["mesh_determinism"] = "not_verified"
    write_json(output / "environment.json", environment)
    command = [sys.executable, *sys.argv]
    try:
        solution = solver.solve(config.parameters, mesh_bundle=mesh_bundle)
        bundle_path = Path(mesh_bundle).resolve()
        if bundle_path.is_dir():
            bundle_path /= "mesh-manifest.json"
        write_json(output / "input-mesh.json", {
            "manifest_path": str(bundle_path),
            "manifest": json.loads(bundle_path.read_text(encoding="utf-8")),
        })
        result = results.export_solution(
            solution, output, fingerprint, subprocess.list2cmdline(command),
            volume_grid=volume_grid,
        )
        write_json(
            output / "status.json",
            {
                "status": result["status"],
                "workflow_acceptance_pass": result["workflow_acceptance_pass"],
            },
        )
        return result, output
    except Exception as error:
        write_json(output / "status.json", {"status": "failed", "error": str(error)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="native FEM JSON configuration")
    parser.add_argument("--mesh-spacing-nm", type=float, help="override mesh_spacing_nm")
    parser.add_argument(
        "--fem-options", type=Path, help="optional JSON of FEM-only numerical parameters"
    )
    parser.add_argument("--output-dir", type=Path, help="new output directory; never overwritten")
    parser.add_argument("--mesh-bundle", type=Path, help="saved 3D loaded/reference mesh bundle")
    parser.add_argument("--volume-grid", type=Path, help="optional JSON of x_nm,y_nm,z_nm volume-sampling axes")
    parser.add_argument("--dry-run", action="store_true", help="show mapping without solving")
    args = parser.parse_args(argv)
    try:
        request = load_config(
            args.config,
            mesh_spacing_nm=args.mesh_spacing_nm,
            fem_options_path=args.fem_options,
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "fem_config": request.parameters.to_dict(),
                        "provenance": request.provenance,
                    },
                    indent=2,
                )
            )
            return 0
        result, output = run(request, output_dir=args.output_dir, mesh_bundle=args.mesh_bundle,
                             volume_grid=args.volume_grid)
        print(f"Artifact: {output}")
        return 0 if result["workflow_acceptance_pass"] else 2
    except (OSError, ValueError, NotImplementedError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
