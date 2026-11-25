"""Generate paired loaded/reference QCM meshes, without solving."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from fem_eqcm_d.config import load_config
from fem_eqcm_d.mesh import generate_bundle
from fem_eqcm_d.config import SimulationConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--fem-options", type=Path)
    parser.add_argument("--mesh-spacing-nm", type=float)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        request = load_config(args.config, fem_options_path=args.fem_options,
                              mesh_spacing_nm=args.mesh_spacing_nm)
        if not isinstance(request.parameters, SimulationConfig):
            raise ValueError("mesh endpoint currently supports CylinderQCM3D")
        from ngsolve import SetNumThreads
        SetNumThreads(request.parameters.solver_threads)
        output = generate_bundle(request.parameters, args.output_dir)
        from fem_eqcm_d.provenance import write_json
        write_json(output / "configuration.json", request.provenance)
        print(f"Mesh bundle: {output}")
        return 0
    except (ValueError, OSError, NotImplementedError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
