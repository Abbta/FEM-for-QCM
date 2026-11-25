"""Read and validate periodic hemispherical and spherical-cap particles in nm."""

import json
import math
from pathlib import Path


def read_particles(path):
    geometry = json.loads(Path(path).read_text(encoding="utf-8"))
    cap = geometry.get("schema") == "periodic-spherical-cap-array-v1"
    if geometry.get("units") != "nm" or (
        not cap and geometry.get("schema") != "periodic-hemisphere-array-v1"
    ):
        raise ValueError("Unsupported particle geometry schema or units")
    width, depth = map(float, geometry["box_xz_nm"])
    if not math.isfinite(width) or width <= 0 or not math.isclose(width, depth):
        raise ValueError("Particle geometry needs a positive square periodic domain")
    unique = {}
    for index, particle in enumerate(geometry["particles"]):
        identity = particle.get("particle_id", index)
        if identity in unique:
            continue
        cx, cy, cz = map(float, particle["sphere_center_nm" if cap else "center_nm"])
        radius = float(particle["sphere_radius_nm" if cap else "radius_nm"])
        if not cap:
            cy = 0.0
        height = cy + radius
        if (
            not all(map(math.isfinite, (cx, cy, cz, radius)))
            or radius <= 0
            or cy > 0
            or height <= 0
        ):
            raise ValueError("Invalid attached sphere/cap dimensions")
        footprint = math.sqrt(radius**2 - cy**2)
        if cap and (
            not math.isclose(footprint, particle["footprint_radius_nm"], rel_tol=1e-8)
            or not math.isclose(height, particle["cap_height_nm"], rel_tol=1e-8)
        ):
            raise ValueError("Inconsistent cap footprint or height")
        unique[identity] = (cx % width, cy, cz % width, radius, footprint)
    if not unique:
        raise ValueError("Particle geometry contains no particles")
    return geometry, tuple(unique.values())
