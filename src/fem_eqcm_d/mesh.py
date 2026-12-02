"""Generate and validate paired periodic QCM meshes for cylinders or particles."""
from pathlib import Path
import hashlib
import json
import math
import os
import sys

import numpy as np
from netgen.occ import Box, Cylinder, OCCGeometry, Pnt, Sphere, X, Y, Z
from ngsolve import Mesh
from .particle_caps import read_particles

GEOMETRY_KEYS = ("geometry", "radius_nm", "cylinder_height_nm", "box_width_nm", "box_height_nm")

def _name_and_identify_periodic_faces(shape):
    shape.faces.Min(X).name = "xminus"
    shape.faces.Max(X).name = "xplus"
    shape.faces.Min(Z).name = "zminus"
    shape.faces.Max(Z).name = "zplus"
    shape.faces.Max(Y).name = "top"
    for face in shape.faces:
        if not face.name:
            raise ValueError("unlabelled FEM surface")
    # OCC infers the translations. Explicit transforms are unreliable after Boolean cuts.
    shape.faces.Max(X).Identify(shape.faces.Min(X), "periodic_x")
    shape.faces.Max(Z).Identify(shape.faces.Min(Z), "periodic_z")
    return shape


def _periodic_images(centre, footprint, period):
    half = period / 2
    first = math.floor((-half - footprint - centre) / period) + 1
    last = math.ceil((half + footprint - centre) / period) - 1
    return (centre + index * period for index in range(first, last + 1))


def _build_liquid_shape(config, *, reference=False):
    config.validated()
    width = config.box_width_nm / config.mesh_spacing_nm
    depth = config.lateral_depth_nm / config.mesh_spacing_nm
    height = config.box_height_nm / config.mesh_spacing_nm
    radius = config.radius_nm / config.mesh_spacing_nm
    cylinder_height = config.cylinder_height_nm / config.mesh_spacing_nm
    lower = Pnt(-width / 2, 0, -depth / 2)
    upper = Pnt(width / 2, height, depth / 2)
    box = Box(lower, upper)
    box.faces.Min(Y).name = "qcm"
    if reference:
        liquid = box
    elif config.geometry == "hemisphere-array-qcm-3d":
        geometry, particles = read_particles(config.geometry_file)
        if not np.allclose(
            geometry["box_xz_nm"], [config.box_width_nm, config.lateral_depth_nm],
            rtol=1e-9, atol=0,
        ):
            raise ValueError("Particle geometry x/z periods differ from the FEM domain")
        clip = Box(lower, upper)
        solid = None
        for cx_nm, cy_nm, cz_nm, radius_nm, footprint_nm in particles:
            cx = cx_nm / config.mesh_spacing_nm - width / 2
            cz = cz_nm / config.mesh_spacing_nm - depth / 2
            r = radius_nm / config.mesh_spacing_nm
            footprint = footprint_nm / config.mesh_spacing_nm
            cy = cy_nm / config.mesh_spacing_nm
            for x_image in _periodic_images(cx, footprint, width):
                for z_image in _periodic_images(cz, footprint, depth):
                    if math.hypot(
                        max(abs(x_image) - width / 2, 0),
                        max(abs(z_image) - depth / 2, 0),
                    ) >= footprint:
                        continue
                    hemisphere = Sphere(Pnt(x_image, cy, z_image), r) * clip
                    solid = hemisphere if solid is None else solid + hemisphere
        if solid is None:
            raise ValueError("hemisphere geometry contains no particles")
        solid.faces.name = "cylinder"
        liquid = box - solid
        if config.cylinder_mesh_spacing_nm is not None:
            liquid.faces["cylinder"].maxh = min(
                1.0, config.cylinder_mesh_spacing_nm / config.mesh_spacing_nm
            )
    else:
        cylinder = Cylinder(Pnt(0, 0, 0), Y, radius, cylinder_height)
        cylinder.faces.name = "cylinder"
        liquid = box - cylinder
        if config.cylinder_mesh_spacing_nm is not None:
            liquid.faces["cylinder"].maxh = min(
                1.0, config.cylinder_mesh_spacing_nm / config.mesh_spacing_nm
            )
    return liquid


def build_mesh(config, *, reference=False):
    liquid = _build_liquid_shape(config, reference=reference)
    _name_and_identify_periodic_faces(liquid)
    if config.qcm_mesh_spacing_nm is not None:
        liquid.faces["qcm"].maxh = min(1.0, config.qcm_mesh_spacing_nm / config.mesh_spacing_nm)
    mesh = Mesh(OCCGeometry(liquid).GenerateMesh(
        maxh=1.0, grading=config.mesh_grading, curvaturesafety=config.mesh_curvature_safety,
    ))  # CRITICAL: generate the volume mesh.
    mesh.Curve(config.velocity_order)  # CRITICAL: retain curved geometry at the FEM order.
    return mesh, config.mesh_spacing_nm * 1e-9



def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()






def generate_bundle(config, output_dir):
    """Create both meshes; never solve or overwrite an existing bundle."""
    from .provenance import environment_record, hash_files, write_json
    config.validated()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"format_version": 1, "geometry": {key: getattr(config, key) for key in GEOMETRY_KEYS},
                "coordinate_scale_m": config.mesh_spacing_nm * 1e-9,
                "curve_order": config.velocity_order, "meshing_parameters": {
                    key: getattr(config, key) for key in ("mesh_spacing_nm",
                    "cylinder_mesh_spacing_nm", "qcm_mesh_spacing_nm",
                    "mesh_grading", "mesh_curvature_safety")},
                "meshes": {}}
    manifest["geometry"]["box_depth_nm"] = config.lateral_depth_nm
    if config.geometry == "hemisphere-array-qcm-3d":
        manifest["particle_geometry_sha256"] = _digest(config.geometry_file)
    for role in ("loaded", "reference"):
        mesh, scale_m = build_mesh(config, reference=role == "reference")
        filename = role + ".vol"
        mesh.ngmesh.Save(str(output / filename))
        manifest["meshes"][role] = {"file": filename, "sha256": _digest(output / filename),
                                   "elements": mesh.ne, "boundaries": list(mesh.GetBoundaries())}
    write_json(output / "mesh-manifest.json", manifest)
    project = Path(__file__).resolve().parents[2]
    environment = environment_record(project)
    environment["random_seed"] = "NR; no Netgen seed control applied"
    environment["compute_job_id"] = os.environ.get("SLURM_JOB_ID", "local_process")
    environment["command"] = [sys.executable, *sys.argv]
    write_json(output / "environment.json", environment)
    _, hashes = hash_files([project / "generate_mesh.py", Path(__file__),
                           project / "src/fem_eqcm_d/particle_caps.py",
                           project / "src/fem_eqcm_d/config.py"], project.parent)
    write_json(output / "source-hashes.json", hashes)
    return output


def load_bundle(path, config):
    """Validate units, geometry, curved order and checksums before loading."""
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "mesh-manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["format_version"] != 1:
        raise ValueError("unsupported mesh bundle version")
    for key in GEOMETRY_KEYS:
        if manifest["geometry"][key] != getattr(config, key):
            raise ValueError(f"mesh geometry mismatch: {key}")
    geometry = manifest["geometry"]
    if geometry.get("box_depth_nm", geometry["box_width_nm"]) != config.lateral_depth_nm:
        raise ValueError("mesh geometry mismatch: box_depth_nm")
    if config.geometry == "hemisphere-array-qcm-3d":
        if manifest.get("particle_geometry_sha256") != _digest(config.geometry_file):
            raise ValueError("mesh geometry-file checksum mismatch")
    if manifest["curve_order"] < config.velocity_order:
        raise ValueError("mesh curve order is below velocity order; regenerate the bundle")
    scale_m = manifest["coordinate_scale_m"]
    if not np.isfinite(scale_m) or scale_m <= 0:
        raise ValueError("invalid mesh coordinate scale")
    meshes = {}
    for role in ("loaded", "reference"):
        entry = manifest["meshes"][role]
        filename = (path.parent / entry["file"]).resolve()
        if filename.parent != path.parent:
            raise ValueError("mesh file must be inside the bundle")
        if _digest(filename) != entry["sha256"]:
            raise ValueError(f"mesh checksum mismatch: {role}")
        mesh = Mesh(str(filename))
        required = {"qcm", "top", "xminus", "xplus", "zminus", "zplus"}
        if role == "loaded":
            required.add("cylinder")
        boundaries = set(mesh.GetBoundaries())
        if role == "loaded" and config.geometry == "hemisphere-array-qcm-3d" and "qcm" not in boundaries:
            # A fully covered plate has no exposed QCM face. Recheck the CAD only.
            liquid = _build_liquid_shape(config.with_updates(mesh_spacing_nm=scale_m * 1e9))
            if not any(face.name == "qcm" for face in liquid.faces):
                required.remove("qcm")
        if not required <= boundaries or not mesh.ngmesh.GetIdentifications():
            raise ValueError(f"missing boundaries or periodic identifications: {role}")
        meshes[role] = mesh
    return meshes, scale_m
