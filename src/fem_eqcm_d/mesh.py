"""Generate and validate paired periodic QCM meshes for cylinders or particles."""
from pathlib import Path
import hashlib
import json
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


def build_mesh(config, *, reference=False):
    config.validated()
    scale_m = config.mesh_spacing_nm * 1e-9
    width = config.box_width_nm / config.mesh_spacing_nm
    height = config.box_height_nm / config.mesh_spacing_nm
    radius = config.radius_nm / config.mesh_spacing_nm
    cylinder_height = config.cylinder_height_nm / config.mesh_spacing_nm
    half = width / 2
    box = Box(Pnt(-half, 0, -half), Pnt(half, height, half))
    box.faces.Min(Y).name = "qcm"
    if reference:
        liquid = box
    elif config.geometry == "hemisphere-array-qcm-3d":
        geometry, particles = read_particles(config.geometry_file)
        width_nm = config.box_width_nm
        if not np.isclose(geometry['box_xz_nm'][0], width_nm):
            raise ValueError('Geometry width differs from FEM domain width')
        clip = Box(Pnt(-half, 0, -half), Pnt(half, height, half))
        solid = None
        for cx_nm, cy_nm, cz_nm, radius_nm, footprint_nm in particles:
            cx = cx_nm / config.mesh_spacing_nm - half
            cz = cz_nm / config.mesh_spacing_nm - half
            r = radius_nm / config.mesh_spacing_nm
            footprint = footprint_nm / config.mesh_spacing_nm
            cy = cy_nm / config.mesh_spacing_nm
            x_images = [cx]
            z_images = [cz]
            if cx - footprint < -half:
                x_images.append(cx + width)
            if cx + footprint > half:
                x_images.append(cx - width)
            if cz - footprint < -half:
                z_images.append(cz + width)
            if cz + footprint > half:
                z_images.append(cz - width)
            for x_image in x_images:
                for z_image in z_images:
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
    _name_and_identify_periodic_faces(liquid)
    if config.qcm_mesh_spacing_nm is not None:
        liquid.faces["qcm"].maxh = min(1.0, config.qcm_mesh_spacing_nm / config.mesh_spacing_nm)
    mesh = Mesh(OCCGeometry(liquid).GenerateMesh(
        maxh=1.0, grading=config.mesh_grading, curvaturesafety=config.mesh_curvature_safety,
    ))  # CRITICAL: generate the volume mesh.
    mesh.Curve(config.velocity_order)  # CRITICAL: retain curved geometry at the FEM order.
    return mesh, scale_m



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
        if not required <= set(mesh.GetBoundaries()) or not mesh.ngmesh.GetIdentifications():
            raise ValueError(f"missing boundaries or periodic identifications: {role}")
        meshes[role] = mesh
    return meshes, scale_m
