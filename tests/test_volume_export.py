"""Bounded analytic-field check for the optional full-volume exporter."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from netgen.csg import CSGeometry, OrthoBrick, Pnt
from ngsolve import Mesh, VectorH1, H1, FESpace, GridFunction, CoefficientFunction, x, y, z

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fem_eqcm_d.config import SimulationConfig
from fem_eqcm_d.results import _sample_volume


class VolumeExportTest(unittest.TestCase):
    def test_units_axes_mask_and_complex_components(self):
        geometry = CSGeometry()
        geometry.Add(OrthoBrick(Pnt(-1, 0, -1), Pnt(1, 1, 1)))
        mesh = Mesh(geometry.GenerateMesh(maxh=2))
        space = FESpace([VectorH1(mesh, order=1, complex=True), H1(mesh, order=1, complex=True)])
        solution = GridFunction(space)
        solution.components[0].Set(CoefficientFunction((1+x+1j*z, 2*y-1j*x, z+1j*y)))
        solution.components[1].Set(3+x+1j*y)
        record = {"config": SimulationConfig(radius_nm=.1, cylinder_height_nm=.1,
                    box_width_nm=2, box_height_nm=1), "loaded": {"mesh": mesh,
                    "solution": solution, "coordinate_scale_m": 1e-9},
                  "reference": {"solution": solution}}
        axes = {"x_nm": [-.8, 0, .8], "y_nm": [0, .5, .9], "z_nm": [-.8, 0, .8]}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            grid = output / "grid.json"
            grid.write_text(json.dumps(axes))
            result = _sample_volume(record, grid, output)
            self.assertTrue(result["complete"])
            with np.load(output / "volume-fields.npz") as data:
                xx, yy, zz = np.meshgrid(*axes.values(), indexing="ij")
                expected = np.stack((1+xx+1j*zz, 2*yy-1j*xx, zz+1j*yy), axis=-1)
                valid = data["fluid_mask"]
                np.testing.assert_allclose(data["velocity_over_u0"][valid], expected[valid], atol=1e-12)
                np.testing.assert_allclose(data["pressure_per_u0_pa_s_per_m"][valid],
                                           ((3+xx+1j*yy)/1e-9)[valid], rtol=1e-12)
                self.assertFalse(valid[1, 0, 1])
            self.assertTrue((output / "loaded-solution.sol").is_file())
            self.assertTrue((output / "reference-solution.sol").is_file())


if __name__ == "__main__":
    unittest.main()
