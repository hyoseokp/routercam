"""A real lens in front of the pixel: the pupil sample, the test and the design with the lens variables."""
import json
import math

import numpy as np
import torch

from conftest import toy_density, write_crops, write_filters
from routercam import gain, lens, pupil


def test_ideal_lens_gives_the_ideal_pupil():
    """A perfect lens with its stop one focal length from the sensor has the plane waves of pupil.pupil_grid, no phase, and
    weights that sum to the relative illumination cos^4 of the chief-ray angle (within the area of a grid cell)."""
    optics = pupil.LensOptics(lens.ideal_lens(4.0, 1.0 / 0.6), 4.0 * math.tan(math.radians(25.0)))
    for point in zip(gain.RING_CRA, gain.RING_AZ):
        ps = optics.sample(point, 0.04, (450.0, 540.0, 635.0))
        sx, sy, iv, jv = pupil.pupil_grid(point[0], point[1], 0.04)
        assert abs(ps.cra - point[0]) < 1e-9 and len(ps.sx) == len(sx)
        assert np.abs(ps.sx - sx).max() < 1e-12 and np.abs(ps.sy - sy).max() < 1e-12
        assert np.array_equal(ps.iv - ps.iv.min(), iv - iv.min()) and np.array_equal(ps.jv - ps.jv.min(), jv - jv.min())
        assert float(ps.phase.abs().max()) == 0.0
        assert abs(ps.weights.sum() / math.cos(math.radians(point[0])) ** 4 - 1.0) < 0.04


def test_test_and_design_behind_a_doublet(tmp_path):
    """The small stack behind the example doublet: the test runs with the aberrations of the lens, and two design steps
    with lens_lr > 0 move the curvatures of the lens together with the router."""
    from routercam.design import DesignConfig, run
    from routercam.evaluate import evaluate
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    dbl = lens.example_doublet()
    par = dbl.paraxial()
    path = tmp_path / "lens.json"
    dbl.to_json(path)
    half = 0.05 * par["efl"]
    optics = pupil.LensOptics(lens.Lens.from_json(path), half, cra_corner=25.0)
    ds = 0.25 / par["fno"]                                    # about two grid cells across the pupil radius
    ps = optics.sample((20.0, 30.0), ds, (450.0, 540.0, 635.0))
    assert len(ps.sx) >= 9 and float(ps.phase.abs().max()) > 0.0 and 0.5 < ps.weights.sum() < 1.2
    mask = toy_density() > 0.5
    res = evaluate(mask, [1.6, 1.4], (0.25, 0.25), crops, filt, fields=[(20.0, 30.0)], weights=[1.0], exposures=[160.0], ds=ds,
                   orders=2, seeds=1, device="cpu", optics=optics, log=lambda *a: None)
    assert np.isfinite(res["gain_db"]).all() and abs(res["cra"][0]) < 20.0
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=ds, steps=2, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), lens=str(path), half_diagonal_mm=half, lens_lr=1e-4)
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    assert [r.get("skipped", False) for r in h] == [False, False]
    before = [s["curvature"] for s in json.loads(path.read_text())["surfaces"]]
    after = [s["curvature"] for s in json.loads((tmp_path / "run" / "lens.json").read_text())["surfaces"]]
    assert 0 < max(abs(x - y) for x, y in zip(before, after)) < 1e-2
    assert torch.isfinite(torch.as_tensor(after)).all()
