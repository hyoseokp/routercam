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
    left = lens.Lens.from_json(tmp_path / "run" / "lens.json")
    assert h[-1]["lens"]["curvature"] == [s.curvature for s in left.surfaces]      # the row of a step holds its lens
    assert abs(h[-1]["lens"]["efl"] - left.paraxial()["efl"]) < 1e-9 and abs(h[0]["lens"]["fno"] - 4.0) < 0.01
    before = [s["curvature"] for s in json.loads(path.read_text())["surfaces"]]
    after = [s["curvature"] for s in json.loads((tmp_path / "run" / "lens.json").read_text())["surfaces"]]
    assert 0 < max(abs(x - y) for x, y in zip(before, after)) < 1e-2
    assert torch.isfinite(torch.as_tensor(after)).all()


def test_design_with_the_focus_height(tmp_path):
    """Two design steps that move the height of the lens focus with the router and draw a focus error at every step."""
    from routercam.design import DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=2, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), focus_lr=0.05, focus_range_um=1.0)
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    assert [r.get("skipped", False) for r in h] == [False, False] and all(math.isfinite(r["J"]) for r in h)
    assert h[0]["focus_um"] != 0.5 and abs(h[-1]["focus_um"] - 0.5) < 0.2
    z = np.load(tmp_path / "run" / "theta.npz")
    assert abs(0.5 + float(z["focus"]) - h[-1]["focus_um"]) < 1e-12 and "focus" in np.load(tmp_path / "run" / "best_binary.npz").files


def test_gap_under_the_router_of_a_design():
    """The layers that a design solves under its router keep the gap between the router and the filters, and the shift
    coefficients can start from the walk-off of the chief ray through the indices of these layers."""
    from routercam import filters as FL
    from routercam import stacks
    px = stacks.Pixel(filters=FL.synthetic(), cf_um=0.64, gap_um=0.75, spacer_um=0.1, grid_width_um=0.11, grid_index=1.2)
    apart = stacks.build(px, 32, 1.28, None, (0.0, 0.0), True, under_router=True)
    alone = stacks.build(px, 32, 1.28, None, (0.0, 0.0), True)
    assert apart.kinds == ["spacer", "filters", "spacer", "arc"] and alone.kinds == ["filters", "spacer", "arc"]
    assert apart.layers[0][1] == 0.75 and abs(apart.height - alone.height - 0.75) < 1e-12
    mask = torch.zeros(1, 32, 32)
    whole = stacks.build(px, 32, 1.28, (mask, (0.5,), [1.0]), (0.0, 0.0), True)
    assert whole.kinds == ["router"] + apart.kinds and [d for _, d in whole.layers[1:]] == [d for _, d in apart.layers]


def test_focus_of_the_optics():
    """A lens focused on a near plane: the plane waves, their weights and the chief ray are those of that focus, and
    the layers keep the chief ray of the focus that they were laid out for."""
    wl, point, half = (450.0, 540.0, 635.0), (20.0, 30.0), 1.8
    far = pupil.LensOptics(lens.example_triplet(), half).sample(point, 0.03, wl)
    near = pupil.LensOptics(lens.example_triplet(), half, focus_mm=100.0, layout_focus_mm=math.inf).sample(point, 0.03, wl)
    both = pupil.LensOptics(lens.example_triplet(), half, focus_mm=100.0).sample(point, 0.03, wl)
    assert far.shift_cra == far.cra and abs(near.shift_cra - far.cra) < 1e-6 and both.shift_cra == both.cra == near.cra
    assert 0.3 < far.cra - near.cra < 1.5 and 0.85 < near.weights.sum() / far.weights.sum() < 0.95
    assert np.abs(np.hypot(near.sx, near.sy)).max() < np.abs(np.hypot(far.sx, far.sy)).max()
    try:
        pupil.LensOptics(lens.ideal_lens(5.0, 2.0), half, focus_mm=100.0)
        assert False
    except ValueError:
        pass


def test_beta_held_at_the_start(tmp_path):
    """beta rises at the twelfth step by default; with beta_hold it stays until the objective has stood still."""
    from routercam.design import DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    beta = {}
    for hold in (0, 100, 2):
        cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=13, eval_stride=27, design_crops=str(crops),
                           filters=str(filt), beta0=4.0, lr_scale=0.0, lr_a=0.0, beta_hold=hold)
        run(cfg, tmp_path / f"run{hold}", init=init, device="cpu", log=lambda *a: None)
        beta[hold] = [r["beta"] for r in json.loads((tmp_path / f"run{hold}" / "history.json").read_text())]
    assert beta[0][:12] == [4.0] * 12 and beta[0][12] > 4.0
    assert beta[100] == [4.0] * 13
    assert beta[2][5] == 4.0 and beta[2][-1] > 4.0 and beta[2].count(4.0) < 12
