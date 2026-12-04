"""A real lens in front of the pixel: the pupil sample, the test and the design with the lens variables."""
import json
import math

import numpy as np
import pytest
import torch

from conftest import toy_density, write_crops, write_filters
from routercam import gain, lens, pupil


def dataclasses_replace(cfg, **kw):
    import dataclasses
    return dataclasses.replace(cfg, **kw)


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


def test_field_passes_and_the_pass_rule(tmp_path):
    """field_order "cycle" takes every field point once per pass, three per step here, and beta_rule "pass" raises beta
    when a pass is not above the pass before it: with the pattern held still, after the second pass."""
    from routercam.design import DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=21, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), beta0=4.0, lr_scale=0.0, lr_a=0.0, fields_per_step=3, field_order="cycle",
                       beta_rule="pass", beta_passes=5)
    run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    pool = pupil.design_pool(cfg.pool)
    inner, outer = (set(tuple(pool[i]) for i in s) for s in pupil.strata(pool, cfg.split_deg))
    assert all(len(r["fields"]) == 3 and tuple(r["fields"][0]) in inner for r in h)
    first = [tuple(f) for r in h[:10] for f in r["fields"][1:]]
    assert len(outer) == 20 and set(first) == outer and len(first) == 20
    assert len({tuple(r["fields"][0]) for r in h[:7]}) == 7
    assert [k for k, r in enumerate(h) if "pass" in r] == [9, 19]
    assert [r["beta"] for r in h[:20]] == [4.0] * 20 and h[20]["beta"] > 4.0


def test_proportional_steps_of_the_shift_coefficients(tmp_path):
    """With scalar_rate the shift coefficients move in proportion to their gradient: next to nothing at a rate next to
    nothing, where the Adam steps of the default have their full length; the patterns are updated in both runs."""
    from routercam.design import DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    moved, theta = {}, {}
    for name, kw in (("adam", {}), ("plain", dict(scalar_rate=1e-9, momentum_reset=False))):
        cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=3, eval_stride=27, design_crops=str(crops),
                           filters=str(filt), beta0=4.0, **kw)
        run(cfg, tmp_path / name, init=init, device="cpu", log=lambda *a: None)
        z = np.load(tmp_path / name / "theta.npz")
        moved[name] = float(np.abs(z["a"] - cfg.heights()).max())
        theta[name] = float(np.abs(z["theta"] - toy_density()).max())
    assert moved["adam"] > 3e-4 and moved["plain"] < 1e-6
    assert theta["adam"] > 1e-3 and theta["plain"] > 1e-3


def test_detail_crops_of_a_design(tmp_path):
    """Crops of fine detail are scored apart: the rows of the history hold their gains over the CFA, an evaluation the
    score with their penalty, which is not above the score without it, and the best design is kept by it."""
    from routercam.design import DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    fine = write_crops(tmp_path / "e.npz", 3, 5)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=2, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), beta0=4.0, detail_crops=str(fine), detail_exposures=(640.0, 10240.0))
    best = run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    assert all(len(r["detail_db"]) == 2 and np.all(np.isfinite(r["detail_db"])) for r in h)
    last = h[-1]
    assert len(last["score_detail_db"]) == 2 and last["score_net"] <= last["score"] + 1e-9
    assert best == pytest.approx(last["score_net"])


def test_straight_through_design(tmp_path):
    """With ste a step solves the thresholded pattern and the gradient reaches the design variables through the projected
    one; with clean_um the kept pattern has no line or gap narrower than that width."""
    from routercam import pattern as PT
    from routercam.design import Design, DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=2, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), beta0=4.0, ste=True, clean_um=0.25)
    run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    D = Design(cfg, tmp_path / "check", "cpu")
    theta = torch.as_tensor(np.load(tmp_path / "run" / "theta.npz")["theta"]).requires_grad_(True)
    rho = D.pattern(theta, torch.full((2,), 0.3), D.fields[-1], 4.0)
    r = rho.detach().numpy()
    assert np.all(np.isclose(r, 0.0, atol=1e-6) | np.isclose(r, 1.0, atol=1e-6))
    (rho * torch.linspace(0, 1, rho.numel()).view(rho.shape)).sum().backward()
    assert float(theta.grad.abs().sum()) > 0
    px = cfg.period_um / cfg.grid
    assert all(max(PT.linewidth_violations(m, cfg.clean_um, px)) < 0.01 for m in np.load(tmp_path / "run" / "best_binary.npz")["mask"])


def test_search_over_random_starts(tmp_path):
    """A search runs every start for the first rung, the better half for the next, and keeps the best; the starts differ,
    and the kept patterns have no line or gap narrower than the minimum feature."""
    from routercam import pattern as PT
    from routercam.design import DesignConfig
    from routercam.search import random_start, search
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), beta0=4.0, beta_max=4.0, ste=True, clean_um=0.25, linewidth_um=0.25,
                       linewidth_weight=0.0)
    assert not np.allclose(random_start(cfg, 1), random_start(cfg, 2))
    best, score = search(cfg, tmp_path / "s", starts=4, rungs=(1, 1), keep=0.5, device="cpu", log=lambda *a: None)
    rows = json.loads((tmp_path / "s" / "search.json").read_text())
    assert [len(r["scores"]) for r in rows["starts"]].count(2) == 2 and rows["best"] == best
    assert score == max(r["scores"][-1] for r in rows["starts"] if len(r["scores"]) == 2)
    px = cfg.period_um / cfg.grid
    mask = np.load(tmp_path / "s" / best / "run" / "best_binary.npz")["mask"]
    assert all(max(PT.linewidth_violations(m, cfg.clean_um, px)) < 0.01 for m in mask)


def test_robust_design(tmp_path):
    """With robust_um a step solves the eroded, nominal and dilated patterns, an evaluation scores all three, and the best
    design is kept by their mean."""
    from routercam.design import DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=2, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), beta0=4.0, robust_um=0.05)
    best = run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    last = json.loads((tmp_path / "run" / "history.json").read_text())[-1]
    assert np.isfinite(last["J"]) and all(np.isfinite(last[k]) for k in ("score_eroded", "score_dilated", "score_robust"))
    assert last["score_robust"] == pytest.approx(np.mean([last["score_eroded"], last["score"], last["score_dilated"]]))
    assert best == pytest.approx(last["score_robust"])


def test_widening_mean_free_and_resume(tmp_path):
    """widen_steps draws the first steps near the center only, mean_free_steps keeps the mean of each layer for those
    steps (Adam moves the cells up and down about evenly), and a resumed run goes on with the saved Adam state."""
    import torch
    from routercam.design import Design, DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    init = tmp_path / "init.npz"
    np.savez(init, theta=np.full((2, 32, 32), 0.5) + 0.01 * np.random.default_rng(0).standard_normal((2, 32, 32)))
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=2, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), beta0=4.0, widen_steps=4, mean_free_steps=2)
    run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    D = Design(cfg, tmp_path / "check", "cpu")
    cra = max(f[0] for f in D.fields)
    nearest = [min(D.fields[i][0] for i in s) for s in D.strata]          # drawn when nothing of a stratum is in reach
    assert all(f[0] <= cra * (r["step"] + 1) / 4 + 1e-9 or f[0] in nearest for r in h for f in r["fields"])
    th = np.load(tmp_path / "run" / "theta.npz")["theta"]
    assert np.abs(th.mean((1, 2)) - np.load(init)["theta"].mean((1, 2))).max() < 0.02
    run(dataclasses_replace(cfg, steps=3), tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    st = torch.load(tmp_path / "run" / "optimizer.pt", weights_only=True)
    assert int(st["state"][0]["step"]) == 3


def test_widening_on_a_standing_objective(tmp_path):
    """widen_deg draws within the angle reached until the objective stands still and then widens it, with beta and the
    shift coefficients held; beta_every raises beta on a clock once it rises."""
    from routercam.design import Design, DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    init = tmp_path / "init.npz"
    np.savez(init, theta=np.full((2, 32, 32), 0.5) + 0.01 * np.random.default_rng(0).standard_normal((2, 32, 32)))
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=12, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), beta0=4.0, lr_scale=1e-9, beta_hold=1, widen_deg=30.0, widen_from_deg=0.0)
    run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    h = [r for r in json.loads((tmp_path / "run" / "history.json").read_text()) if "J" in r]
    cra = max(f[0] for f in Design(cfg, tmp_path / "check", "cpu").fields)
    assert [r["cra_limit"] for r in h[:6]] == [0.0] * 6 and h[6]["cra_limit"] == cra    # the objective stood still at step 6
    assert all(f[0] == 0.0 for r in h[:7] for f in r["fields"])
    assert len({f[0] for r in h[7:] for f in r["fields"]}) > 1
    assert len({r["beta"] for r in h}) == 1 and len({tuple(r["a"]) for r in h[:7]}) == 1
    cfg2 = dataclasses_replace(cfg, steps=5, lr_scale=None, beta_hold=0, widen_deg=0.0, beta_every=2)
    run(cfg2, tmp_path / "run2", init=init, device="cpu", log=lambda *a: None)
    b = [r["beta"] for r in json.loads((tmp_path / "run2" / "history.json").read_text()) if "J" in r]
    assert np.allclose(b, [4.0, 5.2, 5.2, 6.76, 6.76])
    cfg3 = dataclasses_replace(cfg2, steps=10, beta_every=1, beta_max=5.2, stop_at_max=2, eval_every=1)
    run(cfg3, tmp_path / "run3", init=init, device="cpu", log=lambda *a: None)
    b = [r["beta"] for r in json.loads((tmp_path / "run3" / "history.json").read_text()) if "J" in r]
    assert np.allclose(b, [4.0, 5.2, 5.2])                                   # two steps at beta_max, then it ends
