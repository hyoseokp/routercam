"""Checks of single pieces against published values and exact properties."""
import json
import math

import numpy as np
import pytest
import torch

from conftest import WL, toy_density, write_crops, write_filters
from routercam import constants, decoder, gain, materials, objective, pattern, pupil


def test_materials():
    assert materials.index("SiN", 0.42) == pytest.approx(2.0906, abs=1e-4)
    assert materials.index("SiN", 0.67) == pytest.approx(2.0351, abs=1e-4)
    assert materials.index("SiO2", 0.42) == pytest.approx(1.4681, abs=1e-4)
    assert materials.index("SiO2", 0.635) == pytest.approx(0.5 * (1.4571 + 1.4568), abs=1e-6)
    assert materials.index("air", 0.5) == 1.0


def test_pupil_counts():
    """Plane waves of the pupil: 45 at the center and 31 and 27 at a 25 deg corner on the design grid (0.08), and 177, 177,
    159, 147, 125 at the five rings of the test (0.04)."""
    diag = math.degrees(math.atan2(3, 4))
    assert [len(pupil.pupil_grid(c, a, 0.08)[0]) for c, a in ((0, 0), (25, 0), (25, diag))] == [45, 31, 27]
    assert [len(pupil.pupil_grid(c, a, 0.04)[0]) for c, a in zip(gain.RING_CRA, gain.RING_AZ)] == [177, 177, 159, 147, 125]
    pool = pupil.design_pool()
    assert len(pool) == 27 and pool[0] == (0.0, 0.0)
    assert all(33 <= len(pupil.pupil_grid(c, a, 0.08)[0]) <= 45 for c, a in pool)
    sx, sy, _, _ = pupil.pupil_grid(12.5, 22.5, 0.04)
    assert pupil.pupil_weights(sx, sy, 12.5).sum() == pytest.approx(math.cos(math.radians(12.5)) ** 4)


def test_shift_direction():
    """The shift moves a layer toward the optical axis: along -x at azimuth 0, by a tan(theta_0)."""
    tx, ty = pupil.shift_tangent(25.0, 0.0)
    assert ty == pytest.approx(0.0, abs=1e-15)
    assert tx == pytest.approx(math.tan(math.asin(math.sin(math.radians(25.0)) / 1.46)))
    px = 2.0 / 32
    m = torch.zeros(1, 32, 32)
    m[0, 10, 4] = 1.0
    out = pattern.shift_rounded(m, [3 * px / tx], (tx, ty), px)
    assert out[0, 7, 4] == 1.0
    sh = pattern.shift_continuous(torch.as_tensor(toy_density()[:1]), torch.tensor([3 * px / tx]), (tx, ty), px)
    assert torch.allclose(sh[0], torch.roll(torch.as_tensor(toy_density()[0]), -3, 0), atol=1e-5)


def test_symmetry():
    """Each pixel mirror-symmetric about its center, G1 the diagonal mirror image of G2, and the operation idempotent."""
    f = pattern.symmetrize(torch.rand(1, 64, 64, generator=torch.Generator().manual_seed(0)))[0]
    mi = (32 - torch.arange(64)) % 64
    assert torch.allclose(f, f[mi, :]) and torch.allclose(f, f[:, mi])
    assert torch.allclose(f[1:32, 33:], f[33:, 1:32].T)
    assert torch.allclose(pattern.symmetrize(f[None])[0], f)


def test_ciede2000():
    """Pairs of the test data of Sharma, Wu and Dalal, Color Res. Appl. 30, 21 (2005)."""
    pairs = [((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425), ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
             ((50, 0, 0), (50, -1, 2), 2.3669), ((50, 2.5, 0), (73, 25, -18), 27.1492), ((50, 2.5, 0), (61, -5, 29), 22.8977),
             ((50, 2.5, 0), (56, -27, -3), 31.9030), ((50, 2.5, 0), (50, 3.1736, 0.5854), 1.0000),
             ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644)]
    l1 = torch.tensor([p[0] for p in pairs], dtype=torch.float64)
    l2 = torch.tensor([p[1] for p in pairs], dtype=torch.float64)
    assert np.allclose(decoder.de00(l1, l2).numpy(), [p[2] for p in pairs], atol=1e-4)
    w = torch.tensor([0.95, 1.0, 1.09], dtype=torch.float64)
    assert np.allclose(decoder.lab(w, w).numpy(), [100, 0, 0], atol=1e-9)


def test_constants():
    c = constants.load(1.0)
    assert c["QE"][0] == pytest.approx(0.90, abs=0.005) and c["QE"][-1] == pytest.approx(0.46, abs=0.005)
    assert float(c["ALPHA"]) == pytest.approx(2.33, abs=0.005)
    assert c["KX"].shape == (1024, 16) and np.allclose(np.asarray(c["wl"], float), WL)


def test_merit():
    d = np.array([1.0, -0.5, 2.0])
    assert objective.merit(d, None)[0] == pytest.approx(d.mean())
    v, g = objective.merit(d)
    eps = 1e-6
    e = np.eye(3)
    num = [(objective.merit(d + eps * e[i])[0] - objective.merit(d - eps * e[i])[0]) / (2 * eps) for i in range(3)]
    assert np.allclose(g, num, atol=1e-6)
    assert v < d.mean()
    # without the mean only what lies under the floor counts: nothing far above it, and the slope k0 / n far below
    p, gp = objective.merit(np.array([8.0, -8.0]), gain=0.0)
    assert p == pytest.approx(-3.0 * 8.0 / 2, abs=1e-6) and gp == pytest.approx([0.0, 1.5], abs=1e-6)


def test_exposure_gain():
    phi = np.array(gain.CFA_EXPOSURES)
    curve = 20.0 / (1 + np.log(phi))
    g, b = gain.exposure_gain(np.interp(np.log(gain.EXPOSURES), np.log(phi), curve), phi, curve)
    assert np.allclose(g, 1.0) and not b.any()
    g, b = gain.exposure_gain([curve[-1] * 0.9], phi, curve, [100.0])
    assert b[0] == 1 and g[0] == pytest.approx(phi[-1] / 100.0)


def test_design_and_test_run(tmp_path):
    """Two design steps and the test of the result on the small stack, end to end, and the resume of the run."""
    from routercam.design import DesignConfig, run
    from routercam.evaluate import evaluate
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=2, eval_stride=27, design_crops=str(crops),
                       filters=str(filt))
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    assert [r["step"] for r in h] == [0, 1] and all(np.isfinite(r["J"]) for r in h) and "score" in h[-1]
    run(DesignConfig(**{**cfg.__dict__, "steps": 3}), tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    assert [r["step"] for r in json.loads((tmp_path / "run" / "history.json").read_text())] == [0, 1, 2]
    z = np.load(tmp_path / "run" / "best_binary.npz")
    res = evaluate(z["mask"], z["a"], (0.25, 0.25), crops, filt, fields=[(12.5, 22.5)], weights=[1.0], exposures=[40.0, 640.0],
                   ds=0.2, orders=2, seeds=1, filters_on_router=True, device="cpu", log=lambda *a: None)
    assert np.all(np.isfinite(res["gain_db"])) and len(res["router_filter"][0][0]) == 6


def test_open_close_for_a_minimum_feature():
    """Cleaning a binary pattern for a minimum feature: a line and a gap narrower than the disk go, a wide bar stays, and
    what is left passes the linewidth check of that width."""
    m = torch.zeros(1, 64, 64, dtype=torch.bool)
    m[0, 5:41, 4:7] = True                                  # a line 3 cells wide
    m[0, 5:41, 20:45] = True                                # a bar 25 cells wide, cut by a gap 2 cells wide
    m[0, 5:41, 32:34] = False
    out = pattern.open_close(m, 9)
    assert not out[0, 20, 5] and out[0, 20, 32] and out[0, 20, 25]
    lines, gaps = pattern.linewidth_violations(out[0].numpy(), 9.0, 1.0)
    assert lines < 0.005 and gaps < 0.005


def test_edge_thresholds_move_an_edge():
    """The eroded and dilated thresholds of robust_um move the edges of a filtered bar by that much: the bar thresholded at
    them is narrower and wider by twice robust_um, to a grid cell."""
    from routercam.design import DesignConfig, density_filter, edge_thresholds
    cfg = DesignConfig(grid=128, period_um=1.28, linewidth_um=0.1, robust_um=0.02)
    e, n, d = edge_thresholds(cfg)
    assert n == 0.5 and e > 0.5 and d == pytest.approx(1 - e)
    bar = torch.zeros(128, 128, dtype=torch.float64)
    bar[40:80] = 1.0                                        # 40 cells = 0.4 um
    f = density_filter(cfg, bar)[:, 0]
    width = {eta: int((f > eta).sum()) for eta in (e, n, d)}
    assert width[n] == 40 and abs(width[e] - 36) <= 1 and abs(width[d] - 44) <= 1
