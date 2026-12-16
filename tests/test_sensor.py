"""Silicon photodiodes, pixel stacks, the sensor noise, the processing chain and the image metrics."""
import dataclasses
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import TOY, toy_density, write_crops, write_filters
from routercam import constants, decoder, isp, materials as M, metrics, pupil, solver, stacks, transfer


def test_silicon_against_thin_film():
    """Normal incidence on air | SiO2 1.25 um | Si: the power into the silicon is 1 - R of the film, and the power absorbed
    down to 3 um is that times 1 - exp(-alpha 3 um)."""
    sx, sy, iv, jv = pupil.pupil_grid(0.0, 0.0, 0.3)
    c0 = int(np.argmin(np.hypot(sx, sy)))
    C = constants.load(1.0)
    ms = solver.MaterialStackSolver(sx, sy, [M.permittivity("SiO2")], M.permittivity("Si"), grid=32, orders=2, device="cpu")
    amps = ms.field([(0, 1.25)])
    T = {}
    for mode in ("column", "volume"):
        tm = transfer.TransferModel(sx, sy, iv, jv, 0.3, 0.0, ms.wavelengths_nm, 2, amps, 0.0, C["KX"], C["KY"], 0.0,
                                    photodiode=mode)
        T[mode] = np.array([float(tm.overlaps(amps, j)[1][c0].mean()) for j in range(9)])
    for j, w in enumerate(ms.wavelengths_nm):
        lam = w / 1000
        n1, n2 = M.complex_index("SiO2", lam), M.complex_index("Si", lam)
        dl = 2 * math.pi / lam * n1 * 1.25
        B, Cc = np.array([[np.cos(dl), -1j * np.sin(dl) / n1], [-1j * n1 * np.sin(dl), np.cos(dl)]]) @ np.array([1.0, n2])
        film = 1 - abs((B - Cc) / (B + Cc)) ** 2
        assert T["column"][j] == pytest.approx(film, abs=2e-3)
        assert T["volume"][j] / T["column"][j] == pytest.approx(1 - math.exp(-3.0 * M.absorption_um("Si", lam)), rel=2e-3)


def test_material_solver_matches_density_solver(toy):
    m = torch.as_tensor((toy_density() > 0.5).astype(np.float32))
    a = toy["solver"].amplitudes(m)
    ms = solver.MaterialStackSolver(toy["sx"], toy["sy"], [M.permittivity("SiO2"), M.permittivity("SiN")], M.permittivity("SiO2"),
                                    grid=TOY["grid"], orders=TOY["orders"], device="cpu")
    assert float((ms.field([(m[0], 0.25), (m[1], 0.25)]) - a).abs().max()) == 0.0


def test_surface_field_under_thick_layers(toy):
    """The surface field at the bottom of the last layer is the field below the stack, under layers of every kind of step:
    thin ones and thick ones next to each other, which spectra_rcwa solves through their S-matrices."""
    m = torch.as_tensor((toy_density() > 0.5).astype(np.float32))
    ms = solver.MaterialStackSolver(toy["sx"], toy["sy"], [M.permittivity("SiO2"), M.permittivity("SiN")], M.permittivity("Si"),
                                    grid=TOY["grid"], orders=TOY["orders"], device="cpu")
    for depths in ((0.25, 0.25), (2.0, 2.0), (0.25, 2.0), (2.0, 0.25)):
        layers = [(m[0], depths[0]), (m[1], depths[1]), (1, 0.065)]
        out, e, h, inc = ms.field_and_surface(layers, probe=2)
        assert float((e - out).abs().max()) < 1e-5 and float((ms.field(layers) - out).abs().max()) == 0.0


def _solve_after_set_num_threads():
    lab = torch.as_tensor((toy_density()[0] > 0.5).astype(np.float32))
    ms = solver.MaterialStackSolver(np.array([0.1]), np.array([0.05]), [M.permittivity("SiO2"), M.permittivity("SiN")],
                                    M.permittivity("Si"), wavelengths_nm=(540.0,), grid=32, orders=6, device="cpu")
    layers = [(lab, 0.25), (0, 0.5)]
    one = ms.field(layers)
    torch.set_num_threads(4)
    assert float((ms.field(layers) - one).abs().max() / one.abs().max()) < 1e-4


def test_solve_after_set_num_threads():
    """A stack with 13 x 13 orders, whose matrices are of 169 and 338, with four threads against one thread: torch with MKL
    on Windows is wrong in the LU of a batch of such matrices after set_num_threads (spectra_rcwa.lapack).  In a process of its own,
    because set_num_threads cannot be taken back."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, "-c", "import test_sensor; test_sensor._solve_after_set_num_threads()"], check=True, env=env)


def test_stack_maps():
    lens = stacks.microlens_maps(64, 2.0, 0.5, steps=5)
    assert len(lens) == 5 and all(float(lens[k].sum()) <= float(lens[k + 1].sum()) for k in range(4))
    f = stacks.filter_map(64, 2.0, (2, 3, 4), grid_width_um=0.1, grid_label=5)
    assert set(np.unique(f.numpy())) == {2.0, 3.0, 4.0, 5.0}
    assert float(f[16, 16]) == 2.0 and float(f[48, 48]) == 4.0 and float(f[48, 16]) == 3.0
    px = stacks.Pixel(microlens=True, filters=np.full((3, 9), 0.5), grid_width_um=0.1, dti_depth_um=2.0)
    st = stacks.build(px, grid=64, router=(np.ones((2, 64, 64)), [0.25, 0.25], [1.0, 0.8]))
    kinds = [torch.is_tensor(lab) for lab, _ in st.layers]
    assert len(st.layers) == 6 + 1 + 2 + 1 + 1 + 1 + 1 and kinds[-1] and st.probe == len(st.layers) - 2
    assert st.height == pytest.approx(0.5 + 0.1 + 0.5 + 0.6 + 0.2 + 0.065) and st.top == pytest.approx(st.height - 0.6)
    trench = st.layers[-1][0]
    assert float((trench == trench[0, 0]).float().mean()) == pytest.approx(1 - (1 - 0.1) ** 2, abs=0.03)
    assert st.materials[[i for i, m in enumerate(st.materials) if callable(m)][-1]](0.54).imag >= 0
    moved = stacks.build(px, grid=64, t=(0.2, 0.0))
    assert not torch.equal(moved.layers[0][0], stacks.build(px, grid=64).layers[0][0])
    sub = stacks.build(dataclasses.replace(px, ml_pitch_um=0.5, dti_pitch_um=0.5), grid=64)     # 2 x 2 sub-pixels per filter
    trench = sub.layers[-1][0]
    assert float((trench == trench[0, 0]).float().mean()) == pytest.approx(1 - (1 - 0.2) ** 2, abs=0.05)
    assert float((sub.layers[5][0] == 1.0).float().mean()) > 0.8                              # polymer in the lowest lens slice


def test_trenches_against_analytic_absorption():
    """Silicon with "trenches" of zero width, 1 um or 3 um deep: the absorbed share of a normally incident wave is the
    flux into the silicon times 1 - exp(-alpha 3 um), plus the part that returns with back_reflection."""
    sx, sy, iv, jv = pupil.pupil_grid(0.0, 0.0, 0.3)
    c0 = int(np.argmin(np.hypot(sx, sy)))
    C = constants.load(1.0)
    ms = solver.MaterialStackSolver(sx, sy, [M.permittivity("SiO2"), 2.1 ** 2, M.permittivity("Si")], M.permittivity("Si"),
                                    grid=32, orders=2, device="cpu")
    for depth in (1.0, 3.0):
        out, e, h, inc = ms.field_and_surface([(0, 1.25), (1, 0.065), (2, depth)], probe=1)
        for back in (0.0, 0.3):
            tm = transfer.TransferModel(sx, sy, iv, jv, 0.3, 0.0, ms.wavelengths_nm, 2, out, 0.0, C["KX"], C["KY"], 0.0,
                                        photodiode="dti", dti_depth_um=depth, back_reflection=back)
            for j, w in enumerate(ms.wavelengths_nm):
                lam = w / 1000
                mat = np.eye(2, dtype=complex)
                for n, d in ((M.complex_index("SiO2", lam), 1.25), (2.1, 0.065)):
                    dl = 2 * math.pi / lam * n * d
                    mat = mat @ np.array([[np.cos(dl), -1j * np.sin(dl) / n], [-1j * n * np.sin(dl), np.cos(dl)]])
                B, Cc = mat @ np.array([1.0, M.complex_index("Si", lam)])
                ex = math.exp(-3.0 * M.absorption_um("Si", lam))
                want = (1 - abs((B - Cc) / (B + Cc)) ** 2) * (1 - ex) * (1 + back * ex)
                assert float(tm.overlaps(out, j, (e, h, inc))[1][c0].mean()) == pytest.approx(want, abs=2e-3)


def test_evaluate_with_silicon_and_pixel_stacks(tmp_path):
    from routercam.evaluate import evaluate
    crops = write_crops(tmp_path / "c.npz", 3, 4)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    mask = (toy_density() > 0.5)
    kw = dict(fields=[(12.5, 22.5)], weights=[1.0], exposures=[40.0, 640.0], ds=0.2, orders=2, seeds=1, device="cpu",
              log=lambda *a: None)
    px = stacks.Pixel(spacer_um=1.25, dti_depth_um=2.0, back_reflection=0.2)
    cfa = stacks.Pixel(microlens=True, ml_steps=3, filters=np.loadtxt(filt, delimiter=",", skiprows=1)[:, 1:].T,
                       grid_width_um=0.12, grid_index=1.0, dti_depth_um=2.0)
    for pd in ("column", "volume", "dti"):
        res = evaluate(mask, [1.6, 1.4], (0.25, 0.25), crops, filt, photodiode=pd, cfa_model="stack", pixel=px, cfa_pixel=cfa,
                       noise="full_well=6000,prnu=0.01,adc_gain=0.5,adc_bits=12", **kw)
        assert np.all(np.isfinite(res["gain_db"])) and 0 < min(res["T"][0]) and max(res["T"][0]) < 1.0
    hybrid = dataclasses.replace(px, filters=cfa.filters, spacer_um=0.3)          # the router above the color filters
    res = evaluate(mask, [1.6, 1.4], (0.25, 0.25), crops, filt, photodiode="dti", cfa_model="stack", pixel=hybrid, **kw)
    assert np.all(np.isfinite(res["gain_db"]))


def test_noise_model():
    n = decoder.SensorNoise(read=2.0, dark_current=50.0, exposure_s=0.1, prnu=0.01, dsnu=0.5, full_well=100.0,
                            adc_gain=1.0)
    mean = torch.full((1, 4, 8, 8), 50.0, dtype=torch.float64)
    v = n.variance(mean, 2.0)
    assert float(v[0, 0, 0, 0]) == pytest.approx(55 + 4 + 0.25 + 0.25 + 1 / 12)
    q = torch.stack([n.draw(mean, 2.0, torch.Generator().manual_seed(s)) for s in range(200)])
    assert float(q.mean()) == pytest.approx(50.0, abs=0.3)
    hi = n.draw(torch.full((1, 4, 8, 8), 500.0, dtype=torch.float64), 2.0, torch.Generator().manual_seed(0))
    assert float(hi.max()) < 100.0 - 5.0 + 4 * 2.0 + 4 * 0.5 + 1


def test_isp_basics():
    c = torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64)
    q = torch.stack([torch.full((8, 8), float(c[k]), dtype=torch.float64) for k in (0, 1, 1, 2)])[None]
    rgb = isp.demosaic(isp.mosaic(q))
    assert torch.allclose(rgb, c.expand_as(rgb))
    rng = np.random.default_rng(0)
    A, Mt = rng.random((24, 3)), rng.random((3, 3))
    assert np.allclose(isp.fit_ccm(A, A @ Mt.T), Mt)
    Mw = isp.fit_ccm(A, A @ Mt.T + 0.01 * rng.standard_normal((24, 3)), white=[1.0, 1.0, 1.0])
    assert np.allclose(Mw @ np.ones(3), 1.0)


def test_slanted_edge_of_a_pixel_aperture():
    """An edge sampled by ideal square pixels has the SFR |sinc(f)|: MTF50 near 0.60 cycles per pixel."""
    s = (np.arange(64 * 16) + 0.5) / 16
    x, y = np.meshgrid(s, s, indexing="ij")
    img = (x > 32 + math.tan(math.radians(5)) * (y - 32)).astype(float).reshape(64, 16, 64, 16).mean((1, 3))
    f, m, mtf50 = metrics.slanted_edge(img)
    assert mtf50 == pytest.approx(0.603, abs=0.04)


def test_camera_metrics(toy, tmp_path):
    """Chart accuracy, YSNR, SNR10 and the edge SFR of the small stack, with the paper's noise and with a full noise model."""
    filt = np.loadtxt(write_filters(tmp_path / "f.csv"), delimiter=",", skiprows=1)[:, 1:].T
    Hc, H0c = toy["tm"].cfa(toy["empty"], filt)
    Hv, H0v = decoder.decoder_form(Hc, H0c, toy["const"]["QE"])
    rng = np.random.default_rng(1)
    chart = np.clip(0.05 + 0.85 * rng.random((24, 9)), 0, 1)
    chart[18:] = np.linspace(0.9, 0.03, 6)[:, None]
    for noise in (None, decoder.SensorNoise(dark_current=600.0, exposure_s=1 / 30, prnu=0.01, dsnu=1.0, full_well=6000.0,
                                                    adc_gain=0.5, adc_bits=14)):
        cam = metrics.Camera(toy["const"], Hv, H0v, noise=noise).calibrate(chart)
        acc, pix = cam.chart_de(chart, 2000.0, seeds=1)
        s = cam.ysnr([100.0, 400.0])
        assert np.isfinite([acc, pix]).all() and acc < pix and s[1] > s[0]
        assert 1.0 < cam.snr10() < 5000.0
    f, m, mtf50 = cam.edge_sfr()
    assert 0.05 < mtf50 < 1.0


def test_design_on_a_silicon_pixel(tmp_path):
    """Two design steps of a router above color filters on silicon, against the CFA pixel solved the same way, with the
    noise of a sensor; the gradient reaches the densities through the fixed layers below the router."""
    import json
    from routercam.design import DesignConfig, run
    crops = write_crops(tmp_path / "d.npz", 6, 3)
    filt = write_filters(tmp_path / "f.csv", 0.85)
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.2, steps=2, eval_stride=27, design_crops=str(crops),
                       filters=str(filt), photodiode="column", cfa_model="stack",
                       pixel=dict(spacer_um=0.4, filters=str(filt), cf_um=0.5), cfa_pixel=dict(ml_steps=3),
                       noise=dict(full_well=6000.0, dark_current=30.0, exposure_s=0.03, prnu=0.01, adc_gain=0.5, adc_bits=12))
    init = tmp_path / "init.npz"
    np.savez(init, theta=toy_density())
    run(cfg, tmp_path / "run", init=init, device="cpu", log=lambda *a: None)
    h = json.loads((tmp_path / "run" / "history.json").read_text())
    assert [r.get("skipped", False) for r in h] == [False, False] and all(np.isfinite(r["J"]) for r in h)
    z = np.load(tmp_path / "run" / "theta.npz")
    assert np.abs(z["theta"] - toy_density()).max() > 1e-4
