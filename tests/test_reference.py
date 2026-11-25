"""The package against reference values from the code that produced the results of the paper, on the small stack of conftest
(two layers of 0.25 um, 5 x 5 orders, 32 x 32 grid, nine plane waves at (10 deg, 30 deg), nine wavelengths)."""
import numpy as np
import torch

from conftest import toy_density, write_crops, write_filters
from routercam import decoder, objective, pattern, pupil


def cplx(pair):
    return np.asarray(pair[0]) + 1j * np.asarray(pair[1])


def test_solver(toy, ref):
    r = ref["solver"]
    amps = toy["amps"]
    assert list(amps.shape) == r["shape"]
    p = (amps.abs() ** 2).sum(1).double().numpy()
    assert np.abs(p - np.array(r["power"])).max() < 1e-5
    a = amps.reshape(-1).numpy()[r["sample_index"]]
    assert np.abs(a - cplx(r["sample"])).max() < 1e-5
    e = (toy["empty"].abs() ** 2).sum(1).double().numpy()
    assert np.abs(e - np.array(r["empty_power"])).max() < 1e-5


def test_solver_gradient(toy, ref):
    r = ref["solver"]
    rng = np.random.default_rng(r["weight_seed"])
    w = torch.as_tensor(rng.standard_normal(r["shape"]), dtype=torch.float32)
    _, g, _ = toy["solver"].value_and_grad(torch.as_tensor(toy_density()), lambda a: (w * a.abs() ** 2).sum())
    g = g.double()
    dirs = torch.as_tensor(rng.standard_normal((4,) + tuple(g.shape)))
    assert abs(float(g.norm()) / r["grad_norm"] - 1) < 1e-4
    for d, ref_p in zip(dirs, r["grad_proj"]):
        assert abs(float((d * g).sum()) - ref_p) < 1e-4 * r["grad_norm"] * float(d.norm())


def test_transfer(toy, ref, tmp_path):
    r = ref["transfer"]
    H, H0, T = toy["tm"](toy["amps"])
    assert np.abs(H0.numpy() - cplx(r["H0"]).reshape(4, 9)).max() < 1e-5
    assert np.abs(T.numpy() - np.array(r["T"])).max() < 1e-5
    assert np.abs(H.reshape(-1).numpy()[r["H_index"]] - cplx(r["H"])).max() < 1e-5 * r["H_norm"]
    filt = np.loadtxt(write_filters(tmp_path / "f.csv"), delimiter=",", skiprows=1)[:, 1:].T
    Hc, H0c = toy["tm"].cfa(toy["empty"], filt)
    assert np.abs(H0c.numpy() - cplx(r["H0_cfa"]).reshape(4, 9)).max() < 1e-6
    assert np.abs(Hc.reshape(-1).numpy()[r["H_index"]] - cplx(r["H_cfa"])).max() < 1e-5 * r["H_cfa_norm"]


def test_decoder(toy, ref, tmp_path):
    cubes, white = (np.load(write_crops(tmp_path / "c.npz", 4, 1))[k] for k in ("cubes", "white"))
    dec = decoder.Decoder(toy["const"], cubes, white, device="cpu", chunk=4)
    H, H0, _ = toy["tm"](toy["amps"])
    Hv, H0v = decoder.decoder_form(H, H0, dec.qe)
    idx = torch.arange(4)
    for p in (10.0, 640.0):
        assert np.abs(dec.expected(Hv, H0v, p, idx).numpy() - ref["decoder"][f"expected_{p:g}"]).max() < 1e-5
        s = dec.sampled(Hv, H0v, p, idx, torch.Generator().manual_seed(0)).numpy()
        assert np.abs(s - ref["decoder"][f"sampled_{p:g}"]).max() < 1e-5


def test_objective(toy, ref, tmp_path):
    r = ref["objective"]
    cubes, white = (np.load(write_crops(tmp_path / "c.npz", 6, 2))[k] for k in ("cubes", "white"))
    dec = decoder.Decoder(toy["const"], cubes, white, device="cpu", chunk=6)
    filt = np.loadtxt(write_filters(tmp_path / "f.csv"), delimiter=",", skiprows=1)[:, 1:].T
    cfa = objective.cfa_table(dec, *toy["tm"].cfa(toy["empty"], filt))
    assert np.abs(cfa.numpy() - np.array(r["cfa"])).max() < 1e-6
    obj = objective.GainObjective(dec, cfa)
    a = toy["amps"].clone().requires_grad_(True)
    H, H0, _ = toy["tm"](a)
    v = obj(H, H0, step=1)
    v.backward()
    assert abs(float(v) - r["J"]) < 1e-5
    assert np.abs(obj.last - np.array(r["d"])).max() < 1e-5
    ga = a.grad.double()
    dirs = torch.as_tensor(np.random.default_rng(10).standard_normal((4,) + tuple(ga.shape)))
    assert abs(float(ga.norm()) / r["grad_norm"] - 1) < 1e-4
    for d, ref_p in zip(dirs, r["grad_proj"]):
        assert abs(float((d * ga).real.sum()) - ref_p) < 1e-4 * r["grad_norm"] * float(d.norm())
    assert abs(float(objective.bayer_penalty(H0.detach(), filt)) - r["bayer"]) < 1e-6


def test_pattern(ref):
    r = ref["pattern"]
    assert np.allclose(np.array(pupil.design_pool(24)), np.array(sorted(r["pool"], key=lambda p: p[0])), atol=1e-12)
    assert np.allclose(pupil.shift_tangent(17.5, 22.5), r["tv"], atol=1e-12)
    px = 2.0 / 128
    th = torch.as_tensor(np.random.default_rng(12).random((2, 128, 128)), dtype=torch.float32)
    fil = pattern.symmetrize(torch.stack([pattern.gaussian_filter(t, 0.020 / px) for t in th]))
    assert np.abs(fil.double().numpy()[:, ::9, ::9] - np.array(r["filtered"])).max() < 1e-6
    sh = pattern.shift_continuous(fil, torch.tensor([2.0, 1.6]), pupil.shift_tangent(17.5, 22.5), px)
    assert np.abs(sh.double().numpy()[:, ::9, ::9] - np.array(r["shifted"])).max() < 1e-5
    assert abs(float(pattern.project(sh, 83.2).double().mean()) - r["projected_mean"]) < 1e-6
    cf = pattern.conic_filter(th[0], 0.05 / px)
    assert np.abs(cf.double().numpy()[::9, ::9] - np.array(r["conic"])).max() < 1e-6
    pen = pattern.linewidth_penalty(cf, 0.05, 83.2, px)
    assert np.allclose([float(pen[0]), float(pen[1])], r["penalty"], rtol=1e-5)
    assert np.allclose(pattern.linewidth_violations((fil[0] > 0.5).numpy(), 0.1, px), r["violations"])

