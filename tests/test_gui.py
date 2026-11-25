"""Graphical interface: the data behind the views (gui.model) against the package, a design run watched from its folder
and the requests of the server."""
import base64
import dataclasses
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

from conftest import toy_density
from routercam import constants, evaluate, pupil, stacks
from routercam.gui.model import Project
from routercam.gui.server import make_server


@pytest.fixture()
def project(tmp_path):
    """The two-layer design of the tests, opened from a file, with few orders and a coarse pupil."""
    np.savez(tmp_path / "design.npz", mask=toy_density() > 0.5, a=np.array([1.6, 1.4]))
    p = Project()
    p.open(tmp_path / "design.npz", (0.25, 0.25))
    p.cfg = dataclasses.replace(p.cfg, orders=2, ds=0.2)
    p.ds = 0.2
    return p


def test_views_of_a_sensor_point(project):
    """Rays end at the selected point, the field point follows the convention of the design pool, the layers of the stack
    are those of stacks.build and the shift of a layer is -a tan(theta_0) along the azimuth."""
    p, (x, y) = project, (1.2, 0.9)
    r = p.rays(x, y)
    assert np.allclose([path[-1] for path in r["paths"]], [x, y, 0.0])
    f = p.field(x, y)
    assert f["cra"] == pytest.approx(25.0 * 1.5 / 3.0) and f["az"] == pytest.approx(np.degrees(np.arctan2(y, x)))
    assert f["illumination"] == pytest.approx(np.cos(np.radians(f["cra"])) ** 4)
    t = pupil.shift_tangent(f["cra"], f["az"])
    assert np.allclose(f["shift_um"], [[-1.6 * t[0], -1.6 * t[1]], [-1.4 * t[0], -1.4 * t[1]]])
    s = p.stack(x, y)
    assert [l["kind"] for l in s["layers"]] == ["router", "router", "spacer"]
    assert [l["top"] for l in s["layers"]] == pytest.approx([1.75, 1.5, 1.25]) and s["focus"] == pytest.approx(2.25)
    ref = stacks.build(p.pixel, 32, 2.0, (p.mask, (0.25, 0.25), p.a), t, False)
    got = np.frombuffer(base64.b64decode(s["layers"][0]["map"]), np.uint8).reshape(32, 32)
    assert np.array_equal(got, ref.layers[0][0].numpy().astype(np.uint8))
    assert [m["name"] for m in s["materials"]] == ["SiO2", "SiN"] and s["materials"][1]["n"] == pytest.approx(2.0543, abs=1e-3)
    assert json.dumps(p.state()) and p.patterns()["fill"] == pytest.approx(p.mask.mean((1, 2)).tolist())


def test_lens_views(project):
    """With the example triplet: the lens outline, the chief ray on the point and the other rays within the transverse
    aberration of it, another wavelength beside it (lateral color), and a pupil grid fine enough for the f/4 pupil."""
    p = project
    p.set_optics("triplet")
    g = p.lens_geometry()
    assert len(g["elements"]) == 3 and g["efl"] == pytest.approx(5.0, abs=2e-3) and p.half == 1.8
    assert all(abs(el["outline"][0][0]) < 1e-12 and el["z"][0] < el["z"][1] < 0 for el in g["elements"])
    r = p.rays(1.2, 0.9, 540.0)
    ends = np.array([path[-1] for path in r["paths"]])
    assert len(ends) == 19 and np.allclose(ends[0], [1.2, 0.9, 0.0], atol=1e-8)       # the chief ray, then the aberrated rays
    assert 1e-5 < np.abs(ends - [1.2, 0.9, 0.0]).max() < 2e-2
    blue = p.rays(1.2, 0.9, 450.0)["paths"][0][-1]
    assert 1e-5 < np.hypot(blue[0] - 1.2, blue[1] - 0.9) < 5e-3
    f = p.field(1.2, 0.9)
    assert f["n"] > 30 and f["ds"] < 0.05 and 0.5 < f["illumination"] < 1.0
    assert len(f["opd_waves"]) == 9 and max(f["opd_rms"]) < 0.5


def test_router_on_color_filters(project):
    """The third device: the filters of the color-filter pixel on the photodiodes under the router, the distance from the
    router to the photodiodes kept; the filters absorb, and most where the router sends the wrong color."""
    p, (x, y) = project, (0.6, 0.3)
    s = p.stack(x, y, "router_cf")
    assert [l["kind"] for l in s["layers"]] == ["router", "router", "spacer", "filters", "spacer"]
    assert [l["thickness"] for l in s["layers"][2:]] == pytest.approx([0.55, 0.6, 0.1]) and s["height"] == pytest.approx(1.75)
    assert [m["name"] for m in s["materials"]] == ["SiO2", "SiN", "dye R", "dye G", "dye B"]
    bare, filt = np.array(p.solve(x, y)["H0"]), np.array(p.solve(x, y, device="router_cf")["H0"])
    assert np.all(filt.sum(0) < bare.sum(0)) and filt.sum() > 0.2 * bare.sum()
    purity = lambda h: h[0, -1] / h[:, -1].sum() + h[3, 0] / h[:, 0].sum()        # red on R at 670 nm, blue on B at 420 nm
    assert purity(filt) > purity(bare)
    px, has_router = p.device_pixel("router_cf")
    assert has_router and px.gap_um == pytest.approx(0.55) and p.device_pixel("cfa") == (p.cfa_pixel, False)


@pytest.mark.parametrize("mode", ["plane", "dti"])
def test_solution_is_that_of_the_test(project, mode):
    """The shares of the plane waves, summed with the pupil weights, are H0 of evaluate.sensor_transfer, and the mean of an
    intensity map is the share that the four sites count."""
    p, (x, y) = project, (0.9, 0.5)
    if mode == "dti":
        p.set_pixel(dict(dti_depth_um=1.0), photodiode="dti")
    jid = p.start_solve(x=x, y=y)
    while not p.jobs[jid].done:
        time.sleep(0.05)
    out = p.jobs[jid].result
    assert p.jobs[jid].error is None and out["photodiode"] == mode
    ps = p.sample(x, y)
    with torch.no_grad():
        pr = evaluate.sensor_problem(ps, p.pixel, 32, (torch.as_tensor(p.mask, dtype=torch.float32), (0.25, 0.25), p.a), mode,
                                     orders=2, device="cpu")
        amps, aux = evaluate.solve_sensor(pr)
        _, H0, qe, _ = evaluate.sensor_transfer(pr, amps, pr.ref_solver.field(pr.ref_layers), constants.load(1.0), aux)
    assert np.allclose(out["H0"], H0.real.numpy(), rtol=1e-4) and np.allclose(out["qe"], qe)      # single-precision solves
    m = p.intensity(jid, 4)
    assert m["mean"] == pytest.approx(np.sum(out["H0"], 0)[4] / out["illumination"], rel=1e-5)
    one = p.intensity(jid, 4, 3)
    assert one["mean"] == pytest.approx(np.sum(out["shares"][4][3]), rel=1e-5)


def test_run_watched_from_its_folder(tmp_path):
    """A design run started from the interface writes its folder; the project reads the history and the densities while
    it runs and after it, and a second project opens the folder."""
    p = Project()
    cfg = dict(layers_um=[0.25, 0.25], grid=32, orders=2, ds=0.2, steps=2, pool=6, eval_stride=27)
    with pytest.raises(ValueError, match="silicon"):
        p.start_run(tmp_path / "run", cfg, synthetic=True, on_filters=True)       # the model of the paper has no filter layer
    p.start_run(tmp_path / "run", cfg, init=0.5, synthetic=True)
    v0 = p.version
    assert p.patterns()["fill"] == pytest.approx([0.5, 0.5], abs=1e-4) and p.run_state()["running"]
    for _ in range(600):
        st = p.run_state()
        if not st["running"]:
            break
        time.sleep(0.2)
    st = p.run_state()
    assert st["exit"] == 0, st["log"]
    assert [r["step"] for r in st["rows"]] == [0, 1] and "score" in st["rows"][-1] and p.run_state(since=1)["rows"] == st["rows"][1:]
    assert p.step == 1 and p.version > v0 and p.theta.shape == (2, 32, 32)
    q = Project()
    q.open(tmp_path / "run")
    assert q.cfg.steps == 2 and q.step == 1 and np.allclose(q.a, p.a) and len(q.run_state()["rows"]) == 2
    assert q.stack(0.0, 0.0)["layers"][0]["kind"] == "router"
    # the same on color filters, on silicon: the settings of the run carry the filter layer under the router
    q.start_run(tmp_path / "run_cf", dict(cfg, photodiode="column", steps=1), synthetic=True, on_filters=True)
    for _ in range(600):
        st = q.run_state()
        if not st["running"]:
            break
        time.sleep(0.2)
    assert st["exit"] == 0 and len(st["rows"]) == 1 and np.isfinite(st["rows"][0]["J"]), st["log"]
    assert [l["kind"] for l in q.stack(0.0, 0.0)["layers"]] == ["router", "router", "spacer", "filters", "spacer", "arc"]


def test_server(project):
    httpd = make_server(project, 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(url + path) as r:
            return r.status, r.headers["Content-Type"], r.read()
    try:
        assert get("/")[1].startswith("text/html") and b"routercam" in get("/")[2]
        assert get("/app.js")[1] == "text/javascript"
        assert json.loads(get("/api/state")[2])["layers"] == 2
        assert json.loads(get("/api/field?x=0.3&y=0.4")[2])["cra"] == pytest.approx(25.0 * 0.5 / 3.0)
        assert len(json.loads(get("/api/stack?x=0.3&y=0.4&device=cfa")[2])["layers"]) == 9
        req = urllib.request.Request(url + "/api/pixel", json.dumps(dict(fields=dict(spacer_um=1.0))).encode(), method="POST")
        assert json.loads(urllib.request.urlopen(req).read())["pixel"]["spacer_um"] == 1.0
        for path, code in (("/api/field?x=9&y=9", 400), ("/api/nothing", 404), ("/../model.py", 404)):
            with pytest.raises(urllib.error.HTTPError) as err:
                get(path)
            assert err.value.code == code
        other = urllib.request.Request(url + "/api/stop", b"{}", {"Origin": "http://example.org"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as err:                 # a page of another site may not post
            urllib.request.urlopen(other)
        assert err.value.code == 403
    finally:
        httpd.shutdown()
        httpd.server_close()
