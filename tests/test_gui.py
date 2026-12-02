"""Graphical interface: the data behind the views (gui.model) against the package, a design run watched from its folder
and the requests of the server."""
import base64
import dataclasses
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

from conftest import toy_density
from routercam import constants, evaluate, lens, pupil, stacks
from routercam.design import DesignConfig
from routercam.gui import model
from routercam.gui.model import Project
from routercam.gui.server import make_server


@pytest.fixture()
def project(tmp_path):
    """The two-layer design of the tests, opened from a file, with few orders and a coarse pupil."""
    np.savez(tmp_path / "design.npz", mask=toy_density() > 0.5, a=np.array([1.6, 1.4]))
    p = Project()
    g = p.lens_geometry()                                     # the views start as a phone camera
    assert len(g["elements"]) == 6 and p.half == 3.83 and all(q["ok"] for q in g["sizes"]) and p.photodiode == "dti"
    assert g["elements"][0]["glass"] == g["surfaces"][1]["glass"] == "n 1.534, V 56.2"      # a model glass (nd, vd)
    assert p.pixel.dti_depth_um == 2.0 and sum("of the views" in n for n in p.state()["notes"]) == 2
    p.set_optics(None, 3.0)                                   # the tests: the ideal pupil and the plane of the paper
    p.set_pixel({}, photodiode="plane")
    assert not any("of the views" in n for n in p.state()["notes"])                 # no note on optics or pixel now
    p.open(tmp_path / "design.npz", (0.25, 0.25))
    assert p.lens is None and p.photodiode == "plane" and p.half == 3.0
    assert p.state()["opened"] == str(tmp_path / "design.npz") and p.state()["run_dir"] is None   # named by the page
    p.cfg = dataclasses.replace(p.cfg, orders=2, ds=0.2)
    p.ds = 0.2
    return p


@pytest.fixture()
def idle_runs(monkeypatch):
    """Design runs that the project starts are processes that only wait, until the test ends; yields them."""
    popen, procs = subprocess.Popen, []

    def start(args, **kw):
        procs.append(popen([sys.executable, "-c", "import time; time.sleep(60)"], **kw))
        procs[-1].env = kw["env"]
        return procs[-1]
    monkeypatch.setattr(model.subprocess, "Popen", start)
    yield procs
    for proc in procs:
        proc.kill()
        proc.wait()


def test_views_of_a_sensor_point(project):
    """Rays end at the selected point, the field point follows the convention of the design pool, the layers of the stack
    are those of stacks.build and the shift of a layer is -a tan(theta_0) along the azimuth."""
    p, (x, y) = project, (1.2, 0.9)
    r = p.rays(x, y)
    assert np.allclose([path[-1] for path in r["paths"]], [x, y, 0.0]) and p.lens_geometry()["name"] == "ideal pupil, NA 0.3"
    f = p.field(x, y)
    assert f["cra"] == pytest.approx(25.0 * 1.5 / 3.0) and f["az"] == pytest.approx(np.degrees(np.arctan2(y, x)))
    assert f["illumination"] == pytest.approx(np.cos(np.radians(f["cra"])) ** 4)
    t = pupil.shift_tangent(f["cra"], f["az"])
    assert f["index"] == pupil.N_SHIFT
    assert np.allclose(f["shift_um"], [[-1.6 * t[0], -1.6 * t[1]], [-1.4 * t[0], -1.4 * t[1]]])
    s = p.stack(x, y)
    assert [l["kind"] for l in s["layers"]] == ["router", "router", "spacer"]
    assert [l["top"] for l in s["layers"]] == pytest.approx([1.75, 1.5, 1.25]) and s["focus"] == pytest.approx(2.25)
    assert s["focus_above"] == pytest.approx(0.5) and p.stack(x, y, "cfa")["focus_above"] is None    # as the settings
    ref = stacks.build(p.pixel, 32, 2.0, (p.mask, (0.25, 0.25), p.a), t, False)
    got = np.frombuffer(base64.b64decode(s["layers"][0]["map"]), np.uint8).reshape(32, 32)
    assert np.array_equal(got, ref.layers[0][0].numpy().astype(np.uint8))
    assert [m["name"] for m in s["materials"]] == ["SiO2", "SiN"] and s["materials"][1]["n"] == pytest.approx(2.0543, abs=1e-3)
    assert json.dumps(p.state()) and p.patterns()["fill"] == pytest.approx(p.mask.mean((1, 2)).tolist())
    for mode, below in (("column", ["arc"]), ("dti", ["arc", "trenches"])):     # the trenches where the solve has them
        p.set_pixel(dict(dti_depth_um=1.0), photodiode=mode)
        assert [l["kind"] for l in p.stack(x, y)["layers"]] == ["router", "router", "spacer"] + below
    p.set_pixel(dict(dti_depth_um=0.0))                       # trenches of no depth: the model that the solve takes
    assert p.stack(x, y)["photodiode"] == "volume" and "photodiodes without isolation" in p.state()["notes"][-1]
    p.mask[1] = False                                         # a layer without SiN
    assert [l["fill"] for l in p.stack(x, y)["layers"][:2]] == pytest.approx([p.mask[0].mean(), 0.0])


def test_lens_views(project, tmp_path):
    """With the example triplet: the lens outline, the chief ray on the point and the other rays within the transverse
    aberration of it, another wavelength beside it (lateral color), and a pupil grid fine enough for the f/4 pupil."""
    p = project
    assert p.state()["lens_path"] == ""                       # the ideal pupil, as the Optics dialog names it
    p.set_optics("triplet")
    g = p.lens_geometry()
    assert len(g["elements"]) == 3 and g["efl"] == pytest.approx(5.0, abs=2e-3) and p.half == 1.8
    assert p.state()["lens_path"] == "triplet"
    assert p.state()["notes"][-1] == "optics of the views: triplet 5 mm f/4; the settings have the ideal pupil"
    assert all(abs(el["outline"][0][0]) < 1e-12 and el["z"][0] < el["z"][1] < 0 for el in g["elements"])
    r = p.rays(1.2, 0.9, 540.0)
    ends = np.array([path[-1] for path in r["paths"]])
    assert len(ends) == 19 and np.allclose(ends[0], [1.2, 0.9, 0.0], atol=1e-8)       # the chief ray, then the aberrated rays
    assert 1e-5 < np.abs(ends - [1.2, 0.9, 0.0]).max() < 2e-2
    blue = p.rays(1.2, 0.9, 450.0)["paths"][0][-1]
    assert 1e-5 < np.hypot(blue[0] - 1.2, blue[1] - 0.9) < 5e-3
    f = p.field(1.2, 0.9)
    assert f["n"] > 30 and f["ds"] < 0.05 and 0.5 < f["illumination"] < 1.0
    assert f["na"] == pytest.approx(1 / (2 * g["fno"]), rel=0.01)                 # the pupil on the axis, f/4
    assert p.field(0.0, 0.0)["illumination"] == pytest.approx(1.0)                # pupil area over that on the axis
    assert len(f["opd_waves"]) == 9 and max(f["opd_rms"]) < 0.5
    unnamed = lens.example_triplet()
    unnamed.name = ""
    unnamed.to_json(tmp_path / "unnamed.json")
    p.set_optics(str(tmp_path / "unnamed.json"))
    assert p.state()["lens"] == p.lens_geometry()["name"] == "lens"           # a lens to the page, by any name
    assert p.state()["lens_path"] == str(tmp_path / "unnamed.json")


def test_solution_on_its_own_pupil_grid(project):
    """A solution on another pupil grid than that of the views carries the wavefront error of its own plane waves."""
    p = project
    p.set_optics("triplet")
    out, f = p.solve(1.2, 0.9, ds=0.06), p.field(1.2, 0.9, 0.06)
    assert out["n"] == f["n"] != p.field(1.2, 0.9)["n"] and np.shape(out["opd_waves"]) == (9, out["n"])
    assert np.allclose(out["opd_waves"], f["opd_waves"]) and np.allclose(out["opd_rms"], f["opd_rms"])


def test_prescription_that_cannot_be_traced(project, tmp_path):
    """A prescription with a glass that is not known, or whose pupil is closed on the axis, is refused, also with a run
    open, as are a file that is not there and one that holds no prescription, and the lens stays."""
    p, bad, run = project, tmp_path / "bad.json", tmp_path / "run"
    bad.write_text(json.dumps(dict(surfaces=[dict(curvature=0.2, thickness=0.5, glass="unobtainium", semi_diameter=1.0,
                                                  stop=True), dict(curvature=-0.2, thickness=4.5, semi_diameter=1.0)])))
    s = lens.example_phone().surfaces                         # a front of the first element so curved that no ray passes
    s[1] = dataclasses.replace(s[1], curvature=50.0)
    lens.Lens(s).to_json(tmp_path / "closed.json")
    run.mkdir()
    (run / "config.json").write_text(json.dumps(dataclasses.asdict(DesignConfig(layers_um=(0.25, 0.25), grid=32))))
    p.set_optics("triplet")
    with pytest.raises(ValueError, match="glass 'unobtainium' is not known"):
        p.set_optics(str(bad))
    with pytest.raises(ValueError, match="closed.json: the pupil at the image height 0.0 mm is closed"):
        p.set_optics(str(tmp_path / "closed.json"))
    for path in (tmp_path / "none.json", run / "config.json", tmp_path / "design.npz"):
        with pytest.raises(ValueError, match="no such file or not a lens prescription"):
            p.set_optics(str(path))
    assert p.lens_geometry()["name"] == "triplet 5 mm f/4" and p.half == 1.8
    p.open(run)                                               # a run laid out for infinity: the lens is not traced
    p.set_optics("triplet")
    with pytest.raises(ValueError, match="glass 'unobtainium' is not known"):
        p.set_optics(str(bad))
    with pytest.raises(ValueError, match="closed.json: the pupil at the image height 0.0 mm is closed"):
        p.set_optics(str(tmp_path / "closed.json"))
    assert p.lens_geometry()["name"] == "triplet 5 mm f/4" and p.field(0.0, 0.0)["n"] > 0


def test_pixel_settings_that_cannot_be(project):
    """Trenches deeper than the silicon, or a photodiode model that does not exist, are refused, and nothing changes."""
    p = project
    for fields, photodiode in ((dict(dti_depth_um=5.0, si_depth_um=3.0), None), (dict(spacer_um=2.0), "silicon")):
        with pytest.raises(ValueError):
            p.set_pixel(fields, photodiode=photodiode)
    assert p.pixel.dti_depth_um == 0.0 and p.pixel.spacer_um == 1.25 and p.photodiode == "plane"


def test_router_on_color_filters(project):
    """The third device: the filters of the color-filter pixel on the photodiodes under the router, the distance from the
    router to the photodiodes kept; the filters absorb, and most where the router sends the wrong color."""
    p, (x, y) = project, (0.6, 0.3)
    s = p.stack(x, y, "router_cf")
    assert [l["kind"] for l in s["layers"]] == ["router", "router", "spacer", "filters", "spacer"]
    assert [l["thickness"] for l in s["layers"][2:]] == pytest.approx([0.55, 0.6, 0.1]) and s["height"] == pytest.approx(1.75)
    t = pupil.shift_tangent(s["cra"], s["az"])                # the filters moved by their middle height, 0.4 um
    assert s["layers"][3]["shift"] == pytest.approx([-0.4 * t[0], -0.4 * t[1]])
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


def test_solve_ids(project):
    """Every solve has an id of its own; the last four solutions are kept."""
    p, ids, jobs = project, [], []
    for _ in range(6):
        ids.append(p.start_solve(x=0.0, y=0.0))
        jobs.append(p.jobs[ids[-1]])
        jobs[-1].cancel = True
    while not all(job.done for job in jobs):
        time.sleep(0.05)
    assert len(set(ids)) == 6 and list(p.jobs) == ids[-4:]
    with pytest.raises(ValueError, match="no longer kept"):
        p.intensity(ids[0], 4)


def test_solve_that_fails(project):
    """A solve ends with its error, of whatever kind."""
    job = project.jobs[project.start_solve(x=0.0, y=0.0, ds=-0.1)]
    for _ in range(200):
        if job.done:
            break
        time.sleep(0.05)
    assert job.done and job.error.startswith("IndexError")


def test_cancel_after_the_solves(project, monkeypatch):
    """A solve cancelled while it sums the solutions up stops there."""
    job, sensor_model = model.Job(), model.sensor_model

    def cancel(*args):
        job.cancel = True
        return sensor_model(*args)
    monkeypatch.setattr(model, "sensor_model", cancel)
    with pytest.raises(RuntimeError, match="cancelled"):
        project.solve(0.3, 0.2, job=job)
    assert job.progress < 1.0


def test_run_watched_from_its_folder(tmp_path):
    """A design run started from the interface writes its folder; the project reads the history and the densities while
    it runs and after it, and a second project opens the folder."""
    p = Project()
    p.set_optics(None, 3.0)
    cfg = dict(layers_um=[0.25, 0.25], grid=32, orders=2, ds=0.2, steps=2, pool=6, eval_stride=27)
    with pytest.raises(ValueError, match="silicon"):
        p.start_run(tmp_path / "run", cfg, synthetic=True, on_filters=True)       # the model of the paper has no filter layer
    with pytest.raises(ValueError, match="design crops"):
        p.start_run(tmp_path / "run", dict(cfg, design_crops=str(tmp_path / "none.npz")))
    assert not (tmp_path / "run").exists()                                      # a run that is refused writes nothing
    p.start_run(tmp_path / "run", cfg, init=0.5, synthetic=True)
    v0, c0 = p.version, p.config_version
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
    assert p.config_version == c0                             # the run wrote its settings as they were: no reload
    q = Project()
    q.set_optics(None, 3.0)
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


def test_run_started_from_the_page(tmp_path, idle_runs):
    """A design run started from the project writes its lines into run.log as it prints them.  Its state belongs to its
    folder: with another folder open, neither its running nor its end is told, and Start says where it runs.  A run
    stopped from the page says so, one that ends by itself does not, and lets its log go."""
    p = Project()
    p.set_optics(None, 3.0)
    cfg = dict(layers_um=[0.25, 0.25], grid=32)
    p.start_run(tmp_path / "a", cfg, synthetic=True)
    assert idle_runs[0].env["PYTHONUNBUFFERED"] == "1" and p.run_state()["running"]
    assert p.state()["opened"] == str(tmp_path / "a")
    (tmp_path / "a" / "config.json").write_text((tmp_path / "a" / "gui_config.json").read_text())     # as the run writes it
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "config.json").write_text((tmp_path / "a" / "config.json").read_text())
    p.open(tmp_path / "b")
    st = p.run_state()
    assert not st["running"] and st["exit"] is None
    with pytest.raises(ValueError) as err:
        p.start_run(tmp_path / "c", cfg, synthetic=True)
    assert str(err.value) == f"a design run is already running in {tmp_path / 'a'}"
    p.open(tmp_path / "a")
    assert p.run_state()["running"]
    p.stop_run()
    st = p.run_state()
    assert not st["running"] and st["exit"] not in (None, 0) and st["stopped"]
    p.open(tmp_path / "b")                                    # its end is not told with another folder open
    st = p.run_state()
    assert st["exit"] is None and not st["stopped"]
    p.start_run(tmp_path / "c", cfg, synthetic=True)
    idle_runs[-1].kill()
    idle_runs[-1].wait()
    st = p.run_state()
    assert st["exit"] not in (None, 0) and not st["stopped"] and p.log is None


def test_run_resumed_with_other_settings(tmp_path, idle_runs):
    """Start in the folder of a run resumes it with the settings of the dialog, also before the run has written them over
    those it had."""
    p = Project()
    p.set_optics(None, 3.0)
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, steps=10)
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(cfg)))
    np.savez(tmp_path / "theta.npz", theta=np.full((2, 32, 32), 0.5, np.float32), a=[1.6, 1.4], step=4, beta=8.0)
    p.start_run(tmp_path, dict(dataclasses.asdict(cfg), steps=20), synthetic=True)
    assert p.cfg.steps == 20 and p.run_state()["steps"] == 20 and p.step == 4


def test_run_started_with_the_ideal_pupil(tmp_path, idle_runs):
    """Start with the ideal pupil chosen in Optics designs with the ideal pupil, also from the settings of a run behind a
    lens, and the views keep the size of the sensor."""
    start, run = tmp_path / "triplet.json", tmp_path / "run"
    lens.example_triplet().to_json(start)
    run.mkdir()
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, lens=str(start), half_diagonal_mm=1.8, focus_distance_mm=100.0)
    (run / "config.json").write_text(json.dumps(dataclasses.asdict(cfg)))
    p = Project()
    p.open(run)
    p.set_optics(None, 2.0)
    p.start_run(tmp_path / "ideal", dict(p.state()["config"], steps=1), synthetic=True)
    got = json.loads((tmp_path / "ideal" / "gui_config.json").read_text())
    assert (got["lens"], got["focus_distance_mm"], got["half_diagonal_mm"]) == ("", 0.0, 2.0)
    assert p.lens is None and p.half == 2.0


def test_run_started_with_the_pixel_of_the_views(tmp_path, idle_runs):
    """Start designs the router pixel at the distance from the router to the photodiodes set in Pixel, and the views keep
    it."""
    p = Project()
    p.set_optics(None, 3.0)
    p.set_pixel(dict(spacer_um=1.0))
    p.start_run(tmp_path / "run", dict(p.state()["config"], pixel={}, steps=1), synthetic=True)
    assert json.loads((tmp_path / "run" / "gui_config.json").read_text())["spacer_um"] == 1.0 and p.pixel.spacer_um == 1.0


def test_no_folder_given(tmp_path, monkeypatch, idle_runs):
    """An empty output folder or path is refused, not taken for the working directory of the server."""
    monkeypatch.chdir(tmp_path)
    p = Project()
    p.set_optics(None, 3.0)
    with pytest.raises(ValueError, match="give an output folder"):
        p.start_run("", dict(layers_um=[0.25, 0.25], grid=32), synthetic=True)
    with pytest.raises(ValueError, match="give a run folder or a design file"):
        p.open("")
    assert not idle_runs and list(tmp_path.iterdir()) == []


def test_start_in_the_folder_of_another_run(tmp_path, idle_runs):
    """Start in the folder of a run with another layer count or grid, or of a run of another version of the package, is
    refused and leaves the folder as it was."""
    p = Project()
    p.set_optics(None, 3.0)
    run, cfg = tmp_path / "run", DesignConfig(layers_um=(0.25,) * 3, grid=32)
    run.mkdir()
    np.savez(run / "theta.npz", theta=np.full((3, 32, 32), 0.5, np.float32), a=[1.0, 0.8, 0.6], step=4, beta=8.0)
    with pytest.raises(ValueError, match="3 layers on a pattern grid of 32"):
        p.start_run(run, dict(layers_um=[0.25, 0.25], grid=32), synthetic=True)
    (run / "config.json").write_text(json.dumps(dict(dataclasses.asdict(cfg), field_order="cycle")))
    with pytest.raises(ValueError, match="another version"):
        p.start_run(run, dataclasses.asdict(cfg), synthetic=True)
    assert not idle_runs and sorted(f.name for f in run.iterdir()) == ["config.json", "theta.npz"]


def test_run_folder_that_does_not_load(tmp_path):
    """A run folder whose settings or lens do not load (a file being written) leaves the project as it was, and a path
    that does not exist, a file of another kind or a design file that is empty or cut is refused in plain words."""
    p = Project()
    (tmp_path / "config.json").write_text('{"layers_um": [0.2')
    with pytest.raises(ValueError):
        p.open(tmp_path)
    start = tmp_path / "start.json"
    lens.example_triplet().to_json(start)
    cfg = DesignConfig(layers_um=(0.25,) * 3, grid=32, lens=str(start), half_diagonal_mm=1.8)
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(cfg)))
    (tmp_path / "lens.json").write_text(start.read_text()[:200])          # the lens of the run, being written
    before = p.cfg, p.lens, p.half, p.notes, p.version
    with pytest.raises(ValueError):
        p.open(tmp_path)
    assert (p.cfg, p.lens, p.half, p.notes, p.version) == before and p.run_dir is None and p.run_state()["dir"] is None
    with pytest.raises(ValueError, match="no such run folder or design file"):
        p.open(tmp_path / "rn")
    np.save(tmp_path / "mask.npy", np.zeros((2, 32, 32), bool))
    for other in (tmp_path / "config.json", tmp_path / "mask.npy"):        # the settings of a run, or an npy array
        with pytest.raises(ValueError, match=r"is not a design file \(npz with mask or theta\)"):
            p.open(other)
    np.savez(tmp_path / "whole.npz", mask=np.zeros((2, 32, 32), bool), a=[1.6, 1.4])
    data = (tmp_path / "whole.npz").read_bytes()
    for cut in (b"", data[:len(data) // 2]):                  # a design file empty, or cut as a run writes it
        (tmp_path / "best_binary.npz").write_bytes(cut)
        with pytest.raises(ValueError, match="is not a whole design file"):
            p.open(tmp_path / "best_binary.npz")


def test_run_folder_of_another_version(tmp_path):
    """A run folder written by another version of the package opens: the settings that this version does not know, also
    those of a pixel, are left out and named."""
    d = dataclasses.asdict(DesignConfig(layers_um=(0.25, 0.25), grid=32, steps=7))
    d.update(field_order="cycle", pixel=dict(gap_um=0.2, sparkle=1.0))
    (tmp_path / "config.json").write_text(json.dumps(d))
    p = Project()
    p.open(tmp_path)
    assert p.cfg.steps == 7 and p.pixel.gap_um == 0.2 and p.state()["opened"] == str(tmp_path)
    assert p.state()["notes"][0] == "settings of another version of routercam, left out: field_order, pixel.sparkle"


def test_run_folder_of_another_machine(tmp_path):
    """A run folder whose pixel names a filter file that is not on this machine opens with the filters of the
    color-filter pixel and a note that names the file."""
    gone = tmp_path / "gone.csv"
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, photodiode="column", pixel=dict(filters=str(gone), gap_um=0.2))
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(cfg)))
    p = Project()
    p.open(tmp_path)
    assert p.pixel.filters is p.filters and p.pixel.gap_um == 0.2
    assert f"filter file {gone} not found: the filters of the color-filter pixel are shown" in p.state()["notes"]


def test_focus_and_gap_stored_with_a_design(project, tmp_path):
    """The focus height and the gap under the router that a design was scored with are those of the views, from a design
    file and from a run that keeps the gap of its start pattern."""
    p = project
    np.savez(tmp_path / "best.npz", mask=p.mask, a=p.a, focus=-0.3, gap=0.25)
    p.open(tmp_path / "best.npz", (0.25, 0.25))
    assert p.focus_above == pytest.approx(0.2) and p.pixel.gap_um == 0.25
    run = tmp_path / "run"
    run.mkdir()
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, photodiode="column", pixel=dict(gap_um=0.2))
    (run / "config.json").write_text(json.dumps(dataclasses.asdict(cfg)))
    np.savez(run / "theta.npz", theta=np.full((2, 32, 32), 0.5, np.float32), a=p.a, step=0, beta=8.0, focus=0.0, gap=0.3)
    p.open(run)
    assert p.cfg.gap_lr == 0 and p.pixel.gap_um == 0.3


def test_settings_of_a_run_that_change(tmp_path):
    """A run resumed with other settings rewrites config.json: the project takes them, with a new version of the settings
    that tells the page to load them anew.  The same settings written again change nothing, settings that do not load
    leave those of the project, and a new project never repeats a version of the settings."""
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, steps=10)
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(cfg)))
    p = Project()
    p.open(tmp_path)
    c = p.state()["config_version"]
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1))
    assert p.run_state()["config_version"] == c
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(dataclasses.replace(cfg, steps=20))))
    st = p.run_state()
    assert st["steps"] == 20 and st["config_version"] > c and p.state()["config_version"] == st["config_version"]
    (tmp_path / "cut.json").write_text('{"name": "cut", "surf')
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(dataclasses.replace(cfg, lens=str(tmp_path / "cut.json")))))
    assert p.run_state()["config_version"] == st["config_version"] and p.cfg.steps == 20 and p.run_dir == tmp_path
    assert Project().config_version > st["config_version"]


def test_run_before_its_first_step(tmp_path):
    """A run folder with its settings and no step yet, as a run elsewhere has it during its first step, is as old as its
    settings."""
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(DesignConfig(layers_um=(0.25, 0.25), grid=32))))
    started = time.time_ns() - 120 * 10 ** 9
    os.utime(tmp_path / "config.json", ns=(started, started))
    p = Project()
    p.open(tmp_path)
    assert p.run_state()["age"] == pytest.approx(120, abs=30)


def test_log_of_a_run_folder(tmp_path):
    """The log of a run folder begins with a whole line, and a folder without one, as that of a run started elsewhere,
    has none."""
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(DesignConfig(layers_um=(0.25, 0.25), grid=32))))
    p = Project()
    p.open(tmp_path)
    assert p.run_state()["log"] is None
    (tmp_path / "run.log").write_bytes("".join(f'{{"step": {k}, "J": 0.5}}\n' for k in range(400)).encode())
    log = p.run_state()["log"]
    assert log.startswith('{"step": ') and log.endswith('{"step": 399, "J": 0.5}\n') and len(log) < 3000


def test_run_followed_by_its_rows(tmp_path):
    """A copy of the files of a run that brings no new step, as a mirror of a folder makes, leaves the time of the last
    step and the version: a run that has stopped is not followed for ever, and the same step is not shown again."""
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(DesignConfig(layers_um=(0.25, 0.25), grid=32))))
    hist, theta = tmp_path / "history.json", tmp_path / "theta.npz"
    hist.write_text(json.dumps([dict(step=0, J=1.0, s=60.0)]))
    np.savez(theta, theta=np.full((2, 32, 32), 0.5, np.float32), a=[1.6, 1.4], step=0, beta=8.0)
    hour = time.time_ns() - 3600 * 10 ** 9                    # the last step, an hour ago
    os.utime(hist, ns=(hour, hour))
    p = Project()
    p.open(tmp_path)
    v = p.version
    assert p.run_state()["age"] == pytest.approx(3600, abs=60)
    hist.write_text(hist.read_text())                         # a copy of the same files
    theta.write_bytes(theta.read_bytes())
    assert p.run_state()["age"] == pytest.approx(3600, abs=60) and p.version == v
    hist.write_text(json.dumps([dict(step=0, J=1.0, s=60.0), dict(step=1, J=1.1, s=60.0)]))
    np.savez(theta, theta=np.full((2, 32, 32), 0.6, np.float32), a=[1.6, 1.4], step=1, beta=8.0)
    st = p.run_state()
    assert st["age"] < 60 and st["step"] == 1 and p.version > v


def test_run_folder_with_a_cut_file(tmp_path):
    """A theta.npz caught while the run writes it, or left cut, does not keep the folder from opening and is read again
    at the next request."""
    (tmp_path / "config.json").write_text(json.dumps(dataclasses.asdict(DesignConfig(layers_um=(0.25, 0.25), grid=32))))
    np.savez(tmp_path / "whole.npz", theta=np.full((2, 32, 32), 0.5, np.float32), a=[1.6, 1.4], step=3, beta=8.0)
    data = (tmp_path / "whole.npz").read_bytes()
    (tmp_path / "theta.npz").write_bytes(data[:len(data) // 2])
    p = Project()
    p.open(tmp_path)
    assert p.run_state()["step"] is None
    (tmp_path / "theta.npz").write_bytes(data)
    assert p.run_state()["step"] == 3


def test_lens_that_a_run_moves(tmp_path):
    """A run folder whose run moves the lens: the project shows the lens of lens.json beside the lens that the run started
    from, and follows lens.json as the run writes it, but not a copy of the same lens."""
    run = tmp_path / "run"
    run.mkdir()
    start = lens.example_doublet()
    start.to_json(tmp_path / "start.json")
    efl0 = start.paraxial()["efl"]
    cfg = DesignConfig(layers_um=(0.25, 0.25), grid=32, orders=2, ds=0.06, lens=str(tmp_path / "start.json"),
                       half_diagonal_mm=1.25, lens_lr=1e-4)
    (run / "config.json").write_text(json.dumps(dataclasses.asdict(cfg)))

    def step(dc):
        """lens.json as a run writes it, with the first curvature dc from the start; returns its focal length."""
        s = start.surfaces
        s[0] = dataclasses.replace(s[0], curvature=s[0].curvature + dc)
        moved = lens.Lens(s, start.name)
        moved.to_json(run / "lens.json")
        return moved.paraxial()["efl"]

    p = Project()
    assert p.state()["lens_path"] == "phone"
    p.open(run)                                               # before the first step: the lens of the settings
    g = p.lens_geometry()
    assert "start" not in g and g["efl"] == pytest.approx(efl0) and len(g["elements"]) == 2 and len(g["surfaces"]) == 3
    assert p.state()["lens_path"] == str(tmp_path / "start.json")
    assert [s["stop"] for s in g["surfaces"]] == [True, False, False] and g["surfaces"][-1]["glass"] == "air"
    for dc in (1e-4, 2e-4):
        v, efl = p.version, step(dc)
        assert p.run_state()["version"] > v
        g = p.lens_geometry()
        assert g["efl"] == pytest.approx(efl) and g["start"]["efl"] == pytest.approx(efl0) and abs(efl - efl0) > 1e-3
        assert g["surfaces"][0]["curvature"] - g["start"]["surfaces"][0]["curvature"] == pytest.approx(dc)
        assert len(g["start"]["elements"]) == 2 and json.dumps(g, allow_nan=False)
        assert p.state()["lens_path"] == str(run / "lens.json")
    v = p.version
    assert p.run_state()["version"] == v                      # an unchanged file is not read again
    later = (run / "lens.json").stat().st_mtime_ns + 10 ** 9
    (run / "lens.json").write_text((run / "lens.json").read_text())      # nor a copy of it, as a mirror of the folder makes
    os.utime(run / "lens.json", ns=(later, later))
    assert p.run_state()["version"] == v
    q = Project()
    q.open(run)                                               # a finished run: the lens it left, and its start
    g = q.lens_geometry()
    assert g["efl"] == pytest.approx(efl) and g["start"]["efl"] == pytest.approx(efl0)
    assert q.field(0.5, 0.0)["cra"] == pytest.approx(p.field(0.5, 0.0)["cra"])
    q.set_optics(q.state()["lens_path"], 1.0)                 # the lens in use on another sensor: the start stays
    assert q.half == 1.0 and q.lens_geometry()["start"]["efl"] == pytest.approx(efl0)
    q.set_optics("triplet")
    assert "start" not in q.lens_geometry()
    with pytest.raises(ValueError, match="learning rate"):    # the ideal pupil has no lens variables
        r = Project()
        r.set_optics(None)
        r.start_run(tmp_path / "none", dict(lens_lr=1e-4, lens_variables=["curvature"]))
    assert not (tmp_path / "none").exists()


def test_focus_and_sizes(project):
    """The focus of the views: the lens moves, the rays come from the object point, the chief ray and the weights follow
    and the layers stay where the design put them; the sizes of the lens against the ranges of phone cameras."""
    p = project
    with pytest.raises(ValueError, match="no focus"):
        p.set_focus(100.0)                                    # the ideal pupil
    p.set_optics("triplet")
    x, y = 1.2, 0.9
    f0, g0 = p.field(x, y), p.lens_geometry()
    assert g0["focus"]["distance"] is None and "rest" not in g0["focus"] and f0["shift_cra"] == f0["cra"]
    v = p.version
    p.set_focus(100.0)
    f1, g1, r = p.field(x, y), p.lens_geometry(), p.rays(x, y)
    shift = g1["focus"]["shift"]
    assert p.version > v and p.state()["focus"] == 100.0 and 0.25 < shift < 0.3 and len(g1["focus"]["rest"]) == 3
    assert g1["length"] == pytest.approx(g0["length"] + shift) and g1["stop"]["z"] == pytest.approx(g0["stop"]["z"] - shift)
    assert f1["shift_cra"] == pytest.approx(f0["cra"], abs=1e-6) and 0.3 < f0["cra"] - f1["cra"] < 1.5
    assert np.allclose(f1["shift_um"], f0["shift_um"]) and f1["illumination"] < 0.95 * f0["illumination"]
    d = np.array([np.subtract(q[1], q[0]) for q in r["paths"]])           # the rays in front of the lens
    assert np.ptp(d / np.linalg.norm(d, axis=1, keepdims=True), 0).max() > 5e-3
    ends = np.array([q[-1] for q in r["paths"]])               # the chief ray on the point, the others as far as at infinity
    assert np.allclose(ends[0], [x, y, 0.0], atol=1e-8) and np.abs(ends - [x, y, 0.0]).max() < 0.01
    assert json.dumps(g1, allow_nan=False)
    sizes = {q["name"]: q for q in g1["sizes"]}
    assert sizes["f-number"]["value"] == pytest.approx(4.0, abs=0.01) and not sizes["f-number"]["ok"]
    assert sizes["entrance pupil diameter (mm)"]["ok"] and sizes["sensor diagonal (mm)"]["value"] == pytest.approx(3.6)
    with pytest.raises(ValueError, match="cannot focus"):
        p.set_focus(7.0)
    assert p.state()["focus"] == 100.0
    p.set_focus(None)
    assert p.field(x, y)["cra"] == pytest.approx(f0["cra"]) and p.state()["focus"] is None
    p.set_focus(100.0)
    p.set_optics("triplet", 2.0)                              # the lens in use keeps its focus on another sensor
    assert p.state()["focus"] == 100.0 and p.half == 2.0
    p.set_optics("doublet")                                   # another lens is focused at infinity
    assert p.state()["focus"] is None


def test_defocus_of_the_transfer_model():
    """The focus of the lens moved by the defocus of a transfer model is the focus of a model built that much higher."""
    ps = pupil.IdealOptics().sample((12.0, 30.0), 0.2)
    router = (torch.as_tensor(toy_density() > 0.5, dtype=torch.float32), (0.25, 0.25), np.array([1.6, 1.4]))
    const, out = constants.load(1.0), []
    for above, shift in ((0.5, 0.3), (0.8, None), (0.5, None)):
        pr = evaluate.sensor_problem(ps, stacks.Pixel(spacer_um=1.25), 32, router, "plane", 2.0, 2, above, "cpu")
        amps, aux = evaluate.solve_sensor(pr)
        tm = evaluate.sensor_model(pr, pr.ref_solver.field(pr.ref_layers), const)
        tm.defocus = None if shift is None else torch.tensor(shift, dtype=torch.float64)
        out.append(tm(amps, aux=aux)[0])
    assert torch.allclose(out[0], out[1], rtol=1e-9, atol=1e-12) and not torch.allclose(out[0], out[2], rtol=1e-3, atol=1e-6)


def test_server(project, tmp_path, monkeypatch):
    httpd = make_server(project, 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    (tmp_path / "x.txt").write_text("x")
    monkeypatch.chdir(tmp_path)

    def get(path):
        with urllib.request.urlopen(url + path) as r:
            return r.status, r.headers["Content-Type"], r.read()
    try:
        with pytest.raises(OSError):                                       # the port is taken, on Windows as well
            make_server(project, httpd.server_address[1])
        assert get("/")[1].startswith("text/html") and b"routercam" in get("/")[2]
        assert get("/app.js")[1] == "text/javascript"
        assert json.loads(get("/api/state")[2])["layers"] == 2
        assert json.loads(get("/api/field?x=0.3&y=0.4")[2])["cra"] == pytest.approx(25.0 * 0.5 / 3.0)
        assert len(json.loads(get("/api/stack?x=0.3&y=0.4&device=cfa")[2])["layers"]) == 9
        req = urllib.request.Request(url + "/api/pixel", json.dumps(dict(fields=dict(spacer_um=1.0))).encode(), method="POST")
        assert json.loads(urllib.request.urlopen(req).read())["pixel"]["spacer_um"] == 1.0
        for bad in (dict(orders=0), dict(ds=-0.1)):                       # not the settings: no solve is started
            req = urllib.request.Request(url + "/api/solve", json.dumps(dict(x=0, y=0, **bad)).encode(), method="POST")
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(req)
            assert err.value.code == 400 and not project.jobs
        for path, code in (("/api/field?x=9&y=9", 400), ("/api/nothing", 404), ("/../model.py", 404),
                           ("/api/stop", 405),                     # a request that changes the project takes POST
                           (f"/{tmp_path.drive}x.txt", 404)):      # a file of the current folder of another drive
            with pytest.raises(urllib.error.HTTPError) as err:
                get(path)
            assert err.value.code == code
        other = urllib.request.Request(url + "/api/stop", b"{}", {"Origin": "http://example.org"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as err:                 # a page of another site may not post
            urllib.request.urlopen(other)
        assert err.value.code == 403
        for answer, error in ((lambda: [][0], "IndexError: "), (lambda: [np.float32(0.5)], "TypeError: ")):
            project.patterns = answer                                      # any error of the model or of its answer
            with pytest.raises(urllib.error.HTTPError) as err:
                get("/api/patterns")
            assert err.value.code == 400 and json.loads(err.value.read())["error"].startswith(error)
        for path, message in (("/api/field?x=9&y=9", "the point is outside the sensor"),
                              ("/api/job?id=j9", "this solution is no longer kept: solve again")):
            with pytest.raises(urllib.error.HTTPError) as err:             # a message of the model comes alone
                get(path)
            assert json.loads(err.value.read())["error"] == message
    finally:
        httpd.shutdown()
        httpd.server_close()
