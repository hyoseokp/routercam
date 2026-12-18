"""Command line: routercam design | search | evaluate | gain | metrics | lens | gui.

  routercam design CONFIG.json OUT_DIR [--init START.npz | --init 0.5] [--device cpu]
  routercam search CONFIG.json OUT_DIR [--starts 8] [--rungs 20,20,200] [--keep 0.5] [--seed 0] [--device cpu]
  routercam evaluate DESIGN.npz OUT.json --crops TEST.npz --filters CFA.csv [--layers 0.25x16] [--map] [--ladder] [--cfa-only]
            [--chunks 64]
  routercam gain DESIGN_TEST.json CFA_CURVE.json
  routercam metrics H_router_0.npz H_cfa_0.npz --chart CHART.csv [--noise full_well=6000,prnu=0.01,adc_gain=0.25,adc_bits=14]
  routercam lens LENS.json [--elements 5] [--half-diagonal 3] [--fno 2] [--half-field 38] [--steps 600] [--start LENS.json]
            [--surfaces SURFACES.json]
  routercam gui [RUN_DIR | DESIGN.npz] [--layers 0.25x16] [--lens LENS.json | phone | triplet | doublet]
            [--half-diagonal 3] [--port 8765] [--threads N] [--no-browser]
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np


NOISE_HELP = ("sensor noise as key=value pairs: read (e- rms), dark_current (e-/s), exposure_s (s), prnu (relative), "
              "dsnu (e- rms), full_well (e-), adc_gain (e-/DN), adc_bits; "
              "e.g. full_well=6000,prnu=0.01,adc_gain=0.25,adc_bits=14")


def _layers(text):
    """"0.25x16" or "0.25,0.25,0.5" -> tuple of thicknesses in um."""
    if "x" in text:
        d, n = text.split("x")
        return (float(d),) * int(n)
    return tuple(float(v) for v in text.split(","))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="routercam", description="Color routers behind a camera lens: design and test.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("design", help="optimize the layer patterns and shift coefficients")
    d.add_argument("config", help="JSON with fields of routercam.design.DesignConfig")
    d.add_argument("out")
    d.add_argument("--init", required=True, help="npz with theta [L, N, N] (and a, beta), or a number for a uniform start")
    d.add_argument("--device", default=None)
    s = sub.add_parser("search", help="random starts with a minimum feature, the better half going on after each rung")
    s.add_argument("config", help="JSON with fields of routercam.design.DesignConfig, with ste and clean_um")
    s.add_argument("out")
    s.add_argument("--starts", type=int, default=8, help="number of grey random starts")
    s.add_argument("--rungs", default="20,20,200", help="steps of each rung, comma separated")
    s.add_argument("--keep", type=float, default=0.5, help="share of the starts that goes on after a rung")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default=None)
    e = sub.add_parser("evaluate", help="standard test of a design and of the CFA")
    e.add_argument("design", help="best_binary.npz of a design run (mask, a)")
    e.add_argument("out", help="JSON with the color differences")
    e.add_argument("--crops", required=True, help="npz of the test crops")
    e.add_argument("--filters", required=True, help="CSV of the CFA filters")
    e.add_argument("--layers", default="0.25x16", help="layer thicknesses in um, top first: 0.25x16 or 0.25,0.5,...")
    e.add_argument("--spacer", type=float, default=1.25)
    e.add_argument("--focus-above", type=float, default=None,
                   help="lens focus above the top of the stack, um (default: 0.5 plus the focus of the design file)")
    e.add_argument("--period", type=float, default=2.0)
    e.add_argument("--map", action="store_true", help="the 71 field points of the sensor map instead of the five rings")
    e.add_argument("--ladder", action="store_true", help="the 29 exposures of the CFA curve instead of the six of the test")
    e.add_argument("--cfa-only", action="store_true", help="score the CFA alone (with --ladder: the CFA curve)")
    e.add_argument("--on-filters", action="store_true", help="also score the router behind the CFA filters")
    e.add_argument("--seeds", type=int, default=2, help="noise draws per field point and exposure")
    e.add_argument("--photodiode", default="plane", choices=("plane", "column", "volume", "dti"),
                   help="plane: the model of the paper; silicon: column (ideal isolation), volume (none), "
                        "dti (the trenches of --pixel)")
    e.add_argument("--cfa-model", default="ideal", choices=("ideal", "stack"),
                   help="ideal: the CFA of the paper; stack: microlens, dye filters and spacer solved like the router")
    e.add_argument("--pixel", default=None, help="JSON with fields of routercam.stacks.Pixel for the pixel under the router")
    e.add_argument("--cfa-pixel", default=None, help="JSON with fields of routercam.stacks.Pixel for the CFA pixel")
    e.add_argument("--lens", default=None, help="JSON prescription of a lens (routercam.lens) instead of the ideal pupil")
    e.add_argument("--half-diagonal", type=float, default=0.0, help="half diagonal of the sensor behind --lens, mm")
    e.add_argument("--focus-distance", type=float, default=0.0,
                   help="object plane that the lens of --lens is focused on, mm in front of the sensor (0: infinity)")
    e.add_argument("--layout-focus-distance", type=float, default=None,
                   help="focus distance for which the layers of the design were laid out (default: --focus-distance)")
    e.add_argument("--keep-transfer", default=None, help="folder that receives the transfer functions in decoder form")
    e.add_argument("--noise", default="", help=NOISE_HELP)
    e.add_argument("--device", default=None)
    e.add_argument("--chunks", type=int, default=1,
                   help="batches of the solves of one field point; more batches use less GPU memory")
    g = sub.add_parser("gain", help="exposure gains of a test against the CFA curve")
    g.add_argument("test", help="JSON written by routercam evaluate for the design")
    g.add_argument("curve", help="JSON written by routercam evaluate --ladder --cfa-only")
    m = sub.add_parser("metrics", help="chart color accuracy, luminance SNR, SNR10 and MTF50 of saved transfer functions")
    m.add_argument("sensors", nargs="+", help="npz files with H and H0 in decoder form (routercam evaluate --keep-transfer)")
    m.add_argument("--chart", required=True, help="CSV of the 24 ColorChecker reflectances (wavelength_nm, 24 columns)")
    m.add_argument("--noise", default="", help=NOISE_HELP)
    m.add_argument("--exposures", default="160,2560", help="exposures of the chart, photons per unit cell")
    n = sub.add_parser("lens", help="a phone lens with a chosen number of elements: starting prescription and optimization")
    n.add_argument("out", help="JSON prescription (routercam.lens) to write; its history goes beside it")
    n.add_argument("--elements", type=int, default=5, help="plastic aspheric elements, each a group of its own")
    n.add_argument("--half-diagonal", type=float, default=3.0, help="half diagonal of the sensor, mm")
    n.add_argument("--fno", type=float, default=2.0)
    n.add_argument("--half-field", type=float, default=38.0, help="half field of view, deg (sets the focal length)")
    n.add_argument("--steps", type=int, default=600, help="steps of the optimization (0: the starting lens)")
    n.add_argument("--start", default=None, help="JSON prescription to optimize instead of the starting lens")
    n.add_argument("--surfaces", default=None,
                   help="JSON file of surfaces at their positions (routercam.lensdesign.read_surfaces) to start from")
    u = sub.add_parser("gui", help="graphical interface in the browser: lens, sensor, pixel, pupil and a design run")
    u.add_argument("path", nargs="?", default=None,
                   help="run folder of routercam design (it may be running), or a design file (mask and a, or theta)")
    u.add_argument("--layers", default=None,
                   help="layer thicknesses of a design file in um, top first: 0.25x16 or 0.25,0.5,...")
    u.add_argument("--lens", default=None,
                   help="JSON prescription of a lens, or phone, triplet or doublet for the examples of routercam.lens "
                        "(default: the lens of the run, else phone)")
    u.add_argument("--half-diagonal", type=float, default=None,
                   help="half diagonal of the sensor, mm (default: that of the example lens or of the run)")
    u.add_argument("--port", type=int, default=8765, help="port of the page on 127.0.0.1 (default: 8765)")
    u.add_argument("--threads", type=int, default=None,
                   help="CPU threads of the solver that the page runs (default: half of the logical processors, at most 4)")
    u.add_argument("--no-browser", action="store_true", help="do not open the page in the browser")
    args = ap.parse_args(argv)

    if args.cmd == "design":
        from .design import DesignConfig, run
        cfg = json.loads(open(args.config, encoding="utf8").read())
        cfg = DesignConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()})
        init = float(args.init) if args.init.replace(".", "", 1).isdigit() else args.init
        best = run(cfg, args.out, init=init, device=args.device)
        print("best", best)
    elif args.cmd == "search":
        from .design import DesignConfig
        from .search import search
        cfg = json.loads(open(args.config, encoding="utf8").read())
        cfg = DesignConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()})
        name, score = search(cfg, args.out, starts=args.starts, rungs=tuple(int(v) for v in args.rungs.split(",")),
                             keep=args.keep, seed=args.seed, device=args.device)
        print("best", name, score)
    elif args.cmd == "evaluate":
        from . import gain as G
        from .evaluate import RINGS, evaluate
        z = np.load(args.design)
        if "mask" not in z.files:
            sys.exit("evaluate takes best_binary.npz of a design run (mask [L, N, N] and a [L])")
        from .filters import load_filters
        from .stacks import Pixel

        def pixel(path, **default):
            if path is None:
                return None
            d = {**default, **json.load(open(path, encoding="utf8"))}
            if isinstance(d.get("filters"), str):
                d["filters"] = load_filters(d["filters"])
            return Pixel(**d)
        optics = None
        if args.lens:
            from .lens import Lens
            from .pupil import LensOptics
            layout = args.layout_focus_distance
            optics = LensOptics(Lens.from_json(args.lens), args.half_diagonal, focus_mm=args.focus_distance or math.inf,
                                layout_focus_mm=None if layout is None else layout or math.inf)
        fields = G.map_points() if args.map else RINGS
        weights = [1.0] * len(fields) if args.map else G.RING_W
        exposures = G.CFA_EXPOSURES if args.ladder else G.EXPOSURES
        res = evaluate(z["mask"], z["a"], _layers(args.layers), args.crops, args.filters, fields=fields, weights=weights,
                       exposures=exposures, spacer_um=args.spacer, period_um=args.period, seeds=args.seeds,
                       focus_above_um=0.5 + (float(z["focus"]) if "focus" in z.files else 0.0)
                       if args.focus_above is None else args.focus_above,
                       cfa_only=args.cfa_only, filters_on_router=args.on_filters, skip_failed=args.map, device=args.device,
                       photodiode=args.photodiode, cfa_model=args.cfa_model, keep_transfer=args.keep_transfer,
                       noise=args.noise or None, pixel=pixel(args.pixel, spacer_um=args.spacer), chunks=args.chunks,
                       cfa_pixel=pixel(args.cfa_pixel, microlens=True, filters=args.filters), optics=optics)
        with open(args.out, "w", encoding="utf8") as fh:
            json.dump(res, fh)
        print({k: np.round(v, 3).tolist() for k, v in res.items() if k.startswith("de_") or k == "gain_db"})
    elif args.cmd == "gain":
        from . import gain as G
        s = G.summarize(json.load(open(args.test, encoding="utf8")), json.load(open(args.curve, encoding="utf8")))
        print("exposure        " + " ".join(f"{p:8g}" for p in G.EXPOSURES) + "    mean")
        print("dE router       " + " ".join(f"{v:8.2f}" for v in s["de_router"]))
        print("dE CFA          " + " ".join(f"{v:8.2f}" for v in s["de_cfa"]))
        print("gain            " + " ".join(f"{v:8.2f}" for v in s["gain"]) + f"  {s['gain_mean']:6.2f}")
        for c, r in zip(G.RING_CRA, s["ring_gain"]):
            print(f"gain {c:5.1f} deg  " + " ".join(f"{v:8.2f}" for v in r))
    elif args.cmd == "metrics":
        import torch
        from .constants import load as load_constants
        from .decoder import sensor_noise
        from .metrics import Camera, load_chart
        chart = load_chart(args.chart)
        noise = sensor_noise(args.noise or None)
        phis = [float(v) for v in args.exposures.split(",")]
        print("sensor" + "".join(f"  dE00 patch@{p:g}  dE00 pixel@{p:g}" for p in phis) + "  YSNR@40 dB  SNR10  MTF50")
        for f in args.sensors:
            z = np.load(f)
            cam = Camera(load_constants(1.0), torch.as_tensor(z["H"]), torch.as_tensor(z["H0"]), noise).calibrate(chart)
            de = [cam.chart_de(chart, p) for p in phis]
            print(f + "".join(f"  {a:14.2f}  {b:14.2f}" for a, b in de) +
                  f"  {20 * np.log10(cam.ysnr([40.0])[0]):10.2f}  {cam.snr10():5.1f}  {cam.edge_sfr()[2]:5.3f}")
    elif args.cmd == "lens":
        from .lens import Lens, phone_sizes
        from .lensdesign import optimize, template
        if args.surfaces:
            from .lensdesign import read_surfaces
            lens, half, err = read_surfaces(args.surfaces)
            args.half_diagonal = half or args.half_diagonal
            print(f"{lens.name}: half diagonal {args.half_diagonal:g} mm, largest error of a fitted sag {err:.2e} mm")
        elif args.start:
            lens = Lens.from_json(args.start)
        else:
            lens = template(args.elements, args.half_diagonal, args.fno, args.half_field)
        hist = optimize(lens, args.half_diagonal, steps=args.steps, opening=1.0 if args.start or args.surfaces else 0.4,
                        log=lambda r: print(json.dumps(r)) if r["step"] % 20 == 0 or not r["taken"] else None)
        lens.to_json(args.out)
        if hist:
            print(f"opening reached: {hist[-1]['open']:.2f} of the stop and the field")
        with open(str(args.out).replace(".json", "") + "_history.json", "w", encoding="utf8") as fh:
            json.dump(hist, fh)
        for name, value, low, high in phone_sizes(lens, args.half_diagonal):
            print(f"{name}: {value:.3f} ({low:g} to {high:g}){'' if low <= value <= high else '  outside'}")
    elif args.cmd == "gui":
        import torch
        from .gui.model import Project, default_threads
        from .gui.server import serve
        torch.set_num_threads(args.threads or default_threads())
        project = Project()
        try:
            if args.path:
                project.open(args.path, _layers(args.layers) if args.layers else None)
            if args.lens:
                project.set_optics(args.lens, args.half_diagonal)
            elif args.half_diagonal:                        # the lens of the views on a sensor of that size
                project.half = args.half_diagonal
                project.set_lens(project.lens)
        except (OSError, ValueError, TypeError, KeyError) as ex:
            sys.exit(f"routercam gui: {ex}")
        try:
            serve(project, args.port, not args.no_browser)
        except OSError:
            sys.exit(f"routercam gui: cannot listen on port {args.port}; choose another with --port")
    return 0


if __name__ == "__main__":
    sys.exit(main())
