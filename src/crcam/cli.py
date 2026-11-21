"""Command line: crcam design | evaluate | gain.

  crcam design CONFIG.json OUT_DIR [--init START.npz | --init 0.5] [--device cpu]
  crcam evaluate DESIGN.npz OUT.json --crops TEST.npz --filters CFA.csv [--layers 0.25x16] [--map] [--ladder] [--cfa-only]
  crcam gain DESIGN_TEST.json CFA_CURVE.json
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _layers(text):
    """"0.25x16" or "0.25,0.25,0.5" -> tuple of thicknesses in um."""
    if "x" in text:
        d, n = text.split("x")
        return (float(d),) * int(n)
    return tuple(float(v) for v in text.split(","))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="crcam", description="Color routers behind a camera lens: design and test.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("design", help="optimize the layer patterns and shift coefficients")
    d.add_argument("config", help="JSON with fields of crcam.design.DesignConfig")
    d.add_argument("out")
    d.add_argument("--init", required=True, help="npz with theta [L, N, N] (and a, beta), or a number for a uniform start")
    d.add_argument("--device", default=None)
    e = sub.add_parser("evaluate", help="standard test of a design and of the CFA")
    e.add_argument("design", help="best_binary.npz of a design run (mask, a)")
    e.add_argument("out", help="JSON with the color differences")
    e.add_argument("--crops", required=True, help="npz of the test crops")
    e.add_argument("--filters", required=True, help="CSV of the CFA filters")
    e.add_argument("--layers", default="0.25x16", help="layer thicknesses in um, top first: 0.25x16 or 0.25,0.5,...")
    e.add_argument("--spacer", type=float, default=1.25)
    e.add_argument("--period", type=float, default=2.0)
    e.add_argument("--map", action="store_true", help="the 71 field points of the sensor map instead of the five rings")
    e.add_argument("--ladder", action="store_true", help="the 29 exposures of the CFA curve instead of the six of the test")
    e.add_argument("--cfa-only", action="store_true", help="score the CFA alone (with --ladder: the CFA curve)")
    e.add_argument("--on-filters", action="store_true", help="also score the router behind the CFA filters")
    e.add_argument("--seeds", type=int, default=2, help="noise draws per field point and exposure")
    e.add_argument("--device", default=None)
    g = sub.add_parser("gain", help="exposure gains of a test against the CFA curve")
    g.add_argument("test", help="JSON written by crcam evaluate for the design")
    g.add_argument("curve", help="JSON written by crcam evaluate --ladder --cfa-only")
    args = ap.parse_args(argv)

    if args.cmd == "design":
        from .design import DesignConfig, run
        cfg = json.loads(open(args.config, encoding="utf8").read())
        cfg = DesignConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()})
        init = float(args.init) if args.init.replace(".", "", 1).isdigit() else args.init
        best = run(cfg, args.out, init=init, device=args.device)
        print("best", best)
    elif args.cmd == "evaluate":
        from . import gain as G
        from .evaluate import RINGS, evaluate
        z = np.load(args.design)
        if "mask" not in z.files:
            sys.exit("evaluate takes best_binary.npz of a design run (mask [L, N, N] and a [L])")
        fields = G.map_points() if args.map else RINGS
        weights = [1.0] * len(fields) if args.map else G.RING_W
        exposures = G.CFA_EXPOSURES if args.ladder else G.EXPOSURES
        res = evaluate(z["mask"], z["a"], _layers(args.layers), args.crops, args.filters, fields=fields, weights=weights,
                       exposures=exposures, spacer_um=args.spacer, period_um=args.period, seeds=args.seeds,
                       cfa_only=args.cfa_only,
                       filters_on_router=args.on_filters, skip_failed=args.map, device=args.device)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
