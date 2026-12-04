"""Search over random starts with a minimum feature: several grey random starts, each a straight-through design run, and
after every rung of steps the better part of them goes on (successive halving) until one is left.

With ste and clean_um every step of every start solves a binary pattern that keeps the minimum feature, so the scores of the
starts can be compared at any step, and the start that wins is a design that can be made as it stands.  A start is a grey
density 0.5 + m + s z, with z a mirror-symmetric random field smoothed at the scale of the density filter and m spread
over the starts, so that their thresholded patterns differ in topology and in the share of SiN.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import pattern as PT
from .design import DesignConfig, run

SHIFTS = (-0.15, 0.05)                  # range of m over the starts: from sparse to dense thresholded patterns


def random_start(cfg: DesignConfig, seed, shift=0.0, amplitude=0.25):
    """Grey random densities [L, N, N]: 0.5 + shift + amplitude z, z a symmetric random field of unit variance smoothed
    by a conic filter of the radius of the design filter (linewidth_um, else clean_um)."""
    L, N = len(cfg.layers_um), cfg.grid
    radius = (cfg.linewidth_um or cfg.clean_um) / (cfg.period_um / N)
    if radius <= 0:
        raise ValueError("a search needs a minimum feature: linewidth_um or clean_um")
    g = torch.Generator().manual_seed(int(seed))
    z = PT.symmetrize(torch.stack([PT.conic_filter(t, radius) for t in torch.randn(L, N, N, generator=g)]))
    z = (z - z.mean((1, 2), keepdim=True)) / z.std((1, 2), keepdim=True)
    return (0.5 + shift + amplitude * z).clamp(0.0, 1.0).numpy()


def last_score(folder, steps):
    """The last score of a run folder evaluated before the given number of steps (with the penalty of the detail crops
    when there is one)."""
    f = Path(folder) / "history.json"
    rows = [r for r in json.loads(f.read_text()) if "score" in r and r["step"] < steps] if f.exists() else []
    return float(rows[-1].get("score_net", rows[-1]["score"])) if rows else -math.inf


def search(cfg: DesignConfig, out_dir, starts=8, rungs=(20, 20, 200), keep=0.5, seed=0, device=None, log=print):
    """Run the search in out_dir (one run folder per start, one cache for all); resumes where it stopped.  rungs: steps
    of each rung; after each but the last, the best round(n keep) of the n starts left go on (at least one).
    Writes search.json: every start with its scores at the ends of the rungs, and the best one."""
    if not cfg.ste or cfg.clean_um <= 0:
        raise ValueError("a search compares its starts at any step: it needs ste and clean_um > 0")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1))
    lo, hi = SHIFTS
    rows = []
    for k in range(starts):
        shift = lo + (hi - lo) * k / max(starts - 1, 1)
        f = out / f"s{k:02d}" / "start.npz"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, theta=random_start(cfg, seed * 1000 + k, shift))
        rows.append(dict(name=f.parent.name, seed=seed * 1000 + k, shift=round(shift, 4), scores=[]))
    alive, total = list(range(starts)), 0
    for i, n in enumerate(rungs):
        total += n
        c = dataclasses.replace(cfg, steps=total)
        for k in alive:
            folder = out / rows[k]["name"] / "run"
            try:
                run(c, folder, init=str(out / rows[k]["name"] / "start.npz"), device=device, log=lambda *a: None,
                    cache=out / "cache")
            except RuntimeError as ex:                  # a start that fails is left behind, the others go on
                log(json.dumps(dict(start=rows[k]["name"], failed=str(ex)[:120])))
            rows[k]["scores"].append(last_score(folder, total))
            log(json.dumps(dict(rung=i, steps=total, start=rows[k]["name"], score=round(rows[k]["scores"][-1], 4))))
        alive.sort(key=lambda k: rows[k]["scores"][-1], reverse=True)
        if i < len(rungs) - 1:
            alive = alive[:max(1, round(len(alive) * keep))]
        best = rows[alive[0]]
        (out / "search.json").write_text(json.dumps(dict(rungs=list(rungs), keep=keep, alive=[rows[k]["name"] for k in alive],
                                                         best=best["name"], starts=rows), indent=1))
    return best["name"], best["scores"][-1]
