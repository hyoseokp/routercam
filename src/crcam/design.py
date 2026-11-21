"""Design loop: the layer patterns and their shift coefficients optimized together for the gain over the CFA.

Each layer is a continuous density theta_j on the grid, smoothed by a Gaussian filter (or, with a minimum linewidth, a conic
filter with the geometric length-scale penalty), made mirror symmetric (pattern.symmetrize), moved at the field point by
-a_j tan(theta_0) along the azimuth (shift theorem, so that a_j receives a gradient) and projected by tanh of steepness beta.
Each step takes two field points of the design pool, one with theta_c <= 9 deg and one beyond, and the mean of the objective
(objective.GainObjective, minus the Bayer-order penalty) over them.  Adam updates theta and a together; beta rises by a factor
when the objective stops rising.  A step whose value or gradient is not finite, or whose stack transmits more than it
receives, is not taken; the step after it starts from the last accepted pattern with half the learning rate.

Files in the output folder: history.json (one row per step), theta.npz (theta, a, step, beta; the run resumes from it),
best_theta.npz and best_binary.npz (thresholded pattern) of the best evaluation, cache/ (unpatterned-stack fields and CFA
color differences per field point).
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import pattern as PT
from .constants import load as load_constants
from .decoder import Decoder
from .filters import load_filters
from .objective import EXPOSURES, GainObjective, bayer_penalty, cfa_table
from .pupil import NA, design_pool, pupil_grid, shift_tangent, strata
from .scenes import load_crops
from .solver import StackSolver
from .transfer import TransferModel


@dataclasses.dataclass
class DesignConfig:
    """Settings of a design run (lengths in um, angles in degrees, exposures in photons per unit cell)."""
    layers_um: tuple = (0.25,) * 16                # thickness of each patterned layer, top first
    spacer_um: float = 1.25                        # SiO2 between the last layer and the photodiode plane
    period_um: float = 2.0                         # 2 x 2 pixel unit
    grid: int = 128                                # pattern samples per period and axis
    orders: int = 8                                # Fourier orders per axis
    ds: float = 0.08                               # pupil grid spacing in direction sine
    na: float = NA
    focus_above_um: float = 0.5                    # lens focus above the top of the stack
    steps: int = 60
    pool: int = 24                                 # field points spread over the sensor, plus three near the center
    split_deg: float = 9.0                         # chief-ray angle that separates the two strata of the pool
    seed: int = 1
    filter_sigma_um: float = 0.020                 # Gaussian density filter
    linewidth_um: float = 0.0                      # > 0: conic filter of this radius and the length-scale penalty
    linewidth_weight: float = 5000.0
    linewidth_ramp: int = 20                       # steps over which the penalty weight rises to linewidth_weight
    beta0: float = 64.0                            # at least this, or the beta stored with the start pattern
    beta_factor: float = 1.3
    beta_max: float = 256.0
    lr_scale: float | None = None                  # density learning rate min(0.05, lr_scale / beta); None: 0.4 um / layer
    lr_a: float = 0.005                            # learning rate of the shift coefficients
    a_max: float = 5.0                             # upper bound of the shift coefficients (lower bound 0)
    eval_every: int | None = None                  # evaluate the thresholded design every so many steps (None: at the end)
    eval_stride: int = 3                           # evaluate at every eval_stride-th point of the pool
    exposures: tuple = EXPOSURES
    floor_db: float | None = 0.0
    bayer_weight: float = 1.0
    chunks: int = 1                                # batches of solves per field point (memory only)
    design_crops: str = ""                         # npz of the design crops (crcam.scenes)
    filters: str = ""                              # CSV of the filters of the CFA inside the objective (crcam.filters)

    @property
    def pixel_um(self):
        return self.period_um / 2

    def heights(self):
        """Height of each layer center above the photodiode plane: the shift coefficients of a new stack."""
        d = list(self.layers_um)
        return np.array([self.spacer_um + sum(d[j + 1:]) + d[j] / 2 for j in range(len(d))])


class Design:
    """State and pieces of one design run."""

    def __init__(self, cfg: DesignConfig, out_dir, device=None):
        self.cfg = cfg
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache = self.out / "cache"
        self.cache.mkdir(exist_ok=True)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.L, self.N = len(cfg.layers_um), cfg.grid
        self.px = cfg.period_um / cfg.grid
        self.dz = -(cfg.spacer_um + sum(cfg.layers_um) + cfg.focus_above_um)
        self.const = load_constants(cfg.pixel_um)
        cubes, white, _, _ = load_crops(cfg.design_crops)
        self.dec = Decoder(self.const, cubes, white, device=self.dev, single=True, chunk=25)
        self.filters = load_filters(cfg.filters)
        self.fields = design_pool(cfg.pool)
        self.strata = strata(self.fields, cfg.split_deg)
        self.lr_scale = cfg.lr_scale if cfg.lr_scale is not None else 0.4 / float(np.mean(cfg.layers_um))

    def filtered(self, theta):
        """Filtered, symmetric densities [L, N, N]."""
        c = self.cfg
        if c.linewidth_um > 0:
            f = torch.stack([PT.conic_filter(theta[j], c.linewidth_um / self.px) for j in range(self.L)])
        else:
            f = torch.stack([PT.gaussian_filter(theta[j], c.filter_sigma_um / self.px) for j in range(self.L)])
        return PT.symmetrize(f)

    def build(self, point, ds=None):
        """Solver, transfer model and objective at a field point (the unpatterned field and the CFA cached on disk)."""
        c = self.cfg
        ds = ds or c.ds
        sx, sy, iv, jv = pupil_grid(*point, ds, c.na)
        solver = StackSolver(sx, sy, c.layers_um, period_um=c.period_um, grid=c.grid, orders=c.orders, spacer_um=c.spacer_um,
                             device=self.dev, chunks=c.chunks)
        tag = f"{point[0]:.4f}_{point[1]:.4f}"
        f_empty, f_cfa = self.cache / f"empty_{tag}.pt", self.cache / f"cfa_{tag}.pt"
        if f_empty.exists():
            empty = torch.load(f_empty, weights_only=True).to(self.dev)
        else:
            empty = solver.empty_amplitudes()
            torch.save(empty.cpu(), f_empty)
        tm = TransferModel(sx, sy, iv, jv, ds, point[0], solver.wavelengths_nm, c.orders, empty, self.dz, self.const["KX"],
                           self.const["KY"], c.spacer_um, c.period_um)
        if f_cfa.exists():
            cfa = torch.load(f_cfa, weights_only=True).to(self.dev)
        else:
            cfa = cfa_table(self.dec, *tm.cfa(empty, self.filters), c.exposures)
            torch.save(cfa.cpu(), f_cfa)
        obj = GainObjective(self.dec, cfa, c.exposures, c.floor_db)
        return solver, tm, obj

    def objective(self, tm, obj, step, record):
        """Function of the amplitudes: J minus the Bayer-order penalty; record receives the largest transmission."""
        def f(amps):
            H, H0, T = tm(amps)
            record["tmax"] = max(record.get("tmax", 0.0), float(T.max()))
            return obj(H, H0, step) - bayer_penalty(H0, self.filters, self.cfg.bayer_weight)
        return f

    def score(self, theta, a):
        """J of the thresholded design at every eval_stride-th point of the pool (all design crops)."""
        out, levels = [], []
        with torch.no_grad():
            fil = self.filtered(theta)
            for p in self.fields[::self.cfg.eval_stride]:
                solver, tm, obj = self.build(p)
                r = (PT.shift_continuous(fil, a, shift_tangent(*p), self.px) > 0.5).float()
                out.append(float(self.objective(tm, obj, None, {})(solver.amplitudes(r))))
                levels.append(obj.last.tolist())
        return out, levels


def run(cfg: DesignConfig, out_dir, init=None, device=None, log=print):
    """Run (or resume) a design.  init: npz with theta [L, N, N] and optionally a [L] and beta, or a number for a uniform
    start; the shift coefficients start at the heights of the layer centers if init has none."""
    D = Design(cfg, out_dir, device)
    dev, L, N = D.dev, D.L, D.N
    (D.out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1))
    beta = cfg.beta0
    if isinstance(init, (int, float)):
        theta = torch.full((L, N, N), float(init), device=dev)
        a = torch.as_tensor(D.cfg.heights(), device=dev, dtype=torch.float32)
    else:
        z = np.load(init)
        theta = torch.as_tensor(z["theta"], device=dev, dtype=torch.float32).reshape(L, N, N)
        a = torch.as_tensor(z["a"] if "a" in z.files else cfg.heights(), device=dev, dtype=torch.float32)
        if "beta" in z.files:
            beta = max(beta, float(z["beta"]))
    start, hist, best = 0, [], -1e30
    if (D.out / "theta.npz").exists():
        z = np.load(D.out / "theta.npz")
        theta, a = torch.as_tensor(z["theta"], device=dev), torch.as_tensor(z["a"], device=dev)
        start, beta = int(z["step"]) + 1, float(z["beta"])
        hist = json.loads((D.out / "history.json").read_text())
        done = [r for r in hist if "score" in r and (cfg.linewidth_um <= 0 or r.get("lam", 0) >= cfg.linewidth_weight)]
        best = max([r["score"] for r in done] + [-1e30])
    rng = np.random.default_rng(cfg.seed)
    prev = (theta.detach().clone(), a.detach().clone())
    theta.requires_grad_(True)
    a.requires_grad_(True)
    opt = torch.optim.Adam([dict(params=[theta], lr=0.0), dict(params=[a], lr=0.0)], betas=(0.9, 0.999))
    e_scale, nfail, hJ, beta_step = 1.0, 0, [], -99
    lw0 = None
    if start and cfg.linewidth_um > 0:
        lam_ = [r["lam"] for r in hist if "lam" in r]
        lw0 = start - int(round(lam_[-1] / cfg.linewidth_weight * cfg.linewidth_ramp)) if lam_ else None
    every = cfg.eval_every or cfg.steps
    for k in range(start, cfg.steps):
        t0 = time.perf_counter()
        warm = min(1.0, (k - start + 1) / 3)
        lr = min(0.05, D.lr_scale / beta) * warm * e_scale
        opt.param_groups[0]["lr"] = lr
        opt.param_groups[1]["lr"] = cfg.lr_a * warm * e_scale
        opt.zero_grad()
        idx = [int(rng.choice(s)) for s in D.strata]
        vals, bad, rec, last = [], None, {}, None
        for i in idx:
            p = D.fields[i]
            solver, tm, obj = D.build(p)
            rho = PT.project(PT.shift_continuous(D.filtered(theta), a, shift_tangent(*p), D.px), beta)
            try:
                v, g, _ = solver.value_and_grad(rho, D.objective(tm, obj, k, rec))
                rho.backward(gradient=-g)
                vals.append(v)
                last = obj.last
            except RuntimeError as ex:
                bad = str(ex)[:80]
            del solver, tm, obj, rho
            if bad:
                break
        finite = np.isfinite(vals).all() and bool(torch.isfinite(theta.grad).all()) and bool(torch.isfinite(a.grad).all())
        if not bad and not finite:
            bad = "non-finite value or gradient"
        if bad or rec.get("tmax", 0.0) > 1.001:
            log(json.dumps(dict(step=k, skipped=bad or f"transmission {rec['tmax']:.4f}")))
            with torch.no_grad():
                theta.copy_(prev[0])
                a.copy_(prev[1])
                nfail += 1
                if nfail >= 2:                         # the same pattern fails again: move it a little, more each time
                    g3 = torch.Generator(device=dev).manual_seed(1000 + k)
                    sig = cfg.filter_sigma_um / D.px
                    noise = torch.stack([PT.gaussian_filter(torch.randn(N, N, device=dev, generator=g3), sig) / 0.1
                                         for _ in range(L)])
                    theta.add_(0.004 * nfail * noise).clamp_(0.0, 1.0)
            e_scale *= 0.5
            hist.append(dict(step=k, beta=beta, skipped=True))
            (D.out / "history.json").write_text(json.dumps(hist))
            continue
        with torch.no_grad():
            theta.grad /= len(idx)
            a.grad /= len(idx)
        lam = 0.0
        if cfg.linewidth_um > 0:
            lw0 = k if lw0 is None else lw0
            lam = cfg.linewidth_weight * min(1.0, (k - lw0 + 1) / cfg.linewidth_ramp)
            fl = D.filtered(theta)
            pen = [PT.linewidth_penalty(fl[j], cfg.linewidth_um, beta, D.px) for j in range(L)]
            pen_s, pen_v = sum(s for s, _ in pen), sum(v for _, v in pen)
            (lam * (pen_s + pen_v)).backward()
        with torch.no_grad():                           # Adam momentum set to zero where the gradient changed sign
            st = opt.state.get(theta)
            if st and "exp_avg" in st:
                st["exp_avg"].mul_((st["exp_avg"] * theta.grad >= 0).to(theta.dtype))
        prev = (theta.detach().clone(), a.detach().clone())
        opt.step()
        e_scale, nfail = 1.0, 0
        with torch.no_grad():
            theta.clamp_(0.0, 1.0)
            a.clamp_(0.0, cfg.a_max)
        row = dict(step=k, beta=beta, lr=lr, J=float(np.mean(vals)), fields=[D.fields[i] for i in idx], tmax=rec.get("tmax"),
                   a=[round(float(v), 4) for v in a], gain_db=[round(float(v), 3) for v in last])
        if cfg.linewidth_um > 0:
            row.update(lam=lam, pen_s=float(pen_s), pen_v=float(pen_v))
        if (k + 1) % every == 0 or k == cfg.steps - 1:
            sc, lv = D.score(theta.detach(), a.detach())
            row.update(score=float(np.mean(sc)), worst=float(np.min(sc)), score_fields=[round(v, 3) for v in sc],
                       score_gain_db=np.round(np.mean(lv, 0), 3).tolist())
            if cfg.linewidth_um > 0:
                mask = (D.filtered(theta.detach()) > 0.5).cpu().numpy()
                row["violations"] = [PT.linewidth_violations(mask[j], 2 * cfg.linewidth_um, D.px) for j in range(L)]
            ramped = cfg.linewidth_um <= 0 or lam >= cfg.linewidth_weight
            if ramped and (row["score"] > best or not (D.out / "best_binary.npz").exists()):
                best = row["score"]
                with torch.no_grad():
                    mask = (D.filtered(theta) > 0.5).cpu().numpy()
                sv = dict(a=a.detach().cpu().numpy(), score=best, step=k)
                np.savez_compressed(D.out / "best_binary.npz", mask=mask, **sv)
                np.savez_compressed(D.out / "best_theta.npz", theta=theta.detach().cpu().numpy(), beta=beta, **sv)
        hJ.append(float(np.mean(vals)))                 # beta rises when the mean of the last six steps has stopped rising
        if len(hJ) >= 12 and k - beta_step >= 12:
            new, old = np.mean(hJ[-6:]), np.mean(hJ[-12:-6])
            if (0 <= new - old < 0.005 * abs(old) or k - beta_step >= 30) and beta < cfg.beta_max:
                beta, beta_step = min(beta * cfg.beta_factor, cfg.beta_max), k
        row["s"] = round(time.perf_counter() - t0, 2)
        hist.append(row)
        (D.out / "history.json").write_text(json.dumps(hist))
        np.savez_compressed(D.out / "theta.npz", theta=theta.detach().cpu().numpy(), a=a.detach().cpu().numpy(), step=k,
                            beta=beta)
        log(json.dumps({q: v for q, v in row.items() if q not in ("fields", "a")}))
    return best
