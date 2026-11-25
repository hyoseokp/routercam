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
color differences per field point), lens.json (the lens, when it is optimized with the router).

The defaults are the model of the paper.  The settings photodiode, pixel, cfa_model, cfa_pixel, noise and lens design the
router for a silicon pixel (stacks.Pixel), against a CFA pixel solved like it, with the noise of a given sensor and behind a
given lens (routercam.lens); with lens_lr > 0 the lens variables are updated with the router.
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import pattern as PT
from . import stacks
from .constants import load as load_constants
from .decoder import Decoder
from .evaluate import sensor_problem, sensor_transfer, solve_sensor
from .filters import load_filters
from .materials import permittivity
from .objective import EXPOSURES, GainObjective, bayer_penalty, cfa_table
from .pupil import NA, IdealOptics, LensOptics, design_pool, shift_tangent, strata
from .scenes import load_crops
from .solver import WAVELENGTHS_NM, MaterialStackSolver, StackSolver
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
    noise: dict = dataclasses.field(default_factory=dict)   # fields of routercam.decoder.SensorNoise (full_well, dark_current, ...)
    photodiode: str = "plane"                      # "plane" (the paper), or silicon: "column" (isolated) or "volume" (not)
    pixel: dict = dataclasses.field(default_factory=dict)       # fields of routercam.stacks.Pixel for the layers under the router
    cfa_model: str = "ideal"                       # "ideal" (the paper) or "stack": the CFA pixel solved like the router
    cfa_pixel: dict = dataclasses.field(default_factory=dict)   # fields of stacks.Pixel for the CFA pixel
    lens: str = ""                                 # JSON prescription of a lens (routercam.lens); empty: the ideal pupil
    half_diagonal_mm: float = 0.0                  # half diagonal of the sensor behind that lens
    cra_corner: float = 25.0                       # nominal chief-ray angle of the sensor corner (places the field points)
    lens_lr: float = 0.0                           # > 0: learning rate of the lens variables, optimized with the router
    lens_variables: tuple = ("curvature",)         # which lens variables (routercam.lens.Lens.variables)
    design_crops: str = ""                         # npz of the design crops (routercam.scenes)
    filters: str = ""                              # CSV of the filters of the CFA inside the objective (routercam.filters)

    @property
    def pixel_um(self):
        return self.period_um / 2

    def heights(self):
        """Height of each layer center above the photodiode plane: the shift coefficients of a new stack."""
        d = list(self.layers_um)
        return np.array([self.spacer_um + sum(d[j + 1:]) + d[j] / 2 for j in range(len(d))])


def filtered(cfg, theta):
    """Filtered, symmetric densities [L, N, N] of the design variables theta under the settings cfg."""
    px = cfg.period_um / cfg.grid
    if cfg.linewidth_um > 0:
        f = torch.stack([PT.conic_filter(t, cfg.linewidth_um / px) for t in theta])
    else:
        f = torch.stack([PT.gaussian_filter(t, cfg.filter_sigma_um / px) for t in theta])
    return PT.symmetrize(f)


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
        self.dec = Decoder(self.const, cubes, white, device=self.dev, single=True, chunk=25, noise=cfg.noise or None)
        self.filters = load_filters(cfg.filters)
        self.paper = cfg.photodiode == "plane" and not cfg.pixel
        if cfg.photodiode not in ("plane", "column", "volume"):
            raise ValueError('the design takes photodiode "plane", "column" or "volume"; test a design with "dti"')

        def pixel(d, **default):
            d = {**default, **d}
            if isinstance(d.get("filters"), str):
                d["filters"] = load_filters(d["filters"])
            return stacks.Pixel(**d)
        self.pixel = pixel(cfg.pixel, spacer_um=cfg.spacer_um)
        if self.pixel.microlens:
            raise ValueError("microlenses above the router are not part of the design stack")
        self.cfa_pixel = pixel(cfg.cfa_pixel, **{**dataclasses.asdict(self.pixel), "microlens": True, "filters": self.filters,
                                                 "spacer_um": 0.2})
        self.lens, self.lens_vars = None, {}
        if cfg.lens:
            from .lens import Lens
            saved = self.out / "lens.json"
            self.lens = Lens.from_json(saved if cfg.lens_lr > 0 and saved.exists() else cfg.lens)
            if cfg.lens_lr > 0:
                self.lens_vars = self.lens.variables(tuple(cfg.lens_variables))
            self.optics = LensOptics(self.lens, cfg.half_diagonal_mm, cfg.cra_corner)
        else:
            self.optics = IdealOptics(cfg.na)
        self.fields = design_pool(cfg.pool)
        self.strata = strata(self.fields, cfg.split_deg)
        self.lr_scale = cfg.lr_scale if cfg.lr_scale is not None else 0.4 / float(np.mean(cfg.layers_um))

    def filtered(self, theta):
        """Filtered, symmetric densities [L, N, N]."""
        return filtered(self.cfg, theta)

    def cached(self, name, point, make):
        """A tensor of a field point from the cache folder, or made and stored there (no cache while the lens changes)."""
        if self.lens_vars:
            return make()
        f = self.cache / f"{name}_{point[0]:.4f}_{point[1]:.4f}.pt"
        if f.exists():
            return torch.load(f, weights_only=True).to(self.dev)
        x = make()
        torch.save(x.cpu(), f)
        return x

    def build(self, point, ds=None):
        """Solver, transfer model and objective at a field point (the unpatterned field and the CFA cached on disk)."""
        c = self.cfg
        ds = ds or c.ds
        ps = self.optics.sample(point, ds, WAVELENGTHS_NM)
        kw = dict(period_um=c.period_um, grid=c.grid, orders=c.orders, device=self.dev, chunks=c.chunks)
        C = self.const

        def paper_model():
            s = StackSolver(ps.sx, ps.sy, c.layers_um, spacer_um=c.spacer_um, **kw)
            e = self.cached("empty", point, s.empty_amplitudes)
            return s, e, TransferModel(ps.sx, ps.sy, ps.iv, ps.jv, ds, ps.cra, s.wavelengths_nm, c.orders, e, self.dz, C["KX"],
                                       C["KY"], c.spacer_um, c.period_um, weights=ps.weights, phase=ps.phase)
        qe = None
        if self.paper:
            solver, empty, tm = paper_model()
        else:                                               # the router on the fixed layers of the pixel, silicon below
            below = dataclasses.replace(self.pixel, dti_depth_um=0.0)
            st = stacks.build(below, c.grid, c.period_um, None, shift_tangent(ps.cra, ps.az), True)
            solver = StackSolver(ps.sx, ps.sy, c.layers_um, spacer_um=0.0, below=(st.materials, st.layers),
                                 eps_out=permittivity("Si"), **kw)
            height = sum(c.layers_um) + st.height
            rmats, rlayers = stacks.reference(height, self.pixel.arc)
            ref = MaterialStackSolver(ps.sx, ps.sy, rmats, permittivity("Si"), **kw)
            empty = self.cached("empty_si", point, lambda: ref.field(rlayers))
            tm = TransferModel(ps.sx, ps.sy, ps.iv, ps.jv, ds, ps.cra, solver.wavelengths_nm, c.orders, empty,
                               -(height + c.focus_above_um), C["KX"], C["KY"], 0.0, c.period_um, photodiode=c.photodiode,
                               si_depth_um=self.pixel.si_depth_um, weights=ps.weights, phase=ps.phase)
            qe = tm.qe

        def cfa():
            with torch.no_grad():
                if c.cfa_model == "ideal":
                    _, e, t = (solver, empty, tm) if self.paper else paper_model()
                    return cfa_table(self.dec, *t.cfa(e, self.filters), c.exposures)
                pr = sensor_problem(ps, self.cfa_pixel, c.grid, None, c.photodiode, c.period_um, c.orders, c.focus_above_um,
                                    self.dev, c.chunks)
                amps, aux = solve_sensor(pr)
                H, H0, q, _ = sensor_transfer(pr, amps, pr.ref_solver.field(pr.ref_layers), C, aux)
                return cfa_table(self.dec, H, H0, c.exposures, q)
        obj = GainObjective(self.dec, self.cached("cfa", point, cfa), c.exposures, c.floor_db, qe=qe)
        return solver, tm, obj

    def tangent(self, point):
        """tan(theta_0) (cos psi, sin psi) of a field point, from the chief ray of the optics."""
        if self.lens is None:
            return shift_tangent(*point)
        with torch.no_grad():
            ps = self.optics.sample(point, self.cfg.ds, WAVELENGTHS_NM)
        return shift_tangent(ps.cra, ps.az)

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
                r = (PT.shift_continuous(fil, a, self.tangent(p), self.px) > 0.5).float()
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
    lens_params = list(D.lens_vars.values())
    if lens_params:
        opt.add_param_group(dict(params=lens_params, lr=0.0))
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
        if lens_params:
            opt.param_groups[2]["lr"] = cfg.lens_lr * warm * e_scale
        opt.zero_grad()
        idx = [int(rng.choice(s)) for s in D.strata]
        vals, bad, rec, last = [], None, {}, None
        for i in idx:
            p = D.fields[i]
            solver, tm, obj = D.build(p)
            rho = PT.project(PT.shift_continuous(D.filtered(theta), a, D.tangent(p), D.px), beta)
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
            for q in lens_params:                           # the backward pass of the objective gave +dJ/d(lens)
                if q.grad is not None:
                    q.grad.neg_().div_(len(idx)).nan_to_num_(0.0)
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
        if lens_params:
            D.lens.to_json(D.out / "lens.json")
        log(json.dumps({q: v for q, v in row.items() if q not in ("fields", "a")}))
    return best
