"""Design loop: the layer patterns and their shift coefficients optimized together for the gain over the CFA.

Each layer is a continuous density theta_j on the grid, smoothed by a Gaussian filter (or, with a minimum linewidth, a conic
filter with the geometric length-scale penalty), made mirror symmetric (pattern.symmetrize), moved at the field point by
-a_j tan(theta_0) along the azimuth (shift theorem, so that a_j receives a gradient) and projected by tanh of steepness beta.
Each step takes two field points of the design pool, one with theta_c <= 9 deg and one beyond, and the mean of the objective
(objective.GainObjective, minus the Bayer-order penalty) over them.  Adam updates theta and a together; beta rises by a factor
when the objective stops rising.  A step whose value or gradient is not finite, or whose stack transmits more than it
receives, is not taken; the step after it starts from the last accepted pattern with half the learning rate.

Four settings change how a step uses its gradients (the defaults are the loop of the paper).  field_order "cycle" goes
through the field points of each stratum in a shuffled order instead of drawing them anew, and fields_per_step takes more
of the second stratum per step: the gradients of the field points differ, and oppose each other once the pattern is nearly
binary.  beta_rule "pass" raises beta when the mean of the step objective over a pass of the second stratum is not above
that of the pass before by more than the standard error of the difference, which the means of six steps cannot tell from
the scatter between field points.  momentum_reset False keeps the Adam average of the gradient where its sign changed.
scalar_rate moves the shift coefficients, the gap and the focus in proportion to their gradient: an Adam step has the
same length for a weak slope as for a steep one.

The scenes of the design crops are mostly smooth, so the color difference on them hardly falls when fine detail is lost.
detail_crops names crops of fine detail that are scored apart at exposures with little noise: where the gain of the
router over the CFA on them lies under detail_floor_db, the objective is lowered by detail_weight dB per dB (the soft
floor of objective.merit without its mean).  The rows of history.json then hold detail_db, and an evaluation
score_detail_db and score_net, the score with that penalty, by which the best design is chosen.

Files in the output folder: history.json (one row per step), theta.npz (theta, a, step, beta; the run resumes from it),
best_theta.npz and best_binary.npz (thresholded pattern) of the best evaluation, cache/ (unpatterned-stack fields and CFA
color differences per field point), lens.json (the lens, when it is optimized with the router; the rows of history.json
then hold its focal length, f-number and variables after the step).

The defaults are the model of the paper.  The settings photodiode, pixel, cfa_model, cfa_pixel, noise and lens design the
router for a silicon pixel (stacks.Pixel), against a CFA pixel solved like it, with the noise of a given sensor and behind a
given lens (routercam.lens), focused at infinity or at focus_distance_mm; with lens_lr > 0 the lens variables are updated
with the router.  With focus_lr > 0 the height of the lens focus above the stack is a variable as well, and with
focus_range_um > 0 every step is taken at a focus drawn around it, so that the design holds over the focus error of a
camera; the CFA of the objective stays at its own focus.  With gap_lr > 0 the thickness of the SiO2 gap between the router
and the layers of a silicon pixel under it is a variable too: the solver has no gradient with respect to a thickness,
so every gap_every steps the objective is solved once more a little above and below the gap (GAP_STEP_UM).
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math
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


GAP_STEP_UM = 0.01          # half width of the central difference in the gap under the router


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
    focus_lr: float = 0.0                          # > 0: learning rate (um) of that height, optimized with the router
    focus_range_um: float = 0.0                    # > 0: every step draws a focus error within +- this range (um)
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
    beta_hold: int = 0                             # > 0: beta stays at its first value until the objective has stood still
                                                   # (the mean of six steps not 0.5 % above its best) for this many steps
    lr_scale: float | None = None                  # density learning rate min(0.05, lr_scale / beta); None: 0.4 um / layer
    lr_a: float = 0.005                            # learning rate of the shift coefficients
    shift_start: str = "height"                    # start of the shift coefficients: "height", the layer centers above the
                                                   # photodiodes (the paper), or "index", each layer under a router
                                                   # layer counted with 1.46 / its index (walk-off of the chief ray)
    gap_lr: float = 0.0                            # > 0: learning rate (um) of the SiO2 gap under the router (pixel.gap_um)
    gap_every: int = 5                             # its gradient is a central difference, taken every so many steps
    a_max: float = 5.0                             # upper bound of the shift coefficients (lower bound 0)
    fields_per_step: int = 2                       # field points per step: one of the first stratum, the others of the second
    field_order: str = "random"                    # "random": drawn anew at every step (the paper); "cycle": each stratum is
                                                   # gone through in a shuffled order, every point once per pass
    beta_rule: str = "steps"                       # "steps": the means of six steps (the paper); "pass": the mean over a pass
                                                   # of the second stratum against the pass before, within its standard error
    beta_passes: int = 3                           # with beta_rule "pass": beta rises after this many passes at the latest
    momentum_reset: bool = True                    # Adam momentum set to zero where the gradient changed sign (the paper)
    mean_free_steps: int = 0                       # > 0: for these first steps the mean of the gradient of each layer is
                                                   # taken out, so that a pattern grows instead of the whole layer at once
    widen_steps: int = 0                           # > 0: over these first steps the field points are drawn only up to a
                                                   # chief-ray angle that grows from the center to the corner
    widen_deg: float = 0.0                         # > 0: the field points are drawn only up to a chief-ray angle that starts
                                                   # at widen_from_deg and grows by this much each time the objective stands
                                                   # still (the test of beta_hold); beta stays at its start until the angle
                                                   # reaches the corner, and the shift coefficients while it is below split_deg
    widen_from_deg: float = 6.0
    beta_every: int = 0                            # > 0: once beta has risen, it rises again every this many steps
    stop_at_max: int = 0                           # > 0: the run ends at the first evaluation once this many steps have
                                                   # run at beta_max
    scalar_rate: float = 0.0                       # > 0: the shift coefficients, the gap and the focus take steps of this
                                                   # many um^2 per dB times the running mean of their gradient, no longer than
                                                   # lr_a, gap_lr and focus_lr, in place of Adam steps of those lengths
    ste: bool = False                              # straight-through: each step solves the thresholded pattern and takes the
                                                   # gradient of the projected one
    clean_um: float = 0.0                          # > 0: the thresholded pattern loses lines and gaps narrower than this (um)
    robust_um: float = 0.0                         # > 0: every step and evaluation also solves the pattern eroded and
                                                   # dilated by this much per edge (um), and the objective is the mean of
                                                   # the three
    eval_every: int | None = None                  # evaluate the thresholded design every so many steps (None: at the end)
    eval_stride: int = 3                           # evaluate at every eval_stride-th point of the pool
    exposures: tuple = EXPOSURES
    floor_db: float | None = 0.0
    bayer_weight: float = 1.0
    chunks: int = 1                                # batches of solves per field point (memory only)
    noise: dict = dataclasses.field(default_factory=dict)   # fields of decoder.SensorNoise (full_well, dark_current, ...)
    photodiode: str = "plane"                      # "plane" (the paper), or silicon: "column" (isolated) or "volume" (not)
    pixel: dict = dataclasses.field(default_factory=dict)       # fields of routercam.stacks.Pixel for the layers under the router
    cfa_model: str = "ideal"                       # "ideal" (the paper) or "stack": the CFA pixel solved like the router
    cfa_pixel: dict = dataclasses.field(default_factory=dict)   # fields of stacks.Pixel for the CFA pixel
    lens: str = ""                                 # JSON prescription of a lens (routercam.lens); empty: the ideal pupil
    half_diagonal_mm: float = 0.0                  # half diagonal of the sensor behind that lens
    cra_corner: float = 25.0                       # nominal chief-ray angle of the sensor corner (places the field points)
    focus_distance_mm: float = 0.0                 # > 0: that lens is focused on a plane this far from the sensor; 0: infinity
    lens_lr: float = 0.0                           # > 0: learning rate of the lens variables, optimized with the router
    lens_variables: tuple = ("curvature",)         # which lens variables (routercam.lens.Lens.variables)
    timing: bool = False                           # log the seconds of every phase of a step as it ends
    design_crops: str = ""                         # npz of the design crops (routercam.scenes)
    detail_crops: str = ""                         # npz of crops with fine detail (edges, gratings, texture), scored apart:
                                                   # the objective is lowered where the router falls behind the CFA on them
    detail_exposures: tuple = (2560.0, 10240.0)    # exposures of that score: little noise, the color difference is blur
    detail_floor_db: float = 0.0                   # the gain over the CFA on the detail crops that is asked for
    detail_weight: float = 3.0                     # dB of objective per dB that the detail gain lies under the floor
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
    return PT.symmetrize(torch.stack([density_filter(cfg, t) for t in theta]))


def density_filter(cfg, t):
    """The density filter of the settings on one pattern [N, N]: conic with a minimum linewidth, else Gaussian."""
    px = cfg.period_um / cfg.grid
    if cfg.linewidth_um > 0:
        return PT.conic_filter(t, cfg.linewidth_um / px)
    return PT.gaussian_filter(t, cfg.filter_sigma_um / px)


def edge_thresholds(cfg):
    """Thresholds (eroded, nominal, dilated) of the filtered density: those that move the edge of a filtered straight
    step inward and outward by robust_um; (0.5,) without robust_um."""
    if cfg.robust_um <= 0:
        return (0.5,)
    N, px = cfg.grid, cfg.period_um / cfg.grid
    step = torch.zeros(N, N, dtype=torch.float64)
    step[:N // 2] = 1.0                                  # solid for i < N/2, the edge at i = N/2 - 1/2
    prof = density_filter(cfg, step)[:, 0].numpy()
    x = np.arange(N) - (N / 2 - 0.5)
    sel = np.abs(x) < N / 4
    s = cfg.robust_um / px
    eroded = float(np.interp(-s, x[sel], prof[sel]))     # the level of the step profile s inside the solid
    return (eroded, 0.5, 1.0 - eroded)


class Design:
    """State and pieces of one design run."""

    def __init__(self, cfg: DesignConfig, out_dir, device=None, cache=None):
        self.cfg = cfg
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache = Path(cache) if cache else self.out / "cache"     # runs of the same settings may share one
        self.cache.mkdir(parents=True, exist_ok=True)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.L, self.N = len(cfg.layers_um), cfg.grid
        self.px = cfg.period_um / cfg.grid
        self.dz = -(cfg.spacer_um + sum(cfg.layers_um) + cfg.focus_above_um)
        self.defocus = None                             # um above focus_above_um: the focus of the next build
        self.seconds, self.say = {}, None               # seconds per phase since the last reset; a log for cfg.timing
        self.const = load_constants(cfg.pixel_um)
        cubes, white, _, _ = load_crops(cfg.design_crops)
        self.dec = Decoder(self.const, cubes, white, device=self.dev, single=True, chunk=25, noise=cfg.noise or None)
        self.dec_detail, self.score_detail = None, []
        if cfg.detail_crops:
            cubes, white, _, _ = load_crops(cfg.detail_crops)
            self.dec_detail = Decoder(self.const, cubes, white, device=self.dev, single=True, chunk=25, noise=cfg.noise or None)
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
        self.gap = float(self.pixel.gap_um)             # um: the gap under the router, the variable of gap_lr
        if cfg.gap_lr > 0 and self.paper:
            raise ValueError("gap_lr needs a pixel on silicon (photodiode column or volume): the gap is pixel.gap_um")
        self.lens, self.lens_vars = None, {}
        if cfg.lens:
            from .lens import Lens
            saved = self.out / "lens.json"
            self.lens = Lens.from_json(saved if cfg.lens_lr > 0 and saved.exists() else cfg.lens)
            if cfg.lens_lr > 0:
                self.lens_vars = self.lens.variables(tuple(cfg.lens_variables))
            self.optics = LensOptics(self.lens, cfg.half_diagonal_mm, cfg.cra_corner,
                                     focus_mm=cfg.focus_distance_mm or math.inf)
        else:
            self.optics = IdealOptics(cfg.na)
        self.fields = design_pool(cfg.pool)
        self.strata = strata(self.fields, cfg.split_deg)
        self.lr_scale = cfg.lr_scale if cfg.lr_scale is not None else 0.4 / float(np.mean(cfg.layers_um))
        self.etas = edge_thresholds(cfg)                # thresholds of the patterns that a step and an evaluation solve

    def filtered(self, theta):
        """Filtered, symmetric densities [L, N, N]."""
        return filtered(self.cfg, theta)

    def mask(self, fil, eta=0.5):
        """The binary pattern [L, N, N] of filtered densities: above the threshold eta, without the lines and gaps narrower
        than clean_um."""
        m = fil > eta
        if self.cfg.clean_um > 0:
            m = PT.open_close(m, self.cfg.clean_um / self.px)
        return m.to(fil.dtype)

    def binary(self, fil, a, t, eta=0.5):
        """The thresholded pattern [L, N, N] at a field point of shift tangent t: the shifted densities above eta, or with
        clean_um the cleaned pattern shifted."""
        if self.cfg.clean_um > 0:
            return (PT.shift_continuous(self.mask(fil, eta), a, t, self.px) > 0.5).to(fil.dtype)
        return (PT.shift_continuous(fil, a, t, self.px) > eta).to(fil.dtype)

    def pattern(self, theta, a, point, beta, eta=0.5):
        """The densities [L, N, N] that a step solves at a field point: the pattern projected at the threshold eta, or with
        ste the thresholded pattern, whose gradient is taken as that of the projected one."""
        fil = self.filtered(theta)
        t = self.tangent(point)
        soft = PT.project(PT.shift_continuous(fil, a, t, self.px), beta, eta)
        if not self.cfg.ste:
            return soft
        with torch.no_grad():
            hard = self.binary(fil, a, t, eta)
        return soft + (hard - soft).detach()

    @contextlib.contextmanager
    def clock(self, phase):
        """Adds the seconds of the block to self.seconds[phase] (with the GPU brought to rest before and after)."""
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            self.seconds[phase] = self.seconds.get(phase, 0.0) + dt
            if self.cfg.timing and self.say:
                self.say(f"time {phase} {dt:.2f} s")

    def cached(self, name, point, make, with_gap=False):
        """A tensor of a field point from the cache folder, or made and stored there (no cache while the lens changes,
        nor for a tensor that holds the gap under the router while that changes: with_gap)."""
        if self.lens_vars or (with_gap and self.cfg.gap_lr > 0):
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
        with self.clock("pupil"):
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
            with self.clock("model"):
                solver, empty, tm = paper_model()
        else:                                               # the router on the fixed layers of the pixel, silicon below
          with self.clock("model"):
            below = dataclasses.replace(self.pixel, dti_depth_um=0.0, gap_um=self.gap)
            st = stacks.build(below, c.grid, c.period_um, None, shift_tangent(ps.shift_cra, ps.az), True, under_router=True)
            solver = StackSolver(ps.sx, ps.sy, c.layers_um, spacer_um=0.0, below=(st.materials, st.layers),
                                 eps_out=permittivity("Si"), **kw)
            height = sum(c.layers_um) + st.height
            rmats, rlayers = stacks.reference(height, self.pixel.arc)
            ref = MaterialStackSolver(ps.sx, ps.sy, rmats, permittivity("Si"), **kw)
            empty = self.cached("empty_si", point, lambda: ref.field(rlayers), with_gap=True)
            tm = TransferModel(ps.sx, ps.sy, ps.iv, ps.jv, ds, ps.cra, solver.wavelengths_nm, c.orders, empty,
                               -(height + c.focus_above_um), C["KX"], C["KY"], 0.0, c.period_um, photodiode=c.photodiode,
                               si_depth_um=self.pixel.si_depth_um, weights=ps.weights, phase=ps.phase)
            qe = tm.qe

        solved = []                                         # transfer functions of the CFA: solved once for both tables

        def cfa(dec=self.dec, exposures=c.exposures):
            with torch.no_grad():
                if not solved and c.cfa_model == "ideal":
                    _, e, t = (solver, empty, tm) if self.paper else paper_model()
                    solved.append((*t.cfa(e, self.filters), None))
                elif not solved:
                    pr = sensor_problem(ps, self.cfa_pixel, c.grid, None, c.photodiode, c.period_um, c.orders,
                                        c.focus_above_um, self.dev, c.chunks)
                    amps, aux = solve_sensor(pr)
                    solved.append(sensor_transfer(pr, amps, pr.ref_solver.field(pr.ref_layers), C, aux)[:3])
                H, H0, q = solved[0]
                return cfa_table(dec, H, H0, exposures, q)
        with self.clock("cfa"):
            table = self.cached("cfa", point, cfa)
        obj = GainObjective(self.dec, table, c.exposures, c.floor_db, qe=qe)
        obj.detail = None
        if self.dec_detail is not None:                     # the gain on the detail crops: only what lies under its floor counts
            with self.clock("cfa"):
                fine = self.cached("cfa_detail", point, lambda: cfa(self.dec_detail, c.detail_exposures))
            obj.detail = GainObjective(self.dec_detail, fine, c.detail_exposures, c.detail_floor_db, k0=c.detail_weight, qe=qe,
                                       gain=0.0)
        tm.defocus = self.defocus
        return solver, tm, obj

    def start_shifts(self):
        """Shift coefficients of a new stack (um): the heights of the layer centers above the photodiodes, or for
        shift_start "index" on a silicon pixel the walk-off of the chief ray at small angles, in which a layer of index n
        counts with its thickness times 1.46 / n (a router layer as half SiN, half SiO2)."""
        c = self.cfg
        if c.shift_start not in ("height", "index"):
            raise ValueError('shift_start is "height" or "index"')
        if c.shift_start == "height" or self.paper:
            return c.heights()
        st = stacks.build(dataclasses.replace(self.pixel, dti_depth_um=0.0, gap_um=self.gap), c.grid, c.period_um, None,
                          (0.0, 0.0), True, under_router=True)
        index = [math.sqrt(complex(m(0.54) if callable(m) else m).real) for m in st.materials]
        n0 = math.sqrt(complex(permittivity("SiO2")(0.54)).real)
        mix = math.sqrt(0.5 * complex(permittivity("SiN")(0.54)).real + 0.5 * n0 ** 2)
        acc = 0.0
        for lab, d in st.layers:
            n = float(np.mean([index[int(v)] for v in np.rint(lab.cpu().numpy()).ravel()])) if torch.is_tensor(lab) \
                else index[int(lab)]
            acc += d * n0 / n
        out = []
        for d in reversed(c.layers_um):
            out.append(acc + 0.5 * d * n0 / mix)
            acc += d * n0 / mix
        return np.array(out[::-1])

    def tangent(self, point):
        """tan(theta_0) (cos psi, sin psi) of a field point, from the chief ray of the optics."""
        if self.lens is None:
            return shift_tangent(*point)
        with torch.no_grad(), self.clock("pupil"):
            ps = self.optics.sample(point, self.cfg.ds, WAVELENGTHS_NM)
        return shift_tangent(ps.shift_cra, ps.az)

    def objective(self, tm, obj, step, record, detail=True):
        """Function of the amplitudes: J minus the Bayer-order penalty, and with detail crops what they take off where
        the router falls behind the CFA on them (detail False: left out; "report": only recorded).  record receives the
        largest transmission, the gains on the detail crops (detail_db) and their penalty (detail_penalty)."""
        def f(amps):
            with self.clock("transfer"):
                H, H0, T = tm(amps)
            record["tmax"] = max(record.get("tmax", 0.0), float(T.detach().max()))
            with self.clock("decoder"):
                J = obj(H, H0, step) - bayer_penalty(H0, self.filters, self.cfg.bayer_weight)
                if detail and obj.detail is not None:
                    fine = obj.detail(H, H0)
                    record["detail_db"], record["detail_penalty"] = obj.detail.last.tolist(), float(fine)
                    if detail is True:
                        J = J + fine
                return J
        return f

    def score(self, theta, a, eta=0.5):
        """J of the design thresholded at eta at every eval_stride-th point of the pool (all design crops), without the
        detail crops; their gains and penalty per point go to self.score_detail as (detail_db, detail_penalty)."""
        out, levels, self.score_detail = [], [], []
        with torch.no_grad():
            fil = self.filtered(theta)
            for p in self.fields[::self.cfg.eval_stride]:
                solver, tm, obj = self.build(p)
                r = self.binary(fil, a, self.tangent(p), eta)
                rec = {}
                out.append(float(self.objective(tm, obj, None, rec, detail="report")(solver.amplitudes(r))))
                levels.append(obj.last.tolist())
                if "detail_db" in rec:
                    self.score_detail.append((rec["detail_db"], rec["detail_penalty"]))
        return out, levels


def run(cfg: DesignConfig, out_dir, init=None, device=None, log=print, cache=None):
    """Run (or resume) a design.  init: npz with theta [L, N, N] and optionally a [L] and beta, or a number for a uniform
    start; the shift coefficients start at the heights of the layer centers if init has none."""
    with_log = log
    D = Design(cfg, out_dir, device, cache)
    D.say = with_log
    dev, L, N = D.dev, D.L, D.N
    (D.out / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1))
    beta, focus0 = cfg.beta0, 0.0
    if isinstance(init, (int, float)):
        theta = torch.full((L, N, N), float(init), device=dev)
        a = torch.as_tensor(D.start_shifts(), device=dev, dtype=torch.float32)
    else:
        z = np.load(init)
        if "gap" in z.files and not D.paper:            # the start pattern was designed above this gap
            D.gap = float(z["gap"])
        theta = torch.as_tensor(z["theta"], device=dev, dtype=torch.float32).reshape(L, N, N)
        a = torch.as_tensor(z["a"] if "a" in z.files else D.start_shifts(), device=dev, dtype=torch.float32)
        if "beta" in z.files:
            beta = max(beta, float(z["beta"]))
        focus0 = float(z["focus"]) if "focus" in z.files else 0.0
    start, hist, best = 0, [], -1e30
    if (D.out / "theta.npz").exists():
        z = np.load(D.out / "theta.npz")
        theta, a = torch.as_tensor(z["theta"], device=dev), torch.as_tensor(z["a"], device=dev)
        start, beta = int(z["step"]) + 1, float(z["beta"])
        focus0 = float(z["focus"]) if "focus" in z.files else 0.0
        if "gap" in z.files and not D.paper:
            D.gap = float(z["gap"])
        hist = json.loads((D.out / "history.json").read_text())
        done = [r for r in hist if "score" in r and (cfg.linewidth_um <= 0 or r.get("lam", 0) >= cfg.linewidth_weight)]
        best = max([r.get("score_net", r["score"]) for r in done] + [-1e30])
    rng = np.random.default_rng(cfg.seed)
    prev = (theta.detach().clone(), a.detach().clone())
    theta.requires_grad_(True)
    a.requires_grad_(True)
    opt = torch.optim.Adam([dict(params=[theta], lr=0.0), dict(params=[a], lr=0.0)], betas=(0.9, 0.999))
    lens_params = list(D.lens_vars.values())
    if lens_params:
        opt.add_param_group(dict(params=lens_params, lr=0.0))
    moving = cfg.focus_lr > 0 or cfg.focus_range_um > 0
    focus = torch.tensor(focus0, dtype=torch.float64, device=dev, requires_grad=cfg.focus_lr > 0)   # um above focus_above_um
    focus_group = None
    if cfg.focus_lr > 0:
        opt.add_param_group(dict(params=[focus], lr=0.0))
        focus_group = opt.param_groups[-1]
    reach = cfg.spacer_um + sum(cfg.layers_um)          # the focus stays above the photodiodes and within this of the top
    gap = torch.tensor(D.gap, dtype=torch.float64, device=dev, requires_grad=cfg.gap_lr > 0)
    if cfg.gap_lr > 0:
        opt.add_param_group(dict(params=[gap], lr=0.0 if cfg.scalar_rate > 0 else cfg.gap_lr))
    saved = D.out / "optimizer.pt"
    if start and saved.exists():                        # a resumed run goes on with the Adam state it had
        try:
            opt.load_state_dict(torch.load(saved, weights_only=True))
        except (ValueError, KeyError, RuntimeError):
            log(json.dumps(dict(step=start, note="the saved optimizer state does not fit these settings: a new one")))
    if cfg.fields_per_step < 2 or cfg.field_order not in ("random", "cycle") or cfg.beta_rule not in ("steps", "pass"):
        raise ValueError('fields_per_step is at least 2, field_order "random" or "cycle", beta_rule "steps" or "pass"')
    queue = [[] for _ in D.strata]                     # field_order "cycle": what is left of the pass through each stratum
    pass_steps = math.ceil(len(D.strata[1]) / (cfg.fields_per_step - 1))
    passes, pass_start = [], 0                         # beta_rule "pass": (mean, standard error) of the passes at this beta
    mean_grad = {}                                     # scalar_rate: running mean of the gradient of a, the focus, the gap

    cra_max = max(f[0] for f in D.fields)
    if cfg.widen_deg > 0 and (cfg.widen_steps > 0 or cfg.beta_hold <= 0):
        raise ValueError("widen_deg needs beta_hold (its test of a standing objective) and no widen_steps")
    wide = dict(limit=cfg.widen_from_deg if cfg.widen_deg > 0 else cra_max)    # chief-ray angle the points are drawn up to
    if cfg.widen_deg > 0:
        wide["limit"] = ([r["cra_limit"] for r in hist if "cra_limit" in r] or [wide["limit"]])[-1]

    def widened(s, k):
        """The points of a stratum that step k may draw: with widen_steps, those up to a chief-ray angle that grows to the
        corner over those steps (at least the one nearest the center)."""
        if k >= cfg.widen_steps:
            return s
        near = [i for i in s if D.fields[i][0] <= cra_max * (k + 1) / cfg.widen_steps]
        return near or [min(s, key=lambda i: D.fields[i][0])]

    def draw(k):
        """Field points of a step: one of the first stratum and fields_per_step - 1 of the second."""
        if wide["limit"] < cra_max:                     # widen_deg: any points within the angle reached so far
            near = [i for i, f in enumerate(D.fields) if f[0] <= wide["limit"]] or [0]
            return [int(v) for v in rng.choice(near, cfg.fields_per_step, replace=len(near) < cfg.fields_per_step)]
        if k < cfg.widen_steps:
            return [int(rng.choice(widened(s, k))) for s in D.strata[:1]] + \
                [int(v) for v in rng.choice(widened(D.strata[1], k), cfg.fields_per_step - 1)]
        if cfg.field_order == "random" and cfg.fields_per_step == 2:
            return [int(rng.choice(s)) for s in D.strata]
        out = []
        for j, (s, m) in enumerate(zip(D.strata, (1, cfg.fields_per_step - 1))):
            if cfg.field_order == "random":
                out += [int(v) for v in rng.choice(s, min(m, len(s)), replace=False)]
                continue
            for _ in range(m):
                if not queue[j]:
                    queue[j] = [int(v) for v in rng.permutation(s)]
                out.append(queue[j].pop())
        return out

    e_scale, nfail, hJ, beta_step = 1.0, 0, [], -99
    holding = cfg.beta_hold > 0 and len({r["beta"] for r in hist if "beta" in r}) <= 1     # beta has not risen yet
    if cfg.beta_every > 0:                              # a resumed run: the step of the last rise
        beta_step = ([r["step"] for q, r in zip(hist, hist[1:]) if r.get("beta", 0) > q.get("beta", 0)] or [-99])[-1]
    at_top = sum(1 for r in hist if "J" in r and r["beta"] >= cfg.beta_max)    # steps run at beta_max (stop_at_max)
    top, top_step = -1e30, start
    lw0 = None
    if start and cfg.linewidth_um > 0:
        lam_ = [r["lam"] for r in hist if "lam" in r]
        lw0 = start - int(round(lam_[-1] / cfg.linewidth_weight * cfg.linewidth_ramp)) if lam_ and cfg.linewidth_weight > 0 \
            else None
    every = cfg.eval_every or cfg.steps
    for k in range(start, cfg.steps):
        t0 = time.perf_counter()
        warm = min(1.0, (k - start + 1) / 3)
        lr = min(0.05, D.lr_scale / beta) * warm * e_scale
        opt.param_groups[0]["lr"] = lr
        still_a = wide["limit"] < cfg.split_deg         # widen_deg: near the center the shifts do not tell
        opt.param_groups[1]["lr"] = 0.0 if cfg.scalar_rate > 0 or still_a else cfg.lr_a * warm * e_scale
        if lens_params:
            opt.param_groups[2]["lr"] = cfg.lens_lr * warm * e_scale
        if focus_group is not None:
            focus_group["lr"] = 0.0 if cfg.scalar_rate > 0 else cfg.focus_lr * warm * e_scale
        opt.zero_grad()
        D.seconds = {}
        idx = draw(k)
        if moving:                                      # the focus of this step: the variable and a drawn error
            D.defocus = focus + cfg.focus_range_um * float(rng.uniform(-1.0, 1.0))
        vals, bad, rec, last = [], None, {}, None
        for i in idx:
            p = D.fields[i]
            solver, tm, obj = D.build(p)
            for eta in D.etas:                              # with robust_um: eroded, nominal and dilated, each a third
                rho = D.pattern(theta, a, p, beta, eta)
                try:
                    with D.clock("solve"):                 # coupled waves forward and adjoint, with transfer and decoder
                        v, g, _ = solver.value_and_grad(rho, D.objective(tm, obj, k, rec))
                    rho.backward(gradient=-g / len(D.etas))
                    vals.append(v)
                    last = obj.last
                except RuntimeError as ex:
                    bad = str(ex)[:80]
                del rho
                if bad:
                    break
            del solver, tm, obj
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
            for q in lens_params + [focus]:                 # the backward pass of the objective gave +dJ/d(lens, focus)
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
        if cfg.momentum_reset:
            with torch.no_grad():                       # Adam momentum set to zero where the gradient changed sign
                st = opt.state.get(theta)
                if st and "exp_avg" in st:
                    st["exp_avg"].mul_((st["exp_avg"] * theta.grad >= 0).to(theta.dtype))
        gap.grad = None
        if cfg.gap_lr > 0 and k % cfg.gap_every == 0:   # the objective a little above and below the gap, at the same points
            with D.clock("gap"), torch.no_grad():
                try:
                    slope = 0.0
                    for sign in (1.0, -1.0):
                        D.gap = float(gap) + sign * GAP_STEP_UM
                        for i in idx:
                            solver, tm, obj = D.build(D.fields[i])
                            rho = D.pattern(theta, a, D.fields[i], beta)
                            slope += sign * float(D.objective(tm, obj, k, {})(solver.amplitudes(rho)))
                            del solver, tm, obj, rho
                    gap.grad = torch.tensor(-slope / (2.0 * GAP_STEP_UM * len(idx)), dtype=gap.dtype, device=dev)
                except RuntimeError:
                    pass                                # a solve failed: the gap stays for this step
                D.gap = float(gap)
        if k < cfg.mean_free_steps:                     # a pattern grows, not the whole layer at once
            with torch.no_grad():
                theta.grad -= theta.grad.mean((1, 2), keepdim=True)
        prev = (theta.detach().clone(), a.detach().clone())
        opt.step()
        if cfg.scalar_rate > 0:                         # steps in proportion to the running mean of the gradient
            with torch.no_grad():
                for name, q, cap in (("a", a, cfg.lr_a), ("focus", focus, cfg.focus_lr), ("gap", gap, cfg.gap_lr)):
                    if q.grad is None or cap <= 0 or (name == "a" and still_a):
                        continue
                    mean_grad[name] = q.grad.clone() if name not in mean_grad else 0.9 * mean_grad[name] + 0.1 * q.grad
                    q.sub_((cfg.scalar_rate * mean_grad[name]).clamp(-cap, cap) * warm * e_scale)
        e_scale, nfail = 1.0, 0
        with torch.no_grad():
            theta.clamp_(0.0, 1.0)
            if cfg.gap_lr > 0:
                gap.clamp_(0.05, 2.0)
                a.add_(float(gap) - D.gap)              # the layers stand that much higher above the photodiodes
                D.gap = float(gap)
            a.clamp_(0.0, cfg.a_max)
            focus.clamp_(-reach - cfg.focus_above_um, reach)
        if moving:
            D.defocus = focus.detach()                  # the evaluation and the files: at the focus itself
        row = dict(step=k, beta=beta, lr=lr, J=float(np.mean(vals)), fields=[D.fields[i] for i in idx], tmax=rec.get("tmax"),
                   a=[round(float(v), 4) for v in a], gain_db=[round(float(v), 3) for v in last])
        if "detail_db" in rec:
            row["detail_db"] = [round(float(v), 3) for v in rec["detail_db"]]
        if moving:
            row["focus_um"] = cfg.focus_above_um + float(focus)
        if cfg.gap_lr > 0:
            row["gap_um"] = D.gap
        if lens_params:
            with torch.no_grad():
                par = D.lens.paraxial()
            row["lens"] = dict(efl=par["efl"], fno=par["fno"], **{q: v.detach().tolist() for q, v in D.lens_vars.items()})
        if cfg.linewidth_um > 0:
            row.update(lam=lam, pen_s=float(pen_s), pen_v=float(pen_v))
        if (k + 1) % every == 0 or k == cfg.steps - 1:
            with D.clock("evaluation"):
                edges = [float(np.mean(D.score(theta.detach(), a.detach(), eta)[0])) for eta in D.etas if eta != 0.5]
                sc, lv = D.score(theta.detach(), a.detach())
            row.update(score=float(np.mean(sc)), worst=float(np.min(sc)), score_fields=[round(v, 3) for v in sc],
                       score_gain_db=np.round(np.mean(lv, 0), 3).tolist())
            if edges:                                   # the scores eroded and dilated, and the mean of the three
                row.update(score_eroded=edges[0], score_dilated=edges[1], score_robust=float(np.mean(edges + [row["score"]])))
            if cfg.linewidth_um > 0:
                mask = D.mask(D.filtered(theta.detach())).cpu().numpy()
                row["violations"] = [PT.linewidth_violations(mask[j], 2 * cfg.linewidth_um, D.px) for j in range(L)]
            net = row.get("score_robust", row["score"])
            if D.score_detail:                          # the best design: by the score with the penalty of the detail crops
                net += float(np.mean([q[1] for q in D.score_detail]))
                row.update(score_detail_db=np.round(np.mean([q[0] for q in D.score_detail], 0), 3).tolist(), score_net=net)
            ramped = cfg.linewidth_um <= 0 or lam >= cfg.linewidth_weight
            if ramped and (net > best or not (D.out / "best_binary.npz").exists()):
                best = net
                with torch.no_grad():
                    mask = D.mask(D.filtered(theta)).cpu().numpy() > 0.5
                sv = dict(a=a.detach().cpu().numpy(), score=best, step=k, focus=float(focus), gap=D.gap)
                np.savez_compressed(D.out / "best_binary.npz", mask=mask, **sv)
                np.savez_compressed(D.out / "best_theta.npz", theta=theta.detach().cpu().numpy(), beta=beta, **sv)
        hJ.append(float(np.mean(vals)))                 # beta rises when the mean of the last six steps has stopped rising
        if cfg.beta_rule == "pass":                     # or when a pass of the field points is not above the pass before it
            if len(hJ) - pass_start >= pass_steps:
                seg = np.array(hJ[pass_start:])
                passes.append((float(seg.mean()), float(seg.std(ddof=1) / math.sqrt(len(seg))) if len(seg) > 1 else 0.0))
                row["pass"] = [round(v, 4) for v in passes[-1]]
                pass_start = len(hJ)
                flat = len(passes) >= 2 and passes[-1][0] - passes[-2][0] < math.hypot(passes[-1][1], passes[-2][1])
                if (flat or len(passes) >= cfg.beta_passes) and beta < cfg.beta_max:
                    beta, beta_step, passes = min(beta * cfg.beta_factor, cfg.beta_max), k, []
        elif holding:                                   # the first rise: that mean has not passed its best for beta_hold steps
            if len(hJ) >= 6 and np.mean(hJ[-6:]) > top + 0.005 * abs(top):
                top, top_step = float(np.mean(hJ[-6:])), k
            elif len(hJ) >= 6 and k - top_step >= cfg.beta_hold and wide["limit"] < cra_max:
                wide["limit"] = min(wide["limit"] + cfg.widen_deg, cra_max)     # widen_deg: the field widens instead
                top, top_step, hJ = -1e30, k, []
            elif len(hJ) >= 6 and k - top_step >= cfg.beta_hold and beta < cfg.beta_max:
                beta, beta_step, holding = min(beta * cfg.beta_factor, cfg.beta_max), k, False
        elif cfg.beta_every > 0:
            if k - beta_step >= cfg.beta_every and beta < cfg.beta_max:
                beta, beta_step = min(beta * cfg.beta_factor, cfg.beta_max), k
        elif len(hJ) >= 12 and k - beta_step >= 12:
            new, old = np.mean(hJ[-6:]), np.mean(hJ[-12:-6])
            if (0 <= new - old < 0.005 * abs(old) or k - beta_step >= 30) and beta < cfg.beta_max:
                beta, beta_step = min(beta * cfg.beta_factor, cfg.beta_max), k
        if cfg.widen_deg > 0:
            row["cra_limit"] = wide["limit"]            # the angle the next step draws up to
        row["s"] = round(time.perf_counter() - t0, 2)
        row["seconds"] = {q: round(v, 2) for q, v in D.seconds.items()}      # solve holds transfer and decoder
        hist.append(row)
        (D.out / "history.json").write_text(json.dumps(hist))
        np.savez_compressed(D.out / "theta.npz", theta=theta.detach().cpu().numpy(), a=a.detach().cpu().numpy(), step=k,
                            beta=beta, focus=float(focus), gap=D.gap)
        torch.save(opt.state_dict(), D.out / "optimizer.pt")
        if lens_params:
            D.lens.to_json(D.out / "lens.json")
        log(json.dumps({q: v for q, v in row.items() if q not in ("fields", "a", "lens")}))
        at_top += row["beta"] >= cfg.beta_max
        if cfg.stop_at_max > 0 and at_top >= cfg.stop_at_max and "score" in row:
            break
    return best
