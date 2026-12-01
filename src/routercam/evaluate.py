"""Standard test of a design and of the CFA: expected color differences of the test crops at the field points of the sensor.

The thresholded binary pattern is shifted at every field point by -a_j tan(theta_0), rounded to the grid, and solved for the
pupil grid of the test (spacing 0.04).  The router and the CFA are scored with the same lens, pupil, field points, noise,
decoder and score.  At every field point and exposure the result holds the expected color difference of every crop (and of a
few noise draws), for the router, the CFA and, with filters_on_router, the router behind the CFA filters.

The defaults are the model of the paper: the photodiodes count the power through their pixel squares in a plane of SiO2
(photodiode "plane"), and the CFA is the unpatterned stack with the lens focused on that plane, each pixel square times the
transmission of its filter (cfa_model "ideal").  Beyond it:

  photodiode  "column", "volume" or "dti": silicon below the stack, with the pixel architecture of stacks.Pixel (`pixel`:
              spacer, anti-reflection layer, trenches, optionally filters and microlenses around the router)
  cfa_model   "stack": the CFA as a pixel solved like the router (`cfa_pixel`, by default the architecture of `pixel` with
              microlenses, dye filters and a 0.2 um spacer)
  noise       decoder.SensorNoise: full well, dark current, non-uniformities, readout
  optics      pupil.LensOptics: a real lens instead of the ideal pupil, focused at infinity or on an object plane; the
              layers keep the shift of the focus they were laid out for
"""
from __future__ import annotations

import dataclasses
import types

import numpy as np
import torch

from . import gain as G
from . import pattern as PT
from . import stacks
from .constants import load as load_constants
from .decoder import Decoder, decoder_form
from .filters import load_filters
from .materials import permittivity
from .pupil import NA, IdealOptics, shift_tangent
from .scenes import load_crops
from .solver import WAVELENGTHS_NM, MaterialStackSolver, StackSolver
from .transfer import SITES, TransferModel

RINGS = tuple(zip(G.RING_CRA, G.RING_AZ))


def ring_de(dec, Hv, H0v, exposures, seeds):
    """Expected color difference [exposure, crop] and the mean over the crops of `seeds` noise draws [seed, exposure]."""
    allc = torch.arange(dec.C, device=dec.dev)
    ex = torch.stack([torch.cat([dec.expected(Hv, H0v, p, b) for b in dec.batches(allc)]) for p in exposures])
    draws = []
    for sd in range(seeds):
        gen = torch.Generator(device=dec.dev).manual_seed(sd)
        draws.append([float(torch.cat([dec.sampled(Hv, H0v, p, b, gen) for b in dec.batches(allc)]).mean()) for p in exposures])
    return ex.cpu().numpy().tolist(), draws


def sensor_problem(ps, pixel, grid, router=None, photodiode="column", period_um=2.0, orders=8, focus_above_um=0.5, device=None,
                   chunks=1):
    """Solvers and layers of a pixel (stacks.Pixel) at the field point of the pupil sample ps, and of the uniform reference
    stack that gives the phase of the lens.  router: None or (binary mask [L, N, N], layer thicknesses, shift coefficients).
    photodiode: "plane" (SiO2 below, no anti-reflection layer or trenches), "column", "volume" or "dti" (silicon below).
    The lens is focused focus_above_um above the router, or on the photodiode plane for a pixel without a router."""
    silicon = photodiode != "plane"
    mode = photodiode
    if photodiode == "dti" and pixel.dti_depth_um <= 0:
        mode = "volume"
    if mode != "dti":
        pixel = dataclasses.replace(pixel, dti_depth_um=0.0)
    st = stacks.build(pixel, grid, period_um, router, shift_tangent(ps.shift_cra, ps.az), silicon)
    rmats, rlayers = stacks.reference(st.height, pixel.arc, silicon)
    out = permittivity("Si") if silicon else permittivity("SiO2")
    kw = dict(period_um=period_um, grid=grid, orders=orders, device=device, chunks=chunks)
    return types.SimpleNamespace(solver=MaterialStackSolver(ps.sx, ps.sy, st.materials, out, **kw), layers=st.layers,
                                 probe=st.probe, ref_solver=MaterialStackSolver(ps.sx, ps.sy, rmats, out, **kw),
                                 ref_layers=rlayers, dz=-(st.top + focus_above_um) if router is not None else 0.0, mode=mode,
                                 pixel=pixel, ps=ps, period_um=period_um)


def solve_sensor(pr, chunk=None):
    """(field below the stack, fields at the silicon surface or None) of a sensor_problem, all solves or one chunk."""
    if pr.mode == "dti":
        out, e, h, inc = pr.solver.field_and_surface(pr.layers, pr.probe, chunk)
        return out, (e, h, inc)
    return pr.solver.field(pr.layers, chunk), None


def sensor_model(pr, empty, const):
    """Transfer model (transfer.TransferModel) of a sensor_problem; empty: the field of the reference stack,
    pr.ref_solver.field(pr.ref_layers)."""
    ps, px = pr.ps, pr.pixel
    orders = (int(round(np.sqrt(empty.shape[1] // 2))) - 1) // 2
    return TransferModel(ps.sx, ps.sy, ps.iv, ps.jv, ps.ds, ps.cra, pr.solver.wavelengths_nm, orders, empty, pr.dz,
                         const["KX"], const["KY"], 0.0, pr.period_um, photodiode=pr.mode, si_depth_um=px.si_depth_um,
                         dti_depth_um=px.dti_depth_um, back_reflection=px.back_reflection, weights=ps.weights,
                         phase=ps.phase)


def sensor_transfer(pr, amps, empty, const, aux=None):
    """(H, H0, qe, T) of a sensor_problem from its fields (amps, aux of solve_sensor; empty: the field of the reference
    stack).  qe is what decoder_form multiplies by: the quantum efficiency of the paper for "plane", 1 - exp(-alpha d) for
    "column", 1 for "volume" and "dti"."""
    tm = sensor_model(pr, empty, const)
    H, H0, T = tm(amps, "lens", aux=aux)
    return H, H0, (const["QE"] if tm.qe is None else tm.qe), T


def evaluate(mask, a, layers_um, test_crops, filters, fields=RINGS, weights=G.RING_W, exposures=G.EXPOSURES, ds=0.04,
             spacer_um=1.25, period_um=2.0, orders=8, na=NA, focus_above_um=0.5, seeds=2, cfa_only=False,
             filters_on_router=False, offsets=None, sub=1, keep_transfer=None, skip_failed=False, device=None, chunks=1,
             photodiode="plane", cfa_model="ideal", pixel=None, cfa_pixel=None, noise=None, optics=None, log=print):
    """Test of the binary pattern mask [L, N, N] with shift coefficients a [L].

    test_crops: npz of the test crops; filters: CSV of the CFA filters (routercam.filters); fields: (chief-ray angle, azimuth)
    per field point, weighted by weights; exposures in photons per unit cell; cfa_only: score the CFA alone (the CFA curve);
    offsets, sub: overlay offsets of the layers (pattern.shift_rounded, model of the paper only); keep_transfer: a folder
    that receives the transfer functions in decoder form per field point; skip_failed: a field point the solver cannot take
    is recorded as missing; photodiode, cfa_model, pixel, cfa_pixel, noise, optics: see the top of this module.
    Returns a dict with levels, rings, weights, ds, router, cfa (and router_filter) as [field][exposure][crop], their *_draws
    [field][seed][exposure], T [field][wavelength] (mean transmission or absorbed share of the router), cra [field] (the
    chief-ray angle of the optics), de_router, de_cfa and gain_db (field-weighted)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mask = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=dev)
    a = np.asarray(a, float)
    N = mask.shape[-1]
    px = period_um / N
    const = load_constants(period_um / 2)
    cubes, white, _, _ = load_crops(test_crops)
    dec = Decoder(const, cubes, white, device=dev, single=False, chunk=27, noise=noise)
    filt = load_filters(filters)
    f4 = torch.as_tensor(np.asarray(filt, float)[[0, 1, 1, 2]], device=dev, dtype=torch.float64)
    optics = optics or IdealOptics(na)
    paper = photodiode == "plane" and pixel is None
    pixel = pixel or stacks.Pixel(spacer_um=spacer_um)
    if cfa_pixel is None:
        cfa_pixel = dataclasses.replace(pixel, microlens=True, filters=filt, spacer_um=0.2)
    kw = dict(period_um=period_um, orders=orders, focus_above_um=focus_above_um, device=dev, chunks=chunks)
    keys = ("cfa",) if cfa_only else ("router", "cfa") + (("router_filter",) if filters_on_router and paper else ())
    res = dict(levels=list(exposures), rings=[list(f) for f in fields], weights=list(weights), ds=ds, T=[], cra=[])
    for k in keys:
        res[k], res[k + "_draws"] = [], []
    for i, point in enumerate(fields):
        try:
            with torch.no_grad():
                ps = optics.sample(point, ds, WAVELENGTHS_NM)
                res["cra"].append(ps.cra)
                sens = {}
                if cfa_model == "ideal" or (paper and not cfa_only):
                    solver = StackSolver(ps.sx, ps.sy, layers_um, period_um=period_um, grid=N, orders=orders,
                                         spacer_um=spacer_um, device=dev, chunks=chunks)
                    empty = solver.empty_amplitudes()
                    dz = -(spacer_um + sum(layers_um) + focus_above_um)
                    tm = TransferModel(ps.sx, ps.sy, ps.iv, ps.jv, ds, ps.cra, solver.wavelengths_nm, orders, empty, dz,
                                       const["KX"], const["KY"], spacer_um, period_um, weights=ps.weights, phase=ps.phase)
                if cfa_model == "ideal":
                    sens["cfa"] = (*tm.cfa(empty, filt), dec.qe)
                else:
                    pr = sensor_problem(ps, cfa_pixel, N, None, photodiode, **kw)
                    amps, aux = solve_sensor(pr)
                    sens["cfa"] = sensor_transfer(pr, amps, pr.ref_solver.field(pr.ref_layers), const, aux)[:3]
                if not cfa_only:
                    if paper:
                        r = PT.shift_rounded(mask, a, shift_tangent(ps.shift_cra, ps.az), px, offsets, sub)
                        H, H0, T = tm(solver.amplitudes(r))
                        qe = dec.qe
                    else:
                        pr = sensor_problem(ps, pixel, N, (mask.cpu(), layers_um, a), photodiode, **kw)
                        amps, aux = solve_sensor(pr)
                        H, H0, qe, T = sensor_transfer(pr, amps, pr.ref_solver.field(pr.ref_layers), const, aux)
                    res["T"].append(T.mean((1, 2)).cpu().numpy().tolist())
                    sens["router"] = (H, H0, qe)
                    if "router_filter" in keys:
                        sens["router_filter"] = (H * f4[:, :, None, None], H0 * f4, qe)
                for k in keys:
                    Hv, H0v = decoder_form(*sens[k])
                    if keep_transfer is not None:
                        np.savez_compressed(f"{keep_transfer}/H_{k}_{i}.npz", H=Hv.cpu().numpy(), H0=H0v.cpu().numpy(),
                                            field=np.array(point), sites=np.array(SITES))
                    ex, dr = ring_de(dec, Hv, H0v, exposures, seeds)
                    res[k].append(ex)
                    res[k + "_draws"].append(dr)
        except RuntimeError as err:
            if not skip_failed:
                raise
            log(f"field {point} failed: {str(err)[:80]}")
            for k in keys:
                res[k].append(np.full((len(exposures), dec.C), np.nan).tolist())
                res[k + "_draws"].append([[float("nan")] * len(exposures)] * seeds)
            res["T"].append([float("nan")] * len(WAVELENGTHS_NM))
            continue
        log(f"field {i} {tuple(point)} " + " ".join(f"{k} {np.round(np.mean(res[k][-1], 1), 3).tolist()}" for k in keys))
    w = np.asarray(weights, float)
    w = w / w.sum()
    for k in keys:
        res["de_" + k] = (w[:, None] * np.array(res[k]).mean(2)).sum(0).tolist()
    if not cfa_only:
        res["gain_db"] = (20 * np.log10(np.array(res["de_cfa"]) / np.array(res["de_router"]))).tolist()
    return res
