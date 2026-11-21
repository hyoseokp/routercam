"""Standard test of a design and of the CFA: expected color differences of the test crops at the field points of the sensor.

The thresholded binary pattern is shifted at every field point by -a_j tan(theta_0), rounded to the grid, and solved for the
pupil grid of the test (spacing 0.04).  The router and the CFA are scored with the same lens, pupil, field points, quantum
efficiency, noise, decoder and score; the CFA has an unpatterned stack and the lens focused on the photodiode plane.  At every
field point and exposure the result holds the expected color difference of every crop (and of a few noise draws), for the
router, the CFA and, with filters_on_router, the router behind the CFA filters.
"""
from __future__ import annotations

import numpy as np
import torch

from . import gain as G
from . import pattern as PT
from .constants import load as load_constants
from .decoder import Decoder, decoder_form
from .filters import load_filters
from .pupil import NA, pupil_grid, shift_tangent
from .scenes import load_crops
from .solver import StackSolver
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


def evaluate(mask, a, layers_um, test_crops, filters, fields=RINGS, weights=G.RING_W, exposures=G.EXPOSURES, ds=0.04,
             spacer_um=1.25, period_um=2.0, orders=8, na=NA, focus_above_um=0.5, seeds=2, cfa_only=False,
             filters_on_router=False, offsets=None, sub=1, keep_transfer=None, skip_failed=False, device=None, chunks=1,
             log=print):
    """Test of the binary pattern mask [L, N, N] with shift coefficients a [L].

    test_crops: npz of the test crops; filters: CSV of the CFA filters (crcam.filters); fields: (chief-ray angle, azimuth)
    per field point, weighted by weights; exposures in photons per unit cell; cfa_only: score the CFA alone (the CFA curve);
    offsets, sub: overlay offsets of the layers (pattern.shift_rounded); keep_transfer: a folder that receives the transfer
    functions in decoder form per field point; skip_failed: a field point the solver cannot take is recorded as missing.
    Returns a dict with levels, rings, weights, ds, dz, router, cfa (and router_filter) as [field][exposure][crop], their
    *_draws [field][seed][exposure], T [field][wavelength] (mean transmission), de_router, de_cfa and gain_db (field-weighted)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mask = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=dev)
    a = np.asarray(a, float)
    N = mask.shape[-1]
    px = period_um / N
    dz = -(spacer_um + sum(layers_um) + focus_above_um)
    const = load_constants(period_um / 2)
    cubes, white, _, _ = load_crops(test_crops)
    dec = Decoder(const, cubes, white, device=dev, single=False, chunk=27)
    filt = load_filters(filters)
    f4 = torch.as_tensor(np.asarray(filt, float)[[0, 1, 1, 2]], device=dev, dtype=torch.float64)
    keys = ("cfa",) if cfa_only else ("router", "cfa") + (("router_filter",) if filters_on_router else ())
    res = dict(levels=list(exposures), rings=[list(f) for f in fields], weights=list(weights), ds=ds, dz=dz, T=[])
    for k in keys:
        res[k], res[k + "_draws"] = [], []
    for i, point in enumerate(fields):
        sx, sy, iv, jv = pupil_grid(*point, ds, na)
        solver = StackSolver(sx, sy, layers_um, period_um=period_um, grid=N, orders=orders, spacer_um=spacer_um, device=dev,
                             chunks=chunks)
        try:
            with torch.no_grad():
                empty = solver.empty_amplitudes()
                tm = TransferModel(sx, sy, iv, jv, ds, point[0], solver.wavelengths_nm, orders, empty, dz, const["KX"],
                                   const["KY"], spacer_um, period_um)
                sens = {"cfa": tm.cfa(empty, filt)}
                if not cfa_only:
                    r = PT.shift_rounded(mask, a, shift_tangent(*point), px, offsets, sub)
                    H, H0, T = tm(solver.amplitudes(r))
                    res["T"].append(T.mean((1, 2)).cpu().numpy().tolist())
                    sens["router"] = (H, H0)
                    if filters_on_router:
                        sens["router_filter"] = (H * f4[:, :, None, None], H0 * f4)
                for k in keys:
                    Hv, H0v = decoder_form(*sens[k], dec.qe)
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
            res["T"].append([float("nan")] * len(solver.wavelengths_nm))
            continue
        log(f"field {i} {tuple(point)} " + " ".join(f"{k} {np.round(np.mean(res[k][-1], 1), 3).tolist()}" for k in keys))
    w = np.asarray(weights, float)
    w = w / w.sum()
    for k in keys:
        res["de_" + k] = (w[:, None] * np.array(res[k]).mean(2)).sum(0).tolist()
    if not cfa_only:
        res["gain_db"] = (20 * np.log10(np.array(res["de_cfa"]) / np.array(res["de_router"]))).tolist()
    return res
