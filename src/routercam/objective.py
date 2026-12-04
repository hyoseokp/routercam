"""Design objective at one field point: the gain of the router over the CFA in the expected color difference.

At each exposure phi (photons per unit cell) d(phi) = 20 log10(dE_CFA(phi) / dE(phi)) in dB, with both color differences
the expected mean CIEDE2000 over the design crops under the same pupil.  The objective is

    J = mean over phi of [d(phi) - k0 d0 ln(1 + exp((floor - d(phi)) / d0))],

with k0 = 3, d0 = 0.25 dB and floor 0 dB: an exposure at which the router falls behind the CFA counts 1 + k0 times in the
gradient.  A design step uses one crop of every scene (crop index = step mod 3 within the scene), an evaluation all of them.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .decoder import decoder_form

EXPOSURES = (10.0, 40.0, 160.0, 640.0, 2560.0, 10240.0)


def merit(d, floor=0.0, k0=3.0, d0=0.25, gain=1.0):
    """(J, dJ/dd) for the gains d [exposure] in dB; floor None: the plain mean.  gain: the weight of the mean of d; with 0
    only the part below the floor counts, a penalty that is zero well above it."""
    d = np.asarray(d, float)
    n = len(d)
    if floor is None:
        return float(d.mean()), np.full(n, 1.0 / n)
    x = (float(floor) - d) / d0
    return float(gain * d.mean() - k0 * d0 * np.logaddexp(0.0, x).mean()), (gain + k0 / (1.0 + np.exp(-x))) / n


def bayer_penalty(H0, filters, weight=1.0, margin=0.05):
    """Penalty that keeps each color band on its Bayer site: the summed hinge by which the spectrum H0 [site, wavelength] of
    a site (R, G2, G1, B) is closer, by cosine, to the filter of another color than to the filter of its own, with a margin.
    It is zero for a design whose bands sit in Bayer order.  filters [3, wavelength], rows R, G, B."""
    if not weight:
        return 0.0
    F = torch.as_tensor(np.asarray(filters, float), device=H0.device, dtype=torch.float64)
    h = H0.real.to(torch.float64)
    own = torch.tensor([0, 1, 1, 2], device=H0.device)
    cos = (h @ F.T) / (h.norm(dim=1, keepdim=True) * F.norm(dim=1)[None]).clamp(min=1e-30)
    other = torch.ones_like(cos, dtype=torch.bool)
    other[torch.arange(4, device=H0.device), own] = False
    return weight * torch.relu(cos - cos.gather(1, own[:, None]) + margin)[other].sum()


def crops_of_step(n_crops, step, device=None):
    """Crops used at a design step: every third crop starting at step mod 3 (one of each scene); all for step None."""
    if step is None:
        return torch.arange(n_crops, device=device)
    return torch.arange(step % 3, n_crops, 3, device=device)


def expected_de(dec, Hv, H0v, phi, idx):
    """Expected color difference of the crops idx (decoder dec, transfer functions in decoder form), [crop]."""
    return torch.cat([dec.expected(Hv, H0v, phi, idx[k:k + dec.chunk]) for k in range(0, len(idx), dec.chunk)])


def cfa_table(dec, H, H0, exposures=EXPOSURES, qe=None):
    """Expected color difference of the CFA [exposure, crop] on all crops of dec (H, H0 from TransferModel.cfa; qe: what
    decoder_form multiplies by, default the quantum efficiency of the constants)."""
    with torch.no_grad():
        Hv, H0v = decoder_form(H, H0, dec.qe if qe is None else qe, dec.cd == torch.complex64)
        idx = torch.arange(dec.C, device=dec.dev)
        return torch.stack([expected_de(dec, Hv, H0v, p, idx) for p in exposures])


class _Gain(torch.autograd.Function):
    """J of merit() from the transfer functions; the gradient with respect to H and H0 is accumulated in forward(), crop batch
    by crop batch, so the memory does not grow with the number of crops and exposures."""

    @staticmethod
    def forward(ctx, H, H0, obj, idx):
        dec = obj.dec
        Hl, H0l = H.detach().requires_grad_(True), H0.detach().requires_grad_(True)
        d, grads = [], []
        with torch.enable_grad():
            for j, p in enumerate(obj.exposures):
                tot = 0.0
                for k in range(0, len(idx), dec.chunk):
                    Hv, H0v = decoder_form(Hl, H0l, obj.qe, obj.single)
                    s = dec.expected(Hv, H0v, p, idx[k:k + dec.chunk]).sum()
                    s.backward()
                    tot += float(s)
                de = tot / len(idx)
                d.append(20.0 * math.log10(float(obj.cfa[j, idx].mean()) / de))
                f = -20.0 / math.log(10.0) / (de * len(idx))
                grads.append((f * Hl.grad, f * H0l.grad))
                Hl.grad, H0l.grad = None, None
        val, w = merit(d, obj.floor, obj.k0, obj.d0, obj.gain)
        gH, gH0 = torch.zeros_like(H), torch.zeros_like(H0)
        for wj, (a, b) in zip(w, grads):
            gH += float(wj) * a
            gH0 += float(wj) * b
        ctx.save_for_backward(gH, gH0)
        obj.last = np.array(d)
        return torch.as_tensor(val, device=H.device, dtype=torch.float64)

    @staticmethod
    def backward(ctx, g):
        gH, gH0 = ctx.saved_tensors
        return g * gH, g * gH0, None, None


class GainObjective:
    """J at one field point for transfer functions (H, H0) of transfer.TransferModel.

    dec: decoder.Decoder on the design crops; cfa: cfa_table() of the CFA at the same field point; floor, k0, d0: the soft
    penalty of merit() and gain its weight of the mean; qe: what decoder_form multiplies the transfer functions by
    (default: the quantum efficiency of the constants); obj.last holds d at every exposure after a call."""

    def __init__(self, dec, cfa, exposures=EXPOSURES, floor=0.0, k0=3.0, d0=0.25, qe=None, gain=1.0):
        self.dec, self.cfa, self.exposures = dec, cfa, tuple(float(p) for p in exposures)
        self.qe = dec.qe if qe is None else qe
        self.floor, self.k0, self.d0, self.gain = floor, k0, d0, gain
        self.single = dec.cd == torch.complex64
        self.last = None

    def __call__(self, H, H0, step=None):
        idx = crops_of_step(self.dec.C, step, self.dec.dev)
        if H.requires_grad or H0.requires_grad:
            return _Gain.apply(H, H0, self, idx)
        with torch.no_grad():
            Hv, H0v = decoder_form(H, H0, self.qe, self.single)
            de = torch.stack([expected_de(self.dec, Hv, H0v, p, idx).mean() for p in self.exposures])
            d = 20.0 * torch.log10(self.cfa[:, idx].mean(1) / de)
            self.last = d.cpu().numpy()
            return torch.as_tensor(merit(self.last, self.floor, self.k0, self.d0, self.gain)[0], device=H.device,
                                   dtype=torch.float64)
