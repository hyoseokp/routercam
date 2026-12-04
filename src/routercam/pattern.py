"""Layer patterns: density filters, mirror symmetry of the Bayer unit, tanh projection, layer shift and the minimum linewidth.

A pattern is a density on a periodic N x N grid over the 2 x 2 pixel unit, index i along x at x = i px (px = period / N), with
the R site at x, y < period / 2.  Density 1 is SiN, 0 is SiO2.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def gaussian_filter(x, sigma_px):
    """Periodic Gaussian filter of one pattern [N, N], standard deviation sigma_px grid cells, cut at 3 sigma."""
    r = int(math.ceil(3 * sigma_px))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma_px ** 2))
    k = k / k.sum()
    y = torch.nn.functional.pad(x[None, None], (r, r, r, r), mode="circular")
    y = torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1))
    return torch.nn.functional.conv2d(y, k.view(1, 1, -1, 1))[0, 0]


def conic_kernel(radius_px, device=None, dtype=torch.float32):
    """Normalized conic (hat) kernel of the given radius in grid cells."""
    n = int(math.ceil(radius_px))
    t = torch.arange(-n, n + 1, device=device, dtype=dtype)
    k = torch.clamp(1 - torch.sqrt(t[:, None] ** 2 + t[None, :] ** 2) / radius_px, min=0)
    return k / k.sum()


def conic_filter(x, radius_px):
    """Periodic conic filter of one pattern [N, N]."""
    k = conic_kernel(radius_px, x.device, x.dtype)
    n = k.shape[0] // 2
    y = torch.nn.functional.pad(x[None, None], (n, n, n, n), mode="circular")
    return torch.nn.functional.conv2d(y, k[None, None])[0, 0]


def symmetrize(f):
    """Mirror symmetry of the Bayer unit for patterns [L, N, N]: each pixel symmetric about its own center in x and in y,
    and the pattern over G1 the mirror image of that over G2 across the diagonal of the unit."""
    N = f.shape[-1]
    mi = (N // 2 - torch.arange(N, device=f.device)) % N                    # mirror through the pixel centers
    d = (f + f[:, mi, :] + f[:, :, mi] + f[:, mi, :][:, :, mi]) / 4
    i, k = torch.meshgrid(torch.arange(N, device=f.device), torch.arange(N, device=f.device), indexing="ij")
    g2 = ((i >= N // 2 + 1) & (k >= 1) & (k <= N // 2 - 1))[None]
    return torch.where(g2 | g2.transpose(1, 2), (d + d.transpose(1, 2)) / 2, d)


def project(x, beta, eta=0.5):
    """Hyperbolic-tangent projection of steepness beta toward a binary pattern (Wang et al. 2011)."""
    return (math.tanh(beta * eta) + torch.tanh(beta * (x - eta))) / (math.tanh(beta * eta) + math.tanh(beta * (1 - eta)))


def shift_continuous(f, a, t, px):
    """Patterns [L, N, N] with layer j moved by -a_j (tx, ty) um, through the shift theorem (continuous in a)."""
    N = f.shape[-1]
    fq = torch.as_tensor(np.fft.fftfreq(N, px), device=f.device, dtype=torch.float32)
    sx, sy = -a * t[0], -a * t[1]
    ph = torch.exp(-2j * math.pi * (fq[None, :, None] * sx[:, None, None] + fq[None, None, :] * sy[:, None, None]))
    return torch.fft.ifft2(torch.fft.fft2(f) * ph).real


def shift_rounded(mask, a, t, px, offsets=None, sub=1):
    """Binary patterns [L, N, N] with layer j moved by -a_j (tx, ty) rounded to the grid, as in the test.  offsets [L, 2]:
    further displacements in units of px / sub; with sub > 1 the displaced layer is averaged over each grid cell."""
    out = []
    for j in range(mask.shape[0]):
        sh = (int(round(-float(a[j]) * t[0] / px)), int(round(-float(a[j]) * t[1] / px)))
        if offsets is not None and sub == 1:
            sh = (sh[0] + int(offsets[j][0]), sh[1] + int(offsets[j][1]))
        q = torch.roll(mask[j], sh, dims=(0, 1))
        if offsets is not None and sub > 1:
            fine = q.repeat_interleave(sub, 0).repeat_interleave(sub, 1)
            fine = torch.roll(fine, (int(offsets[j][0]), int(offsets[j][1])), dims=(0, 1))
            q = torch.nn.functional.avg_pool2d(fine[None, None], sub)[0, 0]
        out.append(q)
    return torch.stack(out)


def overlay_offsets(sigma_nm, seed, layers, px, sub=1):
    """Random overlay offsets [layers, 2] in units of px / sub: normal with standard deviation sigma_nm per axis, rounded."""
    return np.rint(np.random.default_rng(seed).normal(0.0, sigma_nm / 1000.0 / px * sub, (layers, 2))).astype(int)


def linewidth_penalty(fil, radius_um, beta, px, eta_e=0.75, eta_d=0.25):
    """(solid, void) geometric length-scale penalty of one conic-filtered pattern fil (Zhou et al. 2015, Hammond et al.
    2021): lines narrower than the radius keep the filtered field below eta_e, narrow gaps keep it above eta_d."""
    gx = (torch.roll(fil, -1, 0) - torch.roll(fil, 1, 0)) / (2 * px)
    gy = (torch.roll(fil, -1, 1) - torch.roll(fil, 1, 1)) / (2 * px)
    w = torch.exp(-64 * radius_um ** 2 * (gx ** 2 + gy ** 2))
    rp = project(fil, beta)
    return (rp * w * torch.clamp(fil - eta_e, max=0) ** 2).mean(), ((1 - rp) * w * torch.clamp(eta_d - fil, max=0) ** 2).mean()


def disk(diameter_px, device=None):
    """Disk of the given diameter in grid cells (the cells whose centers lie within half of it)."""
    r = diameter_px / 2
    n = int(math.ceil(r))
    t = torch.arange(-n, n + 1, device=device, dtype=torch.float32)
    return ((t[:, None] ** 2 + t[None, :] ** 2) <= r * r).float()


def open_close(mask, diameter_px):
    """Binary patterns [L, N, N] cleaned for a minimum feature: a periodic opening with a disk of this diameter in grid cells
    (narrower lines go), then a periodic closing (narrower gaps are filled)."""
    k = disk(diameter_px, mask.device)
    n, full = k.shape[0] // 2, float(k.sum())

    def hits(m):
        y = torch.nn.functional.pad(m[:, None].float(), (n, n, n, n), mode="circular")
        return torch.nn.functional.conv2d(y, k[None, None])[:, 0]
    m = mask.bool()
    m = hits(hits(m) > full - 0.5) > 0.5                # erosion, then dilation
    return hits(hits(m) > 0.5) > full - 0.5             # dilation, then erosion


def linewidth_violations(mask, width_um, px):
    """Area fractions of solid narrower than width_um (removed by a periodic opening with a disk of that diameter) and of gaps
    narrower than it (filled by a closing)."""
    from scipy import ndimage
    m = np.asarray(mask).astype(bool)
    r = width_um / px / 2
    n = int(math.ceil(r))
    t = np.arange(-n, n + 1)
    se = (t[:, None] ** 2 + t[None, :] ** 2) <= r * r
    pad = se.shape[0]
    mp = np.pad(m, pad, mode="wrap")
    opened = ndimage.binary_opening(mp, structure=se)[pad:-pad, pad:-pad]
    closed = ndimage.binary_closing(mp, structure=se)[pad:-pad, pad:-pad]
    return float((m & ~opened).mean()), float((closed & ~m).mean())
