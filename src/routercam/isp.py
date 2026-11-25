"""Image processing of the raw mosaic as a camera does it: demosaicing, white balance and a 3 x 3 color correction matrix.

The raw image has one sample per photodiode, the first index along x: R at (2i, 2j), G2 at (2i + 1, 2j), G1 at (2i, 2j + 1)
and B at (2i + 1, 2j + 1) (the sites of transfer.SITES); a router is processed as if its sites carried those colors.
Demosaicing is the linear method of Malvar, He and Cutler (ICASSP 2004), on a periodic image.
"""
from __future__ import annotations

import numpy as np
import torch

_G_RB = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]]) / 8.0
_ALONG1 = np.array([[0, 0, 0.5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, 0.5, 0, 0]]) / 8.0
_ALONG0 = _ALONG1.T
_DIAG = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]]) / 8.0


def mosaic(charges):
    """Raw image [n, 2N, 2N] from the charges of the four sites [n, 4, N, N] (order R, G2, G1, B).

    In the scene coordinates of routercam.decoder the site positions of the transfer functions enter mirrored: R of unit i sees
    x = 2i - 0.5 um and G2 of unit i sees x = 2i - 1.5 um (likewise in y for G1).  So the G2 sample that follows R of unit i
    along x is that of unit i + 1, and raw pixel p is centered at x = p - 0.5 um (output pixel k of the decoder at x = k)."""
    n, _, N, _ = charges.shape
    raw = charges.new_zeros(n, 2 * N, 2 * N)
    raw[:, 0::2, 0::2] = charges[:, 0]
    raw[:, 1::2, 0::2] = torch.roll(charges[:, 1], -1, 1)
    raw[:, 0::2, 1::2] = torch.roll(charges[:, 2], -1, 2)
    raw[:, 1::2, 1::2] = torch.roll(charges[:, 3], (-1, -1), (1, 2))
    return raw


def _conv(raw, k):
    t = torch.as_tensor(k, dtype=raw.dtype, device=raw.device)[None, None]
    return torch.nn.functional.conv2d(torch.nn.functional.pad(raw[:, None], (2, 2, 2, 2), mode="circular"), t)[:, 0]


def demosaic(raw):
    """RGB image [n, 2N, 2N, 3] from the raw image [n, 2N, 2N] (Malvar-He-Cutler)."""
    g_rb, a1, a0, dg = (_conv(raw, k) for k in (_G_RB, _ALONG1, _ALONG0, _DIAG))
    n, M, _ = raw.shape
    ph = torch.zeros(M, M, dtype=torch.long, device=raw.device)          # 0 R, 1 G2, 2 G1, 3 B
    ph[1::2, 0::2], ph[0::2, 1::2], ph[1::2, 1::2] = 1, 2, 3
    R = torch.where(ph == 0, raw, torch.where(ph == 2, a1, torch.where(ph == 1, a0, dg)))
    G = torch.where((ph == 1) | (ph == 2), raw, g_rb)
    B = torch.where(ph == 3, raw, torch.where(ph == 1, a1, torch.where(ph == 2, a0, dg)))
    return torch.stack([R, G, B], -1)


def white_balance(rgb_gray):
    """Gains [3] that make the mean RGB of a gray region equal (green kept)."""
    m = rgb_gray.reshape(-1, 3).mean(0)
    return m[1] / m


def fit_ccm(rgb, xyz, white=None):
    """3 x 3 matrix M with xyz ~ M rgb over patches (rgb, xyz [P, 3], rgb after white balance), least squares; with white
    [3], constrained so that M (1, 1, 1) = white (a neutral input stays neutral)."""
    A, X = np.asarray(rgb, float), np.asarray(xyz, float)
    AtA_inv = np.linalg.inv(A.T @ A)
    M = (AtA_inv @ A.T @ X).T
    if white is not None:
        one = np.ones(3)
        u = AtA_inv @ one
        M = M - np.outer(M @ one - np.asarray(white, float), u) / (one @ u)
    return M


def process(raw, gains, ccm):
    """XYZ image [n, 2N, 2N, 3] from the raw image (black level already removed)."""
    rgb = demosaic(raw) * torch.as_tensor(gains, dtype=raw.dtype, device=raw.device)
    return rgb @ torch.as_tensor(ccm, dtype=raw.dtype, device=raw.device).T
