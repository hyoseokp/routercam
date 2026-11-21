"""Transfer functions of the four photodiodes of a 2 x 2 pixel unit from the coupled-wave solutions of the pupil.

For one wavelength, plane wave n and incident polarization q, the field E_nq(r) in the photodiode plane is synthesized on a
64 x 64 grid per unit cell from the propagating orders and scaled so that its power over the cell is the transmission of the
stack.  A lens focused at a height gives plane wave n the amplitude c_n = w_n^(1/2) exp[-i (phi_n + kz_n dz)], with phi_n the
phase of the co-polarized zeroth order of the unpatterned stack in the photodiode plane and dz the distance of the focus from
that plane (negative: above it).  The plane waves of one scene point interfere, so the response of site b to a scene pattern
of spatial frequency f is

    H_b(f) = 1/2 sum_q sum_{n, n': s_n - s_n' = lambda f} c_n c_n'^* int_b E_nq . E_n'q^* d^2r,

on the grid of differences of the direction sines.  H_b(0) is the share of the light on the unit cell that reaches site b.
H_b is then interpolated to the frequencies of the scene model (kx, ky [F, A], cycles/um: lattice frequencies of the field
and their aliases), with the phase ramp of the site position taken out before the interpolation and put back after it.

Sites, in this order: R (x < p, y < p), G2 (x > p, y < p), G1 (x < p, y > p), B (x > p, y > p), with p the pixel pitch and x
along the first index of the pattern.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .materials import index
from .pupil import pupil_weights

SITES = ("R", "G2", "G1", "B")
NG = 64                    # samples of the photodiode plane per period and axis


class TransferModel:
    """Transfer functions at one field point.

    sx, sy, iv, jv: the pupil grid (pupil.pupil_grid) with spacing ds; cra: chief-ray angle (deg); orders: Fourier orders per
    axis; empty_amps: field below the unpatterned stack for every solve (solver.StackSolver.empty_amplitudes); dz: focus
    of the lens relative to the photodiode plane (um, negative above); kx, ky [F, A]: frequencies of the scene model
    (cycles/um); spacer_um: depth of the photodiode plane below the last layer; period_um: period of the pixel unit."""

    def __init__(self, sx, sy, iv, jv, ds, cra, wavelengths_nm, orders, empty_amps, dz, kx, ky, spacer_um=1.25, period_um=2.0):
        dev = empty_amps.device
        cd, rd = torch.complex128, torch.float64
        self.nd, self.ox = len(sx), int(orders)
        J = np.arange(-orders, orders + 1)
        self.nJ, self.N2 = len(J), len(J) ** 2
        self.m = m = int(max(iv.max(), jv.max()))
        self.nf = nf = 2 * m + 1
        self.didx = torch.as_tensor(((iv[:, None] - iv[None, :] + m) * nf + (jv[:, None] - jv[None, :] + m)).ravel(), device=dev)
        P = float(period_um)
        x = (np.arange(NG) + 0.5) * P / NG
        lo = torch.as_tensor(x < P / 2, device=dev)
        self.quad = {"R": (lo, lo), "G2": (~lo, lo), "G1": (lo, ~lo), "B": (~lo, ~lo)}
        self.site_c = {"R": (0.25 * P, 0.25 * P), "G2": (0.75 * P, 0.25 * P), "G1": (0.25 * P, 0.75 * P),
                       "B": (0.75 * P, 0.75 * P)}
        self.c4 = math.cos(math.radians(cra)) ** 4
        self.dA = (P / NG) ** 2
        w = pupil_weights(sx, sy, cra)
        self.k = []
        for j, wl in enumerate(wavelengths_nm):
            lam = wl / 1000.0
            k0 = 2 * np.pi / lam
            ns = index("SiO2", lam)
            G = 2 * np.pi / P * J
            kxo = k0 * sx[:, None, None] + G[None, :, None] + 0 * G[None, None, :]
            kyo = k0 * sy[:, None, None] + 0 * G[None, :, None] + G[None, None, :]
            kz = np.sqrt((ns * k0) ** 2 - kxo ** 2 - kyo ** 2 + 0j)
            prop = np.real(kz) > 0
            kzin = k0 * np.sqrt(1 - sx ** 2 - sy ** 2)
            ph = np.exp(1j * kz * spacer_um) * prop
            ex_ = np.exp(1j * np.outer(G, x))
            bl = np.exp(1j * k0 * (sx[:, None, None] * x[None, :, None] + sy[:, None, None] * x[None, None, :]))
            fa = empty_amps[j * self.nd:(j + 1) * self.nd].detach().to("cpu", cd).numpy()
            exb = fa[:, :self.N2, :].reshape(self.nd, self.nJ, self.nJ, 2)
            eyb = fa[:, self.N2:, :].reshape(self.nd, self.nJ, self.nJ, 2)
            zero = np.stack([exb[:, orders, orders, 0], eyb[:, orders, orders, 1]], 0)
            zero = zero * np.exp(1j * kz[:, orders, orders] * spacer_um)[None]
            kz0 = k0 * np.sqrt(ns ** 2 - sx ** 2 - sy ** 2)
            lens = np.sqrt(w)[None, :] * np.exp(-1j * (np.angle(zero) + kz0[None, :] * dz))
            det = np.sqrt(w)[None, :] * np.exp(-1j * np.angle(zero))
            fs = ds / lam                                              # frequency step of the difference grid, cycles/um
            u = np.stack([kx, ky], -1) / fs + m
            i0 = np.floor(u).astype(int)
            t = u - i0
            ok = ((u >= -1e-12) & (u <= nf - 1 + 1e-12)).all(-1)
            i0 = np.clip(i0, 0, nf - 1)
            i1 = np.clip(i0 + 1, 0, nf - 1)
            ids, wts = [], []
            for (ax, ay), (wa, wb) in (((i0[..., 0], i0[..., 1]), (1 - t[..., 0], 1 - t[..., 1])),
                                       ((i1[..., 0], i0[..., 1]), (t[..., 0], 1 - t[..., 1])),
                                       ((i0[..., 0], i1[..., 1]), (1 - t[..., 0], t[..., 1])),
                                       ((i1[..., 0], i1[..., 1]), (t[..., 0], t[..., 1]))):
                ids.append(ax * nf + ay)
                wts.append(wa * wb * ok)
            nodes = (np.arange(nf) - m) * fs

            def tc(a, dt=cd):
                return torch.as_tensor(a, device=dev, dtype=dt)
            self.k.append(dict(kx=tc(kxo), ky=tc(kyo), kz=tc(kz), prop=tc(prop, rd), kzin=tc(kzin, rd), ph=tc(ph), Ex=tc(ex_),
                               bl=tc(bl), lens=tc(lens), detector=tc(det), ids=torch.as_tensor(np.stack(ids, -1), device=dev),
                               wts=tc(np.stack(wts, -1), rd), fs=fs, nx=tc(np.repeat(nodes, nf), rd),
                               ny=tc(np.tile(nodes, nf), rd),
                               gx=tc(kx, rd), gy=tc(ky, rd)))

    def fields(self, amps, j):
        """Field in the photodiode plane at wavelength j, [plane wave, pol, component, x, y], scaled to the power
        transmitted into the substrate, and that transmission [plane wave, pol]."""
        nd, nJ, N2, K = self.nd, self.nJ, self.N2, self.k[j]
        c = amps[j * nd:(j + 1) * nd].to(torch.complex128)
        ex = c[:, :N2, :].reshape(nd, nJ, nJ, 2).permute(0, 3, 1, 2)
        ey = c[:, N2:, :].reshape(nd, nJ, nJ, 2).permute(0, 3, 1, 2)
        kx, ky, kz = K["kx"][:, None], K["ky"][:, None], K["kz"][:, None]
        ez = -(kx * ex + ky * ey) / kz
        flux = K["kz"].real[:, None] * (ex.abs() ** 2 + ey.abs() ** 2 + ez.abs() ** 2) * K["prop"][:, None]
        T = flux.sum((2, 3)) / K["kzin"][:, None]
        E = torch.stack([torch.einsum("npjl,jx,ly->npxy", comp * K["ph"][:, None], K["Ex"], K["Ex"]) * K["bl"][:, None]
                         for comp in (ex, ey, ez)], 2)
        tot = (E.abs() ** 2).sum((2, 3, 4)) * self.dA
        return E * torch.sqrt(T / tot)[:, :, None, None, None], T

    def __call__(self, amps, focus="lens", grid=None):
        """H [site, wavelength, F, A] and H0 [site, wavelength] (complex128) and the transmission T [wavelength, plane wave,
        pol] for the field amps [solve, 2N, 2].  focus "lens": the lens of the camera (dz); "detector": the lens focused on
        the photodiode plane, as for the CFA.  grid: a dict that receives H on the difference grid per (wavelength, site)."""
        Hs, H0s, Ts = [], [], []
        for j, K in enumerate(self.k):
            E, T = self.fields(amps, j)
            cv = K[focus]
            Hb, H0b = [], []
            for b in SITES:
                mx, my = self.quad[b]
                Eb = E[:, :, :, mx][:, :, :, :, my].reshape(self.nd, 2, -1)
                O = torch.einsum("npk,mpk->pnm", Eb, Eb.conj()) * self.dA
                Mn = ((cv[:, :, None] * O * cv.conj()[:, None, :]).sum(0) / 2).reshape(-1)
                H = torch.zeros(self.nf * self.nf, dtype=Mn.dtype, device=Mn.device).index_add(0, self.didx, Mn)
                if grid is not None:
                    grid[(j, b)] = H.detach().reshape(self.nf, self.nf).cpu().numpy()
                cx, cy = self.site_c[b]
                hx = H[(self.m + 1) * self.nf + self.m] * np.exp(-2j * math.pi * K["fs"] * cx)
                hy = H[self.m * self.nf + self.m + 1] * np.exp(-2j * math.pi * K["fs"] * cy)
                cx = cx + torch.atan2(hx.imag, hx.real) / (2 * math.pi * K["fs"])
                cy = cy + torch.atan2(hy.imag, hy.real) / (2 * math.pi * K["fs"])
                ramp = torch.exp(-2j * math.pi * (K["nx"] * cx + K["ny"] * cy))
                Hb.append(((H * ramp)[K["ids"]] * K["wts"]).sum(-1) * torch.exp(2j * math.pi * (K["gx"] * cx + K["gy"] * cy)))
                H0b.append(H[self.m * self.nf + self.m])
            Hs.append(torch.stack(Hb))
            H0s.append(torch.stack(H0b))
            Ts.append(T)
        return torch.stack(Hs, 1), torch.stack(H0s, 1), torch.stack(Ts)

    def cfa(self, empty_amps, filters):
        """H, H0 of the CFA: the pixel squares of the unpatterned stack with the lens focused on the photodiode plane,
        normalized to unit total over the four sites, times cos^4 theta_c and the filter transmission filters [3, wavelength]
        (rows R, G, B)."""
        H, H0, _ = self(empty_amps, "detector")
        f4 = torch.as_tensor(np.asarray(filters, float)[[0, 1, 1, 2]], device=H.device, dtype=torch.float64)
        sc = (self.c4 * f4 / H0.real.sum(0)[None]).to(torch.complex128)
        return H * sc[:, :, None, None], H0 * sc
