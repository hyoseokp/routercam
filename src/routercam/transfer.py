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

from .materials import absorption_um, complex_index, index
from .pupil import pupil_weights

SITES = ("R", "G2", "G1", "B")
NG = 64                    # samples of the photodiode plane per period and axis


def depth_rule(depth_um, edges=(0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0), nodes=4):
    """Gauss-Legendre nodes and weights on [0, depth_um] (um), dense near the surface where blue light is absorbed."""
    e = np.unique(np.r_[[x for x in edges if x < depth_um], depth_um])
    x, w = np.polynomial.legendre.leggauss(nodes)
    zs = [(a + b) / 2 + (b - a) / 2 * x for a, b in zip(e, e[1:])]
    ws = [(b - a) / 2 * w for a, b in zip(e, e[1:])]
    return np.concatenate(zs), np.concatenate(ws)


class TransferModel:
    """Transfer functions at one field point.

    sx, sy, iv, jv: the pupil grid (pupil.pupil_grid) with spacing ds; cra: chief-ray angle (deg); orders: Fourier orders per
    axis; empty_amps: field below the unpatterned stack for every solve (solver.StackSolver.empty_amplitudes); dz: focus
    of the lens relative to the photodiode plane (um, negative above); kx, ky [F, A]: frequencies of the scene model
    (cycles/um); spacer_um: depth of the photodiode plane below the last layer; period_um: period of the pixel unit.

    photodiode: how a photodiode counts light.
      "plane"   the power that crosses its pixel square in the photodiode plane (SiO2 below the stack); the quantum
                efficiency 0.9 [1 - exp(-alpha_Si 3 um)] is applied by the decoder (the model of the paper);
      "column"  silicon below the stack (amps is the field in silicon) with ideal deep-trench isolation: the power that
                enters the silicon through its pixel square, times 1 - exp(-alpha_Si si_depth_um) (self.qe);
      "volume"  silicon without isolation: the power absorbed in the silicon column under its pixel square between the
                surface and si_depth_um, light that crosses into a neighbor counted there (self.qe = 1);
      "dti"     silicon with deep-trench isolation down to dti_depth_um, the trenches a patterned layer of the stack (amps is
                the field in the silicon below the trenches): the flux into the pixel square at the silicon surface (aux,
                from solver.MaterialStackSolver.field_and_surface) minus the flux that leaves it at the trench depth, plus
                the power absorbed in its column from there to si_depth_um.  Light that passes si_depth_um is lost, or
                comes back once with back_reflection and is absorbed in the same pixel (no interference with the downward
                wave: the fringes of a silicon slab average out over wavelength and thickness).
    For "column", "volume" and "dti" the photodiode plane is the silicon surface (spacer_um = 0, the spacer a layer of the
    stack).

    weights, phase: intensity weight [n] of each plane wave and the phase [wavelength, n] (radians, a tensor that may carry
    a gradient) that a real lens adds to it (pupil.LensOptics); by default the weights of the ideal pupil and no phase.
    defocus (an attribute, None or a number or tensor in um that may carry a gradient): the focus of the lens stands that
    much farther from the photodiodes than dz says, which gives plane wave n the phase kz_n defocus."""

    def __init__(self, sx, sy, iv, jv, ds, cra, wavelengths_nm, orders, empty_amps, dz, kx, ky, spacer_um=1.25, period_um=2.0,
                 photodiode="plane", si_depth_um=3.0, dti_depth_um=0.0, back_reflection=0.0, weights=None, phase=None):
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
        w = pupil_weights(sx, sy, cra) if weights is None else np.asarray(weights, float)
        self.c4 = float(w.sum())                                # relative illumination: cos^4 theta_c for the ideal pupil
        self.phase, self.defocus = phase, None
        self.dA = (P / NG) ** 2
        self.area = P * P
        if photodiode not in ("plane", "column", "volume", "dti"):
            raise ValueError("photodiode must be plane, column, volume or dti")
        self.photodiode = photodiode
        self.below = si_depth_um - (dti_depth_um if photodiode == "dti" else 0.0)       # silicon without trenches
        alpha = [absorption_um("Si", w / 1000.0) for w in wavelengths_nm]
        self.qe = None if photodiode == "plane" else np.array(
            [1.0 - math.exp(-a_ * si_depth_um) if photodiode == "column" else 1.0 for a_ in alpha])
        self.back = [back_reflection * (1.0 - math.exp(-a_ * si_depth_um)) for a_ in alpha]
        zq, wq = depth_rule(max(self.below, 1e-6))
        self.k = []
        for j, wl in enumerate(wavelengths_nm):
            lam = wl / 1000.0
            k0 = 2 * np.pi / lam
            ns = index("SiO2", lam)
            G = 2 * np.pi / P * J
            kxo = k0 * sx[:, None, None] + G[None, :, None] + 0 * G[None, None, :]
            kyo = k0 * sy[:, None, None] + 0 * G[None, :, None] + G[None, None, :]
            nm = ns if photodiode == "plane" else complex_index("Si", lam)
            kz = np.sqrt((nm * k0) ** 2 - kxo ** 2 - kyo ** 2 + 0j)
            prop = np.real(kz) > 0 if photodiode == "plane" else np.ones(kz.shape, bool)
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
                               bl=tc(bl), lens=tc(lens), detector=tc(det), kz0=tc(kz0, rd), ids=torch.as_tensor(np.stack(ids, -1), device=dev),
                               wts=tc(np.stack(wts, -1), rd), fs=fs, nx=tc(np.repeat(nodes, nf), rd),
                               ny=tc(np.tile(nodes, nf), rd),
                               gx=tc(kx, rd), gy=tc(ky, rd), zq=tc(np.exp(1j * kz[None] * zq[:, None, None, None])),
                               wq=wq * (k0 ** 2) * complex(nm * nm).imag, k0=k0, end=tc(np.exp(1j * kz * self.below))))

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

    def _orders(self, amps, j):
        """Order amplitudes ex, ey, ez [plane wave, pol, jx, jy] at wavelength j."""
        nd, nJ, N2, K = self.nd, self.nJ, self.N2, self.k[j]
        c = amps[j * nd:(j + 1) * nd].to(torch.complex128)
        ex = c[:, :N2, :].reshape(nd, nJ, nJ, 2).permute(0, 3, 1, 2)
        ey = c[:, N2:, :].reshape(nd, nJ, nJ, 2).permute(0, 3, 1, 2)
        ez = -(K["kx"][:, None] * ex + K["ky"][:, None] * ey) / K["kz"][:, None]
        return ex, ey, ez

    def _synth(self, comps, ph, K):
        """Fields on the 64 x 64 grid from order amplitudes, [plane wave, pol, component, x, y]."""
        return torch.stack([torch.einsum("npjl,jx,ly->npxy", c * ph[:, None], K["Ex"], K["Ex"]) * K["bl"][:, None]
                            for c in comps], 2)

    def _site(self, F, b):
        mx, my = self.quad[b]
        return F[:, :, :, mx][:, :, :, :, my].reshape(F.shape[0], F.shape[1], F.shape[2], -1)

    def _flux(self, ex, ey, hx, hy, K):
        """{site: [pol, n, n']} flux through the pixel squares, 1/2 (E_n x H_n'^* + c.c.) . z, over the incident flux."""
        one = torch.ones_like(K["kz"])
        E, Hd = self._synth((ex, ey), one, K), self._synth((hx, hy), one, K)
        norm = 1.0 / (torch.sqrt(K["kzin"][:, None] * K["kzin"][None, :]) * self.area)
        out = {}
        for b in SITES:
            Eb, Hb = self._site(E, b), self._site(Hd, b)
            B = (torch.einsum("npk,mpk->pnm", Eb[:, :, 0], Hb[:, :, 1].conj())
                 - torch.einsum("npk,mpk->pnm", Eb[:, :, 1], Hb[:, :, 0].conj())) * self.dA
            out[b] = (B + B.conj().transpose(1, 2)) / 2 * norm[None]
        return out

    def _down(self, ex, ey, ez, K):
        """Tangential H of the downward waves in silicon (units with w mu0 = 1) and their flux through the pixel squares."""
        kx, ky, kz = K["kx"][:, None], K["ky"][:, None], K["kz"][:, None]
        return self._flux(ex, ey, ky * ez - kz * ey, kz * ex - kx * ez, K)

    def _volume(self, ex, ey, ez, K):
        """{site: [pol, n, n']} power absorbed in the silicon column under each pixel square over the depth of the rule,
        k0^2 Im(eps) E_n . E_n'^*, over the incident flux."""
        norm = 1.0 / (torch.sqrt(K["kzin"][:, None] * K["kzin"][None, :]) * self.area)
        out = {b: 0.0 for b in SITES}
        for q in range(K["zq"].shape[0]):
            E = self._synth((ex, ey, ez), K["zq"][q], K)
            for b in SITES:
                Eb = self._site(E, b).reshape(self.nd, 2, -1)
                out[b] = out[b] + float(K["wq"][q]) * torch.einsum("npk,mpk->pnm", Eb, Eb.conj()) * self.dA * norm[None]
        return out

    def overlaps(self, amps, j, aux=None):
        """Share of the light on the unit cell that site b counts, for every pair of plane waves, {site: O [pol, n, n']}, at
        wavelength j, and the transmission T [plane wave, pol] (plane: into the substrate; column: into the silicon;
        volume, dti: absorbed in the silicon).  aux: for "dti", (E orders, H orders, incident flux) at the silicon surface."""
        K = self.k[j]
        out = {}
        if self.photodiode == "plane":
            E, T = self.fields(amps, j)
            for b in SITES:
                Eb = self._site(E, b).reshape(self.nd, 2, -1)
                out[b] = torch.einsum("npk,mpk->pnm", Eb, Eb.conj()) * self.dA
            return out, T
        ex, ey, ez = self._orders(amps, j)
        if self.photodiode == "column":
            out = self._down(ex, ey, ez, K)
        elif self.photodiode == "volume":
            out = self._volume(ex, ey, ez, K)
        else:
            nd, nJ, N2 = self.nd, self.nJ, self.N2
            e0, h0 = (a[j * nd:(j + 1) * nd].to(torch.complex128) for a in aux[:2])

            def split(c):
                x = c[:, :N2, :].reshape(nd, nJ, nJ, 2).permute(0, 3, 1, 2)
                return x, c[:, N2:, :].reshape(nd, nJ, nJ, 2).permute(0, 3, 1, 2)
            (sx_, sy_), (hx, hy) = split(e0), split(h0)
            surf = self._flux(sx_, sy_, K["k0"] * hx, K["k0"] * hy, K)
            left = self._down(ex, ey, ez, K)                    # leaves the trench region downward
            vol = self._volume(ex, ey, ez, K) if self.below > 1e-6 else {b: 0.0 for b in SITES}
            if self.back[j]:
                end = K["end"][:, None]
                lost = self._down(ex * end, ey * end, ez * end, K) if self.below > 1e-6 else left
            for b in SITES:
                out[b] = surf[b] - left[b] + vol[b] + (self.back[j] * lost[b] if self.back[j] else 0.0)
        T = sum(torch.diagonal(out[b], dim1=1, dim2=2).real for b in SITES).T
        return out, T

    def intensity(self, amps, j, T, aux=None):
        """|E|^2 of every plane wave on the 64 x 64 grid at wavelength j, [plane wave, x, y], mean of the two incident
        polarizations: in the photodiode plane ("plane"), just below the silicon surface ("column", "volume") or, for
        "dti", of the tangential field at the silicon surface (aux).  T [plane wave, pol] is the transmission that
        overlaps() returns; each map is scaled so that its mean over the unit cell is the share of the light of its
        plane wave that the four sites count."""
        K = self.k[j]
        if self.photodiode == "dti":
            nd, nJ, N2 = self.nd, self.nJ, self.N2
            c = aux[0][j * nd:(j + 1) * nd].to(torch.complex128)
            comps = (c[:, :N2, :].reshape(nd, nJ, nJ, 2).permute(0, 3, 1, 2),
                     c[:, N2:, :].reshape(nd, nJ, nJ, 2).permute(0, 3, 1, 2))
        else:
            comps = self._orders(amps, j)
        ph = K["ph"] if self.photodiode == "plane" else torch.ones_like(K["kz"])
        I = (self._synth(comps, ph, K).abs() ** 2).sum(2)
        return (I / I.mean((2, 3), keepdim=True).clamp(min=1e-300) * T[:, :, None, None]).mean(1)

    def __call__(self, amps, focus="lens", grid=None, aux=None):
        """H [site, wavelength, F, A] and H0 [site, wavelength] (complex128) and the transmission T [wavelength, plane wave,
        pol] for the field amps [solve, 2N, 2].  focus "lens": the lens of the camera (dz); "detector": the lens focused on
        the photodiode plane, as for the CFA.  grid: a dict that receives H on the difference grid per (wavelength, site).
        aux: the fields at the silicon surface for photodiode "dti" (see overlaps)."""
        Hs, H0s, Ts = [], [], []
        for j, K in enumerate(self.k):
            Os, T = self.overlaps(amps, j, aux)
            cv = K[focus]
            if self.phase is not None:
                cv = cv * torch.exp(1j * self.phase[j].to(cv.device))[None, :]
            if self.defocus is not None and focus == "lens":
                cv = cv * torch.exp(1j * K["kz0"] * self.defocus)[None, :]
            Hb, H0b = [], []
            for b in SITES:
                Mn = ((cv[:, :, None] * Os[b] * cv.conj()[:, None, :]).sum(0) / 2).reshape(-1)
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
