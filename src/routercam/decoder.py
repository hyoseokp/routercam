"""Signals, noise, linear decoder and CIEDE2000 score of hyperspectral scenes for a sensor given by its transfer functions.

Scene     a crop of 128 x 128 samples (half the pixel pitch) at nine wavelengths, a periodic patch of 32 x 32 unit cells.  Its
          contrast c = I / ref - 1 about a reference spectrum ref, the mean spectrum of the whole scene (the white of the frame,
          known to the decoder) scaled to the mean of the crop, enters through its Fourier coefficients on the lattice of the
          field and their aliases.
Signals   mean charge of site s in a unit = m0_s + sum over wavelengths and aliases of H_s mu c, with mu = ref phi / 4 photons
          per pixel area and wavelength sample and phi photons per unit cell; H [site, wavelength, F, A] and H0 [site,
          wavelength] in decoder form (decoder_form) include the quantum efficiency.  Shot and read noise, variance
          max(mean charge, 0) + READ^2; SensorNoise adds dark current, gain and offset non-uniformity, the full-well
          capacity and the gain and bit depth of the readout (its defaults add nothing).
Decoder   linear minimum-mean-square-error estimate of the CIE XYZ image of output pixels (one per photodiode) per lattice
          frequency from the four signals.  Prior: spatial power spectrum S0 / (k^2 + K0^2)^(ALPHA/2) with the spectral
          correlation CL of scene contrast; the mean of the crop is estimated as any other frequency.
Score     mean CIEDE2000 per output pixel against the image of the lens on the same pixels, white = the mean color of the crop
          scaled to its 99th-percentile luminance.  sampled(): one draw of Poisson and read noise.  expected(): the noise passes
          the decoder as a 3 x 3 covariance of XYZ per pixel, and the mean CIEDE2000 over it is taken at fixed cubature points
          (DRAWS standard-normal vectors per pixel and their negatives, the same at every call), so it is deterministic and
          differentiable in H and H0.
The constants (frequency grid, lens, prior, color matching, quantum efficiency) come from routercam.constants.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch


def decoder_form(H, H0, qe, single=False):
    """Transfer functions of transfer.TransferModel (share of the light on the unit cell) in the form the decoder takes:
    4 conj(H) QE and 4 Re(H0) QE, in complex64 / float32 with single."""
    cd, rd = (torch.complex64, torch.float32) if single else (torch.complex128, torch.float64)
    q = torch.as_tensor(qe, device=H.device, dtype=torch.float64)
    return (4.0 * torch.conj(H) * q[None, :, None, None]).to(cd), (4.0 * H0.real * q[None]).to(rd)


def lab(X, white):
    """CIELAB of XYZ [..., 3] for the white [..., 3] (broadcast)."""
    t = X / white
    d = 6.0 / 29.0
    f = torch.where(t > d ** 3, t.clamp(min=1e-12) ** (1.0 / 3.0), t / (3 * d * d) + 4.0 / 29.0)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def de00(l1, l2, eps=1e-20):
    """CIEDE2000 color difference of two CIELAB arrays [..., 3] (Sharma et al. 2005); eps keeps the square roots
    differentiable at zero chroma and zero difference."""
    L1, a1, b1 = l1.unbind(-1)
    L2, a2, b2 = l2.unbind(-1)
    rad = math.pi / 180.0

    def hyp(x, y):
        return torch.sqrt(x * x + y * y + eps)
    Cb = (hyp(a1, b1) + hyp(a2, b2)) / 2
    G = 0.5 * (1 - torch.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = a1 * (1 + G), a2 * (1 + G)
    C1p, C2p = hyp(a1p, b1), hyp(a2p, b2)
    h1 = torch.remainder(torch.atan2(b1, a1p) / rad, 360.0)
    h2 = torch.remainder(torch.atan2(b2, a2p) / rad, 360.0)
    dh = h2 - h1
    dh = torch.where(dh > 180, dh - 360, torch.where(dh < -180, dh + 360, dh))
    dL, dC, dH = L2 - L1, C2p - C1p, 2 * torch.sqrt(C1p * C2p + eps) * torch.sin(dh * rad / 2)
    Lb, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1 + h2
    hb = torch.where((h1 - h2).abs() > 180, torch.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2), hs / 2)
    T = (1 - 0.17 * torch.cos((hb - 30) * rad) + 0.24 * torch.cos(2 * hb * rad) + 0.32 * torch.cos((3 * hb + 6) * rad)
         - 0.20 * torch.cos((4 * hb - 63) * rad))
    SL = 1 + 0.015 * (Lb - 50) ** 2 / torch.sqrt(20 + (Lb - 50) ** 2)
    SC = 1 + 0.045 * Cbp
    SH = 1 + 0.015 * Cbp * T
    RT = -2 * torch.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7)) * torch.sin(60 * torch.exp(-(((hb - 275) / 25) ** 2)) * rad)
    return torch.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2 + RT * (dC / SC) * (dH / SH) + eps)


@dataclasses.dataclass
class SensorNoise:
    """Noise of a photodiode and its readout, charges in electrons.  The defaults are the model of the paper (shot noise and
    the read noise of routercam.constants); every field is a setting of the sensor that the user chooses.

    read          rms read noise (None: constants READ = 1.5 electrons)
    dark_current  electrons per second, and exposure_s the integration time in seconds: their product is the mean dark
                  charge of one exposure, which adds shot noise and is subtracted as the black level
    prnu          photo-response non-uniformity, relative rms of the gain of a pixel
    dsnu          dark-signal non-uniformity, rms of the fixed offset of a pixel (electrons)
    full_well     full-well capacity: the charge (signal plus dark) at which a photodiode saturates
    adc_gain      electrons per digital number of the readout (None: no quantization), and adc_bits its number of bits:
                  the readout saturates at 2^adc_bits - 1 digital numbers
    """
    read: float | None = None
    dark_current: float = 0.0
    exposure_s: float = 0.0
    prnu: float = 0.0
    dsnu: float = 0.0
    full_well: float | None = None
    adc_gain: float | None = None
    adc_bits: int | None = None

    @property
    def dark(self):
        """Mean dark charge of one exposure (electrons)."""
        return self.dark_current * self.exposure_s

    @property
    def saturation(self):
        """Largest charge (signal plus dark) that is read out, or None."""
        lim = [self.full_well] if self.full_well is not None else []
        if self.adc_gain and self.adc_bits:
            lim.append(self.adc_gain * (2 ** int(self.adc_bits) - 1))
        return min(lim) if lim else None

    def is_default(self):
        return (self.read is None and not self.dark and not self.prnu and not self.dsnu and self.saturation is None
                and not self.adc_gain)

    def clip(self, mean):
        """Mean signal charge limited by the saturation (the dark charge takes its part of the well)."""
        sat = self.saturation
        return mean if sat is None else mean.clamp(max=sat - self.dark)

    def variance(self, mean, read):
        """Variance of the charge of a photodiode with this mean signal: shot noise of signal and dark charge, read noise,
        the non-uniformities as noise of a random pixel, quantization.  Saturation is not in it (see clip)."""
        v = (mean + self.dark).clamp(min=0) + read ** 2
        if self.prnu:
            v = v + (self.prnu * mean) ** 2
        if self.dsnu:
            v = v + self.dsnu ** 2
        if self.adc_gain:
            v = v + self.adc_gain ** 2 / 12.0
        return v

    def draw(self, mean, read, gen):
        """One draw of the charge, black level removed, for the mean signal mean [n, 4, N, N]."""
        sig = mean.clamp(min=0)
        if self.prnu:
            sig = sig * (1.0 + self.prnu * torch.randn(sig.shape, generator=gen, device=sig.device, dtype=sig.dtype))
        q = torch.poisson(sig + self.dark, generator=gen)
        if self.full_well is not None:
            q = q.clamp(max=self.full_well)
        q = q + read * torch.randn(q.shape, generator=gen, device=q.device, dtype=q.dtype)
        if self.dsnu:
            q = q + self.dsnu * torch.randn(q.shape, generator=gen, device=q.device, dtype=q.dtype)
        if self.adc_gain:
            q = torch.round(q / self.adc_gain)
            if self.adc_bits:
                q = q.clamp(max=2 ** int(self.adc_bits) - 1)
            q = q * self.adc_gain
        return q - self.dark


def sensor_noise(spec):
    """SensorNoise from None, a SensorNoise, a dict of its fields or a text like "full_well=6000,dark_current=30,
    exposure_s=0.033,prnu=0.01,dsnu=0.5,read=1.2,adc_gain=0.25,adc_bits=14"."""
    if spec is None or isinstance(spec, SensorNoise):
        return spec or SensorNoise()
    if isinstance(spec, str):
        spec = dict(kv.split("=") for kv in spec.split(",") if kv)
    return SensorNoise(**{k: (int(float(v)) if k == "adc_bits" else float(v)) for k, v in spec.items()})


def solve_right(A, B):
    """X with X A = B for Hermitian positive definite A [..., k, k] with small k and B [..., m, k].  On the CPU this is
    torch.linalg.solve.  On a GPU it is the elimination written out over the k rows (no pivoting, as A is positive
    definite): the library call takes a batch of small systems one at a time when cuSOLVER is the preferred library,
    which the coupled-wave solver asks for."""
    if not A.is_cuda:
        return torch.linalg.solve(A, B, left=False)
    k = A.shape[-1]
    ra = [A[..., i, :] for i in range(k)]                 # A Y = B^H, X = Y^H
    rc = [B[..., :, i].conj() for i in range(k)]
    for i in range(k):
        p = ra[i][..., i:i + 1]
        ra[i], rc[i] = ra[i] / p, rc[i] / p
        for j in range(k):
            if j != i:
                f = ra[j][..., i:i + 1]
                ra[j], rc[j] = ra[j] - f * ra[i], rc[j] - f * rc[i]
    return torch.stack(rc, -1).conj()


class Decoder:
    """Scenes, prior and score for one set of crops.

    const: dict of routercam.constants; cubes [crop, 9, 128, 128] photon radiance and white [crop, 9] the mean spectrum of the
    scene of each crop; single: complex64 instead of complex128; chunk: crops per batch; draws: cubature vectors per pixel;
    noise: SensorNoise (None: the model of the paper), known to the decoder."""

    def __init__(self, const, cubes, white, device=None, single=False, chunk=24, draws=2, noise=None):
        Z = const
        self.noise = sensor_noise(noise)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cd, self.rd = (torch.complex64, torch.float32) if single else (torch.complex128, torch.float64)

        def t(a, d=None):
            return torch.as_tensor(np.asarray(a), device=self.dev, dtype=d)
        self.N, self.NPX, self.chunk = int(Z["NCELL"]), int(Z["NPX"]), chunk
        self.READ = float(Z["READ"]) if self.noise.read is None else float(self.noise.read)
        N, NPX = self.N, self.NPX
        self.F, self.A = Z["KX"].shape
        self.qe = np.asarray(Z["QE"], float)
        var = np.where(Z["VALID"], float(Z["S0"]) / (Z["KR"] ** 2 + float(Z["K0"]) ** 2) ** (float(Z["ALPHA"]) / 2)
                       / float(Z["LF"]) ** 2, 0.0)
        self.V = t(var, self.rd)
        self.CL = t(Z["CL"], self.cd)
        self.LW = t(Z["LENS"] * (Z["WOUT"] * Z["INB"])[None], self.cd)
        self.CX = t(Z["CX"], self.rd)
        ok = Z["INB"]
        self.ok = t(ok)
        self.lin = t(((Z["QX"] + N) * 2 * N + Z["QY"] + N)[ok])
        r = np.array([(0, 0), (0, 1), (1, 0), (1, 1)])
        self.PH = t(np.exp(2j * np.pi * (Z["QX"][None] * r[:, 0, None, None] + Z["QY"][None] * r[:, 1, None, None]) / (2 * N))
                    * ok[None], self.cd)
        I = t(cubes, torch.float64)
        self.C = I.shape[0]
        mean = I.mean((2, 3))
        w = t(white, torch.float64)
        refm = w * (mean.sum(1) / w.sum(1))[:, None]
        self.s = (refm / refm.sum(1, keepdim=True)).to(self.rd)
        ix = t(np.clip(Z["QX"] + NPX // 2, 0, NPX - 1))
        iy = t(np.clip(Z["QY"] + NPX // 2, 0, NPX - 1))
        va = t(Z["VALID"])
        cq = []
        for i in range(0, self.C, 16):
            c = torch.fft.fftshift(torch.fft.fft2(I[i:i + 16] / refm[i:i + 16, :, None, None] - 1.0) / NPX ** 2, dim=(2, 3))
            cq.append(torch.where(va[None, None], c[:, :, ix, iy], 0).to(self.cd))
        self.cq = torch.cat(cq)
        xt = torch.einsum("wk,cw,wfa,cwfa->cfak", self.CX.to(self.cd), self.s.to(self.cd), self.LW, self.cq)
        self.Xt = self.image(xt) + (self.s @ self.CX)[:, None, None, :]
        Y = self.Xt[..., 1]
        p99 = torch.quantile(Y.reshape(self.C, -1).double(), 0.99, dim=1, interpolation="linear").to(self.rd)
        self.white = self.Xt.reshape(self.C, -1, 3).mean(1) * (p99 / Y.reshape(self.C, -1).mean(1))[:, None]
        self.lab_t = lab(self.Xt.clamp(min=1e-9), self.white[:, None, None, :])
        self.z = torch.randn(self.C, draws, 2 * N, 2 * N, 3, generator=torch.Generator().manual_seed(7),
                             dtype=torch.float32).to(self.dev, self.rd)

    def image(self, coef):
        """Real image [n, 2N, 2N, 3] of the output pixels from coefficients [n, F, A, 3] (aliases outside the band of the
        output pixels are left out)."""
        n, M = coef.shape[0], 2 * self.N
        T = torch.zeros(n, 3, M * M, dtype=coef.dtype, device=coef.device)
        T = T.index_add(2, self.lin, coef[:, self.ok].permute(0, 2, 1))
        return (torch.fft.ifft2(torch.fft.ifftshift(T.reshape(n, 3, M, M), dim=(2, 3))).real * M * M).permute(0, 2, 3, 1)

    def signals(self, H, H0, phi, idx):
        """Noise-free signal coefficients yf [n, 4, F], mean signals m0 [n, 4], mu [n, 9] and G = H mu for the crops idx at phi
        photons per unit cell."""
        mu = self.s[idx] * (phi / 4.0)
        G = H[None] * mu[:, None, :, None, None].to(self.cd)
        return torch.einsum("cswfa,cwfa->csf", G, self.cq[idx]), mu @ H0.T, mu, G

    def parts(self, H, H0, phi, idx):
        """For the crops idx at phi photons per unit cell: the map P [n, F, A, 3, 4] from the signal coefficients of the
        four sites to the coefficients of the estimated XYZ image, the noise-free signal coefficients yf [n, 4, F], the mean
        signals m0 [n, 4] and mu [n, 9]."""
        N, F, A = self.N, self.F, self.A
        yf, m0, mu, G = self.signals(H, H0, phi, idx)
        n = mu.shape[0]
        nco = ((m0 + self.READ ** 2) if self.noise.is_default() else self.noise.variance(m0, self.READ)) / N ** 2
        Gm = G.permute(0, 3, 1, 2, 4).reshape(n, F, 4, 9 * A)
        B = Gm.conj().transpose(2, 3).reshape(n, F, 9, A, 4) * self.V[None, :, None, :, None]
        SG = torch.einsum("vw,cfwas->cfvas", self.CL, B).reshape(n, F, 9 * A, 4)
        Syy = Gm @ SG + torch.diag_embed(nco.to(self.cd))[:, None]
        R = solve_right(Syy, SG).reshape(n, F, 9, A, 4)
        P = torch.einsum("wk,cw,wfa,cfwas->cfaks", self.CX.to(self.cd), mu.to(self.cd), self.LW, R)
        return P, yf, m0, mu

    def charge(self, yf, m0):
        """Mean charge of every site in every unit [n, 4, N, N] (electrons)."""
        N = self.N
        return m0[:, :, None, None] + N ** 2 * torch.fft.ifft2(torch.fft.ifftshift(yf.reshape(-1, 4, N, N), dim=(2, 3))).real

    def sampled(self, H, H0, phi, idx, gen):
        """Mean CIEDE2000 of each crop of idx for one draw of the noise (generator gen)."""
        N = self.N
        P, yf, m0, mu = self.parts(H, H0, phi, idx)
        yr = self.charge(yf, m0)
        if self.noise.is_default():
            yr = torch.poisson(yr.clamp(min=0), generator=gen) + self.READ * torch.randn(yr.shape, generator=gen,
                                                                                       device=self.dev, dtype=yr.dtype)
        else:
            yr = self.noise.draw(yr, self.READ, gen)
        yn = torch.fft.fftshift(torch.fft.fft2(yr - m0[:, :, None, None]) / N ** 2, dim=(2, 3)).reshape(-1, 4, self.F).to(self.cd)
        Xh = (self.image(torch.einsum("cfaks,csf->cfak", P, yn)) + (mu @ self.CX)[:, None, None, :]) / (phi / 4.0)
        return de00(self.lab_t[idx], lab(Xh.clamp(min=1e-9), self.white[idx][:, None, None, :])).mean((1, 2))

    def expected(self, H, H0, phi, idx):
        """Expected mean CIEDE2000 of each crop of idx over the noise (differentiable in H and H0)."""
        N = self.N
        P, yf, m0, mu = self.parts(H, H0, phi, idx)
        n, q = mu.shape[0], phi / 4.0
        mc = self.charge(yf, m0)
        if self.noise.is_default():
            v = mc.clamp(min=0) + self.READ ** 2
        else:
            if self.noise.saturation is not None:               # the mean charge stops at the saturation
                mc = self.noise.clip(mc)
                yf = torch.fft.fftshift(torch.fft.fft2(mc - m0[:, :, None, None]) / N ** 2, dim=(2, 3)).reshape(-1, 4, self.F)
                yf = yf.to(self.cd)
            v = self.noise.variance(mc, self.READ)
        Xm = (self.image(torch.einsum("cfaks,csf->cfak", P, yf)) + (mu @ self.CX)[:, None, None, :]) / q
        E = torch.einsum("cfaks,rfa->crksf", P, self.PH)
        K = torch.fft.ifft2(torch.fft.ifftshift(E.reshape(n, 4, 3, 4, N, N), dim=(4, 5))).real / q
        vf = torch.fft.fft2(v)[:, None]
        cov = {}
        for a, b in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
            cov[(a, b)] = torch.fft.ifft2((torch.fft.fft2(K[:, :, a] * K[:, :, b]) * vf).sum(2)).real

        def full(x):                                                    # pixel 2 x + r from [phase r, unit x]
            return x.reshape(n, 2, 2, N, N).permute(0, 3, 1, 4, 2).reshape(n, 2 * N, 2 * N)
        c = {k: full(val) for k, val in cov.items()}
        tiny = 1e-30
        l00 = torch.sqrt(c[(0, 0)].clamp(min=tiny))
        l10 = c[(0, 1)] / l00
        l20 = c[(0, 2)] / l00
        l11 = torch.sqrt((c[(1, 1)] - l10 ** 2).clamp(min=tiny))
        l21 = (c[(1, 2)] - l20 * l10) / l11
        l22 = torch.sqrt((c[(2, 2)] - l20 ** 2 - l21 ** 2).clamp(min=tiny))
        z0 = torch.zeros_like(l00)
        L = (torch.stack([l00, l10, l20], -1), torch.stack([z0, l11, l21], -1), torch.stack([z0, z0, l22], -1))
        wh = self.white[idx][:, None, None, :]
        lt = self.lab_t[idx]
        z = self.z[idx]
        out = 0.0
        for d in range(z.shape[1]):
            e = L[0] * z[:, d, :, :, 0:1] + L[1] * z[:, d, :, :, 1:2] + L[2] * z[:, d, :, :, 2:3]
            for sg in (1.0, -1.0):
                out = out + de00(lt, lab((Xm + sg * e).clamp(min=1e-9), wh)).mean((1, 2)) / (2 * z.shape[1])
        return out

    def batches(self, idx=None):
        """Index tensors of the crops idx (all by default) in batches of self.chunk."""
        idx = torch.arange(self.C, device=self.dev) if idx is None else idx
        return [idx[k:k + self.chunk] for k in range(0, len(idx), self.chunk)]
