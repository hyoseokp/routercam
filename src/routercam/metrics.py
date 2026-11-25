"""Image-quality metrics as sensor teams report them, for a sensor given by its transfer functions in decoder form.

A sensor images a synthetic scene (a ColorChecker chart, a flat gray patch or a slanted edge, as reflectance under an
illuminant) through the machinery of routercam.decoder; the raw mosaic is processed by routercam.isp with white balance and
a color correction matrix calibrated for that sensor on the noise-free chart, the same way for the router and for the CFA.

  chart_de     CIEDE2000 of the patch colors after the color correction (accuracy) and mean CIEDE2000 per pixel (with noise)
  ysnr         luminance SNR of an 18 % gray patch at given exposures, from the noise model through the linear processing
  snr10        exposure at which the luminance SNR is 10
  edge_sfr     spatial frequency response of the luminance from a slanted edge (ISO 12233), and MTF50

Exposure is in photons per unit cell (2 x 2 pixels) on average over the scene, as elsewhere in routercam.  The chart reflectances
are third-party data and are not included; load_chart reads them from a CSV (wavelength_nm, then 24 columns).
"""
from __future__ import annotations

import csv
import math

import numpy as np
import torch

from . import isp
from .constants import WL
from .decoder import Decoder, de00, lab, sensor_noise

D65 = np.array([93.43, 117.01, 114.86, 107.80, 104.41, 96.33, 90.01, 83.495, 82.28])   # CIE D65 at WL (relative power)


def load_chart(path):
    """Reflectances [24, 9] at WL from a CSV with columns wavelength_nm and 24 patches (linear interpolation)."""
    with open(path, newline="", encoding="utf8") as fh:
        rows = [r for r in csv.reader(ln for ln in fh if ln.strip() and not ln.startswith("#"))]
    data = np.array([[float(v) for v in r] for r in rows[1:]])
    o = np.argsort(data[:, 0])
    return np.array([np.interp(WL, data[o, 0], data[o, k]) for k in range(1, data.shape[1])])


def _photons(refl_map, illuminant):
    """Photon radiance cube [9, 128, 128] of a reflectance map [9, 128, 128] under the illuminant (energy) at WL."""
    return refl_map * (np.asarray(illuminant, float) * WL)[:, None, None]


def chart_scene(reflectances, illuminant=D65, surround=0.2):
    """Cube [9, 128, 128] of the 24 patches (6 x 4, 20 x 20 samples each) on a gray surround, and the masks of the patch
    interiors on the output pixels [24, 64, 64]."""
    r = np.full((9, 128, 128), surround)
    masks = np.zeros((24, 64, 64), bool)
    for k in range(24):
        c, w = k % 6, k // 6
        x0, y0 = 4 + 20 * c, 24 + 20 * w
        r[:, x0:x0 + 20, y0:y0 + 20] = np.asarray(reflectances[k], float)[:, None, None]
        masks[k, x0 // 2 + 2:(x0 + 20) // 2 - 2, y0 // 2 + 2:(y0 + 20) // 2 - 2] = True
    return _photons(r, illuminant), masks


def flat_scene(reflectance=0.18, illuminant=D65):
    return _photons(np.full((9, 128, 128), reflectance), illuminant)


def edge_scene(angle_deg=5.0, low=0.2, high=0.8, illuminant=D65, oversample=8):
    """Neutral slanted edge (high for x beyond the edge), near x = 64 samples, tilted by angle_deg against the y axis."""
    s = (np.arange(128 * oversample) + 0.5) / oversample
    x, y = np.meshgrid(s, s, indexing="ij")
    f = (x > 64 + math.tan(math.radians(angle_deg)) * (y - 64)).astype(float)
    f = f.reshape(128, oversample, 128, oversample).mean((1, 3))
    return _photons(np.repeat((low + (high - low) * f)[None], 9, 0), illuminant)


class Camera:
    """A sensor (transfer functions Hv, H0v in decoder form) imaging scenes, and its processing.  const: routercam.constants;
    noise: routercam.decoder.SensorNoise."""

    def __init__(self, const, Hv, H0v, noise=None, device="cpu"):
        self.const, self.Hv, self.H0v = const, Hv, H0v
        self.noise = sensor_noise(noise)
        self.read = float(const["READ"]) if self.noise.read is None else float(self.noise.read)
        self.dev = device
        self.gains, self.ccm = None, None

    def decoder(self, cubes, illuminant=D65):
        white = np.repeat((np.asarray(illuminant, float) * WL)[None], len(cubes), 0)
        return Decoder(self.const, np.asarray(cubes, np.float32), white, device=self.dev, chunk=4, noise=self.noise)

    def raw(self, dec, phi, gen=None):
        """Raw images [n, 2N, 2N] of the scenes of dec at exposure phi, divided by phi / 4 (mean, or one noise draw)."""
        idx = torch.arange(dec.C, device=dec.dev)
        yf, m0, _, _ = dec.signals(self.Hv.to(dec.cd), self.H0v.to(dec.rd), phi, idx)
        q = dec.charge(yf, m0)
        if gen is not None:
            q = self.noise.draw(q, self.read, gen)
        return isp.mosaic(q) / (phi / 4.0)

    def calibrate(self, reflectances, illuminant=D65, phi=1.0e5):
        """White balance from the gray patch 22 of the chart and the color correction matrix from all 24 patch means, both on
        the noise-free chart; the matrix keeps a neutral input neutral."""
        cube, masks = chart_scene(reflectances, illuminant)
        dec = self.decoder(cube[None], illuminant)
        rgb = isp.demosaic(self.raw(dec, phi))[0]
        m = torch.as_tensor(masks)
        self.gains = isp.white_balance(rgb[m[21]])
        rgbw = rgb * self.gains
        xt = dec.Xt[0]
        prgb = np.array([rgbw[m[k]].mean(0).numpy() for k in range(24)])
        pxyz = np.array([xt[m[k]].mean(0).numpy() for k in range(24)])
        gray = pxyz[21] / prgb[21].mean()
        self.ccm = isp.fit_ccm(prgb, pxyz, white=gray)
        return self

    def chart_de(self, reflectances, phi, illuminant=D65, seeds=4):
        """(mean CIEDE2000 of the 24 patch means, mean CIEDE2000 per pixel inside the patches), mean over seeds noise draws."""
        cube, masks = chart_scene(reflectances, illuminant)
        dec = self.decoder(cube[None], illuminant)
        m = torch.as_tensor(masks)
        lt = lab(dec.Xt[0].clamp(min=1e-9), dec.white[0])
        acc, pix = [], []
        for sd in range(seeds):
            x = isp.process(self.raw(dec, phi, torch.Generator().manual_seed(sd)), self.gains, self.ccm)[0]
            le = lab(x.clamp(min=1e-9), dec.white[0])
            pm = torch.stack([lab(x[m[k]].mean(0).clamp(min=1e-9), dec.white[0]) for k in range(24)])
            pt = torch.stack([lab(dec.Xt[0][m[k]].mean(0).clamp(min=1e-9), dec.white[0]) for k in range(24)])
            acc.append(float(de00(pm, pt).mean()))
            pix.append(float(torch.stack([de00(le[m[k]], lt[m[k]]).mean() for k in range(24)]).mean()))
        return float(np.mean(acc)), float(np.mean(pix))

    def ysnr(self, phis, reflectance=0.18, illuminant=D65):
        """Luminance SNR (linear) of a flat gray patch at the exposures phis, through the linear processing; NaN where a
        photodiode saturates."""
        dec = self.decoder(flat_scene(reflectance, illuminant)[None], illuminant)
        out = []
        for phi in phis:
            idx = torch.arange(1)
            yf, m0, _, _ = dec.signals(self.Hv.to(dec.cd), self.H0v.to(dec.rd), phi, idx)
            mc = dec.charge(yf, m0)[0]                                              # [4, N, N]
            if self.noise.saturation is not None and float(mc.max() + self.noise.dark) >= self.noise.saturation:
                out.append(float("nan"))
                continue
            v = self.noise.variance(mc, self.read).mean((1, 2)) / (phi / 4.0) ** 2   # [site]
            y = isp.process(isp.mosaic(mc[None]) / (phi / 4.0), self.gains, self.ccm)[0, ..., 1]
            out.append(float(y.mean() / torch.sqrt((self._noise_gain() * v[:, None]).sum(0).mean())))
        return np.array(out)

    def _noise_gain(self):
        """S [site, output phase]: sum over shifts of the squared weight of a raw sample of that site on the luminance of an
        output pixel of that phase, for the linear processing."""
        S = torch.zeros(4, 4, dtype=torch.float64)
        for s, (a, b) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            raw = torch.zeros(1, 16, 16, dtype=torch.float64)
            raw[0, 8 + a, 8 + b] = 1.0
            y = isp.process(raw, self.gains, self.ccm)[0, ..., 1]
            for r, (c, d) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
                S[s, r] = (y[c::2, d::2] ** 2).sum()
        return S

    def snr10(self, reflectance=0.18, illuminant=D65, phis=None):
        """Exposure (photons per unit cell from the gray patch) at which the luminance SNR is 10, by log interpolation."""
        phis = np.geomspace(0.5, 5000.0, 41) if phis is None else np.asarray(phis, float)
        s = self.ysnr(phis, reflectance, illuminant)
        ok = np.isfinite(s)
        return float(np.exp(np.interp(np.log(10.0), np.log(s[ok]), np.log(phis[ok]))))

    def edge_sfr(self, angle_deg=5.0, illuminant=D65):
        """(frequencies in cycles per pixel, SFR, MTF50) of the luminance of the noise-free slanted edge."""
        dec = self.decoder(edge_scene(angle_deg, illuminant=illuminant)[None], illuminant)
        y = isp.process(self.raw(dec, 1.0e4), self.gains, self.ccm)[0, ..., 1].numpy()
        return slanted_edge(y)


def slanted_edge(img, lo=16, hi=48, bins=4, half=12):
    """SFR of an edge across axis 0 of img (between rows lo and hi), ISO 12233: edge position per column from the centroid of
    the derivative, a straight-line fit, projection into bins of 1/bins pixel, derivative, Hamming window, DFT.  Returns
    frequencies (cycles per pixel), SFR and the frequency where it falls to 0.5."""
    sub = img[lo:hi]
    d = np.diff(sub, axis=0)
    x = np.arange(d.shape[0]) + 0.5
    c = (d * x[:, None]).sum(0) / d.sum(0)
    cols = np.arange(img.shape[1])
    fit = np.polyfit(cols, c, 1)
    xx = np.arange(sub.shape[0])[:, None] - np.polyval(fit, cols)[None]
    edges = np.arange(-half, half + 1e-9, 1.0 / bins)
    k = np.digitize(xx.ravel(), edges) - 1
    ok = (k >= 0) & (k < len(edges) - 1)
    esf = np.bincount(k[ok], sub.ravel()[ok], len(edges) - 1) / np.maximum(np.bincount(k[ok], minlength=len(edges) - 1), 1)
    lsf = np.gradient(esf) * np.hamming(len(esf))
    f = np.fft.rfftfreq(len(lsf), 1.0 / bins)
    m = np.abs(np.fft.rfft(lsf)) / np.maximum(np.sinc(2.0 * f / bins), 1e-3)     # the central difference, corrected
    m = m / m[0]
    below = np.flatnonzero(m < 0.5)
    if len(below) == 0:
        return f, m, float("nan")
    i = below[0]
    mtf50 = f[i - 1] + (0.5 - m[i - 1]) * (f[i] - f[i - 1]) / (m[i] - m[i - 1])
    return f, m, float(mtf50)
