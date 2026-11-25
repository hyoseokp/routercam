"""Scene statistics of the decoder prior, measured on the daylight scenes of the Harvard hyperspectral database
(A. Chakrabarti and T. Zickler, CVPR 2011; the 50 images of the folder CZ_hsdb).

Each scene is the radiance of the file divided by the camera calibration (calib.txt), bands 420-700 nm with 400
and 410 nm copied from 420 nm, every second pixel in both directions, times the wavelength (photon radiance).
It is divided by its mean luminance, and MW is the mean of these spectra over the scenes.  The contrast of a
scene is c = L / MW - 1 with the mean of each band removed, on the largest square at the top left of the image.
The labeled-valid mask of the database is not used.  Measured:
  alpha  slope of the trace of the radially binned cross power spectrum of c against |k| on log-log axes,
         over bin centers 0.01-0.2 cycles per pixel;
  con    variance of the luminance contrast, mean over scenes;
  cl     [31, 31] correlation of c between wavelengths, from the cross power spectrum summed over the bins
         0.004-0.5 cycles per pixel with weight k dk.
usage: python -m routercam.prior DAYLIGHT_DIR OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

from .constants import WL31, cie1931

KB = np.geomspace(0.004, 0.5, 25)     # edges of the radial bins, cycles per pixel


def daylight_scene(path, cal):
    """Photon radiance [31, y, x] of one scene on WL31, every second pixel, in relative units."""
    import scipy.io as sio
    e = np.moveaxis(sio.loadmat(path)["ref"] / cal, 2, 0)[:29, ::2, ::2]
    e = np.concatenate([e[:1], e[:1], e])
    return e * WL31[:, None, None]


def measure(root):
    """alpha, con and cl [31, 31] of the scenes root/*.mat (the daylight folder), as a dict.  Reads every file
    twice (mean spectrum first) to keep one scene in memory."""
    root = Path(root)
    cal = np.loadtxt(root / "calib.txt").ravel()
    files = sorted(root.glob("*.mat"))
    ybar = cie1931(WL31)[:, 1]

    mw = np.zeros(len(WL31))
    for f in files:
        L = daylight_scene(f, cal)
        mw += L.mean((1, 2)) / np.einsum("w,wij->ij", ybar, L).mean()
    mw /= len(files)

    P = np.zeros((len(KB) - 1, len(WL31), len(WL31)))
    cnt = np.zeros(len(KB) - 1)
    con = 0.0
    for f in files:
        L = daylight_scene(f, cal)
        n = min(L.shape[1:])
        L = L[:, :n, :n]
        c = L / np.einsum("w,wij->ij", ybar, L).mean() / mw[:, None, None] - 1
        c = c - c.mean((1, 2), keepdims=True)
        con += (np.einsum("w,wij->ij", ybar * mw, c) / (ybar * mw).sum()).var()
        win = np.outer(np.hanning(n), np.hanning(n))
        F = np.fft.fft2(c * win) / np.sqrt((win ** 2).sum())
        k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij"))
        for b in range(len(KB) - 1):
            m = (k >= KB[b]) & (k < KB[b + 1])
            if m.sum() < 4:
                continue
            Fb = F[:, m]
            P[b] += (Fb @ Fb.conj().T).real / m.sum()
            cnt[b] += 1
    P /= np.maximum(cnt, 1)[:, None, None]
    con /= len(files)

    kc = np.sqrt(KB[:-1] * KB[1:])
    tr = np.trace(P, axis1=1, axis2=2)
    ok = (kc > 0.01) & (kc < 0.2) & (tr > 0)
    alpha = -np.polyfit(np.log(kc[ok]), np.log(tr[ok]), 1)[0]
    ptot = (P * (kc * np.diff(KB))[:, None, None]).sum(0)
    sd = np.sqrt(np.diag(ptot))
    return dict(alpha=float(alpha), con=float(con), cl=ptot / np.outer(sd, sd), nscenes=len(files))


def write_json(stats, path, provenance):
    """Write alpha, con and cl in the format of routercam/prior_harvard.json (one row of cl per line)."""
    rows = ",\n  ".join(json.dumps([float(v) for v in row]) for row in np.asarray(stats["cl"]))
    text = ("{\n"
            f' "provenance": {json.dumps(provenance)},\n'
            f' "wl_nm": {json.dumps(WL31.tolist())},\n'
            f' "alpha": {json.dumps(float(stats["alpha"]))},\n'
            f' "con": {json.dumps(float(stats["con"]))},\n'
            f' "cl": [\n  {rows}\n ]\n'
            "}\n")
    Path(path).write_text(text, encoding="utf8")


if __name__ == "__main__":
    s = measure(sys.argv[1])
    write_json(s, sys.argv[2],
               f"Harvard hyperspectral database, {s['nscenes']} daylight scenes (CZ_hsdb), routercam.prior.measure")
    print(f"alpha {s['alpha']:.4f}  con {s['con']:.4f}  scenes {s['nscenes']}")
