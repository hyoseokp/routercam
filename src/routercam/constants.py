"""Constants of the camera model: wavelengths, color matching, quantum efficiency, scene prior and the
frequency lattice of one field.

A unit cell holds 2 x 2 pixels of side site_um, so its period is 2 site_um.  A field is NCELL x NCELL unit
cells, periodic, sampled by NPX x NPX scene samples of site_um / 2.  Each frequency f of the unit lattice
carries the aliases f + m / (2 site_um) with m = -2..1 per axis (A = 16).  Lengths are in um, spatial
frequencies in cycles/um, wavelengths in nm, signals in photons and electrons.
"""
import json
from pathlib import Path

import numpy as np

WL = np.array([420.0, 450.0, 470.0, 510.0, 540.0, 570.0, 600.0, 635.0, 670.0])   # nm, the nine wavelengths
WL31 = np.arange(400.0, 701.0, 10.0)                                               # nm, grid of the tables

# Absorption coefficient of crystalline silicon at 300 K on WL31, in 1/cm.
# M. A. Green, Sol. Energy Mater. Sol. Cells 92, 1305-1310 (2008).
ALPHA_SI = np.array([9.52e4, 6.74e4, 5.00e4, 3.92e4, 3.11e4, 2.55e4, 2.10e4, 1.72e4, 1.48e4, 1.27e4, 1.11e4,
                     9.70e3, 8.80e3, 7.85e3, 7.05e3, 6.39e3, 5.78e3, 5.32e3, 4.88e3, 4.49e3, 4.14e3, 3.81e3,
                     3.52e3, 3.27e3, 3.04e3, 2.81e3, 2.58e3, 2.38e3, 2.21e3, 2.05e3, 1.90e3])
SI_DEPTH_CM = 3.0e-4     # 3 um of silicon
ENTRANCE = 0.9           # share of the light that enters the silicon

NA = 0.30                # numerical aperture of the lens
K0 = 0.02                # cycles/um, below which the scene power spectrum levels off (at site_um = 1)
KMAX = 1.5               # cycles/um, upper limit of the integral that fixes the prior power (at site_um = 1)
READ = 1.5               # electrons rms, read noise per photodiode
NCELL = 32               # unit cells per side of a field

PRIOR_FILE = Path(__file__).with_name("prior_harvard.json")


def cie1931(wl):
    """CIE 1931 2-degree color-matching functions x, y, z at wl (nm), [len(wl), 3].
    Multi-lobe Gaussian fit of Wyman, Sloan and Shirley, JCGT 2(2), 1-11 (2013)."""
    wl = np.asarray(wl, float)

    def g(m, s1, s2):
        return np.exp(-0.5 * ((wl - m) / np.where(wl < m, s1, s2)) ** 2)

    x = 1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2)
    y = 0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1)
    z = 1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)
    return np.stack([x, y, z], 1)


def quantum_efficiency(wl):
    """Electrons per photon of a photodiode, ENTRANCE (1 - exp(-alpha_Si d)) with d = 3 um, at wl (nm).
    Computed on WL31 and interpolated linearly."""
    qe31 = ENTRANCE * (1 - np.exp(-ALPHA_SI * SI_DEPTH_CM))
    return np.interp(wl, WL31, qe31)


def otf(k, wl_um, na=NA):
    """Diffraction-limited OTF of a lens of numerical aperture na at |k| (cycles/um) and wavelength wl_um (um)."""
    v = np.clip(k / (2 * na / wl_um), 0, 1)
    return (2 / np.pi) * (np.arccos(v) - v * np.sqrt(1 - v * v))


def read_prior(path=PRIOR_FILE):
    """Scene statistics of the prior: alpha (exponent of the spatial power spectrum), con (variance of the
    luminance contrast), wl (nm) and cl [31, 31], the correlation of the scene contrast between wavelengths."""
    d = json.loads(Path(path).read_text(encoding="utf8"))
    return dict(alpha=float(d["alpha"]), con=float(d["con"]), wl=np.array(d["wl_nm"], float),
                cl=np.array(d["cl"], float))


def correlation_at(cl, wl_cl, wl):
    """Correlation matrix cl given on wl_cl, linearly interpolated to wl along both axes, [len(wl), len(wl)]."""
    rows = np.array([np.interp(wl, wl_cl, row) for row in cl])           # rows[i, a] = cl(wl_cl[i], wl[a])
    return np.array([np.interp(wl, wl_cl, rows[:, a]) for a in range(len(wl))])


def build(site_um=1.0):
    """Constants of the model for pixels of site_um (um), as a dict:
      wl [9] nm; CX [9, 3] CIE 1931 x, y, z at wl (the model applies them to photon numbers);
      QE [9] electrons per photon;
      CL [9, 9] spectral correlation of the scene contrast;
      QX, QY [F, A] integer frequency index (k = q / LF); KX, KY, KR [F, A] cycles/um, F = NCELL^2, A = 16;
      VALID [F, A] frequency resolved by the scene sampling; INB [F, A] inside the band |kx|, |ky| < 1 / (2 site_um)
      of the output pixel; LENS [9, F, A] lens OTF; WOUT [F, A] transfer of the output pixel (square of site_um);
      S0, ALPHA, K0: scene contrast power spectrum S0 / (k^2 + K0^2)^(ALPHA / 2) in um^2, k and K0 in cycles/um,
      scaled so that its integral over |k| < KMAX / site_um equals the measured contrast variance;
      VAR [F, A] prior variance of a contrast Fourier coefficient of the field (0 at k = 0 and outside VALID);
      LF field side (um); READ electrons; NCELL; NPX samples per field side; SITE = site_um.
    The scene statistics are those of the crops, so K0 and KMAX scale with the sample (1 / site_um); the lens and
    the quantum efficiency do not."""
    p = read_prior()
    alpha, con = p["alpha"], p["con"]
    n = NCELL
    lf = 2.0 * site_um * n
    npx = 4 * n
    ms = np.arange(-2, 2)
    i1 = np.arange(n) - n // 2
    fi, fj, mi, mj = np.meshgrid(i1, i1, ms, ms, indexing="ij")
    qx, qy = fi + n * mi, fj + n * mj
    kx, ky = qx / lf, qy / lf
    kr = np.hypot(kx, ky)
    valid = (qx >= -npx // 2) & (qx < npx // 2) & (qy >= -npx // 2) & (qy < npx // 2)

    k0, kmax = K0 / site_um, KMAX / site_um
    kk = np.linspace(0, kmax, 3000)
    s0 = con / np.trapezoid(2 * np.pi * kk / (kk ** 2 + k0 ** 2) ** (alpha / 2), kk)
    var = np.where(valid & (kr > 0), s0 / (kr ** 2 + k0 ** 2) ** (alpha / 2) / lf ** 2, 0.0)

    lens = np.stack([otf(kr, w / 1000) for w in WL])
    h = 0.5 / site_um
    inb = (kx >= -h) & (kx < h) & (ky >= -h) & (ky < h) & valid
    wout = np.sinc(kx * site_um) * np.sinc(ky * site_um)

    nf, na_ = n * n, len(ms) ** 2

    def r(x):
        return np.asarray(x).reshape(nf, na_)

    return dict(wl=WL.copy(), CX=cie1931(WL), QE=quantum_efficiency(WL), CL=correlation_at(p["cl"], p["wl"], WL),
                KX=r(kx), KY=r(ky), KR=r(kr), VALID=r(valid), INB=r(inb), LENS=lens.reshape(len(WL), nf, na_),
                WOUT=r(wout), QX=r(qx), QY=r(qy), S0=s0, ALPHA=alpha, K0=k0, LF=lf, READ=READ, NCELL=n, NPX=npx,
                VAR=r(var), SITE=site_um)


_CACHE = {}


def load(site_um=1.0):
    """build(site_um), computed once per pixel size.  The arrays are shared: do not modify them."""
    key = float(site_um)
    if key not in _CACHE:
        _CACHE[key] = build(key)
    return _CACHE[key]
