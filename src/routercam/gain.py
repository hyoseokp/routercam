"""Exposure gain over the color-filter array (CFA) from color differences.

A sensor reaches the CIEDE2000 color difference dE at the exposure phi.  The CFA reaches the same dE at phi_CFA,
read from the CFA curve (dE at 29 exposures) by linear interpolation of log(phi) against dE, and the exposure gain
is phi_CFA / phi.  Exposures are in photons per 2 x 2 unit cell at the center of the sensor, angles in degrees.
"""
import numpy as np

# standard test: five field points that stand for rings of chief-ray angle, weighted by their area on a 4:3 sensor
RING_CRA = (2.5, 7.5, 12.5, 17.5, 22.5)            # chief-ray angle, deg
RING_AZ = (22.5, 11.25, 22.5, 22.5, 16.875)        # azimuth, deg
RING_W = (0.0579, 0.1762, 0.3067, 0.3276, 0.1317)  # area shares
EXPOSURES = (10.0, 40.0, 160.0, 640.0, 2560.0, 10240.0)   # photons per unit cell
# exposures of the CFA curve, 2.5 to 40960 photons per unit cell a factor sqrt(2) apart, to six significant digits
# as they were computed
CFA_EXPOSURES = tuple(float(f"{2.5 * 2.0 ** (k / 2):.6g}") for k in range(29))


def map_points():
    """The 71 field points of the sensor map as (chief-ray angle, azimuth) in deg: the center, then every 2.5 deg
    of chief-ray angle up to 25 deg at the azimuths 0, 15, ..., 90 deg (one quadrant)."""
    return [(0.0, 0.0)] + [(2.5 * i, 15.0 * j) for i in range(1, 11) for j in range(7)]


def ring_mean(x, weights=RING_W):
    """Area-weighted mean over the rings, the first axis of x (weights normalized to unit sum)."""
    w = np.asarray(weights, float)
    return np.tensordot(w / w.sum(), np.asarray(x, float), axes=1)


def geometric_mean(g, axis=-1):
    """Geometric mean, by default over the last axis (the exposures)."""
    return np.exp(np.mean(np.log(np.asarray(g, float)), axis=axis))


def exposure_gain(de, cfa_phi, cfa_de, phi=EXPOSURES):
    """Exposure gain phi_CFA / phi of a sensor with color difference de at the exposures phi (photons per unit cell).

    cfa_phi, cfa_de: the CFA curve, its exposures and dE, which must fall strictly with exposure.  Beyond the ends of
    the curve phi_CFA stays at the end exposure: where de is below the last CFA value the gain is a lower bound,
    where it is above the first an upper bound.  Returns gain and bound (+1 lower bound, -1 upper bound, 0 neither).
    """
    de, c = np.asarray(de, float), np.asarray(cfa_de, float)
    if np.any(np.diff(c) >= 0):
        raise ValueError("the CFA curve must fall strictly with exposure")
    gain = np.exp(np.interp(-de, -c, np.log(np.asarray(cfa_phi, float)))) / np.asarray(phi, float)
    bound = np.where(de < c[-1], 1, np.where(de > c[0], -1, 0))
    return gain, bound


def rescale_curve(cfa_phi, cfa_de, phi, de_cfa):
    """CFA curve rescaled to the CFA dE de_cfa computed at the exposures phi (points of cfa_phi).

    The ratio of de_cfa to the curve at phi is interpolated linearly in log(phi) to every exposure of the curve, held
    at its end values outside phi, and multiplies the curve."""
    lc, lp = np.log(np.asarray(cfa_phi, float)), np.log(np.asarray(phi, float))
    c = np.asarray(cfa_de, float)
    return c * np.interp(lc, lp, np.asarray(de_cfa, float) / np.interp(lp, lc, c))


def cfa_curve_at(theta_c, ring_curves, ring_theta=RING_CRA, point_cfa=None, point_phi=EXPOSURES,
                 cfa_phi=CFA_EXPOSURES):
    """CFA curve at the chief-ray angle theta_c (deg), as used for the sensor map.

    ring_curves [ring, exposure]: CFA dE of the rings (mean over the test crops) at the exposures cfa_phi, the rings
    at the chief-ray angles ring_theta.  The curves are interpolated linearly in theta_c and held at the first and
    last ring outside them.  Given point_cfa, the CFA dE computed at the field point at the exposures point_phi, the
    curve is rescaled to it (rescale_curve)."""
    r = np.asarray(ring_curves, float)
    base = np.array([np.interp(theta_c, ring_theta, r[:, k]) for k in range(r.shape[1])])
    return base if point_cfa is None else rescale_curve(cfa_phi, base, point_phi, point_cfa)


def summarize(verdict, ladder, key="router"):
    """Standard-test numbers of one sensor, as in Supplementary Table S1.

    verdict: the test of the sensor, keys levels (exposures, photons per unit cell), rings ([chief-ray angle,
    azimuth] in deg), weights, and key and cfa ([ring][exposure][crop] expected dE).  ladder: the CFA on the 29
    exposures, keys levels, rings, weights and cfa.  Returns de_router and de_cfa (ring-weighted dE at the test
    exposures, the CFA from the ladder); gain and bound, the sensor mean, from the ring-weighted dE against the
    ring-weighted CFA curve; gain_mean, the geometric mean over the exposures; ring_gain [ring, exposure] against
    the CFA curve at the chief-ray angle of the ring, rescaled to the CFA of the same test; ring_gain_mean."""
    phi, lphi = np.asarray(verdict["levels"], float), np.asarray(ladder["levels"], float)
    router = np.asarray(verdict[key], float).mean(-1)
    cfa = np.asarray(verdict["cfa"], float).mean(-1)
    rings = np.asarray(ladder["cfa"], float).mean(-1)
    curve = ring_mean(rings, ladder["weights"])
    de = ring_mean(router, verdict["weights"])
    gain, bound = exposure_gain(de, lphi, curve, phi)
    theta = [r[0] for r in ladder["rings"]]
    ring_gain = np.array([exposure_gain(router[i], lphi, cfa_curve_at(r[0], rings, theta, cfa[i], phi, lphi), phi)[0]
                          for i, r in enumerate(verdict["rings"])])
    return dict(de_router=de, de_cfa=np.interp(np.log(phi), np.log(lphi), curve), gain=gain, bound=bound,
                gain_mean=geometric_mean(gain), ring_gain=ring_gain, ring_gain_mean=geometric_mean(ring_gain))
