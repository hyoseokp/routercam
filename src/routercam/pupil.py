"""Plane waves of the lens pupil, field points of the sensor and the layer shift.

Angles are in degrees, direction sines are dimensionless, lengths in um.  A field point is (chief-ray angle theta_c,
azimuth psi).  The lens is focused at the field point and its aperture is a plane stop seen off axis.
"""
from __future__ import annotations

import math

import numpy as np

NA = 0.30
N_SHIFT = 1.46          # index that refracts the chief ray for the layer shift, sin(theta_0) = sin(theta_c) / N_SHIFT


def pupil_grid(cra, az, ds, na=NA):
    """Direction sines (sx, sy) of the plane waves that sample the pupil at the field point (cra, az), and their integer
    offsets (iv, jv) on the square grid of spacing ds that passes through the chief ray.

    A direction belongs to the pupil if (u_par / (na cos^3 theta_c))^2 + (u_perp / (na cos theta_c))^2 <= 1, with
    u_par and u_perp its offset from the chief ray along the tilt and across it."""
    c = math.cos(math.radians(cra))
    ux, uy = math.cos(math.radians(az)), math.sin(math.radians(az))
    cx, cy = math.sin(math.radians(cra)) * ux, math.sin(math.radians(cra)) * uy
    k = int(math.floor(na / ds + 1e-9))
    g = ds * np.arange(-k, k + 1)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    sel = np.hypot((gx * ux + gy * uy) / c ** 3, (-gx * uy + gy * ux) / c) <= na + 1e-9
    iv = np.rint((gx[sel] - g[0]) / ds).astype(int)
    jv = np.rint((gy[sel] - g[0]) / ds).astype(int)
    return gx[sel] + cx, gy[sel] + cy, iv, jv


def pupil_weights(sx, sy, cra):
    """Intensity weight of each plane wave: the solid angle of its grid cell for a pupil of uniform radiance, normalized
    to unit sum, times the relative illumination cos^4 theta_c."""
    w = 1.0 / np.cos(np.arcsin(np.hypot(sx, sy)))
    return w / w.sum() * math.cos(math.radians(cra)) ** 4


def ray_angles(sx, sy):
    """Polar angle and azimuth (rad) in air of each plane wave."""
    return [(math.asin(min(math.hypot(a, b), 0.999999)), math.atan2(b, a)) for a, b in zip(sx, sy)]


def shift_tangent(cra, az, n=N_SHIFT):
    """(tx, ty) = tan(theta_0) (cos psi, sin psi) with sin(theta_0) = sin(theta_c) / n.  Layer j is moved by
    -a_j (tx, ty), toward the optical axis."""
    t = math.tan(math.asin(math.sin(math.radians(cra)) / n))
    return t * math.cos(math.radians(az)), t * math.sin(math.radians(az))


def design_pool(m=24, cra_corner=25.0, center=True):
    """Field points of the design (sorted by chief-ray angle): m points spread by area over a 4:3 sensor (R2 sequence)
    with the chief-ray angle proportional to the distance from the center, cra_corner at the corners, folded into one
    quadrant (azimuth 0 to 90 deg); with center, three more near the center: (0, 0), (3, 22.5) and (6, 22.5)."""
    g = 1.32471795724474602596
    u = (0.5 + np.arange(1, m + 1)[:, None] * np.array([1 / g, 1 / g ** 2])) % 1.0
    x, y = 4 * u[:, 0] - 2, 3 * u[:, 1] - 1.5
    pts = [(float(cra_corner * math.hypot(a, b) / math.hypot(2, 1.5)), float(math.degrees(math.atan2(b, a)) % 360.0))
           for a, b in zip(x, y)]
    pts = [(c, min(a % 180.0, 180.0 - a % 180.0)) for c, a in pts]
    if center:
        pts += [(0.0, 0.0), (3.0, 22.5), (6.0, 22.5)]
    return sorted(pts, key=lambda p: p[0])


def strata(points, split=9.0):
    """Indices of the points with chief-ray angle <= split and of the others: each design step takes one from each."""
    n = sum(p[0] <= split for p in points)
    return [np.arange(n), np.arange(n, len(points))]


class PupilSample:
    """Plane waves of the pupil at one field point: direction sines sx, sy and grid offsets iv, jv on the grid of spacing
    ds; cra, az (deg) of the chief ray; weights [n] (intensity, relative illumination included); phase (None, or radians
    [wavelength, n] that the lens adds to each plane wave: aberrations, a torch tensor that may carry a gradient);
    shift_cra (deg): the chief-ray angle that the layers of the pixel are laid out for, cra unless the lens is now
    focused at another distance than the one of the layout; illumination: the relative illumination of the field point
    (None: the sum of the weights)."""

    def __init__(self, sx, sy, iv, jv, ds, cra, az, weights, phase=None, shift_cra=None, illumination=None):
        self.sx, self.sy, self.iv, self.jv, self.ds, self.cra, self.az = sx, sy, iv, jv, ds, cra, az
        self.weights, self.phase = weights, phase
        self.shift_cra = cra if shift_cra is None else shift_cra
        self.illumination = float(np.sum(weights)) if illumination is None else illumination


class IdealOptics:
    """The lens of the paper: no aberration, a plane stop of numerical aperture na seen off axis.  A field point is
    (chief-ray angle, azimuth) in degrees."""

    def __init__(self, na=NA):
        self.na = na

    def sample(self, point, ds, wavelengths_nm=None):
        sx, sy, iv, jv = pupil_grid(point[0], point[1], ds, self.na)
        return PupilSample(sx, sy, iv, jv, ds, point[0], point[1], pupil_weights(sx, sy, point[0]))


class LensOptics:
    """A real lens (routercam.lens.Lens, or lens.ideal_lens) in front of a sensor of half diagonal half_diagonal_mm.

    A field point is given as for IdealOptics, (nominal chief-ray angle, azimuth), and placed at the image height
    half_diagonal_mm tan(nominal) / tan(cra_corner), the image height of a sensor whose chief-ray angle is cra_corner at the
    corner; the chief-ray angle that the pixel sees is then that of the lens.  Weights: uniform radiance over the pupil in
    direction-sine space, normalized to unit sum on the axis of the lens focused at infinity, so that the relative
    illumination follows from the pupil area.  Phase: 2 pi OPD / lambda of each plane wave.

    focus_mm: the object plane that the lens is focused on (mm in front of the sensor, Lens.focus): the lens stands where
    that focus puts it, and the plane waves, their weights and their phase are those of an object point there.
    layout_focus_mm: the focus for which the layers of the pixel are laid out (default: focus_mm); the layer shift keeps
    the chief ray of that focus (PupilSample.shift_cra) when the lens is focused elsewhere."""

    def __init__(self, lens, half_diagonal_mm, cra_corner=25.0, wl_ref_um=0.54, rays=33, focus_mm=math.inf,
                 layout_focus_mm=None):
        self.lens, self.half, self.corner, self.wl_ref, self.rays = lens, half_diagonal_mm, cra_corner, wl_ref_um, rays
        self.focus = focus_mm
        self.layout = focus_mm if layout_focus_mm is None else layout_focus_mm
        self.axis_area = None
        if hasattr(lens, "focus"):
            lens.focus(self.layout)
            lens.focus(self.focus)
        elif math.isfinite(self.focus) or math.isfinite(self.layout):
            raise ValueError("this lens has no focus")

    def sample(self, point, ds, wavelengths_nm):
        import torch
        wl = [w / 1000.0 for w in wavelengths_nm]
        h = self.half * math.tan(math.radians(point[0])) / math.tan(math.radians(self.corner))
        shift_cra = None
        if hasattr(self.lens, "focus"):                   # the lens is left at the focus of this optics
            if self.axis_area is None:
                self.lens.focus(math.inf)
                self.axis_area = float(self.lens.field(0.0, wl, self.wl_ref, self.rays).area)
            if self.layout != self.focus:
                self.lens.focus(self.layout)
                shift_cra = self.lens.chief_ray_angle(h, self.wl_ref)
            self.lens.focus(self.focus)
        elif self.axis_area is None:
            self.axis_area = float(self.lens.field(0.0, wl, self.wl_ref, self.rays).area)
        fp = self.lens.field(h, wl, self.wl_ref, self.rays)
        az = point[1]
        cx = float(fp.chief[0]) * math.cos(math.radians(az))
        cy = float(fp.chief[0]) * math.sin(math.radians(az))
        k = int(math.ceil(float(fp.extent) / ds)) + 1
        g = ds * np.arange(-k, k + 1)
        gx, gy = np.meshgrid(g, g, indexing="ij")
        inside, opd, weight = fp.sample(gx.ravel() + cx, gy.ravel() + cy, az)
        sel = np.asarray(inside.detach().cpu(), bool)
        keep = torch.as_tensor(np.flatnonzero(sel))
        iv, jv = np.divmod(np.flatnonzero(sel), 2 * k + 1)
        w = weight[keep].detach().cpu().numpy() * ds * ds / self.axis_area
        phase = 2.0 * math.pi * opd[:, keep] / torch.as_tensor(wl, dtype=opd.dtype)[:, None]
        return PupilSample(gx.ravel()[sel] + cx, gy.ravel()[sel] + cy, iv - iv.min(), jv - jv.min(), ds, float(fp.cra_deg), az,
                           w, phase, shift_cra, float(fp.area) / self.axis_area)
