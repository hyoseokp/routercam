"""Lenses of phone cameras with a chosen number of elements: a starting prescription, a merit and its optimization.

A phone lens is a row of plastic aspheric elements, each a group of its own, behind a stop at the front.  template gives such
a row with the paraxial focus on the sensor: the first element carries the power and the others are plane plates, every
surface with conic and even-asphere variables.  merit is the mean squared optical path difference over field points and
wavelengths (um^2) plus penalties that hold the focal length, the length, the back focal distance and the thicknesses at
the center and at the edge.  optimize lowers it with Adam on the lens variables, each on its own scale, and opens the stop
and the field together, from 40 % of their size, only while the lens stays good; a step that loses the rays of a field
point is not taken.  The lens it leaves has the stop that it reached, which may be smaller than the one asked for.

read_surfaces takes a finished design instead, from a JSON file of surfaces at their axial positions, the form in which
the lens files of the DeepLens project (github.com/vccimaging/DeepLens) are written.

Lengths in mm, optical path differences in um, angles in degrees.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .lens import F64, FOCUS_WL, GLASSES, Lens, Surface

PLASTICS = ("cyclo-olefin", "polycarbonate")       # low and high dispersion, alternating from the front
WAVELENGTHS = (0.45, 0.54, 0.635)                  # um
HEIGHTS = (0.0, 0.5, 0.8, 1.0)                     # image heights of the merit over the half diagonal
SCALE = {"curvature": 0.05, "thickness": 0.05, "conic": 0.5}      # of a step of the normalized variables (1/mm, mm, 1)
SAG_SCALE = 0.02                                   # mm at the edge of the clear aperture, for an asphere coefficient
MATERIALS = {"pmma": (1.4918, 57.44), "coc": (1.5337, 56.22), "polystyr": (1.5904, 30.87), "polycarb": (1.5855, 29.91),
             "okp4": (1.6328, 23.34)}             # (nd, vd) of the plastics that surface files name


def template(elements=5, half_diagonal_mm=3.0, fno=2.0, half_field_deg=38.0, aspheres=4):
    """Starting lens of `elements` plastic elements for a sensor of half diagonal half_diagonal_mm: focal length
    half_diagonal / tan(half_field), the stop of radius efl / (2 fno) on the first surface, a biconvex first element with
    that focal length and plane plates behind it, alternating PLASTICS, clear apertures that pass the field, `aspheres`
    even-asphere coefficients per surface (zero), and the sensor at the paraxial focus."""
    if elements < 1:
        raise ValueError("a lens has at least one element")
    efl = half_diagonal_mm / math.tan(math.radians(half_field_deg))
    r0, tan = efl / (2.0 * fno), math.tan(math.radians(half_field_deg))
    pitch = 0.62 * efl / elements
    n1 = GLASSES[PLASTICS[0]][0]
    radius = 2.0 * (n1 - 1.0) * efl
    z, rows, zero = 0.0, [], (0.0,) * aspheres

    def clear(zz):
        return min(r0 + 1.15 * zz * tan, half_diagonal_mm)

    for k in range(elements):
        thick = 0.5 * pitch
        if k == 0:                                  # room for the sag of both faces at the edge
            thick = max(thick, 2.0 * (radius - math.sqrt(radius ** 2 - clear(thick) ** 2)) + 0.2)
        c = 1.0 / radius if k == 0 else 0.0
        rows.append(Surface(c, thick, PLASTICS[k % 2], 0.0, zero, r0 if k == 0 else clear(z), k == 0))
        rows.append(Surface(-c, 0.5 * pitch, "air", 0.0, zero, clear(z + thick)))
        z += thick + 0.5 * pitch
    name = f"phone template, {elements} elements, f/{fno:g}"
    back = Lens(rows, name).paraxial(FOCUS_WL)["bfl"]
    rows[-1].thickness = back
    return Lens(rows, name)


def _parabola(c, k, a2, a, sd, terms):
    """A surface with a coefficient a2 of r^2, written as the parabola of the same vertex curvature c + 2 a2 (conic -1)
    with `terms` even coefficients of r^4, r^6, ... fitted to its sag over the clear semi-diameter sd.  Returns the
    curvature, the coefficients and the largest error of the sag (mm)."""
    r2 = sd * sd * np.linspace(0.0, 1.0, 600)
    sag = c * r2 / (1.0 + np.sqrt(np.maximum(1.0 - (1.0 + k) * c * c * r2, 1e-12))) + a2 * r2
    sag = sag + sum(v * r2 ** (j + 2) for j, v in enumerate(a))
    rest = sag - (0.5 * c + a2) * r2
    basis = np.stack([(r2 / (sd * sd)) ** (j + 2) for j in range(terms)], 1)
    coef = np.linalg.lstsq(basis, rest, rcond=None)[0]
    return c + 2.0 * a2, tuple(float(v) / sd ** (2 * (j + 2)) for j, v in enumerate(coef)), float(np.abs(basis @ coef - rest).max())


def read_surfaces(path, terms=9):
    """Lens from a JSON file {"d_sensor": z of the sensor, "r_sensor": half diagonal, "surfaces": [...]} whose surfaces
    are {"type": "Aperture" or a refracting surface, "r": clear semi-diameter, "c": curvature, "d": z of the vertex,
    "k": conic, "ai": even coefficients (of r^2, r^4, ... unless "use_ai2" is false: then of r^4, r^6, ...), "mat2":
    the medium behind, a name of MATERIALS, "air" or "nd/vd"}.  A surface here has no coefficient of r^2: one that
    comes with it is written as a parabola with `terms` fitted coefficients (_parabola).  Returns the lens, the half
    diagonal of its sensor (None if the file has none) and the largest error of a fitted sag (mm)."""
    d = json.loads(Path(path).read_text())
    rows, z, worst = [], [float(s["d"]) for s in d["surfaces"]] + [float(d["d_sensor"])], 0.0
    for i, s in enumerate(d["surfaces"]):
        thick, sd = z[i + 1] - z[i], float(s["r"])
        if s.get("type") == "Aperture":
            rows.append(Surface(0.0, thick, "air", semi_diameter=sd, stop=True))
            continue
        name = str(s.get("mat2", "air")).lower()
        if name == "air":
            glass = "air"
        elif "/" in name:
            glass = tuple(float(v) for v in name.split("/"))
        elif name in MATERIALS:
            glass = MATERIALS[name]
        else:
            raise ValueError(f"surface {i + 1}: the material {name} is not known")
        a = [float(v) for v in s.get("ai", [])]
        a2, a = (a[0], a[1:]) if a and s.get("use_ai2", True) else (0.0, a)
        c, k = float(s["c"]), float(s.get("k", 0.0))
        if a2:
            c, a, err = _parabola(c, k, a2, a, sd, terms)
            k, worst = -1.0, max(worst, err)
        rows.append(Surface(c, thick, glass, k, tuple(a), sd))
    elements = sum(g != "air" for g in (r.glass for r in rows))
    half = d.get("r_sensor")
    return Lens(rows, f"{Path(path).stem}, {elements} elements"), None if half is None else float(half), worst


def _disk(rings=5, spokes=12):
    """Points of the unit disk, about equal areas: the center and rings x spokes points."""
    pts = [(0.0, 0.0)]
    for i in range(rings):
        r = math.sqrt((i + 0.75) / rings)
        pts += [(r * math.cos(2 * math.pi * (j + 0.5 * i) / spokes), r * math.sin(2 * math.pi * (j + 0.5 * i) / spokes))
                for j in range(spokes)]
    return torch.tensor(pts, dtype=F64)


DISK = _disk()


def _sag(lens, i, r):
    """Sag (mm) of surface i at the radius r (differentiable)."""
    c, k, a = lens._v["curvature"][i], lens._v["conic"][i], lens._v["aspheres"][i]
    r2 = r * r
    z = c * r2 / (1.0 + torch.sqrt(torch.clamp(1.0 - (1.0 + k) * c ** 2 * r2, min=1e-9)))
    for j in range(a.numel()):
        z = z + a[j] * r2 ** (j + 2)
    return z


def merit(lens, half_diagonal_mm, efl, max_length, heights=HEIGHTS, wavelengths_um=WAVELENGTHS, rays=17, min_center=0.25,
          min_gap=0.03, min_back=0.5):
    """Merit of a phone lens (the smaller the better) and its terms.

    opd: mean over the image heights (fractions of the half diagonal), the wavelengths and the pupil of the squared
    optical path difference about its mean (um^2); efl: (focal length / efl - 1)^2; size: squared excess (mm^2) of the
    length over max_length, of min_back over the back focal distance, of min_center over the thickness of an element and
    of min_gap over an air gap, at the center and at the edge of the clear aperture.  Returns (total, terms) with
    total = opd + 1e3 efl + 1e4 size; ValueError if a field point has no pupil."""
    sq = []
    for h in heights:
        fp = lens.field(h * half_diagonal_mm, list(wavelengths_um), rays=rays)
        sx, sy = fp.chief[0] + fp.extent * DISK[:, 0], fp.extent * DISK[:, 1]
        inside, opd, _ = fp.sample(sx, sy)
        if int(inside.sum()) < 12:
            raise ValueError(f"the pupil at the image height {h * half_diagonal_mm:g} mm is closed")
        opd = opd[:, inside]
        sq.append(((opd - opd.mean(1, keepdim=True)) ** 2).mean())
    t = lens._v["thickness"]
    relu = torch.nn.functional.relu
    size = relu(t.sum() - max_length) ** 2 + relu(min_back - t[-1]) ** 2
    for i, g in enumerate(lens.glasses[:-1]):
        floor = min_gap if g == "air" else min_center
        size = size + relu(floor - t[i]) ** 2
        r = float(min(lens.semi_diameter[i], lens.semi_diameter[i + 1]))
        if math.isfinite(r):
            size = size + relu(floor - (t[i] + _sag(lens, i + 1, r) - _sag(lens, i, r))) ** 2
    terms = dict(opd=torch.stack(sq).mean(), efl=(-1.0 / lens._paraxial(FOCUS_WL)[2][0] / efl - 1.0) ** 2, size=size)
    return terms["opd"] + 1e3 * terms["efl"] + 1e4 * terms["size"], terms


def optimize(lens, half_diagonal_mm, steps=300, lr=0.02, efl=None, max_length=None, opd_goal=0.05, opening=0.4, log=None,
             **settings):
    """Lower merit(lens, ...) by Adam on curvatures, thicknesses, conics and aspheres.  Each variable moves on its own
    scale (SCALE; an asphere coefficient by a sag of SAG_SCALE at the edge of its clear aperture).  The opening, the
    share of the stop radius and of the image heights in use, starts at `opening` (0.4 for a starting lens, 1 for a lens
    that is already good over its whole stop and field) and grows by 0.02 after every step whose
    mean squared optical path difference is below opd_goal (um^2); a step that loses rays is undone, the opening goes
    back by 0.02 and the learning rate falls by a quarter.  efl: the focal length to hold (default: that of the lens);
    max_length: the largest distance from the first vertex to the sensor (default: 1.1 x that of the lens).  The lens
    is left with the stop at the opening of the last step taken.  Returns the history, one dict per step: merit, the
    terms, the opening, and taken."""
    efl = lens.paraxial(FOCUS_WL)["efl"] if efl is None else efl
    max_length = 1.1 * sum(s.thickness for s in lens.surfaces) if max_length is None else max_length
    sd = torch.where(torch.isfinite(lens.semi_diameter), lens.semi_diameter, lens.semi_diameter[lens.istop])
    na = lens._v["aspheres"].shape[1]
    scale = {**{k: torch.full_like(lens._v[k], v) for k, v in SCALE.items()},
             "aspheres": SAG_SCALE / sd[:, None] ** (2.0 * torch.arange(na, dtype=F64)[None, :] + 4.0)}
    start = {k: lens._v[k].detach().clone() for k in scale}
    u = {k: torch.zeros_like(start[k], requires_grad=True) for k in scale}
    opt = torch.optim.Adam(list(u.values()), lr=lr)
    stop, history, prev, open_, reached = float(lens.semi_diameter[lens.istop]), [], None, opening, opening
    for k in range(steps):
        lens.semi_diameter[lens.istop] = stop * open_
        for name in scale:
            lens._v[name] = start[name] + scale[name] * u[name]
        opt.zero_grad()
        row = dict(step=k, open=open_, taken=True)
        try:
            total, terms = merit(lens, half_diagonal_mm, efl, max_length, heights=[h * open_ for h in HEIGHTS], **settings)
            total.backward()
            if not all(bool(torch.isfinite(v.grad).all()) for v in u.values()):
                raise ValueError("the gradient is not finite")
            row.update(merit=float(total), **{name: float(v) for name, v in terms.items()})
            prev, reached = {name: v.detach().clone() for name, v in u.items()}, open_
            opt.step()
            if float(terms["opd"]) < opd_goal:
                open_ = min(1.0, open_ + 0.02)
        except ValueError as ex:
            if prev is None:
                lens.semi_diameter[lens.istop] = stop
                raise
            with torch.no_grad():
                for name in u:
                    u[name].copy_(prev[name])
            for group in opt.param_groups:
                group["lr"] = max(0.75 * group["lr"], 0.05 * lr)
            open_ = max(0.2, reached - 0.02)
            row.update(taken=False, reason=str(ex)[:80])
        history.append(row)
        if log:
            log(row)
    lens.semi_diameter[lens.istop] = stop * reached
    best = prev if prev is not None else {name: v.detach() for name, v in u.items()}
    for name in scale:
        lens._v[name] = (start[name] + scale[name] * best[name]).detach().clone()
    return history
