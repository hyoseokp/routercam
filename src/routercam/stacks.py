"""A back-illuminated pixel as a stack of materials: microlenses, a multilayer router, dye color filters with an isolation
grid, a spacer, an anti-reflection layer and silicon with deep-trench isolation.  Any of the optical parts can be left out,
so the same builder gives a conventional color-filter pixel, a router alone on silicon, or a router above color filters.

A stack is (materials, layers): materials are relative permittivities (numbers or functions of the wavelength in um, Im > 0
absorbs) and layers are (label map [grid, grid] or one label, thickness in um), top first, as solver.MaterialStackSolver takes
them.  The unit cell is the 2 x 2 pixel unit (sites R, G2, G1, B as in transfer.SITES); heights are measured from the silicon
surface, which is the photodiode plane.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from .constants import WL
from .materials import permittivity

ARC = (2.1, 0.065)          # index and thickness (um) of one anti-reflection layer on silicon (Ta2O5-like, near quarter wave)


def _eps(n):
    return n if callable(n) else complex(n) ** 2


@dataclasses.dataclass
class Pixel:
    """Architecture of a pixel, top to bottom.  Lengths in um; an index may be complex (n + ik, a metal grid for example).

    microlens        one spherical polymer lens per pixel (or per sub-pixel with ml_pitch_um), cut into ml_steps layers
    filters          transmission of the R, G, B filters at constants.WL, [3, 9] (None: no color filter).  The dye layer
                     absorbs filters / other_losses; the reflections that other_losses stood for are solved
    grid_width_um    isolation grid between the filters (0: none), of index grid_index: about 1.25 for a low-index
                     dielectric, 1.0 for an air gap, complex for a metal
    gap_um           SiO2 between a router and the filters below it: with the focal distance here and a thin spacer_um
                     the filters sit on the photodiodes, where the router has sorted the light
    spacer_um        SiO2 between the optics and the anti-reflection layer; for a router this is its focal distance
    arc              (index, thickness) of the anti-reflection layer on the silicon (None: bare silicon)
    dti_depth_um     depth of the trenches in the silicon (0: none; si_depth_um: full depth), of width dti_width_um and
                     index dti_index (SiO2 by default), on the pixel lattice or on dti_pitch_um
    si_depth_um      depth of silicon in which absorbed light is counted
    back_reflection  share of the light leaving at si_depth_um that returns and is absorbed in the same pixel
    shift            move the microlenses and filters toward the optical axis with the chief ray, each layer by its
                     height above the silicon times tan(theta_0)
    The pitches default to the pixel pitch; half of it describes 2 x 2 sub-pixels under one filter, read out together.
    """
    microlens: bool = False
    ml_height_um: float = 0.5
    ml_radius_um: float | None = None
    ml_steps: int = 6
    ml_pitch_um: float | None = None
    overcoat_um: float = 0.1
    poly_index: complex = 1.6
    filters: object = None
    cf_um: float = 0.6
    cf_index: float = 1.6
    other_losses: float = 0.85
    grid_width_um: float = 0.0
    grid_index: complex = 1.25
    grid_pitch_um: float | None = None
    gap_um: float = 0.0
    spacer_um: float = 0.2
    arc: tuple | None = ARC
    dti_depth_um: float = 0.0
    dti_width_um: float = 0.1
    dti_index: object = None
    dti_pitch_um: float | None = None
    si_depth_um: float = 3.0
    back_reflection: float = 0.0
    shift: bool = True


def lines(grid, period_um, width_um, pitch_um):
    """Mask [grid, grid] of lines of width_um along both axes, centered on the multiples of pitch_um."""
    x = np.arange(grid) * period_um / grid
    d = np.minimum(x % pitch_um, pitch_um - x % pitch_um)
    return (d[:, None] < width_um / 2) | (d[None, :] < width_um / 2)


def microlens_maps(grid, period_um, height_um=0.5, radius_um=None, steps=6, pitch_um=None):
    """Label maps (1 inside the lens, 0 outside) of a spherical microlens over each pixel (pitch_um, default half the period),
    cut into `steps` layers of equal thickness, top first.  radius_um: radius of the lens base (default 0.6 pitch); the lens
    is clipped to its square, which leaves no gap along the edges."""
    p = period_um / 2 if pitch_um is None else pitch_um
    rb = 0.6 * p if radius_um is None else radius_um
    rc = (rb * rb + height_um * height_um) / (2 * height_um)                 # radius of curvature
    x = np.arange(grid) * period_um / grid
    dx = (x[:, None] % p) - p / 2
    dy = (x[None, :] % p) - p / 2
    r2 = dx * dx + dy * dy
    sag = np.where(r2 <= rb * rb, height_um - rc + np.sqrt(np.maximum(rc * rc - r2, 0.0)), -1.0)
    return [torch.as_tensor((sag >= height_um * (1 - (k + 0.5) / steps)).astype(np.float32)) for k in range(steps)]


def filter_map(grid, period_um, labels, grid_width_um=0.0, grid_label=0, grid_pitch_um=None):
    """Label map of the color filters over the 2 x 2 unit (labels for R, G, B on the sites R, G2, G1, B), with an optional
    isolation grid of width grid_width_um on the pixel lattice (or on grid_pitch_um)."""
    x = np.arange(grid) * period_um / grid
    p = period_um / 2
    hx, hy = (x[:, None] >= p), (x[None, :] >= p)
    m = np.where(~hx & ~hy, labels[0], np.where(hx & hy, labels[2], labels[1])).astype(np.float32)
    if grid_width_um > 0:
        m = np.where(lines(grid, period_um, grid_width_um, grid_pitch_um or p), grid_label, m).astype(np.float32)
    return torch.as_tensor(m)


def dye(filters_row, thickness_um, n=1.6, other_losses=0.85):
    """Permittivity (function of the wavelength in um) of a dye layer whose absorption alone gives the filter transmission
    filters_row (at the wavelengths WL) divided by other_losses, the losses that the stack computes itself."""
    t = np.clip(np.asarray(filters_row, float) / other_losses, 1e-4, 1.0)

    def eps(w):
        tw = float(np.interp(1000.0 * w, WL, t))
        return complex(n, -w * math.log(tw) / (4 * math.pi * thickness_um)) ** 2
    return eps


def build(pixel, grid=128, period_um=2.0, router=None, t=(0.0, 0.0), silicon=True, under_router=False):
    """Stack of a pixel at a field point.

    router: None or (mask [L, N, N] with 1 = SiN, layer thicknesses [L] in um, shift coefficients a [L] in um), placed below
    the microlenses and above the filters; t: (tx, ty) = tan(theta_0) (cos psi, sin psi) of the field point
    (pupil.shift_tangent), layer j of the router moved by -a_j t and the microlenses and filters by their height;
    silicon: False leaves out the anti-reflection layer and the trenches (SiO2 below, the model of the paper).
    under_router: the layers stand under a router that is solved apart from them (router None): the gap between the
    router and the filters is kept.
    Returns a namespace with materials, layers, probe (index of the layer whose bottom is the silicon surface, or None),
    height (um of the stack above the silicon, anti-reflection layer included), top (um, the same without microlenses)
    names (one per material: "SiO2", "polymer", "air", "SiN", "dye R", ..., "grid", "ARC", "Si", "trench") and kinds (one
    per layer: "microlens", "overcoat", "router", "filters", "spacer", "arc", "trenches")."""
    px = period_um / grid
    mats, names, layers, moves, kinds = [permittivity("SiO2")], ["SiO2"], [], [], []

    def add(material, name):
        mats.append(_eps(material))
        names.append(name)
        return len(mats) - 1

    def roll(m, a):
        return torch.roll(m, (int(round(-a * t[0] / px)), int(round(-a * t[1] / px))), dims=(0, 1))

    if pixel.microlens:
        poly = add(pixel.poly_index, "polymer")
        air = add(1.0, "air")
        for m in microlens_maps(grid, period_um, pixel.ml_height_um, pixel.ml_radius_um, pixel.ml_steps, pixel.ml_pitch_um):
            layers.append((torch.where(m > 0.5, float(poly), float(air)), pixel.ml_height_um / pixel.ml_steps))
            moves.append(True)
            kinds.append("microlens")
        layers.append((poly, pixel.overcoat_um))
        moves.append(False)
        kinds.append("overcoat")
    n_top = len(layers)
    if router is not None:
        mask, th, a = router
        sin = add(permittivity("SiN"), "SiN")
        for j in range(len(th)):
            m = torch.as_tensor(np.asarray(mask[j]), dtype=torch.float32)
            layers.append((torch.where(roll(m, float(a[j])) > 0.5, float(sin), 0.0), float(th[j])))
            moves.append(False)
            kinds.append("router")
    if pixel.filters is not None:
        if (router is not None or under_router) and pixel.gap_um > 0:
            layers.append((0, pixel.gap_um))
            moves.append(False)
            kinds.append("spacer")
        labels = [add(dye(pixel.filters[c], pixel.cf_um, pixel.cf_index, pixel.other_losses), "dye " + "RGB"[c])
                  for c in range(3)]
        gl = add(pixel.grid_index, "grid") if pixel.grid_width_um > 0 else 0
        layers.append((filter_map(grid, period_um, labels, pixel.grid_width_um, gl, pixel.grid_pitch_um), pixel.cf_um))
        moves.append(True)
        kinds.append("filters")
    if pixel.spacer_um > 0:
        layers.append((0, pixel.spacer_um))
        moves.append(False)
        kinds.append("spacer")
    probe = None
    if silicon:
        if pixel.arc:
            layers.append((add(pixel.arc[0], "ARC"), pixel.arc[1]))
        else:                                               # a thin slice of the spacer marks the silicon surface
            layers.append((0, 0.02))
        moves.append(False)
        kinds.append("arc" if pixel.arc else "spacer")
        probe = len(layers) - 1
    height = sum(d for _, d in layers)
    top = sum(d for _, d in layers[n_top:])
    if pixel.shift and any(t):
        th = [d for _, d in layers]
        for j, mv in enumerate(moves):
            if mv and torch.is_tensor(layers[j][0]):
                layers[j] = (roll(layers[j][0], sum(th[j + 1:]) + th[j] / 2), th[j])
    if silicon and pixel.dti_depth_um > 0:
        si = add(permittivity("Si"), "Si")
        tr = add(pixel.dti_index if pixel.dti_index is not None else permittivity("SiO2"), "trench")
        m = lines(grid, period_um, pixel.dti_width_um, pixel.dti_pitch_um or period_um / 2)
        layers.append((torch.as_tensor(np.where(m, float(tr), float(si)).astype(np.float32)), pixel.dti_depth_um))
        kinds.append("trenches")
    return SimpleStack(materials=mats, layers=layers, probe=probe, height=height, top=top, names=names, kinds=kinds)


@dataclasses.dataclass
class SimpleStack:
    materials: list
    layers: list
    probe: int | None
    height: float
    top: float
    names: list
    kinds: list


def reference(height_um, arc=ARC, silicon=True):
    """Uniform SiO2 of the given height (the anti-reflection layer included in it) on silicon: the phase reference of the
    lens.  Returns (materials, layers)."""
    if not silicon or not arc:
        return [permittivity("SiO2")], [(0, float(height_um))]
    return [permittivity("SiO2"), _eps(arc[0])], [(0, float(height_um) - arc[1]), (1, float(arc[1]))]
