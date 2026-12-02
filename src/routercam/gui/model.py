"""Data behind the views of the graphical interface.

A Project is what the interface has open: the settings of a design (design.DesignConfig), the design itself (the densities
and shift coefficients of a run folder, which may still be running, or a binary pattern), the pixel around the router, the
optics and the size of the sensor.  Its methods return numbers, lists and base64 arrays that the server sends as JSON.
Unless the settings or the user say otherwise, the views show a phone camera: the six-element lens of lens.example_phone
where the settings have the ideal pupil, and silicon photodiodes with trenches where they have the photodiode plane of
the paper (set_optics and set_pixel choose the ideal pupil and the plane).

  lens_geometry   outlines of the lens elements, the stop and the sensor, the surfaces of the lens, its focus, its
                  sizes against the ranges of phone cameras, and the lens that a design run started from when the
                  run has changed it
  rays            ray paths from the scene to a point of the sensor
  field           the pupil seen from that point: plane waves, weights, wavefront error, chief ray, layer shifts
  stack           the pixel at that point as layers of material maps, for one of three devices: the router pixel, the
                  color-filter pixel, or the router on color filters
  solve           coupled-wave solution at that point: the spectral response of the photodiodes, the share of every plane
                  wave on every photodiode and its intensity map in the photodiode plane
  run_state       history of the design run and whether it is running

A point of the sensor is (x, y) in mm from the optical axis, on a 4:3 sensor of half diagonal half_mm.  With the ideal
pupil its chief-ray angle is cra_corner times its distance from the axis over the half diagonal (as pupil.design_pool); with
a lens it is at that image height (pupil.LensOptics).  Heights of a stack are in um above the photodiode plane.
"""
from __future__ import annotations

import base64
import contextlib
import dataclasses
import json
import math
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from .. import filters as FL
from .. import pattern as PT
from .. import scenes, stacks
from ..constants import load as load_constants
from ..design import DesignConfig, filtered
from ..evaluate import sensor_model, sensor_problem, solve_sensor
from ..lens import Lens, example_doublet, example_phone, example_triplet, phone_sizes
from ..pupil import N_SHIFT, IdealOptics, LensOptics, design_pool, shift_tangent
from ..solver import WAVELENGTHS_NM
from ..transfer import SITES

ASPECT = (0.8, 0.6)            # half width and half height of a 4:3 sensor over its half diagonal
PIXEL_FIELDS = {f.name for f in dataclasses.fields(stacks.Pixel)}
CONFIG_FIELDS = {f.name for f in dataclasses.fields(DesignConfig)}
EXAMPLE_LENSES = {"phone": (example_phone, 3.83), "triplet": (example_triplet, 1.8),
                  "doublet": (example_doublet, 0.5)}     # with a half diagonal, mm
VIEW_TRENCH_UM = 2.0           # depth of the trenches of the silicon pixel that the views show by default


def default_threads():
    """CPU threads of a solve: half of the logical processors, at most 4 (more gain little, and a small stack is fastest with one)."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(np.asarray(a), dtype=dtype).tobytes()).decode("ascii")


def config_from(d):
    """DesignConfig from a dict read from JSON (lists become tuples), and the keys of it and of its pixels that it leaves
    out because DesignConfig or stacks.Pixel lacks them: settings of another version of the package."""
    left = sorted(d.keys() - CONFIG_FIELDS)
    d = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k in CONFIG_FIELDS}
    for name in ("pixel", "cfa_pixel"):
        if isinstance(d.get(name), dict):
            left += [f"{name}.{k}" for k in sorted(d[name].keys() - PIXEL_FIELDS)]
            d[name] = {k: v for k, v in d[name].items() if k in PIXEL_FIELDS}
    return DesignConfig(**d), left


def stop_samples(radius):
    """Points of the stop for the ray drawings: its center and two rings."""
    pts = [(0.0, 0.0)]
    for frac, n in ((0.5, 6), (0.97, 12)):
        pts += [(frac * radius * math.cos(2 * math.pi * k / n), frac * radius * math.sin(2 * math.pi * k / n))
                for k in range(n)]
    return np.array(pts)


def glass_name(g):
    """A glass as the views name it: its name, or the index (and Abbe number) that gives a model glass."""
    if isinstance(g, str):
        return g
    if isinstance(g, (int, float)):
        return f"n {g:.3f}"
    return f"n {g[0]:.3f}, V {g[1]:.1f}"


def wavefront_error(ps):
    """Of a pupil sample behind a lens: the wavefront error of its plane waves in waves [wavelength, n], from their mean
    with the pupil weights, and its rms [wavelength]; nothing for the ideal pupil."""
    if ps.phase is None:
        return {}
    w = np.asarray(ps.weights, float)
    opd = ps.phase.detach().numpy() / (2 * math.pi)
    opd = opd - (opd * w).sum(1, keepdims=True) / w.sum()
    return dict(opd_waves=opd.tolist(), opd_rms=np.sqrt((opd ** 2 * w).sum(1) / w.sum()).tolist())


def lens_data(lens):
    """Of a lens: its glass elements as closed outlines [[r, z], ...] (mm, z = 0 at the sensor) to be turned around the
    axis, the z of its vertices, its paraxial data and a row per surface."""
    zv, radii, sags = (t.numpy() for t in lens.outline())
    elements = []
    for i, g in enumerate(lens.glasses[:-1]):
        if g == "air":
            continue
        R = max(radii[i][-1], radii[i + 1][-1])
        r = np.linspace(0.0, R, radii.shape[1])
        front = np.interp(r, radii[i], sags[i]) + zv[i]
        back = np.interp(r, radii[i + 1], sags[i + 1]) + zv[i + 1]
        outline = np.r_[np.c_[r, front], np.c_[r[::-1], back[::-1]]]
        elements.append(dict(outline=outline.tolist(), glass=glass_name(g), index=float(lens.index(g, 0.5876)),
                             z=[float(zv[i]), float(zv[i + 1])], radius=float(R)))
    rows = [dict(curvature=s.curvature, thickness=s.thickness, conic=s.conic, aspheres=list(s.aspheres),
                 glass=glass_name(s.glass), stop=s.stop) for s in lens.surfaces]
    return elements, zv, lens.paraxial(), rows


class Job:
    """A computation that runs in its own thread: progress in [0, 1], then result or error; cancel asks it to stop."""

    def __init__(self):
        self.progress, self.done, self.error, self.result, self.cancel = 0.0, False, None, None, False


class Project:
    def __init__(self, half_mm=3.0):
        self.lock, self.compute = threading.RLock(), threading.Lock()
        self.half = float(half_mm)
        self.focus = math.inf                               # mm in front of the sensor: the focus of the views
        self.ideal, self.plane = False, False               # the user chose the ideal pupil, the photodiode plane
        self.run_dir, self.proc, self.log = None, None, None
        self.proc_dir, self.stopped = None, False           # the folder of that process, and whether Stop ended it
        self.opened = None                                  # the run folder or the design file that is open
        self.jobs, self.solves, self.version = {}, 0, 0
        self.config_version = int(time.time() * 1000)     # raised by configure; a server started later never repeats it
        self.configure(DesignConfig())

    @staticmethod
    def cuda():
        """Whether the solver can run on CUDA: spectra-rcwa compiles its complex64 kernels with torch.cuda._compile_kernel."""
        return torch.cuda.is_available() and hasattr(torch.cuda, "_compile_kernel")

    # ---- what is open

    def configure(self, cfg, lens=None, left=()):
        """Take the settings cfg: pixel, color-filter pixel, filters, optics; the design becomes an empty stack.  left: the
        settings of another version of the package that config_from left out, named in a note."""
        self.cfg, self.const, self.notes = cfg, load_constants(cfg.pixel_um), []
        if left:
            self.notes.append(f"settings of another version of routercam, left out: {', '.join(left)}")
        if cfg.filters and Path(cfg.filters).exists():
            self.filters = FL.load_filters(cfg.filters)
        else:
            self.filters = FL.synthetic()
            self.notes.append("filter curves: synthetic (no filter file)")
        if torch.cuda.is_available() and not self.cuda():
            self.notes.append(f"solver on the CPU only: its complex64 CUDA kernels need torch 2.8 or newer (found {torch.__version__})")

        def pixel(d, **default):
            d = {**default, **d}
            if isinstance(d.get("filters"), str):
                if Path(d["filters"]).exists():
                    d["filters"] = FL.load_filters(d["filters"])
                else:
                    self.notes.append(f"filter file {d['filters']} not found: the filters of the color-filter pixel are shown")
                    d["filters"] = self.filters
            return stacks.Pixel(**d)
        self.pixel = pixel(cfg.pixel, spacer_um=cfg.spacer_um)
        self.cfa_pixel = pixel(cfg.cfa_pixel, **{**dataclasses.asdict(self.pixel), "microlens": True,
                                                 "filters": self.filters, "spacer_um": 0.2})
        self.photodiode = cfg.photodiode
        if cfg.photodiode == "plane" and not self.plane:
            self.photodiode = "dti"
            if self.pixel.dti_depth_um <= 0:
                self.pixel = dataclasses.replace(self.pixel, dti_depth_um=VIEW_TRENCH_UM)
                self.cfa_pixel = dataclasses.replace(self.cfa_pixel, dti_depth_um=VIEW_TRENCH_UM)
        self.lens, self.lens_start, self.lens_text, mtime = lens, None, None, {}     # lens_text: lens.json as last read
        if lens is None:                                    # its file or example name, as set_optics takes it
            self.lens_path = ""
        if lens is None and cfg.lens:
            saved, start = self.run_dir / "lens.json" if self.run_dir else None, Path(cfg.lens)
            if saved is not None and saved.exists():        # the lens as the run left it, and the one it started from
                mtime["lens.json"] = saved.stat().st_mtime_ns
                self.lens, self.lens_path, self.lens_text = Lens.from_json(saved), str(saved), saved.read_text()
                self.lens_start = Lens.from_json(start) if start.exists() else None
            elif start.exists():
                self.lens, self.lens_path = Lens.from_json(start), cfg.lens
            else:
                self.notes.append(f"lens file {cfg.lens} not found: the ideal pupil is shown")
        elif lens is None and not self.ideal:
            make, self.half = EXAMPLE_LENSES["phone"]
            self.lens, self.lens_path = make(), "phone"
        if cfg.half_diagonal_mm > 0:
            self.half = cfg.half_diagonal_mm
        self.focus = cfg.focus_distance_mm or math.inf      # the views start at the focus of the design
        self.set_lens(self.lens)
        self.theta, self.beta, self.step = None, cfg.beta0, None
        self.focus_above = cfg.focus_above_um               # um above the stack; a run that moves it writes its own
        self.mask = np.zeros((len(cfg.layers_um), cfg.grid, cfg.grid), bool)
        self.a = np.asarray(cfg.heights(), float)
        self.hist, self.mtime, self.written = [], mtime, None   # written: file time of the last new rows of the history
        self.version += 1
        self.config_version += 1

    @contextlib.contextmanager
    def kept(self):
        """The project as it was before the block if the block raises: configure, refresh and set_optics only set
        attributes."""
        before = dict(self.__dict__)
        try:
            yield
        except Exception:
            self.__dict__.update(before)
            raise

    def open(self, path, layers_um=None):
        """Open a run folder of routercam design (config.json, history.json, theta.npz) or a design file (npz with mask
        [L, N, N] and a [L], or theta, a and beta); layers_um: the layer thicknesses of a design file."""
        if not str(path).strip():
            raise ValueError("give a run folder or a design file")
        path = Path(path)
        with self.lock:
            if not path.exists():
                raise ValueError(f"{path}: no such run folder or design file")
            if path.is_dir():
                if not (path / "config.json").exists():
                    raise ValueError(f"{path} is not a design run (no config.json)")
                cfg, left = config_from(json.loads((path / "config.json").read_text()))
                with self.kept():                           # a folder that does not load leaves the project as it was
                    self.run_dir = self.opened = path
                    self.configure(cfg, left=left)
                    self.refresh()
                return
            with open(path, "rb") as fh:                    # an npz is a zip file, unlike JSON, text or npy
                if fh.read(2) not in (b"", b"PK"):          # an empty file: refused below, as a cut one
                    raise ValueError(f"{path} is not a design file (npz with mask or theta)")
            try:
                with np.load(path) as z:
                    key = "mask" if "mask" in z.files else "theta"
                    if key not in z.files:
                        raise ValueError(f"{path} holds neither mask nor theta")
                    arr = z[key]
                    a = z["a"] if "a" in z.files else None
                    beta = float(z["beta"]) if "beta" in z.files else None
                    focus = float(z["focus"]) if "focus" in z.files else 0.0
                    gap = float(z["gap"]) if "gap" in z.files else None
            except (EOFError, zipfile.BadZipFile) as ex:        # empty, or cut as by a run that writes it
                raise ValueError(f"{path} is not a whole design file") from ex
            L = arr.shape[0]
            if layers_um and len(layers_um) != L:
                raise ValueError(f"{path} has {L} layers, {len(layers_um)} thicknesses were given")
            layers = tuple(layers_um) if layers_um else self.cfg.layers_um
            guessed = len(layers) != L
            self.run_dir, self.opened = None, path
            self.configure(dataclasses.replace(self.cfg, layers_um=(0.25,) * L if guessed else layers,
                                               grid=int(arr.shape[-1])), self.lens)
            if guessed:
                self.notes.append(f"layer thicknesses not given: {L} layers of 0.25 um")
            if key == "mask":
                self.mask = arr.astype(bool)
            else:
                self.theta, self.beta = arr.astype(np.float32), beta or self.cfg.beta0
            if a is not None:
                self.a = np.asarray(a, float)
            self.focus_above = self.cfg.focus_above_um + focus      # the focus and the gap the design was scored with
            if gap is not None:
                self.pixel = dataclasses.replace(self.pixel, gap_um=gap)

    def set_optics(self, lens_path=None, half_mm=None):
        """Another lens (a JSON prescription, "phone", "triplet" or "doublet" for the examples of routercam.lens, "" or
        None for the ideal pupil) and sensor size (half diagonal in mm); the lens in use keeps its focus and the lens
        that a run started from.  A lens that the views cannot take leaves the optics as they were."""
        with self.lock, self.kept():
            if lens_path in EXAMPLE_LENSES:
                make, half = EXAMPLE_LENSES[lens_path]
                self.lens, self.half = make(), half
            else:
                try:
                    self.lens = Lens.from_json(lens_path) if lens_path else None
                except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as ex:
                    raise ValueError(f"{lens_path}: no such file or not a lens prescription") from ex
            if half_mm:
                self.half = float(half_mm)
            if str(lens_path or "") != self.lens_path:      # another lens: at infinity, without a start lens
                self.lens_start, self.focus = None, math.inf
            self.ideal = self.lens is None
            try:
                self.set_lens(self.lens)
                if self.lens is not None:
                    self.lens.paraxial()                    # as the lens view: every glass, and the power
                    self.sample(0.0, 0.0)                   # as the other views, run or not: an open pupil on the axis
            except KeyError as ex:                          # a glass name that routercam.lens does not know
                raise ValueError(f"{lens_path}: glass {ex} is not known") from ex
            except ValueError as ex:                        # no chief ray, a closed pupil, a focus out of reach
                raise ValueError(f"{lens_path}: {ex}") from ex
            self.lens_path = str(lens_path or "")
            self.version += 1

    def set_focus(self, distance_mm=None):
        """Focus the lens on the object plane at distance_mm in front of the sensor (None or 0: infinity).  The layers of
        the pixel keep the shift of the focus of the design (focus_distance_mm of the settings)."""
        with self.lock:
            if self.lens is None:
                raise ValueError("the ideal pupil has no focus: choose a lens (Optics)")
            before, self.focus = self.focus, float(distance_mm) if distance_mm else math.inf
            try:
                self.set_lens(self.lens)
            except ValueError:
                self.focus = before
                self.set_lens(self.lens)
                raise
            self.version += 1

    def set_lens(self, lens):
        """The optics of the lens (None: the ideal pupil) at the focus of the views, and the pupil grid of the views:
        that of the settings, or for a lens whose pupil is small against it, a quarter of the extent of the pupil on the
        axis."""
        c = self.cfg
        self.lens, self.ds = lens, c.ds
        if lens is None:
            self.optics = IdealOptics(c.na)
            return
        self.optics = LensOptics(lens, self.half, c.cra_corner, focus_mm=self.focus,
                                 layout_focus_mm=c.focus_distance_mm or math.inf)
        if self.run_dir is None:
            self.ds = min(c.ds, round(lens.field(0.0, [0.54]).extent / 4, 4))

    def set_pixel(self, fields, cfa=False, photodiode=None):
        """Change fields of the router pixel (or of the color-filter pixel) and the photodiode model."""
        with self.lock:
            d = {k: v for k, v in fields.items() if k in PIXEL_FIELDS and k != "filters"}
            if isinstance(d.get("arc"), list):
                d["arc"] = tuple(d["arc"])
            px = dataclasses.replace(self.cfa_pixel if cfa else self.pixel, **d)
            if px.dti_depth_um > px.si_depth_um:
                raise ValueError("the trenches are deeper than the silicon")
            if photodiode and photodiode not in ("plane", "column", "volume", "dti"):
                raise ValueError("photodiode must be plane, column, volume or dti")
            if cfa:
                self.cfa_pixel = px
            else:
                self.pixel = px
            if photodiode:
                self.photodiode, self.plane = photodiode, photodiode == "plane"
            self.version += 1

    def device_pixel(self, device):
        """(pixel, whether it carries the router) of a device: "router", "cfa" (the color-filter pixel) or "router_cf",
        the router on color filters: the filters and grid of the color-filter pixel on the photodiodes under the router,
        with the distance from the router to the photodiodes kept where the filters fit into it.  A router pixel that has
        filters of its own (from the settings of a run) is taken as it is."""
        if device == "cfa":
            return self.cfa_pixel, False
        p, c = self.pixel, self.cfa_pixel
        if device != "router_cf" or p.filters is not None:
            return p, True
        low = min(p.spacer_um, 0.1)
        return dataclasses.replace(p, filters=self.filters, cf_um=c.cf_um, cf_index=c.cf_index, other_losses=c.other_losses,
                                   grid_width_um=c.grid_width_um, grid_index=c.grid_index, spacer_um=low,
                                   gap_um=max(0.0, p.spacer_um - c.cf_um - low)), True

    def density(self):
        """Layer patterns without shift, [L, N, N] in [0, 1]: the projected densities of a run or the binary pattern."""
        if self.theta is None:
            return self.mask.astype(np.float32)
        f = filtered(self.cfg, torch.as_tensor(self.theta))
        return PT.project(f, self.beta).numpy()

    def binary(self):
        if self.theta is None:
            return self.mask
        return (filtered(self.cfg, torch.as_tensor(self.theta)) > 0.5).numpy()

    def state(self):
        c = self.cfg
        with self.lock:
            px = {k: v for k, v in dataclasses.asdict(self.pixel).items() if k != "filters"}
            cpx = {k: v for k, v in dataclasses.asdict(self.cfa_pixel).items() if k != "filters"}
            notes = list(self.notes)                        # and the notes on where the views differ from the settings
            if self.lens is not None and not c.lens:
                notes.append(f"optics of the views: {self.lens.name or 'lens'}; the settings have the ideal pupil")
            if c.photodiode == "plane" and self.photodiode != "plane":
                kind = {"column": "with ideal isolation", "volume": "without isolation",
                        "dti": "with trenches" if self.pixel.dti_depth_um > 0 else "without isolation"}
                notes.append(f"pixel of the views: silicon photodiodes {kind[self.photodiode]}; the settings have the "
                             "photodiode plane")
            return dict(config={k: v for k, v in dataclasses.asdict(c).items()}, wavelengths=list(WAVELENGTHS_NM),
                        sites=list(SITES), layers=len(c.layers_um), half=self.half, ds=self.ds, notes=notes,
                        photodiode=self.photodiode, pixel={**px, "filters": self.pixel.filters is not None},
                        cfa_pixel={**cpx, "filters": self.cfa_pixel.filters is not None},
                        filters=np.asarray(self.filters).tolist(),
                        lens=(self.lens.name or "lens") if self.lens is not None else None, lens_path=self.lens_path,
                        focus=self.focus if math.isfinite(self.focus) else None,
                        run_dir=str(self.run_dir) if self.run_dir else None,
                        opened=str(self.opened) if self.opened else None, version=self.version,
                        config_version=self.config_version,
                        devices=["cpu"] + (["cuda"] if self.cuda() else []), threads=torch.get_num_threads(),
                        pool=[list(p) for p in design_pool(c.pool, c.cra_corner)])

    # ---- optics

    def point(self, x, y):
        """Field point (nominal chief-ray angle, azimuth) of the sensor point (x, y) mm."""
        r = math.hypot(x, y)
        if r > self.half * (1 + 1e-9):
            raise ValueError("the point is outside the sensor")
        az = math.degrees(math.atan2(y, x)) % 360.0
        if self.lens is None:
            return self.cfg.cra_corner * r / self.half, az
        return math.degrees(math.atan(r / self.half * math.tan(math.radians(self.cfg.cra_corner)))), az

    def sample(self, x, y, ds=None):
        return self.optics.sample(self.point(x, y), ds or self.ds, WAVELENGTHS_NM)

    def lens_geometry(self):
        """Sensor, stop, lens elements and lens surfaces (lens_data) at the focus of the views; focus: that focus
        (Lens.focus_state, distance None at infinity) and, when the lens has moved, the elements where infinity puts
        them; start: the elements, surfaces and paraxial data of the lens that the design run started from, when the
        run has changed the lens."""
        with self.lock:
            return self._lens_geometry()

    def _lens_geometry(self):
        c = self.cfg
        out = dict(sensor=dict(half=self.half, width=2 * ASPECT[0] * self.half, height=2 * ASPECT[1] * self.half),
                   elements=[], cra_corner=c.cra_corner)
        if self.lens is None:
            dist = self.half / math.tan(math.radians(c.cra_corner))
            out.update(ideal=True, name=f"ideal pupil, NA {c.na:g}", length=dist,
                       stop=dict(z=-dist, radius=dist * math.tan(math.asin(c.na))))
            return out
        L = self.lens
        elements, zv, par, rows = lens_data(L)
        out.update(ideal=False, name=L.name or "lens", elements=elements, surfaces=rows, length=float(-zv[0]),
                   efl=par["efl"], fno=par["fno"], stop=dict(z=float(zv[L.istop]), radius=float(L.semi_diameter[L.istop])))
        focus = L.focus_state()
        if math.isfinite(self.focus):
            L.focus()
            focus["rest"] = [el["outline"] for el in lens_data(L)[0]]
            L.focus(self.focus)
        out["sizes"] = [dict(name=n, value=v if math.isfinite(v) else None, low=lo, high=hi, ok=bool(lo <= v <= hi))
                        for n, v, lo, hi in phone_sizes(L, self.half)]
        out["focus"] = {**focus, "distance": self.focus if math.isfinite(self.focus) else None,
                        "layout": c.focus_distance_mm or None}
        if self.lens_start is not None:
            try:
                self.lens_start.focus(self.focus)
            except ValueError:
                self.lens_start.focus()
            elements, _, par, rows = lens_data(self.lens_start)
            out["start"] = dict(elements=[el["outline"] for el in elements], surfaces=rows, efl=par["efl"], fno=par["fno"])
        return out

    def rays(self, x, y, wavelength_nm=540.0):
        """Paths [[x, y, z], ...] (mm) of rays of the beam focused at the sensor point: the chief ray first, then two
        rings of the stop; with a lens only the rays that pass every aperture.  They come from the object point when
        the lens is focused on a plane."""
        with self.lock:
            return self._rays(x, y, wavelength_nm)

    def _rays(self, x, y, wavelength_nm):
        nominal, az = self.point(x, y)
        ca, sa = math.cos(math.radians(az)), math.sin(math.radians(az))
        geo = self.lens_geometry()
        pts = stop_samples(geo["stop"]["radius"])
        ext = 0.35 * geo["length"]
        if self.lens is None:
            zs = geo["stop"]["z"]
            u = np.array([x, y, -zs])
            u = u / np.linalg.norm(u)
            paths = [[(np.array([tx, ty, zs]) - ext * u).tolist(), [tx, ty, zs], [x, y, 0.0]] for tx, ty in pts]
            return dict(paths=paths, field_angle=math.degrees(math.acos(u[2])), wavelength=wavelength_nm)
        p, valid, theta = self.lens.ray_paths(math.hypot(x, y), pts, wavelength_nm / 1000.0)
        p = p.numpy()
        obj = self.lens.object_point(theta)
        if obj is None:
            first = p[:, :1] - ext * np.array([math.sin(math.radians(theta)), 0.0, math.cos(math.radians(theta))])
        else:                                               # toward the object point, as far as the drawing goes
            v = p[:, :1] - np.array(obj)
            n = np.linalg.norm(v, axis=-1, keepdims=True)
            first = p[:, :1] - np.minimum(ext, n) * v / n
        p = np.concatenate([first, p], 1)
        rot = np.stack([p[..., 0] * ca - p[..., 1] * sa, p[..., 0] * sa + p[..., 1] * ca, p[..., 2]], -1)
        keep = valid.numpy()
        keep[0] = True
        return dict(paths=rot[keep].tolist(), field_angle=theta, wavelength=wavelength_nm)

    def field(self, x, y, ds=None):
        """The pupil seen from the sensor point: plane waves (direction sines, weights), the chief ray, the relative
        illumination, the wavefront error in waves per wavelength (a lens), the shift of every layer, the index that
        refracts the rays into the stack (that of the layer shift) and the radius na of the pupil on the axis (behind a
        lens, of a circle of its area with the lens focused at infinity)."""
        with self.lock:
            ps = self.sample(x, y, ds)
            t = shift_tangent(ps.shift_cra, ps.az)
            w = np.asarray(ps.weights, float)
            out = dict(x=x, y=y, nominal=self.point(x, y)[0], cra=float(ps.cra), az=float(ps.az), ds=float(ps.ds),
                       shift_cra=float(ps.shift_cra),
                       n=len(ps.sx), sx=np.asarray(ps.sx).tolist(), sy=np.asarray(ps.sy).tolist(), weights=w.tolist(),
                       illumination=float(ps.illumination), tangent=list(t), index=N_SHIFT,
                       na=self.cfg.na if self.lens is None else math.sqrt(self.optics.axis_area / math.pi),
                       shift_um=[[-float(a) * t[0], -float(a) * t[1]] for a in self.a], **wavefront_error(ps))
            return out

    # ---- pixel

    def stack(self, x, y, device="router"):
        """The pixel at the sensor point, top first: every layer with its kind, top height, thickness and either one
        material label or a base64 map of labels [grid, grid] (uint8, index i along x); the materials with name, n and k
        at 540 nm; the silicon depth and the height of the lens focus, and that above the router (None without one)."""
        with self.lock:
            c = self.cfg
            ps = self.sample(x, y)
            t = shift_tangent(ps.shift_cra, ps.az)
            px, has_router = self.device_pixel(device)
            mode = "volume" if self.photodiode == "dti" and px.dti_depth_um <= 0 else self.photodiode
            if mode != "dti":                               # model and trenches as the solve takes them (sensor_problem)
                px = dataclasses.replace(px, dti_depth_um=0.0)
            router = (self.binary(), c.layers_um, self.a) if has_router else None
            silicon = self.photodiode != "plane"
            st = stacks.build(px, c.grid, c.period_um, router, t, silicon)
            layers, z, j = [], st.height, 0
            for (lab, d), kind in zip(st.layers, st.kinds):
                row = dict(kind=kind, top=float(z), thickness=float(d))
                if kind == "router":
                    j += 1
                    row.update(index=j, shift=[-float(self.a[j - 1]) * t[0], -float(self.a[j - 1]) * t[1]],
                               a=float(self.a[j - 1]))
                elif kind in ("microlens", "filters") and px.shift:        # moved by their middle height (stacks.build)
                    row["shift"] = [-float(z - d / 2) * t[0], -float(z - d / 2) * t[1]]
                if torch.is_tensor(lab):
                    m = lab.numpy().round().astype(np.uint8)
                    row.update(map=b64(m, np.uint8), fill=float((m > 0).mean()))
                else:
                    row["label"] = int(lab)
                layers.append(row)
                z -= d
            mats = []
            for name, m in zip(st.names, st.materials):
                n = complex(m(0.54) if callable(m) else m) ** 0.5
                mats.append(dict(name=name, n=n.real, k=abs(n.imag)))
            return dict(device=device, layers=layers, materials=mats, grid=c.grid, period=c.period_um, height=st.height,
                        silicon=silicon, si_depth=px.si_depth_um if silicon else 0.0,
                        focus=(st.top + self.focus_above) if router is not None else 0.0,
                        focus_above=self.focus_above if router is not None else None, cra=float(ps.cra),
                        az=float(ps.az), photodiode=mode, version=self.version)

    def patterns(self):
        """Layer patterns without shift as uint8 [L, N, N] (255 = SiN), the shift coefficients, beta and the step."""
        with self.lock:
            d = self.density()
            return dict(layers=d.shape[0], grid=d.shape[1], data=b64(np.clip(d * 255.0, 0, 255).round(), np.uint8),
                        a=np.asarray(self.a).tolist(), beta=self.beta, step=self.step, binary=self.theta is None,
                        fill=d.mean((1, 2)).tolist(), version=self.version)

    # ---- coupled-wave solution

    def solve(self, x, y, orders=None, ds=None, photodiode=None, device="router", job=None, compute="cpu"):
        """Solve the pixel at the sensor point for every plane wave of its pupil and every wavelength.

        orders, ds: Fourier orders and pupil grid (default: those of the settings); photodiode: the model that counts the
        light (default: that of the project); device: "router" (the thresholded design), "router_cf" (it on color filters)
        or "cfa" (the color-filter pixel); compute: the torch device of the solver.
        Returns shares [wavelength, plane wave, site] (the share of the light of a plane wave on the unit cell that a site
        counts, mean of the polarizations), H0 [site, wavelength] (the same for the whole pupil: uniform light), qe
        [wavelength] (what turns a counted photon into an electron in this model) and, behind a lens, the wavefront error
        of the plane waves (wavefront_error), and keeps the intensity maps."""
        job = job or Job()
        c = self.cfg
        with self.lock:
            orders, ds = int(orders or c.orders), float(ds or self.ds)
            mode = photodiode or self.photodiode
            ps = self.sample(x, y, ds)
            px, has_router = self.device_pixel(device)
            router = (torch.as_tensor(self.binary(), dtype=torch.float32), c.layers_um, self.a.copy()) if has_router else None
            version, step = self.version, self.step
        nw = len(WAVELENGTHS_NM)
        chunks = min(4 * nw, nw * len(ps.sx))              # batches of solves, for the progress
        total = chunks + 1 + nw                             # the batches, the reference field, a pass per wavelength
        with self.compute, torch.no_grad():
            pr = sensor_problem(ps, px, c.grid, router, mode, c.period_um, orders, self.focus_above, compute, chunks=chunks)
            parts = []
            for k in range(chunks):
                if job.cancel:
                    raise RuntimeError("cancelled")
                parts.append(solve_sensor(pr, k))
                job.progress = (k + 1) / total
            amps = torch.cat([p[0] for p in parts])
            aux = None if parts[0][1] is None else tuple(torch.cat([p[1][i] for p in parts]) for i in range(3))
            tm = sensor_model(pr, pr.ref_solver.field(pr.ref_layers), self.const)
            job.progress = (chunks + 1) / total
            shares, maps = [], []
            for j in range(nw):
                if job.cancel:
                    raise RuntimeError("cancelled")
                O, T = tm.overlaps(amps, j, aux)
                share = torch.stack([torch.diagonal(O[b], dim1=1, dim2=2).real.mean(0) for b in SITES], 1)
                shares.append(share.cpu().numpy())
                maps.append(tm.intensity(amps, j, T, aux).cpu().numpy().astype(np.float32))
                job.progress = (chunks + 2 + j) / total
        w = np.asarray(ps.weights, float)
        shares = np.array(shares)
        qe = self.const["QE"] if tm.qe is None else tm.qe
        out = dict(x=x, y=y, device=device, photodiode=pr.mode, orders=orders, ds=ds, cra=float(ps.cra), az=float(ps.az),
                   n=len(ps.sx), sx=np.asarray(ps.sx).tolist(), sy=np.asarray(ps.sy).tolist(), weights=w.tolist(),
                   shares=shares.tolist(), H0=np.einsum("n,jnb->bj", w, shares).tolist(), qe=np.asarray(qe).tolist(),
                   illumination=float(w.sum()), version=version, step=step, **wavefront_error(ps))
        job.maps = np.array(maps)
        job.weights = w
        job.result, job.progress, job.done = out, 1.0, True
        return out

    def start_solve(self, **kw):
        """solve() in a thread; returns the id of its Job (kept: the last four)."""
        job = Job()

        def work():
            try:
                self.solve(job=job, **kw)
            except (RuntimeError, ValueError) as ex:
                job.error, job.done = str(ex)[:300], True
            except Exception as ex:
                job.error, job.done = f"{type(ex).__name__}: {ex}"[:300], True
        with self.lock:
            self.solves += 1
            jid = f"j{self.solves}"
            self.jobs[jid] = job
            for old in list(self.jobs)[:-4]:
                del self.jobs[old]
        threading.Thread(target=work, daemon=True).start()
        return jid

    def job(self, jid):
        """The Job of a solve while it is kept."""
        job = self.jobs.get(jid)
        if job is None:
            raise ValueError("this solution is no longer kept: solve again")
        return job

    def intensity(self, jid, j, n=-1):
        """Intensity map [64, 64] (float32, base64; index i along x) of a solved job at wavelength j: of plane wave n, or
        for n = -1 of uniform light over the pupil.  The mean of a map is the share of the light that the sites count."""
        job = self.job(jid)
        m = job.maps[j]
        m = m[n] if n >= 0 else np.tensordot(job.weights, m, 1) / job.weights.sum()
        return dict(size=m.shape[0], data=b64(m, np.float32), max=float(m.max()), mean=float(m.mean()))

    # ---- design run

    def refresh(self):
        """Read config.json (a run resumed with other settings), history.json, theta.npz and lens.json (a run that moves
        its lens) of the run folder if they changed; a file being written is read next time, and settings that do not
        load leave those of the project."""
        if self.run_dir is None:
            return
        for name in ("config.json", "history.json", "theta.npz", "lens.json"):
            f = self.run_dir / name
            try:
                mt = f.stat().st_mtime_ns
                if self.mtime.get(name) == mt:
                    continue
                if name == "config.json":                  # compared as JSON: a copy of the same settings changes nothing
                    cfg, left = config_from(json.loads(f.read_text()))
                    new, old = (json.dumps(dataclasses.asdict(c), sort_keys=True) for c in (cfg, self.cfg))
                    if new != old:
                        with self.kept():
                            self.configure(cfg, left=left)
                elif name == "history.json":
                    hist = json.loads(f.read_text())
                    if self.written is None or hist != self.hist:  # a copy of the same rows is no step of the run
                        self.written = mt / 1e9
                    self.hist = hist
                elif name == "lens.json":
                    text = f.read_text()
                    if text != self.lens_text:                  # a copy of the same lens is no step of the run
                        lens = Lens.from_json(f)
                        if self.lens_start is None:
                            self.lens_start = self.lens                # the lens that the run started from
                        self.set_lens(lens)
                        self.lens_path, self.lens_text = str(f), text
                        self.version += 1
                else:
                    with np.load(f) as z:
                        theta, a = z["theta"].astype(np.float32), z["a"].astype(float)
                        step, beta = int(z["step"]), float(z["beta"])
                        focus = float(z["focus"]) if "focus" in z.files else None
                        gap = float(z["gap"]) if "gap" in z.files else None
                    if step != self.step or not np.array_equal(theta, self.theta) or not np.array_equal(a, self.a):
                        self.theta, self.a, self.step, self.beta = theta, a, step, beta
                        if focus is not None:
                            self.focus_above = self.cfg.focus_above_um + focus
                        if gap is not None:                     # the gap under the router that the run designs above
                            self.pixel = dataclasses.replace(self.pixel, gap_um=gap)
                        self.version += 1
                self.mtime[name] = mt
            except (OSError, ValueError, TypeError, EOFError, KeyError, zipfile.BadZipFile):
                continue

    def run_state(self, since=0):
        """The rows of history.json from index `since`, the state of the run started from the interface while its folder
        is open (running, exit, and stopped: ended by stop_run), the seconds since the history brought new rows or, before
        the first step, since the settings were written (age), and the mean seconds of the last steps (per_step)."""
        with self.lock:
            self.refresh()
            mine = self.proc is not None and self.run_dir is not None and self.run_dir.resolve() == self.proc_dir.resolve()
            running = mine and self.proc.poll() is None     # the process started here, of the folder that is open
            if self.log is not None and self.proc.poll() is not None:     # it has ended: its folder is let go
                self.log.close()
                self.log = None
            tail = None                                 # the log of a run started from the page, from a whole line
            if self.run_dir is not None and (self.run_dir / "run.log").exists():
                with open(self.run_dir / "run.log", "rb") as fh:
                    start = max(0, os.path.getsize(self.run_dir / "run.log") - 3000)
                    fh.seek(start)
                    tail = fh.read().decode("utf8", "replace")
                if start:
                    tail = tail.partition("\n")[2]
            age = None                                  # seconds since the run wrote a new step: a run elsewhere is alive
            if self.written is not None:
                age = time.time() - self.written
            elif self.run_dir is not None and (self.run_dir / "config.json").exists():    # or began its first step
                age = time.time() - (self.run_dir / "config.json").stat().st_mtime
            took = [r["s"] for r in self.hist[-10:] if "s" in r]
            return dict(dir=str(self.run_dir) if self.run_dir else None, running=running, n=len(self.hist), age=age,
                        per_step=sum(took) / len(took) if took else None,
                        rows=self.hist[since:], version=self.version, step=self.step, beta=self.beta,
                        config_version=self.config_version, steps=self.cfg.steps,
                        exit=self.proc.returncode if mine and not running else None, stopped=mine and self.stopped, log=tail)

    def start_run(self, out_dir, config, init=0.5, device="cpu", synthetic=False, threads=1, on_filters=False):
        """Start routercam design in a process of its own (or resume the run of out_dir) and watch its folder.  config: fields
        of DesignConfig; synthetic: write synthetic crops and filter curves into the folder and design with them;
        on_filters: design the router on color filters (device_pixel("router_cf")), which needs a silicon photodiode.  A
        run that is refused writes nothing."""
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                raise ValueError(f"a design run is already running in {self.proc_dir}")
            if not str(out_dir).strip():
                raise ValueError("give an output folder")
            moves = config.get("lens_lr", 0) > 0
            if moves and (self.lens is None or not config.get("lens_variables")):
                raise ValueError("a lens learning rate above zero needs a lens (Optics) and at least one of curvatures, "
                                 "thicknesses, conic constants or aspheres")
            if on_filters and config.get("photodiode", "plane") == "plane":
                raise ValueError("a router on color filters is designed on silicon: choose a silicon photodiode")
            for name, f in (("design crops", config.get("design_crops")), ("filters", config.get("filters"))):
                if not synthetic and (not f or not Path(f).exists()):
                    raise ValueError(f"{name}: give an existing file or choose the synthetic scenes")
            out = Path(out_dir)
            cfg, _ = config_from(config)
            if (out / "config.json").exists() and config_from(json.loads((out / "config.json").read_text()))[1]:
                raise ValueError(f"{out} holds a run of another version of routercam: choose another output folder")
            if (out / "theta.npz").exists():                # a run to resume: of the same layers and grid
                with np.load(out / "theta.npz") as z:
                    shape = z["theta"].shape
                if shape != (len(cfg.layers_um), cfg.grid, cfg.grid):
                    raise ValueError(f"{out} holds a run of {shape[0]} layers on a pattern grid of {shape[-1]}: choose "
                                     "another output folder")
            out.mkdir(parents=True, exist_ok=True)
            d = dict(config)
            if synthetic:
                d["design_crops"] = str(scenes.write_synthetic(out / "synthetic_crops.npz", 6))
                d["filters"] = str(FL.write_synthetic(out / "synthetic_filters.csv"))
            if on_filters:
                px, _ = self.device_pixel("router_cf")
                names = ("cf_um", "cf_index", "other_losses", "grid_width_um", "grid_index", "gap_um", "spacer_um", "arc")
                d["pixel"] = {**{k: getattr(px, k) for k in names}, "filters": d.get("filters", "")}
            elif self.pixel.filters is None:                # the router pixel, at the distance to the photodiodes of Pixel
                d["spacer_um"] = self.pixel.spacer_um
            if self.lens is not None:                      # the lens of the project, as a file the run reads
                start = out / "lens_start.json"
                if not (moves and start.exists() and (out / "lens.json").exists()):   # a resumed run keeps its start
                    self.lens.to_json(start)
                d["focus_distance_mm"] = self.focus if math.isfinite(self.focus) else 0.0
                d.update(lens=str(out / "lens_start.json"), half_diagonal_mm=self.half)
            else:                                           # the ideal pupil of the project, on the sensor of the views
                d.update(lens="", focus_distance_mm=0.0, half_diagonal_mm=self.half)
            cfg, _ = config_from(d)
            (out / "gui_config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1))
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONIOENCODING="utf-8",
                       PYTHONUNBUFFERED="1", PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
            self.log = open(out / "run.log", "ab")
            self.proc = subprocess.Popen([sys.executable, "-m", "routercam.cli", "design", str(out / "gui_config.json"), str(out),
                                          "--init", str(init), "--device", device], stdout=self.log,
                                         stderr=subprocess.STDOUT, env=env)
            self.run_dir, self.proc_dir, self.opened, self.stopped = out, out, out, False
            self.configure(cfg)
            if (out / "config.json").exists():              # the settings of the run it resumes, until it writes these
                self.mtime["config.json"] = (out / "config.json").stat().st_mtime_ns
            if not (out / "theta.npz").exists():
                self.theta = np.full((len(cfg.layers_um), cfg.grid, cfg.grid), float(init), np.float32)
            self.refresh()

    def stop_run(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                self.stopped = True
                self.proc.terminate()
                self.proc.wait(timeout=20)
            if self.log is not None:
                self.log.close()
                self.log = None
