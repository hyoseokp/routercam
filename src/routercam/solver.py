"""Coupled-wave solution of the patterned stack for every plane wave of a pupil and every wavelength (spectra_rcwa).

Stack, top to bottom: air, the patterned layers (SiN in SiO2, density 1 = SiN), then SiO2 down to the photodiode plane at
spacer_um below the last layer and below it.  The solver returns, for each solve (wavelength-major, then plane wave), the
tangential field (Ex orders, Ey orders) at the bottom of the last layer for the two incident polarizations, [solve, 2N, 2],
with the incident field of unit amplitude.  Order (m, n) has index (m + M) (2M + 1) + (n + M).
"""
from __future__ import annotations

import dataclasses

import torch
from spectra_rcwa import Ray, RCWAForward, Stack

from .materials import permittivity
from .pupil import ray_angles

WAVELENGTHS_NM = (420.0, 450.0, 470.0, 510.0, 540.0, 570.0, 600.0, 635.0, 670.0)
RAYLEIGH_NUDGE = 1.0e-4             # relative frequency shift of every solve, off the Rayleigh points, as in the paper
RETRY_NUDGES = (0.0, 5.0e-4)        # the shifts for a solve that is not finite at that one


def _palette(materials, fwd):
    """Permittivities [wavelength, material] of materials given as numbers or functions of the wavelength in um."""
    table = [[complex(m(w / 1000.0) if callable(m) else m) for m in materials] for w in fwd.wavelengths_nm]
    return torch.tensor(table, dtype=fwd.cdt, device=fwd.device)


def _matrices(fwd, palette, labels):
    """Permittivity matrices of a layer given as a map of material labels: the value k of a sample selects palette[:, k]
    (absorbing: Im > 0).  spectra_rcwa takes them in place of a density."""
    return fwd.permittivity_matrices(palette[:, labels.round().long()])


class StackSolver:
    """Field below a stack of patterned layers at one field point.

    sx, sy: direction sines of the plane waves; layers_um: layer thicknesses, top first; period_um: period of the 2 x 2
    pixel unit; grid: samples of a layer pattern per period and axis; orders: Fourier orders per axis; chunks: number of
    batches the solves are split into (memory only, the result does not depend on it).

    below: fixed layers of other materials under the patterned layers, as (materials, layers) of routercam.stacks (label maps
    and thicknesses, top first), for example a spacer, color filters and an anti-reflection layer; eps_out: the medium under
    everything (default SiO2; silicon for the silicon photodiode models).  The field is then the one below these layers."""

    def __init__(self, sx, sy, layers_um, wavelengths_nm=WAVELENGTHS_NM, period_um=2.0, grid=128, orders=8, spacer_um=1.25,
                 device=None, dtype=torch.complex64, chunks=1, below=None, eps_out=None):
        self.layers_um = [float(d) for d in layers_um]
        self.stack = Stack(period_um=(period_um, period_um), thickness_um=sum(self.layers_um), density_shape=(grid, grid),
                           fourier_orders=(orders, orders), eps_design=permittivity("SiN"), eps_fill=permittivity("SiO2"),
                           eps_in=1.0, eps_out=eps_out or permittivity("SiO2"), detector_z_um=spacer_um,
                           rayleigh_nudge=RAYLEIGH_NUDGE)
        self.rays = [Ray(t, p, 1.0) for t, p in ray_angles(sx, sy)]
        self.wavelengths_nm = tuple(float(w) for w in wavelengths_nm)
        self.kw = dict(rays=self.rays, wavelengths_nm=self.wavelengths_nm, device=device, dtype=dtype)
        self.fwd = RCWAForward(stack=self.stack, **self.kw)
        self.device = self.fwd.device
        self.below = None
        if below:
            mats, lay = below
            self.palette = _palette(mats, self.fwd)
            self.below = [(lab if torch.is_tensor(lab) else torch.full((grid, grid), float(lab))).to(self.device, torch.float32)
                          for lab, _ in lay], [float(d) for _, d in lay]
        self.retry = {}
        n = len(self.fwd.solve_spec)
        self.n_solves = n
        self.bounds = [round(i * n / chunks) for i in range(chunks + 1)]

    def _blocks(self, solves):
        """The fixed layers below the patterned ones as stored layer blocks for these solves (no gradient)."""
        if not self.below:
            return []
        with torch.no_grad():
            return [self.fwd.layer_block(_matrices(self.fwd, self.palette, lab), d, solves=solves)
                    for lab, d in zip(*self.below)]

    def _field(self, densities, thicknesses, solves):
        fwd = self.fwd
        if self.below:
            out = fwd.stack_field(list(zip(densities, thicknesses)) + self._blocks(solves), solves=solves)
            if not bool(torch.isfinite(out.detach()).all()):
                raise RuntimeError("field not finite (an order may sit on a Rayleigh point)")
            return out
        out = fwd.stack_field(list(zip(densities, thicknesses)), solves=solves)
        bad = [k for k in range(out.shape[0]) if not bool(torch.isfinite(out[k]).all())]
        for nudge in RETRY_NUDGES:
            if not bad:
                break
            if nudge not in self.retry:
                st = dataclasses.replace(self.stack, rayleigh_nudge=nudge)
                self.retry[nudge] = RCWAForward(stack=st, **self.kw)
            redo = self.retry[nudge].stack_field(list(zip(densities, thicknesses)), solves=[solves[k] for k in bad])
            ok = [i for i in range(len(bad)) if bool(torch.isfinite(redo[i]).all())]
            if ok:
                rows = torch.as_tensor([bad[i] for i in ok], device=out.device)
                out = out.index_copy(0, rows, redo[torch.as_tensor(ok, device=out.device)])
            bad = [bad[i] for i in range(len(bad)) if i not in ok]
        if bad:
            raise RuntimeError(f"field not finite at every Rayleigh nudge for solves {[solves[k] for k in bad][:5]}")
        return out

    def amplitudes(self, densities, chunk=None):
        """Field below the stack [solve, 2N, 2] for densities [layers, grid, grid] (top first), all solves or one chunk."""
        if chunk is None:
            return torch.cat([self.amplitudes(densities, c) for c in range(len(self.bounds) - 1)])
        solves = list(range(self.bounds[chunk], self.bounds[chunk + 1]))
        return self._field(list(densities), self.layers_um, solves)

    def empty_amplitudes(self):
        """Field below the unpatterned stack (SiO2 over the whole height), [solve, 2N, 2]; it gives the phase of the lens."""
        z = torch.zeros(self.stack.density_shape, device=self.device)
        with torch.no_grad():
            return torch.cat([self._field([z], [sum(self.layers_um)], list(range(a, b)))
                              for a, b in zip(self.bounds, self.bounds[1:])])

    def value_and_grad(self, densities, objective):
        """objective(amplitudes) and its gradient with respect to densities [layers, grid, grid].

        The value and d objective / d amplitudes come from one pass without a graph; the gradient then goes through one chunk
        of solves at a time, so the memory holds the factors of one chunk only."""
        with torch.no_grad():
            amps = self.amplitudes(densities)
        a = amps.detach().requires_grad_(True)
        value = objective(a)
        value.backward()
        ga = a.grad.detach()
        rho = densities.detach().requires_grad_(True)
        for c in range(len(self.bounds) - 1):
            e = self.amplitudes(rho, c)
            torch.autograd.backward(e, grad_tensors=ga[self.bounds[c]:self.bounds[c + 1]])
            del e
        return float(value), rho.grad.detach(), amps


class MaterialStackSolver:
    """Field below a stack whose layers are maps of material labels, at one field point, for evaluation (no gradient).

    materials: permittivities (numbers or functions of the wavelength in um) indexed by the labels; eps_out: the medium below
    the stack (for example silicon); the superstrate is air.  Layers are given top first as (label map [grid, grid] or one
    label for a uniform layer, thickness in um).  The field is that of StackSolver, in the medium below."""

    def __init__(self, sx, sy, materials, eps_out, wavelengths_nm=WAVELENGTHS_NM, period_um=2.0, grid=128, orders=8, device=None,
                 dtype=torch.complex64, chunks=1):
        eps = [m if callable(m) else (lambda w, m=m: m) for m in materials]
        mag = [abs(complex(e(0.55))) for e in eps]
        self.stack = Stack(period_um=(period_um, period_um), thickness_um=1.0, density_shape=(grid, grid),
                           fourier_orders=(orders, orders), eps_design=eps[mag.index(max(mag))],
                           eps_fill=eps[mag.index(min(mag))], eps_in=1.0, eps_out=eps_out, detector_z_um=0.0,
                           rayleigh_nudge=RAYLEIGH_NUDGE)
        self.rays = [Ray(t, p, 1.0) for t, p in ray_angles(sx, sy)]
        self.wavelengths_nm = tuple(float(w) for w in wavelengths_nm)
        self.kw = dict(rays=self.rays, wavelengths_nm=self.wavelengths_nm, device=device, dtype=dtype)
        self.fwd = RCWAForward(stack=self.stack, **self.kw)
        self.device = self.fwd.device
        self.palette = _palette(eps, self.fwd)
        self.grid = grid
        self.retry = {}
        n = len(self.fwd.solve_spec)
        self.n_solves = n
        self.bounds = [round(i * n / chunks) for i in range(chunks + 1)]

    def _layers(self, layers):
        out = []
        for lab, d in layers:
            if not torch.is_tensor(lab):
                lab = torch.full((self.grid, self.grid), float(lab), device=self.device)
            out.append((_matrices(self.fwd, self.palette, lab.to(self.device, torch.float32)), float(d)))
        return out

    def field(self, layers, chunk=None):
        """Field below the stack [solve, 2N, 2] for all solves or one chunk."""
        if chunk is None:
            return torch.cat([self.field(layers, c) for c in range(len(self.bounds) - 1)])
        solves = list(range(self.bounds[chunk], self.bounds[chunk + 1]))
        lay = self._layers(layers)
        with torch.no_grad():
            out = self.fwd.stack_field(lay, solves=solves)
            bad = [k for k in range(out.shape[0]) if not bool(torch.isfinite(out[k]).all())]
            for nudge in RETRY_NUDGES:
                if not bad:
                    break
                if nudge not in self.retry:
                    self.retry[nudge] = RCWAForward(stack=dataclasses.replace(self.stack, rayleigh_nudge=nudge), **self.kw)
                redo = self.retry[nudge].stack_field(lay, solves=[solves[k] for k in bad])
                ok = [i for i in range(len(bad)) if bool(torch.isfinite(redo[i]).all())]
                if ok:
                    rows = torch.as_tensor([bad[i] for i in ok], device=out.device)
                    out = out.index_copy(0, rows, redo[torch.as_tensor(ok, device=out.device)])
                bad = [bad[i] for i in range(len(bad)) if i not in ok]
        if bad:
            raise RuntimeError(f"field not finite at every Rayleigh nudge for solves {[solves[k] for k in bad][:5]}")
        return out

    def field_and_surface(self, layers, probe, chunk=None):
        """Field below the stack [solve, 2N, 2], the tangential E and H orders at the bottom of layer `probe` (index into
        layers; a thin layer, e.g. the anti-reflection layer, so that the plane below it is the silicon surface) and the
        incident flux [solve, 2] in the same units (H as k / k0 x E).  It reads the planes from the stack state of
        spectra_rcwa (adjoint.solve_stack), which the public stack_field does not return."""
        if chunk is None:
            parts = [self.field_and_surface(layers, probe, c) for c in range(len(self.bounds) - 1)]
            return tuple(torch.cat([p[k] for p in parts]) for k in range(4))
        from spectra_rcwa import adjoint
        from spectra_rcwa.geometry import BDD
        solves = list(range(self.bounds[chunk], self.bounds[chunk + 1]))
        lay, fwd = self._layers(layers), self.fwd
        with torch.no_grad():
            fwd._prepare()
            e_all, einv_all = fwd._rows([m for m, _ in lay])
            items = [(fwd._solves(slot, solves), d) for slot, (_, d) in enumerate(lay)]
            out, top, state = adjoint.solve_stack(fwd, e_all, einv_all, items)
            segs = state.segs
            if not isinstance(segs[probe], adjoint._Recursion):
                raise ValueError("the probe layer must be a thin layer")
            e = top if state.top_inv is None else state.first      # below the first step of a thin layer on top
            for seg in segs[:probe + 1]:                           # down to the probe layer, as solve_stack goes
                if isinstance(seg, adjoint._Block):
                    if seg.x_top is not None:
                        a = seg.a_top
                    elif not seg.linked:
                        a = adjoint._mul(seg.inv_top, e)
                    a = adjoint._mul(seg.tx, a)                    # the wave going down below the block
                    e = seg.below(a)
                else:
                    for d in seg.ds:
                        e = d @ e
            y = segs[probe].ys[-1]                                 # admittance of everything below the probe layer
            h = y.left(e) if isinstance(y, BDD) else y @ e
            g, n = items[0][0], fwd.n_orders
            hin = g.vi.left(g.e_in)
            inc = (g.e_in[:, :n] * hin[:, n:].conj() - g.e_in[:, n:] * hin[:, :n].conj()).real.sum(1)
        if not bool(torch.isfinite(out).all() and torch.isfinite(e).all() and torch.isfinite(h).all()):
            raise RuntimeError("field not finite (an order may sit on a Rayleigh point)")
        return out, e, h, inc
