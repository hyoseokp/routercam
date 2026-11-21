"""Coupled-wave solution of the patterned stack for every plane wave of a pupil and every wavelength (spectra_rcwa).

Stack, top to bottom: air, the patterned layers (SiN in SiO2, density 1 = SiN), then SiO2 down to the photodiode plane at
spacer_um below the last layer and below it.  The solver returns, for each solve (wavelength-major, then plane wave), the
tangential field (Ex orders, Ey orders) at the bottom of the last layer for the two incident polarizations, [solve, 2N, 2],
with the incident field of unit amplitude.  Order (m, n) has index (m + M) (2M + 1) + (n + M).
"""
from __future__ import annotations

import dataclasses

import torch
from spectra_rcwa import ColorRouterForward, Ray, Stack

from .materials import permittivity
from .pupil import ray_angles

WAVELENGTHS_NM = (420.0, 450.0, 470.0, 510.0, 540.0, 570.0, 600.0, 635.0, 670.0)
RETRY_NUDGES = (0.0, 5.0e-4)        # relative frequency shifts for a solve that is not finite at the default 1e-4


class StackSolver:
    """Field below a stack of patterned layers at one field point.

    sx, sy: direction sines of the plane waves; layers_um: layer thicknesses, top first; period_um: period of the 2 x 2
    pixel unit; grid: samples of a layer pattern per period and axis; orders: Fourier orders per axis; chunks: number of
    batches the solves are split into (memory only, the result does not depend on it)."""

    def __init__(self, sx, sy, layers_um, wavelengths_nm=WAVELENGTHS_NM, period_um=2.0, grid=128, orders=8, spacer_um=1.25,
                 device=None, dtype=torch.complex64, chunks=1):
        self.layers_um = [float(d) for d in layers_um]
        self.stack = Stack(period_um=(period_um, period_um), thickness_um=sum(self.layers_um), density_shape=(grid, grid),
                           fourier_orders=(orders, orders), eps_design=permittivity("SiN"), eps_fill=permittivity("SiO2"),
                           eps_in=1.0, eps_out=permittivity("SiO2"), detector_z_um=spacer_um)
        self.rays = [Ray(t, p, 1.0) for t, p in ray_angles(sx, sy)]
        self.wavelengths_nm = tuple(float(w) for w in wavelengths_nm)
        self.kw = dict(rays=self.rays, wavelengths_nm=self.wavelengths_nm, device=device, dtype=dtype)
        self.fwd = ColorRouterForward(stack=self.stack, **self.kw)
        self.device = self.fwd.device
        self.retry = {}
        n = len(self.fwd.solve_spec)
        self.n_solves = n
        self.bounds = [round(i * n / chunks) for i in range(chunks + 1)]

    def _field(self, densities, thicknesses, solves):
        fwd = self.fwd
        out = fwd.stack_field(list(zip(densities, thicknesses)), solves=solves)
        bad = [k for k in range(out.shape[0]) if not bool(torch.isfinite(out[k]).all())]
        for nudge in RETRY_NUDGES:
            if not bad:
                break
            if nudge not in self.retry:
                st = dataclasses.replace(self.stack, rayleigh_nudge=nudge)
                self.retry[nudge] = ColorRouterForward(stack=st, **self.kw)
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
