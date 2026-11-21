"""Small inputs shared by the tests: synthetic hyperspectral crops and a two-layer stack at one field point."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

torch.set_num_threads(1)

REF = Path(__file__).with_name("reference") / "production.json"
WL = np.array([420.0, 450.0, 470.0, 510.0, 540.0, 570.0, 600.0, 635.0, 670.0])
TOY = dict(cra=10.0, az=30.0, ds=0.2, orders=2, grid=32, layers=(0.25, 0.25), spacer=1.25, focus_above=0.5)


def synthetic_crops(n, seed=0, contrast=0.5):
    """n crops [n, 9, 128, 128] of photon radiance: a few smooth spectra mixed by smooth random log-normal maps (contrast
    0.5 gives a standard deviation of log luminance of about 0.3, as in the Harvard crops), and the white of
    each "scene" [n, 9]."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(128)
    kr = np.hypot(k[:, None], k[None, :])
    lp = 1.0 / (1.0 + (kr / 0.03) ** 2)
    cubes, whites = [], []
    for _ in range(n):
        peaks, widths = rng.uniform(420, 670, 3), rng.uniform(40, 120, 3)
        basis = np.stack([np.exp(-0.5 * ((WL - c) / w) ** 2) + 0.2 for c, w in zip(peaks, widths)])
        maps = np.stack([np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((128, 128))) * lp)) for _ in range(3)])
        maps = np.exp(contrast * maps / maps.std())
        cube = np.einsum("bw,byx->wyx", basis, maps) * WL[:, None, None]
        cubes.append(cube)
        whites.append(cube.mean((1, 2)) * rng.uniform(0.8, 1.2, 9))
    return np.array(cubes, np.float32), np.array(whites, np.float32)


def toy_density(seed=5):
    """Two smooth layer densities [2, 32, 32] in [0, 1]."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(32)
    lp = np.exp(-(k[:, None] ** 2 + k[None, :] ** 2) / (2 * 0.12 ** 2))
    f = np.stack([np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((32, 32))) * lp)) for _ in range(2)])
    return np.clip(0.5 + 1.5 * f / f.std(), 0.0, 1.0).astype(np.float32)


def write_crops(path, n, seed):
    cubes, white = synthetic_crops(n, seed)
    np.savez(path, cubes=cubes, white=white, names=np.array([f"s{i}" for i in range(n)]), kind=np.zeros(n, int), wl=WL)
    return path


def write_filters(path, scale=1.0):
    """A smooth set of R, G, B filter curves as CSV (peak green 0.765 x scale)."""
    r = 0.9 / (1 + np.exp(-(WL - 585) / 12))
    g = 0.765 * np.exp(-0.5 * ((WL - 535) / 40) ** 2)
    b = 0.85 * np.exp(-0.5 * ((WL - 455) / 30) ** 2)
    rows = "".join(f"{w:g},{scale * x:.6f},{scale * y:.6f},{scale * z:.6f}\n" for w, x, y, z in zip(WL, r, g, b))
    Path(path).write_text("wavelength_nm,R,G,B\n" + rows)
    return path


@pytest.fixture(scope="session")
def ref():
    return json.loads(REF.read_text())


@pytest.fixture(scope="session")
def toy():
    """Field of the two-layer stack: pupil grid, densities, amplitudes, unpatterned amplitudes and transfer model."""
    from crcam import constants, pupil, solver, transfer
    c = TOY
    sx, sy, iv, jv = pupil.pupil_grid(c["cra"], c["az"], c["ds"])
    sol = solver.StackSolver(sx, sy, c["layers"], grid=c["grid"], orders=c["orders"], spacer_um=c["spacer"], device="cpu")
    rho = torch.as_tensor(toy_density())
    amps = sol.amplitudes(rho).detach()
    empty = sol.empty_amplitudes()
    const = constants.load(1.0)
    dz = -(c["spacer"] + sum(c["layers"]) + c["focus_above"])
    tm = transfer.TransferModel(sx, sy, iv, jv, c["ds"], c["cra"], sol.wavelengths_nm, c["orders"], empty, dz, const["KX"],
                                const["KY"], c["spacer"])
    return dict(sx=sx, sy=sy, iv=iv, jv=jv, solver=sol, rho=rho, amps=amps, empty=empty, const=const, tm=tm, dz=dz)
