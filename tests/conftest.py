"""Small inputs shared by the tests: synthetic crops and filters (routercam.scenes, routercam.filters) and a two-layer stack at
one field point."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

torch.set_num_threads(1)

REF = Path(__file__).with_name("reference") / "production.json"
WL = np.array([420.0, 450.0, 470.0, 510.0, 540.0, 570.0, 600.0, 635.0, 670.0])
TOY = dict(cra=10.0, az=30.0, ds=0.2, orders=2, grid=32, layers=(0.25, 0.25), spacer=1.25, focus_above=0.5)


def toy_density(seed=5):
    """Two smooth layer densities [2, 32, 32] in [0, 1]."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(32)
    lp = np.exp(-(k[:, None] ** 2 + k[None, :] ** 2) / (2 * 0.12 ** 2))
    f = np.stack([np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((32, 32))) * lp)) for _ in range(2)])
    return np.clip(0.5 + 1.5 * f / f.std(), 0.0, 1.0).astype(np.float32)


def write_crops(path, n, seed):
    from routercam.scenes import write_synthetic
    return write_synthetic(path, n, seed)


def write_filters(path, scale=1.0):
    from routercam.filters import write_synthetic
    return write_synthetic(path, scale)


@pytest.fixture(scope="session")
def ref():
    return json.loads(REF.read_text())


@pytest.fixture(scope="session")
def toy():
    """Field of the two-layer stack: pupil grid, densities, amplitudes, unpatterned amplitudes and transfer model."""
    from routercam import constants, pupil, solver, transfer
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
