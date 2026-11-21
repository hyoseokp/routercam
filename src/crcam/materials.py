"""Refractive indices of the stack materials, tabulated and lossless, linear in wavelength between the table points.

SiN after Luke et al., Opt. Lett. 40, 4823 (2015); SiO2 after Malitson, J. Opt. Soc. Am. 55, 1205 (1965); 400 to 700 nm in
steps of 10 nm.
Outside the table the end values are used.
"""
from __future__ import annotations

import numpy as np

TABLE_NM = np.arange(400.0, 701.0, 10.0)
INDEX = {
    "SiN": np.array([
        2.1004, 2.0953, 2.0906, 2.0863, 2.0823, 2.0786, 2.0751, 2.0719, 2.0688, 2.0660, 2.0634, 2.0609, 2.0585, 2.0563,
        2.0543, 2.0523, 2.0504, 2.0487, 2.0470, 2.0454, 2.0439, 2.0425, 2.0411, 2.0398, 2.0386, 2.0374, 2.0362, 2.0351,
        2.0341, 2.0331, 2.0321]),
    "SiO2": np.array([
        1.4701, 1.4691, 1.4681, 1.4672, 1.4663, 1.4656, 1.4648, 1.4641, 1.4635, 1.4629, 1.4623, 1.4618, 1.4613, 1.4608,
        1.4603, 1.4599, 1.4595, 1.4591, 1.4587, 1.4584, 1.4580, 1.4577, 1.4574, 1.4571, 1.4568, 1.4565, 1.4563, 1.4560,
        1.4558, 1.4555, 1.4553]),
}


def index(material: str, wavelength_um: float) -> float:
    """Refractive index of "SiN" or "SiO2" at a wavelength in um ("air" is 1)."""
    if material == "air":
        return 1.0
    x = 1000.0 * float(wavelength_um)
    t = INDEX[material]
    if x <= TABLE_NM[0]:
        return float(t[0])
    if x >= TABLE_NM[-1]:
        return float(t[-1])
    k = int(np.searchsorted(TABLE_NM, x, side="right")) - 1
    f = (x - TABLE_NM[k]) / (TABLE_NM[k + 1] - TABLE_NM[k])
    return float(t[k] + f * (t[k + 1] - t[k]))


def permittivity(material: str):
    """Relative permittivity as a function of the wavelength in um, as spectra_rcwa takes it."""
    return lambda wavelength_um: complex(index(material, wavelength_um) ** 2)
