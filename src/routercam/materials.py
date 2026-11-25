"""Refractive indices of the stack materials, tabulated, linear in wavelength between the table points.

SiN after Luke et al., Opt. Lett. 40, 4823 (2015); SiO2 after Malitson, J. Opt. Soc. Am. 55, 1205 (1965); both lossless.
Crystalline silicon at 300 K, n and k, after Green, Sol. Energy Mater. Sol. Cells 92, 1305 (2008), as tabulated in the
refractiveindex.info database.  400 to 700 nm in steps of 10 nm; outside the table the end values are used.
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
    "Si": np.array([
        5.6130, 5.3300, 5.1190, 4.9490, 4.8120, 4.6910, 4.5870, 4.4970, 4.4190, 4.3500,
        4.2940, 4.2410, 4.1930, 4.1510, 4.1120, 4.0770, 4.0450, 4.0150, 3.9880, 3.9630,
        3.9400, 3.9180, 3.8980, 3.8790, 3.8610, 3.8440, 3.8280, 3.8130, 3.7980, 3.7840,
        3.7720]),
}
KAPPA = {
    "Si": np.array([
        2.9600e-01, 2.2700e-01, 1.7600e-01, 1.3800e-01, 1.0700e-01, 8.6302e-02, 7.1381e-02, 6.2086e-02, 5.5004e-02,
        4.9131e-02, 4.4165e-02, 3.9367e-02, 3.6415e-02, 3.3108e-02, 3.0295e-02, 2.7968e-02, 2.5758e-02, 2.4131e-02,
        2.2524e-02, 2.1081e-02, 1.9934e-02, 1.8446e-02, 1.7367e-02, 1.6444e-02, 1.5432e-02, 1.4431e-02, 1.3498e-02,
        1.2743e-02, 1.1905e-02, 1.1201e-02, 1.0528e-02]),
}


def _table(t, wavelength_um):
    x = 1000.0 * float(wavelength_um)
    if x <= TABLE_NM[0]:
        return float(t[0])
    if x >= TABLE_NM[-1]:
        return float(t[-1])
    k = int(np.searchsorted(TABLE_NM, x, side="right")) - 1
    f = (x - TABLE_NM[k]) / (TABLE_NM[k + 1] - TABLE_NM[k])
    return float(t[k] + f * (t[k + 1] - t[k]))


def index(material: str, wavelength_um: float) -> float:
    """Real refractive index of "SiN", "SiO2" or "Si" at a wavelength in um ("air" is 1)."""
    if material == "air":
        return 1.0
    return _table(INDEX[material], wavelength_um)


def complex_index(material: str, wavelength_um: float) -> complex:
    """n + i k (k > 0 absorbs, time dependence exp(-i w t))."""
    k = _table(KAPPA[material], wavelength_um) if material in KAPPA else 0.0
    return complex(index(material, wavelength_um), k)


def permittivity(material: str):
    """Relative permittivity as a function of the wavelength in um, as spectra_rcwa takes it."""
    return lambda wavelength_um: complex(complex_index(material, wavelength_um) ** 2)


def absorption_um(material: str, wavelength_um: float) -> float:
    """Intensity absorption coefficient 4 pi k / lambda in 1/um."""
    return 4.0 * np.pi * complex_index(material, wavelength_um).imag / float(wavelength_um)
