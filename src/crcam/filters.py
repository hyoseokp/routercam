"""Color filters of the CFA reference sensor.

The filter file is a plain CSV with the header wavelength_nm,R,G,B and one row per wavelength (lines that start
with # are skipped).  It holds the transmission that the CFA pixel actually has: the light that reaches the
photodiode under the filter divided by the light that reaches it without one.  The code applies no further
factor, so any loss besides the dye (the factor 0.85 of the paper) must be inside the file.

The curves of the paper are third-party data and are not distributed; prepare the CSV yourself.  They were
derived from the normalized quantum efficiency published for a commercial 0.64 um sensor (Refs. in the paper):
the curves of the conventional pixels were digitized on a 2 nm grid, divided by the quantum efficiency of the
photodiode model (crcam.constants.quantum_efficiency), smoothed by a Savitzky-Golay filter (11 points over
22 nm, order 2), clipped to [0, 1] and scaled together so that the largest green value is 0.765 (0.85 x 0.9).
The paper used these curves at the nine wavelengths rounded to four decimals; a CSV with those nine rows
reproduces them exactly.  The objective of the 1 um designs used another set, the filters of a phone camera
from a public database of camera spectral sensitivities (Ref. in the paper), with green peak 0.9 before the
same factor 0.85; in this convention that file also holds 0.85 x its curves.
"""
import csv

import numpy as np

from .constants import WL


def load_filters(path):
    """Transmissions [3, 9] (rows R, G, B) at the wavelengths WL (nm), linearly interpolated from the CSV."""
    with open(path, newline="", encoding="utf8") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    rows = list(csv.DictReader(lines, skipinitialspace=True))
    wl = np.array([float(r["wavelength_nm"]) for r in rows])
    order = np.argsort(wl)
    wl = wl[order]
    if wl[0] > WL[0] or wl[-1] < WL[-1]:
        raise ValueError(f"{path}: the filters must cover {WL[0]:g}-{WL[-1]:g} nm")
    return np.array([np.interp(WL, wl, np.array([float(r[c]) for r in rows])[order]) for c in "RGB"])
