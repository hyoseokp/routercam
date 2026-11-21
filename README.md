# color-router-camera

![A lens pupil focused near the corner of a 4:3 sensor, and a magnified unit cell of the router with its layers shifted toward the optical axis](docs/hero.png)

![What the package computes: the camera at one field point, the steps from fields to the exposure gain, and the design loop](docs/model.png)

A camera model for color routers and the design loop that uses it. A color router is a stack of patterned SiN layers in
SiO2 above the photodiodes of an image sensor; it sorts light by wavelength into the four photodiodes of a 2 x 2 Bayer
unit instead of absorbing it in color filters. This package computes what such a sensor delivers behind a real lens and
how it compares with a Bayer color-filter array (CFA) on the same photodiodes:

1. the lens pupil at a field point of the sensor as a set of plane waves (an off-axis plane stop, f/1.67, chief-ray angle
   up to 25 degrees at the corner of a 4:3 sensor);
2. the coupled-wave (RCWA) solution of the periodic stack for every plane wave, wavelength and polarization, with
   [spectra-rcwa](https://github.com/hyoseokp/spectra-rcwa);
3. the transfer function of each photodiode over spatial frequency and wavelength, including the aliases of the unit
   lattice, with the plane waves of one scene point added coherently with the phase of the focused lens;
4. the mean charge of each photodiode for hyperspectral scenes, shot and read noise, and a linear minimum-mean-square-error
   decoder to a CIE XYZ image with one output pixel per photodiode;
5. the CIEDE2000 color difference of the decoded image against the image of the lens, its expectation over the noise, and
   the exposure gain over the CFA read on the CFA's curve of color difference against exposure;
6. the layer shift: at a field point every layer is moved toward the optical axis by its own distance a_j tan(theta_0);
7. the design loop, which optimizes the layer patterns and the shift coefficients a_j together for that gain.

## Install

Python 3.10 or newer, NumPy 2, PyTorch 2.6 or newer (2.8 or newer for the complex64 CUDA kernels of spectra-rcwa).
spectra-rcwa is installed from its repository first:

```bash
pip install "spectra-rcwa @ git+https://github.com/hyoseokp/spectra-rcwa@v1.1.0"
pip install -e ".[test]"
```

A design step and the standard test need a GPU (one design step of the 16-layer router solves the stack 702 to 810 times,
one standard test 7065 times). The tests run on a CPU in under a minute.

## Data

The scenes and the filter curves are third-party data and are not included.

* **Harvard hyperspectral database** (A. Chakrabarti and T. Zickler, CVPR 2011), folders `CZ_hsdb` (50 daylight scenes)
  and `CZ_hsdbi` (27 indoor scenes). Cut the crops of the design and of the test with

  ```python
  from crcam.scenes import prepare_harvard
  prepare_harvard("path/to/CZ_hsdb", "path/to/CZ_hsdbi", "data")   # data/design_crops.npz, data/test_crops.npz
  ```

  Three 128 x 128 crops per scene at the nine wavelengths; 51 design scenes (153 crops) and 25 test scenes (75 crops,
  16 daylight and 9 indoor). The division of the scenes is fixed in `crcam.scenes`.
* **CAVE database** (F. Yasuma et al., IEEE TIP 2010), optional, for a second set of test scenes:
  `crcam.scenes.prepare_cave(root, "data/cave_crops.npz")` (needs Pillow).
* **Filters of the CFA**: a CSV file with the header `wavelength_nm,R,G,B` that holds the transmission of the R, G and B
  pixels of the CFA, the factor of all losses other than the photodiode included (`crcam.filters` describes how the
  curves of the paper were derived). The CFA inside the design objective and the CFA of the test can be different files.
* **Scene prior**: the power-law exponent, contrast and spectral correlation of the decoder prior, measured on the
  daylight scenes of the Harvard database, are included (`src/crcam/prior_harvard.json`); `python -m crcam.prior path/to/CZ_hsdb
  prior.json` measures them again.

## Run

Design (one GPU). `design.json` holds fields of `crcam.design.DesignConfig`; the defaults are the 16-layer router of 4 um on
1 um pixels:

```json
{"layers_um": [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
 "steps": 60, "design_crops": "data/design_crops.npz", "filters": "data/cfa_objective.csv"}
```

```bash
crcam design design.json runs/r16 --init start.npz     # start.npz: theta [16, 128, 128] (and a, beta); or --init 0.5
```

The run writes `history.json`, `theta.npz` (it resumes from there), `best_theta.npz` and `best_binary.npz`.

Test of the thresholded design at the five rings of the standard test, the CFA curve at 29 exposures, and the gains:

```bash
crcam evaluate runs/r16/best_binary.npz runs/r16/test.json --crops data/test_crops.npz --filters data/cfa.csv
crcam evaluate runs/r16/best_binary.npz cfa_curve.json --crops data/test_crops.npz --filters data/cfa.csv --ladder --cfa-only
crcam gain runs/r16/test.json cfa_curve.json
```

`--map` tests the 71 field points of the sensor map instead of the rings, `--on-filters` adds the router behind the CFA
filters. The same steps from Python:

```python
import numpy as np
from crcam import gain
from crcam.evaluate import evaluate

z = np.load("runs/r16/best_binary.npz")
test = evaluate(z["mask"], z["a"], [0.25] * 16, "data/test_crops.npz", "data/cfa.csv")
curve = evaluate(z["mask"], z["a"], [0.25] * 16, "data/test_crops.npz", "data/cfa.csv",
                 exposures=gain.CFA_EXPOSURES, cfa_only=True)
print(gain.summarize(test, curve)["gain"])
```

## Model

| Part | Module | What it computes |
|---|---|---|
| Materials | `materials` | tabulated, lossless indices of SiN and SiO2, 400 to 700 nm |
| Pupil | `pupil` | plane waves on a square grid of direction sines inside the pupil of an off-axis stop (extent compressed by cos^3 theta_c along the tilt and cos theta_c across it), weights proportional to 1/cos theta_n times cos^4 theta_c; design and test field points |
| Stack | `solver` | field below the stack for every plane wave, wavelength and both polarizations (spectra-rcwa, 17 x 17 orders by default) |
| Transfer functions | `transfer` | H_b(f, lambda) of each photodiode from the overlaps of the fields of all pairs of plane waves inside its pixel square, with the lens phase of the unpatterned stack; the CFA from the unpatterned stack with the lens focused on the photodiode plane |
| Constants | `constants` | the nine wavelengths, CIE 1931 color matching, quantum efficiency 0.9 [1 - exp(-alpha_Si 3 um)], lens OTF, frequency lattice of a field, prior |
| Decoder and score | `decoder` | charges, shot and read noise (1.5 electrons), linear MMSE decoder with the power-law prior, CIEDE2000; expectation over the noise at fixed cubature points |
| Objective | `objective` | J = mean over the six exposures of d - k0 d0 ln(1 + exp(-d / d0)) with d = 20 log10(dE_CFA / dE) in dB, k0 = 3, d0 = 0.25 dB |
| Patterns | `pattern` | Gaussian (20 nm) or conic density filter, mirror symmetry of the Bayer unit, tanh projection, layer shift, length-scale penalty |
| Design | `design` | Adam on densities and shift coefficients, beta raised when the objective stops rising, two field points per step |
| Test | `evaluate` | thresholded pattern, shift rounded to the grid, five rings or the sensor map, router and CFA |
| Gain | `gain` | exposure gain by linear interpolation of log(phi) against dE on the CFA curve, ring weights, sensor-map curves |

## Conventions

* Lengths in um, wavelengths in nm, angles of field points in degrees. Exposure in photons per 2 x 2 unit cell at the
  center of the sensor; a field point at chief-ray angle theta_c receives cos^4 theta_c of it. Charges in electrons.
* The stack, top to bottom: air, layer 1, ..., layer L, the SiO2 spacer, the photodiode plane, SiO2 below. Thicknesses
  and patterns are listed top first. Density 1 is SiN, 0 is SiO2.
* A pattern is N x N samples over the unit cell; index i runs along x at x = i period / N. The sites are R (x and y below
  half the period), G2 (x above, y below), G1 (x below, y above) and B; arrays over sites follow this order.
* Layer shift: at a field point with chief-ray angle theta_c and azimuth psi, layer j is moved in the plane by
  -a_j tan(theta_0) (cos psi, sin psi) with sin theta_0 = sin theta_c / 1.46, toward the optical axis for a_j > 0. A new
  stack starts with a_j at the height of the center of layer j above the photodiode plane. The design moves the layers
  continuously (shift theorem); the test rounds the shift to the grid. The design keeps 0 <= a_j <= a_max (5 um by default).
* The lens is focused 0.5 um above the top of the stack for the router and on the photodiode plane for the CFA. Each CFA
  pixel takes the light that falls on its pixel square in the unpatterned stack, normalized to unit total over the four
  pixels, times cos^4 theta_c and the transmission of its filter.
* Scenes are photon radiance (spectral radiance times wavelength) at nine wavelengths, 420 to 670 nm. The XYZ image is the
  CIE 1931 color matching functions (the multi-lobe fit of Wyman, Sloan and Shirley, JCGT 2013) applied to these photon
  numbers; the white of CIELAB is the mean color of the crop scaled to its 99th-percentile luminance.
* The design keeps each color band on its Bayer site with a penalty that is zero for a design in Bayer order
  (`bayer_weight`); without it the objective does not care which photodiode receives which band.

## Tests

```bash
pytest
```

The tests need no data (the scenes are synthetic). They compare the package with reference values computed by the code
that produced the results of the paper, on small cases (two layers, few plane waves and orders), and check the pieces separately: pupil sampling, transfer functions,
decoder and score, objective and its gradient, pattern operations and the exposure gain. On some Windows builds of PyTorch
the batched complex inverse on the CPU fails with more than one intra-op thread; the tests use one thread.

## License

MIT, see `LICENSE`.
