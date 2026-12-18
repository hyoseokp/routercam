<p align="center"><img src="docs/logo.png" width="420" alt="RouterCam"></p>

<p align="center">
  A camera model, a design loop and a graphical interface for multilayer color routers on image sensors.
</p>

<p align="center">
  <a href="#graphical-interface">Interface</a> &nbsp;|&nbsp;
  <a href="#install">Install</a> &nbsp;|&nbsp;
  <a href="#what-it-computes">What it computes</a> &nbsp;|&nbsp;
  <a href="#design-and-test">Design and test</a> &nbsp;|&nbsp;
  <a href="#beyond-the-model-of-the-paper">Beyond the paper</a>
</p>

![The interface of RouterCam: the selected sensor point moves from the center of the sensor toward a corner and the layers of the router follow the chief ray, the stack is solved there, the tabs show the pupil, the spectral response, the light on the photodiodes and the layers, and the stack is exploded and cut](docs/tour.gif)

A color router is a stack of patterned SiN layers in SiO2 above the photodiodes of an image sensor; it sorts light by
wavelength into the four photodiodes of a 2 x 2 Bayer unit instead of absorbing it in color filters. RouterCam computes
what such a sensor delivers behind a real lens, compares it with a Bayer color-filter array (CFA) on the same
photodiodes, designs the layers for that comparison, and shows every step in the browser.

| | |
|---|---|
| **Camera model** | the pupil of the lens at any sensor point as plane waves, the coupled-wave solution of the stack with [spectra-rcwa](https://github.com/hyoseokp/spectra-rcwa), the transfer functions of the photodiodes, noise, a linear decoder and the CIEDE2000 color difference |
| **Design loop** | layer patterns and layer shifts optimized together for the exposure gain over the CFA, with the gradient of the score through the whole model |
| **Pixel and sensor** | microlenses, dye filters with a grid, an anti-reflection layer and silicon with trenches as layers of the same stack; sensor noise, processing and the image metrics of sensor reports |
| **Lens** | sequential ray tracing of a prescription: pupil, chief ray and wavefront error at every field point |
| **Interface** | the lens and the sensor, the pixel at any sensor point, the pupil with the solution, and a design run while it runs |

## Graphical interface

```bash
routercam gui runs/r16                                      # a design run, also while it is running
routercam gui runs/r16/best_binary.npz --layers 0.25x16     # a design file
routercam gui --lens triplet                                # an empty stack behind the example triplet of routercam.lens
routercam gui runs/r17 --port 8766                          # a second run beside the first, on another port
```

`routercam gui` serves a page on http://127.0.0.1:8765 (this machine only) and opens it in the browser.

![RouterCam with a 16-layer router: the lens and the sensor, the pixel at the selected sensor point with its layers moved toward the optical axis, the plane waves of the pupil colored by the photodiode that receives them, the light on the photodiode plane and the spectral response](docs/gui.png)

* **Lens and sensor, in mm.** The elements of a lens prescription with its stop, or the stop of the ideal pupil, the
  sensor with the field points of the design, and the rays to a sensor point at the selected wavelength. A click on the
  sensor selects the point.
* **Focus.** The slider of the lens view focuses the lens on an object plane, from infinity to 83 mm: the whole lens
  moves along the axis as in a phone camera, the rays come from the object point, and the chief ray, the pupil and the
  weights of the plane waves at the sensor point follow, while the layers of the router keep the shift of the focus
  they were laid out for. The properties list the sizes of the lens and its sensor against the ranges of phone cameras.
* **Pixel at that point, in um.** Every layer of the stack as a solid: the router layers with their shift at this point,
  microlenses, filters with their grid, the anti-reflection layer, silicon and trenches. The stack can be exploded, cut
  by a section plane and repeated over 3 x 3 unit cells. The plane waves of the pupil are drawn as rays, refracted at
  the top of the stack down to the photodiode plane; continued in SiO2, they meet at the focus of the lens. The rays
  give the directions of the plane waves, not the width of the light: in the solve every plane wave lights the whole
  unit cell. The beam shown is the one whose chief ray ends at the center of the unit, and the dashed line is that
  refracted chief ray, along which the layers are moved. Three pixel types are shown and solved alike: the router
  pixel, the color-filter pixel, and the router on color filters (the filters and grid of the color-filter pixel on
  the photodiodes under the router). **Pixel** sets the architecture and the photodiode model.
* **Pupil and solution.** The pupil in direction-sine space, one cell per plane wave, colored by weight, by wavefront
  error (a lens) or, after **Solve**, by the photodiode that receives the plane wave. Solve runs the coupled-wave
  solver for the thresholded pattern at the selected point, as the test does, with the orders and the pupil grid of the
  ribbon. It gives the light on the photodiode plane at the nine wavelengths, for the whole pupil or for one plane wave,
  and the spectral response of the four photodiodes, drawn together for the pixel types that were solved at the point.
* **Design run.** **Start** runs `routercam design` in a process of its own, or resumes the run of a folder, and the
  page follows the folder: objective, gain by exposure, shift coefficients and beta against the step, the layer patterns
  and the 3D stack as they change, and with "after each step" the solution as well. A run that was started elsewhere,
  for example on a GPU node, is followed in the same way when its folder is opened. The dialog designs the router pixel
  or the router on color filters (on silicon), and "Small demo" fills in a four-layer design on synthetic scenes that
  takes 10 to 20 seconds per step on one CPU thread. With a lens learning rate above zero the run changes the lens of
  the project together with the router, and the page follows the lens as well: its elements, rays and pupil, the lens at
  the start of the run as a dashed outline, every surface beside its value at the start, and the change of the focal
  length and the f-number against the step. For a run that moves the lens focus above the router or the gap under it,
  the page plots those heights against the step. A run started from the page stops with the server, and Start in the
  same folder resumes it.

<table>
<tr>
<td width="50%" valign="top"><a href="docs/gui_plane.png"><img src="docs/gui_plane.png" alt="The stack with its layers apart and the photodiode plane tab"></a><br>
<sub><b>Layers and light.</b> The stack exploded, and the light on the photodiode plane at the nine wavelengths.</sub></td>
<td width="50%" valign="top"><a href="docs/gui_devices.png"><img src="docs/gui_devices.png" alt="A color-filter pixel cut by the section plane and the spectral response tab"></a><br>
<sub><b>Three pixel types.</b> The color-filter pixel in section, and the spectral responses of the router pixel, the
color-filter pixel and the router on color filters at one sensor point.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="docs/gui_lens.png"><img src="docs/gui_lens.png" alt="The example triplet with rays to an off-axis point"></a><br>
<sub><b>A real lens.</b> The example triplet traced to an off-axis point, with the pupil colored by wavefront error.</sub></td>
<td width="50%" valign="top"><a href="docs/gui_run.png"><img src="docs/gui_run.png" alt="The design run tab"></a><br>
<sub><b>A design run.</b> Objective, gain by exposure, shift coefficients and beta against the step, followed from the
folder of the run.</sub></td>
</tr>
</table>

<table>
<tr>
<td width="33%" align="center"><img src="docs/pixel_turn.gif" alt="The 16-layer router pixel turning about its axis"><br>
<sub>Router pixel</sub></td>
<td width="33%" align="center"><img src="docs/pixel_router_cf.png" alt="Router above color filters, cut by the section plane"><br>
<sub>Router on color filters, in section</sub></td>
<td width="33%" align="center"><img src="docs/pixel_cfa.png" alt="Microlenses, color filters and grid of a color-filter pixel, cut by the section plane"><br>
<sub>Color-filter pixel, in section</sub></td>
</tr>
</table>

The 3D views use three.js, which the page loads from a CDN, so the browser needs network access the first time. Solve
runs on the CPU with up to four threads unless `--threads` says otherwise, or on the GPU, which the compute menu of the
ribbon offers when the CUDA kernels of spectra-rcwa can be compiled (torch 2.8 or newer).

## Install

Python 3.10 or newer, NumPy 2, PyTorch 2.6 or newer (2.8 or newer for the complex64 CUDA kernels of spectra-rcwa).
spectra-rcwa 1.7.4 or a later 1.7 release is installed with the package:

```bash
git clone https://github.com/hyoseokp/routercam
cd routercam
pip install -e ".[test]"
```

A design step and the standard test need a GPU (one design step of the 16-layer router solves the stack 702 to 810
times, one standard test 7065 times). The tests run on one CPU thread in 15 to 30 minutes.
`chunks` splits the solves of one field point into batches, so that fewer are in memory at once: a field of
`design.json` for a design run and `--chunks` for `routercam evaluate`. On a GPU with 12 GB the standard test of the
16-layer router runs with `--chunks 64` (10 GB, about half an hour).

### A first look without data

```bash
routercam gui --lens triplet
```

**Start** in the ribbon opens the dialog of a design run. "Small demo" fills it in with a four-layer design on synthetic
scenes that takes 10 to 20 seconds per step on one CPU thread, and the run needs an output folder, for example
`runs/demo`. Started from the dialog, the run is followed by the page: the objective, the layer patterns and the 3D
stack as they change.

## What it computes

![A lens pupil focused near the corner of a 4:3 sensor, and a magnified unit cell of the router with its layers shifted toward the optical axis](docs/hero.png)

The steps from the lens to the exposure gain over the CFA, and the design loop on top of them:

1. the lens pupil at a field point of the sensor as a set of plane waves (an off-axis plane stop, f/1.67, chief-ray
   angle up to 25 degrees at the corner of a 4:3 sensor);
2. the coupled-wave (RCWA) solution of the periodic stack for every plane wave, wavelength and polarization, with
   [spectra-rcwa](https://github.com/hyoseokp/spectra-rcwa);
3. the transfer function of each photodiode over spatial frequency and wavelength, including the aliases of the unit
   lattice, with the plane waves of one scene point added coherently with the phase of the focused lens;
4. the mean charge of each photodiode for hyperspectral scenes, shot and read noise, and a linear
   minimum-mean-square-error decoder to a CIE XYZ image with one output pixel per photodiode;
5. the CIEDE2000 color difference of the decoded image against the image of the lens, its expectation over the noise,
   and the exposure gain over the CFA read on the CFA's curve of color difference against exposure;
6. the layer shift: at a field point every layer is moved toward the optical axis by its own distance a_j tan(theta_0);
7. the design loop, which optimizes the layer patterns and the shift coefficients a_j together for that gain.

![What the package computes: the camera at one field point, the steps from fields to the exposure gain, and the design loop](docs/model.png)

## Data

The scenes and the filter curves are third-party data and are not included.

* **Harvard hyperspectral database** (A. Chakrabarti and T. Zickler, CVPR 2011), folders `CZ_hsdb` (50 daylight scenes)
  and `CZ_hsdbi` (27 indoor scenes). Cut the crops of the design and of the test with

  ```python
  from routercam.scenes import prepare_harvard
  prepare_harvard("path/to/CZ_hsdb", "path/to/CZ_hsdbi", "data")   # data/design_crops.npz, data/test_crops.npz
  ```

  Three 128 x 128 crops per scene at the nine wavelengths; 51 design scenes (153 crops) and 25 test scenes (75 crops,
  16 daylight and 9 indoor). The division of the scenes is fixed in `routercam.scenes`.
* **CAVE database** (F. Yasuma et al., IEEE TIP 2010), optional, for a second set of test scenes:
  `routercam.scenes.prepare_cave(root, "data/cave_crops.npz")` (needs Pillow).
* **Filters of the CFA**: a CSV file with the header `wavelength_nm,R,G,B` that holds the transmission of the R, G and B
  pixels of the CFA, the factor of all losses other than the photodiode included (`routercam.filters` describes how the
  curves of the paper were derived). The CFA inside the design objective and the CFA of the test can be different files.
* **Scene prior**: the power-law exponent, contrast and spectral correlation of the decoder prior, measured on the
  daylight scenes of the Harvard database, are included (`src/routercam/prior_harvard.json`); `python -m routercam.prior
  path/to/CZ_hsdb prior.json` measures them again.

## Design and test

Design (one GPU). `design.json` holds fields of `routercam.design.DesignConfig`; the defaults are the 16-layer router of
4 um on 1 um pixels:

```json
{"layers_um": [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
 "steps": 60, "design_crops": "data/design_crops.npz", "filters": "data/cfa_objective.csv"}
```

```bash
routercam design design.json runs/r16 --init start.npz     # start.npz: theta [16, 128, 128] (and a, beta); or --init 0.5
```

The run writes `history.json`, `theta.npz` (it resumes from there), `best_theta.npz` and `best_binary.npz`.

Test of the thresholded design at the five rings of the standard test, the CFA curve at 29 exposures, and the gains:

```bash
routercam evaluate runs/r16/best_binary.npz runs/r16/test.json --crops data/test_crops.npz --filters data/cfa.csv
routercam evaluate runs/r16/best_binary.npz cfa_curve.json --crops data/test_crops.npz --filters data/cfa.csv --ladder --cfa-only
routercam gain runs/r16/test.json cfa_curve.json
```

`--map` tests the 71 field points of the sensor map instead of the rings, `--on-filters` adds the router behind the CFA
filters. The same steps from Python:

```python
import numpy as np
from routercam import gain
from routercam.evaluate import evaluate

z = np.load("runs/r16/best_binary.npz")
test = evaluate(z["mask"], z["a"], [0.25] * 16, "data/test_crops.npz", "data/cfa.csv")
curve = evaluate(z["mask"], z["a"], [0.25] * 16, "data/test_crops.npz", "data/cfa.csv",
                 exposures=gain.CFA_EXPOSURES, cfa_only=True)
print(gain.summarize(test, curve)["gain"])
```

## Model

| Part | Module | What it computes |
|---|---|---|
| Materials | `materials` | tabulated indices of SiN and SiO2 (lossless) and of silicon (n and k), 400 to 700 nm |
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
| Pixel | `stacks` | a back-illuminated pixel as a stack of materials: microlenses, router, dye filters with a grid, spacer, anti-reflection layer, silicon with trenches |
| Lens | `lens` | sequential ray tracing of a lens prescription: pupil, chief ray and optical path difference at a field point |
| Processing | `isp` | raw mosaic, Malvar-He-Cutler demosaicing, white balance, 3 x 3 color correction matrix |
| Image metrics | `metrics` | ColorChecker CIEDE2000 after color correction, luminance SNR and SNR10, slanted-edge SFR and MTF50 |
| Interface | `gui` | the data of the views (geometry, rays, pupil, stack, solution, run history) and the local server of `routercam gui` |

## Beyond the model of the paper

The defaults reproduce the paper. The options below replace one assumption each, in the test (`evaluate`, `routercam
evaluate`) and, where noted, in the design (`DesignConfig`).

![What routercam simulates with these options: a ray-traced lens, the pupil seen from a pixel, the pixel stacks down to the silicon, sensor noise, processing and image metrics, and what is simplified or left out](docs/scope.png)

The figure is drawn from computed data: the example triplet of `routercam.lens`, the pupil of a corner pixel, cuts
through a router pixel and a color-filter pixel on silicon with trenches, and a color chart through the noise and the
processing. Its last rows list what the model simplifies and what it leaves out.

**Pixel architecture** (`routercam.stacks.Pixel`). A back-illuminated pixel is built from parts, any of which can be
left out: microlenses, the multilayer router, dye color filters with an isolation grid, a spacer, an anti-reflection
layer and silicon with deep-trench isolation. One description gives a conventional color-filter pixel, a router alone on
silicon, or a router above color filters.

```python
from routercam.stacks import Pixel
from routercam.evaluate import evaluate

router_pixel = Pixel(spacer_um=1.25, dti_depth_um=3.0, dti_width_um=0.1)             # router | spacer | ARC | Si with trenches
cfa_pixel = Pixel(microlens=True, filters=filters, grid_width_um=0.1, grid_index=1.25,  # microlens | filters + grid | ARC | Si
                  dti_depth_um=3.0)
test = evaluate(mask, a, [0.25] * 16, "data/test_crops.npz", "data/cfa.csv", photodiode="dti", cfa_model="stack",
                pixel=router_pixel, cfa_pixel=cfa_pixel)
```

* Microlens: spherical, one per pixel or per sub-pixel (`ml_pitch_um`), cut into layers. Filters: a dye layer whose
  absorption alone gives the filter curve divided by `other_losses` (0.85), since the reflections are now computed. Grid
  between the filters: `grid_index` about 1.25 for a low-index dielectric, 1.0 for an air gap, complex for a metal.
  Microlenses and filters move toward the optical axis with the chief ray by their height times tan(theta_0). Under a
  router the filters lie directly below it, or with `gap_um` of SiO2 in between on the photodiodes, where the router
  has sorted the light.
* Trenches: `dti_depth_um` up to the full silicon depth, `dti_width_um`, on the pixel lattice or, with `dti_pitch_um`
  (and `ml_pitch_um`) at half the pixel pitch, 2 x 2 sub-pixels under one filter that are read out together.
* `photodiode` selects how the silicon counts light. `"column"`: the flux into the silicon through the pixel square
  times 1 - exp(-alpha d), ideal isolation. `"volume"`: the absorbed power k0^2 Im(eps) |E|^2 in the column under the
  pixel, no isolation. `"dti"`: the trenches are a patterned layer of the stack; a pixel absorbs the flux through its
  square at the silicon surface minus the flux that leaves it at the trench depth, plus the volume absorption below the
  trenches. Silicon is n and k of Green (2008); light that passes `si_depth_um` is lost or returns once with
  `back_reflection`.
* The design takes `photodiode="column"` or `"volume"` and the layers of `pixel` under the router (spacer, filters,
  grid, anti-reflection layer) as fixed layers that the gradient passes through; `"dti"` is for the test.

**Sensor noise** (`routercam.decoder.SensorNoise`; `noise=` in `evaluate` and `DesignConfig`, `--noise` on the command
line). Every value is a setting of the sensor: `read` (electrons rms), `dark_current` (electrons per second) with
`exposure_s`, `prnu` (relative), `dsnu` (electrons rms), `full_well` (electrons), `adc_gain` (electrons per digital
number) and `adc_bits`. The decoder knows the noise; saturation limits the mean charge in the objective as well.

**A real lens** (`routercam.lens`, `routercam.pupil.LensOptics`; `lens=` and `half_diagonal_mm=` in `DesignConfig`,
`--lens` on the command line). A lens prescription (spherical and even-asphere surfaces, glasses by index and Abbe
number, a stop, clear apertures) is traced for every field point. The pupil seen from the pixel (with vignetting), the
chief-ray angle and the optical path difference of every plane wave at every wavelength replace the ideal pupil: the
plane waves keep their uniform grid of direction sines, their weights follow from the pupil area, and each gets the
phase 2 pi OPD / lambda. With `lens_lr > 0` the design updates the lens variables (`lens_variables`: curvatures,
thicknesses, conics, aspheres) together with the router; the run folder then holds the lens of the last step in
`lens.json`, and every row of `history.json` its focal length, f-number and variables. `Lens.focus(distance)` focuses the
lens on an object plane: the whole lens moves away from the sensor by the shift of the paraxial image, and the pupil of
a sensor point is that of an object point on the plane. `focus_distance_mm` of the design settings and
`--focus-distance` of `routercam evaluate` set it; `--layout-focus-distance` scores a design whose layers were laid out
for another focus, the case of a lens that focuses over its stroke above a fixed router. The height of the lens focus
above the stack (`focus_above_um`, 0.5 um in the paper) can be a variable of the design like the layer shifts
(`focus_lr`), and `focus_range_um` takes every step at a focus drawn around it, for a design that holds over the
focus error of a camera; the design file keeps the focus it reached and `routercam evaluate` scores it there.

**A lens with a chosen number of elements** (`routercam.lensdesign`, `routercam lens`). `template` writes the starting
prescription of a phone lens: plastic aspheric elements, each a group of its own, behind a stop at the front, with the
focal length of the field of view and the sensor at the paraxial focus. `merit` is the mean squared optical path
difference over the field and the wavelengths with penalties for the focal length, the length and the thicknesses,
and `optimize` lowers it by gradient steps, opening the stop and the field only while the lens stays good. From the
starting prescription this refinement does not reach the aperture and field of a phone lens; it is meant for a
prescription that is already close, given with `--start`.

**How a design step uses its gradients** (`DesignConfig`). The loop of the paper draws two field points at every step,
raises beta by comparing the means of six steps, sets the Adam momentum to zero where the gradient changed sign, and
updates the shift coefficients, the gap and the focus by Adam. Four settings change one of these each. `field_order =
"cycle"` goes through the field points of each stratum in a shuffled order, every point once per pass, and
`fields_per_step` takes more points of the second stratum per step. `beta_rule = "pass"` raises beta when the mean of
the step objective over such a pass is not above that of the pass before it by more than the standard error of the
difference, or after `beta_passes` passes. `momentum_reset = False` keeps the momentum. `scalar_rate` (um^2 per dB)
moves the shift coefficients, the gap and the focus in proportion to the running mean of their gradient, no farther per
step than their learning rates, where an Adam step has the same length on a weak slope as on a steep one. They are meant
for a pattern near binary, where the gradients of the field points oppose each other and the step objective differs more
between field points than it gains in a pass.

**Fine detail in the design** (`detail_crops`). The scenes of the design crops are mostly smooth, so their color
difference hardly falls when fine detail is lost. `detail_crops` names an npz of crops in the format of the design crops
that hold fine detail only, such as slanted edges, zone plates, gratings and fine textures. They are scored apart at
`detail_exposures` (2560 and 10240 photons, where the color difference is blur and aliasing more than noise), and where
the gain of the router over the CFA on them lies under `detail_floor_db` the objective is lowered by `detail_weight` dB
per dB. A gain above the floor earns nothing, so the term only keeps a design from paying for the scenes with its
detail. The rows of `history.json` hold `detail_db`, and an evaluation `score_detail_db` and `score_net`, the score with
the penalty, by which the best design is kept.

**Thresholded steps** (`ste`, `clean_um`). With `ste` every step solves the thresholded pattern, so the objective of a
step is that of a binary design, and the gradient reaches the densities through the projected pattern of the current
beta (a straight-through estimate). `clean_um` removes from the thresholded pattern the lines and the gaps narrower than
that width, by a periodic opening and closing with a disk of that diameter, before it is shifted and solved; the
evaluations and `best_binary.npz` hold the cleaned pattern. Together they keep every step a design that can be made,
without a grey stage or a linewidth penalty.

**Edges, starts and resumes** (`robust_um`, `mean_free_steps`, `widen_steps`, `widen_deg`, `beta_every`, `stop_at_max`).
With `robust_um` every step and evaluation also solves the pattern eroded and dilated by that much per edge: the
thresholds of the filtered density are those that move the edge of a filtered straight step inward and outward by
`robust_um`, and the objective is the mean over the three patterns (the robust formulation of topology optimization).
With a conic density filter (`linewidth_um` and `linewidth_weight` 0) this keeps the design working over an etch bias of
that size, which thin lines and small dots do not survive. Evaluations then hold `score_eroded`, `score_dilated` and
`score_robust`, by which the best design is kept. `mean_free_steps` takes the mean of the gradient of each layer out
over the first steps of a run: from a uniform start the first gradient mostly asks for more SiN everywhere, and without
its mean a pattern grows instead. `widen_steps` draws the field points of the first steps only up to a chief-ray angle
that grows from the center to the corner of the sensor. `widen_deg` widens at the pace of the run instead: the points
are drawn up to `widen_from_deg` until the step objective stands still (the test of `beta_hold`), then up to `widen_deg`
more, and so on to the corner; beta stays at its start until then, and the shift coefficients stay while the angle is
below `split_deg`, where they hardly change the objective. A start designed for the center alone thus becomes one for
the whole sensor while it is still grey. `beta_every` then raises beta every so many steps, so that a run ends binary in
a known number of steps, and `stop_at_max` ends it at the first evaluation once that many steps have run at `beta_max`.
A run saves the Adam state with its pattern (`optimizer.pt`), and a resumed run goes on with it.

**Search over random starts** (`routercam search`, `routercam.search`). A run from one start climbs the nearest optimum.
A search runs several grey random starts as straight-through runs with a minimum feature (`ste`, `clean_um`, and a conic
density filter: `linewidth_um` with `linewidth_weight` 0) and after every rung of steps lets the better part of them go
on (successive halving) until one is left. Every step of every start solves a binary pattern that keeps the minimum
feature, so the starts can be compared at any step and the one that wins can be made as it stands. A start is 0.5 + m +
0.25 z, with z a mirror-symmetric random field smoothed by the conic filter and m spread from -0.15 to 0.05 over the
starts, so that their patterns differ in topology and in the share of SiN. The folder holds a run folder per start, one
cache for all of them, and `search.json` with the scores at the ends of the rungs.

```bash
routercam search search.json out --starts 8 --rungs 20,20,200 --keep 0.5 --device cuda
```

**Processing and metrics as sensor teams report them** (`routercam.isp`, `routercam.metrics`, `routercam metrics`). Each
sensor gets its own white balance (from the gray patch) and color correction matrix (from the noise-free ColorChecker,
white kept neutral). The metrics are the CIEDE2000 of the 24 patch colors and per pixel, the luminance SNR of an 18 %
gray patch and the exposure where it is 10, and the slanted-edge SFR (ISO 12233) with MTF50. The ColorChecker
reflectances are third-party data: give them as a CSV (wavelength_nm and 24 columns).

```bash
routercam evaluate best_binary.npz test.json --crops data/test_crops.npz --filters data/cfa.csv --photodiode dti \
      --cfa-model stack --pixel router_pixel.json --cfa-pixel cfa_pixel.json --noise full_well=6000,prnu=0.01 --keep-transfer tf
routercam metrics tf/H_router_0.npz tf/H_cfa_0.npz --chart data/colorchecker.csv --noise full_well=6000,adc_gain=0.25,adc_bits=14
```

## Conventions

* Lengths in um, wavelengths in nm, angles of field points in degrees. Exposure in photons per 2 x 2 unit cell at the
  center of the sensor; a field point at chief-ray angle theta_c receives cos^4 theta_c of it. Charges in electrons.
* The stack, top to bottom: air, layer 1, ..., layer L, the SiO2 spacer, the photodiode plane, SiO2 below. Thicknesses
  and patterns are listed top first. Density 1 is SiN, 0 is SiO2.
* A pattern is N x N samples over the unit cell; index i runs along x at x = i period / N. The sites are R (x and y
  below half the period), G2 (x above, y below), G1 (x below, y above) and B; arrays over sites follow this order.
* Layer shift: at a field point with chief-ray angle theta_c and azimuth psi, layer j is moved in the plane by -a_j
  tan(theta_0) (cos psi, sin psi) with sin theta_0 = sin theta_c / 1.46, toward the optical axis for a_j > 0. A new
  stack starts with a_j at the height of the center of layer j above the photodiode plane. The design moves the layers
  continuously (shift theorem); the test rounds the shift to the grid. The design keeps 0 <= a_j <= a_max (5 um by
  default).
* The lens is focused 0.5 um above the top of the stack for the router and on the photodiode plane for the CFA. Each CFA
  pixel takes the light that falls on its pixel square in the unpatterned stack, normalized to unit total over the four
  pixels, times cos^4 theta_c and the transmission of its filter.
* Scenes are photon radiance (spectral radiance times wavelength) at nine wavelengths, 420 to 670 nm. The XYZ image is
  the CIE 1931 color matching functions (the multi-lobe fit of Wyman, Sloan and Shirley, JCGT 2013) applied to these
  photon numbers; the white of CIELAB is the mean color of the crop scaled to its 99th-percentile luminance.
* The design keeps each color band on its Bayer site with a penalty that is zero for a design in Bayer order
  (`bayer_weight`); without it the objective does not care which photodiode receives which band.

## Tests

```bash
pytest
```

The tests need no data (the scenes are synthetic). They compare the package with reference values computed by the code
that produced the results of the paper, on small cases (two layers, few plane waves and orders), and check the pieces
separately: pupil sampling, transfer functions, decoder and score, objective and its gradient, pattern operations and
the exposure gain. The silicon photodiodes are checked against thin-film optics at normal incidence, and the
slanted-edge SFR against the response of an ideal pixel aperture. The data behind the graphical interface is checked
against the test, and a short design run is followed from its folder. The tests use one thread, and a solve with four
threads is checked against it in a process of its own: after `torch.set_num_threads` with more than one thread, PyTorch
with MKL on Windows returns wrong inverses for a batch of matrices of 150 and more, which spectra-rcwa takes one
matrix at a time.

## License

MIT, see `LICENSE`. The example phone lens (`src/routercam/phone6.json`) is adapted from
[DeepLens](https://github.com/vccimaging/DeepLens), Apache License 2.0, see `licenses/DeepLens.txt`.
