"""Hyperspectral scene crops of the design and the test.

A crop is 128 x 128 samples (one field of 32 x 32 unit cells, one sample per half pixel) of photon radiance at
the nine wavelengths routercam.constants.WL.  Photon radiance is the spectral radiance times the wavelength, in the
relative units of the database; the camera model scales every crop to the exposure.  white is the mean photon
spectrum of the whole scene of the crop (Harvard: of its labeled-valid pixels), the white known to the decoder.

Harvard database (A. Chakrabarti and T. Zickler, CVPR 2011): folder CZ_hsdb (50 daylight scenes) and CZ_hsdbi
(27 scenes under artificial or mixed light), radiance at 420-720 nm in 31 bands divided by calib.txt.  Three
crops per scene, corners drawn uniformly at random (at most 200 draws per scene) until the window lies inside
the labeled-valid region; one generator per folder, seed 1 for daylight and seed 0 for indoor.  The daylight
scene imgc9 gives no crop, which leaves 76 scenes.  These were divided once at random into 51 design scenes
(153 crops) and 25 test scenes (75 crops); the division is DESIGN_SCENES and TEST_SCENES below, drawn by
split_scenes().  kind: 0 daylight, 1 indoor, 2 CAVE.

CAVE database (F. Yasuma et al., IEEE TIP 2010): 32 scenes of reflectance at 400-700 nm, each scene divided by
its largest value and taken as an energy spectrum (equal-energy light).  Three crops per scene from one
generator (seed 0), keeping a window whose mean is at least a quarter of the mean of the scene, so that the
black background is left out.
"""
from pathlib import Path

import numpy as np

from .constants import WL

NPX = 128            # samples per crop side
NCROP = 3            # crops per scene
HARVARD_BANDS = np.arange(420.0, 721.0, 10.0)   # nm
CAVE_BANDS = np.arange(400.0, 701.0, 10.0)      # nm

DESIGN_SCENES = {
    "daylight": ("img2", "imga1", "imga5", "imga6", "imgb0", "imgb2", "imgb3", "imgb4", "imgb5", "imgb7", "imgb9",
                 "imgc1", "imgc4", "imgc5", "imgc7", "imgc8", "imgd3", "imgd4", "imgd7", "imge0", "imge1", "imge2",
                 "imge4", "imgf1", "imgf2", "imgf3", "imgf4", "imgf5", "imgf7", "imgf8", "imgh0", "imgh2", "imgh3"),
    "indoor": ("img3", "img4", "img5", "imga3", "imga4", "imgc6", "imgd5", "imgd6", "imgg1", "imgg3", "imgg4",
               "imgg5", "imgg6", "imgg7", "imgg8", "imgg9", "imgh4", "imgh5"),
}
TEST_SCENES = {
    "daylight": ("img1", "imga2", "imga7", "imgb1", "imgb6", "imgb8", "imgc2", "imgd2", "imgd8", "imgd9", "imge3",
                 "imge5", "imge6", "imge7", "imgf6", "imgh1"),
    "indoor": ("img6", "imga8", "imgc3", "imgd0", "imgd1", "imgg0", "imgg2", "imgh6", "imgh7"),
}


def to_wavelengths(E, bands):
    """E[..., band] given at bands (nm), linearly interpolated to WL (inside the band range), [..., 9]."""
    j = np.clip(np.searchsorted(bands, WL, side="right") - 1, 0, len(bands) - 2)
    lo, hi = E[..., j], E[..., j + 1]
    out = (hi - lo) / (bands[j + 1] - bands[j]) * (WL - bands[j]) + lo
    out = np.where(WL == bands[j], lo, out)
    return np.where(WL == bands[j + 1], hi, out)


def cut_harvard(root, seed):
    """Crops of the scenes root/*.mat in name order: yields (name, cube [9, NPX, NPX], white [9]), float32."""
    import scipy.io as sio
    root = Path(root)
    cal = np.loadtxt(root / "calib.txt").ravel()
    rng = np.random.default_rng(seed)
    for f in sorted(root.glob("*.mat")):
        d = sio.loadmat(f)
        E = d["ref"] / cal
        msk = d["lbl"] > 0
        h, w = msk.shape
        white = (np.interp(WL, HARVARD_BANDS, E[msk].mean(0)) * WL).astype(np.float32)
        got = 0
        for _ in range(200):
            y, x = rng.integers(0, h - NPX), rng.integers(0, w - NPX)
            if not msk[y:y + NPX, x:x + NPX].all():
                continue
            cube = to_wavelengths(E[y:y + NPX, x:x + NPX], HARVARD_BANDS) * WL
            yield f"{f.stem}_{got}", np.moveaxis(cube, 2, 0).astype(np.float32), white
            got += 1
            if got == NCROP:
                break


def split_scenes(daylight, indoor, seed=2026, share=3):
    """Random division of the scene names into (design, test) dicts with a 1 / share of each kind in the test.
    With the 49 daylight and 27 indoor scenes that give crops, this draws DESIGN_SCENES and TEST_SCENES."""
    rng = np.random.default_rng(seed)
    design, test = {}, {}
    for kind, names in (("daylight", daylight), ("indoor", indoor)):
        names = sorted(names)
        chosen = set(rng.choice(names, len(names) // share, replace=False).tolist())
        test[kind] = tuple(n for n in names if n in chosen)
        design[kind] = tuple(n for n in names if n not in chosen)
    return design, test


def _save(path, names, cubes, whites, kinds):
    np.savez_compressed(path, names=np.array(names), cubes=np.stack(cubes), white=np.stack(whites),
                        kind=np.array(kinds), wl=WL)


def prepare_harvard(root_daylight, root_indoor, out_dir):
    """Cut the Harvard crops and write out_dir/design_crops.npz and out_dir/test_crops.npz (names day_<scene>_<i>
    or in_<scene>_<i>, cubes, white, kind, wl), daylight crops first, then indoor, in scene name order."""
    parts = {"design": [], "test": []}
    folders = (("daylight", "day_", root_daylight, 1), ("indoor", "in_", root_indoor, 0))
    for kind, (label, prefix, root, seed) in enumerate(folders):
        count = {}
        for name, cube, white in cut_harvard(root, seed):
            scene = name.rsplit("_", 1)[0]
            count[scene] = count.get(scene, 0) + 1
            part = "test" if scene in TEST_SCENES[label] else "design"
            parts[part].append((prefix + name, cube, white, kind))
        if sorted(count) != sorted(DESIGN_SCENES[label] + TEST_SCENES[label]) or set(count.values()) != {NCROP}:
            raise ValueError(f"the {label} crops of {root} do not match the scene lists")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for part, crops in parts.items():
        _save(out_dir / f"{part}_crops.npz", *zip(*crops))


def prepare_cave(root, out_path, seed=0):
    """Cut the CAVE crops from root/<scene>_ms (16-bit or 8-bit PNG per band) and write out_path (names
    <scene>_<i>, cubes, white, kind = 2, wl)."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    names, cubes, whites = [], [], []
    for d in sorted(Path(root).glob("*_ms")):
        fs = sorted(d.rglob("*_ms_[0-9][0-9].png"))
        if len(fs) != len(CAVE_BANDS):
            raise ValueError(f"{d}: {len(fs)} band images")
        bands = []
        for f in fs:
            a = np.asarray(Image.open(f), float)
            bands.append(a[..., 0] if a.ndim == 3 else a)
        E = np.stack(bands, -1)
        E = E / E.max()
        h, w = E.shape[:2]
        white = (np.interp(WL, CAVE_BANDS, E.reshape(-1, len(CAVE_BANDS)).mean(0)) * WL).astype(np.float32)
        got = 0
        for _ in range(400):
            y, x = rng.integers(0, h - NPX), rng.integers(0, w - NPX)
            if E[y:y + NPX, x:x + NPX].mean() < 0.25 * E.mean():
                continue
            cube = to_wavelengths(E[y:y + NPX, x:x + NPX], CAVE_BANDS) * WL
            names.append(f"{d.name[:-3]}_{got}")
            cubes.append(np.moveaxis(cube, 2, 0).astype(np.float32))
            whites.append(white)
            got += 1
            if got == NCROP:
                break
        if got != NCROP:
            raise ValueError(f"{d}: only {got} crops")
    _save(out_path, names, cubes, whites, [2] * len(names))


def synthetic_crops(n, seed=0, contrast=0.5):
    """n crops [n, 9, 128, 128] of photon radiance that need no database: a few smooth spectra mixed by smooth random
    log-normal maps (contrast 0.5 gives a standard deviation of log luminance of about 0.3, as in the Harvard crops), and
    the white of each "scene" [n, 9]."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(NPX)
    kr = np.hypot(k[:, None], k[None, :])
    lp = 1.0 / (1.0 + (kr / 0.03) ** 2)
    cubes, whites = [], []
    for _ in range(n):
        peaks, widths = rng.uniform(420, 670, 3), rng.uniform(40, 120, 3)
        basis = np.stack([np.exp(-0.5 * ((WL - c) / w) ** 2) + 0.2 for c, w in zip(peaks, widths)])
        maps = np.stack([np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((NPX, NPX))) * lp)) for _ in range(3)])
        maps = np.exp(contrast * maps / maps.std())
        cube = np.einsum("bw,byx->wyx", basis, maps) * WL[:, None, None]
        cubes.append(cube)
        whites.append(cube.mean((1, 2)) * rng.uniform(0.8, 1.2, 9))
    return np.array(cubes, np.float32), np.array(whites, np.float32)


def write_synthetic(path, n, seed=0):
    """Write n synthetic crops as a file that load_crops reads; returns path."""
    cubes, white = synthetic_crops(n, seed)
    _save(path, [f"s{i}" for i in range(n)], cubes, white, np.zeros(n, int))
    return path


def load_crops(path):
    """Crops of a file written by prepare_harvard or prepare_cave: cubes [crop, 9, 128, 128] float32 photon
    radiance, white [crop, 9] float32, names (list of str), kind [crop] int (-1 where the file has none)."""
    with np.load(path) as Z:
        if not np.array_equal(Z["wl"], WL):
            raise ValueError(f"{path}: wavelengths {Z['wl']} differ from {WL}")
        names = [str(n) for n in Z["names"]]
        cubes = Z["cubes"].astype(np.float32, copy=False)
        white = Z["white"].astype(np.float32, copy=False)
        kind = Z["kind"] if "kind" in Z.files else np.full(len(names), -1)
    return cubes, white, names, kind
