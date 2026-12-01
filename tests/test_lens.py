"""Checks of the lens model against paraxial and third-order formulas and exactly stigmatic surfaces."""
import json
import math

import numpy as np
import pytest
import torch

from routercam import pupil
from routercam.lens import GLASSES, LINE_C, LINE_D, LINE_F, Lens, Surface, example_doublet, example_triplet, ideal_lens

WL = [0.45, 0.55, 0.65]


def pupil_points(fp, n=21, fill=0.95):
    """Direction sines on a square grid inside the circle of radius fill x extent around the chief ray."""
    g = fill * fp.extent * torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
    sx, sy = torch.meshgrid(g, g, indexing="ij")
    keep = torch.hypot(sx, sy) <= fill * fp.extent
    return sx[keep] + fp.chief[0], sy[keep]


def hyperbolic_lens(f=20.0, n=1.5, radius=4.0, shift=0.0):
    """Plano-convex lens, plane face toward the object, whose rear face is the hyperboloid k = -n^2 of radius (n - 1) f;
    the sensor is shift behind its focus."""
    return Lens([Surface(0.0, 3.0, n, semi_diameter=radius, stop=True),
                 Surface(-1.0 / ((n - 1.0) * f), f + shift, conic=-n * n)])


def test_index():
    """nd and vd of the model are those of the glass; air and a number are constants."""
    for nd, vd in GLASSES.values():
        n = [Lens.index((nd, vd), w) for w in (LINE_D, LINE_F, LINE_C)]
        assert n[0] == pytest.approx(nd, abs=1e-14) and (n[0] - 1) / (n[1] - n[2]) == pytest.approx(vd, rel=1e-12)
    assert Lens.index("air", 0.5) == 1.0 and Lens.index(1.7, 0.5) == 1.7
    assert Lens.index("N-BK7", 0.45) == Lens.index(GLASSES["N-BK7"], 0.45) > Lens.index("N-BK7", 0.65)


def test_paraxial():
    """Thick singlet: 1/f = (n - 1) (c1 - c2 + (n - 1) t c1 c2 / n) and bfl = f (1 - (n - 1) t c1 / n), to 1e-12.
    Doublet: the sum of the thin-lens powers of its two elements, within 5 %."""
    c1, c2, t, n = 0.031, -0.012, 4.0, GLASSES["N-BK7"][0]
    p = Lens([Surface(c1, t, "N-BK7", semi_diameter=5.0, stop=True), Surface(c2, 10.0)]).paraxial(LINE_D)
    f = 1.0 / ((n - 1) * (c1 - c2 + (n - 1) * t * c1 * c2 / n))
    assert p["efl"] == pytest.approx(f, rel=1e-12) and p["bfl"] == pytest.approx(f * (1 - (n - 1) * t * c1 / n), rel=1e-12)
    assert p["fno"] == pytest.approx(f / 10.0, rel=1e-12) and p["entrance_pupil_diameter"] == 10.0
    lens = example_doublet()
    s = lens.surfaces
    na, nb = (Lens.index(x.glass, LINE_D) for x in s[:2])
    thin = (na - 1) * (s[0].curvature - s[1].curvature) + (nb - 1) * (s[1].curvature - s[2].curvature)
    assert lens.paraxial(LINE_D)["efl"] == pytest.approx(1.0 / thin, rel=0.05)


def test_stigmatic_conics():
    """The two conics that focus a collimated beam without aberration.  Light entering glass: the ellipsoid k = -1 / n^2 of
    radius R, focus n R / (n - 1) behind the vertex inside the glass (all rays meet there with the same optical path, to
    1e-9 mm).  Light leaving glass: the hyperboloid k = -n^2 of radius R, focus R / (n - 1) behind the vertex in air; behind
    a plane front face this lens has |opd| < 1e-3 um over the pupil."""
    n, R = 1.5, 10.0
    lens = Lens([Surface(1.0 / R, n * R / (n - 1), n, conic=-1.0 / n ** 2, semi_diameter=6.0, stop=True)])
    x = torch.linspace(-5.0, 5.0, 13, dtype=torch.float64)
    origin = torch.stack([x, 0.5 * x, torch.full_like(x, -n * R / (n - 1) - 2.0)], 1)
    point, _, opl, valid = lens.trace(origin, torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64).expand(13, 3), 0.55)
    assert bool(valid.all()) and float(point.abs().max()) < 1e-9 and float((opl - opl[6]).abs().max()) < 1e-9
    fp = hyperbolic_lens().field(0.0, WL)
    inside, opd, _ = fp.sample(*pupil_points(fp, fill=0.999))
    assert bool(inside.all()) and float(opd.abs().max()) < 1e-3
    sag = -0.1 * 16.0 / (1.0 + math.sqrt(1.2))                # of the rear face at the marginal ray, r = 4 mm
    assert fp.cra_deg == 0.0 and fp.extent == pytest.approx(4.0 / math.hypot(4.0, 20.0 - sag), rel=1e-9)


def test_spherical_aberration():
    """Thin plano-convex spherical lens (n = 1.5, f = 100 mm, f/10, convex face toward the object, stop at the lens) at
    its paraxial focus.  Seidel: S_I = (y^4 phi^3 / 4) [(n / (n - 1))^2 + (n + 2) / (n (n - 1)^2) (B + 2 (n^2 - 1) /
    (n + 2) C)^2 - n / (n + 2) C^2] with the shape factor B = 1 and the conjugate factor C = -1, and W040 = S_I / 8.  The
    marginal rays focus in front of the sensor, so the optical path difference is -W040 rho^4 here; the coefficient of
    rho^4 agrees within 5 %."""
    n, f, y = 1.5, 100.0, 5.0
    front = Surface(1.0 / ((n - 1) * f), 0.5, n, semi_diameter=y, stop=True)
    p = Lens([front, Surface(0.0, f)]).paraxial()
    fp = Lens([front, Surface(0.0, p["bfl"])]).field(0.0, [0.55])
    rho = np.linspace(0.0, 0.98, 50)
    opd = fp.sample(rho * fp.extent, 0.0 * rho)[1][0].numpy()
    coef = np.linalg.lstsq(np.stack([rho ** 2, rho ** 4, rho ** 6, rho ** 8], 1), opd, rcond=None)[0]
    shape, conj = 1.0, -1.0
    s1 = y ** 4 / p["efl"] ** 3 / 4 * ((n / (n - 1)) ** 2 - n / (n + 2) * conj ** 2
                                       + (n + 2) / (n * (n - 1) ** 2) * (shape + 2 * (n * n - 1) / (n + 2) * conj) ** 2)
    assert s1 / 8 * 1000 == pytest.approx(0.182, abs=1e-3)
    assert coef[1] == pytest.approx(-s1 / 8 * 1000, rel=0.05) and abs(coef[0]) < 1e-3


def test_defocus():
    """A sensor moved away from the lens by dz behind a perfect focus: the ray of direction d now arrives at P = r0 + d
    dz / N after the extra path dz / N, so W = OPL + dz / N + d . (r0 - P) grows by N dz, by dz for the chief ray, and
    opd = -dz (1 - N) with N = cos theta; negative for dz > 0.  Checked to 1 %."""
    dz = 0.05
    fp = hyperbolic_lens(shift=dz).field(0.0, [0.55])
    sx, sy = pupil_points(fp)
    opd = fp.sample(sx, sy)[1][0]
    expect = -dz * (1.0 - torch.sqrt(1.0 - sx ** 2 - sy ** 2)) * 1000.0
    assert float(expect.min()) < -0.8 and float((opd - expect).abs().max()) < 0.01 * float(expect.abs().max())
    assert float(hyperbolic_lens(shift=-dz).field(0.0, [0.55]).sample(sx, sy)[1].min()) > -1e-9


@pytest.mark.parametrize("cra, az", [(0.0, 0.0), (12.5, 22.5), (22.5, 16.875)])
def test_ideal_lens(cra, az):
    """The pupil of ideal_lens is the ellipse of pupil.pupil_grid: of the square grid of plane waves exactly those of
    pupil_grid are inside, directions 1e-6 within the ellipse are inside and 1e-6 beyond it outside, and opd = 0."""
    efl, ds, na = 4.0, 0.04, pupil.NA
    fp = ideal_lens(efl, 1.0 / (2.0 * na)).field(efl * math.tan(math.radians(cra)), WL)
    c, ux, uy = math.cos(math.radians(cra)), math.cos(math.radians(az)), math.sin(math.radians(az))
    assert fp.cra_deg == pytest.approx(cra, abs=1e-12) and fp.chief[0] == pytest.approx(math.sin(math.radians(cra)))
    assert fp.extent == pytest.approx(na * c) and fp.area == pytest.approx(math.pi * na ** 2 * c ** 4)
    sx, sy, _, _ = pupil.pupil_grid(cra, az, ds)
    inside, opd, weight = fp.sample(sx, sy, az)
    assert bool(inside.all()) and opd.shape == (3, len(sx)) and not bool(opd.any()) and bool((weight == 1).all())
    g = ds * np.arange(-7, 8)
    gx, gy = (v.ravel() for v in np.meshgrid(g, g, indexing="ij"))
    inside, _, weight = fp.sample(gx + fp.chief[0] * ux, gy + fp.chief[0] * uy, az)
    assert int(inside.sum()) == len(sx) and float(weight.sum()) == len(sx)
    t = np.linspace(0.0, 2 * np.pi, 97)
    par, perp = na * c ** 3 * np.cos(t), na * c * np.sin(t)
    for scale, expect in ((1.0 - 1e-6, True), (1.0 + 1e-6, False)):
        ex = fp.chief[0] * ux + scale * (par * ux - perp * uy)
        ey = fp.chief[0] * uy + scale * (par * uy + perp * ux)
        assert bool((fp.sample(ex, ey, az)[0] == expect).all())


def test_doublet():
    """The example doublet: focal length and f-number as stated; the chief ray of field_angle lands at the image height;
    rays of the beam traced one by one from a plane wavefront give, with W = OPL + d . (r0 - P), the optical path
    difference of sample at their direction within 1e-3 um; the pupil on the axis is the circle of radius 1 / (2 fno)
    within 2 %; the focus shift between 0.45 and 0.65 um is more than 5 times smaller than that of a thin N-BK7 singlet of
    the same focal length."""
    lens = example_doublet()
    p = lens.paraxial()
    assert p["efl"] == pytest.approx(25.0, abs=0.01) and p["fno"] == pytest.approx(4.0, abs=0.01)
    h = 0.7
    th = math.radians(lens.field_angle(h, 0.54))
    d = torch.tensor([[math.sin(th), 0.0, math.cos(th)]], dtype=torch.float64)
    across = torch.tensor([[math.cos(th), 0.0, -math.sin(th)], [0.0, 1.0, 0.0]], dtype=torch.float64)
    ab = 2.9 * torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0.6, -0.7], [-0.5, 0.3], [0.2, 0.9]], dtype=torch.float64)
    vertex = torch.tensor([0.0, 0.0, -sum(s.thickness for s in lens.surfaces)], dtype=torch.float64)
    fp = lens.field(h, WL)
    for i, wl in enumerate((0.54, 0.45, 0.55, 0.65)):
        point, direction, opl, valid = lens.trace(vertex - d + ab @ across, d.expand(len(ab), 3), wl)
        w = opl + (direction * (torch.tensor([h, 0.0, 0.0], dtype=torch.float64) - point)).sum(1)
        inside, opd, _ = fp.sample(direction[:, 0], direction[:, 1])
        assert bool(valid.all()) and bool(inside.all())
        if i == 0:                          # the reference wavelength: the chief ray lands at the image height
            assert float(point[0, 0]) == pytest.approx(h, abs=1e-9)
            assert math.sin(math.radians(fp.cra_deg)) == pytest.approx(float(direction[0, 0]), abs=1e-9)
        else:
            assert float(opd[i - 1].abs().max()) > 0.3 and float(((w - w[0]) * 1000.0 - opd[i - 1]).abs().max()) < 1e-3
    fp = lens.field(0.0, WL)
    assert fp.extent == pytest.approx(1.0 / (2.0 * p["fno"]), rel=0.02)
    assert fp.area == pytest.approx(math.pi * fp.extent ** 2, rel=0.02)
    assert float(fp.sample(*pupil_points(fp))[1].abs().max()) < 0.1
    n = GLASSES["N-BK7"][0]
    single = Lens([Surface(1.0 / ((n - 1) * 25.0), 0.0, "N-BK7", semi_diameter=3.0, stop=True), Surface(0.0, 25.0)])
    shift = [abs(x.paraxial(0.45)["bfl"] - x.paraxial(0.65)["bfl"]) for x in (lens, single)]
    assert single.paraxial(LINE_D)["efl"] == pytest.approx(25.0, rel=1e-9) and shift[1] > 0.4 and shift[1] > 5 * shift[0]


def test_triplet():
    """The example triplet: focal length 5 mm, f/4; chief-ray angle 10.5 and 20.2 deg at the image heights 0.9 and 1.8 mm;
    RMS optical path difference over the pupil below 0.05 um on the axis and 0.1 um at these image heights at 0.45, 0.55
    and 0.65 um; the pupil area falls with the image height, more slowly than cos^4 of the chief-ray angle."""
    lens = example_triplet()
    p = lens.paraxial()
    assert p["efl"] == pytest.approx(5.0, abs=0.005) and p["fno"] == pytest.approx(4.0, abs=0.01)
    on = lens.field(0.0, WL)
    for h, cra, bound in ((0.0, 0.0, 0.05), (0.9, 10.5, 0.1), (1.8, 20.2, 0.1)):
        fp = lens.field(h, WL)
        inside, opd, _ = fp.sample(*pupil_points(fp, n=41, fill=0.99))
        opd = opd[:, inside]
        assert fp.cra_deg == pytest.approx(cra, abs=0.05) and int(inside.sum()) > 800
        assert float((opd - opd.mean(1, keepdim=True)).pow(2).mean(1).sqrt().max()) < bound
        assert math.cos(math.radians(fp.cra_deg)) ** 4 - 1e-9 <= fp.area / on.area <= 1.0


def test_vignetting():
    """A clear aperture behind the stop that the beam of the axis just passes cuts the beam of a field point: the area of
    its pupil falls, by the share of the plane waves that sample marks outside (within 0.03), and the pupil on the axis
    stays whole.  trace reports a ray beyond the critical angle of the rear face, and one that misses that face, as lost."""
    def singlet(sd):
        return Lens([Surface(0.0, 6.0, semi_diameter=2.0, stop=True), Surface(0.04, 2.0, "N-BK7", semi_diameter=sd),
                     Surface(-0.04, 23.0, semi_diameter=sd)])
    on, off, wide = singlet(2.2).field(0.0, [0.55]), singlet(2.2).field(3.0, [0.55]), singlet(5.0).field(3.0, [0.55])
    assert bool(on.sample(*pupil_points(on, fill=0.999))[0].all()) and on.area == singlet(5.0).field(0.0, [0.55]).area
    assert 0.5 < off.area / wide.area < 0.9 and off.extent <= wide.extent and off.cra_deg == wide.cra_deg
    g = wide.extent * np.linspace(-1.0, 1.0, 81)
    gx, gy = (v.ravel() for v in np.meshgrid(g, g, indexing="ij"))
    count = [int(f.sample(gx + f.chief[0], gy)[0].sum()) for f in (wide, off)]
    assert count[1] / count[0] == pytest.approx(off.area / wide.area, abs=0.03)
    lens = Lens([Surface(0.0, 5.0, 1.5, semi_diameter=6.0, stop=True), Surface(-0.2, 20.0)])
    y = torch.tensor([3.0, 4.0, 6.0], dtype=torch.float64)
    origin = torch.stack([0 * y, y, 0 * y - 30.0], 1)
    valid = lens.trace(origin, torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64).expand(3, 3), 0.55)[3]
    assert valid.tolist() == [True, False, False]


def test_gradient():
    """d(RMS opd) / d(curvature) of the doublet at a field point: autograd against a central difference, relative error
    below 1e-4.  The same directions are used for every lens."""
    lens = example_doublet()
    h, eps = 0.7, 1e-7
    sx, sy = pupil_points(lens.field(h, WL), n=15, fill=0.9)

    def rms():
        inside, opd, _ = lens.field(h, WL).sample(sx, sy)
        assert bool(inside.all())
        return opd.pow(2).mean().sqrt()

    c = lens.variables(("curvature",))["curvature"]
    assert c.shape == (3,) and c.requires_grad
    rms().backward()
    grad = c.grad.clone()
    num = []
    for j in range(3):
        val = []
        for sign in (1.0, -1.0):
            with torch.no_grad():
                c[j] += sign * eps
                val.append(float(rms()))
                c[j] -= sign * eps
        num.append((val[0] - val[1]) / (2 * eps))
    num = torch.tensor(num, dtype=torch.float64)
    assert float(num.abs().min()) > 1.0 and float(((grad - num) / num).abs().max()) < 1e-4


def test_focus():
    """Focus on an object plane: the lens moves by the shift of the paraxial image (Newton's relation x x' = f^2 within
    the thickness of the lens), the cone at the sensor narrows to the working f-number N (1 - m), the chief ray of an
    off-axis point comes in less steeply, the beam stays in focus, and a far plane is infinity."""
    L = example_triplet()
    wl = [0.54]
    inf = {h: L.field(h, wl) for h in (0.0, 1.8)}
    par = L.paraxial(0.54)
    length = sum(s.thickness for s in L.surfaces)
    shift = L.focus(100.0)
    st = L.focus_state()
    assert shift == pytest.approx(par["efl"] ** 2 / (100.0 - length - shift - par["efl"]), rel=0.03) and st["shift"] == shift
    assert st["working_fno"] == pytest.approx(par["fno"] * (1.0 - st["magnification"]), rel=2e-3)
    assert -0.06 < st["magnification"] < -0.05 and float(L._vertices()[0]) == pytest.approx(-length - shift)
    near = {h: L.field(h, wl) for h in (0.0, 1.8)}
    assert near[0.0].area / inf[0.0].area == pytest.approx((1.0 - st["magnification"]) ** -2, rel=2e-3)
    assert 0.5 < inf[1.8].cra_deg - near[1.8].cra_deg < 1.5
    assert L.chief_ray_angle(1.8) == pytest.approx(near[1.8].cra_deg, abs=1e-6)
    g = torch.linspace(-0.1, 0.1, 9, dtype=torch.float64)
    inside, opd, _ = near[0.0].sample(*[v.reshape(-1) for v in torch.meshgrid(g, g, indexing="ij")])
    assert int(inside.sum()) > 20 and float(opd[0][inside].abs().max()) < 0.15      # um; 2 um if the lens had stayed
    with pytest.raises(ValueError, match="cannot focus"):
        L.focus(7.0)
    assert L.object_distance == 100.0
    assert L.focus(1e9) < 1e-7 and L.field(1.8, wl).cra_deg == pytest.approx(inf[1.8].cra_deg, abs=1e-6)
    assert L.focus() == 0.0 and L.field(1.8, wl).area == pytest.approx(inf[1.8].area, rel=1e-12)


def test_phone_template_and_merit():
    """A starting lens with a chosen number of elements: the focal length of the field, the stop of the f-number, the
    sensor at the paraxial focus; its merit has a gradient for every kind of variable, and a few steps of the
    optimization at a small opening lower it with the focal length held."""
    from routercam import lensdesign
    L = lensdesign.template(3, 3.0, 2.4, 35.0)
    par = L.paraxial(0.54)
    assert len(L.surfaces) == 6 and [s.glass for s in L.surfaces][::2] == ["cyclo-olefin", "polycarbonate", "cyclo-olefin"]
    assert par["efl"] == pytest.approx(3.0 / math.tan(math.radians(35.0)), rel=0.05) and L.surfaces[0].stop
    assert par["bfl"] == pytest.approx(L.surfaces[-1].thickness, rel=1e-9)
    assert par["fno"] == pytest.approx(par["efl"] / (2.0 * L.surfaces[0].semi_diameter), rel=1e-6)
    v = L.variables()
    L.semi_diameter[L.istop] *= 0.4
    total, terms = lensdesign.merit(L, 3.0, par["efl"], 6.0, heights=[0.0, 0.2, 0.4])
    total.backward()
    assert float(terms["efl"]) < 1e-12 and float(terms["size"]) == 0.0 and float(terms["opd"]) > 0.0
    assert all(float(v[k].grad.abs().max()) > 0.0 for k in ("curvature", "thickness", "conic", "aspheres"))
    L = lensdesign.template(3, 3.0, 2.4, 35.0)
    L.semi_diameter[L.istop] *= 0.5                      # a slow lens: the steps below stay near the start
    stop = float(L.semi_diameter[L.istop])
    hist = lensdesign.optimize(L, 3.0, steps=40, opd_goal=0.0)                 # the opening stays at 0.4
    assert all(r["taken"] and r["open"] == 0.4 for r in hist) and len(hist) == 40
    assert min(r["merit"] for r in hist[-8:]) < 0.7 * hist[0]["merit"]
    assert float(L.semi_diameter[L.istop]) == pytest.approx(0.4 * stop)
    assert L.paraxial(0.54)["efl"] == pytest.approx(par["efl"], rel=0.02)


def test_read_surfaces(tmp_path):
    """A file of surfaces at their positions: the stop, the thicknesses from the positions, the plastics by name, and a
    surface with a coefficient of r^2 as a parabola of the same vertex curvature whose sag is that of the file."""
    from routercam import lensdesign
    c, k, ai, sd = 0.04, 40.0, [0.1, -0.008, -0.004, -0.0008], 1.2
    surfaces = [dict(type="Aperture", r=1.0, c=0.0, d=0.0),
                dict(type="Aspheric", r=sd, c=c, d=0.1, k=k, ai=ai, use_ai2=True, mat2="coc"),
                dict(type="Aspheric", r=1.4, c=-0.05, d=0.9, k=2.0, ai=[0.001, 0.0002], use_ai2=False, mat2="air")]
    (tmp_path / "s.json").write_text(json.dumps(dict(d_sensor=5.0, r_sensor=3.0, surfaces=surfaces)))
    L, half, err = lensdesign.read_surfaces(tmp_path / "s.json")
    s = L.surfaces
    assert half == 3.0 and err < 1e-7 and L.name == "s, 1 elements" and [q.stop for q in s] == [True, False, False]
    assert [q.thickness for q in s] == pytest.approx([0.1, 0.8, 4.1]) and s[1].glass == (1.5337, 56.22) and s[2].glass == "air"
    assert s[1].curvature == pytest.approx(c + 2 * ai[0]) and s[1].conic == -1.0
    assert s[2].curvature == -0.05 and s[2].conic == 2.0 and s[2].aspheres[:2] == (0.001, 0.0002)
    r2 = np.linspace(0.0, sd, 50) ** 2
    sag = c * r2 / (1 + np.sqrt(1 - (1 + k) * c * c * r2)) + sum(a * r2 ** (j + 1) for j, a in enumerate(ai))
    ours = 0.5 * s[1].curvature * r2 + sum(a * r2 ** (j + 2) for j, a in enumerate(s[1].aspheres))
    assert np.abs(ours - sag).max() < 1e-7
    surfaces[1]["mat2"] = "unobtainium"
    (tmp_path / "s.json").write_text(json.dumps(dict(d_sensor=5.0, surfaces=surfaces)))
    with pytest.raises(ValueError, match="not known"):
        lensdesign.read_surfaces(tmp_path / "s.json")


def test_json(tmp_path):
    lens = Lens([Surface(0.0, 1.5, semi_diameter=1.0, stop=True),
                 Surface(0.21, 1.1, "cyclo-olefin", conic=-0.8, aspheres=(1e-3, -2e-4), semi_diameter=1.8),
                 Surface(-0.05, 0.4, (1.6, 30.0), aspheres=(4e-3,)), Surface(0.1, 3.0, 1.45)], name="test lens")
    lens.to_json(tmp_path / "lens.json")
    back = Lens.from_json(tmp_path / "lens.json")
    assert back.name == "test lens" and back.surfaces == lens.surfaces and back.paraxial() == lens.paraxial()
    assert back.surfaces[2].aspheres == (4e-3, 0.0) and back.surfaces[2].glass == (1.6, 30.0) and back.surfaces[0].stop
    with pytest.raises(ValueError):
        Lens([Surface(0.1, 1.0), Surface(0.0, 5.0)])
