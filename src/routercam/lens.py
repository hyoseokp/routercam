"""Camera lens as a sequence of refracting surfaces traced by geometric rays, and its pupil seen from a sensor point.

Lengths of the lens are in mm, wavelengths and optical path differences in um, angles in degrees.  The axis z points toward
the sensor, which is the plane z = 0.  A ray direction is a unit vector (L, M, N) and (L, M) are its direction sines.
Everything is float64 torch on the CPU and differentiable with respect to the lens variables (Lens.variables).

The object is at infinity, or on the plane that the lens is focused on (Lens.focus): the whole lens then moves away from
the sensor, as the lens of a phone camera does, and the rays of a field point start at a point of that plane.

One scene point sends a beam into the lens.  A ray of it that reaches the sensor at P with direction d, after the optical
path length OPL from a wavefront of the beam in front of the lens, is a plane wave whose phase at the sensor point r0 is k0 W with
W = OPL + d . (r0 - P).  r0 is where the chief ray (through the center of the stop) of the reference wavelength lands, and
the optical path difference of a direction is W minus W of the chief ray of the same wavelength.  It is zero for a perfect
lens focused on the sensor, and -dz (1 - N) if the sensor is then moved away from the lens by dz.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import torch

LINE_D, LINE_F, LINE_C = 0.5875618, 0.4861327, 0.6562725      # um, the lines that define nd and vd
GLASSES = {"N-BK7": (1.5168, 64.17), "N-SF2": (1.64769, 33.82), "F2": (1.62004, 36.37), "N-SK16": (1.62041, 60.32),
           "fused silica": (1.45846, 67.82), "PMMA": (1.4918, 57.44), "polycarbonate": (1.5855, 29.91),
           "cyclo-olefin": (1.531, 56.0)}             # (nd, vd)
FOCUS_WL = 0.54         # um, the wavelength of the paraxial image that Lens.focus keeps on the sensor
NEWTON = 12             # steps of the ray-surface intersection
PHONE = {"sensor diagonal (mm)": (4.0, 17.0), "f-number": (1.4, 2.8), "entrance pupil diameter (mm)": (1.0, 5.0),
         "largest element over the sensor diagonal": (0.3, 1.0), "length over the sensor diagonal": (0.5, 1.2),
         "chief-ray angle at the corner (deg)": (0.0, 40.0)}      # ranges of the main cameras of phones (phone_sizes)
DEGREE = 8              # total degree of the polynomials in the direction sines
EVEN = [(i, j) for j in range(0, DEGREE + 1, 2) for i in range(DEGREE + 1 - j)]     # exponents (meridional, sagittal)
ODD = [(i, j + 1) for j in range(0, DEGREE, 2) for i in range(DEGREE - j)]
F64 = torch.float64


@dataclasses.dataclass
class Surface:
    """One refracting surface, z = c r^2 / (1 + sqrt(1 - (1 + k) c^2 r^2)) + a4 r^4 + a6 r^6 + ... from its vertex."""
    curvature: float          # 1/mm, 0 for a plane (radius = 1 / curvature)
    thickness: float          # mm, axial distance to the next surface (for the last surface: to the sensor)
    glass: object = "air"     # medium after the surface: "air", a number (constant index), a name of GLASSES, or (nd, vd)
    conic: float = 0.0
    aspheres: tuple = ()      # even asphere coefficients of r^4, r^6, ... (mm^-3, mm^-5, ...)
    semi_diameter: float = float("inf")   # mm, clear aperture: rays beyond it are vignetted
    stop: bool = False        # the aperture stop (exactly one surface; its semi_diameter is the stop radius)


def _basis(a, b, exponents):
    """Monomials a^i b^j for (i, j) in exponents, [n, terms]."""
    pa, pb = [torch.ones_like(a)], [torch.ones_like(b)]
    for _ in range(DEGREE):
        pa.append(pa[-1] * a)
        pb.append(pb[-1] * b)
    return torch.stack([pa[i] * pb[j] for i, j in exponents], -1)


def _lstsq(A, y):
    """Least-squares solution of A x = y by QR (differentiable)."""
    q, r = torch.linalg.qr(A)
    return torch.linalg.solve_triangular(r, (q.T @ y)[:, None], upper=True)[:, 0]


class Lens:
    """A rotationally symmetric lens: surfaces in the order the light meets them, the last thickness reaching the sensor."""

    def __init__(self, surfaces, name=""):
        surfaces = list(surfaces)
        if sum(bool(s.stop) for s in surfaces) != 1:
            raise ValueError("exactly one surface must be the stop")
        self.name = name
        self.object_distance = math.inf       # mm in front of the sensor: the plane the lens is focused on (focus)
        self.glasses = [tuple(s.glass) if isinstance(s.glass, (list, tuple)) else s.glass for s in surfaces]
        self.istop = [bool(s.stop) for s in surfaces].index(True)
        self.semi_diameter = torch.tensor([s.semi_diameter for s in surfaces], dtype=F64)
        if not math.isfinite(surfaces[self.istop].semi_diameter):
            raise ValueError("the stop needs a finite semi_diameter")
        na = max(len(s.aspheres) for s in surfaces)
        asph = [list(s.aspheres) + [0.0] * (na - len(s.aspheres)) for s in surfaces]
        self._v = {"curvature": torch.tensor([s.curvature for s in surfaces], dtype=F64),
                   "thickness": torch.tensor([s.thickness for s in surfaces], dtype=F64),
                   "conic": torch.tensor([s.conic for s in surfaces], dtype=F64),
                   "aspheres": torch.tensor(asph, dtype=F64).reshape(len(surfaces), na)}

    @property
    def surfaces(self):
        """The surfaces with the present values of the variables."""
        v = {k: x.detach().tolist() for k, x in self._v.items()}
        return [Surface(v["curvature"][i], v["thickness"][i], g, v["conic"][i], tuple(v["aspheres"][i]),
                        float(self.semi_diameter[i]), i == self.istop) for i, g in enumerate(self.glasses)]

    @classmethod
    def from_json(cls, path):
        """Lens from a file {"name": ..., "surfaces": [{fields of Surface}, ...]}."""
        d = json.loads(Path(path).read_text())
        surfaces = [Surface(**{k: tuple(x) if isinstance(x, list) else x for k, x in s.items()}) for s in d["surfaces"]]
        return cls(surfaces, d.get("name", ""))

    def to_json(self, path):
        """Write the lens; fields at their default are left out."""
        default = {f.name: f.default for f in dataclasses.fields(Surface) if f.default is not dataclasses.MISSING}
        rows = [{k: x for k, x in dataclasses.asdict(s).items() if k not in default or x != default[k]}
                for s in self.surfaces]
        Path(path).write_text(json.dumps({"name": self.name, "surfaces": rows}, indent=1))

    def variables(self, names=("curvature", "thickness", "conic", "aspheres")):
        """Leaf tensors with requires_grad that the tracer uses from now on: {"curvature": [S], "thickness": [S],
        "conic": [S], "aspheres": [S, coefficients]} for the names asked; the others become constants."""
        for k in self._v:
            self._v[k] = self._v[k].detach().clone().requires_grad_(k in names)
        return {k: self._v[k] for k in names}

    @staticmethod
    def index(glass, wl_um):
        """Refractive index at wl_um (um, number or tensor).  A glass given by (nd, vd) follows n = A + B / wl^2 through
        nd and vd = (nd - 1) / (nF - nC)."""
        if isinstance(glass, str):
            if glass == "air":
                return 1.0
            glass = GLASSES[glass]
        if isinstance(glass, (int, float)):
            return float(glass)
        nd, vd = glass
        b = (nd - 1.0) / (vd * (LINE_F ** -2 - LINE_C ** -2))
        return nd + b * (wl_um ** -2 - LINE_D ** -2)

    def focus(self, distance=math.inf):
        """Focus on the object plane at `distance` (mm in front of the sensor; inf: the lens as it is written).  The whole
        lens moves away from the sensor by the shift that keeps the paraxial image of that plane (at FOCUS_WL) where the
        paraxial image of infinity is, and the rays of a field point start at a point of the plane.  Returns the shift
        (mm); ValueError if no position of the lens images the plane on the sensor."""
        before, self.object_distance = self.object_distance, float(distance)
        try:
            with torch.no_grad():
                return float(self._shift())
        except ValueError:
            self.object_distance = before
            raise

    def _shift(self):
        """Shift of the lens away from the sensor (mm) for the present object distance, differentiable: zero of
        shift - (l'(D - length - shift) - l'(inf)), with l'(s) the paraxial image distance behind the last surface of an
        object s in front of the first, by Newton steps; the last one carries the derivatives."""
        if not math.isfinite(self.object_distance):
            return torch.zeros((), dtype=F64)
        _, yl, nu, n = self._paraxial(FOCUS_WL)
        room = self.object_distance - self._v["thickness"].sum()

        def step(shift):
            s = room - shift
            den = nu[0] * s + nu[1]
            g = shift + n * (yl[0] * s + yl[1]) / den - n * yl[0] / nu[0]
            return shift - g / (1.0 + n * (yl[0] * nu[1] - nu[0] * yl[1]) / den ** 2)

        with torch.no_grad():
            shift = torch.zeros((), dtype=F64)
            for _ in range(60):
                new = step(shift)
                done = bool((new - shift).abs() < 1e-13)
                shift = new
                if done or not bool(torch.isfinite(shift)):
                    break
            if not done or float(room - shift) <= 0.0 or float(shift) < 0.0:
                raise ValueError(f"the lens cannot focus on a plane {self.object_distance:g} mm in front of the sensor")
        return step(shift)

    def focus_state(self):
        """Paraxial data of the present focus (at FOCUS_WL): distance (mm in front of the sensor, inf), shift (mm, the
        lens away from the sensor), magnification (image size over object size, negative: inverted) and working_fno
        (1 / (2 n u) of the marginal ray from the object)."""
        with torch.no_grad():
            shift = float(self._shift())
            ys, _, nu, _ = self._paraxial(FOCUS_WL)
            inv = 0.0 if not math.isfinite(self.object_distance) else \
                1.0 / (self.object_distance - float(self._v["thickness"].sum()) - shift)
            u = float(nu[0] + nu[1] * inv)
            fno = abs(float(ys[0] + ys[1] * inv) / (2.0 * float(self.semi_diameter[self.istop]) * u))
        return dict(distance=self.object_distance, shift=shift, magnification=inv / u, working_fno=fno)

    def _vertices(self):
        """z of the surface vertices (mm, negative: in front of the sensor), at the present focus."""
        t = self._v["thickness"]
        return -torch.flip(torch.cumsum(torch.flip(t, [0]), 0), [0]) - self._shift()

    def _trace(self, o, d, wl_um, last=None):
        """Rays from o [n, 3] along d [n, 3] through the surfaces 0 .. last, or through all of them and on to the sensor.
        wl_um: a number or one wavelength per ray.  Returns the point, the direction, the optical path length (mm), geom
        (the ray met every surface and was refracted), clear (it is inside every clear aperture other than the stop) and
        its (x, y) on the stop surface.  A ray that is lost goes on along the axis, so that every number stays finite."""
        c, k, asph = self._v["curvature"], self._v["conic"], self._v["aspheres"]
        zv = self._vertices()
        ez = torch.tensor([0.0, 0.0, 1.0], dtype=F64)
        geom = d[:, 2] > 0
        d = torch.where(geom[:, None], d, ez)
        clear = torch.ones_like(geom)
        opl = torch.zeros_like(o[:, 0])
        n1, stop_xy = 1.0, None
        for i in range(len(self.glasses) if last is None else last + 1):

            def sag(r2):
                """Sag and its derivative with respect to r^2."""
                q = torch.sqrt(torch.clamp(1.0 - (1.0 + k[i]) * c[i] ** 2 * r2, min=1e-12))
                z, dz = c[i] * r2 / (1.0 + q), c[i] / (2.0 * q)
                for j in range(asph.shape[1]):
                    z = z + asph[i, j] * r2 ** (j + 2)
                    dz = dz + (j + 2) * asph[i, j] * r2 ** (j + 1)
                return z, dz

            def miss(t):
                """Distance of the ray point at t from the surface along z, and its derivative with respect to t."""
                p = o + t[:, None] * d
                z, dz = sag(p[:, 0] ** 2 + p[:, 1] ** 2)
                df = d[:, 2] - 2.0 * dz * (p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1])
                return p[:, 2] - zv[i] - z, torch.where(df.abs() > 1e-9, df, torch.ones_like(df))

            with torch.no_grad():                 # Newton steps; the last one, below, carries the derivatives
                t = torch.zeros_like(o[:, 2])     # from the last point: from the vertex plane, a ray far from the axis
                                                  # can end on a second crossing beyond the rim of a curled surface
                for _ in range(NEWTON - 1):
                    f, df = miss(t)
                    if not bool((f.abs() > 1e-13).any()):
                        break
                    t = t - f / df
                t = torch.where(torch.isfinite(t) & (t.abs() < 1e6), t, torch.zeros_like(t))
            f, df = miss(t)
            t = t - f / df
            p = o + t[:, None] * d
            r2 = p[:, 0] ** 2 + p[:, 1] ** 2
            z, dz = sag(r2)
            hit = ((p[:, 2] - zv[i] - z).abs() < 1e-9) & ((1.0 + k[i]) * c[i] ** 2 * r2 < 1.0)
            if i == self.istop:
                stop_xy = p[:, :2]
            else:
                clear = clear & (r2 <= self.semi_diameter[i] ** 2 * (1.0 + 1e-9))
            n2 = self.index(self.glasses[i], wl_um)
            g = torch.stack([-2.0 * dz * p[:, 0], -2.0 * dz * p[:, 1], torch.ones_like(dz)], 1)
            g = g / g.norm(dim=1, keepdim=True)                       # unit normal, toward the sensor
            mu = torch.as_tensor(n1 / n2, dtype=F64)
            ci = (d * g).sum(1)
            s2 = 1.0 - mu ** 2 * (1.0 - ci ** 2)
            dn = mu.unsqueeze(-1) * d + (torch.sqrt(torch.clamp(s2, min=1e-12)) - mu * ci).unsqueeze(-1) * g
            opl = opl + n1 * t
            geom = geom & hit & (s2 > 0) & (ci > 0)
            o = torch.where(geom[:, None], p, torch.stack([zv[i] * 0, zv[i] * 0, zv[i]]).detach())
            d = torch.where(geom[:, None], dn, ez)
            n1 = n2
        if last is None:
            t = -o[:, 2] / d[:, 2]
            o = o + t[:, None] * d
            opl = opl + n1 * t
        return o, d, opl, geom, clear, stop_xy

    def trace(self, origin, direction, wl_um):
        """Rays from origin [n, 3] (mm, z = 0 at the sensor) with unit direction [n, 3], starting in front of the first
        surface, to the sensor plane.  Returns the point on the sensor [n, 3], the direction [n, 3], the optical path
        length [n] (mm) and valid [n]: inside every clear aperture, no total internal reflection, every surface met."""
        o, d = torch.as_tensor(origin, dtype=F64), torch.as_tensor(direction, dtype=F64)
        p, d, opl, geom, clear, sxy = self._trace(o, d, wl_um)
        in_stop = (sxy ** 2).sum(1) <= self.semi_diameter[self.istop] ** 2 * (1.0 + 1e-9)
        return p, d, opl, geom & clear & in_stop

    def outline(self, points=25):
        """Geometry for drawings: z of the surface vertices [S] (mm, the sensor at 0) and, for every surface, radii
        [points] from 0 to its clear semi-diameter (1.3 stop radii where it has none) and the sag there, [S, points]."""
        c, k, asph = (self._v[n].detach() for n in ("curvature", "conic", "aspheres"))
        r_stop = float(self.semi_diameter[self.istop])
        radii, sags = [], []
        for i in range(len(self.glasses)):
            sd = float(self.semi_diameter[i])
            r = torch.linspace(0.0, sd if math.isfinite(sd) else 1.3 * r_stop, points, dtype=F64)
            r2 = r * r
            z = c[i] * r2 / (1.0 + torch.sqrt(torch.clamp(1.0 - (1.0 + k[i]) * c[i] ** 2 * r2, min=0.0)))
            for j in range(asph.shape[1]):
                z = z + asph[i, j] * r2 ** (j + 2)
            radii.append(r)
            sags.append(z)
        return self._vertices().detach(), torch.stack(radii), torch.stack(sags)

    def ray_paths(self, image_height, stop_xy, wl_um=0.54, wl_ref_um=0.54):
        """Paths for drawings of rays of the beam that is focused at image_height (mm, on the +x axis): the rays that
        meet the stop surface at stop_xy [n, 2] (mm).  Returns the points [n, S + 2, 3] (the plane of the first vertex,
        every surface, the sensor), valid [n] (the ray passes every aperture) and the field angle (deg)."""
        with torch.no_grad():
            theta, xc, _ = self._chief(float(image_height), wl_ref_um)
            t = torch.as_tensor(stop_xy, dtype=F64).reshape(-1, 2)
            x, y, found = self._aim(theta, t[:, 0], t[:, 1], wl_um, xc)
            o, d = self._start(x, y, torch.tensor(theta, dtype=F64))
            pts = [o] + [self._trace(o, d, wl_um, last=i)[0] for i in range(len(self.glasses))]
            p, _, _, valid = self.trace(o, d, wl_um)
        return torch.stack(pts + [p], 1), valid & found, math.degrees(theta)

    def _paraxial(self, wl_um):
        """Two paraxial rays, one of height 1 parallel to the axis and one of height 0 and slope 1 at the first surface:
        their heights at the stop [2] and at the last surface [2], index times slope behind it [2], and that index."""
        c, t = self._v["curvature"], self._v["thickness"]
        y, nu, n = torch.tensor([1.0, 0.0], dtype=F64), torch.tensor([0.0, 1.0], dtype=F64), 1.0
        for i, glass in enumerate(self.glasses):
            if i == self.istop:
                ys = y
            n2 = self.index(glass, wl_um)
            nu = nu - y * (n2 - n) * c[i]
            yl, y, n = y, y + nu / n2 * t[i], n2
        return ys, yl, nu, n

    def paraxial(self, wl_um=0.5876):
        """Paraxial data at wl_um: efl, bfl (last surface to the focus) in mm, fno (image-space working f-number
        1 / (2 n u) of the marginal ray), entrance_pupil_position (mm from the first vertex, positive toward the
        sensor) and entrance_pupil_diameter (mm)."""
        ys, yl, nu, n = self._paraxial(wl_um)
        r = float(self.semi_diameter[self.istop])
        a, b = float(ys[0]), float(ys[1])
        return dict(efl=-1.0 / float(nu[0]), bfl=-float(yl[0]) * n / float(nu[0]), fno=abs(a / (2.0 * r * float(nu[0]))),
                    entrance_pupil_position=b / a, entrance_pupil_diameter=2.0 * r / abs(a))

    def _start(self, x, y, theta):
        """Origins on the plane of the first vertex and directions of rays of the beam at the field angle theta (rad): a
        collimated beam, or the rays from the point of the object plane that the first vertex sees under theta."""
        z0 = float(self._vertices().detach()[0])
        zero = torch.zeros_like(x)
        o = torch.stack([x, y, zero + z0], 1)
        if not math.isfinite(self.object_distance):
            return o, torch.stack([zero + torch.sin(theta), zero, zero + torch.cos(theta)], 1)
        dist = self.object_distance + z0
        v = torch.stack([x + dist * torch.tan(theta), y, zero + dist], 1)
        return o, v / v.norm(dim=1, keepdim=True)

    def _lead(self, x, y, theta):
        """Optical path (mm) to the origins of _start from the wavefront of the beam through the first vertex."""
        if not math.isfinite(self.object_distance):
            return x * torch.sin(theta)
        dist = self.object_distance + float(self._vertices().detach()[0])
        t = dist * torch.tan(theta)                     # |origin - object| - |vertex - object|, without the cancellation
        return (x * x + y * y + 2.0 * x * t) / (torch.sqrt((x + t) ** 2 + y ** 2 + dist ** 2) + dist / torch.cos(theta))

    def object_point(self, field_angle_deg):
        """The object point (x, 0, z) (mm) of the field angle, or None for an object at infinity."""
        if not math.isfinite(self.object_distance):
            return None
        dist = self.object_distance + float(self._vertices().detach()[0])
        return -dist * math.tan(math.radians(field_angle_deg)), 0.0, -self.object_distance

    def _chief_miss(self, theta, x, wl_um):
        """x on the stop and x on the sensor of meridional rays that start at height x under the field angle theta."""
        p, _, _, geom, _, sxy = self._trace(*self._start(x, torch.zeros_like(x), theta), wl_um)
        return sxy[:, 0], p[:, 0], geom

    def _chief(self, image_height, wl_um):
        """Chief ray that lands at image_height: its field angle (rad), its height on the plane of the first vertex (mm)
        and the Jacobian [2, 2] of (x on the stop, x on the sensor) with respect to the two."""
        ys, _, nu, _ = self._paraxial(wl_um)
        r = float(self.semi_diameter[self.istop])
        step = torch.tensor([1e-6, 1e-6 * r], dtype=F64)
        with torch.no_grad():
            th = math.atan(-image_height * float(nu[0]))
            z = torch.tensor([th, -float(ys[1] / ys[0]) * math.tan(th)], dtype=F64)
            for _ in range(40):
                pts = z + torch.cat([torch.zeros(1, 2, dtype=F64), torch.diag(step), -torch.diag(step)])
                xs, xp, geom = self._chief_miss(pts[:, 0], pts[:, 1], wl_um)
                if not bool(geom.all()):
                    break
                res = torch.stack([xs[0], xp[0] - image_height])
                jac = torch.stack([xs[1:3] - xs[3:5], xp[1:3] - xp[3:5]]) / (2.0 * step)
                if float(res.abs().max()) < 1e-11:
                    return float(z[0]), float(z[1]), jac
                z = z - torch.linalg.solve(jac, res)
        raise ValueError(f"no chief ray lands at the image height {image_height} mm")

    def field_angle(self, image_height, wl_um=0.5876):
        """Object field angle (deg, seen from the first vertex) whose chief ray lands at image_height (mm)."""
        return math.degrees(self._chief(image_height, wl_um)[0])

    def chief_ray_angle(self, image_height, wl_um=0.54):
        """Chief-ray angle at the sensor (deg from its normal) of the point at image_height (mm), at the present focus."""
        with torch.no_grad():
            theta, xc, _ = self._chief(float(image_height), wl_um)
            one = torch.ones(1, dtype=F64)
            d = self._trace(*self._start(xc * one, 0.0 * one, theta * one), wl_um)[1]
        return math.degrees(math.asin(float(d[0, 0])))

    def _aim(self, theta, tx, ty, wl_um, x0):
        """Start points (x, y) on the plane of the first vertex of rays of the beam at the field angle theta that meet the
        stop surface at (tx, ty) (mm), by Newton steps from the chief ray, which starts at (x0, 0), and whether each was
        found.  A ray that is lost on the way is pulled back toward the chief ray."""
        e = 1e-6 * float(self.semi_diameter[self.istop])
        n = tx.numel()
        th = torch.as_tensor(theta, dtype=F64)
        wl3 = wl_um.repeat(3) if torch.is_tensor(wl_um) else wl_um
        home = torch.stack([x0 + torch.zeros_like(tx), torch.zeros_like(tx)], 1)
        xy, target = home.clone(), torch.stack([tx, ty], 1)
        for it in range(25):
            x = torch.cat([xy[:, 0], xy[:, 0] + e, xy[:, 0]])
            y = torch.cat([xy[:, 1], xy[:, 1], xy[:, 1] + e])
            p, _, _, geom, _, _ = self._trace(*self._start(x, y, th), wl3, last=self.istop)
            ok = geom.reshape(3, n).all(0)
            s = p[:, :2].reshape(3, n, 2)
            res = s[0] - target
            found = ok & (res.abs().amax(1) < 1e-10)
            if bool(found.all()) or it == 24:
                break
            j = torch.stack([s[1] - s[0], s[2] - s[0]], 2) / e                       # [n, 2, 2], d(stop) / d(start)
            det = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
            det = torch.where(det.abs() > 1e-12, det, torch.ones_like(det))
            dx = (j[:, 1, 1] * res[:, 0] - j[:, 0, 1] * res[:, 1]) / det
            dy = (j[:, 0, 0] * res[:, 1] - j[:, 1, 0] * res[:, 0]) / det
            xy = torch.where(ok[:, None], xy - torch.stack([dx, dy], 1), 0.5 * (xy + home))
        return xy[:, 0], xy[:, 1], found

    def field(self, image_height, wavelengths_um, wl_ref_um=0.54, rays=33):
        """Pupil seen from the sensor point (image_height, 0) (mm, image_height >= 0) at the wavelengths (um): the field
        angle is the one whose chief ray of wl_ref_um lands there, and rays x rays rays on a square grid over the stop
        give the optical path difference and the stop coordinates as polynomials of the direction sines.  The medium in
        front of the sensor is air.  ValueError if no chief ray reaches the point or too few rays pass."""
        wl = torch.cat([torch.tensor([wl_ref_um], dtype=F64), torch.as_tensor(wavelengths_um, dtype=F64).reshape(-1)])
        nw, r = len(wl), float(self.semi_diameter[self.istop])
        g = torch.linspace(-1.0, 1.0, rays, dtype=F64)
        px, py = torch.meshgrid(g, g, indexing="ij")
        rho = torch.hypot(px, py)
        node = rho <= 1.0 + 3.0 / (rays - 1)          # the stop and a rim of one and a half grid steps around it
        in_stop = rho[node] <= 1.0 + 1e-9
        with torch.no_grad():
            theta0, xc, jac = self._chief(float(image_height), wl_ref_um)
            xw = self._aim(theta0, torch.zeros(nw, dtype=F64), torch.zeros(nw, dtype=F64), wl, xc)[0]
            ox, oy, found = self._aim(theta0, px[node] * r, py[node] * r, wl_ref_um, xc)
            e = 1e-6 * r
            th = torch.full((2 * nw,), theta0, dtype=F64)
            xs, _, _ = self._chief_miss(th, torch.cat([xw + e, xw - e]), wl.repeat(2))
            slope = (xs[:nw] - xs[nw:]) / (2.0 * e)
        # one Newton step with the derivatives: the field angle and the chief rays follow the lens variables
        one = torch.ones(1, dtype=F64)
        xs, xp, _ = self._chief_miss(theta0 * one, xc * one, wl_ref_um)
        theta = theta0 - torch.linalg.solve(jac, torch.stack([xs[0], xp[0] - image_height]))[0]
        xs, _, _ = self._chief_miss(theta * torch.ones(nw, dtype=F64), xw, wl)
        xw = xw - xs / slope
        m = int(node.sum())
        x = torch.cat([xw[:, None], ox.expand(nw, m)], 1)
        y = torch.cat([torch.zeros(nw, 1, dtype=F64), oy.expand(nw, m)], 1)
        o, d = self._start(x.reshape(-1), y.reshape(-1), theta)
        p, d, opl, geom, clear, _ = self._trace(o, d, wl[:, None].expand(nw, m + 1).reshape(-1))
        r0 = torch.tensor([float(image_height), 0.0, 0.0], dtype=F64)
        w = (self._lead(x.reshape(-1), y.reshape(-1), theta) + opl + (d * (r0 - p)).sum(1)).reshape(nw, m + 1)
        opd = (w[:, 1:] - w[:, :1]) * 1000.0
        sl, sm = d[:, 0].reshape(nw, m + 1), d[:, 1].reshape(nw, m + 1)
        geom = geom.reshape(nw, m + 1)[:, 1:] & found
        ok = geom & clear.reshape(nw, m + 1)[:, 1:]
        valid = ok[0] & in_stop
        if int(valid.sum()) < 2 * len(EVEN):
            raise ValueError(f"the pupil at the image height {image_height} mm is closed")
        chief = float(sl[0, 0])
        extent = float(torch.hypot(sl[0, 1:] - chief, sm[0, 1:])[valid].max())
        a, b = (sl[:, 1:] - chief) / extent, sm[:, 1:] / extent
        opd_coef = torch.stack([_lstsq(_basis(a[i][ok[i]], b[i][ok[i]], EVEN), opd[i][ok[i]]) for i in range(1, nw)])
        with torch.no_grad():
            a0, b0, sel = a[0], b[0], ok[0]
            cx = _lstsq(_basis(a0[sel], b0[sel], EVEN), px[node][sel])
            cy = _lstsq(_basis(a0[sel], b0[sel], ODD), py[node][sel])
            # area: every ray stands for an equal share of the stop, mapped to direction sines by polynomials of the
            # stop coordinates
            qx, qy, h = px[node], py[node], 1e-5
            fa = _lstsq(_basis(qx[sel], qy[sel], EVEN), a0[sel])
            fb = _lstsq(_basis(qx[sel], qy[sel], ODD), b0[sel])
            vx, vy = qx[valid], qy[valid]
            dax = (_basis(vx + h, vy, EVEN) - _basis(vx - h, vy, EVEN)) @ fa / (2 * h)
            day = (_basis(vx, vy + h, EVEN) - _basis(vx, vy - h, EVEN)) @ fa / (2 * h)
            dbx = (_basis(vx + h, vy, ODD) - _basis(vx - h, vy, ODD)) @ fb / (2 * h)
            dby = (_basis(vx, vy + h, ODD) - _basis(vx, vy - h, ODD)) @ fb / (2 * h)
            cell = math.pi / int(in_stop.sum()) * extent ** 2 * (dax * dby - day * dbx).abs()
            open_, grid = torch.zeros(rays, rays, dtype=torch.bool), torch.zeros(2, rays, rays, dtype=F64)
            open_[node], grid[0][node], grid[1][node] = ok[0], a0, b0
        return FieldPupil(math.degrees(math.asin(chief)), extent, float(cell.sum()), opd_coef, cx, cy, open_, grid)


class FieldPupil:
    """Pupil of a lens seen from the sensor point at image height h >= 0 on the +x axis.

    cra_deg: chief-ray angle at the sensor (deg from the sensor normal) at the reference wavelength; chief: direction sines
    (L, M) = (sin cra, 0) of the chief ray; extent: largest |direction sines - chief| over the rays that pass; area: area of
    the pupil in direction-sine space at the reference wavelength (the relative illumination of the field point is its
    area over the area on the axis).  The optical path difference of each wavelength and the stop coordinates are
    polynomials of total degree 8 in (direction sines - chief) / extent, fitted to the traced rays."""

    def __init__(self, cra_deg, extent, area, opd_coef, stop_x, stop_y, open_, grid):
        self.cra_deg, self.extent, self.area = cra_deg, extent, area
        self.chief = (math.sin(math.radians(cra_deg)), 0.0)
        self._opd, self._px, self._py, self._open, self._grid = opd_coef, stop_x, stop_y, open_, grid

    def sample(self, sx, sy, azimuth_deg=0.0):
        """Plane waves with direction sines sx, sy [n] (numpy or torch) at the field point h (cos az, sin az) of the sensor.
        Returns inside [n] (bool: the direction passes the stop and every clear aperture), opd_um [wavelength, n] (optical
        path difference, um, 0 outside; differentiable in the lens variables) and weight [n] (1 inside: a lossless lens
        keeps the radiance, so that the power on a sensor area from a cell of direction sines is radiance x d sx d sy;
        0 outside)."""
        sx, sy = torch.as_tensor(sx, dtype=F64), torch.as_tensor(sy, dtype=F64)
        ca, sa = math.cos(math.radians(azimuth_deg)), math.sin(math.radians(azimuth_deg))
        a = (sx * ca + sy * sa - self.chief[0]) / self.extent
        b = (-sx * sa + sy * ca) / self.extent
        with torch.no_grad():
            px, py = _basis(a, b, EVEN) @ self._px, _basis(a, b, ODD) @ self._py
            m = self._open.shape[0]
            ix = torch.clamp(torch.round((px + 1.0) * (m - 1) / 2.0), 0, m - 1).long()
            iy = torch.clamp(torch.round((py + 1.0) * (m - 1) / 2.0), 0, m - 1).long()
            # the traced ray nearest in stop coordinates must pass, and its direction must be the one asked within three
            # grid steps, which excludes directions where the polynomials extrapolate
            near = torch.hypot(a - self._grid[0, ix, iy], b - self._grid[1, ix, iy]) <= 6.0 / (m - 1)
            inside = (px ** 2 + py ** 2 <= 1.0 + 1e-6) & self._open[ix, iy] & near
        opd = (_basis(a, b, EVEN) @ self._opd.T).T * inside
        return inside, opd, inside.to(F64)


class IdealPupil:
    """Pupil of a perfect lens with a plane circular stop, seen off axis: an ellipse around the chief ray, no aberration."""

    def __init__(self, cra_deg, na, n_wl):
        c = math.cos(math.radians(cra_deg))
        self.cra_deg, self.na, self.n_wl = cra_deg, na, n_wl
        self.chief = (math.sin(math.radians(cra_deg)), 0.0)
        self.extent = na * c
        self.area = math.pi * na ** 2 * c ** 4

    def sample(self, sx, sy, azimuth_deg=0.0):
        """As FieldPupil.sample.  A direction is inside if (u_par / (na cos^3 cra))^2 + (u_perp / (na cos cra))^2 <= 1,
        with u_par and u_perp its offset from the chief ray along the tilt and across it."""
        sx, sy = torch.as_tensor(sx, dtype=F64), torch.as_tensor(sy, dtype=F64)
        ca, sa = math.cos(math.radians(azimuth_deg)), math.sin(math.radians(azimuth_deg))
        c = math.cos(math.radians(self.cra_deg))
        inside = torch.hypot((sx * ca + sy * sa - self.chief[0]) / c ** 3, (-sx * sa + sy * ca) / c) <= self.na + 1e-9
        return inside, torch.zeros(self.n_wl, sx.numel(), dtype=F64), inside.to(F64)


class IdealLens:
    """Perfect lens of focal length efl (mm) and f-number fno with a plane circular stop at stop_to_sensor (mm) in front of
    the sensor: chief-ray angle atan(image_height / stop_to_sensor), numerical aperture 1 / (2 fno) on the axis."""

    def __init__(self, efl, fno, stop_to_sensor=None):
        self.efl, self.fno = efl, fno
        self.stop_to_sensor = efl if stop_to_sensor is None else stop_to_sensor

    def field(self, image_height, wavelengths_um, wl_ref_um=0.54, rays=33):
        """Pupil seen from the sensor point at image_height (mm), as Lens.field; wl_ref_um and rays have no effect."""
        n_wl = torch.as_tensor(wavelengths_um, dtype=F64).numel()
        return IdealPupil(math.degrees(math.atan(image_height / self.stop_to_sensor)), 1.0 / (2.0 * self.fno), n_wl)


def phone_sizes(lens, half_diagonal_mm):
    """Sizes of a lens with its sensor against the ranges of phone cameras: [(name, value, low, high), ...] for the
    names of PHONE.  A value outside its range marks a lens that is not a phone lens, or a sensor that does not match
    it; the chief-ray angle is nan if no chief ray reaches the corner."""
    par, diagonal = lens.paraxial(), 2.0 * half_diagonal_mm
    clear = [float(s) for s in lens.semi_diameter if math.isfinite(float(s))]
    before, cra = lens.object_distance, math.nan
    lens.focus()
    try:
        cra = lens.chief_ray_angle(half_diagonal_mm)
    except ValueError:
        pass
    lens.focus(before)
    values = [diagonal, par["fno"], par["entrance_pupil_diameter"], 2.0 * max(clear) / diagonal,
              sum(s.thickness for s in lens.surfaces) / diagonal, cra]
    return [(name, value, *PHONE[name]) for name, value in zip(PHONE, values)]


def example_phone():
    """Phone lens of six plastic aspheric elements behind a stop at the front: focal length 5.1 mm, f/2.3, a field of
    83 deg on a sensor of half diagonal 3.83 mm.  It is the cellphone lens of 80 deg of the DeepLens project
    (github.com/vccimaging/DeepLens, Apache License 2.0), with the surfaces that carry a coefficient of r^2 written as
    parabolas (lensdesign.read_surfaces)."""
    return Lens.from_json(Path(__file__).parent / "phone6.json")


def ideal_lens(efl, fno, stop_to_sensor=None):
    """Perfect lens with the pupil of routercam.pupil.pupil_grid; same field(...) and sample(...) as a Lens."""
    return IdealLens(efl, fno, stop_to_sensor)


def example_doublet():
    """Cemented achromat, N-BK7 in front of N-SF2: focal length 25 mm, f/4, stop on the first surface.  Designed from the
    thin-lens achromat with an equiconvex crown by L-BFGS on the three curvatures and the distance to the sensor, for the
    mean squared optical path difference on the axis at 0.45, 0.55 and 0.65 um with the focal length held.  RMS optical
    path difference over the pupil (about its mean) 0.006, 0.003 and 0.008 um on the axis at these wavelengths; 0.09 um
    at the image height 0.5 mm (chief-ray angle 1.1 deg), mostly coma."""
    return Lens([Surface(0.079071, 2.5, "N-BK7", semi_diameter=3.125, stop=True),
                 Surface(-0.08846, 1.2, "N-SF2", semi_diameter=3.6),
                 Surface(-0.016842, 22.7517, semi_diameter=3.6)], name="cemented doublet 25 mm f/4")


def example_triplet():
    """Cooke-type triplet, N-SK16, N-SF2, N-SK16, with the stop behind the middle lens: focal length 5 mm, f/4, image
    heights up to 1.8 mm (chief-ray angle 20 deg) without vignetting.  Designed from the thin-lens triplet with equal
    spacings (Petzval sum 0.35 of the power, no axial and no lateral color) by damped least squares on the six curvatures,
    the two air spaces and the distance to the sensor, for the optical path difference at four image heights and 0.45, 0.55
    and 0.65 um with the focal length held.  RMS optical path difference over the pupil (about its mean) 0.04, 0.02 and
    0.01 um on the axis at these wavelengths and 0.06 to 0.08 um from the image height 0.9 mm to 1.8 mm."""
    return Lens([Surface(0.4163, 0.5, "N-SK16", semi_diameter=1.2), Surface(-0.03966, 0.5708, semi_diameter=1.12),
                 Surface(-0.4096, 0.25, "N-SF2", semi_diameter=0.62), Surface(0.494, 0.1, semi_diameter=0.52),
                 Surface(0.0, 0.2776, semi_diameter=0.4775, stop=True),
                 Surface(0.18559, 0.5, "N-SK16", semi_diameter=0.74), Surface(-0.51894, 4.1187, semi_diameter=0.84)],
                name="triplet 5 mm f/4")
