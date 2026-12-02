// The pixel at the selected sensor point in um: the layers of the stack as solids, the photodiode plane with the light
// on it, the silicon, and the plane waves of the pupil as rays, refracted at the top of the stack and on to the
// photodiode plane, which continued in SiO2 meet at the focus of the lens.
import * as THREE from 'three';
import { tag, dispose } from './viewport.js';

export const MATERIAL = {
  'SiN': { color: 0x2c7fb8 }, 'SiO2': { ghost: true, color: 0x9db7c9 }, 'air': { skip: true },
  'polymer': { color: 0xe9d98a, opacity: 0.6 }, 'dye R': { color: 0xd4443c, opacity: 0.85 },
  'dye G': { color: 0x3aa655, opacity: 0.85 }, 'dye B': { color: 0x3a5fd0, opacity: 0.85 }, 'grid': { color: 0x262b31 },
  'ARC': { color: 0x8a63c2, opacity: 0.35 }, 'Si': { color: 0x858c95 }, 'trench': { color: 0xd9b24c },
};
const SITE = [['R', 0.25, 0.25, 0xc8463e], ['G2', 0.75, 0.25, 0x3f9e58], ['G1', 0.25, 0.75, 0x3f9e58],
  ['B', 0.75, 0.75, 0x3c62c8]];

export function bytes(b64) {
  return Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
}

// Closed surface of the cells of an N x N map (index i along x) that carry `label`, between the heights zb and zt.
function solid(map, label, N, px, zb, zt) {
  const pos = [], nor = [];
  const quad = (a, b, c, d, n) => {
    pos.push(...a, ...b, ...c, ...a, ...c, ...d);
    for (let k = 0; k < 6; k++) nor.push(...n);
  };
  const at = (i, j) => i >= 0 && i < N && j >= 0 && j < N && map[i * N + j] === label;
  const runs = (on, fn) => {
    for (let j = 0; j < N;) {
      if (!on(j)) { j++; continue; }
      let j1 = j;
      while (j1 < N && on(j1)) j1++;
      fn(j * px, j1 * px);
      j = j1;
    }
  };
  for (let i = 0; i < N; i++) {
    const x0 = i * px, x1 = x0 + px;
    runs((j) => at(i, j), (y0, y1) => {
      quad([x0, y0, zt], [x1, y0, zt], [x1, y1, zt], [x0, y1, zt], [0, 0, 1]);
      quad([x0, y0, zb], [x0, y1, zb], [x1, y1, zb], [x1, y0, zb], [0, 0, -1]);
    });
  }
  for (let i = 0; i <= N; i++) {
    const c = i * px;
    runs((j) => at(i - 1, j) && !at(i, j), (a, b) => quad([c, a, zb], [c, b, zb], [c, b, zt], [c, a, zt], [1, 0, 0]));
    runs((j) => !at(i - 1, j) && at(i, j), (a, b) => quad([c, b, zb], [c, a, zb], [c, a, zt], [c, b, zt], [-1, 0, 0]));
    runs((j) => at(j, i - 1) && !at(j, i), (a, b) => quad([b, c, zb], [a, c, zb], [a, c, zt], [b, c, zt], [0, 1, 0]));
    runs((j) => !at(j, i - 1) && at(j, i), (a, b) => quad([a, c, zb], [b, c, zb], [b, c, zt], [a, c, zt], [0, -1, 0]));
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  return g;
}

function boxEdges(P, zb, zt, color, opacity) {
  const g = new THREE.EdgesGeometry(new THREE.BoxGeometry(P, P, zt - zb));
  const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
  l.position.set(P / 2, P / 2, (zb + zt) / 2);
  Object.assign(l.userData, { color, opacity });          // to return to after a selection
  return l;
}

export class MicroView {
  constructor(vp, onPickLayer) {
    this.vp = vp;
    this.opt = { explode: 0, section: false, sectionPos: 0.5, rays: true, map: true, repeat: false };
    this.hidden = new Set();
    this.clip = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    this.cell = new THREE.Group();          // the layers of one unit cell
    this.copies = new THREE.Group();        // its neighbors
    this.base = new THREE.Group();          // photodiode plane, silicon, site labels
    this.beam = new THREE.Group();
    this.cut = new THREE.Group();           // faces of the materials in the section plane
    vp.scene.add(this.cell, this.copies, this.base, this.beam, this.cut);
    this.groups = [];
    this.sites = [];                        // labels of the four sites
    this.selected = -1;
    this.wave = -1;
    vp.controls.addEventListener('change', () => this.showSites());
    const tip = this.tip = vp.el.querySelector('.tip');
    vp.renderer.domElement.addEventListener('pointermove', (e) => {
      if (e.buttons) {                                      // the view is dragged: no tip, and no ray cast
        tip.style.display = 'none';
        return;
      }
      const hit = vp.pick(e, this.groups);
      let o = hit && hit.object;
      while (o && o.userData.layer === undefined) o = o.parent;
      tip.style.display = o ? 'block' : 'none';
      if (o) tip.textContent = this.describe(o.userData.layer);
    });
    vp.renderer.domElement.addEventListener('pointerleave', () => { tip.style.display = 'none'; });
    vp.onClick((e) => {
      const hit = vp.pick(e, this.groups);
      let o = hit && hit.object;
      while (o && o.userData.layer === undefined) o = o.parent;
      if (o) onPickLayer(o.userData.layer);
    });
  }

  describe(k) {
    const l = this.stack.layers[k];
    const name = l.kind === 'router' ? `router layer ${l.index}` : this.layerName(k);
    const shift = l.shift ? `, moved ${(1000 * Math.hypot(...l.shift)).toFixed(0)} nm` : '';
    return `${name}: ${(1000 * l.thickness).toFixed(0)} nm, top at ${l.top.toFixed(3)} um${shift}`;
  }

  layerName(k) {
    const l = this.stack.layers[k];
    return l.kind === 'router' ? `router ${l.index}` : l.kind === 'arc' ? 'anti-reflection layer' : l.kind;
  }

  material(name, tone = 0) {
    const s = MATERIAL[name] || { color: 0x999999 };
    const color = new THREE.Color(s.color);
    if (tone) color.offsetHSL(0, 0, tone);
    return new THREE.MeshLambertMaterial({ color, transparent: s.opacity !== undefined, opacity: s.opacity ?? 1,
      side: THREE.DoubleSide, clippingPlanes: [this.clip], depthWrite: s.opacity === undefined });
  }

  // stack: the answer of /api/stack.
  setStack(stack) {
    dispose(this.cell);
    this.tip.style.display = 'none';                       // it named a layer of the stack before
    this.stack = stack;
    this.groups = [];
    this.maps = stack.layers.map((l) => (l.map ? bytes(l.map) : null));
    const P = stack.period, N = stack.grid, px = P / N, names = stack.materials.map((m) => m.name);
    const nRouter = stack.layers.filter((l) => l.kind === 'router').length;
    stack.layers.forEach((l, k) => {
      const g = new THREE.Group();
      g.userData.layer = k;
      const zt = l.top, zb = l.top - l.thickness;
      const tone = l.kind === 'router' ? 0.3 * (0.5 - (l.index - 1) / Math.max(1, nRouter - 1)) : 0;
      if (l.map) {
        const map = this.maps[k];
        for (const label of new Set(map)) {
          const s = MATERIAL[names[label]] || {};
          if (s.skip || s.ghost) continue;
          g.add(new THREE.Mesh(solid(map, label, N, px, zb, zt), this.material(names[label], tone)));
        }
        g.add(boxEdges(P, zb, zt, 0x5d6b78, 0.25));
      } else {
        const s = MATERIAL[names[l.label]] || {};
        if (!s.skip && !s.ghost) {
          const m = new THREE.Mesh(new THREE.BoxGeometry(P, P, l.thickness), this.material(names[l.label]));
          m.position.set(P / 2, P / 2, (zb + zt) / 2);
          g.add(m);
        }
        g.add(boxEdges(P, zb, zt, 0x5d6b78, s.ghost ? 0.45 : 0.25));
      }
      this.cell.add(g);
      this.groups.push(g);
    });
    this.setBase();
    this.apply();
  }

  // Box of the stack with the rays above it and the silicon below, and of the neighbors and the rays as they are drawn.
  bounds() {
    const st = this.stack, lift = this.opt.explode * this.gap() * this.groups.length, e = this.opt.repeat ? st.period : 0;
    const top = Math.max(st.height, st.focus) + lift + (this.opt.rays ? 0.9 + 0.35 * st.height : 0.2);
    const box = new THREE.Box3(new THREE.Vector3(-e, -e, st.silicon ? -st.si_depth : -0.25),
      new THREE.Vector3(st.period + e, st.period + e, top));
    return this.opt.rays ? box.union(new THREE.Box3().setFromObject(this.beam)) : box;
  }

  // Photodiode plane (with the light map or the colors of the sites), below it the silicon in which the light is
  // counted, with the edges of the photodiodes of the four pixels, and the site labels.
  setBase() {
    dispose(this.base);
    const st = this.stack, P = st.period;
    this.plane = new THREE.Mesh(new THREE.PlaneGeometry(P, P), new THREE.MeshBasicMaterial({ map: this.siteTexture(),
      side: THREE.DoubleSide, clippingPlanes: [this.clip] }));
    this.plane.position.set(P / 2, P / 2, 0.003);
    this.base.add(this.plane);
    const trench = st.layers.filter((l) => l.kind === 'trenches').reduce((s, l) => s + l.thickness, 0);
    const depth = st.silicon ? st.si_depth - trench : 0.18;
    this.below = [-trench - depth, -trench];
    if (depth > 1e-6 && st.silicon) {
      const block = new THREE.Mesh(new THREE.BoxGeometry(P, P, depth), this.material('Si'));
      block.position.set(P / 2, P / 2, -trench - depth / 2 - 0.004);
      this.base.add(block);
      for (const [x, y] of [[0, 0], [P / 2, 0], [P, 0], [0, P / 2], [P / 2, P / 2], [P, P / 2], [0, P], [P / 2, P], [P, P]]) {
        const edge = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x, y, -trench),
          new THREE.Vector3(x, y, -trench - depth)]), new THREE.LineBasicMaterial({ color: 0xdfe6ec, transparent: true,
          opacity: 0.7 }));
        this.base.add(edge);
      }
    } else if (depth > 1e-6) {
      const block = new THREE.Mesh(new THREE.BoxGeometry(P, P, depth), this.material('SiO2'));
      Object.assign(block.material, { color: new THREE.Color(0xaeb8c2) });
      block.position.set(P / 2, P / 2, -trench - depth / 2 - 0.004);
      this.base.add(block);
    }
    this.sites = SITE.map(([name, fx, fy]) => {
      const t = tag(name, 'site');
      t.position.set(fx * P, fy * P, 0.01);
      this.base.add(t);
      return t;
    });
    this.showSites();
    const lab = tag(st.silicon ? `silicon photodiodes, ${st.si_depth} um` : 'photodiode plane, SiO2 below');
    lab.position.set(P * 1.02, 0, st.silicon ? -depth / 2 : 0);
    this.base.add(lab);
    if (this.map) this.setMap(this.map.data, this.map.max, this.map.color);
  }

  // Seen along x or along y the site labels lie pairwise on one spot: of each pair only the near one is shown.
  showSites() {
    const d = this.vp.camera.position.clone().sub(this.vp.controls.target).normalize();
    this.sites.forEach((t, k) => {
      const [, fx, fy] = SITE[k];
      t.visible = !(Math.abs(d.y) > 0.99 && (fy - 0.5) * d.y < 0) && !(Math.abs(d.x) > 0.99 && (fx - 0.5) * d.x < 0);
    });
  }

  siteTexture() {
    const c = document.createElement('canvas');
    c.width = c.height = 64;
    const g = c.getContext('2d');
    for (const [, fx, fy, col] of SITE) {
      g.fillStyle = '#' + new THREE.Color(col).multiplyScalar(0.55).getHexString();
      g.fillRect((fx - 0.25) * 64, 64 - (fy + 0.25) * 64, 32, 32);
    }
    g.strokeStyle = '#e8eef3';
    g.strokeRect(0.5, 0.5, 63, 63);
    g.beginPath(); g.moveTo(32, 0); g.lineTo(32, 64); g.moveTo(0, 32); g.lineTo(64, 32); g.stroke();
    return new THREE.CanvasTexture(c);
  }

  // data: Float32Array [n, n] with index i along x; color: [r, g, b] in 0..1 of the wavelength.  null clears the map.
  setMap(data, max, color) {
    this.map = data ? { data, max, color } : null;
    if (!this.plane) return;
    this.plane.material.map.dispose();                          // the texture it replaces
    if (!data || !this.opt.map) {
      this.plane.material.map = this.siteTexture();
    } else {
      const n = Math.round(Math.sqrt(data.length)), px = new Uint8Array(4 * n * n);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const v = Math.pow(Math.min(1, data[i * n + j] / max), 0.6), o = 4 * (j * n + i);
          const w = Math.max(0, 1.6 * v - 0.9);                      // toward white at the peaks
          for (let c = 0; c < 3; c++) px[o + c] = 255 * Math.min(1, color[c] * v + w * (1 - color[c]));
          px[o + 3] = 255;
        }
      }
      const tex = new THREE.DataTexture(px, n, n, THREE.RGBAFormat);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.magFilter = THREE.LinearFilter;
      tex.needsUpdate = true;
      this.plane.material.map = tex;
    }
    this.plane.material.needsUpdate = true;
    this.vp.dirty = true;
  }

  // field: the answer of /api/field; color: three color of the wavelength; wave: index of the selected plane wave or -1.
  setField(field, color, wave = this.wave) {
    this.field = field;
    this.color = color;
    this.wave = wave;
    dispose(this.beam);
    if (!field || !this.stack) return;
    const st = this.stack, P = st.period, K = this.groups.length;
    const lift = this.opt.explode * this.gap() * K;
    const zTop = st.height + lift, index = field.index;
    const len = 0.9 + 0.35 * st.height, wmax = Math.max(...field.weights);
    const pos = [], col = [], below = [], c = new THREE.Color(color);
    const dir = (sx, sy) => new THREE.Vector3(sx, sy, -Math.sqrt(Math.max(1e-9, 1 - sx * sx - sy * sy)));
    // The beam that this pixel receives.  Its chief ray, refracted at the top of the stack, runs along the line on which
    // the layers are moved and ends at the center of the unit on the photodiode plane.  Every ray is refracted at the top
    // of the stack, and continued in SiO2 the rays meet on that chief ray at the focus height, where the solve puts the
    // plane waves in phase: the focus of the lens.
    const s = Math.sin(field.cra * Math.PI / 180), az = field.az * Math.PI / 180, [tx, ty] = field.tangent;
    const dc = dir(s * Math.cos(az), s * Math.sin(az));
    const top = new THREE.Vector3(P / 2 - tx * st.height, P / 2 - ty * st.height, zTop);
    const run = (d) => 1 / Math.sqrt(Math.max(1e-9, index * index - d.x * d.x - d.y * d.y));   // across per depth in SiO2
    const up = st.focus - st.height, kc = run(dc);         // the focus above the top of the stack
    const seg = (d) => {                                   // start in air, point on the top, end on the photodiode plane
      const k = run(d);
      const a = new THREE.Vector3(top.x + up * (k * d.x - kc * dc.x), top.y + up * (k * d.y - kc * dc.y), zTop);
      const b = a.clone().addScaledVector(d, (len + Math.max(0, up)) / d.z);
      return [b, a, new THREE.Vector3(a.x + k * d.x * st.height, a.y + k * d.y * st.height, 0)];
    };
    field.sx.forEach((sx, n) => {
      if (n === wave) return;                              // the selected plane wave is drawn on its own, in magenta
      const [b, a, e] = seg(dir(sx, field.sy[n]));
      const w = 0.25 + 0.75 * field.weights[n] / wmax;
      pos.push(b.x, b.y, b.z, a.x, a.y, a.z);
      below.push(a.x, a.y, a.z, e.x, e.y, e.z);
      const cc = c.clone().lerp(new THREE.Color(0xffffff), 1 - w);
      col.push(cc.r, cc.g, cc.b, cc.r, cc.g, cc.b);
    });
    for (const [p, opacity] of [[pos, 0.75], [below, 0.3]]) {          // in air, then refracted inside the stack
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
      g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
      this.beam.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity })));
    }
    const chief = seg(dc);
    this.beam.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(chief.slice(0, 2)),
      new THREE.LineBasicMaterial({ color: 0x101418 })));
    // the chief ray refracted into the stack: the line along which the layers are moved
    const inside = new THREE.Line(new THREE.BufferGeometry().setFromPoints([top, new THREE.Vector3(P / 2, P / 2, 0)]),
      new THREE.LineDashedMaterial({ color: 0x101418, dashSize: 0.06, gapSize: 0.04 }));
    inside.computeLineDistances();
    this.beam.add(inside);
    if (wave >= 0 && wave < field.n) {                     // in magenta, a color that no wavelength is drawn in
      const pts = seg(dir(field.sx[wave], field.sy[wave]));
      const sel = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xcc00cc }));
      const head = new THREE.Mesh(new THREE.SphereGeometry(0.03, 12, 8), new THREE.MeshBasicMaterial({ color: 0xcc00cc }));
      head.position.copy(pts[1]);
      this.beam.add(sel, head);
    }
    const t = tag(`chief ray ${field.cra.toFixed(1)} deg`);
    t.position.copy(chief[0]).lerp(chief[1], 0.5);          // halfway along it in air, clear of the edges of the view
    this.beam.add(t);
    this.showRays();
    this.vp.box = this.bounds();
    this.vp.dirty = true;
  }

  gap() {
    return 0.35 * (this.stack ? this.stack.period / 2 : 1);
  }

  // The rays and their label, which does not follow the visibility of its group.
  showRays() {
    this.beam.visible = this.opt.rays;
    this.beam.traverse((o) => { if (o.isCSS2DObject) o.visible = this.opt.rays; });
  }

  // The faces that the section plane cuts: along x, every run of one material of every layer as a rectangle.
  drawCut() {
    dispose(this.cut);
    if (!this.opt.section) return;
    const st = this.stack, P = st.period, N = st.grid, px = P / N, names = st.materials.map((m) => m.name);
    const j = Math.min(N - 1, Math.floor(this.opt.sectionPos * N)), y = this.opt.sectionPos * P - 2e-4, faces = {};
    const add = (name, x0, x1, zb, zt) => {
      if (!faces[name]) faces[name] = [];
      faces[name].push(x0, y, zb, x1, y, zb, x1, y, zt, x0, y, zb, x1, y, zt, x0, y, zt);
    };
    st.layers.forEach((l, k) => {
      if (this.hidden.has(k)) return;
      const zt = l.top + this.groups[k].position.z, zb = zt - l.thickness, map = this.maps[k];
      if (!map) { add(names[l.label], 0, P, zb, zt); return; }
      for (let i = 0; i < N;) {
        const lab = map[i * N + j];
        let i1 = i;
        while (i1 < N && map[i1 * N + j] === lab) i1++;
        add(names[lab], i * px, i1 * px, zb, zt);
        i = i1;
      }
    });
    if (this.below[1] - this.below[0] > 1e-6) add(st.silicon ? 'Si' : 'SiO2', 0, P, this.below[0], this.below[1]);
    for (const [name, pos] of Object.entries(faces)) {
      const s = MATERIAL[name] || { color: 0x999999 };
      if (s.skip) continue;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      const face = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: s.ghost ? 0xdbe6ee : s.color, side: THREE.DoubleSide }));
      for (let a = this.opt.repeat ? -1 : 0; a <= (this.opt.repeat ? 1 : 0); a++) {
        const c = a ? face.clone() : face;
        c.position.x = a * P;
        this.cut.add(c);
      }
    }
  }

  select(k) {
    this.selected = k;
    this.apply();
  }

  setOptions(o) {
    Object.assign(this.opt, o);
    this.apply();
    if ('explode' in o) this.setField(this.field, this.color);
    if ('map' in o && this.map) this.setMap(this.map.data, this.map.max, this.map.color);
  }

  setHidden(k, hidden) {
    if (hidden) this.hidden.add(k); else this.hidden.delete(k);
    this.apply();
  }

  // Explosion, section plane, visibility, highlight and the neighbors of the unit cell.
  apply() {
    if (!this.stack) return;
    const st = this.stack, P = st.period, K = this.groups.length, e = this.opt.explode * this.gap();
    this.groups.forEach((g, k) => {
      g.position.z = st.layers[k].kind === 'trenches' ? 0 : e * (K - k);
      g.visible = !this.hidden.has(k);
      g.traverse((o) => {
        if (o.isMesh && o.material.emissive) o.material.emissive.setHex(k === this.selected ? 0x7a3b00 : 0x000000);
        if (o.isLineSegments) {                             // the edges, all there is of a layer without solids
          o.material.color.setHex(k === this.selected ? 0xe07b00 : o.userData.color);
          o.material.opacity = k === this.selected ? 1 : o.userData.opacity;
        }
      });
    });
    this.clip.constant = this.opt.section ? -this.opt.sectionPos * P : 1e6;
    this.copies.clear();                    // the copies share the geometry of the cell
    if (this.opt.repeat) {
      for (let a = -1; a <= 1; a++) {
        for (let b = -1; b <= 1; b++) {
          if (!a && !b) continue;
          const c = this.cell.clone();
          c.position.set(a * P, b * P, 0);
          this.copies.add(c);
          for (const o of this.base.children.filter((q) => !q.isCSS2DObject)) {   // the plane and what lies below it
            const p = o.clone();
            p.position.x += a * P;
            p.position.y += b * P;
            this.copies.add(p);
          }
        }
      }
    }
    this.showRays();
    this.drawCut();
    this.vp.box = this.bounds();
    this.vp.dirty = true;
  }
}
