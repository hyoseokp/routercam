// The lens and the sensor in mm.  Lens coordinates (x, y, z), z along the axis toward the sensor at z = 0, are drawn as
// three (z, x, y), with y up.
import * as THREE from 'three';
import { tag, dispose, shown } from './viewport.js';

const P = (x, y, z) => new THREE.Vector3(z, x, y);
const FACE = new THREE.Quaternion().setFromRotationMatrix(                    // a plane of the xy of the lens, normal z
  new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0)));

function sensorTexture() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 384;
  const g = c.getContext('2d');
  g.fillStyle = '#22323f';
  g.fillRect(0, 0, 512, 384);
  g.strokeStyle = 'rgba(160, 190, 210, .35)';
  g.lineWidth = 1;
  for (let x = 0; x <= 512; x += 32) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, 384); g.stroke(); }
  for (let y = 0; y <= 384; y += 32) { g.beginPath(); g.moveTo(0, y); g.lineTo(512, y); g.stroke(); }
  g.strokeStyle = 'rgba(220, 235, 245, .8)';
  g.strokeRect(1, 1, 510, 382);
  return new THREE.CanvasTexture(c);
}

function line(points, color, opacity = 1, dashed = false) {
  const geo = new THREE.BufferGeometry().setFromPoints(points);
  const mat = dashed ? new THREE.LineDashedMaterial({ color, dashSize: 0.12, gapSize: 0.08, transparent: true, opacity })
    : new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
  const l = new THREE.Line(geo, mat);
  if (dashed) l.computeLineDistances();
  return l;
}

export class MacroView {
  constructor(vp, onPick) {
    this.vp = vp;
    this.parts = {};                                      // name -> object, shown or hidden from the model tree
    this.root = new THREE.Group();
    this.rays = new THREE.Group();
    this.mark = new THREE.Group();
    this.active = new THREE.Group();
    this.solved = new THREE.Group();
    vp.scene.add(this.root, this.rays, this.mark, this.active, this.solved);
    vp.onClick((e) => {
      const hit = this.sensor && vp.pick(e, [this.sensor]);
      if (hit) onPick(hit.point.y, hit.point.z);
    });
  }

  // geo: lens_geometry of the server; pool: sensor points [x, y] of the design.
  setGeometry(geo, pool) {
    dispose(this.root);
    this.parts = {};
    this.geo = geo;
    const s = geo.sensor, len = geo.length;
    this.sensor = new THREE.Mesh(new THREE.PlaneGeometry(s.width, s.height),
      new THREE.MeshBasicMaterial({ map: sensorTexture(), side: THREE.DoubleSide }));
    this.sensor.quaternion.copy(FACE);
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.04 * s.half, 1.08 * s.width, 1.08 * s.height),
      new THREE.MeshLambertMaterial({ color: 0x4d5a66 }));
    body.position.x = 0.021 * s.half;
    const sensor = new THREE.Group();
    sensor.add(this.sensor, body);
    const t = tag('sensor');
    t.position.copy(P(-0.5 * s.width, 0.62 * s.height, 0));     // above a corner, away from the numbers of the elements
    sensor.add(t);
    this.parts.sensor = sensor;

    const axis = line([P(0, 0, -1.45 * len), P(0, 0, 0.05 * len)], 0x3b4651, 0.7, true);
    this.parts.axis = axis;

    const stop = new THREE.Group();
    const ring = new THREE.Mesh(new THREE.RingGeometry(geo.stop.radius, 1.9 * geo.stop.radius, 64),
      new THREE.MeshLambertMaterial({ color: 0x1d2329, side: THREE.DoubleSide }));
    ring.quaternion.copy(FACE);
    ring.position.x = geo.stop.z;
    stop.add(ring);
    const ts = tag('stop');
    ts.position.copy(P(0, 2.1 * geo.stop.radius, geo.stop.z));
    stop.add(ts);
    this.parts.stop = stop;

    const lens = new THREE.Group();
    if (geo.ideal) {
      const disc = new THREE.Mesh(new THREE.CircleGeometry(geo.stop.radius, 64),
        new THREE.MeshPhongMaterial({ color: 0x8fd0e8, transparent: true, opacity: 0.3, side: THREE.DoubleSide,
          depthWrite: false }));
      disc.quaternion.copy(FACE);
      disc.position.x = geo.stop.z;
      lens.add(disc);
    }
    geo.elements.forEach((el, i) => {
      const pts = el.outline.map(([r, z]) => new THREE.Vector2(r, z));
      const glass = new THREE.Mesh(new THREE.LatheGeometry(pts, 72),
        new THREE.MeshPhongMaterial({ color: el.index > 1.6 ? 0xa9c4e8 : 0x9fe0e6, transparent: true, opacity: 0.42,
          side: THREE.DoubleSide, depthWrite: false, shininess: 90 }));
      glass.rotation.z = -Math.PI / 2;
      const edge = [...el.outline, el.outline[0]];
      const g = new THREE.Group();
      g.add(glass, line(edge.map(([r, z]) => P(0, r, z)), 0x24506b), line(edge.map(([r, z]) => P(0, -r, z)), 0x24506b),
        line(edge.map(([r, z]) => P(r, 0, z)), 0x24506b, 0.45), line(edge.map(([r, z]) => P(-r, 0, z)), 0x24506b, 0.45));
      const tl = tag(`${i + 1}`);                         // its number in the model tree, where its glass is listed
      const a = 0.3 * ((geo.elements.length - 1) / 2 - i);    // below the element, fanned out: apart also in Front
      tl.position.copy(P(1.25 * el.radius * Math.sin(a), -1.25 * el.radius * Math.cos(a), (el.z[0] + el.z[1]) / 2));
      g.add(tl);
      lens.add(g);
      this.parts[`element ${i + 1}`] = g;
    });
    this.parts.lens = lens;
    const dashed = (name, outlines, color) => {           // another state of the lens, as dashed outlines
      const g = new THREE.Group();
      for (const outline of outlines) {
        const edge = [...outline, outline[0]];
        g.add(line(edge.map(([r, z]) => P(0, r, z)), color, 0.9, true), line(edge.map(([r, z]) => P(0, -r, z)), color, 0.9, true));
      }
      lens.add(g);
      this.parts[name] = g;
    };
    if (geo.start) dashed('start lens', geo.start.elements, 0xb0471d);          // where the design run started
    if (geo.focus && geo.focus.rest) dashed('lens at infinity', geo.focus.rest, 0x4a5560);

    const pts = new Float32Array(pool.flatMap(([x, y]) => [-0.004 * s.half, x, y]));
    const pg = new THREE.BufferGeometry();
    pg.setAttribute('position', new THREE.BufferAttribute(pts, 3));
    this.parts['field points'] = new THREE.Points(pg, new THREE.PointsMaterial({ color: 0xffd54f, size: 5,
      sizeAttenuation: false }));

    this.root.add(sensor, axis, stop, lens, this.parts['field points']);
    const box = new THREE.Box3().setFromPoints([P(-s.width / 2, -s.height / 2, -1.25 * len), P(s.width / 2, s.height / 2, 0),
      P(0, 2 * geo.stop.radius, geo.stop.z), P(0, -2 * geo.stop.radius, geo.stop.z)]);
    this.vp.box = box;
    this.vp.dirty = true;
    return box;
  }

  setVisible(name, on) {
    if (name === 'rays') this.rays.visible = on;
    else if (this.parts[name]) this.parts[name].visible = on;
    // the labels, which their renderer would draw also in a hidden part, are shown with their part
    this.root.traverse((o) => { if (o.isCSS2DObject) o.visible = shown(o.parent); });
    this.vp.dirty = true;
  }

  // The selected sensor point with its label.
  setSelection(x, y, text) {
    dispose(this.mark);
    const h = this.geo.sensor.half, l = 0.07 * h, z = -0.006 * h;
    const dot = new THREE.Points(new THREE.BufferGeometry().setFromPoints([P(x, y, z)]),   // of the same size at any zoom
      new THREE.PointsMaterial({ color: 0xe53935, size: 7, sizeAttenuation: false }));
    this.mark.add(dot, line([P(x - l, y, z), P(x + l, y, z)], 0xe53935), line([P(x, y - l, z), P(x, y + l, z)], 0xe53935));
    const t = tag(text);                            // beside the point, toward the middle of the sensor and of the view
    t.position.copy(P(x, y, z));
    t.center.y = y > 0 ? -0.8 : 1.8;
    t.onBeforeRender = (r, s, camera) => {
      t.center.x = THREE.MathUtils.clamp((t.position.clone().project(camera).x + 1) / 2, 0, 1);
    };
    this.mark.add(t);
    this.vp.dirty = true;
  }

  // Sensor points [x, y] of the present design step.
  setActive(points) {
    dispose(this.active);
    const h = this.geo.sensor.half;
    for (const [x, y] of points) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.03 * h, 0.042 * h, 24),
        new THREE.MeshBasicMaterial({ color: 0xffb300, side: THREE.DoubleSide }));
      ring.quaternion.copy(FACE);
      ring.position.copy(P(x, y, -0.005 * h));
      this.active.add(ring);
    }
    this.vp.dirty = true;
  }

  // Sensor points [x, y] that have a solution, as rings of 5.5 % of the half diagonal around those of setActive.
  setSolved(points) {
    dispose(this.solved);
    const h = this.geo.sensor.half;
    for (const [x, y] of points) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.046 * h, 0.055 * h, 32),
        new THREE.MeshBasicMaterial({ color: 0x1f6fb2, side: THREE.DoubleSide }));
      ring.quaternion.copy(FACE);
      ring.position.copy(P(x, y, -0.007 * h));
      this.solved.add(ring);
    }
    this.vp.dirty = true;
  }

  // rays: paths [[x, y, z], ...] of the server, the chief ray first.
  setRays(rays, color) {
    dispose(this.rays);
    rays.paths.forEach((path, i) => {
      const pts = path.map(([x, y, z]) => P(x, y, z));
      this.rays.add(line(pts, i ? color : 0x101418, i ? 0.75 : 1));
    });
    this.vp.dirty = true;
  }
}
