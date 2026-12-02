// A 3D view with an orthographic camera, orbit controls, a headlight, an axis triad, labels and a scale bar.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

// Whether an object is shown: it and all its parents are visible.
export const shown = (o) => !o || (o.visible && shown(o.parent));

export function tag(text, cls = '') {
  const el = document.createElement('div');
  el.className = 'tag ' + cls;
  el.textContent = text;
  return new CSS2DObject(el);
}

function axisLabel(text, color) {
  const c = document.createElement('canvas');
  c.width = c.height = 48;
  const g = c.getContext('2d');
  g.font = 'bold 34px Segoe UI, Arial';
  g.fillStyle = color;
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText(text, 24, 24);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  s.scale.set(0.42, 0.42, 1);
  return s;
}

export class Viewport {
  // el: container; up: the vertical axis of the scene; axes: names of the scene axes shown by the triad (x, y, z of three);
  // views: direction from the target to the camera for the named views.
  constructor(el, { up = [0, 1, 0], axes = ['x', 'y', 'z'], views = {}, unit = 'mm' } = {}) {
    this.el = el;
    this.unit = unit;
    this.views = views;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.localClippingEnabled = true;
    this.renderer.autoClear = false;
    el.prepend(this.renderer.domElement);
    this.labels = new CSS2DRenderer();
    Object.assign(this.labels.domElement.style, { position: 'absolute', left: 0, top: 0, pointerEvents: 'none', zIndex: 1 });
    el.appendChild(this.labels.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera();           // its planes are set by resize and render
    this.camera.up.set(...up);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8b97a3, 1.5));
    const head = new THREE.DirectionalLight(0xffffff, 1.6);
    head.position.set(0.4, 0.7, 1);
    head.target.position.set(0, 0, -1);
    this.camera.add(head, head.target);
    this.scene.add(this.camera);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.screenSpacePanning = true;
    this.controls.zoomToCursor = true;
    this.controls.addEventListener('change', () => { this.dirty = true; });
    this.half = 1;
    this.box = new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1));

    this.triad = new THREE.Scene();
    const colors = { x: '#c62828', y: '#2e7d32', z: '#1565c0' };            // by the name of the axis, in both views
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((d, i) => {
      const v = new THREE.Vector3(...d), color = colors[axes[i]];
      this.triad.add(new THREE.ArrowHelper(v, new THREE.Vector3(), 0.72, color, 0.22, 0.13));
      const s = axisLabel(axes[i], color);
      s.position.copy(v.multiplyScalar(0.92));
      this.triad.add(s);
    });
    this.triadCam = new THREE.OrthographicCamera(-1.25, 1.25, 1.25, -1.25, -10, 10);
    this.triadCam.up.set(...up);

    this.bar = el.querySelector('.scalebar');
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    const loop = () => {
      if (this.dirty) this.render();
      requestAnimationFrame(loop);
    };
    loop();
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setPixelRatio(window.devicePixelRatio);       // that of the browser zoom too
    this.renderer.setSize(w, h);
    this.labels.setSize(w, h);
    const a = w / h;
    Object.assign(this.camera, { left: -this.half * a, right: this.half * a, top: this.half, bottom: -this.half });
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  // Look at the box from the direction dir (target to camera), the box filling the view across it or up it below a
  // tool row that spans the top of the view.
  fit(box = this.box, dir = null) {
    this.box = box.clone();
    const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3()), size = s.length() || 1;
    const d = (dir ? new THREE.Vector3(...dir) : this.camera.position.clone().sub(this.controls.target)).normalize();
    this.camera.position.copy(c).addScaledVector(d, 4 * size);
    this.camera.lookAt(c);
    const [right, up] = [[1, 0, 0], [0, 1, 0]].map((v) => new THREE.Vector3(...v).applyQuaternion(this.camera.quaternion));
    const reach = (v) => s.x * Math.abs(v.x) + s.y * Math.abs(v.y) + s.z * Math.abs(v.z);      // of the box along v
    const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1;
    const rows = [...this.el.querySelectorAll('.tools')].filter((t) => 2 * t.offsetWidth > w);   // not one in a corner
    const band = Math.min(h / 2, Math.max(0, ...rows.map((t) => t.offsetTop + t.offsetHeight)));
    this.half = 0.56 * Math.max(reach(up) * h / (h - band), reach(right) * h / w) || 1;
    c.addScaledVector(up, band * this.half / h);           // the middle of the view below the tool rows
    this.controls.target.copy(c);
    this.camera.position.copy(c).addScaledVector(d, 4 * size);
    this.camera.zoom = 1;
    this.resize();
    this.controls.update();
  }

  view(name) {
    this.fit(this.box, name === 'fit' ? null : this.views[name]);
  }

  render() {
    this.dirty = false;
    // near and far close around the box: the depth buffer then separates faces that lie nanometers apart
    const c = this.box.getCenter(new THREE.Vector3()), reach = 2 * this.box.getSize(new THREE.Vector3()).length() || 1;
    const depth = c.sub(this.camera.position).dot(this.camera.getWorldDirection(new THREE.Vector3()));
    Object.assign(this.camera, { near: depth - reach, far: depth + reach });
    this.camera.updateProjectionMatrix();
    const r = this.renderer, w = this.el.clientWidth, h = this.el.clientHeight;
    r.setViewport(0, 0, w, h);
    r.setScissorTest(false);
    r.clear();
    r.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
    const d = this.camera.position.clone().sub(this.controls.target).normalize();
    this.triadCam.position.copy(d.multiplyScalar(5));
    this.triadCam.up.copy(this.camera.up);
    this.triadCam.lookAt(0, 0, 0);
    r.clearDepth();
    r.setViewport(6, 6, 84, 84);
    r.render(this.triad, this.triadCam);
    if (this.bar) {
      const perPx = (this.camera.top - this.camera.bottom) / this.camera.zoom / h;
      const raw = 110 * perPx, p = Math.pow(10, Math.floor(Math.log10(raw)));
      const len = [1, 2, 5, 10].map((m) => m * p).filter((v) => v <= raw).pop();
      this.bar.firstElementChild.style.width = `${len / perPx}px`;
      this.bar.lastElementChild.textContent = `${+len.toPrecision(3)} ${this.unit}`;
    }
  }

  // First object under the pointer among `objects` (recursive) that is drawn there, shown and not cut away by a
  // clipping plane of its material; or null.
  pick(event, objects) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const p = new THREE.Vector2(((event.clientX - r.left) / r.width) * 2 - 1, -((event.clientY - r.top) / r.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(p, this.camera);
    return ray.intersectObjects(objects, true).find((h) => h.object.isMesh && shown(h.object)
      && (h.object.material.clippingPlanes || []).every((c) => c.distanceToPoint(h.point) >= 0)) || null;
  }

  // Call fn(event) for a click that is not the end of a drag.
  onClick(fn) {
    let down = null;
    const c = this.renderer.domElement;
    c.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
    c.addEventListener('click', (e) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) fn(e);
      down = null;
    });
  }
}

export function dispose(group) {
  group.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) {
      if (o.material.map) o.material.map.dispose();
      o.material.dispose();
    }
    if (o.element && o.element.parentNode) o.element.parentNode.removeChild(o.element);
  });
  group.clear();
}
