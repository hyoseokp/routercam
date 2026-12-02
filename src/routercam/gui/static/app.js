// State of the page and its wiring: requests to the server, the two 3D views, the plots, the model tree and the dialogs.
import * as THREE from 'three';
import { Viewport } from './viewport.js';
import { MacroView, SOLVED_RING } from './macro.js';
import { MicroView, MATERIAL, bytes } from './micro.js';
import * as PL from './plots.js';

const $ = (id) => document.getElementById(id);
const SITE_COLOR = ['#c8463e', '#3f9e58', '#8bbf4a', '#3c62c8'];           // R, G2, G1, B
const LENS_VARIABLES = ['curvature', 'thickness', 'conic', 'aspheres'];     // of routercam.lens.Lens.variables
const DEVICE = { router: 'Router pixel', router_cf: 'Router on color filters', cfa: 'Color-filter pixel' };
const DASH = { router: [5, 3], router_cf: [8, 2, 2, 2], cfa: [2, 2] };      // of a device that is not the one shown
const PHOTODIODE = { plane: 'plane in SiO2', column: 'silicon, ideal isolation', volume: 'silicon, no isolation',
  dti: 'silicon with trenches' };                                          // the photodiode models, as Pixel names them
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const timeText = (s) => {                      // whole minutes, at least one, then hours and minutes
  const m = Math.max(1, Math.round(s / 60));
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`;
};
const clockText = (t) => {                     // clock time of the moment t (ms), with the date when it is not today
  const d = new Date(t), two = (v) => String(v).padStart(2, '0'), hm = `${two(d.getHours())}:${two(d.getMinutes())}`;
  return d.toDateString() === new Date().toDateString() ? hm : `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${hm}`;
};
const floats = (b64) => new Float32Array(bytes(b64).buffer);
const rad = Math.PI / 180;
const pathOf = (text) => text.trim().replace(/^"(.*)"$/, '$1');   // a path as typed, or in the quotes of the file manager
const xyText = (x, y, d = 2) => [x, y].map((v) => (+v.toFixed(d) || 0).toFixed(d)).join(', ');   // a point, never -0.00

const S = {
  state: null, geo: null, sel: { x: 0, y: 0 }, j: 4, wave: -1, layer: -1, device: 'router', field: null, stack: null,
  sols: {}, patterns: null, rows: [], runDir: null, running: false, version: -1, solving: false, hidden: {}, misses: 0,
  ribbon: {},                                         // the values last written into fields of the ribbon
  selects: 0, focusing: false,                        // calls of select(), and a focus request under way
};

async function api(name, params, post = false) {
  const r = post ? await fetch('/api/' + name, { method: 'POST', body: JSON.stringify(params || {}) })
    : await fetch('/api/' + name + (params ? '?' + new URLSearchParams(params) : ''));
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function status(text) {
  $('statusText').textContent = text;
  $('statusText').classList.remove('error');
}
function fail(e) {
  status('error: ' + e.message);
  $('statusText').classList.add('error');
  console.error(e);
}
function progress(p) {
  $('progress').style.display = p === null ? 'none' : 'inline-block';
  $('progress').firstElementChild.style.width = `${100 * (p || 0)}%`;
}

const wl = () => S.state.wavelengths[S.j];
const rgb = () => PL.wlColor(wl());
const color3 = () => new THREE.Color(...rgb());

const macroVp = new Viewport($('macro'), { up: [0, 0, 1], axes: ['z', 'x', 'y'], unit: 'mm',
  views: { iso: [-0.55, -0.7, 0.45], front: [-1, 0, 0], side: [0, -1, 0] } });    // along the axis, and the profile
const microVp = new Viewport($('micro'), { up: [0, 0, 1], axes: ['x', 'y', 'z'], unit: 'um',
  views: { iso: [0.75, -1, 0.7], top: [0, -0.002, 1], front: [0, -1, 0], side: [1, 0, 0] } });
const macro = new MacroView(macroVp, (x, y) => {    // a click on the ring of a solved point selects that point
  const s = Object.values(S.sols).find((q) => Math.hypot(q.x - x, q.y - y) < SOLVED_RING * S.state.half);
  select(s ? s.x : x, s ? s.y : y);
});
const micro = new MicroView(microVp, (k) => selectLayer(k));

// Sensor point (mm) of a field point (chief-ray angle, azimuth) of the design.
function sensorXY([cra, az]) {
  const h = S.state.half, c = S.state.config.cra_corner;
  const r = S.state.lens ? h * Math.tan(cra * rad) / Math.tan(c * rad) : h * cra / c;
  return [r * Math.cos(az * rad), r * Math.sin(az * rad)];
}

// The solution of the present device at the selected point, or null.
function solution(device = S.device) {
  const s = S.sols[device];
  return s && s.x === S.sel.x && s.y === S.sel.y ? s : null;
}

// The design step of a solution when the run has moved past it, as words to add to its title.
const stepOf = (s) => (s.step !== null && S.patterns && S.patterns.step !== s.step ? `, design step ${s.step + 1}` : '');

// The pupil that the views show: that of the solution if there is one (its grid may differ), else that of the field.
function pupilField() {
  const s = solution();
  return s ? { ...S.field, sx: s.sx, sy: s.sy, weights: s.weights, n: s.n, ds: s.ds, opd_waves: s.opd_waves,
    opd_rms: s.opd_rms } : S.field;
}

// The focus slider is in diopters, 1000 / (distance of the object plane from the sensor in mm); 0 is infinity.
const distanceText = (mm) => (!mm ? 'infinity' : mm >= 1000 ? `${(mm / 1000).toFixed(2)} m` : `${mm.toFixed(0)} mm`);
function showFocus(mm = S.state.focus) {
  const f = S.geo.focus;
  $('focus').disabled = !S.state.lens;
  $('focusText').textContent = !S.state.lens ? 'needs a lens (Optics)'
    : distanceText(mm) + (f && f.distance && mm === S.state.focus ? `, lens ${(1000 * f.shift).toFixed(0)} um forward` : '');
}

function showLens(fit) {
  const box = macro.setGeometry(S.geo, S.state.pool.map(sensorXY));
  if (fit) macroVp.fit(box, macroVp.views.iso);
  for (const [name, on] of Object.entries(S.hidden)) macro.setVisible(name, !on);
  drawRings();
  drawSolved();
}

// The points that have a solution as rings on the sensor, of the radius within which a click selects them.
function drawSolved() {
  macro.setSolved(Object.values(S.sols).map((s) => [s.x, s.y]));
}

// The field points of the last design step as rings on the sensor, none without a step.
function drawRings() {
  const last = S.rows.filter((r) => !r.skipped).pop();
  macro.setActive(last && last.fields ? last.fields.map(sensorXY) : []);
}

// Orders, pupil grid and solver device of the ribbon from the project: a field keeps what was typed into it until the
// project's value changes, and the device stays while it is offered.
function ribbon() {
  const put = (id, v) => {
    if (S.ribbon[id] !== v || $(id).value === '') $(id).value = S.ribbon[id] = v;
  };
  put('orders', Math.min(S.state.config.orders, 6));
  put('ds', S.state.ds);
  const device = $('compute').value;
  $('compute').innerHTML = S.state.devices.map((d) => `<option>${d}</option>`).join('');
  if (S.state.devices.includes(device)) $('compute').value = device;
}

async function reload(fit = true) {
  S.state = await api('state');
  S.geo = await api('lens');
  S.version = S.state.version;
  S.sols = {};
  if (S.state.run_dir !== S.runDir) {                 // another folder: its rows and its state are asked for anew
    S.runDir = S.state.run_dir;
    S.rows = [];
    S.followed = false;
    S.progress = null;
  }
  const parts = (S.state.opened || '').split(/[\\/]/).filter(Boolean);     // the tab named by the run or design file
  document.title = parts.length ? `${parts.slice(-2).join('/')} - RouterCam` : 'RouterCam';
  const own = S.state.pixel.filters;                  // a router pixel with filters of its own is the router on color filters
  $('device').querySelector('[value=router]').disabled = own;
  if (own && S.device === 'router') S.device = 'router_cf';
  $('device').value = S.device;
  ribbon();
  showLens(fit);
  $('focus').value = S.state.focus ? 1000 / S.state.focus : 0;
  showFocus();
  const w = $('wavelengths');
  w.innerHTML = '';
  S.state.wavelengths.forEach((nm, j) => {
    const b = document.createElement('button');
    b.textContent = nm;
    b.style.borderBottomColor = PL.css(PL.wlColor(nm));
    b.className = j === S.j ? 'on' : '';
    b.onclick = () => setWavelength(j);
    w.appendChild(b);
  });
  const lim = S.state.half;
  if (Math.hypot(S.sel.x, S.sel.y) > lim) S.sel = { x: 0, y: 0 };
  const ok = await select(S.sel.x, S.sel.y, fit);
  await loadPatterns();
  drawRun();
  return ok;
}

// Select the sensor point (x, y) mm; false when it failed, with the error in the status line, or when a later call has
// taken its place.  The status line tells the selection, unless a solve is running.
async function select(x, y, fit = false) {
  const call = ++S.selects;
  if (!S.solving) status(`selecting ${xyText(x, y)} mm`);
  try {
    const q = { x, y }, j = S.j;
    const [field, rays, stack] = await Promise.all([api('field', q), api('rays', { ...q, wl: wl() }),
      api('stack', { ...q, device: S.device })]);
    if (call !== S.selects) return false;
    const kinds = (st) => st.layers.map((l) => `${l.kind} ${l.index}`).join();
    if (!S.stack || kinds(S.stack) !== kinds(stack)) {          // other layers: none is selected or hidden
      S.layer = -1;
      micro.select(-1);
      micro.hidden.clear();
    }
    Object.assign(S, { sel: { x, y }, field, stack, wave: -1 });
    const label = `${xyText(x, y)} mm, chief ray ${field.cra.toFixed(1)} deg`;
    macro.setSelection(x, y, label);
    if (S.j === j) macro.setRays(rays, color3()); else drawRays().catch(fail);    // another wavelength meanwhile
    micro.setStack(stack);
    $('microTitle').innerHTML = `${DEVICE[S.device]} <span class="unit">(um)</span> at ${xyText(x, y)} mm`;
    showLight();                                        // draws the rays, which the box of the view takes in
    if (fit) microVp.fit(micro.bounds(), microVp.views.iso);
    draw();
    if (!S.solving) status(`selected ${label}`);
    return true;
  } catch (e) {
    if (call === S.selects) fail(e);
    return false;
  }
}

// The rays to the selected point at the selected wavelength, unless another point or wavelength is selected meanwhile.
async function drawRays() {
  const sel = S.sel, j = S.j, rays = await api('rays', { ...sel, wl: wl() });
  if (S.sel === sel && S.j === j) macro.setRays(rays, color3());
}

// The stack at the selected point, unless another point or pixel type is selected meanwhile.
async function refreshStack() {
  const sel = S.sel, device = S.device, stack = await api('stack', { ...sel, device });
  if (S.sel !== sel || S.device !== device) return;
  S.stack = stack;
  micro.setStack(S.stack);
  micro.setField(pupilField(), color3(), S.wave);
}

async function loadPatterns() {
  const p = await api('patterns');
  S.patterns = { ...p, data: bytes(p.data) };
  drawLayers();
  props();
}

async function setWavelength(j) {
  S.j = j;
  [...$('wavelengths').children].forEach((b, k) => b.classList.toggle('on', k === j));
  try {
    await drawRays();
  } catch (e) { fail(e); }
  await showLight();
  draw();
}

// The light on the photodiode plane of the 3D view and the rays: uniform light, or the selected plane wave (uniform
// light again, with the error in the status line, when the map of the plane wave cannot be had).
async function showLight() {
  const s = solution();
  if (s && S.wave >= 0) {
    try {
      const r = await api('map', { id: s.id, j: S.j, n: S.wave });
      S.waveMap = { data: floats(r.data), max: r.max };
    } catch (e) {
      S.wave = -1;
      fail(e);
    }
  }
  micro.setField(pupilField(), color3(), S.wave);
  if (!s) { micro.setMap(null); return; }
  const m = S.wave >= 0 ? S.waveMap : s.maps[S.j];
  micro.setMap(m.data, m.max, rgb());
}

async function selectWave(n) {
  S.wave = n;
  await showLight();
  drawPupil();
}

function selectLayer(k) {
  S.layer = S.layer === k ? -1 : k;
  micro.select(S.layer);
  tree();
  props();
  drawLayers();
}

async function solve() {
  if (S.solving) {                                   // the button reads Cancel while a solution runs
    if (S.jobId) {
      $('btnSolve').disabled = true;                  // until the solve stops, at the end of a batch of its solves
      status('cancelling the solve');
      try { await api('cancel', { id: S.jobId }, true); } catch (e) { fail(e); }
    }
    return;
  }
  const orders = +$('orders').value, ds = +$('ds').value;          // within the limits of the fields; empty is 0
  if (!(Number.isInteger(orders) && orders >= 1 && orders <= 12 && ds >= 0.005 && ds <= 0.5)) {
    fail(new Error('give orders from 1 to 12 and a pupil grid from 0.005 to 0.5'));
    return;
  }
  S.solving = true;
  $('btnSolve').textContent = 'Cancel';
  const device = S.device, { x, y } = S.sel, sols = S.sols;
  status(`solving: ${DEVICE[device].toLowerCase()} at ${xyText(x, y)} mm`);
  progress(0);
  try {
    const { id } = await api('solve', { x, y, orders, ds, device, compute: $('compute').value }, true);
    S.jobId = id;
    let res = null;
    const t0 = performance.now();
    while (!res) {
      const j = await api('job', { id });
      progress(j.progress);
      if (j.done) {
        if (j.error) throw new Error(j.error);
        res = j.result;
      } else await sleep(250);
    }
    const maps = await Promise.all(S.state.wavelengths.map((_, j) => api('map', { id, j, n: -1 })));
    if (S.sols !== sols) {                            // the pixel, the optics or the focus has changed meanwhile
      status('solve dropped: the project changed');
      return;
    }
    S.sols[device] = { ...res, id, maps: maps.map((m) => ({ data: floats(m.data), max: m.max })) };
    drawSolved();
    S.wave = -1;
    status(`solved: ${res.n} plane waves x ${S.state.wavelengths.length} wavelengths, ${2 * res.orders + 1} x `
      + `${2 * res.orders + 1} orders, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    await showLight();
    draw();
  } catch (e) {
    if (e.message === 'cancelled') status('solve cancelled'); else fail(e);
  } finally {
    S.solving = false;
    S.jobId = null;
    $('btnSolve').textContent = 'Solve';
    $('btnSolve').disabled = false;
    progress(null);
  }
}

// ---- plots

function draw() {
  drawPupil();
  drawSpectrum();
  drawPlane();
  tree();
  props();
}

function ramp(v, stops) {
  const t = Math.min(1, Math.max(0, v)) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(t)), f = t - k;
  return stops[k].map((a, c) => a + f * (stops[k + 1][c] - a));
}

function drawPupil() {
  if (!S.field) return;
  const f = pupilField(), s = solution();
  let mode = $('pupilColor').value, note = '';
  const opd = f.opd_waves ? f.opd_waves[S.j] : null;
  if ((mode === 'route' || mode === 'T') && !s) { mode = 'weight'; note = 'Solve to color by the response'; }
  if (mode === 'opd' && !opd) { mode = 'weight'; note = 'no wavefront error (ideal pupil)'; }
  let colors;
  if (mode === 'weight') {
    const m = Math.max(...f.weights);
    colors = f.weights.map((w) => PL.css(ramp(w / m, [[0.86, 0.91, 0.96], [0.12, 0.36, 0.66]])));
  } else if (mode === 'opd') {
    const m = Math.max(1e-9, ...opd.map(Math.abs));
    colors = opd.map((v) => PL.css(ramp(0.5 + 0.5 * v / m, [[0.13, 0.36, 0.72], [0.97, 0.97, 0.97], [0.75, 0.16, 0.14]])));
    note = `colors: -${m.toFixed(3)} to ${m.toFixed(3)} waves at ${wl()} nm`;
  } else {
    const sh = s.shares[S.j], tot = sh.map((v) => v[0] + v[1] + v[2] + v[3]), m = Math.max(...tot);
    colors = sh.map((v, n) => {
      if (mode === 'T') return PL.css(ramp(tot[n] / m, [[0.27, 0.0, 0.33], [0.13, 0.57, 0.55], [0.99, 0.91, 0.14]]));
      const c = [v[0], v[1] + v[2], v[3]], cm = Math.max(...c, 1e-12), b = Math.sqrt(tot[n] / m);
      return PL.css(c.map((q) => (0.15 + 0.85 * q / cm) * b));
    });
    note = mode === 'T' ? `counted share at ${wl()} nm, up to ${m.toFixed(2)}`
      : `red, green, blue: the share on R, G2 + G1, B at ${wl()} nm`;
  }
  S.pupilHit = PL.pupil($('pupilCanvas'), f, colors, S.wave);
  let info = `${f.n} plane waves on a grid of ${f.ds} in direction sine\nchief ray ${S.field.cra.toFixed(2)} deg, azimuth `
    + `${S.field.az.toFixed(1)} deg\nrelative illumination ${S.field.illumination.toFixed(3)}\n${note}`;
  if (f.opd_rms) info += `\nwavefront error ${f.opd_rms[S.j].toFixed(3)} waves rms at ${wl()} nm`;
  if (S.wave >= 0 && S.wave < f.n) {
    const sx = f.sx[S.wave], sy = f.sy[S.wave];
    info += `\n\nplane wave ${S.wave + 1}: ${(Math.asin(Math.hypot(sx, sy)) / rad).toFixed(1)} deg from the normal, azimuth `
      + `${((Math.atan2(sy, sx) / rad + 360) % 360).toFixed(0)} deg`;
  } else info += '\n\nclick a plane wave to see its light alone';
  $('pupilInfo').textContent = info;
  // response of the selected plane wave, or of the whole pupil, against the wavelength
  const x = S.state.wavelengths;
  if (s) {
    const pick = (b) => x.map((_, j) => (S.wave >= 0 ? s.shares[j][S.wave][b] : s.H0[b][j] / s.illumination));
    PL.lines($('waveSpectrum'), S.state.sites.map((name, b) => ({ x, y: pick(b), color: SITE_COLOR[b], label: name,
      marker: true })), { xlabel: 'wavelength (nm)', ylabel: 'share on the site', ymin: 0,
      title: S.wave >= 0 ? `plane wave ${S.wave + 1}` : 'whole pupil (uniform light)' });
    const m = S.wave >= 0 && S.waveMap ? S.waveMap : s.maps[S.j];
    PL.heat($('waveCanvas'), m.data, m.max, rgb(), 190);
    $('waveCap').textContent = `${wl()} nm, ${S.wave >= 0 ? 'this plane wave' : 'uniform light'}`;
  } else PL.lines($('waveSpectrum'), [], { empty: 'Solve to see the response of the plane waves' });
  $('waveFig').style.visibility = s ? 'visible' : 'hidden';
}

function drawSpectrum() {
  const x = S.state.wavelengths, series = [];
  const add = (s, dash) => {                 // the four sites and their sum; the sites are named once, by the first device
    const e = (b, j) => s.H0[b][j] * s.qe[j] / s.illumination, first = !series.length;
    S.state.sites.forEach((name, b) => series.push({ x, y: x.map((_, j) => e(b, j)), color: SITE_COLOR[b], dash,
      label: first ? name : '', marker: !dash }));
    series.push({ x, y: x.map((_, j) => e(0, j) + e(1, j) + e(2, j) + e(3, j)), color: '#1f2933', dash,
      label: first ? 'sum' : '', width: dash ? 1.2 : 2.2 });
  };
  const s = solution(), others = Object.keys(DEVICE).filter((d) => d !== S.device && solution(d));
  if (s) add(s, null);
  for (const d of others) {
    add(solution(d), DASH[d]);
    series.push({ x: [], y: [], color: '#6b7682', dash: DASH[d], label: DEVICE[d].toLowerCase() });
  }
  PL.lines($('spectrumCanvas'), series, { xlabel: 'wavelength (nm)', ylabel: 'electrons per photon on the unit cell', ymin: 0,
    title: s ? `photodiode response of the ${DEVICE[S.device].toLowerCase()} at ${xyText(S.sel.x, S.sel.y)} mm `
      + `(${PHOTODIODE[s.photodiode]})${stepOf(s)}` : '',
    empty: 'Solve to see the spectral response of the four photodiodes' });
  PL.lines($('filterCanvas'), ['R', 'G', 'B'].map((name, c) => ({ x, y: S.state.filters[c], label: name, marker: true,
    color: [SITE_COLOR[0], SITE_COLOR[1], SITE_COLOR[3]][c] })), { xlabel: 'wavelength (nm)', ylabel: 'transmission',
    ymin: 0, ymax: 1, title: 'filters of the color-filter pixel' });
}

function drawPlane() {
  const box = $('planeMaps'), s = solution();
  box.innerHTML = '';
  if (!s) {
    box.innerHTML = '<div class="empty">Solve to see the light on the photodiode plane at the nine wavelengths</div>';
    return;
  }
  S.state.wavelengths.forEach((nm, j) => {
    const fig = document.createElement('figure'), c = document.createElement('canvas'), cap = document.createElement('figcaption');
    PL.heat(c, s.maps[j].data, s.maps[j].max, PL.wlColor(nm));
    const p = [0, 1, 2, 3].map((b) => 100 * s.H0[b][j] / s.illumination);
    cap.textContent = `${nm} nm, whole pupil\nR ${p[0].toFixed(0)}  G ${(p[1] + p[2]).toFixed(0)}  B ${p[3].toFixed(0)} %`;
    fig.className = j === S.j ? 'on' : '';
    fig.onclick = () => setWavelength(j);
    fig.append(c, cap);
    box.appendChild(fig);
  });
}

// Index into the layers of the stack of router layer number `index` (1 is the top), or -1.
const stackIndex = (index) => (S.stack ? S.stack.layers.findIndex((l) => l.kind === 'router' && l.index === index) : -1);

function drawLayers() {
  const box = $('layerThumbs'), p = S.patterns;
  box.innerHTML = '';
  if (!p) return;
  const n2 = p.grid * p.grid;
  for (let l = 0; l < p.layers; l++) {
    const fig = document.createElement('figure'), c = document.createElement('canvas'), cap = document.createElement('figcaption');
    PL.thumb(c, p.data.subarray(l * n2, (l + 1) * n2), p.grid);
    cap.textContent = `layer ${l + 1}\na ${p.a[l].toFixed(2)} um, SiN ${(100 * p.fill[l]).toFixed(0)} %`;
    const k = stackIndex(l + 1);
    fig.className = k >= 0 && k === S.layer ? 'on' : '';
    fig.onclick = () => { if (k >= 0) selectLayer(k); };
    fig.append(c, cap);
    box.appendChild(fig);
  }
}

function drawRun() {
  const at = (r) => r.step + 1;                                     // steps from 1, as the rest of the page names them
  const rows = S.rows, x = rows.map(at);                            // a skipped step has no values: the lines break
  const moved = rows.filter((r) => r.lens);                         // steps of a run that changes the lens
  const focused = rows.filter((r) => r.focus_um !== undefined);     // steps of a run that moves the focus height
  const gapped = rows.filter((r) => r.gap_um !== undefined);        // steps of a run that moves the gap under the router
  $('runLens').style.display = moved.length || focused.length || gapped.length ? '' : 'none';
  const empty = S.runDir ? 'no step yet' : 'Open a run folder or start a design run';
  const scored = rows.filter((r) => r.score !== undefined);
  PL.lines($('runJ'), [{ x, y: rows.map((r) => r.J), color: '#1f6fb2', label: 'J of the step (two field points)' },
    { x: scored.map(at), y: scored.map((r) => r.score), color: '#c8463e', label: 'J of the thresholded design',
      marker: true, width: 0 }], { xlabel: 'step', xstep: 1, ylabel: 'objective J (dB)', empty, zero: 0 });
  const ex = S.state.config.exposures;
  PL.lines($('runGain'), ex.map((phi, k) => ({ x, y: rows.map((r) => (r.gain_db ? r.gain_db[k] : null)),
    color: PL.css(ramp(k / Math.max(1, ex.length - 1), [[0.12, 0.2, 0.5], [0.2, 0.62, 0.55], [0.93, 0.7, 0.15]])),
    label: String(phi) })), { xlabel: 'step', xstep: 1, ylabel: 'gain over the CFA, outer point (dB)', empty, zero: 0,
    title: 'by exposure (photons per unit cell)' });     // the gain of the last field point of the step, the outer one
  const L = S.state.layers;
  PL.lines($('runA'), [...Array(L)].map((_, l) => ({ x, y: rows.map((r) => (r.a ? r.a[l] : null)),
    color: PL.css(ramp(l / Math.max(1, L - 1), [[0.1, 0.25, 0.55], [0.55, 0.75, 0.9]])) })),
  { xlabel: 'step', xstep: 1, ylabel: 'shift coefficient a (um)', empty, title: 'layers, top (dark) to bottom' });
  PL.lines($('runBeta'), [{ x, y: rows.map((r) => r.beta), color: '#6a3d9a' }], { xlabel: 'step', xstep: 1,
    ylabel: 'beta', empty, ymin: 0 });                // alone: the seconds per step are listed under Design run
  if (!moved.length && (focused.length || gapped.length)) {           // the heights that the run moves
    PL.lines($('runLens'), [focused.length ? { x: focused.map(at), y: focused.map((r) => r.focus_um),
      color: '#1f6fb2', label: 'lens focus above the router' } : null, gapped.length ? { x: gapped.map(at),
      y: gapped.map((r) => r.gap_um), color: '#c8463e', label: 'gap under the router' } : null].filter(Boolean),
    { xlabel: 'step', xstep: 1, ylabel: 'um', empty });
  }
  if (!moved.length) return;
  const from = S.geo.start || moved[0].lens, change = (k) => moved.map((r) => 100 * (r.lens[k] / from[k] - 1));
  PL.lines($('runLens'), [{ x: moved.map(at), y: change('efl'), color: '#1f6fb2', label: 'focal length' },
    { x: moved.map(at), y: change('fno'), color: '#c8463e', label: 'f-number', dash: [5, 3] }],
  { xlabel: 'step', xstep: 1, ylabel: 'change of the lens (%)', empty, zero: 0,
    title: S.geo.start ? 'from the start of the run' : 'from the first step' });
}

// ---- model tree and properties

function node(parent, text, { head = false, sw = null, check = null, dim = '', sel = false, click = null, title = '' } = {}) {
  const el = document.createElement('div');
  el.className = 'node' + (head ? ' head' : '') + (sel ? ' sel' : '');
  el.style.paddingLeft = head ? '8px' : '20px';
  if (title) el.title = title;
  if (check) {
    const c = document.createElement('input');
    c.type = 'checkbox';
    c.checked = check.on;
    c.onclick = (e) => { e.stopPropagation(); check.set(c.checked); };
    el.appendChild(c);
  }
  if (sw !== null) {
    const s = document.createElement('span');
    s.className = 'sw';
    s.style.background = sw;
    el.appendChild(s);
  }
  el.appendChild(document.createTextNode(text));
  if (dim) {
    const d = document.createElement('span');
    d.className = 'dim';
    d.textContent = dim;
    el.appendChild(d);
  }
  if (click) el.onclick = click;
  parent.appendChild(el);
}

function tree() {
  const t = $('tree');
  t.innerHTML = '';
  if (!S.geo) return;
  const part = (name, text, dim = '', title = '') => node(t, text, { dim, title, check: { on: !S.hidden[name], set: (on) => {
    S.hidden[name] = !on;
    macro.setVisible(name, on);
  } } });
  node(t, 'Optics', { head: true });
  part('lens', S.geo.name, S.geo.ideal || S.geo.name.includes('f/') ? '' : `f/${S.geo.fno.toFixed(1)}`);
  S.geo.elements.forEach((el, i) => part(`element ${i + 1}`, `element ${i + 1}`,
    el.glass.startsWith('n ') ? el.glass : `${el.glass}, n ${el.index.toFixed(3)}`));
  if (S.geo.start) part('start lens', 'lens at the start of the run', 'dashed');
  if (S.geo.focus && S.geo.focus.rest) part('lens at infinity', 'lens focused at infinity', 'dashed');
  part('stop', 'aperture stop', `r ${S.geo.stop.radius.toFixed(3)} mm`);
  part('sensor', 'sensor', `${S.geo.sensor.width.toFixed(2)} x ${S.geo.sensor.height.toFixed(2)} mm`);
  part('field points', 'field points of the design', `${S.state.pool.length}`);
  if (S.rows.some((r) => r.fields)) node(t, 'field points of the last design step', { sw: '#ffb300' });   // the rings
  if (Object.keys(S.sols).length) node(t, 'solved points', { sw: '#1f6fb2' });                            // on the sensor
  part('rays', 'rays to the selected point', '', 'The chief ray and rays through two rings of the stop, traced to the '
    + 'selected point at the selected wavelength');
  part('axis', 'optical axis');
  if (!S.stack) return;
  node(t, DEVICE[S.device], { head: true });
  const names = S.stack.materials.map((m) => m.name);
  const layers = S.stack.layers;
  for (let k = 0; k < layers.length; k++) {
    const l = layers[k], ks = [k];
    while (l.kind === 'microlens' && k + 1 < layers.length && layers[k + 1].kind === 'microlens') ks.push(++k);   // one node
    const mat = l.label !== undefined ? names[l.label] : { router: 'SiN', microlens: 'polymer', filters: 'dye G',
      trenches: 'trench' }[l.kind];
    const style = MATERIAL[mat] || {};
    const sw = style.color !== undefined ? '#' + style.color.toString(16).padStart(6, '0') : '#fff';
    const thick = ks.reduce((s, q) => s + layers[q].thickness, 0);
    node(t, ks.length > 1 ? `microlens, ${ks.length} steps` : micro.layerName(ks[0]), { sw, sel: ks.includes(S.layer),
      dim: `${(1000 * thick).toFixed(0)} nm`, click: () => selectLayer(ks[0]),
      check: { on: !micro.hidden.has(ks[0]), set: (on) => ks.forEach((q) => micro.setHidden(q, !on)) } });
  }
  node(t, S.stack.silicon ? `silicon, ${S.stack.si_depth} um` : 'photodiode plane (SiO2 below)',
    { sw: S.stack.silicon ? '#858c95' : '#aeb8c2' });
}

// The surfaces of the lens; under a value that the design run has changed, the value at the start of the run.
function surfaceTable() {
  const g = S.geo, s0 = g.start ? g.start.surfaces : [];
  const radius = (c) => (Math.abs(c) < 1e-12 ? 'plane' : (1 / c).toFixed(4));
  const cell = (now, old) => now + (old !== undefined && old !== now ? `<br><span class="was">${old}</span>` : '');
  const list = (a) => a.map((v) => v.toExponential(3)).join(', ');
  const conic = g.surfaces.some((s, i) => s.conic || (s0[i] && s0[i].conic));
  const head = ['', 'radius (mm)', 'thickness (mm)', conic ? 'conic' : null, 'medium'];
  const body = g.surfaces.map((s, i) => {
    const o = s0[i];
    const tip = s.aspheres.some(Boolean) || (o && o.aspheres.some(Boolean))
      ? ` title="aspheres ${list(s.aspheres)}${o ? `; at the start ${list(o.aspheres)}` : ''}"` : '';
    const cells = [`${i + 1}${s.stop ? ' stop' : ''}`, cell(radius(s.curvature), o && radius(o.curvature)),
      cell(s.thickness.toFixed(4), o && o.thickness.toFixed(4)),
      conic ? cell(s.conic.toFixed(4), o && o.conic.toFixed(4)) : null, s.glass];
    return `<tr${tip}>${cells.filter((v) => v !== null).map((v) => `<td>${v}</td>`).join('')}</tr>`;
  });
  return `<h4>Lens surfaces${g.start ? ' (below: at the start of the run)' : ''}</h4><table class="surf"><tr>`
    + head.filter((h) => h !== null).map((h) => `<th>${h}</th>`).join('') + '</tr>' + body.join('') + '</table>';
}

function props() {
  const p = $('props');
  if (!S.state || !S.field) return;
  const rowsOf = (title, rows) => `<h4>${title}</h4><table>`
    + rows.filter(Boolean).map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join('') + '</table>';
  const f = S.field, c = S.state.config, st = S.stack, s = solution(), g0 = S.geo.start, fo = S.geo.focus;
  const near = fo && fo.distance;                     // the lens is focused on a plane
  const laid = Math.abs(f.shift_cra - f.cra) > 0.005 ? ` (layers laid out for ${f.shift_cra.toFixed(2)})` : '';
  const was = (v, v0, digits) => v.toFixed(digits) + (g0 ? ` <span class="was">(start ${v0.toFixed(digits)})</span>` : '');
  let html = S.state.notes.map((n) => `<div class="note">${n}</div>`).join('');
  html += rowsOf('Sensor point', [['position', `${xyText(S.sel.x, S.sel.y, 3)} mm`],
    ['image height', `${Math.hypot(S.sel.x, S.sel.y).toFixed(3)} mm`], ['chief-ray angle', `${f.cra.toFixed(2)} deg${laid}`],
    ['azimuth', `${f.az.toFixed(1)} deg`], ['relative illumination', f.illumination.toFixed(3)],
    ['plane waves', `${f.n} (grid ${f.ds})`],
    f.opd_rms ? ['wavefront error', `${f.opd_rms[S.j].toFixed(3)} waves rms at ${wl()} nm`] : null]);
  html += rowsOf('Optics', [['lens', S.geo.name],
    S.geo.ideal ? ['numerical aperture', c.na] : ['focal length', `${was(S.geo.efl, g0 && g0.efl, g0 ? 4 : 3)} mm`],
    S.geo.ideal ? null : ['f-number', was(S.geo.fno, g0 && g0.fno, g0 ? 4 : 2)],
    ['stop radius', `${S.geo.stop.radius.toFixed(3)} mm`],
    fo ? ['focus', near ? `${distanceText(fo.distance)} from the sensor` : 'infinity'] : null,
    near ? ['lens moved', `${(1000 * fo.shift).toFixed(1)} um toward the object`] : null,
    near ? ['magnification', fo.magnification.toFixed(4)] : null,
    near ? ['working f-number', fo.working_fno.toFixed(3)] : null,
    fo && (fo.layout || null) !== fo.distance ? ['layers laid out for', `focus at ${distanceText(fo.layout)}`] : null,
    ['sensor half diagonal', `${S.state.half} mm`], ['chief ray at the corner', `${c.cra_corner} deg (nominal)`],
    !S.geo.ideal && c.lens_lr > 0 ? ['optimized with the router', c.lens_variables.join(', ')] : null]);
  if (S.geo.sizes) {                                    // the lens and its sensor against the ranges of phone cameras
    const out = S.geo.sizes.filter((q) => !q.ok).length;
    html += `<h4>Phone camera ranges${out ? ` (${out} outside)` : ''}</h4><table class="surf">`
      + S.geo.sizes.map((q) => `<tr${q.ok ? '' : ' class="out"'}><td>${q.name}</td>`
        + `<td>${q.value === null ? 'none' : q.value.toFixed(2)}</td><td>${q.low}&nbsp;to&nbsp;${q.high}</td></tr>`).join('')
        + '</table>';
  }
  if (S.geo.surfaces) html += surfaceTable();
  if (st) {
    const side = (v) => `${Math.abs(v).toFixed(2)} um ${v < 0 ? 'below' : 'above'}`;
    html += rowsOf('Pixel', [['shown', DEVICE[S.device].toLowerCase()],
      ['photodiode model', PHOTODIODE[st.photodiode]], ['unit cell', `${st.period} um (2 x 2 pixels)`],
      ['height above the photodiodes', `${st.height.toFixed(3)} um`], ['lens focus', st.focus_above === null
        ? 'on the photodiode plane' : `${side(st.focus_above)} the router (${side(st.focus)} the photodiodes)`],
      ['pattern grid', `${st.grid} x ${st.grid}`],
      ['materials (index at 540 nm)', st.materials.map((m) => `${m.name} ${m.n.toFixed(2)}`
        + (m.k > 1e-4 ? ` + ${m.k.toFixed(3)}i` : '')).join('<br>')]]);
    if (S.layer >= 0 && st.layers[S.layer]) {
      const l = st.layers[S.layer];
      html += rowsOf(`Layer: ${micro.layerName(S.layer)}`, [['thickness', `${(1000 * l.thickness).toFixed(0)} nm`],
        ['top', `${l.top.toFixed(3)} um`], l.a !== undefined ? ['shift coefficient a', `${l.a.toFixed(3)} um`] : null,
        l.shift ? ['shift here', `${(1000 * l.shift[0]).toFixed(0)}, ${(1000 * l.shift[1]).toFixed(0)} nm`] : null,
        l.fill !== undefined && l.kind === 'router' ? ['SiN share', `${(100 * l.fill).toFixed(1)} %`] : null]);
    }
  }
  if (s) {
    const p4 = [0, 1, 2, 3].map((b) => s.H0[b][S.j] / s.illumination);
    html += rowsOf(`Solution at ${wl()} nm${stepOf(s)}`, [['photodiode model', PHOTODIODE[s.photodiode]],
      ['orders', `${2 * s.orders + 1} x ${2 * s.orders + 1}`], ['plane waves', `${s.n} (grid ${s.ds})`],
      ...S.state.sites.map((n, b) => [`share on ${n}`, p4[b].toFixed(3)]),
      ['counted in total', p4.reduce((a, b) => a + b, 0).toFixed(3)], ['electrons per counted photon', s.qe[S.j].toFixed(3)],
      s.step !== null ? ['design step', s.step + 1] : null]);
  }
  const last = S.rows.filter((r) => !r.skipped).pop();
  if (S.runDir) {
    const at = S.progress && S.progress.written !== null ? `, last written ${clockText(S.progress.written)}` : '';
    const t = c.layers_um.map((v) => +v.toFixed(3));
    const scored = S.rows.filter((r) => r.score !== undefined).pop();      // the last evaluation of the binary design
    const skipped = S.rows.filter((r) => r.skipped).length;
    const state = S.running ? 'running' : S.followed ? `running elsewhere${at}`
      : last && last.step + 1 >= c.steps ? 'finished' : `not running${at}`;
    html += rowsOf('Design run', [['folder', S.runDir], ['state', state],
      S.progress && S.progress.left ? ['time left', S.progress.left] : null,
      ['step', last ? `${last.step + 1} of ${c.steps}` : 'none yet'], skipped ? ['skipped steps', skipped] : null,
      last ? ['J of the step', last.J.toFixed(3) + ' dB'] : null, scored ? ['J of the thresholded design',
        `${scored.score.toFixed(3)} dB at step ${scored.step + 1} (worst field point ${scored.worst.toFixed(3)} dB)`] : null,
      last ? ['beta', +last.beta.toPrecision(3)] : null, last && last.s ? ['seconds per step', last.s] : null,
      ['layers', t.every((v) => v === t[0]) ? `${t.length} x ${t[0]} um` : `${t.join(', ')} um`],
      ['orders, pupil grid', `${2 * c.orders + 1} x ${2 * c.orders + 1}, ${c.ds}`]]);
  } else if (S.state.opened) html += rowsOf('Design', [['design file', S.state.opened]]);
  p.innerHTML = html;
}

// ---- design run

// The log of a run started from this page, kept at its end while it is read there.
function showLog(text) {
  const el = $('log'), t = text === null ? 'The log is kept for design runs started from this page.' : text;
  if (el.textContent === t) return;
  const end = el.scrollTop + el.clientHeight >= el.scrollHeight - 4;
  el.textContent = t;
  if (end) el.scrollTop = el.scrollHeight;
}

async function poll() {
  let r;
  try {
    r = await api('run', { since: S.rows.length });
  } catch (e) {                                       // a refused connection: three in a row, and the server has stopped
    if (!(e instanceof TypeError)) return fail(e);
    if (++S.misses >= 3) {
      $('runBadge').textContent = 'no answer from the server';
      $('runBadge').className = 'badge failed';
      $('statusRight').textContent = '';
    }
    return;
  }
  S.misses = 0;
  try {
    if (r.dir !== S.runDir || r.config_version !== S.state.config_version) {    // another folder or new settings
      await reload(false);
      return poll();
    }
    if (r.n < S.rows.length) {                        // a shorter history: it is asked for anew
      S.rows = [];
      return poll();
    }
    const grew = r.rows.length > 0, was = S.running, wasFollowed = S.followed;
    S.rows.push(...r.rows);
    S.running = r.running;
    const badge = $('runBadge');
    const last = S.rows.filter((q) => !q.skipped).pop();
    const done = last ? last.step + 1 : 0;
    // a run that another machine writes into the folder, where no process of this server has ended: a new step came
    // within ten minutes, or three steps of it
    S.followed = !r.running && r.exit === null && !!r.dir && r.age !== null && r.age < Math.max(600, 3 * (r.per_step || 0))
      && done < r.steps;
    const live = r.running || S.followed;
    const left = live && r.per_step && done < r.steps ? timeText((r.steps - done) * r.per_step) : '';
    S.progress = { left, written: r.age === null ? null : Date.now() - 1000 * r.age };
    const rest = left ? `, ${left} left` : '';
    badge.textContent = live ? `${r.running ? 'running' : 'following'}, step ${done} of ${r.steps}`
      : r.dir ? (r.stopped ? `stopped at step ${done} of ${r.steps}` : r.exit ? `ended (exit ${r.exit})`
        : `step ${done} of ${r.steps}`) : 'no run';
    badge.className = 'badge' + (live ? ' running' : r.exit && !r.stopped ? ' failed' : '');
    $('statusRight').textContent = live ? `design run: step ${done} of ${r.steps} (${Math.round(100 * done / r.steps)} %)`
      + rest : '';
    $('btnStop').disabled = !r.running;
    $('btnRun').disabled = r.running;
    showLog(r.log);
    if (grew || was !== r.running || wasFollowed !== S.followed) {
      drawRun();
      tree();                                           // with the rings of the last step
      props();
      drawRings();
    }
    if (r.version !== S.version) {
      S.version = r.version;
      const moves = S.state.lens && S.state.config.lens_lr > 0;       // the run changes the lens: the optics follow
      if (moves) {
        S.geo = await api('lens');
        showLens(false);
      }
      await loadPatterns();
      if (moves) await select(S.sel.x, S.sel.y); else await refreshStack();
      tree();
      props();                                          // the pixel of this step
      const s = solution();                             // after each step: a solution of the step at the selected point
      if ($('autoSolve').checked && !S.solving && S.patterns.step !== null && (!s || s.step !== S.patterns.step)) solve();
    }
    if (was && !r.running && r.exit !== null && !r.stopped) {      // the run of the page has ended by itself: told after
      status(r.exit ? `design run ended (exit ${r.exit})` : 'design run finished');     // the views of its last step
    }
  } catch (e) { fail(e); }
}

// ---- dialogs

function dialog(id, fill, done) {
  const d = $(id), f = d.querySelector('form');
  fill(f.elements);
  d.returnValue = '';
  f.querySelector('button[value=cancel]').onclick = () => d.close();    // a plain button: Enter presses the primary one
  d.onclose = async () => {
    if (d.returnValue !== 'ok') return;
    try { await done(f.elements); } catch (e) {
      fail(e);
      d.returnValue = '';
      d.showModal();                                  // again, with what was typed, to be corrected
    }
  };
  d.showModal();
}

$('btnOpen').onclick = () => dialog('dlgOpen', (e) => { e.path.value = S.state.opened || ''; }, async (e) => {
  await api('open', { path: pathOf(e.path.value), layers: e.layers.value.trim() }, true);
  S.rows = [];
  if (await reload()) status(`opened ${pathOf(e.path.value)}`);
});

$('btnOptics').onclick = () => dialog('dlgOptics', (e) => {         // the optics in use: an example, a file or the ideal pupil
  const from = S.state.lens_path, example = ['', 'phone', 'triplet', 'doublet'].includes(from);
  e.kind.value = example ? from : 'file';
  e.lens.value = example ? '' : from;
  e.kind.onchange = () => { e.lens.disabled = e.kind.value !== 'file'; };
  e.kind.onchange();
  e.half.value = S.state.half;
}, async (e) => {
  const lens = e.kind.value === 'file' ? pathOf(e.lens.value) : e.kind.value;
  if (e.kind.value === 'file' && !lens) throw new Error('give the prescription file of the lens');
  const half = e.kind.value === 'file' || !lens || lens === S.state.lens_path || +e.half.value !== S.state.half
    ? e.half.value : '';                              // or the sensor of another example lens
  await api('optics', { lens, half }, true);
  if (await reload()) status(`optics: ${S.state.lens || 'ideal pupil'}, half diagonal ${S.state.half} mm`);
});

$('btnPixel').onclick = () => dialog('dlgPixel', (e) => {
  const p = S.state.pixel, c = S.state.cfa_pixel;
  e.photodiode.value = S.state.photodiode;
  for (const k of ['dti_depth_um', 'dti_width_um', 'si_depth_um', 'spacer_um']) e[k].value = p[k];
  e.spacer_um.labels[0].firstChild.textContent = p.filters ? 'SiO2 under the filters (um)' : 'Router to photodiodes (um)';
  e.arc.checked = !!p.arc;
  e.microlens.checked = p.microlens;
  e.cfa_ml_height_um.value = c.ml_height_um;
  e.cfa_cf_um.value = c.cf_um;
  e.cfa_grid_width_um.value = c.grid_width_um;
}, async (e) => {
  const both = { dti_depth_um: +e.dti_depth_um.value, dti_width_um: +e.dti_width_um.value, si_depth_um: +e.si_depth_um.value };
  const arc = (p) => (e.arc.checked ? p.arc || [2.1, 0.065] : null);   // the layer of the pixel, or that of stacks.ARC
  // the filters of the color-filter pixel, and of a router pixel that has filters of its own
  const filters = { cf_um: +e.cfa_cf_um.value, grid_width_um: +e.cfa_grid_width_um.value };
  await api('pixel', { fields: { ...both, arc: arc(S.state.pixel), spacer_um: +e.spacer_um.value,
    microlens: e.microlens.checked, ...(S.state.pixel.filters ? filters : {}) }, photodiode: e.photodiode.value }, true);
  await api('pixel', { cfa: true, fields: { ...both, arc: arc(S.state.cfa_pixel), ml_height_um: +e.cfa_ml_height_um.value,
    ...filters } }, true);
  if (await reload(false)) status('pixel changed');
});

$('btnRun').onclick = () => dialog('dlgRun', (e) => {
  const c = S.state.config;
  S.demo = false;
  e.out.value = S.followed ? '' : S.runDir || '';     // not the folder of a run that another process writes
  e.nlayers.value = c.layers_um.length;
  e.thick.value = +c.layers_um[0].toFixed(3);
  for (const k of ['grid', 'orders', 'ds', 'steps', 'pool', 'design_crops', 'filters']) e[k].value = c[k];
  e.design.value = S.device === 'router_cf' || S.state.pixel.filters ? 'router_cf' : 'router';
  e.photodiode.value = c.photodiode === 'dti' || (c.photodiode === 'plane' && e.design.value === 'router_cf') ? 'column'
    : c.photodiode;                                   // a router on color filters is designed on silicon
  e.cfa_model.value = c.cfa_model;
  e.init.value = 0.5;
  e.device.innerHTML = S.state.devices.map((d) => `<option>${d}</option>`).join('');
  e.device.value = 'cpu';
  e.threads.value = S.state.threads;
  e.noise.value = Object.keys(c.noise).length ? JSON.stringify(c.noise) : '';
  e.synthetic.checked = !c.design_crops;
  e.lensRun.disabled = !S.state.lens;                               // the ideal pupil has no lens variables
  e.lens_lr.value = S.state.lens ? c.lens_lr : 0;
  for (const k of LENS_VARIABLES) e['lens_' + k].checked = c.lens_variables.includes(k);
}, async (e) => {
  let noise;
  try { noise = JSON.parse(e.noise.value.trim() || '{}'); } catch (err) {
    throw new Error('sensor noise: not JSON, e.g. ' + e.noise.placeholder);
  }
  const c = S.state.config, n = +e.nlayers.value, t = +e.thick.value;
  const layers = n === c.layers_um.length && t === +c.layers_um[0].toFixed(3) ? c.layers_um : Array(n).fill(t);  // as filled
  const config = { ...(S.demo ? {} : c), layers_um: layers, grid: +e.grid.value, orders: +e.orders.value, ds: +e.ds.value,
    steps: +e.steps.value, pool: +e.pool.value, photodiode: e.photodiode.value, cfa_model: e.cfa_model.value, pixel: {},
    design_crops: pathOf(e.design_crops.value), filters: pathOf(e.filters.value), noise,
    lens_lr: e.lensRun.disabled ? 0 : +e.lens_lr.value,
    lens_variables: LENS_VARIABLES.filter((k) => e['lens_' + k].checked) };
  await api('start', { out: pathOf(e.out.value), config, init: +e.init.value, device: e.device.value,
    threads: +e.threads.value, synthetic: e.synthetic.checked, on_filters: e.design.value === 'router_cf' }, true);
  S.rows = [];
  S.running = true;                                   // until the state of the run says otherwise
  const ok = await reload();
  document.querySelector('#tabs [data-tab=run]').click();
  if (ok) status('design run started');
});

$('demoPreset').onclick = () => {
  const e = $('dlgRun').querySelector('form').elements;
  const ds = Math.min(0.15, Math.round(200 * S.state.ds) / 100);   // twice that of the views: plane waves in a small pupil
  Object.entries({ nlayers: 4, thick: 0.25, grid: 32, orders: 3, ds, steps: 60, pool: 6, threads: 1, design: 'router',
    photodiode: 'plane', cfa_model: 'ideal', noise: '', lens_lr: 0 }).forEach(([k, v]) => { e[k].value = v; });
  e.synthetic.checked = true;
  e.out.value = '';                                   // a new folder: that of the open run holds another design
  S.demo = true;                                      // and the other settings of the design, not those of the open run
};

$('btnStop').onclick = async () => {
  try { await api('stop', {}, true); status('design run stopped'); } catch (e) { fail(e); }
};
$('btnSolve').onclick = solve;
$('focus').oninput = () => showFocus(+$('focus').value ? 1000 / +$('focus').value : null);
$('focus').onchange = async () => {
  if (S.focusing) return;                                 // the request under way sends the slider again when it is back
  S.focusing = true;
  for (let d = null; d !== +$('focus').value;) {
    d = +$('focus').value;
    try {
      S.state = await api('focus', { distance: d ? 1000 / d : '' }, true);
      S.version = S.state.version;
      ribbon();                                           // the pupil grid of the views follows the focus
      S.geo = await api('lens');
      S.sols = {};                                        // the solutions were those of the other focus
      showLens(false);
      if (await select(S.sel.x, S.sel.y)) status(`focused at ${distanceText(S.state.focus)}`);
    } catch (e) {
      fail(e);
      $('focus').value = S.state.focus ? 1000 / S.state.focus : 0;
      break;
    }
  }
  S.focusing = false;
  showFocus();
};
$('device').onchange = async () => {
  S.device = $('device').value;
  if (await select(S.sel.x, S.sel.y)) microVp.view('fit');          // seen from where the view was turned
};
$('pupilColor').onchange = drawPupil;
$('pupilCanvas').onclick = (e) => { if (S.pupilHit) selectWave(S.pupilHit(e)); };
document.querySelectorAll('[data-view]').forEach((b) => { b.onclick = () => microVp.view(b.dataset.view); });
document.querySelectorAll('[data-lens-view]').forEach((b) => { b.onclick = () => macroVp.view(b.dataset.lensView); });
document.querySelectorAll('#tabs button').forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll('#tabs button').forEach((q) => q.classList.toggle('on', q === b));
    document.querySelectorAll('.tab').forEach((q) => q.classList.toggle('on', q.id === 'tab-' + b.dataset.tab));
    if (b.dataset.tab === 'run') drawRun();
    else if (b.dataset.tab === 'log') $('log').scrollTop = $('log').scrollHeight;      // its last lines
    else draw();
  };
});
$('explode').oninput = () => micro.setOptions({ explode: +$('explode').value });
$('section').onchange = () => {
  $('sectionPos').disabled = !$('section').checked;
  micro.setOptions({ section: $('section').checked });
};
$('sectionPos').oninput = () => micro.setOptions({ sectionPos: +$('sectionPos').value });
$('showRays').onchange = () => micro.setOptions({ rays: $('showRays').checked });
$('showMap').onchange = () => micro.setOptions({ map: $('showMap').checked });
$('repeat').onchange = () => micro.setOptions({ repeat: $('repeat').checked });
window.addEventListener('resize', () => { if (S.state) { draw(); drawRun(); } });

const pollLoop = () => poll().finally(() => setTimeout(pollLoop, 1500));          // the next poll when this one is done

reload().then((ok) => {
  if (ok) status('ready');
  pollLoop();
}).catch(fail);
