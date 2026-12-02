// 2D plots on canvases: line plots with a full frame, the pupil in direction-sine space, intensity maps and layer patterns.

export function wlColor(nm) {
  let r = 0, g = 0, b = 0;
  if (nm < 440) { r = (440 - nm) / 60; b = 1; } else if (nm < 490) { g = (nm - 440) / 50; b = 1; }
  else if (nm < 510) { g = 1; b = (510 - nm) / 20; } else if (nm < 580) { r = (nm - 510) / 70; g = 1; }
  else if (nm < 645) { r = 1; g = (645 - nm) / 65; } else { r = 1; }
  return [r, g, b];
}

export const css = ([r, g, b]) => `rgb(${Math.round(255 * r)}, ${Math.round(255 * g)}, ${Math.round(255 * b)})`;

function setup(canvas) {
  const r = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.max(1, Math.round(w * r));
  canvas.height = Math.max(1, Math.round(h * r));
  const g = canvas.getContext('2d');
  g.setTransform(r, 0, 0, r, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = '11px Segoe UI, Arial';
  return { g, w, h };
}

// About n ticks from lo to hi, on a step of 1, 2 or 5 times a power of ten and at least `least`, that the list carries
// as its step.
function ticks(lo, hi, n = 5, least = 0) {
  const span = hi - lo || 1, step0 = Math.pow(10, Math.floor(Math.log10(span / n)));
  const step = Math.max(least, [1, 2, 5, 10].map((m) => m * step0).find((s) => span / s <= n + 0.5));
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * span; v += step) out.push(Math.abs(v) < 1e-12 ? 0 : v);
  out.step = step;
  return out;
}

// A tick with the decimals that its step needs, so that no two ticks read the same.
const fmt = (v, step) => String(+v.toFixed(Math.max(0, -Math.floor(Math.log10(step)))));

// Frame with ticks on all four sides, and the rows of the legend (o.legend: series with labels) at its top, above the
// range of the data; returns the maps from data to pixels and the places [series, x, y] of the legend entries.
function frame(g, w, h, o) {
  const L = 46, R = 10, T = o.title ? 20 : 8, B = 30;
  const x0 = L, x1 = w - R, y0 = h - B, y1 = T;
  const keys = [];
  let lx = x0 + 8, ly = y1 + 10;
  for (const s of o.legend || []) {
    const tw = g.measureText(s.label).width + 26;
    if (lx + tw > x1 && lx > x0 + 8) { lx = x0 + 8; ly += 13; }
    keys.push([s, lx, ly]);
    lx += tw + 4;
  }
  const top = keys.length ? ly + 10 : y1;                  // of the range of the data, below the legend
  const X = (v) => x0 + (v - o.xmin) / (o.xmax - o.xmin || 1) * (x1 - x0);
  const Y = (v) => y0 + (v - o.ymin) / (o.ymax - o.ymin || 1) * (top - y0);
  g.fillStyle = '#fff';
  g.fillRect(x0, y1, x1 - x0, y0 - y1);
  g.strokeStyle = '#1f2933';
  g.fillStyle = '#1f2933';
  g.lineWidth = 1;
  g.strokeRect(x0 + 0.5, y1 + 0.5, x1 - x0, y0 - y1);
  const xt = o.xticks || ticks(o.xmin, o.xmax, 6, o.xstep);
  g.textAlign = 'center';
  g.textBaseline = 'top';
  for (const v of xt) {
    const x = Math.round(X(v)) + 0.5;
    g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y0 - 4); g.moveTo(x, y1); g.lineTo(x, y1 + 4); g.stroke();
    g.fillText(fmt(v, xt.step), x, y0 + 3);
  }
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  const yt = ticks(o.ymin, o.ymax, 5);
  for (const v of yt) {
    const y = Math.round(Y(v)) + 0.5;
    g.beginPath(); g.moveTo(x0, y); g.lineTo(x0 + 4, y); g.moveTo(x1, y); g.lineTo(x1 - 4, y); g.stroke();
    g.fillText(fmt(v, yt.step), x0 - 4, y);
  }
  g.textAlign = 'center';
  g.textBaseline = 'bottom';
  if (o.xlabel) g.fillText(o.xlabel, (x0 + x1) / 2, h - 2);
  if (o.title) { g.textBaseline = 'top'; g.textAlign = 'left'; g.fillText(o.title, x0, 4); }
  if (o.ylabel) {
    g.save();
    g.translate(11, (y0 + y1) / 2);
    g.rotate(-Math.PI / 2);
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(o.ylabel, 0, 0);
    g.restore();
  }
  return { X, Y, x0, x1, y0, y1, keys };
}

// series: [{x, y, color, label, dash, marker, width}] (width 0: the dots alone); options: xlabel, ylabel, title, ymin,
// ymax, xmin, xmax, xstep (the least step of the x ticks), zero.
export function lines(canvas, series, o = {}) {
  if (canvas.clientWidth < 90 || canvas.clientHeight < 60) return;         // a hidden tab
  const { g, w, h } = setup(canvas);
  const xs = series.flatMap((s) => s.x), ys = series.flatMap((s) => s.y).filter((v) => v !== null && isFinite(v));
  if (!xs.length || !ys.length) {
    g.fillStyle = '#6b7682';
    g.textAlign = 'center';
    g.fillText(o.empty || 'no data', w / 2, h / 2);
    return;
  }
  const ymin = Math.min(...ys), ymax = Math.max(...ys), named = series.filter((s) => s.label);
  const pad = 0.06 * (ymax - ymin || Math.abs(ymax) || 1);
  const opt = { ...o, xmin: o.xmin ?? Math.min(...xs), xmax: o.xmax ?? Math.max(...xs), ymin: o.ymin ?? ymin - pad,
    ymax: o.ymax ?? ymax + pad, legend: named };
  if (opt.xmin === opt.xmax) { opt.xmin -= 0.5; opt.xmax += 0.5; }
  const f = frame(g, w, h, opt);
  g.save();
  g.beginPath();
  g.rect(f.x0 - 3, f.y1 - 3, f.x1 - f.x0 + 6, f.y0 - f.y1 + 6);         // whole dots on the edges of the frame
  g.clip();
  if (o.zero !== undefined) {
    g.strokeStyle = '#9aa4ae';
    g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(f.x0, f.Y(o.zero)); g.lineTo(f.x1, f.Y(o.zero)); g.stroke();
    g.setLineDash([]);
  }
  for (const s of series) {
    g.strokeStyle = g.fillStyle = s.color;
    g.lineWidth = s.width || 1.6;
    g.setLineDash(s.dash || []);
    g.beginPath();
    let pen = false;
    s.x.forEach((x, i) => {
      const y = s.y[i];
      if (y === null || !isFinite(y)) { pen = false; return; }
      if (pen) g.lineTo(f.X(x), f.Y(y)); else g.moveTo(f.X(x), f.Y(y));
      pen = true;
    });
    if (s.width !== 0) g.stroke();
    g.setLineDash([]);
    const ok = (i) => s.y[i] !== null && isFinite(s.y[i]);          // a point between gaps makes no line: it gets a dot
    s.x.forEach((x, i) => {
      if (ok(i) && (s.marker || (!ok(i - 1) && !ok(i + 1)))) { g.beginPath(); g.arc(f.X(x), f.Y(s.y[i]), 2.4, 0, 7); g.fill(); }
    });
  }
  g.restore();
  g.textBaseline = 'middle';
  g.textAlign = 'left';
  for (const [s, lx, ly] of f.keys) {
    g.strokeStyle = g.fillStyle = s.color;
    if (s.width === 0) {                                    // dots alone
      g.beginPath(); g.arc(lx + 7, ly, 2.4, 0, 7); g.fill();
    } else {
      g.lineWidth = 2;
      g.setLineDash(s.dash || []);
      g.beginPath(); g.moveTo(lx, ly); g.lineTo(lx + 14, ly); g.stroke();
      g.setLineDash([]);
    }
    g.fillStyle = '#1f2933';
    g.fillText(s.label, lx + 18, ly);
  }
}

// The plane waves of a pupil as cells of the grid in direction-sine space.  colors: one css color per plane wave.
// Returns a function (event) -> index of the plane wave under the pointer, or -1.
export function pupil(canvas, field, colors, selected = -1) {
  if (canvas.clientWidth < 90 || canvas.clientHeight < 90) return null;    // a hidden tab
  const { g, w, h } = setup(canvas);
  const s = Math.sin(field.cra * Math.PI / 180), az = field.az * Math.PI / 180;
  const cx = s * Math.cos(az), cy = s * Math.sin(az);
  const ext = Math.max(...field.sx.map((v, i) => Math.hypot(v - cx, field.sy[i] - cy)), field.ds) + 1.2 * field.ds;
  const size = Math.min(w - 56, h - 44), x0 = 46, y1 = 8;
  const o = { xmin: cx - ext, xmax: cx + ext, ymin: cy - ext, ymax: cy + ext, xlabel: 'direction sine along x',
    ylabel: 'along y', xticks: ticks(cx - ext, cx + ext) };              // as many as along y: the same step
  const f = frame(g, x0 + size + 10, y1 + size + 30, o);
  const k = (f.x1 - f.x0) / (2 * ext), c = 0.5 * field.ds * k * 0.92;
  g.save();
  g.beginPath();
  g.rect(f.x0, f.y1, f.x1 - f.x0, f.y0 - f.y1);
  g.clip();
  field.sx.forEach((sx, n) => {
    g.fillStyle = colors[n];
    g.fillRect(f.X(sx) - c, f.Y(field.sy[n]) - c, 2 * c, 2 * c);
  });
  g.strokeStyle = '#6b7682';
  g.setLineDash([4, 3]);
  g.beginPath();
  g.arc(f.X(cx), f.Y(cy), field.na * k, 0, 2 * Math.PI);          // the pupil on the axis, moved to the chief ray
  g.stroke();
  g.setLineDash([]);
  g.strokeStyle = '#101418';
  g.beginPath(); g.moveTo(f.X(cx) - 5, f.Y(cy)); g.lineTo(f.X(cx) + 5, f.Y(cy));
  g.moveTo(f.X(cx), f.Y(cy) - 5); g.lineTo(f.X(cx), f.Y(cy) + 5); g.stroke();
  if (selected >= 0 && selected < field.n) {
    g.strokeStyle = '#cc00cc';                                       // as the plane wave in the pixel view
    g.lineWidth = 2;
    g.strokeRect(f.X(field.sx[selected]) - c - 1, f.Y(field.sy[selected]) - c - 1, 2 * c + 2, 2 * c + 2);
  }
  g.restore();
  return (e) => {
    const r = canvas.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    let best = -1, d = 1e9;
    field.sx.forEach((sx, n) => {
      const q = Math.hypot(f.X(sx) - px, f.Y(field.sy[n]) - py);
      if (q < d) { d = q; best = n; }
    });
    return d <= 1.6 * c + 2 ? best : -1;
  };
}

// Intensity map (Float32Array [n, n], index i along x) in the color of a wavelength, with the borders of the four sites.
export function heat(canvas, data, max, color, px = 150) {
  const n = Math.round(Math.sqrt(data.length)), r = window.devicePixelRatio || 1;
  canvas.width = canvas.height = Math.round(px * r);           // in pixels of the screen, sharp at any display scaling
  const g = canvas.getContext('2d'), img = g.createImageData(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = Math.pow(Math.min(1, data[i * n + j] / max), 0.6), o = 4 * ((n - 1 - j) * n + i);
      const wt = Math.max(0, 1.6 * v - 0.9);
      for (let c = 0; c < 3; c++) img.data[o + c] = 255 * Math.min(1, color[c] * v + wt * (1 - color[c]));
      img.data[o + 3] = 255;
    }
  }
  const tmp = document.createElement('canvas');
  tmp.width = tmp.height = n;
  tmp.getContext('2d').putImageData(img, 0, 0);
  g.setTransform(r, 0, 0, r, 0, 0);
  g.imageSmoothingEnabled = false;
  g.drawImage(tmp, 0, 0, px, px);
  g.strokeStyle = 'rgba(255, 255, 255, .7)';
  g.lineWidth = 1;
  g.beginPath(); g.moveTo(px / 2, 0); g.lineTo(px / 2, px); g.moveTo(0, px / 2); g.lineTo(px, px / 2); g.stroke();
  g.fillStyle = 'rgba(255, 255, 255, .9)';
  g.font = 'bold 11px Segoe UI, Arial';
  [['R', 4, px - 5], ['G2', px / 2 + 4, px - 5], ['G1', 4, 13], ['B', px / 2 + 4, 13]]
    .forEach(([t, x, y]) => g.fillText(t, x, y));
}

// One layer pattern (Uint8Array [N, N], 255 = SiN, index i along x).
export function thumb(canvas, data, N) {
  canvas.width = canvas.height = N;
  const g = canvas.getContext('2d'), img = g.createImageData(N, N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const v = data[i * N + j] / 255, o = 4 * ((N - 1 - j) * N + i);
      img.data[o] = 255 - 211 * v;
      img.data[o + 1] = 255 - 128 * v;
      img.data[o + 2] = 255 - 71 * v;
      img.data[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
}
