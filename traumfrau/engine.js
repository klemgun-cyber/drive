// Reine Logik ohne DOM: Lernmodell, Turnierbaum, Morphing.
export const ROUNDS = 10, PER = 5;

export function rng(seed) { // mulberry32
  return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function cholesky(A) {
  const n = A.length, L = A.map(() => new Float64Array(n));
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = A[i][j]; for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
    L[i][j] = i === j ? Math.sqrt(s) : s / L[j][j];
  }
  return L;
}
const back = (L, y) => { // L^T x = y
  const n = y.length, x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; }
  return x;
};
const solve = (L, b) => {
  const n = b.length, y = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
  return back(L, y);
};

/* Bayessches Wahlmodell: P(Wahl i aus 5) = softmax(w·v_i), w ~ N(0, I·PRIOR).
   fit() liefert den wahrscheinlichsten Geschmack m und die Unsicherheit (Cholesky L der Präzision). */
const PRIOR = 1;
export function fit(faces, rounds, picks) {
  const d = faces[0].v.length, m = new Float64Array(d); let L;
  for (let it = 0; it < 12; it++) { // Newton
    const g = Float64Array.from(m, x => -x / PRIOR);
    const H = Array.from({ length: d }, (_, i) => { const r = new Float64Array(d); r[i] = 1 / PRIOR; return r; });
    picks.forEach((pick, t) => {
      const X = rounds[t].map(i => faces[i].v), s = X.map(x => dot(m, x)), mx = Math.max(...s);
      const e = s.map(x => Math.exp(x - mx)), z = e.reduce((a, b) => a + b), p = e.map(x => x / z);
      const mu = new Float64Array(d); X.forEach((x, k) => { for (let i = 0; i < d; i++) mu[i] += p[k] * x[i]; });
      const c = faces[pick].v; for (let i = 0; i < d; i++) g[i] += c[i] - mu[i];
      X.forEach((x, k) => { for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) H[i][j] += p[k] * (x[i] - mu[i]) * (x[j] - mu[j]); });
    });
    L = cholesky(H);
    const step = solve(L, g); let n = 0;
    for (let i = 0; i < d; i++) { m[i] += step[i]; n += step[i] ** 2; }
    if (n < 1e-12) break;
  }
  return { m, L };
}
export const score = (model, face) => dot(model.m, face.v);

/* Nächste 5: Thompson-Sampling. Jeder Platz zieht einen plausiblen Geschmack und nimmt dessen Favoritin.
   Ein Platz bleibt Zufall, damit das System sich nicht festfährt. */
export function nextRound(faces, rounds, picks, r) {
  const used = new Set(rounds.flat()), model = fit(faces, rounds, picks), out = [];
  const random = () => { let i; do i = Math.floor(r() * faces.length); while (used.has(i)); return i; };
  for (let k = 0; k < PER; k++) {
    let best = -1;
    if (k === 0 || !picks.length) best = random();
    else {
      const e = back(model.L, Float64Array.from(model.m, () => gauss(r))), w = model.m.map((x, i) => x + e[i]);
      let bs = -Infinity; faces.forEach((f, i) => { if (!used.has(i)) { const s = dot(w, f.v); if (s > bs) { bs = s; best = i; } } });
    }
    used.add(best); out.push(best);
  }
  for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
  return out;
}
export function guess(faces, rounds, picks, round) { // Tipp des Systems, erst ab Runde 2
  if (!picks.length) return null;
  const md = fit(faces, rounds.slice(0, picks.length), picks);
  return round.reduce((a, b) => score(md, faces[b]) > score(md, faces[a]) ? b : a);
}

/* K.-o.-Baum für 10: zwei Vorrundenduelle, dann Viertelfinal, Halbfinal, Final (9 Duelle).
   Verweise: s0–s9 = Setzplatz, d0–d8 = Siegerin des Duells. */
export const BRACKET = [
  ['Vorrunde', 's7', 's8'], ['Vorrunde', 's6', 's9'],
  ['Viertelfinal', 's0', 'd0'], ['Viertelfinal', 's3', 's4'], ['Viertelfinal', 's1', 'd1'], ['Viertelfinal', 's2', 's5'],
  ['Halbfinal', 'd2', 'd3'], ['Halbfinal', 'd4', 'd5'], ['Final', 'd6', 'd7'],
];
export const resolve = (ref, seeds, wins) => (ref[0] === 's' ? seeds : wins)[+ref.slice(1)];

/* Morph: Alle Gesichter werden über dieselben Dreiecke auf die Durchschnittsform verzerrt und gemittelt.
   imgs: ImageData-artig (size×size RGBA), pts: [x0,y0,x1,y1…] in 0…1, tris: flache Indexliste. */
export function meanShape(pts) {
  const o = new Float64Array(pts[0].length);
  for (const p of pts) for (let i = 0; i < o.length; i++) o[i] += p[i] / pts.length;
  return o;
}
export function addWarped(acc, img, src, dst, tris, n) {
  const px = img.data, S = n - 1;
  const done = new Uint8Array(n * n);
  for (let t = 0; t < tris.length; t += 3) {
    const [a, b, c] = [tris[t] * 2, tris[t + 1] * 2, tris[t + 2] * 2];
    const ax = dst[a] * S, ay = dst[a + 1] * S, bx = dst[b] * S, by = dst[b + 1] * S, cx = dst[c] * S, cy = dst[c + 1] * S;
    const D = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy); if (Math.abs(D) < 1e-9) continue;
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), x1 = Math.min(S, Math.ceil(Math.max(ax, bx, cx)));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), y1 = Math.min(S, Math.ceil(Math.max(ay, by, cy)));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const q = y * n + x; if (done[q]) continue;
      const u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / D, v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / D, w = 1 - u - v;
      if (u < -1e-6 || v < -1e-6 || w < -1e-6) continue;
      done[q] = 1;
      const sx = Math.min(S, Math.max(0, (u * src[a] + v * src[b] + w * src[c]) * S)), sy = Math.min(S, Math.max(0, (u * src[a + 1] + v * src[b + 1] + w * src[c + 1]) * S));
      const ix = Math.min(S - 1, sx | 0), iy = Math.min(S - 1, sy | 0), fx = sx - ix, fy = sy - iy, i = (iy * n + ix) * 4;
      for (let k = 0; k < 3; k++) acc[q * 3 + k] += (px[i + k] * (1 - fx) + px[i + 4 + k] * fx) * (1 - fy) + (px[i + n * 4 + k] * (1 - fx) + px[i + n * 4 + 4 + k] * fx) * fy;
    }
  }
}
