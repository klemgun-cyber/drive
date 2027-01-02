// Reine Logik ohne DOM: Lernmodell, Turnierbaum, Morphing.
export const ROUNDS = 15, PER = 5, MAX = 2;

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

/* Bayessches Wahlmodell: Jede Wahl ist ein Softmax über die offenen Gesichter plus «keine», mit w ~ N(0, I·PRIOR).
   Die letzte Dimension ist die Messlatte, ab der ein Gesicht überhaupt gewählt wird. picks[t] enthält 0 bis 2 Gesichter.
   fit() liefert den wahrscheinlichsten Geschmack m und die Unsicherheit (Cholesky L der Präzision). */
const PRIOR = 1;
export function fit(faces, rounds, picks) {
  const d = faces[0].v.length + 1, m = new Float64Array(d), none = [...Array(d - 1).fill(0), 1]; let L;
  const obs = picks.flatMap((ps, t) => {
    const opts = skip => [none, ...rounds[t].filter(i => !skip.includes(i)).map(i => [...faces[i].v, 0])];
    return ps.length ? ps.map(p => ({ X: opts(ps.filter(q => q !== p)), c: [...faces[p].v, 0] })) : [{ X: opts([]), c: none }];
  });
  for (let it = 0; it < 15; it++) { // Newton
    const g = Float64Array.from(m, x => -x / PRIOR);
    const H = Array.from({ length: d }, (_, i) => { const r = new Float64Array(d); r[i] = 1 / PRIOR; return r; });
    for (const { X, c } of obs) {
      const s = X.map(x => dot(m, x)), mx = Math.max(...s), e = s.map(x => Math.exp(x - mx)), z = e.reduce((a, b) => a + b);
      const mu = new Float64Array(d); X.forEach((x, k) => { for (let i = 0; i < d; i++) mu[i] += e[k] / z * x[i]; });
      for (let i = 0; i < d; i++) g[i] += c[i] - mu[i];
      X.forEach((x, k) => { const p = e[k] / z; for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) H[i][j] += p * (x[i] - mu[i]) * (x[j] - mu[j]); });
    }
    L = cholesky(H);
    const step = solve(L, g); let n = 0;
    for (let i = 0; i < d; i++) { m[i] += step[i]; n += step[i] ** 2; }
    if (n < 1e-12) break;
  }
  return { m, L };
}
export const score = (model, face) => face.v.reduce((s, x, i) => s + x * model.m[i], 0);

/* Nächste 5: Thompson-Sampling. Jeder Platz zieht einen plausiblen Geschmack und nimmt dessen Favoritin.
   Ein Platz bleibt Zufall, damit das System sich nicht festfährt. blocked = in früheren Spielen schon gezeigt. */
export function nextRound(faces, rounds, picks, r, blocked = []) {
  const used = new Set([...blocked, ...rounds.flat()]), model = fit(faces, rounds, picks), out = [];
  const random = () => { let i; do i = Math.floor(r() * faces.length); while (used.has(i)); return i; };
  for (let k = 0; k < PER; k++) {
    let best = -1;
    if (k === 0 || !picks.length) best = random();
    else {
      const e = back(model.L, Float64Array.from(model.m, () => gauss(r))), w = { m: model.m.map((x, i) => x + e[i]) };
      let bs = -Infinity; faces.forEach((f, i) => { if (!used.has(i)) { const s = score(w, f); if (s > bs) { bs = s; best = i; } } });
    }
    used.add(best); out.push(best);
  }
  for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
  return out;
}
export function guess(faces, rounds, picks, round) { // Tipp des Systems, sobald es etwas zu lernen gab
  if (!picks.some(p => p.length)) return null;
  const md = fit(faces, rounds.slice(0, picks.length), picks);
  return round.reduce((a, b) => score(md, faces[b]) > score(md, faces[a]) ? b : a);
}

/* K.-o.-Baum für n Gesichter. Gesetzte bekommen Freilose, vor dem Final gibt es das Duell um Platz 3.
   Verweise: s = Setzplatz, d = Siegerin, l = Verliererin eines Duells. */
export function bracket(n) {
  const duels = []; if (n < 2) return duels;
  let o = [0]; while (o.length < n) { const z = o.length * 2; o = o.flatMap(i => [i, z - 1 - i]); }
  let slots = o.map(i => i < n ? 's' + i : null), prev = [], stage = 0;
  while (slots.length > 1) {
    const full = slots.every(Boolean), name = full ? { 2: 'Final', 4: 'Halbfinal', 8: 'Viertelfinal', 16: 'Achtelfinal' }[slots.length] : 'Vorrunde';
    if (slots.length === 2 && prev.length === 2) duels.push({ name: 'Duell um Platz 3', a: 'l' + prev[0], b: 'l' + prev[1], stage });
    const next = []; prev = [];
    for (let i = 0; i < slots.length; i += 2) {
      const [a, b] = [slots[i], slots[i + 1]];
      if (a && b) { prev.push(duels.length); next.push('d' + duels.length); duels.push({ name, a, b, stage }); } else next.push(a || b);
    }
    slots = next; stage++;
  }
  return duels;
}
export function resolve(ref, duels, seeds, wins) {
  const k = +ref.slice(1); if (ref[0] === 's') return seeds[k]; if (ref[0] === 'd') return wins[k];
  return loser(k, duels, seeds, wins);
}
export function loser(k, duels, seeds, wins) {
  const a = resolve(duels[k].a, duels, seeds, wins), b = resolve(duels[k].b, duels, seeds, wins); return wins[k] === a ? b : a;
}
/* Rangliste: Final, Duell um Platz 3, danach wer später ausschied. Bei gleicher Runde zählt, wie weit die Bezwingerin kam. */
export function ranking(duels, seeds, wins) {
  if (!duels.length) return [...seeds];
  const last = duels.length - 1, out = [wins[last], loser(last, duels, seeds, wins)];
  const third = duels.findIndex(d => d.name === 'Duell um Platz 3'); if (third >= 0) out.push(wins[third], loser(third, duels, seeds, wins));
  for (let st = duels[last].stage; st >= 0; st--) {
    const now = [...out];
    out.push(...duels.map((d, k) => k).filter(k => duels[k].stage === st).map(k => [loser(k, duels, seeds, wins), now.indexOf(wins[k])])
      .filter(x => !now.includes(x[0])).sort((x, y) => x[1] - y[1]).map(x => x[0]));
  }
  return out;
}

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
