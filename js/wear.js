// Separate wearables: black string bikini layer, swinging ties, gold necklace and belly chain.
import { BONES, B, bind, skin } from './rig.js';
import { V, Q } from './math.js';
const BLACK = [.025, .025, .03], GOLD = [.95, .72, .28];
export class Wear {
  constructor(R, body) {
    this.R = R; const A = body.arrays, n = A.pos.length / 3, P = (i) => [A.pos[i * 3], A.pos[i * 3 + 1], A.pos[i * 3 + 2]];
    const cl = []; for (let i = 0; i < n; i++) if (A.ext[i * 4 + 1] > 0) cl.push({ p: P(i), bra: A.ext[i * 4 + 2] > .5 });
    const bra = cl.filter((c) => c.bra).map((c) => c.p), low = cl.filter((c) => !c.bra).map((c) => c.p);
    const tip = bra.reduce((a, p) => (p[0] > .03 && p[2] > a[2] ? p : a), [0, 0, -9]), ax = tip[0], ay = tip[1];
    const top = Math.max(...low.map((p) => p[1])) - .025, cr = Math.min(...low.filter((p) => Math.abs(p[0]) < .015).map((p) => p[1]));
    const zc = low.reduce((s, p) => s + p[2], 0) / low.length;
    let cg = 9; for (let i = 0; i < n; i++) { const p = P(i); if (Math.abs(p[0]) < .004 && p[1] > .55 && p[1] < 1.1) cg = Math.min(cg, p[1]); }
    const floorY = Math.max(cr - .03, cg - .005);
    // new cloth mask (signed distance in metres) replaces the old bra and shorts completely
    for (let i = 0; i < n; i++) {
      const [x, y, z] = P(i), X = Math.abs(x); let d = -.05;
      if (A.ext[i * 4 + 1] > -.02 && X < .2) {
        const yb = ay - .042, yt = ay + .07;
        if (y > ay - .08 && z > tip[2] - .1) { const h = (y - yb) / (yt - yb), half = .062 * (1 - h); d = Math.max(d, Math.min(y - yb, half - Math.abs(X - ax))); }
        if (y < top + .03) { const front = z > zc, half = .024 + Math.max(0, y - cr - .025) * (front ? 1.05 : .8); d = Math.max(d, Math.min(top - y + (X > .09 ? .012 : 0), half - X, y - floorY)); }
      }
      A.ext[i * 4 + 1] = d; A.ext[i * 4 + 2] = 0; A.ext[i * 4 + 3] = 1;
    }
    // white nail polish on the finger tips
    const F = bind().F;
    ['R', 'L'].forEach((k, h) => [3, 7, 11, 15, 19].forEach((f) => {
      const bone = BONES.length + h * 19 + f - 1, q = F[B['hand' + k]].q, up = Q.rot(q, [0, 1, 0]), fw = Q.rot(q, [0, 0, 1]), vs = [];
      for (let i = 0; i < n; i++) for (let j = 0; j < 4; j++) if (A.bi[i * 4 + j] === bone && A.bw[i * 4 + j] > .6) vs.push(i);
      const a = vs.map((i) => V.dot(P(i), fw)), lo = Math.min(...a), hi = Math.max(...a);
      vs.forEach((i, m) => { if (a[m] > lo + (hi - lo) * .4 && V.dot([A.nor[i * 4], A.nor[i * 4 + 1], A.nor[i * 4 + 2]], up) > .55) A.col[i * 4 + 3] = -1; });
    }));
    R.refill(body.mesh, 'ext', A.ext); R.refill(body.mesh, 'col', A.col);
    // strings and chains are pinned to skin vertices
    const near = (x, y, side) => { let best = 0, s = 1e9; for (let i = 0; i < n; i++) { const p = P(i); if (Math.abs(p[0]) > .2) continue; const c = (p[0] - x) ** 2 + (p[1] - y) ** 2 - side * (p[2] - zc) * .002; if (side * (p[2] - zc) > -.01 && c < s) { s = c; best = i; } } return best; };
    const path = (pts, r, color, drops) => {
      const ids = [];
      for (let s = 0; s + 1 < pts.length; s++) { const a = pts[s], b = pts[s + 1]; for (let k = 0; k <= 8; k++) ids.push(near(a[0] + (b[0] - a[0]) * k / 8, a[1] + (b[1] - a[1]) * k / 8, k < 4 ? a[2] : b[2])); }
      const m = ids.length, g = { pos: new Float32Array(m * 3), nor: new Float32Array(m * 3), bi: new Uint8Array(m * 4), bw: new Float32Array(m * 4) };
      ids.forEach((v, i) => { for (let j = 0; j < 3; j++) { g.pos[i * 3 + j] = A.pos[v * 3 + j]; g.nor[i * 3 + j] = A.nor[v * 4 + j]; } for (let j = 0; j < 4; j++) { g.bi[i * 4 + j] = A.bi[v * 4 + j]; g.bw[i * 4 + j] = A.bw[v * 4 + j]; } });
      return { g, m, r, color, drops, out: [g.pos.slice(), g.nor.slice()] };
    };
    const neck = ay + .2, band = ay - .042, hip = top + .008;
    this.paths = []; this.tails = [];
    for (const s of [1, -1]) {
      const add = (pts) => this.paths.push(path(pts, .0015, BLACK));
      add([[s * ax, ay + .07, 1], [s * .05, neck - .03, 1], [s * .03, neck, -1], [0, neck, -1]]);
      add([[s * (ax + .058), band, 1], [s * .15, band, 1], [s * .13, band, -1], [0, band, -1]]);
      add([[0, band, 1], [s * (ax - .058), band, 1]]);
      add([[s * .09, hip - .012, 1], [s * .17, hip, 1], [s * .15, hip, -1], [s * .08, hip - .012, -1]]);
      const knot = path([[s * .165, hip, 1], [s * .165, hip, 1]], 0, BLACK); this.paths.push(knot);
      for (const len of [.13, .17]) this.tails.push({ at: knot, len: len, r: .0015, color: BLACK, tip: true });
    }
    this.paths.push(path([[-.045, neck - .02, 1], [0, ay + .075, 1], [.045, neck - .02, 1]], .0006, GOLD));
    this.paths[this.paths.length - 1].links = .0019; this.paths[this.paths.length - 1].pendant = true;
    this.paths.push(path([[-.16, hip + .03, 1], [-.08, hip + .004, 1], [0, hip - .006, 1], [.08, hip + .004, 1], [.16, hip + .03, 1]], .0008, GOLD, true));
    this.paths[this.paths.length - 1].links = .0023;
    this.paths.push(path([[-.16, hip + .03, -1], [0, hip + .025, -1], [.16, hip + .03, -1]], .0008, GOLD));
    this.paths[this.paths.length - 1].links = .0023;
    // earrings hang from the lobes; bows sit on the hip knots
    const pin = (x, y, z) => { let best = 0, s = 1e9; for (let i = 0; i < n; i++) { const p = P(i), c = (p[0] - x) ** 2 + (p[1] - y) ** 2 + (p[2] - z) ** 2; if (c < s) { s = c; best = i; } } const g = { pos: new Float32Array(3), nor: new Float32Array(3), bi: A.bi.slice(best * 4, best * 4 + 4), bw: A.bw.slice(best * 4, best * 4 + 4) }; for (let j = 0; j < 3; j++) { g.pos[j] = A.pos[best * 3 + j]; g.nor[j] = A.nor[best * 4 + j]; } return { g, m: 1, r: 0, out: [g.pos.slice(), g.nor.slice()] }; };
    this.ears = [1, -1].map((s) => pin(s * .083, 1.567, -.01)); this.paths.push(...this.ears);
    this.bows = this.tails.filter((_, i) => i % 2 === 0).map((t) => t.at);
    const max = 20000; this.pos = new Float32Array(max * 3); this.nor = new Float32Array(max * 3); this.col = new Float32Array(max * 3);
    this.idx = new Uint16Array(120000); this.last = 0;
    // fixed topology: build once to get indices and colours
    this.dq = null; this._build(null, 0); 
    this.mesh = R.mesh({ pos: this.pos, nor: this.nor, col: this.col, idx: this.idx.subarray(0, this.ni) }, true);
  }
  _tube(pts, r, color, n = 6) {
    const base = this.nv;
    pts.forEach((p, i) => {
      const t = V.norm(V.sub(pts[Math.min(pts.length - 1, i + 1)], pts[Math.max(0, i - 1)])), a = V.norm(V.cross(t, Math.abs(t[1]) < .9 ? [0, 1, 0] : [1, 0, 0])), b = V.cross(t, a);
      const rr = typeof r === 'function' ? r(i / (pts.length - 1)) : r;
      for (let k = 0; k < n; k++) { const an = k * Math.PI * 2 / n, c = V.madd(V.scale(a, Math.cos(an)), b, Math.sin(an)), o = this.nv++ * 3; for (let j = 0; j < 3; j++) { this.pos[o + j] = p[j] + c[j] * rr; this.nor[o + j] = c[j]; this.col[o + j] = color[j]; } }
      if (i) for (let k = 0; k < n; k++) { const u = base + (i - 1) * n + k, v = base + (i - 1) * n + (k + 1) % n; this.idx.set([u, v, u + n, v, v + n, u + n], this.ni); this.ni += 6; }
    });
  }
  _build(dq, t) {
    this.nv = 0; this.ni = 0; const dt = t - this.last; this.last = t;
    const follow = dt > 0 && dt < .2 ? 1 - Math.exp(-dt * 7) : 1;
    for (const l of this.paths) {
      const [pos, nor] = l.out; if (dq) skin(dq, l.g.pos, l.g.nor, l.g.bi, l.g.bw, pos, nor);
      l.pts = Array.from({ length: l.m }, (_, i) => [0, 1, 2].map((j) => pos[i * 3 + j] + nor[i * 3 + j] * .0042));
      if (l.m > 2) {
        const o = l.pts; let s = o;
        for (let k = 0; k < 10; k++) s = s.map((p, i) => i && i < s.length - 1 ? [0, 1, 2].map((j) => (s[i - 1][j] + 2 * p[j] + s[i + 1][j]) / 4) : p);
        l.pts = s.map((p, i) => { const nn = [nor[i * 3], nor[i * 3 + 1], nor[i * 3 + 2]], d = V.dot(V.sub(p, o[i]), nn); return d < 0 ? V.madd(p, nn, -d) : p; });
      }
      if (l.r) this._tube(l.pts, l.links ? l.r * .35 : l.r, l.color);
      if (l.links) for (let i = 0; i + 1 < l.m; i++) for (let k = 0; k < 3; k++) this._link(V.lerp(l.pts[i], l.pts[i + 1], k / 3), V.sub(l.pts[i + 1], l.pts[i]), l.links, (i * 3 + k) % 2);
      if (l.pendant) { const p = l.pts[Math.floor(l.m / 2)], o = [l.out[1][0], l.out[1][1], l.out[1][2]], q = V.madd(p, o, .0015); this._ring([q[0], q[1] - .007, q[2]], [1, 0, 0], .0042, .0055, .0009); this._ring([q[0], q[1] - .018, q[2]], [1, 0, 0], .0058, .0062, .0011); this._bead([q[0], q[1] - .018, q[2]], .0024); }
      if (l.drops) for (let i = 2; i < l.m - 2; i += 2) { for (const k of [0, .5]) { const p = V.lerp(l.pts[i], l.pts[i + 1], k), len = k ? .009 : .014; this._bead(p, .0013); this._tube([p, [p[0], p[1] - len * .35, p[2] + .001], [p[0], p[1] - len * .8, p[2] + .0012], [p[0], p[1] - len, p[2] + .0012]], (u) => [.0004, .0006, .0017, .0002][Math.round(u * 3)], GOLD); } }
    }
    for (const c of this.tails) {
      const root = c.at.pts[0], out = [c.at.out[1][0], 0, c.at.out[1][2]], seg = c.len / 7;
      let p = root; const rel = [[0, 0, 0]];
      for (let i = 1; i < 8; i++) { p = V.madd(p, V.norm(V.madd([0, -1, 0], out, .12)), seg); if (p[1] < .005) p = [p[0], .005, p[2]]; rel.push(V.sub(p, root)); }
      c.rel = c.rel ? rel.map((r, i) => V.lerp(c.rel[i], r, follow)) : rel;   // lag makes them swing like the ponytail
      const line = c.rel.map((r) => V.add(root, r)); this._tube(line, c.r * .85, c.color, 8);
      if (c.tip) { const e = line[line.length - 1]; this._tube([e, [e[0], e[1] - .007, e[2]], [e[0], e[1] - .014, e[2]]], (u) => [.002, .0033, .0006][Math.round(u * 2)], c.color); }
    }
    for (const b of this.bows) {
      const c = V.madd(b.pts[0], [b.out[1][0], b.out[1][1], b.out[1][2]], .002), h = V.norm(V.cross([0, 1, 0], [b.out[1][0], b.out[1][1], b.out[1][2]]));
      this._bead(c, .0042, BLACK);
      for (const s of [1, -1]) this._tube(Array.from({ length: 13 }, (_, i) => { const u = i / 12 * Math.PI * 2, x = (1 - Math.cos(u)) * .012 * s; return V.madd(V.madd(c, h, x), [0, 1, 0], Math.sin(u) * .0065 + x * s * .25); }), .0015, BLACK);
    }
    for (const e of this.ears) { // slim long hoops, always hanging with gravity
      const p = e.out[0], o = [e.out[1][0], 0, e.out[1][2]], lobe = V.madd(p, V.norm(o), .0025), side = V.norm(V.cross([0, 1, 0], o));
      this._bead(lobe, .0024); this._ring([lobe[0], lobe[1] - .024, lobe[2]], side, .0095, .024, .0011);
    }
  }
  _link(p, dir, r, turn) { // one oval chain link, every other one turned 90 degrees
    const t = V.norm(dir), a = V.norm(V.cross(t, [0, 0, 1])), s = turn ? a : V.cross(t, a);
    this._tube(Array.from({ length: 9 }, (_, i) => { const u = i / 8 * Math.PI * 2; return V.madd(V.madd(p, t, Math.cos(u) * r * 1.35), s, Math.sin(u) * r * .8); }), r * .36, GOLD, 4);
  }
  _bead(p, r, color = GOLD) { this._tube([[p[0], p[1] - r, p[2]], p, [p[0], p[1] + r, p[2]]], (u) => u === .5 ? r : r * .15, color); }
  _ring(c, side, rx, ry, r) { this._tube(Array.from({ length: 25 }, (_, i) => { const u = i / 24 * Math.PI * 2; return V.madd(V.madd(c, side, Math.sin(u) * rx), [0, 1, 0], Math.cos(u) * ry); }), r, GOLD); }
  update(dq, t) { this._build(dq, t); this.R.update(this.mesh, this.pos.subarray(0, this.nv * 3), this.nor.subarray(0, this.nv * 3)); return this.mesh; }
}
