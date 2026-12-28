// Hanging locks (ponytail and the two strands beside the face): a centre line for each follows the head,
// falls with gravity, slides over the neck and back and rests on the mat; strand cards are built around it.
import { V, Q, M, clamp } from './math.js';

const FLOOR = .007;
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
// push p out of the capsule a-b of radius r
function outside(p, a, b, r) {
  const u = V.sub(b, a), t = clamp(V.dot(V.sub(p, a), u) / (V.dot(u, u) || 1e-9), 0, 1), c = V.madd(a, u, t), d = V.sub(p, c), l = V.len(d);
  return l < r && l > 1e-6 ? V.madd(c, d, r / l) : p;
}

export class Locks {
  constructor(R, G, tex) {
    this.R = R;
    this.skull = G.meta.skull;
    let n = 0; const idx = [], uv = [];
    this.chains = G.meta.chains.map((c, i) => {
      const g = G['chain' + i], count = g.v.length / 5, base = n;
      for (const k of g.idx) idx.push(k + base);
      for (let j = 0; j < count; j++) uv.push(g.uv[j * 2] / 65535, g.uv[j * 2 + 1] / 65535, 0);
      n += count;
      return { ...c, v: g.v, count, base, rel: null };
    });
    this.pos = new Float32Array(n * 3); this.nor = new Float32Array(n * 3); this.tan = new Float32Array(n * 3);
    this.mesh = R.buffers({ pos: this.pos, nor: this.nor, tan: this.tan, uv: new Float32Array(uv) }, new Uint16Array(idx), ['pos', 'nor', 'tan']);
    this.item = { mesh: this.mesh, hair: true, kind: 0, tex, alpha: 1, shadow: true, model: M.ident(), nm: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]) };
    this.last = null; this.key = '';
  }
  // S: solved pose, q / tr: rigid motion of the head from the bind pose, t: seconds
  update(S, q, tr, t, alpha) {
    const it = this.item; it.alpha = alpha; it.center = S.head;
    const world = (p) => V.add(Q.rot(q, p), tr);
    const dt = this.last == null ? 0 : t - this.last; this.last = t;
    const follow = dt > 0 && dt < .2 ? 1 - Math.exp(-dt * 14) : 1;      // a little lag makes the locks swing
    const skull = world(this.skull), back = Q.rot(q, [0, 0, -1]), side = Q.rot(q, [1, 0, 0]);
    const body = [[skull, skull, .093], [S.sj[4], S.head, .056], [S.sj[1], S.sj[4], .104], [S.H.R.sh, S.H.L.sh, .060]];
    for (const c of this.chains) {
      const N = c.dirs.length, seg = c.len / (N - 1), root = world(c.root), pts = [root];
      for (let i = 1; i < N; i++) {
        const g = smooth(0, c.stiff, i / (N - 1)) * .94, rest = Q.rot(q, c.dirs[i]);
        const d = V.norm([rest[0] * (1 - g) + back[0] * .03, rest[1] * (1 - g) - g + back[1] * .03, rest[2] * (1 - g) + back[2] * .03]);
        const prev = pts[i - 1];
        let p = V.madd(prev, d, seg);
        for (let k = 0; k < 2; k++) {
          if (i > 1) for (const [a, b, r] of body) p = outside(p, a, b, r);
          if (p[1] < FLOOR) p = [p[0], FLOOR, p[2]];
          p = V.madd(prev, V.norm(V.sub(p, prev)), seg);
        }
        if (p[1] < FLOOR) p[1] = FLOOR;
        pts.push(p);
      }
      // blend with the previous frame, measured from the root so that moving the head never stretches the hair
      const rel = pts.map((p) => V.sub(p, root));
      if (c.rel && follow < 1 && V.len(V.sub(c.rel[N - 1], rel[N - 1])) < .25) for (let i = 0; i < N; i++) rel[i] = V.lerp(c.rel[i], rel[i], follow);
      c.rel = rel;
      const P = rel.map((r) => V.add(root, r));
      // frames carried along the line
      const T = [], E1 = [], E2 = [];
      let e = side;
      for (let i = 0; i < N; i++) {
        const tg = V.norm(V.sub(P[Math.min(N - 1, i + 1)], P[Math.max(0, i - 1)]));
        e = V.norm(V.sub(e, V.scale(tg, V.dot(e, tg))));
        T.push(tg); E1.push(e); E2.push(V.cross(tg, e));
      }
      const v = c.v, pos = this.pos, nor = this.nor, tan = this.tan;
      for (let j = 0; j < c.count; j++) {
        const s = v[j * 5] * 1e-4, a = v[j * 5 + 1] * 1e-4, b = v[j * 5 + 2] * 1e-4, hw = v[j * 5 + 3] * 1e-5, ang = v[j * 5 + 4] * 1e-3;
        const f = clamp(s / c.len * (N - 1), 0, N - 1.001), i = Math.floor(f), u = f - i, o = (c.base + j) * 3;
        const ca = Math.cos(ang), sa = Math.sin(ang), e1 = E1[i], e2 = E2[i], tg = T[i], p0 = P[i], p1 = P[i + 1];
        let rr = 0; const n = [0, 0, 0];
        for (let k = 0; k < 3; k++) {
          const across = e1[k] * ca + e2[k] * sa, radial = e1[k] * a + e2[k] * b;
          pos[o + k] = p0[k] + (p1[k] - p0[k]) * u + radial + across * hw;
          tan[o + k] = tg[k]; n[k] = -e1[k] * sa + e2[k] * ca; rr += n[k] * radial;
        }
        const flip = rr < 0 ? -1 : 1, rl = Math.hypot(a, b) || 1e-5;
        let l = 0; for (let k = 0; k < 3; k++) { n[k] = n[k] * flip * .4 + (e1[k] * a + e2[k] * b) / rl * .6; l += n[k] * n[k]; }
        l = Math.sqrt(l) || 1; for (let k = 0; k < 3; k++) nor[o + k] = n[k] / l;
      }
    }
    this.R.refill(this.mesh, 'pos', this.pos); this.R.refill(this.mesh, 'nor', this.nor); this.R.refill(this.mesh, 'tan', this.tan);
    return it;
  }
}
