# The figure itself. exec'd inside bake_figure.py's namespace.
#
# One continuous mesh (MakeHuman base, CC0) is shaped to an athletic young woman, moved onto the app's
# bind pose (torso, arms, every finger bone, legs, feet and toes), subdivided once and textured.
# Eyes, eyelashes, brows, skin, lips, nails and hair are all generated here.
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy import ndimage

MH = os.path.join(HERE, 'mh')
ASSETS = os.path.join(HERE, '..', 'assets')
rng = np.random.default_rng(11)

# Bone order of the runtime skin: the 31 body bones of js/rig.js, then finger bones and toes.
HAND_NB = 19                                  # hand.js bones 1..19 (bone 0 is the body's hand bone)
XB = {'R': 31, 'L': 31 + HAND_NB}             # first extra finger bone of each side
TOE = {'R': 31 + 2 * HAND_NB, 'L': 31 + 2 * HAND_NB + 1}
NBONES = 31 + 2 * HAND_NB + 2

TARGETS = [  # (file, weight)
    ('caucasian-female-young.target.gz', 1.0),
    ('targets/universal-female-young-maxmuscle-averageweight.target', .50),
    ('female-young-averagemuscle-averageweight-idealproportions.target.gz', .85),
    ('targets/head-oval.target', .35), ('targets/l-cheek-bones-incr.target', .40), ('targets/r-cheek-bones-incr.target', .40),
    ('targets/l-eye-scale-incr.target', .30), ('targets/r-eye-scale-incr.target', .30),
    ('targets/l-eye-height2-incr.target', .20), ('targets/r-eye-height2-incr.target', .20),
    ('targets/l-eye-corner2-up.target', .25), ('targets/r-eye-corner2-up.target', .25),
    ('targets/nose-scale-horiz-decr.target', .35), ('targets/nose-volume-decr.target', .25), ('targets/nose-point-up.target', .20),
    ('targets/nose-nostrils-width-decr.target', .20),
    ('targets/mouth-upperlip-volume-incr.target', .40), ('targets/mouth-lowerlip-volume-incr.target', .30),
    ('targets/mouth-cupidsbow-incr.target', .30), ('targets/mouth-angles-up.target', .35),
    ('targets/chin-bones-incr.target', .15), ('targets/chin-width-decr.target', .20),
    ('targets/nipple-point-decr.target', 1.0), ('targets/nipple-size-decr.target', 1.0),
]


def load_base():
    V, VT, F, g = [], [], {}, None
    for l in open(os.path.join(MH, 'base.obj')):
        p = l.split()
        if not p: continue
        if p[0] == 'v': V.append([float(t) for t in p[1:4]])
        elif p[0] == 'vt': VT.append([float(t) for t in p[1:3]])
        elif p[0] == 'g': g = p[1]
        elif p[0] == 'f':
            q = [t.split('/') for t in p[1:]]
            F.setdefault(g, []).append([[int(a[0]) - 1 for a in q], [int(a[1]) - 1 for a in q]])
    return A(V), A(VT), {k: np.array(v) for k, v in F.items()}      # F[group]: (faces, 2, 4)


def read_target(name):
    op = gzip.open if name.endswith('.gz') else open
    ids, d = [], []
    for l in op(os.path.join(MH, name), 'rt'):
        p = l.split()
        if len(p) == 4 and p[0].isdigit(): ids.append(int(p[0])); d.append([float(t) for t in p[1:]])
    return np.array(ids), A(d)


V0, VT0, FG = load_base()
NV = len(V0)
DISP = {}
for name, k in TARGETS:
    ids, d = read_target(name)
    V0[ids] += k * d
    full = np.zeros((NV, 3)); full[ids] = d; DISP[os.path.basename(name).split('.')[0]] = full
V0 = V0 / 10.0                                                        # decimetres -> metres

SKEL = json.load(open(os.path.join(MH, 'default.mhskel')))
def joint(bone, end='head'):
    b = SKEL['bones'][bone]
    return V0[SKEL['joints'][b[end]]].mean(0)


def grp(name):
    return np.unique(FG[name][:, 0])


# ------------------------------------------------------------------ rig weights -> segments
SEG = ['torso', 'head', 'clR', 'clL', 'uaR', 'faR', 'uaL', 'faL', 'thR', 'snR', 'thL', 'snL', 'ftR', 'toR', 'ftL', 'toL']
SEG += [f'h{s}{i}' for s in 'RL' for i in range(20)]
SI = {n: i for i, n in enumerate(SEG)}


def seg_of(b):
    side = b[-1] if b.endswith(('.R', '.L')) else ''
    n = b[:-2] if side else b
    if n.startswith('upperarm'): return 'ua' + side
    if n.startswith('lowerarm'): return 'fa' + side
    if n == 'wrist': return f'h{side}0'
    if n.startswith('metacarpal'): return f'h{side}{1 + (int(n[10]) - 1) * 4}'
    if n.startswith('finger'):
        f, s = (int(t) for t in n[6:].split('-'))
        return f'h{side}{17 + s - 1}' if f == 1 else f'h{side}{1 + (f - 2) * 4 + s}'
    if n.startswith('upperleg'): return 'th' + side
    if n.startswith('lowerleg'): return 'sn' + side
    if n == 'foot': return 'ft' + side
    if n.startswith('toe'): return 'to' + side
    if n in ('clavicle', 'shoulder01'): return 'cl' + side
    if n.startswith(('head', 'jaw', 'eye', 'oris', 'orbicularis', 'oculi', 'levator', 'risorius', 'temporalis', 'tongue', 'special')): return 'head'
    return 'torso'


def mh_weights():
    W = np.zeros((NV, len(SEG)))
    for bone, lst in json.load(open(os.path.join(MH, 'default_weights.mhw')))['weights'].items():
        a = np.array(lst)
        np.add.at(W[:, SI[seg_of(bone)]], a[:, 0].astype(int), a[:, 1])
    for g in FG:
        if g.startswith(('helper-l-eye', 'helper-r-eye')): W[grp(g)] = 0; W[grp(g), SI['head']] = 1
    s = W.sum(1); W[s == 0, SI['torso']] = 1
    return W / W.sum(1, keepdims=True)


W0 = mh_weights()

# ------------------------------------------------------------------ retargeting onto the app's bind pose
top = V0[grp('body'), 1].max()
SIDES = (('R', 'R'), ('L', 'L'))
hipY = joint('upperleg01.R')[1]; shY = joint('upperarm01.R')[1]; nkY = joint('neck01')[1]
mouthY = V0[np.abs(DISP['mouth-upperlip-volume-incr']).sum(1) > 0][:, 1].mean()
ourHip, ourSh = J['R']['hip'][1], J['R']['sh'][1]
KS = (ourSh - ourHip) / (shY - hipY)                                  # overall scale


def rot_between(u, v):
    u, v = norm(u), norm(v); c = u @ v; x = np.cross(u, v)
    K = A([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def axis_rot(P, origin, axis, ang):
    """rotate points about a line by per-point angles"""
    q = P - origin; c = np.cos(ang)[:, None]; s = np.sin(ang)[:, None]
    return origin + q * c + np.cross(np.broadcast_to(axis, q.shape), q) * s + np.outer(q @ axis, axis) * (1 - c)


def bone_map(P, a, b, a2, b2, kr):
    u, v = norm(b - a), norm(b2 - a2); R = rot_between(u, v)
    q = P - a; t = q @ u
    return a2 + (q - np.outer(t, u)) @ R.T * kr + np.outer(t * np.linalg.norm(b2 - a2) / np.linalg.norm(b - a), v)


def quat_mat(q):
    x, y, z, w = q
    return A([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def torso_map(P):      # height follows the app's hips, shoulders and neck
    y = np.interp(P[:, 1], [hipY - 1, hipY, shY, nkY, nkY + 1], [ourHip - KS, ourHip, ourSh, 1.462, 1.462 + KS])
    wid = J['L']['sh'][0] / joint('upperarm01.L')[0]
    x = P[:, 0] * np.interp(P[:, 1], [hipY, shY], [KS * 1.0, wid])
    return np.stack([x, y, (P[:, 2] - joint('upperarm01.R')[2]) * KS + J['R']['sh'][2]], 1)


HEADK = KS * .985
HEADC = A([0, top, joint('head')[2]])


def head_map(P):
    return (P - HEADC) * HEADK + A([0, 1.722, -.012])


class Hand:
    """MakeHuman hand frame and finger segments, expressed in the layout of js/hand.js (right hand)"""

    def __init__(self, S):
        self.S = S
        wr = joint('wrist.' + S)
        mcp = [joint(f'finger{i}-1.{S}') for i in range(2, 6)]
        tip = joint('finger1-3.' + S, 'tail')
        z = norm(mcp[1] - wr)
        n = norm(np.cross(mcp[0] - wr, mcp[3] - wr))
        if n @ (tip - wr) > 0: n = -n                                  # dorsal: away from the thumb tip
        y = norm(n - z * (n @ z)); x = np.cross(y, z)
        self.R = np.stack([x, y, z], 1); self.wr = wr; self.mx = 1.0
        if x @ (joint('finger1-2.' + S) - wr) < 0: self.mx = -1.0       # left hand: mirror into right-hand layout
        loc = lambda p: self.local_pts(p[None])[0]
        chains = []
        for i in range(4):
            f = i + 2
            chains.append([loc(joint(f'metacarpal{i + 1}.{S}')), loc(joint(f'finger{f}-1.{S}')), loc(joint(f'finger{f}-2.{S}')),
                           loc(joint(f'finger{f}-3.{S}')), loc(joint(f'finger{f}-3.{S}', 'tail'))])
        chains.append([loc(joint(f'finger1-1.{S}')), loc(joint(f'finger1-2.{S}')), loc(joint(f'finger1-3.{S}')), loc(joint(f'finger1-3.{S}', 'tail'))])
        self.ch = chains
        self.k = np.linalg.norm(HJ[1][1]) / np.linalg.norm(chains[1][1])

    def local_pts(self, P):
        q = (P - self.wr) @ self.R
        q[:, 0] *= self.mx
        return q

    def seg_local(self, q, s):
        """map local MakeHuman points into the app's hand layout with segment s (hand.js bone index)"""
        kr = self.k * .97
        if s == 0: return q * self.k
        f = (s - 1) // 4 if s < 17 else 4
        j = (s - 1) % 4 if s < 17 else s - 17
        a0, b0, a1, b1 = self.ch[f][j], self.ch[f][j + 1], HJ[f][j], HJ[f][j + 1]
        u0, u1 = norm(b0 - a0), norm(b1 - a1); R = rot_between(u0, u1)
        d = q - a0; t = d @ u0
        return a1 + (d - np.outer(t, u0)) @ R.T * kr + np.outer(t * np.linalg.norm(b1 - a1) / np.linalg.norm(b0 - a0), u1)


HANDS = {S: Hand(S) for S in 'RL'}
QH = {S: quat_mat(J[S]['qHand']) for S in 'RL'}
QF = {S: quat_mat(J[S]['qFoot']) for S in 'RL'}


def hand_world(S, local):
    q = local.copy()
    if S == 'L': q[:, 0] *= -1
    return A(J[S]['wrist']) + q @ QH[S].T


class Foot:
    def __init__(self, S):
        an = joint('foot.' + S)
        toes = np.mean([joint(f'toe{i}-1.{S}') for i in range(1, 6)], 0)
        z = toes - an; z[1] = 0; z = norm(z)
        y = A([0, 1, 0]); x = np.cross(y, z)
        self.R = np.stack([x, y, z], 1); self.an = an
        foot_ids = grp('body')[(W0[grp('body')][:, [SI['ft' + S], SI['to' + S]]].sum(1) > .5)]
        L = (V0[foot_ids] - an) @ self.R
        self.sole = L[:, 1].min(); self.ball = ((toes - an) @ self.R)[2]
        self.sz = .132 / self.ball; self.sy = .0735 / -self.sole; self.sx = KS * 1.0

    def local(self, P):
        q = (P - self.an) @ self.R
        y = np.where(q[:, 1] < 0, q[:, 1] * self.sy, q[:, 1] * KS)
        return np.stack([q[:, 0] * self.sx, y, q[:, 2] * np.where(q[:, 2] > 0, self.sz, KS)], 1)


FEET = {S: Foot(S) for S in 'RL'}


def retarget(P, W):
    out = np.zeros_like(P); acc = np.zeros(len(P))
    def add(seg, fn):
        nonlocal out, acc
        i = SI[seg]; m = W[:, i] > 0
        if not m.any(): return
        out[m] += W[m, i:i + 1] * fn(P[m]); acc[m] += W[m, i]
    add('torso', torso_map); add('clR', torso_map); add('clL', torso_map); add('head', head_map)
    for S in 'RL':
        j = J[S]; sh, el, wr = A(j['sh']), A(j['elbow']), A(j['wrist']); hp, kn, an = A(j['hip']), A(j['knee']), A(j['ankle'])
        msh, mel, mwr = joint(f'upperarm01.{S}'), joint(f'lowerarm01.{S}'), joint('wrist.' + S)
        mhp, mkn, man = joint(f'upperleg01.{S}'), joint(f'lowerleg01.{S}'), joint('foot.' + S)
        add('ua' + S, lambda Q: bone_map(Q, msh, mel, sh, el, KS * 1.02))
        # forearm: distribute the twist that brings MakeHuman's palm orientation onto the app's
        u1 = norm(wr - el); R = rot_between(mwr - mel, wr - el)
        d_mh = R @ HANDS[S].R[:, 1]; d_app = QH[S][:, 1]
        flat = lambda v: norm(v - u1 * (v @ u1))
        a, b = flat(d_mh), flat(d_app)
        theta = np.arctan2(np.cross(a, b) @ u1, a @ b)
        def fa(Q, el=el, wr=wr, mel=mel, mwr=mwr, theta=theta, u1=u1):
            p = bone_map(Q, mel, mwr, el, wr, KS * 1.0)
            t = np.clip((p - el) @ u1 / np.linalg.norm(wr - el), 0, 1)
            return axis_rot(p, el, u1, theta * smooth(0, 1, t))
        add('fa' + S, fa)
        add('th' + S, lambda Q: bone_map(Q, mhp, mkn, hp, kn, KS * 1.02))
        add('sn' + S, lambda Q: bone_map(Q, mkn, man, kn, an, KS * 1.0))
        H = HANDS[S]
        for i in range(20):
            add(f'h{S}{i}', lambda Q, i=i: hand_world(S, H.seg_local(H.local_pts(Q), i)))
        F = FEET[S]
        for seg in ('ft', 'to'):
            add(seg + S, lambda Q: an + F.local(Q) @ QF[S].T)
    return out / acc[:, None]


# ------------------------------------------------------------------ Catmull-Clark
def subdivide(P, Q, UV, *attrs):
    """P vertices, Q quads (m x 4), UV per corner (m x 4 x 2); attrs are per-vertex arrays"""
    n, m = len(P), len(Q)
    e = np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2)
    U, inv = np.unique(np.sort(e, 1), axis=0, return_inverse=True); inv = inv.reshape(m, 4)
    ne = len(U)
    nfe = np.zeros(ne); np.add.at(nfe, inv.ravel(), 1)
    border = nfe == 1
    def apply(X):
        X = X.reshape(n, -1)
        fp = X[Q].mean(1)
        fsum = np.zeros((ne, X.shape[1])); np.add.at(fsum, inv.ravel(), np.repeat(fp, 4, 0))
        mid = X[U].mean(1)
        ep = np.where(border[:, None], mid, (X[U].sum(1) + fsum) / 4)
        F_ = np.zeros_like(X); cf = np.zeros(n); np.add.at(F_, Q.ravel(), np.repeat(fp, 4, 0)); np.add.at(cf, Q.ravel(), 1)
        R_ = np.zeros_like(X); ce = np.zeros(n)
        for k in (0, 1): np.add.at(R_, U[:, k], mid); np.add.at(ce, U[:, k], 1)
        val = np.maximum(ce, 1)[:, None]
        vp = (F_ / np.maximum(cf, 1)[:, None] + 2 * R_ / val + (val - 3) * X) / val
        bsum = np.zeros_like(X); bc = np.zeros(n)
        for k in (0, 1): np.add.at(bsum, U[border, k], X[U[border, 1 - k]]); np.add.at(bc, U[border, k], 1)
        vp = np.where((bc > 0)[:, None], (6 * X + bsum) / 8, vp)
        vp = np.where((ce == 0)[:, None], X, vp)
        return np.concatenate([vp, ep, fp])
    vi = Q; ei = n + inv; fi = (n + ne + np.arange(m))[:, None]
    Q2 = np.stack([np.stack([vi[:, i], ei[:, i], fi[:, 0], ei[:, (i - 1) % 4]], 1) for i in range(4)], 1).reshape(-1, 4)
    um = (UV + np.roll(UV, -1, 1)) / 2; uc = UV.mean(1)
    UV2 = np.stack([np.stack([UV[:, i], um[:, i], uc, um[:, (i - 1) % 4]], 1) for i in range(4)], 1).reshape(-1, 4, 2)
    return [apply(P), Q2, UV2] + [apply(a) for a in attrs]


def tris(Q):
    return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def vnormals_area(P, F):
    f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N = np.zeros_like(P)
    for k in range(3): np.add.at(N, F[:, k], f)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


# ------------------------------------------------------------------ ambient occlusion (voxel rays)
def ambient_occlusion(P, N, occP, occF, h=.0028, rays=40, reach=.055):
    lo = occP.min(0) - reach - h; hi = occP.max(0) + reach + h
    shape = np.ceil((hi - lo) / h).astype(int) + 1
    vox = np.zeros(shape, bool)
    a, b, c = occP[occF[:, 0]], occP[occF[:, 1]], occP[occF[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    cnt = np.ceil(area / (h * h * .12)).astype(int) + 3
    ti = np.repeat(np.arange(len(a)), cnt)
    r1 = np.sqrt(rng.random(len(ti))); r2 = rng.random(len(ti))
    pts = a[ti] * (1 - r1)[:, None] + b[ti] * (r1 * (1 - r2))[:, None] + c[ti] * (r1 * r2)[:, None]
    idx = ((pts - lo) / h).astype(int); vox[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    # cosine-weighted directions
    k = np.arange(rays) + .5; r = np.sqrt(k / rays); th = k * 2.399963
    D = np.stack([r * np.cos(th), r * np.sin(th), np.sqrt(1 - r * r)], 1)
    t = norm(np.cross(N, np.where(np.abs(N[:, 1:2]) < .9, [0, 1, 0], [1, 0, 0]))); bt = np.cross(N, t)
    origin = P + N * (h * 2.2)
    occ = np.zeros(len(P))
    steps = np.arange(h * .5, reach, h * 1.05)
    for d in D:
        dw = t * d[0] + bt * d[1] + N * d[2]
        alive = np.ones(len(P), bool); val = np.zeros(len(P))
        for s in steps:
            q = ((origin + dw * s - lo) / h).astype(int)
            hit = vox[q[:, 0], q[:, 1], q[:, 2]] & alive
            val[hit] = 1 - .7 * s / reach; alive &= ~hit
        occ += val
    return 1 - occ / rays


# ------------------------------------------------------------------ colour helpers
def noise3(P, freq, seed=0):
    """value noise in -1..1"""
    q = P * freq + seed * 17.31
    i = np.floor(q).astype(np.int64); f = q - i; f = f * f * (3 - 2 * f)
    def h(dx, dy, dz):
        n = (i[:, 0] + dx) * 374761393 + (i[:, 1] + dy) * 668265263 + (i[:, 2] + dz) * 2147483647
        n = (n ^ (n >> 13)) * 1274126177
        return ((n ^ (n >> 16)) & 0xFFFF) / 32767.5 - 1
    x0 = h(0, 0, 0) * (1 - f[:, 0]) + h(1, 0, 0) * f[:, 0]; x1 = h(0, 1, 0) * (1 - f[:, 0]) + h(1, 1, 0) * f[:, 0]
    x2 = h(0, 0, 1) * (1 - f[:, 0]) + h(1, 0, 1) * f[:, 0]; x3 = h(0, 1, 1) * (1 - f[:, 0]) + h(1, 1, 1) * f[:, 0]
    y0 = x0 * (1 - f[:, 1]) + x1 * f[:, 1]; y1 = x2 * (1 - f[:, 1]) + x3 * f[:, 1]
    return y0 * (1 - f[:, 2]) + y1 * f[:, 2]


def blend_to(col, w, c):
    w = np.clip(w, 0, 1)[:, None]
    return col + (A(c) - col) * w


def raster_uv(size, F, uv, *attrs):
    """rasterise triangles in texture space; uv per corner (nt x 3 x 2), attrs per vertex"""
    out = [np.zeros((size, size, a.shape[1])) for a in attrs]
    mask = np.zeros((size, size), bool)
    P = uv * [size, -size] + [0, size]
    for t in range(len(F)):
        p = P[t]
        x0, y0 = np.floor(p.min(0) - 1).astype(int); x1, y1 = np.ceil(p.max(0) + 1).astype(int)
        x0 = max(x0, 0); y0 = max(y0, 0); x1 = min(x1, size - 1); y1 = min(y1, size - 1)
        if x1 < x0 or y1 < y0: continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-9: continue
        l0 = ((p[1, 1] - p[2, 1]) * (xs + .5 - p[2, 0]) + (p[2, 0] - p[1, 0]) * (ys + .5 - p[2, 1])) / d
        l1 = ((p[2, 1] - p[0, 1]) * (xs + .5 - p[2, 0]) + (p[0, 0] - p[2, 0]) * (ys + .5 - p[2, 1])) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= -.03) & (l1 >= -.03) & (l2 >= -.03)
        if not inside.any(): continue
        yy, xx = ys[inside], xs[inside]
        bary = np.stack([l0[inside], l1[inside], l2[inside]], 1)
        for o, a in zip(out, attrs): o[yy, xx] = bary @ a[F[t]]
        mask[yy, xx] = True
    return mask, out


def dilate(img, mask):
    idx = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return img[idx[0], idx[1]]


# ------------------------------------------------------------------ the continuous body
def app_weights(P, W, F):
    n = len(P)
    s = lambda name: W[:, SI[name]]
    Wt = np.zeros((n, NBONES))
    axial = s('torso') + s('head')
    chain = chain_weights(P[:, 1], [(.93, B['pelvis']), (1.035, B['s0']), (1.135, B['s1']), (1.24, B['s2']), (1.35, B['s3']),
                                    (1.455, B['neck']), (1.525, B['head'])])
    hf = np.clip(s('head') / np.maximum(axial, 1e-9), 0, 1)
    chain *= (1 - hf)[:, None]; chain[:, B['head']] += hf
    Wt[:, :31] += chain * axial[:, None]
    for S in 'RL':
        j = J[S]; el, wr = A(j['elbow']), A(j['wrist']); u = norm(wr - el)
        Wt[:, B['clav' + S]] += s('cl' + S)
        Wt[:, B['ua' + S]] += s('ua' + S)
        t = (P - el) @ u / np.linalg.norm(wr - el); tw = smooth(.15, .85, t)
        Wt[:, B['fa' + S]] += s('fa' + S) * (1 - tw); Wt[:, B['tw' + S]] += s('fa' + S) * tw
        Wt[:, B['hand' + S]] += s(f'h{S}0')
        for i in range(1, 20): Wt[:, XB[S] + i - 1] += s(f'h{S}{i}')
        Wt[:, B['th' + S]] += s('th' + S); Wt[:, B['sn' + S]] += s('sn' + S); Wt[:, B['ft' + S]] += s('ft' + S)
        Wt[:, TOE[S]] += s('to' + S)
    adj = adjacency(n, F)
    rigid = (Wt[:, B['head']] > .995) | (Wt[:, 31:].sum(1) + Wt[:, B['handR']] + Wt[:, B['handL']] > .5)
    for _ in range(5): Wt = np.where(rigid[:, None], Wt, .5 * Wt + .5 * (adj @ Wt))
    # half-way helper joints keep volume at deeply bent joints
    for S in 'RL':
        for half, a, b, k in (('hip', 'pelvis', 'th' + S, .8), ('knee', 'th' + S, 'sn' + S, .9), ('elb', 'ua' + S, 'fa' + S, .9), ('sho', 'clav' + S, 'ua' + S, .7)):
            m = np.minimum(Wt[:, B[a]], Wt[:, B[b]]) * k
            Wt[:, B[a]] -= m; Wt[:, B[b]] -= m; Wt[:, B[half + S]] += 2 * m
    idx = np.argsort(-Wt, 1)[:, :4]; w = np.take_along_axis(Wt, idx, 1)
    w = w / w.sum(1, keepdims=True)
    wb = np.round(w * 255).astype(np.int32); wb[:, 0] += 255 - wb.sum(1)
    return idx.astype(np.uint8), np.clip(wb, 0, 255).astype(np.uint8), Wt


# Face expressions: how far each shape is applied at full strength, and the MakeHuman units it is made of.
EXPR = {'blink': (1.0, ('eye-left-closure', 'eye-right-closure')),
        'smile': (1.0, ('mouth-corner-puller',)),
        'brow': (1.0, ('eyebrows-left-up', 'eyebrows-right-up'))}


def expression_shifts():
    """for each expression, how every base vertex moves after fitting to the app's bind pose"""
    base = retarget(V0, W0); out = {}
    for name, (k, units) in EXPR.items():
        V = V0.copy()
        for u in units:
            ids, d = read_target(f'targets/{u}.target'); V[ids] += k * d / 10.0
        out[name] = retarget(V, W0) - base
    return out


def closed_over_eyes(P, d, eyes):
    """keep a closing lid just outside the eyeball it covers"""
    moved = np.linalg.norm(d, axis=1) > .0004
    Q_ = P + d
    for c, R in eyes:
        v = Q_ - c; dist = np.linalg.norm(v, axis=1)
        th = np.arccos(np.clip(v[:, 2] / np.maximum(dist, 1e-9), -1, 1))
        ball = R * .985 * (1 + .060 * np.maximum(0, 1 - (th / .50) ** 2) ** 1.5) + .0009
        low = moved & (dist < ball) & (dist > R * .4) & (v[:, 2] > 0)
        Q_[low] = c + v[low] * (ball[low] / dist[low])[:, None]
    return Q_ - P


def build_mesh():
    P0 = retarget(V0, W0)
    quads = FG['body'][:, 0]; uvq = VT0[FG['body'][:, 1]]
    used = np.unique(quads); r = -np.ones(NV, int); r[used] = np.arange(len(used))
    def mask_of(name):
        m = np.linalg.norm(DISP[name], axis=1)[used]
        return smooth(.16, .42, m / m.max())
    lips = np.stack([mask_of('mouth-upperlip-volume-incr'), mask_of('mouth-lowerlip-volume-incr')], 1)
    P, Q, UV, W, lips = subdivide(P0[used], r[quads], uvq, W0[used], lips)
    W = np.maximum(W, 0); W /= W.sum(1, keepdims=True)
    F = tris(Q)
    adj = adjacency(len(P), F)
    # sports wear is painted on the skin, so shape the chest as a lined sports top does: one smooth surface,
    # fitted as radius(angle, height) round the trunk
    ids = np.unique(np.concatenate([read_target('targets/nipple-point-decr.target')[0], read_target('targets/nipple-size-decr.target')[0]]))
    mask = np.zeros(NV); mask[ids] = 1
    tipw = subdivide(P0[used], r[quads], uvq, mask[used])[-1][:, 0]
    th = np.arctan2(P[:, 0], P[:, 2]); rad = np.hypot(P[:, 0], P[:, 2]); y = P[:, 1]
    trunk = (np.argmax(W, 1) == 0) & (np.abs(P[:, 0]) < .175) & (np.abs(th) < np.radians(84)) & (y > 1.155) & (y < 1.375)
    far = np.ones(len(P), bool)
    for sx in (-1, 1): far &= np.linalg.norm(P - P[(tipw > .5) & (P[:, 0] * sx > 0)].mean(0), axis=1) > .024
    def basis(sel):
        u, v = th[sel] ** 2, (y[sel] - 1.262) / .075
        return np.stack([u ** i * v ** j for i in range(4) for j in range(5) if i + j <= 4], 1)
    coef = np.linalg.lstsq(basis(trunk & far), rad[trunk & far], rcond=None)[0]
    wt = smooth(1.185, 1.230, y) * (1 - smooth(1.292, 1.345, y)) * (1 - smooth(np.radians(58), np.radians(78), np.abs(th))) * trunk
    new = rad[trunk] + (basis(trunk) @ coef - rad[trunk]) * wt[trunk]
    P[trunk, 0] = new * np.sin(th[trunk]); P[trunk, 2] = new * np.cos(th[trunk])
    for _ in range(12): P = P + (.5 * wt)[:, None] * (adj @ P - P)
    near = (np.abs(P[:, 0]) < .040) & (P[:, 1] < .94) & (P[:, 1] > .79) & (P[:, 2] > -.01)
    for _ in range(30): P[near] = (adj @ P)[near]
    return P, Q, UV, F, W, lips, P0


def split_uv(Q, UV):
    """one vertex per (position index, texture coordinate) pair"""
    key = np.stack([Q.ravel(), np.round(UV[:, :, 0].ravel() * 16384), np.round(UV[:, :, 1].ravel() * 16384)], 1).astype(np.int64)
    U, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return Q.ravel()[first], UV.reshape(-1, 2)[first], inv.reshape(-1, 4)


# ------------------------------------------------------------------ eyes
def eye_info(P0):
    out = []
    for side in ('helper-r-eye', 'helper-l-eye'):
        v = P0[grp(side)]; c = v.mean(0)
        out.append((c, np.linalg.norm(v - c, axis=1).mean()))
    return out


def build_eyes(eyes):
    V, N, UV, F, n = [], [], [], [], 0
    lat, lon = 30, 40
    for c, R in eyes:
        v, uv = [], []
        for i in range(lat + 1):
            th = i / lat * np.pi * .60
            bulge = 1 + .060 * max(0, 1 - (th / .50) ** 2) ** 1.5
            for j in range(lon):
                ph = j / lon * 2 * np.pi
                d = A([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
                v.append(c + d * R * .985 * bulge)
                uv.append([.5 + .5 * d[0], .5 + .5 * d[1]])
        f = []
        for i in range(lat):
            for j in range(lon):
                a, b = i * lon + j, i * lon + (j + 1) % lon
                f += [[a, a + lon, b], [b, a + lon, b + lon]]
        v = A(v); f = np.array(f)
        nv = vnormals_area(v, f); nv[:lon] = [0, 0, 1]
        if np.mean(np.sum(nv * (v - c), 1)) < 0: f = f[:, [0, 2, 1]]; nv = -nv
        V.append(v); N.append(nv); UV.append(A(uv)); F.append(f + n); n += len(v)
    return np.concatenate(V), np.concatenate(N), np.concatenate(UV), np.concatenate(F)


def eye_texture(size=512):
    y, x = np.mgrid[0:size, 0:size]
    u = (x + .5) / size * 2 - 1; v = 1 - (y + .5) / size * 2
    r = np.hypot(u, v).ravel(); a = np.arctan2(v, u).ravel()
    P = np.stack([u.ravel(), v.ravel(), np.zeros(size * size)], 1)
    col = np.tile(A([.905, .885, .875]), (size * size, 1))
    col = blend_to(col, smooth(.55, 1.0, r) * .8, [.79, .66, .65])
    col *= 1 + (.025 * noise3(P, 9, 1))[:, None]
    vein = np.clip(1 - np.abs(noise3(P, 7, 2) + .45 * noise3(P, 19, 3)) * 9, 0, 1) * smooth(.58, .9, r)
    col = blend_to(col, vein * .30, [.70, .30, .30])
    RI, RP = .455, .165
    iris = 1 - smooth(RI - .012, RI + .014, r)
    t = np.clip((r - RP) / (RI - RP), 0, 1)
    wob = 1.6 * noise3(P, 6, 4)
    A3 = np.stack([np.cos(a) * 22 + wob, np.sin(a) * 22 + wob, r * 9], 1)
    fib = noise3(A3, 1.0, 5) * .6 + noise3(A3, 2.3, 6) * .4
    ic = np.stack([np.interp(t, [0, .28, .62, 1], c) for c in ([.55, .40, .24, .13], [.69, .66, .53, .32], [.74, .83, .76, .55])], 1)
    ic = ic * (1 + .42 * fib * (1 - .4 * t))[:, None]
    ic = blend_to(ic, np.clip(noise3(A3, 1.4, 7) * 1.8 - .7, 0, 1) * (t < .75), [.86, .92, .96])
    ic = blend_to(ic, np.exp(-((t - .30 - .06 * noise3(A3, .5, 8)) / .06) ** 2) * .45, [.80, .85, .84])   # collarette
    ic = blend_to(ic, smooth(.70, 1.0, t) * .92, [.05, .10, .20])                                        # limbal ring
    col = col + (ic - col) * iris[:, None]
    col = blend_to(col, 1 - smooth(RP - .012, RP + .014, r), [.015, .018, .025])
    col = blend_to(col, np.exp(-((r - RI - .02) / .025) ** 2) * .30, [.28, .34, .44])
    Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8).reshape(size, size, 3)).save(os.path.join(ASSETS, 'eye.png'), optimize=True)


# ------------------------------------------------------------------ eyelashes
def build_lashes(P0, eyes, shift=None):
    """lashes along both lids; `shift` (per base vertex) gives the same lashes with the lids closed"""
    V, N, UV, F, n = [], [], [], [], 0
    for side, (c, R) in zip(('r', 'l'), eyes):
        for part, upper in ((2, True), (1, False)):
            q = FG[f'helper-{side}-eyelashes-{part}'][:, 0]
            used = np.unique(q); r = -np.ones(NV, int); r[used] = np.arange(len(used))
            v = P0[used].copy(); f = tris(r[q])
            d = np.linalg.norm(v - c, axis=1) - R
            t = np.clip((d - np.percentile(d, 8)) / (np.percentile(d, 94) - np.percentile(d, 8)), 0, 1)
            a = np.arctan2(v[:, 0] - c[0], v[:, 2] - c[2]); u = (a - a.min()) / (a.max() - a.min())
            if shift is not None: v = v + shift[used]            # same roots and lengths, lids shut
            if upper:
                if shift is None: v[:, 1] += .0026 * t * t; v[:, 2] += .0012 * t
                else: v[:, 1] -= .0006 * t * t; v[:, 2] += .0020 * t    # closed: they lie down and forward
            else: v = v - (v - c) * (.10 * t)[:, None]           # short lower lashes
            V.append(v); N.append(vnormals_area(v, f))
            UV.append(np.stack([.752 + .246 * u, .004 + .242 * t if upper else .004 + .242 * (.30 + .70 * t)], 1))
            F.append(f + n); n += len(v)
    return np.concatenate(V), np.concatenate(N), np.concatenate(UV), np.concatenate(F)


# ------------------------------------------------------------------ hair
HAIR_AZ = [0, 22, 40, 52, 63, 73, 81, 89, 100, 112, 126, 150, 180]
HAIR_DY = [.061, .060, .053, .037, .016, -.004, -.012, .016, .028, -.004, -.038, -.052, -.056]


class Scalp:
    def __init__(self, eyes, ear):
        e = (eyes[0][0] + eyes[1][0]) / 2
        self.ey = e[1]; self.C = A([0, e[1] + .004, e[2] - .088]); self.ear = ear

    def above(self, P):
        """signed height above the hairline (metres)"""
        az = np.degrees(np.arctan2(np.abs(P[:, 0]), P[:, 2] - self.C[2]))
        d = P[:, 1] - (self.ey + np.interp(az, HAIR_AZ, HAIR_DY))
        q = np.hypot((P[:, 2] - self.ear[2] - .001) / .021, (P[:, 1] - self.ear[1]) / .036)     # clearing round the ear
        near = smooth(.052, .062, np.abs(P[:, 0]))
        return np.minimum(d, (q - 1) * .022 + (1 - near) * .05)


def hair_textures():
    rs = np.random.default_rng(5)
    S, ss = 1024, 2
    tones = [(214, 171, 108), (232, 194, 132), (245, 214, 156), (190, 146, 88), (222, 182, 120), (250, 226, 176)]
    colim = Image.new('RGB', (S * ss, S * ss), (206, 164, 102)); alim = Image.new('L', (S * ss, S * ss), 0)
    dc, da = ImageDraw.Draw(colim), ImageDraw.Draw(alim)
    W = S // 8
    for strip in range(6):
        x0 = strip * W
        for _ in range(105):
            x = x0 + W / 2 + np.clip(rs.normal() * W * .20, -W * .44, W * .44); ln = .42 + .58 * rs.random() ** .8
            tone = np.array(tones[rs.integers(len(tones))]) * (.9 + .2 * rs.random())
            amp = rs.random() * 3.5; ph = rs.random() * 6.3; lean = rs.normal() * 5
            pts = []
            for k in range(25):
                t = k / 24 * ln
                xx = x + amp * np.sin(ph + t * 7) + lean * t * t + (x0 + W / 2 - x) * .25 * t * t
                pts.append((np.clip(xx, x0 + 2, x0 + W - 2) * ss, (S - 1 - t * (S - 2)) * ss))
            width = (.9 + 1.2 * rs.random()) * ss
            for k in range(24):
                t = k / 24
                wd = max(1, int(round(width * (1 - .7 * t))))
                shade = tone * (.74 + .26 * min(1, t * 2.6))
                dc.line([pts[k], pts[k + 1]], fill=tuple(int(c) for c in np.clip(shade, 0, 255)), width=wd + 1)
                da.line([pts[k], pts[k + 1]], fill=int(255 * (1 - .5 * max(0, t - .7) / .3)), width=wd)
    # lashes: u along the lid, v from root (bottom) to tip
    lx, lw, lh = int(.75 * S), S // 4, S // 4
    for i in range(130):
        u = (i + rs.random()) / 130
        x = lx + 3 + u * (lw - 6); ln = (.62 + .38 * rs.random()) * (.55 + .45 * np.sin(np.pi * np.clip(u, .08, .92)))
        lean = (u - .5) * 34 + rs.normal() * 3
        pts = [((x + lean * (k / 10) ** 2) * ss, (S - 2 - k / 10 * ln * (lh - 6)) * ss) for k in range(11)]
        for k in range(10):
            wd = max(1, int(round(3.4 * ss * (1 - k / 11))))
            dc.line([pts[k], pts[k + 1]], fill=(58, 38, 26), width=wd + 3)
            da.line([pts[k], pts[k + 1]], fill=255, width=wd)
    da.rectangle([lx * ss, (S - 7) * ss, (lx + lw) * ss, S * ss], fill=215); dc.rectangle([lx * ss, (S - 16) * ss, (lx + lw) * ss, S * ss], fill=(58, 38, 26))
    colim = colim.resize((S, S), Image.LANCZOS); alim = alim.resize((S, S), Image.LANCZOS)
    im = colim.convert('RGBA'); im.putalpha(alim)
    im.save(os.path.join(ASSETS, 'hair.png'), optimize=True)
    # scalp cap: tileable strands running along v (from the hair tie to the hairline)
    w, h = 1024, 512
    cap = Image.new('RGB', (w * ss, h * ss), (176, 134, 80)); d = ImageDraw.Draw(cap)
    for _ in range(2600):
        x = rs.random() * w; y = rs.random() * h; ln = 60 + rs.random() * 240
        tone = np.array(tones[rs.integers(len(tones))]) * (.78 + .3 * rs.random())
        amp = rs.random() * 2.2; ph = rs.random() * 6.3; wd = max(1, int(round((.7 + 1.5 * rs.random()) * ss)))
        pts = [(x + amp * np.sin(ph + k * .35), y + ln * k / 16) for k in range(17)]
        for ox in (-w, 0, w):
            for oy in (-h, 0, h):
                if x + ox < -10 or x + ox > w + 10 or y + oy > h or y + oy + ln < 0: continue
                d.line([((px + ox) * ss, (py + oy) * ss) for px, py in pts], fill=tuple(int(c) for c in np.clip(tone, 0, 255)), width=wd)
    cap.resize((w, h), Image.LANCZOS).save(os.path.join(ASSETS, 'scalp.jpg'), quality=92)


class Cards:
    def __init__(self): self.V = []; self.N = []; self.T = []; self.UV = []; self.F = []; self.n = 0

    def add(self, pts, nrm, width, strip, v0=0.0, v1=1.0):
        k = len(pts)
        tan = norm(np.gradient(pts, axis=0))
        side = norm(np.cross(tan, nrm))
        wd = np.broadcast_to(width, k)[:, None]
        v = np.linspace(v0, v1, k)
        P = np.empty((k * 2, 3)); P[0::2] = pts - side * wd / 2; P[1::2] = pts + side * wd / 2
        UV = np.empty((k * 2, 2)); UV[0::2] = np.stack([np.full(k, strip / 8 + .006), v], 1); UV[1::2] = np.stack([np.full(k, (strip + 1) / 8 - .006), v], 1)
        F = []
        for i in range(k - 1): F += [[2 * i, 2 * i + 1, 2 * i + 2], [2 * i + 1, 2 * i + 3, 2 * i + 2]]
        self.V.append(P); self.N.append(np.repeat(nrm, 2, 0)); self.T.append(np.repeat(tan, 2, 0)); self.UV.append(UV)
        self.F.append(np.array(F) + self.n); self.n += k * 2

    def done(self):
        return [np.concatenate(a) for a in (self.V, self.N, self.T, self.UV, self.F)]


def build_hair(P, N, F, headw, eyes, fp):
    sc = Scalp(eyes, fp['ear'])
    above = sc.above(P)
    head = headw > .9
    scalp = head & (above > -.03)
    sv, sn = P[scalp], N[scalp]; tree = cKDTree(sv)
    C = sc.C
    # hair tie high on the back of the head
    tie_dir = norm(A([0, np.sin(np.radians(34)), -np.cos(np.radians(34))]))
    i = np.argmax(norm(sv - C) @ tie_dir - .0 * np.abs(sv[:, 0]))
    base = sv[i].copy(); base[0] = 0
    tie = base + tie_dir * .011

    # ---------------- cap: the scalp itself, lifted a few millimetres
    keep = (head & (above > -.012))[F].all(1)
    used = np.unique(F[keep]); r = -np.ones(len(P), int); r[used] = np.arange(len(used))
    cp, cn, cf = P[used], N[used], r[F[keep]]
    d = above[used]
    lift = .0014 + .0046 * smooth(.0, .035, d) + .0016 * noise3(cp, 70, 3) * smooth(.004, .02, d)
    cp2 = cp + cn * lift[:, None]
    axis = norm(tie - C); e1 = norm(np.cross(axis, A([1, 0, 0]))); e2 = np.cross(axis, e1)
    if e1[1] > 0: e1, e2 = -e1, -e2                      # the texture seam (angle = ±180°) goes underneath, at the nape
    e1, e2 = -e1, -e2
    q = norm(cp - C)
    theta = np.arctan2(q @ e2, q @ e1); dist = np.arccos(np.clip(q @ axis, -1, 1))
    cuv = np.stack([theta / (2 * np.pi) * 5, dist * .55, d], 1)
    # unwrap the seam so the repeating texture stays continuous across each triangle
    nf = []; vmap = {}; extra = []
    for tri in cf:
        us = cuv[tri, 0]
        if us.max() - us.min() > 2.5:
            tri = tri.copy()
            for k in range(3):
                if cuv[tri[k], 0] < 0:
                    if tri[k] not in vmap: vmap[tri[k]] = len(cp) + len(extra); extra.append(tri[k])
                    tri[k] = vmap[tri[k]]
        nf.append(tri)
    cf = np.array(nf)
    if extra:
        ex = np.array(extra); cp2 = np.concatenate([cp2, cp2[ex]]); cn = np.concatenate([cn, cn[ex]])
        e = cuv[ex].copy(); e[:, 0] += 5; cuv = np.concatenate([cuv, e]); cp = np.concatenate([cp, cp[ex]])
    ct = tie - cp; ct = norm(ct - cn * np.sum(ct * cn, 1)[:, None])
    cap = (cp2, cn, ct, cuv, cf)

    # ---------------- cards combed back from the hairline and crown into the tie
    cards = Cards()
    edge = np.where((above[scalp] > -.001) & (above[scalp] < .010))[0]
    rest = np.where(above[scalp] >= .010)[0]
    def farthest(pool, k):
        pick = [pool[rng.integers(len(pool))]]
        dmin = np.linalg.norm(sv[pool] - sv[pick[0]], axis=1)
        for _ in range(k - 1):
            j = pool[np.argmax(dmin)]; pick.append(j); dmin = np.minimum(dmin, np.linalg.norm(sv[pool] - sv[j], axis=1))
        return pick
    roots = [(j, True) for j in farthest(edge, 90)] + [(j, False) for j in farthest(rest, 110)]
    for j, on_edge in roots:
        p = sv[j] + sn[j] * .002
        pts, nr = [p], [sn[j]]
        jitter = rng.normal(size=3) * .045
        base_lift = .0030 + .0036 * rng.random() + (.002 if sn[j][1] > .55 else 0)
        for k in range(48):
            _, m = tree.query(p, 3); q = sv[m].mean(0); nm = norm(sn[m].mean(0))
            t = tie - p; dist = np.linalg.norm(t)
            if dist < .024: break
            t = t + jitter * dist * smooth(.02, .10, dist)
            t = norm(t - nm * (t @ nm))
            p = p + t * .0085
            off = .002 + (base_lift - .002) * smooth(0, 5, k)
            p = p + nm * (off - (p - q) @ nm)
            pts.append(p); nr.append(nm)
        pts.append(tie - tie_dir * .006); nr.append(tie_dir)
        pts = A(pts); nr = A(nr)
        if len(pts) < 3: continue
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        m = max(4, int(arc[-1] / .016) + 2)
        s = np.linspace(0, arc[-1], m)
        pts2 = np.stack([np.interp(s, arc, pts[:, k]) for k in range(3)], 1)
        nr2 = norm(np.stack([np.interp(s, arc, nr[:, k]) for k in range(3)], 1))
        width = (.0042 if on_edge else .0075) * (1 - .25 * np.linspace(0, 1, m))
        cards.add(pts2, nr2, width, rng.integers(6), .20 if on_edge else .24, .82 + .16 * rng.random())

    # ---------------- hanging locks: ponytail and two face-framing strands (simulated at run time)
    chains = []
    def chain(root, dirs, length, stiff, radius_of, n_cards, width, seed, wave):
        rs = np.random.default_rng(seed)
        V_, UV_, F_, n = [], [], [], 0
        seg = 18
        for c in range(n_cards):
            rr, th = np.sqrt(rs.random()), rs.random() * 2 * np.pi
            ang = th + rs.normal() * .5 + np.pi / 2
            phase = rs.random() * 6.3; amp = rs.random(); ln = .46 + .54 * rs.random() ** .9
            strip = rs.integers(6)
            v = []; uv = []
            for k in range(seg + 1):
                t = k / seg; s_ = t * ln
                R = radius_of(s_) * rr
                sway = wave * min(1.0, s_ * 2.2)
                a = np.cos(th) * R + (.0050 * amp * np.sin(s_ * 13 + phase) + sway * np.sin(s_ * 8.5 + .4 * np.sin(phase))) * min(1, s_ * 3)
                b = np.sin(th) * R + (.0050 * amp * np.cos(s_ * 11 + phase * 1.7) + sway * np.cos(s_ * 7.5 + .3 * np.cos(phase))) * min(1, s_ * 3)
                hw = width * (1 - .80 * t * t) / 2
                for side in (-1, 1):
                    v.append([s_ * length, a, b, side * hw, ang])      # distance along the lock in metres
                    uv.append([strip / 8 + (.006 if side < 0 else .119), .02 + .96 * t])
            for k in range(seg): F_ += [[n + 2 * k, n + 2 * k + 1, n + 2 * k + 2], [n + 2 * k + 1, n + 2 * k + 3, n + 2 * k + 2]]
            V_ += v; UV_ += uv; n += len(v)
        chains.append({'root': root, 'dirs': norm(A(dirs)), 'len': length, 'stiff': stiff, 'v': A(V_), 'uv': A(UV_), 'f': np.array(F_)})

    K = 12
    pony_dirs = [[0, np.interp(i / (K - 1), [0, .18, .45, 1], [.55, -.25, -.95, -1]), np.interp(i / (K - 1), [0, .18, .45, 1], [-.85, -.80, -.30, -.06])] for i in range(K)]
    chain(tie, pony_dirs, .37, .36, lambda s: np.interp(s, [0, .07, .3, .62, .84, 1], [.009, .025, .036, .024, .011, .001]), 250, .0080, 21, .011)
    # ---------------- hair tie (a fabric ring around the start of the ponytail)
    ax = norm(A(pony_dirs[0]))
    t1 = norm(np.cross(ax, [1, 0, 0])); t2 = np.cross(ax, t1)
    tv, tnr, tf = [], [], []
    U, Vn = 40, 10
    for i in range(U):
        a = i / U * 2 * np.pi; rad = t1 * np.cos(a) + t2 * np.sin(a)
        for k in range(Vn):
            b = k / Vn * 2 * np.pi
            tube_r = .0052 * (1 + .18 * np.sin(a * 11))
            nrm = rad * np.cos(b) + ax * np.sin(b)
            tv.append(tie + ax * .006 + rad * .0150 + nrm * tube_r); tnr.append(nrm)
    for i in range(U):
        for k in range(Vn):
            a_, b_ = i * Vn + k, ((i + 1) % U) * Vn + k
            c_, d_ = i * Vn + (k + 1) % Vn, ((i + 1) % U) * Vn + (k + 1) % Vn
            tf += [[a_, b_, c_], [c_, b_, d_]]
    return cap, cards.done(), chains, (A(tv), A(tnr), np.array(tf)), sc, tie


# ------------------------------------------------------------------ skin texture
SKIN_TONE = A([.862, .655, .540])


def face_points(P, headw, lips, eyes):
    head = headw > .9
    e = (eyes[0][0] + eyes[1][0]) / 2
    H = P[head]
    def pick(m, score): return H[m][np.argmax(score[m])]
    lm = lips[head].max(1) > .6
    mouth = H[lm & (np.abs(H[:, 0]) < .006)].mean(0)
    nose = pick((np.abs(H[:, 0]) < .006) & (H[:, 1] < e[1] - .012) & (H[:, 1] > mouth[1] + .012), H[:, 2])
    chin = pick((np.abs(H[:, 0]) < .008) & (H[:, 2] > e[2] - .03) & (H[:, 1] < mouth[1] - .015), -H[:, 1])
    ear = pick((np.abs(H[:, 1] - e[1] + .01) < .025) & (H[:, 0] > 0), H[:, 0])
    return {'mouth': mouth, 'nose': nose, 'chin': chin, 'ear': ear, 'eye': e}


def paint_skin(p, n, lip, headw, handw, eyes, fp, sc):
    m = len(p)
    col = np.tile(SKIN_TONE, (m, 1))
    col *= 1 + (.024 * noise3(p, 34, 1) + .017 * noise3(p, 130, 2) + .022 * noise3(p, 620, 5) + .012 * noise3(p, 1350, 6))[:, None]
    col[:, 0] *= 1 + .016 * noise3(p, 55, 3)
    col[:, 2] *= 1 - .018 * noise3(p, 76, 4)
    tree = cKDTree(p)
    def soft_spot(c, rad, alpha, colour, mask=None):
        nonlocal col
        ids = np.array(tree.query_ball_point(c, rad * 2.2), int)
        if not len(ids): return
        if mask is not None: ids = ids[mask[ids]]
        d = np.linalg.norm(p[ids] - c, axis=1)
        col[ids] += (A(colour) - col[ids]) * (np.exp(-(d / rad) ** 2) * alpha)[:, None]
    def dots(cands, weight, count, r0, r1, a0, a1, colour):
        nonlocal col
        w = weight / weight.sum()
        for j in rng.choice(cands, size=count, p=w):
            rad = r0 + (r1 - r0) * rng.random() ** 2
            ids = tree.query_ball_point(p[j], rad)
            if not ids: continue
            d = np.linalg.norm(p[ids] - p[j], axis=1)
            col[ids] += (A(colour) - col[ids]) * ((1 - smooth(.45, 1.0, d / rad)) * (a0 + (a1 - a0) * rng.random()))[:, None]

    ey = fp['eye'][1]; x, y, z = p[:, 0], p[:, 1], p[:, 2]; ax = np.abs(x)
    front = (headw > .9) & (z > fp['eye'][2] - .045) & (n[:, 2] > .05)
    # warmth and blush
    for s in (-1, 1):
        ex = eyes[0 if s < 0 else 1][0]
        soft_spot(ex + A([s * .013, -.034, -.002]), .019, .30, [.86, .43, .42])
        ear = fp['ear'] * A([s, 1, 1]); soft_spot(ear, .022, .30, [.85, .45, .42])
    soft_spot(fp['nose'] + A([0, .001, 0]), .011, .24, [.84, .46, .43])
    soft_spot(fp['chin'] + A([0, .012, 0]), .014, .14, [.84, .47, .43])
    for S in 'RL':
        hand_pts = [hand_world(S, A(c)) for c in HJ]
        hm = handw > .4
        for f, c in enumerate(hand_pts[:4]):
            soft_spot(c[1], .0085, .20, [.83, .47, .42], hm)
            soft_spot(c[2], .0070, .22, [.82, .47, .42], hm)
            soft_spot(c[4], .0090, .24, [.89, .49, .46], hm)
        soft_spot(hand_world(S, A([[.0, -.012, .045]]))[0], .030, .20, [.88, .52, .48], hm)
        soft_spot(A(J[S]['elbow']) + A([0, 0, -.035]), .022, .30, [.75, .46, .39])
        foot = lambda q: A(J[S]['ankle']) + A(q) @ QF[S].T
        soft_spot(foot([0, -.055, -.052]), .028, .34, [.87, .48, .42])
        soft_spot(foot([0, -.066, .135]), .035, .26, [.87, .50, .45])
        soft_spot(foot([0, -.020, -.006]), .028, .16, [.82, .47, .42])
    # freckles: nose bridge and upper cheeks, a few on the shoulders
    cands = np.where(front & (y < ey - .006) & (y > ey - .046) & (ax < .056))[0]
    wgt = np.exp(-((y[cands] - (ey - .022)) / .012) ** 2 - ((ax[cands] - .022) / .022) ** 2) + .6 * np.exp(-((ax[cands]) / .008) ** 2 - ((y[cands] - (ey - .016)) / .014) ** 2)
    dots(cands, wgt, 260, .00045, .00125, .16, .42, [.66, .42, .28])
    cands = np.where((y > 1.33) & (y < 1.43) & (ax > .09) & (ax < .24) & (n[:, 1] > .25) & (headw < .1))[0]
    if len(cands): dots(cands, np.ones(len(cands)), 260, .0007, .0017, .10, .24, [.64, .42, .29])
    # ---- lips
    lw = np.clip(lip.max(1), 0, 1) * (z > fp['eye'][2] - .02)
    lipc = np.tile(A([.780, .440, .425]), (m, 1))
    lipc *= 1 + (.060 * noise3(p * A([1, .18, .5]), 900, 8) + .030 * noise3(p, 500, 9))[:, None]
    lipc += (A([.72, .35, .36]) - lipc) * (np.exp(-((y - fp['mouth'][1]) / .0022) ** 2) * .7)[:, None]
    col += (lipc - col) * (smooth(.18, .80, lw) * .80)[:, None]
    seam = np.exp(-((y - fp['mouth'][1] - 6.0 * np.maximum(ax - .012, 0) ** 2) / .0010) ** 2) * (ax < .022) * front * smooth(.15, .5, lw)
    col = blend_to(col, seam * .55, [.45, .17, .18])
    # ---- eyelids
    for c, R in eyes:
        d = p - c; e = np.linalg.norm(d, axis=1) - R
        near = (np.linalg.norm(d, axis=1) < R * 2.2) & (d[:, 2] > R * .25)
        upper = smooth(-.001, .002, d[:, 1])
        margin = (1 - smooth(.0007, .0024, e)) * near
        col = blend_to(col, margin * (.34 + .46 * upper), [.27, .16, .12])
        shade = (1 - smooth(.0015, .0095, e)) * near * upper
        col = blend_to(col, shade * .26, [.66, .43, .36])
        under = (1 - smooth(.002, .008, e)) * near * (1 - upper)
        col = blend_to(col, under * .10, [.70, .46, .42])
    # ---- eyebrows: individual hairs
    for c, R in eyes:
        s = np.sign(c[0])
        lat = (x - c[0]) * s; up = y - c[1]
        region = np.where(front & (np.abs(lat) < .045) & (up > .006) & (up < .040) & (np.sign(x) == s) & (z > c[2] - .004))[0]
        if not len(region): continue
        T = [0, .22, .48, .66, .86, 1.0]
        BX = [-.0185, -.0095, .0035, .0125, .0225, .0285]; BY = [.0170, .0208, .0234, .0240, .0208, .0168]; BW = [.0052, .0056, .0047, .0040, .0024, .0010]
        pts, wd = [], []
        for _ in range(420):
            t = rng.random() ** 1.05
            bx = np.interp(t, T, BX); by = np.interp(t, T, BY) + (rng.random() - .5) * np.interp(t, T, BW)
            ang = np.radians(np.interp(t, [0, .2, .5, .75, 1], [82, 50, 22, 2, -22]) + rng.normal() * 9)
            ln = .0040 + .0038 * rng.random()
            for k in np.linspace(0, 1, 14):
                pts.append([bx + np.cos(ang) * ln * k, by + np.sin(ang) * ln * k - .0008 * k * k]); wd.append(.00027 * (1 - .65 * k))
        pts = A(pts); wd = A(wd)
        q = np.stack([lat[region], up[region]], 1)
        d, j = cKDTree(pts).query(q)
        a = 1 - smooth(.45, 1.35, d / wd[j])
        col[region] += (A([.425, .280, .160]) - col[region]) * (a * .84)[:, None]
        base = np.exp(-((q[:, 1] - np.interp(q[:, 0], BX, BY)) / (np.interp(q[:, 0], BX, BW) * .55)) ** 2) * smooth(-.022, -.014, q[:, 0]) * (1 - smooth(.022, .030, q[:, 0]))
        col[region] += (A([.62, .44, .29]) - col[region]) * (base * .34)[:, None]
    # ---- nails
    nail_spec = np.zeros(m)
    def nail(a, b, dors, rad, mask):
        nonlocal col
        u = b - a; L = np.linalg.norm(u); u = u / L; dn = norm(dors - u * (dors @ u)); lat_ = np.cross(u, dn)
        ids = np.array(tree.query_ball_point((a + b) / 2, L * .9 + rad), int)
        ids = ids[mask[ids]]
        if not len(ids): return
        q = p[ids] - a; t = q @ u / L; l = q @ lat_; h = q @ dn
        shape = np.sqrt((l / (rad * .84)) ** 2 + (np.maximum(np.abs(t - .74) - .14, 0) / .24) ** 2)
        w = (1 - smooth(.86, 1.06, shape)) * smooth(.30, .55, n[ids] @ dn) * (h > 0)
        nc = np.tile(A([.885, .575, .560]), (len(ids), 1))
        nc += (A([.945, .760, .725]) - nc) * (1 - smooth(.46, .60, t))[:, None]
        nc += (A([.955, .900, .850]) - nc) * smooth(.98, 1.05, t)[:, None]
        rim = np.exp(-((shape - 1.04) / .10) ** 2) * smooth(.3, .55, n[ids] @ dn) * (h > 0)
        col[ids] += (nc - col[ids]) * (w * .92)[:, None]
        col[ids] += (A([.73, .48, .40]) - col[ids]) * (rim * .35)[:, None]
    for S in 'RL':
        hm = handw > .5
        mx = -1 if S == 'L' else 1
        for f in range(5):
            c = hand_world(S, A(HJ[f]))
            dors = QH[S][:, 1] if f < 4 else norm(QH[S][:, 1] * .55 + QH[S][:, 0] * mx * .83)
            nail(c[-2], c[-1], dors, HR[f][3] * 1.12, hm)
        for i in range(1, 6):
            segs = [b for b in (f'toe{i}-3.{S}', f'toe{i}-2.{S}') if b in SKEL['bones']]
            b0, b1 = joint(segs[0]), joint(segs[0], 'tail')
            F_ = FEET[S]
            a, b = (A(J[S]['ankle']) + F_.local(A([b0, b1])) @ QF[S].T)
            nail(a, a + (b - a) * 1.12, QF[S][:, 1], .0088 if i == 1 else .0058, (np.abs(x - a[0]) < .08) & (y < .09))
    # ---- hair roots on the scalp
    d = sc.above(p) + .0035 * noise3(p, 260, 12) + .0025 * noise3(p, 900, 13)
    col = blend_to(col, smooth(-.0045, .0065, d) * (headw > .9), [.640, .475, .285])
    return np.clip(col, 0, 1)


def skin_texture(P, N, lips, headw, handw, F, vid, vuv, Fs, eyes, fp, sc, size=2048):
    aux = np.stack([headw, handw], 1)
    mask, (tp, tn, tl, ta) = raster_uv(size, Fs, vuv[Fs], P[vid], N[vid], lips[vid], aux[vid])
    p = tp[mask]; n = norm(tn[mask])
    img = np.zeros((size, size, 3))
    img[mask] = paint_skin(p, n, tl[mask], ta[mask][:, 0], ta[mask][:, 1], eyes, fp, sc)
    img = dilate(img, mask)
    out = Image.fromarray((img * 255 + .5).astype(np.uint8))
    out.save(os.path.join(ASSETS, 'skin.jpg'), quality=91, subsampling=0)
    return img


def gloss_of(P, headw, lips, eyes, fp):
    """how strongly each vertex shines: lips, nose, forehead, cheekbones"""
    g = np.full(len(P), .16)
    h = headw > .9
    spot = lambda c, r: np.exp(-(np.linalg.norm(P - c, axis=1) / r) ** 2)
    g += h * (.34 * spot(fp['nose'], .012) + .16 * spot(fp['eye'] + A([0, .045, .004]), .030) + .12 * spot(fp['chin'] + A([0, .012, 0]), .012))
    for c, R in eyes: g += h * .14 * spot(c + A([np.sign(c[0]) * .016, -.022, 0]), .016)
    g = np.maximum(g, h * lips.max(1) * .85)
    return np.clip(g, 0, 1)


# ------------------------------------------------------------------ hand and foot regions (for shaping and the 3D close-up)
def limb_part(S, kind, P, N, Wt, vid, Fs, colours):
    if kind == 'hand':
        el, wr = A(J[S]['elbow']), A(J[S]['wrist']); u = norm(wr - el)
        w = Wt[:, B['hand' + S]] + Wt[:, B['fa' + S]] + Wt[:, B['tw' + S]] + Wt[:, XB[S]:XB[S] + 19].sum(1)
        sel = (w > .5) & ((P - wr) @ u > -.042) & (np.linalg.norm(P - wr, axis=1) < .24)
        origin, M_ = wr, QH[S]
    else:
        an = A(J[S]['ankle']); origin, M_ = an, QF[S]
        w = Wt[:, B['ft' + S]] + Wt[:, B['sn' + S]] + Wt[:, TOE[S]]
        sel = (w > .5) & (((P - an) @ M_)[:, 1] < .032) & (np.linalg.norm(P - an, axis=1) < .28)
    ssel = sel[vid]
    ids = np.where(ssel)[0]; r = -np.ones(len(vid), int); r[ids] = np.arange(len(ids))
    f = r[Fs[ssel[Fs].all(1)]]
    v = vid[ids]
    lp = (P[v] - origin) @ M_; ln = N[v] @ M_
    if S == 'L': lp[:, 0] *= -1; ln[:, 0] *= -1; f = f[:, [0, 2, 1]]
    if kind == 'hand':
        W = np.zeros((len(v), 20))
        W[:, 1:] = Wt[v][:, XB[S]:XB[S] + 19]
        W[:, 0] = 1 - W[:, 1:].sum(1)
    else:
        W = np.zeros((len(v), 2)); W[:, 1] = Wt[v, TOE[S]]; W[:, 0] = 1 - W[:, 1]
    bi, bw = top4(np.maximum(W, 0))
    return {'map': ids, 'pos': lp, 'nor': ln, 'col': colours[ids], 'idx': f, 'bi': bi, 'bw': bw}


# ------------------------------------------------------------------ write
def main():
    os.makedirs(ASSETS, exist_ok=True)
    out = {}; blobs = []; offset = 0
    def add(name, key, arr, dt):
        nonlocal offset
        a = np.ascontiguousarray(np.asarray(arr).ravel().astype(dt))
        raw = a.tobytes(); pad = (-len(raw)) % 4
        out.setdefault(name, {})[key] = [offset, int(a.size), a.dtype.str[1:]]; blobs.append(raw + b'\0' * pad); offset += len(raw) + pad
    def geo(name, P_, N_, F_):
        assert len(P_) < 65536 and F_.max() < len(P_), (name, len(P_))
        add(name, 'pos', np.round(P_ * 1e4), '<i2'); add(name, 'nor', np.round(np.clip(N_, -1, 1) * 127), 'i1'); add(name, 'idx', F_, '<u2')
        print(f'{name}: {len(P_)} vertices, {len(F_)} triangles')
    uv16 = lambda uv: np.round(np.clip(uv, 0, 1) * 65535)

    hair_textures(); eye_texture()
    P, Q, UVc, F, W, lips, P0 = build_mesh()
    eyes = eye_info(P0)
    bi, bw, Wt = app_weights(P, W, F)
    N = vnormals_area(P, F)
    y = P[:, 1]
    headw = Wt[:, B['head']]
    handw = sum(Wt[:, B['hand' + S]] + Wt[:, XB[S]:XB[S] + 19].sum(1) for S in 'RL')
    label = np.where(y > 1.40, 1, 0)
    for li, S in ((2, 'R'), (3, 'L')):
        label[Wt[:, B['th' + S]] + Wt[:, B['sn' + S]] + Wt[:, B['ft' + S]] + Wt[:, B['knee' + S]] + Wt[:, TOE[S]] > .5] = li
    for li, S in ((4, 'R'), (5, 'L')):
        arm = Wt[:, B['ua' + S]] + Wt[:, B['fa' + S]] + Wt[:, B['tw' + S]] + Wt[:, B['elb' + S]] + Wt[:, B['hand' + S]] + Wt[:, XB[S]:XB[S] + 19].sum(1)
        label[arm > .5] = li
    mus, fib = muscle_map(P, N, label)
    cloth, ctype, trim = clothing(P, N, label)
    cloth = np.where((handw > .2) | (headw > .5), -.05, cloth)
    P = P + N * (.0018 * smooth(-.002, .006, cloth))[:, None]          # garments sit on top of the skin

    fp = face_points(P, headw, lips, eyes)
    sc = Scalp(eyes, fp['ear'])
    ev, en, euv, ef = build_eyes(eyes)
    occP = np.concatenate([P, ev]); occF = np.concatenate([F, ef + len(P)])
    ao = ambient_occlusion(P, N, occP, occF)
    adj = adjacency(len(P), F)
    for _ in range(2): ao = .5 * ao + .5 * (adj @ ao)
    ao = np.clip(.10 + ao * 1.04, .30, 1)
    eao = np.clip(.20 + ambient_occlusion(ev, en, occP, occF) * 1.05, .48, 1)

    shifts = expression_shifts()
    quads = FG['body'][:, 0]; used = np.unique(quads); r = -np.ones(NV, int); r[used] = np.arange(len(used))
    uvq = VT0[FG['body'][:, 1]]
    D = {k: subdivide(v[used], r[quads], uvq)[0] for k, v in shifts.items()}
    D['blink'] = closed_over_eyes(P, D['blink'], eyes)
    morphing = np.zeros(len(P), bool)
    for d in D.values(): morphing |= np.linalg.norm(d, axis=1) > 6e-5

    vid, vuv, Qs = split_uv(Q, UVc)
    order = np.argsort(~morphing[vid], kind='stable')          # face vertices first, so only they are re-sent
    vid, vuv = vid[order], vuv[order]; Qs = np.argsort(order)[Qs]
    Fs = tris(Qs)
    tex = skin_texture(P, N, lips, headw, handw, F, vid, vuv, Fs, eyes, fp, sc)
    size = tex.shape[0]
    px = np.clip((vuv[:, 0] * size).astype(int), 0, size - 1); py = np.clip(((1 - vuv[:, 1]) * size).astype(int), 0, size - 1)
    vcol = tex[py, px]

    gloss = gloss_of(P, headw, lips, eyes, fp)
    breath = smooth(1.13, 1.23, y) * (1 - smooth(1.28, 1.37, y)) * (label == 0) * (np.abs(P[:, 0]) < .17)
    geo('body', P[vid], N[vid], Fs)
    add('body', 'uv', uv16(vuv), '<u2')
    add('body', 'aux', np.round(np.stack([ao[vid], breath[vid], gloss[vid], 0 * gloss[vid]], 1) * 255), 'u1')
    add('body', 'mus', mus[vid], 'u1')
    add('body', 'ext', np.round(np.stack([fib * 1000, cloth * 1e4, ctype * 1000, trim * 1e4], 1))[vid], '<i2')
    add('body', 'bi', bi[vid], 'u1'); add('body', 'bw', bw[vid], 'u1')

    lid = np.linalg.norm(D['blink'], axis=1) > .0004
    aoc = np.where(lid, np.maximum(ao, .80), ao)               # lids that were tucked against the eye come into view
    for _ in range(3): aoc = np.where(lid, .5 * aoc + .5 * (adj @ aoc), aoc)
    nmorph = int(morphing[vid].sum())
    for name, d in D.items():
        dn = vnormals_area(P + d, F) - vnormals_area(P, F)
        ids = np.where((np.linalg.norm(d, axis=1) > 6e-5)[vid])[0]
        add('m_' + name, 'i', ids, '<u2'); add('m_' + name, 'p', np.round(d[vid[ids]] * 1e5), '<i2')
        add('m_' + name, 'n', np.round(np.clip(dn[vid[ids]] * 63, -127, 127)), 'i1')
        if name == 'blink': add('m_' + name, 'ao', np.round(aoc[vid[ids]] * 255), 'u1')
        print(f'm_{name}: {len(ids)} vertices, largest move {np.linalg.norm(d, axis=1).max() * 1000:.1f} mm')

    for S in 'RL':
        for kind in ('hand', 'foot'):
            d = limb_part(S, kind, P, N, Wt, vid, Fs, vcol)
            geo(kind + S, d['pos'], d['nor'], d['idx'])
            add(kind + S, 'col', np.round(d['col'] * 255), 'u1'); add(kind + S, 'bi', d['bi'], 'u1'); add(kind + S, 'bw', d['bw'], 'u1')
            add(kind + S, 'map', d['map'], '<u2')

    geo('eyes', ev, en, ef); add('eyes', 'uv', uv16(euv), '<u2')
    add('eyes', 'aux', np.round(np.stack([eao, 0 * eao, 0 * eao + 1, 0 * eao], 1) * 255), 'u1')
    lv, ln, luv, lf = build_lashes(P0, eyes)
    geo('lash', lv, ln, lf); add('lash', 'uv', uv16(luv), '<u2')
    add('lash', 'shut', np.round(build_lashes(P0, eyes, shifts['blink'])[0] * 1e4), '<i2')
    cap, cards, chains, tie, _, tiep = build_hair(P, N, F, headw, eyes, fp)
    geo('cap', cap[0], cap[1], cap[4]); add('cap', 'tan', np.round(cap[2] * 127), 'i1')
    add('cap', 'uvd', np.round(cap[3] * [1000, 10000, 100000]), '<i2')
    geo('cards', cards[0], cards[1], cards[4]); add('cards', 'tan', np.round(cards[2] * 127), 'i1'); add('cards', 'uv', uv16(cards[3]), '<u2')
    for i, c in enumerate(chains):
        nm = f'chain{i}'
        add(nm, 'v', np.round(c['v'] * [1e4, 1e4, 1e4, 1e5, 1e3]), '<i2'); add(nm, 'uv', uv16(c['uv']), '<u2'); add(nm, 'idx', c['f'], '<u2')
        print(f'{nm}: {len(c["v"])} vertices')
    geo('tie', tie[0], tie[1], tie[2])
    add('tie', 'col', np.tile(np.round(A([.10, .42, .42]) * 255), (len(tie[0]), 1)), 'u1')

    hb = build_hand_bones(); fb = build_foot_bones(); sk = build_skeleton()
    for name, (V, Fc, Nn, col, b_i, b_w) in (('handB', hb), ('footB', fb), ('skel', sk)):
        geo(name, V, Nn, Fc)
        add(name, 'col', np.round(np.clip(col, 0, 1) * 255), 'u1'); add(name, 'bi', b_i, 'u1'); add(name, 'bw', b_w, 'u1')

    meta = {'nbones': NBONES, 'xbone': XB, 'toe': TOE, 'morphs': list(D), 'nmorph': nmorph,
            'skull': [round(float(t), 5) for t in sc.C],
            'chains': [{'root': [round(float(t), 5) for t in c['root']], 'dirs': [[round(float(t), 4) for t in d] for d in c['dirs']],
                        'len': c['len'], 'stiff': c['stiff']} for c in chains]}
    out['meta'] = meta
    head = json.dumps(out, separators=(',', ':')).encode(); head += b' ' * ((-len(head)) % 4)
    path = os.path.join(ASSETS, 'figure.bin')
    with open(path, 'wb') as f:
        f.write(struct.pack('<I', len(head))); f.write(head); f.write(b''.join(blobs))
    print('wrote', os.path.normpath(path), os.path.getsize(path), 'bytes')
