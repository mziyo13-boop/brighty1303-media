#!/usr/bin/env python3
"""Build the yacht and crew as triangles -> boat.bin (x forward, y up, z starboard, metres)."""
import sys
import numpy as np
from skimage.measure import marching_cubes

T = []                                   # rows: 9 position, 9 normal, 1 material
HULL, DECK, SPAR, MAIN, JIB, STEEL, RED, NAVY, SKIN, CAP, YELLOW, DARK = range(12)


def add(v, f, n, m):
    v, n = np.asarray(v, float), np.asarray(n, float)
    T.append(np.hstack([v[f].reshape(len(f), 9), n[f].reshape(len(f), 9), np.full((len(f), 1), m)]))


def grid(P, m):
    """Smooth surface through an (a, b, 3) array of points."""
    a, b, _ = P.shape
    n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
    i = np.arange(a * b).reshape(a, b)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    add(P.reshape(-1, 3), np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), n.reshape(-1, 3), m)


def tube(pts, r, m, k=8):
    pts = np.asarray(pts, float)
    d = np.gradient(pts, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    up = np.where(np.abs(d[:, 1:2]) > 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    a = np.cross(d, up); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(d, a)
    t = np.linspace(0, 2 * np.pi, k + 1)
    r = np.broadcast_to(r, len(pts))[:, None, None]
    grid(pts[:, None] + r * (np.cos(t)[None, :, None] * a[:, None] + np.sin(t)[None, :, None] * b[:, None]), m)


L = 7.0
half = lambda x: 2.1 * np.clip(1 - np.clip((x + L) / (2 * L), 0, 1) ** 3.0, 0, 1) ** 0.85
sheer = lambda x: 1.12 + 0.28 * ((x + L) / (2 * L)) ** 1.6
depth = lambda x: 0.30 + 0.32 * np.sin(np.pi * np.clip((x + L) / (2 * L), 0, 1) ** 0.9)
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

# hull
xs = -L + 2 * L * np.linspace(0, 1, 120) ** 0.85
th = np.linspace(-np.pi / 2, np.pi / 2, 61)
X, TH = np.meshgrid(xs, th, indexing="ij")
c = 1 - np.cos(TH)
Y = -depth(X) + (sheer(X) + depth(X)) * c ** 1.15
Z = np.sign(TH) * half(X) * np.abs(np.sin(TH)) ** 0.62
grid(np.stack([X, Y, Z], -1), HULL)
sec = np.stack([X[0], Y[0], Z[0]], -1)                      # transom
grid(np.stack([sec, sec * [1, 0, 0] + [0, 0.55, 0]]), DARK)


def deck_y(x, z):
    y = sheer(x) + 0.09 * (1 - (z / (half(x) + 0.05)) ** 2)
    w = 1.05 * sm(3.6, 1.0, x) + 0.05
    y += 0.40 * sm(3.5, 1.4, x) * sm(-1.75, -1.6, x) * sm(w + 0.22, w - 0.05, np.abs(z))
    return y - 0.50 * sm(-1.85, -2.0, x) * sm(1.18, 1.08, np.abs(z)) * sm(-7.2, -7.0, x)


xd = np.linspace(-L, L, 420)
X, U = np.meshgrid(xd, np.linspace(-1, 1, 121), indexing="ij")
Z = U * half(X)
grid(np.stack([X, deck_y(X, Z), Z], -1), DECK)
for s in (-1, 1):                                           # toe rail
    tube([(x, sheer(x) + 0.02, s * half(x)) for x in np.linspace(-L, L - 0.02, 80)], 0.03, SPAR)

# spars
MX, TOP = 0.9, 19.6
tube([(MX, y, 0) for y in np.linspace(1.4, TOP, 40)], np.linspace(0.12, 0.07, 40), SPAR, 12)
ang = np.radians(11)
aft = lambda a: np.array([-np.cos(a), 0, np.sin(a)])
tube([np.array([MX, 2.45, 0]) + aft(ang) * d for d in np.linspace(0, 6.1, 12)], 0.10, SPAR, 10)
for y, w in ((6.8, 1.35), (11.2, 1.1), (15.3, 0.85)):
    for s in (-1, 1):
        tube([(MX, y, 0), (MX - 0.25, y + 0.05, s * w)], 0.04, SPAR)
for s in (-1, 1):
    tube([(MX - .1, 1.3, s * 1.75), (MX - .25, 6.85, s * 1.35), (MX - .25, 11.25, s * 1.1), (MX - .25, 15.35, s * .85), (MX, 18.6, 0)], 0.014, STEEL, 5)
    tube([(MX - .1, 1.3, s * 1.65), (MX, 6.8, 0)], 0.012, STEEL, 5)
    tube([(-6.9, 1.2, s * 1.6), (-3.5, 9, s * .5), (MX - .1, 17, 0)], 0.012, STEEL, 5)
tube([(6.65, 1.42, 0), (MX + .1, 17.4, 0)], 0.018, STEEL, 6)


# sails: curved, twisted, set to leeward (+z)
def sail(luff, chord, twist, camber, m, nv=70, nu=44):
    P = np.zeros((nv, nu, 3))
    for i, v in enumerate(np.linspace(0, 1, nv)):
        a, u = np.radians(twist(v)), np.linspace(0, 1, nu)
        d, n = aft(a), np.array([np.sin(a), 0, np.cos(a)])
        bulge = camber(v) * chord(v) * 5.2 * u * (1 - u) ** 1.35
        P[i] = luff(v) + np.outer(u * chord(v), d) + np.outer(bulge, n)
        P[i, :, 1] += 0.35 * u * (1 - v) * (m == JIB)
    grid(P, m)


sail(lambda v: np.array([MX - .12, 2.62 + v * 16.8, 0]), lambda v: 5.9 * (1 - v) + 1.7 * v + 1.9 * v * (1 - v) * 1.3,
     lambda v: 11 + 15 * v, lambda v: 0.085 + 0.03 * v, MAIN)
sail(lambda v: np.array([6.6, 1.55, 0]) * (1 - v) + np.array([MX + .15, 17.1, 0]) * v,
     lambda v: 5.3 * (1 - v) + 0.12, lambda v: 13 + 16 * v, lambda v: 0.11, JIB)

# guard rails, pulpit, pushpit, wheels
for s in (-1, 1):
    px = np.arange(-6.6, 6.0, 1.75)
    for x in px:
        tube([(x, sheer(x), s * (half(x) - .05)), (x, sheer(x) + .66, s * (half(x) - .03))], 0.016, STEEL, 6)
    for h in (.36, .66):
        tube([(x, sheer(x) + h, s * (half(x) - .03)) for x in np.linspace(px[0], px[-1], 30)], 0.010, STEEL, 5)
    tube([(5.4, 2.0, s * half(5.4)), (6.3, 2.05, s * .42), (6.95, 2.05, 0)], 0.02, STEEL, 6)
    t = np.linspace(0, 2 * np.pi, 40)
    tube(np.stack([np.full(40, -4.9), 1.42 + .48 * np.sin(t), s * .72 + .48 * np.cos(t)], 1), 0.018, SPAR, 6)
    tube([(-4.9, .75, s * .72), (-4.9, 1.42, s * .72)], 0.06, SPAR)
    for x in (-1.0, -2.6, -3.9):                            # winches
        tube([(x, 1.15, s * 1.35), (x, 1.42, s * 1.35)], 0.09, STEEL, 14)


# crew, as smoothly blended capsules
def body(parts, m, k=0.05, h=0.022):
    A = np.array([p[0] for p in parts], float); B = np.array([p[1] for p in parts], float)
    lo, hi = np.minimum(A, B).min(0) - .28, np.maximum(A, B).max(0) + .28
    ax = [np.arange(a, b, h) for a, b in zip(lo, hi)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    e = 0
    for a, b, (_, _, r) in zip(A, B, parts):
        d = b - a
        t = np.clip(((G - a) @ d) / max(d @ d, 1e-9), 0, 1)
        e = e + np.exp(-(np.linalg.norm(G - a - t[..., None] * d, axis=-1) - r) / k)
    f = -k * np.log(e + 1e-30)
    v, fc, n, _ = marching_cubes(f.astype(np.float32), 0, spacing=(h,) * 3)
    add(v + lo, fc, -n if (n * (v - v.mean(0))).sum() < 0 else n, m)


rng = np.random.default_rng(4)


def person(o, out, jacket, stand=False):
    """o: seat (or feet) position; out: +-1, the side the person faces."""
    o, j = np.array(o, float), rng.normal(0, .035, (8, 3))
    f, s = np.array([0, 0, out], float), np.array([1.0, 0, 0])
    if stand:
        f, s = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        hip, u = o + [0, .92, 0], np.array([0, 1.0, 0])
        legs = [(hip + s * q * .11, hip + s * q * .16 + f * .10 - u * .45, .085) for q in (-1, 1)] + \
               [(hip + s * q * .16 + f * .10 - u * .45, o + s * q * .18, .065) for q in (-1, 1)]
    else:
        hip, u = o + [0, .12, 0], np.array([0, 1.0, 0])
        legs = [(hip + s * q * .10, hip + s * q * .13 + f * .43 + u * .03, .09) for q in (-1, 1)] + \
               [(hip + s * q * .13 + f * .43 + u * .03, hip + s * q * .13 + f * .50 - u * .42, .068) for q in (-1, 1)]
    lean = f * (.10 if stand else .16)
    chest = hip + u * .46 + lean + j[0]
    sh = [chest + s * q * .19 + u * .03 for q in (-1, 1)]
    hands = [chest + f * .46 + s * q * .20 - u * (.12 if stand else .16) + j[1 + q] for q in (-1, 1)]
    elb = [(a + b) / 2 - u * .13 + s * q * .07 for a, b, q in zip(sh, hands, (-1, 1))]
    body([(hip, chest, .155), (sh[0], sh[1], .095)] + [(a, b, .062) for a, b in zip(sh, elb)] +
         [(a, b, .052) for a, b in zip(elb, hands)] + [(chest + u * .1, chest + u * .16, .09)], jacket)
    body(legs, NAVY)
    head = chest + u * .36 + f * .04 + j[4]
    body([(head - u * .03, head + u * .03 + f * .01, .092)] + [(h, h + f * .03, .042) for h in hands], SKIN, .02, .015)
    body([(head + u * .055 - f * .02, head + u * .065, .102), (head + u * .06, head + u * .055 + f * .13, .035)], CAP, .02, .015)


for i, x in enumerate((-.3, -1.05, -1.75, -2.5, -3.25)):
    person((x, sheer(x) + .03, -(half(x) - .06)), -1, (RED, YELLOW, RED, RED, YELLOW)[i])
person((-5.45, .70, -.85), -1, RED, True)

A = np.vstack(T).astype(np.float32)
A.tofile(sys.argv[1] if len(sys.argv) > 1 else "boat.bin")
print(len(A), "triangles")
