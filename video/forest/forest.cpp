// A misty autumn forest at sunrise, ray traced on the CPU. No libraries needed.
//   forest SHOT FIRST LAST WIDTH HEIGHT SAMPLES [STEP]     raw rgb24 frames on stdout
// make_forest.py compiles and runs this for you.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
using namespace std;
const float PI = 3.14159265f, FPS = 24;
struct V { float x, y, z; };
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
static inline V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline V &operator+=(V &a, V b) { return a = a + b; }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline V norm(V a) { return a * (1 / (sqrtf(dot(a, a)) + 1e-12f)); }
static inline float mix(float a, float b, float t) { return a + (b - a) * t; }
static inline V mix(V a, V b, float t) { return a * (1 - t) + b * t; }
static inline float clamp01(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
static inline float sstep(float a, float b, float x) { x = clamp01((x - a) / (b - a)); return x * x * (3 - 2 * x); }
static inline V vmin(V a, V b) { return {min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)}; }
static inline V vmax(V a, V b) { return {max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)}; }
static inline uint32_t hash3(uint32_t a, uint32_t b, uint32_t c) { uint32_t h = a * 73856093u ^ b * 19349663u ^ c * 83492791u; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; return h | 1; }
struct Rng { uint32_t s; float operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (s >> 8) * (1.f / 16777216); } float r(float a, float b) { return a + (b - a) * (*this)(); } };
static float vn(V p, uint32_t seed = 1) {               // smooth noise 0..1
    int x = floorf(p.x), y = floorf(p.y), z = floorf(p.z); float u = p.x - x, v = p.y - y, w = p.z - z; u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v); w = w * w * (3 - 2 * w);
    auto h = [&](int a, int b, int c) { return (hash3(a + 5000 + seed * 31, b + 5000, c + 5000 + seed) >> 8) * (1.f / 16777216); };
    return mix(mix(mix(h(x, y, z), h(x + 1, y, z), u), mix(h(x, y + 1, z), h(x + 1, y + 1, z), u), v), mix(mix(h(x, y, z + 1), h(x + 1, y, z + 1), u), mix(h(x, y + 1, z + 1), h(x + 1, y + 1, z + 1), u), v), w);
}
static float fbm(V p, int o, uint32_t s = 1) { float f = 0, a = .5f; for (; o--; p = p * 2.03f, a *= .5f) f += a * vn(p, s + o); return f; }
template <class F> static void parallel(int n, F f) {
    static int T = max(1u, thread::hardware_concurrency()); atomic<int> next{0}; vector<thread> th; for (int t = 0; t < T; t++) th.emplace_back([&] { for (int i; (i = next++) < n;) f(i); }); for (auto &t : th) t.join();
}

// ------------------------------------------------------------------ meshes and ray tracing (4-wide trees, two levels)
typedef float v4 __attribute__((vector_size(16))); typedef int i4 __attribute__((vector_size(16)));
static inline v4 S4(float x) { return v4{x, x, x, x}; }
static inline v4 min4(v4 a, v4 b) { return a < b ? a : b; } static inline v4 max4(v4 a, v4 b) { return a > b ? a : b; }
enum { BARK, LEAF, SOIL, ROCK, WATER, FERN, GRASS, LITTER };
struct Tri { V a, e1, e2, n[3]; int m; };
struct Node4 { v4 lo[3], hi[3]; int c[4], n[4]; };     // n>0: leaf of n items from c; n==0: node c; n<0: empty
struct Box { V lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f}; void add(V p) { lo = vmin(lo, p); hi = vmax(hi, p); } void add(const Box &b) { lo = vmin(lo, b.lo); hi = vmax(hi, b.hi); } float area() const { V d = hi - lo; return d.x < 0 ? 0 : d.x * d.y + d.y * d.z + d.z * d.x; } };
struct Tree4 {
    vector<Node4> nodes; vector<int> order; int leaf = 4;
    struct Bin { Box b; int l, r, i0, n; };
    void build(const vector<Box> &bx, int leafSize) {
        leaf = leafSize; order.resize(bx.size()); for (size_t i = 0; i < bx.size(); i++) order[i] = i; vector<Bin> bin; bin.reserve(bx.size() * 2); bin.push_back({Box(), -1, -1, 0, (int)bx.size()}); vector<int> st{0};
        while (!st.empty()) {
            int id = st.back(); st.pop_back(); int b = bin[id].i0, e = b + bin[id].n; Box all, cb; for (int i = b; i < e; i++) { const Box &q = bx[order[i]]; all.add(q); cb.add((q.lo + q.hi) * .5f); } bin[id].b = all; if (e - b <= leaf) continue;
            V s = cb.hi - cb.lo; int ax = s.x > s.y && s.x > s.z ? 0 : s.y > s.z ? 1 : 2; auto comp = [&](V p) { return ax == 0 ? p.x : ax == 1 ? p.y : p.z; }; float k0 = comp(cb.lo), kw = comp(s) + 1e-9f; const int K = 12; Box B[K]; int cn[K] = {}; auto cell = [&](int i) { return min(K - 1, (int)((comp((bx[i].lo + bx[i].hi) * .5f) - k0) / kw * K)); };
            for (int i = b; i < e; i++) { int q = cell(order[i]); cn[q]++; B[q].add(bx[order[i]]); } float best = 1e30f, ra[K]; int bs = 0, rn[K]; Box r; int n = 0; for (int i = K - 1; i > 0; i--) { r.add(B[i]); n += cn[i]; ra[i] = r.area(); rn[i] = n; } Box l; n = 0;
            for (int i = 1; i < K; i++) { l.add(B[i - 1]); n += cn[i - 1]; if (!n || !rn[i]) continue; float c = n * l.area() + rn[i] * ra[i]; if (c < best) best = c, bs = i; }
            int m = bs ? partition(order.begin() + b, order.begin() + e, [&](int i) { return cell(i) < bs; }) - order.begin() : (b + e) / 2; if (m == b || m == e) m = (b + e) / 2;
            int c = bin.size(); bin.push_back({Box(), -1, -1, b, m - b}); bin.push_back({Box(), -1, -1, m, e - m}); bin[id].l = c; bin[id].r = c + 1; st.push_back(c); st.push_back(c + 1);
        }
        nodes.clear(); collapse(bin, 0);
    }
    int collapse(vector<Bin> &bin, int id) {
        int k[4] = {id, -1, -1, -1}, n = 1; while (n < 4) { int b = -1; float ba = -1; for (int i = 0; i < n; i++) if (bin[k[i]].l >= 0 && bin[k[i]].b.area() > ba) ba = bin[k[i]].b.area(), b = i; if (b < 0) break; int q = k[b]; k[b] = bin[q].l; k[n++] = bin[q].r; }
        int me = nodes.size(); nodes.push_back({}); Node4 N; for (int i = 0; i < 4; i++) { if (i >= n) { for (int a = 0; a < 3; a++) N.lo[a][i] = 1e30f, N.hi[a][i] = -1e30f; N.c[i] = 0; N.n[i] = -1; continue; } Bin &q = bin[k[i]]; N.lo[0][i] = q.b.lo.x; N.lo[1][i] = q.b.lo.y; N.lo[2][i] = q.b.lo.z; N.hi[0][i] = q.b.hi.x; N.hi[1][i] = q.b.hi.y; N.hi[2][i] = q.b.hi.z; if (q.l < 0) N.c[i] = q.i0, N.n[i] = q.n; else N.n[i] = 0, N.c[i] = collapse(bin, k[i]); } nodes[me] = N; return me;
    }
    template <class L> inline void walk(V o, V d, float &tmax, L onLeaf) const {        // onLeaf(first,count) returns true to stop
        if (nodes.empty()) return; auto sf = [](float x) { return 1 / (fabsf(x) < 1e-9f ? (x < 0 ? -1e-9f : 1e-9f) : x); }; V iv = {sf(d.x), sf(d.y), sf(d.z)}; v4 O[3] = {S4(o.x), S4(o.y), S4(o.z)}, I[3] = {S4(iv.x), S4(iv.y), S4(iv.z)}; bool ng[3] = {iv.x < 0, iv.y < 0, iv.z < 0}; struct E { int c, n; float t; } st[96]; int sp = 0; st[sp++] = {0, 0, 0};
        while (sp) { E e = st[--sp]; if (e.t > tmax) continue; if (e.n > 0) { if (onLeaf(e.c, e.n)) return; continue; } const Node4 &N = nodes[e.c]; v4 a = S4(0), b = S4(tmax); for (int k = 0; k < 3; k++) { a = max4(a, ((ng[k] ? N.hi[k] : N.lo[k]) - O[k]) * I[k]); b = min4(b, ((ng[k] ? N.lo[k] : N.hi[k]) - O[k]) * I[k]); } i4 h = a <= b; int base = sp; for (int i = 0; i < 4; i++) if (h[i] && N.n[i] >= 0) { E q = {N.c[i], N.n[i], a[i]}; int j = sp++; while (j > base && st[j - 1].t < q.t) st[j] = st[j - 1], j--; st[j] = q; } }
    }
};
struct Pack { v4 a[3], e[3], f[3]; int id[4]; };
struct Mesh {
    vector<Tri> t; Tree4 bvh; vector<Pack> pk; Box box;
    void add(V a, V b, V c, int m) { V n = norm(cross(b - a, c - a)); t.push_back({a, b - a, c - a, {n, n, n}, m}); }
    void add(V a, V b, V c, V na, V nb, V nc, int m) { t.push_back({a, b - a, c - a, {na, nb, nc}, m}); }
    void finish() {
        vector<Box> b(t.size()); for (size_t i = 0; i < t.size(); i++) { b[i].add(t[i].a); b[i].add(t[i].a + t[i].e1); b[i].add(t[i].a + t[i].e2); box.add(b[i]); } bvh.build(b, 4);
        for (auto &N : bvh.nodes) for (int i = 0; i < 4; i++) if (N.n[i] > 0) { Pack p; for (int k = 0; k < 4; k++) { int j = k < N.n[i] ? bvh.order[N.c[i] + k] : -1; p.id[k] = j; Tri z{}; const Tri &q = j < 0 ? z : t[j]; float A[9] = {q.a.x, q.a.y, q.a.z, q.e1.x, q.e1.y, q.e1.z, q.e2.x, q.e2.y, q.e2.z}; for (int c = 0; c < 3; c++) p.a[c][k] = A[c], p.e[c][k] = A[3 + c], p.f[c][k] = A[6 + c]; } N.c[i] = pk.size(); pk.push_back(p); }
        bvh.order.clear();
    }
};
struct Hit { float t = 1e30f, u = 0, v = 0; int inst = -1, tri = -1; };
static bool meshHit(const Mesh &M, V o, V d, Hit &h, bool any) {
    bool got = false; M.bvh.walk(o, d, h.t, [&](int c, int) { const Pack &p = M.pk[c]; v4 dx = S4(d.x), dy = S4(d.y), dz = S4(d.z); v4 px = dy * p.f[2] - dz * p.f[1], py = dz * p.f[0] - dx * p.f[2], pz = dx * p.f[1] - dy * p.f[0]; v4 det = p.e[0] * px + p.e[1] * py + p.e[2] * pz, q = S4(1) / det;
        v4 sx = S4(o.x) - p.a[0], sy = S4(o.y) - p.a[1], sz = S4(o.z) - p.a[2]; v4 u = (sx * px + sy * py + sz * pz) * q; v4 wx = sy * p.e[2] - sz * p.e[1], wy = sz * p.e[0] - sx * p.e[2], wz = sx * p.e[1] - sy * p.e[0]; v4 v = (dx * wx + dy * wy + dz * wz) * q, t = (p.f[0] * wx + p.f[1] * wy + p.f[2] * wz) * q;
        i4 ok = (u >= S4(0)) & (v >= S4(0)) & (u + v <= S4(1)) & (t > S4(1e-4f)) & (t < S4(h.t)); for (int i = 0; i < 4; i++) if (ok[i] && p.id[i] >= 0 && t[i] < h.t) { h.t = t[i]; h.u = u[i]; h.v = v[i]; h.tri = p.id[i]; got = true; } return any && got; }); return got;
}
struct Inst { int mesh; V p; float s, yaw, tilt, tiltDir; uint32_t id; V X, Y, Z, iX, iY, iZ; float sway = 0, phase = 0;   // columns and inverse rows
    void pose(float sx, float sz) { float c = cosf(yaw), n = sinf(yaw), ct = cosf(tilt), st = sinf(tilt), cd = cosf(tiltDir), sd = sinf(tiltDir); auto R = [&](V a) { a = {a.x * c - a.z * n, a.y, a.x * n + a.z * c}; float q = a.x * cd + a.z * sd, w = -a.x * sd + a.z * cd, Q = q * ct + a.y * st, y = -q * st + a.y * ct; return V{Q * cd - w * sd, y, Q * sd + w * cd}; };
        auto sh = [&](V a) { return V{a.x + a.y * sx, a.y, a.z + a.y * sz} * s; }; X = sh(R({1, 0, 0})); Y = sh(R({0, 1, 0})); Z = sh(R({0, 0, 1})); V a = cross(Y, Z), b = cross(Z, X), d = cross(X, Y); float q = 1 / dot(X, a); iX = a * q; iY = b * q; iZ = d * q; }
    V out(V a) const { return X * a.x + Y * a.y + Z * a.z; } V in(V a) const { return {dot(iX, a), dot(iY, a), dot(iZ, a)}; } V nrm(V n) const { return norm(iX * n.x + iY * n.y + iZ * n.z); }
};
static vector<Mesh> mesh; static vector<Inst> inst, loose; static Tree4 top, topL;       // loose: falling leaves
static void buildTop(vector<Inst> &I, Tree4 &T) { vector<Box> b(I.size()); parallel(I.size() / 256 + 1, [&](int q) { for (size_t i = q * 256; i < min(I.size(), (size_t)(q + 1) * 256); i++) { const Box &m = mesh[I[i].mesh].box; for (int k = 0; k < 8; k++) { V c = I[i].p + I[i].out({k & 1 ? m.hi.x : m.lo.x, k & 2 ? m.hi.y : m.lo.y, k & 4 ? m.hi.z : m.lo.z}); b[i].add(c); } float w = I[i].sway * (b[i].hi.y - I[i].p.y) * 1.3f; b[i].lo = b[i].lo - V{w, 0, w}; b[i].hi = b[i].hi + V{w, 0, w}; } }); T.build(b, 1); }
static bool trace(V o, V d, Hit &h, bool any = false) {
    bool got = false; auto run = [&](const vector<Inst> &I, const Tree4 &T, int off) { T.walk(o, d, h.t, [&](int c, int) { int i = T.order[c]; const Inst &q = I[i]; if (meshHit(mesh[q.mesh], q.in(o - q.p), q.in(d), h, any)) { h.inst = i + off; got = true; return any; } return false; }); }; run(inst, top, 0); if (!(any && got) && !loose.empty()) run(loose, topL, 1 << 28); return got;
}

// ------------------------------------------------------------------ the place
const V SUN = norm({cosf(.40f) * cosf(.30f), sinf(.40f), cosf(.40f) * sinf(.30f)}), SUNC = {16.f, 12.6f, 8.6f};
static float streamZ(float x) { return 4 * sinf(x * .062f) + 1.7f * sinf(x * .17f + 1); }
static float flightZ(float x) { return 15 + 4.2f * sinf(x * .115f) + 1.4f * sinf(x * .29f + 2); }
static float waterY(float x) { return .014f * x - .52f; }
static float terrain(float x, float z) {
    float d = fabsf(z - streamZ(clamp01((x + 60) / 320) * 320 - 60)), r = sqrtf((x - 70) * (x - 70) + z * z), near = sstep(1.5f, 15, d); float h = .014f * x + near * 3.4f * (fbm({x / 26, 0, z / 26}, 3, 4) - .42f) + .22f * (fbm({x * .7f, 0, z * .7f}, 3, 6) - .45f) * sstep(.8f, 3, d);
    h += sstep(110, 420, r) * 95 * (fbm({x / 210 + 4, 0, z / 210 + 1}, 3, 8) - .28f); return h - 1.05f * (1 - sstep(.9f, 4.2f, d));
}
const float TC = .5f; const int TX = 2402, TZ = 2082; static vector<float> tab;       // terrain heights, tabulated every 50 cm
static void bakeTerrain() { tab.resize((size_t)TX * TZ); parallel(TZ, [](int j) { for (int i = 0; i < TX; i++) tab[(size_t)j * TX + i] = terrain(i * TC - 400, j * TC - 520); }); }
static inline float H(float x, float z) { float u = max(0.f, min((x + 400) / TC, TX - 1.01f)), v = max(0.f, min((z + 520) / TC, TZ - 1.01f)); int i = u, j = v; float a = u - i, b = v - j; const float *q = &tab[(size_t)j * TX + i]; return mix(mix(q[0], q[1], a), mix(q[TX], q[TX + 1], a), b); }
static V perp(V d) { return norm(cross(d, fabsf(d.y) < .9f ? V{0, 1, 0} : V{1, 0, 0})); }
static void tube(Mesh &M, const vector<V> &p, const vector<float> &r, int k, int m) {
    vector<V> ring, nr; for (size_t i = 0; i < p.size(); i++) { V d = norm(p[min(i + 1, p.size() - 1)] - p[i ? i - 1 : 0]), a = perp(d), b = cross(d, a); for (int j = 0; j < k; j++) { float t = 2 * PI * j / k; V n = a * cosf(t) + b * sinf(t); ring.push_back(p[i] + n * r[i]); nr.push_back(n); } }
    for (size_t i = 0; i + 1 < p.size(); i++) for (int j = 0; j < k; j++) { int a = i * k + j, b = i * k + (j + 1) % k, c = a + k, e = b + k; M.add(ring[a], ring[b], ring[e], nr[a], nr[b], nr[e], m); M.add(ring[a], ring[e], ring[c], nr[a], nr[e], nr[c], m); }
}
static void leaf(Mesh &M, V p, V d, V n, float s, int m, bool full = false) {        // folded blade; full adds a rounder outline
    V w = norm(cross(d, n)), u = norm(cross(w, d)); V tip = p + d * s, up = u * (s * .10f); if (!full) { V a = p + d * (s * .45f) + w * (s * .31f) + up, b = p + d * (s * .45f) - w * (s * .31f) + up; M.add(p, a, tip, m); M.add(p, tip, b, m); return; }
    for (int q = -1; q <= 1; q += 2) { V a = p + d * (s * .25f) + w * (s * .24f * q) + up, b = p + d * (s * .62f) + w * (s * .27f * q) + up, mid = p + d * (s * .45f); M.add(p, a, mid, m); M.add(a, b, mid, m); M.add(b, tip, mid, m); }
}
static void grow(Mesh &M, Rng &r, V p, V d, float len, float rad, int depth, float leafS, int leaves) {
    int n = depth == 0 ? 4 : 6; vector<V> P{p}; vector<float> R{rad}; V q = p, v = d; for (int i = 1; i <= n; i++) { v = norm(v + V{r.r(-.22f, .22f), r.r(-.06f, .16f), r.r(-.22f, .22f)}); q += v * (len / n); P.push_back(q); R.push_back(rad * mix(1, depth ? .14f : .3f, (float)i / n)); } tube(M, P, R, depth > 1 ? 7 : depth ? 5 : 3, BARK);
    if (depth == 0) { for (int i = 0; i < leaves; i++) { float t = r.r(.15f, 1); int k = min(n - 1, (int)(t * n)); V b = mix(P[k], P[k + 1], t * n - k), o = norm(V{r.r(-1, 1), r.r(-.7f, .5f), r.r(-1, 1)}); V dd = norm(o + v * .7f); leaf(M, b + o * r.r(.02f, .16f), dd, norm(V{r.r(-.7f, .7f), 1, r.r(-.7f, .7f)}), leafS * r.r(.7f, 1.2f), LEAF); } return; }
    int kids = depth == 2 ? 6 : 6; for (int i = 0; i < kids; i++) { float t = mix(.28f, 1, (i + r()) / kids); int k = min(n - 1, (int)(t * n)); V b = mix(P[k], P[k + 1], t * n - k), a = perp(v), c = cross(v, a); float g = r() * 2 * PI; V side = a * cosf(g) + c * sinf(g); side.y *= .55f; grow(M, r, b, norm(v * .75f + side * .85f), len * r.r(.42f, .62f), R[k] * .55f, depth - 1, leafS, leaves); }
}
static Mesh makeTree(uint32_t seed, float h, float rad, float crown, int limbs, int leaves, float leafS, int depth) {
    Mesh M; Rng r{seed * 7919 + 1}; r(); vector<V> P; vector<float> R; V q = {0, -.6f, 0}; float bx = r.r(-.03f, .03f), bz = r.r(-.03f, .03f); int n = 22; for (int i = 0; i <= n; i++) { float t = (float)i / n; P.push_back(q); R.push_back(rad * (powf(1 - t, .75f) * .92f + .06f + .75f * expf(-t * n * .55f) * (h > 8))); q += V{bx + .05f * sinf(t * 7 + seed), 1, bz + .05f * cosf(t * 5 + seed)} * ((h + .6f) / n); } tube(M, P, R, 18, BARK);
    if (h > 8) for (int i = 0; i < 6; i++) { float g = i * 1.05f + r.r(-.3f, .3f), l = r.r(.8f, 1.7f); V d = {cosf(g), 0, sinf(g)}; tube(M, {V{0, .42f, 0} + d * rad * .5f, d * (rad * 1.5f) + V{0, .10f, 0}, d * (rad * 1.5f + l * .5f) + V{0, -.03f, 0}, d * (rad * 1.5f + l) + V{0, -.25f, 0}}, {rad * .42f, rad * .30f, rad * .17f, .03f}, 8, BARK); }
    for (int i = 0; i < limbs; i++) { float t = mix(crown, .97f, (i + r() * .8f) / limbs); int k = min(n - 1, (int)(t * n)); V b = mix(P[k], P[k + 1], t * n - k); float g = i * 2.4f + r.r(-.4f, .4f), e = mix(.15f, 1.1f, (t - crown) / (1 - crown)); grow(M, r, b, norm({cosf(g), e, sinf(g)}), h * mix(.24f, .09f, (t - crown) / (1 - crown)) * r.r(.8f, 1.2f), R[k] * .42f, depth, leafS, leaves); }
    M.finish(); return M;
}
const int NT = 4; enum { M_SAP = NT, M_FERN, M_FERN2, M_GRASS, M_LIT, M_LIT2, M_ROCK, M_ROCK2, M_LOG, M_GROUND, M_WATER, M_FALL, M_N };
static void place(int m, float x, float y, float z, float s, float yaw, uint32_t id, float sway = 0, float tilt = 0, float td = 0) { Inst i{}; i.mesh = m; i.p = {x, y, z}; i.s = s; i.yaw = yaw; i.id = id; i.sway = sway; i.tilt = tilt; i.tiltDir = td; i.phase = id * .7f; i.pose(0, 0); inst.push_back(i); }
static void settle(int m, float x, float z, float s, float yaw, uint32_t id, float sink = 0) { float e = .35f, a = (H(x + e, z) - H(x - e, z)) / (2 * e), b = (H(x, z + e) - H(x, z - e)) / (2 * e); place(m, x, H(x, z) - sink, z, s, yaw, id, 0, -atanf(sqrtf(a * a + b * b)), atan2f(b, a)); }
struct Cam { V p, X, Y, Z; float f; }; static Cam camera(int shot, float s); static vector<V> paths;     // where the cameras go
static bool blocked(float x, float z, float d) { for (V p : paths) if ((p.x - x) * (p.x - x) + (p.z - z) * (p.z - z) < d * d) return true; return false; }
static void makeWorld() {
    bakeTerrain(); for (int k = 0; k < 6; k++) for (float s = 0; s <= 8; s += .5f) if (k != 3) { Cam c = camera(k, s); for (int i = 0; i < 3; i++) paths.push_back(c.p + V{c.Z.x, 0, c.Z.z} * (i * 1.1f)); }     mesh.resize(M_N); parallel(M_N, [](int k) {
        Rng r{(uint32_t)k * 977 + 13}; r(); Mesh M;
        if (k < NT) { mesh[k] = makeTree(k + 3, 23 + k * 1.6f, .30f + .05f * k, .36f + .05f * (k & 1), 18, 21, .112f, 2); return; }
        if (k == M_SAP) { mesh[k] = makeTree(31, 3.6f, .028f, .25f, 11, 8, .085f, 1); return; }
        if (k == M_FERN || k == M_FERN2) { int fr = k == M_FERN ? 11 : 8; for (int f = 0; f < fr; f++) { float g = f * 2 * PI / fr + r.r(-.25f, .25f), L = r.r(.55f, .85f), up = r.r(1.0f, 1.7f); V d = {cosf(g), 0, sinf(g)}, p = {0, 0, 0}, w = {-d.z, 0, d.x}; const int N = 26; for (int i = 0; i < N; i++) { float t = (float)i / N; V v = norm(d + V{0, up * (1 - 2.0f * t), 0}), q = p + v * (L / N); M.add(p - w * .004f, p + w * .004f, q, FERN); float s = L * .30f * powf(sinf(PI * min(1.f, t * .86f + .14f)), .8f) * (1 - t * .5f); V n = norm(cross(w, v)); if (n.y < 0) n = n * -1; if (i > 1) for (int e = -1; e <= 1; e += 2) { V a = norm(w * e + v * .45f - n * .18f), b = p + a * s, c = v * (L / N * .62f); M.add(p, p + a * (s * .55f) + c, b, FERN); M.add(p, b, p + a * (s * .5f) - c * .6f, FERN); } p = q; } } }
        if (k == M_GRASS) for (int i = 0; i < 70; i++) { float g = r() * 6.28f, a = r() * 6.28f, h = r.r(.12f, .42f), l = r.r(.05f, .3f); V p = {cosf(g) * r() * .22f, -.02f, sinf(g) * r() * .22f}, d = {cosf(a), 0, sinf(a)}, w = V{-d.z, 0, d.x} * .0035f, q = p + V{0, h * .6f, 0} + d * (l * .3f), t = p + V{0, h, 0} + d * l; M.add(p - w, p + w, q + w, GRASS); M.add(p - w, q + w, q - w, GRASS); M.add(q - w, q + w, t, GRASS); }
        if (k == M_LIT || k == M_LIT2) for (int i = 0; i < 420; i++) { float a = r() * 6.28f; leaf(M, {r.r(-.95f, .95f), r.r(.0f, .035f), r.r(-.95f, .95f)}, norm({cosf(a), r.r(-.15f, .3f), sinf(a)}), norm({r.r(-.5f, .5f), 1, r.r(-.5f, .5f)}), r.r(.055f, .12f), LITTER, i % 3 == 0); }
        if (k == M_ROCK || k == M_ROCK2) { const int A = 48, B = 28; auto P = [&](int i, int j) { float t = PI * j / B, f = 2 * PI * (i % A) / A; V d = {sinf(t) * cosf(f), cosf(t), sinf(t) * sinf(f)}; float s = .62f + .75f * fbm(d * 1.3f + V{(float)k * 9, 3, 7}, 2, 3) + .10f * fbm(d * 6.f + V{(float)k, 0, 0}, 3, 5); return V{d.x * s * 1.2f, d.y * s * .72f, d.z * s}; }; for (int j = 0; j < B; j++) for (int i = 0; i < A; i++) { auto Nn = [&](int a, int b) { b = max(1, min(B - 1, b)); return norm(cross(P(a, b + 1) - P(a, b - 1), P(a + 1, b) - P(a + A - 1, b)) * -1.f); }; V a = P(i, j), b = P(i + 1, j), c = P(i + 1, j + 1), d = P(i, j + 1); M.add(a, b, c, Nn(i, j), Nn(i + 1, j), Nn(i + 1, j + 1), ROCK); M.add(a, c, d, Nn(i, j), Nn(i + 1, j + 1), Nn(i, j + 1), ROCK); } }
        if (k == M_LOG) { vector<V> p; vector<float> q; for (int i = 0; i <= 16; i++) { float t = i / 16.f; p.push_back({(t - .5f) * 7, .06f * sinf(t * 6), .10f * sinf(t * 4)}); q.push_back(i == 0 || i == 16 ? .01f : .24f - .07f * t); } tube(M, p, q, 18, BARK); for (int i = 0; i < 4; i++) tube(M, {{-2.f + i * 1.3f, .1f, 0}, {-1.8f + i * 1.3f, .55f, .2f * (i - 1)}}, {.05f, .015f}, 6, BARK); }
        if (k == M_GROUND) { auto g = [&](float x0, float x1, float z0, float z1, float s, bool hole) { int nx = (x1 - x0) / s, nz = (z1 - z0) / s; vector<V> P((nx + 1) * (nz + 1)), N = P; for (int j = 0; j <= nz; j++) for (int i = 0; i <= nx; i++) { float x = x0 + i * s, z = z0 + j * s; P[j * (nx + 1) + i] = {x, H(x, z) - (hole ? .15f : 0), z}; N[j * (nx + 1) + i] = norm({H(x - s, z) - H(x + s, z), 2 * s, H(x, z - s) - H(x, z + s)}); } for (int j = 0; j < nz; j++) for (int i = 0; i < nx; i++) { float x = x0 + i * s, z = z0 + j * s; if (hole && x >= -40 && x + s <= 180 && z >= -56 && z + s <= 56) continue; int a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1, d = c + 1; M.add(P[a], P[c], P[d], N[a], N[c], N[d], SOIL); M.add(P[a], P[d], P[b], N[a], N[d], N[b], SOIL); } }; g(-40, 180, -56, 56, .25f, false); g(-400, 800, -520, 520, 5, true); }
        if (k == M_WATER) for (float x = -40; x < 180; x += .5f) { float a = streamZ(x), b = streamZ(x + .5f); V p = {x, waterY(x), a - 4.2f}, q = {x, waterY(x), a + 4.2f}, c = {x + .5f, waterY(x + .5f), b - 4.2f}, d = {x + .5f, waterY(x + .5f), b + 4.2f}; M.add(p, q, d, WATER); M.add(p, d, c, WATER); }
        if (k == M_FALL) leaf(M, {0, 0, -.05f}, {0, 0, 1}, {0, 1, 0}, .1f, LITTER, true);
        M.finish(); mesh[k] = std::move(M); });
    Rng r{4242}; r(); place(M_GROUND, 0, 0, 0, 1, 0, 1); place(M_WATER, 0, 0, 0, 1, 0, 2); uint32_t id = 10;
    for (float x = -390; x < 790; x += 5.6f) for (float z = -510; z < 510; z += 5.6f) { float a = x + r.r(-2.3f, 2.3f), b = z + r.r(-2.3f, 2.3f), s = r.r(.72f, 1.12f), y = r() * 6.28f; int m = r() * NT; float q = r(); if (fabsf(b - streamZ(a)) < 3.6f || (a > -5 && a < 150 && fabsf(b - flightZ(a)) < 1.5f) || q < .10f || blocked(a, b, 1.7f)) continue; if (fabsf(a - 101) < 4 && fabsf(b - streamZ(101) - 5) < 3.4f) continue; place(m, a, H(a, b), b, s, y, id++, .010f, r.r(-.05f, .05f), r() * 6.28f); }
    for (float x = -38; x < 178; x += 1.25f) for (float z = -46; z < 46; z += 1.25f) { float a = x + r.r(-.4f, .4f), b = z + r.r(-.4f, .4f), d = fabsf(b - streamZ(a)), y = r() * 6.28f; if (d > 2.0f) settle(r() < .5f ? M_LIT : M_LIT2, a, b, r.r(.8f, 1.1f), y, id++, .005f); }
    for (int i = 0; i < 9000; i++) { float a = r.r(-36, 176), b = r.r(-50, 50), s = r.r(.7f, 1.55f), y = r() * 6.28f; if (fabsf(b - streamZ(a)) < 2.3f || vn({a / 6, 0, b / 6}, 9) + .25f * vn({a / 1.7f, 0, b / 1.7f}, 10) < .62f) continue; place(r() < .5f ? M_FERN : M_FERN2, a, H(a, b), b, s, y, id++, .05f); }
    for (int i = 0; i < 6500; i++) { float a = r.r(-36, 176), b = streamZ(a) + (r() < .5f ? -1 : 1) * (1.7f + 5 * powf(r(), 1.6f)), y = r() * 6.28f; if (H(a, b) > waterY(a) - .02f) place(M_GRASS, a, H(a, b), b, r.r(.6f, 1.3f), y, id++, .07f); }
    for (int i = 0; i < 620; i++) { float a = r.r(-36, 176), b = streamZ(a) + r.r(-1, 1) * r.r(.6f, 3.6f), s = mix(.07f, .55f, powf(r(), 3.2f)), y = r() * 6.28f; place(r() < .5f ? M_ROCK : M_ROCK2, a, H(a, b) + s * .15f, b, s, y, id++); }
    for (int i = 0; i < 420; i++) { float a = r.r(-36, 176), b = r.r(-50, 50), y = r() * 6.28f; if (fabsf(b - streamZ(a)) < 3 || fabsf(b - flightZ(a)) < 1.7f || blocked(a, b, 1.2f)) continue; place(M_SAP, a, H(a, b), b, r.r(.5f, 1.3f), y, id++, .03f); }
    for (int i = 0; i < 26; i++) { float a = r.r(-30, 170), b = r.r(-38, 38), y = r() * 6.28f; if (fabsf(b - streamZ(a)) < 7 || fabsf(b - flightZ(a)) < 5) continue; place(M_LOG, a, H(a, b) + .12f, b, r.r(.8f, 1.3f), y, id++, 0, .04f, y); }
    buildTop(inst, top);
}

// ------------------------------------------------------------------ light: sun map and ambient grid, computed once
static V sky(V d) { float y = max(d.y, 0.f), m = max(0.f, dot(d, SUN)); V c = mix(V{1.25f, .98f, .74f}, V{.13f, .29f, .66f}, powf(clamp01(y * 2.1f), .6f));
    if (y > .01f) { V q = {d.x / (y + .10f), 0, d.z / (y + .10f)}; float k = fbm({q.x * .8f + 3, 0, q.z * 2.1f}, 5, 81), a = sstep(.40f, .72f, k) * sstep(.01f, .12f, y); c = mix(c, V{1.15f, .98f, .84f} + SUNC * (.10f * m * m * m * m), a * .85f); } return c * 1.15f + SUNC * (.05f * powf(m, 6) + .12f * powf(m, 48) + .5f * powf(m, 700)); }
const int SM = 7168; static vector<float> smap; static V sR, sU; static float s0x, s1x, s0y, s1y;
static void sunFrame() {
    sR = norm(cross(SUN, {0, 1, 0})); sU = cross(sR, SUN); s0x = s0y = 1e9; s1x = s1y = -1e9; for (int k = 0; k < 8; k++) { V p = {k & 1 ? 172.f : -34.f, k & 2 ? 30.f : -1.f, k & 4 ? 50.f : -50.f}; float a = dot(p, sR), b = dot(p, sU); s0x = min(s0x, a); s1x = max(s1x, a); s0y = min(s0y, b); s1y = max(s1y, b); }
}
static void bakeSun() {
    parallel(SM, [](int j) { for (int i = 0; i < SM; i++) { float a = mix(s0x, s1x, (i + .5f) / SM), b = mix(s0y, s1y, (j + .5f) / SM); V o = sR * a + sU * b + SUN * 330.f; Hit h; h.t = 700; trace(o, SUN * -1.f, h); smap[(size_t)j * SM + i] = 330 - h.t; } });
}
static float canopy(V p) { return sstep(9, 21, p.y - H(p.x, p.z)); }
static float sunAt(V p, Rng &r, float blur = .035f, float bias = .06f, int taps = 4) {
    float a = dot(p, sR), b = dot(p, sU), z = dot(p, SUN) + bias; if (p.x < -34 || p.x > 172 || fabsf(p.z) > 50) return sstep(11, 24, p.y - H(p.x, p.z)) * (.25f + 1.1f * sstep(.3f, .7f, vn(p * .23f, 71)));
    float kx = SM / (s1x - s0x), ky = SM / (s1y - s0y), u = r(), v = r(), lit = 0; for (int q = 0; q < taps; q++) { int i = (a + blur * ((q & 1) + u - 1) - s0x) * kx, j = (b + blur * ((q >> 1) + v - 1) - s0y) * ky; if (i < 0 || j < 0 || i >= SM || j >= SM) lit += 1; else lit += z > smap[(size_t)j * SM + i]; } return lit / taps;
}
// bark height 0..1: long plates with deep cracks between them
static float barkH(V q) { float w = vn(q * 5.f, 90) * .9f, a = vn({q.x * 21 + w, q.y * 3.1f, q.z * 21 - w}, 91), b = vn({q.x * 44 - w, q.y * 9.f, q.z * 44 + w}, 92), c = .6f * vn({q.x * 80, q.y * 34, q.z * 80}, 93) + .4f * vn({q.x * 150, q.y * 90, q.z * 150}, 96); float ridge = 1 - fabsf(2 * a - 1), rb = 1 - fabsf(2 * b - 1); return clamp01(1.f - .52f * powf(ridge, 4) * (.4f + .6f * b) - .34f * powf(rb, 3) + .42f * (c - .5f)); }
static V albedoOf(int m, uint32_t inst, uint32_t tri, V lp, V wp) {
    auto h = [&](uint32_t s) { return (hash3(inst, tri, s) >> 8) * (1.f / 16777216); };
    switch (m) {
    case LEAF: { float a = (hash3(inst, 7, 3) >> 8) * (1.f / 16777216), q = clamp01(a * .95f + (h(1) - .5f) * .55f); V g = {.105f, .16f, .030f}, y = {.42f, .29f, .035f}, o = {.40f, .13f, .022f}; V c = q < .55f ? mix(g, y, sstep(.12f, .55f, q)) : mix(y, o, sstep(.6f, 1, q)); return c * (.72f + .5f * h(2)); }
    case LITTER: { float q = h(1); V c = q < .45f ? V{.23f, .105f, .035f} : q < .75f ? V{.33f, .17f, .045f} : q < .9f ? V{.40f, .25f, .06f} : V{.13f, .075f, .04f}; return c * (.6f + .6f * h(2)); }
    case FERN: { float a = (hash3(inst, 3, 9) >> 8) * (1.f / 16777216); return mix(V{.085f, .19f, .030f}, V{.30f, .24f, .045f}, a * a) * (.8f + .35f * h(2)); }
    case GRASS: return mix(V{.10f, .18f, .035f}, V{.27f, .25f, .08f}, h(3));
    case BARK: { float s = barkH(lp), k = fbm(lp * .7f, 2, 8), g = vn(lp * 3.1f, 94); return mix(V{.022f, .017f, .013f}, mix(V{.20f, .165f, .125f}, V{.27f, .26f, .235f}, g), sstep(.12f, .85f, s)) * (.7f + .6f * k); }
    case ROCK: { float s = fbm(lp * 5.f, 4, 3); return mix(V{.07f, .068f, .062f}, V{.27f, .26f, .235f}, s); }
    default: { float s = fbm(wp * 1.3f, 3, 12), d = wp.y - waterY(wp.x); V c = mix(V{.055f, .036f, .022f}, V{.16f, .095f, .045f}, s); return d < .12f ? mix(V{.10f, .088f, .066f} * (.5f + .9f * vn(wp * 9.f, 4)), c, sstep(-.1f, .12f, d)) : c; } }
}
const float GC = 2.4f; const int GX = 88, GY = 14, GZ = 44; static vector<V> grid6;      // light arriving from six directions
static V axisDir(int a) { return a == 0 ? V{1, 0, 0} : a == 1 ? V{-1, 0, 0} : a == 2 ? V{0, 1, 0} : a == 3 ? V{0, -1, 0} : a == 4 ? V{0, 0, 1} : V{0, 0, -1}; }
static void bakeAmbient() {
    grid6.assign((size_t)GX * GY * GZ * 6, {}); parallel(GX * GZ, [](int q) { int i = q % GX, k = q / GX; for (int j = 0; j < GY; j++) { V p = {-34 + (i + .5f) * GC, 0, -52 + (k + .5f) * GC}; p.y = max(H(p.x, p.z), waterY(p.x)) + .5f + j * j * .19f + j * .5f; Rng r{hash3(i, j, k)}; r(); V s[6] = {}; float w[6] = {}; const int N = 110;
        for (int n = 0; n < N; n++) { float z = 1 - 2 * (n + r()) / N, a = 2 * PI * r(), c = sqrtf(max(0.f, 1 - z * z)); V d = {c * cosf(a), z, c * sinf(a)}, L; Hit h; h.t = 90; if (trace(p, d, h)) { const Inst &I = inst[h.inst]; const Mesh &M = mesh[I.mesh]; int m = M.t[h.tri].m; V hp = p + d * h.t, al = m == WATER ? V{.05f, .05f, .05f} : albedoOf(m, I.id, h.tri, {1, hp.y, 1}, hp), nn = I.nrm(M.t[h.tri].n[0]); float nl = fabsf(dot(nn, SUN)); L = al * (SUNC * (sunAt(hp, r) * nl / PI) + V{.20f, .21f, .20f}); if (m == LEAF) L = L * 1.25f; } else L = sky(d); for (int x = 0; x < 6; x++) { float cs = dot(d, axisDir(x)); if (cs > 0) s[x] += L * cs, w[x] += cs; } }
        for (int x = 0; x < 6; x++) grid6[(((size_t)k * GX + i) * GY + j) * 6 + x] = s[x] * (1 / max(w[x], 1e-3f)); } });
}
static V ambient(V p, V n) {
    if (p.x < -33 || p.x > 175 || fabsf(p.z) > 51) { float c = canopy(p); return mix(V{.10f, .12f, .11f}, mix(V{.35f, .33f, .28f}, V{.8f, .9f, 1.05f}, n.y * .5f + .5f), c); }
    float h = max(0.f, p.y - max(H(p.x, p.z), waterY(p.x)) - .5f), j = (-.5f + sqrtf(.25f + 4 * .19f * h)) / (2 * .19f), u = (p.x + 34) / GC - .5f, w = (p.z + 52) / GC - .5f; j = min(j, GY - 1.001f); u = max(0.f, min(u, GX - 1.001f)); w = max(0.f, min(w, GZ - 1.001f)); int i = u, y = j, k = w; float a = u - i, b = j - y, c = w - k; V o = {}; int ax[3] = {n.x > 0 ? 0 : 1, n.y > 0 ? 2 : 3, n.z > 0 ? 4 : 5}; float nn[3] = {n.x * n.x, n.y * n.y, n.z * n.z};
    for (int q = 0; q < 8; q++) { float wt = (q & 1 ? a : 1 - a) * (q & 2 ? b : 1 - b) * (q & 4 ? c : 1 - c); if (wt < .02f) continue; const V *g = &grid6[(((size_t)min(GZ - 1, k + (q >> 2)) * GX + min(GX - 1, i + (q & 1))) * GY + min(GY - 1, y + (q >> 1 & 1))) * 6]; o += (g[ax[0]] * nn[0] + g[ax[1]] * nn[1] + g[ax[2]] * nn[2]) * wt; } return o;
}

// ------------------------------------------------------------------ shading
static float now_ = 0; static float ggx(float nh, float a2) { float q = nh * nh * (a2 - 1) + 1; return a2 / (PI * q * q); }
static const Inst &instOf(int i) { return i >= 1 << 28 ? loose[i - (1 << 28)] : inst[i]; }
static V shade(V o, V d, const Hit &h, Rng &r, int depth);
static V surface(V o, V d, const Hit &h, Rng &r) {
    const Inst &I = instOf(h.inst); const Tri &t = mesh[I.mesh].t[h.tri]; V P = o + d * h.t, lp = I.in(P - I.p) , n = I.nrm(t.n[0] * (1 - h.u - h.v) + t.n[1] * h.u + t.n[2] * h.v), g = I.nrm(cross(t.e1, t.e2)); if (dot(g, d) > 0) g = g * -1; if (dot(n, g) < 0) n = n * -1; bool thin = t.m == LEAF || t.m == FERN || t.m == GRASS || t.m == LITTER;
    V al = albedoOf(t.m, I.id, h.tri, lp, P); float rough = .6f, f0 = .03f, wet = 0; if ((t.m == LITTER || t.m == LEAF) && h.t < 14) { float v = fabsf(fmodf((h.v + h.u * .5f) * 7, 1) - .5f) * 2; al = al * (.78f + .34f * sstep(.0f, .35f, v)) * (.65f + .7f * vn(lp * 90.f, 95)); }
    if (t.m == BARK || t.m == ROCK || t.m == SOIL) { bool bark = t.m == BARK; auto b = [&](V q) { return bark ? barkH(q) * .022f : fbm(q * 9.f, 3, 3) * .035f; }; if (h.t < 45) { float e = .006f + h.t * .0006f, b0 = b(lp); V gr = {(b(lp + V{e, 0, 0}) - b0) / e, (b(lp + V{0, e, 0}) - b0) / e, (b(lp + V{0, 0, e}) - b0) / e}; V w = I.out(gr) * (1 / I.s); w = w - n * dot(w, n); n = norm(n - w * .9f); }
        if (t.m != SOIL) { float hg = P.y - H(P.x, P.z), ms = sstep(.40f, .62f, fbm(P * 2.1f, 3, 21) + .30f * n.y + (bark ? .22f * expf(-hg * .8f) - .06f - .10f * dot(n, SUN) : .02f)) * (bark ? sstep(6, .5f, hg) : 1.f); al = mix(al, V{.075f, .125f, .022f} * (.6f + .8f * vn(P * 40.f, 5)), ms * .9f); } if (t.m != BARK) { wet = sstep(.16f, -.02f, P.y - waterY(P.x)) * (fabsf(P.z - streamZ(P.x)) < 5); al = al * (1 - .5f * wet); rough = mix(.6f, .18f, wet); } }
    float nl = dot(n, SUN), gl = dot(g, SUN), sv = sunAt(P + g * .02f, r, h.t > 40 ? .09f : .03f, thin ? .10f : .05f); V E = SUNC * sv, c = {}; if (gl > 0 && nl > 0) { V hh = norm(SUN - d); float a2 = rough * rough * rough * rough, fr = f0 + (1 - f0) * powf(1 - clamp01(dot(hh, SUN)), 5); c += al * E * (nl / PI) + E * (nl * fr * min(40.f, ggx(clamp01(dot(n, hh)), a2)) * .25f / max(.2f, nl) * (t.m == LITTER ? .10f : thin ? .4f : t.m == SOIL ? .06f + .3f * wet : t.m == BARK ? .35f : 1)); } else if (thin && gl < 0) c += al * V{1.35f, 1.15f, .55f} * E * (-gl / PI * (t.m == LITTER ? .5f : 1.05f));
    float ao = 1; if (h.t < 45) { float a = 2 * PI * r(), z = 2 * r() - 1, w = sqrtf(max(0.f, 1 - z * z)); Hit q; q.t = .75f; if (trace(P + g * .012f, norm(n + V{w * cosf(a), z, w * sinf(a)} * .99f), q, true)) ao = .22f + .5f * q.t; } V am = ambient(P + n * .25f, n); if (thin) am = am * .7f + ambient(P, n * -1) * V{.5f, .45f, .25f}; c += al * am * (ao * 1.4f);
    if (t.m == LEAF || t.m == FERN || wet > 0) { float fr = (f0 + .5f * powf(clamp01(1 + dot(d, n)), 5)) * (wet > 0 ? wet * 1.4f : .55f); c += ambient(P, d - n * (2 * dot(d, n))) * (fr * ao); } return c;
}
static float clearAir(V o, V d, float t);
static V waterShade(V o, V d, const Hit &h, Rng &r) {
    V p = o + d * h.t; auto rip = [&](float x, float z) { float t = now_, f = (vn({x * 2.2f + t * 1.5f, t * .35f, z * 3.4f}, 41) + .55f * vn({x * 5.1f + t * 2.9f, t * .8f, z * 6.6f}, 42) + .13f * vn({x * 12 + t * 5.f, t * 1.3f, z * 14}, 43)); return f * .024f; }; float e = .018f + h.t * .0012f, a = (rip(p.x + e, p.z) - rip(p.x - e, p.z)) / (2 * e), b = (rip(p.x, p.z + e) - rip(p.x, p.z - e)) / (2 * e); V n = norm({-a, 1, -b}); float cs = max(.02f, -dot(n, d)), fr = .02f + .98f * powf(1 - cs, 5);
    V R = d - n * (2 * dot(d, n)); if (R.y < .01f) R.y = .01f; R = norm(R); Hit q; q.t = 70; V refl = trace(p + V{0, .004f, 0}, R, q) && mesh[instOf(q.inst).mesh].t[q.tri].m != WATER ? surface(p, R, q, r) : sky(R); float ca = clearAir(p, R, q.t); refl = refl * ca + (ambient(p, R) * .8f + SUNC * .045f) * (1 - ca); float eta = .75f, k = 1 - eta * eta * (1 - cs * cs); V T = norm(d * eta + n * (eta * cs - sqrtf(k))), bed = {.02f, .02f, .015f}; Hit w; w.t = 6; if (trace(p - V{0, .004f, 0}, T, w)) { bed = surface(p, T, w, r); float cau = .55f + 1.5f * powf(vn({(p.x + T.x * w.t) * 5 + now_ * 1.6f, now_ * .9f, (p.z + T.z * w.t) * 5}, 44), 3) * 2; bed = bed * (V{expf(-w.t * 1.5f), expf(-w.t * .95f), expf(-w.t * 1.15f)} * cau); }
    V hh = norm(SUN - d); V c = mix(bed, refl, fr) + SUNC * (sunAt(p, r) * min(25.f, ggx(clamp01(dot(n, hh)), .004f) * .004f)); float wh = sstep(.70f, .86f, vn({p.x * 1.4f + now_ * .12f, 0, p.z * 2.2f}, 46) * .55f + vn({p.x * 6 + now_ * 3.6f, now_, p.z * 9}, 47) * .5f); return mix(c, ambient(p, {0, 1, 0}) * .9f + SUNC * (.22f * sunAt(p, r)), wh * .04f);
}
static V shade(V o, V d, const Hit &h, Rng &r, int) { return mesh[instOf(h.inst).mesh].t[h.tri].m == WATER ? waterShade(o, d, h, r) : surface(o, d, h, r); }
static float airy = 1;                                  // thinner mist for the view from above
static float fogD(V p) { float y = p.y - H(p.x, p.z); return airy * (.0062f * expf(-max(0.f, y) / 9) + .0006f) * (.45f + 1.1f * vn({p.x * .11f - now_ * .10f, p.y * .16f, p.z * .11f + now_ * .05f}, 61)); }
static float clearAir(V o, V d, float t) { float T = min(t, 650.f), k = 0, prev = 0; for (int i = 0; i < 6; i++) { float b = T * powf((i + 1) / 6.f, 1.7f); k += fogD(o + d * ((prev + b) * .5f)) * (b - prev); prev = b; } return expf(-k); }
static V beams(V o, V d, float t, float jit, Rng &r, int steps) {     // sunlit mist between the eye and distance t
    float T = min(t, 650.f), mu = dot(d, SUN), g = .74f, ph = (.75f * (1 - g * g) / powf(1 + g * g - 2 * g * mu, 1.5f) + .30f) / (4 * PI), tr = 1, prev = 0, k = 0; V L = {}, am = {}; for (int i = 0; i < steps; i++) { float b = T * powf((i + 1.f) / steps, 1.6f), dt = b - prev; V p = o + d * (prev + dt * jit); if (i % 2 == 0) k = fogD(p); if (i % 4 == 0) am = ambient(p, d) * .55f; float a = 1 - expf(-k * dt); L += (SUNC * (sunAt(p, r, .03f, 0, 1) * ph * 1.45f) + am) * (tr * a); tr *= 1 - a; prev = b; } return L;
}

// ------------------------------------------------------------------ cameras
const float LEN[6] = {11, 8, 8, 11, 8, 14}; 
static float wob(float t, int s) { return sinf(t * 1.1f + s * 2.1f) * .5f + sinf(t * 2.3f + s * 1.3f) * .3f + sinf(t * 4.7f + s * 4.7f) * .10f; }
static float lensScale = 1;                             // tighter framing for vertical video
static Cam camera(int shot, float s) {
    float u = s / LEN[shot], e = u * u * (3 - 2 * u), fov = 58, sh = .006f, roll = 0; V p, q;
    switch (shot) {
    case 0: { float x = 14 + 2.5f * s; p = {x, waterY(x) + mix(.42f, .95f, e), streamZ(x) + .15f}; q = {x + 7, waterY(x) + mix(1.0f, 1.9f, e), streamZ(x + 7) * .8f + streamZ(x) * .2f}; fov = 66; break; }
    case 1: { float x = 58 + .62f * s, z = streamZ(58) + 8.5f - .15f * s; p = {x, H(x, z) + mix(.50f, .95f, e), z}; q = {x + 6, H(x, z) + 1.35f, z - .9f}; fov = 50; break; }
    case 2: { float x = 86 + .5f * s, z = streamZ(86) - 8; p = {x, H(x, z) + 1.3f, z}; float a = -.7f + .10f * s; q = p + V{cosf(a) * .42f, 1, sinf(a) * .42f}; fov = 74; roll = .05f * s; break; }
    case 3: { float x = 8 + 9.2f * s + 1.2f * sinf(s), v = x + 6; p = {x, H(x, flightZ(x)) + 1.9f + .5f * sinf(s * 1.3f), flightZ(x)}; q = {v, H(v, flightZ(v)) + 1.9f, flightZ(v)}; fov = 84; sh = .004f; roll = (flightZ(x + 4) - 2 * flightZ(x) + flightZ(x - 4)) * .20f; break; }
    case 4: { float x = 132 + .5f * s; p = {x, waterY(x) + mix(.34f, .62f, e), streamZ(x) - 1.5f + .12f * s}; q = {x + 3.2f, waterY(x) + .28f, streamZ(x + 3.2f) + .5f}; fov = 48; break; }
    default: { float x = 101, z = streamZ(101) + 5, y = H(x, z), k = u * u * u * (u * (u * 6 - 15) + 10); p = {x + 14 * k, y + 1.7f + 29.5f * k, z}; q = p + norm(V{1, mix(.05f, -.04f, sstep(.35f, 1, u)), .12f}) * 10.f; fov = 66; sh = .003f; } }
    if (shot != 5) p.y = max(p.y, max(H(p.x, p.z), waterY(p.x) * (fabsf(p.z - streamZ(p.x)) < 4)) + .22f);
    Cam c; c.p = p; V d = norm(q - p), up = {0, 1, 0}; if (fabsf(d.y) > .95f) up = {1, 0, 0}; V R = norm(cross(d, up)), U = cross(R, d); d = norm(d + R * (wob(s, 1) * sh) + U * (wob(s, 2) * sh)); up = norm(U + R * (roll + wob(s, 3) * sh)); c.Z = d; c.X = norm(cross(d, up)); c.Y = cross(c.X, d); c.f = lensScale * .5f / tanf(fov * PI / 360); return c;
}
static void animate(float t, V eye) {                   // wind in the trees, falling leaves
    now_ = t; parallel(inst.size() / 512 + 1, [&](int q) { for (size_t i = q * 512; i < min(inst.size(), (size_t)(q + 1) * 512); i++) { Inst &I = inst[i]; if (I.sway <= 0) continue; float g = .55f + .45f * sinf(t * .5f - I.p.x * .06f), a = I.sway * g; I.pose(a * (.45f + .55f * sinf(t * 1.25f + I.phase)), a * .6f * sinf(t * 1.6f + I.phase * 1.7f)); } });
    loose.clear(); Rng r{99}; r(); for (int i = 0; i < 1500; i++) { float per = 26, h0 = r() * per, x0 = r() * 44, z0 = r() * 44, w = r.r(.5f, 1.2f), ph = r() * 6.28f, vy = r.r(.75f, 1.15f), sz = r.r(.7f, 1.15f); float k = fmodf(h0 + t * vy, per); Inst I{}; I.mesh = M_FALL; float dx = .35f * sinf(t * w * 2.1f + ph) + t * .25f, dz = .3f * cosf(t * w * 1.7f + ph); auto wrap = [](float v, float c) { v = fmodf(v - c + 22 + 4400, 44); return c - 22 + v; }; I.p = {wrap(x0 + dx, eye.x), 0, wrap(z0 + dz, eye.z)}; float gnd = max(H(I.p.x, I.p.z), waterY(I.p.x)); I.p.y = gnd + per - k; I.s = sz; I.yaw = ph + t * w * 1.5f; I.tilt = .9f * sinf(t * w * 3.1f + ph); I.tiltDir = ph * 2 + t * w; I.id = 900000 + i; I.pose(0, 0); loose.push_back(I); } buildTop(loose, topL);
}
static float curve(float x) { x = max(0.f, x); return clamp01((x * (2.51f * x + .03f)) / (x * (2.43f * x + .59f) + .14f)); }
static V tone(V c) { V a = {.86f * c.x + .10f * c.y + .04f * c.z, .06f * c.x + .88f * c.y + .06f * c.z, .04f * c.x + .11f * c.y + .85f * c.z}; a = {curve(a.x), curve(a.y), curve(a.z)}; a = {1.13f * a.x - .10f * a.y - .03f * a.z, -.05f * a.x + 1.11f * a.y - .06f * a.z, -.03f * a.x - .10f * a.y + 1.13f * a.z}; auto g = [](float x) { x = clamp01(x); return x < .0031308f ? 12.92f * x : 1.055f * powf(x, 1 / 2.4f) - .055f; }; return {g(a.x), g(a.y), g(a.z)}; }
static void blur(vector<V> &a, int w, int h, float s) { int r = ceilf(s * 2.5f); vector<float> k(r + 1); float t = 0; for (int i = 0; i <= r; i++) { k[i] = expf(-i * i / (2 * s * s)); t += k[i] * (i ? 2 : 1); } for (auto &x : k) x /= t; vector<V> b(a.size()); parallel(h, [&](int y) { for (int x = 0; x < w; x++) { V c = {}; for (int i = -r; i <= r; i++) c += a[y * w + min(w - 1, max(0, x + i))] * k[abs(i)]; b[y * w + x] = c; } }); parallel(h, [&](int y) { for (int x = 0; x < w; x++) { V c = {}; for (int i = -r; i <= r; i++) c += b[min(h - 1, max(0, y + i)) * w + x] * k[abs(i)]; a[y * w + x] = c; } }); }
int main(int argc, char **argv) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (argc < 7) { fprintf(stderr, "usage: forest SHOT FIRST LAST WIDTH HEIGHT SAMPLES [STEP]\n"); return 1; }
    int shot = atoi(argv[1]), f0 = atoi(argv[2]), f1 = atoi(argv[3]), W = atoi(argv[4]), Hh = atoi(argv[5]), spp = atoi(argv[6]), step = argc > 7 ? atoi(argv[7]) : 1; auto clk = [] { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }; double t0 = clk(); lensScale = max(1.f, .85f * Hh / W);
    makeWorld(); double t1 = clk(); double t2 = t1; const char *cf = getenv("LIGHT"); FILE *f = cf ? fopen(cf, "rb") : nullptr; smap.resize((size_t)SM * SM); grid6.resize((size_t)GX * GY * GZ * 6); sunFrame(); bool ok = f && fread(smap.data(), 4, smap.size(), f) == smap.size() && fread(grid6.data(), sizeof(V), grid6.size(), f) == grid6.size(); if (f) fclose(f);
    if (!ok) { bakeSun(); t2 = clk(); bakeAmbient(); if (cf && (f = fopen(cf, "wb"))) { fwrite(smap.data(), 4, smap.size(), f); fwrite(grid6.data(), sizeof(V), grid6.size(), f); fclose(f); } } fprintf(stderr, "forest: %zu plants, world %.0f s, sunlight %.0f s, ambient %.0f s\n", inst.size(), t1 - t0, t2 - t1, clk() - t2);
    vector<V> img(W * Hh); vector<float> dep(W * Hh), mean(W * Hh); vector<V> mist(W * Hh), soft(W * Hh); vector<uint8_t> out(W * Hh * 3); 
    for (int fr = f0; fr <= f1; fr += step) {
        double a0 = clk(); float s = fr / FPS, t = 20 + shot * 31.f + s; Cam ca = camera(shot, s - .22f / FPS), cb = camera(shot, s); airy = shot == 5 ? mix(1.f, .55f, sstep(.25f, .8f, s / LEN[5])) : 1; animate(t, cb.p + cb.Z * 14.f);
        const float far = shot == 5 ? mix(230.f, 1200.f, sstep(0, .5f, s / LEN[5])) : 230;       // the mist hides everything beyond
        parallel(Hh, [&](int y) { for (int x = 0; x < W; x++) { Rng r{hash3(x + 1, y + 1, fr + 7000 * shot + 999)}; r(); r(); V sum = {}; float ws = 0, dm = 1e9f, dsum = 0; for (int k = 0; k < spp; k++) { float jt = (k + r()) / spp, a = r(), b = r(); if (spp == 4) a = ((k & 1) + a) * .5f, b = ((k >> 1) + b) * .5f; V p = mix(ca.p, cb.p, jt), d = norm(mix(ca.Z, cb.Z, jt) * cb.f + mix(ca.X, cb.X, jt) * ((x + a) / W - .5f) + mix(ca.Y, cb.Y, jt) * ((Hh * .5f - (y + b)) / W)); Hit h; h.t = far; V c; float tt = 1500; if (trace(p, d, h)) { c = shade(p, d, h, r, 0); tt = h.t; } else { c = sky(d); if (far < 400) c = mix(V{.16f, .15f, .11f}, c, sstep(.07f, .30f, d.y)); float m = dot(d, SUN); c += SUNC * (sstep(.99990f, .99996f, m) * 25); } c = c * clearAir(p, d, tt); dsum += min(tt, 650.f); float w = 1 / (1 + .35f * max(c.x, max(c.y, c.z))); sum += c * w; ws += w; dm = min(dm, tt); } img[y * W + x] = sum * (1 / ws); dep[y * W + x] = dm; mean[y * W + x] = dsum / spp; } });
        parallel(Hh, [&](int y) { for (int x = 0; x < W; x++) { Rng r{hash3(x + 3, y + 7, fr + 100 * shot)}; r(); float q = 52.9829189f * fmodf(.06711056f * (x + 5.588238f * (fr % 32)) + .00583715f * (y + 5.588238f * (fr % 32)), 1), j = q - floorf(q); mist[y * W + x] = beams(cb.p, norm(cb.Z * cb.f + cb.X * ((x + .5f) / W - .5f) + cb.Y * ((Hh * .5f - y - .5f) / W)), mean[y * W + x], j, r, 26); } });
        for (int pass = 0; pass < 2; pass++) { int st = pass + 1; parallel(Hh, [&](int y) { for (int x = 0; x < W; x++) { float d0 = mean[y * W + x], w = 0; V c = {}; for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) { int xx = min(W - 1, max(0, x + i * st)), yy = min(Hh - 1, max(0, y + j * st)); float k = expf(-fabsf(mean[yy * W + xx] - d0) / (.12f * d0 + .15f)); c += mist[yy * W + xx] * k; w += k; } soft[y * W + x] = c * (1 / w); } }); swap(mist, soft); }
        for (int i = 0; i < W * Hh; i++) img[i] += mist[i];
        if (shot != 5) { Rng r{7}; r(); for (int i = 0; i < 5000; i++) { float B = 9; V q = {r() * B + t * .10f + .2f * sinf(t * r.r(.3f, .9f) + i), r() * B + .15f * sinf(t * .5f + i * 2.f), r() * B + .2f * cosf(t * .4f + i)}; auto wr = [&](float v, float c) { return c - B / 2 + fmodf(v - c + B * 900.5f, B); }; q = {wr(q.x, cb.p.x), wr(q.y, cb.p.y), wr(q.z, cb.p.z)}; float sz = r.r(.0011f, .0026f); V v = q - cb.p; float z = dot(v, cb.Z); if (z < .4f || !sunAt(q, r, .01f, 0)) continue; float sc = cb.f * W / z, px = W * .5f + dot(v, cb.X) * sc, py = Hh * .5f - dot(v, cb.Y) * sc, R = min(W / 900.f, max(.8f, sz * sc)), al = min(1.f, powf(sz * sc / .8f, 1.5f)); for (int yy = max(0, (int)(py - R * 2)); yy <= min(Hh - 1, (int)(py + R * 2)); yy++) for (int xx = max(0, (int)(px - R * 2)); xx <= min(W - 1, (int)(px + R * 2)); xx++) if (dep[yy * W + xx] > z) { float e = ((xx + .5f - px) * (xx + .5f - px) + (yy + .5f - py) * (yy + .5f - py)) / (R * R); img[yy * W + xx] += SUNC * (al * .07f * expf(-e * 1.5f)); } } }
        int bw = W / 4, bh = Hh / 4; vector<V> gl(bw * bh); for (int y = 0; y < bh; y++) for (int x = 0; x < bw; x++) { V c = {}; for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) c += img[(y * 4 + j) * W + x * 4 + i]; gl[y * bw + x] = c * (1 / 16.f); } vector<V> g2 = gl; blur(gl, bw, bh, W / 640.f); blur(g2, bw, bh, W / 80.f); const float SE[6] = {1, 1, .9f, 1.1f, 1.05f, mix(.8f, .50f, sstep(5, 9, s))}; float fade = shot == 0 ? sstep(-.05f, 1, s) : shot == 5 ? sstep(LEN[5], LEN[5] - 1.8f, s) : 1, EX = (getenv("EXPO") ? atof(getenv("EXPO")) : .75f) * SE[shot] * fade;
        parallel(Hh, [&](int y) { for (int x = 0; x < W; x++) { float u = (x + .5f) / 4 - .5f, v = (y + .5f) / 4 - .5f; int i = min(bw - 2, max(0, (int)floorf(u))), j = min(bh - 2, max(0, (int)floorf(v))); float fu = clamp01(u - i), fv = clamp01(v - j); auto S = [&](vector<V> &a) { return mix(mix(a[j * bw + i], a[j * bw + i + 1], fu), mix(a[(j + 1) * bw + i], a[(j + 1) * bw + i + 1], fu), fv); }; V c = img[y * W + x] * .84f + S(gl) * .07f + S(g2) * .09f; float dx = (x - W * .5f) / W, dy = (y - Hh * .5f) / W; c = tone(c * (EX * (1 - .8f * (dx * dx + dy * dy)))); Rng r{hash3(x + 5, y + 9, fr * 3 + shot)}; r(); float g = (r() + r() - 1) * .007f; uint8_t *o = &out[(y * W + x) * 3]; o[0] = clamp01(c.x + g) * 255 + .5f; o[1] = clamp01(c.y + g) * 255 + .5f; o[2] = clamp01(c.z + g) * 255 + .5f; } });
        if (fwrite(out.data(), 1, out.size(), stdout) != out.size()) return 1; fflush(stdout); fprintf(stderr, "frame %d %.1f s\n", fr, clk() - a0);
    }
}
