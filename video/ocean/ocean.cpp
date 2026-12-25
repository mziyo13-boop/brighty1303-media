// Racing yacht in a rough sea at sunset, rendered on the CPU.
//   ocean sky  sky.bin                                  bake the sky once
//   ocean shot N first last W H spp sky.bin boat.bin    raw rgb24 frames on stdout
// Waves: JONSWAP spectrum, three FFT cascades (Tessendorf). See README.md.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <omp.h>
using namespace std;
typedef complex<float> C;
const float PI = 3.14159265f, G = 9.81f, FPS = 24;

struct V { float x, y, z; };
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
static inline V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline V &operator+=(V &a, V b) { a = a + b; return a; }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline float len(V a) { return sqrtf(dot(a, a)); }
static inline V norm(V a) { return a * (1 / (len(a) + 1e-12f)); }
static inline V mix(V a, V b, float t) { return a * (1 - t) + b * t; }
static inline float mix(float a, float b, float t) { return a + (b - a) * t; }
static inline float clamp01(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
static inline float sstep(float a, float b, float x) { x = clamp01((x - a) / (b - a)); return x * x * (3 - 2 * x); }
struct Rng { uint32_t s; float operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (s >> 8) * (1.f / 16777216); } };
static inline uint32_t hash3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = a * 73856093u ^ b * 19349663u ^ c * 83492791u; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; return h | 1;
}

const float SUN_EL = 5.6f * PI / 180, SUN_AZ = 30 * PI / 180;
const V SUN = {cosf(SUN_EL) * cosf(SUN_AZ), sinf(SUN_EL), cosf(SUN_EL) * sinf(SUN_AZ)};
const float SUN_E = 22;                         // sun strength above the atmosphere

// ------------------------------------------------------------------ noise
static float vnoise(V p, int per, uint32_t seed) {  // tileable value noise
    int x = floorf(p.x), y = floorf(p.y), z = floorf(p.z);
    float fx = p.x - x, fy = p.y - y, fz = p.z - z;
    fx = fx * fx * fx * (fx * (fx * 6 - 15) + 10); fy = fy * fy * fy * (fy * (fy * 6 - 15) + 10); fz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
    auto m = [&](int a) { return ((a % per) + per) % per; };
    auto h = [&](int a, int b, int c) { return (hash3(m(a) + seed, m(b) + 7 * seed, m(c) + 13 * seed) >> 8) * (1.f / 16777216); };
    float a = mix(mix(h(x, y, z), h(x + 1, y, z), fx), mix(h(x, y + 1, z), h(x + 1, y + 1, z), fx), fy);
    float b = mix(mix(h(x, y, z + 1), h(x + 1, y, z + 1), fx), mix(h(x, y + 1, z + 1), h(x + 1, y + 1, z + 1), fx), fy);
    return mix(a, b, fz);
}
static float worley(V p, int per, uint32_t seed) {  // distance to nearest point, tileable
    int x = floorf(p.x), y = floorf(p.y), z = floorf(p.z); float best = 9;
    for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        int a = x + i, b = y + j, c = z + k; auto m = [&](int q) { return ((q % per) + per) % per; };
        Rng r{hash3(m(a) + seed, m(b) + 3 * seed, m(c) + 5 * seed)}; r();
        V q = {a + r() - p.x, b + r() - p.y, c + r() - p.z}; best = min(best, dot(q, q));
    }
    return sqrtf(best);
}

// ------------------------------------------------------------------ sky
struct Img {                                    // mip-mapped texture, wraps in x (and y unless sky)
    int W = 0, H = 0, ch = 0; bool clampY = false; vector<vector<float>> m;
    void init(int w, int h, int c, bool cy = false) { W = w; H = h; ch = c; clampY = cy; m.assign(1, vector<float>((size_t)w * h * c)); }
    void mips() {
        int w = W, h = H; m.resize(1);
        while (w > 4 && h > 4) {
            vector<float> &s = m.back(), d((size_t)(w / 2) * (h / 2) * ch); int nw = w / 2, nh = h / 2;
            #pragma omp parallel for
            for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) for (int c = 0; c < ch; c++) {
                size_t i = ((size_t)2 * y * w + 2 * x) * ch + c;
                d[((size_t)y * nw + x) * ch + c] = .25f * (s[i] + s[i + ch] + s[i + w * ch] + s[i + w * ch + ch]);
            }
            m.push_back(move(d)); w = nw; h = nh;
        }
    }
    inline void at(float u, float v, int l, float *o) const {   // u,v in [0,1) units of the tile
        l = max(0, min(l, (int)m.size() - 1)); int w = W >> l, h = H >> l; const float *d = m[l].data();
        float x = u * w - .5f, y = v * h - .5f; int x0 = floorf(x), y0 = floorf(y); float fx = x - x0, fy = y - y0;
        int x1 = (x0 + 1) & (w - 1), y1; x0 &= w - 1;
        if (clampY) { y1 = min(max(y0 + 1, 0), h - 1); y0 = min(max(y0, 0), h - 1); } else { y1 = (y0 + 1) & (h - 1); y0 &= h - 1; }
        const float *a = d + ((size_t)y0 * w + x0) * ch, *b = d + ((size_t)y0 * w + x1) * ch, *c = d + ((size_t)y1 * w + x0) * ch, *e = d + ((size_t)y1 * w + x1) * ch;
        float wa = (1 - fx) * (1 - fy), wb = fx * (1 - fy), wc = (1 - fx) * fy, we = fx * fy;
        for (int i = 0; i < ch; i++) o[i] = a[i] * wa + b[i] * wb + c[i] * wc + e[i] * we;
    }
};
const float RE = 6360e3, RA = 6440e3;
const V BR = {5.8e-6f, 13.5e-6f, 33.1e-6f}; const float BM = 14e-6f; const V BO = {.65e-6f, 1.88e-6f, .085e-6f};
static float exitDist(V p, V d, float R) { float b = dot(p, d), c = dot(p, p) - R * R, q = b * b - c; return q < 0 ? -1 : -b + sqrtf(q); }
static V sunTrans(V p) {
    float b = dot(p, SUN), c = dot(p, p) - (RE - 900) * (RE - 900); if (b < 0 && b * b - c > 0) return {0, 0, 0};
    float L = exitDist(p, SUN, RA), r = 0, m = 0, o = 0; const int N = 24;
    for (int i = 0; i < N; i++) {
        float t0 = powf((float)i / N, 2) * L, t1 = powf((i + 1.f) / N, 2) * L; float h = max(0.f, len(p + SUN * ((t0 + t1) / 2)) - RE), dt = t1 - t0;
        r += expf(-h / 8000) * dt; m += expf(-h / 1200) * dt; o += max(0.f, 1 - fabsf(h - 25000) / 15000) * dt;
    }
    V t = BR * r + V{BM, BM, BM} * (1.1f * m) + BO * o; return {expf(-t.x), expf(-t.y), expf(-t.z)};
}
static V atmosphere(V d) {
    V o = {0, RE + 20, 0}; float L = exitDist(o, d, RA), mu = dot(d, SUN), g = .78f;
    float pr = 3 / (16 * PI) * (1 + mu * mu), pm = 3 / (8 * PI) * (1 - g * g) * (1 + mu * mu) / ((2 + g * g) * powf(1 + g * g - 2 * g * mu, 1.5f));
    V R = {}, T = {}; const int N = 40;
    for (int i = 0; i < N; i++) {
        float t0 = powf((float)i / N, 2.5f) * L, t1 = powf((i + 1.f) / N, 2.5f) * L, dt = t1 - t0; V p = o + d * ((t0 + t1) / 2);
        float h = max(0.f, len(p) - RE), hr = expf(-h / 8000) * dt, hm = expf(-h / 1200) * dt, ho = max(0.f, 1 - fabsf(h - 25000) / 15000) * dt;
        V dT = BR * hr + V{BM, BM, BM} * (1.1f * hm) + BO * ho; V tm = T + dT * .5f; T += dT;
        V s = sunTrans(p), a = {expf(-tm.x), expf(-tm.y), expf(-tm.z)};
        V ms = {.045f, .05f, .06f};                  // stand-in for light scattered more than once
        R += a * (s * (BR * (hr * pr) + V{BM, BM, BM} * (hm * pm)) + (s * .6f + V{.25f, .27f, .33f}) * ms * (BR * hr + V{BM, BM, BM} * hm));
    }
    return R * SUN_E;
}
static V skyDir(float u, float v) { float az = u * 2 * PI, el = v * v * PI / 2; return {cosf(el) * cosf(az), sinf(el), cosf(el) * sinf(az)}; }
static void bakeSky(const char *fn) {
    const int N = 128; vector<float> n3((size_t)N * N * N);
    #pragma omp parallel for
    for (int z = 0; z < N; z++) for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
        V p = {(float)x / N, (float)y / N, (float)z / N}; float f = 0, a = .5f;
        for (int o = 0, q = 4; o < 5; o++, q *= 2, a *= .5f) f += a * (.45f * vnoise(p * q, q, 11 + o) + .55f * (1 - min(1.f, worley(p * q, q, 40 + o))));
        n3[((size_t)z * N + y) * N + x] = f;
    }
    auto N3 = [&](V p) {
        p = p * N; int x = floorf(p.x), y = floorf(p.y), z = floorf(p.z); float fx = p.x - x, fy = p.y - y, fz = p.z - z;
        auto h = [&](int a, int b, int c) { return n3[((size_t)(c & N - 1) * N + (b & N - 1)) * N + (a & N - 1)]; };
        return mix(mix(mix(h(x, y, z), h(x + 1, y, z), fx), mix(h(x, y + 1, z), h(x + 1, y + 1, z), fx), fy),
                   mix(mix(h(x, y, z + 1), h(x + 1, y, z + 1), fx), mix(h(x, y + 1, z + 1), h(x + 1, y + 1, z + 1), fx), fy), fz);
    };
    const float B = 1100, T = 3000;
    auto dens = [&](V p, float h, bool fine) {       // cumulus
        float a = (h - B) / (T - B); if (a < 0 || a > 1) return 0.f;
        float cov = .6f * vnoise({p.x / 9000 + 3, p.z / 9000 + 8, .5f}, 64, 5) + .4f * vnoise({p.x / 3400 + 1, p.z / 3400, .5f}, 64, 6);
        float shape = N3({p.x / 7000, h / 5200, p.z / 7000});
        float d = shape + (cov - .5f) * 1.15f - .56f - a * .30f; d *= sstep(0, .07f, a);
        if (d <= 0) return 0.f;
        if (fine) d -= .10f * (1 - N3({p.x / 1100, h / 1000, p.z / 1100})) * 1.3f;
        return max(0.f, d) * .09f;
    };
    const int W = 8192, H = 2048; vector<float> out((size_t)W * H * 3);
    V amb = atmosphere(norm({-.3f, .9f, -.3f})) * 1.5f;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < H; j++) for (int i = 0; i < W; i++) {
        V d = skyDir((i + .5f) / W, (j + .5f) / H); V sky = atmosphere(d); float mu = dot(d, SUN);
        V o = {0, RE + 3, 0}; float t0 = exitDist(o, d, RE + B), t1 = exitDist(o, d, RE + T); t1 = min(t1, 110e3f);
        // high thin cirrus, streaked along the wind
        {
            float tc = exitDist(o, d, RE + 8500); V p = d * tc; float u = (p.x * .5f - p.z * .86f), w = (p.x * .86f + p.z * .5f), c = 0, a = .5f;
            float warp = vnoise({u / 9000, w / 14000, 1}, 256, 70) * 1.0f;
            for (int q = 0; q < 6; q++, a *= .55f) c += a * vnoise({(u / 3200 + warp) * (1 << q), (w / 16000 + warp * .5f) * (1 << q), 2.f + q}, 1024, 77 + q);
            c = sstep(.50f, 1.0f, c + .28f * (vnoise({u / 26000, w / 40000, 3}, 64, 90) - .5f)) * .75f * expf(-tc / 160e3f);
            float ph = .10f + .9f * powf(max(0.f, mu), 6) + 2.0f * powf(max(0.f, mu), 60);
            V s = sunTrans(V{0, RE + 8500, 0} + V{p.x, 0, p.z}); sky = mix(sky, s * (SUN_E * ph * .11f) + amb * .55f, c);
        }
        if (t0 < 110e3f) {
            const int S = 110; float Tr = 1; V L = {}; float dt = (t1 - t0) / S, wd = 0, ws = 1e-6f; Rng r{hash3(i, j, 9)}; r();
            float g1 = .8f, g2 = -.15f; auto hg = [&](float g) { return (1 - g * g) / (4 * PI * powf(1 + g * g - 2 * g * mu, 1.5f)); };
            float ph = .7f * hg(g1) + .3f * hg(g2);
            for (int s = 0; s < S && Tr > .01f; s++) {
                float t = t0 + (s + r()) * dt; V p = o + d * t; float h = len(p) - RE, de = dens(p, h, true); if (de <= 0) continue;
                float od = 0, st = 60; V q = p; for (int k = 0; k < 7; k++, st *= 1.6f) { q = q + SUN * st; od += dens(q, len(q) - RE, k < 3) * st; }
                float lit = expf(-od) * ph + .30f * expf(-od * .25f) / (4 * PI) * 1.6f + .12f * expf(-od * .08f) / (4 * PI);
                float a = 1 - expf(-de * dt); V Ls = sunTrans(p) * (SUN_E * lit) + amb * (.16f + .22f * (h - B) / (T - B));
                L += Ls * (Tr * a); wd += Tr * a * t; ws += Tr * a; Tr *= 1 - a;
            }
            float z = wd / ws, hz = 1 - expf(-z / 42e3f); L = L * (1 / ws); V c = mix(L, sky, hz); sky = mix(sky, c, 1 - Tr);
        }
        float *q = &out[((size_t)j * W + i) * 3]; q[0] = sky.x; q[1] = sky.y; q[2] = sky.z;
    }
    FILE *f = fopen(fn, "wb"); fwrite(&W, 4, 1, f); fwrite(&H, 4, 1, f); fwrite(out.data(), 4, out.size(), f); fclose(f);
}
static Img SKY; static V sunCol, skyUp;
static void loadSky(const char *fn) {
    FILE *f = fopen(fn, "rb"); int W, H; if (!f || fread(&W, 4, 1, f) != 1 || fread(&H, 4, 1, f) != 1) { fprintf(stderr, "cannot read %s\n", fn); exit(1); }
    SKY.init(W, H, 3, true); if (fread(SKY.m[0].data(), 4, SKY.m[0].size(), f) != SKY.m[0].size()) exit(1);
    fclose(f); SKY.mips();
    sunCol = sunTrans({0, RE + 5, 0}) * SUN_E; V s = {}; int l = 6, w = W >> l, h = H >> l; float ws = 0;
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) { float v = (j + .5f) / h; V d = skyDir((i + .5f) / w, v); float dw = d.y * cosf(asinf(d.y)) * v; float *q = &SKY.m[l][(j * w + i) * 3]; s += V{q[0], q[1], q[2]} * dw; ws += dw; }
    skyUp = s * (1 / ws);                               // mean radiance; irradiance = PI * skyUp
}
static inline V sky(V d, int l = 0) {
    float el = asinf(min(1.f, max(d.y, 0.f))), u = atan2f(d.z, d.x) / (2 * PI), c[3]; if (u < 0) u += 1;
    SKY.at(u, sqrtf(el / (PI / 2)), l, c); return {c[0], c[1], c[2]};
}

// ------------------------------------------------------------------ ocean
static void fft1(C *a, int n, const vector<C> &w) {
    for (int i = 1, j = 0; i < n; i++) { int b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) swap(a[i], a[j]); }
    for (int L = 2; L <= n; L <<= 1) { int h = L / 2, st = n / L; for (int i = 0; i < n; i += L) for (int k = 0; k < h; k++) {
        C t = w[k * st], x = a[i + k + h]; C y(x.real() * t.real() - x.imag() * t.imag(), x.real() * t.imag() + x.imag() * t.real()); a[i + k + h] = a[i + k] - y; a[i + k] += y; } }
}
static void fft2(vector<C> &a, int n) {
    static vector<C> w; static int wn = 0; if (wn != n) { w.resize(n / 2); for (int i = 0; i < n / 2; i++) w[i] = polar(1.f, 2 * PI * i / n); wn = n; }
    #pragma omp parallel for
    for (int y = 0; y < n; y++) fft1(&a[(size_t)y * n], n, w);
    #pragma omp parallel
    { vector<C> t(n * 8);
      #pragma omp for
      for (int x = 0; x < n; x += 8) {
        for (int y = 0; y < n; y++) for (int k = 0; k < 8; k++) t[k * n + y] = a[(size_t)y * n + x + k];
        for (int k = 0; k < 8; k++) fft1(&t[k * n], n, w);
        for (int y = 0; y < n; y++) for (int k = 0; k < 8; k++) a[(size_t)y * n + x + k] = t[k * n + y]; } }
}
const float WIND_A = 128 * PI / 180, U10 = 14, FETCH = 110e3, CHOP = 1.12f;   // wind blows toward aft-leeward
struct Cascade {
    int N; float L; bool fine; vector<C> h0; vector<float> om; Img geo, slo; float var0 = 0; vector<float> lost;   // geo: h Dx Dz Dxz, slo: sx sz Dxx Dzz
    static float spec(float kx, float kz) {
        float k = sqrtf(kx * kx + kz * kz); if (k < 1e-6f) return 0; float w = sqrtf(G * k);
        float al = .076f * powf(U10 * U10 / (FETCH * G), .22f), wp = 22 * powf(G * G / (U10 * FETCH), 1 / 3.f), sg = w <= wp ? .07f : .09f;
        float S = al * G * G * powf(w, -5) * expf(-1.25f * powf(wp / w, 4)) * powf(3.3f, expf(-powf(w - wp, 2) / (2 * sg * sg * wp * wp)));
        float c = (kx * cosf(WIND_A) + kz * sinf(WIND_A)) / k, s = w < wp ? 8 : mix(8.f, 1.6f, clamp01((w / wp - 1) / 4));
        float D = powf(max(0.f, .5f + .5f * c), s), nD = 0; for (int i = 0; i < 64; i++) nD += powf(.5f + .5f * cosf((i + .5f) * 2 * PI / 64), s) * 2 * PI / 64;
        S *= D / nD * .5f * sqrtf(G / k) / k; return S * expf(-k * k * 1.2e-4f);
    }
    void init(int n, float l, float k0, float k1, uint32_t seed, bool f) {
        N = n; L = l; fine = f; h0.resize(n * n); om.resize(n * n); mt19937 g(seed); normal_distribution<float> d; float dk = 2 * PI / L;
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
            float kx = (i < n / 2 ? i : i - n) * dk, kz = (j < n / 2 ? j : j - n) * dk, k = sqrtf(kx * kx + kz * kz); C r(d(g), d(g));
            h0[j * n + i] = (k >= k0 && k < k1) ? r * (sqrtf(.5f) * sqrtf(spec(kx, kz) * dk * dk * .5f)) : C(0, 0); om[j * n + i] = sqrtf(G * k);
        }
        geo.init(n, n, 4); slo.init(n, n, 4);
    }
    void update(float t) {
        static vector<C> a, b, c, d; a.assign(N * N, 0); b = a; c = a; d = a; float dk = 2 * PI / L; const C I(0, 1);
        #pragma omp parallel for
        for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) {
            int q = j * N + i, m = ((N - j) % N) * N + (N - i) % N; if (h0[q] == C(0, 0) && h0[m] == C(0, 0)) continue;
            float kx = (i < N / 2 ? i : i - N) * dk, kz = (j < N / 2 ? j : j - N) * dk, k = sqrtf(kx * kx + kz * kz); 
            C e = polar(1.f, -fmodf(om[q] * t, 2 * PI)), h = h0[q] * e + conj(h0[m] * e);
            C sx = I * kx * h, sz = I * kz * h, Dx = I * (kx / k) * h, Dz = I * (kz / k) * h, xx = -kx * kx / k * h, zz = -kz * kz / k * h, xz = -kx * kz / k * h;
            c[q] = sx + I * sz; if (!fine) { a[q] = h + I * Dx; b[q] = Dz + I * xz; d[q] = xx + I * zz; }
        }
        fft2(c, N); if (!fine) { fft2(a, N); fft2(b, N); fft2(d, N); }
        #pragma omp parallel for
        for (int q = 0; q < N * N; q++) {
            float *s = &slo.m[0][q * 4]; s[0] = c[q].real(); s[1] = c[q].imag(); s[2] = d[q].real(); s[3] = d[q].imag();
            if (!fine) { float *g = &geo.m[0][q * 4]; g[0] = a[q].real(); g[1] = a[q].imag(); g[2] = b[q].real(); g[3] = b[q].imag(); }
        }
        slo.mips(); if (!fine) geo.mips();
        lost.clear(); for (auto &m : slo.m) { double v = 0; for (size_t i = 0; i < m.size(); i += 4) v += m[i] * m[i] + m[i + 1] * m[i + 1]; v /= m.size() / 4; if (lost.empty()) var0 = v; lost.push_back(max(0., var0 - v) * .5); }
    }
};
static Cascade c0, c1, c2; const int BN = 2048; const float BL = 512;
static vector<float> HM(BN * BN * 3); static Img FOAM; static float Hmax = 3;
static Img PAT;                                        // foam texture
static const float TS = .5f / BN;
const float FT = .81f;                                  // how easily crests break
static void bakeOcean(float dt) {
    const float cell = BL / BN; float mx = 0;
    #pragma omp parallel for reduction(max : mx)
    for (int j = 0; j < BN; j++) for (int i = 0; i < BN; i++) {
        float X = i * cell, Z = j * cell, ox = HM[(j * BN + i) * 3 + 1], oz = HM[(j * BN + i) * 3 + 2], a[4], b[4];
        for (int k = 0; k < 3; k++) {                   // undo the sideways displacement (warm start from last frame)
            float x = X + ox, z = Z + oz; c0.geo.at(x / c0.L + .5f / c0.N, z / c0.L + .5f / c0.N, 0, a); c1.geo.at(x / c1.L + .5f / c1.N, z / c1.L + .5f / c1.N, 0, b);
            ox = mix(ox, -CHOP * (a[1] + b[1]), .8f); oz = mix(oz, -CHOP * (a[2] + b[2]), .8f);
        }
        float *h = &HM[(j * BN + i) * 3]; h[0] = a[0] + b[0]; h[1] = ox; h[2] = oz; mx = max(mx, h[0]);
        // foam where the surface folds, remembered on the water itself
        float g0[4], g1[4], s0[4], s1[4]; float u0 = X / c0.L + .5f / c0.N, v0 = Z / c0.L + .5f / c0.N, u1 = X / c1.L + .5f / c1.N, v1 = Z / c1.L + .5f / c1.N;
        c0.geo.at(u0, v0, 0, g0); c1.geo.at(u1, v1, 0, g1); c0.slo.at(u0, v0, 0, s0); c1.slo.at(u1, v1, 0, s1);
        float xz = CHOP * (g0[3] + g1[3]), J = (1 + CHOP * (s0[2] + s1[2])) * (1 + CHOP * (s0[3] + s1[3])) - xz * xz;
        float &f = FOAM.m[0][j * BN + i]; f = max(f * expf(-dt / 3.2f), clamp01((FT - J) * 3.2f));
    }
    Hmax = mx + .6f; FOAM.mips();
}
struct Boat { V p; float heel, pitch, yaw; };           // rigid pose
static float halfBeam(float x) { float s = clamp01((x + 7) / 14); return 2.1f * powf(max(0.f, 1 - s * s * s), .85f); }
static float bowPush = .5f;                             // how hard the bow is working right now
static float wakeExact(float x, float z, float bx) {
    float q = x - bx; if (q > 10 || q < -90 || fabsf(z) > 14) return 0; float h = 0, az = fabsf(z);
    float d = max(0.f, az - halfBeam(q) * .95f);
    if (q > -9) h += (.22f + .4f * bowPush) * expf(-powf((q - 5.2f) / 1.5f, 2)) * expf(-powf(d / .55f, 2)) - .16f * expf(-powf((q + .5f) / 3.2f, 2)) * expf(-d * d);
    if (q < -6) h += .16f * sinf((q + 7) * .232f) * expf((q + 6) / 34) * expf(-az * az / 9);
    float arm = az - 1.0f - (6 - q) * .30f; if (q < 5) h += .12f * expf(-powf(arm / .7f, 2)) * expf((q - 5) / 22);
    return h;
}
static vector<float> WT; const int WX = 1040, WZ = 144;     // the same, tabulated once per frame (10 cm cells)
static void bakeWake() {
    WT.resize(WX * WZ);
    #pragma omp parallel for
    for (int j = 0; j < WZ; j++) for (int i = 0; i < WX; i++) WT[j * WX + i] = wakeExact(i * .1f - 92, j * .1f, 0) * sstep(14, 11, j * .1f) * sstep(-91, -70, i * .1f - 92);
}
static inline float wakeH(float x, float z, float bx) {
    float u = (x - bx + 92) * 10, v = fabsf(z) * 10; if (!(u >= 0 && u < WX - 1 && v < WZ - 1)) return 0; int i = u, j = v; float f = u - i, g = v - j; const float *a = &WT[j * WX + i];
    return mix(mix(a[0], a[1], f), mix(a[WX], a[WX + 1], f), g);
}
static inline void hmap(float x, float z, float *o) {   // height and offset, no boat
    float u = x * (BN / BL), v = z * (BN / BL); int i = floorf(u), j = floorf(v); float fx = u - i, fz = v - j; int i1 = (i + 1) & BN - 1, j1 = (j + 1) & BN - 1; i &= BN - 1; j &= BN - 1;
    const float *a = &HM[((size_t)j * BN + i) * 3], *b = &HM[((size_t)j * BN + i1) * 3], *c = &HM[((size_t)j1 * BN + i) * 3], *d = &HM[((size_t)j1 * BN + i1) * 3];
    float wa = (1 - fx) * (1 - fz), wb = fx * (1 - fz), wc = (1 - fx) * fz, wd = fx * fz; for (int k = 0; k < 3; k++) o[k] = a[k] * wa + b[k] * wb + c[k] * wc + d[k] * wd;
}
static float boatX;                                     // boat position used by the wake
static Boat hullNow;                                    // keeps the sea out of the cockpit
static inline float height(float x, float z) {
    float o[3]; hmap(x, z, o); float h = o[0] + wakeH(x, z, boatX), q = x - boatX; if (q < -6.95f || q > 4.8f || fabsf(z) > 3.2f) return h;
    float sh = hullNow.heel, lz = (z - .42f * sh) * (1 + .5f * sh * sh); if (fabsf(lz) > halfBeam(q) - .10f) return h;
    return min(h, hullNow.p.y + hullNow.pitch * q + .42f - lz * sh);
}
static float traceWater(V o, V d, float tmax) {
    float t = 0; if (o.y > Hmax) { if (d.y >= 0) return 1e9; t = (Hmax - o.y) / d.y; }
    if (d.y > .35f) return 1e9; float pt = t, pd = 0;
    for (int i = 0; i < 400; i++) {
        if (t > tmax) return 1e9; V p = o + d * t; if (d.y > 0 && p.y > Hmax) return 1e9;
        if (t > 1400) { float q = -o.y / d.y; return d.y < -1e-5f ? max(q, t) : 1e9; }
        float e = p.y - height(p.x, p.z);
        if (e < 0) { if (i == 0) return t; float a = pt, b = t; for (int k = 0; k < 6; k++) { float m = (a + b) / 2; V q = o + d * m; if (q.y < height(q.x, q.z)) b = m; else a = m; } return b; }
        pt = t; pd = e; t += max(.03f + .0022f * t, e * .75f / (.75f - min(0.f, d.y)));
    }
    return d.y < -1e-5f ? t : 1e9;
}

// ------------------------------------------------------------------ boat mesh
struct Tri { V a, e1, e2, n[3]; int m; }; struct Node { V lo, hi; int l, n; };
static vector<Tri> tri; static vector<Node> bvh;
static void build(int id, int b, int e, vector<V> &cen) {
    V lo = {1e9, 1e9, 1e9}, hi = {-1e9, -1e9, -1e9}, cl = lo, ch = hi; auto grow = [](V &l, V &h, V p) { l = {min(l.x, p.x), min(l.y, p.y), min(l.z, p.z)}; h = {max(h.x, p.x), max(h.y, p.y), max(h.z, p.z)}; };
    for (int i = b; i < e; i++) { Tri &t = tri[i]; grow(lo, hi, t.a); grow(lo, hi, t.a + t.e1); grow(lo, hi, t.a + t.e2); grow(cl, ch, t.a + (t.e1 + t.e2) * (1 / 3.f)); }
    bvh[id].lo = lo; bvh[id].hi = hi; bvh[id].l = b; bvh[id].n = e - b; if (e - b <= 4) return;
    V s = ch - cl; int ax = s.x > s.y && s.x > s.z ? 0 : s.y > s.z ? 1 : 2; auto key = [&](const Tri &t) { V c = t.a + (t.e1 + t.e2) * (1 / 3.f); return ax == 0 ? c.x : ax == 1 ? c.y : c.z; };
    const int K = 16; float k0 = ax == 0 ? cl.x : ax == 1 ? cl.y : cl.z, kw = (ax == 0 ? s.x : ax == 1 ? s.y : s.z) + 1e-9f; int cnt[K] = {}; V L[K], H[K]; for (int i = 0; i < K; i++) L[i] = {1e9, 1e9, 1e9}, H[i] = {-1e9, -1e9, -1e9};
    for (int i = b; i < e; i++) { int q = min(K - 1, (int)((key(tri[i]) - k0) / kw * K)); cnt[q]++; Tri &t = tri[i]; grow(L[q], H[q], t.a); grow(L[q], H[q], t.a + t.e1); grow(L[q], H[q], t.a + t.e2); }
    auto area = [](V l, V h) { V d = h - l; return d.x < 0 ? 0.f : d.x * d.y + d.y * d.z + d.z * d.x; }; float best = 1e30; int bs = 0;
    for (int c = 1; c < K; c++) { V l1 = {1e9, 1e9, 1e9}, h1 = {-1e9, -1e9, -1e9}, l2 = l1, h2 = h1; int n1 = 0, n2 = 0; for (int i = 0; i < K; i++) if (cnt[i]) { if (i < c) grow(l1, h1, L[i]), grow(l1, h1, H[i]), n1 += cnt[i]; else grow(l2, h2, L[i]), grow(l2, h2, H[i]), n2 += cnt[i]; } if (!n1 || !n2) continue; float q = n1 * area(l1, h1) + n2 * area(l2, h2); if (q < best) best = q, bs = c; }
    int m = bs ? partition(tri.begin() + b, tri.begin() + e, [&](const Tri &t) { return min(K - 1, (int)((key(t) - k0) / kw * K)) < bs; }) - tri.begin() : (b + e) / 2; if (m == b || m == e) m = (b + e) / 2;
    int c = bvh.size(); bvh.resize(c + 2); bvh[id].l = c; bvh[id].n = 0; build(c, b, m, cen); build(c + 1, m, e, cen);
}
static void loadBoat(const char *fn) {
    FILE *f = fopen(fn, "rb"); if (!f) { fprintf(stderr, "cannot read %s\n", fn); exit(1); } float r[19];
    while (fread(r, 4, 19, f) == 19) { Tri t; V *p = (V *)r; t.a = p[0]; t.e1 = p[1] - p[0]; t.e2 = p[2] - p[0]; for (int i = 0; i < 3; i++) t.n[i] = p[3 + i]; t.m = r[18]; tri.push_back(t); }
    fclose(f); bvh.reserve(tri.size() * 2); bvh.resize(1); vector<V> c; build(0, 0, tri.size(), c);
}
struct Hit { float t, u, v; int i; };
static bool traceBoat(V o, V d, float tmax, Hit &h, bool any = false, int skip = -1) {   // boat space; skip: material ignored
    V inv = {1 / (fabsf(d.x) < 1e-9f ? 1e-9f : d.x), 1 / (fabsf(d.y) < 1e-9f ? 1e-9f : d.y), 1 / (fabsf(d.z) < 1e-9f ? 1e-9f : d.z)}; h.t = tmax; h.i = -1;
    auto box = [&](const Node &n) { float a = (n.lo.x - o.x) * inv.x, b = (n.hi.x - o.x) * inv.x, c = (n.lo.y - o.y) * inv.y, e = (n.hi.y - o.y) * inv.y, f = (n.lo.z - o.z) * inv.z, g = (n.hi.z - o.z) * inv.z;
        float t0 = max(max(min(a, b), min(c, e)), max(min(f, g), 0.f)), t1 = min(min(max(a, b), max(c, e)), min(max(f, g), h.t)); return t0 <= t1 ? t0 : 1e30f; };
    int st[64], sp = 0; if (box(bvh[0]) > 1e29f) return false; st[sp++] = 0;
    while (sp) { const Node &n = bvh[st[--sp]];
        if (n.n) { for (int i = n.l; i < n.l + n.n; i++) { const Tri &t = tri[i]; if (t.m == skip) continue; V p = cross(d, t.e2); float det = dot(t.e1, p); if (fabsf(det) < 1e-12f) continue; float q = 1 / det; V s = o - t.a; float u = dot(s, p) * q; if (u < 0 || u > 1) continue; V w = cross(s, t.e1); float v = dot(d, w) * q; if (v < 0 || u + v > 1) continue; float tt = dot(t.e2, w) * q; if (tt > 1e-3f && tt < h.t) { h = {tt, u, v, i}; if (any) return true; } } }
        else { float a = box(bvh[n.l]), b = box(bvh[n.l + 1]); int x = n.l, y = n.l + 1; if (a > b) swap(a, b), swap(x, y); if (b < 1e29f) st[sp++] = y; if (a < 1e29f) st[sp++] = x; } }
    return h.i >= 0;
}
struct Frame { V p, X, Y, Z; V to(V a) const { return X * a.x + Y * a.y + Z * a.z; } V from(V a) const { return {dot(a, X), dot(a, Y), dot(a, Z)}; } V ptTo(V a) const { return p + to(a); } V ptFrom(V a) const { return from(a - p); } };
static Frame frameOf(const Boat &b) {
    float ch = cosf(b.heel), sh = sinf(b.heel), cp = cosf(b.pitch), sp = sinf(b.pitch), cy = cosf(b.yaw), sy = sinf(b.yaw); Frame f; f.p = b.p;
    auto R = [&](V a) { a = {a.x, a.y * ch - a.z * sh, a.y * sh + a.z * ch}; a = {a.x * cp - a.y * sp, a.x * sp + a.y * cp, a.z}; return V{a.x * cy - a.z * sy, a.y, a.x * sy + a.z * cy}; };
    f.X = R({1, 0, 0}); f.Y = R({0, 1, 0}); f.Z = R({0, 0, 1}); return f;
}
static float lightThrough(const Frame &F, V p) {        // sun reaching p; sails let some through
    V o = F.ptFrom(p), d = F.from(SUN); float T = 1; for (int k = 0; k < 4; k++) { Hit h; if (!traceBoat(o, d, 60, h)) return T; int m = tri[h.i].m; if (m != 3 && m != 4) return 0; T *= .28f; o = o + d * (h.t + .01f); } return T;
}
static V waterFar(V d) { return mix(V{.012f, .03f, .036f}, sky({d.x, fabsf(d.y), d.z}, 5), .30f); }   // cheap sea colour for bounced light
struct Ao { float a, b; };                              // open sky seen from each side of a corner
static vector<Ao> ao; static vector<V> irr; const int IW = 64, IH = 32;
static void bakeAmbient() {
    ao.resize(tri.size() * 3);
    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < tri.size(); i++) { const Tri &t = tri[i]; V g = norm(cross(t.e1, t.e2)), c = t.a + (t.e1 + t.e2) * (1 / 3.f);
        if (i && tri[i - 1].m == 5 && t.m == 5) { for (int k = 0; k < 3; k++) ao[i * 3 + k] = {.8f, .8f}; continue; }      // wires
        for (int k = 0; k < 3; k++) { V p = mix(k == 0 ? t.a : k == 1 ? t.a + t.e1 : t.a + t.e2, c, .12f), n = t.n[k]; if (dot(n, g) < 0) n = n * -1; V hsh = p * 997.f; Rng r{hash3((int)hsh.x, (int)hsh.y, (int)hsh.z)}; r(); float o[2];
            for (int s = 0; s < 2; s++) { V nn = s ? n * -1 : n; const int K = 28; int f = 0; for (int q = 0; q < K; q++) { float a = 2 * PI * r(), z = 2 * r() - 1, w = sqrtf(1 - z * z); Hit h; f += !traceBoat(p + nn * .015f, norm(nn + V{w * cosf(a), w * sinf(a), z} * .99f), 6, h, true); } o[s] = (float)f / K; }
            ao[i * 3 + k] = {o[0], o[1]}; } }
    irr.resize(IW * IH);
    #pragma omp parallel for
    for (int j = 0; j < IH; j++) for (int i = 0; i < IW; i++) { float el = ((j + .5f) / IH - .5f) * PI, az = (i + .5f) / IW * 2 * PI; V n = {cosf(el) * cosf(az), sinf(el), cosf(el) * sinf(az)}, c = {}; Rng r{hash3(i, j, 5)}; r(); const int K = 3000;
        for (int k = 0; k < K; k++) { float a = 2 * PI * r(), z = 2 * r() - 1, w = sqrtf(1 - z * z); V d = norm(n + V{w * cosf(a), w * sinf(a), z} * .999f); c += d.y > 0 ? sky(d, 6) : waterFar(d); } irr[j * IW + i] = c * (1.f / K); }
}
static V ambient(V n) { float u = atan2f(n.z, n.x) / (2 * PI) * IW - .5f + IW, v = (asinf(max(-1.f, min(1.f, n.y))) / PI + .5f) * IH - .5f; int i = floorf(u), j = max(0, min(IH - 2, (int)floorf(v))); float f = u - i, g = clamp01(v - j); auto at = [&](int a, int b) { return irr[b * IW + a % IW]; }; return mix(mix(at(i, j), at(i + 1, j), f), mix(at(i, j + 1), at(i + 1, j + 1), f), g); }
static float ggx(float nh, float a2) { float q = nh * nh * (a2 - 1) + 1; return a2 / (PI * q * q); }
static V shadeBoat(const Frame &F, V o, V d, const Hit &h, Rng &r, float time) {
    const Tri &t = tri[h.i]; V P = F.ptTo(o + d * h.t), lp = o + d * h.t, wd = F.to(d);
    V n = norm(t.n[0] * (1 - h.u - h.v) + t.n[1] * h.u + t.n[2] * h.v), gn = norm(cross(t.e1, t.e2)); if (dot(gn, d) > 0) gn = gn * -1; if (dot(n, gn) < 0) n = n * -1;
    V alb = {.8f, .8f, .8f}; float rough = .5f, f0 = .04f, trans = 0; bool metal = false;
    switch (t.m) {
    case 0: alb = {.76f, .77f, .78f}; rough = .12f; if (lp.y < .30f) alb = {.42f, .02f, .02f}; else if (lp.y < .37f) alb = {.02f, .02f, .03f};
        if (lp.y > .52f && lp.y < .52f + .20f * sstep(-6.5f, 4, lp.x) && lp.x < 5.6f) alb = {.62f, .035f, .02f}; break;
    case 1: { alb = {.46f, .48f, .49f}; rough = .6f; float cz = fabsf(lp.z); if (lp.x < -1.95f && cz < 1.1f) { alb = {.33f, .24f, .16f}; if (fmodf(cz, .06f) < .006f) alb = {.03f, .03f, .03f}; }
        if (lp.x > -1.6f && lp.x < 2.6f && fabsf(n.z) > .45f && n.y > .1f) { alb = {.015f, .017f, .02f}; rough = .08f; } break; }
    case 2: alb = {.018f, .018f, .02f}; rough = .22f; break;
    case 3: case 4: { alb = {.74f, .72f, .67f}; rough = .45f; trans = .42f; float pan = fmodf(lp.y + .12f * (1 - lp.x) + 100, 1.55f);
        if (pan < .035f) { alb = alb * .72f; trans *= .55f; } if (t.m == 3 && fmodf(lp.y, 4.1f) < .07f && lp.x < .55f) { alb = alb * .4f; trans *= .3f; }     // seams and battens
        float w = .035f * sinf(lp.x * 3.1f + lp.y * 1.3f + 9 * vnoise(lp * .8f, 256, 3)) + .03f * (vnoise(lp * 3.f + V{0, time * 2, 0}, 256, 9) - .5f); n = norm(n + V{w, w * .6f, 0}); break; }
    case 5: alb = {.6f, .6f, .6f}; rough = .25f; metal = true; break;
    case 6: alb = {.52f, .03f, .02f}; rough = .6f; break; case 7: alb = {.02f, .025f, .04f}; rough = .55f; break; case 8: alb = {.48f, .27f, .18f}; rough = .5f; break;
    case 9: alb = {.62f, .62f, .60f}; rough = .7f; break; case 10: alb = {.68f, .42f, .03f}; rough = .6f; break; case 11: alb = {.05f, .055f, .06f}; rough = .3f; break;
    }
    if (t.m >= 6 && t.m <= 10) { V q = lp * 11.f; n = norm(n + V{vnoise(q, 256, 1) - .5f, vnoise(q, 256, 2) - .5f, vnoise(q, 256, 3) - .5f} * .55f); }
    V N = F.to(n), GN = F.to(gn), out = {}; float nl = dot(N, SUN), gl = dot(GN, SUN); V off = GN * .012f;
    float vis = lightThrough(F, P + (gl > 0 ? off : off * -1)); V E = sunCol * vis;
    if (gl > 0 && nl > 0) { V H = norm(SUN - wd); float a2 = rough * rough * rough * rough, fr = f0 + (1 - f0) * powf(1 - max(0.f, dot(H, SUN)), 5); if (metal) fr = .6f; if (!metal) out += alb * E * (nl / PI); out += E * (nl * fr * min(ggx(max(0.f, dot(N, H)), a2), 60.f) * .25f / max(.15f, nl)); }
    else if (trans > 0 && gl < 0) out += alb * V{1, .93f, .80f} * E * (trans * -nl / PI * 1.5f);
    float o1 = 0, o2 = 0, w3[3] = {1 - h.u - h.v, h.u, h.v}; for (int k = 0; k < 3; k++) { o1 += ao[h.i * 3 + k].a * w3[k]; o2 += ao[h.i * 3 + k].b * w3[k]; }
    if (dot(cross(t.e1, t.e2), d) > 0) swap(o1, o2);      // seen from the back
    V bounce = sunCol * .03f + skyUp * .22f, amb = mix(bounce, ambient(N), o1); if (trans > 0) amb += mix(bounce, ambient(N * -1), o2) * trans;
    if (!metal) out += alb * amb;
    V R = wd - N * (2 * dot(wd, N)); float fr = (metal ? .6f : f0) + (1 - (metal ? .6f : f0)) * powf(clamp01(1 + dot(wd, N)), 5) * (1 - rough); 
    if (rough < .35f) { Hit q; V c; if (traceBoat(F.ptFrom(P + off), F.from(R), 25, q)) c = skyUp * .25f; else c = R.y > 0 ? sky(R, 2 + rough * 10) : waterFar(R); out += c * fr; }
    return out;
}

// ------------------------------------------------------------------ water shading
static float wakeFoam(float x, float z, float bx, V p) {
    float q = x - bx, az = fabsf(z), f = 0; if (q > 9 || q < -150 || az > 30) return 0; float wob = (vnoise({p.x * .55f, p.z * .55f, 0}, 4096, 21) - .5f) * 1.6f;
    if (q < -5.5f) { float d = -5.5f - q, w = 1.5f + .10f * d; f = max(f, expf(-powf((az + wob * .5f) / w, 4)) * (.92f * expf(-d / 26) + .10f * expf(-d / 80))); }
    if (q < 7 && q > -9) { float d = az - halfBeam(q) - wob * .25f; f = max(f, clamp01((.45f + .8f * bowPush) * expf(-max(0.f, d) / (.25f + .10f * (7 - q))) * sstep(7.4f, 5, q))); }
    float arm = az - 1.1f - (6 - q) * .27f - wob * .8f; if (q < 5) f = max(f, (.40f + .3f * bowPush) * expf(-powf(arm / (.5f + .035f * (6 - q)), 2)) * expf((q - 5) / 17));
    return f;
}
static float specA;                                    // pixel angle
static V shadeWater(const Frame &F, V o, V d, float t, Rng &r, float time) {
    V p = o + d * t; float off[3]; hmap(p.x, p.z, off); float x0 = p.x + off[1], z0 = p.z + off[2]; float fp = t * specA * .8f / sqrtf(max(.02f, -d.y)); float jl = r();
    auto lod = [&](const Cascade &c) { return max(0, (int)floorf(log2f(max(1e-6f, fp / (c.L / c.N))) + jl)); }; float s0[4], s1[4], s2[4]; int l0 = lod(c0), l1 = lod(c1), l2 = lod(c2);
    auto smp = [&](const Cascade &c, int l, float *s) { c.slo.at(x0 / c.L + .5f / c.N, z0 / c.L + .5f / c.N, l, s); }; smp(c0, l0, s0); smp(c1, l1, s1); smp(c2, l2, s2);
    auto lo = [](const Cascade &c, int l) { return c.lost[min(l, (int)c.lost.size() - 1)]; }; float var = lo(c0, l0) + lo(c1, l1) + lo(c2, l2) + .0012f;
    float gust = .65f + .75f * vnoise({p.x / 38, p.z / 60, 0}, 4096, 33);     // darker and lighter patches of ripples
    float wk = fabsf(p.z) < 32 ? wakeFoam(p.x, p.z, boatX, {x0, 0, z0}) : 0; float calm = 1 - .5f * sstep(.05f, .5f, wk) * (p.x < boatX - 8);
    float sx = (s0[0] + s1[0]) / max(.45f, 1 + CHOP * (s0[2] + s1[2])) + s2[0] * gust * calm, sz = (s0[1] + s1[1]) / max(.45f, 1 + CHOP * (s0[3] + s1[3])) + s2[1] * gust * calm;
    if (fabsf(p.z) < 14 && fabsf(p.x - boatX) < 92) { float e = .12f; sx += (wakeH(p.x + e, p.z, boatX) - wakeH(p.x - e, p.z, boatX)) / (2 * e); sz += (wakeH(p.x, p.z + e, boatX) - wakeH(p.x, p.z - e, boatX)) / (2 * e); }
    V n = norm({-sx, 1, -sz}); float nv = -dot(n, d); if (nv < .04f) { n = norm(n + d * -(.04f - nv)); nv = .04f; }
    float a2 = min(.35f, 2 * var), rough = sqrtf(a2); float F0 = .02f, fr = F0 + (1 - F0) * powf(1 - nv, 5) / (1 + 5 * rough * (1 - nv));
    V R = d - n * (2 * dot(d, n)); V refl; float up = R.y;
    if (R.y < .02f) { R.y = .02f + .3f * fabsf(R.y - .02f); R = norm(R); } refl = sky(R, 1 + rough * 9); if (up < 0) refl = mix(refl, V{.02f, .045f, .05f}, sstep(0, -.3f, up) * .7f);
    float dx = p.x - boatX; bool near = fabsf(p.z) < 45 && fabsf(dx) < 45; float shadow = 1; V P = {p.x, p.y + .02f, p.z};
    if (near) { Hit h; V ro = F.ptFrom(P), rd = F.from(R); if (traceBoat(ro, rd, 60, h)) { refl = shadeBoat(F, ro, rd, h, r, time); } }
    if (fabsf(p.z) < 90 && fabsf(dx) < 110) shadow = lightThrough(F, P);
    { float s = 0; for (int i = 1; i <= 7; i++) { float q = i * i * .9f; V w = p + SUN * q; float hh[3]; hmap(w.x, w.z, hh); s = max(s, (hh[0] - w.y) / (q * .035f + .1f)); } shadow *= 1 - sstep(-.2f, 1, s) * (t < 1400 ? 1 : 0); }
    V H = norm(SUN - d); float nh = max(0.f, dot(n, H)), vh = max(0.f, dot(SUN, H)), fs = F0 + (1 - F0) * powf(1 - vh, 5), al2 = max(a2, .0022f); float nl = max(0.f, dot(n, SUN));
    float gv = 1 / (nl * sqrtf(al2 + (1 - al2) * nv * nv) + nv * sqrtf(al2 + (1 - al2) * nl * nl) + 1e-4f); V glint = sunCol * (min(fs * ggx(nh, al2) * gv * .5f * nl, 45.f) * shadow);
    // light that entered the water and came back out: strongest through thin sunlit crests
    float hgt = p.y, crest = clamp01((hgt + .5f) / 2.6f), thru = powf(max(0.f, dot(d, V{SUN.x, -.05f, SUN.z}) * .5f + .5f), 4) * powf(clamp01(.62f - .5f * dot(SUN, n)), 2);
    V deep = V{.005f, .030f, .042f} * (skyUp * 3.0f + sunCol * (.10f * shadow)), sss = V{.010f, .085f, .070f} * sunCol * ((.9f * crest * crest * thru + .05f * crest * nl) * (.25f + .75f * shadow));
    V col = (deep + sss) * (1 - fr) + refl * fr + glint;
    float fo[1]; int lf = max(0, (int)floorf(log2f(max(1e-6f, fp / (BL / BN))) + jl)); FOAM.at(x0 / BL + TS, z0 / BL + TS, lf, fo); float cov = clamp01(max(fo[0], wk) + .25f * min(fo[0], wk));
    if (cov > .01f) {
        float a[2], b[2]; int lp = max(0, (int)floorf(log2f(max(1e-6f, fp / (7.3f / 1024))) + jl)); PAT.at(x0 / 7.3f, z0 / 7.3f, lp, a); PAT.at(x0 / 2.1f + .3f, z0 / 2.1f, lp + 1, b);
        float pat = a[0] * .62f + b[0] * .38f, sf = .16f + .02f * lp, w = sstep(1 - cov - sf, 1 - cov + sf * 1.4f, pat) * min(1.f, cov * 2.4f); float bub = a[1] * .5f + b[1] * .5f;
        V fn = norm(n + V{0, .5f, 0}); V lit = sunCol * (max(0.f, dot(fn, SUN)) * .5f * shadow / PI + .035f * shadow) + skyUp * .85f; V fc = V{.80f, .82f, .83f} * lit * (.62f + .5f * bub);
        V aer = V{.03f, .12f, .12f} * (skyUp * 1.6f + sunCol * (.09f * shadow)); col = mix(col, col * .5f + aer, sstep(.12f, .8f, cov) * .75f); col = mix(col, fc, w * .93f);
    }
    return col;
}
static V fogged(V c, V d, float t) { V dh = norm({d.x, .012f, d.z}); float f = 1 - expf(-powf(t / 5200, 1.1f)); return mix(c, sky(dh, 3), f); }

// ------------------------------------------------------------------ spray
struct Drop { V p, v, q; float life, age, size, a; }; static vector<Drop> drops; static float emitAcc = 0;
const V WINDV = {cosf(WIND_A) * 9.5f, .3f, sinf(WIND_A) * 9.5f};
static void stepSpray(const Frame &F, float dt, float push, float speed, Rng &r) {
    for (size_t i = 0; i < drops.size();) { Drop &d = drops[i]; d.age += dt; d.q = d.p; float k = d.a < .2f ? 2.6f : clamp01(.012f / d.size) * 1.1f + .25f; V rel = WINDV - d.v; d.v += rel * min(1.f, k * dt); d.v.y -= G * dt * (d.a < .2f ? .22f : 1.f); d.p += d.v * dt;
        if (d.a < .2f) d.size += .55f * dt; if (d.age > d.life || d.p.y < height(d.p.x, d.p.z) - .1f) { d = drops.back(); drops.pop_back(); } else i++; }
    float rate = 900 + 190000 * push * push; emitAcc += rate * dt; int n = emitAcc; emitAcc -= n;
    for (int i = 0; i < n; i++) { float u = r(), x = 6.6f - 3.4f * u * u, side = r() < .5f ? -1 : 1; V lp = {x, 0, side * (halfBeam(x) + .06f)}; V w = F.ptTo(lp); float h = height(w.x, w.z); w.y = h + .06f; 
        float e = powf(r(), 1.7f), pw = 2.0f + 6.2f * push; V v = {speed * (.55f + .3f * r()) + (r() - .5f) * 1.6f, pw * (.30f + .75f * e) * (1 - .5f * u), side * pw * (.28f + .55f * r()) * (.5f + .8f * u)};
        Drop d; d.p = w + v * (r() * dt); d.v = v; d.q = d.p - v * (.5f / FPS); d.age = 0; if (r() < .13f) { d.a = .035f + .05f * r(); d.size = .10f + .22f * r(); d.life = .7f + 1.3f * r(); d.v = v * .8f; } else { d.a = .85f; d.size = .004f + .013f * powf(r(), 3); d.life = 3; } drops.push_back(d); }
    // spindrift torn from breaking crests around the boat
    for (int i = 0; i < 1500; i++) { float x = F.p.x + (r() - .5f) * 150, z = (r() - .5f) * 150, o[3]; hmap(x, z, o); float f[1]; FOAM.at((x + o[1]) / BL + TS, (z + o[2]) / BL + TS, 1, f); if (f[0] < .45f || o[0] < .5f) continue;
        Drop d; d.p = {x, o[0] + .05f, z}; d.v = WINDV * (.45f + .4f * r()) + V{0, .6f + 1.6f * r(), 0}; d.q = d.p; d.age = 0; if (r() < .35f) { d.a = .02f + .04f * r(); d.size = .15f + .3f * r(); d.life = .6f + r(); } else { d.a = .8f; d.size = .004f + .006f * r(); d.life = 1.5f; } drops.push_back(d); }
}

// ------------------------------------------------------------------ cameras
const float SPEED = 6.4f; const float SHOT_LEN[7] = {9, 8, 7, 8, 9, 9, 10};
struct Cam { V p, X, Y, Z; float f; };
static float wob(float t, int s) { return sinf(t * 1.7f + s * 2.1f) * .5f + sinf(t * 2.9f + s * 1.3f) * .3f + sinf(t * 5.3f + s * 4.7f) * .13f + sinf(t * 9.1f + s) * .05f; }
static Cam camera(int shot, float s, float X, const Frame &F) {     // s: seconds into the shot, X: boat position
    float u = s / SHOT_LEN[shot], e = u * u * (3 - 2 * u); V p, q; float fov = 45, shake = .004f, roll = 0; auto rel = [&](V a) { return V{a.x + X, a.y, a.z}; };
    switch (shot) {
    case 0: e = 1 - powf(1 - u, 2.2f); p = rel(mix(V{-120, 2.6f, -46}, V{-19, 3.0f, -11.5f}, e)); q = rel({2, mix(7.f, 5.2f, e), 0}); fov = 52; shake = .006f; roll = .05f * sinf(u * 3); break;
    case 1: p = rel(mix(V{19, 1.9f, 8.5f}, V{12, 1.7f, 10.5f}, e)); q = rel({1.5f, 4.0f, 0}); fov = 58; shake = .009f; break;
    case 2: p = rel(mix(V{13.5f, 2.2f, -7.5f}, V{10.5f, 1.9f, -10.f}, e)); q = rel(mix(V{4.6f, 2.0f, 0}, V{3.2f, 2.4f, 0}, e)); fov = 46; shake = .009f; break;
    case 3: p = rel(mix(V{-30, 30, -9}, V{2, 40, -13}, e)); q = rel(mix(V{-6, 0, 0}, V{-3, 0, 2}, e)); fov = 46; shake = .002f; break;
    case 4: p = rel(mix(V{-104, 4.6f, -62}, V{-92, 4.6f, -74}, u)); q = rel({0, 6.6f, 0}); fov = 14.5f; shake = .0016f; break;
    case 5: { p = F.ptTo({1.25f, 2.55f, -1.45f}); V l = F.ptTo({8, 1.35f, .1f}); q = l; fov = 78; shake = .004f; break; }
    default: e = u * u * (2 - u) ; p = rel(mix(V{-20, 2.8f, -13}, V{-88, 24, -46}, e)); q = rel(mix(V{1, 5.5f, 0}, V{14, 8, 6}, e)); fov = 48; shake = .004f;
    }
    float h[3]; if (shot != 5) { float m = -9; for (int i = 0; i < 5; i++) { hmap(p.x + (i - 2) * .7f, p.z + ((i * 2) % 5 - 2) * .7f, h); m = max(m, h[0]); } float c = m + (shot == 4 ? 1.2f : .75f); float k = p.y - c; if (k < 1.5f) p.y = c + 1.5f * expf((k - 1.5f) / 1.5f); }
    Cam c; c.p = p; V d = norm(q - p), up = {0, 1, 0}; if (shot == 5) up = norm(mix(F.Y, up, .35f)); V R = norm(cross(d, up)), U = cross(R, d); d = norm(d + R * (wob(s, 1) * shake) + U * (wob(s, 2) * shake)); up = norm(up + R * (roll + wob(s, 3) * shake * .7f));
    c.Z = d; c.X = norm(cross(d, up)); c.Y = cross(c.X, d); c.f = .5f / tanf(fov * PI / 360); return c;
}

// ------------------------------------------------------------------ film
static float curve(float x) { x = max(0.f, x); return clamp01((x * (2.51f * x + .03f)) / (x * (2.43f * x + .59f) + .14f)); }
static V tone(V c) {                                    // filmic curve on slightly crossed channels, so highlights go to white
    V a = {.86f * c.x + .10f * c.y + .04f * c.z, .06f * c.x + .88f * c.y + .06f * c.z, .04f * c.x + .11f * c.y + .85f * c.z}; a = {curve(a.x), curve(a.y), curve(a.z)};
    a = {1.13f * a.x - .10f * a.y - .03f * a.z, -.05f * a.x + 1.11f * a.y - .06f * a.z, -.03f * a.x - .10f * a.y + 1.13f * a.z}; auto g = [](float x) { x = clamp01(x); return x < .0031308f ? 12.92f * x : 1.055f * powf(x, 1 / 2.4f) - .055f; }; return {g(a.x), g(a.y), g(a.z)};
}
static void blur(vector<V> &a, int w, int h, float s) {
    int r = ceilf(s * 2.5f); vector<float> k(r + 1); float t = 0; for (int i = 0; i <= r; i++) { k[i] = expf(-i * i / (2 * s * s)); t += k[i] * (i ? 2 : 1); } for (auto &x : k) x /= t; vector<V> b(a.size());
    #pragma omp parallel for
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { V c = {}; for (int i = -r; i <= r; i++) c += a[y * w + min(w - 1, max(0, x + i))] * k[abs(i)]; b[y * w + x] = c; }
    #pragma omp parallel for
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { V c = {}; for (int i = -r; i <= r; i++) c += b[min(h - 1, max(0, y + i)) * w + x] * k[abs(i)]; a[y * w + x] = c; }
}
int main(int argc, char **argv) {
    if (argc >= 3 && string(argv[1]) == "sky") { bakeSky(argv[2]); return 0; }
    if (argc < 10) { fprintf(stderr, "usage: ocean sky OUT | ocean shot N FIRST LAST W H SPP SKY BOAT\n"); return 1; }
    int shot = atoi(argv[2]), f0 = atoi(argv[3]), f1 = atoi(argv[4]), W = atoi(argv[5]), Hh = atoi(argv[6]), spp = atoi(argv[7]); loadSky(argv[8]); loadBoat(argv[9]); bakeAmbient();
    bakeWake(); c0.init(512, 512, 0, .42f, 1, false); c1.init(256, 512 / 7.f, .42f, 5.5f, 2, false); c2.init(256, 512 / 61.f, 5.5f, 85, 3, true); FOAM.init(BN, BN, 1); PAT.init(1024, 1024, 2);
    #pragma omp parallel for
    for (int y = 0; y < 1024; y++) for (int x = 0; x < 1024; x++) { V p = {x / 1024.f, y / 1024.f, 0}; auto fb = [&](int q, uint32_t s) { float f = 0, a = .5f; for (int o = 0; o < 5; o++, q *= 2, a *= .5f) f += a * vnoise({p.x * q, p.y * q, .5f}, q, s + o); return f; };
        float wx = fb(6, 50) * .10f, wy = fb(6, 60) * .10f; float w1 = worley({(p.x + wx) * 14, (p.y + wy) * 14, .5f}, 14, 3), w2 = worley({(p.x + wy) * 37, (p.y + wx) * 37, .5f}, 37, 4); float *q = &PAT.m[0][(y * 1024 + x) * 2];
        q[0] = clamp01(.50f * w1 + .22f * w2 + .75f * fb(5, 70) - .20f); q[1] = clamp01(.35f + .8f * (fb(48, 80) - .3f) + .3f * w2); }
    PAT.mips();
    const float dt = 1 / FPS, T0 = 100 + shot * 47.f; Rng rs{(uint32_t)(977 + shot * 131)}; Boat b = {{0, 0, 0}, .33f, 0, 0}, pb = b; float vh = 0, vp = 0, vr = 0, prevSub = 0, push = .2f; const int WARM = getenv("WARM") ? atoi(getenv("WARM")) : 96; const bool SIM = getenv("SIM"); const int STEP = getenv("STEP") ? atoi(getenv("STEP")) : 1;
    vector<V> img(W * Hh); vector<float> dep(W * Hh); vector<uint8_t> out(W * Hh * 3); 
    for (int fr = min(0, f0) - WARM; fr <= f1; fr++) {
        double w0 = omp_get_wtime(); float t = T0 + fr * dt, s = fr * dt; c0.update(t); c1.update(t); bakeOcean(dt); pb = b; float X = SPEED * t; boatX = X;
        // the hull follows the water under it like a damped spring
        auto H = [&](float x, float z) { float o[3]; hmap(X + x, z, o); return o[0]; }; float hb = (H(5.5f, 0) + H(4, 0)) / 2, hs = (H(-5.5f, 0) + H(-3.5f, 0)) / 2, hm = (H(0, 0) + H(1.5f, 0) + H(-1.5f, 0)) / 3, hl = (H(0, 2) + H(-3, 2)) / 2, hw = (H(0, -2) + H(-3, -2)) / 2;
        float ty = (hb + hs + hm) / 3 - .24f, tp = atan2f(hb - hs, 9.2f) * .95f + .02f, tr = .33f - atan2f(hl - hw, 4) * .35f + .05f * sinf(t * .6f); 
        for (int k = 0; k < 4; k++) { float q = dt / 4; vh += ((ty - b.p.y) * 9 - vh * 3.4f) * q; b.p.y += vh * q; vp += ((tp - b.pitch) * 11 - vp * 3.0f) * q; b.pitch += vp * q; vr += ((tr - b.heel) * 3.2f - vr * 2.0f) * q; b.heel += vr * q; } b.p.x = X; b.yaw = .035f * sinf(t * .8f) + .02f * sinf(t * 1.9f);
        Frame F = frameOf(b); V bow = F.ptTo({6, .15f, 0}); float sub = H(6, 0) - bow.y, rate = clamp01((sub - prevSub) / dt * .28f + sub * .35f); prevSub = sub; push = mix(push, rate, rate > push ? .55f : .10f); bowPush = push; hullNow = b; bakeWake(); stepSpray(F, dt, push, SPEED, rs);
        if (fr < f0 || (fr - f0) % STEP) continue;
        if (SIM) { double f = 0; for (float x : FOAM.m[0]) f += x > .5f; fprintf(stderr, "%d %.3f foam %.4f pitch %.2f y %.2f sub %.2f Hmax %.1f\n", fr, push, f / (BN * BN), b.pitch, b.p.y, sub, Hmax); continue; }
        double w1 = omp_get_wtime(); c2.update(t); Cam ca = camera(shot, s - dt * .25f, X - SPEED * dt * .25f, frameOf({pb.p + (b.p - pb.p) * .75f, mix(pb.heel, b.heel, .75f), mix(pb.pitch, b.pitch, .75f), mix(pb.yaw, b.yaw, .75f)})), cb = camera(shot, s, X, F);
        specA = 1 / (cb.f * W);
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < Hh; y++) for (int x = 0; x < W; x++) {
            Rng r{hash3(x + 1, y + 1, fr + 7000 * shot + 999)}; r(); r(); V sum = {}; float dmin = 1e9, wsum = 0;
            for (int k = 0; k < spp; k++) {
                float jt = (k + r()) / spp, a = ((k & 1) + r()) * .5f, bb = ((k >> 1 & 1) + r()) * .5f; if (spp != 4) a = r(), bb = r();
                Cam c = cb; c.p = mix(ca.p, cb.p, jt); c.Z = mix(ca.Z, cb.Z, jt); c.X = mix(ca.X, cb.X, jt); c.Y = mix(ca.Y, cb.Y, jt);    // half-frame shutter
                Boat m = b; float q = .75f + .25f * jt; m.p = mix(pb.p, b.p, .5f + .5f * jt); m.p.x = X - SPEED * dt * .25f * (1 - jt); m.heel = mix(pb.heel, b.heel, q); m.pitch = mix(pb.pitch, b.pitch, q); m.yaw = mix(pb.yaw, b.yaw, q); m.p.y = mix(pb.p.y, b.p.y, q); Frame M = frameOf(m);
                float sx = (x + a) / W - .5f, sy = (Hh * .5f - (y + bb)) / W; V d = norm(c.Z * c.f + c.X * sx + c.Y * sy); Hit h; V o = M.ptFrom(c.p), ld = M.from(d); bool hit = traceBoat(o, ld, 1e6f, h); float tb = hit ? h.t : 1e9f; float tw = traceWater(c.p, d, min(tb, 60000.f)); V col; float dd;
                if (tw < tb) { col = fogged(shadeWater(M, c.p, d, tw, r, t), d, tw); dd = tw; } else if (hit) { col = fogged(shadeBoat(M, o, ld, h, r, t), d, tb); dd = tb; }
                else { col = sky(d.y < 0 ? V{d.x, 0, d.z} : d); dd = 1e9; float cs = dot(d, SUN); col += sunCol * (sstep(.999955f, .99998f, cs) * 220 + .55f * powf(max(0.f, cs), 2500) + .10f * powf(max(0.f, cs), 260)); }
                float w = 1 / (1 + .10f * max(col.x, max(col.y, col.z))); sum += col * w; wsum += w; dmin = min(dmin, dd);
            }
            img[y * W + x] = sum * (1 / wsum); dep[y * W + x] = dmin;
        }
        double w2 = omp_get_wtime();
        // droplets and mist
        vector<float> lit(drops.size(), 1.f);
        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t i = 0; i < drops.size(); i++) if (len(drops[i].p - F.p) < 40) lit[i] = lightThrough(F, drops[i].p);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int band = 0; band < 16; band++) for (size_t di = 0; di < drops.size(); di++) { const int Y0 = Hh * band / 16, Y1 = Hh * (band + 1) / 16; const Drop &d = drops[di];
            V q = d.p - cb.p; float z = dot(q, cb.Z); if (z < .5f) continue; float sc = cb.f * W / z, px = W * .5f + dot(q, cb.X) * sc, py = Hh * .5f - dot(q, cb.Y) * sc; if (px < -150 || py < Y0 - 150 || px > W + 150 || py > Y1 + 150) continue;
            bool mist = d.a < .2f; V rv = d.v - (cb.p - ca.p) * (4 / dt); float vx = (dot(rv, cb.X)) * sc * dt * .25f, vy = -dot(rv, cb.Y) * sc * dt * .25f; float R = d.size * sc, al = d.a; if (mist) al *= (shot == 3 ? .12f : .36f) * sstep(.6f, 4, z) * sstep(0, .15f, d.age / d.life) * (1 - d.age / d.life); if (R < .75f) { al *= min(1.f, powf(R / .75f, 1.6f)); R = .75f; } if (mist) R = min(R, 90.f);
            V dv = norm(q); float mu = dot(dv, SUN), g = .72f, ph = (1 - g * g) / powf(1 + g * g - 2 * g * mu, 1.5f); V col = skyUp * .9f + sunCol * ((.055f * min(ph, 6.f) + .03f) * lit[di]); float L = min(60.f, sqrtf(vx * vx + vy * vy)); int n = mist ? 1 : max(1, (int)(L / (R * 1.2f))); if (!mist) al /= powf(n, .75f);
            for (int k = 0; k < n; k++) { float u = n > 1 ? (float)k / (n - 1) - 1 : 0, cx = px + vx * u, cy = py + vy * u; int rr = ceilf(R * (mist ? 1.6f : 1.2f)); for (int yy = max(Y0, (int)(cy - rr)); yy <= min(Y1 - 1, (int)(cy + rr)); yy++) for (int xx = max(0, (int)(cx - rr)); xx <= min(W - 1, (int)(cx + rr)); xx++) {
                size_t i = yy * W + xx; float dz = dep[i] - z; if (dz < 0) continue; float e = ((xx + .5f - cx) * (xx + .5f - cx) + (yy + .5f - cy) * (yy + .5f - cy)) / (R * R), w = al * expf(-e * (mist ? 2.0f : 1.6f)); if (mist) w *= min(1.f, dz / .7f) * (.55f + .9f * vnoise({xx * .045f + d.life * 91, yy * .045f + d.size * 77, d.age * 2}, 4096, 6)); img[i] = mix(img[i], col, min(w, .95f)); } }
        }
        // lens: glow, vignette, grain
        int bw = W / 4, bh = Hh / 4; vector<V> gl(bw * bh); 
        #pragma omp parallel for
        for (int y = 0; y < bh; y++) for (int x = 0; x < bw; x++) { V c = {}; for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) c += img[(y * 4 + j) * W + x * 4 + i]; c = c * (1 / 16.f); float m = max(c.x, max(c.y, c.z)); gl[y * bw + x] = c * (min(m, 30.f) / (m + 1e-6f)); }
        vector<V> g2 = gl; blur(gl, bw, bh, W / 640.f); blur(g2, bw, bh, W / 90.f); float fade = shot == 0 ? sstep(-.05f, .9f, s) : shot == 6 ? sstep(SHOT_LEN[6], SHOT_LEN[6] - 1.8f, s) : 1; const float EXPO = getenv("EXPO") ? atof(getenv("EXPO")) : .50f; const float SE[7] = {.88f, 1.05f, 1.15f, 1.6f, .52f, .95f, .85f};
        #pragma omp parallel for
        for (int y = 0; y < Hh; y++) for (int x = 0; x < W; x++) {
            float u = (x + .5f) / 4 - .5f, v = (y + .5f) / 4 - .5f; int i = min(bw - 2, max(0, (int)floorf(u))), j = min(bh - 2, max(0, (int)floorf(v))); float fu = clamp01(u - i), fv = clamp01(v - j); auto S = [&](vector<V> &a) { return mix(mix(a[j * bw + i], a[j * bw + i + 1], fu), mix(a[(j + 1) * bw + i], a[(j + 1) * bw + i + 1], fu), fv); };
            V c = img[y * W + x] * .90f + S(gl) * .055f + S(g2) * .045f; float dx = (x - W * .5f) / W, dy = (y - Hh * .5f) / W; c = c * (EXPO * SE[shot] * fade * (1 - .75f * (dx * dx + dy * dy))); c = tone(c); Rng r{hash3(x + 5, y + 9, fr * 3 + shot)}; r(); float gr = (r() + r() - 1) * .018f; uint8_t *o = &out[(y * W + x) * 3];
            o[0] = clamp01(c.x + gr) * 255 + .5f; o[1] = clamp01(c.y + gr) * 255 + .5f; o[2] = clamp01(c.z + gr) * 255 + .5f; }
        if (fwrite(out.data(), 1, out.size(), stdout) != out.size()) return 1; fflush(stdout); if (getenv("LOG")) fprintf(stderr, "%d %.3f | sea %.2f image %.2f film %.2f s, %zu drops\n", fr, push, w1 - w0, w2 - w1, omp_get_wtime() - w2, drops.size());
    }
}
