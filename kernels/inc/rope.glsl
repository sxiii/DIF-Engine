// RoPE helpers shared by the attention kernels (NeoX pairs (m, m + 32) on the first 64 dims).
// The angle table matches `reference::ops::rope_cache` bit for bit: theta_0 = pos, theta_{m+1} = theta_m · s
// in f32 (s = base^(-2/64) is computed on the host), then cos/sin of the f32 angle evaluated in f64 and
// rounded once to f32. GLSL sin/cos would lose ~1e-3 absolute at angles of 10^5 rad.

const double TWO_PI_HI = 6.283185307179586LF;
const double TWO_PI_LO = 2.4492935982947064e-16LF;

void sincos_f64(float th, out float s, out float c) {
    double x = double(th);
    double k = floor(x / TWO_PI_HI + 0.5LF);
    double r = (x - k * TWO_PI_HI) - k * TWO_PI_LO; // |r| <= pi (+ tiny)
    double r2 = r * r;
    double ts = r, ss = r, tc = 1.0LF, sc = 1.0LF;
    [[unroll]] for (int n = 1; n <= 14; n++) {
        ts *= -r2 / double((2 * n) * (2 * n + 1));
        tc *= -r2 / double((2 * n - 1) * (2 * n));
        ss += ts;
        sc += tc;
    }
    s = float(ss);
    c = float(sc);
}

shared float rope_c[32];
shared float rope_s[32];

// Fills rope_c / rope_s for position `pos`. Call from all threads (contains a barrier).
void rope_table(uint pos, float scale) {
    uint m = gl_LocalInvocationIndex;
    if (m < 32u) {
        float th = float(pos);
        for (uint i = 0u; i < m; i++) th *= scale;
        float s, c;
        sincos_f64(th, s, c);
        rope_c[m] = c;
        rope_s[m] = s;
    }
    barrier();
}

// Interleaved M-RoPE (TODO V6) for a cell at (t, y, x): pair m takes the angle of axis m % 3 (t, y, x: ggml's
// sections [11, 11, 10, 0] over 32 pairs), every axis running the same ladder p · s^m.
// With t = y = x this is rope_table bit for bit; matches `reference::ops::mrope_cache`.
void rope_table3(uvec3 pos, float scale) {
    uint m = gl_LocalInvocationIndex;
    if (m < 32u) {
        float th = float(pos[m % 3u]);
        for (uint i = 0u; i < m; i++) th *= scale;
        float s, c;
        sincos_f64(th, s, c);
        rope_c[m] = c;
        rope_s[m] = s;
    }
    barrier();
}
