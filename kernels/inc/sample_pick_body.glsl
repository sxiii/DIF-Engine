// Sampler stage 2: merge the stage-1 candidates (<= 4096), then llama.cpp's chain on the sorted best 64:
// top_k -> top_p -> min_p -> temperature -> dist (min_keep 0, typical / xtc / dry / dynatemp off).
// Float ops follow llama-sampler.cpp: softmax in f32 (expf, f32 sum) for top_p; dist sums in f64 and picks
// the first i with running sum >= sum * rnd. rnd comes from the host (mt19937, uniform_real<double>).
// temp <= 0 keeps only the best candidate (= greedy). One workgroup of 1024 threads; the chain runs on lane 0.
#include "common.glsl"
#include "sample.glsl"
layout(local_size_x = 1024) in;
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64Buf { uint64_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer Params {
    float temp; int top_k; float top_p; float min_p;
    float repeat; float freq; float present; uint n_hist;
    double rnd;
    uint hist[64];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer Out {
    uint token; uint n; uint pad0; uint pad1;
    uint ids[64];
    float probs[64];
};
layout(push_constant, scalar) uniform P {
    U64Buf cand;
    Params prm;
    Out o;
    uint n_cand;
    uint pad;
} p;
void main() {
    uint lid = gl_LocalInvocationIndex;
#ifdef SAMPLE_SELECT
    uint64_t k[4];
    for (uint i = 0u; i < 4u; i++) {
        uint t = lid + 1024u * i;
        k[i] = t < p.n_cand ? p.cand.v[t] : 0ul;
    }
    sample_top64(lid, k);
#define skeys stop
#else
    for (uint t = lid; t < SAMPLE_SLICE; t += 1024u) skeys[t] = t < p.n_cand ? p.cand.v[t] : 0ul;
    barrier();
    sample_sort(lid);
#endif
    if (lid != 0u) return;

    float l[64];
    uint n = 0u;
    int tk = p.prm.top_k;
    uint kmax = (tk <= 0 || tk > 64) ? 64u : uint(tk);
    for (uint i = 0u; i < kmax; i++) {
        if (skeys[i] == 0ul) break;
        l[i] = sample_logit(skeys[i]);
        n = i + 1u;
    }
    // top_p
    float tp = p.prm.top_p;
    if (tp < 1.0) {
        precise float sum = 0.0;
        float e[64];
        for (uint i = 0u; i < n; i++) { e[i] = exp(l[i] - l[0]); sum += e[i]; }
        precise float cum = 0.0;
        for (uint i = 0u; i < n; i++) {
            cum += e[i] / sum;
            if (cum >= tp) { n = i + 1u; break; }
        }
    }
    // min_p
    float mp = p.prm.min_p;
    if (mp > 0.0) {
        float minl = l[0] + log(mp);
        uint i = 1u;
        for (; i < n; i++) if (l[i] < minl) break;
        n = i;
    }
    // temperature
    float temp = p.prm.temp;
    if (temp <= 0.0) {
        n = 1u;
    } else {
        for (uint i = 0u; i < n; i++) l[i] /= temp;
    }
    // dist
    uint sel = 0u;
    float pr[64];
    if (n == 1u) {
        pr[0] = 1.0;
    } else {
        double sum = 0.0lf;
        for (uint i = 0u; i < n; i++) { pr[i] = exp(l[i] - l[0]); sum += double(pr[i]); }
        double tgt = sum * p.prm.rnd;
        double run = 0.0lf;
        bool found = false;
        for (uint i = 0u; i < n; i++) {
            if (!found) {
                run += double(pr[i]);
                if (run >= tgt) { sel = i; found = true; }
            }
            pr[i] = float(double(pr[i]) / sum);
        }
        if (!found) sel = n - 1u;
    }
    for (uint i = 0u; i < n; i++) {
        p.o.ids[i] = sample_tok(skeys[i]);
        p.o.probs[i] = pr[i];
    }
    p.o.n = n;
    p.o.token = sample_tok(skeys[sel]);
}
