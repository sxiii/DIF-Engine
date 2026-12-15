// Keep the addition tree identical across step and window specializations.
// Scope precise to the reduction. Marking the accumulator in the caller can
// also disable contraction in the dot products that feed it, changing logits.
float ordered_sum(float a, float b) {
    precise float sum = a + b;
    return sum;
}

float ordered_sum(float a, float b, float c, float d) {
    precise float sum = a + b + c + d;
    return sum;
}
