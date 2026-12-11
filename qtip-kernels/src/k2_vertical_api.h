#pragma once
struct VerticalArgs {
    const void* x;
    const void* su;
    const float* ha;
    void* a;
    const void* trellis;
    const void* lut;
    float* work;
    float* raw_b;
    const float* hc;
    const float* sv;
    void* out;
    float scale;
    float inv_scale;
    float norm_a;
    float norm_c;
};
struct VerticalPlan {
    void (*launch)(VerticalArgs, int);
    int blocks;
    bool full;
};
VerticalPlan select_vertical(int m, int n, int ka, int kc, bool full);

int gate_up_blocks();
void launch_gate_up(VerticalArgs gate, VerticalArgs up, int blocks, const void* silu,
                    void* product, void* debug_silu);
