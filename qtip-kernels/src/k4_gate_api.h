#pragma once
#include "k2_vertical_api.h"

struct GateTransformTrace {
    float *scaled_input, *input_had, *output_had, *scaled_output;
};
struct GateTrace {
    GateTransformTrace gate, up;
};
int k4_gate_blocks(bool inspect);
void launch_k4_gate(VerticalArgs gate, VerticalArgs up, int blocks, const void *silu,
                    void *product, void *debug_silu, GateTrace trace);
