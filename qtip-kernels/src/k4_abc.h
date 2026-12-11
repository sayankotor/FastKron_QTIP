#pragma once
#include "k2_vertical_api.h"

struct K4Trace {float *scaled_in,*had_in,*had_out,*scaled_out;};
struct K4Plan {const void* fn;int blocks;};
K4Plan k4_select(int m,int n,int ka,int kc,bool trace);
void k4_launch(K4Plan plan,VerticalArgs args,K4Trace trace);
