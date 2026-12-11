#include <torch/extension.h>


void decompress_matvec_16_9_2_1_5120_1_5120(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_3_1_5120_1_5120(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_4_1_5120_1_5120(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_2_1_27648_1_5120(
                                          torch::Tensor &compressed,
                                          torch::Tensor &codebook,
                                          torch::Tensor &x,
                                          torch::Tensor &out
                                          );

void decompress_matvec_16_9_3_1_27648_1_5120(
                                          torch::Tensor &compressed,
                                          torch::Tensor &codebook,
                                          torch::Tensor &x,
                                          torch::Tensor &out
                                          );

void decompress_matvec_16_9_4_1_27648_1_5120(
                                          torch::Tensor &compressed,
                                          torch::Tensor &codebook,
                                          torch::Tensor &x,
                                          torch::Tensor &out
                                          );

void decompress_matvec_16_9_2_1_5120_1_27648(
                                          torch::Tensor &compressed,
                                          torch::Tensor &codebook,
                                          torch::Tensor &x,
                                          torch::Tensor &out
                                          );

void decompress_matvec_16_9_3_1_5120_1_27648(
                                          torch::Tensor &compressed,
                                          torch::Tensor &codebook,
                                          torch::Tensor &x,
                                          torch::Tensor &out
                                          );

void decompress_matvec_16_9_4_1_5120_1_27648(
                                          torch::Tensor &compressed,
                                          torch::Tensor &codebook,
                                          torch::Tensor &x,
                                          torch::Tensor &out
                                          );

void decompress_matvec_16_9_2_1_1024_1_5120(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_3_1_1024_1_5120(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_4_1_1024_1_5120(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_2_1_8192_1_5120(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_3_1_8192_1_5120(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_4_1_8192_1_5120(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );


void decompress_matvec_16_9_2_1_5120_1_8192(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_3_1_5120_1_8192(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_4_1_5120_1_8192(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );


void decompress_matvec_16_9_2_1_5120_1_1024(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_3_1_5120_1_1024(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_4_1_5120_1_1024(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_2_1_256_1_256(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_4_1_1024_1_3072(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_4_1_8192_1_3072(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_4_1_3072_1_8192(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_4_1_3072_1_3072(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );

void decompress_matvec_16_9_2_1_53248_1_16384(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_3_1_53248_1_16384(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_4_1_53248_1_16384(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );
void decompress_matvec_16_9_2_1_16384_1_53248(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_3_1_16384_1_53248(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_4_1_16384_1_53248(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_2_1_1024_1_16384(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_3_1_1024_1_16384(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_4_1_1024_1_16384(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_2_1_16384_1_16384(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_3_1_16384_1_16384(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_4_1_16384_1_16384(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_2_1_4096_1_14336(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_3_1_4096_1_14336(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_4_1_4096_1_14336(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_2_1_14336_1_4096(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_3_1_14336_1_4096(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_4_1_14336_1_4096(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_2_1_1024_1_4096(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_3_1_1024_1_4096(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_4_1_1024_1_4096(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_2_1_4096_1_4096(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_2_1_4096_1_11008(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_2_1_11008_1_4096(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_2_1_12288_1_4096(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_2_1_4096_1_12288(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );//

void decompress_matvec_16_9_2_1_22016_1_4096(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_2_1_8192_1_8192(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );

void decompress_matvec_16_9_2_1_10240_1_8192(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_3_1_10240_1_8192(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_4_1_10240_1_8192(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_2_1_57344_1_8192(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_3_1_57344_1_8192(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_4_1_57344_1_8192(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_2_1_8192_1_1024(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_2_1_8192_1_28672(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_2_1_28672_1_8192(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_2_1_1024_1_8192(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );



void decompress_matvec_16_9_3_1_256_1_256(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );


void decompress_matvec_16_9_3_1_4096_1_4096(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_3_1_4096_1_11008(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_3_1_11008_1_4096(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_3_1_12288_1_4096(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_3_1_4096_1_12288(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );//

void decompress_matvec_16_9_3_1_22016_1_4096(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );



void decompress_matvec_16_9_3_1_8192_1_8192(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_3_1_8192_1_1024(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_3_1_8192_1_28672(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_3_1_28672_1_8192(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_3_1_1024_1_8192(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );



void decompress_matvec_16_9_4_1_256_1_256(
					  torch::Tensor &compressed,
					  torch::Tensor &codebook,
					  torch::Tensor &x,
					  torch::Tensor &out
					  );


void decompress_matvec_16_9_4_1_4096_1_4096(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_4_1_4096_1_11008(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_4_1_11008_1_4096(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );



void decompress_matvec_16_9_4_1_12288_1_4096(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_4_1_4096_1_12288(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );//

void decompress_matvec_16_9_4_1_22016_1_4096(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );



void decompress_matvec_16_9_4_1_8192_1_8192(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_4_1_8192_1_1024(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


void decompress_matvec_16_9_4_1_8192_1_28672(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );


void decompress_matvec_16_9_4_1_28672_1_8192(
					     torch::Tensor &compressed,
					     torch::Tensor &codebook,
					     torch::Tensor &x,
					     torch::Tensor &out
					     );

void decompress_matvec_16_9_4_1_1024_1_8192(
					    torch::Tensor &compressed,
					    torch::Tensor &codebook,
					    torch::Tensor &x,
					    torch::Tensor &out
					    );


// Ядро C (выходное): out-Hadamard + SV·scale + каст→bf16
void out_hadamard(torch::Tensor &out, torch::Tensor &x, torch::Tensor &hadK,
                  torch::Tensor &SV, double scale, int64_t K, bool add_zero);
// Ядро A (входное): ×SU + in-Hadamard + /scale + каст→fp16
void in_hadamard(torch::Tensor &out, torch::Tensor &x, torch::Tensor &hadK,
                 torch::Tensor &SU, double scale, int64_t K);

void decompress_matvec_16_9_2_1_10240_1_5120(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_2_1_12288_1_5120(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_2_1_17408_1_5120(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_2_1_5120_1_17408(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_2_1_5120_1_6144(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_2_1_6144_1_5120(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_4_1_10240_1_5120(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_4_1_12288_1_5120(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_4_1_17408_1_5120(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_4_1_5120_1_17408(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_4_1_5120_1_6144(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );
void decompress_matvec_16_9_4_1_6144_1_5120(
    torch::Tensor &compressed,
    torch::Tensor &codebook,
    torch::Tensor &x,
    torch::Tensor &out
    );

#include "fused_decode_binding.h"
#include "k2_checked_call.h"
#include "k2_gate_up_binding.h"
at::Tensor k2_rms_decode(at::Tensor, at::Tensor, double);
at::Tensor k2_rms_short_prefill(at::Tensor, at::Tensor, double);
at::Tensor k2_gated_rms_decode(at::Tensor, at::Tensor, at::Tensor, double, int64_t);

#include "k2_short_projection.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  k2_short::bind(m);
  m.def("decompress_matvec_16_9_2_1_256_1_256", &decompress_matvec_16_9_2_1_256_1_256, "decompress_matvec_16_9_2_1_256_1_256");

  m.def("decompress_matvec_16_9_2_1_5120_1_5120", &decompress_matvec_16_9_2_1_5120_1_5120, "decompress_matvec_16_9_2_1_5120_1_5120");
  m.def("decompress_matvec_16_9_3_1_5120_1_5120", &decompress_matvec_16_9_3_1_5120_1_5120, "decompress_matvec_16_9_3_1_5120_1_5120");
  m.def("decompress_matvec_16_9_4_1_5120_1_5120", &decompress_matvec_16_9_4_1_5120_1_5120, "decompress_matvec_16_9_4_1_5120_1_5120");

  m.def("decompress_matvec_16_9_2_1_1024_1_5120", &decompress_matvec_16_9_2_1_1024_1_5120, "decompress_matvec_16_9_2_1_1024_1_5120");
  m.def("decompress_matvec_16_9_3_1_1024_1_5120", &decompress_matvec_16_9_3_1_1024_1_5120, "decompress_matvec_16_9_3_1_1024_1_5120");
  m.def("decompress_matvec_16_9_4_1_1024_1_5120", &decompress_matvec_16_9_4_1_1024_1_5120, "decompress_matvec_16_9_4_1_1024_1_5120");

  m.def("decompress_matvec_16_9_2_1_8192_1_5120", &decompress_matvec_16_9_2_1_8192_1_5120, "decompress_matvec_16_9_2_1_8192_1_5120");
  m.def("decompress_matvec_16_9_3_1_8192_1_5120", &decompress_matvec_16_9_3_1_8192_1_5120, "decompress_matvec_16_9_3_1_8192_1_5120");
  m.def("decompress_matvec_16_9_4_1_8192_1_5120", &decompress_matvec_16_9_4_1_8192_1_5120, "decompress_matvec_16_9_4_1_8192_1_5120");

  m.def("decompress_matvec_16_9_2_1_5120_1_8192", &decompress_matvec_16_9_2_1_5120_1_8192, "decompress_matvec_16_9_2_1_5120_1_8192");
  m.def("decompress_matvec_16_9_3_1_5120_1_8192", &decompress_matvec_16_9_3_1_5120_1_8192, "decompress_matvec_16_9_3_1_5120_1_8192");
  m.def("decompress_matvec_16_9_4_1_5120_1_8192", &decompress_matvec_16_9_4_1_5120_1_8192, "decompress_matvec_16_9_4_1_5120_1_8192");

  m.def("decompress_matvec_16_9_2_1_5120_1_1024", &decompress_matvec_16_9_2_1_5120_1_1024, "decompress_matvec_16_9_2_1_5120_1_1024");
  m.def("decompress_matvec_16_9_3_1_5120_1_1024", &decompress_matvec_16_9_3_1_5120_1_1024, "decompress_matvec_16_9_3_1_5120_1_1024");
  m.def("decompress_matvec_16_9_4_1_5120_1_1024", &decompress_matvec_16_9_4_1_5120_1_1024, "decompress_matvec_16_9_4_1_5120_1_1024");

  
  m.def("decompress_matvec_16_9_4_1_1024_1_3072", &decompress_matvec_16_9_4_1_1024_1_3072, "decompress_matvec_16_9_4_1_1024_1_3072");
  m.def("decompress_matvec_16_9_4_1_8192_1_3072", &decompress_matvec_16_9_4_1_8192_1_3072, "decompress_matvec_16_9_4_1_8192_1_3072");
  m.def("decompress_matvec_16_9_4_1_3072_1_8192", &decompress_matvec_16_9_4_1_3072_1_8192, "decompress_matvec_16_9_4_1_3072_1_8192");
  m.def("decompress_matvec_16_9_4_1_3072_1_3072", &decompress_matvec_16_9_4_1_3072_1_3072, "decompress_matvec_16_9_4_1_3072_1_3072");

  m.def("decompress_matvec_16_9_2_1_53248_1_16384", &decompress_matvec_16_9_2_1_53248_1_16384, "decompress_matvec_16_9_2_1_53248_1_16384");
  m.def("decompress_matvec_16_9_3_1_53248_1_16384", &decompress_matvec_16_9_3_1_53248_1_16384, "decompress_matvec_16_9_3_1_53248_1_16384");
  m.def("decompress_matvec_16_9_4_1_53248_1_16384", &decompress_matvec_16_9_4_1_53248_1_16384, "decompress_matvec_16_9_4_1_53248_1_16384");

  m.def("decompress_matvec_16_9_2_1_16384_1_53248", &decompress_matvec_16_9_2_1_16384_1_53248, "decompress_matvec_16_9_2_1_16384_1_53248");
  m.def("decompress_matvec_16_9_3_1_16384_1_53248", &decompress_matvec_16_9_3_1_16384_1_53248, "decompress_matvec_16_9_3_1_16384_1_53248");
  m.def("decompress_matvec_16_9_4_1_16384_1_53248", &decompress_matvec_16_9_4_1_16384_1_53248, "decompress_matvec_16_9_4_1_16384_1_53248");

  m.def("decompress_matvec_16_9_2_1_1024_1_16384", &decompress_matvec_16_9_2_1_1024_1_16384, "decompress_matvec_16_9_2_1_1024_1_16384");
  m.def("decompress_matvec_16_9_3_1_1024_1_16384", &decompress_matvec_16_9_3_1_1024_1_16384, "decompress_matvec_16_9_3_1_1024_1_16384");
  m.def("decompress_matvec_16_9_4_1_1024_1_16384", &decompress_matvec_16_9_4_1_1024_1_16384, "decompress_matvec_16_9_4_1_1024_1_16384");
  
  m.def("decompress_matvec_16_9_2_1_16384_1_16384", &decompress_matvec_16_9_2_1_16384_1_16384, "decompress_matvec_16_9_2_1_16384_1_16384");
  m.def("decompress_matvec_16_9_3_1_16384_1_16384", &decompress_matvec_16_9_3_1_16384_1_16384, "decompress_matvec_16_9_3_1_16384_1_16384");
  m.def("decompress_matvec_16_9_4_1_16384_1_16384", &decompress_matvec_16_9_4_1_16384_1_16384, "decompress_matvec_16_9_4_1_16384_1_16384");
  
  m.def("decompress_matvec_16_9_2_1_4096_1_14336", &decompress_matvec_16_9_2_1_4096_1_14336, "decompress_matvec_16_9_2_1_4096_1_14336");
  m.def("decompress_matvec_16_9_3_1_4096_1_14336", &decompress_matvec_16_9_3_1_4096_1_14336, "decompress_matvec_16_9_3_1_4096_1_14336");
  m.def("decompress_matvec_16_9_4_1_4096_1_14336", &decompress_matvec_16_9_4_1_4096_1_14336, "decompress_matvec_16_9_4_1_4096_1_14336");

  m.def("decompress_matvec_16_9_2_1_14336_1_4096", &decompress_matvec_16_9_2_1_14336_1_4096, "decompress_matvec_16_9_2_1_14336_1_4096");
  m.def("decompress_matvec_16_9_3_1_14336_1_4096", &decompress_matvec_16_9_3_1_14336_1_4096, "decompress_matvec_16_9_3_1_14336_1_4096");
  m.def("decompress_matvec_16_9_4_1_14336_1_4096", &decompress_matvec_16_9_4_1_14336_1_4096, "decompress_matvec_16_9_4_1_14336_1_4096");

  m.def("decompress_matvec_16_9_2_1_1024_1_4096", &decompress_matvec_16_9_2_1_1024_1_4096, "decompress_matvec_16_9_2_1_1024_1_4096");
  m.def("decompress_matvec_16_9_3_1_1024_1_4096", &decompress_matvec_16_9_3_1_1024_1_4096, "decompress_matvec_16_9_3_1_1024_1_4096");
  m.def("decompress_matvec_16_9_4_1_1024_1_4096", &decompress_matvec_16_9_4_1_1024_1_4096, "decompress_matvec_16_9_4_1_1024_1_4096");
  m.def("decompress_matvec_16_9_2_1_4096_1_4096", &decompress_matvec_16_9_2_1_4096_1_4096, "decompress_matvec_16_9_2_1_4096_1_4096");
  m.def("decompress_matvec_16_9_2_1_4096_1_11008", &decompress_matvec_16_9_2_1_4096_1_11008, "decompress_matvec_16_9_2_1_4096_1_11008");
  m.def("decompress_matvec_16_9_2_1_11008_1_4096", &decompress_matvec_16_9_2_1_11008_1_4096, "decompress_matvec_16_9_2_1_11008_1_4096");
  m.def("decompress_matvec_16_9_2_1_12288_1_4096", &decompress_matvec_16_9_2_1_12288_1_4096, "decompress_matvec_16_9_2_1_12288_1_4096");
  m.def("decompress_matvec_16_9_2_1_4096_1_12288", &decompress_matvec_16_9_2_1_4096_1_12288, "decompress_matvec_16_9_2_1_4096_1_12288");//
  m.def("decompress_matvec_16_9_2_1_22016_1_4096", &decompress_matvec_16_9_2_1_22016_1_4096, "decompress_matvec_16_9_2_1_22016_1_4096");
  m.def("decompress_matvec_16_9_2_1_8192_1_8192", &decompress_matvec_16_9_2_1_8192_1_8192, "decompress_matvec_16_9_2_1_8192_1_8192");
  m.def("decompress_matvec_16_9_2_1_10240_1_8192", &decompress_matvec_16_9_2_1_10240_1_8192, "decompress_matvec_16_9_2_1_10240_1_8192");
  m.def("decompress_matvec_16_9_2_1_57344_1_8192", &decompress_matvec_16_9_2_1_57344_1_8192, "decompress_matvec_16_9_2_1_57344_1_8192");
  m.def("decompress_matvec_16_9_3_1_57344_1_8192", &decompress_matvec_16_9_3_1_57344_1_8192, "decompress_matvec_16_9_3_1_57344_1_8192");
  m.def("decompress_matvec_16_9_4_1_57344_1_8192", &decompress_matvec_16_9_4_1_57344_1_8192, "decompress_matvec_16_9_4_1_57344_1_8192");
  m.def("decompress_matvec_16_9_2_1_8192_1_1024", &decompress_matvec_16_9_2_1_8192_1_1024, "decompress_matvec_16_9_2_1_8192_1_1024");
  m.def("decompress_matvec_16_9_2_1_8192_1_28672", &decompress_matvec_16_9_2_1_8192_1_28672, "decompress_matvec_16_9_2_1_8192_1_28672");
  m.def("decompress_matvec_16_9_2_1_28672_1_8192", &decompress_matvec_16_9_2_1_28672_1_8192, "decompress_matvec_16_9_2_1_28672_1_8192");
  m.def("decompress_matvec_16_9_2_1_1024_1_8192", &decompress_matvec_16_9_2_1_1024_1_8192, "decompress_matvec_16_9_2_1_1024_1_8192");

  m.def("decompress_matvec_16_9_3_1_256_1_256", &decompress_matvec_16_9_3_1_256_1_256, "decompress_matvec_16_9_3_1_256_1_256");
  m.def("decompress_matvec_16_9_3_1_4096_1_4096", &decompress_matvec_16_9_3_1_4096_1_4096, "decompress_matvec_16_9_3_1_4096_1_4096");
  m.def("decompress_matvec_16_9_3_1_4096_1_11008", &decompress_matvec_16_9_3_1_4096_1_11008, "decompress_matvec_16_9_3_1_4096_1_11008");
  m.def("decompress_matvec_16_9_3_1_11008_1_4096", &decompress_matvec_16_9_3_1_11008_1_4096, "decompress_matvec_16_9_3_1_11008_1_4096");
  m.def("decompress_matvec_16_9_3_1_12288_1_4096", &decompress_matvec_16_9_3_1_12288_1_4096, "decompress_matvec_16_9_3_1_12288_1_4096");
  m.def("decompress_matvec_16_9_3_1_4096_1_12288", &decompress_matvec_16_9_3_1_4096_1_12288, "decompress_matvec_16_9_3_1_4096_1_12288");//
  m.def("decompress_matvec_16_9_3_1_22016_1_4096", &decompress_matvec_16_9_3_1_22016_1_4096, "decompress_matvec_16_9_3_1_22016_1_4096");
  m.def("decompress_matvec_16_9_3_1_8192_1_8192", &decompress_matvec_16_9_3_1_8192_1_8192, "decompress_matvec_16_9_3_1_8192_1_8192");
  m.def("decompress_matvec_16_9_3_1_10240_1_8192", &decompress_matvec_16_9_3_1_10240_1_8192, "decompress_matvec_16_9_3_1_10240_1_8192");
  m.def("decompress_matvec_16_9_3_1_8192_1_1024", &decompress_matvec_16_9_3_1_8192_1_1024, "decompress_matvec_16_9_3_1_8192_1_1024");
  m.def("decompress_matvec_16_9_3_1_8192_1_28672", &decompress_matvec_16_9_3_1_8192_1_28672, "decompress_matvec_16_9_3_1_8192_1_28672");
  m.def("decompress_matvec_16_9_3_1_28672_1_8192", &decompress_matvec_16_9_3_1_28672_1_8192, "decompress_matvec_16_9_3_1_28672_1_8192");
  m.def("decompress_matvec_16_9_3_1_1024_1_8192", &decompress_matvec_16_9_3_1_1024_1_8192, "decompress_matvec_16_9_3_1_1024_1_8192");

  m.def("decompress_matvec_16_9_4_1_256_1_256", &decompress_matvec_16_9_4_1_256_1_256, "decompress_matvec_16_9_4_1_256_1_256");
  m.def("decompress_matvec_16_9_4_1_4096_1_4096", &decompress_matvec_16_9_4_1_4096_1_4096, "decompress_matvec_16_9_4_1_4096_1_4096");
  m.def("decompress_matvec_16_9_4_1_4096_1_11008", &decompress_matvec_16_9_4_1_4096_1_11008, "decompress_matvec_16_9_4_1_4096_1_11008");
  m.def("decompress_matvec_16_9_4_1_11008_1_4096", &decompress_matvec_16_9_4_1_11008_1_4096, "decompress_matvec_16_9_4_1_11008_1_4096");
  m.def("decompress_matvec_16_9_4_1_12288_1_4096", &decompress_matvec_16_9_4_1_12288_1_4096, "decompress_matvec_16_9_4_1_12288_1_4096");
  m.def("decompress_matvec_16_9_4_1_4096_1_12288", &decompress_matvec_16_9_4_1_4096_1_12288, "decompress_matvec_16_9_4_1_4096_1_12288");//
  m.def("decompress_matvec_16_9_4_1_22016_1_4096", &decompress_matvec_16_9_4_1_22016_1_4096, "decompress_matvec_16_9_4_1_22016_1_4096");
  m.def("decompress_matvec_16_9_4_1_8192_1_8192", &decompress_matvec_16_9_4_1_8192_1_8192, "decompress_matvec_16_9_4_1_8192_1_8192");
  m.def("decompress_matvec_16_9_4_1_10240_1_8192", &decompress_matvec_16_9_4_1_10240_1_8192, "decompress_matvec_16_9_4_1_10240_1_8192");
  m.def("decompress_matvec_16_9_4_1_8192_1_1024", &decompress_matvec_16_9_4_1_8192_1_1024, "decompress_matvec_16_9_4_1_8192_1_1024");
  m.def("decompress_matvec_16_9_4_1_8192_1_28672", &decompress_matvec_16_9_4_1_8192_1_28672, "decompress_matvec_16_9_4_1_8192_1_28672");
  m.def("decompress_matvec_16_9_4_1_28672_1_8192", &decompress_matvec_16_9_4_1_28672_1_8192, "decompress_matvec_16_9_4_1_28672_1_8192");
  m.def("decompress_matvec_16_9_4_1_1024_1_8192", &decompress_matvec_16_9_4_1_1024_1_8192, "decompress_matvec_16_9_4_1_1024_1_8192");
  m.def("decompress_matvec_16_9_2_1_27648_1_5120", &decompress_matvec_16_9_2_1_27648_1_5120, "decompress_matvec_16_9_2_1_27648_1_5120");
  m.def("decompress_matvec_16_9_3_1_27648_1_5120", &decompress_matvec_16_9_3_1_27648_1_5120, "decompress_matvec_16_9_3_1_27648_1_5120");
  m.def("decompress_matvec_16_9_4_1_27648_1_5120", &decompress_matvec_16_9_4_1_27648_1_5120, "decompress_matvec_16_9_4_1_27648_1_5120");
  m.def("decompress_matvec_16_9_2_1_5120_1_27648", &decompress_matvec_16_9_2_1_5120_1_27648, "decompress_matvec_16_9_2_1_5120_1_27648");
  m.def("decompress_matvec_16_9_3_1_5120_1_27648", &decompress_matvec_16_9_3_1_5120_1_27648, "decompress_matvec_16_9_3_1_5120_1_27648");
  m.def("decompress_matvec_16_9_4_1_5120_1_27648", &decompress_matvec_16_9_4_1_5120_1_27648, "decompress_matvec_16_9_4_1_5120_1_27648");

  m.def("decompress_matvec_16_9_2_1_10240_1_5120", &decompress_matvec_16_9_2_1_10240_1_5120, "decompress_matvec_16_9_2_1_10240_1_5120");
  m.def("decompress_matvec_16_9_2_1_12288_1_5120", &decompress_matvec_16_9_2_1_12288_1_5120, "decompress_matvec_16_9_2_1_12288_1_5120");
  m.def("decompress_matvec_16_9_2_1_17408_1_5120", &decompress_matvec_16_9_2_1_17408_1_5120, "decompress_matvec_16_9_2_1_17408_1_5120");
  m.def("decompress_matvec_16_9_2_1_5120_1_17408", &decompress_matvec_16_9_2_1_5120_1_17408, "decompress_matvec_16_9_2_1_5120_1_17408");
  m.def("decompress_matvec_16_9_2_1_5120_1_6144", &decompress_matvec_16_9_2_1_5120_1_6144, "decompress_matvec_16_9_2_1_5120_1_6144");
  m.def("decompress_matvec_16_9_2_1_6144_1_5120", &decompress_matvec_16_9_2_1_6144_1_5120, "decompress_matvec_16_9_2_1_6144_1_5120");
  m.def("decompress_matvec_16_9_4_1_10240_1_5120", &decompress_matvec_16_9_4_1_10240_1_5120, "decompress_matvec_16_9_4_1_10240_1_5120");
  m.def("decompress_matvec_16_9_4_1_12288_1_5120", &decompress_matvec_16_9_4_1_12288_1_5120, "decompress_matvec_16_9_4_1_12288_1_5120");
  m.def("decompress_matvec_16_9_4_1_17408_1_5120", &decompress_matvec_16_9_4_1_17408_1_5120, "decompress_matvec_16_9_4_1_17408_1_5120");
  m.def("decompress_matvec_16_9_4_1_5120_1_17408", &decompress_matvec_16_9_4_1_5120_1_17408, "decompress_matvec_16_9_4_1_5120_1_17408");
  m.def("decompress_matvec_16_9_4_1_5120_1_6144", &decompress_matvec_16_9_4_1_5120_1_6144, "decompress_matvec_16_9_4_1_5120_1_6144");
  m.def("decompress_matvec_16_9_4_1_6144_1_5120", &decompress_matvec_16_9_4_1_6144_1_5120, "decompress_matvec_16_9_4_1_6144_1_5120");
  m.def("in_hadamard", &in_hadamard, "kernel A: SU + input Hadamard + /scale + cast to fp16");
  m.def("make_fused_decode", &make_fused_decode);
  m.def("k2_rms_short_prefill", &k2_rms_short_prefill);
  m.def("k2_rms_decode", &k2_rms_decode);
  m.def("k2_gated_rms_decode", &k2_gated_rms_decode);
  m.def("k2_decode_weight_guard", &k2_decode_weight_guard);
  m.def("prepare_gate_up", &gate_up::prepare);
  m.def("make_checked_k2_call", &k2_checked::make);
  m.def("out_hadamard", &out_hadamard, py::arg("out"), py::arg("x"), py::arg("hadK"),
        py::arg("SV"), py::arg("scale"), py::arg("K"), py::arg("add_zero") = false);
}
