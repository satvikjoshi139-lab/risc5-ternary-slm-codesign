#ifndef ENGINES_H
#define ENGINES_H

#include <stdint.h>
#include "model_meta.h"
#include "risc.h"

struct LayerWeightsBase {
  const int8_t *q;
  const int8_t *k;
  const int8_t *v;
  const int8_t *o;
  const int8_t *fc1;
  const int8_t *fc2;
};

struct LayerWeightsTern {
  const uint8_t *q;
  const uint8_t *k;
  const uint8_t *v;
  const uint8_t *o;
  const uint8_t *fc1;
  const uint8_t *fc2;
};

struct BenchConfig {
  const char *engine;
  int seed;
  int tokens_to_gen;
  double val_loss;
  const char *out_json;
};

/* Weight accessors defined in runtime/weights_data.c (single TU for GCC 6.3). */
const struct LayerWeightsBase *slm_get_base_layer(int layer);
const struct LayerWeightsTern *slm_get_tern_layer(int layer);
const int8_t *slm_get_base_tok_emb(void);
const int8_t *slm_get_tern_tok_emb(void);
uint64_t slm_get_baseline_model_bytes(void);
uint64_t slm_get_ternary_model_bytes(void);

/* Real RISC5-instrumented forward-pass runners. */
int run_baseline_mac_bench(struct RISC *risc, const struct BenchConfig *cfg, struct RISC_Profile *out_prof);
int run_ternary_matmul_free_bench(struct RISC *risc, const struct BenchConfig *cfg, struct RISC_Profile *out_prof);

#endif /* ENGINES_H */
