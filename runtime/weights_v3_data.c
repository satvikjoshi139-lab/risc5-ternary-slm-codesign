#include <stdint.h>
#include "model_meta_v3.h"
#include "vocab_v3.h"
#include "weights_v3_baseline.h"
#include "weights_v3_ternary.h"
uint64_t v3_baseline_bytes(void) { return (uint64_t)V3_MODEL_BYTES_BASELINE; }
uint64_t v3_ternary_bytes(void) { return (uint64_t)V3_MODEL_BYTES_TERNARY; }
