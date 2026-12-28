#ifndef MODEL_META_H
#define MODEL_META_H

#define SLM_SEED 42
#define SLM_N_LAYERS 4
#define SLM_D_MODEL 128
#define SLM_N_HEADS 4
#define SLM_HEAD_DIM (128 / 4)
#define SLM_D_FF 512
#define SLM_VOCAB_SIZE 340
#define SLM_BLOCK_SIZE 64
#define SLM_PARAM_COUNT 883968
#define SLM_MODEL_BYTES_BASELINE 883968
#define SLM_MODEL_BYTES_TERNARY 294144

/* 2-bit ternary unpack helper: 0->0, 1->+1, 2->-1 */
static inline int slm_unpack_ternary(unsigned char packed, int slot) {
  unsigned int code = (packed >> (slot << 1)) & 3U;
  if (code == 1U) return 1;
  if (code == 2U) return -1;
  return 0;
}

#endif /* MODEL_META_H */
