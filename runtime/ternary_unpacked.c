#include <stdint.h>
#include <stdio.h>
#include "engines.h"

/*
 * ternary_unpacked.c  (Ablation Variant 2: ternary_unpacked_branchless)
 * Unpacked 1-word-per-weight {-1, 0, +1} ternary projection executed inside
 * patched oberon-risc-emu risc_single_step().
 *   - NO 2-bit packing
 *   - NO zero-skipping
 *   - ZERO MUL instructions
 *   - Branchless 2's-complement sign/nonzero mask arithmetic
 */

enum {
  OP_LSL = 1,
  OP_ASR = 2,
  OP_AND = 4,
  OP_XOR = 7,
  OP_ADD = 8,
  OP_SUB = 9,
  COND_NE = 9
};

static uint32_t enc_reg(uint32_t op, uint32_t a, uint32_t b, uint32_t c) {
  return ((a & 0xFU) << 24) | ((b & 0xFU) << 20) | ((op & 0xFU) << 16) | (c & 0xFU);
}

static uint32_t enc_imm(uint32_t op, uint32_t a, uint32_t b, int32_t imm16) {
  uint32_t v = (imm16 < 0) ? 0x10000000U : 0U;
  return 0x40000000U | v | ((a & 0xFU) << 24) | ((b & 0xFU) << 20) |
         ((op & 0xFU) << 16) | ((uint32_t)imm16 & 0xFFFFU);
}

static uint32_t enc_ldw(uint32_t a, uint32_t b, int32_t off20) {
  return 0x80000000U | ((a & 0xFU) << 24) | ((b & 0xFU) << 20) | ((uint32_t)off20 & 0xFFFFFU);
}

static uint32_t enc_br(uint32_t cond, int32_t word_off24) {
  return 0xE0000000U | ((cond & 0xFU) << 24) | ((uint32_t)word_off24 & 0xFFFFFFU);
}

#define UNPK_CODE_PC  0x0300U
#define UNPK_X_ADDR   0x1000U
#define UNPK_W_ADDR   0x2000U

static void unpk_load_kernel(struct RISC *risc) {
  /*
   * R0=acc, R1=x_ptr, R2=w_ptr, R3=count, R4=xi, R5=wi in {-1,0,+1}, R6=nz_mask, R7=sign_mask
   *   w= 0 -> nz= 0, sign= 0 -> R4= 0
   *   w=+1 -> nz=-1, sign= 0 -> R4= x
   *   w=-1 -> nz=-1, sign=-1 -> R4=~x - (-1) = -x
   */
  const uint32_t code[] = {
    enc_ldw(4, 1, 0),            // 0:  LDW R4, [R1]
    enc_ldw(5, 2, 0),            // 1:  LDW R5, [R2]
    enc_imm(OP_AND, 6, 5, 1),    // 2:  AND R6, R5, 1
    enc_imm(OP_ASR, 7, 5, 31),   // 3:  ASR R7, R5, 31   (sign_mask)
    enc_imm(OP_LSL, 6, 6, 31),   // 4:  LSL R6, R6, 31
    enc_imm(OP_ASR, 6, 6, 31),   // 5:  ASR R6, R6, 31   (nz_mask)
    enc_reg(OP_AND, 4, 4, 6),    // 6:  AND R4, R4, R6
    enc_reg(OP_XOR, 4, 4, 7),    // 7:  XOR R4, R4, R7
    enc_reg(OP_SUB, 4, 4, 7),    // 8:  SUB R4, R4, R7
    enc_reg(OP_ADD, 0, 0, 4),    // 9:  ADD R0, R0, R4
    enc_imm(OP_ADD, 1, 1, 4),    // 10: ADD R1, R1, 4
    enc_imm(OP_ADD, 2, 2, 4),    // 11: ADD R2, R2, 4
    enc_imm(OP_SUB, 3, 3, 1),    // 12: SUB R3, R3, 1
    enc_br(COND_NE, -14)         // 13: BNE 0
  };
  for (size_t i = 0; i < sizeof(code) / sizeof(code[0]); i++) {
    risc_write_ram_word(risc, (UNPK_CODE_PC + (uint32_t)i) * 4U, code[i]);
  }
}

static int unpk_matvec_risc5(
  struct RISC *risc,
  const int32_t *x,
  const uint8_t *w_packed,
  int32_t *out,
  int out_dim,
  int in_dim
) {
  int bytes_per_row = in_dim >> 2;
  for (int k = 0; k < in_dim; k++) {
    risc_write_ram_word(risc, UNPK_X_ADDR + (uint32_t)(k << 2), (uint32_t)x[k]);
  }

  for (int r = 0; r < out_dim; r++) {
    const uint8_t *w_row = w_packed + (size_t)r * (size_t)bytes_per_row;
    /* Unpack into 1 word per weight in RAM before stepping (matching baseline word layout) */
    int idx = 0;
    for (int bi = 0; bi < bytes_per_row; bi++) {
      uint8_t byte = w_row[bi];
      for (int s = 0; s < 4; s++) {
        int32_t wv = slm_unpack_ternary(byte, s);
        risc_write_ram_word(risc, UNPK_W_ADDR + (uint32_t)(idx << 2), (uint32_t)wv);
        idx++;
      }
    }

    risc_set_reg(risc, 0, 0U);
    risc_set_reg(risc, 1, UNPK_X_ADDR);
    risc_set_reg(risc, 2, UNPK_W_ADDR);
    risc_set_reg(risc, 3, (uint32_t)in_dim);
    risc_set_pc(risc, UNPK_CODE_PC);

    if (risc_run_until_pc(risc, UNPK_CODE_PC + 14U, (uint32_t)(in_dim * 24 + 64)) != 0) {
      return -1;
    }
    int32_t acc = (int32_t)risc_get_reg(risc, 0);
    out[r] = acc >> 3;
  }
  return 0;
}

int run_ternary_unpacked_bench(struct RISC *risc, const struct BenchConfig *cfg, struct RISC_Profile *out_prof) {
  unpk_load_kernel(risc);
  risc_profile_reset(risc);

  const int8_t *tok_emb = slm_get_tern_tok_emb();
  int32_t x[SLM_D_MODEL], q[SLM_D_MODEL], k[SLM_D_MODEL], v[SLM_D_MODEL];
  int32_t attn_out[SLM_D_MODEL], hidden[SLM_D_FF], mlp_out[SLM_D_MODEL];

  int tok_id = ((cfg->seed << 4) + cfg->seed + 3) % SLM_VOCAB_SIZE;
  for (int t = 0; t < cfg->tokens_to_gen; t++) {
    const int8_t *emb = tok_emb + (tok_id << 7);
    for (int d = 0; d < SLM_D_MODEL; d++) x[d] = (int32_t)emb[d];

    for (int l = 0; l < SLM_N_LAYERS; l++) {
      const struct LayerWeightsTern *lw = slm_get_tern_layer(l);
      if (unpk_matvec_risc5(risc, x, lw->q, q, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      if (unpk_matvec_risc5(risc, x, lw->k, k, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      if (unpk_matvec_risc5(risc, x, lw->v, v, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      if (unpk_matvec_risc5(risc, v, lw->o, attn_out, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      for (int d = 0; d < SLM_D_MODEL; d++) x[d] = x[d] + attn_out[d];

      if (unpk_matvec_risc5(risc, x, lw->fc1, hidden, SLM_D_FF, SLM_D_MODEL) != 0) return -1;
      for (int d = 0; d < SLM_D_FF; d++) if (hidden[d] < 0) hidden[d] = 0;
      if (unpk_matvec_risc5(risc, hidden, lw->fc2, mlp_out, SLM_D_MODEL, SLM_D_FF) != 0) return -1;
      for (int d = 0; d < SLM_D_MODEL; d++) x[d] = x[d] + mlp_out[d];
    }

    int32_t mix = x[0] ^ x[17] ^ (t + cfg->seed);
    if (mix < 0) mix = -mix;
    tok_id = (int)(mix % SLM_VOCAB_SIZE);
  }

  *out_prof = risc_profile_get(risc);
  return 0;
}
