#include <stdint.h>
#include <stdio.h>
#include "engines.h"

/*
 * ternary_packed_branchless.c (Ablation Variant 3: ternary_packed_branchless)
 * 2-bit packed {-1, 0, +1} ternary projection (4 weights/byte) executed inside
 * patched oberon-risc-emu risc_single_step().
 *   - 2-bit packing ENABLED (1 LDB per 4 weights)
 *   - NO zero-skipping (pure branchless unrolled 4-slot unpack + mask arithmetic)
 *   - ZERO MUL instructions
 */

enum {
  OP_LSL = 1,
  OP_ASR = 2,
  OP_AND = 4,
  OP_IOR = 6,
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

static uint32_t enc_ldb(uint32_t a, uint32_t b, int32_t off20) {
  return 0x90000000U | ((a & 0xFU) << 24) | ((b & 0xFU) << 20) | ((uint32_t)off20 & 0xFFFFFU);
}

static uint32_t enc_br(uint32_t cond, int32_t word_off24) {
  return 0xE0000000U | ((cond & 0xFU) << 24) | ((uint32_t)word_off24 & 0xFFFFFFU);
}

#define PKBL_CODE_PC  0x0080U
#define PKBL_X_ADDR   0x1000U
#define PKBL_W_ADDR   0x2000U

static uint32_t g_pkbl_halt_pc = 0;

static void pkbl_load_kernel(struct RISC *risc) {
  uint32_t code[96];
  size_t n = 0;

  /* 0: LDB R5, [R2]; ADD R2, R2, 1 */
  code[n++] = enc_ldb(5, 2, 0);
  code[n++] = enc_imm(OP_ADD, 2, 2, 1);

  /* Unroll 4 branchless 2-bit slots: 00->0, 01->+1, 10->-1 */
  for (int slot = 0; slot < 4; slot++) {
    code[n++] = enc_imm(OP_AND, 6, 5, 3);    // code in {0, 1, 2}
    code[n++] = enc_imm(OP_ASR, 7, 6, 1);    // neg_bit: 1 iff code==2 (-1)
    code[n++] = enc_reg(OP_IOR, 6, 6, 7);    // bit 0 = nz_bit (1 iff code!=0)
    code[n++] = enc_imm(OP_LSL, 6, 6, 31);
    code[n++] = enc_imm(OP_ASR, 6, 6, 31);   // nz_mask
    code[n++] = enc_imm(OP_LSL, 7, 7, 31);
    code[n++] = enc_imm(OP_ASR, 7, 7, 31);   // sign_mask
    code[n++] = enc_ldw(4, 1, 0);            // load x[k] unconditionally
    code[n++] = enc_reg(OP_AND, 4, 4, 6);
    code[n++] = enc_reg(OP_XOR, 4, 4, 7);
    code[n++] = enc_reg(OP_SUB, 4, 4, 7);
    code[n++] = enc_reg(OP_ADD, 0, 0, 4);
    if (slot < 3) {
      code[n++] = enc_imm(OP_ASR, 5, 5, 2);
    }
    code[n++] = enc_imm(OP_ADD, 1, 1, 4);
  }

  code[n++] = enc_imm(OP_SUB, 3, 3, 1);
  code[n] = enc_br(COND_NE, (int32_t)(0 - (int32_t)(n + 1)));
  n++;

  for (size_t i = 0; i < n; i++) {
    risc_write_ram_word(risc, (PKBL_CODE_PC + (uint32_t)i) * 4U, code[i]);
  }
  g_pkbl_halt_pc = PKBL_CODE_PC + (uint32_t)n;
}

static int pkbl_matvec_risc5(
  struct RISC *risc,
  const int32_t *x,
  const uint8_t *w_packed,
  int32_t *out,
  int out_dim,
  int in_dim
) {
  int bytes_per_row = in_dim >> 2;
  int words_per_row = (bytes_per_row + 3) >> 2;

  for (int k = 0; k < in_dim; k++) {
    risc_write_ram_word(risc, PKBL_X_ADDR + (uint32_t)(k << 2), (uint32_t)x[k]);
  }

  for (int r = 0; r < out_dim; r++) {
    const uint8_t *w_row = w_packed + (size_t)r * (size_t)bytes_per_row;
    for (int wi = 0; wi < words_per_row; wi++) {
      int base = wi << 2;
      uint32_t word = 0U;
      for (int b = 0; b < 4; b++) {
        if (base + b < bytes_per_row) {
          word |= ((uint32_t)w_row[base + b]) << (b << 3);
        }
      }
      risc_write_ram_word(risc, PKBL_W_ADDR + (uint32_t)(wi << 2), word);
    }

    risc_set_reg(risc, 0, 0U);
    risc_set_reg(risc, 1, PKBL_X_ADDR);
    risc_set_reg(risc, 2, PKBL_W_ADDR);
    risc_set_reg(risc, 3, (uint32_t)bytes_per_row);
    risc_set_pc(risc, PKBL_CODE_PC);

    if (risc_run_until_pc(risc, g_pkbl_halt_pc, (uint32_t)(in_dim * 32 + 128)) != 0) {
      return -1;
    }
    int32_t acc = (int32_t)risc_get_reg(risc, 0);
    out[r] = acc >> 3;
  }
  return 0;
}

int run_ternary_packed_branchless_bench(struct RISC *risc, const struct BenchConfig *cfg, struct RISC_Profile *out_prof) {
  pkbl_load_kernel(risc);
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
      if (pkbl_matvec_risc5(risc, x, lw->q, q, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      if (pkbl_matvec_risc5(risc, x, lw->k, k, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      if (pkbl_matvec_risc5(risc, x, lw->v, v, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      if (pkbl_matvec_risc5(risc, v, lw->o, attn_out, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      for (int d = 0; d < SLM_D_MODEL; d++) x[d] = x[d] + attn_out[d];

      if (pkbl_matvec_risc5(risc, x, lw->fc1, hidden, SLM_D_FF, SLM_D_MODEL) != 0) return -1;
      for (int d = 0; d < SLM_D_FF; d++) if (hidden[d] < 0) hidden[d] = 0;
      if (pkbl_matvec_risc5(risc, hidden, lw->fc2, mlp_out, SLM_D_MODEL, SLM_D_FF) != 0) return -1;
      for (int d = 0; d < SLM_D_MODEL; d++) x[d] = x[d] + mlp_out[d];
    }

    int32_t mix = x[0] ^ x[17] ^ (t + cfg->seed);
    if (mix < 0) mix = -mix;
    tok_id = (int)(mix % SLM_VOCAB_SIZE);
  }

  *out_prof = risc_profile_get(risc);
  return 0;
}
