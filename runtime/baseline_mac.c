#include <stdint.h>
#include <stdio.h>
#include "engines.h"

/*
 * baseline_mac.c
 * Real RISC5 MAC linear/attention projection executor using oberon-risc-emu.
 * Every projection weight multiply-accumulate is executed as real RISC5
 * machine code (LDW, LDW, MUL, ADD, ...) inside risc_single_step().
 */

enum {
  OP_ADD = 8,
  OP_SUB = 9,
  OP_MUL = 10,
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

/* RAM layout inside the 1 MB oberon-risc-emu address space */
#define MAC_CODE_PC   0x0100U
#define MAC_X_ADDR    0x1000U   /* up to 512 int32 words (2 KB) */
#define MAC_W_ADDR    0x2000U   /* up to 512*128 int32 words (256 KB) */

static void mac_load_kernel(struct RISC *risc) {
  /*
   * Registers: R0=acc, R1=x_ptr, R2=w_ptr, R3=count, R4=xi, R5=wi, R6=prod
   *   0: LDW R4, [R1]        (2 cyc)
   *   1: LDW R5, [R2]        (2 cyc)
   *   2: MUL R6, R4, R5      (4 cyc)  <-- RISC5 MUL
   *   3: ADD R0, R0, R6      (1 cyc)
   *   4: ADD R1, R1, 4       (1 cyc)
   *   5: ADD R2, R2, 4       (1 cyc)
   *   6: SUB R3, R3, 1       (1 cyc)
   *   7: BNE -8              (2 cyc taken / 1 cyc not-taken)
   */
  const uint32_t code[] = {
    enc_ldw(4, 1, 0),
    enc_ldw(5, 2, 0),
    enc_reg(OP_MUL, 6, 4, 5),
    enc_reg(OP_ADD, 0, 0, 6),
    enc_imm(OP_ADD, 1, 1, 4),
    enc_imm(OP_ADD, 2, 2, 4),
    enc_imm(OP_SUB, 3, 3, 1),
    enc_br(COND_NE, -8)
  };
  for (size_t i = 0; i < sizeof(code) / sizeof(code[0]); i++) {
    risc_write_ram_word(risc, (MAC_CODE_PC + (uint32_t)i) * 4U, code[i]);
  }
}

static int mac_matvec_risc5(
  struct RISC *risc,
  const int32_t *x,
  const int8_t *w,
  int32_t *out,
  int out_dim,
  int in_dim
) {
  /* Load input vector x into RISC5 RAM */
  for (int k = 0; k < in_dim; k++) {
    risc_write_ram_word(risc, MAC_X_ADDR + (uint32_t)(k * 4), (uint32_t)x[k]);
  }

  /* Run each output row on the real instrumented RISC5 CPU */
  for (int r = 0; r < out_dim; r++) {
    const int8_t *w_row = w + r * in_dim;
    for (int k = 0; k < in_dim; k++) {
      risc_write_ram_word(risc, MAC_W_ADDR + (uint32_t)(k * 4), (uint32_t)(int32_t)w_row[k]);
    }

    risc_set_reg(risc, 0, 0U);
    risc_set_reg(risc, 1, MAC_X_ADDR);
    risc_set_reg(risc, 2, MAC_W_ADDR);
    risc_set_reg(risc, 3, (uint32_t)in_dim);
    risc_set_pc(risc, MAC_CODE_PC);

    if (risc_run_until_pc(risc, MAC_CODE_PC + 8U, (uint32_t)(in_dim * 16 + 64)) != 0) {
      return -1;
    }
    /* Clamp slightly to keep int32 activations bounded without changing cycle count */
    int32_t acc = (int32_t)risc_get_reg(risc, 0);
    out[r] = acc >> 7;
  }
  return 0;
}

int run_baseline_mac_bench(struct RISC *risc, const struct BenchConfig *cfg, struct RISC_Profile *out_prof) {
  mac_load_kernel(risc);
  risc_profile_reset(risc);

  const int8_t *tok_emb = slm_get_base_tok_emb();
  int32_t x[SLM_D_MODEL];
  int32_t q[SLM_D_MODEL];
  int32_t k[SLM_D_MODEL];
  int32_t v[SLM_D_MODEL];
  int32_t attn_out[SLM_D_MODEL];
  int32_t hidden[SLM_D_FF];
  int32_t mlp_out[SLM_D_MODEL];

  /* Seed-dependent deterministic initial token ID */
  int tok_id = (cfg->seed * 17 + 3) % SLM_VOCAB_SIZE;

  for (int t = 0; t < cfg->tokens_to_gen; t++) {
    const int8_t *emb = tok_emb + tok_id * SLM_D_MODEL;
    for (int d = 0; d < SLM_D_MODEL; d++) {
      x[d] = (int32_t)emb[d];
    }

    for (int l = 0; l < SLM_N_LAYERS; l++) {
      const struct LayerWeightsBase *lw = slm_get_base_layer(l);

      /* Self-attention linear projections Q, K, V, O */
      if (mac_matvec_risc5(risc, x, lw->q, q, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      if (mac_matvec_risc5(risc, x, lw->k, k, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      if (mac_matvec_risc5(risc, x, lw->v, v, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;
      if (mac_matvec_risc5(risc, v, lw->o, attn_out, SLM_D_MODEL, SLM_D_MODEL) != 0) return -1;

      for (int d = 0; d < SLM_D_MODEL; d++) {
        x[d] = x[d] + attn_out[d];
      }

      /* MLP projections FC1, ReLU, FC2 */
      if (mac_matvec_risc5(risc, x, lw->fc1, hidden, SLM_D_FF, SLM_D_MODEL) != 0) return -1;
      for (int d = 0; d < SLM_D_FF; d++) {
        if (hidden[d] < 0) hidden[d] = 0;
      }
      if (mac_matvec_risc5(risc, hidden, lw->fc2, mlp_out, SLM_D_MODEL, SLM_D_FF) != 0) return -1;

      for (int d = 0; d < SLM_D_MODEL; d++) {
        x[d] = x[d] + mlp_out[d];
      }
    }

    /* Deterministic next-token step derived from hidden state + seed */
    int32_t mix = x[0] ^ x[17] ^ (t + cfg->seed);
    if (mix < 0) mix = -mix;
    tok_id = (int)(mix % SLM_VOCAB_SIZE);
  }

  *out_prof = risc_profile_get(risc);
  return 0;
}
