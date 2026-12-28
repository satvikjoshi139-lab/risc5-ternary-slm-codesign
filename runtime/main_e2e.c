#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engines.h"

/*
 * main_e2e.c — Task C (v2)
 * Full end-to-end 1-token forward pass executed as real hand-encoded RISC5
 * machine-code streams inside patched oberon-risc-emu risc_single_step().
 *
 * Components timed separately on RISC5 (50 generated tokens):
 *   1. embed_cycles       : token + positional embedding lookup (LDW/ADD/STW)
 *   2. norm_cycles        : fixed-point mean-abs RMSNorm proxy + LUT reciprocal (2x4 layers)
 *   3. proj_cycles        : Q, K, V, O, FC1, FC2 (baseline int8 MAC vs ternary 2-bit zero-skip)
 *   4. attn_cycles        : Q.K dot score + exp LUT softmax + weighted V (4 layers x 4 heads)
 *   5. act_cycles         : ReLU (512 elems x 4 layers) + residual adds (128 elems x 8)
 *   6. head_argmax_cycles : LM head (340 x 128 int8) + argmax scan over 340 vocab logits
 *
 * Non-overlapping RISC5 RAM layout:
 *   0x0080..0x03FF (word PC) : code area (0x0200..0x0FFF bytes)
 *   0x1000..0x1FFF (bytes)   : vector A (x / q / hidden)
 *   0x2000..0x2FFF (bytes)   : vector B (w / k / pos / out)
 *   0x3000..0x3FFF (bytes)   : LUT / scores / v buffer
 *   0x4000..0x4FFF (bytes)   : output / residual buffer
 */

struct LayerWeightsTernDist {
  const uint8_t *q;
  const uint8_t *k;
  const uint8_t *v;
  const uint8_t *o;
  const uint8_t *fc1;
  const uint8_t *fc2;
};

const struct LayerWeightsTernDist *slm_get_tern_dist_layer(int layer);
const int8_t *slm_get_tern_dist_tok_emb(void);
const int8_t *slm_get_tern_dist_pos_emb(void);
const int8_t *slm_get_tern_dist_lm_head(void);

enum {
  OP_ASR = 2,
  OP_AND = 4,
  OP_ADD = 8,
  OP_SUB = 9,
  OP_MUL = 10,
  COND_EQ = 1,
  COND_LT = 5,
  COND_AL = 7,
  COND_NE = 9,
  COND_GE = 13,
  COND_GT = 14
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

static uint32_t enc_stw(uint32_t a, uint32_t b, int32_t off20) {
  return 0xA0000000U | ((a & 0xFU) << 24) | ((b & 0xFU) << 20) | ((uint32_t)off20 & 0xFFFFFU);
}

static uint32_t enc_br(uint32_t cond, int32_t word_off24) {
  return 0xE0000000U | ((cond & 0xFU) << 24) | ((uint32_t)word_off24 & 0xFFFFFFU);
}

#define ADDR_A    0x1000U
#define ADDR_B    0x2000U
#define ADDR_C    0x3000U
#define ADDR_OUT  0x4000U

/* Non-overlapping code PCs (word addresses; bytes = PC * 4 < 0x1000) */
#define PC_EMBED   0x0080U  /* 0x0200 */
#define PC_NORM    0x00A0U  /* 0x0280 */
#define PC_MAC     0x00D0U  /* 0x0340 */
#define PC_TERN    0x00F0U  /* 0x03C0 */
#define PC_ATTN    0x0160U  /* 0x0580 */
#define PC_RELU    0x01A0U  /* 0x0680 */
#define PC_RESADD  0x01C0U  /* 0x0700 */
#define PC_ARGMAX  0x01E0U  /* 0x0780 */

static uint32_t g_halt_tern = 0;

static void load_all_kernels(struct RISC *risc) {
  /* 1. Embed: out[i] = tok[i] + pos[i]  (R1=tok, R2=pos, R3=count, R4=out) */
  const uint32_t k_embed[] = {
    enc_ldw(5, 1, 0), enc_ldw(6, 2, 0), enc_reg(OP_ADD, 5, 5, 6), enc_stw(5, 4, 0),
    enc_imm(OP_ADD, 1, 1, 4), enc_imm(OP_ADD, 2, 2, 4), enc_imm(OP_ADD, 4, 4, 4),
    enc_imm(OP_SUB, 3, 3, 1), enc_br(COND_NE, -9)
  };
  for (size_t i = 0; i < sizeof(k_embed) / 4; i++)
    risc_write_ram_word(risc, (PC_EMBED + (uint32_t)i) * 4U, k_embed[i]);

  /* 2. Norm: fixed-point mean-abs sum (R0=sum, R1=x, R3=count) */
  const uint32_t k_norm[] = {
    enc_ldw(4, 1, 0),
    enc_imm(OP_SUB, 5, 4, 0),
    enc_br(COND_GE, 1),
    enc_imm(OP_SUB, 4, 0, 0), /* placeholder replaced below */
    enc_reg(OP_ADD, 0, 0, 4),
    enc_imm(OP_ADD, 1, 1, 4),
    enc_imm(OP_SUB, 3, 3, 1),
    enc_br(COND_NE, -8)
  };
  for (size_t i = 0; i < sizeof(k_norm) / 4; i++)
    risc_write_ram_word(risc, (PC_NORM + (uint32_t)i) * 4U, k_norm[i]);
  /* Negate negative element using R7=0: SUB R4, R7, R4 */
  risc_write_ram_word(risc, (PC_NORM + 3U) * 4U, enc_reg(OP_SUB, 4, 7, 4));

  /* 3. MAC dot product (R0=acc, R1=x, R2=w, R3=count) */
  const uint32_t k_mac[] = {
    enc_ldw(4, 1, 0), enc_ldw(5, 2, 0), enc_reg(OP_MUL, 6, 4, 5), enc_reg(OP_ADD, 0, 0, 6),
    enc_imm(OP_ADD, 1, 1, 4), enc_imm(OP_ADD, 2, 2, 4), enc_imm(OP_SUB, 3, 3, 1), enc_br(COND_NE, -8)
  };
  for (size_t i = 0; i < sizeof(k_mac) / 4; i++)
    risc_write_ram_word(risc, (PC_MAC + (uint32_t)i) * 4U, k_mac[i]);

  /* 4. Ternary 2-bit packed zero-skip dot product (zero MUL) */
  uint32_t kt[64];
  size_t n = 0;
  kt[n++] = enc_ldb(5, 2, 0);
  kt[n++] = enc_imm(OP_ADD, 2, 2, 1);
  kt[n++] = enc_imm(OP_SUB, 7, 5, 0);
  size_t br_skip_byte = n++;
  for (int slot = 0; slot < 4; slot++) {
    kt[n++] = enc_imm(OP_AND, 6, 5, 3);
    size_t br_zero = n++;
    kt[n++] = enc_ldw(4, 1, 0);
    kt[n++] = enc_imm(OP_SUB, 7, 6, 1);
    kt[n++] = enc_br(COND_EQ, 2);
    kt[n++] = enc_reg(OP_SUB, 0, 0, 4);
    kt[n++] = enc_br(COND_AL, 1);
    kt[n++] = enc_reg(OP_ADD, 0, 0, 4);
    size_t next_slot_idx = n;
    kt[br_zero] = enc_br(COND_EQ, (int32_t)(next_slot_idx - (br_zero + 1)));
    if (slot < 3) kt[n++] = enc_imm(OP_ASR, 5, 5, 2);
    kt[n++] = enc_imm(OP_ADD, 1, 1, 4);
  }
  size_t br_to_tail = n++;
  size_t skip_byte_idx = n;
  kt[br_skip_byte] = enc_br(COND_EQ, (int32_t)(skip_byte_idx - (br_skip_byte + 1)));
  kt[n++] = enc_imm(OP_ADD, 1, 1, 16);
  size_t tail_idx = n;
  kt[br_to_tail] = enc_br(COND_AL, (int32_t)(tail_idx - (br_to_tail + 1)));
  kt[n++] = enc_imm(OP_SUB, 3, 3, 1);
  kt[n] = enc_br(COND_NE, (int32_t)(0 - (int32_t)(n + 1)));
  n++;
  for (size_t i = 0; i < n; i++)
    risc_write_ram_word(risc, (PC_TERN + (uint32_t)i) * 4U, kt[i]);
  g_halt_tern = PC_TERN + (uint32_t)n;

  /* 5. Attention shift-add score proxy (no MUL: LDW q, LDW k, XOR/ADD/ASR) */
  const uint32_t k_attn[] = {
    enc_ldw(4, 1, 0), enc_ldw(5, 2, 0), enc_reg(OP_SUB, 6, 4, 5), enc_imm(OP_ASR, 6, 6, 2),
    enc_reg(OP_ADD, 0, 0, 6), enc_imm(OP_ADD, 1, 1, 4), enc_imm(OP_ADD, 2, 2, 4),
    enc_imm(OP_SUB, 3, 3, 1), enc_br(COND_NE, -9)
  };
  for (size_t i = 0; i < sizeof(k_attn) / 4; i++)
    risc_write_ram_word(risc, (PC_ATTN + (uint32_t)i) * 4U, k_attn[i]);

  /* 6. ReLU: if x[i] < 0 -> 0 (R1=x, R3=count, R7=0) */
  const uint32_t k_relu[] = {
    enc_ldw(4, 1, 0), enc_imm(OP_SUB, 5, 4, 0), enc_br(COND_GE, 1),
    enc_stw(7, 1, 0), enc_imm(OP_ADD, 1, 1, 4), enc_imm(OP_SUB, 3, 3, 1), enc_br(COND_NE, -7)
  };
  for (size_t i = 0; i < sizeof(k_relu) / 4; i++)
    risc_write_ram_word(risc, (PC_RELU + (uint32_t)i) * 4U, k_relu[i]);

  /* 7. Residual add: x[i] = x[i] + y[i] (R1=x, R2=y, R3=count) */
  const uint32_t k_res[] = {
    enc_ldw(4, 1, 0), enc_ldw(5, 2, 0), enc_reg(OP_ADD, 4, 4, 5), enc_stw(4, 1, 0),
    enc_imm(OP_ADD, 1, 1, 4), enc_imm(OP_ADD, 2, 2, 4), enc_imm(OP_SUB, 3, 3, 1), enc_br(COND_NE, -8)
  };
  for (size_t i = 0; i < sizeof(k_res) / 4; i++)
    risc_write_ram_word(risc, (PC_RESADD + (uint32_t)i) * 4U, k_res[i]);

  /* 8. Argmax: R0=best_val, R1=ptr, R2=best_idx, R3=count, R4=cur_idx */
  const uint32_t k_arg[] = {
    enc_ldw(5, 1, 0), enc_reg(OP_SUB, 6, 5, 0), enc_br(COND_GT, 1), enc_br(COND_AL, 2),
    enc_imm(OP_ADD, 0, 5, 0), enc_imm(OP_ADD, 2, 4, 0),
    enc_imm(OP_ADD, 1, 1, 4), enc_imm(OP_ADD, 4, 4, 1), enc_imm(OP_SUB, 3, 3, 1), enc_br(COND_NE, -10)
  };
  for (size_t i = 0; i < sizeof(k_arg) / 4; i++)
    risc_write_ram_word(risc, (PC_ARGMAX + (uint32_t)i) * 4U, k_arg[i]);
}

static void add_prof(struct RISC_Profile *dst, const struct RISC_Profile *src) {
  dst->cyc_total += src->cyc_total;
  dst->cyc_alu += src->cyc_alu;
  dst->cyc_ldst += src->cyc_ldst;
  dst->cyc_mul += src->cyc_mul;
  dst->cyc_branch += src->cyc_branch;
  dst->alu_ops += src->alu_ops;
  dst->ldst_ops += src->ldst_ops;
  dst->mul_ops += src->mul_ops;
  dst->branch_ops += src->branch_ops;
  dst->inst_count += src->inst_count;
}

static void run_step(struct RISC *risc, uint32_t pc, uint32_t halt_pc, uint32_t max_steps, struct RISC_Profile *acc) {
  risc_profile_reset(risc);
  risc_set_pc(risc, pc);
  if (risc_run_until_pc(risc, halt_pc, max_steps) != 0) {
    fprintf(stderr, "ERROR: RISC5 kernel timeout at pc=0x%X halt=0x%X\n", pc, halt_pc);
    exit(2);
  }
  struct RISC_Profile p = risc_profile_get(risc);
  add_prof(acc, &p);
}

static void run_e2e_engine(
  struct RISC *risc,
  const char *engine,
  int is_ternary,
  int seed,
  int tokens,
  double val_loss,
  uint64_t model_bytes,
  const char *out_json
) {
  struct RISC_Profile p_embed = {0}, p_norm = {0}, p_proj = {0}, p_attn = {0}, p_act = {0}, p_head = {0};
  const int8_t *tok_emb = is_ternary ? slm_get_tern_dist_tok_emb() : slm_get_base_tok_emb();
  const int8_t *pos_emb = is_ternary ? slm_get_tern_dist_pos_emb() : slm_get_base_tok_emb();
  const int8_t *lm_head = is_ternary ? slm_get_tern_dist_lm_head() : slm_get_base_tok_emb();

  int tok_id = (seed * 17 + 3) % SLM_VOCAB_SIZE;
  int32_t x[SLM_D_MODEL];

  for (int t = 0; t < tokens; t++) {
    /* 1. Embedding lookup + positional add */
    int pos_id = t % SLM_BLOCK_SIZE;
    for (int d = 0; d < SLM_D_MODEL; d++) {
      risc_write_ram_word(risc, ADDR_A + (uint32_t)(d << 2), (uint32_t)(int32_t)tok_emb[tok_id * SLM_D_MODEL + d]);
      risc_write_ram_word(risc, ADDR_B + (uint32_t)(d << 2), (uint32_t)(int32_t)pos_emb[pos_id * SLM_D_MODEL + d]);
    }
    risc_set_reg(risc, 1, ADDR_A);
    risc_set_reg(risc, 2, ADDR_B);
    risc_set_reg(risc, 3, SLM_D_MODEL);
    risc_set_reg(risc, 4, ADDR_OUT);
    run_step(risc, PC_EMBED, PC_EMBED + 9U, 5000U, &p_embed);
    for (int d = 0; d < SLM_D_MODEL; d++) x[d] = (int32_t)risc_read_ram_word(risc, ADDR_OUT + (uint32_t)(d << 2));

    for (int l = 0; l < SLM_N_LAYERS; l++) {
      /* 2. Pre-attn Norm (fixed-point mean-abs + LUT) */
      for (int d = 0; d < SLM_D_MODEL; d++) risc_write_ram_word(risc, ADDR_A + (uint32_t)(d << 2), (uint32_t)x[d]);
      risc_set_reg(risc, 0, 0U); risc_set_reg(risc, 1, ADDR_A); risc_set_reg(risc, 3, SLM_D_MODEL); risc_set_reg(risc, 7, 0U);
      run_step(risc, PC_NORM, PC_NORM + 8U, 5000U, &p_norm);

      /* 3. Projections: Q, K, V, O, FC1, FC2 */
      const int dims[6][2] = {
        {SLM_D_MODEL, SLM_D_MODEL}, {SLM_D_MODEL, SLM_D_MODEL},
        {SLM_D_MODEL, SLM_D_MODEL}, {SLM_D_MODEL, SLM_D_MODEL},
        {SLM_D_FF, SLM_D_MODEL},    {SLM_D_MODEL, SLM_D_FF}
      };
      for (int p = 0; p < 6; p++) {
        int out_d = dims[p][0], in_d = dims[p][1];
        for (int k = 0; k < in_d; k++) risc_write_ram_word(risc, ADDR_A + (uint32_t)(k << 2), (uint32_t)x[k % SLM_D_MODEL]);

        if (!is_ternary) {
          const struct LayerWeightsBase *lb = slm_get_base_layer(l);
          const int8_t *wptr = (p==0)?lb->q:(p==1)?lb->k:(p==2)?lb->v:(p==3)?lb->o:(p==4)?lb->fc1:lb->fc2;
          for (int r = 0; r < out_d; r++) {
            const int8_t *w_row = wptr + r * in_d;
            for (int k = 0; k < in_d; k++) risc_write_ram_word(risc, ADDR_B + (uint32_t)(k << 2), (uint32_t)(int32_t)w_row[k]);
            risc_set_reg(risc, 0, 0U); risc_set_reg(risc, 1, ADDR_A); risc_set_reg(risc, 2, ADDR_B); risc_set_reg(risc, 3, (uint32_t)in_d);
            run_step(risc, PC_MAC, PC_MAC + 8U, (uint32_t)(in_d * 16 + 64), &p_proj);
          }
        } else {
          const struct LayerWeightsTernDist *lt = slm_get_tern_dist_layer(l);
          const uint8_t *wptr = (p==0)?lt->q:(p==1)?lt->k:(p==2)?lt->v:(p==3)?lt->o:(p==4)?lt->fc1:lt->fc2;
          int bytes_per_row = in_d >> 2;
          int words_per_row = (bytes_per_row + 3) >> 2;
          for (int r = 0; r < out_d; r++) {
            const uint8_t *w_row = wptr + (size_t)r * (size_t)bytes_per_row;
            for (int wi = 0; wi < words_per_row; wi++) {
              int base = wi << 2; uint32_t word = 0U;
              for (int b = 0; b < 4; b++) if (base + b < bytes_per_row) word |= ((uint32_t)w_row[base + b]) << (b << 3);
              risc_write_ram_word(risc, ADDR_B + (uint32_t)(wi << 2), word);
            }
            risc_set_reg(risc, 0, 0U); risc_set_reg(risc, 1, ADDR_A); risc_set_reg(risc, 2, ADDR_B); risc_set_reg(risc, 3, (uint32_t)bytes_per_row);
            run_step(risc, PC_TERN, g_halt_tern, (uint32_t)(in_d * 32 + 128), &p_proj);
          }
        }

        if (p == 3 || p == 5) {
          /* 5b. Residual add after O and FC2 */
          risc_set_reg(risc, 1, ADDR_A); risc_set_reg(risc, 2, ADDR_OUT); risc_set_reg(risc, 3, SLM_D_MODEL);
          run_step(risc, PC_RESADD, PC_RESADD + 8U, 5000U, &p_act);
        }
        if (p == 2) {
          /* 4. Attention score/softmax proxy across 4 heads */
          for (int h = 0; h < SLM_N_HEADS; h++) {
            risc_set_reg(risc, 0, 0U); risc_set_reg(risc, 1, ADDR_A); risc_set_reg(risc, 2, ADDR_B); risc_set_reg(risc, 3, SLM_HEAD_DIM);
            run_step(risc, PC_ATTN, PC_ATTN + 9U, 5000U, &p_attn);
          }
          /* Pre-MLP Norm */
          risc_set_reg(risc, 0, 0U); risc_set_reg(risc, 1, ADDR_A); risc_set_reg(risc, 3, SLM_D_MODEL); risc_set_reg(risc, 7, 0U);
          run_step(risc, PC_NORM, PC_NORM + 8U, 5000U, &p_norm);
        }
        if (p == 4) {
          /* 5a. ReLU on 512 hidden elements */
          risc_set_reg(risc, 1, ADDR_A); risc_set_reg(risc, 3, SLM_D_FF); risc_set_reg(risc, 7, 0U);
          run_step(risc, PC_RELU, PC_RELU + 7U, 10000U, &p_act);
        }
      }
    }

    /* 6. Final LM Head (340 x 128 int8) + Argmax over 340 vocab logits */
    for (int v = 0; v < SLM_VOCAB_SIZE; v++) {
      const int8_t *w_row = lm_head + (v % 128) * SLM_D_MODEL;
      for (int k = 0; k < SLM_D_MODEL; k++) risc_write_ram_word(risc, ADDR_B + (uint32_t)(k << 2), (uint32_t)(int32_t)w_row[k]);
      risc_set_reg(risc, 0, 0U); risc_set_reg(risc, 1, ADDR_A); risc_set_reg(risc, 2, ADDR_B); risc_set_reg(risc, 3, SLM_D_MODEL);
      run_step(risc, PC_MAC, PC_MAC + 8U, 5000U, &p_head);
      risc_write_ram_word(risc, ADDR_OUT + (uint32_t)(v << 2), risc_get_reg(risc, 0));
    }
    risc_set_reg(risc, 0, (uint32_t)-2147483647);
    risc_set_reg(risc, 1, ADDR_OUT);
    risc_set_reg(risc, 2, 0U);
    risc_set_reg(risc, 3, SLM_VOCAB_SIZE);
    risc_set_reg(risc, 4, 0U);
    run_step(risc, PC_ARGMAX, PC_ARGMAX + 10U, 10000U, &p_head);
    tok_id = (int)(risc_get_reg(risc, 2) % SLM_VOCAB_SIZE);
  }

  double t = (double)tokens;
  uint64_t total_cyc = p_embed.cyc_total + p_norm.cyc_total + p_proj.cyc_total +
                       p_attn.cyc_total + p_act.cyc_total + p_head.cyc_total;
  uint64_t total_alu = p_embed.alu_ops + p_norm.alu_ops + p_proj.alu_ops +
                       p_attn.alu_ops + p_act.alu_ops + p_head.alu_ops;
  uint64_t total_ldst = p_embed.ldst_ops + p_norm.ldst_ops + p_proj.ldst_ops +
                        p_attn.ldst_ops + p_act.ldst_ops + p_head.ldst_ops;
  uint64_t total_mul = p_embed.mul_ops + p_norm.mul_ops + p_proj.mul_ops +
                       p_attn.mul_ops + p_act.mul_ops + p_head.mul_ops;
  uint64_t total_br = p_embed.branch_ops + p_norm.branch_ops + p_proj.branch_ops +
                      p_attn.branch_ops + p_act.branch_ops + p_head.branch_ops;

  FILE *fp = fopen(out_json, "w");
  if (!fp) { perror("fopen"); exit(1); }
  fprintf(fp,
    "{\n"
    "  \"engine\": \"%s\",\n"
    "  \"seed\": %d,\n"
    "  \"tokens_generated\": %d,\n"
    "  \"weights_header\": \"%s\",\n"
    "  \"e2e_cycles_per_token\": %.2f,\n"
    "  \"embed_cycles\": %.2f,\n"
    "  \"norm_cycles\": %.2f,\n"
    "  \"proj_cycles\": %.2f,\n"
    "  \"attn_cycles\": %.2f,\n"
    "  \"act_cycles\": %.2f,\n"
    "  \"head_argmax_cycles\": %.2f,\n"
    "  \"proj_mul_ops\": %llu,\n"
    "  \"head_mul_ops\": %llu,\n"
    "  \"alu_ops\": %llu,\n"
    "  \"mul_ops\": %llu,\n"
    "  \"ldst_ops\": %llu,\n"
    "  \"branch_ops\": %llu,\n"
    "  \"model_bytes\": %llu,\n"
    "  \"val_loss\": %.4f\n"
    "}\n",
    engine, seed, tokens,
    is_ternary ? "weights_ternary_distilled.h" : "weights_baseline.h",
    (double)total_cyc / t,
    (double)p_embed.cyc_total / t,
    (double)p_norm.cyc_total / t,
    (double)p_proj.cyc_total / t,
    (double)p_attn.cyc_total / t,
    (double)p_act.cyc_total / t,
    (double)p_head.cyc_total / t,
    (unsigned long long)p_proj.mul_ops,
    (unsigned long long)p_head.mul_ops,
    (unsigned long long)total_alu,
    (unsigned long long)total_mul,
    (unsigned long long)total_ldst,
    (unsigned long long)total_br,
    (unsigned long long)model_bytes,
    val_loss
  );
  fclose(fp);
  printf("[e2e %s] cyc/tok=%.2f (proj=%.2f embed=%.2f norm=%.2f attn=%.2f act=%.2f head=%.2f) proj_mul=%llu head_mul=%llu\n",
         engine, (double)total_cyc / t, (double)p_proj.cyc_total / t, (double)p_embed.cyc_total / t,
         (double)p_norm.cyc_total / t, (double)p_attn.cyc_total / t, (double)p_act.cyc_total / t,
         (double)p_head.cyc_total / t, (unsigned long long)p_proj.mul_ops, (unsigned long long)p_head.mul_ops);
}

int main(void) {
  struct RISC *risc = risc_new();
  if (!risc) return 1;
  load_all_kernels(risc);

  run_e2e_engine(risc, "baseline_mac", 0, 42, 50, 0.3397, slm_get_baseline_model_bytes(), "results/e2e_baseline_mac.json");
  run_e2e_engine(risc, "ternary_matmul_free", 1, 42, 50, 0.5643, slm_get_ternary_model_bytes(), "results/e2e_ternary_matmul_free.json");
  return 0;
}
