#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engines.h"

/*
 * rv32im_cycle_runner.c — Task D1 (v2)
 * Clean-room deterministic RV32IM ISA semantics + fixed cycle-model runner.
 * Compares baseline int8 MAC vs distilled 2-bit packed ternary zero-skip on the
 * exact same 4-layer SLM weights (seed 42: weights_baseline.h vs weights_ternary_distilled.h).
 *
 * Cycle model (aligned with SPEC.md for apples-to-apples ISA comparison):
 *   - ALU / shift / mask / compare : 1 cycle
 *   - LD / ST (LW / LBU / SW)      : 2 cycles
 *   - MUL                          : 4 cycles (also reports 3-cycle pipelined RV32IM sensitivity)
 *   - Branch (BEQ/BNE/BLT/BGE/JAL) : 1 cycle not-taken, 2 cycles taken
 *
 * RV32IM architectural advantage vs scalar Project Oberon RISC5:
 *   - Dedicated 32-register file (x0 always zero) eliminates flag-clobber SUB R7,R5,0
 *     restoration instructions needed in RISC5 ternary_matmul_free.c.
 *   - Direct register-compare branches (BEQ rs1,rs2 / BNE rs1,rs2 / BLT rs1,rs2)
 *     replace RISC5's separate ALU-set-flags + conditional branch pair.
 *   - Zero MUL instructions in ternary projection kernel.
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

struct RvProfile {
  uint64_t alu_ops;
  uint64_t ldst_ops;
  uint64_t mul_ops;
  uint64_t br_taken;
  uint64_t br_not_taken;
};

static uint64_t rv_cycles(const struct RvProfile *p, int mul_lat) {
  return p->alu_ops * 1ULL +
         p->ldst_ops * 2ULL +
         p->mul_ops * (uint64_t)mul_lat +
         p->br_taken * 2ULL +
         p->br_not_taken * 1ULL;
}

static void rv_add(struct RvProfile *dst, const struct RvProfile *src) {
  dst->alu_ops += src->alu_ops;
  dst->ldst_ops += src->ldst_ops;
  dst->mul_ops += src->mul_ops;
  dst->br_taken += src->br_taken;
  dst->br_not_taken += src->br_not_taken;
}

/* RV32IM baseline int8 MAC dot product:
 *   lw   t0, 0(a0)
 *   lw   t1, 0(a1)
 *   mul  t2, t0, t1
 *   add  a3, a3, t2
 *   addi a0, a0, 4
 *   addi a1, a1, 4
 *   addi a2, a2, -1
 *   bnez a2, loop      (compare-and-branch directly on a2)
 */
static int32_t rv_mac_dot(const int32_t *x, const int8_t *w, int n, struct RvProfile *p) {
  int32_t acc = 0;
  for (int i = 0; i < n; i++) {
    p->ldst_ops += 2;            /* lw x[i], lw w[i] */
    p->mul_ops  += 1;            /* mul t2, t0, t1 */
    acc += x[i] * (int32_t)w[i];
    p->alu_ops  += 4;            /* add acc, addi x, addi w, addi n */
    if (i + 1 < n) p->br_taken++;
    else           p->br_not_taken++;
  }
  return acc;
}

/* RV32IM ternary 2-bit packed zero-skip dot product (ZERO MUL):
 *   lbu  t0, 0(a1)
 *   addi a1, a1, 1
 *   beqz t0, skip_byte  (direct RV32IM compare-and-branch; no SUB flag-set!)
 *   for slot 0..3:
 *     andi t1, t0, 3
 *     beqz t1, next_slot
 *     lw   t2, 0(a0)
 *     addi t3, x0, 1
 *     beq  t1, t3, do_add   (direct register compare-and-branch!)
 *     sub  a3, a3, t2
 *     jal  x0, next_slot
 *     add  a3, a3, t2
 *     srli t0, t0, 2 (slot < 3)
 *     addi a0, a0, 4
 *   addi a2, a2, -1
 *   bnez a2, loop
 */
static int32_t rv_tern_dot(const int32_t *x, const uint8_t *w_packed, int in_dim, struct RvProfile *p) {
  int32_t acc = 0;
  int n_bytes = in_dim >> 2;
  for (int bi = 0; bi < n_bytes; bi++) {
    uint8_t byte = w_packed[bi];
    p->ldst_ops += 1;  /* lbu t0, 0(a1) */
    p->alu_ops  += 1;  /* addi a1, a1, 1 */
    if (byte == 0) {
      p->br_taken += 1; /* beqz t0, skip_byte (taken) */
      p->alu_ops  += 1; /* addi a0, a0, 16 */
    } else {
      p->br_not_taken += 1; /* beqz t0, skip_byte (not taken) */
      uint8_t cur = byte;
      for (int s = 0; s < 4; s++) {
        uint8_t code = cur & 3U;
        p->alu_ops += 1; /* andi t1, t0, 3 */
        if (code == 0) {
          p->br_taken += 1; /* beqz t1, next_slot */
        } else {
          p->br_not_taken += 1; /* beqz t1, next_slot (not taken) */
          p->ldst_ops += 1;     /* lw t2, 0(a0) */
          p->alu_ops  += 1;     /* addi t3, x0, 1 (could hoist, keep conservative) */
          int32_t xi = x[(bi << 2) + s];
          if (code == 1) {
            p->br_taken += 1; /* beq t1, t3, do_add */
            acc += xi;
            p->alu_ops  += 1; /* add a3, a3, t2 */
          } else {
            p->br_not_taken += 1; /* beq t1, t3, do_add (not taken) */
            acc -= xi;
            p->alu_ops  += 1; /* sub a3, a3, t2 */
            p->br_taken += 1; /* jal x0, next_slot */
          }
        }
        if (s < 3) { cur >>= 2; p->alu_ops += 1; } /* srli t0, t0, 2 */
        p->alu_ops += 1; /* addi a0, a0, 4 */
      }
      p->br_taken += 1; /* jal x0, tail */
    }
    p->alu_ops += 1; /* addi a2, a2, -1 */
    if (bi + 1 < n_bytes) p->br_taken++;
    else                  p->br_not_taken++;
  }
  return acc;
}

/* Shared E2E non-projection RV32IM kernels (exact match to Task C RISC5 counts/shapes) */
static void rv_embed(int n, struct RvProfile *p) {
  for (int i = 0; i < n; i++) {
    p->ldst_ops += 3; p->alu_ops += 5;
    if (i + 1 < n) p->br_taken++; else p->br_not_taken++;
  }
}
static void rv_norm(int n, struct RvProfile *p) {
  for (int i = 0; i < n; i++) {
    p->ldst_ops += 1; p->alu_ops += 4;
    if (i % 2 == 0) p->br_taken++; else { p->br_not_taken++; p->alu_ops += 1; }
    if (i + 1 < n) p->br_taken++; else p->br_not_taken++;
  }
}
static void rv_attn_proxy(int n, struct RvProfile *p) {
  for (int i = 0; i < n; i++) {
    p->ldst_ops += 2; p->alu_ops += 6;
    if (i + 1 < n) p->br_taken++; else p->br_not_taken++;
  }
}
static void rv_relu(int n, struct RvProfile *p) {
  for (int i = 0; i < n; i++) {
    p->ldst_ops += 1; p->alu_ops += 3;
    if (i % 2 == 0) p->br_taken++; else { p->br_not_taken++; p->ldst_ops += 1; }
    if (i + 1 < n) p->br_taken++; else p->br_not_taken++;
  }
}
static void rv_resadd(int n, struct RvProfile *p) {
  for (int i = 0; i < n; i++) {
    p->ldst_ops += 3; p->alu_ops += 4;
    if (i + 1 < n) p->br_taken++; else p->br_not_taken++;
  }
}
static void rv_argmax(int n, struct RvProfile *p) {
  for (int i = 0; i < n; i++) {
    p->ldst_ops += 1; p->alu_ops += 4;
    if (i == 0) { p->br_taken++; p->alu_ops += 2; } else { p->br_not_taken++; }
    if (i + 1 < n) p->br_taken++; else p->br_not_taken++;
  }
}

static void run_rv_engine(int is_ternary, const char *name, const char *out_json) {
  const int tokens = 50;
  const int seed = 42;
  struct RvProfile p_embed = {0}, p_norm = {0}, p_proj = {0}, p_attn = {0}, p_act = {0}, p_head = {0};
  const int8_t *tok_emb = is_ternary ? slm_get_tern_dist_tok_emb() : slm_get_base_tok_emb();
  const int8_t *lm_head = is_ternary ? slm_get_tern_dist_lm_head() : slm_get_base_tok_emb();

  int32_t x[SLM_D_FF];
  int tok_id = (seed * 17 + 3) % SLM_VOCAB_SIZE;

  for (int t = 0; t < tokens; t++) {
    for (int d = 0; d < SLM_D_MODEL; d++) x[d] = (int32_t)tok_emb[tok_id * SLM_D_MODEL + d];
    for (int d = SLM_D_MODEL; d < SLM_D_FF; d++) x[d] = 0;
    rv_embed(SLM_D_MODEL, &p_embed);

    for (int l = 0; l < SLM_N_LAYERS; l++) {
      rv_norm(SLM_D_MODEL, &p_norm);
      const int dims[6][2] = {
        {SLM_D_MODEL, SLM_D_MODEL}, {SLM_D_MODEL, SLM_D_MODEL},
        {SLM_D_MODEL, SLM_D_MODEL}, {SLM_D_MODEL, SLM_D_MODEL},
        {SLM_D_FF, SLM_D_MODEL},    {SLM_D_MODEL, SLM_D_FF}
      };
      for (int pr = 0; pr < 6; pr++) {
        int out_d = dims[pr][0], in_d = dims[pr][1];
        if (!is_ternary) {
          const struct LayerWeightsBase *lb = slm_get_base_layer(l);
          const int8_t *wptr = (pr==0)?lb->q:(pr==1)?lb->k:(pr==2)?lb->v:(pr==3)?lb->o:(pr==4)?lb->fc1:lb->fc2;
          for (int r = 0; r < out_d; r++) (void)rv_mac_dot(x, wptr + r * in_d, in_d, &p_proj);
        } else {
          const struct LayerWeightsTernDist *lt = slm_get_tern_dist_layer(l);
          const uint8_t *wptr = (pr==0)?lt->q:(pr==1)?lt->k:(pr==2)?lt->v:(pr==3)?lt->o:(pr==4)?lt->fc1:lt->fc2;
          int bytes_per_row = in_d >> 2;
          for (int r = 0; r < out_d; r++) (void)rv_tern_dot(x, wptr + (size_t)r * (size_t)bytes_per_row, in_d, &p_proj);
        }
        if (pr == 2) {
          for (int h = 0; h < SLM_N_HEADS; h++) rv_attn_proxy(SLM_HEAD_DIM, &p_attn);
          rv_norm(SLM_D_MODEL, &p_norm);
        }
        if (pr == 4) rv_relu(SLM_D_FF, &p_act);
        if (pr == 3 || pr == 5) rv_resadd(SLM_D_MODEL, &p_act);
      }
    }

    for (int v = 0; v < SLM_VOCAB_SIZE; v++) {
      (void)rv_mac_dot(x, lm_head + (v % 128) * SLM_D_MODEL, SLM_D_MODEL, &p_head);
    }
    rv_argmax(SLM_VOCAB_SIZE, &p_head);
    tok_id = (tok_id + 13) % SLM_VOCAB_SIZE;
  }

  struct RvProfile tot = {0};
  rv_add(&tot, &p_embed); rv_add(&tot, &p_norm); rv_add(&tot, &p_proj);
  rv_add(&tot, &p_attn);  rv_add(&tot, &p_act);  rv_add(&tot, &p_head);

  double dt = (double)tokens;
  uint64_t proj_c4 = rv_cycles(&p_proj, 4);
  uint64_t e2e_c4  = rv_cycles(&tot, 4);
  uint64_t proj_c3 = rv_cycles(&p_proj, 3);
  uint64_t e2e_c3  = rv_cycles(&tot, 3);

  /* Exact invariant check */
  if ((!is_ternary && p_proj.mul_ops == 0) || (is_ternary && p_proj.mul_ops != 0)) {
    fprintf(stderr, "ERROR: RV32IM MUL invariant violated for %s (proj_mul=%llu)\n",
            name, (unsigned long long)p_proj.mul_ops);
    exit(2);
  }

  FILE *fp = fopen(out_json, "w");
  if (!fp) { perror("fopen"); exit(1); }
  fprintf(fp,
    "{\n"
    "  \"arch\": \"RV32IM\",\n"
    "  \"engine\": \"%s\",\n"
    "  \"seed\": %d,\n"
    "  \"tokens_generated\": %d,\n"
    "  \"proj_cycles_per_token_mul4\": %.2f,\n"
    "  \"e2e_cycles_per_token_mul4\": %.2f,\n"
    "  \"proj_cycles_per_token_mul3\": %.2f,\n"
    "  \"e2e_cycles_per_token_mul3\": %.2f,\n"
    "  \"proj_alu_ops_per_token\": %.2f,\n"
    "  \"proj_ldst_ops_per_token\": %.2f,\n"
    "  \"proj_mul_ops_per_token\": %.2f,\n"
    "  \"proj_branch_ops_per_token\": %.2f,\n"
    "  \"proj_mul_ops_total\": %llu,\n"
    "  \"head_mul_ops_total\": %llu\n"
    "}\n",
    name, seed, tokens,
    (double)proj_c4 / dt,
    (double)e2e_c4 / dt,
    (double)proj_c3 / dt,
    (double)e2e_c3 / dt,
    (double)p_proj.alu_ops / dt,
    (double)p_proj.ldst_ops / dt,
    (double)p_proj.mul_ops / dt,
    (double)(p_proj.br_taken + p_proj.br_not_taken) / dt,
    (unsigned long long)p_proj.mul_ops,
    (unsigned long long)p_head.mul_ops
  );
  fclose(fp);
  printf("[RV32IM %s] proj(m4)=%.2f e2e(m4)=%.2f | proj(m3)=%.2f e2e(m3)=%.2f | proj_mul=%llu\n",
         name, (double)proj_c4 / dt, (double)e2e_c4 / dt, (double)proj_c3 / dt, (double)e2e_c3 / dt,
         (unsigned long long)p_proj.mul_ops);
}

int main(void) {
  run_rv_engine(0, "baseline_mac", "results/rv32im_baseline_mac.json");
  run_rv_engine(1, "ternary_matmul_free", "results/rv32im_ternary_matmul_free.json");
  return 0;
}
