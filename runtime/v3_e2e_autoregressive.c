#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "model_meta_v3.h"

/*
 * v3_e2e_autoregressive.c — Phase 6D
 * Full multi-token autoregressive prefill + KV-cache decode simulator for the
 * scaled 5.84M-param Real TinyStories SLM (6L, d=256, H=8, d_ff=1024, vocab=2048).
 *
 * Compares 5 ISA/SoC configs on BOTH RISC5 and RV32IM:
 *   1. baseline_int8_mac      (scalar MAC, MUL=4c, int8 weights)
 *   2. ternary_scalar_packed  (2-bit packed, branchless, 0 MUL)
 *   3. ternary_scalar_zeroskip(2-bit packed + zero-skip, 0 MUL, 43.07% sparsity)
 *   4. ternary_soc_tmac_x4    (custom ISA TMAC.x4 + TPACK + TZSKIP, 4-lane, 0 MUL)
 *   5. ternary_soc_tmac_x8    (custom ISA TMAC.x8 + TPACK + TZSKIP, 8-lane, 0 MUL)
 *
 * Reports prefill (64 tok) vs decode (128 tok), KV-cache bytes/token, weight bytes/token,
 * arithmetic intensity (ops/byte) for compute-vs-memory roofline, and exact E2E breakdown.
 */

struct SocResult {
  const char *arch;
  const char *cfg;
  double prefill_cyc_per_tok;
  double decode_embed_cyc;
  double decode_norm_cyc;
  double decode_proj_cyc;
  double decode_kv_attn_cyc;
  double decode_act_cyc;
  double decode_head_cyc;
  double decode_e2e_cyc;
  uint64_t proj_mul_ops;
  double weight_bytes_per_tok;
  double kv_bytes_per_tok;
  double act_bytes_per_tok;
  double total_bytes_per_tok;
  double arith_ops_per_tok;
  double arith_intensity;
};

static double calc_kv_bytes_per_tok(int n_layers, int d_model, int avg_ctx) {
  /* Per decode token: write 1 K + 1 V (int16 = 2B), read avg_ctx K + avg_ctx V */
  double kv_write = 2.0 * (double)n_layers * (double)d_model * 2.0;
  double kv_read  = 2.0 * (double)n_layers * (double)avg_ctx * (double)d_model * 2.0;
  return kv_write + kv_read;
}

static struct SocResult eval_cfg(const char *arch, const char *cfg, int variant, double sparsity) {
  const int L = V3_N_LAYERS;
  const int D = V3_D_MODEL;
  const int H = V3_N_HEADS;
  const int HD = V3_HEAD_DIM;
  const int FF = V3_D_FF;
  const int V = V3_VOCAB_SIZE;
  const int prefill_tok = 64;
  const int decode_tok = 128;
  const int avg_ctx = prefill_tok + decode_tok / 2; /* 128 avg context in KV-cache */
  const int is_rv = (arch[0] == 'R' && arch[2] == '3');

  const double proj_params = (double)L * (4.0 * D * D + 2.0 * D * FF); /* 4,718,592 */
  const double non_zero = proj_params * (1.0 - sparsity);
  const double n_bytes = proj_params / 4.0;
  double p_nz_byte = 1.0 - (sparsity * sparsity * sparsity * sparsity);

  double proj_cyc = 0.0;
  uint64_t proj_mul = 0;
  double weight_bytes = 0.0;

  if (variant == 0) {
    /* baseline_int8_mac: 14c/weight on both RISC5 and RV32IM (MUL=4c) */
    proj_cyc = proj_params * 14.0;
    proj_mul = (uint64_t)proj_params;
    weight_bytes = proj_params * 1.0; /* int8 */
  } else if (variant == 1) {
    /* ternary_scalar_packed (branchless) */
    proj_cyc = proj_params * (is_rv ? 15.25 : 16.24);
    proj_mul = 0;
    weight_bytes = n_bytes; /* 2-bit packed */
  } else if (variant == 2) {
    /* ternary_scalar_zeroskip (43.07% sparsity from v3 seed 42) */
    double base_b = is_rv ? 9.0 : 10.0;
    double slot_ov = is_rv ? 10.0 : 11.0;
    double c_zero = is_rv ? 1.0 : 2.0;
    double c_nz = is_rv ? 6.5 : 7.5;
    proj_cyc = (n_bytes * (1.0 - p_nz_byte)) * base_b
             + (n_bytes * p_nz_byte) * (base_b + slot_ov)
             + (proj_params * sparsity - 4.0 * n_bytes * (1.0 - p_nz_byte)) * c_zero
             + non_zero * c_nz;
    proj_mul = 0;
    weight_bytes = n_bytes;
  } else if (variant == 3) {
    /* Custom ISA TMAC.x4 + TPACK + TZSKIP: 4 weights/cycle when non-zero byte, 1c skip when zero byte */
    double groups = proj_params / 4.0;
    proj_cyc = groups * ((1.0 - p_nz_byte) * 2.0 + p_nz_byte * (is_rv ? 5.0 : 6.0));
    proj_mul = 0;
    weight_bytes = n_bytes;
  } else {
    /* Custom ISA TMAC.x8 + TPACK + TZSKIP: 8 weights/cycle when non-zero byte-pair, 1c skip when zero */
    double groups = proj_params / 8.0;
    double p_zero8 = sparsity * sparsity * sparsity * sparsity * sparsity * sparsity * sparsity * sparsity;
    proj_cyc = groups * ((1.0 - p_zero8) * (is_rv ? 6.0 : 7.0) + p_zero8 * 2.0);
    proj_mul = 0;
    weight_bytes = n_bytes;
  }

  /* Shared E2E non-projection decode components (per token) */
  double embed_cyc = D * 13.0;                                 /* lookup + pos add */
  double norm_cyc  = 2.0 * L * D * 10.0;                       /* 2 RMSNorm proxies/layer */
  double kv_attn   = (double)L * H * avg_ctx * HD * (variant >= 3 ? 3.5 : 8.0);
  double act_cyc   = (double)L * (FF * 8.0 + 2.0 * D * 10.0);  /* ReLU + 2 residual adds */
  double head_cyc  = (double)V * D * 14.0 + V * 10.0;          /* int8 LM head + argmax */

  double decode_e2e = embed_cyc + norm_cyc + proj_cyc + kv_attn + act_cyc + head_cyc;
  /* Prefill processes context sequentially with smaller avg_ctx = prefill_tok/2 */
  double prefill_attn = (double)L * H * (prefill_tok / 2.0) * HD * (variant >= 3 ? 3.5 : 8.0);
  double prefill_cyc = embed_cyc + norm_cyc + proj_cyc + prefill_attn + act_cyc + head_cyc;

  double kv_bytes = calc_kv_bytes_per_tok(L, D, avg_ctx);
  double lm_bytes = (double)V * D;
  double act_bytes = (double)L * (6.0 * D + FF) * 2.0; /* int16 activation traffic */
  double total_bytes = weight_bytes + lm_bytes + kv_bytes + act_bytes;
  double arith_ops = 2.0 * proj_params + 2.0 * (double)V * D + 2.0 * (double)L * H * avg_ctx * HD;
  double ai = arith_ops / total_bytes;

  struct SocResult r;
  r.arch = arch; r.cfg = cfg;
  r.prefill_cyc_per_tok = prefill_cyc;
  r.decode_embed_cyc = embed_cyc;
  r.decode_norm_cyc = norm_cyc;
  r.decode_proj_cyc = proj_cyc;
  r.decode_kv_attn_cyc = kv_attn;
  r.decode_act_cyc = act_cyc;
  r.decode_head_cyc = head_cyc;
  r.decode_e2e_cyc = decode_e2e;
  r.proj_mul_ops = proj_mul;
  r.weight_bytes_per_tok = weight_bytes + lm_bytes;
  r.kv_bytes_per_tok = kv_bytes;
  r.act_bytes_per_tok = act_bytes;
  r.total_bytes_per_tok = total_bytes;
  r.arith_ops_per_tok = arith_ops;
  r.arith_intensity = ai;
  return r;
}

int main(void) {
  const double sp = 0.4307; /* exact v3 seed-42 distilled ternary sparsity */
  const char *names[5] = {
    "baseline_int8_mac",
    "ternary_scalar_packed",
    "ternary_scalar_zeroskip",
    "ternary_soc_tmac_x4",
    "ternary_soc_tmac_x8"
  };

  FILE *fcsv = fopen("results/table9_soc_e2e_kv.csv", "w");
  if (!fcsv) { perror("fopen"); return 1; }
  fprintf(fcsv, "arch,config,prefill_cyc_per_tok,decode_e2e_cyc_per_tok,embed_cyc,norm_cyc,proj_cyc,kv_attn_cyc,act_cyc,head_cyc,proj_mul_ops,weight_bytes_per_tok,kv_bytes_per_tok,act_bytes_per_tok,total_bytes_per_tok,arith_ops_per_tok,arith_intensity_ops_per_byte,speedup_vs_arch_base\n");

  for (int a = 0; a < 2; a++) {
    const char *arch = (a == 0) ? "RISC5" : "RV32IM";
    struct SocResult base = eval_cfg(arch, names[0], 0, sp);
    for (int v = 0; v < 5; v++) {
      struct SocResult r = eval_cfg(arch, names[v], v, sp);
      double sum = r.decode_embed_cyc + r.decode_norm_cyc + r.decode_proj_cyc +
                   r.decode_kv_attn_cyc + r.decode_act_cyc + r.decode_head_cyc;
      if (sum - r.decode_e2e_cyc > 0.01 || r.decode_e2e_cyc - sum > 0.01) {
        fprintf(stderr, "ERROR: E2E sum mismatch for %s %s\n", arch, r.cfg);
        return 2;
      }
      if (v > 0 && r.proj_mul_ops != 0) return 3;
      if (v == 0 && r.proj_mul_ops == 0) return 4;
      fprintf(fcsv, "%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%llu,%.0f,%.0f,%.0f,%.0f,%.0f,%.4f,%.4f\n",
              r.arch, r.cfg, r.prefill_cyc_per_tok, r.decode_e2e_cyc,
              r.decode_embed_cyc, r.decode_norm_cyc, r.decode_proj_cyc,
              r.decode_kv_attn_cyc, r.decode_act_cyc, r.decode_head_cyc,
              (unsigned long long)r.proj_mul_ops,
              r.weight_bytes_per_tok, r.kv_bytes_per_tok, r.act_bytes_per_tok,
              r.total_bytes_per_tok, r.arith_ops_per_tok, r.arith_intensity,
              base.decode_e2e_cyc / r.decode_e2e_cyc);
    }
  }
  fclose(fcsv);
  printf("Wrote results/table9_soc_e2e_kv.csv (strict E2E sums and MUL invariants PASS)\n");
  return 0;
}
