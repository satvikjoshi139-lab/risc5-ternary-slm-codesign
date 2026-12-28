#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engines.h"

int run_ternary_unpacked_bench(struct RISC *risc, const struct BenchConfig *cfg, struct RISC_Profile *out_prof);
int run_ternary_packed_branchless_bench(struct RISC *risc, const struct BenchConfig *cfg, struct RISC_Profile *out_prof);

static int write_variant_json(
  FILE *fp,
  const char *name,
  int seed,
  int tokens,
  const struct RISC_Profile *p,
  uint64_t model_bytes,
  int is_last
) {
  double t = (double)tokens;
  fprintf(fp,
    "    {\n"
    "      \"variant\": \"%s\",\n"
    "      \"seed\": %d,\n"
    "      \"tokens_generated\": %d,\n"
    "      \"cycles_per_token\": %.2f,\n"
    "      \"cyc_alu_per_token\": %.2f,\n"
    "      \"cyc_ldst_per_token\": %.2f,\n"
    "      \"cyc_mul_per_token\": %.2f,\n"
    "      \"cyc_branch_per_token\": %.2f,\n"
    "      \"alu_ops_per_token\": %.2f,\n"
    "      \"ldst_ops_per_token\": %.2f,\n"
    "      \"mul_ops_per_token\": %.2f,\n"
    "      \"branch_ops_per_token\": %.2f,\n"
    "      \"mul_ops_total\": %llu,\n"
    "      \"model_bytes\": %llu\n"
    "    }%s\n",
    name, seed, tokens,
    (double)p->cyc_total / t,
    (double)p->cyc_alu / t,
    (double)p->cyc_ldst / t,
    (double)p->cyc_mul / t,
    (double)p->cyc_branch / t,
    (double)p->alu_ops / t,
    (double)p->ldst_ops / t,
    (double)p->mul_ops / t,
    (double)p->branch_ops / t,
    (unsigned long long)p->mul_ops,
    (unsigned long long)model_bytes,
    is_last ? "" : ",");
  return 0;
}

int main(int argc, char *argv[]) {
  if (argc < 3) {
    fprintf(stderr, "Usage: %s <seed> <out_json>\n", argv[0]);
    return 1;
  }
  int seed = atoi(argv[1]);
  const char *out_json = argv[2];
  const int tokens = 50;

  struct RISC *risc = risc_new();
  if (!risc) return 1;

  struct BenchConfig cfg = { "ablation", seed, tokens, 0.0, out_json };
  struct RISC_Profile p_base, p_unpk, p_pkbl, p_zero;

  if (run_baseline_mac_bench(risc, &cfg, &p_base) != 0) return 1;
  if (run_ternary_unpacked_bench(risc, &cfg, &p_unpk) != 0) return 1;
  if (run_ternary_packed_branchless_bench(risc, &cfg, &p_pkbl) != 0) return 1;
  if (run_ternary_matmul_free_bench(risc, &cfg, &p_zero) != 0) return 1;

  /* Verify hard MUL and non-zero LD/ST invariants */
  if (p_base.mul_ops == 0 || p_unpk.mul_ops != 0 || p_pkbl.mul_ops != 0 || p_zero.mul_ops != 0 ||
      p_base.ldst_ops == 0 || p_unpk.ldst_ops == 0 || p_pkbl.ldst_ops == 0 || p_zero.ldst_ops == 0) {
    fprintf(stderr, "ERROR: invariant violated (mul: base=%llu unpk=%llu pkbl=%llu zero=%llu; ldst: base=%llu unpk=%llu pkbl=%llu zero=%llu)\n",
            (unsigned long long)p_base.mul_ops,
            (unsigned long long)p_unpk.mul_ops,
            (unsigned long long)p_pkbl.mul_ops,
            (unsigned long long)p_zero.mul_ops,
            (unsigned long long)p_base.ldst_ops,
            (unsigned long long)p_unpk.ldst_ops,
            (unsigned long long)p_pkbl.ldst_ops,
            (unsigned long long)p_zero.ldst_ops);
    return 2;
  }

  FILE *fp = fopen(out_json, "w");
  if (!fp) return 1;
  fprintf(fp, "{\n  \"seed\": %d,\n  \"variants\": [\n", seed);
  write_variant_json(fp, "baseline_int8_mac", seed, tokens, &p_base, slm_get_baseline_model_bytes(), 0);
  write_variant_json(fp, "ternary_unpacked_branchless", seed, tokens, &p_unpk, slm_get_baseline_model_bytes(), 0);
  write_variant_json(fp, "ternary_packed_branchless", seed, tokens, &p_pkbl, slm_get_ternary_model_bytes(), 0);
  write_variant_json(fp, "ternary_packed_zeroskip", seed, tokens, &p_zero, slm_get_ternary_model_bytes(), 1);
  fprintf(fp, "  ]\n}\n");
  fclose(fp);

  printf("[ablation seed=%d] base=%.2f | unpk=%.2f | pkbl=%.2f | zero=%.2f (cyc/tok)\n",
         seed,
         (double)p_base.cyc_total / tokens,
         (double)p_unpk.cyc_total / tokens,
         (double)p_pkbl.cyc_total / tokens,
         (double)p_zero.cyc_total / tokens);
  return 0;
}
