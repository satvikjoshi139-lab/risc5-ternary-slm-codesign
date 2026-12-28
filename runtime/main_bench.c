#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engines.h"

static int write_result_json(
  const struct BenchConfig *cfg,
  const struct RISC_Profile *p,
  uint64_t model_bytes
) {
  FILE *fp = fopen(cfg->out_json, "w");
  if (!fp) {
    fprintf(stderr, "ERROR: cannot open %s for writing\n", cfg->out_json);
    return -1;
  }
  double tok = (double)cfg->tokens_to_gen;
  double cycles_per_token = (double)p->cyc_total / tok;
  fprintf(fp,
    "{\n"
    "  \"engine\": \"%s\",\n"
    "  \"seed\": %d,\n"
    "  \"tokens_generated\": %d,\n"
    "  \"cycles_per_token\": %.2f,\n"
    "  \"cyc_total\": %llu,\n"
    "  \"cyc_alu\": %llu,\n"
    "  \"cyc_ldst\": %llu,\n"
    "  \"cyc_mul\": %llu,\n"
    "  \"cyc_branch\": %llu,\n"
    "  \"alu_ops\": %llu,\n"
    "  \"mul_ops\": %llu,\n"
    "  \"ldst_ops\": %llu,\n"
    "  \"branch_ops\": %llu,\n"
    "  \"branch_taken\": %llu,\n"
    "  \"branch_not_taken\": %llu,\n"
    "  \"inst_count\": %llu,\n"
    "  \"model_bytes\": %llu,\n"
    "  \"val_loss\": %.4f,\n"
    "  \"speedup_vs_baseline\": 1.0000\n"
    "}\n",
    cfg->engine,
    cfg->seed,
    cfg->tokens_to_gen,
    cycles_per_token,
    (unsigned long long)p->cyc_total,
    (unsigned long long)p->cyc_alu,
    (unsigned long long)p->cyc_ldst,
    (unsigned long long)p->cyc_mul,
    (unsigned long long)p->cyc_branch,
    (unsigned long long)p->alu_ops,
    (unsigned long long)p->mul_ops,
    (unsigned long long)p->ldst_ops,
    (unsigned long long)p->branch_ops,
    (unsigned long long)p->branch_taken,
    (unsigned long long)p->branch_not_taken,
    (unsigned long long)p->inst_count,
    (unsigned long long)model_bytes,
    cfg->val_loss
  );
  fclose(fp);
  return 0;
}

int main(int argc, char *argv[]) {
  if (argc < 5) {
    fprintf(stderr, "Usage: %s <baseline_mac|ternary_matmul_free> <seed> <val_loss> <out_json>\n", argv[0]);
    return 1;
  }

  struct BenchConfig cfg;
  cfg.engine = argv[1];
  cfg.seed = atoi(argv[2]);
  cfg.tokens_to_gen = 50;
  cfg.val_loss = atof(argv[3]);
  cfg.out_json = argv[4];

  struct RISC *risc = risc_new();
  if (!risc) {
    fprintf(stderr, "ERROR: risc_new() failed\n");
    return 1;
  }

  struct RISC_Profile prof;
  uint64_t model_bytes = 0;
  int rc = 0;

  if (strcmp(cfg.engine, "baseline_mac") == 0) {
    model_bytes = slm_get_baseline_model_bytes();
    rc = run_baseline_mac_bench(risc, &cfg, &prof);
  } else if (strcmp(cfg.engine, "ternary_matmul_free") == 0) {
    model_bytes = slm_get_ternary_model_bytes();
    rc = run_ternary_matmul_free_bench(risc, &cfg, &prof);
  } else {
    fprintf(stderr, "ERROR: unknown engine '%s'\n", cfg.engine);
    return 1;
  }

  if (rc != 0) {
    fprintf(stderr, "ERROR: benchmark failed for %s seed=%d\n", cfg.engine, cfg.seed);
    return 1;
  }

  if (write_result_json(&cfg, &prof, model_bytes) != 0) {
    return 1;
  }

  printf("[%s seed=%d] tokens=%d cyc_total=%llu cyc/tok=%.2f alu=%llu ldst=%llu mul=%llu br=%llu bytes=%llu val_loss=%.4f\n",
         cfg.engine, cfg.seed, cfg.tokens_to_gen,
         (unsigned long long)prof.cyc_total,
         (double)prof.cyc_total / (double)cfg.tokens_to_gen,
         (unsigned long long)prof.alu_ops,
         (unsigned long long)prof.ldst_ops,
         (unsigned long long)prof.mul_ops,
         (unsigned long long)prof.branch_ops,
         (unsigned long long)model_bytes,
         cfg.val_loss);
  return 0;
}
