#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "risc.h"

/*
 * RISC5 instruction encoders matching emulator/oberon-risc-emu/src/risc.c
 */
enum RiscOp {
  OP_MOV = 0, OP_LSL = 1, OP_ASR = 2, OP_ROR = 3,
  OP_AND = 4, OP_ANN = 5, OP_IOR = 6, OP_XOR = 7,
  OP_ADD = 8, OP_SUB = 9, OP_MUL = 10, OP_DIV = 11
};

enum RiscCond {
  COND_MI = 0, COND_EQ = 1, COND_CS = 2, COND_VS = 3,
  COND_LS = 4, COND_LT = 5, COND_LE = 6, COND_AL = 7,
  COND_PL = 8, COND_NE = 9, COND_CC = 10, COND_VC = 11,
  COND_HI = 12, COND_GE = 13, COND_GT = 14, COND_NV = 15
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

static uint32_t enc_stw(uint32_t a, uint32_t b, int32_t off20) {
  return 0xA0000000U | ((a & 0xFU) << 24) | ((b & 0xFU) << 20) | ((uint32_t)off20 & 0xFFFFFU);
}

static uint32_t enc_br(uint32_t cond, int32_t word_off24) {
  return 0xE0000000U | ((cond & 0xFU) << 24) | ((uint32_t)word_off24 & 0xFFFFFFU);
}

static void load_program(struct RISC *risc, uint32_t start_word_pc, const uint32_t *code, size_t n_words) {
  for (size_t i = 0; i < n_words; i++) {
    risc_write_ram_word(risc, (start_word_pc + (uint32_t)i) * 4U, code[i]);
  }
}

static void print_profile(const char *label, const struct RISC_Profile *p) {
  printf("[%s]\n", label);
  printf("  inst_count       = %llu\n", (unsigned long long)p->inst_count);
  printf("  cyc_total        = %llu\n", (unsigned long long)p->cyc_total);
  printf("  cyc_alu          = %llu (alu_ops=%llu)\n",
         (unsigned long long)p->cyc_alu, (unsigned long long)p->alu_ops);
  printf("  cyc_ldst         = %llu (ldst_ops=%llu)\n",
         (unsigned long long)p->cyc_ldst, (unsigned long long)p->ldst_ops);
  printf("  cyc_mul          = %llu (mul_ops=%llu)\n",
         (unsigned long long)p->cyc_mul, (unsigned long long)p->mul_ops);
  printf("  cyc_branch       = %llu (branch_ops=%llu, taken=%llu, not_taken=%llu)\n",
         (unsigned long long)p->cyc_branch, (unsigned long long)p->branch_ops,
         (unsigned long long)p->branch_taken, (unsigned long long)p->branch_not_taken);
}

static int verify_eq(const char *name, uint64_t got, uint64_t expected) {
  if (got != expected) {
    fprintf(stderr, "FAIL: %s got=%llu expected=%llu\n",
            name, (unsigned long long)got, (unsigned long long)expected);
    return 1;
  }
  return 0;
}

/*
 * Test 1: Exact unit verification of every RISC5 cycle class in SPEC.md.
 * Program (8 instructions executed once, 1 branch taken, 1 branch not-taken):
 *   0: ADD R2, R0, R1       (ALU, 1 cyc) -> R2 = 10 + 3 = 13
 *   1: SUB R3, R2, R1       (ALU, 1 cyc) -> R3 = 13 - 3 = 10
 *   2: MUL R4, R2, R1       (MUL, 4 cyc) -> R4 = 13 * 3 = 39
 *   3: STW R4, R5, 0        (LD/ST, 2 cyc) -> mem[R5] = 39
 *   4: LDW R6, R5, 0        (LD/ST, 2 cyc) -> R6 = 39
 *   5: SUB R7, R6, R4       (ALU, 1 cyc) -> R7 = 0 (Z=1)
 *   6: BNE +1               (BR not-taken, 1 cyc) -> falls through to 7
 *   7: BEQ +1               (BR taken, 2 cyc) -> jumps to 9 (halt)
 *   8: ADD R0, R0, 99       (skipped)
 *   9: HALT
 *
 * Expected:
 *   alu_ops=3 (cyc_alu=3), mul_ops=1 (cyc_mul=4), ldst_ops=2 (cyc_ldst=4),
 *   branch_ops=2 (taken=1, not_taken=1, cyc_branch=3),
 *   inst_count=8, cyc_total=14
 */
static int test_unit_cycle_model(struct RISC *risc) {
  const uint32_t code[] = {
    enc_reg(OP_ADD, 2, 0, 1),
    enc_reg(OP_SUB, 3, 2, 1),
    enc_reg(OP_MUL, 4, 2, 1),
    enc_stw(4, 5, 0),
    enc_ldw(6, 5, 0),
    enc_reg(OP_SUB, 7, 6, 4),
    enc_br(COND_NE, 1),
    enc_br(COND_EQ, 1),
    enc_imm(OP_ADD, 0, 0, 99),
  };
  const uint32_t base_pc = 0x100;
  const uint32_t data_addr = 0x2000;

  load_program(risc, base_pc, code, sizeof(code) / sizeof(code[0]));
  risc_set_reg(risc, 0, 10);
  risc_set_reg(risc, 1, 3);
  risc_set_reg(risc, 5, data_addr);
  risc_set_pc(risc, base_pc);
  risc_profile_reset(risc);

  if (risc_run_until_pc(risc, base_pc + 9, 100) != 0) {
    fprintf(stderr, "FAIL: unit test timed out\n");
    return 1;
  }

  struct RISC_Profile p = risc_profile_get(risc);
  print_profile("unit_cycle_model", &p);

  int errs = 0;
  errs += verify_eq("R2", risc_get_reg(risc, 2), 13);
  errs += verify_eq("R3", risc_get_reg(risc, 3), 10);
  errs += verify_eq("R4", risc_get_reg(risc, 4), 39);
  errs += verify_eq("R6", risc_get_reg(risc, 6), 39);
  errs += verify_eq("mem[data_addr]", risc_read_ram_word(risc, data_addr), 39);
  errs += verify_eq("alu_ops", p.alu_ops, 3);
  errs += verify_eq("cyc_alu", p.cyc_alu, 3);
  errs += verify_eq("mul_ops", p.mul_ops, 1);
  errs += verify_eq("cyc_mul", p.cyc_mul, 4);
  errs += verify_eq("ldst_ops", p.ldst_ops, 2);
  errs += verify_eq("cyc_ldst", p.cyc_ldst, 4);
  errs += verify_eq("branch_ops", p.branch_ops, 2);
  errs += verify_eq("branch_taken", p.branch_taken, 1);
  errs += verify_eq("branch_not_taken", p.branch_not_taken, 1);
  errs += verify_eq("cyc_branch", p.cyc_branch, 3);
  errs += verify_eq("other_ops", p.other_ops, 0);
  errs += verify_eq("inst_count", p.inst_count, 8);
  errs += verify_eq("cyc_total", p.cyc_total, 14);
  return errs;
}

/*
 * Test 2: Smoke comparison of 8-element dot product:
 *   baseline_mac:        uses RISC5 MUL per element
 *   ternary_matmul_free: uses conditional ADD / SUB / skip (zero MUL)
 */
static int test_dot_smoke(struct RISC *risc) {
  const int32_t x[8] = {3, -2, 5, 7, -4, 1, 6, -3};
  const int32_t w[8] = {1, 0, -1, 1, 0, 1, -1, -1};
  int32_t expected_sum = 0;
  for (int i = 0; i < 8; i++) expected_sum += x[i] * w[i];

  const uint32_t x_addr = 0x3000;
  const uint32_t w_addr = 0x3100;
  for (int i = 0; i < 8; i++) {
    risc_write_ram_word(risc, x_addr + (uint32_t)(i * 4), (uint32_t)x[i]);
    risc_write_ram_word(risc, w_addr + (uint32_t)(i * 4), (uint32_t)w[i]);
  }

  /* baseline_mac: R0=acc, R1=x_ptr, R2=w_ptr, R3=count, R4=xi, R5=wi, R6=prod */
  const uint32_t mac_code[] = {
    enc_ldw(4, 1, 0),          // 0: LDW R4, [R1]
    enc_ldw(5, 2, 0),          // 1: LDW R5, [R2]
    enc_reg(OP_MUL, 6, 4, 5),  // 2: MUL R6, R4, R5
    enc_reg(OP_ADD, 0, 0, 6),  // 3: ADD R0, R0, R6
    enc_imm(OP_ADD, 1, 1, 4),  // 4: ADD R1, R1, 4
    enc_imm(OP_ADD, 2, 2, 4),  // 5: ADD R2, R2, 4
    enc_imm(OP_SUB, 3, 3, 1),  // 6: SUB R3, R3, 1
    enc_br(COND_NE, -8),       // 7: BNE 0 (PC already 8, 8-8=0)
  };
  const uint32_t mac_pc = 0x400;
  load_program(risc, mac_pc, mac_code, sizeof(mac_code) / sizeof(mac_code[0]));
  risc_set_reg(risc, 0, 0);
  risc_set_reg(risc, 1, x_addr);
  risc_set_reg(risc, 2, w_addr);
  risc_set_reg(risc, 3, 8);
  risc_set_pc(risc, mac_pc);
  risc_profile_reset(risc);
  if (risc_run_until_pc(risc, mac_pc + 8, 500) != 0) {
    fprintf(stderr, "FAIL: mac smoke timed out\n");
    return 1;
  }
  struct RISC_Profile p_mac = risc_profile_get(risc);
  uint32_t mac_res = risc_get_reg(risc, 0);
  print_profile("smoke_baseline_mac", &p_mac);

  /* ternary_matmul_free: R0=acc, R1=x_ptr, R2=w_ptr, R3=count, R4=xi, R5=wi */
  const uint32_t tern_code[] = {
    enc_ldw(5, 2, 0),          // 0: LDW R5, [R2]  (sets N/Z from w[i])
    enc_br(COND_EQ, 6),        // 1: BEQ -> 8      (skip zero weight)
    enc_ldw(4, 1, 0),          // 2: LDW R4, [R1]  (load x[i])
    enc_imm(OP_SUB, 6, 5, 0),  // 3: SUB R6, R5, 0 (restore N/Z from w[i])
    enc_br(COND_LT, 2),        // 4: BLT -> 7      (negative weight -> sub)
    enc_reg(OP_ADD, 0, 0, 4),  // 5: ADD R0, R0, R4
    enc_br(COND_AL, 1),        // 6: B   -> 8
    enc_reg(OP_SUB, 0, 0, 4),  // 7: SUB R0, R0, R4
    enc_imm(OP_ADD, 1, 1, 4),  // 8: ADD R1, R1, 4
    enc_imm(OP_ADD, 2, 2, 4),  // 9: ADD R2, R2, 4
    enc_imm(OP_SUB, 3, 3, 1),  // 10: SUB R3, R3, 1
    enc_br(COND_NE, -12),      // 11: BNE 0 (PC already 12, 12-12=0)
  };
  const uint32_t tern_pc = 0x500;
  load_program(risc, tern_pc, tern_code, sizeof(tern_code) / sizeof(tern_code[0]));
  risc_set_reg(risc, 0, 0);
  risc_set_reg(risc, 1, x_addr);
  risc_set_reg(risc, 2, w_addr);
  risc_set_reg(risc, 3, 8);
  risc_set_pc(risc, tern_pc);
  risc_profile_reset(risc);
  if (risc_run_until_pc(risc, tern_pc + 12, 500) != 0) {
    fprintf(stderr, "FAIL: ternary smoke timed out\n");
    return 1;
  }
  struct RISC_Profile p_tern = risc_profile_get(risc);
  uint32_t tern_res = risc_get_reg(risc, 0);
  print_profile("smoke_ternary_matmul_free", &p_tern);

  int errs = 0;
  errs += verify_eq("mac_dot_result", mac_res, (uint32_t)expected_sum);
  errs += verify_eq("ternary_dot_result", tern_res, (uint32_t)expected_sum);
  errs += verify_eq("mac_mul_ops", p_mac.mul_ops, 8);
  errs += verify_eq("ternary_mul_ops", p_tern.mul_ops, 0);
  return errs;
}

int main(int argc, char *argv[]) {
  const char *out_json = (argc > 1) ? argv[1] : "results/emu_profile.json";
  struct RISC *risc = risc_new();
  if (!risc) {
    fprintf(stderr, "Failed to allocate RISC emulator\n");
    return 1;
  }

  int errs = 0;
  errs += test_unit_cycle_model(risc);
  errs += test_dot_smoke(risc);

  if (risc_profile_dump_json(risc, out_json) != 0) {
    fprintf(stderr, "FAIL: could not write %s\n", out_json);
    errs++;
  } else {
    printf("Dumped emulator profile to %s\n", out_json);
  }

  if (errs == 0) {
    printf("PHASE 1 VERIFICATION: PASS\n");
    return 0;
  }
  printf("PHASE 1 VERIFICATION: FAIL (%d errors)\n", errs);
  return 1;
}
