#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "risc.h"

/*
 * emu_trace_gen.c — Phase 6B
 * Steps the 3 canonical RISC5 workloads through patched oberon-risc-emu/src/risc.c
 * one instruction at a time and prints golden per-step state for RTL lockstep comparison:
 *   step, pc_before, ir, pc_after, cyc_total, r0..r15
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

static void run_and_dump(struct RISC *risc, const char *out_path, uint32_t base_pc, uint32_t halt_pc) {
  FILE *fp = fopen(out_path, "w");
  if (!fp) { perror("fopen"); exit(1); }
  risc_set_pc(risc, base_pc);
  risc_profile_reset(risc);

  int step = 0;
  while (risc_get_pc(risc) != halt_pc && step < 200) {
    uint32_t pc_before = risc_get_pc(risc);
    uint32_t ir = risc_read_ram_word(risc, pc_before * 4U);
    (void)risc_run_until_pc(risc, halt_pc, 1U);
    uint32_t pc_after = risc_get_pc(risc);
    struct RISC_Profile p = risc_profile_get(risc);
    fprintf(fp, "%d %08x %08x %08x %llu",
            step, pc_before, ir, pc_after, (unsigned long long)p.cyc_total);
    for (int r = 0; r < 16; r++) {
      fprintf(fp, " %08x", risc_get_reg(risc, r));
    }
    fprintf(fp, "\n");
    step++;
  }
  fclose(fp);
  printf("[emu_trace_gen] %s: %d steps, final_pc=0x%x, final_cyc=%llu\n",
         out_path, step, risc_get_pc(risc), (unsigned long long)risc_profile_get(risc).cyc_total);
}

static void dump_unit(const char *out_path) {
  struct RISC *risc = risc_new();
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
  for (size_t i = 0; i < sizeof(code) / 4; i++)
    risc_write_ram_word(risc, (base_pc + (uint32_t)i) * 4U, code[i]);
  for (int r = 0; r < 16; r++) risc_set_reg(risc, r, 0);
  risc_set_reg(risc, 0, 10);
  risc_set_reg(risc, 1, 3);
  risc_set_reg(risc, 5, 0x2000);
  run_and_dump(risc, out_path, base_pc, base_pc + 9);
}

static void dump_mac(const char *out_path) {
  struct RISC *risc = risc_new();
  const int32_t x[8] = {3, -2, 5, 7, -4, 1, 6, -3};
  const int32_t w[8] = {1, 0, -1, 1, 0, 1, -1, -1};
  const uint32_t x_addr = 0x3000, w_addr = 0x3100;
  for (int i = 0; i < 8; i++) {
    risc_write_ram_word(risc, x_addr + (uint32_t)(i * 4), (uint32_t)x[i]);
    risc_write_ram_word(risc, w_addr + (uint32_t)(i * 4), (uint32_t)w[i]);
  }
  const uint32_t code[] = {
    enc_ldw(4, 1, 0), enc_ldw(5, 2, 0), enc_reg(OP_MUL, 6, 4, 5),
    enc_reg(OP_ADD, 0, 0, 6), enc_imm(OP_ADD, 1, 1, 4), enc_imm(OP_ADD, 2, 2, 4),
    enc_imm(OP_SUB, 3, 3, 1), enc_br(COND_NE, -8)
  };
  const uint32_t base_pc = 0x400;
  for (size_t i = 0; i < sizeof(code) / 4; i++)
    risc_write_ram_word(risc, (base_pc + (uint32_t)i) * 4U, code[i]);
  for (int r = 0; r < 16; r++) risc_set_reg(risc, r, 0);
  risc_set_reg(risc, 1, x_addr);
  risc_set_reg(risc, 2, w_addr);
  risc_set_reg(risc, 3, 8);
  run_and_dump(risc, out_path, base_pc, base_pc + 8);
}

static void dump_tern(const char *out_path) {
  struct RISC *risc = risc_new();
  const int32_t x[8] = {3, -2, 5, 7, -4, 1, 6, -3};
  const int32_t w[8] = {1, 0, -1, 1, 0, 1, -1, -1};
  const uint32_t x_addr = 0x3000, w_addr = 0x3100;
  for (int i = 0; i < 8; i++) {
    risc_write_ram_word(risc, x_addr + (uint32_t)(i * 4), (uint32_t)x[i]);
    risc_write_ram_word(risc, w_addr + (uint32_t)(i * 4), (uint32_t)w[i]);
  }
  const uint32_t code[] = {
    enc_ldw(5, 2, 0), enc_br(COND_EQ, 6), enc_ldw(4, 1, 0),
    enc_imm(OP_SUB, 6, 5, 0), enc_br(COND_LT, 2), enc_reg(OP_ADD, 0, 0, 4),
    enc_br(COND_AL, 1), enc_reg(OP_SUB, 0, 0, 4), enc_imm(OP_ADD, 1, 1, 4),
    enc_imm(OP_ADD, 2, 2, 4), enc_imm(OP_SUB, 3, 3, 1), enc_br(COND_NE, -12)
  };
  const uint32_t base_pc = 0x500;
  for (size_t i = 0; i < sizeof(code) / 4; i++)
    risc_write_ram_word(risc, (base_pc + (uint32_t)i) * 4U, code[i]);
  for (int r = 0; r < 16; r++) risc_set_reg(risc, r, 0);
  risc_set_reg(risc, 1, x_addr);
  risc_set_reg(risc, 2, w_addr);
  risc_set_reg(risc, 3, 8);
  run_and_dump(risc, out_path, base_pc, base_pc + 12);
}

int main(void) {
  dump_unit("verif/build/emu_unit.txt");
  dump_mac("verif/build/emu_mac.txt");
  dump_tern("verif/build/emu_tern.txt");
  return 0;
}
