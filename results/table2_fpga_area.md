# Table 2: FPGA Area & Timing Co-Design (Lattice ECP5, Yosys)

| Core | LUT4 | FF | BRAM (DP16KD) | DSP (MULT18X18D) | Total Cells | Fmax_MHz | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `top_baseline` | 3035 | 580 | 0 | 3 | 4703 | 54.00 | RISC5 subset + 32-bit signed MAC (DSP) |
| `top_ternary` | 3050 | 580 | 0 | 0 | 4720 | 63.17 | RISC5 subset + 2-bit {-1,0,+1} ADD/SUB/skip (0 DSP) |

Yosys: `Yosys 0.72+141 (git sha1 af1f8ac0d, Release, GNU /usr/bin/x86_64-w64-mingw32-g++ 15.2.1)`
nextpnr-ecp5: `"nextpnr-ecp5" -- Next Generation Place and Route (Version nextpnr-0.11.1-247-g1d2a4934)` (device: ECP5-25K `CABGA381`, target: 25 MHz, `--lpf-allow-unconstrained`)
