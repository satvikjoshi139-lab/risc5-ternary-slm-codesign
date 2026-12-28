# Table 13: ASIC-Equivalent Area, Power, Energy & EDP (`sky130` Analytical Proxy)

> **DISCLAIMER — NOT ASIC SIGNOFF:** `openroad`, `sta`, and `sky130_fd_sc_hd` PDK are **not installed** in WSL2 Ubuntu
> (status: `BLOCKED`, see `logs/asic.log`). All numbers below are **first-order analytical proxies** derived from
> real Yosys `0.72+141` ECP5 cell counts and typical 130nm (`1.8 V`) coefficients documented in `SPEC.md` Adaptation #17.

| Config | Area (mm²) | Leakage (mW) | Dynamic (mW) | W-Load (nJ) | Unpack (nJ) | Compute (nJ) | KV-Read (nJ) | **Total E/tok (nJ)** | Delay (ms) | **EDP (nJ·ms)** | EDAP (nJ·ms·mm²) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `int8_mac_L1` | 0.2460 | 0.0037 | 0.009 | 5,662.3 | 0.0 | 4,010.8 | 951.1 | **10,624.2** | 1223.339 | **12,997,000.5** | 3,197,717.0 |
| `tern_2b_L1_zskip` | 0.2145 | 0.0032 | 0.004 | 1,415.6 | 141.6 | 322.4 | 951.1 | **2,830.6** | 763.228 | **2,160,380.7** | 463,304.4 |
| `tern_2b_L4_tmac` | 0.2329 | 0.0035 | 0.025 | 1,415.6 | 141.6 | 322.4 | 951.1 | **2,830.6** | 114.876 | **325,165.0** | 75,735.8 |
| `tern_2b_L8_tmac` | 0.2570 | 0.0039 | 0.039 | 1,415.6 | 141.6 | 322.4 | 951.1 | **2,830.6** | 72.628 | **205,579.8** | 52,826.8 |

**Proxy Energy Reduction (`int8_mac_L1` → `tern_2b_L8_tmac`):** **`3.75×`** lower energy/token (`10,624.2 → 2,830.6 nJ`), **`63.2×`** better EDP.

## Commands to Run Full OpenROAD + Sky130 Signoff in WSL2
```bash
git clone --recursive https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git
cd OpenROAD-flow-scripts && ./build_openroad.sh --local
# Synthesize fpga/top_baseline.v and fpga/soc/risc5_ternary_soc.v targeting sky130hd
```
