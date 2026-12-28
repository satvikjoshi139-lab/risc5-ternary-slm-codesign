# Table 10: Compute-vs-Memory Roofline & Memory-Wall Analysis (v3 5.84M, avg ctx=128)

Assumes nominal ECP5 32-bit bus bandwidth ridge point of `~1.0 ops/byte` (scalar) to `~4.0 ops/byte` (TMAC.x4).

| Config | Weight+Head B/tok | KV-Cache B/tok | Act B/tok | Total B/tok | Arith Ops/tok | Intensity (`ops/B`) | Regime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `baseline_int8_mac` | 5,242,880 | 792,576 | 30,720 | 6,066,176 | 10,878,976 | **1.79** | Compute-bound (scalar) |
| `ternary_scalar_packed` | 1,703,936 | 792,576 | 30,720 | 2,527,232 | 10,878,976 | **4.30** | Compute-bound (scalar) |
| `ternary_scalar_zeroskip` | 1,703,936 | 792,576 | 30,720 | 2,527,232 | 10,878,976 | **4.30** | Compute-bound (scalar) |
| `ternary_soc_tmac_x4` | 1,703,936 | 792,576 | 30,720 | 2,527,232 | 10,878,976 | **4.30** | Memory-bound (SIMD SoC) |
| `ternary_soc_tmac_x8` | 1,703,936 | 792,576 | 30,720 | 2,527,232 | 10,878,976 | **4.30** | Memory-bound (SIMD SoC) |

**Key Insight:** Packing weights from `int8` → 2-bit cuts weight traffic by **3.08×** (`5.24 MB → 1.70 MB`/tok including `int8` LM head),
raising arithmetic intensity from **`1.79 ops/B` → `4.30 ops/B`**. Once custom `TMAC.x4/x8` slashes compute cycles by **9.6×–16.0×**,
the **int8 LM head (`7.36M` cyc/tok) and KV-cache reads (`792,576 B`/tok)** become the new system bottleneck.
