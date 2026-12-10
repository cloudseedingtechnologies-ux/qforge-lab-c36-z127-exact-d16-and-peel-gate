# `qforge-lab-c36-z127-exact-d16-and-peel-gate`

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live Zero-DRAT `EXACT d >= 16` Certification on `[[1778, 56, <= 64]]` (`|Aut_trans| = 127`) in `20.5s`, ISO-Clean AVX2 Hybrid Sharder, Honest `SL(2, F_5) × Z_7` Central-Involution Discovery, & Pre-Silicon Pass-2B Peel + Global-`.nv.info` 10-CUBIN Gate**

- **Hardware / Execution Scope:** `QPU = false` (100% classical CPU verification + pre-silicon `sm_86` CUBIN compilation & ELF/SASS audit on `node-b`; zero live GPU runs in this repo).
- **Strict Bound Labeling:** Every distance claim explicitly distinguishes **exhaustive `EXACT` lower bounds** (`EXACT d_Z >= 16, EXACT d_X >= 16, EXACT d >= 16`) from **heuristic `UPPER_BOUND` estimates** (`<= 64`, `<= 8`).
- **License:** MIT (`Copyright (c) 2026 Cloud Seeding Technologies`).

---

> **Update (2026-12-10).** Both candidates are now certified to `d >= 18` (`d_X, d_Z >= 18`; upper bound `<= 64`) by a C++ certifier using Lean #50 and #55. cand1 was independently rerun with identical counts, and planted weight-16 controls were caught. This is a program certificate, not a formal proof. See [qforge-lab-w36-rlayer-1155-and-z127-exact-d18](https://github.com/cloudseedingtechnologies-ux/qforge-lab-w36-rlayer-1155-and-z127-exact-d18).

## 1. Live CPU-Verified `EXACT d >= 16` on `Z127_w8_k56_5x3_{cand1, cand3}` (`exact_d16_cert/`)

Both asymmetric `5×3` Mersenne-Simplex `2BGA` codes over $G = \mathbb{Z}_{127} \rtimes_2 \mathbb{Z}_7$ (`n = 1,778`, `k = 56`, `c4 = (0, 0)`, `|Aut_trans| = 127` exact sheet-translation symmetry, heuristic upper bound `UPPER_BOUND_ref <= 64`, `kd^2/n <= 129.01`) are exhaustively certified to **`EXACT d_Z >= 16` and `EXACT d_X >= 16` (`EXACT d >= 16`)** with zero external SAT/DRAT dependencies:

| Candidate | `EXACT d_Z` | `EXACT d_X` | `EXACT d` | `UPPER_BOUND_ref` | Wall Time (8 E-cores) | Receipt |
|---|---|---|---|---|---|---|
| `Z127_w8_k56_5x3_cand1` | **`>= 16`** (`10.54s`) | **`>= 16`** (`10.05s`) | **`>= 16`** | `<= 64` | **`20.59s`** | `exact_d16_cert/wave34_z127_1778_56_cand1_exact_d16.json` |
| `Z127_w8_k56_5x3_cand3` | **`>= 16`** (`10.52s`) | **`>= 16`** (`10.06s`) | **`>= 16`** | `<= 64` | **`20.57s`** | `exact_d16_cert/wave34_z127_1778_56_cand3_exact_d16.json` |

### Algebraic & Engineering Stack
- **Lean Proof `#50` Even-Weight Parity:** Runtime verification confirms all `889` columns of `M_A` (weight `5`) and `M_B` (weight `3`) have odd Hamming weight, so every codeword has even total weight (`Wmax = 15 -> W_search = 14`, ruling out `w <= 14` proves `EXACT d >= 16`).
- **Complete `(K_A = 6, K_B = 7)` Asymmetric Split (`6 + 7 + 1 = 14`):**
  - *Branch A (`w_A = 6`, `1.41s–1.91s`):* `2^{21}` direct bucket table (`R2` sorted by `r0` descending) + `256 KB` L2 presence bitset + L2-precomputed GF(2)-linear `col_p0[7][889][2]` Sheet-0..6 incremental Simplex early-abort (`~78.5%` reject on Sheet 0 alone, `~100%` across Sheets `0..6`; full exact verification on any survivor).
  - *Branch B (`w_B <= 7`, `8.60s–8.63s`):* 256-bin radix-partitioned `R3` + 2-hash Bloom filter + `6` disjoint `140`-column infosets (`t_max <= 2`).
- **ISO C++17 `qforge_hybrid_avx2_sharder.hpp`:** Strict-aliasing-clean 32B-aligned `Avx2BitVec` (`_mm256_load_si256` / `_mm256_store_si256`) + deterministic P/E-core weighted `HybridStaticSharder` (`omp_set_dynamic(0)`, plus runtime `team_ok` and `jobs_done == num_jobs` shard-coverage assertions in every parallel region).
- **5/5 Positive Controls:** `CTRL_STAB_Z_A` (`w=8`), `CTRL_STAB_X_A` (`w=8`), `CTRL_STAB_Z_B_R2` (`w=8`), `CTRL_STAB_Z_BRANCHA_W6` (detects real weight-14 `(w_A=6, w_B=8)` 2-row stabilizer in `~0.075s`), and live inline `R3 + 2-Bloom + binary-search` self-test (`r3ST = 1` on both `Z` and `X`).

---

## 2. Honest Non-Abelian Structural Finding: `SL(2, F_5) × Z_7` (`nonabelian_odd_center_finding/`)

- `c36_sl2f5_x_z7_search.py` builds the `PSL(2, 5) ≅ SL(2, F_4)` isomorphism as a map from `SL(2, F_5)` with kernel `{±I}` (the script spot-checks 50 random products; the independent audit below checked all `14,400` pairs), full `840 × 840` CSS orthogonality checks, and an embedded 100-trial mixed-block ISD upper-bound probe.
- Across `120,000` samples (`wave34_sl2f5_x_z7_hits.json`), `SL(2, F_5) × Z_7` (`|G| = 840, n = 1,680`) produced `210` `c4 = 0` hits up to `[[1680, 58]]` (`pure_dB_ub <= 320`), **but mixed-block ISD exposed `d <= 8` (`d_Z <= 8, d_X <= 12`, `kd^2/n <= 2.21`) on ALL top-6 hits**.
- **Algebraic Root Cause:** The central involution `-I ∈ SL(2, F_5)` satisfies `(1 + (-I))^2 = 0` over `F_2`, spawning low-weight logicals. Non-abelian `G × Z_m` 2BGA searches should restrict to **odd-order centers `|Z(G)|`** (zero central involutions, e.g. `PSL(2, 7) × Z_5` or `A_5 × Z_{15}`).

---

## 3. PRE-SILICON Campaign 36 Pass-2B Peel & Hardened Global-`.nv.info` CUBIN Gate (`presilicon_peel_and_cubin_gate/`)

> **STRICTLY PRE-SILICON:** The CUDA kernel and `.cubin` below have been compiled to `sm_86`, statically audited via ELF/SASS inspection, and bit-exact validated against a CPU reference verifier. They have **not** yet been executed on live GPU silicon.

- **`peel_open32_lyapunov_11584_u64log_sm86.{cu,cubin}`:** Zero-spill Pass-2B 32-det open-cap Lyapunov peel kernel (`REG = 48`, `SHARED = 26,228 B`, `STACK = 0`, `LOCAL = 0`, `0` `LDL`/`STL`/`IDIV`/`UDIV`/`IREM`/`UREM`; hardened with `blockDim.x == 256` guard, `+inf` inactive sentinel, `isfinite` LLR sanitization, `__fadd_rn`/`__fmul_rn` 0-ULP non-FMA parity, and `^=` multigraph safety).
- **`verify_peel_open32_cpu_ref.py`:** Bit-exact CPU reference self-test verifying strict Lyapunov descent (`68 -> 0` unsat in `5` coherent peels, `log64_match = True`, negative Lyapunov rejection).
- **`cubin_abi_and_spill_gate.py` & `wave34_cubin_abi_spill_gate.json`:** Fail-closed ELF + SASS pre-flight gate parsing `.symtab` + **global `.nv.info`** (`EIATTR_FRAME_SIZE = 0x11` & `EIATTR_MIN_STACK_SIZE = 0x12`) + per-kernel `.nv.info.<k>` (`EIATTR_KPARAM_INFO = 0x17`, contiguous ordinals, monotonic offsets, `EIFMT` bounds). Audited all `10` active Campaign 36 `.cubin`s (`16 / 16` kernels ABI-matched, **`56 / 56` global `0x11`/`0x12` entries = `0`**, `nvdisasm` `0` forbidden ops; pure in-memory `--selftest` catches both global `frame=16` and global `stack=32` negative mutants).

---

## 4. Reproducible CPU-Only Verification

```bash
export CUDA_VISIBLE_DEVICES=""
# 1. Verify SHA-256 manifest:
sha256sum -c SHA256SUMS.txt

# 2. Build & run ISO-clean AVX2 Sharder self-test + Live EXACT d >= 16 certifier (~20.5s per candidate on 8 cores):
g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror -DQFORGE_SHARDER_SELFTEST \
  -x c++ exact_d16_cert/qforge_hybrid_avx2_sharder.hpp -o /path/to/out/test_hybrid_sharder
OMP_NUM_THREADS=8 /path/to/out/test_hybrid_sharder

g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror \
  exact_d16_cert/c36_z127_1778_56_exact_d16_cert.cpp -o /path/to/out/c36_z127_1778_56_exact_d16_cert
OMP_NUM_THREADS=8 /path/to/out/c36_z127_1778_56_exact_d16_cert --cand 1 --Wmax 15 --ctrl-stab \
  --json-out /path/to/out/cand1_d16.json
OMP_NUM_THREADS=8 /path/to/out/c36_z127_1778_56_exact_d16_cert --cand 3 --Wmax 15 --ctrl-stab \
  --json-out /path/to/out/cand3_d16.json

# 3. Run hardened global-.nv.info CUBIN gate (in-memory selftest + peel_open32 CUBIN) & CPU ref:
python3 -B presilicon_peel_and_cubin_gate/cubin_abi_and_spill_gate.py --selftest --require-disasm \
  presilicon_peel_and_cubin_gate/peel_open32_lyapunov_11584_u64log_sm86.cubin
python3 -B presilicon_peel_and_cubin_gate/verify_peel_open32_cpu_ref.py
```

---

## 5. Independent audit replay (node-b, CPU only, 2026-12-09)

| Check | Result |
|---|---|
| `sha256sum -c SHA256SUMS.txt` | OK (17 files incl. manifest) |
| Sharder self-test | `HYBRID_AVX2_SHARDER_SELFTEST_PASS threads=8` |
| `EXACT d >= 16`, cand1 and cand3 (rebuilt, `-Werror`) | both `EXACT d_Z >= 16`, `EXACT d_X >= 16`, 5/5 controls pass; ~32 s each on a shared 8-E-core slice; JSON identical to the shipped receipts apart from timings |
| Planted mutants | changed check matrix (`SB = {0,1,8}`) stops at the rank check; Branch A disabled stops at `CTRL_STAB_Z_A`; Branch B disabled stops at `CTRL_STAB_Z_B_R2`; `--Wmax 17` refused. None prints an EXACT verdict |
| `SL(2, F_5) × Z_7` top-6 (own re-implementation) | `14,400/14,400` homomorphism products, kernel `{±I}`, image of size 60; `k` matches all 6; CSS orthogonal; independent ISD finds `d <= 8` on all 6 |
| CUBIN gate | selftest catches both negative mutants; 10/10 cubins `CUBIN_PREFLIGHT_PASS` (16 kernels, 56 global entries = 0) |
| Independent `cuobjdump` on the peel cubin | `sm_86`, `REGCOUNT 48`, `FRAME_SIZE 0`, `MIN_STACK_SIZE 0`, 0 `LDL`/`STL`, 0 integer div/rem; 0 `LDL`/`STL` in all 10 cubins |
| Peel CPU reference | `python -B` and `python -B -O` outputs identical; `68 -> 0` in 5 peels |

## Scope and limits
- Classical computation only (`QPU = false`).
- `EXACT d >= 16` is an exhaustive lower bound; `<= 64` and the `<= 8` / `<= 12` values are upper bounds from heuristic search. The true distance of the `[[1778, 56]]` codes is not determined here.
- The peel kernel and cubins are **pre-silicon**: compiled and statically audited, never run on a GPU in this repo.

## Related repos
- [`qforge-lab-nonabelian-2bga-w8-sl2f8-z127`](https://github.com/cloudseedingtechnologies-ux/qforge-lab-nonabelian-2bga-w8-sl2f8-z127)
- [`qforge-lab-zerospill-sm86-gpu-engines`](https://github.com/cloudseedingtechnologies-ux/qforge-lab-zerospill-sm86-gpu-engines)

## License
MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Cloud Seeding Technologies.
