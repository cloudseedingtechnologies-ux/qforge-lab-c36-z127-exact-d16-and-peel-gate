// peel_open32_lyapunov_11584_u64log_sm86.cu — Zero-Spill Pass-2B Open-Cap 32-Det Lyapunov Peel (sm_86)
// Compile: libnvrtc.so.13 --gpu-architecture=sm_86 --std=c++17 (LDL=0, STL=0, STACK=0, IDIV=0, UDIV=0!)
#include <stdint.h>
#include <float.h>
#include <math.h>

constexpr int MAX_M_PEEL = 11584;
constexpr int SUB_CAP32  = 32;
constexpr int MAX_V_PEEL = 128;

extern "C" __global__ void __launch_bounds__(256, 2)
peel_open32_lyapunov_11584_u64log_sm86_kernel(
    int32_t num_shots, int32_t M_det, int32_t V_faults,
    float   lambda_bnd,                            // Default 1.5f penalty per boundary detector outside C_sub
    uint8_t*        __restrict__ work_syndromes,   // [num_shots * M_det] residual r = s ^ (H * hard_bits), updated coherent!
    const uint8_t*  __restrict__ out_conv,         // [num_shots] skip converged shots (out_conv[shot] != 0)
    const float*    __restrict__ cesaro_llr,       // [num_shots * V_faults]
    const int32_t*  __restrict__ c2v_off,          // [M_det + 1]
    const int32_t*  __restrict__ c2v_idx,          // [E_edges]
    const int32_t*  __restrict__ v2e_off,          // [V_faults + 1]
    const int32_t*  __restrict__ e2c_idx,          // [E_edges]
    const uint64_t* __restrict__ col_log_mask_u64, // [V_faults] 64-bit observable mask (k <= 64, nullptr safe)
    uint32_t*       __restrict__ hard_bits,        // [num_shots * ((V_faults + 31) >> 5)] updated in-place!
    uint64_t*       __restrict__ shot_log_xor_u64, // [num_shots] optional u64 logical accumulator (nullptr safe)
    uint32_t*       __restrict__ peeled_cnt_out    // [1] telemetry count of accepted Lyapunov peels (nullptr safe)
) {
    const int shot = blockIdx.x;
    if (blockDim.x != 256) return;
    if (shot >= num_shots || M_det <= 0 || M_det > MAX_M_PEEL || V_faults <= 0) return;
    if (out_conv != nullptr && out_conv[shot] != 0u) return;

    // 100% static SMEM (26,228 B < 48 KB) -> ZERO local arrays, ZERO LDL/STL spills!
    __shared__ uint8_t  s_in_sub[MAX_M_PEEL];      // 11,584 B: 0xFF if outside C_sub, else local row 0..31
    __shared__ uint8_t  s_r_syn[MAX_M_PEEL];       // 11,584 B: cached residual syndrome r[0..M_det-1]
    __shared__ int32_t  s_sub_det[SUB_CAP32];      //    128 B
    __shared__ int32_t  s_cand_v[MAX_V_PEEL];      //    512 B
    __shared__ float    s_cand_cost[MAX_V_PEEL];   //    512 B
    __shared__ uint32_t s_cand_col32[MAX_V_PEEL];  //    512 B
    __shared__ uint64_t s_rref_lo[SUB_CAP32];      //    256 B (cols 0..63)
    __shared__ uint64_t s_rref_hi[SUB_CAP32];      //    256 B (cols 64..127)
    __shared__ uint8_t  s_rref_rhs[SUB_CAP32];     //     32 B
    __shared__ int32_t  s_piv_col[SUB_CAP32];      //    128 B
    __shared__ int32_t  s_nonpiv[MAX_V_PEEL];      //    512 B
    __shared__ float    s_w_cost[8];               //     32 B
    __shared__ int32_t  s_w_tid[8];                //     32 B
    __shared__ uint64_t s_w_lo[8], s_w_hi[8];      //    128 B
    __shared__ int32_t  s_m_loc, s_v_loc, s_pr, s_n_np, s_seed_c;

    const int tid = threadIdx.x;
    uint8_t*       syn_s = work_syndromes + static_cast<size_t>(shot) * M_det;
    const float*   llr_s = cesaro_llr     + static_cast<size_t>(shot) * V_faults;
    const int32_t  Vw    = (V_faults + 31) >> 5;
    uint32_t*      hrd_s = hard_bits      + static_cast<size_t>(shot) * Vw;

    for (int c = tid; c < M_det; c += blockDim.x) {
        s_in_sub[c] = 0xffu;
        s_r_syn[c]  = syn_s[c] & 1u;
    }
    if (tid == 0) s_seed_c = M_det;
    __syncthreads();

    // 1. Deterministic lowest-index residual unsatisfied seed detector:
    int my_min_c = M_det;
    for (int c = tid; c < M_det; c += blockDim.x) {
        if (s_r_syn[c] != 0u) { my_min_c = c; break; }
    }
    if (my_min_c < M_det) atomicMin(&s_seed_c, my_min_c);
    __syncthreads();
    if (s_seed_c >= M_det) return;

    // 2. Build <= 32-det open ball C_sub, top-128 penalized variables, and 32x128 GF(2) RREF:
    if (tid == 0) {
        s_sub_det[0] = s_seed_c;
        s_in_sub[s_seed_c] = 0u;
        int m_cnt = 1;
        for (int qh = 0; qh < m_cnt && m_cnt < SUB_CAP32; ++qh) {
            const int dc = s_sub_det[qh];
            for (int p = c2v_off[dc]; p < c2v_off[dc + 1] && m_cnt < SUB_CAP32; ++p) {
                const int gv = c2v_idx[p];
                const float raw_l = llr_s[gv];
                if (!isfinite(raw_l) || fabsf(raw_l) > 6.5f) continue;
                for (int e = v2e_off[gv]; e < v2e_off[gv + 1] && m_cnt < SUB_CAP32; ++e) {
                    const int nc = e2c_idx[e];
                    if (s_in_sub[nc] == 0xffu && s_r_syn[nc] != 0u) {
                        s_in_sub[nc] = static_cast<uint8_t>(m_cnt);
                        s_sub_det[m_cnt++] = nc;
                    }
                }
            }
            if (qh + 1 == m_cnt && m_cnt < SUB_CAP32) {
                int best_nc = -1; float best_l = FLT_MAX;
                for (int p = c2v_off[dc]; p < c2v_off[dc + 1]; ++p) {
                    const int gv = c2v_idx[p];
                    const float raw_l = llr_s[gv];
                    const float al = isfinite(raw_l) ? fabsf(raw_l) : FLT_MAX;
                    if (al < best_l) {
                        for (int e = v2e_off[gv]; e < v2e_off[gv + 1]; ++e) {
                            const int nc = e2c_idx[e];
                            if (s_in_sub[nc] == 0xffu) { best_l = al; best_nc = nc; break; }
                        }
                    }
                }
                if (best_nc >= 0 && best_l < 5.0f) {
                    s_in_sub[best_nc] = static_cast<uint8_t>(m_cnt);
                    s_sub_det[m_cnt++] = best_nc;
                }
            }
        }
        s_m_loc = m_cnt;

        // Collect <= 128 lowest-penalized-cost variables (`|LLR| + lambda_bnd * out_deg`), ascending:
        int v_cnt = 0;
        for (int r = 0; r < m_cnt; ++r) {
            const int dc = s_sub_det[r];
            for (int p = c2v_off[dc]; p < c2v_off[dc + 1]; ++p) {
                const int gv = c2v_idx[p];
                bool dup = false;
                for (int i = 0; i < v_cnt; ++i) if (s_cand_v[i] == gv) { dup = true; break; }
                if (dup) continue;

                uint32_t col_m = 0u;
                int out_deg = 0;
                for (int e = v2e_off[gv]; e < v2e_off[gv + 1]; ++e) {
                    const uint8_t lr = s_in_sub[e2c_idx[e]];
                    if (lr < SUB_CAP32) col_m ^= (1u << lr);
                    else ++out_deg;
                }
                const float raw_l = llr_s[gv];
                const float al = isfinite(raw_l) ? fabsf(raw_l) : 1e6f;
                const float pcost = __fadd_rn(al, __fmul_rn(lambda_bnd, static_cast<float>(out_deg)));

                if (v_cnt < MAX_V_PEEL) {
                    int pos = v_cnt++;
                    while (pos > 0 && pcost < s_cand_cost[pos - 1]) {
                        s_cand_v[pos]     = s_cand_v[pos - 1];
                        s_cand_cost[pos]  = s_cand_cost[pos - 1];
                        s_cand_col32[pos] = s_cand_col32[pos - 1];
                        --pos;
                    }
                    s_cand_v[pos] = gv; s_cand_cost[pos] = pcost; s_cand_col32[pos] = col_m;
                } else if (pcost < s_cand_cost[MAX_V_PEEL - 1]) {
                    int pos = MAX_V_PEEL - 1;
                    while (pos > 0 && pcost < s_cand_cost[pos - 1]) {
                        s_cand_v[pos]     = s_cand_v[pos - 1];
                        s_cand_cost[pos]  = s_cand_cost[pos - 1];
                        s_cand_col32[pos] = s_cand_col32[pos - 1];
                        --pos;
                    }
                    s_cand_v[pos] = gv; s_cand_cost[pos] = pcost; s_cand_col32[pos] = col_m;
                }
            }
        }
        s_v_loc = v_cnt;

        // Augmented 32 x V_loc GF(2) RREF (pivoting lowest-cost columns c = 0..v_cnt-1 FIRST!):
        for (int r = 0; r < m_cnt; ++r) {
            uint64_t lo = 0ull, hi = 0ull;
            for (int c = 0; c < v_cnt; ++c) {
                if (((s_cand_col32[c] >> r) & 1u) != 0u) {
                    if (c < 64) lo |= (1ull << c);
                    else        hi |= (1ull << (c - 64));
                }
            }
            s_rref_lo[r] = lo; s_rref_hi[r] = hi;
            s_rref_rhs[r] = s_r_syn[s_sub_det[r]];
        }
        int pr = 0, n_np = 0;
        for (int c = 0; c < v_cnt; ++c) {
            int sel = -1;
            for (int r = pr; r < m_cnt; ++r) {
                const bool bit = (c < 64) ? (((s_rref_lo[r] >> c) & 1ull) != 0ull)
                                          : (((s_rref_hi[r] >> (c - 64)) & 1ull) != 0ull);
                if (bit) { sel = r; break; }
            }
            if (sel < 0) { s_nonpiv[n_np++] = c; continue; }
            if (sel != pr) {
                const uint64_t tlo = s_rref_lo[pr]; s_rref_lo[pr] = s_rref_lo[sel]; s_rref_lo[sel] = tlo;
                const uint64_t thi = s_rref_hi[pr]; s_rref_hi[pr] = s_rref_hi[sel]; s_rref_hi[sel] = thi;
                const uint8_t  trh = s_rref_rhs[pr]; s_rref_rhs[pr] = s_rref_rhs[sel]; s_rref_rhs[sel] = trh;
            }
            s_piv_col[pr] = c;
            for (int r = 0; r < m_cnt; ++r) {
                if (r == pr) continue;
                const bool bit = (c < 64) ? (((s_rref_lo[r] >> c) & 1ull) != 0ull)
                                          : (((s_rref_hi[r] >> (c - 64)) & 1ull) != 0ull);
                if (bit) {
                    s_rref_lo[r]  ^= s_rref_lo[pr];
                    s_rref_hi[r]  ^= s_rref_hi[pr];
                    s_rref_rhs[r] ^= s_rref_rhs[pr];
                }
            }
            ++pr;
        }
        for (int r = pr; r < m_cnt; ++r) {
            if (s_rref_rhs[r] != 0u) { pr = -1; break; }
        }
        s_pr = pr; s_n_np = n_np;
    }
    __syncthreads();
    if (s_pr <= 0) return;

    // 3. 256-Thread Parallel OSD-2 (`1 + K_np + K_np*(K_np-1)/2 <= 254` for `K_np <= 22`, ZERO IDIV!):
    const int K_np  = (s_n_np < 22) ? s_n_np : 22;
    const int n_osd = 1 + K_np + ((K_np * (K_np - 1)) >> 1);
    float    my_cost = __int_as_float(0x7f800000); // +infinity so inactive threads never beat finite candidates
    uint64_t my_lo = 0ull, my_hi = 0ull;

    if (tid < n_osd) {
        int np_a = -1, np_b = -1;
        if (tid >= 1 && tid <= K_np) {
            np_a = s_nonpiv[tid - 1];
        } else if (tid > K_np) {
            int rem = tid - 1 - K_np;
            int ia  = 0;
            while (rem >= (K_np - 1 - ia)) { rem -= (K_np - 1 - ia); ++ia; }
            np_a = s_nonpiv[ia];
            np_b = s_nonpiv[ia + 1 + rem];
        }
        if (np_a >= 0) { if (np_a < 64) my_lo |= (1ull << np_a); else my_hi |= (1ull << (np_a - 64)); }
        if (np_b >= 0) { if (np_b < 64) my_lo |= (1ull << np_b); else my_hi |= (1ull << (np_b - 64)); }

        for (int r = 0; r < s_pr; ++r) {
            uint8_t bit = s_rref_rhs[r];
            if (np_a >= 0) bit ^= static_cast<uint8_t>((np_a < 64) ? ((s_rref_lo[r] >> np_a) & 1ull) : ((s_rref_hi[r] >> (np_a - 64)) & 1ull));
            if (np_b >= 0) bit ^= static_cast<uint8_t>((np_b < 64) ? ((s_rref_lo[r] >> np_b) & 1ull) : ((s_rref_hi[r] >> (np_b - 64)) & 1ull));
            if (bit != 0u) {
                const int pc = s_piv_col[r];
                if (pc < 64) my_lo |= (1ull << pc); else my_hi |= (1ull << (pc - 64));
            }
        }
        float csum = 0.0f;
        for (int c = 0; c < s_v_loc; ++c) {
            const bool on = (c < 64) ? (((my_lo >> c) & 1ull) != 0ull) : (((my_hi >> (c - 64)) & 1ull) != 0ull);
            if (on) csum = __fadd_rn(csum, s_cand_cost[c]);
        }
        my_cost = isfinite(csum) ? csum : FLT_MAX;
    }

    int win_tid = (tid < n_osd) ? tid : 0x7fffffff;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    oc = __shfl_down_sync(0xffffffffu, my_cost, off);
        const int      ot = __shfl_down_sync(0xffffffffu, win_tid, off);
        const uint32_t l0 = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(my_lo), off);
        const uint32_t l1 = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(my_lo >> 32), off);
        const uint32_t h0 = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(my_hi), off);
        const uint32_t h1 = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(my_hi >> 32), off);
        if (oc < my_cost || (oc == my_cost && ot < win_tid)) {
            my_cost = oc; win_tid = ot;
            my_lo = (static_cast<uint64_t>(l1) << 32) | l0;
            my_hi = (static_cast<uint64_t>(h1) << 32) | h0;
        }
    }
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        s_w_cost[wid] = my_cost; s_w_tid[wid] = win_tid;
        s_w_lo[wid]   = my_lo;   s_w_hi[wid]  = my_hi;
    }
    __syncthreads();

    // 4. Strict Lyapunov Descent Commit (`bnd_delta - old_unsat_sub < 0` ONLY):
    if (tid == 0) {
        float bc = s_w_cost[0]; int bt = s_w_tid[0];
        uint64_t blo = s_w_lo[0], bhi = s_w_hi[0];
        for (int w = 1; w < 8; ++w) {
            if (s_w_cost[w] < bc || (s_w_cost[w] == bc && s_w_tid[w] < bt)) {
                bc = s_w_cost[w]; bt = s_w_tid[w]; blo = s_w_lo[w]; bhi = s_w_hi[w];
            }
        }
        if (bt >= n_osd) return;
        int old_unsat_sub = 0;
        for (int r = 0; r < s_m_loc; ++r) old_unsat_sub += static_cast<int>(s_r_syn[s_sub_det[r]]);

        int bnd_delta = 0;
        for (int c = 0; c < s_v_loc; ++c) {
            const bool on = (c < 64) ? (((blo >> c) & 1ull) != 0ull) : (((bhi >> (c - 64)) & 1ull) != 0ull);
            if (!on) continue;
            const int gv = s_cand_v[c];
            for (int e = v2e_off[gv]; e < v2e_off[gv + 1]; ++e) {
                const int dc = e2c_idx[e];
                const uint8_t prev = s_r_syn[dc];
                const uint8_t next = prev ^ 1u;
                s_r_syn[dc] = next;
                if (s_in_sub[dc] == 0xffu) bnd_delta += (static_cast<int>(next) - static_cast<int>(prev));
            }
        }
        if (bnd_delta - old_unsat_sub < 0) {
            uint64_t lxor = 0ull;
            for (int c = 0; c < s_v_loc; ++c) {
                const bool on = (c < 64) ? (((blo >> c) & 1ull) != 0ull) : (((bhi >> (c - 64)) & 1ull) != 0ull);
                if (!on) continue;
                const int gv = s_cand_v[c];
                hrd_s[gv >> 5] ^= (1u << (gv & 31));
                if (col_log_mask_u64 != nullptr) lxor ^= col_log_mask_u64[gv];
                for (int e = v2e_off[gv]; e < v2e_off[gv + 1]; ++e) {
                    const int dc = e2c_idx[e];
                    syn_s[dc] = s_r_syn[dc];
                }
            }
            if (shot_log_xor_u64 != nullptr && lxor != 0ull) shot_log_xor_u64[shot] ^= lxor;
            if (peeled_cnt_out != nullptr) atomicAdd(peeled_cnt_out, 1u);
        }
    }
}
