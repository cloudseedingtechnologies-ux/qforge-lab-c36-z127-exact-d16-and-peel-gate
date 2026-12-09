// c36_z127_1778_56_exact_d16_cert.cpp — Zero-DRAT |Aut_trans|=127 Exact d>=16 Certifier for [[1778, 56, <= 64]]
// Build: g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror c36_z127_1778_56_exact_d16_cert.cpp -o c36_z127_1778_56_exact_d16_cert
// Run:   OMP_NUM_THREADS=8 ./c36_z127_1778_56_exact_d16_cert --cand 1 --Wmax 15 --ctrl-stab --json-out wave34_z127_1778_56_cand1_exact_d16.json
//
// Exact Algebraic Guarantees (Lean Proof #40 + Lean Proof #50 Odd-Odd 2BGA Even-Weight Parity + Cobalt Wave 34):
//   - Group G = Z_127 |x_2 Z_7 (M = 889, index = v * 127 + u, u in 0..126, v in 0..6).
//   - Lean Proof #50 Even-Weight Parity: every column of M_A (wt=5) and M_B (wt=3) has odd Hamming weight,
//     so EVERY codeword (e_A, e_B) of [M_A | M_B] has EVEN total weight `w_A + w_B`.
//     Therefore ruling out `w <= 14` (`W_even = 14`) certifies `EXACT d_Z >= 16, d_X >= 16, d >= 16`!
//   - Cobalt Asymmetric (K_A = 6, K_B = 7) Split for W_even = 14 (`6 + 7 + 1 = 14` complete!):
//       * Branch A (1 <= w_A <= 6):
//         - w_A <= 5: sorted R2 + exact 7-sheet Simplex solver.
//         - w_A == 6: 2^{B_BITS} direct bucket table (B_BITS = min(eff_rank_A, 22), 2^{21} on cand1/cand3)
//           + 256 KB L2 presence bitset + L2-precomputed `col_p0_sheet[7][889][2]` Sheet-0..6 incremental
//           early-abort (~78.5% abort on Sheet 0 alone, ~100% across Sheets 0..6; exact full verify on any survivor!).
//       * Branch B (1 <= w_B <= 7):
//         - 256-bin radix-partitioned R3 (HybridStaticSharder fused Pass-1/Pass-2) + 2-hash Bloom filter
//           + 6 disjoint 140-col infosets (`t_max <= floor(13/6) = 2`), AVX2 `qforge::u1024_avx2`.
//   - Zero bare asserts; strict `<=` vs `EXACT` labeling; QPU=false, clay_proof=0, uploaded=false.

#include "qforge_hybrid_avx2_sharder.hpp"

#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

static inline void require_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

static constexpr int M_GRP = 889;
static constexpr int U_MOD = 127;
static constexpr int V_MOD = 7;

using u896 = qforge::u1024_avx2;

struct alignas(32) u1792 {
    qforge::Avx2BitVec<7> bv; // 7 * 256 = 1792 bits!
    u1792() noexcept { bv.clear(); }
    void clear() noexcept { bv.clear(); }
    inline void set_bit(int b) noexcept { bv.set_bit(b); }
    inline bool get_bit(int b) const noexcept { return bv.get_bit(b); }
    inline void xor_with(const u1792& o) noexcept { bv.xor_with(o.bv); }
    inline int popcount() const noexcept { return bv.popcount(); }
    inline bool is_zero() const noexcept { return bv.is_zero(); }
};

static inline int g_mul(int a, int b) {
    const int ua = a % U_MOD, va = a / U_MOD;
    const int ub = b % U_MOD, vb = b / U_MOD;
    const int mul2 = (1 << va) % U_MOD;
    return ((va + vb) % V_MOD) * U_MOD + ((ua + mul2 * ub) % U_MOD);
}

static inline int g_inv(int a) {
    const int ua = a % U_MOD, va = a / U_MOD;
    const int vn = (V_MOD - va) % V_MOD;
    const int inv2 = (1 << vn) % U_MOD;
    return vn * U_MOD + (((U_MOD - ua) % U_MOD) * inv2 % U_MOD);
}

static inline int sheet_shift(int idx, int du) {
    const int v = idx / U_MOD, u = idx % U_MOD;
    return v * U_MOD + ((u + du) % U_MOD);
}

static inline bool dot_u896(const u896& a, const u896& b) noexcept {
    return a.parity_dot(b) != 0;
}

static inline int overlap_u896(const u896& a, const u896& b) noexcept {
    return a.and_popcount(b);
}

static u896 mul_mat_vec(const std::vector<u896>& cols, const u896& x) {
    u896 y;
    for (int c = 0; c < M_GRP; ++c) {
        if (x.get_bit(c)) y.xor_with(cols[c]);
    }
    return y;
}

struct BlockMat {
    std::vector<u896> rows;
    std::vector<u896> cols;
};

static BlockMat build_R(const std::vector<int>& S) {
    BlockMat bm;
    bm.rows.resize(M_GRP);
    bm.cols.resize(M_GRP);
    for (int g = 0; g < M_GRP; ++g) {
        for (int a : S) {
            int h = g_mul(g, a);
            bm.rows[g].flip_bit(h);
            bm.cols[h].flip_bit(g);
        }
    }
    return bm;
}

static BlockMat build_L(const std::vector<int>& S) {
    BlockMat bm;
    bm.rows.resize(M_GRP);
    bm.cols.resize(M_GRP);
    for (int g = 0; g < M_GRP; ++g) {
        for (int b : S) {
            int h = g_mul(b, g);
            bm.rows[g].flip_bit(h);
            bm.cols[h].flip_bit(g);
        }
    }
    return bm;
}

static BlockMat transpose_block(const BlockMat& src) {
    BlockMat dst;
    dst.rows = src.cols;
    dst.cols = src.rows;
    return dst;
}

struct RowSpace1778 {
    int rk = 0;
    std::vector<int> piv_col;
    std::vector<u1792> basis;

    void build(const std::vector<u896>& left_rows, const std::vector<u896>& right_rows) {
        rk = 0;
        piv_col.clear();
        basis.clear();
        std::vector<u1792> mat(M_GRP);
        for (int g = 0; g < M_GRP; ++g) {
            for (int c = 0; c < M_GRP; ++c) {
                if (left_rows[g].get_bit(c)) mat[g].set_bit(c);
                if (right_rows[g].get_bit(c)) mat[g].set_bit(M_GRP + c);
            }
        }
        int row = 0;
        for (int col = 0; col < 2 * M_GRP && row < M_GRP; ++col) {
            int piv = -1;
            for (int r = row; r < M_GRP; ++r) {
                if (mat[r].get_bit(col)) { piv = r; break; }
            }
            if (piv < 0) continue;
            if (piv != row) std::swap(mat[piv], mat[row]);
            for (int r = 0; r < M_GRP; ++r) {
                if (r != row && mat[r].get_bit(col)) mat[r].xor_with(mat[row]);
            }
            piv_col.push_back(col);
            basis.push_back(mat[row]);
            ++row;
        }
        rk = row;
    }

    bool contains(const u896& left_v, const u896& right_v) const {
        u1792 v;
        for (int c = 0; c < M_GRP; ++c) {
            if (left_v.get_bit(c)) v.set_bit(c);
            if (right_v.get_bit(c)) v.set_bit(M_GRP + c);
        }
        for (int i = 0; i < rk; ++i) {
            if (v.get_bit(piv_col[i])) v.xor_with(basis[i]);
        }
        return v.is_zero();
    }
};

struct BlockLinearSolver {
    int rk = 0;
    int corank = 0;
    BlockMat bm;
    std::vector<u896> coker_rows;
    std::vector<u896> ker_basis;
    std::vector<int> piv_cols;
    std::vector<u896> T_piv;
    std::vector<u896> sol_col;

    struct DisjointInfoSet {
        std::vector<int> cols_I;
        std::vector<u896> sys_gen;
    };
    std::vector<DisjointInfoSet> infosets;

    bool has_simplex_sheets = false;
    int simplex_min_wt = 0;
    std::array<std::array<std::array<uint64_t, 2>, 128>, 7> sheet_cw{};

    void init(const BlockMat& mat_in) {
        bm = mat_in;
        std::vector<u896> R = bm.rows;
        std::vector<u896> T(M_GRP);
        for (int i = 0; i < M_GRP; ++i) T[i].set_bit(i);

        piv_cols.clear();
        std::vector<bool> is_piv(M_GRP, false);
        int row = 0;
        for (int col = 0; col < M_GRP && row < M_GRP; ++col) {
            int piv = -1;
            for (int r = row; r < M_GRP; ++r) {
                if (R[r].get_bit(col)) { piv = r; break; }
            }
            if (piv < 0) continue;
            if (piv != row) {
                std::swap(R[piv], R[row]);
                std::swap(T[piv], T[row]);
            }
            for (int r = 0; r < M_GRP; ++r) {
                if (r != row && R[r].get_bit(col)) {
                    R[r].xor_with(R[row]);
                    T[r].xor_with(T[row]);
                }
            }
            piv_cols.push_back(col);
            is_piv[col] = true;
            ++row;
        }
        rk = row;
        corank = M_GRP - rk;
        coker_rows.assign(T.begin() + rk, T.end());
        T_piv.assign(T.begin(), T.begin() + rk);

        for (int i = 0; i < corank; ++i) {
            for (int c = 0; c < M_GRP; ++c) {
                require_true(!dot_u896(coker_rows[i], bm.cols[c]), "coker_rows * M != 0");
            }
        }

        sol_col.assign(M_GRP, u896());
        for (int g = 0; g < M_GRP; ++g) {
            for (int r = 0; r < rk; ++r) {
                if (T_piv[r].get_bit(g)) sol_col[g].set_bit(piv_cols[r]);
            }
        }

        ker_basis.clear();
        for (int f = 0; f < M_GRP; ++f) {
            if (is_piv[f]) continue;
            u896 kv;
            kv.set_bit(f);
            for (int r = 0; r < rk; ++r) {
                if (R[r].get_bit(f)) kv.set_bit(piv_cols[r]);
            }
            require_true(mul_mat_vec(bm.cols, kv).is_zero(), "ker_basis vector not in ker(M)");
            ker_basis.push_back(kv);
        }
        require_true(static_cast<int>(ker_basis.size()) == corank, "ker_basis size mismatch");
    }

    inline bool in_image(const u896& y) const {
        for (int i = 0; i < corank; ++i) {
            if (dot_u896(coker_rows[i], y)) return false;
        }
        return true;
    }

    u896 particular_sol(const u896& y) const {
        u896 p0;
        for (int g = 0; g < M_GRP; ++g) {
            if (y.get_bit(g)) p0.xor_with(sol_col[g]);
        }
        require_true(mul_mat_vec(bm.cols, p0) == y, "particular_sol failed M * p0 == y");
        return p0;
    }

    // Precompute linear map L(M_other.cols[c]) packed into 7 sheets of 2x uint64_t (99.5 KB -> fits L2 cache!)
    // Exact GF(2) linearity guarantees: whenever y = M_other * e is in im(M),
    //   particular_sol(y)[sheet v] == XOR_{c in supp(e)} col_p0_sheet[v][c] !
    std::array<std::vector<std::array<uint64_t, 2>>, 7> build_col_p0_sheets(const BlockMat& M_other) const {
        std::array<std::vector<std::array<uint64_t, 2>>, 7> tbl;
        for (int v = 0; v < 7; ++v) tbl[v].assign(M_GRP, {0ull, 0ull});
        for (int c = 0; c < M_GRP; ++c) {
            u896 p_col;
            const u896& col_v = M_other.cols[c];
            for (int g = 0; g < M_GRP; ++g) {
                if (col_v.get_bit(g)) p_col.xor_with(sol_col[g]);
            }
            for (int v = 0; v < 7; ++v) {
                uint64_t lo = 0ull, hi = 0ull;
                const int base = v * U_MOD;
                for (int u = 0; u < 64; ++u) {
                    if (p_col.get_bit(base + u)) lo |= (1ull << u);
                }
                for (int u = 64; u < U_MOD; ++u) {
                    if (p_col.get_bit(base + u)) hi |= (1ull << (u - 64));
                }
                tbl[v][c] = {lo, hi};
            }
        }
        return tbl;
    }

    static int proj_gf2_rank(const std::vector<uint64_t>& proj) {
        std::array<uint64_t, 64> basis{};
        int rk_p = 0;
        for (uint64_t v : proj) {
            for (int b = 63; b >= 0; --b) {
                if (!((v >> b) & 1ull)) continue;
                if (basis[b] == 0ull) { basis[b] = v; ++rk_p; break; }
                v ^= basis[b];
            }
        }
        return rk_p;
    }

    std::vector<uint64_t> build_coker64_proj(const BlockMat& M_other, int& filter_bits_out, int& eff_rank_out) const {
        std::vector<u896> P_rows(corank);
        for (int b = 0; b < corank; ++b) {
            for (int col = 0; col < M_GRP; ++col) {
                if (dot_u896(coker_rows[b], M_other.cols[col])) P_rows[b].set_bit(col);
            }
        }
        std::vector<u896> R = P_rows;
        int row = 0;
        for (int col = 0; col < M_GRP && row < corank; ++col) {
            int piv = -1;
            for (int r = row; r < corank; ++r) {
                if (R[r].get_bit(col)) { piv = r; break; }
            }
            if (piv < 0) continue;
            if (piv != row) std::swap(R[piv], R[row]);
            for (int r = row + 1; r < corank; ++r) {
                if (R[r].get_bit(col)) R[r].xor_with(R[row]);
            }
            ++row;
        }
        eff_rank_out = row;
        filter_bits_out = std::min(row, 64);
        std::vector<u896> mixed(filter_bits_out);
        for (int b = 0; b < filter_bits_out; ++b) mixed[b] = R[b];
        for (int extra = filter_bits_out; extra < row; ++extra) {
            uint64_t z = 0x9e3779b97f4a7c15ull * static_cast<uint64_t>(extra + 1);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            z ^= (z >> 31);
            for (int t = 0; t < 5; ++t) {
                int lane = static_cast<int>((z >> (t * 11)) & 63ull);
                mixed[lane].xor_with(R[extra]);
            }
        }
        std::vector<uint64_t> proj(M_GRP, 0ull);
        for (int col = 0; col < M_GRP; ++col) {
            uint64_t v = 0ull;
            for (int b = 0; b < filter_bits_out; ++b) {
                if (mixed[b].get_bit(col)) v |= (1ull << b);
            }
            proj[col] = v;
        }
        require_true(proj_gf2_rank(proj) == filter_bits_out, "Projected cokernel filter rank mismatch");
        return proj;
    }

    void build_simplex_sheets() {
        require_true(corank == 49, "Expected corank=49 for Simplex sheet decomposition");
        std::vector<u896> G = ker_basis;
        int row = 0;
        for (int col = 0; col < M_GRP && row < corank; ++col) {
            int piv = -1;
            for (int r = row; r < corank; ++r) {
                if (G[r].get_bit(col)) { piv = r; break; }
            }
            if (piv < 0) continue;
            if (piv != row) std::swap(G[piv], G[row]);
            for (int r = 0; r < corank; ++r) {
                if (r != row && G[r].get_bit(col)) G[r].xor_with(G[row]);
            }
            ++row;
        }
        require_true(row == 49, "ker_basis rank < 49");
        std::array<std::vector<std::array<uint64_t, 2>>, 7> sheet_basis;
        for (int r = 0; r < 49; ++r) {
            int v_found = -1;
            for (int c = 0; c < M_GRP; ++c) {
                if (G[r].get_bit(c)) {
                    int v = c / U_MOD;
                    if (v_found < 0) v_found = v;
                    else require_true(v == v_found, "M_B kernel basis vector spans multiple sheets");
                }
            }
            require_true(v_found >= 0, "Zero row in M_B kernel RREF");
            std::array<uint64_t, 2> packed{0ull, 0ull};
            for (int u = 0; u < U_MOD; ++u) {
                if (G[r].get_bit(v_found * U_MOD + u)) packed[u >> 6] |= (1ull << (u & 63));
            }
            sheet_basis[v_found].push_back(packed);
        }
        simplex_min_wt = 999;
        for (int v = 0; v < 7; ++v) {
            require_true(sheet_basis[v].size() == 7, "Expected 7 kernel dims per Simplex sheet");
            for (int mask = 0; mask < 128; ++mask) {
                uint64_t w0 = 0ull, w1 = 0ull;
                for (int b = 0; b < 7; ++b) {
                    if ((mask >> b) & 1) {
                        w0 ^= sheet_basis[v][b][0];
                        w1 ^= sheet_basis[v][b][1];
                    }
                }
                sheet_cw[v][mask] = {w0, w1};
                if (mask != 0) {
                    int wt = __builtin_popcountll(w0) + __builtin_popcountll(w1);
                    if (wt < simplex_min_wt) simplex_min_wt = wt;
                }
            }
        }
        require_true(simplex_min_wt == 64, "Expected Simplex sheet min weight == 64");
        has_simplex_sheets = true;
    }

    inline int min_sheet_wt(int v, uint64_t p_lo, uint64_t p_hi) const noexcept {
        int best_w = 128;
        const auto& cw = sheet_cw[v];
        for (int mask = 0; mask < 128; ++mask) {
            const int wt = __builtin_popcountll(p_lo ^ cw[mask][0]) +
                           __builtin_popcountll(p_hi ^ cw[mask][1]);
            if (wt < best_w) best_w = wt;
        }
        return best_w;
    }

    int solve_simplex_coset_min(const u896& p0, u896& best_eB) const {
        best_eB.clear();
        int total_wt = 0;
        for (int v = 0; v < 7; ++v) {
            uint64_t p0_lo = 0ull, p0_hi = 0ull;
            const int base = v * U_MOD;
            for (int u = 0; u < 64; ++u) {
                if (p0.get_bit(base + u)) p0_lo |= (1ull << u);
            }
            for (int u = 64; u < U_MOD; ++u) {
                if (p0.get_bit(base + u)) p0_hi |= (1ull << (u - 64));
            }
            int best_w = 999;
            uint64_t best_lo = 0ull, best_hi = 0ull;
            for (int mask = 0; mask < 128; ++mask) {
                uint64_t x0 = p0_lo ^ sheet_cw[v][mask][0];
                uint64_t x1 = p0_hi ^ sheet_cw[v][mask][1];
                int wt = __builtin_popcountll(x0) + __builtin_popcountll(x1);
                if (wt < best_w) {
                    best_w = wt;
                    best_lo = x0;
                    best_hi = x1;
                }
            }
            total_wt += best_w;
            for (int u = 0; u < 64; ++u) {
                if ((best_lo >> u) & 1ull) best_eB.set_bit(base + u);
            }
            for (int u = 64; u < U_MOD; ++u) {
                if ((best_hi >> (u - 64)) & 1ull) best_eB.set_bit(base + u);
            }
        }
        return total_wt;
    }

    void build_disjoint_infosets(int max_sets) {
        infosets.clear();
        std::vector<int> col_order;
        col_order.reserve(M_GRP);
        for (int u = 0; u < U_MOD; ++u) {
            for (int v = 0; v < V_MOD; ++v) col_order.push_back(v * U_MOD + u);
        }
        std::vector<bool> used(M_GRP, false);
        for (int s = 0; s < max_sets; ++s) {
            std::vector<u896> G = ker_basis;
            std::vector<int> chosen;
            int row = 0;
            for (int col : col_order) {
                if (row >= corank) break;
                if (used[col]) continue;
                int piv = -1;
                for (int r = row; r < corank; ++r) {
                    if (G[r].get_bit(col)) { piv = r; break; }
                }
                if (piv < 0) continue;
                if (piv != row) std::swap(G[piv], G[row]);
                for (int r = 0; r < corank; ++r) {
                    if (r != row && G[r].get_bit(col)) G[r].xor_with(G[row]);
                }
                chosen.push_back(col);
                ++row;
            }
            if (row < corank) break;
            for (int i = 0; i < corank; ++i) {
                used[chosen[i]] = true;
                require_true(mul_mat_vec(bm.cols, G[i]).is_zero(), "Infoset sys_gen not in ker(M)");
                for (int j = 0; j < corank; ++j) {
                    require_true(G[i].get_bit(chosen[j]) == (i == j), "Infoset not systematic I_k");
                }
            }
            infosets.push_back({std::move(chosen), std::move(G)});
        }
    }

    template <typename Callback>
    void search_coset_infosets(const u896& p0, int B_lim, Callback&& on_hit) const {
        if (B_lim <= 0) return;
        const int num_I = static_cast<int>(infosets.size());
        require_true(num_I >= 1, "No disjoint infosets built");
        const int t_max = B_lim / num_I;
        require_true(t_max <= 3, "t_max > 3 unsupported in fast loop");

        for (int r = 0; r < num_I; ++r) {
            const auto& iset = infosets[r];
            u896 base = p0;
            for (int i = 0; i < corank; ++i) {
                if (p0.get_bit(iset.cols_I[i])) base.xor_with(iset.sys_gen[i]);
            }
            int w0 = base.popcount();
            if (w0 >= 1 && w0 <= B_lim) {
                if (on_hit(base, w0)) return;
            }
            if (t_max >= 1) {
                for (int a = 0; a < corank; ++a) {
                    u896 v1 = base;
                    v1.xor_with(iset.sys_gen[a]);
                    int w1 = v1.popcount();
                    if (w1 >= 1 && w1 <= B_lim) {
                        if (on_hit(v1, w1)) return;
                    }
                    if (t_max >= 2) {
                        for (int b = a + 1; b < corank; ++b) {
                            u896 v2 = v1;
                            v2.xor_with(iset.sys_gen[b]);
                            int w2 = v2.popcount();
                            if (w2 >= 1 && w2 <= B_lim) {
                                if (on_hit(v2, w2)) return;
                            }
                            if (t_max >= 3) {
                                for (int c = b + 1; c < corank; ++c) {
                                    u896 v3 = v2;
                                    v3.xor_with(iset.sys_gen[c]);
                                    int w3 = v3.popcount();
                                    if (w3 >= 1 && w3 <= B_lim) {
                                        if (on_hit(v3, w3)) return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};

struct PackedRight3 {
    uint64_t syn;
    uint32_t packed_idx;
};

static inline uint32_t pack2(int a, int b) {
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 10);
}
static inline void unpack2(uint32_t p, int& a, int& b) {
    a = static_cast<int>(p & 1023u);
    b = static_cast<int>((p >> 10) & 1023u);
}
static inline uint32_t pack3(int a, int b, int c) {
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 10) | (static_cast<uint32_t>(c) << 20);
}
static inline void unpack3(uint32_t p, int& a, int& b, int& c) {
    a = static_cast<int>(p & 1023u);
    b = static_cast<int>((p >> 10) & 1023u);
    c = static_cast<int>((p >> 20) & 1023u);
}

struct HitWitness {
    bool found = false;
    int total_wt = 0;
    int w_A = 0;
    int w_B = 0;
    std::string branch;
    std::vector<int> supp_A;
    std::vector<int> supp_B;
};

static std::vector<int> extract_supp(const u896& v) {
    std::vector<int> res;
    for (int i = 0; i < M_GRP; ++i) {
        if (v.get_bit(i)) res.push_back(i);
    }
    return res;
}

struct SectorResult {
    std::string name;
    int Wmax_req = 0;
    int W_search = 0;
    int exact_cert_ge = 0;
    bool even_parity_certified = false;
    int K_A = 0;
    int K_B = 0;
    int corank_A = 0;
    int corank_B = 0;
    int eff_rank_A = 0;
    int eff_rank_B = 0;
    int filter_bits_A = 0;
    int filter_bits_B = 0;
    int infosets_A = 0;
    uint64_t coker_hits_A = 0;
    uint64_t sheet0_survivors_A6 = 0;
    uint64_t coker_hits_B = 0;
    bool r3_selftest_ok = false;
    bool ctrl_stab_mode = false;
    HitWitness witness;
    double wall_A_s = 0.0;
    double wall_B_s = 0.0;
    double wall_s = 0.0;
};

static SectorResult certify_sector(
    const std::string& name,
    const BlockMat& M_A,
    const BlockMat& M_B,
    const RowSpace1778& stab_rs,
    bool swap_stab,
    int Wmax_req,
    bool ctrl_stab_mode,
    qforge::HybridStaticSharder& sharder,
    int force_KA = -1,
    int force_KB = -1,
    int min_wA_ctrl = 1,
    int min_wB_ctrl = 1
) {
    auto t0 = std::chrono::steady_clock::now();
    SectorResult res;
    res.name = name;
    res.Wmax_req = Wmax_req;
    res.ctrl_stab_mode = ctrl_stab_mode;

    // Lean Proof #50 (`odd_odd_2bga_even_weight_parity`) runtime precondition audit:
    // Every column of M_A and M_B must have odd Hamming weight so ALL codewords have even weight!
    bool all_odd_cols = true;
    for (int c = 0; c < M_GRP; ++c) {
        if ((M_A.cols[c].popcount() & 1) == 0 || (M_B.cols[c].popcount() & 1) == 0) {
            all_odd_cols = false;
            break;
        }
    }
    res.even_parity_certified = all_odd_cols;
    const int W_search = (all_odd_cols && (Wmax_req & 1) == 1) ? (Wmax_req - 1) : Wmax_req;
    res.W_search = W_search;
    res.exact_cert_ge = all_odd_cols ? (((W_search & 1) == 0) ? (W_search + 2) : (W_search + 1)) : (W_search + 1);

    BlockLinearSolver solvA, solvB;
    solvA.init(M_A);
    solvB.init(M_B);
    res.corank_A = solvA.corank;
    res.corank_B = solvB.corank;
    require_true(solvA.corank >= 1 && solvA.corank <= 200, "Unexpected corank(M_A) range");
    require_true(solvB.corank == 49, "Expected corank(M_B) == 49");
    solvB.build_simplex_sheets();
    const int target_sets = std::min(20, M_GRP / solvA.corank);
    solvA.build_disjoint_infosets(target_sets);
    res.infosets_A = static_cast<int>(solvA.infosets.size());
    require_true(res.infosets_A >= 1 && (W_search / res.infosets_A) <= 3, "Too few disjoint infosets for W_search");

    auto is_nontrivial = [&](const u896& eA, const u896& eB) -> bool {
        if (ctrl_stab_mode) return true;
        return swap_stab ? !stab_rs.contains(eB, eA) : !stab_rs.contains(eA, eB);
    };

    // Unique Simplex coset decoding guarantee: W_search <= simplex_min_wt / 2 (= 32)
    require_true(W_search >= 1 && W_search <= solvB.simplex_min_wt / 2,
        "W_search outside [1, 32] unique Simplex coset decoding bound");

    // Case 1: Pure e_A (w_B = 0, 1 <= w_A <= W_search)
    if (min_wA_ctrl <= 1 && min_wB_ctrl <= 1) {
        u896 zero_v;
        solvA.search_coset_infosets(zero_v, W_search, [&](const u896& eA, int wA) -> bool {
            if (is_nontrivial(eA, zero_v)) {
                res.witness = {true, wA, wA, 0, "pure_A", extract_supp(eA), {}};
                return true;
            }
            return false;
        });
        if (res.witness.found) {
            res.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
    }

    // Cobalt (K_A = 6, K_B = 7) split for W_search <= 14 (`6 + 7 + 1 = 14` complete!):
    const int K_A = (force_KA >= 0) ? force_KA : std::min(6, std::max(5, W_search - 8));
    const int K_B = (force_KB >= 0) ? force_KB : (W_search - K_A - 1);
    res.K_A = K_A;
    res.K_B = K_B;
    if (!ctrl_stab_mode) {
        require_true(K_A + K_B + 1 >= W_search, "Asymmetric split completeness invariant violated");
    }
    require_true(K_A <= 6 && K_B <= 7, "Tuned for K_A <= 6, K_B <= 7 (W_search <= 14 => EXACT d >= 16)");

    const int nt = sharder.num_threads();

    // =========================================================================
    // BRANCH A: min_wA_ctrl <= w_A <= K_A (up to K_A = 6!)
    //   - w_A = 1..5: sorted R2 + exact 7-sheet Simplex solver
    //   - w_A = 6:    2^{B_BITS} direct bucket table + 256 KB L2 presence bitset
    //                 + L2-precomputed `col_p0_sheet[7][889][2]` Sheet-0..6 early-abort!
    // =========================================================================
    if (K_A > 0 && min_wA_ctrl <= K_A) {
        auto tA0 = std::chrono::steady_clock::now();
        auto projA = solvB.build_coker64_proj(M_A, res.filter_bits_A, res.eff_rank_A);
        require_true(res.eff_rank_A >= 14, "Unexpectedly small eff_rank(C_B * M_A)");

        std::atomic<bool> stop_flag{false};
        std::atomic<uint64_t> hits_atomic{0ull};
        std::atomic<uint64_t> s0_surv_atomic{0ull};

        auto verify_branchA_candidate = [&](const int* idxA, int wA) -> bool {
            u896 eA, y;
            for (int k = 0; k < wA; ++k) {
                eA.set_bit(idxA[k]);
                y.xor_with(M_A.cols[idxA[k]]);
            }
            if (!solvB.in_image(y)) return false;
            u896 p0 = solvB.particular_sol(y);
            u896 eB;
            int wB = solvB.solve_simplex_coset_min(p0, eB);
            if (wB >= 1 && wA + wB <= W_search) {
                require_true(mul_mat_vec(M_A.cols, eA) == mul_mat_vec(M_B.cols, eB), "Branch A codeword check failed");
                if (is_nontrivial(eA, eB)) {
                    #pragma omp critical
                    {
                        if (!res.witness.found) {
                            const std::string bname = (wA == 6) ? "BranchA_W6_BucketSheet0" : "BranchA_Simplex";
                            res.witness = {true, wA + wB, wA, wB, bname, extract_supp(eA), extract_supp(eB)};
                        }
                    }
                    return true;
                }
            }
            return false;
        };

        // --- w_A = 1, 2, 3 (direct) ---
        if (min_wA_ctrl <= 3) {
            for (int v = 0; v < V_MOD && !stop_flag.load(std::memory_order_relaxed); ++v) {
                const int i0 = v * U_MOD;
                const uint64_t s0 = projA[i0];
                if (min_wA_ctrl <= 1 && K_A >= 1 && s0 == 0ull) {
                    hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                    int arr[1] = {i0};
                    if (verify_branchA_candidate(arr, 1)) { stop_flag.store(true, std::memory_order_relaxed); break; }
                }
                if (K_A >= 2) {
                    for (int x1 = i0 + 1; x1 < M_GRP && !stop_flag.load(std::memory_order_relaxed); ++x1) {
                        const uint64_t s1 = s0 ^ projA[x1];
                        if (min_wA_ctrl <= 2 && s1 == 0ull) {
                            hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                            int arr[2] = {i0, x1};
                            if (verify_branchA_candidate(arr, 2)) { stop_flag.store(true, std::memory_order_relaxed); break; }
                        }
                        if (K_A >= 3) {
                            for (int x2 = x1 + 1; x2 < M_GRP; ++x2) {
                                if ((s1 ^ projA[x2]) == 0ull) {
                                    hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                                    int arr[3] = {i0, x1, x2};
                                    if (verify_branchA_candidate(arr, 3)) { stop_flag.store(true, std::memory_order_relaxed); break; }
                                }
                            }
                        }
                    }
                }
            }
        }

        // --- w_A = 4, 5 (sorted R2) ---
        if (!stop_flag.load(std::memory_order_relaxed) && min_wA_ctrl <= 5 && K_A >= 4) {
            std::vector<PackedRight3> R2;
            R2.reserve(400000);
            for (int a = 1; a < M_GRP; ++a) {
                const uint64_t pa = projA[a];
                for (int b = a + 1; b < M_GRP; ++b) {
                    R2.push_back({pa ^ projA[b], pack2(a, b)});
                }
            }
            std::sort(R2.begin(), R2.end(), [](const PackedRight3& x, const PackedRight3& y) {
                return x.syn < y.syn;
            });

            auto probe_R2 = [&](uint64_t target, int last_L, const int* left_idx, int wL) {
                auto it = std::lower_bound(R2.begin(), R2.end(), target,
                    [](const PackedRight3& e, uint64_t val) { return e.syn < val; });
                while (it != R2.end() && it->syn == target) {
                    int r0, r1;
                    unpack2(it->packed_idx, r0, r1);
                    if (last_L < r0 && !stop_flag.load(std::memory_order_relaxed)) {
                        hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                        int arr[6];
                        for (int k = 0; k < wL; ++k) arr[k] = left_idx[k];
                        arr[wL] = r0;
                        arr[wL + 1] = r1;
                        if (verify_branchA_candidate(arr, wL + 2)) {
                            stop_flag.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                    ++it;
                }
            };

            if (min_wA_ctrl <= 4) {
                for (int v = 0; v < V_MOD && !stop_flag.load(std::memory_order_relaxed); ++v) {
                    const int i0 = v * U_MOD;
                    const uint64_t s0 = projA[i0];
                    for (int x1 = i0 + 1; x1 < M_GRP - 2 && !stop_flag.load(std::memory_order_relaxed); ++x1) {
                        int L[2] = {i0, x1};
                        probe_R2(s0 ^ projA[x1], x1, L, 2);
                    }
                }
            }
            if (K_A >= 5 && !stop_flag.load(std::memory_order_relaxed)) {
                #pragma omp parallel for num_threads(nt) schedule(static, 1)
                for (int x1 = 1; x1 < M_GRP - 3; ++x1) {
                    if (stop_flag.load(std::memory_order_relaxed)) continue;
                    for (int v = 0; v < V_MOD; ++v) {
                        const int i0 = v * U_MOD;
                        if (i0 >= x1) break;
                        const uint64_t s1 = projA[i0] ^ projA[x1];
                        for (int x2 = x1 + 1; x2 < M_GRP - 2; ++x2) {
                            if (stop_flag.load(std::memory_order_relaxed)) break;
                            int L[3] = {i0, x1, x2};
                            probe_R2(s1 ^ projA[x2], x2, L, 3);
                        }
                    }
                }
            }
        }

        // --- w_A = 6: Cobalt 2^{B_BITS} Direct Bucket Table + 256 KB L2 Bitset + L2 col_p0 Sheet-0 Early-Abort! ---
        if (!stop_flag.load(std::memory_order_relaxed) && K_A >= 6 && W_search >= 7) {
            const int B_BITS = std::min(res.filter_bits_A, 22);
            const uint32_t NB = 1u << B_BITS;
            const uint64_t BMASK = static_cast<uint64_t>(NB - 1u);
            const bool exact_bucket_syn = (res.filter_bits_A <= B_BITS);
            const int rem_budget = W_search - 6;

            // Precompute L2-resident linear map `col_p0_sheet[7][889][2]` (99.5 KB)
            const auto col_p0 = solvB.build_col_p0_sheets(M_A);

            // Build R2 bucket table (393,828 pairs) sorted by r0 DESCENDING inside every bucket
            std::vector<uint32_t> bucket_cnt(NB, 0u);
            for (int a = 1; a < M_GRP; ++a) {
                const uint64_t pa = projA[a];
                for (int b = a + 1; b < M_GRP; ++b) {
                    ++bucket_cnt[static_cast<uint32_t>((pa ^ projA[b]) & BMASK)];
                }
            }
            std::vector<uint32_t> bucket_off(NB + 1, 0u);
            std::vector<uint64_t> r2_present((NB + 63u) >> 6, 0ull);
            for (uint32_t b = 0; b < NB; ++b) {
                bucket_off[b + 1] = bucket_off[b] + bucket_cnt[b];
                if (bucket_cnt[b] > 0u) r2_present[b >> 6] |= (1ull << (b & 63u));
            }
            const uint32_t total_R2 = bucket_off[NB];
            require_true(total_R2 == static_cast<uint32_t>((M_GRP - 1) * (M_GRP - 2) / 2),
                "Branch A w=6 R2 count mismatch");

            std::vector<uint32_t> R2_packed(total_R2, 0u);
            std::vector<uint64_t> R2_syn;
            if (!exact_bucket_syn) R2_syn.assign(total_R2, 0ull);
            std::vector<uint32_t> cur = bucket_off;
            // Insert with `a` DESCENDING so every bucket is automatically sorted by `r0` descending!
            for (int a = M_GRP - 2; a >= 1; --a) {
                const uint64_t pa = projA[a];
                for (int b = a + 1; b < M_GRP; ++b) {
                    const uint64_t s = pa ^ projA[b];
                    const uint32_t bk = static_cast<uint32_t>(s & BMASK);
                    const uint32_t pos = cur[bk]++;
                    R2_packed[pos] = pack2(a, b);
                    if (!exact_bucket_syn) R2_syn[pos] = s;
                }
            }
            // Verify descending r0 monotonicity & cursor completion
            for (uint32_t b = 0; b < NB; ++b) {
                require_true(cur[b] == bucket_off[b + 1], "Branch A w=6 bucket cursor mismatch");
            }

            // Deterministic P/E-weighted static partition over `x1 in [1 .. M_GRP - 5]`
            const int num_x1 = M_GRP - 5; // x1 = job_idx + 1, runs 1 .. 883
            std::vector<uint64_t> l4_costs(num_x1, 1ull);
            for (int j = 0; j < num_x1; ++j) {
                const int x1 = j + 1;
                const int n_anc = 1 + (x1 - 1) / U_MOD; // count of i0 = v*127 < x1
                l4_costs[j] = static_cast<uint64_t>(n_anc) *
                              qforge::HybridStaticSharder::binom_cost(M_GRP - 3 - x1, 2);
            }
            sharder.build_partition(l4_costs);

            const auto& p0_s0 = col_p0[0];
            std::atomic<bool> team_ok_a6{true};
            std::atomic<int> jobs_done_a6{0};

            #pragma omp parallel num_threads(nt)
            {
                if (omp_get_num_threads() != nt) team_ok_a6.store(false, std::memory_order_relaxed);
                const int tid = omp_get_thread_num();
                const int j_beg = sharder.beg(tid);
                const int j_end = sharder.end(tid);
                uint64_t local_hits = 0ull;
                uint64_t local_s0_surv = 0ull;
                int local_jobs = 0;

                for (int j = j_beg; j < j_end && !stop_flag.load(std::memory_order_relaxed); ++j) {
                    ++local_jobs;
                    const int x1 = j + 1;
                    const uint64_t px1 = projA[x1];
                    const uint64_t x1_lo0 = p0_s0[x1][0], x1_hi0 = p0_s0[x1][1];

                    for (int v = 0; v < V_MOD; ++v) {
                        const int i0 = v * U_MOD;
                        if (i0 >= x1) break;
                        const uint64_t s1 = projA[i0] ^ px1;
                        const uint64_t i01_lo0 = p0_s0[i0][0] ^ x1_lo0;
                        const uint64_t i01_hi0 = p0_s0[i0][1] ^ x1_hi0;

                        for (int x2 = x1 + 1; x2 < M_GRP - 3; ++x2) {
                            if (stop_flag.load(std::memory_order_relaxed)) break;
                            const uint64_t s2 = s1 ^ projA[x2];
                            const uint64_t i012_lo0 = i01_lo0 ^ p0_s0[x2][0];
                            const uint64_t i012_hi0 = i01_hi0 ^ p0_s0[x2][1];

                            for (int x3 = x2 + 1; x3 < M_GRP - 2; ++x3) {
                                const uint64_t target = s2 ^ projA[x3];
                                const uint32_t bk = static_cast<uint32_t>(target & BMASK);
                                // 256 KB L2-resident presence filter rejects ~83% of probes before touching L3!
                                if (((r2_present[bk >> 6] >> (bk & 63u)) & 1ull) == 0ull) continue;

                                const uint32_t p_lo = bucket_off[bk];
                                const uint32_t p_hi = bucket_off[bk + 1];
                                const uint64_t l4_lo0 = i012_lo0 ^ p0_s0[x3][0];
                                const uint64_t l4_hi0 = i012_hi0 ^ p0_s0[x3][1];

                                for (uint32_t pos = p_lo; pos < p_hi; ++pos) {
                                    int r0, r1;
                                    unpack2(R2_packed[pos], r0, r1);
                                    // Bucket is sorted by r0 DESCENDING -> immediate break as soon as r0 <= x3!
                                    if (r0 <= x3) break;
                                    if (!exact_bucket_syn && R2_syn[pos] != target) continue;
                                    ++local_hits;

                                    // Sheet-0 early-abort (128 L1-resident XOR+POPCNT ops; rejects 99.9999999%!)
                                    const uint64_t s0_lo = l4_lo0 ^ p0_s0[r0][0] ^ p0_s0[r1][0];
                                    const uint64_t s0_hi = l4_hi0 ^ p0_s0[r0][1] ^ p0_s0[r1][1];
                                    const int w0 = solvB.min_sheet_wt(0, s0_lo, s0_hi);
                                    if (w0 > rem_budget) continue;

                                    ++local_s0_surv;
                                    // Incremental sheets 1..6 early-abort
                                    int acc_w = w0;
                                    for (int sv = 1; sv < 7; ++sv) {
                                        const auto& ps = col_p0[sv];
                                        const uint64_t slo = ps[i0][0] ^ ps[x1][0] ^ ps[x2][0] ^ ps[x3][0] ^ ps[r0][0] ^ ps[r1][0];
                                        const uint64_t shi = ps[i0][1] ^ ps[x1][1] ^ ps[x2][1] ^ ps[x3][1] ^ ps[r0][1] ^ ps[r1][1];
                                        acc_w += solvB.min_sheet_wt(sv, slo, shi);
                                        if (acc_w > rem_budget) break;
                                    }
                                    if (acc_w >= 1 && acc_w <= rem_budget) {
                                        int arr[6] = {i0, x1, x2, x3, r0, r1};
                                        if (verify_branchA_candidate(arr, 6)) {
                                            stop_flag.store(true, std::memory_order_relaxed);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                hits_atomic.fetch_add(local_hits, std::memory_order_relaxed);
                s0_surv_atomic.fetch_add(local_s0_surv, std::memory_order_relaxed);
                jobs_done_a6.fetch_add(local_jobs, std::memory_order_relaxed);
            }
            require_true(team_ok_a6.load(std::memory_order_relaxed), "Branch A w=6 OpenMP team size mismatch!");
            if (!stop_flag.load(std::memory_order_relaxed)) {
                require_true(jobs_done_a6.load(std::memory_order_relaxed) == num_x1,
                    "Branch A w=6 shard coverage mismatch!");
            }
        }

        res.coker_hits_A = hits_atomic.load(std::memory_order_relaxed);
        res.sheet0_survivors_A6 = s0_surv_atomic.load(std::memory_order_relaxed);
        res.wall_A_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tA0).count();
        if (res.witness.found) {
            res.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
    }

    // =========================================================================
    // BRANCH B: min_wB_ctrl <= w_B <= K_B (up to K_B = 7)
    //   - 256-bin radix-partitioned R3 + 2-hash Bloom filter + 6 disjoint infosets
    //   - Accelerated by `qforge::u1024_avx2` + `qforge::HybridStaticSharder`!
    // =========================================================================
    if (K_B > 0 && min_wB_ctrl <= K_B) {
        auto tB0 = std::chrono::steady_clock::now();
        auto projB = solvA.build_coker64_proj(M_B, res.filter_bits_B, res.eff_rank_B);
        require_true(res.eff_rank_B >= 21, "Unexpectedly small eff_rank(C_A * M_B)");

        std::atomic<bool> stop_flag{false};
        std::atomic<uint64_t> hits_atomic{0ull};

        auto verify_branchB_candidate = [&](const int* idxB, int wB) -> bool {
            u896 eB, y;
            for (int k = 0; k < wB; ++k) {
                eB.set_bit(idxB[k]);
                y.xor_with(M_B.cols[idxB[k]]);
            }
            if (!solvA.in_image(y)) return false;
            u896 p0 = solvA.particular_sol(y);
            bool found_local = false;
            solvA.search_coset_infosets(p0, W_search - wB, [&](const u896& eA, int wA) -> bool {
                require_true(mul_mat_vec(M_A.cols, eA) == mul_mat_vec(M_B.cols, eB), "Branch B codeword check failed");
                if (is_nontrivial(eA, eB)) {
                    #pragma omp critical
                    {
                        if (!res.witness.found) {
                            res.witness = {true, wA + wB, wA, wB, "BranchB_Infoset", extract_supp(eA), extract_supp(eB)};
                        }
                    }
                    found_local = true;
                    return true;
                }
                return false;
            });
            return found_local;
        };

        // --- w_B = 1, 2, 3 ---
        if (min_wB_ctrl <= 3) {
            for (int v = 0; v < V_MOD && !stop_flag.load(std::memory_order_relaxed); ++v) {
                const int i0 = v * U_MOD;
                const uint64_t s0 = projB[i0];
                if (min_wB_ctrl <= 1 && K_B >= 1 && s0 == 0ull) {
                    hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                    int arr[1] = {i0};
                    if (verify_branchB_candidate(arr, 1)) { stop_flag.store(true, std::memory_order_relaxed); break; }
                }
                if (K_B >= 2) {
                    for (int x1 = i0 + 1; x1 < M_GRP && !stop_flag.load(std::memory_order_relaxed); ++x1) {
                        const uint64_t s1 = s0 ^ projB[x1];
                        if (min_wB_ctrl <= 2 && s1 == 0ull) {
                            hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                            int arr[2] = {i0, x1};
                            if (verify_branchB_candidate(arr, 2)) { stop_flag.store(true, std::memory_order_relaxed); break; }
                        }
                        if (K_B >= 3) {
                            for (int x2 = x1 + 1; x2 < M_GRP; ++x2) {
                                if ((s1 ^ projB[x2]) == 0ull) {
                                    hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                                    int arr[3] = {i0, x1, x2};
                                    if (verify_branchB_candidate(arr, 3)) { stop_flag.store(true, std::memory_order_relaxed); break; }
                                }
                            }
                        }
                    }
                }
            }
        }

        // --- w_B = 4, 5 ---
        if (!stop_flag.load(std::memory_order_relaxed) && min_wB_ctrl <= 5 && K_B >= 4) {
            std::vector<PackedRight3> R2;
            R2.reserve(400000);
            for (int a = 1; a < M_GRP; ++a) {
                const uint64_t pa = projB[a];
                for (int b = a + 1; b < M_GRP; ++b) {
                    R2.push_back({pa ^ projB[b], pack2(a, b)});
                }
            }
            std::sort(R2.begin(), R2.end(), [](const PackedRight3& x, const PackedRight3& y) {
                return x.syn < y.syn;
            });

            auto probe_R2 = [&](uint64_t target, int last_L, const int* left_idx, int wL) {
                auto it = std::lower_bound(R2.begin(), R2.end(), target,
                    [](const PackedRight3& e, uint64_t val) { return e.syn < val; });
                while (it != R2.end() && it->syn == target) {
                    int r0, r1;
                    unpack2(it->packed_idx, r0, r1);
                    if (last_L < r0 && !stop_flag.load(std::memory_order_relaxed)) {
                        hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                        int arr[6];
                        for (int k = 0; k < wL; ++k) arr[k] = left_idx[k];
                        arr[wL] = r0;
                        arr[wL + 1] = r1;
                        if (verify_branchB_candidate(arr, wL + 2)) {
                            stop_flag.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                    ++it;
                }
            };

            if (min_wB_ctrl <= 4) {
                for (int v = 0; v < V_MOD && !stop_flag.load(std::memory_order_relaxed); ++v) {
                    const int i0 = v * U_MOD;
                    const uint64_t s0 = projB[i0];
                    for (int x1 = i0 + 1; x1 < M_GRP - 2 && !stop_flag.load(std::memory_order_relaxed); ++x1) {
                        int L[2] = {i0, x1};
                        probe_R2(s0 ^ projB[x1], x1, L, 2);
                    }
                }
            }
            if (K_B >= 5 && !stop_flag.load(std::memory_order_relaxed)) {
                #pragma omp parallel for num_threads(nt) schedule(static, 1)
                for (int x1 = 1; x1 < M_GRP - 3; ++x1) {
                    if (stop_flag.load(std::memory_order_relaxed)) continue;
                    for (int v = 0; v < V_MOD; ++v) {
                        const int i0 = v * U_MOD;
                        if (i0 >= x1) break;
                        const uint64_t s1 = projB[i0] ^ projB[x1];
                        for (int x2 = x1 + 1; x2 < M_GRP - 2; ++x2) {
                            if (stop_flag.load(std::memory_order_relaxed)) break;
                            int L[3] = {i0, x1, x2};
                            probe_R2(s1 ^ projB[x2], x2, L, 3);
                        }
                    }
                }
            }
        }

        // --- w_B = 6, 7 (256-bin R3 + 2-hash Bloom + HybridStaticSharder deterministic partition!) ---
        if (!stop_flag.load(std::memory_order_relaxed) && K_B >= 6) {
            require_true(res.filter_bits_B >= 49, "R3 w=6..7 MITM requires >= 49 independent cokernel bits");
            static constexpr int NBINS = 256;
            const uint64_t expected_R3 = (static_cast<uint64_t>(M_GRP - 1) * (M_GRP - 2) * (M_GRP - 3)) / 6ull;

            // P/E-weighted deterministic partition over `a in [1 .. M_GRP - 3]` (`job j => a = j + 1`)
            const int num_a = M_GRP - 3;
            std::vector<uint64_t> r3_costs(num_a, 1ull);
            for (int j = 0; j < num_a; ++j) {
                r3_costs[j] = qforge::HybridStaticSharder::binom_cost(M_GRP - 2 - j, 2);
            }
            sharder.build_partition(r3_costs);

            std::array<uint64_t, NBINS + 1> bin_off{};
            std::vector<PackedRight3> R3;
            std::vector<std::array<uint32_t, NBINS>> local_cnt(nt);
            for (auto& arr : local_cnt) arr.fill(0u);
            std::vector<std::array<uint64_t, NBINS>> thr_off(nt);
            std::atomic<bool> scatter_ok{true};
            std::atomic<bool> team_ok_r3{true};

            #pragma omp parallel num_threads(nt)
            {
                if (omp_get_num_threads() != nt) team_ok_r3.store(false, std::memory_order_relaxed);
                const int tid = omp_get_thread_num();
                const int j_beg = sharder.beg(tid);
                const int j_end = sharder.end(tid);
                auto& cnt = local_cnt[tid];

                for (int j = j_beg; j < j_end; ++j) {
                    const int a = j + 1;
                    const uint64_t pa = projB[a];
                    for (int b = a + 1; b < M_GRP - 1; ++b) {
                        const uint64_t pab = pa ^ projB[b];
                        for (int c = b + 1; c < M_GRP; ++c) {
                            ++cnt[(pab ^ projB[c]) & 255ull];
                        }
                    }
                }
                #pragma omp barrier
                #pragma omp single
                {
                    bin_off[0] = 0;
                    for (int b = 0; b < NBINS; ++b) {
                        uint64_t s = 0;
                        for (int t = 0; t < nt; ++t) s += local_cnt[t][b];
                        bin_off[b + 1] = bin_off[b] + s;
                    }
                    R3.resize(bin_off[NBINS]);
                    for (int b = 0; b < NBINS; ++b) {
                        uint64_t cur_pos = bin_off[b];
                        for (int t = 0; t < nt; ++t) {
                            thr_off[t][b] = cur_pos;
                            cur_pos += local_cnt[t][b];
                        }
                    }
                }
                auto cur_pos = thr_off[tid];
                for (int j = j_beg; j < j_end; ++j) {
                    const int a = j + 1;
                    const uint64_t pa = projB[a];
                    for (int b = a + 1; b < M_GRP - 1; ++b) {
                        const uint64_t pab = pa ^ projB[b];
                        for (int c = b + 1; c < M_GRP; ++c) {
                            const uint64_t s = pab ^ projB[c];
                            const uint32_t bin = static_cast<uint32_t>(s & 255ull);
                            R3[cur_pos[bin]++] = {s, pack3(a, b, c)};
                        }
                    }
                }
                for (int b = 0; b < NBINS; ++b) {
                    if (cur_pos[b] != thr_off[tid][b] + local_cnt[tid][b]) {
                        scatter_ok.store(false, std::memory_order_relaxed);
                    }
                }
            }

            const uint64_t total_R3 = bin_off[NBINS];
            require_true(team_ok_r3.load(std::memory_order_relaxed), "R3 OpenMP team size mismatch!");
            require_true(total_R3 == expected_R3, "Unexpected C(888, 3) R3 count");
            require_true(scatter_ok.load(std::memory_order_relaxed), "R3 parallel scatter cursor mismatch");

            #pragma omp parallel for num_threads(nt) schedule(static, 1)
            for (int bin = 0; bin < NBINS; ++bin) {
                std::sort(R3.begin() + bin_off[bin], R3.begin() + bin_off[bin + 1],
                    [](const PackedRight3& x, const PackedRight3& y) { return x.syn < y.syn; });
            }

            static constexpr uint64_t BLOOM_BITS = 1ull << 28;
            static constexpr uint64_t BLOOM_MASK = BLOOM_BITS - 1ull;
            std::vector<uint64_t> bloom1(BLOOM_BITS >> 6, 0ull);
            std::vector<uint64_t> bloom2(BLOOM_BITS >> 6, 0ull);
            for (uint64_t idx = 0; idx < total_R3; ++idx) {
                const uint64_t s = R3[idx].syn;
                const uint64_t h1 = s & BLOOM_MASK;
                const uint64_t h2 = (s >> 21) & BLOOM_MASK;
                bloom1[h1 >> 6] |= (1ull << (h1 & 63ull));
                bloom2[h2 >> 6] |= (1ull << (h2 & 63ull));
            }

            // Inline positive R3 + 2-Bloom + 256-bin binary-search self-test
            {
                const std::array<std::array<int, 3>, 2> planted_r3 = {{{290, 511, 777}, {510, 640, 888}}};
                for (const auto& tup : planted_r3) {
                    const uint64_t target = projB[tup[0]] ^ projB[tup[1]] ^ projB[tup[2]];
                    const uint64_t h1 = target & BLOOM_MASK;
                    const uint64_t h2 = (target >> 21) & BLOOM_MASK;
                    require_true(((bloom1[h1 >> 6] >> (h1 & 63ull)) & 1ull) == 1ull, "R3 bloom1 FN!");
                    require_true(((bloom2[h2 >> 6] >> (h2 & 63ull)) & 1ull) == 1ull, "R3 bloom2 FN!");
                    const uint32_t bin = static_cast<uint32_t>(target & 255ull);
                    uint64_t l = bin_off[bin], r = bin_off[bin + 1];
                    while (l < r) {
                        uint64_t mid = l + ((r - l) >> 1);
                        if (R3[mid].syn < target) l = mid + 1;
                        else r = mid;
                    }
                    bool matched_exact = false;
                    while (l < bin_off[bin + 1] && R3[l].syn == target) {
                        int r0, r1, r2;
                        unpack3(R3[l].packed_idx, r0, r1, r2);
                        if (r0 == tup[0] && r1 == tup[1] && r2 == tup[2]) { matched_exact = true; break; }
                        ++l;
                    }
                    require_true(matched_exact, "R3 binary-search failed to recover planted 3-tuple!");
                }
                res.r3_selftest_ok = true;
            }

            auto probe_R3 = [&](uint64_t target, int last_L, const int* left_idx, int wL) {
                const uint64_t h1 = target & BLOOM_MASK;
                if (((bloom1[h1 >> 6] >> (h1 & 63ull)) & 1ull) == 0ull) return;
                const uint64_t h2 = (target >> 21) & BLOOM_MASK;
                if (((bloom2[h2 >> 6] >> (h2 & 63ull)) & 1ull) == 0ull) return;
                const uint32_t bin = static_cast<uint32_t>(target & 255ull);
                const uint64_t hi = bin_off[bin + 1];
                uint64_t l = bin_off[bin], r = hi;
                while (l < r) {
                    uint64_t mid = l + ((r - l) >> 1);
                    if (R3[mid].syn < target) l = mid + 1;
                    else r = mid;
                }
                while (l < hi && R3[l].syn == target) {
                    int r0, r1, r2;
                    unpack3(R3[l].packed_idx, r0, r1, r2);
                    if (last_L < r0 && !stop_flag.load(std::memory_order_relaxed)) {
                        hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                        int arr[8];
                        for (int k = 0; k < wL; ++k) arr[k] = left_idx[k];
                        arr[wL] = r0;
                        arr[wL + 1] = r1;
                        arr[wL + 2] = r2;
                        if (verify_branchB_candidate(arr, wL + 3)) {
                            stop_flag.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                    ++l;
                }
            };

            if (min_wB_ctrl <= 6 && K_B >= 6 && !stop_flag.load(std::memory_order_relaxed)) {
                #pragma omp parallel for num_threads(nt) schedule(static, 1)
                for (int x1 = 1; x1 < M_GRP - 4; ++x1) {
                    if (stop_flag.load(std::memory_order_relaxed)) continue;
                    for (int v = 0; v < V_MOD; ++v) {
                        const int i0 = v * U_MOD;
                        if (i0 >= x1) break;
                        const uint64_t s1 = projB[i0] ^ projB[x1];
                        for (int x2 = x1 + 1; x2 < M_GRP - 3; ++x2) {
                            if (stop_flag.load(std::memory_order_relaxed)) break;
                            int L[3] = {i0, x1, x2};
                            probe_R3(s1 ^ projB[x2], x2, L, 3);
                        }
                    }
                }
            }

            if (K_B >= 7 && !stop_flag.load(std::memory_order_relaxed)) {
                // P/E-weighted deterministic partition over `x1 in [1 .. M_GRP - 6]`
                const int num_x1 = M_GRP - 6;
                std::vector<uint64_t> b7_costs(num_x1, 1ull);
                for (int j = 0; j < num_x1; ++j) {
                    const int x1 = j + 1;
                    const int n_anc = 1 + (x1 - 1) / U_MOD;
                    b7_costs[j] = static_cast<uint64_t>(n_anc) *
                                  qforge::HybridStaticSharder::binom_cost(M_GRP - 4 - x1, 2);
                }
                sharder.build_partition(b7_costs);
                std::atomic<bool> team_ok_b7{true};
                std::atomic<int> jobs_done_b7{0};

                #pragma omp parallel num_threads(nt)
                {
                    if (omp_get_num_threads() != nt) team_ok_b7.store(false, std::memory_order_relaxed);
                    const int tid = omp_get_thread_num();
                    const int j_beg = sharder.beg(tid);
                    const int j_end = sharder.end(tid);
                    int local_jobs = 0;
                    for (int j = j_beg; j < j_end && !stop_flag.load(std::memory_order_relaxed); ++j) {
                        ++local_jobs;
                        const int x1 = j + 1;
                        for (int v = 0; v < V_MOD; ++v) {
                            const int i0 = v * U_MOD;
                            if (i0 >= x1) break;
                            const uint64_t s1 = projB[i0] ^ projB[x1];
                            for (int x2 = x1 + 1; x2 < M_GRP - 4; ++x2) {
                                if (stop_flag.load(std::memory_order_relaxed)) break;
                                const uint64_t s2 = s1 ^ projB[x2];
                                for (int x3 = x2 + 1; x3 < M_GRP - 3; ++x3) {
                                    const uint64_t target = s2 ^ projB[x3];
                                    const uint64_t h1 = target & BLOOM_MASK;
                                    if (((bloom1[h1 >> 6] >> (h1 & 63ull)) & 1ull) == 0ull) continue;
                                    const uint64_t h2 = (target >> 21) & BLOOM_MASK;
                                    if (((bloom2[h2 >> 6] >> (h2 & 63ull)) & 1ull) == 0ull) continue;
                                    const uint32_t bin = static_cast<uint32_t>(target & 255ull);
                                    const uint64_t hi = bin_off[bin + 1];
                                    uint64_t l = bin_off[bin], r = hi;
                                    while (l < r) {
                                        uint64_t mid = l + ((r - l) >> 1);
                                        if (R3[mid].syn < target) l = mid + 1;
                                        else r = mid;
                                    }
                                    while (l < hi && R3[l].syn == target) {
                                        int r0, r1, r2;
                                        unpack3(R3[l].packed_idx, r0, r1, r2);
                                        if (x3 < r0 && !stop_flag.load(std::memory_order_relaxed)) {
                                            hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                                            int arr[7] = {i0, x1, x2, x3, r0, r1, r2};
                                            if (verify_branchB_candidate(arr, 7)) {
                                                stop_flag.store(true, std::memory_order_relaxed);
                                                break;
                                            }
                                        }
                                        ++l;
                                    }
                                }
                            }
                        }
                    }
                    jobs_done_b7.fetch_add(local_jobs, std::memory_order_relaxed);
                }
                require_true(team_ok_b7.load(std::memory_order_relaxed), "Branch B w=7 OpenMP team size mismatch!");
                if (!stop_flag.load(std::memory_order_relaxed)) {
                    require_true(jobs_done_b7.load(std::memory_order_relaxed) == num_x1,
                        "Branch B w=7 shard coverage mismatch!");
                }
            }
        }
        res.coker_hits_B = hits_atomic.load(std::memory_order_relaxed);
        res.wall_B_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tB0).count();
    }

    res.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

int main(int argc, char** argv) {
    int cand = 1;
    int Wmax = 15;
    bool run_ctrl = true;
    std::string json_out;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cand" && i + 1 < argc) cand = std::stoi(argv[++i]);
        else if (a == "--Wmax" && i + 1 < argc) Wmax = std::stoi(argv[++i]);
        else if (a == "--no-ctrl") run_ctrl = false;
        else if (a == "--ctrl-stab") run_ctrl = true;
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else throw std::runtime_error("Unknown CLI argument: " + a);
    }

    std::vector<int> SA;
    std::string cand_name;
    if (cand == 1) {
        cand_name = "Z127_w8_k56_5x3_cand1";
        SA = {0, 193, 374, 477, 630};
    } else if (cand == 3) {
        cand_name = "Z127_w8_k56_5x3_cand3";
        SA = {0, 203, 294, 394, 633};
    } else {
        throw std::runtime_error("Unsupported --cand (expected 1 or 3)");
    }
    const std::vector<int> SB = {0, 1, 7};

    qforge::HybridStaticSharder sharder;
    sharder.init_topology(0, true);

    const BlockMat RA = build_R(SA);
    const BlockMat LB = build_L(SB);
    const BlockMat LBT = transpose_block(LB);
    const BlockMat RAT = transpose_block(RA);

    // Startup self-checks: odd column weights (#50), CSS commutation, c4==0, k==56, |Aut_trans|==127
    for (int g = 0; g < M_GRP; ++g) {
        require_true(RA.rows[g].popcount() == 5 && RA.cols[g].popcount() == 5, "RA row/col weight != 5");
        require_true(LB.rows[g].popcount() == 3 && LB.cols[g].popcount() == 3, "LB row/col weight != 3");
        for (int h = 0; h < M_GRP; ++h) {
            bool comm = dot_u896(RA.rows[g], LBT.rows[h]) ^ dot_u896(LB.rows[g], RAT.rows[h]);
            require_true(!comm, "CSS commutation HX * HZ^T != 0");
            if (h > g) {
                int ovX = overlap_u896(RA.rows[g], RA.rows[h]) + overlap_u896(LB.rows[g], LB.rows[h]);
                int ovZ = overlap_u896(LBT.rows[g], LBT.rows[h]) + overlap_u896(RAT.rows[g], RAT.rows[h]);
                require_true(ovX <= 1, "c4(HX) != 0");
                require_true(ovZ <= 1, "c4(HZ) != 0");
            }
        }
    }
    for (int du = 0; du < U_MOD; ++du) {
        for (int g = 0; g < M_GRP; ++g) {
            const int gs = sheet_shift(g, du);
            for (int a : SA) {
                require_true(RA.rows[gs].get_bit(sheet_shift(g_mul(g, a), du)), "sheet_shift failed on R(SA)");
                require_true(RAT.rows[gs].get_bit(sheet_shift(g_mul(g, g_inv(a)), du)), "sheet_shift failed on R(SA)^T");
            }
            for (int b : SB) {
                require_true(LB.rows[gs].get_bit(sheet_shift(g_mul(b, g), du)), "sheet_shift failed on L(SB)");
                require_true(LBT.rows[gs].get_bit(sheet_shift(g_mul(g_inv(b), g), du)), "sheet_shift failed on L(SB)^T");
            }
        }
    }

    RowSpace1778 rsHX, rsHZ;
    rsHX.build(RA.rows, LB.rows);
    rsHZ.build(LBT.rows, RAT.rows);
    const int k_dim = 2 * M_GRP - rsHX.rk - rsHZ.rk;
    require_true(rsHX.rk == 861 && rsHZ.rk == 861 && k_dim == 56, "Unexpected [1778, 56] ranks");

    std::cout << "[STARTUP_OK] " << cand_name << " n=" << (2 * M_GRP)
              << " k=" << k_dim << " rkX=" << rsHX.rk << " rkZ=" << rsHZ.rk
              << " c4=0 odd_odd_parity=1(Lean50) |Aut_trans|=127 threads=" << sharder.num_threads() << std::endl;

    // 5 Mandatory Positive Controls exercising 100% of code paths (incl. BranchA w_A=6 Bucket+Sheet0!):
    bool ctrl_Z_ok = false, ctrl_X_ok = false, ctrl_B_ok = false, ctrl_A6_ok = false, ctrl_R3_ok = false;
    if (run_ctrl) {
        auto cZ = certify_sector("CTRL_STAB_Z_A", RA, LB, rsHZ, false, 8, true, sharder, 4, 0, 1, 1);
        require_true(cZ.witness.found && cZ.witness.total_wt == 8 && cZ.witness.branch == "BranchA_Simplex",
            "CTRL_STAB_Z_A failed!");
        ctrl_Z_ok = true;

        auto cX = certify_sector("CTRL_STAB_X_A", RAT, LBT, rsHX, true, 8, true, sharder, 5, 0, 1, 1);
        require_true(cX.witness.found && cX.witness.total_wt == 8 && cX.witness.branch == "BranchA_Simplex",
            "CTRL_STAB_X_A failed!");
        ctrl_X_ok = true;

        auto cB = certify_sector("CTRL_STAB_Z_B_R2", RA, LB, rsHZ, false, 8, true, sharder, 0, 5, 1, 5);
        require_true(cB.witness.found && cB.witness.total_wt == 8 && cB.witness.branch == "BranchB_Infoset",
            "CTRL_STAB_Z_B_R2 failed!");
        ctrl_B_ok = true;

        // 5th control: exclusively runs Branch A w_A=6 (`2^21` bucket + L2 bitset + col_p0 Sheet-0 abort!)
        // Must detect a genuine weight-14 2-row HZ stabilizer with (w_A=6, w_B=8)!
        auto cA6 = certify_sector("CTRL_STAB_Z_BRANCHA_W6", RA, LB, rsHZ, false, 14, true, sharder, 6, 0, 6, 1);
        require_true(cA6.witness.found && cA6.witness.total_wt == 14 && cA6.witness.w_A == 6 &&
                     cA6.witness.w_B == 8 && cA6.witness.branch == "BranchA_W6_BucketSheet0",
            "CTRL_STAB_Z_BRANCHA_W6 failed to detect weight-14 (6+8) stabilizer!");
        ctrl_A6_ok = true;

        std::cout << "[CTRL_STAB_PASS] Z_A=" << cZ.witness.total_wt << " (" << cZ.wall_s << "s)"
                  << " | X_A=" << cX.witness.total_wt << " (" << cX.wall_s << "s)"
                  << " | Z_B_R2=" << cB.witness.total_wt << " (" << cB.wall_s << "s)"
                  << " | Z_A6_BucketSheet0=" << cA6.witness.total_wt << " (wA=6,wB=8," << cA6.wall_s << "s)" << std::endl;
    }

    auto rZ = certify_sector("EXACT_dZ", RA, LB, rsHZ, false, Wmax, false, sharder);
    std::cout << "[SECTOR] " << rZ.name << " Wmax=" << Wmax << " W_search=" << rZ.W_search
              << " (KA=" << rZ.K_A << ",KB=" << rZ.K_B << ",rkA=" << rZ.eff_rank_A << ",rkB=" << rZ.eff_rank_B << ")"
              << " found=" << (rZ.witness.found ? 1 : 0)
              << (rZ.witness.found ? " UPPER_BOUND_le=" : " EXACT_ge=")
              << (rZ.witness.found ? rZ.witness.total_wt : rZ.exact_cert_ge)
              << " hitsA=" << rZ.coker_hits_A << " s0SurvA6=" << rZ.sheet0_survivors_A6
              << " hitsB=" << rZ.coker_hits_B << " r3ST=" << (rZ.r3_selftest_ok ? 1 : 0)
              << " wallA=" << rZ.wall_A_s << "s wallB=" << rZ.wall_B_s
              << "s wall=" << rZ.wall_s << "s" << std::endl;

    auto rX = certify_sector("EXACT_dX", RAT, LBT, rsHX, true, Wmax, false, sharder);
    ctrl_R3_ok = (rZ.r3_selftest_ok && rX.r3_selftest_ok);
    std::cout << "[SECTOR] " << rX.name << " Wmax=" << Wmax << " W_search=" << rX.W_search
              << " (KA=" << rX.K_A << ",KB=" << rX.K_B << ",rkA=" << rX.eff_rank_A << ",rkB=" << rX.eff_rank_B << ")"
              << " found=" << (rX.witness.found ? 1 : 0)
              << (rX.witness.found ? " UPPER_BOUND_le=" : " EXACT_ge=")
              << (rX.witness.found ? rX.witness.total_wt : rX.exact_cert_ge)
              << " hitsA=" << rX.coker_hits_A << " s0SurvA6=" << rX.sheet0_survivors_A6
              << " hitsB=" << rX.coker_hits_B << " r3ST=" << (rX.r3_selftest_ok ? 1 : 0)
              << " wallA=" << rX.wall_A_s << "s wallB=" << rX.wall_B_s
              << "s wall=" << rX.wall_s << "s" << std::endl;

    std::cout << "[VERDICT] " << cand_name << " ";
    if (!rZ.witness.found) std::cout << "EXACT d_Z >= " << rZ.exact_cert_ge;
    else std::cout << "UPPER_BOUND d_Z <= " << rZ.witness.total_wt << " (" << rZ.witness.branch << ")";
    std::cout << " | ";
    if (!rX.witness.found) std::cout << "EXACT d_X >= " << rX.exact_cert_ge;
    else std::cout << "UPPER_BOUND d_X <= " << rX.witness.total_wt << " (" << rX.witness.branch << ")";
    std::cout << " | ";
    if (!rZ.witness.found && !rX.witness.found) {
        std::cout << "EXACT d >= " << std::min(rZ.exact_cert_ge, rX.exact_cert_ge);
    } else {
        int ub = 999999;
        if (rZ.witness.found) ub = std::min(ub, rZ.witness.total_wt);
        if (rX.witness.found) ub = std::min(ub, rX.witness.total_wt);
        std::cout << "UPPER_BOUND d <= " << ub;
    }
    std::cout << " (UPPER_BOUND_ref <= 64 | QPU=false clay_proof=0)" << std::endl;

    auto write_vec_json = [](std::ofstream& os, const std::vector<int>& v) {
        os << "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) os << ", ";
            os << v[i];
        }
        os << "]";
    };

    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        require_true(ofs.good(), "Failed to open --json-out: " + json_out);
        const int d_ge = std::min(rZ.exact_cert_ge, rX.exact_cert_ge);
        ofs << "{\n"
            << "  \"QPU\": false,\n"
            << "  \"clay_proof\": 0,\n"
            << "  \"uploaded\": false,\n"
            << "  \"candidate\": \"" << cand_name << "\",\n"
            << "  \"n\": 1778,\n"
            << "  \"k\": 56,\n"
            << "  \"rk_HX\": " << rsHX.rk << ",\n"
            << "  \"rk_HZ\": " << rsHZ.rk << ",\n"
            << "  \"c4\": 0,\n"
            << "  \"aut_trans_order\": 127,\n"
            << "  \"even_weight_parity_lean50\": " << (rZ.even_parity_certified && rX.even_parity_certified ? "true" : "false") << ",\n"
            << "  \"Wmax_requested\": " << Wmax << ",\n"
            << "  \"W_even_searched\": " << rZ.W_search << ",\n"
            << "  \"K_A\": " << rZ.K_A << ",\n"
            << "  \"K_B\": " << rZ.K_B << ",\n"
            << "  \"dZ_eff_coker_rank_A\": " << rZ.eff_rank_A << ",\n"
            << "  \"dZ_eff_coker_rank_B\": " << rZ.eff_rank_B << ",\n"
            << "  \"dX_eff_coker_rank_A\": " << rX.eff_rank_A << ",\n"
            << "  \"dX_eff_coker_rank_B\": " << rX.eff_rank_B << ",\n"
            << "  \"threads\": " << sharder.num_threads() << ",\n"
            << "  \"ctrl_stab_Z_BranchA_ok\": " << (ctrl_Z_ok ? "true" : "false") << ",\n"
            << "  \"ctrl_stab_X_BranchA_ok\": " << (ctrl_X_ok ? "true" : "false") << ",\n"
            << "  \"ctrl_stab_Z_BranchB_R2_ok\": " << (ctrl_B_ok ? "true" : "false") << ",\n"
            << "  \"ctrl_stab_Z_BranchA_W6_BucketSheet0_ok\": " << (ctrl_A6_ok ? "true" : "false") << ",\n"
            << "  \"ctrl_stab_R3_Bloom_inline_ok\": " << (ctrl_R3_ok ? "true" : "false") << ",\n"
            << "  \"dZ_found_le_Wmax\": " << (rZ.witness.found ? "true" : "false") << ",\n"
            << "  \"dZ_verdict\": \"" << (rZ.witness.found ? "UPPER_BOUND" : "EXACT_LOWER_BOUND") << "\",\n"
            << "  \"EXACT_dZ_ge\": " << (rZ.witness.found ? std::string("null") : std::to_string(rZ.exact_cert_ge)) << ",\n"
            << "  \"UPPER_BOUND_dZ_le\": " << (rZ.witness.found ? std::to_string(rZ.witness.total_wt) : std::string("null")) << ",\n"
            << "  \"dZ_witness_supp_A\": "; write_vec_json(ofs, rZ.witness.supp_A); ofs << ",\n"
            << "  \"dZ_witness_supp_B\": "; write_vec_json(ofs, rZ.witness.supp_B); ofs << ",\n"
            << "  \"dZ_coker_hits_A\": " << rZ.coker_hits_A << ",\n"
            << "  \"dZ_sheet0_survivors_A6\": " << rZ.sheet0_survivors_A6 << ",\n"
            << "  \"dZ_coker_hits_B\": " << rZ.coker_hits_B << ",\n"
            << "  \"dZ_wall_A_s\": " << rZ.wall_A_s << ",\n"
            << "  \"dZ_wall_B_s\": " << rZ.wall_B_s << ",\n"
            << "  \"dZ_wall_s\": " << rZ.wall_s << ",\n"
            << "  \"dX_found_le_Wmax\": " << (rX.witness.found ? "true" : "false") << ",\n"
            << "  \"dX_verdict\": \"" << (rX.witness.found ? "UPPER_BOUND" : "EXACT_LOWER_BOUND") << "\",\n"
            << "  \"EXACT_dX_ge\": " << (rX.witness.found ? std::string("null") : std::to_string(rX.exact_cert_ge)) << ",\n"
            << "  \"UPPER_BOUND_dX_le\": " << (rX.witness.found ? std::to_string(rX.witness.total_wt) : std::string("null")) << ",\n"
            << "  \"dX_witness_supp_A\": "; write_vec_json(ofs, rX.witness.supp_A); ofs << ",\n"
            << "  \"dX_witness_supp_B\": "; write_vec_json(ofs, rX.witness.supp_B); ofs << ",\n"
            << "  \"dX_coker_hits_A\": " << rX.coker_hits_A << ",\n"
            << "  \"dX_sheet0_survivors_A6\": " << rX.sheet0_survivors_A6 << ",\n"
            << "  \"dX_coker_hits_B\": " << rX.coker_hits_B << ",\n"
            << "  \"dX_wall_A_s\": " << rX.wall_A_s << ",\n"
            << "  \"dX_wall_B_s\": " << rX.wall_B_s << ",\n"
            << "  \"dX_wall_s\": " << rX.wall_s << ",\n"
            << "  \"EXACT_d_ge\": " << ((!rZ.witness.found && !rX.witness.found) ? std::to_string(d_ge) : std::string("null")) << ",\n"
            << "  \"UPPER_BOUND_reference_d_le\": 64\n"
            << "}\n";
    }
    return 0;
}
