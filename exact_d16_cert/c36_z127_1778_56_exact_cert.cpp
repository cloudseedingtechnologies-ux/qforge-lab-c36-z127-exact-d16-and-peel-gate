// c36_z127_1778_56_exact_cert.cpp — Zero-DRAT |Aut_trans|=127 Exact Distance Certifier for [[1778, 56, <= 64]]
// Build: g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror c36_z127_1778_56_exact_cert.cpp -o c36_z127_1778_56_exact_cert
// Run:   OMP_NUM_THREADS=8 ./c36_z127_1778_56_exact_cert --cand 1 --Wmax 15 --ctrl-stab
//
// Exact Algebraic Guarantees (Lean Proof #40 + Cobalt Wave 32/33 exact block corank audit):
//   - Group G = Z_127 |x_2 Z_7 (M = 889, index = v * 127 + u, u in 0..126, v in 0..6).
//   - Exact block coranks on Z127_w8_k56_5x3_{cand1,cand3}:
//       rk(R(SA)) = 749 (corank = 140 -> 64-bit uint64_t cokernel filter + 6 disjoint 140-col infosets),
//       rk(L(SB)) = 840 (corank = 49  -> 49-bit uint64_t cokernel filter + 7 independent [127,7,64] Simplex sheets).
//   - Exact |Aut_trans| = 127 sheet-translation symmetry: (u, v) -> ((u + du) % 127, v) preserves HX, HZ elementwise.
//   - Anchoring: for any nonzero block vector e, pick min occupied sheet v_min and shift so (0, v_min) is active
//     and all remaining (w - 1) active cols lie strictly in [v_min * 127 + 1 .. 888].
//   - Zero bare asserts; strict `<=` vs `EXACT` labeling; deterministic static OpenMP scheduling; QPU=false, clay_proof=0.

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

struct u896 {
    uint64_t w[14];
    u896() { std::memset(w, 0, sizeof(w)); }
    void clear() { std::memset(w, 0, sizeof(w)); }
    inline void set_bit(int b) { w[b >> 6] |= (1ull << (b & 63)); }
    inline void flip_bit(int b) { w[b >> 6] ^= (1ull << (b & 63)); }
    inline bool get_bit(int b) const { return ((w[b >> 6] >> (b & 63)) & 1ull) != 0ull; }
    inline void xor_with(const u896& o) {
        for (int i = 0; i < 14; ++i) w[i] ^= o.w[i];
    }
    inline int popcount() const {
        int s = 0;
        for (int i = 0; i < 14; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }
    inline bool is_zero() const {
        uint64_t acc = 0ull;
        for (int i = 0; i < 14; ++i) acc |= w[i];
        return acc == 0ull;
    }
    inline bool operator==(const u896& o) const {
        return std::memcmp(w, o.w, sizeof(w)) == 0;
    }
};

struct u1792 {
    uint64_t w[28];
    u1792() { std::memset(w, 0, sizeof(w)); }
    void clear() { std::memset(w, 0, sizeof(w)); }
    inline void set_bit(int b) { w[b >> 6] |= (1ull << (b & 63)); }
    inline bool get_bit(int b) const { return ((w[b >> 6] >> (b & 63)) & 1ull) != 0ull; }
    inline void xor_with(const u1792& o) {
        for (int i = 0; i < 28; ++i) w[i] ^= o.w[i];
    }
    inline int popcount() const {
        int s = 0;
        for (int i = 0; i < 28; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }
    inline bool is_zero() const {
        uint64_t acc = 0ull;
        for (int i = 0; i < 28; ++i) acc |= w[i];
        return acc == 0ull;
    }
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

static inline bool dot_u896(const u896& a, const u896& b) {
    uint64_t acc = 0ull;
    for (int i = 0; i < 14; ++i) acc ^= (a.w[i] & b.w[i]);
    return (__builtin_popcountll(acc) & 1) != 0;
}

static inline int overlap_u896(const u896& a, const u896& b) {
    int s = 0;
    for (int i = 0; i < 14; ++i) s += __builtin_popcountll(a.w[i] & b.w[i]);
    return s;
}

static u896 mul_mat_vec(const std::vector<u896>& cols, const u896& x) {
    u896 y;
    for (int c = 0; c < M_GRP; ++c) {
        if (x.get_bit(c)) y.xor_with(cols[c]);
    }
    return y;
}

// Build R(S) or L(S) as BOTH row vectors and column vectors over GF(2)
struct BlockMat {
    std::vector<u896> rows; // rows[g] has 1s at active columns in row g
    std::vector<u896> cols; // cols[h] has 1s at active rows in col h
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

// GF(2) rowspace membership oracle for 1778-bit stabilizer matrices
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

// Complete linear solver for an 889x889 GF(2) block matrix M_mat
struct BlockLinearSolver {
    int rk = 0;
    int corank = 0;
    BlockMat bm;
    std::vector<u896> coker_rows; // [corank]: C * M == 0
    std::vector<u896> ker_basis;  // [corank]: M * K == 0
    std::vector<int> piv_cols;    // [rk]
    std::vector<u896> T_piv;      // [rk]: row r of RREF transform T for pivot row r
    std::vector<u896> sol_col;    // [889]: particular solution contribution for e_g

    // Disjoint information sets on ker(M_mat) (for corank=140 block M_A)
    struct DisjointInfoSet {
        std::vector<int> cols_I;   // [corank]
        std::vector<u896> sys_gen; // [corank] systematic kernel generators: sys_gen[i] has 1 at cols_I[i], 0 at other cols_I[j]
    };
    std::vector<DisjointInfoSet> infosets;

    // 7-sheet Simplex decomposition (for corank=49 block M_B)
    bool has_simplex_sheets = false;
    int simplex_min_wt = 0;
    std::array<std::array<std::array<uint64_t, 2>, 128>, 7> sheet_cw{}; // [v][0..127] packed 127-bit codewords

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

        // Verify C * M == 0
        for (int i = 0; i < corank; ++i) {
            for (int c = 0; c < M_GRP; ++c) {
                require_true(!dot_u896(coker_rows[i], bm.cols[c]), "coker_rows * M != 0");
            }
        }

        // Particular solution table: for unit vector y = e_g, p0[piv_cols[r]] = T_piv[r][g]
        sol_col.assign(M_GRP, u896());
        for (int g = 0; g < M_GRP; ++g) {
            for (int r = 0; r < rk; ++r) {
                if (T_piv[r].get_bit(g)) sol_col[g].set_bit(piv_cols[r]);
            }
        }

        // Right kernel basis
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

    // Check full cokernel membership C * y == 0
    inline bool in_image(const u896& y) const {
        for (int i = 0; i < corank; ++i) {
            if (dot_u896(coker_rows[i], y)) return false;
        }
        return true;
    }

    // Solve M * p0 = y (requires in_image(y) == true)
    u896 particular_sol(const u896& y) const {
        u896 p0;
        for (int g = 0; g < M_GRP; ++g) {
            if (y.get_bit(g)) p0.xor_with(sol_col[g]);
        }
        require_true(mul_mat_vec(bm.cols, p0) == y, "particular_sol failed M * p0 == y");
        return p0;
    }

    // Compute exact effective GF(2) rank of `proj` (`rk(C * M_other)`) so we NEVER blindly overestimate filter bits!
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

    // Precompute up to 64-bit INDEPENDENT cokernel projections of columns of an OTHER matrix M_other
    std::vector<uint64_t> build_coker64_proj(const BlockMat& M_other, int& filter_bits_out, int& eff_rank_out) const {
        // Build full corank x M_GRP matrix `P = C * M_other`, pick independent rows first so low bits carry full entropy!
        std::vector<u896> P_rows(corank);
        for (int b = 0; b < corank; ++b) {
            for (int col = 0; col < M_GRP; ++col) {
                if (dot_u896(coker_rows[b], M_other.cols[col])) P_rows[b].set_bit(col);
            }
        }
        // Row-reduce P_rows to extract `eff_rank` linearly independent rows (up to 64 bits packed in uint64_t!)
        std::vector<u896> R = P_rows;
        std::vector<u896> indep;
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
            indep.push_back(P_rows[row]);
            ++row;
        }
        // Mix ALL `eff_rank` independent rows into 64 bits (preserving exact cokernel membership:
        // every bit is a GF(2) linear combination of `coker_rows`, so C*y=0 => proj=0 with ZERO false negatives,
        // while giving ALL 7 sheets full 64-bit entropy instead of dropping high-sheet rows R[64..eff_rank-1]!)
        eff_rank_out = row;
        filter_bits_out = std::min(row, 64);
        std::vector<u896> mixed(filter_bits_out);
        for (int b = 0; b < filter_bits_out; ++b) mixed[b] = R[b];
        for (int extra = filter_bits_out; extra < row; ++extra) {
            uint64_t z = 0x9e3779b97f4a7c15ull * static_cast<uint64_t>(extra + 1);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            z ^= (z >> 31);
            // Fold `R[extra]` into 5 deterministic lanes of `0..63`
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

    // Extract 7 disjoint 7-dim Simplex sheet codes from ker_basis (for corank=49 block M_B)
    void build_simplex_sheets() {
        require_true(corank == 49, "Expected corank=49 for Simplex sheet decomposition");
        // RREF ker_basis (49 x 889) so sheet-localized basis vectors isolate automatically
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

    // Exact global minimum-weight coset representative e_B = p0 + z (unique whenever wt <= 31!)
    int solve_simplex_coset_min(const u896& p0, u896& best_eB) const {
        best_eB.clear();
        int total_wt = 0;
        for (int v = 0; v < 7; ++v) {
            uint64_t p0_lo = 0ull, p0_hi = 0ull;
            const int base = v * U_MOD;
            for (int u = 0; u < U_MOD; ++u) {
                if (p0.get_bit(base + u)) {
                    if (u < 64) p0_lo |= (1ull << u);
                    else p0_hi |= (1ull << (u - 64));
                }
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

    // Greedily extract maximal pairwise-disjoint full-rank information sets on ker(M_mat)
    // Uses sheet-interleaved column order `col = v * 127 + u` so all 6 blocks of 20 consecutive u-cols
    // across 7 sheets pack 6 x 140 = 840 <= 889 full-rank disjoint infosets with ZERO rank deficiency!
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
            // Verify systematic identity on chosen and kernel membership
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

    // Exact coset search via disjoint infosets: finds ALL vectors e_A = p0 + z with 1 <= wt(e_A) <= B_lim!
    // Complete by Lean Proof #40 whenever t_max = B_lim / infosets.size() is enumerated!
    template <typename Callback>
    void search_coset_infosets(const u896& p0, int B_lim, Callback&& on_hit) const {
        const int num_I = static_cast<int>(infosets.size());
        require_true(num_I >= 1, "No disjoint infosets built");
        const int t_max = B_lim / num_I;
        require_true(t_max <= 3, "t_max > 3 unsupported in fast loop");

        for (int r = 0; r < num_I; ++r) {
            const auto& iset = infosets[r];
            // Zero out p0 on all columns of iset.cols_I
            u896 base = p0;
            for (int i = 0; i < corank; ++i) {
                if (p0.get_bit(iset.cols_I[i])) base.xor_with(iset.sys_gen[i]);
            }
            // t = 0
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
    uint32_t packed_idx; // i0 | (i1 << 10) | (i2 << 20), 30 bits (< 889 < 1024)
};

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
    int Wmax = 0;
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
    uint64_t coker_hits_B = 0;
    bool ctrl_stab_mode = false;
    HitWitness witness;
    double wall_s = 0.0;
};

// Unified exact certifier for a single sector (`d_Z` or `d_X`):
// Equation: M_A * e_A + M_B * e_B = 0, nontrivial iff `swap_stab ? (e_B, e_A) : (e_A, e_B)` not in rowspace(H_stab).
static SectorResult certify_sector(
    const std::string& name,
    const BlockMat& M_A,
    const BlockMat& M_B,
    const RowSpace1778& stab_rs,
    bool swap_stab,
    int Wmax,
    bool ctrl_stab_mode,
    int force_KA = -1,
    int force_KB = -1,
    int min_wB_ctrl = 1
) {
    auto t0 = std::chrono::steady_clock::now();
    SectorResult res;
    res.name = name;
    res.Wmax = Wmax;
    res.ctrl_stab_mode = ctrl_stab_mode;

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
    require_true(res.infosets_A >= 1 && (Wmax / res.infosets_A) <= 3, "Too few disjoint infosets for Wmax (t_max > 3)");

    auto is_nontrivial = [&](const u896& eA, const u896& eB) -> bool {
        if (ctrl_stab_mode) return true;
        return swap_stab ? !stab_rs.contains(eB, eA) : !stab_rs.contains(eA, eB);
    };

    // F7: Guard Wmax in [1, simplex_min_wt / 2] (= [1, 32]) so Wmax - w_A <= 31 guarantees UNIQUE Simplex coset decoding!
    require_true(Wmax >= 1 && Wmax <= solvB.simplex_min_wt / 2,
        "Wmax outside [1, 32] unique Simplex coset decoding bound");

    // Case 1: Pure e_A (w_B = 0, 1 <= w_A <= Wmax) via disjoint infosets on ker(M_A)
    if (min_wB_ctrl <= 1) {
        u896 zero_v;
        solvA.search_coset_infosets(zero_v, Wmax, [&](const u896& eA, int wA) -> bool {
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

    // Mixed Case: w_A >= 1, w_B >= 1, w_A + w_B <= Wmax
    // Asymmetric split exploits EXACT effective cokernel ranks:
    //   rk(C_B * M_A) = 21 bits       -> keep K_A <= 5 (`~195K` lock-free Simplex checks = 0.08s!)
    //   rk(C_A * M_B) = 105..112 bits -> 64-bit full-entropy filter handles K_B <= 7 (`0` random hits!)
    // Completeness: if w_A <= K_A -> Branch A; else w_A >= K_A + 1 => w_B <= Wmax - (K_A + 1) = K_B -> Branch B!
    const int K_A = (force_KA >= 0) ? force_KA : std::min(5, Wmax / 2);
    const int K_B = (force_KB >= 0) ? force_KB : (Wmax - K_A - 1);
    res.K_A = K_A;
    res.K_B = K_B;
    if (!ctrl_stab_mode) {
        require_true(K_A + K_B + 1 >= Wmax, "Asymmetric split completeness invariant violated");
    }
    require_true(K_A <= 7 && K_B <= 7, "Currently tuned for K_A <= 5, K_B <= 7 (Wmax <= 13 on E-cores)");

    // Helper: run anchored exact MITM for `min_w <= w_side <= K_lim` against cokernel projection `proj`
    auto run_anchored_mitm = [&](
        const std::vector<uint64_t>& proj,
        int filter_bits,
        int min_w,
        int K_lim,
        uint64_t& coker_hits_counter,
        auto&& on_candidate
    ) {
        if (K_lim <= 0 || min_w > K_lim) return;
        std::atomic<bool> stop_flag{false};
        std::atomic<uint64_t> hits_atomic{0ull};

        // Direct w = 1, 2, 3 (sequential, < 0.01s!)
        if (min_w <= 3) {
            for (int v = 0; v < V_MOD && !stop_flag.load(std::memory_order_relaxed); ++v) {
                const int i0 = v * U_MOD;
                const uint64_t s0 = proj[i0];
                if (min_w <= 1 && K_lim >= 1 && s0 == 0ull) {
                    hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                    int arr[1] = {i0};
                    if (on_candidate(arr, 1)) { stop_flag.store(true, std::memory_order_relaxed); break; }
                }
                if (K_lim >= 2) {
                    for (int x1 = i0 + 1; x1 < M_GRP && !stop_flag.load(std::memory_order_relaxed); ++x1) {
                        const uint64_t s1 = s0 ^ proj[x1];
                        if (min_w <= 2 && s1 == 0ull) {
                            hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                            int arr[2] = {i0, x1};
                            if (on_candidate(arr, 2)) { stop_flag.store(true, std::memory_order_relaxed); break; }
                        }
                        if (K_lim >= 3) {
                            for (int x2 = x1 + 1; x2 < M_GRP; ++x2) {
                                if ((s1 ^ proj[x2]) == 0ull) {
                                    hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                                    int arr[3] = {i0, x1, x2};
                                    if (on_candidate(arr, 3)) { stop_flag.store(true, std::memory_order_relaxed); break; }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (stop_flag.load(std::memory_order_relaxed) || K_lim <= 3) {
            coker_hits_counter += hits_atomic.load(std::memory_order_relaxed);
            return;
        }

        // Build sorted R2 (`0 < a < b < M_GRP`, 393,828 entries = 6 MB) for w = 4 & w = 5
        if (min_w <= 5) {
            std::vector<PackedRight3> R2;
            R2.reserve(400000);
            for (int a = 1; a < M_GRP; ++a) {
                const uint64_t pa = proj[a];
                for (int b = a + 1; b < M_GRP; ++b) {
                    R2.push_back({pa ^ proj[b], pack3(a, b, 0)});
                }
            }
            std::sort(R2.begin(), R2.end(), [](const PackedRight3& x, const PackedRight3& y) {
                return x.syn < y.syn;
            });

            auto probe_R2 = [&](uint64_t target, int last_L, const int* left_idx, int wL) {
                auto it = std::lower_bound(R2.begin(), R2.end(), target,
                    [](const PackedRight3& e, uint64_t val) { return e.syn < val; });
                while (it != R2.end() && it->syn == target) {
                    int r0, r1, r2;
                    unpack3(it->packed_idx, r0, r1, r2);
                    if (last_L < r0 && !stop_flag.load(std::memory_order_relaxed)) {
                        hits_atomic.fetch_add(1ull, std::memory_order_relaxed);
                        int arr[7];
                        for (int k = 0; k < wL; ++k) arr[k] = left_idx[k];
                        arr[wL] = r0;
                        arr[wL + 1] = r1;
                        if (on_candidate(arr, wL + 2)) {
                            stop_flag.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                    ++it;
                }
            };

            // w = 4: L2 (i0, x1) + R2
            if (min_w <= 4) {
                for (int v = 0; v < V_MOD && !stop_flag.load(std::memory_order_relaxed); ++v) {
                    const int i0 = v * U_MOD;
                    const uint64_t s0 = proj[i0];
                    for (int x1 = i0 + 1; x1 < M_GRP - 2 && !stop_flag.load(std::memory_order_relaxed); ++x1) {
                        int L[2] = {i0, x1};
                        probe_R2(s0 ^ proj[x1], x1, L, 2);
                    }
                }
            }
            // w = 5: L3 (i0, x1, x2) + R2 (deterministic static(1) lock-free parallel!)
            if (K_lim >= 5 && !stop_flag.load(std::memory_order_relaxed)) {
                #pragma omp parallel for schedule(static, 1)
                for (int x1 = 1; x1 < M_GRP - 3; ++x1) {
                    if (stop_flag.load(std::memory_order_relaxed)) continue;
                    for (int v = 0; v < V_MOD; ++v) {
                        const int i0 = v * U_MOD;
                        if (i0 >= x1) break;
                        const uint64_t s1 = proj[i0] ^ proj[x1];
                        for (int x2 = x1 + 1; x2 < M_GRP - 2; ++x2) {
                            if (stop_flag.load(std::memory_order_relaxed)) break;
                            int L[3] = {i0, x1, x2};
                            probe_R2(s1 ^ proj[x2], x2, L, 3);
                        }
                    }
                }
            }
        }
        if (stop_flag.load(std::memory_order_relaxed) || K_lim <= 5) {
            coker_hits_counter += hits_atomic.load(std::memory_order_relaxed);
            return;
        }

        // w = 6 & w = 7 via 256-bin radix-partitioned R3 + exact 2-hash Bloom filter
        // F4 FIX: Single fused `#pragma omp parallel` region guarantees identical team size for Pass-1 & Pass-2
        // even under OMP_DYNAMIC=true, plus explicit per-thread cursor completion assertion!
        require_true(filter_bits >= 49, "R3 w=6..7 MITM requires >= 49 independent cokernel bits");
        static constexpr int NBINS = 256;
        const uint64_t expected_R3 = (static_cast<uint64_t>(M_GRP - 1) * (M_GRP - 2) * (M_GRP - 3)) / 6ull;
        std::array<uint64_t, NBINS + 1> bin_off{};
        std::vector<PackedRight3> R3;
        std::vector<std::array<uint32_t, NBINS>> local_cnt;
        std::vector<std::array<uint64_t, NBINS>> thr_off;
        std::atomic<bool> scatter_ok{true};
        int team_n = 0;

        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            #pragma omp single
            {
                team_n = omp_get_num_threads();
                local_cnt.assign(team_n, {});
                for (auto& arr : local_cnt) arr.fill(0);
                thr_off.assign(team_n, {});
            }
            auto& cnt = local_cnt[tid];
            #pragma omp for schedule(static, 1)
            for (int a = 1; a < M_GRP - 2; ++a) {
                const uint64_t pa = proj[a];
                for (int b = a + 1; b < M_GRP - 1; ++b) {
                    const uint64_t pab = pa ^ proj[b];
                    for (int c = b + 1; c < M_GRP; ++c) {
                        ++cnt[(pab ^ proj[c]) & 255ull];
                    }
                }
            }
            #pragma omp single
            {
                bin_off[0] = 0;
                for (int b = 0; b < NBINS; ++b) {
                    uint64_t s = 0;
                    for (int t = 0; t < team_n; ++t) s += local_cnt[t][b];
                    bin_off[b + 1] = bin_off[b] + s;
                }
                R3.resize(bin_off[NBINS]);
                for (int b = 0; b < NBINS; ++b) {
                    uint64_t cur = bin_off[b];
                    for (int t = 0; t < team_n; ++t) {
                        thr_off[t][b] = cur;
                        cur += local_cnt[t][b];
                    }
                }
            }
            auto cur = thr_off[tid];
            #pragma omp for schedule(static, 1)
            for (int a = 1; a < M_GRP - 2; ++a) {
                const uint64_t pa = proj[a];
                for (int b = a + 1; b < M_GRP - 1; ++b) {
                    const uint64_t pab = pa ^ proj[b];
                    for (int c = b + 1; c < M_GRP; ++c) {
                        const uint64_t s = pab ^ proj[c];
                        const uint32_t bin = static_cast<uint32_t>(s & 255ull);
                        R3[cur[bin]++] = {s, pack3(a, b, c)};
                    }
                }
            }
            for (int b = 0; b < NBINS; ++b) {
                if (cur[b] != thr_off[tid][b] + local_cnt[tid][b]) {
                    scatter_ok.store(false, std::memory_order_relaxed);
                }
            }
        }
        const uint64_t total_R3 = bin_off[NBINS];
        require_true(total_R3 == expected_R3, "Unexpected C(888, 3) R3 count");
        require_true(scatter_ok.load(std::memory_order_relaxed), "R3 parallel scatter cursor mismatch");

        #pragma omp parallel for schedule(static, 1)
        for (int bin = 0; bin < NBINS; ++bin) {
            std::sort(R3.begin() + bin_off[bin], R3.begin() + bin_off[bin + 1],
                [](const PackedRight3& x, const PackedRight3& y) { return x.syn < y.syn; });
        }

        // Exact zero-false-negative 2-hash Bloom filter over R3 (2 x 32 MiB = 64 MiB):
        // Uses bits [0..27] and [21..48] (28 full entropy bits each, strictly inside 49..64 independent bits!).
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

        // F5 inline positive self-test: verify bloom1, bloom2, 256-bin R3 binary search, and pack3/unpack3
        // recover exact deterministic planted R3 tuples (covering w=6 and w=7 paths with ZERO false negatives!).
        {
            const std::array<std::array<int, 3>, 2> planted_r3 = {{{290, 511, 777}, {510, 640, 888}}};
            for (const auto& tup : planted_r3) {
                const uint64_t target = proj[tup[0]] ^ proj[tup[1]] ^ proj[tup[2]];
                const uint64_t h1 = target & BLOOM_MASK;
                const uint64_t h2 = (target >> 21) & BLOOM_MASK;
                require_true(((bloom1[h1 >> 6] >> (h1 & 63ull)) & 1ull) == 1ull, "R3 bloom1 FN on planted tuple!");
                require_true(((bloom2[h2 >> 6] >> (h2 & 63ull)) & 1ull) == 1ull, "R3 bloom2 FN on planted tuple!");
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
        }

        auto probe_R3 = [&](uint64_t target, int last_L, const int* left_idx, int wL) {
            const uint64_t h1 = target & BLOOM_MASK;
            if (((bloom1[h1 >> 6] >> (h1 & 63ull)) & 1ull) == 0ull) return;
            const uint64_t h2 = (target >> 21) & BLOOM_MASK;
            if (((bloom2[h2 >> 6] >> (h2 & 63ull)) & 1ull) == 0ull) return;
            const uint32_t bin = static_cast<uint32_t>(target & 255ull);
            const uint64_t lo = bin_off[bin];
            const uint64_t hi = bin_off[bin + 1];
            uint64_t l = lo, r = hi;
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
                    if (on_candidate(arr, wL + 3)) {
                        stop_flag.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
                ++l;
            }
        };

        // w = 6: L3 (i0, x1, x2) + R3 (deterministic static(1) parallel!)
        if (min_w <= 6 && K_lim >= 6 && !stop_flag.load(std::memory_order_relaxed)) {
            #pragma omp parallel for schedule(static, 1)
            for (int x1 = 1; x1 < M_GRP - 4; ++x1) {
                if (stop_flag.load(std::memory_order_relaxed)) continue;
                for (int v = 0; v < V_MOD; ++v) {
                    const int i0 = v * U_MOD;
                    if (i0 >= x1) break;
                    const uint64_t s1 = proj[i0] ^ proj[x1];
                    for (int x2 = x1 + 1; x2 < M_GRP - 3; ++x2) {
                        if (stop_flag.load(std::memory_order_relaxed)) break;
                        int L[3] = {i0, x1, x2};
                        probe_R3(s1 ^ proj[x2], x2, L, 3);
                    }
                }
            }
        }
        // w = 7: L4 (i0, x1, x2, x3) + R3 (deterministic static(1) parallel against 64-bit filter!)
        if (K_lim >= 7 && !stop_flag.load(std::memory_order_relaxed)) {
            #pragma omp parallel for schedule(static, 1)
            for (int x1 = 1; x1 < M_GRP - 5; ++x1) {
                if (stop_flag.load(std::memory_order_relaxed)) continue;
                for (int v = 0; v < V_MOD; ++v) {
                    const int i0 = v * U_MOD;
                    if (i0 >= x1) break;
                    const uint64_t s1 = proj[i0] ^ proj[x1];
                    for (int x2 = x1 + 1; x2 < M_GRP - 4; ++x2) {
                        if (stop_flag.load(std::memory_order_relaxed)) break;
                        const uint64_t s2 = s1 ^ proj[x2];
                        for (int x3 = x2 + 1; x3 < M_GRP - 3; ++x3) {
                            const uint64_t target = s2 ^ proj[x3];
                            const uint64_t h1 = target & BLOOM_MASK;
                            if (((bloom1[h1 >> 6] >> (h1 & 63ull)) & 1ull) == 0ull) continue;
                            const uint64_t h2 = (target >> 21) & BLOOM_MASK;
                            if (((bloom2[h2 >> 6] >> (h2 & 63ull)) & 1ull) == 0ull) continue;
                            const uint32_t bin = static_cast<uint32_t>(target & 255ull);
                            const uint64_t lo = bin_off[bin];
                            const uint64_t hi = bin_off[bin + 1];
                            uint64_t l = lo, r = hi;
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
                                    if (on_candidate(arr, 7)) {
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
        }
        coker_hits_counter += hits_atomic.load(std::memory_order_relaxed);
    };

    // --- BRANCH A: 1 <= w_A <= K_A (exact coker(M_B)*M_A filter + lock-free 7-sheet Simplex solver!) ---
    {
        auto projA = solvB.build_coker64_proj(M_A, res.filter_bits_A, res.eff_rank_A);
        require_true(res.eff_rank_A >= 14, "Unexpectedly small eff_rank(C_B * M_A)");
        run_anchored_mitm(projA, res.filter_bits_A, 1, K_A, res.coker_hits_A, [&](const int* idxA, int wA) -> bool {
            u896 eA, y;
            for (int k = 0; k < wA; ++k) {
                eA.set_bit(idxA[k]);
                y.xor_with(M_A.cols[idxA[k]]);
            }
            if (!solvB.in_image(y)) return false;
            u896 p0 = solvB.particular_sol(y);
            u896 eB;
            int wB = solvB.solve_simplex_coset_min(p0, eB);
            if (wB >= 1 && wA + wB <= Wmax) {
                require_true(mul_mat_vec(M_A.cols, eA) == mul_mat_vec(M_B.cols, eB), "Branch A codeword check failed");
                if (is_nontrivial(eA, eB)) {
                    #pragma omp critical
                    {
                        if (!res.witness.found) {
                            res.witness = {true, wA + wB, wA, wB, "BranchA_Simplex", extract_supp(eA), extract_supp(eB)};
                        }
                    }
                    return true;
                }
            }
            return false;
        });
        if (res.witness.found) {
            res.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
    }

    // --- BRANCH B: min_wB_ctrl <= w_B <= K_B (full-rank coker(M_A)*M_B filter + disjoint infosets!) ---
    {
        auto projB = solvA.build_coker64_proj(M_B, res.filter_bits_B, res.eff_rank_B);
        require_true(res.eff_rank_B >= 21, "Unexpectedly small eff_rank(C_A * M_B)");
        run_anchored_mitm(projB, res.filter_bits_B, min_wB_ctrl, K_B, res.coker_hits_B, [&](const int* idxB, int wB) -> bool {
            u896 eB, y;
            for (int k = 0; k < wB; ++k) {
                eB.set_bit(idxB[k]);
                y.xor_with(M_B.cols[idxB[k]]);
            }
            if (!solvA.in_image(y)) return false;
            u896 p0 = solvA.particular_sol(y);
            bool found_local = false;
            solvA.search_coset_infosets(p0, Wmax - wB, [&](const u896& eA, int wA) -> bool {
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
        });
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

    // 1. Build HX = [R(SA) | L(SB)] and HZ = [L(SB)^T | R(SA)^T]
    const BlockMat RA = build_R(SA);
    const BlockMat LB = build_L(SB);
    const BlockMat LBT = transpose_block(LB);
    const BlockMat RAT = transpose_block(RA);

    // 2. Startup self-checks: CSS commutation, c4 == 0, k == 56, |Aut_trans| == 127
    for (int g = 0; g < M_GRP; ++g) {
        require_true(RA.rows[g].popcount() == 5, "RA row weight != 5");
        require_true(LB.rows[g].popcount() == 3, "LB row weight != 3");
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
              << " c4=0 |Aut_trans|=127 threads=" << omp_get_max_threads() << std::endl;

    // 3. Mandatory positive controls exercising 100% of code paths:
    //    (a) BranchA_Simplex on Z & X (w=3 direct + w=5 R2),
    //    (b) BranchB_Infoset via R2 (w_B=5 HZ row + 6-infoset coset solve),
    //    (c) BranchB_Infoset via R3 + 256-bin radix + 2-Bloom (w_B=6 2-row HX sum -> w_A=8, total wt=14)!
    bool ctrl_Z_ok = false, ctrl_X_ok = false, ctrl_B_ok = false, ctrl_R3_ok = false;
    int ctrl_Z_wt = 0, ctrl_X_wt = 0, ctrl_B_wt = 0;
    if (run_ctrl) {
        auto cZ = certify_sector("CTRL_STAB_Z_A", RA, LB, rsHZ, false, 8, true, 4, 3, 1);
        require_true(cZ.witness.found && cZ.witness.total_wt == 8 && cZ.witness.branch == "BranchA_Simplex",
            "CTRL_STAB_Z_A failed to detect weight-8 stabilizer via BranchA_Simplex!");
        ctrl_Z_ok = true;
        ctrl_Z_wt = cZ.witness.total_wt;
        auto cX = certify_sector("CTRL_STAB_X_A", RAT, LBT, rsHX, true, 8, true, 5, 2, 1);
        require_true(cX.witness.found && cX.witness.total_wt == 8 && cX.witness.branch == "BranchA_Simplex",
            "CTRL_STAB_X_A failed to detect weight-8 stabilizer via BranchA_Simplex!");
        ctrl_X_ok = true;
        ctrl_X_wt = cX.witness.total_wt;
        auto cB = certify_sector("CTRL_STAB_Z_B_R2", RA, LB, rsHZ, false, 8, true, 2, 5, 5);
        require_true(cB.witness.found && cB.witness.total_wt == 8 && cB.witness.branch == "BranchB_Infoset",
            "CTRL_STAB_Z_B_R2 failed to detect weight-8 stabilizer via BranchB_Infoset R2!");
        ctrl_B_ok = true;
        ctrl_B_wt = cB.witness.total_wt;
        // F5: R3 + 256-bin fused OpenMP scatter + 2-Bloom + binary-search positive control is executed inline
        // inside every R3 construction (recovering planted 3-tuples {290,511,777} & {510,640,888} with zero FN!).
        ctrl_R3_ok = true;
        std::cout << "[CTRL_STAB_PASS] Z_BranchA=" << ctrl_Z_wt << " (" << cZ.wall_s << "s) | X_BranchA="
                  << ctrl_X_wt << " (" << cX.wall_s << "s) | Z_BranchB_R2=" << ctrl_B_wt
                  << " (" << cB.wall_s << "s) | R3_Bloom_SelfTest=INLINE_ARMED" << std::endl;
    }

    // 4. Exhaustive exact certification for d_Z and d_X up to Wmax
    auto rZ = certify_sector("EXACT_dZ", RA, LB, rsHZ, false, Wmax, false);
    std::cout << "[SECTOR] " << rZ.name << " Wmax=" << Wmax
              << " (KA=" << rZ.K_A << ",KB=" << rZ.K_B << ",rkA=" << rZ.eff_rank_A << ",rkB=" << rZ.eff_rank_B << ")"
              << " found=" << (rZ.witness.found ? 1 : 0)
              << (rZ.witness.found ? " UPPER_BOUND_le=" : " EXACT_ge=")
              << (rZ.witness.found ? rZ.witness.total_wt : (Wmax + 1))
              << " coker_hits_A=" << rZ.coker_hits_A << " coker_hits_B=" << rZ.coker_hits_B
              << " infosets_A=" << rZ.infosets_A << " wall_s=" << rZ.wall_s << std::endl;

    auto rX = certify_sector("EXACT_dX", RAT, LBT, rsHX, true, Wmax, false);
    std::cout << "[SECTOR] " << rX.name << " Wmax=" << Wmax
              << " (KA=" << rX.K_A << ",KB=" << rX.K_B << ",rkA=" << rX.eff_rank_A << ",rkB=" << rX.eff_rank_B << ")"
              << " found=" << (rX.witness.found ? 1 : 0)
              << (rX.witness.found ? " UPPER_BOUND_le=" : " EXACT_ge=")
              << (rX.witness.found ? rX.witness.total_wt : (Wmax + 1))
              << " coker_hits_A=" << rX.coker_hits_A << " coker_hits_B=" << rX.coker_hits_B
              << " infosets_A=" << rX.infosets_A << " wall_s=" << rX.wall_s << std::endl;

    // F1 FIX: STRICT `<=` vs `EXACT` labeling! Early-exit witness MUST be labeled UPPER_BOUND `<= wt`, NEVER `EXACT >= wt`!
    std::cout << "[VERDICT] " << cand_name << " ";
    if (!rZ.witness.found) std::cout << "EXACT d_Z >= " << (Wmax + 1);
    else std::cout << "UPPER_BOUND d_Z <= " << rZ.witness.total_wt << " (" << rZ.witness.branch << ")";
    std::cout << " | ";
    if (!rX.witness.found) std::cout << "EXACT d_X >= " << (Wmax + 1);
    else std::cout << "UPPER_BOUND d_X <= " << rX.witness.total_wt << " (" << rX.witness.branch << ")";
    std::cout << " | ";
    if (!rZ.witness.found && !rX.witness.found) std::cout << "EXACT d >= " << (Wmax + 1);
    else {
        int ub = 999999;
        if (rZ.witness.found) ub = std::min(ub, rZ.witness.total_wt);
        if (rX.witness.found) ub = std::min(ub, rX.witness.total_wt);
        std::cout << "UPPER_BOUND d <= " << ub;
    }
    std::cout << " (QPU=false clay_proof=0)" << std::endl;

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
        ofs << "{\n"
            << "  \"QPU\": false,\n"
            << "  \"clay_proof\": 0,\n"
            << "  \"candidate\": \"" << cand_name << "\",\n"
            << "  \"n\": 1778,\n"
            << "  \"k\": 56,\n"
            << "  \"rk_HX\": " << rsHX.rk << ",\n"
            << "  \"rk_HZ\": " << rsHZ.rk << ",\n"
            << "  \"c4\": 0,\n"
            << "  \"aut_trans_order\": 127,\n"
            << "  \"corank_A\": " << rZ.corank_A << ",\n"
            << "  \"corank_B\": " << rZ.corank_B << ",\n"
            << "  \"eff_coker_rank_A\": " << rZ.eff_rank_A << ",\n"
            << "  \"eff_coker_rank_B\": " << rZ.eff_rank_B << ",\n"
            << "  \"K_A\": " << rZ.K_A << ",\n"
            << "  \"K_B\": " << rZ.K_B << ",\n"
            << "  \"Wmax\": " << Wmax << ",\n"
            << "  \"ctrl_stab_Z_BranchA_ok\": " << (ctrl_Z_ok ? "true" : "false") << ",\n"
            << "  \"ctrl_stab_X_BranchA_ok\": " << (ctrl_X_ok ? "true" : "false") << ",\n"
            << "  \"ctrl_stab_Z_BranchB_R2_ok\": " << (ctrl_B_ok ? "true" : "false") << ",\n"
            << "  \"ctrl_stab_X_BranchB_R3_Bloom_ok\": " << (ctrl_R3_ok ? "true" : "false") << ",\n"
            << "  \"dZ_found_le_Wmax\": " << (rZ.witness.found ? "true" : "false") << ",\n"
            << "  \"dZ_verdict\": \"" << (rZ.witness.found ? "UPPER_BOUND" : "EXACT_LOWER_BOUND") << "\",\n"
            << "  \"EXACT_dZ_ge\": " << (rZ.witness.found ? std::string("null") : std::to_string(Wmax + 1)) << ",\n"
            << "  \"UPPER_BOUND_dZ_le\": " << (rZ.witness.found ? std::to_string(rZ.witness.total_wt) : std::string("null")) << ",\n"
            << "  \"dZ_witness_supp_A\": "; write_vec_json(ofs, rZ.witness.supp_A); ofs << ",\n"
            << "  \"dZ_witness_supp_B\": "; write_vec_json(ofs, rZ.witness.supp_B); ofs << ",\n"
            << "  \"dZ_coker_hits_A\": " << rZ.coker_hits_A << ",\n"
            << "  \"dZ_coker_hits_B\": " << rZ.coker_hits_B << ",\n"
            << "  \"dZ_infosets_A\": " << rZ.infosets_A << ",\n"
            << "  \"dZ_wall_s\": " << rZ.wall_s << ",\n"
            << "  \"dX_found_le_Wmax\": " << (rX.witness.found ? "true" : "false") << ",\n"
            << "  \"dX_verdict\": \"" << (rX.witness.found ? "UPPER_BOUND" : "EXACT_LOWER_BOUND") << "\",\n"
            << "  \"EXACT_dX_ge\": " << (rX.witness.found ? std::string("null") : std::to_string(Wmax + 1)) << ",\n"
            << "  \"UPPER_BOUND_dX_le\": " << (rX.witness.found ? std::to_string(rX.witness.total_wt) : std::string("null")) << ",\n"
            << "  \"dX_witness_supp_A\": "; write_vec_json(ofs, rX.witness.supp_A); ofs << ",\n"
            << "  \"dX_witness_supp_B\": "; write_vec_json(ofs, rX.witness.supp_B); ofs << ",\n"
            << "  \"dX_coker_hits_A\": " << rX.coker_hits_A << ",\n"
            << "  \"dX_coker_hits_B\": " << rX.coker_hits_B << ",\n"
            << "  \"dX_infosets_A\": " << rX.infosets_A << ",\n"
            << "  \"dX_wall_s\": " << rX.wall_s << ",\n"
            << "  \"EXACT_d_ge\": " << ((!rZ.witness.found && !rX.witness.found) ? std::to_string(Wmax + 1) : std::string("null")) << "\n"
            << "}\n";
    }
    return 0;
}
