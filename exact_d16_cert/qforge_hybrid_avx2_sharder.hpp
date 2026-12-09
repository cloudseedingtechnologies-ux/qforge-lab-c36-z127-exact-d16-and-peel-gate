// qforge_hybrid_avx2_sharder.hpp — 32B-Aligned AVX2 BitVec + Deterministic Hybrid P/E-Core Sharder
// Self-test: g++ -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra -Werror -DQFORGE_SHARDER_SELFTEST -x c++ qforge_hybrid_avx2_sharder.hpp -o test_hybrid_sharder
#ifndef QFORGE_HYBRID_AVX2_SHARDER_HPP
#define QFORGE_HYBRID_AVX2_SHARDER_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <omp.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace qforge {

static inline void require_ok(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

// -----------------------------------------------------------------------------
// 1. 32-Byte Aligned AVX2 Bit-Vector (`YMM_CNT = 2` -> 512b; `YMM_CNT = 4` -> 1024b)
// -----------------------------------------------------------------------------
template <int YMM_CNT>
struct alignas(32) Avx2BitVec {
    static_assert(YMM_CNT >= 1 && YMM_CNT <= 8, "YMM_CNT must be in [1..8]");
    static constexpr int NW64 = YMM_CNT * 4;

    alignas(32) uint64_t w[NW64];

    inline Avx2BitVec() noexcept { clear(); }

    inline bool operator==(const Avx2BitVec& o) const noexcept {
        __m256i diff = _mm256_xor_si256(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(w)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(o.w)));
        for (int i = 1; i < YMM_CNT; ++i) {
            const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 4 * i));
            const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(o.w + 4 * i));
            diff = _mm256_or_si256(diff, _mm256_xor_si256(a, b));
        }
        return _mm256_testz_si256(diff, diff) != 0;
    }

    inline void clear() noexcept {
        const __m256i z = _mm256_setzero_si256();
        for (int i = 0; i < YMM_CNT; ++i) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(w + 4 * i), z);
        }
    }

    inline void set_bit(int b) noexcept {
        w[b >> 6] |= (1ull << (b & 63));
    }

    inline void flip_bit(int b) noexcept {
        w[b >> 6] ^= (1ull << (b & 63));
    }

    inline bool get_bit(int b) const noexcept {
        return ((w[b >> 6] >> (b & 63)) & 1ull) != 0ull;
    }

    inline void xor_with(const Avx2BitVec& o) noexcept {
        for (int i = 0; i < YMM_CNT; ++i) {
            const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 4 * i));
            const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(o.w + 4 * i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w + 4 * i), _mm256_xor_si256(a, b));
        }
    }

    inline void xor_pair(const Avx2BitVec& a, const Avx2BitVec& b) noexcept {
        for (int i = 0; i < YMM_CNT; ++i) {
            const __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.w + 4 * i));
            const __m256i vb = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.w + 4 * i));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w + 4 * i), _mm256_xor_si256(va, vb));
        }
    }

    inline bool is_zero() const noexcept {
        __m256i acc = _mm256_load_si256(reinterpret_cast<const __m256i*>(w));
        for (int i = 1; i < YMM_CNT; ++i) {
            acc = _mm256_or_si256(acc, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 4 * i)));
        }
        return _mm256_testz_si256(acc, acc) != 0;
    }

    inline int popcount() const noexcept {
        int s = 0;
        for (int i = 0; i < NW64; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }

    inline int and_popcount(const Avx2BitVec& o) const noexcept {
        int s = 0;
        for (int i = 0; i < NW64; ++i) s += __builtin_popcountll(w[i] & o.w[i]);
        return s;
    }

    inline int parity_dot(const Avx2BitVec& o) const noexcept {
        uint64_t acc = 0ull;
        for (int i = 0; i < NW64; ++i) acc ^= (w[i] & o.w[i]);
        return __builtin_popcountll(acc) & 1;
    }
};

using u512_avx2  = Avx2BitVec<2>; // 64 B  (2 YMMs) -> SL(2, F_8) M = 504
using u1024_avx2 = Avx2BitVec<4>; // 128 B (4 YMMs) -> Z127xZ7    M = 889
static_assert(sizeof(u512_avx2) == 64 && alignof(u512_avx2) == 32, "u512_avx2 ABI check");
static_assert(sizeof(u1024_avx2) == 128 && alignof(u1024_avx2) == 32, "u1024_avx2 ABI check");

// -----------------------------------------------------------------------------
// 2. Zero-sudo Linux P-Core / E-Core Capacity Detector & Deterministic Sharder
// -----------------------------------------------------------------------------
class HybridStaticSharder {
public:
    struct ThreadSlot {
        int      cpu_id;
        uint64_t rel_speed; // e.g., ~1024 P-core vs ~620 E-core, or max_freq MHz
    };

    void init_topology(int requested_threads = 0, bool pin_threads = true) {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        require_ok(sched_getaffinity(0, sizeof(cpu_set_t), &allowed) == 0,
                   "sched_getaffinity failed");

        std::vector<ThreadSlot> avail;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) continue;
            avail.push_back(ThreadSlot{cpu, read_cpu_rel_speed(cpu)});
        }
        require_ok(!avail.empty(), "No allowed CPUs found in affinity mask");

        // Sort fastest cores (P-cores) first so partial thread counts always grab fastest allowed cores first:
        std::stable_sort(avail.begin(), avail.end(), [](const ThreadSlot& a, const ThreadSlot& b) {
            return a.rel_speed > b.rel_speed;
        });

        const int max_t = (requested_threads > 0)
            ? std::min(requested_threads, static_cast<int>(avail.size()))
            : std::min(omp_get_max_threads(), static_cast<int>(avail.size()));
        require_ok(max_t >= 1, "Invalid thread count in HybridStaticSharder");

        slots_.assign(avail.begin(), avail.begin() + max_t);
        pin_enabled_ = pin_threads;
        omp_set_dynamic(0);

        if (pin_enabled_) {
            const int nt = static_cast<int>(slots_.size());
            #pragma omp parallel num_threads(nt)
            {
                const int tid = omp_get_thread_num();
                cpu_set_t single;
                CPU_ZERO(&single);
                CPU_SET(slots_[tid].cpu_id, &single);
                (void)sched_setaffinity(0, sizeof(cpu_set_t), &single);
            }
        }
    }

    // Build an immutable deterministic partition `[beg(tid), end(tid))` over `[0 .. num_jobs)`
    // weighted by BOTH `job_costs[j]` AND `slots_[tid].rel_speed`!
    void build_partition(const std::vector<uint64_t>& job_costs) {
        const int nt = num_threads();
        require_ok(nt >= 1, "Call init_topology() before build_partition()");
        const int nj = static_cast<int>(job_costs.size());
        job_beg_.assign(nt, 0);
        job_end_.assign(nt, 0);
        if (nj == 0) return;

        unsigned __int128 total_work = 0;
        for (uint64_t w : job_costs) total_work += (w > 0 ? w : 1ull);

        uint64_t total_speed = 0;
        for (const auto& s : slots_) total_speed += s.rel_speed;
        require_ok(total_speed > 0, "Total CPU speed weight must be positive");

        unsigned __int128 cum_speed = 0;
        unsigned __int128 cum_work  = 0;
        int cur_job = 0;

        for (int t = 0; t < nt; ++t) {
            job_beg_[t] = cur_job;
            cum_speed += slots_[t].rel_speed;
            if (t == nt - 1) {
                cur_job = nj;
            } else {
                const unsigned __int128 target = (total_work * cum_speed) / total_speed;
                while (cur_job < nj && cum_work < target) {
                    const uint64_t w = (job_costs[cur_job] > 0) ? job_costs[cur_job] : 1ull;
                    if (cum_work + (w >> 1) >= target && cur_job > job_beg_[t]) break;
                    cum_work += w;
                    ++cur_job;
                }
            }
            job_end_[t] = cur_job;
        }
        require_ok(job_beg_[0] == 0 && job_end_[nt - 1] == nj, "Partition boundary mismatch");
        for (int t = 0; t + 1 < nt; ++t) {
            require_ok(job_beg_[t] <= job_end_[t] && job_end_[t] == job_beg_[t + 1],
                       "Non-contiguous thread shard detected");
        }
    }

    inline int num_threads() const noexcept { return static_cast<int>(slots_.size()); }
    inline int beg(int tid)  const noexcept { return job_beg_[tid]; }
    inline int end(int tid)  const noexcept { return job_end_[tid]; }
    inline const std::vector<ThreadSlot>& slots() const noexcept { return slots_; }

    static inline uint64_t binom_cost(int n_rem, int k_inner) noexcept {
        if (k_inner <= 0) return 1ull;
        if (n_rem < k_inner) return 1ull;
        const uint64_t n = static_cast<uint64_t>(n_rem);
        if (k_inner == 1) return n;
        if (k_inner == 2) return (n * (n - 1ull)) / 2ull;
        if (k_inner == 3) return (n * (n - 1ull) * (n - 2ull)) / 6ull;
        return (n * (n - 1ull) * (n - 2ull) * (n - 3ull)) / 24ull;
    }

private:
    std::vector<ThreadSlot> slots_;
    std::vector<int>        job_beg_;
    std::vector<int>        job_end_;
    bool                    pin_enabled_ = true;

    static uint64_t read_sysfs_u64(const std::string& path) {
        std::ifstream f(path);
        if (!f.good()) return 0ull;
        uint64_t val = 0ull;
        f >> val;
        return f.fail() ? 0ull : val;
    }

    static uint64_t read_cpu_rel_speed(int cpu) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        const uint64_t cap = read_sysfs_u64(base + "/cpu_capacity");
        if (cap > 0ull) return cap;
        const uint64_t khz = read_sysfs_u64(base + "/cpufreq/cpuinfo_max_freq");
        if (khz > 0ull) return std::max<uint64_t>(1ull, khz / 1000ull);
        return 1024ull;
    }
};

} // namespace qforge

#ifdef QFORGE_SHARDER_SELFTEST
int main() {
    using namespace qforge;

    u1024_avx2 a, b;
    a.clear(); b.clear();
    require_ok(a.is_zero(), "Cleared u1024_avx2 must be zero");
    for (int bit : {0, 63, 64, 255, 511, 888}) a.set_bit(bit);
    for (int bit : {63, 255, 700, 888})        b.set_bit(bit);
    require_ok(a.popcount() == 6 && b.popcount() == 4, "popcount mismatch");
    require_ok(a.and_popcount(b) == 3 && a.parity_dot(b) == 1, "and_popcount/parity mismatch");
    a.xor_with(b);
    require_ok(a.popcount() == 4 && a.get_bit(700) && !a.get_bit(888), "AVX2 xor_with mismatch");

    HybridStaticSharder sharder;
    sharder.init_topology(0, true);
    const int M = 504;
    std::vector<uint64_t> costs(M - 7);
    for (int i0 = 0; i0 <= M - 8; ++i0) {
        costs[i0] = HybridStaticSharder::binom_cost(M - 1 - i0, 3);
    }
    sharder.build_partition(costs);

    const int nt = sharder.num_threads();
    constexpr int NBINS = 256;
    std::vector<size_t> hist(static_cast<size_t>(nt) * NBINS, 0);

    #pragma omp parallel num_threads(nt)
    {
        const int tid = omp_get_thread_num();
        size_t* my_h  = &hist[static_cast<size_t>(tid) * NBINS];
        for (int i0 = sharder.beg(tid); i0 < sharder.end(tid); ++i0) {
            for (int i1 = i0 + 1; i1 <= 60; ++i1) {
                const uint32_t bin = static_cast<uint32_t>((i0 * 1315423911u) ^ (i1 * 2654435761u)) & 255u;
                ++my_h[bin];
            }
        }
    }
    std::vector<size_t> bin_beg(NBINS + 1, 0), off(static_cast<size_t>(nt) * NBINS, 0);
    size_t tot = 0;
    for (int b = 0; b < NBINS; ++b) {
        bin_beg[b] = tot;
        for (int t = 0; t < nt; ++t) {
            off[static_cast<size_t>(t) * NBINS + b] = tot;
            tot += hist[static_cast<size_t>(t) * NBINS + b];
        }
    }
    bin_beg[NBINS] = tot;
    std::vector<uint32_t> buf(tot, 0xffffffffu);

    #pragma omp parallel num_threads(nt)
    {
        const int tid  = omp_get_thread_num();
        size_t* my_pos = &off[static_cast<size_t>(tid) * NBINS];
        for (int i0 = sharder.beg(tid); i0 < sharder.end(tid); ++i0) {
            for (int i1 = i0 + 1; i1 <= 60; ++i1) {
                const uint32_t bin = static_cast<uint32_t>((i0 * 1315423911u) ^ (i1 * 2654435761u)) & 255u;
                buf[my_pos[bin]++] = static_cast<uint32_t>((i0 << 10) | i1);
            }
        }
    }
    for (uint32_t v : buf) require_ok(v != 0xffffffffu, "Unfilled hole in scatter table!");
    std::cout << "HYBRID_AVX2_SHARDER_SELFTEST_PASS threads=" << nt
              << " top_speed=" << sharder.slots().front().rel_speed
              << " low_speed=" << sharder.slots().back().rel_speed
              << " scattered=" << tot << "\n";
    return 0;
}
#endif

#endif // QFORGE_HYBRID_AVX2_SHARDER_HPP
