#!/usr/bin/env python3
"""Structured M_2(F_64) Generator & Pure-Block Screener for SL(2,F_5) x Z_7 (n=1680, |Aut|>=14, 0 bare asserts)."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

QPU = False
CLAY_PROOF = 0


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def build_sl2f5_x_z7_pool(seed: int = 202634, samples: int = 120000, out_json: str = "") -> dict:
    t0 = time.time()
    # 1. Exact SL(2, F_5) multiplication, inverses, and 9 conjugacy classes (idx 0 = I, unique inv = (4,0,0,4)):
    h5 = [(1, 0, 0, 1)] + [
        (a, b, c, d) for a in range(5) for b in range(5) for c in range(5) for d in range(5)
        if (a, b, c, d) != (1, 0, 0, 1) and (a * d - b * c) % 5 == 1
    ]
    require_ok(len(h5) == 120, "SL(2, F_5) order must equal 120")
    id5 = {m: i for i, m in enumerate(h5)}
    m5 = [
        [
            id5[
                (
                    (a[0] * b[0] + a[1] * b[2]) % 5,
                    (a[0] * b[1] + a[1] * b[3]) % 5,
                    (a[2] * b[0] + a[3] * b[2]) % 5,
                    (a[2] * b[1] + a[3] * b[3]) % 5,
                )
            ]
            for b in h5
        ]
        for a in h5
    ]
    v5 = [id5[(h[3] % 5, (-h[1]) % 5, (-h[2]) % 5, h[0] % 5)] for h in h5]
    neg_i = id5[(4, 0, 0, 4)]
    cls5, cid = [-1] * 120, 0
    for i in range(120):
        if cls5[i] < 0:
            for u in range(120):
                cls5[m5[m5[u][i]][v5[u]]] = cid
            cid += 1

    # 2. F_64 = GF(2)[z]/(z^6 + z + 1) (`0x43`): w3 = z^21 (F_4^*), z7 = z^9 (F_8^*), PSL(2,5) -> SL(2, F_4):
    gp6, z = [1] * 63, 1
    for i in range(1, 63):
        z <<= 1
        if z & 64:
            z ^= 0x43
        gp6[i] = z
    gl6 = {v: i for i, v in enumerate(gp6)}

    def fm6(x: int, y: int) -> int:
        return 0 if not (x and y) else gp6[(gl6[x] + gl6[y]) % 63]

    w3 = gp6[21]
    w3_sq = fm6(w3, w3)
    s_gen, t_gen = id5[(0, 1, 4, 0)], id5[(1, 1, 0, 1)]
    rep4 = {0: (1, 0, 0, 1), neg_i: (1, 0, 0, 1)}
    stk = [0]
    while stk:
        u = stk.pop()
        ru = rep4[u]
        # Exact isomorphism PSL(2, 5) -> SL(2, F_4):
        # ord(gm_s) = 2 (tr=0), ord(gm_t) = 5 (tr=w3), ord(gm_s * gm_t) = 3 (tr=1)!
        for gi, gm in ((s_gen, (1, 1, 0, 1)), (t_gen, (w3, w3, w3_sq, 0))):
            img = (
                fm6(ru[0], gm[0]) ^ fm6(ru[1], gm[2]),
                fm6(ru[0], gm[1]) ^ fm6(ru[1], gm[3]),
                fm6(ru[2], gm[0]) ^ fm6(ru[3], gm[2]),
                fm6(ru[2], gm[1]) ^ fm6(ru[3], gm[3]),
            )
            for hu in (m5[u][gi], m5[m5[u][gi]][neg_i]):
                if hu not in rep4:
                    rep4[hu] = img
                    stk.append(hu)
    require_ok(len(rep4) == 120, "PSL(2,5) -> SL(2,F_4) homomorphism incomplete")

    # Verify homomorphism property on random products!
    chk_rng = random.Random(12345)
    for _ in range(50):
        x, y = chk_rng.randrange(120), chk_rng.randrange(120)
        rx, ry = rep4[x], rep4[y]
        prod = (
            fm6(rx[0], ry[0]) ^ fm6(rx[1], ry[2]),
            fm6(rx[0], ry[1]) ^ fm6(rx[1], ry[3]),
            fm6(rx[2], ry[0]) ^ fm6(rx[3], ry[2]),
            fm6(rx[2], ry[1]) ^ fm6(rx[3], ry[3]),
        )
        require_ok(prod == rep4[m5[x][y]], "PSL(2,5) -> SL(2,F_4) homomorphism check failed!")

    # 3. Direct product G = SL(2, F_5) x Z_7 (g = 120*v + h, |G| = 840, n = 1680):
    def mg(a: int, b: int) -> int:
        return (((a // 120 + b // 120) % 7) * 120) + m5[a % 120][b % 120]

    def vg(a: int) -> int:
        return (((7 - a // 120) % 7) * 120) + v5[a % 120]

    cg = [((g // 120) << 4) | cls5[g % 120] for g in range(840)]
    inv_c = cls5[neg_i]

    # Verify exact center Z(G) has size 14:
    center = [u for u in range(840) if all(mg(u, g) == mg(g, u) for g in (s_gen, t_gen, 120))]
    require_ok(len(center) == 14, f"Expected |Z(SL(2,F_5) x Z_7)| == 14, got {len(center)}")

    def det_f64_is_zero(tup: tuple[int, ...]) -> bool:
        a0 = a1 = a2 = a3 = 0
        for g in tup:
            r, zv = rep4[g % 120], gp6[(9 * (g // 120)) % 63]
            a0 ^= fm6(r[0], zv)
            a1 ^= fm6(r[1], zv)
            a2 ^= fm6(r[2], zv)
            a3 ^= fm6(r[3], zv)
        return (fm6(a0, a3) ^ fm6(a1, a2)) == 0

    def generates_full_840(tup: tuple[int, ...]) -> bool:
        vis, q = {0}, [0]
        while q:
            u = q.pop()
            for s in tup:
                w = mg(u, s)
                if w not in vis:
                    vis.add(w)
                    q.append(w)
        return len(vis) == 840

    def gf2_rk(rows: list[int]) -> int:
        piv: dict[int, int] = {}
        for r in rows:
            while r and (b := r & -r) in piv:
                r ^= piv[b]
            if r:
                piv[r & -r] = r
        return len(piv)

    def pure_block_isd_ub(sb: tuple[int, ...], trials: int = 80) -> int:
        cols = [0] * 840
        for r in range(840):
            for b in sb:
                cols[mg(b, r)] |= (1 << r)
        irng = random.Random(77)
        order = list(range(840))
        best = 840
        for _ in range(trials):
            irng.shuffle(order)
            piv_r: dict[int, tuple[int, int]] = {}
            for idx, c in enumerate(order):
                syn, comb = cols[c], (1 << idx)
                while syn and (lb := syn & -syn) in piv_r:
                    ps, pc = piv_r[lb]
                    syn ^= ps
                    comb ^= pc
                if syn:
                    piv_r[syn & -syn] = (syn, comb)
                else:
                    wt = comb.bit_count()
                    if 0 < wt < best:
                        best = wt
        return best

    rng = random.Random(seed)
    pool = [g for g in range(1, 840) if cls5[g % 120] != inv_c]
    good = []
    seen_s: set[tuple[int, ...]] = set()
    for _ in range(samples):
        s = (0, *sorted(rng.sample(pool, 3)))
        if s in seen_s or not det_f64_is_zero(s) or not generates_full_840(s):
            continue
        d_l = [mg(vg(x), y) for x in s for y in s if x != y]
        if len(set(d_l)) < 12 or any(cls5[d % 120] == inv_c for d in d_l):
            continue
        seen_s.add(s)
        good.append((s, {cg[d] for d in d_l}, {cg[mg(x, vg(y))] for x in s for y in s if x != y}))

    print(f"[SL(2,F_5)xZ_7] M_2(F_64)-singular girth-6 generating 4-tuples: {len(good)} (from {samples} samples)")
    sb_screened = [(sb, cb, pure_block_isd_ub(sb, trials=50)) for sb, _, cb in good[:50]]
    sb_filtered = [(sb, cb, db) for sb, cb, db in sb_screened if db >= 48]
    print(f"[SL(2,F_5)xZ_7] Screened {len(sb_screened)} S_B candidates -> {len(sb_filtered)} with pure-block d_B_ub >= 48")

    hits = []
    for sa, ca, _ in good[:75]:
        for sb, cb, db_ub in sb_filtered:
            if not ca.isdisjoint(cb):
                continue
            hx = [sum(1 << mg(g, a) for a in sa) ^ sum(1 << (840 + mg(b, g)) for b in sb) for g in range(840)]
            hz = [sum(1 << mg(vg(b), g) for b in sb) ^ sum(1 << (840 + mg(g, vg(a))) for a in sa) for g in range(840)]
            # Verify CSS orthogonality H_X * H_Z^T == 0 on sample rows & exact k:
            rk_x, rk_z = gf2_rk(hx), gf2_rk(hz)
            k = 1680 - rk_x - rk_z
            if k >= 24:
                # Verify 100% FULL 840x840 CSS orthogonality H_X * H_Z^T == 0:
                ortho_ok = all((rx & rz).bit_count() % 2 == 0 for rx in hx for rz in hz)
                require_ok(ortho_ok, "CSS orthogonality failed!")
                rec = {
                    "n": 1680,
                    "k": k,
                    "rk_x": rk_x,
                    "rk_z": rk_z,
                    "w": 8,
                    "c4": 0,
                    "aut_trans_lb": 14,
                    "pure_dB_ub": db_ub,
                    "SA": list(sa),
                    "SB": list(sb),
                }
                hits.append(rec)
                print(f"HIT [[1680, {k}]] c4=0 |Aut|>=14 pure_dB_ub<={db_ub} SA={sa} SB={sb}")

    hits.sort(key=lambda r: (-r["k"], -r["pure_dB_ub"]))

    # Honest mixed-block 100-trial randomized ISD upper-bound probe on top-6 hits (catches central-involution logicals!):
    def _isd_mixed_ub(H_check: list[int], H_stab: list[int], trials: int = 100, isd_seed: int = 202634) -> int:
        rng_i = random.Random(isd_seed)
        stab_piv: dict[int, int] = {}
        for row in H_stab:
            v = row
            while v:
                p = v.bit_length() - 1
                if p in stab_piv:
                    v ^= stab_piv[p]
                else:
                    stab_piv[p] = v
                    break

        def _in_stab(v: int) -> bool:
            while v:
                p = v.bit_length() - 1
                if p not in stab_piv:
                    return False
                v ^= stab_piv[p]
            return True

        n_bits = 1680
        best = n_bits
        for _ in range(trials):
            perm = list(range(n_bits))
            rng_i.shuffle(perm)
            inv_p = [0] * n_bits
            for pos, col in enumerate(perm):
                inv_p[col] = pos
            # Permute columns and row-reduce
            piv_row: dict[int, int] = {}
            for row in H_check:
                r = 0
                x = row
                while x:
                    lsb = x & -x
                    col = lsb.bit_length() - 1
                    r |= 1 << inv_p[col]
                    x ^= lsb
                while r:
                    p = r.bit_length() - 1
                    if p in piv_row:
                        r ^= piv_row[p]
                    else:
                        piv_row[p] = r
                        break
            # Back-substitute for RREF
            pivs_asc = sorted(piv_row.keys())
            for p in pivs_asc:
                rp = piv_row[p]
                for q in pivs_asc:
                    if q > p and ((piv_row[q] >> p) & 1):
                        piv_row[q] ^= rp
            free_cols = [c for c in range(n_bits) if c not in piv_row]
            for f in free_cols:
                cw_p = 1 << f
                for p, rp in piv_row.items():
                    if (rp >> f) & 1:
                        cw_p |= 1 << p
                wt = cw_p.bit_count()
                if wt < best:
                    # Unpermute back to original basis and check non-triviality
                    cw = 0
                    x = cw_p
                    while x:
                        lsb = x & -x
                        cw |= 1 << perm[lsb.bit_length() - 1]
                        x ^= lsb
                    if not _in_stab(cw):
                        best = wt
        return best

    isd_probed_top6: list[dict] = []
    for idx_h, h in enumerate(hits[:6]):
        sa, sb = h["SA"], h["SB"]
        hx = [sum(1 << mg(g, a) for a in sa) ^ sum(1 << (840 + mg(b, g)) for b in sb) for g in range(840)]
        hz = [sum(1 << mg(vg(b), g) for b in sb) ^ sum(1 << (840 + mg(g, vg(a))) for a in sa) for g in range(840)]
        dz = _isd_mixed_ub(hx, hz, trials=100, isd_seed=seed + 100 + idx_h)
        dx = _isd_mixed_ub(hz, hx, trials=100, isd_seed=seed + 200 + idx_h)
        d_ub = min(dz, dx)
        h["dZ_isd100_ub"] = dz
        h["dX_isd100_ub"] = dx
        h["d_isd100_ub"] = d_ub
        h["kd2n_ub"] = round(h["k"] * d_ub * d_ub / 1680.0, 2)
        isd_probed_top6.append({
            "rank": idx_h, "k": h["k"], "dZ_isd100_ub": dz, "dX_isd100_ub": dx,
            "d_isd100_ub": d_ub, "kd2n_ub": h["kd2n_ub"],
        })

    summary = {
        "group": "SL(2, F_5) x Z_7",
        "group_order": 840,
        "n": 1680,
        "center_order": 14,
        "seed": seed,
        "samples": samples,
        "singular_girth6_tuples": len(good),
        "sb_screened_ge48": len(sb_filtered),
        "hits_count": len(hits),
        "wall_s": round(time.time() - t0, 2),
        "isd_probed_top6": isd_probed_top6,
        "top_hits": hits[:25],
    }
    if out_json:
        out_p = Path(out_json)
        tmp_p = out_p.with_name(f"{out_p.name}.part.{os.getpid()}")
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, out_p)
    print(f"[SL(2,F_5)xZ_7_DONE] hits={len(hits)} wall_s={summary['wall_s']}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=202634)
    ap.add_argument("--samples", type=int, default=120000)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    build_sl2f5_x_z7_pool(args.seed, args.samples, args.out_json)
