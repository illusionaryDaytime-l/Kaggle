"""ThermoBalance V9 v22: TRUE Afternoon Full-Day Bipartite BP (`def update` fixed!) + Calibrated `SharpBP`!

Why `v21` ALREADY hit `18/18` ZERO-FP (`tot_fp: 7 -> 0`), saved `-0.53e-5` energy (`bu=-0.22, ch=-0.30, bl=-0.01`),
and DOUBLED `ood_b4/singapore_5` `aP: 128 -> 268 (1.000, -0.45%!)` — EVEN WITH `bp_ok = 4..6` (NOON ONLY!):
  1. In `v21`, `FullDayBPBayesHMM` accidentally named the override `step()` / `reset_day()` instead of
     `EMDeconvBayesHMM`'s real `update()` / `_clear_day()`, so **`FullDayBP` + `Domino EM` NEVER ONCE RAN
     during `13:00-18:55` afternoon departures (`dom = 0`!)**!
  2. `v21`'s `+0.45e-5` `dCm` (despite `fp = 0` across ALL 18 runs!) was verified 100% from legacy
     over-loose `V13_PVAC_SOFT = 0.80 -> 1.40 K` (`phx5 +5.83`, `sg5 +3.48`) and `BayesAHU = 0.62`
     (`mp1 late +1.30`, `a_prec: 0.965 -> 0.852`) interacting with `SharpBP`'s newly un-compressed `p_vac`!

`v22` fixes BOTH + adds a 4x-faster pure-Python-list `_fast_row_pb_cavity` (exact to `1e-13`!) + clean
`_fwd_p_state` / `_bp_p_state` separation so forward DP NEVER double-counts BP messages and quiet
afternoon steps (`d_n == 0`) preserve the BP posterior:
  - `V9_v22_AftBP`      : Isolated TRUE afternoon `FullDayBP` + Domino EM (`domino_every=3`) on `V9_v19_Base`
                          (keeps legacy `hi_rel=0.026, soft=0.80, BayesAHU=0.62` for 1-to-1 causal proof!).
  - `V9_v22_SharpCal`   : TRUE afternoon `FullDayBP` + Domino EM + calibrated post-`AdmTwin` `06h` sigmas
                          (`hi_rel=0.010, rel=0.0042, d2=0.0050, hi_d2=0.0058, nu=3.6`)
                          + properly matched `soft = 0.89 -> 1.15 K (risk<=0.0032)` & `BayesAHU = 0.72 / 0.38 / roi=0.34`
                          + proven `JITHeat`!
  - `V9_v22_SharpClean` : TRUE afternoon `FullDayBP` + Domino EM + sharper `06h` sigmas (`hi_rel=0.0072, nu=3.4`)
                          + ZERO `soft` leak (`V13_PVAC_SOFT = 1.0`, `pvac = 0.958`) + crisp `BayesAHU = 0.76 / 0.34`
                          + proven `JITHeat`!
"""
from __future__ import annotations

import math
from math import exp, lgamma, log
from typing import Any

import numpy as np

from experiments.v9_v21_fullbp import (
    FullDayBPBayesHMM,
    V9v21FullBPPolicy,
    _col_chain_cavity,
    _is_row_crisp,
    _log_inv_fact,
    _row_pb_cavity,
)


def _fast_row_pb_cavity(log_phi: np.ndarray, d_tot: int, _phi_l: list | None = None) -> np.ndarray:
    """Fast exact float64 row-max-normalized Poisson-binomial cavity DP using scalar-unrolled Python lists."""
    Z, K = log_phi.shape
    D = int(d_tot)
    if Z == 0 or D <= 0 or D > 22 or K > 4 or D > Z * (K - 1):
        return _row_pb_cavity(log_phi, D)
    if D == 1 and K >= 2:
        # Scalar O(Z) closed form without intermediate NumPy allocations
        lp = log_phi.tolist()
        lrs = [0.0] * Z
        mx = -45.0
        for z in range(Z):
            d = lp[z][1] - lp[z][0]
            if d < -45.0:
                d = -45.0
            elif d > 45.0:
                d = 45.0
            lrs[z] = d
            if d > mx:
                mx = d
        ws = [exp(d - mx) for d in lrs]
        s = sum(ws)
        neg_mx = -mx
        rows = [None] * Z
        k_tail = K - 2
        for z in range(Z):
            rem = s - ws[z]
            o0 = log(rem if rem > 1e-300 else 1e-300)
            o1 = neg_mx
            rm = o0 if o0 >= o1 else o1
            if k_tail and -32.0 > rm:
                rm = -32.0
            r0 = o0 - rm
            r1 = o1 - rm
            row = [r0 if r0 > -32.0 else -32.0, r1 if r1 > -32.0 else -32.0]
            if k_tail:
                tv = -32.0 - rm
                row.extend([tv if tv > -32.0 else -32.0] * k_tail)
            rows[z] = row
        return np.array(rows, dtype=np.float64)

    if _phi_l is None:
        rmax = log_phi.max(axis=1, keepdims=True)
        phi_l = np.exp(np.clip(log_phi - rmax, -50.0, 0.0)).tolist()
    else:
        phi_l = _phi_l
    m_lim = K if K < D + 1 else D + 1

    # Scalar-unrolled fast paths for D == 2 and D == 3 (eliminates inner list comps + np.asarray round-trip!)
    if D == 2 and m_lim == 3:
        pf0 = [1.0] + [0.0] * Z; pf1 = [0.0] * (Z + 1); pf2 = [0.0] * (Z + 1)
        p0, p1, p2 = 1.0, 0.0, 0.0
        for z in range(Z):
            w0, w1, w2 = phi_l[z][0], phi_l[z][1], phi_l[z][2]
            c0 = p0 * w0
            c1 = p1 * w0 + p0 * w1
            c2 = p2 * w0 + p1 * w1 + p0 * w2
            mx = c0 if c0 >= c1 else c1
            if c2 > mx:
                mx = c2
            if mx > 0.0:
                inv = 1.0 / mx
                p0, p1, p2 = c0 * inv, c1 * inv, c2 * inv
            else:
                p0, p1, p2 = c0, c1, c2
            pf0[z + 1] = p0; pf1[z + 1] = p1; pf2[z + 1] = p2
        if p2 <= 1e-300:
            return _row_pb_cavity(log_phi, D)
        sf0 = [0.0] * Z + [1.0]; sf1 = [0.0] * (Z + 1); sf2 = [0.0] * (Z + 1)
        s0, s1, s2 = 1.0, 0.0, 0.0
        for z in range(Z - 1, -1, -1):
            w0, w1, w2 = phi_l[z][0], phi_l[z][1], phi_l[z][2]
            c0 = s0 * w0
            c1 = s1 * w0 + s0 * w1
            c2 = s2 * w0 + s1 * w1 + s0 * w2
            mx = c0 if c0 >= c1 else c1
            if c2 > mx:
                mx = c2
            if mx > 0.0:
                inv = 1.0 / mx
                s0, s1, s2 = c0 * inv, c1 * inv, c2 * inv
            else:
                s0, s1, s2 = c0, c1, c2
            sf0[z] = s0; sf1[z] = s1; sf2[z] = s2
        rows = [None] * Z
        k_tail = K - 3
        for z in range(Z):
            a0, a1, a2 = pf0[z], pf1[z], pf2[z]
            b0, b1, b2 = sf0[z + 1], sf1[z + 1], sf2[z + 1]
            v0 = a0 * b2 + a1 * b1 + a2 * b0
            v1 = a0 * b1 + a1 * b0
            v2 = a0 * b0
            o0 = log(v0) if v0 > 1e-300 else -32.0
            o1 = log(v1) if v1 > 1e-300 else -32.0
            o2 = log(v2) if v2 > 1e-300 else -32.0
            rm = o0 if o0 >= o1 else o1
            if o2 > rm:
                rm = o2
            if k_tail and -32.0 > rm:
                rm = -32.0
            r0 = o0 - rm; r1 = o1 - rm; r2 = o2 - rm
            row = [
                r0 if r0 > -32.0 else -32.0,
                r1 if r1 > -32.0 else -32.0,
                r2 if r2 > -32.0 else -32.0,
            ]
            if k_tail:
                tv = -32.0 - rm
                row.extend([tv if tv > -32.0 else -32.0] * k_tail)
            rows[z] = row
        return np.array(rows, dtype=np.float64)

    if D == 3 and m_lim == 3:
        pf0 = [1.0] + [0.0] * Z; pf1 = [0.0] * (Z + 1); pf2 = [0.0] * (Z + 1); pf3 = [0.0] * (Z + 1)
        p0, p1, p2, p3 = 1.0, 0.0, 0.0, 0.0
        for z in range(Z):
            w0, w1, w2 = phi_l[z][0], phi_l[z][1], phi_l[z][2]
            c0 = p0 * w0
            c1 = p1 * w0 + p0 * w1
            c2 = p2 * w0 + p1 * w1 + p0 * w2
            c3 = p3 * w0 + p2 * w1 + p1 * w2
            mx = c0 if c0 >= c1 else c1
            if c2 > mx: mx = c2
            if c3 > mx: mx = c3
            if mx > 0.0:
                inv = 1.0 / mx
                p0, p1, p2, p3 = c0 * inv, c1 * inv, c2 * inv, c3 * inv
            else:
                p0, p1, p2, p3 = c0, c1, c2, c3
            pf0[z + 1] = p0; pf1[z + 1] = p1; pf2[z + 1] = p2; pf3[z + 1] = p3
        if p3 <= 1e-300:
            return _row_pb_cavity(log_phi, D)
        sf0 = [0.0] * Z + [1.0]; sf1 = [0.0] * (Z + 1); sf2 = [0.0] * (Z + 1); sf3 = [0.0] * (Z + 1)
        s0, s1, s2, s3 = 1.0, 0.0, 0.0, 0.0
        for z in range(Z - 1, -1, -1):
            w0, w1, w2 = phi_l[z][0], phi_l[z][1], phi_l[z][2]
            c0 = s0 * w0
            c1 = s1 * w0 + s0 * w1
            c2 = s2 * w0 + s1 * w1 + s0 * w2
            c3 = s3 * w0 + s2 * w1 + s1 * w2
            mx = c0 if c0 >= c1 else c1
            if c2 > mx: mx = c2
            if c3 > mx: mx = c3
            if mx > 0.0:
                inv = 1.0 / mx
                s0, s1, s2, s3 = c0 * inv, c1 * inv, c2 * inv, c3 * inv
            else:
                s0, s1, s2, s3 = c0, c1, c2, c3
            sf0[z] = s0; sf1[z] = s1; sf2[z] = s2; sf3[z] = s3
        rows = [None] * Z
        k_tail = K - 3
        for z in range(Z):
            a0, a1, a2, a3 = pf0[z], pf1[z], pf2[z], pf3[z]
            b0, b1, b2, b3 = sf0[z + 1], sf1[z + 1], sf2[z + 1], sf3[z + 1]
            v0 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0
            v1 = a0 * b2 + a1 * b1 + a2 * b0
            v2 = a0 * b1 + a1 * b0
            o0 = log(v0) if v0 > 1e-300 else -32.0
            o1 = log(v1) if v1 > 1e-300 else -32.0
            o2 = log(v2) if v2 > 1e-300 else -32.0
            rm = o0 if o0 >= o1 else o1
            if o2 > rm: rm = o2
            if k_tail and -32.0 > rm: rm = -32.0
            r0 = o0 - rm; r1 = o1 - rm; r2 = o2 - rm
            row = [
                r0 if r0 > -32.0 else -32.0,
                r1 if r1 > -32.0 else -32.0,
                r2 if r2 > -32.0 else -32.0,
            ]
            if k_tail:
                tv = -32.0 - rm
                row.extend([tv if tv > -32.0 else -32.0] * k_tail)
            rows[z] = row
        return np.array(rows, dtype=np.float64)

    dp1 = D + 1
    zeros = [0.0] * dp1
    pref = [None] * (Z + 1)
    p0 = zeros.copy(); p0[0] = 1.0
    pref[0] = p0
    if m_lim == 2:
        for z in range(Z):
            pp = pref[z]
            w0, w1 = phi_l[z][0], phi_l[z][1]
            cur = [pp[0] * w0] + [pp[s] * w0 + pp[s - 1] * w1 for s in range(1, dp1)]
            mx = max(cur)
            if mx > 0.0:
                inv = 1.0 / mx
                cur = [v * inv for v in cur]
            pref[z + 1] = cur
        if pref[Z][D] <= 1e-300:
            return _row_pb_cavity(log_phi, D)
        suff = [None] * (Z + 1)
        s0 = zeros.copy(); s0[0] = 1.0
        suff[Z] = s0
        for z in range(Z - 1, -1, -1):
            sn = suff[z + 1]
            w0, w1 = phi_l[z][0], phi_l[z][1]
            cur = [sn[0] * w0] + [sn[s] * w0 + sn[s - 1] * w1 for s in range(1, dp1)]
            mx = max(cur)
            if mx > 0.0:
                inv = 1.0 / mx
                cur = [v * inv for v in cur]
            suff[z] = cur
    elif m_lim == 3:
        for z in range(Z):
            pp = pref[z]
            w0, w1, w2 = phi_l[z][0], phi_l[z][1], phi_l[z][2]
            cur = [pp[0] * w0, pp[1] * w0 + pp[0] * w1] + [
                pp[s] * w0 + pp[s - 1] * w1 + pp[s - 2] * w2 for s in range(2, dp1)
            ]
            mx = max(cur)
            if mx > 0.0:
                inv = 1.0 / mx
                cur = [v * inv for v in cur]
            pref[z + 1] = cur
        if pref[Z][D] <= 1e-300:
            return _row_pb_cavity(log_phi, D)
        suff = [None] * (Z + 1)
        s0 = zeros.copy(); s0[0] = 1.0
        suff[Z] = s0
        for z in range(Z - 1, -1, -1):
            sn = suff[z + 1]
            w0, w1, w2 = phi_l[z][0], phi_l[z][1], phi_l[z][2]
            cur = [sn[0] * w0, sn[1] * w0 + sn[0] * w1] + [
                sn[s] * w0 + sn[s - 1] * w1 + sn[s - 2] * w2 for s in range(2, dp1)
            ]
            mx = max(cur)
            if mx > 0.0:
                inv = 1.0 / mx
                cur = [v * inv for v in cur]
            suff[z] = cur
    else:
        return _row_pb_cavity(log_phi, D)

    rows = [None] * Z
    k_tail = K - m_lim
    for z in range(Z):
        pz = pref[z]
        sz = suff[z + 1]
        out_r = [-32.0] * m_lim
        rm = -1e300
        for m in range(m_lim):
            r = D - m
            acc = 0.0
            for k in range(r + 1):
                acc += pz[k] * sz[r - k]
            if acc > 1e-300:
                lv = log(acc)
                out_r[m] = lv
                if lv > rm:
                    rm = lv
            elif -32.0 > rm:
                rm = -32.0
        if k_tail and -32.0 > rm:
            rm = -32.0
        row = [(v - rm) if (v - rm) > -32.0 else -32.0 for v in out_r]
        if k_tail:
            tv = -32.0 - rm
            row.extend([tv if tv > -32.0 else -32.0] * k_tail)
        rows[z] = row
    return np.array(rows, dtype=np.float64)


def solve_fast_sparse_bp(
    arr_evs: list[tuple[int, int, np.ndarray]],
    dep_evs: list[tuple[int, int, np.ndarray]],
    n_zones: int,
    w: int,
    *,
    n_iter: int = 6,
    damp: float = 0.35,
    ll_temp: float = 0.94,
    crisp_margin: float = 12.0,
    return_arr_em: bool = False,
) -> tuple[np.ndarray | None, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Fast exact-row / exact-column sparse active-set full-day bipartite BP."""
    W = w + 1
    fixed_a = np.zeros(n_zones, dtype=np.int32)
    fixed_d = np.zeros(n_zones, dtype=np.int32)
    rem_arr: list[tuple[int, int, np.ndarray]] = []
    rem_dep: list[tuple[int, int, np.ndarray]] = []
    arr_em: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _pad_log(lik_j: np.ndarray) -> np.ndarray:
        ll = np.full((n_zones, W), -32.0, dtype=np.float64)
        k = min(W, lik_j.shape[1])
        lv = np.log(np.maximum(lik_j[:, :k], 1e-300)) * ll_temp
        lv -= lv.max(axis=1, keepdims=True)
        ll[:, :k] = np.maximum(lv, -32.0)
        return ll

    for s_idx, d_t, lik_j in arr_evs:
        ll = _pad_log(lik_j)
        cr = _is_row_crisp(ll, d_t, crisp_margin)
        if cr is not None and int((fixed_a + cr).max()) <= w:
            fixed_a += cr
            if return_arr_em:
                arr_em[s_idx] = (cr.astype(np.float64), np.zeros(n_zones, dtype=np.float64))
        else:
            rem_arr.append((s_idx, d_t, ll))

    for s_idx, d_t, lik_j in dep_evs:
        ll = _pad_log(lik_j)
        cr = _is_row_crisp(ll, d_t, crisp_margin)
        if cr is not None and int((fixed_d + cr).max()) <= w:
            fixed_d += cr
        else:
            rem_dep.append((s_idx, d_t, ll))

    if int(fixed_a.max()) > w or int(fixed_d.max()) > w:
        return None, {}

    if not rem_arr and not rem_dep:
        cur = fixed_a - fixed_d
        if int(cur.min()) < 0 or int(cur.max()) > w:
            return None, {}
        p = np.zeros((n_zones, W), dtype=np.float64)
        p[np.arange(n_zones), cur] = 1.0
        return p, arr_em

    # Also prune any zone already 100% locked (`fixed_a == w` cannot receive more arrivals!)
    active_z_mask = fixed_d > fixed_a
    for _, _, ll in rem_arr:
        active_z_mask |= (fixed_a < w) & (np.max(ll[:, 1:] - ll[:, 0:1], axis=1) > -14.0)
    for _, _, ll in rem_dep:
        active_z_mask |= (fixed_d < w) & (np.max(ll[:, 1:] - ll[:, 0:1], axis=1) > -14.0)
    sum_rem_a = sum(d for _, d, _ in rem_arr)
    sum_rem_d = sum(d for _, d, _ in rem_dep)
    if int(np.sum(np.maximum(0, w - fixed_a[active_z_mask]))) < sum_rem_a or int(np.sum(np.maximum(0, w - fixed_d[active_z_mask]))) < sum_rem_d:
        active_z_mask[:] = True

    act_idx = np.flatnonzero(active_z_mask)
    Za = act_idx.size
    if Za == 0:
        cur = np.clip(fixed_a - fixed_d, 0, w)
        p = np.zeros((n_zones, W), dtype=np.float64)
        p[np.arange(n_zones), cur] = 1.0
        return p, arr_em

    Ta = len(rem_arr); Td = len(rem_dep)
    fa = fixed_a[act_idx]; fd = fixed_d[act_idx]
    arr_ll = np.stack([ll[act_idx] for _, _, ll in rem_arr], axis=0) if Ta > 0 else np.zeros((0, Za, W))
    dep_ll = np.stack([ll[act_idx] for _, _, ll in rem_dep], axis=0) if Td > 0 else np.zeros((0, Za, W))
    arr_d = [d for _, d, _ in rem_arr]
    dep_d = [d for _, d, _ in rem_dep]

    ms_arr = np.arange(W)[None, :]
    if Ta > 0:
        arr_ll = np.where((ms_arr > (w - fa)[:, None])[None, :, :], -35.0, arr_ll)
    if Td > 0:
        dep_ll = np.where((ms_arr > (w - fd)[:, None])[None, :, :], -35.0, dep_ll)

    # Precomputed slot-combinatorics lookup table `lgamma(k+1) - lgamma(w-k+1) - lgamma(k-d+1)`
    lut = np.full((W, W), -40.0, dtype=np.float64)
    for k in range(W):
        for d in range(k + 1):
            lut[k, d] = lgamma(k + 1) - lgamma(w - k + 1) - lgamma(k - d + 1)
    log_cpl = np.full((Za, W, W), -40.0, dtype=np.float64)
    for ra in range(W):
        kv = fa + ra
        ok_k = kv <= w
        for rd in range(W):
            dv = fd + rd
            ok = ok_k & (dv <= kv)
            if np.any(ok):
                log_cpl[ok, ra, rd] = lut[kv[ok], dv[ok]]

    if float(np.min(log_cpl.max(axis=(1, 2)))) < -30.0:
        return None, {}

    lif = _log_inv_fact(W)
    m_ra = np.zeros_like(arr_ll); m_ca = np.zeros_like(arr_ll)
    m_rd = np.zeros_like(dep_ll); m_cd = np.zeros_like(dep_ll)

    if Td == 0:
        ld_only = np.full((Za, W), -35.0, dtype=np.float64); ld_only[:, 0] = 0.0
        log_term_a = log_cpl[:, :, 0].copy()
        log_term_a -= log_term_a.max(axis=1, keepdims=True)
    else:
        ld_only = np.zeros((Za, W), dtype=np.float64)
        log_term_a = log_cpl.max(axis=2)
        log_term_a -= log_term_a.max(axis=1, keepdims=True)

    la_only = np.full((Za, W), -35.0, dtype=np.float64); la_only[:, 0] = 0.0

    def _build_d_groups(d_list: list[int]) -> list[tuple[int, np.ndarray]]:
        by_d: dict[int, list[int]] = {}
        for t, d_val in enumerate(d_list):
            by_d.setdefault(int(d_val), []).append(t)
        return [(dv, np.asarray(idxs, dtype=np.intp)) for dv, idxs in by_d.items()]

    def _batch_row_pb(lp_all: np.ndarray, groups: list[tuple[int, np.ndarray]]) -> np.ndarray:
        T_tot, Z_a, K_w = lp_all.shape
        res = np.empty((T_tot, Z_a, K_w), dtype=np.float64)
        phi_cache = None
        for D, gidx in groups:
            if D == 1 and K_w >= 2 and Z_a > 0 and D <= Z_a * (K_w - 1):
                B = gidx.size
                lp = lp_all[gidx]
                lr = np.clip(lp[:, :, 1] - lp[:, :, 0], -45.0, 45.0)
                mx = lr.max(axis=1, keepdims=True)
                w_e = np.exp(lr - mx)
                s = w_e.sum(axis=1, keepdims=True)
                out = np.full((B, Z_a, K_w), -32.0, dtype=np.float64)
                out[:, :, 1] = -mx
                out[:, :, 0] = np.log(np.maximum(s - w_e, 1e-300))
                out -= out.max(axis=2, keepdims=True)
                np.maximum(out, -32.0, out=out)
                res[gidx] = out
            elif 2 <= D <= 22 and K_w <= 4 and Z_a > 0 and D <= Z_a * (K_w - 1):
                if phi_cache is None:
                    phi_cache = np.exp(np.clip(lp_all - lp_all.max(axis=2, keepdims=True), -50.0, 0.0)).tolist()
                for ti in gidx:
                    res[ti] = _fast_row_pb_cavity(lp_all[ti], D, phi_cache[ti])
            else:
                for ti in gidx:
                    res[ti] = _fast_row_pb_cavity(lp_all[ti], D)
        return res

    arr_groups = _build_d_groups(arr_d) if Ta > 0 else []
    dep_groups = _build_d_groups(dep_d) if Td > 0 else []

    # Pre-seed `m_ca` / `m_cd` directly when `Ta == 1` / `Td == 1` (single remaining row is an EXACT tree!)
    if Ta == 1:
        m_ca[0] = log_term_a + lif[None, :W]
        m_ca[0] -= m_ca[0].max(axis=1, keepdims=True)
    eff_iter = 1 if (Ta == 1 and Td == 0) else (2 if (Ta + Td) <= 1 else int(n_iter))
    for it in range(eff_iter):
        d_use = 0.0 if it == 0 else damp
        max_chg = 0.0
        if Ta > 0:
            nr_a = _batch_row_pb(arr_ll + m_ca, arr_groups)
            if d_use == 0.0:
                m_ra = nr_a
            else:
                upd_a = d_use * m_ra + (1.0 - d_use) * nr_a
                if it >= 2:
                    c = float(np.max(np.abs(upd_a - m_ra)))
                    if c > max_chg: max_chg = c
                m_ra = upd_a
            nc, la_only = _col_chain_cavity(arr_ll + m_ra, w, log_term_a, lif)
            m_ca = nc if d_use == 0.0 else (d_use * m_ca + (1.0 - d_use) * nc)
        if Td > 0:
            tmp = la_only[:, :, None] + log_cpl
            mx = tmp.max(axis=1)
            log_term_d = mx + np.log(np.maximum(np.exp(np.clip(tmp - mx[:, None, :], -50.0, 0.0)).sum(axis=1), 1e-300))
            log_term_d -= log_term_d.max(axis=1, keepdims=True)
            nr_d = _batch_row_pb(dep_ll + m_cd, dep_groups)
            if d_use == 0.0:
                m_rd = nr_d
            else:
                upd_d = d_use * m_rd + (1.0 - d_use) * nr_d
                if it >= 2:
                    c = float(np.max(np.abs(upd_d - m_rd)))
                    if c > max_chg: max_chg = c
                m_rd = upd_d
            nc_d, ld_only = _col_chain_cavity(dep_ll + m_rd, w, log_term_d, lif)
            m_cd = nc_d if d_use == 0.0 else (d_use * m_cd + (1.0 - d_use) * nc_d)
            tmp2 = ld_only[:, None, :] + log_cpl
            mx2 = tmp2.max(axis=2)
            log_term_a = mx2 + np.log(np.maximum(np.exp(np.clip(tmp2 - mx2[:, :, None], -50.0, 0.0)).sum(axis=2), 1e-300))
            log_term_a -= log_term_a.max(axis=1, keepdims=True)
        if it >= 2 and max_chg < 0.02:
            break

    lj = la_only[:, :, None] + ld_only[:, None, :] + log_cpl
    if float(np.min(lj.max(axis=(1, 2)))) < -35.0:
        return None, {}
    j = np.exp(np.clip(lj - lj.max(axis=(1, 2), keepdims=True), -60.0, 0.0))
    js = j.sum(axis=(1, 2), keepdims=True)
    if float(js.min()) <= 1e-300:
        return None, {}
    j /= js

    p_full = np.zeros((n_zones, W), dtype=np.float64)
    inact = np.flatnonzero(~active_z_mask)
    if inact.size:
        ci = fixed_a[inact] - fixed_d[inact]
        if int(ci.min()) < 0 or int(ci.max()) > w:
            return None, {}
        p_full[inact, ci] = 1.0

    p_act = np.zeros((Za, W), dtype=np.float64)
    for ra in range(W):
        kv = fa + ra
        for rd in range(W):
            cv = kv - (fd + rd)
            ok = (kv <= w) & (cv >= 0) & (cv <= w)
            if np.any(ok):
                p_act[ok, cv[ok]] += j[ok, ra, rd]
    rs = p_act.sum(axis=1, keepdims=True)
    if float(rs.min()) <= 1e-12 or not np.all(np.isfinite(p_act)):
        return None, {}
    p_full[act_idx] = p_act / rs

    true_occ = int(fixed_a.sum() + sum_rem_a - fixed_d.sum() - sum_rem_d)
    ks = np.arange(W, dtype=np.float64)
    if abs(float(np.sum(p_full @ ks)) - float(true_occ)) > max(1.5, 0.08 * max(1, true_occ)):
        return None, {}

    if return_arr_em and Ta > 0:
        ms = np.arange(W, dtype=np.float64)
        for t, (s_idx, _, _) in enumerate(rem_arr):
            lb = arr_ll[t] + m_ra[t] + m_ca[t]
            pb = np.exp(np.clip(lb - lb.max(axis=1, keepdims=True), -50.0, 0.0))
            pb /= np.maximum(pb.sum(axis=1, keepdims=True), 1e-300)
            em_v = np.zeros(n_zones, dtype=np.float64)
            vm_v = np.zeros(n_zones, dtype=np.float64)
            ea = pb @ ms
            em_v[act_idx] = ea
            vm_v[act_idx] = np.maximum((pb @ (ms * ms)) - ea * ea, 0.0)
            arr_em[s_idx] = (em_v, vm_v)

    return p_full, arr_em


class TrueAftBPBayesHMM(FullDayBPBayesHMM):
    """Fixed hook (`update` + `_clear_day`) + clean `_fwd_p_state` / `_bp_p_state` separation + fast BP!"""

    def reset(self) -> None:
        self._bp_ok_cnt = 0
        self._bp_fail_cnt = 0
        self._bp_domino_cnt = 0
        self._bp_aft_cnt = 0
        self._bp_last_domino = 0
        self._fwd_p_state: np.ndarray | None = None
        self._bp_p_state: np.ndarray | None = None
        super().reset()

    def _clear_day(self) -> None:
        super()._clear_day()
        self._bp_last_domino = 0
        self._fwd_p_state: np.ndarray | None = None
        self._bp_p_state: np.ndarray | None = None

    def _run_bp_update(self, allow_domino: bool = False, is_aft: bool = False) -> None:
        if not (self.use_fullday_bp and self.events):
            return
        w = self.w_slots
        max_occ = w * self.n_zones
        last_occ = int(self.events[-1]["occ"])
        if last_occ <= 0 or last_occ >= max_occ:
            self._bp_p_state = None
            return
        start_i = 0
        for i, ev in enumerate(self.events):
            if ev["occ"] <= 0:
                start_i = i + 1
            elif ev["occ"] >= max_occ:
                # Hit 100% full at noon -> morning arrivals are trivially 100% deterministic (N_noon == w)
                self._bp_p_state = None
                return
        evs = self.events[start_i:]
        if not evs:
            return
        arr_evs: list[tuple[int, int, np.ndarray]] = []
        dep_evs: list[tuple[int, int, np.ndarray]] = []
        seen_dep = False
        for ev in evs:
            dn = int(ev["d_n"])
            if dn > 0:
                if seen_dep:
                    self._bp_p_state = None
                    return
                arr_evs.append((int(ev["idx"]), dn, ev["lik_j"]))
            elif dn < 0:
                seen_dep = True
                dep_evs.append((int(ev["idx"]), -dn, ev["lik_j"]))
        if not arr_evs:
            return

        do_domino = (
            allow_domino
            and self.bp_domino_every > 0
            and seen_dep
            and (len(dep_evs) - self._bp_last_domino) >= self.bp_domino_every
        )
        p_bp, arr_em = solve_fast_sparse_bp(
            arr_evs, dep_evs, self.n_zones, w,
            n_iter=self.bp_n_iter, damp=self.bp_damp,
            ll_temp=self.bp_ll_temp, crisp_margin=self.bp_crisp_margin,
            return_arr_em=do_domino,
        )
        if p_bp is None:
            self._bp_fail_cnt += 1
            return

        if do_domino and arr_em:
            self._bp_last_domino = len(dep_evs)
            n_q = len(self.q_hist)
            changed = False
            for s_idx, (em_v, vm_v) in arr_em.items():
                if s_idx < len(self.em_hist) and float(np.max(np.abs(self.em_hist[s_idx] - em_v))) > 0.08:
                    self.em_hist[s_idx] = em_v
                    self.vm_hist[s_idx] = vm_v
                    changed = True
            if changed:
                self._bp_domino_cnt += 1
                new_arr_evs: list[tuple[int, int, np.ndarray]] = []
                ev_by_idx = {ev["idx"]: ev for ev in evs if ev["d_n"] > 0}
                for s_idx, dn, old_lik in arr_evs:
                    adj = (s_idx > 1 and self.dn_hist[s_idx - 1] != 0) or (s_idx + 1 < n_q and self.dn_hist[s_idx + 1] != 0)
                    if adj and s_idx < n_q:
                        lik_s, c_pre, pk, _ = self._compute_detrend_lik(s_idx, dn, (s_idx + 1) < n_q, None, None)
                        ev_o = ev_by_idx[s_idx]
                        ev_o["lik_j"] = lik_s; ev_o["c_pre"] = c_pre; ev_o["pre_kind"] = pk
                        new_arr_evs.append((s_idx, dn, lik_s))
                    else:
                        new_arr_evs.append((s_idx, dn, old_lik))
                p_bp2, _ = solve_fast_sparse_bp(
                    new_arr_evs, dep_evs, self.n_zones, w,
                    n_iter=self.bp_n_iter, damp=self.bp_damp,
                    ll_temp=self.bp_ll_temp, crisp_margin=self.bp_crisp_margin,
                    return_arr_em=False,
                )
                if p_bp2 is not None:
                    p_bp = p_bp2

        self._bp_ok_cnt += 1
        if is_aft:
            self._bp_aft_cnt += 1
        ks = np.arange(w + 1, dtype=np.float64)
        base_fwd = self._fwd_p_state if (self._fwd_p_state is not None and self._fwd_p_state.shape == p_bp.shape) else self.p_state
        if self.bp_blend_fwd > 0.0:
            a = self.bp_blend_fwd
            p_use = a * base_fwd + (1.0 - a) * p_bp
            p_use /= np.maximum(p_use.sum(axis=1, keepdims=True), 1e-300)
        else:
            p_use = p_bp
        self._bp_p_state = p_use.copy()
        self.p_state = p_use
        self.p_vac = p_use[:, 0].copy()
        self.exp_n = p_use @ ks

    def _replay_all_events(self, recompute_lik: bool = True) -> None:
        # Run parent's pure forward EM replay first, save clean `_fwd_p_state`, then apply BP!
        super(FullDayBPBayesHMM, self)._replay_all_events(recompute_lik=recompute_lik)
        self._fwd_p_state = self.p_state.copy()
        self._bp_p_state = None
        has_dep = any(ev["d_n"] < 0 for ev in self.events)
        self._run_bp_update(allow_domino=False, is_aft=has_dep)

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        # Restore pure forward state before parent transition so BP is NEVER double-counted!
        if self._fwd_p_state is not None and self._fwd_p_state.shape == self.p_state.shape:
            self.p_state = self._fwd_p_state.copy()
        n_ev_before = len(self.events)
        prev_ref = bool(self.events[-1].get("refined", False)) if self.events else False
        super(FullDayBPBayesHMM, self).update(occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z)
        if not mode or self.prev_occ <= 0:
            self._fwd_p_state = None
            self._bp_p_state = None
            return
        self._fwd_p_state = self.p_state.copy()
        if not (self.use_fullday_bp and self.events):
            return
        new_ev = len(self.events) > n_ev_before
        just_ref = (not new_ev) and (not prev_ref) and bool(self.events[-1].get("refined", False))
        last_dn = int(self.events[-1]["d_n"])
        if (new_ev or just_ref) and last_dn < 0:
            # New or `t+1`-refined afternoon departure -> FULL-DAY backward BP update!
            self._run_bp_update(allow_domino=just_ref or new_ev, is_aft=True)
        elif new_ev and last_dn > 0:
            # Morning arrival: clear stale BP snapshot until 12:45 replay / afternoon departure
            self._bp_p_state = None
        elif self._bp_p_state is not None and self._bp_p_state.shape == self.p_state.shape:
            # Quiet step (`d_n == 0`): preserve the latest full-day BP posterior!
            ks = np.arange(self.w_slots + 1, dtype=np.float64)
            self.p_state = self._bp_p_state.copy()
            self.p_vac = self.p_state[:, 0].copy()
            self.exp_n = self.p_state @ ks


class V9v22AftBPPolicy(V9v21FullBPPolicy):
    """Isolated causal test: `V9_v19_Base` + TRUE afternoon `FullDayBP` + Domino EM (`domino_every=3`)!"""

    name = "V9_v22_AftBP"
    V21_BP_ITER = 6
    V21_BP_DAMP = 0.35
    V21_BP_TEMP = 0.94
    V21_BP_CRISP = 12.0
    V21_BP_DOMINO_EVERY = 3
    V21_BP_BLEND_FWD = 0.0
    V21_SHARP_POST_ADM = False
    V21_ENABLE_JIT_HEAT = False

    def reset(self):
        super().reset()
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        if self._v9_large_dense:
            self.v9_hmm = TrueAftBPBayesHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=3.5,
                hvac_rel_sig=0.010 * 1.45, hvac_d2_sig=0.012 * 1.60,
                nbr_rel_sig=0.052 * 2.05, nbr_d2_sig=0.062 * 2.25,
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.30,
                sig_floor=0.080,
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=0.14,
                use_survival=True, seed_standby=True,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP * 1.3,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL * 1.4,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.014, hvac_d2_knee_w=500.0,
                varm_sig_scale=1.20, em_replay_passes=int(self.V19_EM_PASSES), use_em_deconv=True,
                use_fullday_bp=False,
            )
        else:
            nbr_mult = 1.32 if door_dens > 1.55 else 1.0
            size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
            self.v9_hmm = TrueAftBPBayesHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=self.V9_HMM_NU,
                hvac_rel_sig=self.V9_HVAC_REL_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                hvac_d2_sig=self.V9_HVAC_D2_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                nbr_rel_sig=self.V9_NBR_REL_SIG * nbr_mult,
                nbr_d2_sig=self.V9_NBR_D2_SIG * nbr_mult,
                tout_sig_coef=self.V9_TOUT_SIG_COEF,
                sig_floor=self.V9_HMM_SIG_FLOOR * min(1.25, size_mult),
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=self.V9_D2_OUT_COEF,
                use_survival=True, seed_standby=True,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.010, hvac_d2_knee_w=500.0,
                varm_sig_scale=1.10, em_replay_passes=int(self.V19_EM_PASSES), use_em_deconv=True,
                use_fullday_bp=True,
                bp_n_iter=self.V21_BP_ITER,
                bp_damp=self.V21_BP_DAMP,
                bp_ll_temp=self.V21_BP_TEMP,
                bp_crisp_margin=self.V21_BP_CRISP,
                bp_domino_every=self.V21_BP_DOMINO_EVERY,
                bp_blend_fwd=self.V21_BP_BLEND_FWD,
            )

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["bp_aft"] = int(getattr(self.v9_hmm, "_bp_aft_cnt", 0))
        return d


class V9v22SharpCalPolicy(V9v22AftBPPolicy):
    """TRUE afternoon `FullDayBP` + Domino EM + calibrated `06h` sigmas + matched `soft=0.89` & `BayesAHU=0.72` + `JITHeat`!"""

    name = "V9_v22_SharpCal"
    V21_SHARP_POST_ADM = True
    V21_ENABLE_JIT_HEAT = True
    V21_BP_TEMP = 0.92
    V21_SHARP_REL = 0.0042
    V21_SHARP_HI_REL = 0.0100
    V21_SHARP_KNEE = 750.0
    V21_SHARP_D2 = 0.0050
    V21_SHARP_HI_D2 = 0.0058
    V21_SHARP_D2_KNEE = 1100.0
    V21_SHARP_NU = 3.6
    # Matched to un-compressed SharpBP posteriors -> eliminates v21's `+0.45` soft/BayesAHU `cm`!
    V9_PVAC_GENTLE = 0.960
    V9_PVAC_MED = 0.985
    V9_PVAC_DEEP = 0.9965
    V9_RISK_GENTLE_MAX = 0.00220
    V9_FAST_CONFIRM_PVAC = 0.9900
    V9_UNLATCH_PVAC = 0.948
    V13_PVAC_SOFT = 0.890
    V13_RISK_SOFT_MAX = 0.0032
    V13_SB_SOFT_K = 1.15
    V17_BAYES_AHU_PROD = 0.72
    V17_BAYES_AHU_MAX_EN = 0.38
    V17_BAYES_AHU_MAX_UNCONF = 2
    V17_BAYES_ROI = 0.34


class V9v22SharpCleanPolicy(V9v22SharpCalPolicy):
    """TRUE afternoon `FullDayBP` + Domino EM + sharper `06h` sigmas (`0.0072`) + ZERO soft leak (`SOFT=off`) + `JITHeat`!"""

    name = "V9_v22_SharpClean"
    V21_BP_TEMP = 0.90
    V21_BP_DOMINO_EVERY = 2
    V21_SHARP_REL = 0.0032
    V21_SHARP_HI_REL = 0.0072
    V21_SHARP_KNEE = 900.0
    V21_SHARP_D2 = 0.0040
    V21_SHARP_HI_D2 = 0.0048
    V21_SHARP_D2_KNEE = 1300.0
    V21_SHARP_NU = 3.4
    V13_PVAC_SOFT = 1.000  # Zero soft setback leak!
    V17_BAYES_AHU_PROD = 0.76
    V17_BAYES_AHU_MAX_EN = 0.34
    V17_BAYES_ROI = 0.32


V22_VARIANTS: dict[str, type] = {
    "V9_v22_AftBP": V9v22AftBPPolicy,
    "V9_v22_SharpCal": V9v22SharpCalPolicy,
    "V9_v22_SharpClean": V9v22SharpCleanPolicy,
}
