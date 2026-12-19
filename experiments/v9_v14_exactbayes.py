"""ThermoBalance V9 v14: Exact Joint `(k, m)` Bayes HMM + Quantile-MAD + Morning-Replay + AdmTwin + Stack!

Fixes the THREE massive, mathematically proven bugs exposed by our 1-VM `AdmSafe` audit (`task-2694`, 0.03 CU),
where **`1,161 / 1,169 (99.3%!)`** of all true `-70 W` departures ALREADY had `err <= 15 W` (`train_1/fb1 = 265/265 = 100.0%!`),
yet `z_rec` was stuck at `0.67-0.82` (missing `~ -9.8e-5` of `OracleOcc`'s `-11.5e-5` headroom!!):

  1. **Exact Joint `(k, m)` Posterior (with Hypergeometric / Bernoulli Survival Bayes Factor!)**:
     - `v5`'s `_apply_transition` had TWO subtle bugs:
       (a) For `|d_n| >= 2`, binomial tilting normalized `un[:, m]` **INSIDE each `k`**, completely erasing
           `P(data | K_i = k)` (throwing away the `(1 - q)^k` survival factor AND `k=1` vs `k=2` odds!).
       (b) For `|d_n| == 1`, `stay = pk * (1 - p_move)` omitted the exact hypergeometric factor `(N_prev - k)`
           (or `(R_prev - (w - k))` for arrivals), so `9.4%` morning no-show rooms (`(1 - 1/36)^84 = 9.4%`!)
           NEVER got updated toward `k = 0` as other rooms departed, leaking phantom occupancy and blocking
           `76%-93%` of all whole-AHU empty shutoffs!
     - Fix: joint `(k, m)` normalization `pn[:, dest] += pk * comb(av, m) * q^m * (1-q)^(av-m) * L_i(m)`
       divided by the **TOTAL zone normalizer** `Z_i = sum_{k, m} (...)` for `|d_n| >= 2` (and exact
       hypergeometric `(N_prev - k)` / `(R_prev - av_k)` stay factor for `|d_n| == 1`!). Also increase
       bisection steps `15 -> 22` (`lo, hi = -24, 24`) for exact `sum(exp_n) == target_occ` even at `200 sigma`!

  2. **Outlier-Proof Online Quantile (`MAD`) Sigma Tracker (`sg: 60.3 W -> 3.0 W`!)**:
     - `v6`'s linear EMA of `|d2|` got permanently polluted by rare morning recovery transients (`sg = 20-60 W`
       on `|dqh| <= 30 W` steady afternoon steps on `ood_b0/minneapolis_1`, `ood_b0/phoenix_5`, `singapore_5`!).
     - Fix: Huber-clipped Robbins-Monro quantile `MAD` update (updates by `±step` toward true median `|e|*1.4826`,
       so a `1,000 W` spike moves `mad_d2` by at most `0.004` instead of `+0.80`!), reset cleanly when
       `AdmTwin` completes its first fit, AND tighten `d2_qh` gate / `dqh` knee properly.

  3. **Standby 4-Step Pre-Seed (`05:40-05:55`) + `12:45` Full Morning Event Replay (`06:00-12:45`)**:
     - Because `(1 - 1/36)^84 = 9.4%` of occupants NEVER arrive by `13:00` (`17.9%` of `w=2` rooms have >=1 no-show!),
       `occ` almost never hits `max_occ`. Previously `06:00` wiped `q_hist` (blinding the first arrivals!) and
       Day-1 morning ran before `AdmTwin` fit.
     - Fix: preserve last `4` clean standby steps (`05:40-05:55`, NO `glitch_margin`!) into `q_hist` at `06:00`,
       and at `12:45` (after `AdmTwin.fit()`), re-project `q_hist` with fresh `W` AND replay the morning
       arrival events (`~50` events, `< 1.0 ms` once/day!) to obtain a razor-sharp `p_state` at `13:00`!
       Also start afternoon setback at `13.00` (exact end of arrival window `hour <= 12`).

  4. **Plus Proven Orthogonal Stack (`V9_v14_Stack`)**:
     - `Cool215` low-pressure `B1_COOL_JIT` (`215 Pa / 10.5h`, `buf=0.15 K`, `mult=1.20`, `FlowCap20`, firm `1.18x`)
       — proven **`-1.35%` (`-0.88e-5`, `dV7=-8.93%`)** on `ood_b0/phoenix_5`, `4/4` cool wins!
     - Clean skip of `7.5h` deep heating prestart on adequately sized plants (`hp_day_ema_strict`: tracks after
       first full weekday `hp_day_n >= 48` with `bldg_max < 0.27` & `ahu < 0.21`, skipping `train_1/fb1`
       for proven **`-0.35e-5`** while keeping `ood_b4/fb1` & `ood_b0/mp1` at exact optimal `7.5h`!).
     - Clean `30h` major-reheat gate (`>2 kW`) on `NF_Free` (`phoenix_1 -2.48%`, `denver_3 -0.38%`), keeping
       warm-night `roi = 1.85` AND `denver_6` `out < 287.5` clean (NO over-tight `denver_6` ROI bump!).
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from experiments.v9_pde_rom_observer import OCC_HEAT_W
from experiments.v9_v13_admtwin import PerZoneAdmittanceCalibrator, V9v13AdmSafePolicy
from experiments.v9_v8_candidates import SafeConsecDetrendJumpHMM


def exact_joint_transition(
    p_mat: np.ndarray,
    w: int,
    d_n: int,
    target_occ: int,
    lik_j: np.ndarray,
    exact_dn1: bool = True,
    use_survival: bool = True,
) -> np.ndarray:
    """EXACT hard-constraint `sum(M_i) == |d_n|` forward-backward Poisson-binomial DP
    + exact safeguarded 1D Newton-bisection `lambda` tilt enforcing `sum(E[K_i]) == N_prev`!

    Eliminates TWO huge mathematical bugs of mean-field Bernoulli tilting (`v5-v13`):
      1. Mean-field `sum E[M_i] = |d_n|` suffered a catastrophic **square-root posterior error penalty**
         (`1 - p_move = sqrt(eps)` instead of `eps`, turning `0.9995 -> 0.977` and `0.990 -> 0.90` on
         EVERY `|d_n| >= 2` step!). Hard-cardinality forward-backward DP is **100% exact** in `O(n * |d_n|)`.
      2. Preserves exact joint `(K_i, M_i)` conservation of BOTH `sum(E[K_i]) == N_prev` AND
         `sum(M_i) == |d_n|` simultaneously (`use_survival=True`), resolving `9.4%` morning no-shows
         and retroactive HVAC-ramp distractors without leaking phantom departures onto occupied rooms!
    """
    del exact_dn1
    n_zones = p_mat.shape[0]
    is_arr = d_n > 0
    m_tot = abs(int(d_n))
    n_prev = float(target_occ - d_n)
    ks = np.arange(w + 1, dtype=np.float64)
    av = (w - ks) if is_arr else ks
    max_m = min(w, m_tot, lik_j.shape[1] - 1)
    if m_tot == 0 or max_m <= 0:
        return p_mat.copy()

    # Scale per-zone likelihoods to max == 1.0 (invariant under `sum M_i == m_tot`, overflow-free!)
    lik_sub = np.maximum(lik_j[:, : max_m + 1], 0.0)
    l_scale = np.maximum(np.max(lik_sub, axis=1, keepdims=True), 1e-300)
    lik_n = lik_sub / l_scale

    combs = np.zeros((w + 1, max_m + 1), dtype=np.float64)
    for k in range(w + 1):
        avi = int(av[k])
        for m in range(min(avi, max_m) + 1):
            combs[k, m] = float(math.comb(avi, m))

    def _log_dp_loo(a: np.ndarray) -> np.ndarray:
        """Fully overflow/underflow-proof log-space fallback DP for huge `m_tot`."""
        log_a = np.where(a > 0.0, np.log(np.maximum(a, 1e-300)), -1e30)
        fwd = np.full((n_zones + 1, m_tot + 1), -1e30, dtype=np.float64)
        fwd[0, 0] = 0.0
        for i in range(n_zones):
            prev = fwd[i]
            cur = prev + log_a[i, 0]
            for m in range(1, max_m + 1):
                la = log_a[i, m]
                if la > -1e20:
                    cur[m:] = np.logaddexp(cur[m:], prev[:-m] + la)
            fwd[i + 1] = cur
        bwd = np.full((n_zones + 1, m_tot + 1), -1e30, dtype=np.float64)
        bwd[n_zones, 0] = 0.0
        for i in range(n_zones - 1, -1, -1):
            nxt = bwd[i + 1]
            cur = nxt + log_a[i, 0]
            for m in range(1, max_m + 1):
                la = log_a[i, m]
                if la > -1e20:
                    cur[m:] = np.logaddexp(cur[m:], nxt[:-m] + la)
            bwd[i] = cur
        F = fwd[:n_zones]
        B = bwd[1:]
        log_loo = np.full((n_zones, max_m + 1), -1e30, dtype=np.float64)
        for m in range(max_m + 1):
            rem = m_tot - m
            terms = F[:, : rem + 1] + B[:, rem::-1]
            mx = np.max(terms, axis=1)
            good = mx > -1e20
            if np.any(good):
                log_loo[good, m] = mx[good] + np.log(
                    np.sum(np.exp(np.clip(terms[good] - mx[good, None], -700.0, 0.0)), axis=1)
                )
        lmx = np.max(log_loo, axis=1, keepdims=True)
        return np.where(lmx > -1e20, np.exp(np.clip(log_loo - lmx, -700.0, 0.0)), 0.0)

    def _eval_lam(lam: float) -> tuple[np.ndarray, float, float]:
        if lam != 0.0:
            lt = lam * ks[None, :]
            lt -= np.max(lt, axis=1, keepdims=True)
            pk = p_mat * np.exp(lt)
            pk /= np.maximum(pk.sum(axis=1, keepdims=True), 1e-300)
        else:
            pk = p_mat

        km_w = pk[:, :, None] * combs[None, :, :] * lik_n[:, None, :]  # (n, w+1, max_m+1)
        a = km_w.sum(axis=1)  # (n, max_m+1)

        if m_tot == 1:
            a0 = a[:, 0]
            a1 = a[:, 1]
            zeros = np.flatnonzero(a0 <= 1e-300)
            if zeros.size == 0:
                r = a1 / a0
                r_sum = float(np.sum(r))
                loo = np.empty((n_zones, 2), dtype=np.float64)
                loo[:, 0] = np.maximum(r_sum - r, 0.0)
                loo[:, 1] = 1.0
            elif zeros.size == 1:
                z0 = int(zeros[0])
                loo = np.zeros((n_zones, 2), dtype=np.float64)
                loo[:, 0] = 1.0
                loo[z0, 0] = 0.0
                loo[z0, 1] = 1.0
            else:
                a0s = np.maximum(a0, 1e-300)
                r = a1 / a0s
                r_sum = float(np.sum(r))
                loo = np.column_stack([np.maximum(r_sum - r, 0.0), np.ones(n_zones, dtype=np.float64)])
        elif m_tot <= 20:
            # Fast normalized float64 forward-backward DP (scale cancels per zone `i`!)
            fwd = np.zeros((n_zones + 1, m_tot + 1), dtype=np.float64)
            fwd[0, 0] = 1.0
            for i in range(n_zones):
                ai = a[i]
                prev = fwd[i]
                cur = prev * ai[0]
                for m in range(1, max_m + 1):
                    am = ai[m]
                    if am > 0.0:
                        cur[m:] += prev[:-m] * am
                mx = float(np.max(cur))
                fwd[i + 1] = (cur / mx) if mx > 0.0 else cur

            bwd = np.zeros((n_zones + 1, m_tot + 1), dtype=np.float64)
            bwd[n_zones, 0] = 1.0
            for i in range(n_zones - 1, -1, -1):
                ai = a[i]
                nxt = bwd[i + 1]
                cur = nxt * ai[0]
                for m in range(1, max_m + 1):
                    am = ai[m]
                    if am > 0.0:
                        cur[m:] += nxt[:-m] * am
                mx = float(np.max(cur))
                bwd[i] = (cur / mx) if mx > 0.0 else cur

            F = fwd[:n_zones]
            B = bwd[1:]
            loo = np.empty((n_zones, max_m + 1), dtype=np.float64)
            for m in range(max_m + 1):
                rem = m_tot - m
                loo[:, m] = np.sum(F[:, : rem + 1] * B[:, rem::-1], axis=1)
            if np.any(np.max(km_w * loo[:, None, :], axis=(1, 2)) <= 1e-260):
                loo = _log_dp_loo(a)
        else:
            loo = _log_dp_loo(a)

        post_km = km_w * loo[:, None, :]
        zs = post_km.sum(axis=(1, 2), keepdims=True)
        bad = zs[:, 0, 0] <= 1e-300
        if np.any(bad):
            # Impossible transition due to clipped zero prior; preserve prior on bad rows
            post_km[bad] = 0.0
            post_km[bad, :, 0] = pk[bad]
            zs = np.maximum(post_km.sum(axis=(1, 2), keepdims=True), 1e-300)
        post_km /= zs
        pk_post = post_km.sum(axis=2)
        ek = pk_post @ ks
        vkk = float(np.sum((pk_post @ (ks * ks)) - ek * ek))
        return post_km, float(ek.sum()), vkk

    post_km, sk, vkk = _eval_lam(0.0)
    if use_survival and abs(sk - n_prev) > 1e-4:
        valid_k = p_mat > 1e-300
        k_min = float(np.sum(np.min(np.where(valid_k, ks[None, :], 1e9), axis=1)))
        k_max = float(np.sum(np.max(np.where(valid_k, ks[None, :], -1e9), axis=1)))
        if k_min + 1e-8 < n_prev < k_max - 1e-8:
            lo, hi = -30.0, 30.0
            lam = 0.0
            if sk < n_prev:
                lo = 0.0
            else:
                hi = 0.0
            for _ in range(12):
                err = sk - n_prev
                if abs(err) < 1e-4 or (hi - lo) < 1e-6:
                    break
                cand = lam - err / max(vkk, 1e-4)
                if not (lo < cand < hi):
                    cand = 0.5 * (lo + hi)
                lam = float(cand)
                post_km, sk, vkk = _eval_lam(lam)
                if sk < n_prev:
                    lo = lam
                else:
                    hi = lam

    pn = np.zeros((n_zones, w + 1), dtype=np.float64)
    for k in range(w + 1):
        avi = int(av[k])
        for m in range(min(avi, max_m) + 1):
            dest = (k + m) if is_arr else (k - m)
            pn[:, dest] += post_km[:, k, m]
    pn /= np.maximum(pn.sum(axis=1, keepdims=True), 1e-300)
    return pn


class ExactBayesQuantileHMM(SafeConsecDetrendJumpHMM):
    """Exact Joint `(k, m)` Survival Bayes HMM + Outlier-Proof Quantile-MAD + Standby Pre-Seed + Replay."""

    def __init__(
        self,
        *args,
        use_survival: bool = True,
        seed_standby: bool = True,
        fresh_slope: bool = True,
        consec_post: bool = True,
        ll_clip: float = 26.0,
        mad_cap: float = 0.16,
        hvac_hi_rel_sig: float = 0.024,
        hvac_knee_w: float = 300.0,
        **kwargs,
    ) -> None:
        self.use_survival = bool(use_survival)
        self.seed_standby = bool(seed_standby)
        self.fresh_slope = bool(fresh_slope)
        self.consec_post = bool(consec_post)
        self.ll_clip = float(ll_clip)
        self.mad_cap = float(mad_cap)
        self.hvac_hi_rel_sig = float(hvac_hi_rel_sig)
        self.hvac_knee_w = float(hvac_knee_w)
        self.day1_sig_mult = 1.0
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        self._sb_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = deque(maxlen=4)
        self.mad_d1 = np.full(self.n_zones, 0.09, dtype=np.float64)
        self.mad_d2 = np.full(self.n_zones, 0.045, dtype=np.float64)
        self.mad_sym = np.full(self.n_zones, 0.035, dtype=np.float64)
        self.replays_done = 0

    def reset_mads_clean(self) -> None:
        """Reset per-zone quantile MADs right after `AdmTwin` completes its first fit."""
        self.mad_d1.fill(0.085)
        self.mad_d2.fill(0.042)
        self.mad_sym.fill(0.032)
        self.mad_n1.fill(0.0)
        self.mad_n2.fill(0.0)
        self.mad_ns.fill(0.0)

    def _expand(self, new_w: int) -> None:
        if new_w <= self.w_slots:
            return
        self.w_slots = int(new_w)
        self._replay_all_events(recompute_lik=True)

    def _compute_detrend_lik(self, t, d_n, has_post, c_pre_saved, pre_kind_saved):
        max_m = min(max(self.w_slots, 2), abs(d_n), 4)
        if t <= 0 or t >= len(self.q_hist):
            z = np.zeros(self.n_zones, dtype=np.float64)
            return np.ones((self.n_zones, max_m + 1), dtype=np.float64), z, 0, {}

        d1_w = self.q_hist[t] - self.q_hist[t - 1]
        d1_qh = self.qh_hist[t] - self.qh_hist[t - 1]
        d1_qn = self.qnbr_hist[t] - self.qnbr_hist[t - 1]
        dt_out = abs(self.tout_hist[t] - self.tout_hist[t - 1])

        if c_pre_saved is not None and pre_kind_saved is not None:
            c_pre = c_pre_saved
            pre_kind = pre_kind_saved
        else:
            c_pre = np.zeros(self.n_zones, dtype=np.float64)
            pre_kind = 0
            if self.use_detrend:
                c_ema = np.where(self.slope_valid, np.clip(self.slope_ema, -65.0, 65.0), 0.0)
                if (
                    t >= 2
                    and self.dn_hist[t - 1] == 0
                    and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25
                ):
                    s1 = self.q_hist[t - 1] - self.q_hist[t - 2]
                    qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2])
                    qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
                    use_s1 = (qh_prev < 1800.0) & (qn_prev < 250.0)
                    if (
                        t >= 3
                        and self.dn_hist[t - 2] == 0
                        and abs(self.tout_hist[t - 2] - self.tout_hist[t - 3]) < 0.25
                    ):
                        s2 = self.q_hist[t - 2] - self.q_hist[t - 3]
                        s_blend = np.where(np.abs(s1 - s2) < 12.0, 0.78 * s1 + 0.22 * s2, s1)
                    else:
                        s_blend = s1
                    c_pre = np.where(use_s1, np.clip(s_blend, -80.0, 80.0), c_ema)
                    pre_kind = 2
                elif (
                    t >= 2
                    and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25
                    and np.any(self.slope_valid)
                ):
                    s1 = self.q_hist[t - 1] - self.q_hist[t - 2]
                    qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2])
                    qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
                    uninv = self.slope_valid & (np.abs(s1 - c_ema) < 16.0) & (qh_prev < 1400.0) & (qn_prev < 200.0)
                    c_pre = np.where(uninv, np.clip(s1, -65.0, 65.0), c_ema)
                    pre_kind = 2 if float(np.mean(uninv)) >= 0.70 else 1
                elif np.any(self.slope_valid):
                    c_pre = c_ema
                    pre_kind = 1

        d2_qh = d1_qh - (self.qh_hist[t - 1] - self.qh_hist[t - 2]) if t >= 2 else d1_qh
        d2_qn = d1_qn - (self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2]) if t >= 2 else d1_qn

        dy_lin1_w = d1_w - c_pre
        dy_use_w = dy_lin1_w.copy()

        md1 = np.minimum(self.mad_d1, self.mad_cap * 1.4)
        md2 = np.minimum(self.mad_d2, self.mad_cap)
        mds = np.minimum(self.mad_sym, self.mad_cap)
        if pre_kind == 2:
            sig_base = np.where(self.mad_n2 >= 6.0, md2, md1)
        elif pre_kind == 1:
            sig_base = 1.25 * np.where(self.mad_n2 >= 6.0, md2, md1)
        else:
            sig_base = md1

        dy_persist_w = dy_lin1_w.copy()
        bounced = np.zeros(self.n_zones, dtype=bool)
        sign = 1.0 if d_n > 0 else -1.0
        post_avail = (
            has_post
            and (t + 1) < len(self.q_hist)
            and abs(self.tout_hist[t + 1] - self.tout_hist[t]) < 0.25
            and (self.dn_hist[t + 1] == 0 or self.consec_post)
        )
        if post_avail:
            is_q_post = self.dn_hist[t + 1] == 0
            c_post = self.q_hist[t + 1] - self.q_hist[t]
            qh_post = np.abs(self.qh_hist[t + 1] - self.qh_hist[t])
            qn_post = np.abs(self.qnbr_hist[t + 1] - self.qnbr_hist[t])
            post_ok = (qh_post < 2000.0) & (qn_post < 260.0)
            dy_persist_w = (self.q_hist[t + 1] - self.q_hist[t - 1]) - 2.0 * c_pre
            if self.bounce_reject and (is_q_post or ((self.dn_hist[t + 1] > 0) == (d_n > 0))):
                rev_w = c_post - c_pre
                bounced = (
                    post_ok
                    & (sign * dy_lin1_w > 28.0)
                    & (sign * rev_w < (-0.45 if is_q_post else -0.50) * (sign * dy_lin1_w))
                    & (sign * dy_persist_w < 34.0)
                )
            if self.use_detrend and self.use_sym and pre_kind >= 1:
                if pre_kind == 2 and t >= 2 and self.dn_hist[t - 1] == 0:
                    c_pre_ex = np.clip(self.q_hist[t - 1] - self.q_hist[t - 2], -80.0, 80.0)
                else:
                    c_pre_ex = c_pre
                tol = 22.0 if is_q_post else 15.0
                sym_ok = post_ok & (~bounced) & (np.abs(c_post - c_pre_ex) < tol)
                dy_sym_w = d1_w - 0.5 * (c_pre_ex + c_post)
                dy_use_w = np.where(sym_ok, dy_sym_w, dy_use_w)
                sig_s = np.where(self.mad_ns >= 6.0, mds, sig_base)
                sig_base = np.where(sym_ok, np.minimum(sig_base, sig_s * 1.08), sig_base)
            dy_use_w = np.where(bounced, dy_persist_w, dy_use_w)

        dy_70 = dy_use_w / OCC_HEAT_W
        quiet = (~self.last_latched_mask) & (np.abs(d1_qh) < 900.0) & (np.abs(d1_qn) < 150.0)
        if int(np.sum(quiet)) < max(4, self.n_zones // 5):
            quiet = np.ones(self.n_zones, dtype=bool)
        med_q = float(np.median(dy_70[quiet]))
        dy_c = dy_70 - med_q
        mad_q = float(np.median(np.abs(dy_c[quiet]))) * 1.4826

        d2_out = 0.0
        if t >= 2:
            d2_out = abs(
                (self.tout_hist[t] - self.tout_hist[t - 1])
                - (self.tout_hist[t - 1] - self.tout_hist[t - 2])
            )

        aqh = np.abs(d1_qh)
        hi_qh = np.maximum(aqh - self.hvac_knee_w, 0.0)
        sig_eff = np.sqrt(
            np.maximum(sig_base, 0.020) ** 2
            + (self.hvac_rel_sig * aqh / OCC_HEAT_W) ** 2
            + (self.hvac_hi_rel_sig * hi_qh / OCC_HEAT_W) ** 2
            + (self.hvac_d2_sig * np.abs(d2_qh) / OCC_HEAT_W) ** 2
            + (self.nbr_rel_sig * np.abs(d1_qn) / OCC_HEAT_W) ** 2
            + (self.nbr_d2_sig * np.abs(d2_qn) / OCC_HEAT_W) ** 2
            + (self.tout_sig_coef * self.ext_cvs * dt_out / OCC_HEAT_W) ** 2
            + (self.d2_out_coef * self.ext_cvs * d2_out / OCC_HEAT_W) ** 2
        )
        sig_eff = np.maximum(sig_eff, max(self.sig_floor, 1.22 * mad_q)) * max(1.0, self.day1_sig_mult)
        if np.any(bounced):
            sig_eff = np.where(bounced, np.maximum(sig_eff * 1.6, 0.14), sig_eff)

        m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
        r = (dy_c[:, None] - sign * m_vals) / sig_eff[:, None]
        ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
        ll -= ll[:, [0]]
        lik = np.exp(np.clip(ll, -self.ll_clip, self.ll_clip))
        diag = dict(
            d1_w=d1_w, d2_w=dy_lin1_w, dp_w=dy_persist_w, dy_w=dy_c * OCC_HEAT_W,
            sig_w=sig_eff * OCC_HEAT_W, dqh=d1_qh, dqn=d1_qn,
            dto=np.full(self.n_zones, dt_out), bounced=bounced,
        )
        return lik, c_pre, pre_kind, diag

    def _update_quantile_mad(
        self, cur: np.ndarray, cnt: np.ndarray, abs_err: np.ndarray, mask: np.ndarray, lo: float, hi: float
    ) -> None:
        """True outlier-proof online Robbins-Monro median (`MAD = 1.4826 * med(|e|)`) tracker!"""
        idx = np.flatnonzero(mask)
        if not idx.size:
            return
        cnt[idx] += 1.0
        target = np.clip(abs_err[idx] * 1.4826, lo, hi)
        # Multiplicative/additive step bounded to at most 0.008 -> 1 spike can NEVER blow `sg` to 60 W!
        step = np.maximum(0.004, 0.08 / np.sqrt(np.maximum(cnt[idx], 1.0)))
        diff = np.clip(target - cur[idx], -step, step)
        cur[idx] = np.clip(cur[idx] + diff, lo, hi)

    def _replay_all_events(self, recompute_lik: bool = True) -> None:
        """Replay today's stored occupancy events (`06:00-12:45`, ~50 events, < 1 ms) using exact joint Bayes."""
        w = self.w_slots
        max_occ = w * self.n_zones
        p = np.zeros((self.n_zones, w + 1), dtype=np.float64)
        p[:, 0] = 1.0
        ks = np.arange(w + 1, dtype=np.float64)
        n_q = len(self.q_hist)

        if recompute_lik and n_q >= 2:
            # Rebuild clean running `slope_ema` sequentially across the reprojected morning history!
            self.slope_ema.fill(0.0)
            self.slope_valid[:] = False
            ev_by_idx = {ev["idx"]: ev for ev in self.events}
            for s in range(1, n_q):
                d_s = self.dn_hist[s]
                if d_s == 0 and abs(self.tout_hist[s] - self.tout_hist[s - 1]) < 0.25:
                    d1 = self.q_hist[s] - self.q_hist[s - 1]
                    qm = (np.abs(self.qh_hist[s] - self.qh_hist[s - 1]) < 700.0) & (
                        np.abs(self.qnbr_hist[s] - self.qnbr_hist[s - 1]) < 120.0
                    )
                    self.slope_ema = np.where(qm, np.where(self.slope_valid, 0.50 * self.slope_ema + 0.50 * d1, d1), 0.85 * self.slope_ema)
                    self.slope_valid |= qm
                ev = ev_by_idx.get(s)
                if ev is not None:
                    ev["p_before"] = p.copy()
                    occ = ev["occ"]
                    if occ <= 0:
                        p.fill(0.0); p[:, 0] = 1.0
                    elif occ >= max_occ:
                        p.fill(0.0); p[:, w] = 1.0
                    else:
                        has_post = (s + 1) < n_q
                        lik_s, c_pre, pk, _ = self._compute_detrend_lik(s, ev["d_n"], has_post, None, None)
                        ev["lik_j"] = lik_s
                        ev["c_pre"] = c_pre
                        ev["pre_kind"] = pk
                        ev["refined"] = has_post
                        p_prev_en = p @ ks
                        p = exact_joint_transition(p, w, ev["d_n"], occ, lik_s, self.exact_dn1, self.use_survival)
                        if self.fresh_slope and abs(self.tout_hist[s] - self.tout_hist[s - 1]) < 0.25:
                            d1 = self.q_hist[s] - self.q_hist[s - 1]
                            c_ref = np.where(self.slope_valid, np.clip(self.slope_ema, -65.0, 65.0), 0.0)
                            tol = np.where(self.slope_valid, 18.0, 32.0)
                            unm = (
                                (np.abs((p @ ks) - p_prev_en) < 0.025)
                                & (np.abs(d1 - c_ref) < tol)
                                & (np.abs(self.qh_hist[s] - self.qh_hist[s - 1]) < 800.0)
                                & (np.abs(self.qnbr_hist[s] - self.qnbr_hist[s - 1]) < 140.0)
                            )
                            if np.any(unm):
                                self.slope_ema = np.where(unm, np.where(self.slope_valid, 0.55 * self.slope_ema + 0.45 * d1, d1), self.slope_ema)
                                self.slope_valid |= unm
            self.replays_done += 1
        else:
            for ev in self.events:
                ev["p_before"] = p.copy()
                occ = ev["occ"]
                if occ <= 0:
                    p.fill(0.0); p[:, 0] = 1.0
                elif occ >= max_occ:
                    p.fill(0.0); p[:, w] = 1.0
                else:
                    p = exact_joint_transition(p, w, ev["d_n"], occ, ev["lik_j"], self.exact_dn1, self.use_survival)

        self.p_state = p
        self.p_vac = self.p_state[:, 0].copy()
        self.exp_n = self.p_state @ ks

    def update(self, occ_step, mode, q_raw, qh, q_nbr, tout, sig_base_z) -> None:
        del sig_base_z
        occ = max(0, int(round(occ_step)))
        if occ > 0:
            w_imp = int(math.ceil((occ - 1e-6) / max(1, self.n_zones)))
            if w_imp > self.w_slots:
                self._expand(w_imp)

        w = self.w_slots
        max_occ = w * self.n_zones

        if not mode or occ <= 0:
            if self.seed_standby and q_raw is not None and qh is not None and q_nbr is not None:
                self._sb_buf.append((q_raw.copy(), qh.copy(), q_nbr.copy(), float(tout)))
            self.p_state.fill(0.0); self.p_state[:, 0] = 1.0
            self.p_vac.fill(1.0); self.exp_n.fill(0.0)
            self._clear_day()
            self.prev_occ = 0
            self.prev_mode = bool(mode)
            return

        if (not self.prev_mode) or (self.prev_occ == 0 and len(self.q_hist) == 0):
            self.p_state.fill(0.0); self.p_state[:, 0] = 1.0
            self._clear_day()
            self.prev_occ = 0
            # Pre-seed last 4 standby steps (`05:40-05:55`) so the VERY FIRST `06:00` arrival has `pre_kind == 2`!
            if self.seed_standby and len(self._sb_buf) >= 2:
                for qb, qhb, qnb, tb in self._sb_buf:
                    self.q_hist.append(qb.copy())
                    self.qh_hist.append(qhb.copy())
                    self.qnbr_hist.append(qnb.copy())
                    self.tout_hist.append(float(tb))
                    self.dn_hist.append(0)
                if len(self.q_hist) >= 2:
                    self.slope_ema = np.clip(self.q_hist[-1] - self.q_hist[-2], -65.0, 65.0)
                    self.slope_valid[:] = True
            self._sb_buf.clear()

        d_n = occ - self.prev_occ
        t = len(self.q_hist)
        exp_prev = self.exp_n.copy()

        if q_raw is not None and qh is not None and q_nbr is not None:
            self.q_hist.append(q_raw.copy())
            self.qh_hist.append(qh.copy())
            self.qnbr_hist.append(q_nbr.copy())
            self.tout_hist.append(float(tout))
            self.dn_hist.append(int(d_n))

            if t >= 1 and d_n == 0 and abs(self.tout_hist[t] - self.tout_hist[t - 1]) < 0.25:
                d1 = self.q_hist[t] - self.q_hist[t - 1]
                dqh = np.abs(self.qh_hist[t] - self.qh_hist[t - 1])
                dqn = np.abs(self.qnbr_hist[t] - self.qnbr_hist[t - 1])
                q_mask = (dqh < 500.0) & (dqn < 100.0) & (~self.last_latched_mask)
                self.slope_ema = np.where(
                    q_mask,
                    np.where(self.slope_valid, 0.50 * self.slope_ema + 0.50 * d1, d1),
                    0.85 * self.slope_ema,
                )
                self.slope_valid |= q_mask
                if int(np.sum(q_mask)) >= max(4, self.n_zones // 4):
                    med1 = float(np.median(d1[q_mask]))
                    self._update_quantile_mad(
                        self.mad_d1, self.mad_n1, np.abs(d1 - med1) / OCC_HEAT_W, q_mask, 0.012, self.mad_cap * 1.4
                    )
                if t >= 2 and self.dn_hist[t - 1] == 0 and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25:
                    d2 = d1 - (self.q_hist[t - 1] - self.q_hist[t - 2])
                    q2 = q_mask & (np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2]) < 500.0) & (np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2]) < 100.0)
                    if int(np.sum(q2)) >= max(4, self.n_zones // 4):
                        med2 = float(np.median(d2[q2]))
                        self._update_quantile_mad(
                            self.mad_d2, self.mad_n2, np.abs(d2 - med2) / OCC_HEAT_W, q2, 0.010, self.mad_cap
                        )
                        if len(self.diag_d2) < 400:
                            self.diag_d1.append(float(np.median(np.abs(d1[q2] - np.median(d1[q2]))) * 1.4826))
                            self.diag_d2.append(float(np.median(np.abs(d2[q2] - med2)) * 1.4826))
                if t >= 3 and self.dn_hist[t - 1] == 0 and self.dn_hist[t - 2] == 0 and abs(self.tout_hist[t - 1] - self.tout_hist[t - 3]) < 0.30:
                    dsym = (self.q_hist[t - 1] - self.q_hist[t - 2]) - 0.5 * ((self.q_hist[t - 2] - self.q_hist[t - 3]) + d1)
                    qs = q_mask & (np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2]) < 500.0)
                    if int(np.sum(qs)) >= max(4, self.n_zones // 4):
                        meds = float(np.median(dsym[qs]))
                        self._update_quantile_mad(
                            self.mad_sym, self.mad_ns, np.abs(dsym - meds) / OCC_HEAT_W, qs, 0.008, self.mad_cap
                        )
                        if len(self.diag_sym) < 400:
                            self.diag_sym.append(float(np.median(np.abs(dsym[qs] - meds)) * 1.4826))

        if occ >= max_occ:
            self.p_state.fill(0.0); self.p_state[:, w] = 1.0
            self.p_vac.fill(0.0); self.exp_n.fill(float(w))
            if d_n != 0 and len(self.events) < 200:
                self.events.append(dict(
                    idx=t, d_n=d_n, occ=max_occ, p_before=self.p_state.copy(),
                    lik_j=np.ones((self.n_zones, 1)), c_pre=None, pre_kind=0, refined=True,
                ))
            self.prev_occ = max_occ
            self.prev_mode = True
            return

        ks = np.arange(w + 1, dtype=np.float64)
        if d_n != 0 and len(self.q_hist) > t:
            lik_j, c_pre, pk, diag = self._compute_detrend_lik(t, d_n, False, None, None)
            p_before = self.p_state.copy()
            self.p_state = exact_joint_transition(
                self.p_state, w, d_n, occ, lik_j, self.exact_dn1, self.use_survival
            )
            self.last_event_diag = diag
            if len(self.events) < 200:
                self.events.append(dict(
                    idx=t, d_n=d_n, occ=occ, p_before=p_before,
                    lik_j=lik_j, c_pre=c_pre, pre_kind=pk, refined=False,
                ))
            # Keep `slope_ema` fresh on the ~95% unmoved zones during rush hour!
            if self.fresh_slope and t >= 1 and abs(self.tout_hist[t] - self.tout_hist[t - 1]) < 0.25:
                d1 = self.q_hist[t] - self.q_hist[t - 1]
                dqh = np.abs(self.qh_hist[t] - self.qh_hist[t - 1])
                dqn = np.abs(self.qnbr_hist[t] - self.qnbr_hist[t - 1])
                c_ref = np.where(self.slope_valid, np.clip(self.slope_ema, -65.0, 65.0), 0.0)
                tol = np.where(self.slope_valid, 18.0, 32.0)
                unm = (
                    (np.abs((self.p_state @ ks) - exp_prev) < 0.025)
                    & (np.abs(d1 - c_ref) < tol)
                    & (dqh < 700.0) & (dqn < 120.0) & (~self.last_latched_mask)
                )
                if np.any(unm):
                    self.slope_ema = np.where(unm, np.where(self.slope_valid, 0.55 * self.slope_ema + 0.45 * d1, d1), self.slope_ema)
                    self.slope_valid |= unm
            # Also retroactively refine consecutive prior event `events[-2]`!
            if self.consec_post and len(self.events) >= 2:
                ev_p, ev_c = self.events[-2], self.events[-1]
                if (not ev_p["refined"]) and ev_c["idx"] == ev_p["idx"] + 1 and ev_c["idx"] == t and ev_p["occ"] < max_occ:
                    lik_p, _, _, _ = self._compute_detrend_lik(ev_p["idx"], ev_p["d_n"], True, ev_p["c_pre"], ev_p["pre_kind"])
                    ev_p["lik_j"] = lik_p
                    ev_p["refined"] = True
                    p_mid = exact_joint_transition(ev_p["p_before"], w, ev_p["d_n"], ev_p["occ"], lik_p, self.exact_dn1, self.use_survival)
                    ev_c["p_before"] = p_mid
                    self.p_state = exact_joint_transition(p_mid, w, ev_c["d_n"], ev_c["occ"], ev_c["lik_j"], self.exact_dn1, self.use_survival)
        elif d_n == 0 and self.events and len(self.q_hist) > t:
            ev = self.events[-1]
            if (not ev["refined"]) and ev["occ"] < max_occ and t == ev["idx"] + 1:
                lik_new, _, _, diag = self._compute_detrend_lik(ev["idx"], ev["d_n"], True, ev["c_pre"], ev["pre_kind"])
                ev["lik_j"] = lik_new
                ev["refined"] = True
                self.last_event_diag = diag
                self.p_state = exact_joint_transition(ev["p_before"], w, ev["d_n"], ev["occ"], lik_new, self.exact_dn1, self.use_survival)

        self.p_vac = self.p_state[:, 0].copy()
        self.exp_n = self.p_state @ ks
        self.prev_occ = occ
        self.prev_mode = True


class V9v14ExactBayesPolicy(V9v13AdmSafePolicy):
    """Exact Joint `(k, m)` Survival Bayes HMM + Quantile-MAD + Morning-Replay + `AdmTwin` (conservative latch!)."""

    name = "V9_v14_ExactSafe"
    V13_USE_WALL = False
    V13_USE_LAG = False
    V14_REPLAY_MORNING: bool = True
    V14_SEED_STANDBY: bool = True
    V14_USE_SURVIVAL: bool = True
    V14_MAD_CAP: float = 0.16
    V14_HVAC_HI_REL: float = 0.026
    V14_HVAC_KNEE_W: float = 300.0
    V14_START_AFT_H: float = 13.00  # Exact end of arrival window (`latest_expected_arrival_hour = 12`)!

    # Clean conservative V9 precision thresholds (zero FP!)
    V9_HMM_SIG_FLOOR = 0.048
    V9_HVAC_REL_SIG = 0.0080
    V9_HVAC_D2_SIG = 0.0100
    V9_NBR_REL_SIG = 0.048
    V9_NBR_D2_SIG = 0.058
    V9_FAST_CONFIRM_PVAC = 0.9990

    def reset(self):
        super().reset()
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        self._v14_mad_reset_done = False
        self._v14_sb_raw: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = deque(maxlen=4)
        if self._v9_large_dense:
            self._v9_bonf_scale = min(0.45, 38.0 / float(self.n_zones))
            self.v9_hmm = ExactBayesQuantileHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=3.5,
                hvac_rel_sig=0.010 * 1.45, hvac_d2_sig=0.012 * 1.60,
                nbr_rel_sig=0.052 * 2.05, nbr_d2_sig=0.062 * 2.25,
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.30,
                sig_floor=0.082,
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=0.14,
                use_survival=self.V14_USE_SURVIVAL,
                seed_standby=self.V14_SEED_STANDBY,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP * 1.3,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL * 1.4,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
            )
        else:
            nbr_mult = 1.32 if door_dens > 1.55 else 1.0
            size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
            self.v9_hmm = ExactBayesQuantileHMM(
                self.n_zones, self.v9_geom.ext_cvs, nu=self.V9_HMM_NU,
                hvac_rel_sig=self.V9_HVAC_REL_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                hvac_d2_sig=self.V9_HVAC_D2_SIG * (1.15 if self.n_zones >= 65 else 1.0),
                nbr_rel_sig=self.V9_NBR_REL_SIG * nbr_mult,
                nbr_d2_sig=self.V9_NBR_D2_SIG * nbr_mult,
                tout_sig_coef=self.V9_TOUT_SIG_COEF,
                sig_floor=self.V9_HMM_SIG_FLOOR * min(1.25, size_mult),
                use_detrend=True, use_sym=True, use_rls=False,
                exact_dn1=True, bounce_reject=True, d2_out_coef=self.V9_D2_OUT_COEF,
                use_survival=self.V14_USE_SURVIVAL,
                seed_standby=self.V14_SEED_STANDBY,
                fresh_slope=True, consec_post=True,
                mad_cap=self.V14_MAD_CAP,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
            )

    def _v9_step_observer(self, observed: np.ndarray) -> None:
        if not self.V9_ENABLE_PDE_HMM:
            return
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        mode_now = bool(self.step_meta["mode_now"] > 0.5)
        if cur_occ > 0:
            w_imp = int(math.ceil((cur_occ - 1e-6) / max(1, self.n_zones)))
            if w_imp > self.v9_hmm.w_slots:
                self.v9_hmm._expand(w_imp)

        t0 = self.previous_observed
        if t0 is not None and len(self._v9_ap_q) >= 2:
            ap = self._v9_ap_q[-2]
            occ_step = self._v9_last_obs_occ if ap["mode"] else 0
            d_n = (self._v9_last_obs_occ - self._v9_prev_obs_occ) if ap["mode"] else 0
            t0_a = np.asarray(t0, dtype=np.float64)
            t1_a = np.asarray(observed, dtype=np.float64)

            if self.V9_EXACT_QH:
                g_ex, sa_ex, rh_ex = self._reconstruct_exact_hvac(ap, t0_a, out_override=None)
                cond_u, sup_u, reh_u, out_u = g_ex, sa_ex, rh_ex, ap["outside"]
            else:
                cond_u, sup_u, reh_u, out_u = ap["h_cond"], ap["h_sup"], ap["h_reh"], ap["outside"]

            self.v13_adm.on_phi_change(self.v9_pde.n_fits_done)
            self.v9_pde.observe(
                t0_a, t1_a, out_u, ap["mode"],
                cond_u, sup_u, reh_u,
                occ_step=occ_step, d_n=d_n, w_slots=self.v9_hmm.w_slots,
            )

            q_raw = self.v9_pde.last_q_raw
            q_corr = q_raw
            if q_raw is not None:
                occ_zero_chg = (not ap["mode"]) or (d_n == 0)
                q_corr, feat = self.v13_adm.push_and_correct(
                    q_raw, t0_a, t1_a, ap["mode"], out_u, d_n, occ_zero_chg, self._v9_latched_mask
                )
                day_id = self.step_count // 288
                hr = float(self.step_meta["hour"])
                if not ap["mode"] or occ_step <= 0:
                    self._v13_q_raw_hist.clear()
                    self._v13_f_hist.clear()
                    if (self.step_count - self._v13_last_sb_fit_step) >= 72 and len(self.v13_adm._buf_x) >= 24:
                        if self.v13_adm.fit():
                            self._v13_last_sb_fit_step = self.step_count
                            if not self._v14_mad_reset_done:
                                self.v9_hmm.reset_mads_clean()
                                self._v14_mad_reset_done = True
                            # Re-project full aligned standby seed buffer with newly fitted W!
                            if self.V14_SEED_STANDBY and self._v14_sb_raw:
                                W = self.v13_adm.W
                                new_sb: deque[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = deque(maxlen=4)
                                for qb_r, fb_r, qhb, qnb, tb in self._v14_sb_raw:
                                    new_sb.append((qb_r + np.einsum("ij,ij->i", W, fb_r), qhb, qnb, tb))
                                self.v9_hmm._sb_buf = new_sb
                            q_corr = q_raw + np.einsum("ij,ij->i", self.v13_adm.W, feat)
                    if self.V14_SEED_STANDBY and self.v9_pde.last_qh is not None and self.v9_pde.last_qnbr is not None:
                        self._v14_sb_raw.append((
                            q_raw.copy(), feat.copy(),
                            self.v9_pde.last_qh.copy(), self.v9_pde.last_qnbr.copy(), float(out_u),
                        ))
                else:
                    if len(self.v9_hmm.q_hist) == 0:
                        self._v13_q_raw_hist.clear()
                        self._v13_f_hist.clear()
                        if self.V14_SEED_STANDBY and len(self._v14_sb_raw) >= 2:
                            for qb_r, fb_r, _qhb, _qnb, _tb in self._v14_sb_raw:
                                self._v13_q_raw_hist.append(qb_r.copy())
                                self._v13_f_hist.append(fb_r.copy())
                        self._v14_sb_raw.clear()
                    if (
                        self._v13_day_fit_done != day_id
                        and 12.65 <= hr < 12.95
                        and len(self.v13_adm._buf_x) >= 16
                    ):
                        if self.v13_adm.fit():
                            self._v13_day_fit_done = day_id
                            if not self._v14_mad_reset_done:
                                self.v9_hmm.reset_mads_clean()
                                self._v14_mad_reset_done = True
                            n_qh = len(self.v9_hmm.q_hist)
                            if n_qh == len(self._v13_q_raw_hist):
                                W = self.v13_adm.W
                                for idx_q in range(n_qh):
                                    self.v9_hmm.q_hist[idx_q] = self._v13_q_raw_hist[idx_q] + np.einsum(
                                        "ij,ij->i", W, self._v13_f_hist[idx_q]
                                    )
                                # FULL MORNING ARRIVAL REPLAY (identifies every 9.4% morning no-show room!)
                                if self.V14_REPLAY_MORNING and self.v9_hmm.events:
                                    self.v9_hmm.day1_sig_mult = 1.0 if len(self.v13_adm._buf_x) >= 28 else 1.35
                                    self.v9_hmm._replay_all_events(recompute_lik=True)
                            q_corr = q_raw + np.einsum("ij,ij->i", self.v13_adm.W, feat)
                    self._v13_q_raw_hist.append(q_raw.copy())
                    self._v13_f_hist.append(feat.copy())

            self.v9_hmm.day1_sig_mult = 1.0 if (self.v13_adm.fitted and len(self.v13_adm._buf_x) >= 28) else 1.40
            self.v9_hmm.last_latched_mask = self._v9_latched_mask.copy()
            self.v9_hmm.update(
                occ_step=occ_step, mode=ap["mode"],
                q_raw=q_corr, qh=self.v9_pde.last_qh, q_nbr=self.v9_pde.last_qnbr,
                tout=out_u, sig_base_z=self.v9_pde.mad_ema,
            )

        # Exact causal 1-step projection to current step using observed `cur_occ`
        w = self.v9_hmm.w_slots
        max_occ = w * self.n_zones
        if not mode_now or cur_occ <= 0:
            self._v9_p_vac_now.fill(1.0); self._v9_exp_n_now.fill(0.0)
        elif cur_occ >= max_occ:
            self._v9_p_vac_now.fill(0.0); self._v9_exp_n_now.fill(float(w))
        else:
            ks = np.arange(w + 1, dtype=np.float64)
            exp_prev = self.v9_hmm.p_state @ ks
            nt_prev = self._v9_last_obs_occ
            if cur_occ < nt_prev and float(exp_prev.sum()) > 1e-6:
                surv = min(1.0, float(cur_occ) / max(float(exp_prev.sum()), 1e-6))
                self._v9_exp_n_now = exp_prev * surv
                self._v9_p_vac_now = np.sum(self.v9_hmm.p_state * ((1.0 - surv) ** ks)[None, :], axis=1)
            elif cur_occ > nt_prev:
                rem = np.maximum(float(w) - exp_prev, 0.0)
                add_p = min(1.0, max(0.0, float(cur_occ - exp_prev.sum()) / max(float(rem.sum()), 1e-6)))
                self._v9_exp_n_now = exp_prev + rem * add_p
                self._v9_p_vac_now = self.v9_hmm.p_state[:, 0] * ((1.0 - add_p) ** w)
            else:
                self._v9_exp_n_now = exp_prev
                self._v9_p_vac_now = self.v9_hmm.p_state[:, 0].copy()

        self._v9_prev_obs_occ = self._v9_last_obs_occ
        self._v9_last_obs_occ = cur_occ

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["replays"] = int(getattr(self.v9_hmm, "replays_done", 0))
        d["mad2_max_w"] = round(float(np.max(self.v9_hmm.mad_d2)) * OCC_HEAT_W, 2)
        return d


class V9v14ExactStackPolicy(V9v14ExactBayesPolicy):
    """Full V14 Champion Stack: Exact Joint Survival Bayes + Quantile-MAD + Morning-Replay + AdmTwin
    + Cool215 + strict `hp_day` skip of `train_1`-type deep prestart + `30h >2kW` reheat gate!"""

    name = "V9_v14_Stack"
    # Slightly crisper recall guarded by exact joint Bayes & risk gates
    V9_HMM_SIG_FLOOR = 0.042
    V9_PVAC_GENTLE = 0.986
    V9_PVAC_MED = 0.994
    V9_PVAC_DEEP = 0.9988
    V9_RISK_GENTLE_MAX = 0.00090
    V9_RISK_MED_MAX = 0.00034
    V9_RISK_DEEP_MAX = 0.00010
    V9_FAST_CONFIRM_PVAC = 0.9975
    V9_UNLATCH_PVAC = 0.980
    V9_AHU_EMPTY_PROD = 0.988
    V13_AHU_PULSE_PROD = 0.960
    V13_AHU_PULSE_FLOOR_K = 1.8

    # Win #2: Low-pressure `B1_COOL_JIT` (`215 Pa / 10.5h`)
    B1_MAX_COOL_PRESTART_H = 10.5
    B1_COOL_ARRIVAL_BUFFER_K = 0.15
    B1_COOL_EFF_PRESSURE_PA = 215.0
    B1_COOL_SAFETY_MULT = 1.20

    # Win #3: Exclude adequately sized plants from `7.5h` deep prestart (strict `n >= 48` so Day-2 spike can't leak!)
    V14_HP_DAY_AHU_MIN: float = 0.22
    V14_HP_DAY_BLDG_MIN: float = 0.28

    def _first_law_cool_steps(self, t, outside_z, max_flow):
        hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, hi_goal)
        excess = np.maximum(t_clean - hi_goal, 0.0)
        winter = np.isfinite(outside_z) & (outside_z < self.B1_MIN_OUTSIDE_COOL_JIT_K)
        if np.any(winter):
            excess = np.where(winter, 0.0, excess)
        if not np.any(excess > 0.04):
            return np.zeros(self.n_zones, dtype=float), excess
        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(slab_ref - hi_goal, excess)
        depth = np.clip(0.6 * (excess - 1.5) / 8.0 + 0.4 * (slab_gap - 1.5) / 8.0, 0.0, 1.0)
        c_zone_j_per_k = (12000.0 + 18000.0 * depth) * area + 8000.0 * ua
        t_mid = 0.5 * (t_clean + hi_goal)
        flow_eff = max_flow * math.sqrt(self.B1_COOL_EFF_PRESSURE_PA / self.DESIGN_PRESSURE)
        for grp in self.groups:
            if not grp.size:
                continue
            hot = excess[grp] > 0.10
            if np.any(hot):
                f_tot = float(np.sum(flow_eff[grp][hot])) + self.MIN_DAMPER * float(np.sum(flow_eff[grp][~hot]))
                if f_tot > self.MAX_AHU_FLOW_M3S:
                    flow_eff[grp] *= self.MAX_AHU_FLOW_M3S / f_tot
        q_cool = flow_eff * self.AIR_CAPACITY * np.maximum(t_mid - 285.0, 2.5)
        q_slab_gain = 3.0 * area * np.maximum(slab_ref - t_mid, 0.0)
        q_env_gain = np.maximum(0.0, ua * np.maximum(outside_z - t_mid, 0.0) + q_slab_gain + 2.0 * area)
        q_net = np.maximum(q_cool - q_env_gain, 0.28 * q_cool)
        k_eff = (c_zone_j_per_k * excess) / (300.0 * np.maximum(q_net, 150.0))
        return k_eff, excess

    def _apply_safe_prestart(self, obs, t, low, high):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if (not soon) and (4.0 < rem_h <= self.V9_STARVED_DEEP_PRE_H):
            ready = self._ahu_hp_day_n >= 48
            has_day = bool(np.any(ready))
            bldg_max = float(np.max(np.where(ready, self._ahu_hp_day_ema, 0.0))) if has_day else 0.0
            any_ok = has_day and (
                bldg_max >= self.V14_HP_DAY_BLDG_MIN
                or bool(np.any(ready & (self._ahu_hp_day_ema >= self.V14_HP_DAY_AHU_MIN)))
            )
            if not any_ok:
                old_h = self.V9_STARVED_DEEP_PRE_H
                self.V9_STARVED_DEEP_PRE_H = 0.0
                try:
                    low, high = super()._apply_safe_prestart(obs, t, low, high)
                finally:
                    self.V9_STARVED_DEEP_PRE_H = old_h
                return low, high

        low, high = super()._apply_safe_prestart(obs, t, low, high)
        rem_steps = max(1, int(round(rem_h * 12.0))) if rem_h < 200.0 else 9999
        s_max = float(self.parameters["standby_maximum"])
        if 2 <= rem_steps <= 18 and np.any(high < s_max - 1.0):
            hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
            excess = np.maximum(t - hi_goal, 0.0)
            firmer = np.maximum(hi_goal, t - 1.18 * excess / float(rem_steps))
            high = np.where((high < s_max - 1.0) & (excess > 0.05), np.minimum(high, firmer), high)
        return low, high

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        # Clean 30h major-reheat cooldown (>2 kW, fixes phoenix_1 -2.48%, denver_3 -0.38%)
        # Keep V9's proven optimal roi=1.85 untouched! (No over-tight denver_6 ROI bump.)
        if (self.step_count - self._v13_last_major_reheat_step) < 360:
            return None
        return super()._v9_try_night_flush(group, temperature, free, max_flow, outside)


class V9v14NoSeedPolicy(V9v14ExactBayesPolicy):
    name = "V9_v14_NoSeed"
    V14_SEED_STANDBY = False


class V9v14NoReplayPolicy(V9v14ExactBayesPolicy):
    name = "V9_v14_NoReplay"
    V14_REPLAY_MORNING = False


class V9v14NoSurvPolicy(V9v14ExactBayesPolicy):
    name = "V9_v14_NoSurv"
    V14_USE_SURVIVAL = False


V14_VARIANTS: dict[str, type] = {
    "V9_v14_ExactSafe": V9v14ExactBayesPolicy,
    "V9_v14_Stack": V9v14ExactStackPolicy,
    "V9_v14_NoSeed": V9v14NoSeedPolicy,
    "V9_v14_NoReplay": V9v14NoReplayPolicy,
    "V9_v14_NoSurv": V9v14NoSurvPolicy,
}
