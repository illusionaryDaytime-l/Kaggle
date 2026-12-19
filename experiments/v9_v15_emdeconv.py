"""ThermoBalance V9 v15: EM-Deconvolved Consecutive-Slope Exact-DP Bayes HMM + AdmTwin + Stack!

Directly fixes the #1 root cause proven by our 1-VM `0.01 CU` morning X-Ray (`task-2868`), where:
  - `_reconstruct_exact_hvac` was verified **0.0 W EXACT** (`p50=0.0W, p90=0.0W` across ALL hours & ALL 4 buildings!),
  - **88%-100%** of all remaining missed whole-AHU shutoffs were blocked solely by morning no-shows / `w=2` partial no-shows,
  - AND with the **EXACT SAME 3-feature `AdmTwin` (`base3`)**, deconvolving consecutive-step slopes (`s_prev = (q[t-1]-q[t-2]) - 70*dm[t-1]`,
    removing stale `c_ema` `pk=1` fallbacks, removing `[-80,+80]` slope clip & `qh_prev < 1800` drop!) immediately jumped:
      - `ood_b0/phoenix_5`:            `06h: 51% -> 94% (3.7W)`, `07-12h: 100% (3.0W)`, `13-18h: 100% (3.0W)`
      - `ood_b0/minneapolis_1`:        `06h: 21% -> 76% (5.1W)`, `07-12h:  99% (2.0W)`, `13-18h: 100% (1.6W)`
      - `building_train_1/fairbanks_1`:`06h: 39% -> 80% (5.8W)`, `07-12h: 100% (1.3W)`, `13-18h:  99% (1.2W)`
      - `ood_b4/fairbanks_1`:          `06h: 42% -> 67% (5.1W)`, `07-12h: 100% (1.6W)`, `13-18h:  99% (1.6W)`

Core upgrades over `v14`:
  1. `exact_joint_transition_em`: exact hard-constraint `sum(M_i) == |d_n|` forward-backward Poisson-binomial DP
     + safeguarded 1D `lambda` tilt (`sum(E[K_i]) == N_prev`), returning `(p_next, em_signed, var_m)`.
  2. Exact EM-Deconvolved Pre/Post Slopes (`s_pre = (q[t-1]-q[t-2]) - 70*em[t-1]`,
     `s_post = (q[t+1]-q[t]) - 70*em[t+1]`):
     - Eliminates `pk=1` stale `c_ema` (`p50: 13-33W -> 1.2-5.1W`!) during rush-hour consecutive steps (`06:00-07:30` & `13:00-15:00`).
     - Removes artificial `[-80,+80]` slope clip (`06h` legitimate smooth drift reaches `±250 W`!) and `qh_prev < 1800` drop.
     - Exact Bayesian variance propagation: blends high-`var_m` zones with clean `s2_clean`, adds `1.15 * sqrt(var_m)` into `sig_eff`,
       and escapes the `06:00` `mode: False -> True` step on `06:05` using `s_post_clean` when available.
     - Calibrated high-`|d2_qh|` knee (`>400 W`) so huge `4,000 W` `06:00` jumps never falsely confirm wrong morning rooms.
  3. **2-Pass EM Morning Replay at `12:45`** (and optional 1-pass Day-wide EM check):
     - Pass 1 runs causal forward exact-DP using fresh `AdmTwin` `W` and deconvolved `s_pre`.
     - Pass 2 re-evaluates EVERY morning arrival with **BOTH `s_pre` AND `s_post` deconvolved symmetric detrending**,
       canceling exponential slab-recovery curvature across consecutive `06h` arrival steps (`< 0.1 ms/step` amortized)!
  4. **Cleaner `AdmTwin` calibration**:
     - Widen `d2_tout < 0.25 K` (matches `morn_xray` `M=363-673` rich prestart excitation), `max_buf=720`,
       lower ridge gently `max(2.0, 0.005*m)` once `m >= 100`, freeze global 7-param ROM at `step > 260` (so Day-2 `00:00`
       doesn't wipe Day-1's buffer!), plus pre-morning `05:45` refit.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from experiments.v9_pde_rom_observer import OCC_HEAT_W
from experiments.v9_v13_admtwin import PerZoneAdmittanceCalibrator
from experiments.v9_v14_exactbayes import ExactBayesQuantileHMM, V9v14ExactBayesPolicy, V9v14ExactStackPolicy


def exact_joint_transition_em(
    p_mat: np.ndarray,
    w: int,
    d_n: int,
    target_occ: int,
    lik_j: np.ndarray,
    use_survival: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact hard-cardinality `sum(M_i) == |d_n|` DP + 1D `lambda` tilt, returning `(p_next, em_signed, var_m)`."""
    n_zones = p_mat.shape[0]
    zeros = np.zeros(n_zones, dtype=np.float64)
    is_arr = d_n > 0
    m_tot = abs(int(d_n))
    n_prev = float(target_occ - d_n)
    ks = np.arange(w + 1, dtype=np.float64)
    av = (w - ks) if is_arr else ks
    max_m = min(w, m_tot, lik_j.shape[1] - 1)
    if m_tot == 0 or max_m <= 0:
        return p_mat.copy(), zeros, zeros.copy()

    lik_sub = np.maximum(lik_j[:, : max_m + 1], 0.0)
    l_scale = np.maximum(np.max(lik_sub, axis=1, keepdims=True), 1e-300)
    lik_n = lik_sub / l_scale

    combs = np.zeros((w + 1, max_m + 1), dtype=np.float64)
    for k in range(w + 1):
        avi = int(av[k])
        for m in range(min(avi, max_m) + 1):
            combs[k, m] = float(math.comb(avi, m))

    def _log_dp_loo(a: np.ndarray) -> np.ndarray:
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

        km_w = pk[:, :, None] * combs[None, :, :] * lik_n[:, None, :]
        a = km_w.sum(axis=1)

        if m_tot == 1:
            a0 = a[:, 0]
            a1 = a[:, 1]
            zeros_i = np.flatnonzero(a0 <= 1e-300)
            if zeros_i.size == 0:
                r = a1 / a0
                r_sum = float(np.sum(r))
                loo = np.empty((n_zones, 2), dtype=np.float64)
                loo[:, 0] = np.maximum(r_sum - r, 0.0)
                loo[:, 1] = 1.0
            elif zeros_i.size == 1:
                z0 = int(zeros_i[0])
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
            # Pure-Python-scalar DP rows: ~5x faster than tiny NumPy slice allocations, identical float64 math.
            mp1 = m_tot + 1
            a_l = a.tolist()
            zeros_row = [0.0] * mp1
            fwd_l = [None] * (n_zones + 1)
            f0 = zeros_row.copy()
            f0[0] = 1.0
            fwd_l[0] = f0
            bwd_l = [None] * (n_zones + 1)
            b0 = zeros_row.copy()
            b0[0] = 1.0
            bwd_l[n_zones] = b0

            if max_m == 2:
                for i in range(n_zones):
                    a0, a1, a2 = a_l[i]
                    prev = fwd_l[i]
                    cur = [prev[0] * a0, prev[1] * a0 + prev[0] * a1] + [
                        prev[s] * a0 + prev[s - 1] * a1 + prev[s - 2] * a2 for s in range(2, mp1)
                    ]
                    mx = max(cur)
                    fwd_l[i + 1] = [v / mx for v in cur] if mx > 0.0 else cur
                for i in range(n_zones - 1, -1, -1):
                    a0, a1, a2 = a_l[i]
                    nxt = bwd_l[i + 1]
                    cur = [nxt[0] * a0, nxt[1] * a0 + nxt[0] * a1] + [
                        nxt[s] * a0 + nxt[s - 1] * a1 + nxt[s - 2] * a2 for s in range(2, mp1)
                    ]
                    mx = max(cur)
                    bwd_l[i] = [v / mx for v in cur] if mx > 0.0 else cur
            elif max_m == 1:
                for i in range(n_zones):
                    a0, a1 = a_l[i]
                    prev = fwd_l[i]
                    cur = [prev[0] * a0] + [prev[s] * a0 + prev[s - 1] * a1 for s in range(1, mp1)]
                    mx = max(cur)
                    fwd_l[i + 1] = [v / mx for v in cur] if mx > 0.0 else cur
                for i in range(n_zones - 1, -1, -1):
                    a0, a1 = a_l[i]
                    nxt = bwd_l[i + 1]
                    cur = [nxt[0] * a0] + [nxt[s] * a0 + nxt[s - 1] * a1 for s in range(1, mp1)]
                    mx = max(cur)
                    bwd_l[i] = [v / mx for v in cur] if mx > 0.0 else cur
            else:
                mm1 = max_m + 1
                for i in range(n_zones):
                    ai = a_l[i]
                    prev = fwd_l[i]
                    a0 = ai[0]
                    cur = [p * a0 for p in prev]
                    for m in range(1, mm1):
                        am = ai[m]
                        if am > 0.0:
                            for s in range(m, mp1):
                                cur[s] += prev[s - m] * am
                    mx = max(cur)
                    fwd_l[i + 1] = [v / mx for v in cur] if mx > 0.0 else cur
                for i in range(n_zones - 1, -1, -1):
                    ai = a_l[i]
                    nxt = bwd_l[i + 1]
                    a0 = ai[0]
                    cur = [p * a0 for p in nxt]
                    for m in range(1, mm1):
                        am = ai[m]
                        if am > 0.0:
                            for s in range(m, mp1):
                                cur[s] += nxt[s - m] * am
                    mx = max(cur)
                    bwd_l[i] = [v / mx for v in cur] if mx > 0.0 else cur

            loo_rows = [None] * n_zones
            mm1 = max_m + 1
            for i in range(n_zones):
                fi = fwd_l[i]
                bi = bwd_l[i + 1]
                row = [0.0] * mm1
                for m in range(mm1):
                    rem = m_tot - m
                    acc = 0.0
                    for k in range(rem + 1):
                        acc += fi[k] * bi[rem - k]
                    row[m] = acc
                loo_rows[i] = row
            loo = np.array(loo_rows, dtype=np.float64)
            if np.any(np.max(km_w * loo[:, None, :], axis=(1, 2)) <= 1e-260):
                loo = _log_dp_loo(a)
        else:
            loo = _log_dp_loo(a)

        post_km = km_w * loo[:, None, :]
        zs = post_km.sum(axis=(1, 2), keepdims=True)
        bad = zs[:, 0, 0] <= 1e-300
        if np.any(bad):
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

    ms = np.arange(max_m + 1, dtype=np.float64)
    pm = post_km.sum(axis=1)  # (n_zones, max_m + 1)
    em = pm @ ms
    var_m = np.maximum((pm @ (ms * ms)) - em * em, 0.0)
    em_signed = em if is_arr else -em
    return pn, em_signed, var_m


class RichAdmittanceCalibrator(PerZoneAdmittanceCalibrator):
    """Widens `d2_tout` gate (`0.08 -> 0.25 K`) & buffer (`480 -> 720`) matching `morn_xray` (`99-100%` accuracy!),
    with gentle asymptotic shrinkage `max(2.0, 0.005*m)` once `m >= 100`."""

    def __init__(self, *args, max_samples: int = 720, d2_tout_max: float = 0.25, **kwargs) -> None:
        self.d2_tout_max = float(d2_tout_max)
        super().__init__(*args, max_samples=max_samples, **kwargs)

    def push_and_correct(
        self,
        q_raw: np.ndarray,
        t0: np.ndarray,
        t1: np.ndarray,
        mode: bool,
        tout: float,
        d_n: int,
        occ_known_zero_change: bool,
        latched_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        feat = self.features(t0, t1)
        self._q_prev.append(q_raw.copy())
        self._f_prev.append(feat.copy())
        self._m_prev.append(bool(mode))
        self._to_prev.append(float(tout))
        self._dn_prev.append(0 if occ_known_zero_change else int(d_n))
        if len(self._q_prev) > 3:
            self._q_prev.pop(0)
            self._f_prev.pop(0)
            self._m_prev.pop(0)
            self._to_prev.pop(0)
            self._dn_prev.pop(0)

        if len(self._q_prev) == 3:
            m0, m1, m2 = self._m_prev
            to0, to1, to2 = self._to_prev
            dn1, dn2 = self._dn_prev[1], self._dn_prev[2]
            if (
                (m0 == m1 == m2)
                and (dn1 == 0)
                and (dn2 == 0)
                and abs(to2 - to1) < self.d2_tout_max
                and abs(to1 - to0) < self.d2_tout_max
                and abs((to2 - to1) - (to1 - to0)) < 0.18
            ):
                d2q = (self._q_prev[2] - self._q_prev[1]) - (self._q_prev[1] - self._q_prev[0])
                d2f = (self._f_prev[2] - self._f_prev[1]) - (self._f_prev[1] - self._f_prev[0])
                if np.all(np.isfinite(d2q)) and np.all(np.isfinite(d2f)):
                    if latched_mask is not None and mode and np.any(latched_mask):
                        d2f = d2f.copy()
                        d2q = d2q.copy()
                        d2f[latched_mask] = 0.0
                        d2q[latched_mask] = 0.0
                    if float(np.max(np.abs(d2f[:, 0]))) > 4e-5 or len(self._buf_x) < 60:
                        self._buf_x.append(d2f)
                        self._buf_y.append(-d2q)

        q_corr = q_raw + np.einsum("ij,ij->i", self.W, feat) if self.fitted else q_raw.copy()
        return q_corr, feat


class EMDeconvBayesHMM(ExactBayesQuantileHMM):
    """Exact-DP Bayes HMM with **EM-Deconvolved Consecutive Slopes** (`s_clean = d1 - 70 * E[M]`)
    + Exact `Var(M)` Variance Propagation + 2-Pass EM Symmetric Morning Replay!"""

    def __init__(
        self,
        *args,
        hvac_hi_d2_sig: float = 0.016,
        hvac_d2_knee_w: float = 400.0,
        varm_sig_scale: float = 1.15,
        slope_clip_w: float = 600.0,
        em_replay_passes: int = 2,
        use_em_deconv: bool = True,
        **kwargs,
    ) -> None:
        self.hvac_hi_d2_sig = float(hvac_hi_d2_sig)
        self.hvac_d2_knee_w = float(hvac_d2_knee_w)
        self.varm_sig_scale = float(varm_sig_scale)
        self.slope_clip_w = float(slope_clip_w)
        self.em_replay_passes = int(em_replay_passes)
        self.use_em_deconv = bool(use_em_deconv)
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        self.em_hist: list[np.ndarray] = []
        self.vm_hist: list[np.ndarray] = []
        self.mode_hist: list[bool] = []
        self._sb_len: int = 0
        super().reset()

    def _clear_day(self) -> None:
        super()._clear_day()
        self.em_hist = []
        self.vm_hist = []
        self.mode_hist = []
        self._sb_len = 0

    def _compute_detrend_lik(self, t, d_n, has_post, c_pre_saved, pre_kind_saved):
        if not self.use_em_deconv:
            return super()._compute_detrend_lik(t, d_n, has_post, c_pre_saved, pre_kind_saved)

        max_m = min(max(self.w_slots, 2), abs(d_n), 4)
        n_q = len(self.q_hist)
        if t <= 0 or t >= n_q:
            z = np.zeros(self.n_zones, dtype=np.float64)
            return np.ones((self.n_zones, max_m + 1), dtype=np.float64), z, 0, {}

        d1_w = self.q_hist[t] - self.q_hist[t - 1]
        d1_qh = self.qh_hist[t] - self.qh_hist[t - 1]
        d1_qn = self.qnbr_hist[t] - self.qnbr_hist[t - 1]
        dt_out = abs(self.tout_hist[t] - self.tout_hist[t - 1])
        z_zero = np.zeros(self.n_zones, dtype=np.float64)

        has_s1 = (t >= 2) and (abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.28)
        has_s2 = (t >= 3) and (abs(self.tout_hist[t - 2] - self.tout_hist[t - 3]) < 0.28)
        same_mode_prev = (t >= 2) and (len(self.mode_hist) > t) and (self.mode_hist[t - 1] == self.mode_hist[t - 2])
        mode_jump_now = (len(self.mode_hist) > t) and (self.mode_hist[t] != self.mode_hist[t - 1])
        mode_jump_prev = (t >= 2) and (len(self.mode_hist) > t) and (self.mode_hist[t - 1] != self.mode_hist[t - 2])

        var_extra = np.zeros(self.n_zones, dtype=np.float64)  # extra slope variance in `(70 W)^2` units!
        qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2]) if t >= 2 else np.zeros(self.n_zones)
        qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2]) if t >= 2 else np.zeros(self.n_zones)

        if c_pre_saved is not None and pre_kind_saved is not None and not (has_post and mode_jump_prev):
            c_pre = c_pre_saved
            pre_kind = pre_kind_saved
            if has_s1 and self.dn_hist[t - 1] != 0 and (t - 1) < len(self.vm_hist):
                var_extra = np.minimum(self.vm_hist[t - 1], 0.25)
        else:
            c_ema = np.where(self.slope_valid, np.clip(self.slope_ema, -self.slope_clip_w, self.slope_clip_w), 0.0)
            c_pre = c_ema.copy()
            pre_kind = 1 if np.any(self.slope_valid) else 0
            if self.use_detrend and has_s1:
                raw_s1 = self.q_hist[t - 1] - self.q_hist[t - 2]
                if self.dn_hist[t - 1] != 0 and (t - 1) < len(self.em_hist):
                    em1 = self.em_hist[t - 1]
                    vm1 = self.vm_hist[t - 1]
                else:
                    em1 = z_zero
                    vm1 = z_zero
                # EXACT deconvolved 1-step slope — NO `[-80, +80]` artificial clip & NO `qh_prev < 1800` drop!
                s1_clean = np.clip(raw_s1 - OCC_HEAT_W * em1, -self.slope_clip_w, self.slope_clip_w)
                if has_s2:
                    raw_s2 = self.q_hist[t - 2] - self.q_hist[t - 3]
                    if self.dn_hist[t - 2] != 0 and (t - 2) < len(self.em_hist):
                        em2 = self.em_hist[t - 2]
                        vm2 = self.vm_hist[t - 2]
                    else:
                        em2 = z_zero
                        vm2 = z_zero
                    s2_clean = np.clip(raw_s2 - OCC_HEAT_W * em2, -self.slope_clip_w, self.slope_clip_w)
                    # Quiet white-noise variance reduction when both steps are steady & low-var
                    steady_both = (
                        same_mode_prev
                        & (self.dn_hist[t - 1] == 0)
                        & (self.dn_hist[t - 2] == 0)
                        & (qh_prev < 600.0)
                        & (np.abs(s1_clean - s2_clean) < 10.0)
                    )
                    # Inverse-variance blend ONLY for zones where step `t-1` move was genuinely uncertain (`vm1 > 0.04`)
                    s2_usable = same_mode_prev & (vm2 < 0.04) & (qh_prev < 900.0) & (np.abs(s2_clean) < 250.0)
                    unc = (vm1 > 0.04) & s2_usable
                    # Curvature variance proxy ~ `(0.09)^2` (`~6.3 W`) when skipping 1 step back
                    v2_tot = vm2 + 0.015 + (0.008 * qh_prev / OCC_HEAT_W) ** 2
                    w1 = np.where(unc, v2_tot / np.maximum(vm1 + v2_tot, 1e-9), 1.0)
                    c_pre = np.where(steady_both, 0.80 * s1_clean + 0.20 * s2_clean, w1 * s1_clean + (1.0 - w1) * s2_clean)
                    var_extra = np.where(steady_both, 0.0, np.where(unc, (w1 * w1) * vm1 + ((1.0 - w1) ** 2) * v2_tot, vm1))
                else:
                    c_pre = s1_clean
                    var_extra = vm1.copy()
                pre_kind = 2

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
            and (t + 1) < n_q
            and abs(self.tout_hist[t + 1] - self.tout_hist[t]) < 0.28
            and ((len(self.mode_hist) <= t + 1) or (self.mode_hist[t + 1] == self.mode_hist[t]))
            and (self.dn_hist[t + 1] == 0 or self.consec_post)
        )
        if post_avail:
            is_q_post = self.dn_hist[t + 1] == 0
            raw_sp = self.q_hist[t + 1] - self.q_hist[t]
            if (not is_q_post) and (t + 1) < len(self.em_hist):
                emp = self.em_hist[t + 1]
                vmp = self.vm_hist[t + 1]
            else:
                emp = z_zero
                vmp = z_zero
            sp_clean = np.clip(raw_sp - OCC_HEAT_W * emp, -self.slope_clip_w, self.slope_clip_w)
            qh_post = np.abs(self.qh_hist[t + 1] - self.qh_hist[t])
            qn_post = np.abs(self.qnbr_hist[t + 1] - self.qnbr_hist[t])
            post_ok = (vmp < 0.08) & (qn_post < 320.0)
            dy_persist_w = (self.q_hist[t + 1] - self.q_hist[t - 1]) - OCC_HEAT_W * emp - 2.0 * c_pre

            # Special `06:05` escape: if `t-1` crossed the `05:55 -> 06:00` mode step (`qh_prev` huge!),
            # replace contaminated `c_pre` directly with pure comfort-mode `sp_clean`!
            use_post_only = mode_jump_prev & post_ok & (qh_prev > 1000.0) & (qh_post < 0.75 * qh_prev)
            if np.any(use_post_only):
                dy_post_only = d1_w - sp_clean
                dy_use_w = np.where(use_post_only, dy_post_only, dy_use_w)
                var_extra = np.where(use_post_only, vmp, var_extra)
                d2_qh = np.where(use_post_only, d1_qh - (self.qh_hist[t + 1] - self.qh_hist[t]), d2_qh)

            if self.bounce_reject and (is_q_post or ((self.dn_hist[t + 1] > 0) == (d_n > 0))):
                rev_w = sp_clean - c_pre
                bounced = (
                    post_ok
                    & (~use_post_only)
                    & (qh_post < 2200.0)
                    & (var_extra < 0.05)
                    & (sign * dy_lin1_w > 28.0)
                    & (sign * rev_w < (-0.45 if is_q_post else -0.50) * (sign * dy_lin1_w))
                    & (sign * dy_persist_w < 34.0)
                )
            if self.use_detrend and self.use_sym and pre_kind >= 1:
                if has_s1:
                    em1_s = self.em_hist[t - 1] if (self.dn_hist[t - 1] != 0 and (t - 1) < len(self.em_hist)) else z_zero
                    c_pre_ex = np.clip((self.q_hist[t - 1] - self.q_hist[t - 2]) - OCC_HEAT_W * em1_s, -self.slope_clip_w, self.slope_clip_w)
                else:
                    c_pre_ex = c_pre
                ramp_any = (qh_prev > 400.0) | (qh_post > 400.0)
                tol = np.where(ramp_any, 45.0 if is_q_post else 32.0, 24.0 if is_q_post else 18.0)
                sym_ok = (
                    post_ok
                    & (~use_post_only)
                    & (~bounced)
                    & (var_extra < 0.06)
                    & (vmp < 0.06)
                    & (qh_post < 3200.0)
                    & (np.abs(sp_clean - c_pre_ex) < tol)
                )
                dy_sym_w = d1_w - 0.5 * (c_pre_ex + sp_clean)
                dy_use_w = np.where(sym_ok, dy_sym_w, dy_use_w)
                var_extra = np.where(sym_ok, 0.25 * (var_extra + vmp), var_extra)
                sig_s = np.where(self.mad_ns >= 6.0, mds, sig_base)
                sig_base = np.where(sym_ok, np.minimum(sig_base, sig_s * 1.08), sig_base)
            dy_use_w = np.where(bounced, dy_persist_w, dy_use_w)

        dy_70 = dy_use_w / OCC_HEAT_W
        quiet = (~self.last_latched_mask) & (np.abs(d1_qh) < 900.0) & (np.abs(d1_qn) < 150.0) & (var_extra < 0.04)
        if int(np.sum(quiet)) < max(4, self.n_zones // 5):
            quiet = (~self.last_latched_mask) & (var_extra < 0.08)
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
        ad2qh = np.abs(d2_qh)
        hi_d2qh = np.maximum(ad2qh - self.hvac_d2_knee_w, 0.0)
        mode_sig = (0.040 if mode_jump_now else 0.0)
        sig_eff = np.sqrt(
            np.maximum(sig_base, 0.020) ** 2
            + (self.varm_sig_scale ** 2) * np.maximum(var_extra, 0.0)
            + (self.hvac_rel_sig * aqh / OCC_HEAT_W) ** 2
            + (self.hvac_hi_rel_sig * hi_qh / OCC_HEAT_W) ** 2
            + (self.hvac_d2_sig * ad2qh / OCC_HEAT_W) ** 2
            + (self.hvac_hi_d2_sig * hi_d2qh / OCC_HEAT_W) ** 2
            + (self.nbr_rel_sig * np.abs(d1_qn) / OCC_HEAT_W) ** 2
            + (self.nbr_d2_sig * np.abs(d2_qn) / OCC_HEAT_W) ** 2
            + (self.tout_sig_coef * self.ext_cvs * dt_out / OCC_HEAT_W) ** 2
            + (self.d2_out_coef * self.ext_cvs * d2_out / OCC_HEAT_W) ** 2
            + mode_sig * mode_sig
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

    def _replay_all_events(self, recompute_lik: bool = True) -> None:
        """Multi-pass EM replay (`Pass 1`: forward deconvolved `s_pre`; `Pass 2`: full symmetric `s_pre + s_post`!)."""
        w = self.w_slots
        max_occ = w * self.n_zones
        ks = np.arange(w + 1, dtype=np.float64)
        n_q = len(self.q_hist)
        while len(self.em_hist) < n_q:
            self.em_hist.append(np.zeros(self.n_zones, dtype=np.float64))
            self.vm_hist.append(np.zeros(self.n_zones, dtype=np.float64))
        while len(self.mode_hist) < n_q:
            self.mode_hist.append(len(self.mode_hist) >= self._sb_len)

        if not (recompute_lik and n_q >= 2):
            p = np.zeros((self.n_zones, w + 1), dtype=np.float64)
            p[:, 0] = 1.0
            for ev in self.events:
                ev["p_before"] = p.copy()
                occ = ev["occ"]
                s = ev["idx"]
                if occ <= 0:
                    p.fill(0.0); p[:, 0] = 1.0
                    self.em_hist[s].fill(0.0); self.vm_hist[s].fill(0.0)
                elif occ >= max_occ:
                    prev_e = p @ ks
                    p.fill(0.0); p[:, w] = 1.0
                    self.em_hist[s] = float(w) - prev_e
                    self.vm_hist[s].fill(0.0)
                else:
                    p, em_s, vm_s = exact_joint_transition_em(p, w, ev["d_n"], occ, ev["lik_j"], self.use_survival)
                    self.em_hist[s] = em_s
                    self.vm_hist[s] = vm_s
            self.p_state = p
            self.p_vac = self.p_state[:, 0].copy()
            self.exp_n = self.p_state @ ks
            return

        ev_by_idx = {ev["idx"]: ev for ev in self.events}
        n_passes = max(1, self.em_replay_passes) if self.use_em_deconv else 1
        p = np.zeros((self.n_zones, w + 1), dtype=np.float64)
        for p_idx in range(n_passes):
            p.fill(0.0); p[:, 0] = 1.0
            self.slope_ema.fill(0.0)
            self.slope_valid[:] = False
            if p_idx == 0:
                for s in range(n_q):
                    self.em_hist[s].fill(0.0)
                    self.vm_hist[s].fill(0.0)
            for s in range(1, n_q):
                d_s = self.dn_hist[s]
                if d_s == 0 and abs(self.tout_hist[s] - self.tout_hist[s - 1]) < 0.28 and self.mode_hist[s] == self.mode_hist[s - 1]:
                    d1 = self.q_hist[s] - self.q_hist[s - 1]
                    qm = (np.abs(self.qh_hist[s] - self.qh_hist[s - 1]) < 900.0) & (
                        np.abs(self.qnbr_hist[s] - self.qnbr_hist[s - 1]) < 150.0
                    )
                    self.slope_ema = np.where(qm, np.where(self.slope_valid, 0.50 * self.slope_ema + 0.50 * d1, d1), 0.85 * self.slope_ema)
                    self.slope_valid |= qm
                ev = ev_by_idx.get(s)
                if ev is not None:
                    ev["p_before"] = p.copy()
                    occ = ev["occ"]
                    if occ <= 0:
                        p.fill(0.0); p[:, 0] = 1.0
                        self.em_hist[s].fill(0.0); self.vm_hist[s].fill(0.0)
                    elif occ >= max_occ:
                        prev_e = p @ ks
                        p.fill(0.0); p[:, w] = 1.0
                        self.em_hist[s] = float(w) - prev_e
                        self.vm_hist[s].fill(0.0)
                    else:
                        # Pass 0 uses quiet `dn[s+1]==0` post-slope only; Pass >=1 uses FULL EM-deconvolved `s_post`!
                        has_post = (s + 1) < n_q and (p_idx >= 1 or self.dn_hist[s + 1] == 0)
                        lik_s, c_pre, pk, _ = self._compute_detrend_lik(s, ev["d_n"], has_post, None, None)
                        ev["lik_j"] = lik_s
                        ev["c_pre"] = c_pre
                        ev["pre_kind"] = pk
                        ev["refined"] = (s + 1) < n_q
                        p, em_s, vm_s = exact_joint_transition_em(p, w, ev["d_n"], occ, lik_s, self.use_survival)
                        self.em_hist[s] = em_s
                        self.vm_hist[s] = vm_s
                        if self.fresh_slope and abs(self.tout_hist[s] - self.tout_hist[s - 1]) < 0.28 and self.mode_hist[s] == self.mode_hist[s - 1]:
                            d1_clean = (self.q_hist[s] - self.q_hist[s - 1]) - OCC_HEAT_W * em_s
                            ok_m = (vm_s < 0.03) & (np.abs(self.qh_hist[s] - self.qh_hist[s - 1]) < 1200.0) & (
                                np.abs(self.qnbr_hist[s] - self.qnbr_hist[s - 1]) < 180.0
                            )
                            if np.any(ok_m):
                                self.slope_ema = np.where(ok_m, np.where(self.slope_valid, 0.55 * self.slope_ema + 0.45 * d1_clean, d1_clean), self.slope_ema)
                                self.slope_valid |= ok_m
        self.replays_done += 1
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
            if self.seed_standby and len(self._sb_buf) >= 2:
                for qb, qhb, qnb, tb in self._sb_buf:
                    self.q_hist.append(qb.copy())
                    self.qh_hist.append(qhb.copy())
                    self.qnbr_hist.append(qnb.copy())
                    self.tout_hist.append(float(tb))
                    self.dn_hist.append(0)
                    self.em_hist.append(np.zeros(self.n_zones, dtype=np.float64))
                    self.vm_hist.append(np.zeros(self.n_zones, dtype=np.float64))
                    self.mode_hist.append(False)
                self._sb_len = len(self.q_hist)
                if len(self.q_hist) >= 2:
                    self.slope_ema = np.clip(self.q_hist[-1] - self.q_hist[-2], -self.slope_clip_w, self.slope_clip_w)
                    self.slope_valid[:] = True
            self._sb_buf.clear()

        d_n = occ - self.prev_occ
        t = len(self.q_hist)
        ks = np.arange(w + 1, dtype=np.float64)

        if q_raw is not None and qh is not None and q_nbr is not None:
            self.q_hist.append(q_raw.copy())
            self.qh_hist.append(qh.copy())
            self.qnbr_hist.append(q_nbr.copy())
            self.tout_hist.append(float(tout))
            self.dn_hist.append(int(d_n))
            self.em_hist.append(np.zeros(self.n_zones, dtype=np.float64))
            self.vm_hist.append(np.zeros(self.n_zones, dtype=np.float64))
            self.mode_hist.append(True)

            if t >= 1 and d_n == 0 and self.mode_hist[t - 1] and abs(self.tout_hist[t] - self.tout_hist[t - 1]) < 0.25:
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
                if t >= 2 and self.mode_hist[t - 2] and self.dn_hist[t - 1] == 0 and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25:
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
                if t >= 3 and self.mode_hist[t - 3] and self.dn_hist[t - 1] == 0 and self.dn_hist[t - 2] == 0 and abs(self.tout_hist[t - 1] - self.tout_hist[t - 3]) < 0.30:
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
            prev_e = self.p_state @ ks
            self.p_state.fill(0.0); self.p_state[:, w] = 1.0
            self.p_vac.fill(0.0); self.exp_n.fill(float(w))
            if len(self.em_hist) > t:
                self.em_hist[t] = float(w) - prev_e
                self.vm_hist[t].fill(0.0)
            if d_n != 0 and len(self.events) < 200:
                self.events.append(dict(
                    idx=t, d_n=d_n, occ=max_occ, p_before=self.p_state.copy(),
                    lik_j=np.ones((self.n_zones, 1)), c_pre=None, pre_kind=0, refined=True,
                ))
            self.prev_occ = max_occ
            self.prev_mode = True
            return

        if d_n != 0 and len(self.q_hist) > t:
            lik_j, c_pre, pk, diag = self._compute_detrend_lik(t, d_n, False, None, None)
            p_before = self.p_state.copy()
            self.p_state, em_t, vm_t = exact_joint_transition_em(
                self.p_state, w, d_n, occ, lik_j, self.use_survival
            )
            self.em_hist[t] = em_t
            self.vm_hist[t] = vm_t
            self.last_event_diag = diag
            if len(self.events) < 200:
                self.events.append(dict(
                    idx=t, d_n=d_n, occ=occ, p_before=p_before,
                    lik_j=lik_j, c_pre=c_pre, pre_kind=pk, refined=False,
                ))
            if self.fresh_slope and t >= 1 and self.mode_hist[t - 1] and abs(self.tout_hist[t] - self.tout_hist[t - 1]) < 0.25:
                d1_clean = (self.q_hist[t] - self.q_hist[t - 1]) - OCC_HEAT_W * em_t
                dqh = np.abs(self.qh_hist[t] - self.qh_hist[t - 1])
                dqn = np.abs(self.qnbr_hist[t] - self.qnbr_hist[t - 1])
                ok_m = (vm_t < 0.03) & (dqh < 1000.0) & (dqn < 150.0) & (~self.last_latched_mask)
                if np.any(ok_m):
                    self.slope_ema = np.where(ok_m, np.where(self.slope_valid, 0.55 * self.slope_ema + 0.45 * d1_clean, d1_clean), self.slope_ema)
                    self.slope_valid |= ok_m
            # Retroactively refine consecutive prior event `events[-2]` using deconvolved `s_post` (`em_hist[t]`!),
            # then re-evaluate `events[-1]` using updated `em_hist[t-1]`!
            if self.consec_post and len(self.events) >= 2:
                ev_p, ev_c = self.events[-2], self.events[-1]
                if (not ev_p["refined"]) and ev_c["idx"] == ev_p["idx"] + 1 and ev_c["idx"] == t and ev_p["occ"] < max_occ:
                    lik_p, _, _, _ = self._compute_detrend_lik(ev_p["idx"], ev_p["d_n"], True, ev_p["c_pre"], ev_p["pre_kind"])
                    ev_p["lik_j"] = lik_p
                    ev_p["refined"] = True
                    p_mid, em_p, vm_p = exact_joint_transition_em(ev_p["p_before"], w, ev_p["d_n"], ev_p["occ"], lik_p, self.use_survival)
                    self.em_hist[ev_p["idx"]] = em_p
                    self.vm_hist[ev_p["idx"]] = vm_p
                    ev_c["p_before"] = p_mid
                    lik_c2, cp2, pk2, diag2 = self._compute_detrend_lik(t, ev_c["d_n"], False, None, None)
                    ev_c["lik_j"] = lik_c2; ev_c["c_pre"] = cp2; ev_c["pre_kind"] = pk2
                    self.last_event_diag = diag2
                    self.p_state, em_c2, vm_c2 = exact_joint_transition_em(p_mid, w, ev_c["d_n"], ev_c["occ"], lik_c2, self.use_survival)
                    self.em_hist[t] = em_c2
                    self.vm_hist[t] = vm_c2
        elif d_n == 0 and self.events and len(self.q_hist) > t:
            ev = self.events[-1]
            if (not ev["refined"]) and ev["occ"] < max_occ and t == ev["idx"] + 1:
                lik_new, _, _, diag = self._compute_detrend_lik(ev["idx"], ev["d_n"], True, ev["c_pre"], ev["pre_kind"])
                ev["lik_j"] = lik_new
                ev["refined"] = True
                self.last_event_diag = diag
                self.p_state, em_r, vm_r = exact_joint_transition_em(ev["p_before"], w, ev["d_n"], ev["occ"], lik_new, self.use_survival)
                self.em_hist[ev["idx"]] = em_r
                self.vm_hist[ev["idx"]] = vm_r

        self.p_vac = self.p_state[:, 0].copy()
        self.exp_n = self.p_state @ ks
        self.prev_occ = occ
        self.prev_mode = True


def _install_v15_components(pol: Any) -> None:
    pol.v13_adm = RichAdmittanceCalibrator(
        pol.n_zones,
        pol.v9_pde.c_air_rate,
        pol.v9_geom.edge_u,
        pol.v9_geom.edge_v,
        pol.v9_geom.edge_door_cvs,
        pol.v9_geom.edge_wall_cvs,
        use_wall=pol.V13_USE_WALL,
        use_lag=pol.V13_USE_LAG,
        max_samples=720,
        d2_tout_max=0.25,
    )
    door_dens = float(np.sum(pol.v9_geom.edge_door_cvs)) / max(1.0, float(pol.n_zones))
    if pol._v9_large_dense:
        pol._v9_bonf_scale = min(0.45, 38.0 / float(pol.n_zones))
        pol.v9_hmm = EMDeconvBayesHMM(
            pol.n_zones, pol.v9_geom.ext_cvs, nu=3.5,
            hvac_rel_sig=0.010 * 1.45, hvac_d2_sig=0.012 * 1.60,
            nbr_rel_sig=0.052 * 2.05, nbr_d2_sig=0.062 * 2.25,
            tout_sig_coef=pol.V9_TOUT_SIG_COEF * 1.30,
            sig_floor=0.082,
            use_detrend=True, use_sym=True, use_rls=False,
            exact_dn1=True, bounce_reject=True, d2_out_coef=0.14,
            use_survival=pol.V14_USE_SURVIVAL,
            seed_standby=pol.V14_SEED_STANDBY,
            fresh_slope=True, consec_post=True,
            mad_cap=pol.V14_MAD_CAP * 1.3,
            hvac_hi_rel_sig=pol.V14_HVAC_HI_REL * 1.4,
            hvac_knee_w=pol.V14_HVAC_KNEE_W,
            hvac_hi_d2_sig=pol.V15_HVAC_HI_D2 * 1.4,
            hvac_d2_knee_w=pol.V15_HVAC_D2_KNEE,
            varm_sig_scale=pol.V15_VARM_SCALE * 1.1,
            em_replay_passes=pol.V15_EM_PASSES,
            use_em_deconv=pol.V15_USE_EM_DECONV,
        )
    else:
        nbr_mult = 1.32 if door_dens > 1.55 else 1.0
        size_mult = math.sqrt(max(1.0, pol.n_zones / 50.0))
        pol.v9_hmm = EMDeconvBayesHMM(
            pol.n_zones, pol.v9_geom.ext_cvs, nu=pol.V9_HMM_NU,
            hvac_rel_sig=pol.V9_HVAC_REL_SIG * (1.15 if pol.n_zones >= 65 else 1.0),
            hvac_d2_sig=pol.V9_HVAC_D2_SIG * (1.15 if pol.n_zones >= 65 else 1.0),
            nbr_rel_sig=pol.V9_NBR_REL_SIG * nbr_mult,
            nbr_d2_sig=pol.V9_NBR_D2_SIG * nbr_mult,
            tout_sig_coef=pol.V9_TOUT_SIG_COEF,
            sig_floor=pol.V9_HMM_SIG_FLOOR * min(1.25, size_mult),
            use_detrend=True, use_sym=True, use_rls=False,
            exact_dn1=True, bounce_reject=True, d2_out_coef=pol.V9_D2_OUT_COEF,
            use_survival=pol.V14_USE_SURVIVAL,
            seed_standby=pol.V14_SEED_STANDBY,
            fresh_slope=True, consec_post=True,
            mad_cap=pol.V14_MAD_CAP,
            hvac_hi_rel_sig=pol.V14_HVAC_HI_REL,
            hvac_knee_w=pol.V14_HVAC_KNEE_W,
            hvac_hi_d2_sig=pol.V15_HVAC_HI_D2,
            hvac_d2_knee_w=pol.V15_HVAC_D2_KNEE,
            varm_sig_scale=pol.V15_VARM_SCALE,
            em_replay_passes=pol.V15_EM_PASSES,
            use_em_deconv=pol.V15_USE_EM_DECONV,
        )


class V9v15EMSafePolicy(V9v14ExactBayesPolicy):
    """V15 EM-Deconvolved Consecutive-Slope Exact-DP Bayes HMM + Rich AdmTwin (conservative V9 latch!)."""

    name = "V9_v15_EMSafe"
    V13_FREEZE_PDE_AFTER_STEP = 260
    V15_EM_PASSES: int = 2
    V15_HVAC_HI_D2: float = 0.016
    V15_HVAC_D2_KNEE: float = 400.0
    V15_VARM_SCALE: float = 1.15
    V15_USE_EM_DECONV: bool = True

    def reset(self):
        super().reset()
        _install_v15_components(self)


class V9v15EMStackPolicy(V9v14ExactStackPolicy):
    """Full V15 Champion Stack: EM-Deconvolved Exact-DP Bayes HMM + Rich AdmTwin
    + Cool215 (`215 Pa / 10.5h` + FlowCap20) + strict `hp_day >= 48` deep-prestart skip + `30h >2kW` reheat gate!"""

    name = "V9_v15_EMStack"
    V13_FREEZE_PDE_AFTER_STEP = 260
    V15_EM_PASSES: int = 2
    V15_HVAC_HI_D2: float = 0.016
    V15_HVAC_D2_KNEE: float = 400.0
    V15_VARM_SCALE: float = 1.15
    V15_USE_EM_DECONV: bool = True

    def reset(self):
        super().reset()
        _install_v15_components(self)


class V9v15EMPlusPolicy(V9v15EMStackPolicy):
    """V15 Stack + ultra-safe gentle soft setback (`0.9 K` on `pv in [0.93, 0.984)`) + crisp `AHU_PULSE = 0.955`."""

    name = "V9_v15_EMPlus"
    V9_HMM_SIG_FLOOR = 0.038
    V9_PVAC_GENTLE = 0.984
    V9_PVAC_MED = 0.993
    V9_PVAC_DEEP = 0.9985
    V9_RISK_GENTLE_MAX = 0.00105
    V9_RISK_MED_MAX = 0.00038
    V9_RISK_DEEP_MAX = 0.00012
    V9_FAST_CONFIRM_PVAC = 0.9970
    V9_UNLATCH_PVAC = 0.976
    V9_AHU_EMPTY_PROD = 0.984
    V13_PVAC_SOFT = 0.930
    V13_RISK_SOFT_MAX = 0.0020
    V13_SB_SOFT_K = 0.90
    V13_AHU_PULSE_PROD = 0.952
    V13_AHU_PULSE_FLOOR_K = 2.0


class V9v15Dual06Policy(V9v15EMSafePolicy):
    """V15 EMSafe + Dual-Control Quiet `06:00` Window (15-min pre-arrival steady soak `05:45-05:55`
    so VAV dampers are cruising near steady-state instead of slamming `-4,300 W` at `06:00`!)."""

    name = "V9_v15_Dual06"
    V15_SOAK_MIN_H: float = 0.25  # arrive at comfort band 15 min (3 steps) early to stabilize before 06:00

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        if not soon:
            return low, high
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        if 0.0 < rem_h <= self.V15_SOAK_MIN_H:
            # Already in active heating/cooling prestart: hold exact comfort band edge for the final 3 steps
            # so `05:50 -> 05:55 -> 06:00` cruises smoothly without a `-4,300 W` valve slam!
            heat_act = low > s_min + 1.0
            cool_act = high < s_max - 1.0
            if np.any(heat_act):
                low = np.where(heat_act, np.maximum(low, lo0 + 0.02), low)
            if np.any(cool_act):
                high = np.where(cool_act, np.minimum(high, hi0 - 0.02), high)
        elif self.V15_SOAK_MIN_H < rem_h <= 0.75:
            # Smoothly advance ramp by 15 min so `05:45` itself doesn't jump either!
            rem_adj = max(1.0 / 12.0, rem_h - self.V15_SOAK_MIN_H)
            frac = min(1.0, (rem_h - rem_adj) / rem_h)
            heat_act = low > s_min + 1.0
            cool_act = high < s_max - 1.0
            if np.any(heat_act):
                low = np.where(heat_act, low + frac * np.maximum(lo0 - low, 0.0), low)
            if np.any(cool_act):
                high = np.where(cool_act, high - frac * np.maximum(high - hi0, 0.0), high)
        return low, high


class V9v15BayesAHUPolicy(V9v15EMStackPolicy):
    """V15 EMStack + Exact Causal Bayes-Optimal Bounded-Drift Whole-AHU Shutoff!

    Compares exact expected comfort regret on ONLY the 1-2 unconfirmed zones (`pv < 0.996`) of a
    nearly-empty AHU against the AHU's **100% permanent** idle ventilation + blower loss (fresh OA
    reheat/cooling + fan power have ZERO next-morning slab payback!). Only shuts off when
    `E[comfort_loss] <= V15_BAYES_ROI * perm_idle_loss` (`>= 3.3:1` expected net profit!).
    """

    name = "V9_v15_BayesAHU"
    V15_BAYES_AHU_PROD: float = 0.65
    V15_BAYES_AHU_MAX_EN: float = 0.42
    V15_BAYES_AHU_MAX_UNCONF: int = 2
    V15_BAYES_ROI: float = 0.30          # require >= 3.3x permanent loss over expected comfort cost
    V15_BAYES_MAX_DEV_K: float = 1.40    # hard safety cap on unconfirmed zone drift (K)
    V15_BAYES_MAX_DEV_HI_K: float = 2.40 # cap when prod >= 0.94

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        # Call V9 base directly through super() (keeps exact latched zones + strict empty AHUs)
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if not (self.V9_ENABLE_PDE_HMM and mode and not self._standby_all_off):
            return low, high
        if self._v9_large_dense:
            return low, high
        hour = float(self.step_meta["hour"])
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, self.v9_hmm.w_slots)
        max_occ = w * self.n_zones
        if not (13.08 <= hour < self.end_hour - 0.08 and 0 < cur_occ < max_occ):
            return low, high
        cur_t = self.previous_observed
        if cur_t is None:
            return low, high

        pv = self._v9_p_vac_now
        en = self._v9_exp_n_now
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        n_ahu = max(1, int(self.num_ahus))
        # Exact reward normalization constants (`config.gin`: 80 kW/AHU elec, 205 kW/AHU gas, 0.4 total weight)
        elec_per_w = 0.40 / (80_000.0 * n_ahu)
        gas_per_w = 0.40 / (205_000.0 * n_ahu)

        # Conservative estimate of minimum idle flow (`min_damper = 0.1` at `200 Pa`)
        max_fl = self._v9_ap_q[-1]["max_flow"] if self._v9_ap_q else None
        p_ratio_min = math.sqrt(200.0 / float(self.DESIGN_PRESSURE))
        oa_frac = 1.0 - float(self.MAX_RECIRCULATION)  # 0.30 fresh outdoor air floor

        for ai, grp in enumerate(self.groups):
            if not grp.size or self._v9_ahu_off[ai]:
                continue
            prod_g = float(np.prod(pv[grp]))
            en_g = float(np.sum(en[grp]))
            if prod_g < self.V15_BAYES_AHU_PROD or en_g > self.V15_BAYES_AHU_MAX_EN:
                continue
            unconf = grp[pv[grp] < 0.996]
            if unconf.size > self.V15_BAYES_AHU_MAX_UNCONF:
                continue
            if unconf.size == 0:
                self._v9_ahu_off[ai] = True
                self._v9_vac_a_steps += 1
                self._v13_ahu_pulse_steps += 1
                continue

            tu = cur_t[unconf]
            # Deviation outside comfort band on ONLY unconfirmed zones (`0` if inside comfort!)
            dev_u = np.maximum(np.maximum(lo0 - tu, tu - hi0), 0.0)
            dev_cap = self.V15_BAYES_MAX_DEV_HI_K if prod_g >= 0.94 else self.V15_BAYES_MAX_DEV_K
            # Arctic structural protection on ALL zones of group (don't freeze building before tomorrow!)
            if out_now < self.V9_ARCTIC_FLOOR_OUT_K and float(np.min(cur_t[grp])) < self.V9_ARCTIC_FLOOR_K:
                continue
            if float(np.max(dev_u)) >= dev_cap:
                continue

            # 100% permanent idle AHU loss per step: minimum fan power + minimum OA tempering (zero mass payback!)
            if max_fl is not None:
                f_idle = float(np.sum(max_fl[grp])) * float(self.MIN_DAMPER) * p_ratio_min
            else:
                f_idle = 0.12 * float(grp.size) * p_ratio_min
            f_idle = min(f_idle, float(self.MAX_AHU_FLOW_M3S))
            t_ret = float(np.mean(cur_t[grp]))
            p_fan_w = f_idle * 200.0 / 0.60
            q_oa_w = f_idle * oa_frac * 1207.2 * abs(t_ret - out_now)
            if out_now < lo0 - 0.5:
                perm_loss = p_fan_w * elec_per_w + (q_oa_w / 0.85) * gas_per_w
            elif out_now > hi0 + 0.5:
                perm_loss = (p_fan_w + q_oa_w / 3.5) * elec_per_w
            else:
                perm_loss = p_fan_w * elec_per_w

            # Expected comfort loss per step (incl. +0.12 K 1-step forward drift margin; dev_ref = 5.0 K)
            dev_fwd = dev_u + 0.12
            regret_u = 0.12 * (en[unconf] / float(cur_occ)) * dev_fwd
            c_exp = float(np.sum(regret_u))

            # Slightly stricter ROI if >2h left to closing (avoid repeated pulse cycling)
            rem_close = max(0.0, float(self.end_hour) - hour)
            roi_use = self.V15_BAYES_ROI * (0.80 if rem_close > 2.5 else 1.0)
            if c_exp <= roi_use * perm_loss:
                self._v9_ahu_off[ai] = True
                self._v9_vac_a_steps += 1
                self._v13_ahu_pulse_steps += 1
        return low, high


class V9v15DualBayesPolicy(V9v15BayesAHUPolicy):
    """Combined V15 Dual06 + BayesAHU + EMStack!"""

    name = "V9_v15_DualBayes"
    V15_SOAK_MIN_H: float = 0.25

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        if not soon:
            return low, high
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        if 0.0 < rem_h <= self.V15_SOAK_MIN_H:
            heat_act = low > s_min + 1.0
            cool_act = high < s_max - 1.0
            if np.any(heat_act):
                low = np.where(heat_act, np.maximum(low, lo0 + 0.02), low)
            if np.any(cool_act):
                high = np.where(cool_act, np.minimum(high, hi0 - 0.02), high)
        elif self.V15_SOAK_MIN_H < rem_h <= 0.75:
            rem_adj = max(1.0 / 12.0, rem_h - self.V15_SOAK_MIN_H)
            frac = min(1.0, (rem_h - rem_adj) / rem_h)
            heat_act = low > s_min + 1.0
            cool_act = high < s_max - 1.0
            if np.any(heat_act):
                low = np.where(heat_act, low + frac * np.maximum(lo0 - low, 0.0), low)
            if np.any(cool_act):
                high = np.where(cool_act, high - frac * np.maximum(high - hi0, 0.0), high)
        return low, high


V15_VARIANTS: dict[str, type] = {
    "V9_v15_EMSafe": V9v15EMSafePolicy,
    "V9_v15_EMStack": V9v15EMStackPolicy,
    "V9_v15_EMPlus": V9v15EMPlusPolicy,
    "V9_v15_Dual06": V9v15Dual06Policy,
    "V9_v15_BayesAHU": V9v15BayesAHUPolicy,
    "V9_v15_DualBayes": V9v15DualBayesPolicy,
}
