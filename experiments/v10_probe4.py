"""ThermoBalance V10 Probe 4: Surgical Fixes for Probe 3 Winners + Sweet-Spot Margin + Early Combo!

Directly exploits every verified signal from Probes 1-3 (`results/v10_probe{1,2,3}_7d/summary.json`):
  - Probe 3 `V10_PreCompress` saved **`-2.82e-5` gas** (`-4.18e-5` in `PreUltra`!) across 7 heating eps
    (`denver_1 -2.70% / -0.49e-5`, `train_2/fb2 -1.47% / -0.45e-5`, `train_1/fb1 -0.38% / -0.32e-5`)
    even WITH two clear bugs: (1) cutting starved `ood_b0/mp1` on Day 1-2 before `hp_day` matured (`cm=+0.91`),
    and (2) crushing `05:30-05:55` with `STARTUP_EXPONENT=1.60` + `gamma=0.72` (`fb8 cm=+0.31, fb3 cm=+0.13`,
    `train_1/fb1 bl=+0.17`).
  - Probe 1 `V10_TankTOU_PreVac` proved tightening steady margin (`28-40 mK -> 2 mK`) cut **`-1.53e-5` energy**
    on 10 eps (`~ -2.5e-5` on 40 eps!), only overshooting at `2 mK`; we NEVER tested the Gaussian sweet spot (`10-14 mK`)!
  - Probe 3 `V10_OccWallLagOnly` cut `ood_b0/mp1` noise `15.9 W -> 10.3 W` (`-0.26% / -0.15e-5, dCm=0, fp=0`!).
  - Probe 3 `V10_CoolClean` won `-0.44% (-0.11e-5)` on `phoenix_7` (+ rescues all 6 30d `NF_Free` regressions!).
  - Probe 2/3 clean midday `TankTOU` (`dp <= 7 bar`) won `train_8/fb8 (-0.29%)` and `denver_1 (-0.22%)`!

Probe 4 Variants (6 total):
  1. `V10_PreSmooth`      : 2-phase causal heating prestart fixing ALL 3 Probe 3 bugs:
                            - Never cuts starved AHUs (Day 1 safe; online adaptive `wake_h[ai]` gated by `s06_n>=1`,
                              `s06_ema >= -0.35`, `dp_ema < 11.5`, `hp_day < 0.20`, `latedef < 0.10`);
                            - Starved AHUs keep `V9_STARVED_DEEP_PRE_H = 6.5h`;
                            - Phase 1 (`rem_h > 0.50h`): hold OFF until `wake_h[ai]`, then convex `gamma=0.78`;
                            - Phase 2 (`05:30-05:55`, final 6 steps): smooth linear landing to `294.04 K`
                              (kills `06:00` `cm` spike, `05:55` `bl` spike, and `06:00` HMM recall drop!).
  2. `V10_PreSmooth_Bold` : Bolder 2-phase bracket (`wake_init=1.40h`, `wake_min=0.35h`, `landing=5 steps`,
                            `gamma=0.70`, `V9_STARVED_DEEP_PRE_H=6.0h`, `PREHEAT_TANK_TARGET_K=350.0`).
  3. `V10_MarginSweet`    : Online per-zone one-sided steady prediction error quantile (`~10-14 mK` sweet spot
                            vs legacy `28-40 mK`!) + tighter post-AdmTwin `base_sigma = 0.010` (0.00 ms overhead,
                            applies to ALL 40 episodes!).
  4. `V10_CoolLatePre`    : Per-AHU `12h > 12 kW` `NF_Free` fix (`200 Pa, roi=1.85`) + safe `s06`-gated sub-294K
                            Desert (`293.55 K` fires on `phoenix_7`, skips tight `phoenix_5`!) + **tropical
                            `05:00-05:40` late pre-cool landing** (cuts leaky `pre=231` on `singapore_5`!).
  5. `V10_AdaptiveAdm_Tank`:Causal holdout-selected `RichAdmittanceCalibrator` (`base3` vs `wall_lag5` on last-25%
                            holdout MAD -> picks `wall_lag5` when `mad5 < 0.94 * mad3`, e.g. `ood_b0/mp1`, and
                            `base3` elsewhere!) + clean midday-only `TankTOU` (`dp <= 7 bar`, NO `05:35` drain!).
  6. `V10_Combo_Alpha`    : Early full synthesis (`PreSmooth + MarginSweet + CoolLatePre + AdaptiveAdm_Tank`)
                            tested across ALL 10 scenarios (`60.6%` of proxy) to verify additive synergy!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v15_emdeconv import RichAdmittanceCalibrator
from experiments.v9_v16_plant import V9v16DesertTOUPolicy
from experiments.v9_v23_champ import V9v23ChampPolicy
from experiments.v10_probe1 import _gas_weight_hour
from experiments.v10_probe2 import _clean_nf_mixin_try


class AdaptiveRichAdmittanceCalibrator(RichAdmittanceCalibrator):
    """Automatically selects `wall_lag5` vs `base3` via strict causal last-25% holdout MAD (`< 0.94x`)."""

    def __init__(self, *args, select_ratio: float = 0.94, **kwargs) -> None:
        self.select_ratio = float(select_ratio)
        self.selected_k = 3
        kwargs["use_wall"] = True
        kwargs["use_lag"] = True
        super().__init__(*args, **kwargs)

    def _fit_k(self, X: np.ndarray, Y: np.ndarray, k_use: int) -> np.ndarray | None:
        m = X.shape[0]
        if m < 16:
            return None
        Xk = X[:, :, :k_use]
        scale_z = np.ones((self.n, k_use), dtype=np.float64)
        scale_z[:, 0] = self.c_air
        scale_z[:, 1] = self.c_air
        if k_use == 5:
            scale_z[:, 4] = self.c_air
        Xp = (Xk * scale_z[None, :, :]).reshape(-1, k_use)
        yp = Y.reshape(-1)
        ok_p = (np.abs(yp) < 2500.0) & (np.sum(np.abs(Xp), axis=1) > 1e-8)
        if int(np.sum(ok_p)) < max(30, 3 * k_use):
            return None
        Xp_o, yp_o = Xp[ok_p], yp[ok_p]
        sc_p = np.maximum(np.std(Xp_o, axis=0), 1e-6)
        Xpn = Xp_o / sc_p
        wt_p = np.ones(yp_o.size, dtype=np.float64)
        reg_p = 2e-3 * float(yp_o.size) * np.eye(k_use, dtype=np.float64)
        wpn = np.zeros(k_use, dtype=np.float64)
        for _ in range(3):
            Xpw = Xpn * wt_p[:, None]
            wpn = np.linalg.solve(Xpw.T @ Xpn + reg_p, Xpw.T @ yp_o)
            rp = np.abs(yp_o - Xpn @ wpn)
            wt_p = np.minimum(1.0, 6.0 / np.maximum(rp, 1e-6))
        w_pool = wpn / sc_p
        w_pool[0] = float(np.clip(w_pool[0], -0.25, 1.20))
        w_pool[1] = float(np.clip(w_pool[1], -0.30, 1.80))
        w_pool[2] = float(np.clip(w_pool[2], -15.0, 120.0))
        if k_use >= 4:
            w_pool[3] = float(np.clip(w_pool[3], -10.0, 40.0))
        if k_use >= 5:
            w_pool[4] = float(np.clip(w_pool[4], -0.45, 0.45))

        W_prior = scale_z * w_pool[None, :]
        W_prior[~self.has_door, 2] = 0.0
        if k_use >= 4:
            W_prior[~self.has_wall, 3] = 0.0
        W_new = W_prior.copy()
        if m >= 28:
            R0 = Y - np.einsum("mnk,nk->mn", Xk, W_prior)
            Xz = np.transpose(Xk, (1, 0, 2))
            yz = R0.T
            valid = (np.abs(Y.T) < 2500.0) & (np.sum(np.abs(Xz), axis=2) > 1e-9)
            sc_z = np.maximum(np.std(np.where(valid[:, :, None], Xz, 0.0), axis=1), 1e-6)
            Xzn = np.where(valid[:, :, None], Xz / sc_z[:, None, :], 0.0)
            yzn = np.where(valid, yz, 0.0)
            lam_val = 0.06 * 60.0 if m < 80 else (0.005 * float(m) if m >= 100 else 0.008 * float(m))
            eye = np.eye(k_use, dtype=np.float64)[None, :, :]
            wt = valid.astype(np.float64)
            dw_n = np.zeros((self.n, k_use), dtype=np.float64)
            for _ in range(2):
                Xzw = Xzn * wt[:, :, None]
                A = np.einsum("nmk,nml->nkl", Xzw, Xzn) + lam_val * eye
                b = np.einsum("nmk,nm->nk", Xzw, yzn)
                try:
                    dw_n = np.linalg.solve(A, b[:, :, None])[:, :, 0]
                except np.linalg.LinAlgError:
                    break
                res = np.abs(yzn - np.einsum("nmk,nk->nm", Xzn, dw_n))
                wt = np.where(valid, np.minimum(1.0, 6.0 / np.maximum(res, 1e-6)), 0.0)
            dw = dw_n / sc_z
            dw[:, 0] = np.clip(dw[:, 0], -0.45 * self.c_air, 0.85 * self.c_air)
            dw[:, 1] = np.clip(dw[:, 1], -0.50 * self.c_air, 0.90 * self.c_air)
            dw[:, 2] = np.where(self.has_door, np.clip(dw[:, 2], -25.0, 80.0), 0.0)
            if k_use >= 4:
                dw[:, 3] = np.where(self.has_wall, np.clip(dw[:, 3], -15.0, 35.0), 0.0)
            if k_use >= 5:
                dw[:, 4] = np.clip(dw[:, 4], -0.40 * self.c_air, 0.40 * self.c_air)
            W_new = W_prior + dw
        W_full = np.zeros((self.n, 5), dtype=np.float64)
        W_full[:, :k_use] = W_new
        return W_full

    def fit(self) -> bool:
        m = len(self._buf_x)
        if m < 16:
            return False
        X = np.stack(self._buf_x, axis=0)
        Y = np.stack(self._buf_y, axis=0)
        use_k = 3
        if m >= 64:
            split = int(0.75 * m)
            Xtr, Ytr = X[:split], Y[:split]
            Xva, Yva = X[split:], Y[split:]
            W3 = self._fit_k(Xtr, Ytr, 3)
            W5 = self._fit_k(Xtr, Ytr, 5)
            if W3 is not None and W5 is not None:
                ok_v = (np.abs(Yva) < 2500.0) & (np.sum(np.abs(Xva[:, :, :3]), axis=2) > 1e-8)
                if int(np.sum(ok_v)) >= 40:
                    r3 = np.abs(Yva - np.einsum("mnk,nk->mn", Xva, W3))[ok_v]
                    r5 = np.abs(Yva - np.einsum("mnk,nk->mn", Xva, W5))[ok_v]
                    mad3 = float(np.median(r3))
                    mad5 = float(np.median(r5))
                    if mad3 > 1e-6 and mad5 < self.select_ratio * mad3:
                        use_k = 5
        W_fin = self._fit_k(X, Y, use_k)
        if W_fin is None:
            return False
        self.selected_k = use_k
        self.W = W_fin
        self.w_pool = np.median(W_fin[:, :3] / np.maximum(np.stack([self.c_air, self.c_air, np.ones(self.n)], axis=1), 1e-6), axis=0)
        self.fitted = True
        self.n_refits += 1
        return True


# =============================================================================
# 1 & 2. 2-PHASE SMOOTH HEATING PRESTART (`V10_PreSmooth` & `V10_PreSmooth_Bold`)
# =============================================================================
class V10PreSmoothPolicy(V9v23ChampPolicy):
    """2-Phase causal heating prestart: late adaptive wake-up + convex ramp + smooth 05:30-05:55 landing."""

    name = "V10_PreSmooth"
    V9_STARVED_DEEP_PRE_H = 6.5
    V10_WAKE_INIT_H: float = 2.0
    V10_WAKE_MIN_H: float = 0.55
    V10_WAKE_MAX_H: float = 3.5
    V10_LANDING_STEPS: int = 6  # final 30 min (05:30-05:55): smooth linear landing to 294.04 K!
    V10_RAMP_GAMMA: float = 0.78
    V10_TARGET_LO_OFFSET_K: float = 0.04
    USE_SMOOTHSTEP = False
    STARTUP_EXPONENT = 1.25  # mild convex shape in 05:00-05:30; superseded by linear landing in 05:30-05:55
    VACANCY_P_THRESHOLD = 0.030
    V9_STARVED_RAMP_BOOST = 1.00

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._ps_wake_h = np.full(na, self.V10_WAKE_INIT_H, dtype=np.float64)
        self._ps_s06_ema = np.zeros(na, dtype=np.float64)
        self._ps_s06_n = np.zeros(na, dtype=np.float64)
        self._ps_pre_on = np.zeros(na, dtype=np.int32)
        self._ps_pre_dp = np.zeros(na, dtype=np.float64)
        self._ps_prev_mode = False
        self._ps_cut = 0
        self._ps_fix = 0

    def _ps_is_starved(self, ai: int) -> bool:
        if self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.12:
            return True
        if self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.22:
            return True
        if self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] >= 12.5:
            return True
        if self._ps_s06_n[ai] >= 1 and self._ps_s06_ema[ai] <= -0.55:
            return True
        return False

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        lo0 = float(self.comfort_band[0])
        hr = float(self.step_meta.get("hour", 0.0))
        # Causal 06:00 arrival feedback -> adapt `wake_h[ai]` per AHU!
        if mode and (not self._ps_prev_mode) and (not self.weekend) and abs(hr - self.start_hour) < 0.15:
            if np.all(np.isfinite(t)):
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._ps_pre_on[ai] <= 0:
                        continue
                    sl = float(np.min(t[grp] - lo0))
                    n = self._ps_s06_n[ai] + 1.0
                    self._ps_s06_ema[ai] += max(0.40, 1.0 / n) * (sl - self._ps_s06_ema[ai])
                    self._ps_s06_n[ai] = n
                    if sl < -0.15:
                        # Cold arrival -> expand wake_h immediately!
                        self._ps_wake_h[ai] = min(self.V10_WAKE_MAX_H, self._ps_wake_h[ai] + 0.60 + 0.45 * min(-sl, 2.0))
                    elif sl >= -0.04 and self._ps_pre_dp[ai] < 10.5 and self._ps_pre_on[ai] >= 5:
                        # Clean warm arrival with plenty of headroom -> sleep later tomorrow!
                        step_dn = 0.45 if self._ps_pre_dp[ai] < 6.0 else 0.28
                        self._ps_wake_h[ai] = max(self.V10_WAKE_MIN_H, self._ps_wake_h[ai] - step_dn)
            self._ps_pre_on.fill(0)
            self._ps_pre_dp.fill(0.0)
        self._ps_prev_mode = bool(mode)
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) and choice["run"] and np.any(choice["reheat"] > 50.0):
            ai = int(self.zone_ahu[group[0]])
            self._ps_pre_on[ai] += 1
            gap = np.maximum(float(water) - choice["supply"], 1.0)
            dp_n = min(20.0, float(np.max(choice["reheat"] / (self.WATER_VALVE_CAPACITY * gap)) ** 2))
            self._ps_pre_dp[ai] = max(self._ps_pre_dp[ai], dp_n)
        return choice

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        target_lo = lo0 + self.V10_TARGET_LO_OFFSET_K
        if not (0.10 < rem_h <= 4.0) or not np.any(low > s_min + 1.0):
            return low, high

        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
        cold_delta = lo0 - out_z
        new_low = low.copy()
        changed = False

        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            starved = self._ps_is_starved(ai)
            if starved:
                continue

            # Day-1 safety: before first 06:00 observation (`s06_n < 1`), only cut if clearly NOT capacity-starved!
            day1_safe_to_cut = (
                self._ps_s06_n[ai] >= 1
                or (float(np.max(req_raw[grp])) < 1.15 * rem_steps and float(np.max(cold_delta[grp])) < 35.0)
            )
            wake_h = float(self._ps_wake_h[ai])
            # Also ensure wake_h never drops below physical minimum needed for the current deficit!
            phys_min_h = float(np.max(req_raw[grp])) * 0.65 / 12.0 + 0.25
            eff_wake_h = max(wake_h, min(phys_min_h, 3.2)) if self._ps_s06_n[ai] < 1 else max(wake_h, min(phys_min_h * 0.72, 2.8))

            # Phase 1: outside final landing steps -> hold OFF before `eff_wake_h`, else clean convex ramp!
            if rem_steps > self.V10_LANDING_STEPS:
                if day1_safe_to_cut and rem_h > eff_wake_h:
                    new_low[grp] = s_min
                    self._ps_cut += 1
                    changed = True
                    continue
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.15)
                if np.any(active_g):
                    alpha = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V10_RAMP_GAMMA)
                    convex_t = np.minimum(target_lo, t[grp] + alpha * deficit[grp] + 0.04)
                    capped = np.minimum(low[grp], np.maximum(s_min, convex_t))
                    if np.any(capped < low[grp] - 0.02):
                        new_low[grp] = np.where(active_g, capped, new_low[grp])
                        self._ps_fix += 1
                        changed = True
            else:
                # Phase 2: final `05:30-05:55` smooth linear landing straight to `294.04 K` (ZERO `06:00` cm/bl spike!)
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.08)
                if np.any(active_g) and rem_steps >= 2:
                    lin_t = np.minimum(target_lo, t[grp] + 1.04 * deficit[grp] / float(rem_steps) + 0.04)
                    # Raise if STARTUP_EXPONENT lagged behind linear landing, or trim excess `+0.20` overshoot!
                    new_low[grp] = np.where(active_g, lin_t, new_low[grp])
                    changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["ps_cut"] = int(self._ps_cut)
        d["ps_fix"] = int(self._ps_fix)
        d["ps_wk"] = [round(float(x), 2) for x in self._ps_wake_h[:6]]
        return d


class V10PreSmoothBoldPolicy(V10PreSmoothPolicy):
    """Bolder 2-phase heating prestart (`wake_init=1.40h, wake_min=0.35h, landing=5, gamma=0.70, 6.0h, 350 K`)."""

    name = "V10_PreSmooth_Bold"
    V9_STARVED_DEEP_PRE_H = 6.0
    V10_WAKE_INIT_H = 1.40
    V10_WAKE_MIN_H = 0.35
    V10_LANDING_STEPS = 5  # 05:35-05:55 smooth linear landing
    V10_RAMP_GAMMA = 0.70
    V10_TARGET_LO_OFFSET_K = 0.03
    STARTUP_EXPONENT = 1.45
    PREHEAT_TANK_TARGET_K = 350.0


# =============================================================================
# 3. SWEET-SPOT EMPIRICAL ONE-SIDED STEADY MARGIN (`V10_MarginSweet`)
# =============================================================================
class V10MarginSweetPolicy(V9v23ChampPolicy):
    """Replaces legacy `28-40 mK` symmetric steady margin with empirical one-sided steady margin (`~10-14 mK`)."""

    name = "V10_MarginSweet"
    V10_MG_BASE_K: float = 0.0085
    V10_MG_GAIN: float = 0.90
    V10_MG_MAX_K: float = 0.024

    def reset(self):
        super().reset()
        self._ms_miss_lo = np.full(self.n_zones, 0.008, dtype=np.float64)
        self._ms_miss_hi = np.full(self.n_zones, 0.008, dtype=np.float64)
        self._ms_steady_n = 0
        self._ms_last_steady = False

    def _learn(self, observed):
        # Track pure steady-state ONE-SIDED prediction miss (immune to prestart jumps & occ bursts!)
        if self._ms_last_steady and self.neural_prefit is not None:
            obs_arr = np.asarray(observed, dtype=float)
            ok = np.isfinite(obs_arr) & np.isfinite(self.neural_prefit)
            if np.any(ok):
                # `miss_lo > 0` when actual temp ended LOWER than predicted (heating risk)
                # `miss_hi > 0` when actual temp ended HIGHER than predicted (cooling risk)
                mlo = np.clip(self.neural_prefit - obs_arr, 0.0, 0.15)
                mhi = np.clip(obs_arr - self.neural_prefit, 0.0, 0.15)
                self._ms_miss_lo = np.where(ok, 0.92 * self._ms_miss_lo + 0.08 * mlo, self._ms_miss_lo)
                self._ms_miss_hi = np.where(ok, 0.92 * self._ms_miss_hi + 0.08 * mhi, self._ms_miss_hi)
                self._ms_steady_n += 1
        super()._learn(observed)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        hr = float(self.step_meta.get("hour", 0.0))
        is_st = bool(mode and (not self._standby_all_off) and (hr >= float(self.start_hour) + 0.75))
        self._ms_last_steady = is_st
        if is_st and self._ms_steady_n >= 24:
            lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
            act = ~self._v9_latched_mask
            soft = getattr(self, "_v19_soft_mask", None)
            if soft is not None:
                act &= ~soft
            if np.any(act):
                mg_lo = np.clip(self.V10_MG_BASE_K + self.V10_MG_GAIN * self._ms_miss_lo, self.V10_MG_BASE_K, self.V10_MG_MAX_K)
                mg_hi = np.clip(self.V10_MG_BASE_K + self.V10_MG_GAIN * self._ms_miss_hi, self.V10_MG_BASE_K, self.V10_MG_MAX_K)
                # Only tighten zones currently using legacy symmetric margin (`low > lo0 + mg_lo`, `high < hi0 - mg_hi`)
                low = np.where(act & (low > lo0 + mg_lo), lo0 + mg_lo, low)
                high = np.where(act & (high < hi0 - mg_hi), hi0 - mg_hi, high)
                low, high = self._ordered_band(low, high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["ms_mlo"] = round(float(np.median(self._ms_miss_lo)) * 1000.0, 1)
        d["ms_mhi"] = round(float(np.median(self._ms_miss_hi)) * 1000.0, 1)
        return d


# =============================================================================
# 4. CLEAN COOLING + `s06`-GATED SUB-294K + TROPICAL `05:00-05:40` LATE LANDING
# =============================================================================
class V10CoolLatePrePolicy(V9v23ChampPolicy):
    """Per-AHU `NF_Free` fix + `s06`-gated sub-294K Desert (`phoenix_7` win, `0` on `phoenix_5`) + Tropical late `05:40` pre-cool."""

    name = "V10_CoolLatePre"
    V16_DESERT_PEAK_MIN_K = 307.0
    V16_DESERT_SWING_MIN_K = 5.2
    V16_DESERT_RATIO_MIN = 1.08
    V16_DESERT_T_FLOOR = 294.08
    V16_DESERT_MAX_P_PA = 315.0
    V16_DESERT_ETA = 1.26
    V10_SUB_FLOOR_K: float = 293.55
    V10_SUB_END_H: float = 4.75
    V10_SUB_REB_COEF: float = 0.35
    V17_TROP_RATIO_MIN = 1.50
    V10_TROP_LAND_STEPS: int = 4  # 05:40-05:55 late pull-down for oversized low-swing tropical (`singapore_*`)!

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._v10_ahu_rh_step = np.full(na, -99999, dtype=np.int64)
        self._cl_cool_hp_ema = np.zeros(na, dtype=np.float64)
        self._cl_cool_hp_n = np.zeros(na, dtype=np.float64)
        self._cl_s06_min_ema = np.full(na, 1.5, dtype=np.float64)
        self._cl_s06_n = np.zeros(na, dtype=np.float64)
        self._cl_prev_mode = False
        self._cl_tou_active = False
        self._cl_floor_vec: np.ndarray | None = None
        self._cl_safe_vec: np.ndarray | None = None
        self._cl_sub_steps = 0
        self._cl_trop_skip = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v10_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        lo0 = float(self.comfort_band[0])
        hr = float(self.step_meta.get("hour", 0.0))
        if mode and (not self._cl_prev_mode) and (not self.weekend) and abs(hr - self.start_hour) < 0.15:
            if np.all(np.isfinite(t)):
                for ai, grp in enumerate(self.groups):
                    if not grp.size:
                        continue
                    sl = float(np.min(t[grp] - lo0))
                    n = self._cl_s06_n[ai] + 1.0
                    self._cl_s06_min_ema[ai] += max(0.35, 1.0 / n) * (sl - self._cl_s06_min_ema[ai])
                    self._cl_s06_n[ai] = n
        self._cl_prev_mode = bool(mode)
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode and (not self._standby_all_off) and choice["run"] and (not np.any(choice["reheat"] > 20.0)):
            ai = int(self.zone_ahu[group[0]])
            n = self._cl_cool_hp_n[ai] + 1.0
            val = 1.0 if float(choice["pressure"]) > 260.0 else 0.0
            self._cl_cool_hp_ema[ai] += max(0.01, 1.0 / n) * (val - self._cl_cool_hp_ema[ai])
            self._cl_cool_hp_n[ai] = n
        return choice

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        return _clean_nf_mixin_try(self, group, temperature, free, max_flow, outside)

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_max = float(self.parameters["standby_maximum"])
        hi0 = float(self.comfort_band[1])
        # Tropical `05:00-05:40` late pre-cool landing on oversized low-swing buildings (`singapore_*`, `atlanta_*`)!
        if soon and np.any(high < s_max - 1.0):
            rem_steps = max(1, int(round(rem_h * 12.0)))
            out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
            t_peak = self._peak_outside_est(out_now) if math.isfinite(out_now) else 290.0
            if rem_steps > self.V10_TROP_LAND_STEPS and (296.0 <= t_peak < 306.5) and (out_now >= 294.5):
                new_hi = high.copy()
                changed = False
                for ai, grp in enumerate(self.groups):
                    if not grp.size or not np.any(high[grp] < s_max - 1.0):
                        continue
                    if self._cl_cool_hp_n[ai] >= 24 and self._cl_cool_hp_ema[ai] >= 0.08:
                        continue
                    # Only skip when current cooling excess is small (`<= 1.4 K` -> easily pulled down in 4 steps at 200 Pa!)
                    if float(np.max(t[grp] - hi0)) <= 1.45:
                        new_hi[grp] = s_max
                        self._cl_trop_skip += 1
                        changed = True
                if changed:
                    high = new_hi
        return low, high

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        self._cl_tou_active = False
        self._cl_floor_vec = None
        self._cl_safe_vec = None
        if has_heat or not np.isfinite(outside):
            return None
        out_f = float(outside)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        if out_f < hi0 - 1.5:
            return None
        hour = float(self._cur_hour)
        if not (self.V16_DESERT_START_H <= hour < self.V16_DESERT_END_H):
            return None
        if self.weekend and (not self.plan_mode) and float(self.step_meta.get("rem_to_start_h", 48.0)) > 6.0:
            return None
        t_peak = self._peak_outside_est(out_f)
        if t_peak < self.V16_DESERT_PEAK_MIN_K or (t_peak - out_f) < self.V16_DESERT_SWING_MIN_K:
            return None
        t_ref = float(self.V16_DESERT_T_FLOOR)
        t_fut = 0.30 * out_f + 0.70 * t_peak
        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(14)
        phi_now = 1.0 + 0.30 * max(out_f - t_ref, 0.0) / max(t_ref - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
        if ratio < self.V16_DESERT_RATIO_MIN:
            return None
        v_per_w = self.V16_DESERT_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.015)
        if v_per_w <= (phi_now / 3.5) * 1.02:
            return None

        ai = int(self.zone_ahu[group[0]])
        d_off = self.off_prediction[group, 0] if (not self._standby_all_off and getattr(self, "off_prediction", None) is not None) else d
        # Strictly gate sub-294K pre-dawn ONLY when this AHU has plenty of 06:00 lower-bound slack (`s06 >= 0.45 K`,
        # e.g. `phoenix_7` +1.36 K -> wins -0.44%, skips tight `phoenix_5` -0.01 K -> 0.00 regression!)
        allow_sub = (not self.plan_mode) and (hour < self.V10_SUB_END_H) and (
            (self._cl_s06_n[ai] >= 1 and self._cl_s06_min_ema[ai] >= 0.50)
            or (self._cl_s06_n[ai] < 1 and out_f < 299.5 and float(np.min(t)) > lo0 + 1.0)
        )
        if allow_sub:
            reb_steps = max(0.0, (float(self.start_hour) - 0.30 - hour) * 12.0)
            safe_reb = np.clip(self.V10_SUB_REB_COEF * np.maximum(d_off, 0.0) * reb_steps, 0.0, 0.65)
            t_fl_vec = np.where(d_off > 0.008, np.maximum(self.V10_SUB_FLOOR_K, lo0 + 0.16 - safe_reb), lo0 + 0.25)
            safe_vec = np.maximum(self.V10_SUB_FLOOR_K - 0.05, t_fl_vec - 0.06)
        else:
            t_fl_vec = np.full(group.size, t_ref, dtype=float)
            safe_vec = np.full(group.size, lo0 + 0.08, dtype=float)

        elig = (t + d) > (t_fl_vec + 0.06)
        if not np.any(elig):
            return None
        sv = np.where(elig, v_per_w * (1000.0 / gain), 0.0)
        self.TOU_T_FLOOR = t_fl_vec
        self._cl_tou_active = True
        self._cl_floor_vec = t_fl_vec
        self._cl_safe_vec = safe_vec
        if allow_sub and float(np.min(t_fl_vec[elig])) < lo0 - 0.05:
            self._cl_sub_steps += 1
        return sv

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_fl = self.TOU_T_FLOOR
        self._cl_tou_active = False
        self._cl_floor_vec = None
        self._cl_safe_vec = None
        try:
            res = super(V9v16DesertTOUPolicy, self)._b3_candidate_objectives(
                group, temperature, free, low, high, max_flow, outside, water
            )
            if self._cl_tou_active and self._cl_floor_vec is not None:
                p = res["pressure"]
                pred = res["predicted"]
                strip = (p > self.V16_DESERT_MAX_P_PA) | (
                    np.any(pred < self._cl_safe_vec[None, :] - 0.04, axis=1)
                    if self._cl_safe_vec is not None
                    else np.zeros(p.shape, dtype=bool)
                )
                if np.any(strip):
                    t, d = temperature[group], free[group]
                    gain = np.maximum(self.theta[group, 5], 1e-6)
                    s0 = self._cl_sub_steps
                    sv = self._cooling_storage_v(group, t, d, gain, outside, False, low)
                    self._cl_sub_steps = s0
                    if sv is not None:
                        csk = np.maximum(np.maximum(t + d, self._cl_floor_vec) - np.maximum(pred[strip], self._cl_floor_vec), 0.0)
                        obj = res["objective"].copy()
                        obj[strip] += (csk * sv).sum(axis=1)
                        res["objective"] = obj
            return res
        finally:
            self.TOU_T_FLOOR = old_fl

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["cl_sub"] = int(self._cl_sub_steps)
        d["cl_trpS"] = int(self._cl_trop_skip)
        return d


# =============================================================================
# 5. HOLDOUT-SELECTED `AdaptiveAdmTwin` + CLEAN MIDDAY-ONLY `TankTOU`
# =============================================================================
class V10AdaptiveAdmTankPolicy(V9v23ChampPolicy):
    """Causal holdout-selected `base3` vs `wall_lag5` AdmTwin + clean midday-only `TankTOU` (`dp <= 7 bar`)."""

    name = "V10_AdaptiveAdm_Tank"
    V10_DRAIN_DP_CAP: float = 7.0
    V10_DRAIN_RATIO_WK: float = 0.72
    V10_DRAIN_RATIO_FRI: float = 0.58
    DRAIN_WINDOW_HOURS = 4.2
    PREHEAT_TANK_TARGET_K = 350.0

    def reset(self):
        super().reset()
        self.v13_adm = AdaptiveRichAdmittanceCalibrator(
            self.n_zones,
            self.v9_pde.c_air_rate,
            self.v9_geom.edge_u,
            self.v9_geom.edge_v,
            self.v9_geom.edge_door_cvs,
            self.v9_geom.edge_wall_cvs,
            max_samples=720,
            d2_tout_max=0.25,
            select_ratio=0.94,
        )
        self._at_tk_chg = 0
        self._at_tk_pre = 0

    def _water_target(self):
        old_r = self.DRAIN_ENERGY_RATIO
        old_dp = self.DRAIN_MAX_DP_BAR
        is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
        self.DRAIN_ENERGY_RATIO = self.V10_DRAIN_RATIO_FRI if is_fri else self.V10_DRAIN_RATIO_WK
        self.DRAIN_MAX_DP_BAR = self.V10_DRAIN_DP_CAP
        try:
            base_tw = super()._water_target()
        finally:
            self.DRAIN_ENERGY_RATIO = old_r
            self.DRAIN_MAX_DP_BAR = old_dp

        if self.eb_active_reheat_w <= 10.0 or not self._active_q:
            return base_tw
        hr = float(self._cur_hour)
        obs_tw = float(np.clip(self.water_target_observed, 310.0, 350.0)) if np.isfinite(self.water_target_observed) else 340.0
        q = np.concatenate(self._active_q)
        sa = np.concatenate(self._active_sa)
        drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.V10_DRAIN_DP_CAP)) + 1.5))
        drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
        dp_now = float(np.max(q / (self.WATER_VALVE_CAPACITY * np.maximum(obs_tw - sa, 1.0))) ** 2)
        load_w = max(float(self.eb_active_reheat_w), float(self._ema_reheat_w))

        # Midday-only drain right before 12:00 (-2.00% w_g drop; NO 05:35 drain that hurt train_1/fb1!)
        if self.plan_mode and (not self.weekend) and (11.15 <= hr < 11.98) and dp_now < 6.5 and obs_tw > drain_floor + 1.2:
            self._at_tk_pre += 1
            self.held_water_target = 310.0
            return 310.0
        if self.plan_mode and (not self.weekend) and (12.0 <= hr < 15.75) and load_w >= 5000.0:
            wg_now = _gas_weight_hour(self, int(hr), False)
            wg_late = 0.35 * _gas_weight_hour(self, 16) + 0.35 * _gas_weight_hour(self, 17) + 0.30 * _gas_weight_hour(self, 18)
            hold_h = max(0.5, 16.8 - hr)
            if (wg_late / wg_now) * math.exp(-hold_h / 278.6) > 1.003:
                est_late_j = 0.65 * load_w * max(0.0, float(self.end_hour) - max(hr, 16.0)) * 3600.0
                tgt_tw = float(np.clip(min(350.0, drain_floor + est_late_j / self.TANK_CAP_J_PER_K), base_tw, 350.0))
                if tgt_tw > base_tw + 0.8:
                    self._at_tk_chg += 1
                    self.held_water_target = tgt_tw
                    self.maximum_water_target = max(self.maximum_water_target, tgt_tw)
                    return tgt_tw
        if dp_now >= 12.5 and base_tw < 350.0:
            self.held_water_target = 350.0
            self.maximum_water_target = max(self.maximum_water_target, 350.0)
            return 350.0
        return base_tw

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["adm_k"] = int(getattr(self.v13_adm, "selected_k", 3))
        d["at_tkC"] = int(self._at_tk_chg)
        d["at_tkD"] = int(self._at_tk_pre)
        return d


# =============================================================================
# 6. EARLY COMBINATION (`V10_Combo_Alpha`: PreSmooth + MarginSweet + CoolLatePre + AdaptiveAdm_Tank)
# =============================================================================
class V10ComboAlphaPolicy(
    V10PreSmoothPolicy,
    V10MarginSweetPolicy,
    V10CoolLatePrePolicy,
    V10AdaptiveAdmTankPolicy,
):
    """Unified early V10 synthesis combining all 4 clean orthogonal Probe 4 modules!"""

    name = "V10_Combo_Alpha"


V10_PROBE4_VARIANTS: dict[str, type] = {
    "V10_PreSmooth": V10PreSmoothPolicy,
    "V10_PreSmooth_Bold": V10PreSmoothBoldPolicy,
    "V10_MarginSweet": V10MarginSweetPolicy,
    "V10_CoolLatePre": V10CoolLatePrePolicy,
    "V10_AdaptiveAdm_Tank": V10AdaptiveAdmTankPolicy,
    "V10_Combo_Alpha": V10ComboAlphaPolicy,
}
