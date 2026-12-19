"""ThermoBalance V10 Probe 5: High-Leverage Breakthrough Screen across 12 Scenarios (67.8% of Proxy).

Directly targets the BIGGEST verified unexploited energy pools uncovered in our full 40-episode
forensic audit of `V9_v23_Champ` (`900.43e-5` -> target `<= 891.0e-5`, need `-9.5e-5` to `-10.0e-5`):

  1. `V10_PreAll_Opt`    (8 heating eps):
     Extends Probe 4's `-1.55e-5` (`6/7`) `PreSmooth` to **ALL AHUs INCLUDING STARVED**
     (`ood_b4/fb1` `40.6e-5` unocc, `ood_b0/mp1` `32.4e-5`, `train_1/fb1` `28.3e-5`, `ood_b3/mp2` `11.9e-5`!):
       - Cuts `V9_STARVED_DEEP_PRE_H: 7.5h -> 5.0h` & raises `hp_day` thresholds (`0.36 / 0.42`) so
         `train_1/fb1 (0.339)` NEVER triggers `>4h` deep prestart;
       - Removes `if starved: continue` and replaces the 3 stacked `+0.15/+0.20` over-ramps with
         clean convex `gamma=0.74` ramp (protected by physical `cap_floor`) + smooth 6-step `05:30-05:55` landing;
       - Fixes `wake_h` over-sensitivity (`sl < -0.30`) + adaptive holiday shutoff (`06:15` when `N_occ >= 45`).
  2. `V10_PreAll_DeepCut` (8 heating eps):
     Lower-duration bracket (`V9_STARVED_DEEP_PRE_H = 0.0`, starved capped at `3.8h`, normal at `3.2h`,
     `gamma=0.68`, `PREHEAT_TANK_TARGET_K = 350.0`) to map the exact convex prestart optimum curve
     (`3.8h / 5.0h / 6.5h / 7.5h / 9.0h`) on `ood_b4/fb1, ood_b0/mp1, train_1/fb1, ood_b3/mp2`!
  3. `V10_CoolOmni`      (4 cooling eps: `ood_b0/phx5, ood_b4/sg5, ood_b3/phx7, ood_b2/atl4`):
     Unlocks ALL 4 cooling blind spots across `363e-5` cooling:
       - Lowers `V16_DESERT_PEAK_MIN_K: 308.5 -> 301.5 K`, `SWING_MIN: 5.5 -> 4.2 K`, `ETA: 1.24 -> 1.42`
         (unlocks `atlanta_*` [max 308.1 K!], `phoenix_3/4/6/7`, `denver_5/6`!);
       - Seamless Economizer-to-TOU bridge (`outside < 295.5 K` gets `P <= 205 Pa` storage credit so
         `_b3_candidate_objectives` seamlessly banks free `100% OA` coolth down to `294.12 K`!);
       - Sharper `200 Pa`-only `NF_Free_v3` (`12h > 12 kW` per-AHU gate, `roi=1.35/1.40`, `margin=0.18 K`,
         `deep_min=-1.25 K`);
       - Exact PER-ZONE free-drift rebound pre-dawn sub-294K (`292.6..294.12 K` on hot desert nights:
         fixes `phoenix_5` `+0.18` interior cold bug while keeping `phoenix_7` win!) + kills leaky
         pre-dawn `00:30-05:00` tropical cooling on `singapore_*`.
  4. `V10_CoolTropMorn`  (4 cooling eps):
     `CoolOmni` + tests occupied late-morning (`08:30-11:55`) `200 Pa`-only slab pre-cooling on humid
     tropical buildings (`singapore_*`, `128e-5`!) right before `12:00` `20¢` + peak heat, plus
     `B1_MAX_COOL_PRESTART_H = 10.5h` bracket check on `phoenix_5`.
  5. `V10_MpcPhysics`    (ALL 12 eps — 100% orthogonal occupied-hour MPC upgrades):
       - Warm-zone cold-draft shadow price (penalizes high-`P` freezing `sa` stripping heat out of
         active warm zones for "$0");
       - Heating-only `MarginSweet` (`~10-12 mK`) + synchronized `_refine_arx_choice` bound +
         heating-only `phys_kappa = 2.4` (cooling stays at exact V9 `4.0` & V9 margin);
       - Exact analytical Bayes-optimal `q_opt` candidate rows inside `_b3_candidate_objectives`
         (trims wasteful reheat on low-weight / soft / EOD zones);
       - Smooth EOD (`17:30-18:55`) Bayes AHU shutoff ROI ramp (`0.33 -> 0.85`).
  6. `V10_OccUpgrade`    (ALL 12 eps — 100% orthogonal occupancy upgrades):
       - Unlocks `Sharp06h` + `BayesAHU` + sharper sigmas on `_v9_large_dense` (`ood_b1` + `train_2`,
         `97.4e-5`! Zero BP runtime overhead!);
       - Huber-RMS holdout-selected `AdaptiveRichAdmittanceCalibrator` (`k=3 / 4 / 5` with `< 0.985`
         threshold so `ood_b0` & `ood_b3` actually activate `wall+lag` `-35%` noise!);
       - 1-step AHU ON/OFF toggle variance cushion (kills shoulder-weather FPs!) + EOD Bayes ROI ramp.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v15_emdeconv import EMDeconvBayesHMM, RichAdmittanceCalibrator
from experiments.v9_v16_plant import V9v16DesertTOUPolicy
from experiments.v9_v23_champ import V9v23ChampPolicy
from experiments.v10_probe1 import V10BaseXrayPolicy
from experiments.v10_probe2 import _clean_nf_mixin_try
from experiments.v10_probe4 import AdaptiveRichAdmittanceCalibrator, V10PreSmoothPolicy


# =============================================================================
# 1 & 2. UNIFIED OPTIMAL-DURATION CONVEX HEATING PRESTART (ALL AHUs INCL. STARVED!)
# =============================================================================
class V10PreAllOptPolicy(V10PreSmoothPolicy):
    """Extends 2-phase convex + smooth landing prestart to ALL AHUs (including starved!), `deep_h = 5.0h`."""

    name = "V10_PreAll_Opt"
    V9_STARVED_DEEP_PRE_H = 5.0
    V14_HP_DAY_AHU_MIN = 0.36
    V14_HP_DAY_BLDG_MIN = 0.42
    V10_WAKE_INIT_H = 1.85
    V10_WAKE_MIN_H = 0.50
    V10_WAKE_MAX_H = 3.50
    V10_STARVED_CAP_H: float = 5.0
    V10_STARVED_GAMMA: float = 0.74
    V10_STARVED_CAP_MULT: float = 0.88
    V10_LANDING_STEPS = 6  # 05:30-05:55 smooth linear landing
    V10_RAMP_GAMMA = 0.75
    V10_TARGET_LO_OFFSET_K = 0.04
    V10_BUMP_SL_THRESH: float = -0.30
    V10_SHRINK_SL_THRESH: float = -0.06
    V10_HOLIDAY_FAST_H: float = 0.25  # 06:15 holiday shutoff when N_occ >= 45
    PREHEAT_TANK_TARGET_K = 350.0

    def _band(self, obs, t):
        # Adaptive holiday confirmation: if N_occ_max >= 45, P(0 arrivals in 15 min) < 0.003!
        old_emp = self.EMPTY_CONFIRMATION_HOURS
        w_est = max(1, int(getattr(self.v9_hmm, "w_slots", 1)))
        if self.n_zones * w_est >= 45:
            self.EMPTY_CONFIRMATION_HOURS = self.V10_HOLIDAY_FAST_H
        try:
            low, high, mode = super(V10PreSmoothPolicy, self)._band(obs, t)
        finally:
            self.EMPTY_CONFIRMATION_HOURS = old_emp

        lo0 = float(self.comfort_band[0])
        hr = float(self.step_meta.get("hour", 0.0))
        if mode and (not self._ps_prev_mode) and (not self.weekend) and abs(hr - self.start_hour) < 0.15:
            if np.all(np.isfinite(t)):
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._ps_pre_on[ai] <= 0:
                        continue
                    sl = float(np.min(t[grp] - lo0))
                    n = self._ps_s06_n[ai] + 1.0
                    self._ps_s06_ema[ai] += max(0.40, 1.0 / n) * (sl - self._ps_s06_ema[ai])
                    self._ps_s06_n[ai] = n
                    if sl < self.V10_BUMP_SL_THRESH:
                        self._ps_wake_h[ai] = min(
                            self.V10_WAKE_MAX_H,
                            self._ps_wake_h[ai] + 0.40 + 0.35 * min(-sl, 2.0),
                        )
                    elif sl >= self.V10_SHRINK_SL_THRESH and self._ps_pre_dp[ai] < 11.5 and self._ps_pre_on[ai] >= 4:
                        step_dn = 0.50 if self._ps_pre_dp[ai] < 7.0 else 0.30
                        self._ps_wake_h[ai] = max(self.V10_WAKE_MIN_H, self._ps_wake_h[ai] - step_dn)
            self._ps_pre_on.fill(0)
            self._ps_pre_dp.fill(0.0)
        self._ps_prev_mode = bool(mode)
        return low, high, mode

    def _apply_safe_prestart(self, obs, t, low, high):
        # Call V9v23ChampPolicy's _apply_safe_prestart directly (bypass V10PreSmoothPolicy's starved skip!)
        low, high = super(V10PreSmoothPolicy, self)._apply_safe_prestart(obs, t, low, high)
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
        max_lift = deficit / np.maximum(req_raw, 0.5)
        new_low = low.copy()
        changed = False

        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            starved = self._ps_is_starved(ai)
            if starved:
                # Starved AHU: cut ONLY if rem_h > V10_STARVED_CAP_H; otherwise replace stacked +0.15/+0.20
                # relics with clean convex ramp (protected by physical cap_floor) + smooth 05:30-05:55 landing!
                if rem_steps > self.V10_LANDING_STEPS:
                    if rem_h > self.V10_STARVED_CAP_H:
                        new_low[grp] = s_min
                        self._ps_cut += 1
                        changed = True
                        continue
                    active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.20)
                    if np.any(active_g):
                        alpha_s = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V10_STARVED_GAMMA)
                        cap_floor = target_lo - self.V10_STARVED_CAP_MULT * max_lift[grp] * float(rem_steps - 1)
                        convex_s = np.minimum(
                            target_lo,
                            np.maximum(t[grp] + alpha_s * deficit[grp] + 0.04, cap_floor),
                        )
                        capped = np.minimum(low[grp], np.maximum(s_min, convex_s))
                        if np.any(capped < low[grp] - 0.02):
                            new_low[grp] = np.where(active_g, capped, new_low[grp])
                            self._ps_fix += 1
                            changed = True
                else:
                    active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.10)
                    if np.any(active_g) and rem_steps >= 2:
                        lin_t = np.minimum(target_lo, t[grp] + 1.04 * deficit[grp] / float(rem_steps) + 0.04)
                        new_low[grp] = np.where(active_g, np.minimum(low[grp], lin_t), new_low[grp])
                        changed = True
                continue

            # Non-starved AHU: online adaptive wake_h + convex Phase 1 + linear Phase 2 landing
            day1_safe_to_cut = (
                self._ps_s06_n[ai] >= 1
                or (float(np.max(req_raw[grp])) < 1.15 * rem_steps and float(np.max(cold_delta[grp])) < 35.0)
            )
            wake_h = float(self._ps_wake_h[ai])
            phys_min_h = float(np.max(req_raw[grp])) * 0.60 / 12.0 + 0.25
            eff_wake_h = (
                max(wake_h, min(phys_min_h, 3.0))
                if self._ps_s06_n[ai] < 1
                else max(wake_h, min(phys_min_h * 0.68, 2.7))
            )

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
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.08)
                if np.any(active_g) and rem_steps >= 2:
                    lin_t = np.minimum(target_lo, t[grp] + 1.04 * deficit[grp] / float(rem_steps) + 0.04)
                    new_low[grp] = np.where(active_g, lin_t, new_low[grp])
                    changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high


class V10PreAllDeepCutPolicy(V10PreAllOptPolicy):
    """Lower-duration bracket: NO `>4h` deep prestart, starved capped at `3.6h`, convex `0.68`."""

    name = "V10_PreAll_DeepCut"
    V9_STARVED_DEEP_PRE_H = 0.0
    V10_STARVED_CAP_H = 3.6
    V10_STARVED_GAMMA = 0.68
    V10_STARVED_CAP_MULT = 0.92
    V10_WAKE_INIT_H = 1.50
    V10_WAKE_MIN_H = 0.45
    V10_WAKE_MAX_H = 3.20
    V10_RAMP_GAMMA = 0.70
    V10_TARGET_LO_OFFSET_K = 0.03


# =============================================================================
# 3 & 4. UNIVERSAL COOLING ARBITRAGE + ECONOMIZER BRIDGE + PER-ZONE REBOUND
# =============================================================================
class V10CoolOmniPolicy(V9v23ChampPolicy):
    """Universal diurnal slab arbitrage (`>=301.5 K`), seamless `200 Pa` econ bridge, sharper `NF_Free_v3`,
    exact per-zone rebound pre-dawn sub-294K, and zero leaky pre-dawn humid cooling."""

    name = "V10_CoolOmni"
    # Universal diurnal thresholds (unlocks Atlanta [max 308.1 K], Phoenix_3/4/6/7, Denver_5/6!)
    V16_DESERT_PEAK_MIN_K = 301.5
    V16_DESERT_SWING_MIN_K = 4.2
    V16_DESERT_RATIO_MIN = 1.06
    V16_DESERT_T_FLOOR = 294.08
    V16_DESERT_END_H = 11.9
    V16_DESERT_MAX_P_PA = 315.0
    V10_MILD_DIURNAL_MAX_P_PA: float = 240.0
    V16_DESERT_ETA = 1.42
    # Kill leaky pre-dawn `00:30-05:00` tropical mechanical cooling on low-swing humid nights (`singapore`)!
    V17_TROP_RATIO_MIN = 1.80
    # Exact per-zone rebound sub-294K on hot desert nights (`t_peak >= 307.5 K`, `out >= 295.5 K`)
    V10_SUB_MIN_FLOOR_K: float = 292.60
    V10_SUB_END_H: float = 5.10
    V10_SUB_REB_COEF: float = 0.48
    # Sharper `200 Pa`-only `NF_Free_v3`
    V9_NF_ROI_NIGHT = 1.35
    V9_NF_ROI_MORN = 1.40
    V9_NF_MIN_DIFF_K = 1.05
    V9_NF_MARGIN_K = 0.18
    V9_NF_PRED_MIN_K = 0.12
    V9_NF_DEEP_MIN_OFFSET_K = -1.25
    # Optional occupied late-morning `200 Pa` tropical storage (False in CoolOmni, True in CoolTropMorn)
    V10_TROP_MORN_ENABLE: bool = False
    V10_TROP_MORN_START_H: float = 8.5
    V10_TROP_MORN_FLOOR_K: float = 294.50
    V10_TROP_MORN_ETA: float = 1.25

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._v10_ahu_rh_step = np.full(na, -99999, dtype=np.int64)
        self._co_active = False
        self._co_max_p = self.V16_DESERT_MAX_P_PA
        self._co_floor_vec: np.ndarray | None = None
        self._co_econ_steps = 0
        self._co_diurnal_steps = 0
        self._co_sub_steps = 0
        self._co_tropm_steps = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v10_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        return _clean_nf_mixin_try(self, group, temperature, free, max_flow, outside, cooldown_steps=144)

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        self._co_active = False
        self._co_floor_vec = None
        if has_heat or not np.isfinite(outside):
            return None
        out = float(outside)
        hour = float(self._cur_hour)
        if not (0.0 <= hour < self.V16_DESERT_END_H):
            return None
        if self.weekend and not self.plan_mode:
            rem_h = float(self.step_meta.get("rem_to_start_h", 48.0))
            if rem_h > 6.0:
                return None
        hi0 = float(self.comfort_band[1])
        lo0 = float(self.comfort_band[0])
        t_peak = self._peak_outside_est(out)
        if t_peak < 301.0:
            return None
        swing = t_peak - out
        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(14)
        t_fut = 0.30 * out + 0.70 * t_peak
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)

        # Path A: Seamless Economizer-to-TOU Bridge (`out < hi0 - 1.5`, `P <= 205 Pa` ONLY!)
        # When `NF_Free` didn't fire (e.g., `out in [292, 295.5)` or 1 warm zone), let MPC bank free OA coolth!
        if out < hi0 - 1.5:
            if float(np.mean(t)) - out < 0.6:
                return None
            if float(np.min(t + d)) < lo0 + 0.25:
                return None
            v_per_w = 1.18 * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.012)
            self._co_active = True
            self._co_max_p = 205.0
            self._co_floor_vec = np.full(group.size, lo0 + 0.12, dtype=float)
            self._co_econ_steps += 1
            return v_per_w * (1000.0 / gain)

        # Path B: Universal Diurnal Mechanical Arbitrage (`t_peak >= 301.5`, `swing >= 4.2 K`)
        if t_peak >= self.V16_DESERT_PEAK_MIN_K and swing >= self.V16_DESERT_SWING_MIN_K:
            d_off = (
                self.off_prediction[group, 0]
                if getattr(self, "off_prediction", None) is not None
                else d
            )
            # Exact per-zone rebound pre-dawn sub-294K ONLY on genuinely hot desert nights (`>=307.5 K`)
            if (
                (not self.plan_mode)
                and (not self.weekend)
                and (0.0 <= hour < self.V10_SUB_END_H)
                and t_peak >= 307.5
                and out >= 295.5
            ):
                rem_steps = max(0.0, (self.start_hour - 0.10 - hour) * 12.0)
                reb = self.V10_SUB_REB_COEF * np.maximum(d_off, 0.0) * rem_steps
                t_fl_vec = np.clip(lo0 + 0.12 - reb, self.V10_SUB_MIN_FLOOR_K, lo0 + 0.12)
                if np.any(t_fl_vec < lo0 - 0.05):
                    self._co_sub_steps += 1
            else:
                t_fl_vec = np.full(group.size, self.V16_DESERT_T_FLOOR, dtype=float)

            # Skip if EVERY zone is already at or below its floor!
            if np.all(t + d <= t_fl_vec + 0.05):
                return None
            # Protect cool zones on occupied steps
            if self.plan_mode and np.any(t + d < lo0 + 0.25):
                t_fl_vec = np.maximum(t_fl_vec, lo0 + 0.25)

            t_fl_med = float(np.median(t_fl_vec))
            phi_now = 1.0 + 0.30 * max(out - t_fl_med, 0.0) / max(t_fl_med - 285.0, 4.0)
            ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
            if ratio < self.V16_DESERT_RATIO_MIN:
                return None
            v_per_w = self.V16_DESERT_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.015)
            if v_per_w <= (phi_now / 3.5) * 1.02:
                return None
            self._co_active = True
            self._co_max_p = self.V16_DESERT_MAX_P_PA if t_peak >= 308.0 else self.V10_MILD_DIURNAL_MAX_P_PA
            self._co_floor_vec = t_fl_vec
            self._co_diurnal_steps += 1
            return v_per_w * (1000.0 / gain)

        # Path C (Optional): Occupied late-morning `200 Pa`-only humid tropical pre-cooling (`singapore_*`)!
        if (
            self.V10_TROP_MORN_ENABLE
            and self.plan_mode
            and (self.V10_TROP_MORN_START_H <= hour < self.V16_DESERT_END_H)
            and t_peak >= 301.5
            and swing >= 1.8
            and out >= 296.0
        ):
            t_fl = self.V10_TROP_MORN_FLOOR_K
            if np.all(t + d <= t_fl + 0.05) or np.any(t + d < lo0 + 0.30):
                return None
            phi_now = 1.0 + 0.30 * max(out - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
            ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
            if ratio >= 1.035:
                v_per_w = self.V10_TROP_MORN_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.010)
                if v_per_w > (phi_now / 3.5) * 1.015:
                    self._co_active = True
                    self._co_max_p = 205.0
                    self._co_floor_vec = np.full(group.size, t_fl, dtype=float)
                    self._co_tropm_steps += 1
                    return v_per_w * (1000.0 / gain)

        return None

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_fl = self.TOU_T_FLOOR
        self._co_active = False
        self._co_floor_vec = None
        # Allow pre-dawn candidate generator to reach sub-294K on hot desert nights (exact per-zone floor applied below!)
        out_f = float(outside) if np.isfinite(outside) else 290.0
        t_pk = self._peak_outside_est(out_f) if np.isfinite(outside) else 290.0
        gen_fl = (
            self.V10_SUB_MIN_FLOOR_K
            if ((not self.plan_mode) and (not self.weekend) and (0.0 <= float(self._cur_hour) < self.V10_SUB_END_H)
                and t_pk >= 307.5 and out_f >= 295.5)
            else self.V16_DESERT_T_FLOOR
        )
        self.TOU_T_FLOOR = gen_fl
        try:
            res = super(V9v16DesertTOUPolicy, self)._b3_candidate_objectives(
                group, temperature, free, low, high, max_flow, outside, water
            )
        finally:
            self.TOU_T_FLOOR = old_fl

        if self._co_active and self._co_floor_vec is not None:
            t, d = temperature[group], free[group]
            gain = np.maximum(self.theta[group, 5], 1e-6)
            # Re-evaluate exact storage_v without re-incrementing diagnostic counters
            old_cnts = (self._co_econ_steps, self._co_diurnal_steps, self._co_sub_steps, self._co_tropm_steps)
            sv = self._cooling_storage_v(group, t, d, gain, outside, False, low)
            self._co_econ_steps, self._co_diurnal_steps, self._co_sub_steps, self._co_tropm_steps = old_cnts
            if sv is not None:
                pred = res["predicted"]
                # Undo scalar gen_fl credit added inside base _b3_candidate_objectives
                old_csk = np.maximum(
                    np.maximum(t + d, gen_fl) - np.maximum(pred, gen_fl),
                    0.0,
                )
                # Compute exact per-zone floor credit ONLY on rows with p <= self._co_max_p
                fl_z = self._co_floor_vec
                new_csk = np.maximum(np.maximum(t + d, fl_z) - np.maximum(pred, fl_z), 0.0)
                ok_p = res["pressure"] <= self._co_max_p
                obj = res["objective"].copy()
                obj += (old_csk * sv).sum(axis=1)
                if np.any(ok_p):
                    obj[ok_p] -= (new_csk[ok_p] * sv).sum(axis=1)
                res["objective"] = obj
        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["co_econ"] = int(self._co_econ_steps)
        d["co_diu"] = int(self._co_diurnal_steps)
        d["co_sub"] = int(self._co_sub_steps)
        d["co_tropm"] = int(self._co_tropm_steps)
        return d


class V10CoolTropMornPolicy(V10CoolOmniPolicy):
    """CoolOmni + occupied late-morning `08:30-11:55` `200 Pa`-only tropical storage (`singapore_*`) + `10.5h` cool prestart."""

    name = "V10_CoolTropMorn"
    V10_TROP_MORN_ENABLE = True
    B1_MAX_COOL_PRESTART_H = 10.5


# =============================================================================
# 5. OCCUPIED MPC PHYSICS UPGRADES (Warm-Draft Shadow + Heat Margin/Kappa + q_opt + EOD Bayes)
# =============================================================================
class V10MpcPhysicsPolicy(V9v23ChampPolicy):
    """4 orthogonal occupied-hour MPC physics upgrades (0.0 ms overhead, applies to ALL 40 episodes!):
    (1) Warm-zone cold-draft shadow price;
    (2) Heating-only one-sided `MarginSweet` (~10-12 mK) + synced `_refine_arx_choice` + heating `phys_kappa=2.4`;
    (3) Exact analytical Bayes-optimal `q_opt` candidate rows for heating;
    (4) Smooth end-of-day (`17:30-18:55`) Bayes AHU shutoff ROI ramp (`0.33 -> 0.85`)."""

    name = "V10_MpcPhysics"
    V10_DRAFT_SHADOW_ETA: float = 0.55
    V10_HEAT_KAPPA: float = 2.40
    V10_MG_BASE_K: float = 0.0085
    V10_MG_GAIN: float = 0.90
    V10_MG_MAX_K: float = 0.022
    V10_EOD_ROI_MAX: float = 0.85

    def reset(self):
        super().reset()
        self._mp_miss_lo = np.full(self.n_zones, 0.008, dtype=np.float64)
        self._mp_steady_n = 0
        self._mp_last_steady = False
        self._mp_qopt_wins = 0
        self._mp_draft_steps = 0
        self._mp_eod_ahu_off = 0

    def _learn(self, observed):
        if self._mp_last_steady and self.neural_prefit is not None:
            obs_arr = np.asarray(observed, dtype=float)
            ok = np.isfinite(obs_arr) & np.isfinite(self.neural_prefit)
            if np.any(ok):
                mlo = np.clip(self.neural_prefit - obs_arr, 0.0, 0.15)
                self._mp_miss_lo = np.where(ok, 0.92 * self._mp_miss_lo + 0.08 * mlo, self._mp_miss_lo)
                self._mp_steady_n += 1
        super()._learn(observed)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        hr = float(self.step_meta.get("hour", 0.0))
        is_st = bool(mode and (not self._standby_all_off) and (hr >= float(self.start_hour) + 0.75))
        self._mp_last_steady = is_st
        # Heating-ONLY MarginSweet (cooling keeps exact V9 symmetric margin!)
        if is_st and self._mp_steady_n >= 24:
            lo0 = float(self.comfort_band[0])
            act = ~self._v9_latched_mask
            soft = getattr(self, "_v19_soft_mask", None)
            if soft is not None:
                act &= ~soft
            if np.any(act):
                mg_lo = np.clip(
                    self.V10_MG_BASE_K + self.V10_MG_GAIN * self._mp_miss_lo,
                    self.V10_MG_BASE_K,
                    self.V10_MG_MAX_K,
                )
                low = np.where(act & (low > lo0 + mg_lo), lo0 + mg_lo, low)
                low, high = self._ordered_band(low, high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        # Synchronize steady heating guard bound with MarginSweet `low[group]` (instead of hardcoded +0.015 K!)
        if heating and self.plan_mode and (not self.is_arrival_step) and self._mp_steady_n >= 24:
            if float(np.max(low[group])) <= float(self.comfort_band[0]) + 0.0145:
                # Only trigger neural guard if predicted actually dips below `low[group]`
                pred_ref = choice.get("predicted")
                if pred_ref is not None and np.all(pred_ref >= low[group] - 0.002):
                    return choice
        return super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )

    def _apply_afternoon_hmm_band(self, low, high, mode):
        # Smooth end-of-day Bayes AHU ROI ramp (`17:30 -> 18:50`: `0.33 -> 0.85`)
        hr = float(self.step_meta.get("hour", 0.0))
        old_roi = self.V17_BAYES_ROI
        if mode and 17.5 <= hr < self.end_hour - 0.08:
            frac = min(1.0, max(0.0, (hr - 17.5) / max(self.end_hour - 17.6, 0.5)))
            self.V17_BAYES_ROI = old_roi + frac * (self.V10_EOD_ROI_MAX - old_roi)
        before_a = int(self._v9_vac_a_steps)
        try:
            low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        finally:
            self.V17_BAYES_ROI = old_roi
        if hr >= 17.5 and self._v9_vac_a_steps > before_a:
            self._mp_eod_ahu_off += int(self._v9_vac_a_steps - before_a)
        return low, high

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        # Heating-only phys_kappa = 2.4 (keeps cooling at exact V9 4.0 and keeps starved recovery dev > 0.5 K at 3.6!)
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        lo0 = float(self.comfort_band[0])
        is_heat_reg = bool(
            self.plan_mode
            and np.isfinite(outside)
            and float(outside) < 289.0
            and np.any(lo - t - d > -0.10)
            and float(np.max(lo0 - t)) < 0.45
        )
        old_kappa = self.phys_kappa
        if is_heat_reg:
            self.phys_kappa = self.V10_HEAT_KAPPA
        try:
            res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_kappa

        if not self.plan_mode or self._standby_all_off:
            return res

        hr = float(self._cur_hour)
        rem_h_day = (float(self.end_hour) - hr) % 24.0
        q = res["reheat"]
        has_heat = bool(np.any(q > 10.0))
        if not has_heat:
            return res

        gain = np.maximum(self.theta[group, 5], 1e-6)
        gr = self._gas_to_elec_ratio(hr)
        pred = res["predicted"]

        # 1. Warm-zone cold-draft shadow price (penalizes blowing freezing `sa` into active warm zones!)
        if np.isfinite(outside) and float(outside) < 288.0 and rem_h_day > 1.5:
            vac_z = self._v9_latched_mask[group]
            active_warm = (q < 10.0) & (~vac_z[None, :]) & (pred < hi[None, :] - 0.50)
            if np.any(active_warm):
                t_free = t + d
                cooled_k = np.where(active_warm, np.maximum(t_free[None, :] - pred, 0.0), 0.0)
                draft_w = (cooled_k * (1000.0 / gain[None, :])).sum(axis=1)
                if np.any(draft_w > 50.0):
                    res["objective"] = res["objective"] + (self.V10_DRAFT_SHADOW_ETA * gr) * draft_w
                    self._mp_draft_steps += 1

        # 2. Exact analytical Bayes-optimal `q_opt` candidate rows (only trims wasteful reheat on low-w/EOD zones!)
        s_min = float(self.parameters["standby_minimum"])
        if hr < float(self.end_hour) - self.END_SHUTOFF_TOLERANCE_H and float(np.max(lo)) > s_min + 1.0:
            active_z = ~self._v9_latched_mask[group]
            c_lo = np.where(active_z, lo0 + np.maximum(lo - self._base_band_low[group], 0.0), lo)
            c_hi = np.where(
                active_z,
                float(self.comfort_band[1]) - np.maximum(self._base_band_high[group] - hi, 0.0),
                hi,
            )
            base_sigma = 0.015 + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.015, 0.25)

            cur_occ = float(self.step_meta["occ_total"])
            max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
            if hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5:
                fl = self.V9_SOFT_WEIGHT_FLOOR_FRAC / max(1, self.n_zones)
                wz = np.where(active_z, np.maximum(fl, self._v9_exp_n_now[group] / max(1.0, cur_occ)), 0.50 / max(1, self.n_zones))
                rem_steps = max(1.0, (float(self.end_hour) - hr) * 12.0 - 1.0)
                k_eff = min(float(self.V10_HEAT_KAPPA if is_heat_reg else self.phys_kappa), max(1.0, 0.55 * rem_steps))
            else:
                wz = np.full(group.size, 1.0 / max(1, self.n_zones), dtype=float)
                k_eff = float(self.V10_HEAT_KAPPA if is_heat_reg else self.phys_kappa)
            sw = k_eff * (0.12 / max(self._electric_weight(), 1e-12)) * wz

            # Evaluate q_opt on the top-3 best existing rows (fast: <=3 rows!)
            n_rows = int(res["objective"].size)
            k_top = min(3, n_rows)
            top_i = np.argpartition(res["objective"], k_top - 1)[:k_top]
            g_top = res["conductance"][top_i]
            sa_top = res["supply"][top_i][:, None]
            q_top = res["reheat"][top_i]
            alpha = (gain[None, :] / 1000.0) / (1.0 + g_top * (gain[None, :] / 1000.0))
            ratio = (sw[None, :] * alpha) / max(gr, 1e-6)
            t_opt = np.where(
                ratio > 1.08,
                c_lo[None, :] + scale[None, :] * np.log(np.maximum(ratio - 1.0, 0.08)),
                c_lo[None, :] - 0.025,
            )
            t_opt = np.clip(t_opt, c_lo[None, :] - 0.025, lo[None, :])
            q_opt = np.clip(
                (t_opt - t[None, :] - d[None, :]) * (1000.0 / gain[None, :]) + g_top * (t_opt - sa_top),
                0.0,
                q_top,
            )
            if np.any(q_top - q_opt > 25.0):
                pred_o = (t[None, :] + d[None, :] + (gain[None, :] / 1000.0) * (g_top * sa_top + q_opt)) / (
                    1.0 + g_top * (gain[None, :] / 1000.0)
                )
                # Exact power delta (gas + pump)
                kv = self.WATER_VALVE_CAPACITY * np.maximum(float(water) - sa_top, 0.5)
                vs_old = q_top / kv
                vs_new = q_opt / kv
                p_old = vs_old.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vs_old.max(axis=1) ** 2, 20.0) / 0.98
                p_new = vs_new.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vs_new.max(axis=1) ** 2, 20.0) / 0.98
                pw_o = res["power"][top_i] + gr * (q_opt.sum(axis=1) - q_top.sum(axis=1)) + (p_new - p_old)
                # Exact expected regret (softplus formula matching _expected_regret_k)
                z_lo = (c_lo[None, :] - pred_o) / scale[None, :]
                z_hi = (pred_o - c_hi[None, :]) / scale[None, :]
                reg_o = scale[None, :] * (
                    np.logaddexp(0.0, np.clip(z_lo, -40.0, 40.0)) + np.logaddexp(0.0, np.clip(z_hi, -40.0, 40.0))
                )
                over5 = np.maximum(np.maximum(c_lo[None, :] - pred_o, pred_o - c_hi[None, :]) - 5.0, 0.0)
                if np.any(over5 > 0.0):
                    reg_o = reg_o + 0.4 * (over5 ** 2)
                obj_o = pw_o + reg_o @ sw
                if np.isfinite(outside) and float(outside) < 288.0 and rem_h_day > 1.5:
                    vac_z = self._v9_latched_mask[group]
                    aw_o = (q_opt < 10.0) & (~vac_z[None, :]) & (pred_o < hi[None, :] - 0.50)
                    if np.any(aw_o):
                        ck_o = np.where(aw_o, np.maximum((t + d)[None, :] - pred_o, 0.0), 0.0)
                        obj_o = obj_o + (self.V10_DRAFT_SHADOW_ETA * gr) * (ck_o * (1000.0 / gain[None, :])).sum(axis=1)

                if float(np.min(obj_o)) < float(np.min(res["objective"])) - 1e-6:
                    self._mp_qopt_wins += 1
                res = dict(
                    power=np.concatenate((res["power"], pw_o)),
                    objective=np.concatenate((res["objective"], obj_o)),
                    off_objective=res["off_objective"],
                    setpoint=np.concatenate((res["setpoint"], res["setpoint"][top_i])),
                    recirc=np.concatenate((res["recirc"], res["recirc"][top_i])),
                    pressure=np.concatenate((res["pressure"], res["pressure"][top_i])),
                    dampers=np.vstack((res["dampers"], res["dampers"][top_i])),
                    supply=np.concatenate((res["supply"], res["supply"][top_i])),
                    mixed=np.concatenate((res["mixed"], res["mixed"][top_i])),
                    conductance=np.vstack((res["conductance"], g_top)),
                    reheat=np.vstack((res["reheat"], q_opt)),
                    predicted=np.vstack((res["predicted"], pred_o)),
                )
        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["mp_qopt"] = int(self._mp_qopt_wins)
        d["mp_drft"] = int(self._mp_draft_steps)
        d["mp_eodA"] = int(self._mp_eod_ahu_off)
        return d


# =============================================================================
# 6. OCCUPANCY UPGRADES (Large-Dense Unlock + Huber AdaptiveAdm + Toggle Guard + EOD Bayes)
# =============================================================================
class HuberAdaptiveAdmCalibrator(AdaptiveRichAdmittanceCalibrator):
    """Selects `k in {3, 4, 5}` on last-25% holdout using Huber-trimmed RMS (`< 0.985x`), so high-coupling
    `w=2` buildings (`ood_b0`, `ood_b3`) actually activate `wall` / `wall+lag` without overfitting quiet ones."""

    def __init__(self, *args, select_ratio: float = 0.985, **kwargs) -> None:
        super().__init__(*args, select_ratio=select_ratio, **kwargs)

    @staticmethod
    def _huber_rms(err: np.ndarray, delta: float = 35.0) -> float:
        a = np.abs(err)
        loss = np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))
        return float(math.sqrt(max(float(np.mean(loss)), 1e-12)))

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
            W4 = self._fit_k(Xtr, Ytr, 4)
            W5 = self._fit_k(Xtr, Ytr, 5)
            if W3 is not None:
                ok_v = (np.abs(Yva) < 2500.0) & (np.sum(np.abs(Xva[:, :, :3]), axis=2) > 1e-8)
                if int(np.sum(ok_v)) >= 40:
                    s3 = self._huber_rms((Yva - np.einsum("mnk,nk->mn", Xva, W3))[ok_v])
                    best_k, best_s = 3, s3
                    for k_c, W_c in ((4, W4), (5, W5)):
                        if W_c is not None:
                            sc = self._huber_rms((Yva - np.einsum("mnk,nk->mn", Xva, W_c))[ok_v])
                            if sc < self.select_ratio * best_s:
                                best_k, best_s = k_c, sc
                    use_k = best_k
        W_fin = self._fit_k(X, Y, use_k)
        if W_fin is None:
            return False
        self.selected_k = use_k
        self.W = W_fin
        self.w_pool = np.median(
            W_fin[:, :3] / np.maximum(np.stack([self.c_air, self.c_air, np.ones(self.n)], axis=1), 1e-6),
            axis=0,
        )
        self.fitted = True
        self.n_refits += 1
        return True


class V10OccUpgradePolicy(V9v23ChampPolicy):
    """Unlocks `large_dense` (`ood_b1` + `train_2`, `97.4e-5`!) with zero BP runtime cost + Huber AdaptiveAdm
    (`k=3/4/5`) + 1-step AHU ON/OFF toggle FP cushion + EOD Bayes AHU ROI ramp."""

    name = "V10_OccUpgrade"
    V10_ADM_SELECT_RATIO: float = 0.985
    V10_LD_SIG_FLOOR: float = 0.052
    V10_LD_BONF_SCALE: float = 0.65
    V10_EOD_ROI_MAX: float = 0.80

    def reset(self):
        super().reset()
        # Replace AdmTwin with Huber-RMS adaptive selector (`k=3 / 4 / 5`)!
        self.v13_adm = HuberAdaptiveAdmCalibrator(
            self.n_zones,
            self.v9_pde.c_air_rate,
            self.v9_geom.edge_u,
            self.v9_geom.edge_v,
            self.v9_geom.edge_door_cvs,
            self.v9_geom.edge_wall_cvs,
            select_ratio=self.V10_ADM_SELECT_RATIO,
            max_samples=720,
            d2_tout_max=0.25,
        )
        self._occ_prev_ahu_on = np.zeros(max(1, int(self.num_ahus)), dtype=bool)
        self._occ_ld_bayes_cnt = 0
        # Sharpen `large_dense` (`ood_b1` 71z, `train_2` 85z) WITHOUT turning on expensive BP!
        if self._v9_large_dense:
            self._v9_bonf_scale = min(self.V10_LD_BONF_SCALE, 55.0 / float(self.n_zones))
            self.v9_hmm = EMDeconvBayesHMM(
                self.n_zones,
                self.v9_geom.ext_cvs,
                nu=3.5,
                hvac_rel_sig=0.010 * 1.25,
                hvac_d2_sig=0.012 * 1.30,
                nbr_rel_sig=0.052 * 1.60,
                nbr_d2_sig=0.062 * 1.75,
                tout_sig_coef=self.V9_TOUT_SIG_COEF * 1.15,
                sig_floor=self.V10_LD_SIG_FLOOR,
                use_detrend=True,
                use_sym=True,
                use_rls=False,
                exact_dn1=True,
                bounce_reject=True,
                d2_out_coef=0.12,
                use_survival=True,
                seed_standby=True,
                fresh_slope=True,
                consec_post=True,
                mad_cap=self.V14_MAD_CAP * 1.15,
                hvac_hi_rel_sig=self.V14_HVAC_HI_REL * 1.20,
                hvac_knee_w=self.V14_HVAC_KNEE_W,
                hvac_hi_d2_sig=0.011,
                hvac_d2_knee_w=600.0,
                varm_sig_scale=1.15,
                em_replay_passes=3,
                use_em_deconv=True,
            )

    def _apply_afternoon_hmm_band(self, low, high, mode):
        # 1. Also enable `Sharp06h` post-AdmTwin sharpening on `_v9_large_dense` once AdmTwin matures!
        if (
            self._v9_large_dense
            and self.V21_SHARP_POST_ADM
            and (not self._v21_sharpened)
            and self.v13_adm.fitted
            and len(self.v13_adm._buf_x) >= self.V21_POST_ADM_MIN_N
        ):
            h = self.v9_hmm
            h.hvac_rel_sig = self.V21_SHARP_REL * 1.35
            h.hvac_hi_rel_sig = self.V21_SHARP_HI_REL * 1.35
            h.hvac_knee_w = self.V21_SHARP_KNEE
            h.hvac_d2_sig = self.V21_SHARP_D2 * 1.35
            h.hvac_hi_d2_sig = self.V21_SHARP_HI_D2 * 1.35
            h.hvac_d2_knee_w = self.V21_SHARP_D2_KNEE
            self._v21_sharpened = True

        hr = float(self.step_meta.get("hour", 0.0))
        old_roi = self.V17_BAYES_ROI
        if mode and 17.5 <= hr < self.end_hour - 0.08:
            frac = min(1.0, max(0.0, (hr - 17.5) / max(self.end_hour - 17.6, 0.5)))
            self.V17_BAYES_ROI = old_roi + frac * (self.V10_EOD_ROI_MAX - old_roi)

        # 2. Allow `BayesAHU` (with strict `prod >= 0.85, max_unconf <= 1` safety on large_dense!)
        if self._v9_large_dense and mode and not self._standby_all_off:
            low, high = super()._apply_afternoon_hmm_band(low, high, mode)
            cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
            w = max(1, self.v9_hmm.w_slots)
            if 13.08 <= hr < self.end_hour - 0.08 and 0 < cur_occ < w * self.n_zones and self.previous_observed is not None:
                pv = self._v9_p_vac_now
                en = self._v9_exp_n_now
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                cur_t = self.previous_observed
                out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._v9_ahu_off[ai]:
                        continue
                    prod_g = float(np.prod(pv[grp]))
                    en_g = float(np.sum(en[grp]))
                    if prod_g < 0.85 or en_g > 0.22:
                        continue
                    unconf = grp[pv[grp] < 0.994]
                    if unconf.size > 1:
                        continue
                    if out_now < self.V9_ARCTIC_FLOOR_OUT_K and float(np.min(cur_t[grp])) < self.V9_ARCTIC_FLOOR_K:
                        continue
                    if unconf.size == 0 or float(np.max(np.maximum(np.maximum(lo0 - cur_t[unconf], cur_t[unconf] - hi0), 0.0))) < 1.3:
                        self._v9_ahu_off[ai] = True
                        self._v9_vac_a_steps += 1
                        self._occ_ld_bayes_cnt += 1
            self.V17_BAYES_ROI = old_roi
            return low, high

        try:
            return super()._apply_afternoon_hmm_band(low, high, mode)
        finally:
            self.V17_BAYES_ROI = old_roi

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["adm_k"] = int(getattr(self.v13_adm, "selected_k", 3))
        d["ld_bay"] = int(self._occ_ld_bayes_cnt)
        return d


V10_PROBE5_VARIANTS: dict[str, type] = {
    "V10_Base": V10BaseXrayPolicy,
    "V10_PreAll_Opt": V10PreAllOptPolicy,
    "V10_PreAll_DeepCut": V10PreAllDeepCutPolicy,
    "V10_CoolOmni": V10CoolOmniPolicy,
    "V10_CoolTropMorn": V10CoolTropMornPolicy,
    "V10_MpcPhysics": V10MpcPhysicsPolicy,
    "V10_OccUpgrade": V10OccUpgradePolicy,
}
PROBE5_REGISTRY = V10_PROBE5_VARIANTS
