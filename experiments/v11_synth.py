"""ThermoBalance V11 Synthesis Screen (`V11_Cand_A`, `V11_Cand_B`, `V11_Cand_C`).

Synthesizes ONLY the Probe 1 + X-Ray + Probe 2 verified zero-FP winners and exact root-cause fixes:
  1. `LiveThrottledBPBayesHMM` (`bp_min_dep_gap = 3`): eliminates `54%-60%` `b_bp_lag` erasure while
     cutting full BP calls by 33% (`40z denver_2 P95 < 15.0 ms`!).
  2. Probe-1/2-verified Zero-FP Faster `large_dense` (`em_replay_passes = 2, sig_floor = 0.056,
     bonf = 0.72`, post-`AdmTwin` `Sharp06h`, strict `BayesAHU` -> `85z denver_8 mean << V3_Ref`, `fp = 0`!).
  3. **Starved-Arctic Mon-Thu Afternoon Floor** (`291.2 K` in A/B, `292.2 K` in C): fixes V9's disabled
     `V9_ARCTIC_FLOOR_OUT_K = 150 K` ONLY on confirmed-starved AHUs (`hp_day >= 0.22` or `latedef >= 0.12`)
     when `out < 268 K` & Mon-Thu (`rem_to_start_h < 36 h`) — stops open-doorway cold bleed AND next-morning
     starved slab depletion on `ood_b4/fairbanks_1` & `ood_b0/minneapolis_1` while keeping 100% deep setbacks
     on Friday and all non-starved / cooling buildings!
  4. **Late-Afternoon Soft-Band Guard (`SoftLateOff`)**: tightens `V13_PVAC_SOFT = 0.925 (SB=0.85K)` and
     turns it OFF after `18:15` (or OFF everywhere in C) — eliminates `phoenix_5` `18:45-18:50` comfort bleed!
  5. **Building-Safe Day-2+ `ps_cut`-ONLY `PreClean`** (ZERO slab-starving `ps_fix`!, building-level guard
     `bldg_hp_max < 0.22` so `ood_b4` & `ood_b0` get `0` cuts!) + `06:10/06:15` holiday + `350 K` morning boiler.
  6. **Friday-Only Boiler Tank Drain** (`rem_to_start_h > 36 h` -> zero Mon-Thu next-morning re-charge tax!).
  7. **Safe Per-AHU `12h > 12 kW` `NF_Free` Gate + Safe `CoolClean`** (preserves exact V9 `1.24 / 1.09 / 294.08`
     on extreme `t_peak >= 308.5 K` deserts so `phoenix_5` has ZERO cold-comfort regression!).
  8. `V11_Cand_B` & `V11_Cand_C` also test `V13_USE_LAG = True` (`4-feat AdmTwin` adding `dt_prev`).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v16_plant import V9v16DesertTOUPolicy
from experiments.v11_probe2 import V11P2LiveBPPolicy


class V11CandAPolicy(V11P2LiveBPPolicy):
    """V11 Candidate A: LiveBP(`gap=3`) + ZeroFP `large_dense` + StarvedArcticFloor(`291.2K`) + SoftLateOff + SafePlant."""

    name = "V11_Cand_A"

    # 1. Faster 40z P95 & 85z mean
    V23_BP_MIN_DEP_GAP: int = 3
    V11_LD_SIG_FLOOR: float = 0.056
    V11_LD_BONF_SCALE: float = 0.72
    V11_LD_EM_PASSES: int = 2

    # 2. Starved-Arctic Mon-Thu Afternoon Floor (ONLY starved AHUs, out < 268 K, Mon-Thu!)
    V11_STARVED_ARCTIC_OUT_K: float = 268.0
    V11_STARVED_ARCTIC_FLOOR_K: float = 291.2
    V11_STARVED_FLOOR_HP_MIN: float = 0.22
    V11_STARVED_FLOOR_LD_MIN: float = 0.12

    # 3. Late-afternoon soft-band guard (kills `phoenix_5` 18:45-18:50 comfort bleed!)
    V13_PVAC_SOFT = 0.925
    V13_RISK_SOFT_MAX = 0.0022
    V13_SB_SOFT_K = 0.85
    V11_SOFT_CUTOFF_REM_H: float = 0.75  # disable soft band after 18:15 (low cur_occ amplification!)

    # 4. Building-safe Day-2+ `ps_cut`-ONLY PreClean (ZERO `ps_fix`!) + exact V9 `HP_DAY = 0.265 / 0.275`
    PREHEAT_TANK_TARGET_K = 350.0
    V11_STARVED_WATER_DEF_K: float = 0.35
    V11_WAKE_INIT_H: float = 2.35
    V11_WAKE_MIN_H: float = 1.35
    V11_WAKE_MAX_H: float = 3.75

    # 5. Friday-only Boiler Tank Drain (Mon-Thu keeps exact V9 defaults: 4.0h / 0.90 / 13.0 bar!)
    V11_FRI_DRAIN_WINDOW_H: float = 5.0
    V11_FRI_DRAIN_RATIO: float = 0.45
    V11_FRI_DRAIN_MAX_DP_BAR: float = 16.5
    V11_FRI_DRAIN_FINAL_H: float = 0.95

    # 6. Safe Per-AHU `12h > 12 kW` NF_Free + Safe CoolClean (exact V9 `1.24 / 1.09 / 294.08` on `t_peak >= 308.5`!)
    V11_NF_COOLDOWN_STEPS: int = 144
    V11_MILD_DESERT_PEAK_MIN_K: float = 307.0
    V11_MILD_DESERT_SWING_MIN_K: float = 5.2
    V11_MILD_DESERT_T_FLOOR: float = 294.30

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._ps_wake_h = np.full(na, self.V11_WAKE_INIT_H, dtype=np.float64)
        self._ps_s06_ema = np.zeros(na, dtype=np.float64)
        self._ps_s06_n = np.zeros(na, dtype=np.float64)
        self._ps_pre_on = np.zeros(na, dtype=np.int32)
        self._ps_pre_dp = np.zeros(na, dtype=np.float64)
        self._ps_prev_mode = False
        self._ps_cut = 0
        self._w350_steps = 0
        self._fri_drain = 0
        self._arc_floor_hits = 0
        self._v11_ahu_rh_step = np.full(na, -99999, dtype=np.int64)

    def _is_starved_ahu_for_floor(self, ai: int) -> bool:
        return bool(
            (self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= self.V11_STARVED_FLOOR_HP_MIN)
            or (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= self.V11_STARVED_FLOOR_LD_MIN)
        )

    def _is_any_starved_risk_for_cut(self, ai: int) -> bool:
        # Building-level guard: NEVER cut prestart on a building with ANY starved AHU (`ood_b4` / `ood_b0`)!
        ready_hp = self._ahu_hp_day_n >= 24
        if np.any(ready_hp) and float(np.max(np.where(ready_hp, self._ahu_hp_day_ema, 0.0))) >= 0.22:
            return True
        ready_ld = self._ahu_latedef_n >= 12
        if np.any(ready_ld) and float(np.max(np.where(ready_ld, self._ahu_latedef_ema, 0.0))) >= 0.08:
            return True
        if self._ahu_latedef_n[ai] >= 6 and self._ahu_latedef_ema[ai] >= 0.04:
            return True
        if self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.16:
            return True
        if self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] >= 10.0:
            return True
        if self._ps_s06_n[ai] >= 1 and self._ps_s06_ema[ai] <= -0.15:
            return True
        return False

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v11_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _band(self, obs, t):
        old_emp = self.EMPTY_CONFIRMATION_HOURS
        w_est = max(1, int(getattr(self.v9_hmm, "w_slots", 1)))
        n_slots = self.n_zones * w_est
        if n_slots >= 120:
            self.EMPTY_CONFIRMATION_HOURS = 1.0 / 6.0  # 06:10 (P < 0.0007)
        elif n_slots >= 60:
            self.EMPTY_CONFIRMATION_HOURS = 0.25       # 06:15 (P < 0.004)
        try:
            low, high, mode = super()._band(obs, t)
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
                    if sl < -0.06:
                        self._ps_wake_h[ai] = min(
                            self.V11_WAKE_MAX_H, self._ps_wake_h[ai] + 0.55 + 0.45 * min(-sl, 2.0)
                        )
                    elif sl >= 0.04 and self._ps_pre_dp[ai] < 8.5 and self._ps_pre_on[ai] >= 4:
                        self._ps_wake_h[ai] = max(self.V11_WAKE_MIN_H, self._ps_wake_h[ai] - 0.25)
            self._ps_pre_on.fill(0)
            self._ps_pre_dp.fill(0.0)
        self._ps_prev_mode = bool(mode)
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ch = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) and ch["run"] and np.any(ch["reheat"] > 50.0):
            ai = int(self.zone_ahu[group[0]])
            self._ps_pre_on[ai] += 1
            gap = np.maximum(float(water) - ch["supply"], 1.0)
            dp_n = min(20.0, float(np.max(ch["reheat"] / (self.WATER_VALVE_CAPACITY * gap)) ** 2))
            self._ps_pre_dp[ai] = max(self._ps_pre_dp[ai], dp_n)
        return ch

    def _apply_afternoon_hmm_band(self, low, high, mode):
        # Turn soft setback OFF late in the day (`hr >= end_hour - 0.75`) when `cur_occ` is small!
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        rem_close = float(self.end_hour) - hr
        old_soft = self.V13_PVAC_SOFT
        if rem_close <= self.V11_SOFT_CUTOFF_REM_H:
            self.V13_PVAC_SOFT = 1.000
        try:
            low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        finally:
            self.V13_PVAC_SOFT = old_soft

        # Starved-Arctic Mon-Thu Afternoon Floor: prevents doorway cold bleed & next-morning slab starvation!
        if self.V9_ENABLE_PDE_HMM and mode and (not self._standby_all_off) and self.V11_STARVED_ARCTIC_FLOOR_K > 275.0:
            out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
            is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
            if (not is_fri) and (out_now < self.V11_STARVED_ARCTIC_OUT_K):
                cur_t = self.previous_observed
                fl_k = float(self.V11_STARVED_ARCTIC_FLOOR_K)
                for ai, grp in enumerate(self.groups):
                    if not grp.size or not self._is_starved_ahu_for_floor(ai):
                        continue
                    below = low[grp] < fl_k - 1e-6
                    if np.any(below):
                        low[grp] = np.maximum(low[grp], fl_k)
                        self._arc_floor_hits += 1
                    if self._v9_ahu_off[ai] and cur_t is not None and float(np.min(cur_t[grp])) < fl_k + 0.20:
                        self._v9_ahu_off[ai] = False
                        self._arc_floor_hits += 1
        return low, high

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        if not (0.50 < rem_h <= 4.0) or not np.any(low > s_min + 1.0):
            return low, high

        req_raw, _, _ = self._estimate_recovery_steps(obs, t)
        new_low = low.copy()
        changed = False
        # Strictly Day-2+ AND strictly non-starved building+AHU: `ps_cut` ONLY (ZERO `ps_fix`!)
        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            if self._ps_s06_n[ai] < 1 or self._is_any_starved_risk_for_cut(ai):
                continue
            phys_min_h = float(np.max(req_raw[grp])) * 0.85 / 12.0 + 0.50
            eff_wake_h = max(float(self._ps_wake_h[ai]), min(phys_min_h, 3.5))
            if rem_h > eff_wake_h:
                new_low[grp] = s_min
                self._ps_cut += 1
                changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high

    def _water_target(self):
        # Friday-ONLY enhanced drain (before 55h weekend idle; Mon-Thu stays exact V9!)
        is_fri = self.plan_mode and float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
        old_w, old_r, old_dp = self.DRAIN_WINDOW_HOURS, self.DRAIN_ENERGY_RATIO, self.DRAIN_MAX_DP_BAR
        if is_fri:
            self.DRAIN_WINDOW_HOURS = self.V11_FRI_DRAIN_WINDOW_H
            self.DRAIN_ENERGY_RATIO = self.V11_FRI_DRAIN_RATIO
            self.DRAIN_MAX_DP_BAR = self.V11_FRI_DRAIN_MAX_DP_BAR
        try:
            tw = super()._water_target()
        finally:
            self.DRAIN_WINDOW_HOURS, self.DRAIN_ENERGY_RATIO, self.DRAIN_MAX_DP_BAR = old_w, old_r, old_dp

        if self.plan_mode and (not self._standby_all_off) and self.eb_active_reheat_w > 10.0 and self._active_q:
            hr = float(self._cur_hour)
            if float(self.start_hour) <= hr < float(self.start_hour) + 4.0 and self.previous_observed is not None:
                lo0 = float(self.comfort_band[0])
                act = ~self._v9_latched_mask
                if np.any(act) and float(np.min(self.previous_observed[act])) < lo0 - self.V11_STARVED_WATER_DEF_K:
                    if tw < 349.8:
                        self._w350_steps += 1
                    tw = 350.0
                    self.held_water_target = 350.0
                    self.maximum_water_target = max(self.maximum_water_target, 350.0)
                    return tw

            rem_h_day = (self.end_hour - hr) % 24.0
            if is_fri and tw > 310.5 and 0.0 < rem_h_day <= self.V11_FRI_DRAIN_FINAL_H:
                obs_tw = (
                    float(np.clip(self.water_target_observed, 310.0, 350.0))
                    if np.isfinite(self.water_target_observed)
                    else 340.0
                )
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                drain_min = float(
                    np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.V11_FRI_DRAIN_MAX_DP_BAR)) + 2.0)
                )
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                if obs_tw > drain_floor + 2.0:
                    self.tank_drain_steps += 1
                    self._fri_drain += 1
                    self.held_water_target = 310.0
                    return 310.0
        return tw

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        ai = int(self.zone_ahu[group[0]])
        if (int(self.step_count) - int(self._v11_ahu_rh_step[ai])) < self.V11_NF_COOLDOWN_STEPS:
            return None
        out = float(outside)
        if not math.isfinite(out):
            return None
        old_roi = self.V9_NF_ROI_NIGHT
        old_deep = self.V9_NF_ADAPTIVE_DEEP
        if out < 285.5 and self._peak_outside_est(out) < 300.5:
            self.V9_NF_ADAPTIVE_DEEP = False
            if not self.plan_mode:
                self.V9_NF_ROI_NIGHT = 2.05
        try:
            return super(V9v14ExactStackPolicy, self)._v9_try_night_flush(group, temperature, free, max_flow, outside)
        finally:
            self.V9_NF_ROI_NIGHT = old_roi
            self.V9_NF_ADAPTIVE_DEEP = old_deep

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        # Preserve EXACT V9 DesertDeep (`1.24 / 1.09 / 294.08`) on extreme `t_peak >= 308.5 K` deserts
        # (ZERO cold-comfort over-cooling on `phoenix_5`!), while unlocking warm `307.0-308.5 K` deserts
        # (`phoenix_7`) safely with `T_FLOOR = 294.30 K`!
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if sv is not None or has_heat or not np.isfinite(outside):
            return sv
        out = float(outside)
        hi0 = float(self.comfort_band[1])
        t_peak = self._peak_outside_est(out)
        if out >= hi0 - 1.5 and self.V11_MILD_DESERT_PEAK_MIN_K <= t_peak < self.V16_DESERT_PEAK_MIN_K:
            old_p, old_s, old_fl = self.V16_DESERT_PEAK_MIN_K, self.V16_DESERT_SWING_MIN_K, self.V16_DESERT_T_FLOOR
            self.V16_DESERT_PEAK_MIN_K = self.V11_MILD_DESERT_PEAK_MIN_K
            self.V16_DESERT_SWING_MIN_K = self.V11_MILD_DESERT_SWING_MIN_K
            self.V16_DESERT_T_FLOOR = self.V11_MILD_DESERT_T_FLOOR
            try:
                sv2 = V9v16DesertTOUPolicy._cooling_storage_v(self, group, t, d, gain, outside, has_heat, low)
                if sv2 is not None:
                    self._v17_active_tou_pmax = self.V16_DESERT_MAX_P_PA
                    self._v17_active_tou_floor = self.V11_MILD_DESERT_T_FLOOR
                    return sv2
            finally:
                self.V16_DESERT_PEAK_MIN_K, self.V16_DESERT_SWING_MIN_K, self.V16_DESERT_T_FLOOR = old_p, old_s, old_fl
        return None

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["ps_cut"] = int(self._ps_cut)
        d["w350"] = int(self._w350_steps)
        d["fri_dr"] = int(self._fri_drain)
        d["arc_fl"] = int(self._arc_floor_hits)
        return d


class V11CandBPolicy(V11CandAPolicy):
    """V11 Candidate B: `V11_Cand_A` + `V13_USE_LAG = True` (`4-feat AdmTwin` adding `dt_prev`)."""

    name = "V11_Cand_B"
    V13_USE_LAG = True


class V11CandCPolicy(V11CandBPolicy):
    """V11 Candidate C: `V11_Cand_B` + warmer `292.2 K` StarvedArcticFloor + `TANK_LEAD=8` + `SOFT=off`."""

    name = "V11_Cand_C"
    V11_STARVED_ARCTIC_FLOOR_K = 292.2
    TANK_LEAD_STEPS = 8
    V13_PVAC_SOFT = 1.000


V11_SYNTH_VARIANTS: dict[str, type] = {
    "V11_Cand_A": V11CandAPolicy,
    "V11_Cand_B": V11CandBPolicy,
    "V11_Cand_C": V11CandCPolicy,
}
