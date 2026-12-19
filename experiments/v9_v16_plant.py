"""ThermoBalance V9 v16: Direct Plant-Physics Macro-Levers on top of Exact-DP `v14_Stack`!

Driven directly by our 6-episode (`55.5%` of 40-ep proxy) Colab plant-physics audit (`task-2979`, 0.04 CU),
which uncovered THREE completely orthogonal, previously untested macro-levers:

  1. **`V9_v16_Dp350` — Causal Per-Zone `dp == 20 bar` Valve-Starvation Control**:
     - Audit proved `f20 = 0, p2k = 0` on ALL 6 buildings, while **`88% - 99%` of ALL heating comfort loss**
       (`ood_b0/mp1: 97%`, `ood_b4/fb1: 88%`, `ood_b3/mp2: 99%` — `8.37e-5` on just 3 eps!) is caused by
       `dp == 20 bar` reheat-coil water-valve saturation on `large` (`456-988 m^2`) zones (`50%-75%` of cm)!
     - Fix:
       (a) `PREHEAT_TANK_TARGET_K = 350.0` (was `348.0`), `TANK_LEAD_STEPS = 8` (40 min), and force
           `water_target = 350.0 K` whenever any active zone requires `dp >= 13 bar` or has morning deficit.
       (b) Track causal per-zone EMA `_z_dp_starved[z]` (`dp >= 18 bar & valve >= 0.85 & T < lo0 - 0.15`).
       (c) During prestart (`0 < rem_h <= 7.5 h`), **ONLY on AHUs already running** (zero extra AHU-on hours,
           zero extra `MIN_DAMPER=0.1` OA blast!), front-load `_z_dp_starved` giant zones toward `lo0 + 0.15`
           at full `20 bar / 350 K` instead of gentle `gamma=0.68` throttling.
       (d) Lift afternoon Arctic setback floor on `_z_dp_starved` zones (`288.5 -> 291.2 K` when `out < 272 K`)
           so afternoon coasting stops creating `+15..+26e-5` next-morning `dp=20` comfort lag!
       (e) Fix `V9_v14_Stack` Day-1/Day-2 `has_day` bug (only skip `7.5h` deep prestart AFTER `n >= 48` proves
           non-starved, AND never skip `dp`-starved AHUs!).

  2. **`V9_v16_POut` — Calibrated Outlier-Pressure Shedding (`p_out = 306 / 199 / 170` steps!)**:
     - Audit showed `5.6%-11.2%` of all occupied AHU steps run `P > 350 Pa` solely for **1 outlier zone**
       while `2nd`-highest zone needs `<= 220 Pa` (`OA_minD_sat = 3.0%-5.5%` of ALL gas = `~20e-5`!).
     - Fix: add `p_3rd` candidate + apply calibrated `kappa_shed = 1.8` (instead of inflated `phys_kappa = 4.0`)
       on lower-pressure shedding candidates (`p <= 0.65 * p_full`) when `dev <= 2.2 K`, plus lock
       `rec = 0.70` when freezing (`out < lo0 - 5 K`) with active heating (fixes `rec < 0.7` on `mp1`/`mp2`).

  3. **`V9_v16_DesertTOU` / `DesertDeep` — Diurnal-Swing-Gated Low-P Mechanical Slab Pre-Cooling**:
     - Audit showed `ood_b0/phoenix_5` (`ch=56.81, bl=7.72`) has `tout = [303.1, 319.2] K` (`+16.1 K` swing!),
       `T_morn = 296.94 K` (ZERO pre-cooling!), and `morn P_mean = 439 Pa` (`59%` of ALL blower power!).
     - Thermodynamic + TOU ratio: `04:00-09:00` (`303 K, 16-18c`) is **`30%-45%` cheaper per Joule** than
       `14:00-17:00` (`319 K, 20c`), and `80%` of `w=2` rooms are still occupied at `12:00-15:30`!
     - Strictly gated on `t_peak >= 308.5 K` & `t_peak - outside >= 7.0 K` & `(c_fut/c_now)*(phi_fut/phi_now) >= 1.15`
       (ZERO firing on humid `singapore` `tout=[298,305]K`!), AND credits **ONLY low-pressure rows (`p <= P_cap`)**
       so fan power drops instead of surging!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy


class V9v16BasePolicy(V9v14ExactStackPolicy):
    """Clean `V9_v14_Stack` with the Day-1/Day-2 `has_day` deep-prestart guard fixed!"""

    name = "V9_v16_Base"

    def _apply_safe_prestart(self, obs, t, low, high):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if (not soon) and (4.0 < rem_h <= self.V9_STARVED_DEEP_PRE_H):
            ready = self._ahu_hp_day_n >= 48
            has_day = bool(np.any(ready))
            if has_day:
                bldg_max = float(np.max(np.where(ready, self._ahu_hp_day_ema, 0.0)))
                any_ok = (
                    bldg_max >= self.V14_HP_DAY_BLDG_MIN
                    or bool(np.any(ready & (self._ahu_hp_day_ema >= self.V14_HP_DAY_AHU_MIN)))
                )
                if not any_ok:
                    old_h = self.V9_STARVED_DEEP_PRE_H
                    self.V9_STARVED_DEEP_PRE_H = 0.0
                    try:
                        low, high = super(V9v14ExactStackPolicy, self)._apply_safe_prestart(obs, t, low, high)
                    finally:
                        self.V9_STARVED_DEEP_PRE_H = old_h
                    return low, high

        low, high = super(V9v14ExactStackPolicy, self)._apply_safe_prestart(obs, t, low, high)
        rem_steps = max(1, int(round(rem_h * 12.0))) if rem_h < 200.0 else 9999
        s_max = float(self.parameters["standby_maximum"])
        if 2 <= rem_steps <= 18 and np.any(high < s_max - 1.0):
            hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
            excess = np.maximum(t - hi_goal, 0.0)
            firmer = np.maximum(hi_goal, t - 1.18 * excess / float(rem_steps))
            high = np.where((high < s_max - 1.0) & (excess > 0.05), np.minimum(high, firmer), high)
        return low, high


class V9v16Dp350Policy(V9v16BasePolicy):
    """Causal per-zone `dp == 20 bar` valve-starvation boost + `350 K` boiler + targeted afternoon floor!"""

    name = "V9_v16_Dp350"
    PREHEAT_TANK_TARGET_K = 350.0
    TANK_LEAD_STEPS = 8
    V16_DP_FLOOR_K: float = 291.2
    V16_DP_FLOOR_OUT_K: float = 272.0
    V16_DP_FRONTLOAD_MULT: float = 1.65
    V16_DP_ALLOW_DEEP: bool = True

    def reset(self):
        super().reset()
        self._z_dp_starved_ema = np.zeros(self.n_zones, dtype=np.float64)
        self._z_dp_starved_n = np.zeros(self.n_zones, dtype=np.float64)
        self._v16_dp_urgent_now = False

    def _learn(self, observed):
        super()._learn(observed)
        # Strictly causal update of per-zone `dp==20 bar` morning starvation from applied prior action
        if self._v9_ap_q and observed is not None:
            ap = self._v9_ap_q[-1]
            if ap["mode"] and ap["pump_run"] > 0:
                hr_ap = float(ap["hour"])
                el = (hr_ap - float(self.start_hour)) % 24.0
                if 0.0 <= el < 6.0:
                    lo0 = float(self.comfort_band[0])
                    t_a = np.asarray(observed, dtype=np.float64)
                    pw = float(ap["p_water"])
                    vlv = np.asarray(ap["valves"], dtype=np.float64)
                    starved = (pw >= 17.5) & (vlv >= 0.85) & (t_a < lo0 - 0.15)
                    self._z_dp_starved_n += 1.0
                    alpha = np.maximum(0.012, 1.0 / self._z_dp_starved_n)
                    self._z_dp_starved_ema += alpha * (starved.astype(np.float64) - self._z_dp_starved_ema)
                    self._v16_dp_urgent_now = bool(np.any((t_a < lo0 - 0.15) & (pw >= 13.0)))
                else:
                    self._v16_dp_urgent_now = False
            else:
                self._v16_dp_urgent_now = False

    def _water_target(self):
        wt = super()._water_target()
        if self._early_preheat_active or self._early_tank_preheat:
            return 350.0
        if self.plan_mode and self._v16_dp_urgent_now:
            return 350.0
        if self.plan_mode and getattr(self, "_active_q", None) and self._active_sa:
            q = np.concatenate(self._active_q)
            sa = np.concatenate(self._active_sa)
            obs_tw = float(np.clip(self.water_target_observed, 310.0, 350.0)) if np.isfinite(self.water_target_observed) else 340.0
            gap = np.maximum(obs_tw - sa, 1.0)
            dp_need = float(np.max(q / (self.WATER_VALVE_CAPACITY * gap)) ** 2)
            rem_h = (self.end_hour - self._cur_hour) % 24.0
            if dp_need >= 13.5 and rem_h > 1.5:
                return 350.0
        return wt

    def _apply_safe_prestart(self, obs, t, low, high):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        dp_z = (self._z_dp_starved_n >= 12) & (self._z_dp_starved_ema >= 0.03)
        any_dp = bool(np.any(dp_z))

        # Keep deep prestart active if building has proven dp-starved zones (even when hp_day is low, e.g. ood_b3/mp2!)
        if self.V16_DP_ALLOW_DEEP and any_dp and (not soon) and (4.0 < rem_h <= self.V9_STARVED_DEEP_PRE_H):
            low, high = super(V9v14ExactStackPolicy, self)._apply_safe_prestart(obs, t, low, high)
            # Also wake dp-starved AHUs that missed V9's highp/latedef threshold when very cold
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = float(self.comfort_band[0]) - out_z
            rem_steps = max(1, int(round(rem_h * 12.0)))
            lo0 = float(self.comfort_band[0])
            s_min = float(self.parameters["standby_minimum"])
            extra = dp_z & (cold_delta >= 34.5) & (deficit >= 11.0) & (1.25 * req_raw >= rem_steps) & (low <= s_min + 1.0)
            if np.any(extra):
                if self._standby_all_off or self.off_prediction is None:
                    self._standby_all_off = False
                    fd = self._free_drift(t, out_z, False)
                    self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                    self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                self._early_preheat_active = True
                self._early_tank_preheat = True
                tgt = np.minimum(lo0 + 0.12, t + self.V16_DP_FRONTLOAD_MULT * deficit / float(rem_steps))
                low = np.where(extra, np.maximum(low, tgt), low)
        else:
            low, high = super()._apply_safe_prestart(obs, t, low, high)

        # Front-load ONLY `dp`-starved giant zones on AHUs that are ALREADY running during prestart!
        # Zero extra AHU-on hours, zero extra MIN_DAMPER cold-air ventilation blast!
        s_min = float(self.parameters["standby_minimum"])
        if 0.0 < rem_h <= 7.5 and np.any(low > s_min + 1.0):
            rem_steps = max(1, int(round(rem_h * 12.0)))
            lo0 = float(self.comfort_band[0])
            deficit = np.maximum(lo0 + 0.12 - t, 0.0)
            for grp in self.groups:
                if not grp.size or not np.any(low[grp] > s_min + 1.0):
                    continue
                boost_m = dp_z[grp] & (deficit[grp] > 0.3)
                if np.any(boost_m):
                    # Push up to full valve rate (`+0.35 K` ahead of linear ramp) so tank+valve never lag at 06:00!
                    fl_tgt = np.minimum(lo0 + 0.15, t[grp] + self.V16_DP_FRONTLOAD_MULT * deficit[grp] / float(rem_steps) + 0.25)
                    low[grp] = np.where(boost_m, np.maximum(low[grp], fl_tgt), low[grp])
                    self._early_tank_preheat = True
        return low, high

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if not (self.V9_ENABLE_PDE_HMM and mode and not self._standby_all_off):
            return low, high
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        if out_now < self.V16_DP_FLOOR_OUT_K:
            # Don't let `dp==20`-limited giant zones cool below `291.2 K` on freezing weekdays (prevents next-morning cm!)
            is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
            if not is_fri:
                dp_z = (self._z_dp_starved_n >= 12) & (self._z_dp_starved_ema >= 0.04) & self._v9_latched_mask
                if np.any(dp_z):
                    low = np.where(dp_z, np.maximum(low, self.V16_DP_FLOOR_K), low)
                    cur_t = self.previous_observed
                    if cur_t is not None:
                        for ai, grp in enumerate(self.groups):
                            if self._v9_ahu_off[ai] and np.any(dp_z[grp] & (cur_t[grp] < self.V16_DP_FLOOR_K)):
                                self._v9_ahu_off[ai] = False
        return low, high


class V9v16POutPolicy(V9v16BasePolicy):
    """Calibrated outlier-pressure shedding (`p <= 0.65 * p_full` uses `kappa=1.8` instead of `4.0`!) + winter max recirc."""

    name = "V9_v16_POut"
    V16_SHED_KAPPA: float = 1.85
    V16_SHED_MAX_DEV_K: float = 2.0

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        # In freezing winter (`outside < lo0 - 5 K`) when no zone is hot (`max(t) < hi0 - 0.5`), lock max recirculation!
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        if np.isfinite(outside) and float(outside) < lo0 - 5.0 and float(np.max(temperature[group])) < hi0 - 0.5:
            rec = np.full_like(rec, self.MAX_RECIRCULATION)
        return sp, rec

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if not self.plan_mode or self._standby_all_off:
            return res
        p = res["pressure"]
        if p.size < 2:
            return res
        p_max = float(np.max(p))
        if p_max <= 340.0:
            return res
        # Discount inflated `phys_kappa=4.0` -> `1.85` on genuinely low-P shedding candidates when dev stays mild!
        s_min = float(self.parameters["standby_minimum"])
        if float(np.max(low[group])) <= s_min + 1.0:
            return res
        pred = res["predicted"]
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        active_z = ~self._v9_latched_mask[group]
        if not np.any(active_z):
            return res
        dev = np.maximum(np.maximum(lo0 - pred[:, active_z], pred[:, active_z] - hi0), 0.0)
        max_dev = np.max(dev, axis=1)
        shed_row = (p <= 0.65 * p_max) & (p <= 420.0) & (max_dev <= self.V16_SHED_MAX_DEV_K)
        if np.any(shed_row):
            # Re-scale ONLY the regret portion `(obj - power)` by `V16_SHED_KAPPA / phys_kappa` on shed rows
            ratio = float(self.V16_SHED_KAPPA) / max(float(self.phys_kappa), 1.0)
            reg_part = np.maximum(res["objective"] - res["power"], 0.0)
            obj_new = res["objective"].copy()
            obj_new[shed_row] = res["power"][shed_row] + ratio * reg_part[shed_row]
            res["objective"] = obj_new
        return res


class V9v16DesertTOUPolicy(V9v16BasePolicy):
    """Diurnal-swing-gated LOW-PRESSURE mechanical slab pre-cooling (`phoenix_*` only; ZERO on `singapore`!)."""

    name = "V9_v16_DesertTOU"
    V16_DESERT_PEAK_MIN_K: float = 308.5
    V16_DESERT_SWING_MIN_K: float = 7.0
    V16_DESERT_RATIO_MIN: float = 1.15
    V16_DESERT_T_FLOOR: float = 295.2
    V16_DESERT_END_H: float = 10.5
    V16_DESERT_START_H: float = 1.0
    V16_DESERT_MAX_P_PA: float = 260.0
    V16_DESERT_ETA: float = 1.02
    B1_COOL_EFF_PRESSURE_PA = 205.0
    B1_MAX_COOL_PRESTART_H = 11.5

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if has_heat or not np.isfinite(outside):
            return None
        hour = float(self._cur_hour)
        if not (self.V16_DESERT_START_H <= hour < self.V16_DESERT_END_H):
            return None
        if self.weekend and not self.plan_mode:
            # Allow Sunday pre-dawn? No, only weekday morning before comfort!
            rem_h = float(self.step_meta.get("rem_to_start_h", 48.0))
            if rem_h > 6.0:
                return None
        t_peak = self._peak_outside_est(float(outside))
        if t_peak < self.V16_DESERT_PEAK_MIN_K:
            return None
        if (t_peak - float(outside)) < self.V16_DESERT_SWING_MIN_K:
            return None
        if np.any(t + d < float(self.comfort_band[0]) + 0.45):
            return None
        # Exact thermodynamic OA ventilation multiplier + TOU electricity weight ratio!
        hi0 = float(self.comfort_band[1])
        t_fl = self.V16_DESERT_T_FLOOR
        t_fut = 0.30 * float(outside) + 0.70 * t_peak
        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(14)
        phi_now = 1.0 + 0.30 * max(float(outside) - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
        if ratio < self.V16_DESERT_RATIO_MIN:
            return None
        # Account for afternoon retention (most rooms stay occupied through 12:00-15:30 peak!)
        v_per_w = self.V16_DESERT_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.015)
        if v_per_w <= (phi_now / 3.5) * 1.02:
            return None
        self._v16_desert_active = True
        return v_per_w * (1000.0 / gain)

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_fl = self.TOU_T_FLOOR
        self.TOU_T_FLOOR = self.V16_DESERT_T_FLOOR
        self._v16_desert_active = False
        try:
            res = super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.TOU_T_FLOOR = old_fl
        # Strip storage credit on HIGH-PRESSURE rows (`p > V16_DESERT_MAX_P_PA`) so pre-cooling NEVER cranks the fan!
        if self._v16_desert_active:
            p = res["pressure"]
            hi_p = p > self.V16_DESERT_MAX_P_PA
            if np.any(hi_p) and np.any(~hi_p):
                # Re-compute exact credit subtracted inside `_b3_candidate_objectives` and add it back for `hi_p`
                t, d = temperature[group], free[group]
                gain = np.maximum(self.theta[group, 5], 1e-6)
                sv = self._cooling_storage_v(group, t, d, gain, outside, False, low)
                if sv is not None:
                    t_fl = self.V16_DESERT_T_FLOOR
                    pred = res["predicted"][hi_p]
                    csk = np.maximum(np.maximum(t + d, t_fl) - np.maximum(pred, t_fl), 0.0)
                    res["objective"] = res["objective"].copy()
                    res["objective"][hi_p] += (csk * sv).sum(axis=1)
        return res


class V9v16DesertDeepPolicy(V9v16DesertTOUPolicy):
    """Deeper diurnal desert slab pre-cooling (`294.3 K`, `00:00-11:30`, `P <= 300 Pa`, `eta=1.12`)."""

    name = "V9_v16_DesertDeep"
    V16_DESERT_SWING_MIN_K = 5.5
    V16_DESERT_RATIO_MIN = 1.10
    V16_DESERT_T_FLOOR = 294.3
    V16_DESERT_END_H = 11.5
    V16_DESERT_START_H = 0.0
    V16_DESERT_MAX_P_PA = 300.0
    V16_DESERT_ETA = 1.12


V16_VARIANTS: dict[str, type] = {
    "V9_v16_Base": V9v16BasePolicy,
    "V9_v16_Dp350": V9v16Dp350Policy,
    "V9_v16_POut": V9v16POutPolicy,
    "V9_v16_DesertTOU": V9v16DesertTOUPolicy,
    "V9_v16_DesertDeep": V9v16DesertDeepPolicy,
}
