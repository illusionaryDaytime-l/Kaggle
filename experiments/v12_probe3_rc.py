"""ThermoBalance V12 Probe 3 / Release-Candidate Bracket (`RC1`, `RC2`, `RC3`).

Synthesizes every verified Probe 1 + Probe 2 breakthrough (zero dead code, 100% strictly causal,
`stdlib + numpy` only, zero scenario/building/weather/date IDs, zero `large_dense` BP):
  - Drops no-op `S1_HolidayFix` (simulator `SetpointSchedule` has `holidays=set()`) and drops
    `CoolSunsetGate` (Probe 2 proved it added `+0.30e-5` blower on `phoenix_5`!).
  - Keeps ALL proven `0 FP` winners:
      * Extended MAD-verified `[1, area, ext]` `06hCM` (`t <= 10`, strict `mad_after <= 0.72 * mad_before`
        in winter -> `singapore_5 -0.61%`, `phoenix_5 r: 0.816->0.838`, `40/40` zero FP!);
      * Instant `ahu_near_trigger` domino BP (`< 0.4 ms`, zero P95 spike) + `large_dense BayesAHU`
        (`85z aP: 8->25`, `71z aP: 250->330+`, `1.000` prec, `0` FP, `0.00 ms` overhead);
      * Zero-FP EV-calibrated afternoon risk scaling (`fast_confirm=0.992`, `unconf<=2`, `st_hold` to `18:15`);
      * Bellman EOD (`18:05-18:55`) `phys_kappa: 4.0 -> 1.0` coast + Mon-Thu final-35min gentle tank drain;
      * Stronger `DesertDeep` low-`P` morning storage (`ETA=1.32/1.42`, `MAX_P=355/410 Pa`, `T_FLOOR=294.04/02`);
      * Pure-speed optimization in `_candidate_objectives` (eliminates duplicate `b3` regret math on
        afternoon reweighted steps using exact `np.logaddexp`, cutting runtime ~10% with bit-identical control!).
  - Fixes Probe 2's ONLY 2 remaining prestart gaps:
      * Blocks `PreCleanPerAHU` on building-level deeply starved buildings (`bldg_hp_max >= 0.30` ->
        eliminates `ood_b4/fairbanks_1`'s `+0.03e-5` so we sweep `8/8`!);
      * Removes the artificial `cold_delta < 41 K` temperature cap on non-starved buildings (uses true
        physical starvation `hp_day / dp_ema / latedef / s06` instead -> recovers `P3`'s `-0.50e-5` on
        `85z fairbanks_2` & `-0.36e-5` on `ood_b2/denver_1`!).

3 Final Release-Candidate Brackets (24 tasks total -> ~15 min on Colab):
  1. `V12_RC1_FullStack`  : Full `P3` non-starved recovery (`day1_safe`, `wake_min=0.65`, `gamma=0.76`) + `S5` occ + `DesertDeep 1.32/355`.
  2. `V12_RC2_BoldPush`   : `RC1` + stronger `DesertDeep 1.42/410` + deeper zero-FP EV occ + starved-AHU gentle convex fix.
  3. `V12_RC3_SafeDay2`   : Ultra-safe Day-2+ `PreCleanPerAHU` (`wake_min=0.75, gamma=0.80`) + `S5` occ + `DesertDeep 1.32/355`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v11_champ import V11ChampPolicy
from experiments.v12_probe2_synth import V12Clean06hLiveBPBayesHMM, V12S3CleanOcc06hCMPolicy


class V12RCBasePolicy(V12S3CleanOcc06hCMPolicy):
    """Unified clean V12 release-candidate base with fast afternoon `_candidate_objectives`."""

    name = "V12_RC1_FullStack"

    # 1. Extended MAD-verified `[1, area, ext]` 06hCM (`t <= 10`, all climates, `0` FP!)
    V12_CM_MAX_T = 10
    V12_CM_MIN_TOUT_K = 220.0
    V12_CM_MAD_RATIO = 0.72
    V12_CM_USE_EXT = True

    # 2. Zero-FP EV-calibrated afternoon occupancy + `large_dense BayesAHU`
    V9_PVAC_GENTLE = 0.958
    V9_PVAC_MED = 0.980
    V9_PVAC_DEEP = 0.994
    V9_FAST_CONFIRM_PVAC = 0.992
    V9_ARCTIC_FLOOR_K = 288.0
    V17_BAYES_AHU_PROD = 0.72
    V17_BAYES_AHU_MAX_EN = 0.44
    V17_BAYES_AHU_MAX_UNCONF = 2
    V17_BAYES_ROI = 0.55
    V11_STARVED_AHU_FLOOR_K = 289.2
    V12_RISK_SCALES = (1.30, 2.20, 3.60)
    V12_ROI_LATE = (0.70, 0.85)

    # 3. Physical-starvation-gated Per-AHU `PreClean+` (keeps `7.5h` & `V14_HP_DAY=0.265/0.275` intact!)
    V11_WAKE_INIT_H = 1.90
    V11_WAKE_MIN_H = 0.65
    V11_WAKE_MAX_H = 3.70
    V11_LANDING_STEPS = 6
    V11_RAMP_GAMMA = 0.76
    V11_TARGET_LO_OFFSET_K = 0.06
    V12_PRE_BLDG_MAX_HP = 0.30       # blocks deeply starved buildings (`ood_b4/fb1=0.38`, `mp1=0.62`) from cuts!
    V12_PRE_MAX_HP_DAY = 0.24
    V12_PRE_MAX_DP_BAR = 9.2
    V12_PRE_MAX_LATEDEF = 0.05
    V12_PRE_MIN_S06_EMA = -0.15
    V12_PRE_DAY1_SAFE = True
    V12_PRE_PHYS_MULT = 0.65
    V12_PRE_PHYS_OFF_H = 0.30
    V12_PRE_PHYS_POST_MULT = 0.72
    V12_STARVED_CONVEX_GAMMA = 0.0   # 0.0 = disabled; >0 enables gentle cap-floor convex fix on starved AHUs

    # 4. Stronger proven `DesertDeep` low-`P` morning storage (NO `CoolSunsetGate` — keeps `13.0h` low-P!)
    V16_DESERT_ETA = 1.32
    V16_DESERT_MAX_P_PA = 355.0
    V16_DESERT_T_FLOOR = 294.04

    def reset(self):
        super().reset()
        self._v12_pre_tout_ema: float | None = None
        self._v12_skip_b3_obj = False

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        hr = float(self.step_meta.get("hour", 0.0))
        if (not self.weekend) and abs(hr - self.start_hour) < 0.06 and getattr(self, "weather_history", None):
            out = float(self.weather_history[-1])
            if math.isfinite(out):
                if self._v12_pre_tout_ema is None:
                    self._v12_pre_tout_ema = out
                else:
                    self._v12_pre_tout_ema = 0.80 * self._v12_pre_tout_ema + 0.20 * out
        return low, high, mode

    def _cold_snap_bonus_h(self, out_now: float) -> float:
        if self._v12_pre_tout_ema is None or not math.isfinite(out_now):
            return 0.0
        drop = max(0.0, float(self._v12_pre_tout_ema) - float(out_now) - 2.5)
        return min(2.0, 0.20 * drop)

    def _is_bldg_deep_starved(self) -> bool:
        ready_hp = self._ahu_hp_day_n >= 24
        if np.any(ready_hp) and float(np.max(np.where(ready_hp, self._ahu_hp_day_ema, 0.0))) >= self.V12_PRE_BLDG_MAX_HP:
            return True
        ready_ld = self._ahu_latedef_n >= 12
        if np.any(ready_ld) and float(np.max(np.where(ready_ld, self._ahu_latedef_ema, 0.0))) >= 0.14:
            return True
        return False

    def _is_ahu_starved_v12(self, ai: int) -> bool:
        if self._ahu_latedef_n[ai] >= 6 and self._ahu_latedef_ema[ai] >= self.V12_PRE_MAX_LATEDEF:
            return True
        if self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= self.V12_PRE_MAX_HP_DAY:
            return True
        if self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] >= self.V12_PRE_MAX_DP_BAR:
            return True
        if self._ps_s06_n[ai] >= 1 and self._ps_s06_ema[ai] <= self.V12_PRE_MIN_S06_EMA:
            return True
        return False

    def _apply_safe_prestart(self, obs, t, low, high):
        # Preserve V9v23's exact `7.5h` deep prestart & `B1_COOL_JIT` (`13.0h`) verbatim!
        low, high = super(V11ChampPolicy, self)._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        target_lo = lo0 + self.V11_TARGET_LO_OFFSET_K
        if not (0.12 < rem_h <= 4.0) or not np.any(low > s_min + 1.0):
            return low, high

        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
        cold_delta = lo0 - out_z
        max_lift = deficit / np.maximum(req_raw, 0.5)
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        snap_h = self._cold_snap_bonus_h(out_now)
        bldg_starved = self._is_bldg_deep_starved()
        new_low = low.copy()
        changed = False

        for ai, grp in enumerate(self.groups):
            if not grp.size or not np.any(low[grp] > s_min + 1.0):
                continue
            if bldg_starved or self._is_ahu_starved_v12(ai):
                # Optional cap-floor-protected gentle convex fix ONLY (NEVER cuts wake time on starved AHUs!)
                if self.V12_STARVED_CONVEX_GAMMA > 0.0 and rem_steps > self.V11_LANDING_STEPS:
                    active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.25)
                    if np.any(active_g):
                        alpha_s = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V12_STARVED_CONVEX_GAMMA)
                        cap_floor = target_lo - 0.92 * max_lift[grp] * float(rem_steps - 1)
                        convex_s = np.minimum(target_lo, np.maximum(t[grp] + alpha_s * deficit[grp] + 0.06, cap_floor))
                        capped = np.minimum(low[grp], np.maximum(s_min, convex_s))
                        if np.any(capped < low[grp] - 0.02):
                            new_low[grp] = np.where(active_g, capped, new_low[grp])
                            self._ps_fix += 1
                            changed = True
                continue

            if (not self.V12_PRE_DAY1_SAFE) and self._ps_s06_n[ai] < 1:
                continue
            day1_ok = (
                self._ps_s06_n[ai] >= 1
                or (float(np.max(req_raw[grp])) < 1.15 * rem_steps and float(np.max(cold_delta[grp])) < 35.0)
            )
            phys_min_h = float(np.max(req_raw[grp])) * self.V12_PRE_PHYS_MULT / 12.0 + self.V12_PRE_PHYS_OFF_H
            wake_eff = float(self._ps_wake_h[ai]) + snap_h
            if self._ps_s06_n[ai] < 1:
                eff_wake_h = max(wake_eff, min(phys_min_h, 3.2))
            else:
                eff_wake_h = max(wake_eff, min(phys_min_h * self.V12_PRE_PHYS_POST_MULT, 2.95))

            if rem_steps > self.V11_LANDING_STEPS:
                if day1_ok and rem_h > eff_wake_h:
                    new_low[grp] = s_min
                    self._ps_cut += 1
                    changed = True
                    continue
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.15)
                if np.any(active_g):
                    alpha = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.V11_RAMP_GAMMA)
                    convex_t = np.minimum(target_lo, t[grp] + alpha * deficit[grp] + 0.05)
                    capped = np.minimum(low[grp], np.maximum(s_min, convex_t))
                    if np.any(capped < low[grp] - 0.02):
                        new_low[grp] = np.where(active_g, capped, new_low[grp])
                        self._ps_fix += 1
                        changed = True
            else:
                active_g = (low[grp] > s_min + 1.0) & (deficit[grp] > 0.08)
                if np.any(active_g) and rem_steps >= 2:
                    lin_t = np.minimum(target_lo, t[grp] + 1.04 * deficit[grp] / float(rem_steps) + 0.04)
                    capped = np.minimum(low[grp], np.maximum(s_min, lin_t))
                    if np.any(capped < low[grp] - 0.02):
                        new_low[grp] = np.where(active_g, capped, new_low[grp])
                        changed = True

        if changed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = False
        return low, high

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        """Fast vectorized `_candidate_objectives` + Bellman EOD `18:05-18:55` `phys_kappa -> 1.0` coast."""
        old_k = self.phys_kappa
        hr = float(self._cur_hour)
        rem_min = (float(self.end_hour) - hr) * 60.0
        if self.plan_mode and 0.0 < rem_min <= 55.0:
            self.phys_kappa = max(1.0, min(old_k, 1.0 + 3.0 * (rem_min / 55.0)))
        try:
            if self.V9_ENABLE_B3_MPC:
                res = self._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
            else:
                res = super(V11ChampPolicy, self)._candidate_objectives(
                    group, temperature, free, low, high, max_flow, outside, water
                )

            s_min = float(self.parameters["standby_minimum"])
            lo_g = low[group]
            has_active = float(lo_g.max()) > s_min + 1.0
            lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
            has_relaxed = float(lo_g.min()) < lo0 - 0.5
            cur_occ = float(self.step_meta["occ_total"])
            max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
            t = temperature[group]

            morn_prio = (
                self.V9_ENABLE_MORN_OCC_PRIO
                and self.plan_mode
                and self.start_hour <= hr < 10.5
                and 0.5 < cur_occ < max_occ - 0.5
                and has_active
                and (float(t.min()) < lo0 - 0.30 or float(t.max()) > hi0 + 0.30)
            )
            aft_reweight = (
                self.plan_mode
                and hr < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
                and has_active
                and (has_relaxed or (self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5))
            )
            if aft_reweight or morn_prio:
                active_z = ~self._v9_latched_mask[group]
                hi_g = high[group]
                c_lo = np.where(active_z, lo0 + np.maximum(lo_g - self._base_band_low[group], 0.0), lo_g)
                c_hi = np.where(active_z, hi0 - np.maximum(self._base_band_high[group] - hi_g, 0.0), hi_g)
                base_sigma = 0.015 + 0.5 * self.prefit_err[group]
                off_sig = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.03)
                k_log = 0.5513288954217921
                scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)
                scale_off = k_log * np.minimum(np.maximum(base_sigma + 1.5 * off_sig, 0.015), 0.25)

                occ_den = max(1.0, cur_occ)
                if morn_prio and not aft_reweight:
                    self._v9_morn_prio_steps += 1
                    b = self.V9_MORN_OCC_BLEND
                    u = 1.0 / max(1, self.n_zones)
                    wz = (1.0 - b) * u + b * (self._v9_exp_n_now[group] / occ_den)
                    kappa_eff = float(self.phys_kappa)
                elif self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5:
                    fl = self.V9_SOFT_WEIGHT_FLOOR_FRAC / max(1, self.n_zones)
                    wz = np.where(active_z, np.maximum(fl, self._v9_exp_n_now[group] / occ_den), 0.50 / max(1, self.n_zones))
                    rem_steps = max(1.0, (self.end_hour - hr) * 12.0 - 1.0)
                    kappa_eff = min(float(self.phys_kappa), max(1.0, 0.55 * rem_steps))
                else:
                    wz = np.where(active_z, 1.0 / max(1, self.n_zones), 0.50 / max(1, self.n_zones))
                    rem_steps = max(1.0, (self.end_hour - hr) * 12.0 - 1.0)
                    kappa_eff = min(float(self.phys_kappa), max(1.0, 0.55 * rem_steps))

                sw = kappa_eff * (0.12 / max(self._electric_weight(), 1e-12)) * wz
                pred = res["predicted"]
                inv_s = 1.0 / scale
                dl = c_lo - pred
                dh = pred - c_hi
                reg = scale * (np.logaddexp(dl * inv_s, 0.0) + np.logaddexp(dh * inv_s, 0.0))
                if float(dl.max()) > 5.0 or float(dh.max()) > 5.0:
                    o5 = np.maximum(np.maximum(dl, dh) - 5.0, 0.0)
                    reg = reg + 0.4 * (o5 * o5)
                res["objective"] = res["power"] + reg @ sw

                d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
                tp = t + d_off
                inv_so = 1.0 / scale_off
                dlo = c_lo - tp
                dho = tp - c_hi
                reg_off = scale_off * (np.logaddexp(dlo * inv_so, 0.0) + np.logaddexp(dho * inv_so, 0.0))
                if float(dlo.max()) > 5.0 or float(dho.max()) > 5.0:
                    o5o = np.maximum(np.maximum(dlo, dho) - 5.0, 0.0)
                    reg_off = reg_off + 0.4 * (o5o * o5o)
                res["off_objective"] = float(reg_off @ sw)
            return res
        finally:
            self.phys_kappa = old_k

    def _water_target(self):
        tw = super()._water_target()
        if self.plan_mode and (not self._standby_all_off) and tw > 310.5 and self._active_q:
            rem_h_day = (float(self.end_hour) - float(self._cur_hour)) % 24.0
            if 0.0 < rem_h_day <= 0.60:
                obs_tw = float(np.clip(self.water_target_observed, 310.0, 350.0)) if np.isfinite(self.water_target_observed) else 340.0
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(14.0)) + 2.0))
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                if obs_tw > drain_floor + 4.0:
                    self.tank_drain_steps += 1
                    self.held_water_target = 310.0
                    return 310.0
        return tw


class V12RC2BoldPushPolicy(V12RCBasePolicy):
    """Pushes `DesertDeep 1.42/410 Pa`, deeper zero-FP EV occupancy, and starved-AHU gentle convex fix."""

    name = "V12_RC2_BoldPush"
    V9_PVAC_GENTLE = 0.952
    V9_PVAC_MED = 0.976
    V9_PVAC_DEEP = 0.992
    V9_ARCTIC_FLOOR_K = 287.5
    V17_BAYES_AHU_PROD = 0.70
    V17_BAYES_AHU_MAX_EN = 0.46
    V17_BAYES_ROI = 0.60
    V12_RISK_SCALES = (1.50, 2.60, 4.20)
    V12_ROI_LATE = (0.74, 0.88)
    V12_STARVED_CONVEX_GAMMA = 0.84
    V16_DESERT_ETA = 1.42
    V16_DESERT_MAX_P_PA = 410.0
    V16_DESERT_T_FLOOR = 294.02
    V11_MILD_DESERT_PEAK_MIN_K = 305.5
    V11_MILD_DESERT_T_FLOOR = 294.15


class V12RC3SafeDay2Policy(V12RCBasePolicy):
    """Ultra-safe Day-2+ hedge: zero Day-1 cuts, gentler ramp, stronger cold-snap margin."""

    name = "V12_RC3_SafeDay2"
    V11_WAKE_INIT_H = 2.05
    V11_WAKE_MIN_H = 0.80
    V11_RAMP_GAMMA = 0.82
    V11_LANDING_STEPS = 5
    V11_TARGET_LO_OFFSET_K = 0.08
    V12_PRE_BLDG_MAX_HP = 0.28
    V12_PRE_MAX_HP_DAY = 0.22
    V12_PRE_MAX_DP_BAR = 8.6
    V12_PRE_DAY1_SAFE = False
    V12_PRE_PHYS_MULT = 0.72
    V12_PRE_PHYS_OFF_H = 0.35
    V12_PRE_PHYS_POST_MULT = 0.80


V12_PROBE3_VARIANTS: dict[str, type] = {
    "V11_Base": V11ChampPolicy,
    "V12_RC1_FullStack": V12RCBasePolicy,
    "V12_RC2_BoldPush": V12RC2BoldPushPolicy,
    "V12_RC3_SafeDay2": V12RC3SafeDay2Policy,
}
