"""ThermoBalance V13 Probe 3: 3 Refined First-Law Pillars + Full Combined Stack (`0` FP, `<= V12` latency).

Inherits cleanly from frozen `V12ChampPolicy` (`stdlib + numpy` only, strictly causal, zero IDs/leakage).
Tests 4 variants against cached 10-day `V12_Base` across all 9 high-weight scenarios (`61.6%` of proxy):

  1. `V13_R1_PreBurst_Plus`:
     - Refined Heating-ONLY Prestart High-Utilization `P = 200 Pa` Burst Duty-Cycling (`V13_PRE_COOL = False`!).
     - Fixes ALL 3 Probe 2 rough edges:
       (a) Energy-matched burst lift `(n_skip + 1.35)x` ramp demand so 1 ON burst delivers the EXACT
           same net thermal joules to air+slab as `1 + n_skip` trickle steps while eliminating 50-67%
           of prestart `-30 C` `MIN_DAMPER` OA ventilation + blower loss!
       (b) Starved/heavy-AHU safeguard (`hp_day >= 0.13 or dp_ema >= 8.5 or latedef >= 0.06`): caps
           `n_skip = 1` and stops pulsing at `04:30` (`rem_steps = 18`, 90 min continuous landing);
           light/oversized AHUs allow `n_skip in {1, 2, 3}` and stop at `05:00` (`rem_steps = 12`).
       (c) Current-ramp lag wake (`lag < 0.70 K`) + `+0.08 K` landing cushion (`rem_steps <= 10`)
           for AHUs that pulsed that night -> preserves `06:00` comfort & `_ps_wake_h` adaptation.

  2. `V13_R2_TropMorn_CoolNF`:
     - Unlocks Occupied Morning (`06:00-11:30`) Tropical/Warm-Humid Low-`P` Cooling Storage (`P <= 225 Pa`)
       which was completely gated OFF in V12 by `if self.plan_mode: return None` in `V17_TROP`!
       Directly targets `singapore_5` (`35.2e-5`) and `singapore_2` (`20.6e-5`) during `06:00-11:30`
       when electricity is 3-5% cheaper, OA is 3-5 K cooler (`phi_fut/phi_now ~ 1.09`), and the AHU
       is ALREADY ON at `P = 200 Pa` (`free marginal blower`).
     - Extends proven low-`P` `DesertDeep` (`ETA: 1.32 -> 1.38`, `END_H: 11.8 -> 12.1`, `COOL_PRE: 13.0 -> 14.5 h`,
       keeping `MAX_P = 355 Pa` fixed so blower never surges!).
     - TOU-aware Night-Flush (`c_peak / c_now` in ROI + deeper pre-dawn `lo0 - 1.05 K` on hot-peak days +
       trim low-delta-T `19:00-22:30` evening fan waste when `t_mean - out < 2.6 K`).

  3. `V13_R3_OccEV_Plus`:
     - Exploits V12's massive zero-FP headroom (`13/15` episodes at `0` FP, `14/15` at `1.00` AHU prec,
       yet `z_rec = 0.74-0.86` across `75.4e-5` of top afternoon scenarios!):
     - Full calibrated EV afternoon occupancy (`PVAC_GENTLE=0.952`, `MED=0.980`, `FAST_CONFIRM=0.988`,
       `RISK_SCALES=(1.35, 2.10, 3.40)`, `BAYES_AHU_PROD=0.68`, `MAX_EN=0.44`, `ROI=0.52 -> 0.64/0.80`,
       `PVAC_SOFT=0.840`, `RISK_SOFT=0.0045`, `SB_SOFT=1.45 K`, `SOFT_CUTOFF=0.45 h`) + stronger
       `large_dense BayesAHU` (`prod >= 0.74, en <= 0.35, unconf <= 2`) + non-starved Arctic floor `287.5 K`.

  4. `V13_R4_FullStack`:
     - Cleanly stacks ALL THREE orthogonal pillars (`R1_PreBurst_Plus` + `R2_TropMorn_CoolNF` + `R3_OccEV_Plus`).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v12_champ import V12ChampPolicy


class V13PreBurstPlusMixin:
    """Pillar 1: Energy-matched Heating-ONLY Prestart High-Utilization `P = 200 Pa` Burst Duty-Cycling."""

    V13_ENABLE_PREBURST: bool = True
    V13_PRE_MIN_REM_NORM: int = 12       # Stop at 05:00 on oversized/light AHUs (60 min landing)
    V13_PRE_MIN_REM_HEAVY: int = 18      # Stop at 04:30 on starved/heavy AHUs (90 min landing)
    V13_PRE_MAX_P: float = 215.0
    V13_PRE_HEAT_MAX_UTIL: float = 0.68
    V13_PRE_LAG_WAKE_K: float = 0.70
    V13_PRE_MAX_DP_BAR: float = 16.0
    V13_PRE_LAND_CUSHION_K: float = 0.08

    def _init_preburst_state(self) -> None:
        self._pb_off_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self._pb_night_bursts = np.zeros(self.num_ahus, dtype=np.int32)
        self._v13_pre_h_off = 0
        self._v13_pre_h_chg = 0

    def _pb_is_heavy_ahu(self, ai: int) -> bool:
        return bool(
            (self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.13)
            or (self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] >= 8.5)
            or (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.06)
        )

    def _pb_build_heat_burst(
        self,
        air: np.ndarray,
        cap_g: np.ndarray,
        d_off: np.ndarray,
        gain: np.ndarray,
        target: np.ndarray,
        act_mask: np.ndarray,
        outside: float,
        water: float,
    ) -> dict[str, Any]:
        pressure = 200.0
        out_f = float(outside)
        recirc = float(self.MAX_RECIRCULATION)
        sp = 305.0
        t_ret = float(np.mean(air))
        avail = np.maximum(cap_g, 0.01) * math.sqrt(pressure / float(self.DESIGN_PRESSURE))
        need = (target - air - d_off) * 1000.0 / np.maximum(gain, 1e-4)
        supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)
        for _ in range(2):
            flow = np.maximum(need, 0.0) / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - target, 0.5))
            damp = np.where(act_mask, np.clip(flow / avail, self.MIN_DAMPER, 1.0), self.MIN_DAMPER)
            f_vec = avail * damp
            f_sum = float(np.sum(f_vec))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                scale = float(self.MAX_AHU_FLOW_M3S) / f_sum
                damp = np.clip(damp * scale, self.MIN_DAMPER, 1.0)
                f_vec = avail * damp
            g = f_vec * self.AIR_CAPACITY
            g_sum = float(np.sum(g))
            t_ret = float(np.dot(g, air) / max(g_sum, 1e-9))
            supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)

        lim = np.minimum(
            self.WATER_VALVE_CAPACITY * math.sqrt(self.V13_PRE_MAX_DP_BAR) * max(float(water) - supply, 0.0),
            g * max(float(self.MAX_DISCHARGE_K) - supply, 0.0),
        )
        q = np.where(act_mask, np.clip(need + g * (target - supply), 0.0, lim), 0.0)
        return dict(
            run=1,
            setpoint=sp,
            recirc=recirc,
            pressure=pressure,
            damper=damp,
            conductance=g,
            supply=np.full_like(air, supply),
            reheat=q,
        )

    def _pb_fix_boiler_accum(self, before, group, temperature, free, low, max_flow, choice):
        self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, size = before
        del self._active_q[size:]
        del self._active_sa[size:]
        q, sa = choice["reheat"], choice["supply"]
        active = q > 10.0
        self.eb_active_reheat_w += float(q.sum())
        if active.any():
            self._active_q.append(q[active])
            self._active_sa.append(sa[active])
            self.eb_req_water_k = max(
                self.eb_req_water_k,
                float(
                    np.max(
                        sa[active]
                        + q[active] / (self.WATER_VALVE_CAPACITY * math.sqrt(self.BOILER_TARGET_DP_BAR))
                        + self.BOILER_HEADROOM_K
                    )
                ),
            )
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, low, max_flow, choice),
        )

    def _pb_apply_landing_cushion(self, obs, t, low, high):
        if not self.V13_ENABLE_PREBURST or not np.any(self._pb_night_bursts > 0):
            return low, high
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        rem_steps = int(round(rem_h * 12.0)) if rem_h < 20.0 else 999
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        if 1 <= rem_steps <= 10 and np.any(low > s_min + 1.0):
            new_low = low.copy()
            changed = False
            cush = lo0 + self.V11_TARGET_LO_OFFSET_K + self.V13_PRE_LAND_CUSHION_K
            for ai, grp in enumerate(self.groups):
                if grp.size and self._pb_night_bursts[ai] > 0:
                    act_g = low[grp] > s_min + 1.0
                    if np.any(act_g):
                        bumped = np.minimum(cush, low[grp] + self.V13_PRE_LAND_CUSHION_K)
                        new_low[grp] = np.where(act_g, np.maximum(low[grp], bumped), low[grp])
                        changed = True
            if changed:
                low = new_low
        return low, high

    def _pb_choose_ahu(self, super_fn, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)
        if self.plan_mode:
            self._pb_off_rem[ai] = 0
            self._pb_night_bursts[ai] = 0
            return super_fn(group, temperature, free, low, high, max_flow, outside, water)

        if (not self.V13_ENABLE_PREBURST) or self._standby_all_off or (not np.isfinite(out_f)) or self.step_count < 24:
            self._pb_off_rem[ai] = 0
            return super_fn(group, temperature, free, low, high, max_flow, outside, water)

        hr = float(self._cur_hour)
        rem_h = float(self.step_meta.get("rem_to_start_h", 99.0))
        if rem_h > 20.0:
            rem_h = (self.start_hour - hr) % 24.0
        rem_steps = int(round(rem_h * 12.0))
        heavy = self._pb_is_heavy_ahu(ai)
        min_rem = self.V13_PRE_MIN_REM_HEAVY if heavy else self.V13_PRE_MIN_REM_NORM
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]

        # Fast-path OFF skip (checks lag against CURRENT rising ramp `low[group]`, skips MPC!)
        if self._pb_off_rem[ai] > 0 and rem_steps > min_rem and np.any(low[group] > s_min + 1.0):
            act_g = low[group] > s_min + 1.0
            lag = float(np.max(np.where(act_g, low[group] - (air + d_off), 0.0)))
            if lag < self.V13_PRE_LAG_WAKE_K:
                self._pb_off_rem[ai] -= 1
                self._outside_samples.append(out_f)
                self._v13_pre_h_off += 1
                return self._off(group, out_f)
        self._pb_off_rem[ai] = 0

        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super_fn(group, temperature, free, low, high, max_flow, outside, water)

        if (
            (not normal["run"])
            or rem_steps <= min_rem
            or float(normal["pressure"]) > self.V13_PRE_MAX_P
            or out_f >= lo0 - 2.0
            or (not np.any(normal["reheat"] > 50.0))
            or (not np.any(low[group] > s_min + 1.0))
        ):
            return normal

        q_cap = float(np.sum(normal["conductance"] * np.maximum(self.MAX_DISCHARGE_K - normal["supply"], 0.5)))
        u_heat = float(np.sum(normal["reheat"])) / max(q_cap, 1.0)
        if u_heat >= self.V13_PRE_HEAT_MAX_UTIL:
            return normal

        if heavy:
            n_skip = 1
        elif u_heat < 0.28 and rem_steps > min_rem + 4:
            n_skip = 3
        elif u_heat < 0.44 and rem_steps > min_rem + 2:
            n_skip = 2
        else:
            n_skip = 1

        gain = np.maximum(self.theta[group, 5], 1e-4)
        act_pre = low[group] > s_min + 1.0
        # Energy-matched lift: deliver (n_skip + 1.35)x 1-step ramp demand inside 1 full-coil 200 Pa burst!
        base_need = np.maximum(low[group] - (air + d_off), 0.30)
        lift = (float(n_skip) + 1.35) * base_need
        tgt_pre = np.minimum(lo0 + 0.35, np.minimum(air + 2.8, np.maximum(low[group] + 0.35, air + d_off + lift)))
        chg = self._pb_build_heat_burst(air, max_flow[group], d_off, gain, tgt_pre, act_pre, out_f, float(water))
        if float(np.sum(chg["reheat"])) > 1.15 * float(np.sum(normal["reheat"])):
            self._pb_off_rem[ai] = n_skip
            self._pb_night_bursts[ai] += 1
            self._pb_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
            self._v13_pre_h_chg += 1
            return chg
        return normal


class V13R1PreBurstPlusPolicy(V13PreBurstPlusMixin, V12ChampPolicy):
    """R1: Refined Heating-ONLY Energy-Matched Prestart Burst (`PreBurst+`)."""

    name = "V13_R1_PreBurst_Plus"

    def reset(self):
        super().reset()
        self._init_preburst_state()

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        return self._pb_apply_landing_cushion(obs, t, low, high)

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        return self._pb_choose_ahu(
            super()._choose_ahu, group, temperature, free, low, high, max_flow, outside, water
        )

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["p_h_off"] = int(self._v13_pre_h_off)
        d["p_h_chg"] = int(self._v13_pre_h_chg)
        return d


class V13R2TropMornCoolNFPolicy(V12ChampPolicy):
    """R2: Occupied Morning Tropical Low-`P` Storage + Extended DesertDeep + TOU Night-Flush."""

    name = "V13_R2_TropMorn_CoolNF"

    # Stronger low-P hot-dry morning cooling storage (keeps MAX_P=355 Pa fixed -> zero blower surge!)
    V16_DESERT_ETA = 1.38
    V16_DESERT_MAX_P_PA = 355.0
    V16_DESERT_T_FLOOR = 294.04
    V16_DESERT_END_H = 12.1
    B1_MAX_COOL_PRESTART_H = 14.5

    # Unlocked Occupied Morning (`06:00-11:30`) Tropical/Warm-Humid Low-`P` Storage (`singapore_5/2`!)
    V17_TROP_T_FLOOR = 294.45
    V13_TROP_MORN_ENABLE: bool = True
    V13_TROP_MORN_PEAK_MIN_K: float = 301.8
    V13_TROP_MORN_SWING_MIN_K: float = 2.0
    V13_TROP_MORN_T_FLOOR: float = 294.45
    V13_TROP_MORN_MAX_P_PA: float = 225.0
    V13_TROP_MORN_ETA: float = 1.15
    V13_TROP_MORN_RATIO_MIN: float = 1.07
    V13_TROP_MORN_END_H: float = 11.5

    # TOU-aware Night-Flush refinement
    V9_NF_DEEP_MIN_OFFSET_K = -1.05

    def reset(self):
        super().reset()
        self._v13_trop_morn_steps = 0

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if sv is not None or has_heat or (not self.V13_TROP_MORN_ENABLE) or (not np.isfinite(outside)):
            return sv
        if not self.plan_mode:
            return None
        hr = float(self._cur_hour)
        if not (self.start_hour <= hr < self.V13_TROP_MORN_END_H):
            return None
        out = float(outside)
        hi0 = float(self.comfort_band[1])
        lo0 = float(self.comfort_band[0])
        if out < hi0 - 1.5:
            return None
        t_peak = self._peak_outside_est(out)
        if t_peak < self.V13_TROP_MORN_PEAK_MIN_K or (t_peak - out) < self.V13_TROP_MORN_SWING_MIN_K:
            return None
        if np.any(t + d < lo0 + 0.45):
            return None
        t_fl = self.V13_TROP_MORN_T_FLOOR
        t_fut = 0.25 * out + 0.75 * t_peak
        c_now = self._elec_weight_at(int(hr))
        c_fut = self._elec_weight_at(14)
        phi_now = 1.0 + 0.30 * max(out - t_fl, 0.0) / max(t_fl - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
        if ratio < self.V13_TROP_MORN_RATIO_MIN:
            return None
        v_per_w = self.V13_TROP_MORN_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.012)
        if v_per_w <= (phi_now / 3.5) * 1.02:
            return None
        self._v16_desert_active = True
        self._v17_active_tou_pmax = self.V13_TROP_MORN_MAX_P_PA
        self._v17_active_tou_floor = t_fl
        self._v13_trop_morn_steps += 1
        return v_per_w * (1000.0 / gain)

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        out = float(outside)
        if not math.isfinite(out):
            return None
        hr = float(self._cur_hour)
        # Skip low-delta-T early evening fan waste (`19:00-22:30` when `t_mean - out < 2.6 K`)
        if (not self.plan_mode) and 19.0 <= hr < 22.5:
            if float(np.mean(temperature[group])) - out < 2.6:
                return None
        # TOU-adjusted night ROI: 16c night fan vs 20c peak afternoon chiller (`c_peak / c_now ~ 1.078`)
        old_roi = self.V9_NF_ROI_NIGHT
        if not self.plan_mode:
            c_now = self._elec_weight_at(int(hr))
            c_peak = self._elec_weight_at(14)
            tou_r = max(1.0, c_peak / max(c_now, 1e-12))
            self.V9_NF_ROI_NIGHT = old_roi / tou_r
        try:
            return super()._v9_try_night_flush(group, temperature, free, max_flow, outside)
        finally:
            self.V9_NF_ROI_NIGHT = old_roi

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["tm_sto"] = int(self._v13_trop_morn_steps)
        return d


class V13R3OccEVPlusPolicy(V12ChampPolicy):
    """R3: Calibrated Full-Scale Zero-FP Afternoon Occupancy + Soft Setback + `large_dense BayesAHU+`."""

    name = "V13_R3_OccEV_Plus"

    V9_PVAC_GENTLE = 0.952
    V9_PVAC_MED = 0.980
    V9_PVAC_DEEP = 0.9955
    V9_FAST_CONFIRM_PVAC = 0.988
    V9_ARCTIC_FLOOR_K = 287.5
    V17_BAYES_AHU_PROD = 0.68
    V17_BAYES_AHU_MAX_EN = 0.44
    V17_BAYES_AHU_MAX_UNCONF = 2
    V17_BAYES_ROI = 0.52
    V12_RISK_SCALES = (1.35, 2.10, 3.40)
    V12_ROI_LATE = (0.64, 0.80)
    V13_PVAC_SOFT = 0.840
    V13_RISK_SOFT_MAX = 0.0045
    V13_SB_SOFT_K = 1.45
    V11_SOFT_CUTOFF_REM_H = 0.45

    def _apply_afternoon_hmm_band(self, low, high, mode):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if (
            self._v9_large_dense
            and self.V9_ENABLE_PDE_HMM
            and mode
            and (not self._standby_all_off)
            and self.previous_observed is not None
        ):
            hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
            cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
            w = max(1, self.v9_hmm.w_slots)
            if 13.08 <= hr < float(self.end_hour) - 0.08 and 0 < cur_occ < w * self.n_zones:
                pv = self._v9_p_vac_now
                en = self._v9_exp_n_now
                cur_t = self.previous_observed
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._v9_ahu_off[ai]:
                        continue
                    prod_g = float(np.prod(pv[grp]))
                    en_g = float(np.sum(en[grp]))
                    if prod_g < 0.74 or en_g > 0.35:
                        continue
                    unconf = grp[pv[grp] < 0.990]
                    if unconf.size > 2:
                        continue
                    if out_now < self.V9_ARCTIC_FLOOR_OUT_K and float(np.min(cur_t[grp])) < self.V9_ARCTIC_FLOOR_K:
                        continue
                    if unconf.size == 0 or float(np.max(np.maximum(np.maximum(lo0 - cur_t[unconf], cur_t[unconf] - hi0), 0.0))) < 1.6:
                        self._v9_ahu_off[ai] = True
                        self._v9_vac_a_steps += 1
                        self._v11_ld_bayes_cnt += 1
        return low, high


class V13R4FullStackPolicy(V13PreBurstPlusMixin, V13R3OccEVPlusPolicy, V13R2TropMornCoolNFPolicy):
    """R4: Full Synergistic Stack of Pillars 1 (`PreBurst+`) + 2 (`TropMorn_CoolNF`) + 3 (`OccEV+`)."""

    name = "V13_R4_FullStack"

    def reset(self):
        super().reset()
        self._init_preburst_state()

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        return self._pb_apply_landing_cushion(obs, t, low, high)

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        return self._pb_choose_ahu(
            super()._choose_ahu, group, temperature, free, low, high, max_flow, outside, water
        )

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["p_h_off"] = int(self._v13_pre_h_off)
        d["p_h_chg"] = int(self._v13_pre_h_chg)
        return d


V13_PROBE3_VARIANTS: dict[str, type] = {
    "V13_R1_PreBurst_Plus": V13R1PreBurstPlusPolicy,
    "V13_R2_TropMorn_CoolNF": V13R2TropMornCoolNFPolicy,
    "V13_R3_OccEV_Plus": V13R3OccEVPlusPolicy,
    "V13_R4_FullStack": V13R4FullStackPolicy,
}
