"""ThermoBalance V13 RC Bracket: 4 Clean Synthesized Champion Candidates vs Cached `V12_Base`.

Synthesizes every Colab-verified winner from V13 Probes 1-3 (`stdlib + numpy` only, strictly causal,
zero scenario/building/weather/date IDs, zero OOD leakage):

  1. `V13_RC1_Safe`:
     - Proven `Q1` frozen-ref Heating-ONLY `P = 200 Pa` Prestart Burst (`V13_PRE_COOL = False`!)
       + `R1`'s `+0.08 K` landing cushion (`rem_steps <= 10`) + starved-AHU `n_skip = 1` & `04:40` stop.
     - Proven `R3` zero-FP `OccEV+` + `large_dense BayesAHU+` with refined soft setback (`1.25 K`,
       cutoff `0.65 h` eliminating `singapore_5` `+0.02e-5` comfort blip).
     - Proven `R2` `DesertDeep+` (`ETA=1.38, END_H=12.1, COOL_PRE=14.5 h, MAX_P=355 Pa`, NO NF blower
       bloat!) + `P <= 205 Pa` morning `TropMorn` storage (`SWING >= 0.8 K, RATIO >= 1.035`).

  2. `V13_RC2_Balanced`:
     - Stronger `PreBurst` (`u_heat < 0.78`, `P <= 235 Pa`, `BURST_GAIN = 2.35`, `n_skip` up to `4`
       on ultra-light early prestart, `lag = 1.25 -> 0.95 K`, `+0.10 K` landing cushion) + `TropMorn`
       `T_FLOOR = 294.35, ETA = 1.18, MAX_P = 215 Pa`.

  3. `V13_RC3_Bold_PreCut`:
     - `RC2_Balanced` + extended Day-2+ non-starved `PreClean++` (`WAKE_MIN = 0.55`, `OVER_WAKE_MIN = 0.45`,
       `GAMMA = 0.74 / 0.70`, `PRE_MAX_HP = 0.26`, `PRE_MAX_DP = 10.5 bar`), strictly preserving
       `V9_STARVED_DEEP_PRE_H = 7.5 h` and `bldg_hp_max >= 0.28` guard on starved Arctic buildings!

  4. `V13_RC4_Balanced_LatePulse`:
     - `RC2_Balanced` + surgical late-afternoon (`17:00-18:50`) partially-empty AHU duty-cycling
       (`vac_frac >= 0.60`, free-economizer-preserving, post-charge `_free_drift`-verified).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v12_champ import V12ChampPolicy


class V13RC1SafePolicy(V12ChampPolicy):
    """RC1 (Safe): Frozen-Ref Heating-ONLY PreBurst + Landing Cushion + Refined OccEV+ + CoolOpt."""

    name = "V13_RC1_Safe"

    # --- Pillar 1: Heating-ONLY Prestart Burst (`Q1` exact frozen-ref mechanism + landing cushion!) ---
    V13_PRE_ENABLE: bool = True
    V13_PRE_MIN_REM_NORM: int = 11       # 05:05 stop on normal/oversized AHUs
    V13_PRE_MIN_REM_STARVED: int = 16    # 04:40 stop on heavy/starved AHUs
    V13_PRE_MAX_P: float = 215.0
    V13_PRE_HEAT_MAX_UTIL: float = 0.70
    V13_PRE_BURST_GAIN: float = 2.05
    V13_PRE_LAG_EARLY_K: float = 1.05
    V13_PRE_LAG_LATE_K: float = 0.90
    V13_PRE_MAX_DP_BAR: float = 16.0
    V13_PRE_MAX_SKIP_ULTRA: int = 3
    V13_PRE_LAND_CUSHION_K: float = 0.08

    # --- Pillar 2: DesertDeep+ (zero NF blower bloat!) + Low-P Morning TropMorn ---
    V16_DESERT_ETA = 1.38
    V16_DESERT_MAX_P_PA = 355.0
    V16_DESERT_T_FLOOR = 294.04
    V16_DESERT_END_H = 12.1
    B1_MAX_COOL_PRESTART_H = 14.5
    V17_TROP_T_FLOOR = 294.60
    V13_TROP_MORN_ENABLE: bool = True
    V13_TROP_MORN_PEAK_MIN_K: float = 301.5
    V13_TROP_MORN_SWING_MIN_K: float = 0.8
    V13_TROP_MORN_T_FLOOR: float = 294.60
    V13_TROP_MORN_MAX_P_PA: float = 205.0
    V13_TROP_MORN_ETA: float = 1.12
    V13_TROP_MORN_RATIO_MIN: float = 1.035
    V13_TROP_MORN_END_H: float = 11.5

    # --- Pillar 3: Refined Zero-FP OccEV+ & large_dense BayesAHU+ ---
    V9_PVAC_GENTLE = 0.954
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
    V13_PVAC_SOFT = 0.860
    V13_RISK_SOFT_MAX = 0.0040
    V13_SB_SOFT_K = 1.25
    V11_SOFT_CUTOFF_REM_H = 0.65

    def reset(self):
        super().reset()
        self._pb_off_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self._pb_ref_low = np.zeros(self.n_zones, dtype=np.float64)
        self._pb_night_bursts = np.zeros(self.num_ahus, dtype=np.int32)
        self._v13_pre_h_off = 0
        self._v13_pre_h_chg = 0
        self._v13_trop_morn_steps = 0

    def _pb_is_starved_ahu(self, ai: int) -> bool:
        return bool(
            (self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.14)
            or (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.08)
        )

    def _pb_is_deep_starved_ahu(self, ai: int) -> bool:
        return bool(
            (self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.22)
            or (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.12)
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

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        if not self.V13_PRE_ENABLE or self.V13_PRE_LAND_CUSHION_K <= 0.0 or not np.any(self._pb_night_bursts > 0):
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
        if v_per_w <= (phi_now / 3.5) * 1.015:
            return None
        self._v16_desert_active = True
        self._v17_active_tou_pmax = self.V13_TROP_MORN_MAX_P_PA
        self._v17_active_tou_floor = t_fl
        self._v13_trop_morn_steps += 1
        return v_per_w * (1000.0 / gain)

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

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)
        if self.plan_mode:
            self._pb_off_rem[ai] = 0
            self._pb_night_bursts[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        if (not self.V13_PRE_ENABLE) or self._standby_all_off or (not np.isfinite(out_f)) or self.step_count < 24:
            self._pb_off_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        hr = float(self._cur_hour)
        rem_h = float(self.step_meta.get("rem_to_start_h", 99.0))
        if rem_h > 20.0:
            rem_h = (self.start_hour - hr) % 24.0
        rem_steps = int(round(rem_h * 12.0))
        starved = self._pb_is_starved_ahu(ai)
        min_rem = self.V13_PRE_MIN_REM_STARVED if starved else self.V13_PRE_MIN_REM_NORM
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]

        # Fast-path OFF skip using proven `Q1` frozen reference band `_pb_ref_low` (skips MPC completely!)
        if self._pb_off_rem[ai] > 0 and rem_steps > min_rem and np.any(low[group] > s_min + 1.0):
            act_g = low[group] > s_min + 1.0
            lag = float(np.max(np.where(act_g, self._pb_ref_low[group] - (air + d_off), 0.0)))
            lag_lim = self.V13_PRE_LAG_EARLY_K if rem_steps > 22 else self.V13_PRE_LAG_LATE_K
            if lag < lag_lim:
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
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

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

        deep_st = self._pb_is_deep_starved_ahu(ai)
        if deep_st:
            n_skip = 1
        elif u_heat < 0.20 and rem_steps > min_rem + 5:
            n_skip = self.V13_PRE_MAX_SKIP_ULTRA
        elif u_heat < 0.30 and rem_steps > min_rem + 4:
            n_skip = 3
        elif u_heat < 0.46 and rem_steps > min_rem + 2:
            n_skip = 2
        else:
            n_skip = 1

        gain = np.maximum(self.theta[group, 5], 1e-4)
        act_pre = low[group] > s_min + 1.0
        lift = self.V13_PRE_BURST_GAIN * np.maximum(low[group] - (air + d_off), 0.30)
        tgt_pre = np.minimum(lo0 + 0.30, np.maximum(low[group], air + d_off + lift))
        chg = self._pb_build_heat_burst(air, max_flow[group], d_off, gain, tgt_pre, act_pre, out_f, float(water))
        if float(np.sum(chg["reheat"])) > 1.15 * float(np.sum(normal["reheat"])):
            self._pb_off_rem[ai] = n_skip
            self._pb_ref_low[group] = low[group]
            self._pb_night_bursts[ai] += 1
            self._pb_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
            self._v13_pre_h_chg += 1
            return chg
        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["p_h_off"] = int(self._v13_pre_h_off)
        d["p_h_chg"] = int(self._v13_pre_h_chg)
        d["tm_sto"] = int(self._v13_trop_morn_steps)
        return d


class V13RC2BalancedPolicy(V13RC1SafePolicy):
    """RC2 (Balanced): Deeper Early PreBurst (`u<0.78, P<=235, n_skip<=4, gain=2.35`) + Stronger TropMorn."""

    name = "V13_RC2_Balanced"

    V13_PRE_MIN_REM_NORM = 9             # 05:15 stop on light AHUs
    V13_PRE_MIN_REM_STARVED = 14         # 04:50 stop on heavy AHUs
    V13_PRE_MAX_P = 235.0
    V13_PRE_HEAT_MAX_UTIL = 0.78
    V13_PRE_BURST_GAIN = 2.35
    V13_PRE_LAG_EARLY_K = 1.25
    V13_PRE_LAG_LATE_K = 0.95
    V13_PRE_MAX_SKIP_ULTRA = 4
    V13_PRE_LAND_CUSHION_K = 0.10

    V17_TROP_T_FLOOR = 294.35
    V13_TROP_MORN_T_FLOOR = 294.35
    V13_TROP_MORN_MAX_P_PA = 215.0
    V13_TROP_MORN_ETA = 1.18


class V13RC3BoldPreCutPolicy(V13RC2BalancedPolicy):
    """RC3 (Bold): `RC2_Balanced` + Extended Day-2+ Non-Starved `PreClean++` (preserving `7.5h` starved lock)."""

    name = "V13_RC3_Bold_PreCut"

    V11_WAKE_MIN_H = 0.55
    V11_RAMP_GAMMA = 0.74
    V12_PRE_MAX_HP_DAY = 0.26
    V12_PRE_MAX_DP_BAR = 10.5
    V12_PRE_OVER_WAKE_MIN_H = 0.45
    V12_PRE_OVER_GAMMA = 0.70


class V13RC4LatePulsePolicy(V13RC2BalancedPolicy):
    """RC4: `RC2_Balanced` + Surgical Late-Afternoon (`17:00-18:50`, `vac_frac >= 0.60`) Partially-Empty Pulse."""

    name = "V13_RC4_LatePulse"

    def reset(self):
        super().reset()
        self._lp_st = np.zeros(self.num_ahus, dtype=np.int32)  # 0=NORM, 2=H_COAST, 4=C_COAST
        self._v13_lp_off = 0
        self._v13_lp_chg = 0

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        hr = float(self._cur_hour)
        out_f = float(outside)
        if (
            (not self.plan_mode)
            or self._standby_all_off
            or self._v9_ahu_off[ai]
            or (not np.isfinite(out_f))
            or not (17.0 <= hr < float(self.end_hour) - 0.12)
        ):
            self._lp_st[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        vac_mask = self._v9_latched_mask[group]
        chk = ~vac_mask
        if (not np.any(chk)) or (float(np.mean(vac_mask)) < 0.60):
            self._lp_st[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        soft_mask = self._v19_soft_mask[group]
        lo_lim = np.where(soft_mask, low[group], lo0)
        hi_lim = np.where(soft_mask, high[group], hi0)
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        off_sig = np.clip(
            self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.04),
            0.015, 0.20,
        )
        pad = 0.06 + 1.25 * off_sig

        # Fast-path COAST
        st = int(self._lp_st[ai])
        if st in (2, 4):
            t_off = air + d_off
            if st == 2 and bool(np.all(t_off[chk] >= lo_lim[chk] + pad[chk])) and bool(np.all(air[chk] >= lo_lim[chk] + 0.03)):
                self._outside_samples.append(out_f)
                self._v13_lp_off += 1
                return self._off(group, out_f)
            if st == 4 and bool(np.all(t_off[chk] <= hi_lim[chk] - pad[chk])) and bool(np.all(air[chk] <= hi_lim[chk] - 0.03)):
                self._outside_samples.append(out_f)
                self._v13_lp_off += 1
                return self._off(group, out_f)
            self._lp_st[ai] = 0

        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        rem_steps = int(round((float(self.end_hour) - hr) * 12.0)) - 1
        if (not normal["run"]) or rem_steps < 3 or float(normal["pressure"]) > 220.0 or float(np.max(normal["damper"])) > 0.55:
            return normal

        gain = np.maximum(self.theta[group, 5], 1e-4)
        heating_now = bool(np.any(normal["reheat"] > 5.0))
        if heating_now and out_f < lo0 - 2.0 and float(np.max(air[chk])) < hi0 - 0.50:
            depth = min(0.85, 0.25 * rem_steps)
            tgt = np.where(chk, np.maximum(air, np.minimum(hi0 - 0.45, lo_lim + pad + np.maximum(0.25, 2.5 * np.maximum(-d_off, 0.03), ))), air)
            tgt = np.where(chk, np.minimum(tgt, lo_lim + depth), air)
            chg = self._pb_build_heat_burst(air, max_flow[group], d_off, gain, tgt, chk, out_f, float(water))
            g_k = gain * 0.001
            pred = (air + d_off + g_k * (chg["conductance"] * chg["supply"] + chg["reheat"])) / (1.0 + g_k * chg["conductance"])
            t_tmp = temperature.copy()
            t_tmp[group] = pred
            d_post = self._free_drift(t_tmp, np.full(self.n_zones, out_f, dtype=np.float64), True)[group]
            if bool(np.all(pred[chk] <= hi0 - 0.20)) and bool(np.all(pred[chk] + d_post[chk] >= lo_lim[chk] + pad[chk] + 0.04)):
                self._lp_st[ai] = 2
                self._pb_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
                self._v13_lp_chg += 1
                return chg
        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["lp_off"] = int(self._v13_lp_off)
        d["lp_chg"] = int(self._v13_lp_chg)
        return d


V13_RC_VARIANTS: dict[str, type] = {
    "V13_RC1_Safe": V13RC1SafePolicy,
    "V13_RC2_Balanced": V13RC2BalancedPolicy,
    "V13_RC3_Bold_PreCut": V13RC3BoldPreCutPolicy,
    "V13_RC4_LatePulse": V13RC4LatePulsePolicy,
}
