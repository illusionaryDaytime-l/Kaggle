"""ThermoBalance V13 Probe 2: Surgical Exploitation of Probe 1 Discoveries (`0` FP, `<= V12` latency).

Inherits cleanly from frozen `V12ChampPolicy` (`stdlib + numpy` only, strictly causal, zero IDs/leakage).
Tests 5 crisp orthogonal levers against cached 10-day `V12_Base` across all 9 high-weight scenarios
(`61.6%` of official 40-ep proxy):

  1. `V13_Q1_PreBurst_Clean`:
     - Isolated Prestart (`00:00-05:10`, `mode == False` ONLY!) High-Utilization `P = 200 Pa`
       Burst Duty-Cycling (heating + cooling).
     - Probe 1 showed `P3` prestart burst alone cut `pre` by `-5.99e-5` across 6 winter scenarios
       (`~ -10e-5` extrap!) with ZERO `v9_hmm` interaction.
     - Fixes `P3`'s late-ramp landing: stops at `05:10` (`rem_steps = 10`, or `04:50` = `14` on
       starved AHUs), lifts `1.85x` above ramp during ON burst so average slab trajectory matches
       V12 with ZERO `06:00` comfort penalty, and skips `1-3` steps (`run = 0`, skipping MPC!).

  2. `V13_Q2_PreBurst_TrimDeep`:
     - Stacks `Q1_PreBurst_Clean` + exploits `P4`'s exact marginal gradient (`+3h` starved prestart
       had `dBu/(-dCm) = 3.5x`, proving `7.5h` is past the optimum!):
     - Trims `V9_STARVED_DEEP_PRE_H: 7.5 -> 5.5 h`, `V9_STARVED_RAMP_BOOST: 1.06 -> 1.00`, and
       slightly extends `V12` non-starved `PreClean+` (`OVER_WAKE_MIN: 0.70 -> 0.55`, `WAKE_MIN: 0.80 -> 0.65`).

  3. `V13_Q3_PostRush_Kappa16`:
     - Post-rush (`08:45-18:55`) true competition shadow-price calibration (`phys_kappa: 4.0 -> 1.65`,
       tapering `1.65 -> 0.90` over final `55 min`) + tighter `scale` (`0.72x`).
     - Keeps `phys_kappa = 4.0` during `06:00-08:45` morning low-`occ_total` rush (avoiding V7 M3's
       morning occupancy-concentration trap!), while eliminating V12's `195,000 W` fake `off_objective`
       penalty during full-occ midday (`08:45-13:00`) and exact-Bayesian-weighted afternoon (`13:00-18:55`).
     - `0.00 ms` latency overhead!

  4. `V13_Q4_PostRush_Kappa11_Occ0`:
     - Brackets the exact `phys_kappa` U-curve: post-rush `phys_kappa: 4.0 -> 1.15` (`-> 0.75` EOD),
       tighter `scale` (`0.55x`), PLUS morning `cur_occ == 0` (`< 0.5`) shadow reduction (`0.35`)
       when literally zero occupants are present (`true comfort penalty == 0.0`).

  5. `V13_Q5_MiddayDuty_Fixed`:
     - Bug-fixed Midday (`09:00-12:55` ONLY! `d_n == 0` -> ZERO `v9_hmm` arrival/departure impact!)
       `P = 200 Pa` Heat + Cool + Free-Economizer Duty-Cycling:
       (a) Fixes `atlanta_4` bug: NEVER turns on chiller (`sp = 305 K, rec = 0.0`) when `normal`
           used pure free outdoor economizer (`chiller == 0`)!
       (b) Fixes Probe 1 `99.5%` coast-abort bug: removes double-counted `snap` (since `off_prediction`
           already models slab rebound), uses `pad = 0.04 + 1.0 * off_std`, and verifies post-charge
           coastability with fresh `_free_drift(pred, out, True)` at the NEW temperature!
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from experiments.v12_champ import V12ChampPolicy


class V13Q1PreBurstCleanPolicy(V12ChampPolicy):
    """Q1: Clean Isolated Prestart (`00:00-05:10`) High-Utilization `P = 200 Pa` Burst Duty-Cycling."""

    name = "V13_Q1_PreBurst_Clean"

    V13_PRE_HEAT: bool = True
    V13_PRE_COOL: bool = True
    V13_PRE_MIN_REM_NORM: int = 10      # Stop at 05:10 (50 min smooth landing!)
    V13_PRE_MIN_REM_STARVED: int = 14   # Stop at 04:50 on starved AHUs (70 min landing!)
    V13_PRE_MAX_P: float = 215.0
    V13_PRE_HEAT_MAX_UTIL: float = 0.68
    V13_PRE_COOL_MAX_UTIL: float = 0.65
    V13_PRE_BURST_GAIN: float = 1.85    # Overshoot ramp slightly so 1-2 OFF steps track exact same mean trajectory!
    V13_PRE_LAG_WAKE_K: float = 1.05    # Wake immediately if lagging > 1.05 K behind ramp
    V13_PRE_MAX_DP_BAR: float = 16.0

    def reset(self):
        super().reset()
        self._q1_off_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self._q1_off_kind = np.zeros(self.num_ahus, dtype=np.int32)  # 1=heat, 2=cool
        self._q1_ref_band = np.zeros(self.n_zones, dtype=np.float64)
        self._v13_pre_h_off = 0
        self._v13_pre_h_chg = 0
        self._v13_pre_c_off = 0
        self._v13_pre_c_chg = 0

    def _q1_build_burst(
        self,
        group: np.ndarray,
        air: np.ndarray,
        cap_g: np.ndarray,
        d_off: np.ndarray,
        gain: np.ndarray,
        target: np.ndarray,
        act_mask: np.ndarray,
        outside: float,
        water: float,
        kind: str,
        free_econ: bool,
    ) -> dict[str, Any]:
        pressure = 200.0
        out_f = float(outside)
        t_ret = float(np.mean(air))
        if kind == "cool" and (free_econ or out_f < t_ret - 0.30):
            recirc = 0.0
        else:
            recirc = float(self.MAX_RECIRCULATION)
        sp = (305.0 if free_econ else 285.0) if kind == "cool" else 305.0
        avail = np.maximum(cap_g, 0.01) * math.sqrt(pressure / float(self.DESIGN_PRESSURE))
        need = (target - air - d_off) * 1000.0 / np.maximum(gain, 1e-4)
        supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)
        for _ in range(2):
            if kind == "cool":
                flow = np.maximum(-need, 0.0) / (self.AIR_CAPACITY * np.maximum(target - supply, 0.5))
            else:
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
            if kind == "cool" and (free_econ or out_f < t_ret - 0.30):
                recirc = 0.0
            supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)

        q = np.zeros_like(air)
        if kind == "heat":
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

    def _q1_fix_boiler_accum(self, before, group, temperature, free, low, max_flow, choice):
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

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)
        if self.plan_mode or self._standby_all_off or (not np.isfinite(out_f)) or self.step_count < 24:
            self._q1_off_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        hr = float(self._cur_hour)
        rem_h = float(self.step_meta.get("rem_to_start_h", 99.0))
        if rem_h > 20.0:
            rem_h = (self.start_hour - hr) % 24.0
        rem_steps = int(round(rem_h * 12.0))
        is_starved_ahu = (
            (self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] >= 0.22)
            or (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.10)
        )
        min_rem = self.V13_PRE_MIN_REM_STARVED if is_starved_ahu else self.V13_PRE_MIN_REM_NORM
        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]

        # Fast-path OFF continuation (skips `_b3_candidate_objectives` completely!)
        if self._q1_off_rem[ai] > 0 and rem_steps > min_rem:
            kind = int(self._q1_off_kind[ai])
            if kind == 1 and np.any(low[group] > s_min + 1.0):
                lag = float(np.max(np.where(low[group] > s_min + 1.0, self._q1_ref_band[group] - (air + d_off), 0.0)))
                if lag < self.V13_PRE_LAG_WAKE_K:
                    self._q1_off_rem[ai] -= 1
                    self._outside_samples.append(out_f)
                    self._v13_pre_h_off += 1
                    return self._off(group, out_f)
            elif kind == 2 and np.any(high[group] < s_max - 1.0):
                lag = float(np.max(np.where(high[group] < s_max - 1.0, (air + d_off) - self._q1_ref_band[group], 0.0)))
                if lag < self.V13_PRE_LAG_WAKE_K:
                    self._q1_off_rem[ai] -= 1
                    self._outside_samples.append(out_f)
                    self._v13_pre_c_off += 1
                    return self._off(group, out_f)
        self._q1_off_rem[ai] = 0

        self._v16_desert_active = False
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        if (not normal["run"]) or rem_steps <= min_rem or float(normal["pressure"]) > self.V13_PRE_MAX_P:
            return normal

        gain = np.maximum(self.theta[group, 5], 1e-4)
        heating_now = bool(np.any(normal["reheat"] > 50.0))

        # 1) Prestart HEATING high-utilization burst
        if self.V13_PRE_HEAT and heating_now and out_f < lo0 - 2.0 and np.any(low[group] > s_min + 1.0):
            q_cap = float(np.sum(normal["conductance"] * np.maximum(self.MAX_DISCHARGE_K - normal["supply"], 0.5)))
            u_heat = float(np.sum(normal["reheat"])) / max(q_cap, 1.0)
            if u_heat < self.V13_PRE_HEAT_MAX_UTIL:
                act_pre = low[group] > s_min + 1.0
                lift = self.V13_PRE_BURST_GAIN * np.maximum(low[group] - (air + d_off), 0.30)
                tgt_pre = np.minimum(lo0 + 0.25, np.maximum(low[group], air + d_off + lift))
                chg = self._q1_build_burst(
                    group, air, max_flow[group], d_off, gain, tgt_pre, act_pre,
                    out_f, float(water), "heat", False,
                )
                if float(np.sum(chg["reheat"])) > 1.15 * float(np.sum(normal["reheat"])):
                    if u_heat < 0.28 and rem_steps > min_rem + 4:
                        n_skip = 3
                    elif u_heat < 0.44 and rem_steps > min_rem + 2:
                        n_skip = 2
                    else:
                        n_skip = 1
                    self._q1_off_rem[ai] = n_skip
                    self._q1_off_kind[ai] = 1
                    self._q1_ref_band[group] = low[group]
                    self._q1_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
                    self._v13_pre_h_chg += 1
                    return chg

        # 2) Prestart COOLING high-utilization burst (strictly non-conflicting with DesertDeep / free econ!)
        if (
            self.V13_PRE_COOL
            and (not heating_now)
            and (not getattr(self, "_v16_desert_active", False))
            and np.any(high[group] < s_max - 1.0)
        ):
            # Check if normal actually ran chiller or pure free economizer
            t_ret_n = float(np.dot(normal["conductance"], air) / max(float(np.sum(normal["conductance"])), 1e-9))
            mixed_n = normal["recirc"] * t_ret_n + (1.0 - normal["recirc"]) * out_f
            free_econ = bool(float(normal["supply"][0]) >= mixed_n - 0.15 and out_f < t_ret_n - 0.30)
            c_ref_sa = out_f if free_econ else 285.0
            c_cap = float(np.sum(normal["conductance"] * np.maximum(air - c_ref_sa, 0.5)))
            c_used = float(np.sum(normal["conductance"] * np.maximum(air - normal["supply"], 0.0)))
            u_cool = c_used / max(c_cap, 1.0)
            if u_cool < self.V13_PRE_COOL_MAX_UTIL or float(np.max(normal["damper"])) <= 0.35:
                act_pre = high[group] < s_max - 1.0
                drop = self.V13_PRE_BURST_GAIN * np.maximum((air + d_off) - high[group], 0.30)
                tgt_pre = np.maximum(lo0 + 0.30, np.minimum(high[group], air + d_off - drop))
                chg = self._q1_build_burst(
                    group, air, max_flow[group], d_off, gain, tgt_pre, act_pre,
                    out_f, float(water), "cool", free_econ,
                )
                n_skip = 2 if (u_cool < 0.40 and rem_steps > min_rem + 2) else 1
                self._q1_off_rem[ai] = n_skip
                self._q1_off_kind[ai] = 2
                self._q1_ref_band[group] = high[group]
                self._v13_pre_c_chg += 1
                return chg

        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["p_h_off"] = int(self._v13_pre_h_off)
        d["p_h_chg"] = int(self._v13_pre_h_chg)
        d["p_c_off"] = int(self._v13_pre_c_off)
        d["p_c_chg"] = int(self._v13_pre_c_chg)
        return d


class V13Q2PreBurstTrimDeepPolicy(V13Q1PreBurstCleanPolicy):
    """Q2: `Q1_PreBurst_Clean` + Starved Deep-Prestart Lean Trim (`7.5h -> 5.5h`) + Tighter PreClean+."""

    name = "V13_Q2_PreBurst_TrimDeep"
    V9_STARVED_DEEP_PRE_H = 5.5
    V9_STARVED_RAMP_BOOST = 1.00
    V11_WAKE_MIN_H = 0.65
    V12_PRE_OVER_WAKE_MIN_H = 0.55
    V12_PRE_OVER_GAMMA = 0.72


class V13Q3PostRushKappa16Policy(V12ChampPolicy):
    """Q3: Post-Rush (`08:45-18:55`) Competition Shadow-Price `phys_kappa = 1.65` + Tighter `scale` (`0.72x`)."""

    name = "V13_Q3_PostRush_Kappa16"
    V13_KAPPA_START_H: float = 8.75
    V13_KAPPA_POST: float = 1.65
    V13_KAPPA_EOD: float = 0.90
    V13_SCALE_MULT: float = 0.72
    V13_OCC0_KAPPA: float = -1.0  # Disabled in Q3

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_k = self.phys_kappa
        hr = float(self._cur_hour)
        rem_min = (float(self.end_hour) - hr) * 60.0
        cur_occ = float(self.step_meta["occ_total"]) if getattr(self, "step_meta", None) else 1.0

        changed_scale = False
        old_err = self.prefit_err
        old_pstd = self.prefit_std
        old_ostd = self.off_std
        if self.plan_mode and (not self._standby_all_off):
            if self.V13_OCC0_KAPPA > 0.0 and cur_occ < 0.5 and self.start_hour <= hr < self.V13_KAPPA_START_H:
                self.phys_kappa = self.V13_OCC0_KAPPA
            elif hr >= self.V13_KAPPA_START_H:
                if 0.0 < rem_min <= 55.0:
                    self.phys_kappa = self.V13_KAPPA_EOD + (self.V13_KAPPA_POST - self.V13_KAPPA_EOD) * (rem_min / 55.0)
                else:
                    self.phys_kappa = self.V13_KAPPA_POST
                if self.V13_SCALE_MULT < 0.999:
                    m = self.V13_SCALE_MULT
                    self.prefit_err = old_err * m
                    self.prefit_std = old_pstd * m
                    if old_ostd is not None:
                        self.off_std = old_ostd * m
                    changed_scale = True
        try:
            # Avoid V12's own `max(1.0, ...)` clamping when our EOD target is < 1.0 by calling parent logic cleanly
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k
            if changed_scale:
                self.prefit_err = old_err
                self.prefit_std = old_pstd
                self.off_std = old_ostd


class V13Q4PostRushKappa11Occ0Policy(V13Q3PostRushKappa16Policy):
    """Q4: Leaner Post-Rush `phys_kappa = 1.15` + `0.55x` scale + Morning `cur_occ == 0` Shadow Guard."""

    name = "V13_Q4_PostRush_Kappa11"
    V13_KAPPA_POST = 1.15
    V13_KAPPA_EOD = 0.75
    V13_SCALE_MULT = 0.55
    V13_OCC0_KAPPA = 0.35


class V13Q5MiddayDutyFixedPolicy(V12ChampPolicy):
    """Q5: Bug-Fixed Midday (`09:00-12:55` ONLY!) `P = 200 Pa` Heat + Cool + Free-Economizer Duty-Cycling."""

    name = "V13_Q5_MiddayDuty_Fixed"

    V13_MD_START_H: float = 9.00
    V13_MD_END_H: float = 12.92         # Strictly ends before 13:00 departure window -> ZERO v9_hmm impact!
    V13_MD_MAX_NORM_P: float = 220.0
    V13_MD_MAX_NORM_DAMP: float = 0.55
    V13_MD_HEAT_MAX_UTIL: float = 0.65
    V13_MD_COOL_MAX_UTIL: float = 0.75
    V13_MD_N_TGT: float = 3.0
    V13_MD_HEAT_DEPTH_K: float = 1.15
    V13_MD_COOL_DEPTH_K: float = 1.10
    V13_MD_PAD_INIT_K: float = 0.04
    V13_MD_SIG_MULT: float = 1.05

    def reset(self):
        super().reset()
        self._md_st = np.zeros(self.num_ahus, dtype=np.int32)  # 0=NORM, 2=H_COAST, 4=C_COAST
        self._md_pad_h = np.full(self.num_ahus, float(self.V13_MD_PAD_INIT_K), dtype=np.float64)
        self._md_pad_c = np.full(self.num_ahus, float(self.V13_MD_PAD_INIT_K), dtype=np.float64)
        self._md_pred_q: list[deque[tuple[int, int, np.ndarray]]] = [deque(maxlen=6) for _ in range(self.num_ahus)]
        self._md_h_off = 0
        self._md_h_chg = 0
        self._md_c_off = 0
        self._md_c_chg = 0

    def _learn(self, observed):
        if observed is not None and self.step_count > 0:
            t_obs = np.asarray(observed, dtype=np.float64)
            cur_s = int(self.step_count)
            for ai, grp in enumerate(self.groups):
                q = self._md_pred_q[ai]
                while q and q[0][0] <= cur_s:
                    ts, kind, pred = q.popleft()
                    if ts != cur_s:
                        continue
                    if kind == 1:
                        err = float(np.max(pred - t_obs[grp]))
                        if err > 0.0:
                            self._md_pad_h[ai] = float(np.clip(max(self._md_pad_h[ai], 0.65 * self._md_pad_h[ai] + 0.55 * err), 0.03, 0.35))
                        else:
                            self._md_pad_h[ai] = float(np.clip(0.95 * self._md_pad_h[ai] + 0.05 * self.V13_MD_PAD_INIT_K, 0.03, 0.35))
                    else:
                        err = float(np.max(t_obs[grp] - pred))
                        if err > 0.0:
                            self._md_pad_c[ai] = float(np.clip(max(self._md_pad_c[ai], 0.65 * self._md_pad_c[ai] + 0.55 * err), 0.03, 0.35))
                        else:
                            self._md_pad_c[ai] = float(np.clip(0.95 * self._md_pad_c[ai] + 0.05 * self.V13_MD_PAD_INIT_K, 0.03, 0.35))
        super()._learn(observed)

    def _md_build_charge(self, group, air, cap_g, d_off, gain, target, outside, water, kind: str, free_econ: bool):
        pressure = 200.0
        out_f = float(outside)
        t_ret = float(np.mean(air))
        if kind == "cool" and (free_econ or out_f < t_ret - 0.30):
            recirc = 0.0
        else:
            recirc = float(self.MAX_RECIRCULATION)
        sp = (305.0 if free_econ else 285.0) if kind == "cool" else 305.0
        avail = np.maximum(cap_g, 0.01) * math.sqrt(pressure / float(self.DESIGN_PRESSURE))
        need = (target - air - d_off) * 1000.0 / np.maximum(gain, 1e-4)
        supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)
        for _ in range(2):
            if kind == "cool":
                flow = np.maximum(-need, 0.0) / (self.AIR_CAPACITY * np.maximum(target - supply, 0.5))
            else:
                flow = np.maximum(need, 0.0) / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - target, 0.5))
            damp = np.clip(flow / avail, self.MIN_DAMPER, 1.0)
            f_vec = avail * damp
            f_sum = float(np.sum(f_vec))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                scale = float(self.MAX_AHU_FLOW_M3S) / f_sum
                damp = np.clip(damp * scale, self.MIN_DAMPER, 1.0)
                f_vec = avail * damp
            g = f_vec * self.AIR_CAPACITY
            g_sum = float(np.sum(g))
            t_ret = float(np.dot(g, air) / max(g_sum, 1e-9))
            if kind == "cool" and (free_econ or out_f < t_ret - 0.30):
                recirc = 0.0
            supply = min(sp, recirc * t_ret + (1.0 - recirc) * out_f)
        q = np.zeros_like(air)
        if kind == "heat":
            lim = np.minimum(
                self.WATER_VALVE_CAPACITY * math.sqrt(14.0) * max(float(water) - supply, 0.0),
                g * max(float(self.MAX_DISCHARGE_K) - supply, 0.0),
            )
            q = np.clip(need + g * (target - supply), 0.0, lim)
        g_k = np.maximum(gain, 1e-4) * 0.001
        pred = (air + d_off + g_k * (g * supply + q)) / (1.0 + g_k * g)
        choice = dict(
            run=1, setpoint=sp, recirc=recirc, pressure=pressure,
            damper=damp, conductance=g, supply=np.full_like(air, supply), reheat=q,
        )
        return choice, pred

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)
        hr = float(self._cur_hour)
        if (
            (not self.plan_mode)
            or self._standby_all_off
            or (not np.isfinite(out_f))
            or self.step_count < 24
            or not (self.V13_MD_START_H <= hr < self.V13_MD_END_H)
        ):
            self._md_st[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        off_sig = np.clip(
            self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.04),
            0.015, 0.20,
        )
        pad_lo = self._md_pad_h[ai] + self.V13_MD_SIG_MULT * off_sig
        pad_hi = self._md_pad_c[ai] + self.V13_MD_SIG_MULT * off_sig
        delay = int(self.parameters.get("observation_delay", 1))

        # Fast-path COAST (NO double-counted snap!)
        st = int(self._md_st[ai])
        if st in (2, 4):
            t_off = air + d_off
            if st == 2 and bool(np.all(t_off >= lo0 + pad_lo)) and bool(np.all(air >= lo0 + 0.03)) and bool(np.all(t_off <= hi0 - 0.10)):
                self._md_pred_q[ai].append((int(self.step_count) + 1 + delay, 1, t_off.copy()))
                self._outside_samples.append(out_f)
                self._md_h_off += 1
                return self._off(group, out_f)
            if st == 4 and bool(np.all(t_off <= hi0 - pad_hi)) and bool(np.all(air <= hi0 - 0.03)) and bool(np.all(t_off >= lo0 + 0.10)):
                self._md_pred_q[ai].append((int(self.step_count) + 1 + delay, 2, t_off.copy()))
                self._outside_samples.append(out_f)
                self._md_c_off += 1
                return self._off(group, out_f)
            self._md_st[ai] = 0

        self._v16_desert_active = False
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not normal["run"]) or float(normal["pressure"]) > self.V13_MD_MAX_NORM_P or float(np.max(normal["damper"])) > self.V13_MD_MAX_NORM_DAMP:
            return normal

        gain = np.maximum(self.theta[group, 5], 1e-4)
        heating_now = bool(np.any(normal["reheat"] > 5.0))
        rem_md_steps = max(1, int(round((self.V13_MD_END_H - hr) * 12.0)))
        if rem_md_steps < 3:
            return normal

        def _post_chg_drift(pred_g: np.ndarray) -> np.ndarray:
            t_tmp = temperature.copy()
            t_tmp[group] = pred_g
            out_vec = np.full(self.n_zones, out_f, dtype=np.float64)
            return self._free_drift(t_tmp, out_vec, True)[group]

        # 1) Midday HEATING charge (verified with post-charge `_free_drift`!)
        if heating_now and out_f < lo0 - 2.0 and float(np.max(air)) < hi0 - 0.55:
            q_cap = float(np.sum(normal["conductance"] * np.maximum(self.MAX_DISCHARGE_K - normal["supply"], 0.5)))
            u_heat = float(np.sum(normal["reheat"])) / max(q_cap, 1.0)
            if u_heat < self.V13_MD_HEAT_MAX_UTIL:
                n_eff = min(self.V13_MD_N_TGT, float(rem_md_steps - 1))
                need_lift = 1.40 * n_eff * np.maximum(-d_off, 0.03)
                tgt = np.maximum(air, np.minimum(min(hi0 - 0.45, lo0 + self.V13_MD_HEAT_DEPTH_K), lo0 + pad_lo + np.maximum(0.25, need_lift)))
                chg, pred = self._md_build_charge(group, air, max_flow[group], d_off, gain, tgt, out_f, float(water), "heat", False)
                d_post = _post_chg_drift(pred)
                if bool(np.all(pred <= hi0 - 0.20)) and bool(np.all(pred + d_post >= lo0 + pad_lo + 0.04)):
                    self._md_st[ai] = 2
                    self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, size = before
                    del self._active_q[size:]
                    del self._active_sa[size:]
                    q, sa = chg["reheat"], chg["supply"]
                    active = q > 10.0
                    self.eb_active_reheat_w += float(q.sum())
                    if active.any():
                        self._active_q.append(q[active])
                        self._active_sa.append(sa[active])
                        self.eb_req_water_k = max(
                            self.eb_req_water_k,
                            float(np.max(sa[active] + q[active] / (self.WATER_VALVE_CAPACITY * math.sqrt(self.BOILER_TARGET_DP_BAR)) + self.BOILER_HEADROOM_K)),
                        )
                    self.required_water_target = max(self.required_water_target, self._required_target(group, temperature, free, low, max_flow, chg))
                    self._md_h_chg += 1
                    return chg

        # 2) Midday COOLING / FREE-ECONOMIZER charge (respects DesertDeep & NEVER runs chiller on free econ!)
        desert_on = bool(getattr(self, "_v16_desert_active", False)) and (hr < float(self.V16_DESERT_END_H) + 0.05)
        if (not heating_now) and (not desert_on) and float(np.min(air)) > lo0 + 0.55:
            t_ret_n = float(np.dot(normal["conductance"], air) / max(float(np.sum(normal["conductance"])), 1e-9))
            mixed_n = normal["recirc"] * t_ret_n + (1.0 - normal["recirc"]) * out_f
            free_econ = bool(float(normal["supply"][0]) >= mixed_n - 0.15 and out_f < t_ret_n - 0.30)
            c_ref_sa = out_f if free_econ else 285.0
            c_cap = float(np.sum(normal["conductance"] * np.maximum(air - c_ref_sa, 0.5)))
            c_used = float(np.sum(normal["conductance"] * np.maximum(air - normal["supply"], 0.0)))
            u_cool = c_used / max(c_cap, 1.0)
            if u_cool < self.V13_MD_COOL_MAX_UTIL or float(np.max(normal["damper"])) <= 0.35:
                n_eff = min(self.V13_MD_N_TGT, float(rem_md_steps - 1))
                need_drop = 1.40 * n_eff * np.maximum(d_off, 0.03)
                tgt = np.minimum(air, np.maximum(max(lo0 + 0.45, hi0 - self.V13_MD_COOL_DEPTH_K), hi0 - pad_hi - np.maximum(0.25, need_drop)))
                chg, pred = self._md_build_charge(group, air, max_flow[group], d_off, gain, tgt, out_f, float(water), "cool", free_econ)
                d_post = _post_chg_drift(pred)
                if bool(np.all(pred >= lo0 + 0.20)) and bool(np.all(pred + d_post <= hi0 - pad_hi - 0.04)):
                    self._md_st[ai] = 4
                    self._md_c_chg += 1
                    return chg

        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["md_h_off"] = int(self._md_h_off)
        d["md_h_chg"] = int(self._md_h_chg)
        d["md_c_off"] = int(self._md_c_off)
        d["md_c_chg"] = int(self._md_c_chg)
        return d


V13_PROBE2_VARIANTS: dict[str, type] = {
    "V13_Q1_PreBurst_Clean": V13Q1PreBurstCleanPolicy,
    "V13_Q2_PreBurst_TrimDeep": V13Q2PreBurstTrimDeepPolicy,
    "V13_Q3_PostRush_Kappa16": V13Q3PostRushKappa16Policy,
    "V13_Q4_PostRush_Kappa11": V13Q4PostRushKappa11Occ0Policy,
    "V13_Q5_MiddayDuty_Fixed": V13Q5MiddayDutyFixedPolicy,
}
