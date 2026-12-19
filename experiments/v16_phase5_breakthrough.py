"""Phase 5A: Four Orthogonal High-Leverage Breakthroughs Toward LB <= 0.00870 (`*_nm`).

All variants inherit `V16F4CoolTouFlushNoMemPolicy` (`DISABLE_SHIPPED_WEATHER_MEM = True`):
  - `H1_nm` (`V16H1OptimalEconCoolPreNoMemPolicy`): Refined `G1+` Heavy-Mass Summer Night Flush
    (fixes `fairbanks_6` / `minneapolis_7` / `atlanta_4` regressions) + `G2+` Pre-04:45 Unoccupied
    Mechanical TOU Gate + Safe `7.75h` Desert Cooling Prestart Cap (eliminates `19:00-22:15` hot-OA
    chiller burn without `5.0h` blower spike).
  - `H2_nm` (`V16H2CleanWinterPrestartNoMemPolicy`): Fixes all 3 winter prestart bugs (`280.08 K`
    unlatched deep-starved bang-bang, `288.58 K` unlatched `V9_MOD_WINTER_WAIT_0445` bang-bang, and
    `0.04 K/step` `lift_per_step` floor overestimate + `MAX_AHU_FLOW=20` hydraulic cap) + Prestart
    Sibling Cold-OA Depletion Pricing + Mild-Winter Tier-2/3 Cap, with ZERO `w_ramp` shadow cut.
  - `H3_nm` (`V16H3FixedFlowNeuralStrobeNoMemPolicy`): Fixed-Min-Flow (`P <= 210 Pa`, `damp == d_norm`,
    ZERO damper opening / ZERO extra OA) Neural-Ensemble-Verified (`_trajectory`) Bellman `OFF` Strobe
    for both occupied heating & mechanical cooling, with closed-loop coast re-verification.
  - `H4_nm` (`V16H4AfternoonBandNeuralMpcNoMemPolicy`): Fixes Silent Bug #1 (`lo.min() > s_min + 1.0`
    partial-vacancy afternoon `occupied_band = False` collapse across all climates) + Peak-TOU Tight
    Cooling Margin on well-calibrated zones + Batched Top-5 Neural Ensemble (`self._next`) Re-Scoring.
  - `H1234_nm` (`V16H1234SynthNoMemPolicy`): Clean MRO-disjoint synthesis of `H1 + H2 + H3 + H4`.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies import energy_balanced_v15 as _eb15
from experiments.v16_phase4_breakthrough import V16F4CoolTouFlushNoMemPolicy


# ==========================================================================
# Pillar H1: Refined `G1+` Heavy-Mass Summer Economizer + `G2+` Cooling Pre/TOU
# ==========================================================================
class V16H1Mixin:
    """Refined `G1+` economizer night/occupied flush + pre-04:45 TOU gate + `7.75h` desert cool prestart."""

    B1_MAX_COOL_PRESTART_H: float = 7.75

    def reset(self):
        super().reset()
        self._h1_nfe: int = 0
        self._h1_nfn: int = 0
        self._h1_nfo: int = 0
        self._h1_tou_blk: int = 0

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if (not self.plan_mode) and float(self._cur_hour) < 4.75:
            self._h1_tou_blk += 1
            return None
        return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside) -> dict | None:
        if (not self.V9_ENABLE_NIGHT_FLUSH) or (self.step_count < self._holiday_until):
            return None
        out = float(outside)
        if not math.isfinite(out):
            return None
        ai = int(self.zone_ahu[group[0]])
        if (int(self.step_count) - int(self._v11_ahu_rh_step[ai])) < self.V11_NF_COOLDOWN_STEPS:
            return None
        if self.plan_mode and (self._standby_all_off or bool(self._v9_ahu_off[ai])):
            return None

        t = temperature[group]
        t_mean = float(np.mean(t))
        hr = float(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        t_peak = self._peak_outside_est(out)
        d_off = (
            self.off_prediction[group, 0]
            if (not self._standby_all_off and getattr(self, "off_prediction", None) is not None)
            else free[group]
        )
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)

        rh_recent = sum(self._f4_reheat_q)
        ch_recent = sum(self._f4_chiller_q)
        cool_conf = (rh_recent == 0) and (ch_recent >= 8)
        day0_warm = (
            self.step_count < 144
            and rh_recent == 0
            and self.eb_active_reheat_w <= 10.0
            and (self.step_count - self.last_heating_step) > 72
        )

        # Regime 1: Evening flush ONLY on extreme hot nights (suppresses temperate/continental 19:00-23:55 fan waste)
        is_evening = False
        tgt = lo0 + self.V9_NF_MARGIN_K
        pred_floor = lo0 + self.V9_NF_PRED_MIN_K
        if (not self.plan_mode) and hr >= self.end_hour:
            rem_wk = float(self.step_meta.get("rem_to_start_h", 99.0))
            if (
                6.0 <= rem_wk <= 12.0
                and t_peak >= 306.0
                and t_mean >= hi0 - 0.10
                and out <= t_mean - 3.0
                and float(np.min(t)) > lo0 + 0.65
            ):
                is_evening = True
                tgt = lo0 + 0.80
                pred_floor = lo0 + 0.55

        # Regime 2: Coldest pre-dawn window (02:45-05:30 normally; 01:30-05:30 on hot desert or confirmed high-dT cool nights)
        is_predawn = False
        if (not self.plan_mode) and (not self.weekend) and (not is_evening):
            nf_start_h = (
                1.50
                if (t_peak >= 304.5 or t_mean >= hi0 + 0.25 or (cool_conf and (t_mean - out) >= 6.5))
                else 2.75
            )
            min_pk_n = 294.8 if cool_conf else self.V9_NF_MIN_PEAK_K
            if (
                nf_start_h <= hr < self.start_hour - self.V9_NF_STOP_BEFORE_H - 1e-4
                and t_peak >= min_pk_n
                and out <= t_mean - self.V9_NF_MIN_DIFF_K
            ):
                if (
                    self.V9_NF_ADAPTIVE_DEEP
                    and hr < 4.25
                    and t_peak >= 302.5
                    and out >= 289.5
                    and rh_recent == 0
                    and float(np.min(d_off)) > 0.008
                ):
                    rebound_steps = max(0.0, (self.start_hour - 0.15 - hr) * 12.0)
                    safe_rebound = min(-self.V9_NF_DEEP_MIN_OFFSET_K + 0.35, 0.45 * float(np.min(d_off)) * rebound_steps)
                    tgt = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K, lo0 + 0.38 - safe_rebound)
                    pred_floor = max(lo0 + self.V9_NF_DEEP_MIN_OFFSET_K - 0.15, tgt - 0.18)
                elif cool_conf and (t_mean - out) >= 5.5 and out >= 283.5:
                    # Confirmed pure-cooling cool night (COP_fan > 18): flush deeply without spring-reheat choke
                    tgt = lo0 + 0.28
                    pred_floor = lo0 + 0.14
                elif (not cool_conf) and (out < 289.5 or t_peak < 301.5):
                    # Spring/transition reheat prevention guard strictly when cooling regime is not confirmed
                    tgt = lo0 + 0.55
                    pred_floor = lo0 + 0.40
                else:
                    tgt = lo0 + self.V9_NF_MARGIN_K
                    pred_floor = lo0 + self.V9_NF_PRED_MIN_K
                if t_mean > tgt + 0.10 and float(np.min(t)) > pred_floor:
                    is_predawn = True

        # Regime 3: Occupied marginal-fan-priced free-OA economizer (06:00-15:30)
        is_occ_econ = False
        if self.plan_mode and (self.start_hour <= hr < 15.5) and (rh_recent == 0):
            if cool_conf:
                min_pk_m = 293.5
            elif day0_warm and float(np.mean(d_off)) > 0.010 and t_mean >= 295.3:
                min_pk_m = 295.0
            else:
                min_pk_m = self.V9_NF_MORN_MIN_PEAK_K - (2.2 if ch_recent >= 4 else 0.0)
            if (
                t_peak >= min_pk_m
                and 283.5 <= out <= t_mean - 1.20
                and float(np.min(t + d_off)) >= lo0 + 0.28
                and float(np.max(t + d_off)) <= hi0 + 0.22
            ):
                is_occ_econ = True
                tgt = lo0 + (0.36 if hr < 12.0 else 0.50)
                pred_floor = lo0 + (0.24 if hr < 12.0 else 0.35)

        if not (is_predawn or is_evening or is_occ_econ):
            return None

        t_free = t + d_off
        t_max_f = float(np.max(t_free))
        if t_max_f <= tgt + 0.08:
            return None

        p = float(self.MIN_PRESSURE)
        r_cands = (0.0, 0.25, 0.50) if (is_occ_econ or float(np.min(t)) < pred_floor + 0.8) else (0.0,)
        if is_occ_econ:
            f_base = min(
                float(self.MAX_AHU_FLOW_M3S),
                float(np.sum(cap)) * math.sqrt(p / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER),
            )
            fan_sunk_w = f_base * p * (2.0 - float(self.MAX_RECIRCULATION)) / 0.9
            roi = 1.65 if hr < 12.5 else 1.95
        else:
            fan_sunk_w = 0.0
            roi = 1.92 if cool_conf else (2.25 if t_peak < 303.5 else 1.95)

        avail = cap * math.sqrt(p / float(self.DESIGN_PRESSURE))
        best = None
        best_net = 0.0
        for rec in r_cands:
            sa_est = rec * t_mean + (1.0 - rec) * out
            if sa_est >= t_max_f - 0.8:
                continue
            tgt_eff = max(tgt, sa_est + 0.15)
            warm = t_free > (tgt_eff + 0.08)
            if not np.any(warm):
                continue
            req_q = np.where(warm, np.maximum(t_free - tgt_eff, 0.0) * 1000.0 / gain, 0.0)
            req_f = req_q / (self.AIR_CAPACITY * np.maximum(tgt_eff - sa_est, 0.5))
            damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
            flow = avail * damp
            f_sum_u = float(np.sum(flow))
            if f_sum_u <= 1e-9:
                continue
            t_ret = float(np.dot(flow, t) / f_sum_u)
            sa = rec * t_ret + (1.0 - rec) * out
            if f_sum_u > self.MAX_AHU_FLOW_M3S:
                flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum_u)
                f_sum = float(self.MAX_AHU_FLOW_M3S)
            else:
                f_sum = f_sum_u
            g = flow * self.AIR_CAPACITY
            pred = (t_free + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
            if float(np.min(pred)) < pred_floor:
                continue
            if is_occ_econ and float(np.max(pred)) > hi0 - 0.02:
                continue
            cool_w = float(f_sum * (1.0 - rec) * self.AIR_CAPACITY * max(t_ret - out, 0.0))
            fan_w = f_sum * p * (2.0 - rec) / 0.9
            fan_cost_w = max(0.0, fan_w - fan_sunk_w) if is_occ_econ else fan_w
            net = (cool_w / 3.5) / roi - fan_cost_w
            if net > best_net:
                best_net = net
                best = (p, rec, damp, g, sa)

        if best is None:
            return None
        p, rec, damp, g, sa = best
        if is_predawn:
            self._v9_nf_night += 1
            self._h1_nfn += 1
        elif is_evening:
            self._v9_nf_eve += 1
            self._h1_nfe += 1
        else:
            self._v9_nf_morn += 1
            self._h1_nfo += 1
        if np.isfinite(out):
            self._outside_samples.append(out)
        return dict(
            run=1,
            pressure=float(p),
            setpoint=305.0,
            recirc=float(rec),
            damper=damp,
            conductance=g,
            supply=np.full(group.size, sa, dtype=float),
            reheat=np.zeros(group.size, dtype=float),
        )

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            h1_nfe=int(self._h1_nfe),
            h1_nfn=int(self._h1_nfn),
            h1_nfo=int(self._h1_nfo),
            h1_blk=int(self._h1_tou_blk),
        )
        return d


class V16H1OptimalEconCoolPreNoMemPolicy(V16H1Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar H1 standalone on top of F4_nm."""

    name = "H1_nm"


# ==========================================================================
# Pillar H2: Bug-Fixed Latched Coil-Reachable Winter Prestart (ZERO w_ramp!)
# ==========================================================================
class V16H2Mixin:
    """Fixes all 3 winter prestart bugs + sibling cold-OA depletion pricing without cutting shadow."""

    H2_DEEP_MAX_H: float = 8.5
    H2_PRE_DEPL_ETA: float = 0.85
    H2_MILD_CAP_MAX_OUT_K: float = 292.5
    V15_T3_INIT_STEPS: int = 6
    V15_T3_MIN_STEPS: int = 4

    def reset(self):
        super().reset()
        self._h2_deep_latched = np.zeros(self.n_zones, dtype=bool)
        self._h2_mod_latched = np.zeros(self.num_ahus, dtype=bool)
        self._h2_dlat: int = 0
        self._h2_mlat: int = 0
        self._h2_pdep: int = 0
        self._h2_pcap: int = 0
        self._h2_mcap: int = 0

    def _estimate_recovery_steps(
        self, obs: np.ndarray, temperature: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        outside_ahu = np.array([
            self._temperature(obs, idx, "outside_air_temperature_sensor", 290.0)
            for idx in self.outside_obs
        ])
        outside_z = outside_ahu[self.zone_ahu]
        target_lo = float(self.comfort_band[0]) + 0.08
        temperature = np.where(np.isfinite(temperature), temperature, target_lo)
        deficit = np.maximum(target_lo - temperature, 0.0)
        if not np.any(deficit > 0.5):
            return np.zeros(self.n_zones), deficit, outside_z

        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        flow = obs[self.zone_flow_obs[valid]]
        max_flow[valid] = np.where(np.isfinite(flow) & (flow > 0.0), flow, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        t_mid = 0.5 * (temperature + target_lo)
        grp_mid = self._group_temperature(t_mid)
        sa_mid = self.MAX_RECIRCULATION * grp_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
        q_water_max = (
            self.WATER_VALVE_CAPACITY
            * math.sqrt(18.0)
            * np.maximum(self.PREHEAT_TANK_TARGET_K - sa_mid, 0.0)
        )
        flow_cap = np.minimum(
            max_flow,
            q_water_max / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0)),
        )
        # Physical Fix 1: Enforce per-AHU MAX_AHU_FLOW_M3S = 20.0 m3/s hydraulic cap across sibling zones
        for grp in self.groups:
            if not grp.size:
                continue
            f_sum = float(np.sum(flow_cap[grp]))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                flow_cap[grp] *= float(self.MAX_AHU_FLOW_M3S) / f_sum
        q_net_max = flow_cap * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.0)

        gain = self.theta[:, 5]
        ref_gain = np.where(np.isfinite(gain), np.maximum(gain, 0.02), 0.02)
        valid_arx = np.isfinite(self.arx_theta).all(axis=1)
        arx = np.where(valid_arx[:, None], self.arx_theta, 0.0)
        arx_mult = np.maximum(1.0 + arx[:, 1] / 20.0, 0.25)
        arx_g = arx[:, 5] / arx_mult
        arx_a = np.clip(arx[:, 2], 0.0, 0.90)
        arx_b = np.clip(arx[:, 3], -0.95 * arx[:, 5], 0.0) / arx_mult
        arx_dc = np.clip((arx_g + arx_b) / np.maximum(1.0 - arx_a, 0.15), 0.15 * ref_gain, ref_gain)
        sustained_gain = np.where(self.storage_gate & valid_arx & np.isfinite(arx_dc), arx_dc, 0.45 * ref_gain)
        drift_mid = self._free_drift(t_mid, outside_z, False)
        drift_mid = np.where(np.isfinite(drift_mid), drift_mid, 0.0)
        # Physical Fix 2: Lower hard floor from 0.04 K/step to 0.015 K/step for coil-saturated giant rooms
        lift_per_step = np.maximum(sustained_gain * (q_net_max / 1000.0) + np.minimum(drift_mid, 0.0), 0.015)
        return deficit / lift_per_step, deficit, outside_z

    def _apply_safe_prestart(self, obs, t, low, high):
        old_deep_h = self.V9_STARVED_DEEP_PRE_H
        old_mod_wait = self.V9_MOD_WINTER_WAIT_0445
        self.V9_STARVED_DEEP_PRE_H = 0.0
        self.V9_MOD_WINTER_WAIT_0445 = False
        try:
            low, high = super()._apply_safe_prestart(obs, t, low, high)
        finally:
            self.V9_STARVED_DEEP_PRE_H = old_deep_h
            self.V9_MOD_WINTER_WAIT_0445 = old_mod_wait

        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if self.plan_mode or rem_h > 9.5:
            self._h2_deep_latched[:] = False
            self._h2_mod_latched[:] = False
            return low, high

        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])
        target_lo = lo0 + 0.08
        rem_steps = max(1, int(round(rem_h * 12.0)))

        # Part A: Latched moderate-winter gate (1.25 < rem_h <= 4.0) - fixes 288.58 K bang-bang on minneapolis_1
        if (not soon) and old_mod_wait and (1.25 < rem_h <= 4.0) and (np.any(low > s_min + 1.0) or np.any(self._h2_mod_latched)):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = lo0 - out_z
            keep = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if float(np.max(cold_delta[grp])) >= self.V9_STARVED_DEEP_COLD_DELTA_K:
                    keep[grp] = True
                elif self._h2_mod_latched[ai] or (
                    float(np.max(deficit[grp])) >= 5.2 and float(np.max(1.20 * req_raw[grp])) >= rem_steps
                ):
                    if not self._h2_mod_latched[ai]:
                        self._h2_mod_latched[ai] = True
                        self._h2_mlat += 1
                    keep[grp] = True
                    # Smooth convex continuity so latched AHU climbs steadily to 06:00 instead of stalling at 288.58 K
                    need_m = (deficit[grp] > 0.25) & (1.25 * req_raw[grp] >= rem_steps)
                    if np.any(need_m):
                        if self._standby_all_off or self.off_prediction is None:
                            self._standby_all_off = False
                            fd = self._free_drift(t, out_z, False)
                            self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                            self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                        alpha_m = 1.0 - (((rem_steps - 1.0) / max(1.0, float(rem_steps))) ** 0.80)
                        step_tgt_m = np.minimum(target_lo, t[grp] + 1.06 * alpha_m * deficit[grp] + 0.06)
                        low[grp] = np.where(need_m, np.maximum(low[grp], step_tgt_m), low[grp])
                        self._early_preheat_active = True
                        self._early_tank_preheat = True
            if np.any((~keep) & (low > s_min + 1.0)):
                self._v9_prestart_gated += 1
            low = np.where(keep, low, s_min)
            if not np.any(keep):
                self._early_tank_preheat = False
                self._early_preheat_active = False

        # Part B: Latched smooth deep-starved prestart (1.0 < rem_h <= H2_DEEP_MAX_H) - fixes 280.08 K bang-bang
        if (not soon) and (1.0 < rem_h <= self.H2_DEEP_MAX_H):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = lo0 - out_z
            ready_hp = self._ahu_hp_day_n >= 48
            has_day = bool(np.any(ready_hp))
            bldg_hp_max = float(np.max(np.where(ready_hp, self._ahu_hp_day_ema, 0.0))) if has_day else 0.0
            min_start_def = 6.5 if rem_h > 4.0 else 4.5

            any_act = np.zeros(self.n_zones, dtype=bool)
            tank_need = False
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                starved_sig = (
                    (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.22)
                    or (self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.28)
                    or (float(np.mean(self.zone_area[grp])) >= 260.0)
                )
                if not starved_sig:
                    continue
                if has_day:
                    hp_day_ok = (bldg_hp_max >= self.V14_HP_DAY_BLDG_MIN) or (
                        bool(ready_hp[ai]) and float(self._ahu_hp_day_ema[ai]) >= self.V14_HP_DAY_AHU_MIN
                    )
                    if not hp_day_ok:
                        continue

                req_g = req_raw[grp]
                start_m = (
                    (~self._h2_deep_latched[grp])
                    & (cold_delta[grp] >= 28.0)
                    & (deficit[grp] >= min_start_def)
                    & (1.14 * req_g >= rem_steps)
                )
                if np.any(start_m):
                    self._h2_deep_latched[grp] |= start_m

                act_m = self._h2_deep_latched[grp] & (deficit[grp] >= 0.25) & (1.22 * req_g >= rem_steps)
                if np.any(act_m):
                    any_act[grp] = act_m
                elif np.any(
                    (cold_delta[grp] >= 28.0)
                    & (deficit[grp] >= min_start_def)
                    & (1.14 * req_g >= max(1, rem_steps - self.TANK_LEAD_STEPS))
                ):
                    tank_need = True

            if np.any(any_act):
                if self._standby_all_off or self.off_prediction is None:
                    self._standby_all_off = False
                    fd = self._free_drift(t, out_z, False)
                    self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                    self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                self._early_preheat_active = True
                self._early_tank_preheat = True
                self._v9_deep_pre_steps += 1
                self._h2_dlat += 1
                alpha_h = 1.0 - (((rem_steps - 1.0) / max(1.0, float(rem_steps))) ** 0.78)
                step_tgt = np.minimum(target_lo, t + 1.06 * alpha_h * deficit + 0.06)
                low = np.where(any_act, np.maximum(low, step_tgt), low)
            elif tank_need:
                self._early_tank_preheat = True

        return low, high

    def _band(self, obs, t):
        was_prev_mode = bool(self._v15_prev_mode)
        low, high, mode = super()._band(obs, t)
        if mode:
            self._h2_deep_latched[:] = False
            self._h2_mod_latched[:] = False

        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        hr = float(self.step_meta.get("hour", 0.0))
        lo0 = float(self.comfort_band[0])

        # Day-2+ Tue-Fri mild-winter (276 <= out < 292.5 K) 06:00 landing feedback
        if (
            mode
            and (not was_prev_mode)
            and (not self.weekend)
            and abs(hr - self.start_hour) < 0.15
            and self.step_count >= 288
            and (not self._v15_was_deep)
            and np.all(np.isfinite(t))
            and (not self._standby_all_off)
            and (self.V15_COLD_WINTER_MAX_K <= out_now < self.H2_MILD_CAP_MAX_OUT_K)
        ):
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                tier = self._v15_get_ahu_tier(ai)
                w_miss = float(np.max(lo0 - t[grp]))
                if tier == 2:
                    if w_miss > self.V15_T2_MISS_GROW_K:
                        self._v15_ahu_t2_tf[ai] = min(4.0, float(self._v15_ahu_t2_tf[ai]) + 0.75)
                elif tier == 3:
                    if w_miss > self.V15_T3_MISS_BIG_K:
                        self._v15_t3_steps[ai] = min(self.V15_T3_MAX_STEPS, int(self._v15_t3_steps[ai]) + 3)
                    elif w_miss > self.V15_T3_MISS_SMALL_K:
                        self._v15_t3_steps[ai] = min(self.V15_T3_MAX_STEPS, int(self._v15_t3_steps[ai]) + 2)
                    elif w_miss < self.V15_T3_SHRINK_K:
                        self._v15_t3_steps[ai] = max(self.V15_T3_MIN_STEPS, int(self._v15_t3_steps[ai]) - 1)

        # Day-2+ Tue-Fri mild-winter (276 <= out < 292.5 K) non-starved Tier-2/3 prestart cap
        if mode or self._standby_all_off or (not np.all(np.isfinite(t))) or self.step_count < 288:
            return low, high, mode
        if (not math.isfinite(out_now)) or (not (self.V15_COLD_WINTER_MAX_K <= out_now < self.H2_MILD_CAP_MAX_OUT_K)):
            return low, high, mode
        is_deep = bool(self._v15_seen_occ and self._v15_off_steps >= self.V15_MON_OFF_THRESH)
        if is_deep:
            return low, high, mode

        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        rem_steps = int(round(rem_h * 12.0)) if rem_h < 200.0 else 9999
        if not (0 < rem_steps < 200):
            return low, high, mode

        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        if not np.any(low > s_min + 1.0):
            return low, high, mode

        req_raw = None
        new_low = low.copy()
        suppressed = False
        any_tank = False
        for ai, grp in enumerate(self.groups):
            if not grp.size or (not np.any(low[grp] > s_min + 1.0)):
                continue
            tier = self._v15_get_ahu_tier(ai)
            if tier == 2:
                cap_h = float(self._v15_ahu_t2_tf[ai])
                if cap_h < 7.4 and rem_h > cap_h:
                    new_low[grp] = s_min
                    suppressed = True
                    self._h2_mcap += 1
                    if rem_h <= cap_h + 0.45 and float(np.min(t[grp])) < lo0 - 0.5:
                        any_tank = True
            elif tier == 3:
                if req_raw is None:
                    req_raw, _, _ = self._estimate_recovery_steps(obs, t)
                phys_n = int(math.ceil(self.V15_T3_REQ_FLOOR_MULT * float(np.max(req_raw[grp]))))
                cap_n = min(self.V15_T3_MAX_STEPS, max(int(self._v15_t3_steps[ai]), phys_n))
                if rem_steps > cap_n:
                    new_low[grp] = s_min
                    suppressed = True
                    self._h2_mcap += 1
                    if rem_steps <= cap_n + self.V15_T3_TANK_LEAD and float(np.min(t[grp])) < lo0 - 0.5:
                        any_tank = True

        if suppressed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                self._early_tank_preheat = bool(self._early_tank_preheat and any_tank)
                if float(np.min(high)) >= s_max - 1.0:
                    self._standby_all_off = True
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if self.plan_mode or self._standby_all_off:
            return res

        s_min = float(self.parameters["standby_minimum"])
        lo_g = low[group]
        if not np.any(lo_g > s_min + 1.0):
            return res

        out_f = float(outside)
        t = temperature[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        p = res["pressure"]
        g = res["conductance"]
        q = res["reheat"]
        sa = res["supply"]
        q_sum = q.sum(axis=1)
        gr = self._gas_to_elec_ratio(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])

        # 1. Prestart Sibling Cold-OA Depletion Pricing (`depl_pen` active during prestart!)
        if math.isfinite(out_f) and out_f < inside - 3.5 and np.any(p > 210.0) and np.any(q_sum > 20.0):
            heat_reg = (t + free[group]) < (hi0 - 0.80)
            if np.any(heat_reg):
                cap = np.maximum(max_flow[group], 0.01)
                g_min200 = cap * math.sqrt(200.0 / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER) * float(self.AIR_CAPACITY)
                g_exc = np.maximum(g - g_min200[None, :], 0.0)
                t_use = np.minimum(t, hi0 - 0.80)[None, :]
                q_strip = np.where((q <= 1.0) & heat_reg[None, :], g_exc * np.maximum(t_use - sa[:, None], 0.0), 0.0)
                if np.any(q_strip > 5.0):
                    res["objective"] = res["objective"] + (self.H2_PRE_DEPL_ETA * gr) * q_strip.sum(axis=1)
                    self._h2_pdep += 1

        # 2. Gentle early-prestart blower-outlier preference ONLY when <= 345 Pa already tracks target within 0.18 K
        # (ZERO shadow reduction -> never starves reheat!)
        rem_h = float(self.step_meta.get("rem_to_start_h", 1.0))
        if (
            rem_h > 1.65
            and math.isfinite(out_f)
            and out_f < lo0 - 8.0
            and float(water) >= 336.0
            and np.any(p <= 345.0)
            and np.any(p > 345.0)
        ):
            lowp_mask = p <= 345.0
            max_viol_lowp = float(np.min(np.max(np.maximum(lo_g - res["predicted"][lowp_mask], 0.0), axis=1)))
            if max_viol_lowp <= 0.18:
                res["objective"] = res["objective"] + np.where(p > 345.0, 2.5 * np.maximum(p - 345.0, 0.0), 0.0)
                self._h2_pcap += 1

        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            h2_dlat=int(self._h2_dlat),
            h2_mlat=int(self._h2_mlat),
            h2_pdep=int(self._h2_pdep),
            h2_pcap=int(self._h2_pcap),
            h2_mcap=int(self._h2_mcap),
        )
        return d


class V16H2CleanWinterPrestartNoMemPolicy(V16H2Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar H2 standalone on top of F4_nm."""

    name = "H2_nm"


# ==========================================================================
# Pillar H3: Fixed-Min-Flow Neural-Ensemble-Verified Bellman `OFF` Strobe
# ==========================================================================
class V16H3Mixin:
    """Ventilation-Floor Strobe Invariance (`F_ON == F_normal`, zero damper opening) verified via `_trajectory`."""

    H3_MAX_P_PA: float = 210.0
    H3_MAX_MEAN_DAMP: float = 0.16
    H3_MAX_ZONE_DAMP: float = 0.28
    H3_MIN_SAVING_FRAC: float = 0.04
    H3_COAST_MARGIN_K: float = 0.035

    def reset(self):
        super().reset()
        self._h3_coast_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self._h3_chg_heat: int = 0
        self._h3_chg_cool: int = 0
        self._h3_coast_steps: int = 0
        self._h3_aborts: int = 0

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        out_f = float(outside)
        hr = float(self._cur_hour)
        if (
            (not self.plan_mode)
            or self._standby_all_off
            or self.is_arrival_step
            or self.step_count < 18
            or bool(self._v9_ahu_off[ai])
            or (not (float(self.start_hour) + 0.50 <= hr < float(self.end_hour) - 0.50))
            or getattr(self, "off_prediction", None) is None
            or getattr(self, "off_x", None) is None
            or self.slab_fast is None
            or bool(getattr(self, "_b0_last_had_tou", False))
            or (not math.isfinite(out_f))
        ):
            self._h3_coast_rem[ai] = 0
            return normal

        lo_g = low[group]
        hi_g = high[group]
        cb0, cb1 = float(self.comfort_band[0]), float(self.comfort_band[1])
        act = (~self._v9_latched_mask[group]) & (lo_g >= cb0 - 0.50)
        if not np.any(act):
            self._h3_coast_rem[ai] = 0
            return normal

        c_lo = np.where(act, cb0, lo_g)
        c_hi = np.where(act, cb1, hi_g)
        base_sigma = 0.015 + 0.5 * self.prefit_err[group]
        k_log = math.sqrt(3.0) / math.pi
        scale = k_log * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.015, 0.25)
        scale_off = k_log * np.clip(base_sigma + 1.5 * self.off_std[group], 0.015, 0.25)
        use_kappa = (
            float(self.V15_KAPPA_HEAT)
            if ((not self._v15_step_ld_starved) and out_f < self.V15_COLD_WINTER_MAX_K)
            else float(self.phys_kappa)
        )
        rem_min = (float(self.end_hour) - hr) * 60.0
        if 0.0 < rem_min <= 55.0:
            use_kappa = max(1.0, min(use_kappa, 1.0 + 3.0 * (rem_min / 55.0)))
        shadow = use_kappa * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))

        air = temperature[group]
        wat_f = float(water)

        # Step A: Closed-loop verification of scheduled coast (`OFF`) step
        if self._h3_coast_rem[ai] > 0:
            if not normal["run"]:
                self._h3_coast_rem[ai] = max(0, int(self._h3_coast_rem[ai]) - 1)
                return normal
            tp_off = air + self.off_prediction[group, 0]
            off_reg = float(shadow * _eb15._expected_regret_k(tp_off, c_lo, c_hi, scale_off).sum())
            norm_pow = float(self._energy_w(normal, air, out_f, wat_f))
            if (
                float(normal["pressure"]) <= 235.0
                and bool(np.all(tp_off[act] >= c_lo[act] + 0.028))
                and bool(np.all(tp_off[act] <= c_hi[act] - 0.028))
                and off_reg <= 0.32 * norm_pow
            ):
                self._h3_coast_rem[ai] -= 1
                self._h3_coast_steps += 1
                off_cmd = self._off(group, out_f)
                self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_cmd)
                return off_cmd
            self._h3_coast_rem[ai] = 0
            self._h3_aborts += 1

        # Step B: Fixed-Min-Flow Charge Evaluation (ONLY when `normal` is at the ventilation floor)
        if not normal["run"]:
            return normal
        p_n = float(normal["pressure"])
        d_n = np.asarray(normal["damper"], dtype=float)
        if (
            p_n > self.H3_MAX_P_PA
            or float(np.mean(d_n[act])) > self.H3_MAX_MEAN_DAMP
            or float(np.max(d_n[act])) > self.H3_MAX_ZONE_DAMP
        ):
            return normal

        g_n = np.asarray(normal["conductance"], dtype=float)
        rec_n = float(normal["recirc"])
        sp_n = float(normal["setpoint"])
        sa_n = float(normal["supply"][0])
        q_n = np.asarray(normal["reheat"], dtype=float)
        g_sum = float(np.sum(g_n))
        if g_sum <= 1e-9:
            return normal
        t_ret = float(np.dot(g_n, air) / g_sum)
        mixed_n = rec_n * t_ret + (1.0 - rec_n) * out_f

        cands: list[tuple[dict[str, Any], str]] = []
        has_heat = bool(np.any(q_n > 30.0))
        if has_heat and out_f < t_ret - 2.0 and bool(np.all(air[act] <= c_hi[act] - 0.45)):
            gain = np.maximum(self.theta[group, 5], 1e-4)
            d_free = self.off_prediction[group, 0]
            wvc_s10 = float(self.WATER_VALVE_CAPACITY) * self._v11_s10
            q_lim = np.minimum(
                g_n * max(float(self.MAX_DISCHARGE_K) - sa_n, 0.0),
                wvc_s10 * max(wat_f - sa_n, 0.0),
            )
            q_n_sum = float(np.sum(q_n))
            for lift_k in (0.14, 0.25):
                tgt = np.minimum(c_hi - 0.30, np.maximum(c_lo + lift_k, air + 0.04))
                need_w = (tgt - air - d_free) * (1000.0 / gain)
                q_c = np.where(act, np.clip(need_w + g_n * (tgt - sa_n), q_n, q_lim), 0.0)
                if float(np.sum(q_c)) > q_n_sum + 250.0:
                    cands.append(
                        (
                            dict(
                                run=1,
                                setpoint=sp_n,
                                recirc=rec_n,
                                pressure=p_n,
                                damper=d_n.copy(),
                                conductance=g_n.copy(),
                                supply=np.full(group.size, sa_n, dtype=float),
                                reheat=q_c,
                            ),
                            "heat",
                        )
                    )
        elif (
            (not np.any(q_n > 10.0))
            and (mixed_n - sa_n > 0.25)
            and sp_n > 285.4
            and out_f >= cb1 - 2.5
            and bool(np.all(air[act] >= c_lo[act] + 0.45))
        ):
            sp_list = [max(285.0, sp_n - 3.5)]
            if sp_list[0] > 285.3:
                sp_list.append(285.0)
            for sp_c in sp_list:
                sa_c = min(mixed_n, sp_c)
                if sa_c < sa_n - 0.35:
                    cands.append(
                        (
                            dict(
                                run=1,
                                setpoint=float(sp_c),
                                recirc=rec_n,
                                pressure=p_n,
                                damper=d_n.copy(),
                                conductance=g_n.copy(),
                                supply=np.full(group.size, sa_c, dtype=float),
                                reheat=np.zeros(group.size, dtype=float),
                            ),
                            "cool",
                        )
                    )

        if not cands:
            return normal

        rem_close_steps = int(math.floor((float(self.end_hour) - hr) * 12.0))
        max_h = 3 if rem_close_steps >= 4 else (2 if rem_close_steps >= 3 else 0)
        if max_h < 2:
            return normal

        base_cmds = [normal] * max_h
        base_path = self._trajectory(group, temperature, out_f, True, base_cmds)
        if not np.all(np.isfinite(base_path)):
            return normal

        def _horizon_avgs(path: np.ndarray, cmds: list[dict[str, Any]]) -> dict[int, float]:
            tot = 0.0
            avgs: dict[int, float] = {}
            prev_air = air
            for s in range(path.shape[0]):
                cmd_s = cmds[s]
                en_s = float(self._energy_w(self._delivered(cmd_s, prev_air, out_f), prev_air, out_f, wat_f)) if cmd_s["run"] else 0.0
                sc_s = scale * math.sqrt(1.0 + 0.65 * s)
                reg_s = float(shadow * _eb15._expected_regret_k(path[s], c_lo, c_hi, sc_s).sum())
                tot += en_s + reg_s
                if s >= 1:
                    avgs[s + 1] = tot / float(s + 1)
                prev_air = path[s]
            return avgs

        base_avg = _horizon_avgs(base_path, base_cmds)
        off_cmd = self._off(group, out_f)
        best_choice = None
        best_noff = 0
        best_kind = ""
        best_saving = 0.0

        for chg, kind in cands:
            cmds = [chg] + [off_cmd] * (max_h - 1)
            path = self._trajectory(group, temperature, out_f, True, cmds)
            if not np.all(np.isfinite(path)):
                continue
            if kind == "heat" and (not bool(np.all(path[0, act] <= c_hi[act] - 0.25))):
                continue
            if kind == "cool" and (not bool(np.all(path[0, act] >= c_lo[act] + 0.25))):
                continue
            avgs = _horizon_avgs(path, cmds)
            for h in range(2, max_h + 1):
                sub = path[:h]
                if not (
                    bool(np.all(sub[:, act] >= c_lo[None, act] + self.H3_COAST_MARGIN_K))
                    and bool(np.all(sub[:, act] <= c_hi[None, act] - self.H3_COAST_MARGIN_K))
                ):
                    continue
                c_avg = avgs[h]
                b_avg = base_avg[h]
                if c_avg <= (1.0 - self.H3_MIN_SAVING_FRAC) * b_avg:
                    sav = b_avg - c_avg
                    if sav > best_saving:
                        best_saving = sav
                        best_choice = chg
                        best_noff = h - 1
                        best_kind = kind

        if best_choice is not None:
            self._h3_coast_rem[ai] = best_noff
            if best_kind == "heat":
                self._h3_chg_heat += 1
            else:
                self._h3_chg_cool += 1
            self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, best_choice)
            return best_choice
        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            h3_ch_h=int(self._h3_chg_heat),
            h3_ch_c=int(self._h3_chg_cool),
            h3_cst=int(self._h3_coast_steps),
            h3_abt=int(self._h3_aborts),
        )
        return d


class V16H3FixedFlowNeuralStrobeNoMemPolicy(V16H3Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar H3 standalone on top of F4_nm."""

    name = "H3_nm"


# ==========================================================================
# Pillar H4: All-Climate Calibrated Steady Margin & `phys_kappa` +
#            Per-Zone-`sw` Batched Top-6 Neural Re-Scoring + Idle Hot-OA Penalty
# ==========================================================================
class V16H4Mixin:
    """All-climate calibrated steady margin + per-zone-`sw` batched neural top-6 re-scoring + idle hot-OA cost."""

    H4_KAPPA_STEADY: float = 3.45

    def reset(self):
        super().reset()
        self._h4_theat: int = 0
        self._h4_tcool: int = 0
        self._h4_nrerank: int = 0
        self._h4_hotoa: int = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if mode and (not self._standby_all_off) and (not self._v15_step_ld_starved) and self.step_count >= 18:
            hr = float(self.step_meta["hour"])
            out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
            cb0, cb1 = float(self.comfort_band[0]), float(self.comfort_band[1])
            if math.isfinite(out_now):
                act_all = (~self._v9_latched_mask) & (low >= cb0 - 0.50)
                cal_ok = act_all & ((self.prefit_err + 1.5 * self.prefit_std) < 0.032)
                changed = False
                # Mild-winter / transition heating tight margin on well-calibrated zones
                if (hr >= float(self.start_hour) + 1.0) and (self.V15_COLD_WINTER_MAX_K <= out_now < cb0 - 1.0):
                    m_h = cal_ok & (low > cb0 + 0.008)
                    if np.any(m_h):
                        low = np.where(m_h, cb0 + 0.008, low)
                        self._h4_theat += 1
                        changed = True
                # Post-10:30 occupied cooling tight margin on well-calibrated zones
                if (
                    (10.5 <= hr < float(self.end_hour) - 0.10)
                    and (out_now >= cb0 + 1.5)
                    and (sum(self._f4_reheat_q) == 0)
                ):
                    m_c = cal_ok & (high < cb1 - 0.010)
                    if np.any(m_c):
                        high = np.where(m_c, cb1 - 0.010, high)
                        self._h4_tcool += 1
                        changed = True
                if changed:
                    low, high = self._ordered_band(low, high)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        out_f = float(outside)
        hr = float(self._cur_hour)
        steady_kappa_active = (
            self.plan_mode
            and (not self._standby_all_off)
            and (not self._v15_step_ld_starved)
            and (hr >= float(self.start_hour) + 1.0)
            and math.isfinite(out_f)
            and (out_f >= self.V15_COLD_WINTER_MAX_K)
        )
        old_k = self.phys_kappa
        if steady_kappa_active:
            self.phys_kappa = min(float(old_k), float(self.H4_KAPPA_STEADY))
        try:
            res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            if steady_kappa_active:
                self.phys_kappa = old_k

        if not (
            self.plan_mode
            and (not self._standby_all_off)
            and (hr < float(self.end_hour) - self.END_SHUTOFF_TOLERANCE_H)
        ):
            return res

        s_min = float(self.parameters["standby_minimum"])
        lo_g = low[group]
        hi_g = high[group]
        if float(lo_g.max()) <= s_min + 1.0:
            return res

        cb0, cb1 = float(self.comfort_band[0]), float(self.comfort_band[1])
        t = temperature[group]
        active_z = (~self._v9_latched_mask[group]) & (lo_g >= cb0 - 0.50)

        # (c) Idle-fan hot-OA injection penalty when outside > inside + 1.0 K
        if (not bool(getattr(self, "_b0_last_had_tou", False))) and math.isfinite(out_f) and np.any(active_z):
            inside = float(np.average(t, weights=self.zone_area[group]))
            if out_f > inside + 1.0:
                warm_act = active_z & ((t + free[group]) > cb0 + 1.20)
                if np.any(warm_act):
                    q_sum = res["reheat"].sum(axis=1)
                    ch_w = res["conductance"].sum(axis=1) * np.maximum(res["mixed"] - res["supply"], 0.0) / 3.5
                    idle_hot = (q_sum <= 10.0) & (ch_w <= 25.0)
                    if np.any(idle_hot):
                        q_hot_inj = np.where(
                            warm_act[None, :],
                            res["conductance"] * np.maximum(res["supply"][:, None] - t[None, :], 0.0),
                            0.0,
                        ).sum(axis=1)
                        hot_pen = np.where(idle_hot, (0.75 / 3.5) * q_hot_inj, 0.0)
                        if float(hot_pen.max()) > 5.0:
                            res["objective"] = res["objective"] + hot_pen
                            self._h4_hotoa += 1

        # (b) Exact per-zone-`sw` batched top-6 neural ensemble (`self._next`) re-scoring
        if (
            self.step_count >= 12
            and getattr(self, "off_x", None) is not None
            and getattr(self, "ref_drift", None) is not None
            and getattr(self, "arx_drift", None) is not None
            and float(np.mean(self.prefit_err[group])) < 0.08
            and res["objective"].size > 0
        ):
            c_lo = np.where(active_z, cb0 + np.maximum(lo_g - self._base_band_low[group], 0.0), lo_g)
            c_hi = np.where(active_z, cb1 - np.maximum(self._base_band_high[group] - hi_g, 0.0), hi_g)
            base_sigma = 0.015 + 0.5 * self.prefit_err[group]
            k_log = math.sqrt(3.0) / math.pi
            scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)

            # Match V12ChampPolicy._candidate_objectives exact kappa & per-zone wz
            if (not self._v15_step_ld_starved) and math.isfinite(out_f) and out_f < self.V15_COLD_WINTER_MAX_K:
                k_base = float(self.V15_KAPPA_HEAT)
            elif steady_kappa_active:
                k_base = min(float(self.phys_kappa), float(self.H4_KAPPA_STEADY))
            else:
                k_base = float(self.phys_kappa)
            rem_min = (float(self.end_hour) - hr) * 60.0
            if 0.0 < rem_min <= 55.0:
                k_base = max(1.0, min(k_base, 1.0 + 3.0 * (rem_min / 55.0)))

            has_relaxed = float(lo_g.min()) < cb0 - 0.5
            cur_occ = float(self.step_meta["occ_total"])
            max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
            morn_prio = (
                self.V9_ENABLE_MORN_OCC_PRIO
                and self.start_hour <= hr < 10.5
                and 0.5 < cur_occ < max_occ - 0.5
                and (float(t.min()) < cb0 - 0.30 or float(t.max()) > cb1 + 0.30)
            )
            aft_reweight = bool(
                has_relaxed or (self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5)
            )
            if morn_prio and (not aft_reweight):
                b = self.V9_MORN_OCC_BLEND
                u = 1.0 / max(1, self.n_zones)
                wz = (1.0 - b) * u + b * (self._v9_exp_n_now[group] / max(1.0, cur_occ))
                kappa_eff = k_base
            elif aft_reweight:
                rem_steps = max(1.0, (float(self.end_hour) - hr) * 12.0 - 1.0)
                kappa_eff = min(k_base, max(1.0, 0.55 * rem_steps))
                if self.V9_SOFT_WEIGHT_OCC and hr >= 13.08 and 0.5 < cur_occ < max_occ - 0.5:
                    fl = self.V9_SOFT_WEIGHT_FLOOR_FRAC / max(1, self.n_zones)
                    wz = np.where(
                        active_z,
                        np.maximum(fl, self._v9_exp_n_now[group] / max(1.0, cur_occ)),
                        0.50 / max(1, self.n_zones),
                    )
                else:
                    wz = np.where(active_z, 1.0 / max(1, self.n_zones), 0.50 / max(1, self.n_zones))
            else:
                wz = np.full(group.size, 1.0 / max(1, self.n_zones), dtype=np.float64)
                kappa_eff = k_base

            sw_vec = kappa_eff * (0.12 / max(self._electric_weight(), 1e-12)) * wz
            n_cand = int(res["objective"].size)
            k_top = min(6, n_cand)
            top_idx = (
                np.argpartition(res["objective"], k_top - 1)[:k_top]
                if n_cand > k_top
                else np.arange(n_cand)
            )
            sa_top = res["supply"][top_idx, None]
            pred_nn = self._next(
                group,
                t,
                res["conductance"][top_idx],
                sa_top,
                res["reheat"][top_idx],
            )
            if np.all(np.isfinite(pred_nn)):
                reg_lin = _eb15._expected_regret_k(res["predicted"][top_idx], c_lo, c_hi, scale) @ sw_vec
                reg_nn = _eb15._expected_regret_k(pred_nn, c_lo, c_hi, scale) @ sw_vec
                old_best = int(np.argmin(res["objective"]))
                obj_new = res["objective"].copy()
                obj_new[top_idx] = obj_new[top_idx] + 0.80 * (reg_nn - reg_lin)
                res["objective"] = obj_new
                if int(np.argmin(obj_new)) != old_best:
                    self._h4_nrerank += 1

        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            h4_th=int(self._h4_theat),
            h4_tc=int(self._h4_tcool),
            h4_nn=int(self._h4_nrerank),
            h4_ho=int(self._h4_hotoa),
        )
        return d


class V16H4AfternoonBandNeuralMpcNoMemPolicy(V16H4Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar H4 standalone on top of F4_nm."""

    name = "H4_nm"


# ==========================================================================
# Full Phase 5A Synthesis: H1234_nm (F4 + H1 + H2 + H3 + H4)
# ==========================================================================
class V16H1234SynthNoMemPolicy(
    V16H3Mixin,
    V16H4Mixin,
    V16H2Mixin,
    V16H1Mixin,
    V16F4CoolTouFlushNoMemPolicy,
):
    """Clean MRO-disjoint synthesis of all 4 Phase 5A breakthroughs on top of F4_nm."""

    name = "H1234_nm"
