"""Phase 4B: Four Orthogonal First-Principles Trajectory & Plant Breakthroughs (`*_nm`).

All variants inherit `V16F4CoolTouFlushNoMemPolicy` (`DISABLE_SHIPPED_WEATHER_MEM = True`):
  - `G1_nm` (`V16G1OptimalEconFlushNoMemPolicy`): Fan-Optimal Pre-Dawn (`02:45-05:30`) +
    Spring-Reheat-Safe + Marginal-Fan-Priced Occupied (`06:00-15:30`) Free-OA Economizer.
  - `G2_nm` (`V16G2RetentionCoolTouNoMemPolicy`): Online-Capacitance-Scaled Cooling JIT (`5.0h`)
    + Hard Pre-04:45 Unoccupied Mechanical TOU Gate + Retention-Calibrated Low-P (`<=225 Pa`) TOU.
  - `G3_nm` (`V16G3WinterPrestartDeplNoMemPolicy`): Latched Smooth Deep-Starved Prestart (fixes
    `280.08 K` `deficit >= 14.0 K` bang-bang bug) + Prestart Sibling Cold-OA Depletion Pricing +
    Prestart `shadow` Moderation (ON-only, never falsely turns OFF) + Mild-Winter Tier-2/3 Cap.
  - `G4_nm` (`V16G4CleanCoolSatHydNoMemPolicy`): Clean `1 K` Cooling SAT + `p_3rd`/`p_4th`
    Multi-Outlier Pressures (ZERO `f3_bld`/`f3_t22`) + `MAX_AHU_FLOW=20` Starved Damper Priority.
  - `G1234_nm` (`V16G1234SynthNoMemPolicy`): Clean MRO-disjoint synthesis of `F4 + G1 + G2 + G3 + G4`.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from experiments.v16_phase4_breakthrough import V16F4CoolTouFlushNoMemPolicy


# ==========================================================================
# Pillar G1: Fan-Optimal Pre-Dawn + Marginal-Fan Occupied Free-OA Economizer
# ==========================================================================
class V16G1Mixin:
    """Overrides `_v9_try_night_flush` cleanly to cut 19:00-02:45 fan waste and unlock occupied free-OA."""

    def reset(self):
        super().reset()
        self._g1_nfe: int = 0
        self._g1_nfn: int = 0
        self._g1_nfo: int = 0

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

        # Regime 2: Coldest pre-dawn window (02:45-05:30 normally; 01:30-05:30 on hot desert nights)
        is_predawn = False
        if (not self.plan_mode) and (not self.weekend) and (not is_evening):
            nf_start_h = 1.50 if (t_peak >= 304.5 or t_mean >= hi0 + 0.25) else 2.75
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
                elif out < 289.5 or t_peak < 301.5:
                    # Spring/cool-night reheat prevention guard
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
            roi = 2.25 if t_peak < 303.5 else 1.95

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
            self._g1_nfn += 1
        elif is_evening:
            self._v9_nf_eve += 1
            self._g1_nfe += 1
        else:
            self._v9_nf_morn += 1
            self._g1_nfo += 1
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
        d.update(g1_nfe=int(self._g1_nfe), g1_nfn=int(self._g1_nfn), g1_nfo=int(self._g1_nfo))
        return d


class V16G1OptimalEconFlushNoMemPolicy(V16G1Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar G1 standalone on top of F4_nm."""

    name = "G1_nm"


# ==========================================================================
# Pillar G2: Retention-Calibrated Cooling Prestart & Low-P TOU Storage
# ==========================================================================
class V16G2Mixin:
    """Overrides `_first_law_cool_steps` and `_cooling_storage_v` for true retention/TOU physics."""

    B1_MAX_COOL_PRESTART_H: float = 5.0
    B1_COOL_EFF_PRESSURE_PA: float = 230.0
    B1_COOL_SAFETY_MULT: float = 1.14
    V15_DES_UP_MAX_P_PA: float = 225.0
    V16_DESERT_MAX_P_PA: float = 225.0
    V16_DESERT_T_FLOOR: float = 294.65
    V15_TROP_MORN_FLOOR_K: float = 294.85
    V15_TROP_MORN_ETA: float = 1.04
    V15_TROP_MORN_MAX_P_PA: float = 215.0

    def reset(self):
        super().reset()
        self._g2_cscale_steps: int = 0
        self._g2_tou_blk: int = 0
        self._g2_tou_act: int = 0

    def _first_law_cool_steps(self, t, outside_z, max_flow):
        k_eff, excess = super()._first_law_cool_steps(t, outside_z, max_flow)
        if self.step_count >= 48 and np.any(excess > 0.04):
            c_scale = np.clip(
                0.55 + 0.45 * (self.initial_gain / np.maximum(self.theta[:, 5], 0.03)),
                0.58,
                1.25,
            )
            k_eff = k_eff * c_scale
            self._g2_cscale_steps += 1
        return k_eff, excess

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if (not self.plan_mode) and float(self._cur_hour) < 4.75:
            self._g2_tou_blk += 1
            return None
        mass_ratio = float(
            np.clip(
                np.median(self.initial_gain[group] / np.maximum(self.theta[group, 5], 0.03)),
                0.55,
                1.45,
            )
        )
        eta_des = float(np.clip(0.98 + 0.18 * mass_ratio, 1.06, 1.26))
        old_u = self.V15_DES_UP_ETA
        old_d = self.V16_DESERT_ETA
        self.V15_DES_UP_ETA = eta_des
        self.V16_DESERT_ETA = min(eta_des, 1.18)
        try:
            sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        finally:
            self.V15_DES_UP_ETA = old_u
            self.V16_DESERT_ETA = old_d
        if sv is not None:
            self._g2_tou_act += 1
        return sv

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            g2_cs=int(self._g2_cscale_steps),
            g2_blk=int(self._g2_tou_blk),
            g2_act=int(self._g2_tou_act),
        )
        return d


class V16G2RetentionCoolTouNoMemPolicy(V16G2Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar G2 standalone on top of F4_nm."""

    name = "G2_nm"


# ==========================================================================
# Pillar G3: Latched Deep-Starved Prestart + Prestart `depl_pen` & Shadow +
#            Clean Non-Starved Mild-Winter Tier-2/3 Prestart Cap
# ==========================================================================
class V16G3Mixin:
    """Overrides `_apply_safe_prestart`, `_band`, and `_candidate_objectives` for winter prestart."""

    G3_DEEP_MAX_H: float = 8.0
    G3_PRE_DEPL_ETA: float = 0.82
    G3_MILD_CAP_MAX_OUT_K: float = 292.5
    V15_T3_INIT_STEPS: int = 6
    V15_T3_MIN_STEPS: int = 4

    def reset(self):
        super().reset()
        self._g3_deep_latched = np.zeros(self.n_zones, dtype=bool)
        self._g3_dlat: int = 0
        self._g3_pdep: int = 0
        self._g3_mcap: int = 0

    def _apply_safe_prestart(self, obs, t, low, high):
        old_deep_h = self.V9_STARVED_DEEP_PRE_H
        self.V9_STARVED_DEEP_PRE_H = 0.0
        try:
            low, high = super()._apply_safe_prestart(obs, t, low, high)
        finally:
            self.V9_STARVED_DEEP_PRE_H = old_deep_h

        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if self.plan_mode or rem_h > 9.5:
            self._g3_deep_latched[:] = False
            return low, high

        if (not soon) and (1.0 < rem_h <= self.G3_DEEP_MAX_H):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            lo0 = float(self.comfort_band[0])
            cold_delta = lo0 - out_z
            rem_steps = max(1, int(round(rem_h * 12.0)))
            target_lo = lo0 + 0.08

            ready_hp = self._ahu_hp_day_n >= 48
            has_day = bool(np.any(ready_hp))
            bldg_hp_max = float(np.max(np.where(ready_hp, self._ahu_hp_day_ema, 0.0))) if has_day else 0.0
            max_fl = self.step_meta.get("max_flow") if getattr(self, "step_meta", None) else None
            min_start_def = 7.5 if rem_h > 4.0 else 5.0

            any_act = np.zeros(self.n_zones, dtype=bool)
            tank_need = False
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                starved_sig = (
                    (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.25)
                    or (self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.30)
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

                f_sum = float(np.sum(max_fl[grp])) if max_fl is not None else 2.0 * float(grp.size)
                flow_share = min(1.42, max(1.0, 0.80 * f_sum / float(self.MAX_AHU_FLOW_M3S)))
                req_hyd = req_raw[grp] * flow_share

                start_m = (
                    (~self._g3_deep_latched[grp])
                    & (cold_delta[grp] >= 30.0)
                    & (deficit[grp] >= min_start_def)
                    & (1.12 * req_hyd >= rem_steps)
                )
                if np.any(start_m):
                    self._g3_deep_latched[grp] |= start_m

                act_m = self._g3_deep_latched[grp] & (deficit[grp] >= 0.30) & (1.22 * req_hyd >= rem_steps)
                if np.any(act_m):
                    any_act[grp] = act_m
                elif np.any(
                    (cold_delta[grp] >= 30.0)
                    & (deficit[grp] >= min_start_def)
                    & (1.12 * req_hyd >= max(1, rem_steps - self.TANK_LEAD_STEPS))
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
                self._g3_dlat += 1
                alpha_h = 1.0 - (((rem_steps - 1.0) / max(1.0, float(rem_steps))) ** 0.76)
                step_tgt = np.minimum(target_lo, t + 1.06 * alpha_h * deficit + 0.06)
                low = np.where(any_act, np.maximum(low, step_tgt), low)
            elif tank_need:
                self._early_tank_preheat = True

        return low, high

    def _band(self, obs, t):
        was_prev_mode = bool(self._v15_prev_mode)
        low, high, mode = super()._band(obs, t)
        if mode:
            self._g3_deep_latched[:] = False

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
            and (self.V15_COLD_WINTER_MAX_K <= out_now < self.G3_MILD_CAP_MAX_OUT_K)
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
        if (not math.isfinite(out_now)) or (not (self.V15_COLD_WINTER_MAX_K <= out_now < self.G3_MILD_CAP_MAX_OUT_K)):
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
                    self._g3_mcap += 1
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
                    self._g3_mcap += 1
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
                    res["objective"] = res["objective"] + (self.G3_PRE_DEPL_ETA * gr) * q_strip.sum(axis=1)
                    self._g3_pdep += 1

        # 2. Smooth prestart shadow moderation on ON candidates (never falsely shuts AHU OFF!)
        rem_h = float(self.step_meta.get("rem_to_start_h", 1.0))
        if (
            rem_h > 0.85
            and math.isfinite(out_f)
            and out_f < lo0 - 6.0
            and np.any(p <= 265.0)
            and np.any(p > 265.0)
        ):
            w_ramp = min(1.0, max(0.28, (4.5 - min(rem_h, 4.5)) / 3.65))
            if w_ramp < 0.999:
                pred = res["predicted"]
                hi_g = high[group]
                viol = np.maximum(lo_g - pred, 0.0) + np.maximum(pred - hi_g, 0.0)
                pen_raw = float(self.parameters["comfort_cost"]) * (viol + 2.0 * (viol * viol)).sum(axis=1)
                res["objective"] = res["objective"] - (1.0 - w_ramp) * pen_raw
                if np.any(lo_g > (t + free[group]) + 0.08):
                    res["off_objective"] = max(float(res["off_objective"]), float(np.min(res["objective"])) + 1.0)

        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(g3_dlat=int(self._g3_dlat), g3_pdep=int(self._g3_pdep), g3_mcap=int(self._g3_mcap))
        return d


class V16G3WinterPrestartDeplNoMemPolicy(V16G3Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar G3 standalone on top of F4_nm."""

    name = "G3_nm"


# ==========================================================================
# Pillar G4: Clean `1 K` Cool SAT + `p_3rd`/`p_4th` + `MAX_AHU_FLOW=20` Priority
# ==========================================================================
class V16G4Mixin:
    """Clean actuator optimization without `f3_bld` or `f3_t22` regressions."""

    G4_COOL_SAT_BASE = np.array(
        [285.0, 286.0, 287.0, 288.0, 289.0, 290.0, 291.0, 292.0, 293.0, 295.0, 297.0, 299.0, 302.0, 305.0],
        dtype=np.float64,
    )

    def reset(self):
        super().reset()
        self._g4_p34: int = 0
        self._g4_fprio: int = 0

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        trop_active = (
            self._v15_step_trop24_ok
            and self.plan_mode
            and (self.V15_TROP_MORN_START_H <= float(self._cur_hour) < 12.0)
            and np.isfinite(outside)
            and self._is_flat_tropical(float(outside))
        )
        old_fl = self.V17_TROP_T_FLOOR
        if trop_active:
            self.V17_TROP_T_FLOOR = self.V15_TROP_MORN_FLOOR_K
        try:
            return self._g4_b3_core(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            if trop_active:
                self.V17_TROP_T_FLOOR = old_fl

    def _g4_b3_core(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        inv_g = 1000.0 / gain
        cap = np.maximum(max_flow[group], 0.01)
        inv_cap = 1.0 / cap
        inside = float(np.dot(t, self._v11_grp_w[ai]))
        td = t + d
        heat = (lo - td) * inv_g
        heat_flow = np.maximum(heat, 0.0) / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5))
        has_heat = bool(heat_flow.max() > 0.0)
        self._v16_desert_active = False
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if storage_v is not None:
            t_peak = self._peak_outside_est(float(outside)) if np.isfinite(outside) else 290.0
            t_fl_use = float(
                getattr(
                    self,
                    "_v17_active_tou_floor",
                    self.V16_DESERT_T_FLOOR if t_peak >= self.V16_DESERT_PEAK_MIN_K else self.V17_TROP_T_FLOOR,
                )
            )
            hi_gen = np.minimum(hi, np.maximum(t_fl_use, td - self.TOU_MAX_STEP_DROP))
            cooling = np.maximum(td - hi_gen, 0.0) * inv_g
        else:
            hi_gen = hi
            cooling = np.maximum(td - hi, 0.0) * inv_g
        has_cool = bool(cooling.max() > 0.0)

        if (not has_cool) and math.isfinite(outside) and outside < inside - 2.0 and float(td.max()) < float(hi.min()) - 0.5:
            max_ret = float(t.max())
            mixed_hi = self.MAX_RECIRCULATION * max_ret + (1.0 - self.MAX_RECIRCULATION) * outside
            base = self._sat_base
            keep = base[base <= mixed_hi + 0.5]
            sp = np.append(keep, 305.0) if (keep.size == 0 or keep[-1] < 304.9) else keep
            rec = np.full(sp.size, self.MAX_RECIRCULATION)
        else:
            old_base = self._sat_base
            if has_cool and (not has_heat):
                self._sat_base = self.G4_COOL_SAT_BASE
            try:
                sp, rec = self._operating_points(group, temperature, high, outside)
            finally:
                self._sat_base = old_base

        wvc_s20 = self._v11_wvc_s20
        ac = self.AIR_CAPACITY
        dp_des = self.DESIGN_PRESSURE
        inv_dp = self._v11_inv_dp
        max_dk = self.MAX_DISCHARGE_K

        def _needed(sa):
            if has_cool:
                cg = hi_gen - sa
                cf = np.where(cg > 0.10, cooling / (ac * np.maximum(cg, 0.10)), 0.0)
                if not has_heat:
                    return cf
            if has_heat:
                wh = wvc_s20 * np.maximum(water - sa, 0.0)
                hf = np.minimum(heat_flow, wh / (ac * np.maximum(max_dk - sa, 0.1)))
                return np.maximum(cf, hf) if has_cool else hf
            return np.zeros((sa.shape[0], group.size), dtype=float)

        def _pk_from_ratio(ratio_arr, k: int):
            if group.size < k:
                m = ratio_arr.max(axis=1)
                return np.minimum(np.maximum(dp_des * (m * m), 200.0), 2000.0)
            ratios = np.partition(ratio_arr, -k, axis=1)[:, -k]
            return np.minimum(np.maximum(dp_des * (ratios * ratios), 200.0), 2000.0)

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed0 = _needed(sa0)
        ratio0 = needed0 * inv_cap
        rm0 = ratio0.max(axis=1)
        full0 = np.minimum(np.maximum(dp_des * (rm0 * rm0), 200.0), 2000.0)
        p2_0 = _pk_from_ratio(ratio0, 2)
        p3_0 = _pk_from_ratio(ratio0, 3) if group.size >= 5 else p2_0
        p4_0 = _pk_from_ratio(ratio0, 4) if group.size >= 8 else p3_0

        n0 = sp.size
        idx_l = [np.arange(n0)]
        slices: list[tuple[int, int, int]] = []
        off = n0
        has_m4 = has_m8 = has_m9 = False
        conds = [
            (full0 > 350.0, 1),
            (full0 > 240.0, 2),
            (full0 > 450.0, 3),
            ((full0 - p2_0) > 60.0, 4),
            (full0 > 400.0, 5),
            (full0 > 310.0, 6),
            (full0 > 460.0, 7),
        ]
        if group.size >= 5:
            conds.append((((full0 - p3_0) > 80.0) & ((p2_0 - p3_0) > 30.0), 8))
        if group.size >= 8:
            conds.append((((full0 - p4_0) > 110.0) & ((p3_0 - p4_0) > 30.0), 9))
        for cond, mc in conds:
            ii = np.flatnonzero(cond)
            if ii.size:
                idx_l.append(ii)
                nxt = off + ii.size
                slices.append((mc, off, nxt))
                off = nxt
                if mc == 4:
                    has_m4 = True
                elif mc == 8:
                    has_m8 = True
                    self._g4_p34 += 1
                elif mc == 9:
                    has_m9 = True
                    self._g4_p34 += 1
        if slices:
            idx = np.concatenate(idx_l)
            sp, rec = sp[idx], rec[idx]
            full0_i = full0[idx]
            p2_0_i = p2_0[idx] if has_m4 else None
            p3_0_i = p3_0[idx] if has_m8 else None
            p4_0_i = p4_0[idx] if has_m9 else None
            needed0_i = needed0[idx]
        else:
            full0_i = full0
            p2_0_i = p3_0_i = p4_0_i = None
            needed0_i = needed0

        def _pm(f, p2, p3, p4):
            if not slices:
                return f
            out_p = f.copy()
            for mc, s, e in slices:
                if mc == 1:
                    out_p[s:e] = np.maximum(200.0, 0.55 * f[s:e])
                elif mc == 2:
                    out_p[s:e] = 200.0
                elif mc == 3:
                    out_p[s:e] = np.maximum(200.0, 0.30 * f[s:e])
                elif mc == 4:
                    out_p[s:e] = p2[s:e]
                elif mc == 5:
                    out_p[s:e] = np.maximum(200.0, 0.75 * f[s:e])
                elif mc == 6:
                    out_p[s:e] = 260.0
                elif mc == 7:
                    out_p[s:e] = 340.0
                elif mc == 8:
                    out_p[s:e] = p3[s:e]
                elif mc == 9:
                    out_p[s:e] = p4[s:e]
            return out_p

        p = _pm(full0_i, p2_0_i, p3_0_i, p4_0_i)
        available = cap * np.sqrt(p[:, None] * inv_dp)
        damp = np.minimum(np.maximum(needed0_i / available, self.MIN_DAMPER), 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed = _needed(sa)
        ratio1 = needed * inv_cap
        rm1 = ratio1.max(axis=1)
        full = np.minimum(np.maximum(dp_des * (rm1 * rm1), 200.0), 2000.0)
        p = _pm(
            full,
            _pk_from_ratio(ratio1, 2) if has_m4 else None,
            _pk_from_ratio(ratio1, 3) if has_m8 else None,
            _pk_from_ratio(ratio1, 4) if has_m9 else None,
        )
        available = cap * np.sqrt(p[:, None] * inv_dp)
        damp = np.minimum(np.maximum(needed / available, self.MIN_DAMPER), 1.0)
        flow = available * damp
        f_sum_unr = flow.sum(axis=1)

        # Starved-zone MAX_AHU_FLOW=20 damper priority slice (heating only)
        if has_heat and (not has_cool):
            def_z = lo - td
            if float(def_z.max()) > 1.2 and np.any(def_z < 0.20) and np.any(def_z >= 1.0):
                ov = np.flatnonzero(f_sum_unr > self.MAX_AHU_FLOW_M3S * 1.01)
                if ov.size:
                    sat_mask = def_z < 0.20
                    d_prio = damp[ov].copy()
                    d_prio[:, sat_mask] = np.minimum(d_prio[:, sat_mask], 0.16)
                    f_prio = available[ov] * d_prio
                    damp = np.vstack((damp, d_prio))
                    flow = np.vstack((flow, f_prio))
                    f_sum_unr = np.concatenate((f_sum_unr, f_prio.sum(axis=1)))
                    sp = np.concatenate((sp, sp[ov]))
                    rec = np.concatenate((rec, rec[ov]))
                    p = np.concatenate((p, p[ov]))
                    self._g4_fprio += 1

        ret = np.dot(flow, t) / np.maximum(f_sum_unr, 1e-9)
        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        f_scale = np.minimum(1.0, self.MAX_AHU_FLOW_M3S / np.maximum(f_sum_unr, 1e-9))
        g = (flow * f_scale[:, None]) * ac
        w_sa = np.maximum(water - sa, 0.0)
        kv = self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 0.5)
        q = np.minimum(
            np.maximum(heat + g * (lo - sa), 0.0),
            np.minimum(g * np.maximum(max_dk - sa, 0.0), wvc_s20 * w_sa),
        )
        vsdp = q / kv
        vs_max = vsdp.max(axis=1)
        th10 = np.flatnonzero(vs_max > self._v11_s10)
        th45 = np.flatnonzero(vs_max > self._v11_s45)
        if th10.size or th45.size:
            parts_i = [np.arange(p.size)]
            parts_q = [q]
            parts_v = [vsdp]
            if th10.size:
                parts_i.append(th10)
                q10 = np.minimum(q[th10], self._v11_s10 * kv[th10])
                parts_q.append(q10)
                parts_v.append(q10 / kv[th10])
            if th45.size:
                parts_i.append(th45)
                q45 = np.minimum(q[th45], self._v11_s45 * kv[th45])
                parts_q.append(q45)
                parts_v.append(q45 / kv[th45])
            ii = np.concatenate(parts_i)
            q = np.vstack(parts_q)
            vsdp = np.vstack(parts_v)
            sp, rec, mixed, sa, p, damp, g = (v[ii] for v in (sp, rec, mixed, sa, p, damp, g))

        g_k = gain * 0.001
        predicted = (td + g_k * (g * sa + q)) / (1.0 + g_k * g)
        g_sum = g.sum(axis=1)
        flow_sum = g_sum * self._v11_inv_ac
        fan = flow_sum * p * (2.0 - rec) * (1.0 / 0.9)
        chiller = g_sum * np.maximum(mixed - sa[:, 0], 0.0) * (1.0 / 3.5)
        gr = self._gas_to_elec_ratio(self._cur_hour)
        power = fan + chiller + gr * q.sum(axis=1)
        vm2 = vsdp.max(axis=1)
        power += vsdp.sum(axis=1) * (3.0 / 0.98) * np.minimum(vm2 * vm2, 20.0)

        if self._v12_skip_b3_reg:
            if storage_v is not None:
                self.v7_tou_storage_steps += 1
            return dict(
                power=power,
                objective=power,
                off_objective=0.0,
                setpoint=sp,
                recirc=rec,
                pressure=p,
                dampers=damp,
                supply=sa[:, 0],
                mixed=mixed,
                conductance=g,
                reheat=q,
                predicted=predicted,
            )

        credit_on = None
        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = float(getattr(self, "_v17_active_tou_floor", self.TOU_T_FLOOR))
            cool_stored_k = np.maximum(np.maximum(td, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = (cool_stored_k * storage_v).sum(axis=1)
            pmax = float(getattr(self, "_v17_active_tou_pmax", 2000.0))
            if getattr(self, "_v16_desert_active", False) and pmax < 1999.0:
                hi_p = p > pmax + 1e-6
                if np.any(hi_p) and np.any(~hi_p):
                    credit_on = np.where(hi_p, 0.0, credit_on)

        s_min = float(self.parameters["standby_minimum"])
        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(lo.min()) > s_min + 1.0
        )
        if occupied_band:
            c_lo = self.comfort_band[0] + np.maximum(lo - self._base_band_low[group], 0.0)
            c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - hi, 0.0)
            base_sigma = 0.015 + 0.5 * self.prefit_err[group]
            k_log = math.sqrt(3.0) / math.pi
            scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)
            scale_off = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.off_std[group], 0.015), 0.25)
            shadow = self.phys_kappa * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))
            inv_s = 1.0 / scale
            dl = c_lo - predicted
            dh = predicted - c_hi
            reg = scale * (np.logaddexp(dl * inv_s, 0.0) + np.logaddexp(dh * inv_s, 0.0))
            if float(dl.max()) > 5.0 or float(dh.max()) > 5.0:
                dv = np.maximum(dl, 0.0) + np.maximum(dh, 0.0)
                ex = np.maximum(dv - 5.0, 0.0)
                reg = reg + (ex * ex) * 0.2
            obj = power + shadow * reg.sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            tp_off = t + self.off_prediction[group, 0]
            inv_so = 1.0 / scale_off
            dlo = c_lo - tp_off
            dho = tp_off - c_hi
            rego = scale_off * (np.logaddexp(dlo * inv_so, 0.0) + np.logaddexp(dho * inv_so, 0.0))
            if float(dlo.max()) > 5.0 or float(dho.max()) > 5.0:
                dvo = np.maximum(dlo, 0.0) + np.maximum(dho, 0.0)
                exo = np.maximum(dvo - 5.0, 0.0)
                rego = rego + (exo * exo) * 0.2
            off_objective = float(shadow * rego.sum())
        else:
            shadow = self.parameters["comfort_cost"]
            viol = np.maximum(lo - predicted, 0.0) + np.maximum(predicted - hi, 0.0)
            obj = power + shadow * (viol + 2.0 * (viol * viol)).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if self.plan_mode and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H:
                reserve = 0.02 * (self.model_error[group] > 0.02)
                lo = np.minimum(lo, self.comfort_band[0] + reserve)
                hi = np.maximum(hi, self.comfort_band[1] - reserve)
            tp = t + self.off_prediction[group, 0]
            off_v = np.maximum(lo - tp, 0.0) + np.maximum(tp - hi, 0.0)
            off_objective = float(shadow * (off_v + 2.0 * (off_v * off_v)).sum())

        return dict(
            power=power,
            objective=obj,
            off_objective=off_objective,
            setpoint=sp,
            recirc=rec,
            pressure=p,
            dampers=damp,
            supply=sa[:, 0],
            mixed=mixed,
            conductance=g,
            reheat=q,
            predicted=predicted,
        )

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(g4_p34=int(self._g4_p34), g4_fprio=int(self._g4_fprio))
        return d


class V16G4CleanCoolSatHydNoMemPolicy(V16G4Mixin, V16F4CoolTouFlushNoMemPolicy):
    """Pillar G4 standalone on top of F4_nm."""

    name = "G4_nm"


# ==========================================================================
# Full Synthesis: G1234_nm (F4 + G1 + G2 + G3 + G4)
# ==========================================================================
class V16G1234SynthNoMemPolicy(
    V16G1Mixin, V16G2Mixin, V16G3Mixin, V16G4Mixin, V16F4CoolTouFlushNoMemPolicy
):
    """Clean MRO-disjoint synthesis of all 4 Phase 4B breakthroughs on top of F4_nm."""

    name = "G1234_nm"
