"""Phase 4A: First-Law Bellman Ventilation/Trajectory Control & Actuator Optimization (Unseen-Weather `*_nm`).

All variants inherit `V16M3FixNoMemPolicy` (`DISABLE_SHIPPED_WEATHER_MEM = True`) so `_V14_HOLIDAY_HISTORY`
contributes 0.00e-5, matching unseen Kaggle evaluation weather stations:
  - `B0_nm` (`V16B0BankedNoMemPolicy`): Clean banked Phase 3B wins (`M3f` + Sub-285K Econ + Afternoon
    Bellman Cooling Credit + `V15_BOILER_EOD_HOLD_K=310` + Daily/Terminal Boiler Drain + `defight_pen`
    + `depl_pen`, strictly excluding `d1_plp`).
  - `F1_nm` (`V16F1BellmanVentCoastNoMemPolicy`): `B0` + Full First-Law Heating Ventilation Pricing
    (including `P=200 Pa` ON vs OFF) + All-Day (`06:00-17:55`) Bellman Cooling Continuation & Hot-OA
    Injection Cost + Authority-Gated True-Band Closed-Loop `OFF` Coasting (zero pulse-overheating).
  - `F2_nm` (`V16F2DualPrestartNoMemPolicy`): `B0` + Extended Starved Cold-Soak Recovery (`11.5h`
    with `287.2 K` early cap & `soak_mult=1.28`) + All-Winter/Transition Tier-3 Heating Just-In-Time
    Cap (`out < 292.5 K`, `init=5, min=3`, preserving `_early_tank_preheat`) + Per-AHU `PreBurst+`.
  - `F3_nm` (`V16F3ActuatorBleedOptNoMemPolicy`): `B0` + `p_3rd` Multi-Quantile Static Pressure +
    Building-Coupled `2.2 bar` Pump `dP` Throttle + `1 K` Cooling SAT Grid + Open-Doorway Bleed Cap.
  - `F4_nm` (`V16F4CoolTouFlushNoMemPolicy`): `B0` + Cool-Night Desert TOU Fix (`Phoenix` `>=308.5 K`
    without touching continental climates) + Chiller-Confirmed Free OA Economizer Night/Morning Flush.
  - `F1234_nm` (`V16F1234SynthNoMemPolicy`): Clean composition of `B0 + F1 + F2 + F3 + F4`.
  - `W1_nm` (`V16W1MarginProbeNoMemPolicy`): Diagnostic tighter-margin probe on top of `F1234_nm` to
    measure closed-loop headroom available from Phase 4B GPU neural dynamics sharpening.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any
import numpy as np

from policies import energy_balanced_v15 as _eb15
from experiments.v16_phase3b_breakthrough import (
    V16M3FixNoMemPolicy,
    _append_sub285_economizer,
    _apply_afternoon_cool_credit,
)


# ==========================================================================
# Foundation: B0_nm (Clean Banked Phase 3B Wins, Zero `d1_plp`)
# ==========================================================================
class V16B0BankedNoMemPolicy(V16M3FixNoMemPolicy):
    """Banked Phase 3B wins: M3f + Sub-285K Econ + Aft Cool Bellman + Clean Boiler/Plant Gems."""

    name = "B0_nm"
    V15_BOILER_EOD_HOLD_K: float = 310.0
    B0_USE_DEPL_PEN: bool = True
    B0_USE_AFT_COOL_CREDIT: bool = True

    def reset(self):
        super().reset()
        self._b0_sub285: int = 0
        self._b0_defight: int = 0
        self._b0_depl: int = 0
        self._b0_aft_cred: int = 0
        self._b0_last_had_tou: bool = False

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        sv = super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        self._b0_last_had_tou = sv is not None
        return sv

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        sp, rec, added = _append_sub285_economizer(self, group, temperature, high, outside, sp, rec)
        if added:
            self._b0_sub285 += 1
        return sp, rec

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        self._b0_last_had_tou = False
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        out_f = float(outside)
        t = temperature[group]
        hi = high[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        sa = res["supply"]
        rec = res["recirc"]
        p = res["pressure"]
        g = res["conductance"]
        q = res["reheat"]
        q_sum = q.sum(axis=1)
        g_sum = g.sum(axis=1)
        gr = self._gas_to_elec_ratio(self._cur_hour)

        extra_pen = None
        # 1. `defight_pen`: Penalize simultaneous economizer/chiller + reheat fighting
        if math.isfinite(out_f) and out_f < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * out_f
            if mixed_070 <= float(np.min(hi)) - 2.2:
                ch_w = g_sum * np.maximum(res["mixed"] - sa, 0.0) / 3.5
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (ch_w > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and (not np.all(fighting)):
                    extra_pen = np.where(fighting, 0.85 * gr * g_sum * np.maximum(mixed_070 - sa, 0.0), 0.0)
                    self._b0_defight += 1

        # 2. `depl_pen`: Price cold-OA enthalpy stripped from non-reheating siblings when `p > 210 Pa`
        if (
            self.B0_USE_DEPL_PEN
            and self.plan_mode
            and (not self._standby_all_off)
            and math.isfinite(out_f)
            and out_f < inside - 3.5
            and np.any(p > 210.0)
            and np.any(q_sum > 20.0)
        ):
            hr = float(self._cur_hour)
            eta_depl = 0.68 * min(1.0, max(0.0, (float(self.end_hour) - hr - 0.35) / 1.5))
            if eta_depl > 0.02:
                act_z = ~self._v9_latched_mask[group]
                heat_reg = act_z & ((t + free[group]) < (hi - 0.80))
                if np.any(heat_reg):
                    cap = np.maximum(max_flow[group], 0.01)
                    g_min200 = cap * math.sqrt(200.0 / float(self.DESIGN_PRESSURE)) * float(self.MIN_DAMPER) * float(self.AIR_CAPACITY)
                    g_exc = np.maximum(g - g_min200[None, :], 0.0)
                    t_use = np.minimum(t, hi - 0.80)[None, :]
                    q_strip = np.where((q <= 1.0) & heat_reg[None, :], g_exc * np.maximum(t_use - sa[:, None], 0.0), 0.0)
                    if np.any(q_strip > 5.0):
                        dp_pen = eta_depl * gr * q_strip.sum(axis=1)
                        extra_pen = dp_pen if extra_pen is None else (extra_pen + dp_pen)
                        self._b0_depl += 1

        if extra_pen is not None:
            res["objective"] = res["objective"] + extra_pen

        # 3. Afternoon (12:00-17:55) Bellman Cooling Continuation Credit
        if self.B0_USE_AFT_COOL_CREDIT:
            if _apply_afternoon_cool_credit(self, res, group, temperature, free, low, outside):
                self._b0_aft_cred += 1

        return res

    def _water_target(self):
        if self.step_count >= self.EPISODE_STEPS - 1:
            return 310.0
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        left = self.EPISODE_STEPS - self.step_count
        if self.plan_mode and (not self._standby_all_off) and (left <= 192 or (math.isfinite(out_now) and out_now > 256.0)):
            old_w = self.DRAIN_WINDOW_HOURS
            old_r = self.DRAIN_ENERGY_RATIO
            old_dp = self.DRAIN_MAX_DP_BAR
            self.DRAIN_WINDOW_HOURS = 4.5 if left <= 192 else 3.4
            self.DRAIN_ENERGY_RATIO = 0.45 if left <= 192 else 0.72
            self.DRAIN_MAX_DP_BAR = 16.0
            try:
                return super()._water_target()
            finally:
                self.DRAIN_WINDOW_HOURS = old_w
                self.DRAIN_ENERGY_RATIO = old_r
                self.DRAIN_MAX_DP_BAR = old_dp
        return super()._water_target()

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            b0_s285=int(self._b0_sub285),
            b0_df=int(self._b0_defight),
            b0_dp=int(self._b0_depl),
            b0_ac=int(self._b0_aft_cred),
        )
        return d


# ==========================================================================
# Pillar F1: First-Law Bellman Ventilation Pricing + All-Day Cooling Continuation
#            + Authority-Gated True-Band Closed-Loop OFF Coasting
# ==========================================================================
class V16F1Mixin:
    """Pillar F1 mixin: Full First-Law heating ventilation cost, all-day cooling continuation, safe OFF coast."""

    B0_USE_DEPL_PEN: bool = False
    B0_USE_AFT_COOL_CREDIT: bool = False

    F1_HEAT_VENT_ETA: float = 0.70
    F1_COOL_CONT_ETA: float = 0.84
    F1_OFF_BUF_FLOOR_K: float = 0.045
    F1_OFF_BUF_SIG_MULT: float = 1.75
    F1_OFF_KAPPA: float = 1.05

    def reset(self):
        super().reset()
        self._f1_heat_vent: int = 0
        self._f1_cool_cont: int = 0
        self._f1_hot_oa_pen: int = 0
        self._f1_off_eval: int = 0

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) or self._standby_all_off:
            return res

        ai = int(self.zone_ahu[group[0]])
        hr = float(self._cur_hour)
        rem_h = float(self.end_hour) - hr
        out_f = float(outside)
        t = temperature[group]
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        inside = float(np.average(t, weights=self.zone_area[group]))
        sa = res["supply"]
        g = res["conductance"]
        q = res["reheat"]
        gr = self._gas_to_elec_ratio(hr)
        act_z = ~self._v9_latched_mask[group]

        # (F1a) Full First-Law Heating Ventilation Continuation Pricing (including P=200 Pa ON vs OFF!)
        if math.isfinite(out_f) and out_f < inside - 2.5 and np.any(act_z):
            eta_h = float(self.F1_HEAT_VENT_ETA) * min(1.0, max(0.0, (rem_h - 0.35) / 1.50))
            if eta_h > 0.02:
                heat_ret = act_z & ((t + free[group]) < (hi0 - 0.75)) & (t >= lo0 - 0.15)
                if np.any(heat_ret):
                    t_use = np.minimum(t, hi0 - 0.75)[None, :]
                    q_air_out = g * np.maximum(t_use - sa[:, None], 0.0)
                    q_net_strip = np.where(heat_ret[None, :], np.maximum(q_air_out - q, 0.0), 0.0)
                    strip_sum = q_net_strip.sum(axis=1)
                    if float(strip_sum.max()) > 5.0:
                        res["objective"] = res["objective"] + (eta_h * gr) * strip_sum
                        self._f1_heat_vent += 1

        # (F1b) All-Day (06:00-17:55) Bellman Cooling Continuation + Hot-OA Injection Cost
        if (
            (float(self.start_hour) <= hr < float(self.end_hour) - 1.05)
            and math.isfinite(out_f)
            and out_f >= hi0 - 1.5
            and float(np.max(q)) <= 1.0
        ):
            eta_c = float(self.F1_COOL_CONT_ETA) * min(1.0, max(0.0, (rem_h - 0.85) / 2.0))
            if eta_c > 0.02:
                s_min = float(self.parameters["standby_minimum"])
                # Subcooling continuation credit ONLY when morning TOU `storage_v` did not already credit!
                if (not self._b0_last_had_tou) and bool(np.any(res["mixed"] - sa > 0.25)):
                    act_cool = act_z & (free[group] > 0.005) & (low[group] > s_min + 1.0)
                    if np.any(act_cool):
                        t_fl = 294.90 if hr < 12.0 else 295.20
                        t_free = t + free[group]
                        pred = res["predicted"]
                        csk = np.where(
                            act_cool[None, :],
                            np.maximum(np.maximum(t_free[None, :], t_fl) - np.maximum(pred, t_fl), 0.0),
                            0.0,
                        )
                        gain = np.maximum(self.theta[group, 5], 1e-6)
                        v_cool = (eta_c / 3.5) * (1000.0 / gain)
                        cred = np.minimum(csk @ v_cool, 0.72 * res["power"])
                        res["objective"] = res["objective"] - cred
                        self._f1_cool_cont += 1

                # Hot-OA injection penalty when `out > inside + 0.5` and `sa > T_j` (idle fan pumping hot air in)
                if out_f > inside + 0.5 and np.any(act_z):
                    warm_z = act_z & ((t + free[group]) > 295.55)
                    if np.any(warm_z):
                        t_ref = np.maximum(t, 295.55)[None, :]
                        hot_inj = np.where(warm_z[None, :], g * np.maximum(sa[:, None] - t_ref, 0.0), 0.0).sum(axis=1)
                        if float(hot_inj.max()) > 5.0:
                            res["objective"] = res["objective"] + (eta_c / 3.5) * hot_inj
                            self._f1_hot_oa_pen += 1

        # (F1c) Authority-Gated True-Band Closed-Loop OFF Coasting (zero overheat/overcool)
        if (
            (not self.is_arrival_step)
            and self.step_count >= 12
            and (float(self.start_hour) + 0.25 <= hr < float(self.end_hour) - self.END_SHUTOFF_TOLERANCE_H)
            and np.any(act_z)
            and (not self._is_bldg_or_ahu_starved_for_cut(ai))
            and (not self._v15_step_ld_starved)
        ):
            d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
            tp_off = t + d_off
            free_econ_useful = (
                math.isfinite(out_f)
                and out_f < inside - 0.8
                and (float(np.max(tp_off)) > hi0 - 0.85 or self._peak_outside_est(out_f) >= hi0 + 0.40)
            )
            if not free_econ_useful:
                off_sig = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.03)
                sig_z = np.clip(0.014 + 0.55 * self.prefit_err[group] + 1.25 * off_sig, 0.016, 0.22)
                buf_z = np.maximum(float(self.F1_OFF_BUF_FLOOR_K), float(self.F1_OFF_BUF_SIG_MULT) * sig_z)
                if bool(np.all((tp_off[act_z] >= lo0 + buf_z[act_z]) & (tp_off[act_z] <= hi0 - buf_z[act_z]))):
                    gain_g = np.maximum(self.theta[group, 5], 0.02)
                    g_450 = np.maximum(max_flow[group], 0.05) * math.sqrt(450.0 / float(self.DESIGN_PRESSURE)) * float(self.AIR_CAPACITY)
                    dt_h = gain_g * g_450 * 12.0 / (1000.0 + gain_g * g_450)
                    dt_c = gain_g * g_450 * 9.0 / (1000.0 + gain_g * g_450)
                    if bool(np.all(np.minimum(dt_h, dt_c)[act_z] >= np.maximum(0.10, 2.0 * np.abs(d_off[act_z])))):
                        sc_tight = np.maximum(0.35 * sig_z, 0.008)
                        inv_st = 1.0 / sc_tight
                        dlo = lo0 - tp_off
                        dho = tp_off - hi0
                        reg_t = sc_tight * (np.logaddexp(dlo * inv_st, 0.0) + np.logaddexp(dho * inv_st, 0.0))
                        # Zero regret contribution from latched vacant zones
                        reg_t = np.where(act_z, reg_t, 0.0)
                        w_unit = float(self.F1_OFF_KAPPA) * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))
                        res["off_objective"] = float(w_unit * reg_t.sum())
                        self._f1_off_eval += 1

        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            f1_hv=int(self._f1_heat_vent),
            f1_cc=int(self._f1_cool_cont),
            f1_ho=int(self._f1_hot_oa_pen),
            f1_off=int(self._f1_off_eval),
        )
        return d


class V16F1BellmanVentCoastNoMemPolicy(V16F1Mixin, V16B0BankedNoMemPolicy):
    """Pillar F1 standalone on top of B0_nm."""

    name = "F1_nm"


# ==========================================================================
# Pillar F2: Dual-Regime Prestart Breakthrough (Extended Starved Recovery +
#            All-Climate Non-Starved Tier-3 Cap + Per-AHU PreBurst+)
# ==========================================================================
class V16F2Mixin:
    """Pillar F2 mixin: Starved cold-soak recovery + transition/winter Tier-3 JIT cap + per-AHU PreBurst+."""

    V15_T3_INIT_STEPS: int = 5
    V15_T3_MIN_STEPS: int = 3
    V15_T3_REQ_FLOOR_MULT: float = 1.05
    F2_PRESTART_CAP_MAX_OUT_K: float = 292.5
    F2_STARVED_MAX_H: float = 11.5
    F2_STARVED_COLD_DELTA_K: float = 22.0
    F2_STARVED_EARLY_MIN_DEF_K: float = 6.8
    F2_STARVED_LATE_COLD_DELTA_K: float = 20.0
    F2_STARVED_LATE_MIN_DEF_K: float = 4.5
    F2_GIANT_ZONE_AREA_M2: float = 250.0

    def reset(self):
        super().reset()
        self._f2_starved_ext: int = 0
        self._f2_t3_mild_cap: int = 0
        self._f2_mon_cap: int = 0
        self._f2_per_ahu_pb: int = 0

    def _f2_is_starved_or_giant(self, ai: int, grp: np.ndarray) -> bool:
        hp_s = self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.24
        ld_s = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.25
        giant = bool(grp.size and float(np.mean(self.zone_area[grp])) >= self.F2_GIANT_ZONE_AREA_M2)
        return bool(hp_s or ld_s or giant)

    def _estimate_recovery_steps(self, obs: np.ndarray, temperature: np.ndarray):
        req_raw, deficit, outside_z = super()._estimate_recovery_steps(obs, temperature)
        if not np.any(deficit > 0.5):
            return req_raw, deficit, outside_z
        req_out = req_raw.copy()
        max_fl = self.step_meta.get("max_flow") if getattr(self, "step_meta", None) else None
        is_deep_soak = bool(self._v15_seen_occ and self._v15_off_steps >= 200)
        soak_mult = 1.28 if is_deep_soak else (1.12 if self.step_count < 288 else 1.0)
        for ai, grp in enumerate(self.groups):
            if not grp.size or not self._f2_is_starved_or_giant(ai, grp):
                continue
            if max_fl is not None:
                f_sum = float(np.sum(max_fl[grp]))
            else:
                f_sum = 2.0 * float(grp.size)
            flow_scale = max(1.0, f_sum / float(self.MAX_AHU_FLOW_M3S))
            req_out[grp] = req_out[grp] * (flow_scale * soak_mult)
        return req_out, deficit, outside_z

    def _apply_safe_prestart(self, obs: np.ndarray, t: np.ndarray, low: np.ndarray, high: np.ndarray):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        if soon:
            return low, high
        hr = float(self.step_meta["hour"])
        rem_h = self._hours_until_next_weekday_start(obs, hr)
        if not (1.0 < rem_h <= self.F2_STARVED_MAX_H):
            return low, high

        req_eff, deficit, out_z = self._estimate_recovery_steps(obs, t)
        lo0 = float(self.comfort_band[0])
        cold_delta = lo0 - out_z
        rem_steps = max(1, int(round(rem_h * 12.0)))
        target_lo = lo0 + 0.10
        ext_urg = np.zeros(self.n_zones, dtype=bool)
        tank_need = False

        if rem_h > 4.0:
            min_def = self.F2_STARVED_EARLY_MIN_DEF_K if rem_h > 4.5 else 5.5
            cd_thr = self.F2_STARVED_COLD_DELTA_K
        else:
            min_def = self.F2_STARVED_LATE_MIN_DEF_K
            cd_thr = self.F2_STARVED_LATE_COLD_DELTA_K

        for ai, grp in enumerate(self.groups):
            if not grp.size or not self._f2_is_starved_or_giant(ai, grp):
                continue
            c_mask = (cold_delta[grp] >= cd_thr) & (deficit[grp] >= min_def)
            if not np.any(c_mask):
                continue
            u_g = c_mask & (req_eff[grp] >= 0.94 * rem_steps)
            if np.any(u_g):
                ext_urg[grp] = u_g
            elif np.any(c_mask & (req_eff[grp] >= max(1, rem_steps - self.TANK_LEAD_STEPS))):
                tank_need = True

        if np.any(ext_urg):
            if self._standby_all_off:
                self._standby_all_off = False
                fd = self._free_drift(t, out_z, False)
                self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
            self._early_preheat_active = True
            self._early_tank_preheat = True
            self._f2_starved_ext += 1
            step_tgt = t + deficit / max(1, rem_steps - 2)
            # Natural 287.2 K cap before rem_h <= 4.5h to prevent early envelope overheat
            cap_tgt = (lo0 - self.F2_STARVED_EARLY_MIN_DEF_K) if rem_h > 4.5 else target_lo
            low = np.where(ext_urg, np.maximum(low, np.minimum(cap_tgt, step_tgt + 0.15)), low)
        elif tank_need:
            self._early_tank_preheat = True
        return low, high

    def _v13_allow_preburst_ahu(self, ai: int) -> bool:
        if super()._v13_allow_preburst_ahu(ai):
            return True
        if (
            self._v13_hyd_n[ai] >= 18
            and (not self._is_bldg_deep_starved())
            and (not self._is_ahu_starved_v12(ai))
            and self._v13_minp_ema[ai] >= 0.90
            and self._v13_dpsat_ema[ai] <= 0.05
        ):
            self._f2_per_ahu_pb += 1
            return True
        return False

    def _band(self, obs, t):
        was_prev_mode = bool(self._v15_prev_mode)
        low, high, mode = super()._band(obs, t)

        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        hr = float(self.step_meta.get("hour", 0.0))
        lo0 = float(self.comfort_band[0])

        # Extend 06:00 landing feedback to mild winter (276.0 <= out_now < 292.5 K)
        if (
            mode
            and (not was_prev_mode)
            and (not self.weekend)
            and abs(hr - self.start_hour) < 0.15
            and self.step_count >= 288
            and (not self._v15_was_deep)
            and np.all(np.isfinite(t))
            and (not self._standby_all_off)
            and (self.V15_COLD_WINTER_MAX_K <= out_now < self.F2_PRESTART_CAP_MAX_OUT_K)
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

        # All-winter/transition Tier-2/3 heating prestart cap (276.0 <= out_now < 292.5 K) + mild-Monday Tier-3 cap
        if mode or self._standby_all_off or (not np.all(np.isfinite(t))) or self.step_count < 288:
            return low, high, mode
        if (not math.isfinite(out_now)) or out_now >= self.F2_PRESTART_CAP_MAX_OUT_K:
            return low, high, mode

        is_deep = bool(self._v15_seen_occ and self._v15_off_steps >= self.V15_MON_OFF_THRESH)
        need_mild_cap = (not is_deep) and (out_now >= self.V15_COLD_WINTER_MAX_K)
        need_mon_cap = is_deep and (out_now >= 272.0)
        if not (need_mild_cap or need_mon_cap):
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
            if need_mild_cap:
                if tier == 2:
                    cap_h = float(self._v15_ahu_t2_tf[ai])
                    if cap_h < 7.4 and rem_h > cap_h:
                        new_low[grp] = s_min
                        suppressed = True
                        self._f2_t3_mild_cap += 1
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
                        self._f2_t3_mild_cap += 1
                        if rem_steps <= cap_n + self.V15_T3_TANK_LEAD and float(np.min(t[grp])) < lo0 - 0.5:
                            any_tank = True
            elif need_mon_cap and tier == 3:
                if float(np.max(lo0 - t[grp])) <= 2.5 and self._v13_allow_preburst_ahu(ai):
                    if req_raw is None:
                        req_raw, _, _ = self._estimate_recovery_steps(obs, t)
                    cap_n = max(8, int(math.ceil(1.30 * float(np.max(req_raw[grp])))))
                    if rem_steps > cap_n:
                        new_low[grp] = s_min
                        suppressed = True
                        self._f2_mon_cap += 1
                        if rem_steps <= cap_n + self.V15_T3_TANK_LEAD and float(np.min(t[grp])) < lo0 - 0.5:
                            any_tank = True

        if suppressed:
            low = new_low
            if not np.any(low > s_min + 1.0):
                self._early_preheat_active = False
                # Strictly preserve invariant: NEVER flip `_early_tank_preheat` from False -> True!
                self._early_tank_preheat = bool(self._early_tank_preheat and any_tank)
                if float(np.min(high)) >= s_max - 1.0:
                    self._standby_all_off = True
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            f2_sext=int(self._f2_starved_ext),
            f2_mcap=int(self._f2_t3_mild_cap),
            f2_monc=int(self._f2_mon_cap),
            f2_apb=int(self._f2_per_ahu_pb),
        )
        return d


class V16F2DualPrestartNoMemPolicy(V16F2Mixin, V16B0BankedNoMemPolicy):
    """Pillar F2 standalone on top of B0_nm."""

    name = "F2_nm"


# ==========================================================================
# Pillar F3: Multi-Quantile Static Pressure (`p_3rd`), Building-Coupled Pump
#            `2.2 bar` Throttle, `1 K` Cooling SAT Grid & Open-Doorway Bleed Cap
# ==========================================================================
class V16F3Mixin:
    """Pillar F3 mixin: p_3rd + building-coupled 2.2-bar throttle + 1 K cool SAT + doorway bleed cap."""

    F3_COOL_SAT_BASE = np.array(
        [285.0, 286.0, 287.0, 288.0, 289.0, 290.0, 291.0, 292.0, 293.0, 295.0, 297.0, 299.0, 302.0, 305.0],
        dtype=np.float64,
    )

    def reset(self):
        super().reset()
        self._f3_s22 = math.sqrt(2.2)
        self._f3_bldg_vsdp_ema: float = 0.0
        self._f3_p3_used: int = 0
        self._f3_th22_used: int = 0
        self._f3_bleed_caps: int = 0

        # Precompute strongly coupled neighbor lists from `v9_geom` (open doorways + large partitions)
        adj: list[list[tuple[int, bool]]] = [[] for _ in range(self.n_zones)]
        geom = getattr(self, "v9_geom", None)
        if geom is not None and getattr(geom, "n_edges", 0) > 0:
            eu = geom.edge_u
            ev = geom.edge_v
            ed = geom.edge_door_cvs
            ew = geom.edge_wall_cvs
            for k in range(int(geom.n_edges)):
                g_coup = 3.5 * float(ed[k]) + 0.4 * float(ew[k])
                if g_coup >= 4.0:
                    u, v = int(eu[k]), int(ev[k])
                    strong_door = float(ed[k]) >= 2.0
                    adj[u].append((v, strong_door))
                    adj[v].append((u, strong_door))
        self._f3_strong_adj = adj

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history and self.eb_active_reheat_w > 10.0:
            last = self.history[-1]
            q_a = np.asarray(last["reheat"], dtype=float)
            sa_a = np.asarray(last["supply"], dtype=float)
            w_t = float(self.observed_water_for_reserve)
            vs = np.where(q_a > 10.0, q_a / (self.WATER_VALVE_CAPACITY * np.maximum(w_t - sa_a, 0.5)), 0.0)
            vs_sum = float(np.sum(vs))
            if self._f3_bldg_vsdp_ema <= 1e-6:
                self._f3_bldg_vsdp_ema = vs_sum
            else:
                self._f3_bldg_vsdp_ema = 0.85 * self._f3_bldg_vsdp_ema + 0.15 * vs_sum
        elif self.eb_active_reheat_w <= 10.0:
            self._f3_bldg_vsdp_ema *= 0.90
        return act

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        """V12/V15 `_b3_candidate_objectives` upgraded with `p_3rd`, `2.2 bar` bldg-coupled pump throttle & `1 K` cool SAT."""
        # Preserve V15 tropical morning floor override cleanly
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
            return self._f3_b3_core(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            if trop_active:
                self.V17_TROP_T_FLOOR = old_fl

    def _f3_b3_core(self, group, temperature, free, low, high, max_flow, outside, water):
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
            t_fl_use = float(getattr(self, "_v17_active_tou_floor", self.V16_DESERT_T_FLOOR if t_peak >= self.V16_DESERT_PEAK_MIN_K else self.V17_TROP_T_FLOOR))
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
                self._sat_base = self.F3_COOL_SAT_BASE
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

        n0 = sp.size
        idx_l = [np.arange(n0)]
        slices: list[tuple[int, int, int]] = []
        off = n0
        has_m4 = False
        has_m8 = False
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
            conds.append((((full0 - p3_0) > 85.0) & ((p2_0 - p3_0) > 35.0), 8))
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
                    self._f3_p3_used += 1
        if slices:
            idx = np.concatenate(idx_l)
            sp, rec = sp[idx], rec[idx]
            full0_i = full0[idx]
            p2_0_i = p2_0[idx] if has_m4 else None
            p3_0_i = p3_0[idx] if has_m8 else None
            needed0_i = needed0[idx]
        else:
            full0_i = full0
            p2_0_i = None
            p3_0_i = None
            needed0_i = needed0

        def _pm(f, p2, p3):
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
            return out_p

        p = _pm(full0_i, p2_0_i, p3_0_i)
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
        p = _pm(full, _pk_from_ratio(ratio1, 2) if has_m4 else None, _pk_from_ratio(ratio1, 3) if has_m8 else None)
        available = cap * np.sqrt(p[:, None] * inv_dp)
        damp = np.minimum(np.maximum(needed / available, self.MIN_DAMPER), 1.0)
        flow = available * damp
        f_sum_unr = flow.sum(axis=1)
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
        th22 = np.flatnonzero(vs_max > self._f3_s22)
        if th10.size or th45.size or th22.size:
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
            if th22.size:
                parts_i.append(th22)
                q22 = np.minimum(q[th22], self._f3_s22 * kv[th22])
                parts_q.append(q22)
                parts_v.append(q22 / kv[th22])
                self._f3_th22_used += 1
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
        vs_eff_sum = np.maximum(vsdp.sum(axis=1), 0.75 * self._f3_bldg_vsdp_ema) if self._f3_bldg_vsdp_ema > 1e-4 else vsdp.sum(axis=1)
        power += vs_eff_sum * (3.0 / 0.98) * np.minimum(vm2 * vm2, 20.0)

        if self._v12_skip_b3_reg:
            if storage_v is not None:
                self.v7_tou_storage_steps += 1
            return dict(
                power=power, objective=power, off_objective=0.0,
                setpoint=sp, recirc=rec, pressure=p, dampers=damp,
                supply=sa[:, 0], mixed=mixed, conductance=g, reheat=q, predicted=predicted,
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
            power=power, objective=obj, off_objective=off_objective,
            setpoint=sp, recirc=rec, pressure=p, dampers=damp,
            supply=sa[:, 0], mixed=mixed, conductance=g, reheat=q, predicted=predicted,
        )

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if not (mode and (not self._standby_all_off) and self.current_air is not None):
            return low, high
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        if not (13.08 <= hr < float(self.end_hour) - 0.75):
            return low, high
        lat = self._v9_latched_mask
        if not np.any(lat):
            return low, high
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        if not math.isfinite(out_now):
            return low, high
        is_cold = out_now < 272.0
        is_hot = out_now > 300.0
        if not (is_cold or is_hot):
            return low, high

        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        cur_t = np.asarray(self.current_air, dtype=np.float64)
        low_out = low.copy()
        high_out = high.copy()
        changed = False
        for u in np.flatnonzero(lat):
            nbrs = self._f3_strong_adj[int(u)]
            if not nbrs:
                continue
            ahu_running = not bool(self._v9_ahu_off[int(self.zone_ahu[u])])
            cap_needed = False
            for v, strong_door in nbrs:
                if lat[v]:
                    continue
                if (not ahu_running) and (not strong_door):
                    continue
                if is_cold and cur_t[v] < lo0 + 0.35:
                    cap_needed = True
                    break
                if is_hot and cur_t[v] > hi0 - 0.35:
                    cap_needed = True
                    break
            if cap_needed:
                if is_cold and low_out[u] < lo0 - 2.8:
                    low_out[u] = lo0 - 2.8
                    changed = True
                    self._f3_bleed_caps += 1
                if is_hot and high_out[u] > hi0 + 2.8:
                    high_out[u] = hi0 + 2.8
                    changed = True
                    self._f3_bleed_caps += 1
        return (low_out, high_out) if changed else (low, high)

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            f3_p3=int(self._f3_p3_used),
            f3_t22=int(self._f3_th22_used),
            f3_bld=int(self._f3_bleed_caps),
        )
        return d


class V16F3ActuatorBleedOptNoMemPolicy(V16F3Mixin, V16B0BankedNoMemPolicy):
    """Pillar F3 standalone on top of B0_nm."""

    name = "F3_nm"


# ==========================================================================
# Pillar F4: Cool-Night Desert TOU Fix + Chiller-Confirmed Free OA Flush
# ==========================================================================
class V16F4Mixin:
    """Pillar F4 mixin: Phoenix cool-night desert TOU unlock + chiller-confirmed free OA night/morning flush."""

    F4_DESERT_OUT_MIN_K: float = 288.0
    F4_DESERT_MIN24_K: float = 286.0
    F4_DESERT_PEAK_K: float = 308.5
    F4_NF_PEAK_DROP_K: float = 2.2

    def reset(self):
        super().reset()
        self._f4_chiller_q: deque[int] = deque(maxlen=288)
        self._f4_reheat_q: deque[int] = deque(maxlen=288)
        self._f4_des_unlocks: int = 0
        self._f4_nf_unlocks: int = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        has_rh = 1 if self.eb_active_reheat_w > 100.0 else 0
        has_ch = 0
        if (not has_rh) and self.history:
            last = self.history[-1]
            g_a = np.asarray(last["conductance"], dtype=float)
            sa_a = np.asarray(last["supply"], dtype=float)
            out_a = np.asarray(last["outside"], dtype=float)
            if self.current_air is not None:
                mix_est = self.MAX_RECIRCULATION * np.asarray(self.current_air, dtype=float) + (1.0 - self.MAX_RECIRCULATION) * out_a
                ch_w = float(np.sum(g_a * np.maximum(mix_est - sa_a, 0.0))) / 3.5
                if ch_w > 500.0:
                    has_ch = 1
        self._f4_reheat_q.append(has_rh)
        self._f4_chiller_q.append(has_ch)
        return act

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if not self._v15_step_min72_ok:
            out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else float("nan")
            if (
                math.isfinite(out_now)
                and out_now >= self.F4_DESERT_OUT_MIN_K
                and (self.step_count - self.last_heating_step >= 288)
                and self._peak_outside_est(out_now) >= self.F4_DESERT_PEAK_K
            ):
                wh24 = np.asarray(self.weather_history, dtype=float)[-288:]
                fin = wh24[np.isfinite(wh24)]
                if fin.size >= 24 and float(np.min(fin)) >= self.F4_DESERT_MIN24_K:
                    self._v15_step_min72_ok = True
                    self._f4_des_unlocks += 1
        return low, high, mode

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        if sum(self._f4_chiller_q) >= 18 and sum(self._f4_reheat_q) == 0:
            old_n = self.V9_NF_MIN_PEAK_K
            old_m = self.V9_NF_MORN_MIN_PEAK_K
            self.V9_NF_MIN_PEAK_K = old_n - self.F4_NF_PEAK_DROP_K
            self.V9_NF_MORN_MIN_PEAK_K = old_m - self.F4_NF_PEAK_DROP_K
            try:
                res = super()._v9_try_night_flush(group, temperature, free, max_flow, outside)
                if res is not None:
                    self._f4_nf_unlocks += 1
                return res
            finally:
                self.V9_NF_MIN_PEAK_K = old_n
                self.V9_NF_MORN_MIN_PEAK_K = old_m
        return super()._v9_try_night_flush(group, temperature, free, max_flow, outside)

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            f4_des=int(self._f4_des_unlocks),
            f4_nf=int(self._f4_nf_unlocks),
        )
        return d


class V16F4CoolTouFlushNoMemPolicy(V16F4Mixin, V16B0BankedNoMemPolicy):
    """Pillar F4 standalone on top of B0_nm."""

    name = "F4_nm"


# ==========================================================================
# Full Synthesis: F1234_nm (B0 + F1 + F2 + F3 + F4)
# ==========================================================================
class V16F1234SynthNoMemPolicy(V16F1Mixin, V16F2Mixin, V16F3Mixin, V16F4Mixin, V16B0BankedNoMemPolicy):
    """Clean composition of all 4 Phase 4A First-Law / Trajectory Pillars on top of B0_nm."""

    name = "F1234_nm"


# ==========================================================================
# Diagnostic Margin-Ceiling Probe: W1_nm (Measures Neural Dynamics Headroom)
# ==========================================================================
class V16W1MarginProbeNoMemPolicy(V16F1234SynthNoMemPolicy):
    """Diagnostic probe on F1234_nm testing tighter steady & OFF margins (measures Phase 4B GPU headroom)."""

    name = "W1_nm"
    STEADY_BASE_MARGIN_K: float = 0.004
    STEADY_ERR_GAIN: float = 0.28
    F1_OFF_BUF_FLOOR_K: float = 0.022
    F1_OFF_BUF_SIG_MULT: float = 1.25
