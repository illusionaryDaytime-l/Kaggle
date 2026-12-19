"""Phase 6B: Clean `G1_nm`-Based Single-Hypothesis Breakthroughs (`L0_nm..L1234_nm`).

All variants inherit directly from `V16G1OptimalEconFlushNoMemPolicy` (`G1_nm`,
`DISABLE_SHIPPED_WEATHER_MEM = True`, ZERO `k0_pol`, ZERO 3-MLP `_trajectory` calls, `< 19 ms`):
  - `L0_nm` (`V16L0CleanG1BaseNoMemPolicy`): Exact `G1_nm` + cool-week pre-dawn flush guard
    (`t_peak < 299.2 K` skipped pre-opening -> fixes `eval_b2/fairbanks_6`, keeps `phoenix_5`/`denver_6`).
  - `L1_nm` (`V16L1DeadbandHysteresisDutyNoMemPolicy`): Hard-band interior hysteresis duty-cycler
    (ZERO softplus `off_reg` phantom rejection, `< 0.05 ms`/step): coasts OFF whenever all active zones
    and their 1-step neural OFF predictions sit cleanly inside `[294.11, 296.89]`, and runs low-P
    (`200 Pa`, `<= 6.5 bar` pump cap) boundary pulse-charges when `E_chg <= 1.50..1.55 * E_norm`.
  - `L2_nm` (`V16L2NoEarlyBounceMornPrioNoMemPolicy`): ZERO override of `_apply_safe_prestart` or
    `_estimate_recovery_steps` (100% preserves `B1_COOL_JIT` on `phoenix_5`); sets
    `V9_STARVED_DEEP_PRE_H = 4.25` (eliminates `22:30-01:45` 97-bounce `-35C` OA dump on `fairbanks_1`)
    + strictly saturated-only morning (`06:05-10:30`) arrived-occupant prioritization.
  - `L3_nm` (`V16L3FirstLawVentKappaCalNoMemPolicy`): Full-conductance (`g`) First-Law `P >= 200 Pa`
    sibling/vacant ventilation pricing on clean `L0_nm` + calibrated steady-interior `phys_kappa = 2.65`
    only when all active zones sit `>= 0.10 K` inside `[294, 297]`.
  - `L4_nm` (`V16L4AllClimateBoilerDrainTouNoMemPolicy`): Clean `04:45-09:30` tropical TOU +
    `300.8-308.5 K` continental summer TOU + `320 Pa` desert cap + all-climate weekday afternoon
    (`14:00-18:55`) boiler tank drain to `310 K` + non-saturated `MIN_ACTIVE_DP_BAR = 13.0`.
  - `L1234_nm` (`V16L1234SynthNoMemPolicy`): Clean MRO synthesis of `L0 + L1 + L2 + L3 + L4`.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from experiments.v16_phase4_breakthrough import V16B0BankedNoMemPolicy
from experiments.v16_phase4b_methods import V16G1OptimalEconFlushNoMemPolicy
from experiments.v16_phase6a_paradigms import V16K3Mixin, V16K4Mixin


# ==========================================================================
# Foundation L0: Exact `G1_nm` + Cool-Week Pre-Dawn Guard (Zero `k0_pol`)
# ==========================================================================
class V16L0CleanG1BaseNoMemPolicy(V16G1OptimalEconFlushNoMemPolicy):
    """Exact `G1_nm` with unoccupied pre-dawn night-flush blocked when `t_peak < 299.2 K`."""

    name = "L0_nm"
    L0_PREDAWN_MIN_PEAK_K: float = 299.2

    def reset(self):
        super().reset()
        self._l0_nf_blk: int = 0

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside) -> dict | None:
        out = float(outside)
        if (
            (not self.plan_mode)
            and math.isfinite(out)
            and float(self._cur_hour) < float(self.start_hour)
            and self._peak_outside_est(out) < float(self.L0_PREDAWN_MIN_PEAK_K)
        ):
            self._l0_nf_blk += 1
            return None
        return super()._v9_try_night_flush(group, temperature, free, max_flow, outside)

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["l0_nfb"] = int(self._l0_nf_blk)
        return d


# ==========================================================================
# Pillar L1: Hard-Band Interior Hysteresis Duty-Cycler (<0.05 ms/step)
# ==========================================================================
class V16L1Mixin:
    """Model-free / 1-step-verified hard-band hysteresis duty-cycling with ZERO softplus `off_reg` abort."""

    L1_P_MAX_OFF_PA: float = 255.0
    L1_P_MAX_OFF_PVAC_PA: float = 310.0
    L1_P_MAX_CHG_PA: float = 225.0
    L1_P_MAX_CHG_PVAC_PA: float = 275.0
    L1_CUR_MARGIN_K: float = 0.13
    L1_BUF_FLOOR_K: float = 0.085
    L1_BUF_SIG_MULT: float = 1.35
    L1_MAX_ABS_DRIFT_K: float = 0.16
    L1_MAX_MEAN_DRIFT_CHG_K: float = 0.10
    L1_MAX_MEAN_DAMP_CHG: float = 0.38
    L1_COOL_ENERGY_MULT: float = 1.55
    L1_HEAT_ENERGY_MULT: float = 1.50

    def reset(self):
        super().reset()
        self._l1_last_chg_step = np.full(self.num_ahus, -10, dtype=np.int32)
        self._l1_off: int = 0
        self._l1_pvac_off: int = 0
        self._l1_chg_c: int = 0
        self._l1_chg_h: int = 0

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
            or (not (float(self.start_hour) + 0.35 <= hr < float(self.end_hour) - 0.35))
            or getattr(self, "off_prediction", None) is None
            or (hr < 12.0 and bool(getattr(self, "_b0_last_had_tou", False)))
            or (not math.isfinite(out_f))
            or (not normal["run"])
        ):
            return normal

        cb0, cb1 = float(self.comfort_band[0]), float(self.comfort_band[1])
        act = (~self._v9_latched_mask[group]) & (low[group] >= cb0 - 0.50)
        if not np.any(act):
            return normal

        air = temperature[group]
        d_off = self.off_prediction[group, 0]
        tp_off = air + d_off
        q_n = np.asarray(normal["reheat"], dtype=float)
        p_n = float(normal["pressure"])
        rec_n = float(normal["recirc"])

        # Do not interrupt active free-OA cooling economizer
        if (not np.any(q_n > 10.0)) and out_f < float(np.mean(air[act])) - 1.2 and rec_n < 0.65:
            return normal

        sig_z = np.clip(0.015 + 0.50 * self.prefit_err[group] + 0.85 * self.off_std[group], 0.02, 0.14)
        buf_off = np.maximum(float(self.L1_BUF_FLOOR_K), float(self.L1_BUF_SIG_MULT) * sig_z)
        pvac_frac = float(np.mean(~act))
        has_pvac = pvac_frac > 0.0

        # Rule 1: Direct Interior Deadband Coast (`run = 0`)
        p_max_off = self.L1_P_MAX_OFF_PVAC_PA if pvac_frac >= 0.35 else self.L1_P_MAX_OFF_PA
        if (
            p_n <= p_max_off
            and bool(np.all(air[act] >= cb0 + self.L1_CUR_MARGIN_K))
            and bool(np.all(air[act] <= cb1 - self.L1_CUR_MARGIN_K))
            and bool(np.all(tp_off[act] >= cb0 + buf_off[act]))
            and bool(np.all(tp_off[act] <= cb1 - buf_off[act]))
            and float(np.max(np.abs(d_off[act]))) <= self.L1_MAX_ABS_DRIFT_K
        ):
            off_cmd = self._off(group, out_f)
            self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_cmd)
            self._l1_off += 1
            if has_pvac:
                self._l1_pvac_off += 1
            return off_cmd

        # Rule 2: Low-Load Hysteresis Pulse-Charge (lifts/cools boundary zones into interior deadband)
        p_max_chg = self.L1_P_MAX_CHG_PVAC_PA if pvac_frac >= 0.35 else self.L1_P_MAX_CHG_PA
        d_n = np.asarray(normal["damper"], dtype=float)
        if (
            int(self._l1_last_chg_step[ai]) >= int(self.step_count) - 1
            or p_n > p_max_chg
            or float(np.mean(np.abs(d_off[act]))) > self.L1_MAX_MEAN_DRIFT_CHG_K
            or float(np.mean(d_n[act])) > self.L1_MAX_MEAN_DAMP_CHG
        ):
            return normal

        wat_f = float(water)
        norm_pow = float(self._energy_w(normal, air, out_f, wat_f))
        if norm_pow <= 10.0:
            return normal

        cap = np.maximum(max_flow[group], 0.01)
        avail_200 = cap * math.sqrt(200.0 / float(self.DESIGN_PRESSURE))
        ac = float(self.AIR_CAPACITY)
        gain = np.maximum(self.theta[group, 5], 1e-4)
        max_fl_ahu = float(self.MAX_AHU_FLOW_M3S)
        z_sz = group.size

        # 2a. Cooling pulse (prefer keeping `normal["setpoint"]` so idle rooms aren't over-chilled!)
        if (
            (not np.any(q_n > 10.0))
            and out_f >= cb1 - 2.5
            and bool(np.all(air[act] >= cb0 + 0.34))
        ):
            call_c = act & (tp_off > cb1 - buf_off - 0.12)
            if np.any(call_c):
                t_mean = float(np.mean(air))
                sp_n = float(normal["setpoint"])
                tgt_c = np.maximum(cb0 + 0.32, cb1 - buf_off - 0.16 - np.maximum(d_off, 0.02))
                need_c = np.where(call_c, np.maximum((tp_off - tgt_c) * (1000.0 / gain), 0.0), 0.0)
                best_chg_c = None
                best_ec = math.inf
                for sp_try in (sp_n, max(285.0, sp_n - 3.0), 285.0):
                    sa_est = min(sp_try, rec_n * t_mean + (1.0 - rec_n) * out_f)
                    if float(np.min(tgt_c[call_c] - sa_est)) < 1.0:
                        continue
                    req_fc = need_c / (ac * np.maximum(tgt_c - sa_est, 1.0))
                    d_c = np.where(
                        call_c,
                        np.clip(np.maximum(d_n, req_fc / avail_200), self.MIN_DAMPER, 0.95),
                        self.MIN_DAMPER,
                    )
                    flow_c = avail_200 * d_c
                    f_sum = float(np.sum(flow_c))
                    if f_sum > max_fl_ahu:
                        flow_c = flow_c * (max_fl_ahu / f_sum)
                    g_c = flow_c * ac
                    t_ret_c = float(np.dot(g_c, air) / max(float(np.sum(g_c)), 1e-9))
                    sa_c = min(sp_try, rec_n * t_ret_c + (1.0 - rec_n) * out_f)
                    pred_c = (air + free[group] + gain * g_c * sa_c / 1000.0) / (1.0 + gain * g_c / 1000.0)
                    if bool(np.all(pred_c[act] >= cb0 + 0.20)) and bool(np.all(pred_c[act] <= cb1 - buf_off[act] - 0.02)):
                        d_pos = np.maximum(d_off[act], 0.015)
                        k_off_c = min(4, int(math.floor(float(np.min((cb1 - buf_off[act] - pred_c[act]) / d_pos)))))
                        if k_off_c >= 1:
                            chg_c = dict(
                                run=1, setpoint=float(sp_try), recirc=rec_n, pressure=200.0,
                                damper=d_c, conductance=g_c,
                                supply=np.full(z_sz, sa_c, dtype=np.float64),
                                reheat=np.zeros(z_sz, dtype=np.float64),
                            )
                            e_chg = float(self._energy_w(chg_c, air, out_f, wat_f))
                            avg_ratio = e_chg / (float(1 + k_off_c) * norm_pow)
                            if avg_ratio <= 0.88 and avg_ratio < best_ec:
                                best_ec = avg_ratio
                                best_chg_c = chg_c
                if best_chg_c is not None:
                    self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, best_chg_c)
                    self._l1_last_chg_step[ai] = int(self.step_count)
                    self._l1_chg_c += 1
                    return best_chg_c

        # 2b. Heating pulse (valve head capped at 6.5 bar to prevent cubic pump spikes!)
        elif (
            np.any(q_n > 20.0)
            and out_f < cb0 - 2.0
            and bool(np.all(air[act] <= cb1 - 0.34))
        ):
            call_h = act & ((tp_off < cb0 + buf_off + 0.12) | (q_n > 20.0))
            if np.any(call_h):
                max_dk = float(self.MAX_DISCHARGE_K)
                wvc_s6 = float(self.WATER_VALVE_CAPACITY) * math.sqrt(6.5)
                best_chg_h = None
                best_eh = math.inf
                for lift_ex in (0.08, 0.16):
                    tgt_h = np.minimum(cb1 - 0.32, cb0 + buf_off + lift_ex + np.maximum(-d_off, 0.02))
                    need_h = np.where(call_h, np.maximum((tgt_h - tp_off) * (1000.0 / gain), 0.0), 0.0)
                    req_fh = need_h / (ac * np.maximum(max_dk - tgt_h, 1.0))
                    d_h = np.where(
                        call_h,
                        np.clip(np.maximum(d_n, req_fh / avail_200), self.MIN_DAMPER, 0.85),
                        self.MIN_DAMPER,
                    )
                    flow_h = avail_200 * d_h
                    f_sum = float(np.sum(flow_h))
                    if f_sum > max_fl_ahu:
                        flow_h = flow_h * (max_fl_ahu / f_sum)
                    g_h = flow_h * ac
                    t_ret_h = float(np.dot(g_h, air) / max(float(np.sum(g_h)), 1e-9))
                    sa_h = min(305.0, rec_n * t_ret_h + (1.0 - rec_n) * out_f)
                    q_lim = np.minimum(
                        g_h * max(max_dk - sa_h, 0.0),
                        wvc_s6 * max(wat_f - sa_h, 0.0),
                    )
                    q_h = np.where(call_h, np.clip(need_h + g_h * (tgt_h - sa_h), 0.0, q_lim), 0.0)
                    pred_h = (air + free[group] + gain * (g_h * sa_h + q_h) / 1000.0) / (1.0 + gain * g_h / 1000.0)
                    if bool(np.all(pred_h[act] <= cb1 - 0.20)) and bool(np.all(pred_h[act] >= cb0 + buf_off[act] + 0.02)):
                        d_neg = np.maximum(-d_off[act], 0.015)
                        k_off_h = min(4, int(math.floor(float(np.min((pred_h[act] - cb0 - buf_off[act]) / d_neg)))))
                        if k_off_h >= 1:
                            chg_h = dict(
                                run=1, setpoint=305.0, recirc=rec_n, pressure=200.0,
                                damper=d_h, conductance=g_h,
                                supply=np.full(z_sz, sa_h, dtype=np.float64),
                                reheat=q_h,
                            )
                            e_chg = float(self._energy_w(chg_h, air, out_f, wat_f))
                            avg_ratio = e_chg / (float(1 + k_off_h) * norm_pow)
                            if avg_ratio <= 0.88 and avg_ratio < best_eh:
                                best_eh = avg_ratio
                                best_chg_h = chg_h
                if best_chg_h is not None:
                    self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, best_chg_h)
                    self._l1_last_chg_step[ai] = int(self.step_count)
                    self._l1_chg_h += 1
                    return best_chg_h

        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            l1_off=int(self._l1_off),
            l1_pv=int(self._l1_pvac_off),
            l1_cc=int(self._l1_chg_c),
            l1_ch=int(self._l1_chg_h),
        )
        return d


class V16L1DeadbandHysteresisDutyNoMemPolicy(V16L1Mixin, V16L0CleanG1BaseNoMemPolicy):
    """Pillar L1 standalone on top of L0."""

    name = "L1_nm"


# ==========================================================================
# Pillar L2: Opposite-Sign Prestart Bounce Cut (4.25h) + Pure Morning Prio
# ==========================================================================
class V16L2Mixin:
    """ZERO `_apply_safe_prestart` override! Cuts 22:30-01:45 cold-OA bounce via class attr + pure morning prio."""

    V9_STARVED_DEEP_PRE_H: float = 4.25
    L2_MORN_BLEND: float = 0.62

    def reset(self):
        super().reset()
        self._l2_mprio: int = 0

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        enable_prio = False
        if self.plan_mode and (not self._standby_all_off):
            hr = float(self._cur_hour)
            if float(self.start_hour) + 0.08 <= hr < 10.5:
                cur_occ = float(self.step_meta["occ_total"])
                max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
                if 1.0 <= cur_occ < 0.78 * max_occ:
                    t_g = temperature[group]
                    lo0 = float(self.comfort_band[0])
                    if int(np.sum(t_g < lo0 - 0.35)) >= 2:
                        ai = int(self.zone_ahu[group[0]])
                        sat_sig = (
                            (float(np.min(t_g)) < lo0 - 0.85)
                            or (self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.08)
                            or (self._v21_dp_n[ai] >= 12 and self._v21_dp_ema[ai] >= 7.5)
                        )
                        if sat_sig and float(np.sum(self._v9_exp_n_now[group])) > 0.15:
                            enable_prio = True

        if not enable_prio:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        old_en = self.V9_ENABLE_MORN_OCC_PRIO
        old_bl = self.V9_MORN_OCC_BLEND
        self.V9_ENABLE_MORN_OCC_PRIO = True
        self.V9_MORN_OCC_BLEND = float(self.L2_MORN_BLEND)
        self._l2_mprio += 1
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.V9_ENABLE_MORN_OCC_PRIO = old_en
            self.V9_MORN_OCC_BLEND = old_bl

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["l2_mp"] = int(self._l2_mprio)
        return d


class V16L2NoEarlyBounceMornPrioNoMemPolicy(V16L2Mixin, V16L0CleanG1BaseNoMemPolicy):
    """Pillar L2 standalone on top of L0."""

    name = "L2_nm"


# ==========================================================================
# Pillar L3: First-Law `P >= 200 Pa` Pricing + Calibrated Steady-Interior Kappa
# ==========================================================================
class V16L3Mixin(V16K4Mixin):
    """K4's First-Law P>=200 Pa pricing on clean L0 + calibrated interior `phys_kappa=2.65`."""

    L3_INTERIOR_KAPPA: float = 2.65
    L3_INTERIOR_MARGIN_K: float = 0.10

    def reset(self):
        super().reset()
        self._l3_k26: int = 0

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        use_cal = False
        if self.plan_mode and (not self._standby_all_off) and (not self._v15_step_ld_starved):
            hr = float(self._cur_hour)
            if float(self.start_hour) + 0.75 <= hr < float(self.end_hour) - 0.90:
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                act_z = (~self._v9_latched_mask[group]) & (low[group] >= lo0 - 0.50)
                if np.any(act_z):
                    t_act = temperature[group][act_z]
                    if bool(np.all((t_act >= lo0 + self.L3_INTERIOR_MARGIN_K) & (t_act <= hi0 - self.L3_INTERIOR_MARGIN_K))):
                        use_cal = True

        if not use_cal:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        old_k = self.phys_kappa
        old_kh = self.V15_KAPPA_HEAT
        self.phys_kappa = min(float(old_k), float(self.L3_INTERIOR_KAPPA))
        self.V15_KAPPA_HEAT = min(float(old_kh), float(self.L3_INTERIOR_KAPPA))
        self._l3_k26 += 1
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k
            self.V15_KAPPA_HEAT = old_kh

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["l3_k26"] = int(self._l3_k26)
        return d


class V16L3FirstLawVentKappaCalNoMemPolicy(V16L3Mixin, V16L0CleanG1BaseNoMemPolicy):
    """Pillar L3 standalone on top of L0."""

    name = "L3_nm"


# ==========================================================================
# Pillar L4: All-Climate Weekday Boiler Tank Drain + Unified Cooling TOU
# ==========================================================================
class V16L4Mixin(V16K3Mixin):
    """K3's unified cooling TOU + all-climate weekday afternoon boiler tank drain to 310 K."""

    def reset(self):
        super().reset()
        self._l4_drn: int = 0

    def _water_target(self):
        if self.step_count >= self.EPISODE_STEPS - 1:
            return 310.0
        left = self.EPISODE_STEPS - self.step_count
        if (
            self.plan_mode
            and (not self._standby_all_off)
            and left > 192
            and float(getattr(self, "_v13_step_dp_max", 0.0)) < 17.5
            and (
                self.current_air is None
                or float(np.min(self.current_air - float(self.comfort_band[0]))) > -0.25
            )
        ):
            old_w = self.DRAIN_WINDOW_HOURS
            old_r = self.DRAIN_ENERGY_RATIO
            old_dp = self.DRAIN_MAX_DP_BAR
            old_min = self.MIN_ACTIVE_DP_BAR
            self.DRAIN_WINDOW_HOURS = 4.8
            self.DRAIN_ENERGY_RATIO = 0.52
            self.DRAIN_MAX_DP_BAR = 17.5
            if float(getattr(self, "_v13_step_dp_max", 20.0)) < 10.5:
                self.MIN_ACTIVE_DP_BAR = 13.0
            try:
                tw = super(V16B0BankedNoMemPolicy, self)._water_target()
                if tw <= 310.5 and self.eb_active_reheat_w > 10.0:
                    self._l4_drn += 1
                return tw
            finally:
                self.DRAIN_WINDOW_HOURS = old_w
                self.DRAIN_ENERGY_RATIO = old_r
                self.DRAIN_MAX_DP_BAR = old_dp
                self.MIN_ACTIVE_DP_BAR = old_min
        return super()._water_target()

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["l4_drn"] = int(self._l4_drn)
        return d


class V16L4AllClimateBoilerDrainTouNoMemPolicy(V16L4Mixin, V16L0CleanG1BaseNoMemPolicy):
    """Pillar L4 standalone on top of L0."""

    name = "L4_nm"


# ==========================================================================
# Full Phase 6B Synthesis: L1234_nm (L0 + L1 + L2 + L3 + L4)
# ==========================================================================
class V16L1234SynthNoMemPolicy(
    V16L1Mixin,
    V16L2Mixin,
    V16L3Mixin,
    V16L4Mixin,
    V16L0CleanG1BaseNoMemPolicy,
):
    """Clean MRO-disjoint synthesis of L0 + L1 + L2 + L3 + L4 on clean G1_nm."""

    name = "L1234_nm"
