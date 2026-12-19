"""Module P1: Safe Per-AHU Occupied-Hour & Prestart Deadband Pulse-and-Coast.

Exploits exact simulator ventilation physics (scenario_generator.py lines 991-1000):
a running AHU forces min_damper=0.10, min_pressure=200 Pa, max_recirc=0.70 across all
<=10 zones (30% outside air + fan power every step), whereas turning the AHU OFF for
1-4 coast steps stops 100% of parasitic OA ventilation & fan draw while staying strictly
inside [294.0, 297.0] K comfort band.

Fixes every bug that killed V4's `_pulse` and V12's `C3_PulseCoast_FullBand`:
  1. Works across partially-occupied afternoons (masks strictly to active unlatched zones).
  2. Preserves boiler hot-water setpoint across heating coast steps (never drops tank to 310 K).
  3. Micro-pulse charge (+0.45..0.80 K) inside safe deadband (never overheats interior rooms).
  4. Strict causal 1-step coast guard using `off_prediction` + `off_std` (never forces coast!).
  5. Unlocks per-AHU `PreBurst+` during prestart on fan-floored AHUs without building-wide veto.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies.energy_balanced_v15 import ThermoBalanceV15Policy


class V16P1PulsePolicy(ThermoBalanceV15Policy):
    """P1a: Safe micro-band occupied Pulse-and-Coast + boiler hold + per-AHU PreBurst+."""

    name = "V16_P1a_Pulse"

    P1_ENABLE_OCC_PULSE: bool = True
    P1_ENABLE_FREE_COAST: bool = True
    P1_ENABLE_PER_AHU_PREBURST: bool = True
    P1_HEAT_CHARGE_K: float = 0.52       # Target lift above lo0 for calling heating zones
    P1_COOL_CHARGE_K: float = 0.52       # Target drop below hi0 for calling cooling zones
    P1_MAX_P_ELIG_PA: float = 245.0      # Eligible when normal AHU is near minimum pressure
    P1_MAX_CHARGE_P_PA: float = 250.0    # Keep charge pressure low so OA/fan stays minimal
    P1_MAX_UTIL: float = 0.62            # Max normal thermal utilization to allow duty-cycling
    P1_COAST_MARGIN_K: float = 0.14      # Hard floor margin inside [lo0, hi0] for OFF coast
    P1_COAST_SIG_MULT: float = 2.2       # Safety multiplier on causal off_std
    P1_MIN_SAVE_FRAC: float = 0.06       # Require >= 6% estimated cycle energy savings
    P1_MAX_COAST_STEPS: int = 4          # Cap consecutive OFF steps before re-evaluating
    P1_AFT_BONUS_K: float = 0.18         # Slightly deeper micro-pulse when >=40% of AHU is vacant

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._p1_coast_rem = np.zeros(na, dtype=np.int32)
        self._p1_coast_kind = [""] * na
        self._p1_boiler_hold_k: float = 310.0
        self._p1_boiler_hold_ttl: int = 0
        self._p1_occ_charge_cnt: int = 0
        self._p1_occ_coast_cnt: int = 0
        self._p1_occ_abort_cnt: int = 0

    def _v13_allow_preburst_ahu(self, ai: int) -> bool:
        if super()._v13_allow_preburst_ahu(ai):
            return True
        if not self.P1_ENABLE_PER_AHU_PREBURST:
            return False
        # Per-AHU hydraulic oversizing unlock (does not require building-wide dp <= 4.65!)
        if self._v13_hyd_n[ai] < self.V13_PRE_AHU_MIN_OBS or self.step_count < 288:
            return False
        if self._is_ahu_starved_v12(ai):
            return False
        return bool(
            self._v13_minp_ema[ai] >= 0.82
            and self._v13_dpsat_ema[ai] <= 0.12
            and self._v21_dp_n[ai] >= 24
            and self._v21_dp_ema[ai] <= 6.2
        )

    def _water_target(self):
        tw = super()._water_target()
        # Boiler Preservation Fix: during active heating pulse-coast cycles, never drop
        # the hot water tank setpoint to 310 K just because all heating AHUs coasted on this step!
        if (
            self.plan_mode
            and (not self._standby_all_off)
            and self._p1_boiler_hold_ttl > 0
            and self.step_count < self.EPISODE_STEPS - 2
            and float(self._cur_hour) < float(self.end_hour) - 0.65
        ):
            if tw < self._p1_boiler_hold_k - 1.0:
                self.held_water_target = self._p1_boiler_hold_k
                return self._p1_boiler_hold_k
        return tw

    def get_action(self, obs):
        if self._p1_boiler_hold_ttl > 0:
            self._p1_boiler_hold_ttl -= 1
        return super().get_action(obs)

    def _p1_active_mask(self, group: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        return (~self._v9_latched_mask[group]) & ((low[group] > s_min + 1.0) | (high[group] < s_max - 1.0))

    def _p1_coast_safe(
        self,
        group: np.ndarray,
        act: np.ndarray,
        t_off: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
    ) -> bool:
        if not np.any(act):
            return True
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        # Respect any soft setback tightened/relaxed bands, never violate true comfort band [lo0, hi0]
        off_s = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.04)
        base_s = 0.015 + 0.5 * self.prefit_err[group]
        m_safe = np.maximum(self.P1_COAST_MARGIN_K, self.P1_COAST_SIG_MULT * np.clip(base_s + off_s, 0.02, 0.25))
        # Soft-setback zones (low[g] < lo0 - 0.05) still only need to stay above their active band
        lo_req = np.where(low[group] < lo0 - 0.05, low[group], lo0) + m_safe
        hi_req = np.where(high[group] > hi0 + 0.05, high[group], hi0) - m_safe
        return bool(np.all(t_off[act] >= lo_req[act]) and np.all(t_off[act] <= hi_req[act]))

    def _p1_build_micro_pulse(
        self,
        air: np.ndarray,
        cap_g: np.ndarray,
        d_off: np.ndarray,
        gain: np.ndarray,
        target: np.ndarray,
        call_mask: np.ndarray,
        outside: float,
        water: float,
        kind: str,
    ) -> dict[str, Any]:
        rec = float(self.MAX_RECIRCULATION)
        ac = float(self.AIR_CAPACITY)
        dp_des = float(self.DESIGN_PRESSURE)
        out_f = float(outside)
        need = (target - air - d_off) * 1000.0 / np.maximum(gain, 1e-4)

        if kind == "heat":
            sp = 305.0
            t_dis = float(self.MAX_DISCHARGE_K)
            flow_req = np.where(call_mask, np.maximum(need, 0.0) / (ac * np.maximum(t_dis - target, 0.5)), 0.0)
            p = float(np.clip(dp_des * float(np.max(flow_req / np.maximum(cap_g, 0.01))) ** 2, 200.0, self.P1_MAX_CHARGE_P_PA))
            avail = np.maximum(cap_g, 0.01) * math.sqrt(p / dp_des)
            damp = np.where(call_mask, np.clip(flow_req / avail, self.MIN_DAMPER, 1.0), self.MIN_DAMPER)
            f_vec = avail * damp
            f_sum = float(np.sum(f_vec))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                f_vec = f_vec * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
                f_sum = float(self.MAX_AHU_FLOW_M3S)
            t_ret = float(np.dot(f_vec, air) / max(f_sum, 1e-9))
            sa = min(sp, rec * t_ret + (1.0 - rec) * out_f)
            g = f_vec * ac
            w_lim = float(self.WATER_VALVE_CAPACITY) * math.sqrt(18.0) * max(float(water) - sa, 0.0)
            a_lim = g * max(t_dis - sa, 0.0)
            q = np.where(call_mask, np.clip(need + g * (target - sa), 0.0, np.minimum(w_lim, a_lim)), 0.0)
            return dict(
                run=1, setpoint=sp, recirc=rec, pressure=p, damper=damp,
                conductance=g, supply=np.full_like(air, sa), reheat=q,
            )
        else:
            # Cooling micro-pulse: prefer lowest feasible sp (285-287 K) at minimum P=200 Pa!
            t_ret0 = float(np.mean(air))
            mixed0 = rec * t_ret0 + (1.0 - rec) * out_f
            sp = 285.0 if out_f >= float(self.comfort_band[1]) - 3.0 else max(285.0, min(289.0, mixed0 - 5.0))
            sa0 = min(sp, mixed0)
            flow_req = np.where(call_mask, np.maximum(-need, 0.0) / (ac * np.maximum(target - sa0, 0.5)), 0.0)
            p = float(np.clip(dp_des * float(np.max(flow_req / np.maximum(cap_g, 0.01))) ** 2, 200.0, self.P1_MAX_CHARGE_P_PA))
            avail = np.maximum(cap_g, 0.01) * math.sqrt(p / dp_des)
            damp = np.where(call_mask, np.clip(flow_req / avail, self.MIN_DAMPER, 1.0), self.MIN_DAMPER)
            f_vec = avail * damp
            f_sum = float(np.sum(f_vec))
            if f_sum > float(self.MAX_AHU_FLOW_M3S):
                f_vec = f_vec * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
                f_sum = float(self.MAX_AHU_FLOW_M3S)
            t_ret = float(np.dot(f_vec, air) / max(f_sum, 1e-9))
            sa = min(sp, rec * t_ret + (1.0 - rec) * out_f)
            g = f_vec * ac
            q = np.zeros_like(air)
            return dict(
                run=1, setpoint=sp, recirc=rec, pressure=p, damper=damp,
                conductance=g, supply=np.full_like(air, sa), reheat=q,
            )

    def _p1_step_power_with_oa(self, choice: dict[str, Any], air: np.ndarray, outside: float, water: float, kind: str) -> float:
        if not choice["run"]:
            return 0.0
        g = choice["conductance"]
        q = choice["reheat"]
        sa = choice["supply"]
        p = float(choice["pressure"])
        rec = float(choice["recirc"])
        g_sum = float(np.sum(g))
        f_sum = g_sum / float(self.AIR_CAPACITY)
        ret = float(np.dot(g, air) / max(g_sum, 1e-9))
        mixed = rec * ret + (1.0 - rec) * float(outside)
        fan = f_sum * p * (2.0 - rec) / 0.9
        chiller = g_sum * max(mixed - float(sa[0]), 0.0) / 3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        kv = float(self.WATER_VALVE_CAPACITY) * np.maximum(float(water) - sa, 0.5)
        vs = q / kv
        pump = float(np.sum(vs)) * (3.0 / 0.98) * min(float(np.max(vs)) ** 2, 20.0)
        # Include First-Law enthalpy stolen from unheated sibling zones (or hot OA)
        oa_pen = 0.0
        if kind == "heat" and float(outside) < float(self.comfort_band[0]) - 2.0:
            steal = np.maximum(g * (air - sa) - q, 0.0)
            oa_pen = 0.65 * gr * float(np.sum(steal))
        return fan + chiller + pump + gr * float(np.sum(q)) + oa_pen

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        out_f = float(outside)

        if not (
            self.P1_ENABLE_OCC_PULSE
            and self.plan_mode
            and (not self._standby_all_off)
            and (not self._v9_ahu_off[ai])
            and np.isfinite(out_f)
            and self.step_count >= 24
        ):
            self._p1_coast_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        hr = float(self._cur_hour)
        if not (float(self.start_hour) + 0.25 <= hr < float(self.end_hour) - 0.15):
            self._p1_coast_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        act = self._p1_active_mask(group, low, high)
        if not np.any(act):
            self._p1_coast_rem[ai] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        t_off = air + d_off
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])

        # 1. Active coast continuation: zero-cost OFF step if strictly inside safe band!
        if self._p1_coast_rem[ai] > 0:
            if self._p1_coast_safe(group, act, t_off, low, high):
                self._p1_coast_rem[ai] -= 1
                self._p1_occ_coast_cnt += 1
                self._outside_samples.append(out_f)
                return self._off(group, out_f)
            self._p1_coast_rem[ai] = 0
            self._p1_occ_abort_cnt += 1

        # 2. Compute normal choice (recording boiler accum state for clean replacement)
        before = (
            self.eb_active_reheat_w,
            self.eb_req_water_k,
            self.required_water_target,
            len(self._active_q),
        )
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not normal["run"]) or float(normal["pressure"]) > self.P1_MAX_P_ELIG_PA:
            return normal

        # Do NOT interfere with active desert/tropical TOU slab pre-cooling!
        if getattr(self, "_v16_desert_active", False):
            return normal

        # Immediate Deadband Free-Coast: if every active unlatched zone already sits comfortably
        # mid-band under OFF drift, shut off P=200 Pa mandatory 30% OA ventilation + fan immediately!
        if self.P1_ENABLE_FREE_COAST:
            off_s_fc = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.04)
            base_s_fc = 0.015 + 0.5 * self.prefit_err[group]
            m_idle = np.maximum(0.24, 2.5 * np.clip(base_s_fc + off_s_fc, 0.02, 0.25))
            lo_idle = np.where(low[group] < lo0 - 0.05, low[group], lo0) + m_idle
            hi_idle = np.where(high[group] > hi0 + 0.05, high[group], hi0) - m_idle
            if bool(np.all(t_off[act] >= lo_idle[act]) and np.all(t_off[act] <= hi_idle[act])):
                if float(np.sum(normal["reheat"])) > 50.0 and out_f < lo0 - 2.0:
                    tw_need = max(342.0, min(350.0, float(water) if np.isfinite(water) else 345.0))
                    self._p1_boiler_hold_k = max(self._p1_boiler_hold_k, tw_need)
                    self._p1_boiler_hold_ttl = max(self._p1_boiler_hold_ttl, 3)
                self._p1_occ_coast_cnt += 1
                off_c = self._off(group, out_f)
                self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, off_c)
                return off_c

        # Classify pure heating vs pure cooling on this AHU
        q_norm = float(np.sum(normal["reheat"]))
        t_ret_n = float(np.mean(air))
        mixed_n = float(normal["recirc"]) * t_ret_n + (1.0 - float(normal["recirc"])) * out_f
        ch_norm = float(np.sum(normal["conductance"])) * max(mixed_n - float(normal["supply"][0]), 0.0)

        if q_norm > 50.0 and ch_norm < 50.0 and out_f < lo0 - 2.0:
            kind = "heat"
        elif q_norm < 10.0 and ch_norm > 80.0 and out_f > hi0 - 4.0:
            kind = "cool"
        else:
            return normal

        # Check utilization headroom at low pressure
        if kind == "heat":
            q_cap = float(np.sum(normal["conductance"] * np.maximum(self.MAX_DISCHARGE_K - normal["supply"], 0.5)))
            util = q_norm / max(q_cap, 1.0)
            if util >= self.P1_MAX_UTIL:
                return normal
            # Require at least one cooling-drift calling zone and no zone near upper band
            if (not np.any(act & (d_off < -0.006) & (t_off < lo0 + 0.50))) or float(np.max(t_off[act])) > hi0 - 0.50:
                return normal
            vac_frac = 1.0 - float(np.mean(act))
            lift_k = self.P1_HEAT_CHARGE_K + (self.P1_AFT_BONUS_K if vac_frac >= 0.40 else 0.0)
            tgt_hi = min(hi0 - 0.65, lo0 + lift_k)
            # Include ALL active zones below tgt_hi + 0.12 so they are lifted/held rather than blasted with cold OA!
            call = act & (t_off < tgt_hi + 0.12)
            tgt = np.where(call, np.maximum(t_off, tgt_hi), t_off)
        else:
            # Cooling utilization: fraction of max cooling flow used at 200 Pa
            c_cap = float(np.sum(max_flow[group])) * math.sqrt(220.0 / float(self.DESIGN_PRESSURE)) * float(self.AIR_CAPACITY) * max(hi0 - 285.0, 4.0)
            util = ch_norm / max(c_cap, 1.0)
            if util >= self.P1_MAX_UTIL:
                return normal
            if (not np.any(act & (d_off > 0.006) & (t_off > hi0 - 0.50))) or float(np.min(t_off[act])) < lo0 + 0.50:
                return normal
            vac_frac = 1.0 - float(np.mean(act))
            drop_k = self.P1_COOL_CHARGE_K + (self.P1_AFT_BONUS_K if vac_frac >= 0.40 else 0.0)
            tgt_lo = max(lo0 + 0.65, hi0 - drop_k)
            call = act & (t_off > tgt_lo - 0.12)
            tgt = np.where(call, np.minimum(t_off, tgt_lo), t_off)

        gain = np.maximum(self.theta[group, 5], 1e-4)
        chg = self._p1_build_micro_pulse(air, max_flow[group], d_off, gain, tgt, call, out_f, float(water), kind)

        # Predict post-charge temperatures & verify ALL active zones stay safely inside band
        g_k = gain * 0.001
        pred_chg = (t_off + g_k * (chg["conductance"] * chg["supply"] + chg["reheat"])) / (1.0 + g_k * chg["conductance"])
        if float(np.min(pred_chg[act])) < lo0 + 0.16 or float(np.max(pred_chg[act])) > hi0 - 0.16:
            return normal

        # Estimate guaranteed coast steps K_est from predicted charge margin & causal drift d_off
        off_s = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.04)
        base_s = 0.015 + 0.5 * self.prefit_err[group]
        m_safe = np.maximum(self.P1_COAST_MARGIN_K, self.P1_COAST_SIG_MULT * np.clip(base_s + off_s, 0.02, 0.25))
        if kind == "heat":
            # Worst-case downward drift across active zones
            drift_dn = np.maximum(-d_off[act], 0.015)
            headroom = np.maximum(pred_chg[act] - (lo0 + m_safe[act]), 0.0)
            # Also check no warm active zone drifts above hi0 - m_safe during coast
            drift_up = np.maximum(d_off[act], 0.0)
            up_room = np.maximum((hi0 - m_safe[act]) - pred_chg[act], 0.0)
            k_dn = int(np.min(np.floor(headroom / drift_dn)))
            k_up = int(np.min(np.floor(up_room / np.where(drift_up > 0.01, drift_up, 1e-6)))) if np.any(drift_up > 0.01) else self.P1_MAX_COAST_STEPS
            k_est = min(self.P1_MAX_COAST_STEPS, k_dn, k_up)
        else:
            drift_up = np.maximum(d_off[act], 0.015)
            headroom = np.maximum((hi0 - m_safe[act]) - pred_chg[act], 0.0)
            drift_dn = np.maximum(-d_off[act], 0.0)
            dn_room = np.maximum(pred_chg[act] - (lo0 + m_safe[act]), 0.0)
            k_up = int(np.min(np.floor(headroom / drift_up)))
            k_dn = int(np.min(np.floor(dn_room / np.where(drift_dn > 0.01, drift_dn, 1e-6)))) if np.any(drift_dn > 0.01) else self.P1_MAX_COAST_STEPS
            k_est = min(self.P1_MAX_COAST_STEPS, k_up, k_dn)

        rem_occ_steps = max(0, int(round((float(self.end_hour) - hr) * 12.0)) - 2)
        k_est = min(k_est, rem_occ_steps)
        if k_est < 1:
            return normal

        e_norm = self._p1_step_power_with_oa(normal, air, out_f, float(water), kind)
        e_chg = self._p1_step_power_with_oa(chg, air, out_f, float(water), kind)
        if e_norm <= 10.0 or (e_chg / float(1 + k_est)) >= (1.0 - self.P1_MIN_SAVE_FRAC) * e_norm:
            return normal

        # Commit micro-pulse charge & schedule up to k_est guarded coast steps!
        self._p1_coast_rem[ai] = int(k_est)
        self._p1_coast_kind[ai] = kind
        self._p1_occ_charge_cnt += 1
        if kind == "heat":
            # Keep hot water tank warm across the upcoming coast steps!
            tw_need = max(342.0, min(350.0, float(water) if np.isfinite(water) else 345.0))
            self._p1_boiler_hold_k = max(self._p1_boiler_hold_k, tw_need)
            self._p1_boiler_hold_ttl = max(self._p1_boiler_hold_ttl, int(k_est) + 2)
        self._v13_fix_boiler_accum(before, group, temperature, free, low, max_flow, chg)
        return chg

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["p1_chg"] = int(self._p1_occ_charge_cnt)
        d["p1_off"] = int(self._p1_occ_coast_cnt)
        d["p1_abt"] = int(self._p1_occ_abort_cnt)
        return d


class V16P1DeepPulsePolicy(V16P1PulsePolicy):
    """P1b: Deeper deadband pulse (`0.85 K`, `max_coast=6`, `max_p=275 Pa`, `min_save=4%`)."""

    name = "V16_P1b_DeepPulse"
    P1_HEAT_CHARGE_K = 0.85
    P1_COOL_CHARGE_K = 0.85
    P1_MAX_P_ELIG_PA = 275.0
    P1_MAX_CHARGE_P_PA = 290.0
    P1_MAX_UTIL = 0.72
    P1_MIN_SAVE_FRAC = 0.04
    P1_MAX_COAST_STEPS = 6
    P1_AFT_BONUS_K = 0.25
