"""Phase 3B: RNG-Pure Occupancy Ceilings + Lost V8 First-Law Gems + Afternoon Bellman Cooling + Causal Morning Heating.

All variants run with `DISABLE_SHIPPED_WEATHER_MEM = True` (unseen-weather Kaggle protocol):
  - `V16M3FixNoMemPolicy` (`M3f_nm`): Fixes `M0`'s `06:10` false unlatches (`M0_P_UNCOND = 0.0018`,
    non-winter-only `M0_P_NEAR_BAND = 0.012` requiring `min(t) >= lo0 + 0.18`).
  - `V16O1PureAftOccNoMemPolicy` (`O1p_nm`): 100% RNG-pure read-only afternoon (`13:00-18:55`)
    occupancy ceiling with deep-starved Arctic neighbor-bleed floor (`289 K`).
  - `V16O2PureHeatAllDayOccNoMemPolicy` (`O2hp_nm`): `O1p_nm` + RNG-pure heating-only morning
    (`06:15-13:00`) occupancy prioritization & unarrived-zone reheat setback.
  - `V16D1V8GemsNoMemPolicy` (`D1_nm`): 100% Causal `M3f` + 4 Lost V8 First-Law Gems
    (Sub-285 K Zero-Chiller Economizer, `defight_pen` + `Sibling-Depletion-Aware depl_pen`,
    Non-Urgent Prestart Low-Pressure Pricing, Daily + Terminal-Day Boiler Tank Drain).
  - `V16D2AftCoolBellmanNoMemPolicy` (`D2_nm`): 100% Causal `M3f` + Sub-285 K Economizer
    + Afternoon (`12:00-17:55`) Bellman Cooling Enthalpy Continuation Credit (`hi_gen = hi`).
  - `V16D3MasterCausalNoMemPolicy` (`D3_nm`): 100% Causal `D1 + D2` + Morning+`13:00` Full-Day
    LiveBP + Causal Morning (`06:20-13:00`) Heating Arrival Prioritization & Reheat Setback.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies import energy_balanced_v15 as _eb15
from policies.energy_balanced_v15 import V12Clean06hLiveBPBayesHMM
from experiments.v16_m3_clean_surgical import V16M3NoMemPolicy, _newton_row_pb_cavity
from experiments.v16_oracle_probes import V16MorningAndAftLiveBPHMM


# ==========================================================================
# Foundation: V16M3FixNoMemPolicy (zero-false-unlatch M0 + global Newton-BP)
# ==========================================================================
class V16M3FixNoMemPolicy(V16M3NoMemPolicy):
    """V16M3NoMemPolicy with zero-false-unlatch M0 holiday threshold and global Newton-BP cavity."""

    name = "M3f_nm"
    M0_P_UNCOND: float = 0.0018
    M0_P_NEAR_BAND: float = 0.012
    M0_NEAR_BAND_TOL_K: float = -0.18  # requires `min(t) >= lo0 + 0.18`

    def reset(self):
        super().reset()
        _eb15._fast_row_pb_cavity = _newton_row_pb_cavity

    def _band(self, obs, t):
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        lo0 = float(self.comfort_band[0])
        old_nb = self.M0_P_NEAR_BAND
        if (not math.isfinite(out_now)) or out_now < lo0 - 6.0:
            self.M0_P_NEAR_BAND = self.M0_P_UNCOND
        try:
            return super()._band(obs, t)
        finally:
            self.M0_P_NEAR_BAND = old_nb


# ==========================================================================
# O1p_nm: 100% RNG-Pure Read-Only Afternoon (`13:00-18:55`) Occupancy Ceiling
# ==========================================================================
class V16O1PureAftOccNoMemPolicy(V16M3FixNoMemPolicy):
    """RNG-pure read-only afternoon (`13:00-18:55`) occupancy oracle ceiling with Arctic bleed floor."""

    name = "O1p_nm"
    NEEDS_ORACLE_OCC: bool = True

    def reset(self):
        super().reset()
        self._oracle_causal_occ_prev: np.ndarray | None = None
        self._o1_z_steps: int = 0
        self._o1_a_steps: int = 0

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(
            1,
            int(getattr(self.v9_hmm, "w_slots", 1)),
            int(round(max(float(self.max_obs_occ), float(cur_occ)) / max(1.0, float(self.n_zones)))),
        )
        max_occ = w * self.n_zones
        if (
            mode
            and (not self._standby_all_off)
            and (13.00 <= hr < float(self.end_hour) - 0.08)
            and (0 < cur_occ < max_occ)
            and (self._oracle_causal_occ_prev is not None)
        ):
            occ_p = np.asarray(self._oracle_causal_occ_prev, dtype=np.float64)
            emp = occ_p <= 0.0
            self._v9_p_vac_now = np.where(emp, 1.0, 0.0)
            self._v9_exp_n_now = np.maximum(occ_p, 0.0)
            self._v9_latched_mask = emp.copy()
            self._v9_ahu_off[:] = False

            out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
            arctic_bleed = bool(
                math.isfinite(out_now)
                and out_now < 258.0
                and (self._is_bldg_deep_starved() or self._v15_step_ld_starved)
                and hr < float(self.end_hour) - 1.25
            )
            lo_emp = 289.0 if arctic_bleed else 270.0
            low = np.where(emp, lo_emp, low)
            high = np.where(emp, 320.0, high)
            self._o1_z_steps += int(np.sum(emp))
            cur_t = self.current_air
            for ai, grp in enumerate(self.groups):
                if grp.size and bool(np.all(emp[grp])):
                    if (not arctic_bleed) or cur_t is None or float(np.min(cur_t[grp])) >= 289.0:
                        self._v9_ahu_off[ai] = True
                        self._o1_a_steps += 1
        return low, high

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(o1_z=int(self._o1_z_steps), o1_a=int(self._o1_a_steps))
        return d


# ==========================================================================
# O2hp_nm: 100% RNG-Pure Read-Only All-Day (Heating Morning + All Afternoon)
# ==========================================================================
class V16O2PureHeatAllDayOccNoMemPolicy(V16O1PureAftOccNoMemPolicy):
    """RNG-pure `O1p_nm` + heating-only morning (`06:15-13:00`) occupancy prioritization & reheat setback."""

    name = "O2hp_nm"
    NEEDS_ORACLE_OCC: bool = True

    def reset(self):
        super().reset()
        self._o2_morn_heat_active: bool = False
        self._o2_morn_z: int = 0
        self._o2_morn_a: int = 0

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        self._o2_morn_heat_active = False
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        w = max(
            1,
            int(getattr(self.v9_hmm, "w_slots", 1)),
            int(round(max(float(self.max_obs_occ), float(cur_occ)) / max(1.0, float(self.n_zones)))),
        )
        max_occ = w * self.n_zones
        if not (
            mode
            and (not self._standby_all_off)
            and (6.25 <= hr < 13.00)
            and math.isfinite(out_now)
            and out_now < lo0 - 1.5
            and (6 <= cur_occ < max_occ)
            and (self._oracle_causal_occ_prev is not None)
            and (self.current_air is not None)
        ):
            return low, high

        occ_p = np.asarray(self._oracle_causal_occ_prev, dtype=np.float64)
        emp = occ_p <= 0.0
        h_slot = float(w) / 36.0
        self._v9_p_vac_now = np.where(emp, 1.0 - h_slot, 0.0)
        self._v9_exp_n_now = np.where(emp, h_slot, occ_p)
        self._o2_morn_heat_active = True

        if cur_occ >= 12 and np.any(emp):
            sb_m = 0.85 if cur_occ >= 20 else 0.45
            self._v9_latched_mask = emp.copy()
            low = np.where(emp, np.minimum(low, lo0 - sb_m), low)
            self._o2_morn_z += int(np.sum(emp))

        cur_t = np.asarray(self.current_air, dtype=np.float64)
        d_off = (
            self.off_prediction[:, 0]
            if getattr(self, "off_prediction", None) is not None
            else np.zeros(self.n_zones, dtype=np.float64)
        )
        tp_off = cur_t + d_off
        n_ahu = max(1, int(self.num_ahus))
        elec_per_w = 0.40 / (80_000.0 * n_ahu)
        gas_per_w = 0.40 / (205_000.0 * n_ahu)
        max_fl = self._v9_ap_q[-1]["max_flow"] if self._v9_ap_q else None
        p_ratio_min = math.sqrt(200.0 / float(self.DESIGN_PRESSURE))
        oa_frac = 1.0 - float(self.MAX_RECIRCULATION)
        for ai, grp in enumerate(self.groups):
            if not grp.size or not bool(np.all(emp[grp])):
                continue
            dev_off = np.maximum(np.maximum(lo0 - tp_off[grp], tp_off[grp] - hi0), 0.0)
            if float(np.max(dev_off)) > 0.90:
                continue
            f_idle = (
                float(np.sum(max_fl[grp])) * float(self.MIN_DAMPER) * p_ratio_min
                if max_fl is not None
                else 0.12 * float(grp.size) * p_ratio_min
            )
            f_idle = min(f_idle, float(self.MAX_AHU_FLOW_M3S))
            t_ret = float(np.mean(cur_t[grp]))
            p_fan_w = f_idle * 200.0 / 0.60
            q_oa_w = f_idle * oa_frac * 1207.2 * max(t_ret - out_now, 0.0)
            perm_loss = p_fan_w * elec_per_w + (q_oa_w / 0.85) * gas_per_w
            c_haz = float(np.sum(1.65 * 0.12 * (h_slot / (float(cur_occ) + 1.0)) * np.maximum(dev_off, 0.15)))
            if c_haz <= 0.55 * perm_loss:
                self._v9_ahu_off[ai] = True
                self._v9_latched_mask[grp] = True
                low[grp] = np.minimum(low[grp], lo0 - 1.05)
                self._o2_morn_a += 1

        return low, high

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if not (self.plan_mode and self._o2_morn_heat_active):
            return res
        cur_occ = max(1.0, float(self.step_meta["occ_total"]))
        c_lo = low[group]
        c_hi = high[group]
        base_sigma = 0.015 + 0.5 * self.prefit_err[group]
        off_sig = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.03)
        k_log = math.sqrt(3.0) / math.pi
        scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)
        scale_off = k_log * np.minimum(np.maximum(base_sigma + 1.5 * off_sig, 0.015), 0.25)
        wz = self._v9_exp_n_now[group] / cur_occ
        sw = float(self.phys_kappa) * (0.12 / max(self._electric_weight(), 1e-12)) * wz
        pred = res["predicted"]
        inv_s = 1.0 / scale
        dl = c_lo - pred
        dh = pred - c_hi
        reg = scale * (np.logaddexp(dl * inv_s, 0.0) + np.logaddexp(dh * inv_s, 0.0))
        if float(dl.max()) > 5.0 or float(dh.max()) > 5.0:
            o5 = np.maximum(np.maximum(dl, dh) - 5.0, 0.0)
            reg = reg + 0.4 * (o5 * o5)
        res["objective"] = res["power"] + reg @ sw

        t = temperature[group]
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

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(o2_mz=int(self._o2_morn_z), o2_ma=int(self._o2_morn_a))
        return d


# ==========================================================================
# Helper Mixin: Sub-285 K Zero-Chiller Outside-Air Economizer
# ==========================================================================
def _append_sub285_economizer(policy, group, temperature, high, outside, sp, rec) -> tuple[np.ndarray, np.ndarray, bool]:
    inside = float(np.average(temperature[group], weights=policy.zone_area[group]))
    out = float(outside)
    if (
        math.isfinite(inside)
        and math.isfinite(out)
        and out < min(inside - 1.5, 285.5)
        and float(np.max(high[group])) < float(policy.parameters["standby_maximum"]) - 1.0
        and np.all(temperature[group] > float(policy.comfort_band[0]) + 0.70)
    ):
        ratios = policy._recirc_grid
        mixed = ratios * inside + (1.0 - ratios) * out
        sub285 = (ratios >= 0.0) & (ratios < policy.MAX_RECIRCULATION) & (mixed >= 278.0) & (mixed < 285.0)
        if np.any(sub285):
            r_add = ratios[sub285]
            present_305 = rec[sp >= 305.0 - 1e-12]
            if present_305.size:
                r_add = r_add[~np.any(np.abs(r_add[:, None] - present_305[None, :]) < 1e-12, axis=1)]
            if r_add.size:
                return np.concatenate((sp, np.full(r_add.size, 305.0))), np.concatenate((rec, r_add)), True
    return sp, rec, False


# ==========================================================================
# D1_nm: 100% Causal M3f + 4 Lost V8 First-Law Gems + Terminal Boiler Drain
# ==========================================================================
class V16D1V8GemsNoMemPolicy(V16M3FixNoMemPolicy):
    """Causal Pillar D1: M3f + Sub-285K Econ + defight/depl_pen + Prestart Low-P + Daily/Terminal Drain."""

    name = "D1_nm"
    V15_BOILER_EOD_HOLD_K: float = 310.0

    def reset(self):
        super().reset()
        self._d1_sub285: int = 0
        self._d1_defight: int = 0
        self._d1_depl: int = 0
        self._d1_pre_lowp: int = 0

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        sp, rec, added = _append_sub285_economizer(self, group, temperature, high, outside, sp, rec)
        if added:
            self._d1_sub285 += 1
        return sp, rec

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        out_f = float(outside)
        t = temperature[group]
        lo = low[group]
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
                    self._d1_defight += 1

        # 2. `depl_pen`: Price cold-OA enthalpy stripped from non-reheating occupied winter siblings when `p > 210 Pa`
        if (
            self.plan_mode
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
                        self._d1_depl += 1

        if extra_pen is not None:
            res["objective"] = res["objective"] + extra_pen

        # 3. Non-urgent prestart low-pressure pricing (replaces fake 65,000 W/K shadow during calm prestart)
        if (not self.plan_mode) and (not self.is_arrival_step) and (not self._standby_all_off):
            rem_h = float(self.step_meta.get("rem_to_start_h", 99.0))
            rem_steps = int(round(rem_h * 12.0)) if rem_h < 50.0 else 999
            ai = int(self.zone_ahu[group[0]])
            s_min = float(self.parameters["standby_minimum"])
            s_max = float(self.parameters["standby_maximum"])
            has_pre_target = bool(np.any(lo > s_min + 1.0) or np.any(hi < s_max - 1.0))
            if (
                has_pre_target
                and (4 <= rem_steps <= 48)
                and (not self._is_ahu_starved_v12(ai))
                and (not self._v15_step_ld_starved)
            ):
                max_step_gap = float(np.max(np.maximum(lo - t, t - hi)))
                if max_step_gap <= 1.15:
                    s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)
                    urg_mult = 1.85 + 2.65 * max(0.0, (8.0 - min(rem_steps, 8)) / 5.0)
                    sh_pre = urg_mult * s1_unit
                    viol = _eb15._deviation(res["predicted"], lo, hi)
                    res["objective"] = res["power"] + sh_pre * (viol + 2.0 * (viol * viol)).sum(axis=1)
                    if extra_pen is not None:
                        res["objective"] = res["objective"] + extra_pen
                    d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
                    off_v = _eb15._deviation(t + d_off, lo, hi)
                    res["off_objective"] = float(sh_pre * (off_v + 2.0 * (off_v * off_v)).sum())
                    self._d1_pre_lowp += 1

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
            d1_s285=int(self._d1_sub285),
            d1_df=int(self._d1_defight),
            d1_dp=int(self._d1_depl),
            d1_plp=int(self._d1_pre_lowp),
        )
        return d


# ==========================================================================
# D2_nm: 100% Causal Afternoon (`12:00-17:55`) Bellman Cooling Continuation + Sub-285K Econ
# ==========================================================================
def _apply_afternoon_cool_credit(policy, res, group, temperature, free, low, outside) -> bool:
    hr = float(policy._cur_hour)
    rem_h = float(policy.end_hour) - hr
    out_f = float(outside)
    if not (
        policy.plan_mode
        and (not policy._standby_all_off)
        and (12.0 <= hr < float(policy.end_hour) - 1.05)
        and math.isfinite(out_f)
        and out_f >= float(policy.comfort_band[1]) - 1.5
    ):
        return False
    if float(np.max(res["reheat"])) > 1.0 or not bool(np.any(res["mixed"] - res["supply"] > 0.25)):
        return False
    s_min = float(policy.parameters["standby_minimum"])
    act_cool = (~policy._v9_latched_mask[group]) & (free[group] > 0.005) & (low[group] > s_min + 1.0)
    if not np.any(act_cool):
        return False
    eta_aft = 0.86 * min(1.0, max(0.0, (rem_h - 0.85) / 2.0))
    if eta_aft <= 0.02:
        return False
    t_fl = 295.20
    t_free = temperature[group] + free[group]
    pred = res["predicted"]
    csk = np.where(act_cool[None, :], np.maximum(np.maximum(t_free[None, :], t_fl) - np.maximum(pred, t_fl), 0.0), 0.0)
    gain = np.maximum(policy.theta[group, 5], 1e-6)
    v_aft = (eta_aft / 3.5) * (1000.0 / gain)
    cred = np.minimum(csk @ v_aft, 0.75 * res["power"])
    res["objective"] = res["objective"] - cred
    return True


class V16D2AftCoolBellmanNoMemPolicy(V16M3FixNoMemPolicy):
    """Causal Pillar D2: M3f + Sub-285K Economizer + Afternoon (`12:00-17:55`) Bellman Cooling Credit."""

    name = "D2_nm"

    def reset(self):
        super().reset()
        self._d2_sub285: int = 0
        self._d2_aft_cred: int = 0

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        sp, rec, added = _append_sub285_economizer(self, group, temperature, high, outside, sp, rec)
        if added:
            self._d2_sub285 += 1
        return sp, rec

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if _apply_afternoon_cool_credit(self, res, group, temperature, free, low, outside):
            self._d2_aft_cred += 1
        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(d2_s285=int(self._d2_sub285), d2_ac=int(self._d2_aft_cred))
        return d


# ==========================================================================
# D3_nm: 100% Causal Master Synthesis (D1 + D2 + Causal Morning Heating Occupancy)
# ==========================================================================
class V16D3MasterCausalNoMemPolicy(V16D1V8GemsNoMemPolicy):
    """Causal Pillar D3: D1 (V8 Gems + Boiler) + D2 (Aft Cool Bellman) + Causal Morning Heating BP."""

    name = "D3_nm"

    def reset(self):
        super().reset()
        if isinstance(self.v9_hmm, V12Clean06hLiveBPBayesHMM):
            self.v9_hmm.__class__ = V16MorningAndAftLiveBPHMM
            self.v9_hmm._init_c1_state()
        self._d3_morn_heat_active: bool = False
        self._d3_morn_sb: int = 0
        self._d3_aft_cred: int = 0

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        self._d3_morn_heat_active = False
        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        shifted = False
        if mode and (not self._standby_all_off) and (13.00 <= hr < 13.085):
            self.step_meta["hour"] = 13.09
            shifted = True
        try:
            low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        finally:
            if shifted:
                self.step_meta["hour"] = hr

        if not (mode and (not self._standby_all_off) and (6.33 <= hr < 13.00)):
            return low, high

        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        lo0 = float(self.comfort_band[0])
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, int(getattr(self.v9_hmm, "w_slots", 1)))
        max_occ = w * self.n_zones
        if math.isfinite(out_now) and out_now < lo0 - 2.5 and (10 <= cur_occ < max_occ):
            self._d3_morn_heat_active = True
            if cur_occ >= 18 and out_now < lo0 - 4.0:
                h_slot = float(w) / 36.0
                pv = self._v9_p_vac_now
                en = self._v9_exp_n_now
                risk_m = (en + h_slot) / (float(cur_occ) + 1.0)
                unarr_ok = (pv >= 0.88) & (risk_m <= 0.011)
                if np.any(unarr_ok):
                    self._v9_latched_mask = unarr_ok.copy()
                    low = np.where(unarr_ok, np.minimum(low, lo0 - 0.60), low)
                    self._d3_morn_sb += int(np.sum(unarr_ok))
        return low, high

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if _apply_afternoon_cool_credit(self, res, group, temperature, free, low, outside):
            self._d3_aft_cred += 1

        if self.plan_mode and self._d3_morn_heat_active:
            cur_occ = max(1.0, float(self.step_meta["occ_total"]))
            w = max(1, int(getattr(self.v9_hmm, "w_slots", 1)))
            h_slot = float(w) / 36.0
            c_lo = low[group]
            c_hi = high[group]
            base_sigma = 0.015 + 0.5 * self.prefit_err[group]
            off_sig = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.03)
            k_log = math.sqrt(3.0) / math.pi
            scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)
            scale_off = k_log * np.minimum(np.maximum(base_sigma + 1.5 * off_sig, 0.015), 0.25)
            u = 1.0 / max(1, self.n_zones)
            post_w = (self._v9_exp_n_now[group] + h_slot * self._v9_p_vac_now[group]) / cur_occ
            wz = 0.22 * u + 0.78 * post_w
            sw = float(self.phys_kappa) * (0.12 / max(self._electric_weight(), 1e-12)) * wz
            pred = res["predicted"]
            inv_s = 1.0 / scale
            dl = c_lo - pred
            dh = pred - c_hi
            reg = scale * (np.logaddexp(dl * inv_s, 0.0) + np.logaddexp(dh * inv_s, 0.0))
            if float(dl.max()) > 5.0 or float(dh.max()) > 5.0:
                o5 = np.maximum(np.maximum(dl, dh) - 5.0, 0.0)
                reg = reg + 0.4 * (o5 * o5)
            res["objective"] = res["power"] + reg @ sw

            t = temperature[group]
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

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(
            d3_msb=int(self._d3_morn_sb),
            d3_ac=int(self._d3_aft_cred),
            d3_bp13=int(getattr(self.v9_hmm, "_c1_bp13_cnt", 0)),
        )
        return d
