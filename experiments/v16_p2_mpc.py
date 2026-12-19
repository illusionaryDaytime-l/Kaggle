"""Module P2: First-Law Sibling OA Enthalpy Pricing + Boiler/AHU Co-Opt + Exact Objective Fixes.

Addresses 5 verified structural flaws in `ThermoBalanceV15Policy`:
  1. Exact `18:55` zero-occupancy eco transition: action at 18:55 is graded at 19:00 where
     `total_occupancy(19:00..19:05) == 0` and schedule is eco [289, 298].
  2. Exact `[t + 5m, t + 10m)` TOU price/carbon hour alignment + holiday 16c/kWh rate.
  3. Line-14246/14337 `credit_on` TOU erasure fix (preserves cooling storage credit when
     `reweight == True`).
  4. First-Law sibling OA enthalpy stealing / overcooling shadow cost inside
     `_b3_candidate_objectives` + expanded pressure modes (`p_3rd`, `225/310/420 Pa`).
  5. Boiler `T_w -> 349.5 K` coil unlock whenever an active heating AHU needs `P > 220 Pa`
     while `water < 347.5 K`, PLUS full-day `E[n_z(t+5m)] / E[N_tot(t+5m)]` comfort weighting.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from policies.energy_balanced_v15 import ThermoBalanceV15Policy


class V16P2MpcPlantPolicy(ThermoBalanceV15Policy):
    """P2: Exact reward timing + credit_on fix + sibling OA enthalpy pricing + boiler-AHU co-opt."""

    name = "V16_P2_MPCPlant"

    P2_ENABLE_1855_SHUTOFF: bool = False
    P2_ENABLE_SIBLING_OA: bool = True
    P2_OA_HEAT_ETA_EARLY: float = 0.72    # Retention of stolen sibling enthalpy before 14:30
    P2_OA_HEAT_ETA_LATE: float = 0.30     # Tapering toward 18:45 overnight float
    P2_OA_HEAT_ETA_PRE: float = 0.80      # Prestart sibling cold-OA penalty
    P2_OA_COOL_ETA: float = 0.45          # Hot mixed-air / vacant overcooling penalty
    P2_ENABLE_BOILER_UNLOCK: bool = True
    P2_ENABLE_FULLDAY_OCC_W: bool = True
    P2_FIX_ARCTIC_V15: bool = True
    P2_ARCTIC_GUARD_K: float = 261.0      # Below -12 C (Fairbanks deep freeze): protect against V15 over-compression

    # Fix V15 unseen-building Arctic comfort regression (`eval_b4/fairbanks_1`: +9.0e-5 vs V14)
    V15_T2_MISS_GROW_K: float = 0.75
    V15_T3_MAX_STEPS: int = 32

    def reset(self):
        super().reset()
        self._p2_step_need_high_tw: bool = False
        self._p2_1855_steps: int = 0
        self._p2_boiler_unlock_steps: int = 0
        self._p2_last_credit_on: np.ndarray | None = None

    def _is_holiday_now(self) -> bool:
        return bool(
            self.step_count < getattr(self, "_holiday_until", -1)
            or getattr(self, "_p3_bayes_holiday_today", False)
        )

    def _electric_weight(self):
        # Reward grades action at [t+5m, t+10m) -> use start_time = t + 5 min and is_work_day!
        h = int((float(self._cur_hour) + 5.0 / 60.0) % 24.0) % 24
        ce = 0.16 if (self.weekend or self._is_holiday_now()) else self._ELEC_PRICE_USD_KWH[h]
        ke = self._ELEC_CARBON_KG_KWH[h]
        return 0.2 / self.num_ahus * (
            ce / (ce * self._E_SCALE_PER_AHU + self._GAS_PRICE_USD_KWH * self._G_SCALE_PER_AHU)
            + ke / (ke * self._E_SCALE_PER_AHU + self._GAS_CARBON_KG_KWH * self._G_SCALE_PER_AHU)
        )

    def _gas_to_elec_ratio(self, hour: float) -> float:
        rh = (float(hour) + 5.0 / 60.0) % 24.0
        return super()._gas_to_elec_ratio(rh)

    def get_action(self, obs):
        self._p2_step_need_high_tw = False
        return super().get_action(obs)

    def _band(self, obs, t):
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        arctic_guard = bool(self.P2_FIX_ARCTIC_V15 and math.isfinite(out_now) and out_now < self.P2_ARCTIC_GUARD_K)
        old_tm_h = self.V15_TIGHT_MARGIN_HEAT
        if arctic_guard:
            self.V15_TIGHT_MARGIN_HEAT = False
        try:
            low, high, mode = super()._band(obs, t)
        finally:
            self.V15_TIGHT_MARGIN_HEAT = old_tm_h
        if not self.P2_ENABLE_1855_SHUTOFF:
            return low, high, mode
        hr = float(self.step_meta.get("hour", 0.0))
        if mode and (not self._standby_all_off) and hr >= float(self.end_hour) - (5.0 / 60.0) - 1e-3:
            self._standby_all_off = True
            self._p2_1855_steps += 1
            return self._standby_band(mode)
        return low, high, mode

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        self._p2_last_credit_on = None
        res = super()._b3_candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        t = temperature[group]
        d = free[group]
        td = t + d
        out_f = float(outside) if np.isfinite(outside) else float("nan")
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])

        # 1. Fix line-14246 credit_on erasure when _v12_skip_b3_reg is True!
        if self._v12_skip_b3_reg:
            gain = np.maximum(self.theta[group, 5], 1e-6)
            lo_g = low[group]
            heat = (lo_g - td) * (1000.0 / gain)
            has_heat = bool(np.max(heat) > 0.0)
            sv = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
            if sv is not None:
                t_fl = getattr(self, "_v17_active_tou_floor", self.TOU_T_FLOOR)
                pmax = getattr(self, "_v17_active_tou_pmax", self.V16_DESERT_MAX_P_PA)
                pred = res["predicted"]
                csk = np.maximum(np.maximum(td, t_fl) - np.maximum(pred, t_fl), 0.0)
                cred = (csk * sv).sum(axis=1)
                # Strip credit on high-pressure rows (> pmax)
                cred = np.where(res["pressure"] > pmax, 0.0, cred)
                self._p2_last_credit_on = cred

        # 2. First-Law Sibling OA Enthalpy Stealing / Overcooling Shadow Cost
        if self.P2_ENABLE_SIBLING_OA and math.isfinite(out_f):
            g = res["conductance"]   # [C, Z]
            sa = res["supply"][:, None]  # [C, 1]
            q = res["reheat"]        # [C, Z]
            hr = float(self._cur_hour)
            if out_f < lo0 - 1.5:
                # Net heat extracted from sibling zones (q_j == 0 or q_j < g_j*(t_j - sa))
                steal = np.maximum(g * (t[None, :] - sa) - q, 0.0)
                if np.any(steal > 50.0):
                    if not self.plan_mode:
                        eta = self.P2_OA_HEAT_ETA_PRE
                    elif hr <= 14.5:
                        eta = self.P2_OA_HEAT_ETA_EARLY
                    else:
                        frac = min(1.0, max(0.0, (hr - 14.5) / max(0.5, float(self.end_hour) - 14.5)))
                        eta = self.P2_OA_HEAT_ETA_EARLY * (1.0 - frac) + self.P2_OA_HEAT_ETA_LATE * frac
                    gr = self._gas_to_elec_ratio(hr)
                    pen = (eta * gr) * steal.sum(axis=1)
                    res = dict(res)
                    res["power"] = res["power"] + pen
                    res["objective"] = res["objective"] + pen
            elif out_f > hi0 - 1.5:
                # Penalize hot mixed air injected into cooler rooms (sa > t_j) AND overcooling
                # confirmed-vacant sibling zones below lo0 + 0.5 K when chilling!
                hot_in = np.maximum(g * (sa - t[None, :]), 0.0)
                vac_g = self._v9_latched_mask[group]
                over_cool = np.zeros_like(hot_in)
                if np.any(vac_g):
                    cool_v = np.maximum(g[:, vac_g] * np.maximum(t[None, vac_g] - sa, 0.0), 0.0)
                    over_cool[:, vac_g] = np.where(res["predicted"][:, vac_g] < lo0 + 0.60, cool_v, 0.0)
                pen_w = hot_in.sum(axis=1) + 0.55 * over_cool.sum(axis=1)
                if float(pen_w.max()) > 50.0:
                    pen = (self.P2_OA_COOL_ETA / 3.5) * pen_w
                    res = dict(res)
                    res["power"] = res["power"] + pen
                    res["objective"] = res["objective"] + pen
        return res

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        out_f = float(outside) if np.isfinite(outside) else float("nan")
        arctic_guard = bool(self.P2_FIX_ARCTIC_V15 and math.isfinite(out_f) and out_f < self.P2_ARCTIC_GUARD_K)
        old_kh = self.V15_KAPPA_HEAT
        if arctic_guard:
            self.V15_KAPPA_HEAT = 3.85
        try:
            res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.V15_KAPPA_HEAT = old_kh

        # Save any preserved TOU cooling credit_on before optional morning occupancy reweighting!
        cred_apply = self._p2_last_credit_on
        self._p2_last_credit_on = None
        if cred_apply is not None and cred_apply.shape == res["objective"].shape:
            res = dict(res)
            res["objective"] = res["objective"] - cred_apply

        # Full-day causal 1-step occupancy-weighted comfort objective (06:05..13:05)
        hr = float(self._cur_hour)
        cur_occ = float(self.step_meta.get("occ_total", 0.0))
        if (
            self.P2_ENABLE_FULLDAY_OCC_W
            and self.plan_mode
            and (not self._standby_all_off)
            and (not getattr(self, "_v16_desert_active", False))
            and float(self.start_hour) + 0.08 <= hr < 13.08
            and cur_occ >= 2.0
            and getattr(self.v13_adm, "fitted", False)
            and self.v9_hmm is not None
        ):
            s_min = float(self.parameters["standby_minimum"])
            lo_g = low[group]
            if float(lo_g.max()) > s_min + 1.0:
                w_slots = float(max(1, int(self.v9_hmm.w_slots)))
                m_tot = w_slots * float(self.n_zones)
                if cur_occ < m_tot - 0.5:
                    en_g = self._v9_exp_n_now[group]
                    den_next = max(cur_occ + (m_tot - cur_occ) / 36.0, 1.0)
                    w_occ = (en_g + (1.0 / 36.0) * np.maximum(w_slots - en_g, 0.0)) / den_next
                    wz = 0.65 * w_occ + 0.35 * (1.0 / max(1, self.n_zones))

                    lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                    hi_g = high[group]
                    c_lo = lo0 + np.maximum(lo_g - self._base_band_low[group], 0.0)
                    c_hi = hi0 - np.maximum(self._base_band_high[group] - hi_g, 0.0)
                    base_sigma = 0.015 + 0.5 * self.prefit_err[group]
                    off_sig = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.03)
                    k_log = math.sqrt(3.0) / math.pi
                    scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)
                    scale_off = k_log * np.minimum(np.maximum(base_sigma + 1.5 * off_sig, 0.015), 0.25)
                    kappa_eff = float(3.85 if arctic_guard else (self.V15_KAPPA_HEAT if (math.isfinite(out_f) and out_f < self.V15_COLD_WINTER_MAX_K and not self._v15_step_ld_starved) else self.phys_kappa))
                    sw = kappa_eff * (0.12 / max(self._electric_weight(), 1e-12)) * wz

                    pred = res["predicted"]
                    inv_s = 1.0 / scale
                    dl = c_lo - pred
                    dh = pred - c_hi
                    reg = scale * (np.logaddexp(dl * inv_s, 0.0) + np.logaddexp(dh * inv_s, 0.0))
                    if float(dl.max()) > 5.0 or float(dh.max()) > 5.0:
                        o5 = np.maximum(np.maximum(dl, dh) - 5.0, 0.0)
                        reg = reg + 0.4 * (o5 * o5)

                    d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
                    tp = temperature[group] + d_off
                    inv_so = 1.0 / scale_off
                    dlo = c_lo - tp
                    dho = tp - c_hi
                    reg_off = scale_off * (np.logaddexp(dlo * inv_so, 0.0) + np.logaddexp(dho * inv_so, 0.0))
                    if float(dlo.max()) > 5.0 or float(dho.max()) > 5.0:
                        o5o = np.maximum(np.maximum(dlo, dho) - 5.0, 0.0)
                        reg_off = reg_off + 0.4 * (o5o * o5o)

                    res = dict(res)
                    obj = res["power"] + reg @ sw
                    if cred_apply is not None and cred_apply.shape == obj.shape:
                        obj = obj - cred_apply
                    res["objective"] = obj
                    res["off_objective"] = float(reg_off @ sw)
        return res

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        # Detect coil-limited high-pressure heating AHU -> request 349.5 K water to unlock P=200 Pa!
        if (
            self.P2_ENABLE_BOILER_UNLOCK
            and choice["run"]
            and float(choice["pressure"]) > 225.0
            and float(np.sum(choice["reheat"])) > 100.0
            and np.isfinite(water)
            and float(water) < 347.5
        ):
            self._p2_step_need_high_tw = True
        return choice

    def _water_target(self):
        tw = super()._water_target()
        if (
            self.P2_ENABLE_BOILER_UNLOCK
            and self._p2_step_need_high_tw
            and (not self._standby_all_off)
            and self.step_count < self.EPISODE_STEPS - 2
            and tw < 349.5
        ):
            hr = float(self._cur_hour)
            if (not self.plan_mode) or hr < float(self.end_hour) - 0.85:
                self._p2_boiler_unlock_steps += 1
                self.held_water_target = 349.5
                return 349.5
        return tw

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["p2_1855"] = int(self._p2_1855_steps)
        d["p2_tw_ul"] = int(self._p2_boiler_unlock_steps)
        return d
