"""Phase 6C: Irreversible First-Law Breakthroughs on Clean `G1_nm + L2` Foundation (`N0_nm..N123_nm`).

Informed by Phase 6B (`L2_nm = -102.40e-5` on `eval_b4/fairbanks_1`) and the Step-1 live-simulator
3-step shooting & PDE audit (`v16_sim_headroom/summary.json`, which falsified occupied duty-cycling
`T1..T3`, low-P shaving `T4`, and all-day tight steady margins `T5` due to 4-hour floor-slab thermal
payback, while verifying neural `off_prediction` MAE=0.0047 K / P90=0.0102 K):

All variants inherit `DISABLE_SHIPPED_WEATHER_MEM = True` from `V16G1OptimalEconFlushNoMemPolicy`
(pure `G1_nm`, ZERO `L0` 299.2 K block, ZERO `k0_pol`, ZERO 3-MLP `_trajectory` loops):
  - `N0_nm` (`V16C0PureG1L2BaseNoMemPolicy`): Pure `G1_nm + V16L2Mixin` (`V9_STARVED_DEEP_PRE_H = 4.0`).
  - `N1a_nm` (`V16C1aFirstLawPrestartROINoMemPolicy`): Smooth monotonic latched First-Law Bellman
    winter prestart ROI gate (`ROI=1.00`, `d06_p70<=1.40 K`).
  - `N1b_nm` (`V16C1bFirstLawPrestartROIStrongNoMemPolicy`): Stronger First-Law prestart gate
    (`ROI=1.65`, `d06_p70<=2.00 K`) + saturated-morning unarrived-room `c_lo = lo0 - 0.45` setback.
  - `N1c_nm` (`V16C1cFirstLawPrestartROIDeepNoMemPolicy`): Deep First-Law prestart gate
    (`ROI=2.35`, `d06_p70<=2.60 K`, Tue-Fri `<=2.25h`, Mon cold-soak `<=3.50h`) + morning setback.
  - `N2_nm` (`V16C2SunkFanMornCoolContNoMemPolicy`): Opposite-sign-of-`T5` sunk-fan (`P<=220 Pa`)
    occupied morning (`06:15-11:55`) cooling slab continuation + hot-OA injection penalty +
    final-hour (`17:50-18:55`) EOD cooling margin release.
  - `N3_nm` (`V16C3UniversalBayesAhuNoMemPolicy`): Universal all-building First-Law EV-calibrated
    afternoon `BayesAHU` shutoff (unlocks `V15`'s LD-only `BayesAHU` across all non-LD buildings
    using neural 1-step `tp_off`).
  - `N123_nm` (`V16C123SynthNoMemPolicy`): Orthogonal MRO synthesis (`C1b + C2 + C3` on `C0`).
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from experiments.v16_phase4b_methods import V16G1OptimalEconFlushNoMemPolicy
from experiments.v16_phase6b_headroom import V16L2Mixin


# ==========================================================================
# Foundation C0 (`N0_nm`): Pure `G1_nm + V16L2Mixin` (Zero `L0` 299.2 K Block)
# ==========================================================================
class V16C0PureG1L2BaseNoMemPolicy(V16L2Mixin, V16G1OptimalEconFlushNoMemPolicy):
    """Pure `G1_nm` + `V16L2Mixin` with `V9_STARVED_DEEP_PRE_H = 4.0` (eliminates all pre-02:00 bounce)."""

    name = "N0_nm"
    V9_STARVED_DEEP_PRE_H: float = 4.0


# ==========================================================================
# Pillar C1 (`N1a_nm`, `N1b_nm`, `N1c_nm`): First-Law Bellman Winter Prestart ROI
# ==========================================================================
class V16C1PrestartROIMixin:
    """CAP-ONLY smooth monotonic latched First-Law marginal-ROI per-AHU winter prestart gate."""

    C1_PRE_ROI_THRESH: float = 1.00
    C1_D06_P70_MAX_K: float = 1.40
    C1_MAX_PRE_H_NORM: float = 4.00
    C1_MAX_PRE_H_DEEP: float = 4.00
    C1_MORN_UNARR_SB: bool = False

    def reset(self):
        super().reset()
        self._c1_pre_awake = np.zeros(self.num_ahus, dtype=bool)
        self._c1_sup_steps: int = 0
        self._c1_morn_sb: int = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        hr = float(self.step_meta.get("hour", 0.0))
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        lo0 = float(self.comfort_band[0])

        if mode:
            self._c1_pre_awake[:] = False
            return low, high, mode

        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        if rem_h > 4.5:
            self._c1_pre_awake[:] = False

        if not (
            (not self._standby_all_off)
            and np.all(np.isfinite(t))
            and math.isfinite(out_now)
            and (out_now < lo0 - 3.0)
            and (0.0 < rem_h <= 4.0)
        ):
            return low, high, mode

        s_min = float(self.parameters["standby_minimum"])
        s_max = float(self.parameters["standby_maximum"])
        if not np.any(low > s_min + 1.0):
            return low, high, mode

        is_deep = bool(self._v15_seen_occ and self._v15_off_steps >= self.V15_MON_OFF_THRESH)
        max_pre_h = float(self.C1_MAX_PRE_H_DEEP if is_deep else self.C1_MAX_PRE_H_NORM)
        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_raw, deficit, _ = self._estimate_recovery_steps(obs, t)
        lift = np.where(req_raw > 1e-6, deficit / np.maximum(req_raw, 1e-6), 0.5)
        ua_all = self._effective_ua_w_per_k()
        max_fl_all = np.clip(self.step_meta["max_flow"], 0.01, 100.0)

        n_ahu = max(1, int(self.num_ahus))
        elec_per_w = 0.40 / (80_000.0 * n_ahu)
        gas_per_w = 0.40 / (205_000.0 * n_ahu)
        oa_frac = 1.0 - float(self.MAX_RECIRCULATION)

        new_low = low.copy()
        suppressed = False
        any_tank = False
        for ai, grp in enumerate(self.groups):
            if (not grp.size) or (not np.any(low[grp] > s_min + 1.0)) or bool(self._c1_pre_awake[ai]):
                continue
            if float(np.min(t[grp])) < 276.5 or (rem_steps <= 4 and float(np.min(t[grp])) < lo0 - 0.35):
                self._c1_pre_awake[ai] = True
                continue
            if rem_h > max_pre_h:
                new_low[grp] = s_min
                suppressed = True
                if rem_h <= max_pre_h + 0.35 and float(np.min(t[grp])) < lo0 - 1.0:
                    any_tank = True
                continue

            d06 = np.maximum(0.0, deficit[grp] - float(max(0, rem_steps - 1)) * lift[grp])
            d06_p70 = float(np.quantile(d06, 0.70))
            if d06_p70 > float(self.C1_D06_P70_MAX_K) or float(np.max(d06)) > 8.5:
                self._c1_pre_awake[ai] = True
                continue

            k_morn = np.clip(req_raw[grp] - float(max(0, rem_steps - 1)), 0.0, 36.0)
            if float(np.max(k_morn)) <= 0.0:
                new_low[grp] = s_min
                suppressed = True
                continue

            w_u = np.clip(k_morn / 4.0, 0.0, 1.0)
            p_est = 220.0 + 980.0 * float(np.max(w_u))
            p_rat = math.sqrt(p_est / float(self.DESIGN_PRESSURE))
            mf_g = max_fl_all[grp]
            f_idle_all = min(
                float(self.MAX_AHU_FLOW_M3S),
                float(np.sum(mf_g * (float(self.MIN_DAMPER) + 0.25 * w_u))) * p_rat,
            )
            t_ret = float(np.mean(t[grp]))
            q_oa_irrev_w = f_idle_all * oa_frac * float(self.AIR_CAPACITY) * max(t_ret - out_now, 0.0)
            q_env_irrev_w = float(rem_steps) * float(np.sum(w_u * ua_all[grp] * lift[grp]))
            gain_g = np.maximum(self.theta[grp, 5], 0.02)
            q_tot_rh_w = q_oa_irrev_w + float(np.sum(w_u * lift[grp] * (1000.0 / gain_g)))
            f_tot = min(
                float(self.MAX_AHU_FLOW_M3S),
                float(np.sum(mf_g * (float(self.MIN_DAMPER) + 0.65 * w_u))) * p_rat,
            )
            p_fan_w = f_tot * p_est * (2.0 - float(self.MAX_RECIRCULATION)) / 0.90
            cost_irrev = (
                p_fan_w * elec_per_w
                + ((q_oa_irrev_w + q_env_irrev_w + 0.045 * q_tot_rh_w) / 0.85) * gas_per_w
            )

            slope_mult = 1.0 + 0.35 * np.maximum(d06 - 4.5, 0.0)
            ben_cm = 0.85 * (0.12 / max(1.0, float(self.n_zones))) * float(np.sum(lift[grp] * k_morn * slope_mult))

            if ben_cm < float(self.C1_PRE_ROI_THRESH) * cost_irrev:
                new_low[grp] = s_min
                suppressed = True
                if (
                    ben_cm >= 0.75 * float(self.C1_PRE_ROI_THRESH) * cost_irrev
                    and float(np.min(t[grp])) < lo0 - 1.0
                ):
                    any_tank = True
            else:
                self._c1_pre_awake[ai] = True

        if suppressed:
            low = new_low
            self._c1_sup_steps += 1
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
        if not (self.C1_MORN_UNARR_SB and self.plan_mode and (not self._standby_all_off)):
            return res

        hr = float(self._cur_hour)
        out_f = float(outside)
        lo0 = float(self.comfort_band[0])
        cur_occ = float(self.step_meta["occ_total"])
        max_occ = float(max(1, self.v9_hmm.w_slots) * self.n_zones)
        t_g = temperature[group]
        if not (
            (float(self.start_hour) + 0.25 <= hr < 10.5)
            and (8.0 <= cur_occ < 0.75 * max_occ)
            and math.isfinite(out_f)
            and (out_f < lo0 - 4.0)
            and (int(np.sum(t_g < lo0 - 0.50)) >= 2)
        ):
            return res

        pv_g = self._v9_p_vac_now[group]
        en_g = self._v9_exp_n_now[group]
        unarr = (pv_g >= 0.88) & (t_g >= lo0 - 2.4) & (~self._v9_latched_mask[group])
        arr_cold = (en_g >= 0.30) & (t_g < lo0 - 0.35)
        if np.any(unarr) and np.any(arr_cold):
            base_sigma = 0.015 + 0.5 * self.prefit_err[group]
            k_log = math.sqrt(3.0) / math.pi
            scale = k_log * np.minimum(np.maximum(base_sigma + 1.5 * self.prefit_std[group], 0.015), 0.25)
            su = scale[unarr]
            inv_su = 1.0 / su
            pred_u = res["predicted"][:, unarr]
            dl_old = lo0 - pred_u
            dl_new = (lo0 - 0.45) - pred_u
            reg_old = su * np.logaddexp(dl_old * inv_su, 0.0)
            reg_new = su * np.logaddexp(dl_new * inv_su, 0.0)
            if float(dl_old.max()) > 5.0:
                o_old = np.maximum(dl_old - 5.0, 0.0)
                o_new = np.maximum(dl_new - 5.0, 0.0)
                reg_old = reg_old + 0.4 * (o_old * o_old)
                reg_new = reg_new + 0.4 * (o_new * o_new)
            delta_reg = np.maximum(reg_old - reg_new, 0.0)
            b = float(self.L2_MORN_BLEND)
            u_w = 1.0 / max(1, self.n_zones)
            wz_u = (1.0 - b) * u_w + b * (en_g[unarr] / max(1.0, cur_occ))
            sw_u = float(self.phys_kappa) * (0.12 / max(self._electric_weight(), 1e-12)) * wz_u
            res["objective"] = res["objective"] - (delta_reg @ sw_u)
            self._c1_morn_sb += 1
        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(c1_sup=int(self._c1_sup_steps), c1_msb=int(self._c1_morn_sb))
        return d


class V16C1aFirstLawPrestartROINoMemPolicy(V16C1PrestartROIMixin, V16C0PureG1L2BaseNoMemPolicy):
    """Pillar C1a: First-Law Bellman winter prestart gate (`ROI=1.00`, `d06_p70<=1.40 K`)."""

    name = "N1a_nm"
    C1_PRE_ROI_THRESH: float = 1.00
    C1_D06_P70_MAX_K: float = 1.40
    C1_MORN_UNARR_SB: bool = False


class V16C1bMixin(V16C1PrestartROIMixin):
    """Pillar C1b mixin: Stronger prestart gate (`ROI=1.65`, `d06_p70<=2.00 K`) + morning unarrived setback."""

    C1_PRE_ROI_THRESH: float = 1.65
    C1_D06_P70_MAX_K: float = 2.00
    C1_MORN_UNARR_SB: bool = True


class V16C1bFirstLawPrestartROIStrongNoMemPolicy(V16C1bMixin, V16C0PureG1L2BaseNoMemPolicy):
    """Pillar C1b standalone on top of C0."""

    name = "N1b_nm"


class V16C1cMixin(V16C1PrestartROIMixin):
    """Pillar C1c mixin: Deep prestart gate (`ROI=2.35`, Tue-Fri `<=2.25h`, Mon `<=3.50h`) + morning setback."""

    C1_PRE_ROI_THRESH: float = 2.35
    C1_D06_P70_MAX_K: float = 2.60
    C1_MAX_PRE_H_NORM: float = 2.25
    C1_MAX_PRE_H_DEEP: float = 3.50
    C1_MORN_UNARR_SB: bool = True


class V16C1cFirstLawPrestartROIDeepNoMemPolicy(V16C1cMixin, V16C0PureG1L2BaseNoMemPolicy):
    """Pillar C1c standalone on top of C0."""

    name = "N1c_nm"


# ==========================================================================
# Pillar C2 (`N2_nm`): Sunk-Fan Occupied Morning Cooling Continuation + Hot-OA + EOD
# ==========================================================================
class V16C2SunkFanMornCoolMixin:
    """Opposite-sign-of-`T5` occupied morning (`06:15-11:55`) sunk-fan cooling continuation + hot-OA + EOD."""

    def reset(self):
        super().reset()
        self._c2_mc: int = 0
        self._c2_ho: int = 0
        self._c2_eod: int = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if mode and (not self._standby_all_off) and self.step_count >= 36 and (sum(self._f4_reheat_q) == 0):
            hr = float(self.step_meta.get("hour", 12.0))
            out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
            hi0 = float(self.comfort_band[1])
            if (
                (float(self.end_hour) - 1.15 <= hr < float(self.end_hour) - 0.05)
                and math.isfinite(out_now)
                and (out_now >= 295.0)
            ):
                u_z = self.prefit_err + 1.5 * self.prefit_std
                qual = (
                    np.isfinite(u_z)
                    & (u_z < 0.025)
                    & (~self._v9_latched_mask)
                    & (high < hi0 - 0.045)
                    & (high > hi0 - 0.25)
                )
                if np.any(qual):
                    high = np.where(qual, np.maximum(high, hi0 - 0.045), high)
                    low, high = self._ordered_band(low, high)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
                    self._c2_eod += 1
        return low, high, mode

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) or self._standby_all_off:
            return res

        out_f = float(outside)
        if not math.isfinite(out_f):
            return res
        if float(np.max(res["reheat"])) > 1.0:
            return res

        hr = float(self._cur_hour)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        t = temperature[group]
        t_free = t + free[group]
        inside = float(np.average(t, weights=self.zone_area[group]))

        # 2A. Sunk-Fan (P <= 220 Pa) Occupied Morning (06:15-11:55) Cooling Continuation Credit
        if (
            (not getattr(self, "_b0_last_had_tou", False))
            and (float(self.start_hour) + 0.25 <= hr < 12.0)
            and (out_f >= hi0 - 1.2)
            and (sum(self._f4_reheat_q) == 0)
            and bool(np.any(res["mixed"] - res["supply"] > 0.25))
        ):
            t_peak = self._peak_outside_est(out_f)
            s_min = float(self.parameters["standby_minimum"])
            act_cool = (~self._v9_latched_mask[group]) & (free[group] > 0.004) & (low[group] > s_min + 1.0)
            low_p = res["pressure"] <= 220.0
            if t_peak >= 299.5 and np.any(act_cool) and np.any(low_p) and bool(np.all(t_free >= lo0 + 0.60)):
                c_now = self._elec_weight_at(int(hr))
                c_fut = self._elec_weight_at(14)
                phi_ratio = min(
                    1.30,
                    (1.0 + 0.30 * max(t_peak - 297.0, 0.0) / 12.0)
                    / (1.0 + 0.30 * max(out_f - 295.5, 0.0) / 12.0),
                )
                eta_m = 0.88 * (c_fut / max(c_now, 1e-12)) * phi_ratio
                t_fl = 294.65
                csk = np.where(
                    act_cool[None, :],
                    np.maximum(np.maximum(t_free[None, :], t_fl) - np.maximum(res["predicted"], t_fl), 0.0),
                    0.0,
                )
                v_m = (eta_m / 3.5) * (1000.0 / np.maximum(self.theta[group, 5], 1e-6))
                cred = np.where(low_p, np.minimum(csk @ v_m, 0.72 * res["power"]), 0.0)
                if float(cred.max()) > 1.0:
                    res["objective"] = res["objective"] - cred
                    self._c2_mc += 1

        # 2B. Occupied Hot-OA Injection Penalty
        if out_f > inside + 0.8:
            warm_z = (~self._v9_latched_mask[group]) & (t_free > 295.60)
            if np.any(warm_z):
                t_ref = np.maximum(t, 295.60)[None, :]
                hot_inj = np.where(
                    warm_z[None, :],
                    res["conductance"] * np.maximum(res["supply"][:, None] - t_ref, 0.0),
                    0.0,
                ).sum(axis=1)
                if float(hot_inj.max()) > 5.0:
                    res["objective"] = res["objective"] + (0.75 / 3.5) * hot_inj
                    self._c2_ho += 1

        return res

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d.update(c2_mc=int(self._c2_mc), c2_ho=int(self._c2_ho), c2_eod=int(self._c2_eod))
        return d


class V16C2SunkFanMornCoolContNoMemPolicy(V16C2SunkFanMornCoolMixin, V16C0PureG1L2BaseNoMemPolicy):
    """Pillar C2 standalone on top of C0."""

    name = "N2_nm"


# ==========================================================================
# Pillar C3 (`N3_nm`): Universal All-Building First-Law EV-Calibrated `BayesAHU`
# ==========================================================================
class V16C3UnivBayesAhuMixin:
    """Unlocks EV-calibrated afternoon `BayesAHU` shutoff across all non-LD buildings using neural `tp_off`."""

    def reset(self):
        super().reset()
        self._c3_ba: int = 0

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        low, high = super()._apply_afternoon_hmm_band(low, high, mode)
        if not (
            (not self._v9_large_dense)
            and self.V9_ENABLE_PDE_HMM
            and mode
            and (not self._standby_all_off)
            and (self.current_air is not None)
        ):
            return low, high

        hr = float(self.step_meta["hour"]) if getattr(self, "step_meta", None) else 12.0
        cur_occ = max(0, int(round(float(self.step_meta["occ_total"]))))
        w = max(1, self.v9_hmm.w_slots)
        if not (13.15 <= hr < float(self.end_hour) - 0.08 and 0 < cur_occ < w * self.n_zones):
            return low, high

        pv = self._v9_p_vac_now
        en = self._v9_exp_n_now
        cur_t = np.asarray(self.current_air, dtype=np.float64)
        d_off = (
            self.off_prediction[:, 0]
            if getattr(self, "off_prediction", None) is not None
            else np.zeros(self.n_zones, dtype=np.float64)
        )
        tp_all = cur_t + d_off
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        out_now = float(self.weather_history[-1]) if getattr(self, "weather_history", None) else 290.0
        n_ahu = max(1, int(self.num_ahus))
        elec_per_w = 0.40 / (80_000.0 * n_ahu)
        gas_per_w = 0.40 / (205_000.0 * n_ahu)
        max_fl = self._v9_ap_q[-1]["max_flow"] if self._v9_ap_q else None
        p_ratio_min = math.sqrt(200.0 / float(self.DESIGN_PRESSURE))
        oa_frac = 1.0 - float(self.MAX_RECIRCULATION)
        roi_use = 0.52 if (float(self.end_hour) - hr) <= 1.5 else 0.38

        for ai, grp in enumerate(self.groups):
            if grp.size < 4 or bool(self._v9_ahu_off[ai]):
                continue
            prod_g = float(np.prod(pv[grp]))
            en_g = float(np.sum(en[grp]))
            if prod_g < 0.72 or en_g > 0.35:
                continue
            unconf = grp[pv[grp] < 0.990]
            max_unc = 2 if grp.size >= 8 else 1
            if unconf.size > max_unc:
                continue
            if unconf.size == 0:
                self._v9_ahu_off[ai] = True
                self._v9_vac_a_steps += 1
                self._c3_ba += 1
                continue
            tu = tp_all[unconf]
            dev_u = np.maximum(np.maximum(lo0 - tu, tu - hi0), 0.0)
            if float(np.max(dev_u)) >= (1.85 if prod_g >= 0.86 else 1.15):
                continue
            f_idle = (
                float(np.sum(max_fl[grp])) * float(self.MIN_DAMPER) * p_ratio_min
                if max_fl is not None
                else 0.12 * float(grp.size) * p_ratio_min
            )
            f_idle = min(f_idle, float(self.MAX_AHU_FLOW_M3S))
            t_ret = float(np.mean(cur_t[grp]))
            p_fan_w = f_idle * 200.0 / 0.60
            q_oa_w = f_idle * oa_frac * 1207.2 * abs(t_ret - out_now)
            if out_now < lo0 - 0.5:
                perm_loss = p_fan_w * elec_per_w + (q_oa_w / 0.85) * gas_per_w
            elif out_now > hi0 + 0.5:
                perm_loss = (p_fan_w + q_oa_w / 3.5) * elec_per_w
            else:
                perm_loss = p_fan_w * elec_per_w
            c_exp = float(np.sum(0.12 * (en[unconf] / float(cur_occ)) * (dev_u + 0.10)))
            if c_exp <= roi_use * perm_loss:
                self._v9_ahu_off[ai] = True
                self._v9_vac_a_steps += 1
                self._c3_ba += 1
        return low, high

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["c3_ba"] = int(self._c3_ba)
        return d


class V16C3UniversalBayesAhuNoMemPolicy(V16C3UnivBayesAhuMixin, V16C0PureG1L2BaseNoMemPolicy):
    """Pillar C3 standalone on top of C0."""

    name = "N3_nm"


# ==========================================================================
# Full Orthogonal Synthesis (`N123_nm`): C1b + C2 + C3 on C0
# ==========================================================================
class V16C123SynthNoMemPolicy(
    V16C3UnivBayesAhuMixin,
    V16C2SunkFanMornCoolMixin,
    V16C1bMixin,
    V16C0PureG1L2BaseNoMemPolicy,
):
    """Orthogonal composition of C1b (winter prestart+prio) + C2 (morning cool) + C3 (all-building BayesAHU)."""

    name = "N123_nm"
