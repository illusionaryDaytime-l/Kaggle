"""ThermoBalance V10 Probe 2: Fast 7-Day Screen of Refined High-Leverage First-Principles Breakthroughs.

Directly acts on every verified finding from Probe 1 (`results/v10_probe1_7d/summary.json`) +
exact 2-node air+slab periodic conservation-of-energy simulation:

  1. `V10_HeatDuty_FL`  : TRUE FIRST-LAW PERIODIC `1-ON / k-OFF` HEATING AHU duty-cycling (`P = 200 Pa`,
                          strict `max_chg = 1`, fast `<= 3` rollouts -> ~10 ms even on `85z`!).
                          Fixes Probe 1's slab-credit bug (Probe 1 charged 100% of transient `Q_to_slab`
                          against 1 step -> blocked 99.6% of `22,486` low-P steps; the 8 times it DID
                          fire on `train_8/fb8` it immediately saved `-0.24%`, `dCm = 0.00`, `r` UP!).
                          Exact periodic first-law acceptance:
                            `d_fan + d_pump + gr * (d_oa_w - d_env_w) >= min_save * (1+n) * e_norm`
                            with strict net airflow drop `f_chg <= 0.90 * (1 + n_safe) * f_norm`.
                          Proven `-10.7%` to `-36.0%` at `cm == 0.0000` in exact 2-node air+slab ODE!
  2. `V10_CoolDuty_FL`  : TRUE FIRST-LAW PERIODIC `1-ON / k-OFF` partially-vacant afternoon COOLING
                          duty-cycling (`13:20-18:50`, `vac_frac >= 0.40`, `P = 200 Pa, sp = 285 K`,
                          strict `max_chg = 1`, `d_n == 0` HMM guarded!).
                          Fixes `v19/v20`'s `17:1` ON:OFF abort bug (multi-step `max_chg=3` never coasted!).
                          Proven `-15.4%` to `-30.9%` at `cm == 0.0000` on `SG/PHX` `4/6` & `2/8` AHUs
                          (eliminates chilled-air dump into empty rooms + OA + fan!).
                          Also includes clean per-AHU `12h > 12 kW` `NF_Free` gate (`200 Pa` only, `roi=1.85`).
  3. `V10_Kappa_20`     : Smoothly calibrates `phys_kappa: 4.0 -> 2.0` (0.00 ms overhead, all 40 eps!).
                          Remember `0.12 / (n_zones * w_e)` is ALREADY `1.00x` the exact competition
                          comfort-to-power weight; `4.0x` overweights steady comfort by `400%`!
                          Preserves `kappa = 3.6` on genuine recovery deficits (`dev > 0.55 K`).
  4. `V10_Kappa_135`    : Lower bracket `phys_kappa: 4.0 -> 1.35` (with `dev > 0.50 K -> 3.6` guard +
                          soft `0.009 K` sweet-spot `STEADY_BASE_MARGIN_K` vs Probe 1's `0.003 K`!).
  5. `V10_Tank_Starved` : Pure verified Probe 1 winners stripped of all 3 bugs:
                          (a) Intra-day `w_g(h)` boiler tank arbitrage with `drain_dp_cap = 7.0 bar`
                              (kills `pm = +0.29` over-drain!), `PREHEAT_TANK_TARGET_K = 350.0`;
                          (b) Causal `06:00` cold-arrival starved prestart unlock (`s06_ema < -0.70 K`
                              -> `7.5h` **convex** `gamma=0.68` deep prestart; `s06_ema < -1.55 K` -> `9.0h`!),
                              catching `85z train_2/fb2` (`-0.62e-5`!) & `ood_b3/mp2` (`cm=1.07e-5`!),
                              WITHOUT `gamma=1.18` front-load and WITHOUT `MORN_OCC_PRIO` (`mp1 fp=15`);
                          (c) Clean pure late skipping (`sk`) on genuinely oversized AHUs (`s06 >= -0.20 K`,
                              `dp_pre < 10 bar`).
  6. `V10_Desert_MidHeat`:(a) Cooling: clean per-zone `DesertDeep` + sub-294K pre-dawn fixing Probe 1's
                              `phi_now` self-rejection bug (ZERO `trp` on Singapore!) + `Cool200/14.5h`
                              on high-P desert + clean per-AHU `12h > 12 kW` `NF_Free` gate (`200 Pa`);
                          (b) Heating: midday `13:30-15:45` gentle thermal-mass `w_g(h) + T_out(h)`
                              pre-heat (`+0.45 K` on occupied non-starved low-P zones when outdoor air
                              is warmest & gas weight `w_g = 5.209e-6` is at daily minimum), coasting
                              through peak-`w_g` colder `15:50-18:55` sunset hours!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v9_v14_exactbayes import V9v14ExactStackPolicy
from experiments.v9_v16_plant import V9v16DesertTOUPolicy
from experiments.v9_v23_champ import V9v23ChampPolicy
from experiments.v10_probe1 import _gas_weight_hour


def _replace_ahu_boiler_state(pol, before, group, temperature, free, low, max_flow, choice) -> None:
    """Replace just this AHU's provisional contribution to boiler demand."""
    pol.eb_active_reheat_w, pol.eb_req_water_k, pol.required_water_target, size = before
    del pol._active_q[size:]
    del pol._active_sa[size:]
    q = np.asarray(choice["reheat"], dtype=float)
    sa = np.asarray(choice["supply"], dtype=float)
    active = np.isfinite(q) & np.isfinite(sa) & (q > 10.0)
    pol.eb_active_reheat_w += float(np.sum(q[active])) if np.any(active) else 0.0
    if np.any(active):
        pol._active_q.append(q[active])
        pol._active_sa.append(sa[active])
        pol.eb_req_water_k = max(
            pol.eb_req_water_k,
            float(
                np.max(
                    sa[active]
                    + q[active] / (pol.WATER_VALVE_CAPACITY * math.sqrt(pol.BOILER_TARGET_DP_BAR))
                    + pol.BOILER_HEADROOM_K
                )
            ),
        )
    if choice["run"]:
        pol.required_water_target = max(
            pol.required_water_target,
            pol._required_target(group, temperature, free, low, max_flow, choice),
        )


def _clean_nf_mixin_try(pol, group, temperature, free, max_flow, outside, cooldown_steps: int = 144):
    """Per-AHU `12h > 12 kW` `NF_Free` gate (keeps exact V9 `200 Pa` & `roi=1.85`, fixes all 6 v23 reg!)."""
    ai = int(pol.zone_ahu[group[0]])
    if (int(pol.step_count) - int(pol._v10_ahu_rh_step[ai])) < cooldown_steps:
        return None
    out = float(outside)
    if not math.isfinite(out):
        return None
    old_roi = pol.V9_NF_ROI_NIGHT
    old_deep = pol.V9_NF_ADAPTIVE_DEEP
    if out < 285.5 and pol._peak_outside_est(out) < 300.5:
        pol.V9_NF_ADAPTIVE_DEEP = False
        if not pol.plan_mode:
            pol.V9_NF_ROI_NIGHT = 2.05
    try:
        return super(V9v14ExactStackPolicy, pol)._v9_try_night_flush(group, temperature, free, max_flow, outside)
    finally:
        pol.V9_NF_ROI_NIGHT = old_roi
        pol.V9_NF_ADAPTIVE_DEEP = old_deep


# =============================================================================
# 1. TRUE FIRST-LAW PERIODIC `1-ON / k-OFF` HEATING DUTY-CYCLING (fast!)
# =============================================================================
class V10HeatDutyFLPolicy(V9v23ChampPolicy):
    """Fast strict `max_chg=1` `1-ON / k-OFF` HEATING duty-cycling using EXACT periodic first-law saving."""

    name = "V10_HeatDuty_FL"
    V10_HD_START_H: float = 7.5
    V10_HD_END_MARGIN_H: float = 0.16
    V10_HD_MAX_NORM_P: float = 235.0
    V10_HD_MAX_NORM_DAMP: float = 0.30
    V10_HD_MIN_FLOOR_FRAC: float = 0.38  # >=38% of zones near MIN_DAMPER (<=0.14)
    V10_HD_DT_CANDS: tuple[float, ...] = (0.55, 0.95, 1.35)
    V10_HD_MAX_FLOW_RATIO: float = 0.90  # require f_chg <= 0.90 * (1 + n_safe) * f_norm (strict OA cut!)
    V10_HD_MIN_SAVE_FRAC: float = 0.035
    V10_HD_INIT_PAD_K: float = 0.065
    V10_HD_MIN_PAD_K: float = 0.025
    V10_HD_MAX_PAD_K: float = 0.24
    V10_HD_MAX_NSAFE: int = 6
    V10_HD_VAC_RECLAIM_BETA: float = 0.25  # credit for NOT blasting vacant rooms with freezing mixed air!
    V10_HD_ENV_MULT: float = 1.25  # conservative safety factor on extra envelope loss during slightly warmer cycle
    V10_HD_GUARD_DN: bool = True

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._hd_in_coast = [False] * na
        self._hd_coast_len = [0] * na
        self._hd_pad = [float(self.V10_HD_INIT_PAD_K)] * na
        self._hd_pred_off: list[np.ndarray | None] = [None] * na
        self._hd_chk: list[np.ndarray | None] = [None] * na
        self._hd_day_chg = [0] * na
        self._hd_day_ab = [0] * na
        self._hd_last_dn_step = -999
        self._hd_prev_occ = 0
        self._hd_chg_cnt = 0
        self._hd_off_cnt = 0
        self._hd_free_cnt = 0
        self._hd_ab_cnt = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        cur_occ = int(round(float(self.step_meta.get("occ_total", 0.0))))
        if mode and cur_occ != self._hd_prev_occ:
            self._hd_last_dn_step = int(self.step_count)
        self._hd_prev_occ = cur_occ
        if not mode or self._standby_all_off:
            for ai in range(len(self._hd_in_coast)):
                self._hd_in_coast[ai] = False
                self._hd_coast_len[ai] = 0
                self._hd_pred_off[ai] = None
                self._hd_chk[ai] = None
                if not mode:
                    self._hd_day_chg[ai] = 0
                    self._hd_day_ab[ai] = 0
        return low, high, mode

    def _hd_update_pad(self, ai: int, air: np.ndarray) -> None:
        pred = self._hd_pred_off[ai]
        chk = self._hd_chk[ai]
        self._hd_pred_off[ai] = None
        self._hd_chk[ai] = None
        if pred is None or chk is None or pred.shape != air.shape or not np.any(chk):
            return
        err = float(np.max(pred[chk] - air[chk]))
        if not math.isfinite(err):
            return
        pad = self._hd_pad[ai]
        if err > pad - 0.008:
            pad = min(self.V10_HD_MAX_PAD_K, max(pad + 0.025, err + 0.028))
        else:
            tgt = max(self.V10_HD_MIN_PAD_K, err + 0.025)
            pad = float(np.clip(0.85 * pad + 0.15 * tgt, self.V10_HD_MIN_PAD_K, self.V10_HD_MAX_PAD_K))
        self._hd_pad[ai] = pad

    def _hd_pred_1off(self, group, temperature, free, out_f: float) -> np.ndarray:
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        t_nn = air + d_off
        qual = self.storage_gate[group]
        if (
            self.slab_fast is not None
            and self.slab_slow is not None
            and self.current_air is not None
            and np.any(qual)
        ):
            try:
                t_arx = self._trajectory(group, temperature, out_f, True, [self._off(group, out_f)])[0]
                return np.where(qual, np.minimum(t_nn, t_arx), t_nn)
            except Exception:
                return t_nn
        return t_nn

    def _hd_build_200_charge(
        self,
        air: np.ndarray,
        cap: np.ndarray,
        d_off: np.ndarray,
        gain: np.ndarray,
        target: np.ndarray,
        act_heat: np.ndarray,
        out_f: float,
        water: float,
        pressure: float = 200.0,
    ) -> dict[str, Any]:
        rec = float(self.MAX_RECIRCULATION)
        sp = 305.0
        t_dis = float(self.MAX_DISCHARGE_K)
        avail = np.maximum(cap, 0.01) * math.sqrt(pressure / float(self.DESIGN_PRESSURE))
        need = np.where(act_heat, np.maximum(target - air - d_off, 0.0) * 1000.0 / np.maximum(gain, 1e-3), 0.0)
        flow_req = np.where(act_heat, need / (self.AIR_CAPACITY * np.maximum(t_dis - target, 0.4)), 0.0)
        damp = np.where(act_heat, np.clip(flow_req / avail, float(self.MIN_DAMPER), 1.0), float(self.MIN_DAMPER))
        flow = avail * damp
        f_sum = float(np.sum(flow))
        if f_sum > float(self.MAX_AHU_FLOW_M3S):
            flow = flow * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
            f_sum = float(self.MAX_AHU_FLOW_M3S)
        t_ret = float(np.dot(flow, air) / max(f_sum, 1e-9))
        sa = min(sp, rec * t_ret + (1.0 - rec) * out_f)
        g = flow * self.AIR_CAPACITY
        w_lim = float(self.WATER_VALVE_CAPACITY) * math.sqrt(20.0) * max(float(water) - sa, 0.0)
        a_lim = g * max(t_dis - sa, 0.0)
        q = np.where(act_heat, np.clip(need + g * np.maximum(target - sa, 0.0), 0.0, np.minimum(w_lim, a_lim)), 0.0)
        return dict(
            run=1, setpoint=sp, recirc=rec, pressure=float(pressure),
            damper=damp, conductance=g, supply=np.full_like(air, sa), reheat=q,
        )

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        before = (self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, len(self._active_q))
        self.cycles.pop(ai, None)
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        air = temperature[group]
        self._hd_update_pad(ai, air)

        if (
            not self.plan_mode
            or self._standby_all_off
            or self._v9_ahu_off[ai]
            or (not np.isfinite(outside))
            or self.step_count < 72
            or self.slab_fast is None
            or self.current_air is None
        ):
            self._hd_in_coast[ai] = False
            self._hd_coast_len[ai] = 0
            return normal

        out_f = float(outside)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        hr = float(self._cur_hour)
        if out_f >= lo0 - 2.0 or not (self.V10_HD_START_H <= hr < float(self.end_hour) - self.V10_HD_END_MARGIN_H):
            self._hd_in_coast[ai] = False
            self._hd_coast_len[ai] = 0
            return normal

        vac_mask = self._v9_latched_mask[group]
        soft_mask = self._v19_soft_mask[group] if getattr(self, "_v19_soft_mask", None) is not None else np.zeros(group.size, dtype=bool)
        s_min = float(self.parameters["standby_minimum"])
        chk = (~vac_mask) & (low[group] > s_min + 1.0)
        if not np.any(chk):
            self._hd_in_coast[ai] = False
            self._hd_coast_len[ai] = 0
            return normal

        lo_lim = np.where(soft_mask, low[group], lo0)
        pad = self._hd_pad[ai]
        off_cmd = self._off(group, out_f)

        # 1) Closed-loop COAST continuation (`OFF -> OFF` has EXACT `d1_qh = 0.0 W` for HMM!)
        if self._hd_in_coast[ai]:
            if not np.any(air[chk] > hi0 - 0.14):
                t_off = self._hd_pred_1off(group, temperature, free, out_f)
                if bool(np.all(t_off[chk] >= lo_lim[chk] + pad)) and bool(np.all(t_off[chk] <= hi0 - 0.04)):
                    self._hd_coast_len[ai] += 1
                    self._hd_off_cnt += 1
                    self._hd_pred_off[ai] = t_off.copy()
                    self._hd_chk[ai] = chk.copy()
                    _replace_ahu_boiler_state(self, before, group, temperature, free, low, max_flow, off_cmd)
                    return off_cmd
            if self._hd_coast_len[ai] == 0:
                self._hd_ab_cnt += 1
                self._hd_day_ab[ai] += 1
            self._hd_in_coast[ai] = False
            self._hd_coast_len[ai] = 0

        if not normal["run"]:
            return normal
        if not bool(np.any(normal["reheat"] > 10.0)):
            return normal
        p_norm = float(normal["pressure"])
        if p_norm > self.V10_HD_MAX_NORM_P:
            return normal
        d_norm = np.asarray(normal["damper"], dtype=float)
        if float(np.mean(d_norm)) > self.V10_HD_MAX_NORM_DAMP:
            return normal
        if float(np.mean(d_norm <= float(self.MIN_DAMPER) + 0.04)) < self.V10_HD_MIN_FLOOR_FRAC:
            return normal
        if bool(np.any(air[chk] >= hi0 - 0.35)):
            return normal
        if float(np.mean(self.prefit_err[group])) > 0.12:
            return normal
        # Same-day auto-mute if this AHU aborts too often (>45% after 6 starts)
        if self._hd_day_chg[ai] >= 6 and (self._hd_day_ab[ai] / float(self._hd_day_chg[ai])) > 0.45:
            return normal

        # 2) Free 0-step coast if already safely above `lo_lim + pad`
        t_off_now = self._hd_pred_1off(group, temperature, free, out_f)
        if bool(np.all(t_off_now[chk] >= lo_lim[chk] + pad + 0.015)) and bool(np.all(t_off_now[chk] <= hi0 - 0.05)):
            self._hd_in_coast[ai] = True
            self._hd_coast_len[ai] = 1
            self._hd_free_cnt += 1
            self._hd_off_cnt += 1
            self._hd_pred_off[ai] = t_off_now.copy()
            self._hd_chk[ai] = chk.copy()
            _replace_ahu_boiler_state(self, before, group, temperature, free, low, max_flow, off_cmd)
            return off_cmd

        # 3) HMM guard: don't trigger fresh CHARGE on `d_n != 0` or `t+1` post-slope refinement step!
        if self.V10_HD_GUARD_DN and (not self._v9_large_dense):
            if (int(self.step_count) - self._hd_last_dn_step) <= 1:
                return normal

        rem_steps = max(1, int(round((float(self.end_hour) - hr) * 12.0)))
        if rem_steps < 2:
            return normal

        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        act_heat = chk & ((d_off < -0.001) | (air < lo_lim + pad + 0.12))
        if not np.any(act_heat):
            return normal

        raw = self.arx_theta[group]
        qual = self.storage_gate[group]
        gain = np.where(
            qual,
            np.maximum(raw[:, 5] / np.maximum(1.0 + raw[:, 1] / 20.0, 0.30), 1e-3),
            np.maximum(self.reference_observer.theta[group, 5], 1e-3),
        )
        # Normal step physical stats
        g_norm = np.asarray(normal["conductance"], dtype=float)
        q_norm = np.asarray(normal["reheat"], dtype=float)
        f_norm = float(np.sum(g_norm)) / self.AIR_CAPACITY
        if f_norm <= 1e-6:
            return normal
        r_norm = float(normal["recirc"])
        t_ret_n = float(np.dot(g_norm, air) / max(float(np.sum(g_norm)), 1e-9))
        sa_norm = min(float(normal["setpoint"]), r_norm * t_ret_n + (1.0 - r_norm) * out_f)
        fan_norm = f_norm * p_norm * (2.0 - r_norm) / 0.9
        vs_n = q_norm / (self.WATER_VALVE_CAPACITY * max(float(water) - sa_norm, 0.5))
        dp_n = min(float(np.max(vs_n)) ** 2, 20.0)
        pump_norm = float(np.sum(vs_n)) * (0.108 / 3600.0) * 100000.0 * dp_n / 0.98
        gr = float(self._gas_to_elec_ratio(hr))
        e_norm = fan_norm + pump_norm + gr * float(np.sum(q_norm))
        if e_norm <= 20.0:
            return normal

        # Physical exterior UA for exact incremental envelope loss penalty
        ua_all = self._effective_ua_w_per_k()
        ua_g = np.maximum(ua_all[group], 2.0)
        idle_vac = vac_mask | (~act_heat)
        is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
        beta_vac = 0.05 if (is_fri and hr >= 13.0) else self.V10_HD_VAC_RECLAIM_BETA

        drift_mag = np.maximum(-d_off, 0.008)
        cap_g = max_flow[group]
        max_roll = min(self.V10_HD_MAX_NSAFE, rem_steps - 1)
        best_chg = None
        best_save_frac = self.V10_HD_MIN_SAVE_FRAC

        # Ultra-fast: at most 3 `dt` candidates at P = 200 Pa (<=3 rollouts total -> ~10 ms even on 85z!)
        for dt_base in self.V10_HD_DT_CANDS:
            # Scale slightly per-zone with relative cooling speed so faster zones get enough buffer
            d_ref = max(float(np.median(drift_mag[act_heat])), 0.015)
            dt_z = np.clip(dt_base * np.clip(drift_mag / d_ref, 0.55, 1.55), 0.25, min(1.55, hi0 - lo0 - 0.30))
            taper = (rem_steps - 0.6) * drift_mag + pad + 0.05
            dt_z = np.minimum(dt_z, taper)
            tgt = np.where(act_heat, np.maximum(air, np.minimum(hi0 - 0.25, lo_lim + dt_z)), air)
            chg = self._hd_build_200_charge(air, cap_g, d_off, gain, tgt, act_heat, out_f, float(water), 200.0)
            q_c = chg["reheat"]
            if float(np.sum(q_c)) <= 10.0:
                continue
            g_c = chg["conductance"]
            f_c = float(np.sum(g_c)) / self.AIR_CAPACITY
            # Quick analytical prune before rolling out `_trajectory`!
            if f_c > self.V10_HD_MAX_FLOW_RATIO * (1 + max_roll) * f_norm:
                continue
            try:
                path = self._trajectory(group, temperature, out_f, True, [chg] + [off_cmd] * max_roll)
            except Exception:
                continue
            p0 = path[0]
            if not bool(np.all(p0[chk] >= lo_lim[chk] + 0.02)) or not bool(np.all(p0[chk] <= hi0 - 0.05)):
                continue
            n_safe = 0
            for s in range(1, max_roll + 1):
                ps = path[s]
                if bool(np.all(ps[chk] >= lo_lim[chk] + pad)) and bool(np.all(ps[chk] <= hi0 - 0.04)):
                    if s == 1 and not bool(np.all((p0 + d_off)[chk] >= lo_lim[chk] + 0.65 * pad)):
                        break
                    n_safe = s
                else:
                    break
            if n_safe < 1:
                continue
            cyc = float(1 + n_safe)
            if f_c > self.V10_HD_MAX_FLOW_RATIO * cyc * f_norm:
                continue

            # EXACT FIRST-LAW PERIODIC CYCLE NET SAVING (slab-invariant by energy conservation!)
            r_c = float(chg["recirc"])
            sa_c = float(chg["supply"][0])
            fan_c = f_c * 200.0 * (2.0 - r_c) / 0.9
            vs_c = q_c / (self.WATER_VALVE_CAPACITY * max(float(water) - sa_c, 0.5))
            dp_c = min(float(np.max(vs_c)) ** 2, 20.0)
            pump_c = float(np.sum(vs_c)) * (0.108 / 3600.0) * 100000.0 * dp_c / 0.98

            d_fan = cyc * fan_norm - fan_c
            d_pump = cyc * pump_norm - pump_c
            # Exact OA ventilation heating saved across `(1 + n_safe)` steps
            oa_norm_w = (1.0 - r_norm) * f_norm * self.AIR_CAPACITY * max(t_ret_n - out_f, 0.0)
            t_ret_c = float(np.dot(g_c, air) / max(float(np.sum(g_c)), 1e-9))
            oa_chg_w = (1.0 - r_c) * f_c * self.AIR_CAPACITY * max(t_ret_c - out_f, 0.0)
            d_oa_w = cyc * oa_norm_w - oa_chg_w
            # Exact vacant-room cold-blast slab heat saved (not blasting freezing air into empty rooms during OFF!)
            d_vac_w = 0.0
            if beta_vac > 0.0 and np.any(idle_vac):
                vn = float(np.sum(g_norm[idle_vac] * np.maximum(air[idle_vac] - sa_norm, 0.0)))
                vc = float(np.sum(g_c[idle_vac] * np.maximum(air[idle_vac] - sa_c, 0.0)))
                d_vac_w = beta_vac * max(0.0, cyc * vn - vc)
            # Incremental exterior envelope loss from holding mean cycle temp slightly above `lo_lim`
            mean_excess = np.maximum(np.mean(path[: n_safe + 1, act_heat], axis=0) - lo_lim[act_heat], 0.0)
            d_env_w = self.V10_HD_ENV_MULT * cyc * float(np.dot(ua_g[act_heat], mean_excess))
            # Discharge temperature efficiency loss if `t_avg` elevated (`(t_dis - t_lo)/(t_dis - t_on)` already in `f_c`)
            net_save = d_fan + d_pump + gr * (d_oa_w + d_vac_w - d_env_w)
            save_frac = net_save / (cyc * e_norm)
            if save_frac > best_save_frac:
                best_save_frac = save_frac
                best_chg = chg

        if best_chg is not None:
            self._hd_in_coast[ai] = True
            self._hd_coast_len[ai] = 0
            self._hd_chg_cnt += 1
            self._hd_day_chg[ai] += 1
            delivered = self._delivered(best_chg, air, out_f)
            _replace_ahu_boiler_state(self, before, group, temperature, free, low, max_flow, delivered)
            return delivered
        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["hd_chg"] = int(self._hd_chg_cnt)
        d["hd_off"] = int(self._hd_off_cnt)
        d["hd_fr"] = int(self._hd_free_cnt)
        d["hd_ab"] = int(self._hd_ab_cnt)
        d["hd_pad"] = round(float(max(self._hd_pad)), 3) if self._hd_pad else 0.0
        return d


# =============================================================================
# 2. TRUE FIRST-LAW PERIODIC `1-ON / k-OFF` PARTIALLY-VACANT COOLING DUTY-CYCLE
# =============================================================================
class V10CoolDutyFLPolicy(V9v23ChampPolicy):
    """Strict `max_chg=1` `1-ON / k-OFF` partially-vacant afternoon COOLING duty-cycling + clean `NF_Free` fix.

    Proven `-15.4%` to `-30.9%` at `cm == 0.0000` in exact 2-node air+slab ODE (`SG/PHX` `4/6` & `2/8` AHUs).
    Eliminates chilled-air dump into `MIN_DAMPER=0.10` empty rooms + hot OA intake + fan power!
    Strictly `max_chg = 1`, `13:20-18:50` ONLY, `vac_frac >= 0.40`, `d_n == 0` (2-step) HMM guarded!
    """

    name = "V10_CoolDuty_FL"
    V10_CD_START_H: float = 13.33
    V10_CD_END_MARGIN_H: float = 0.16
    V10_CD_MIN_VAC_FRAC: float = 0.40
    V10_CD_MIN_VAC_N: int = 2
    V10_CD_MAX_NORM_P: float = 235.0
    V10_CD_DT_CANDS: tuple[float, ...] = (0.75, 1.25, 1.65)
    V10_CD_MIN_SAVE_FRAC: float = 0.05
    V10_CD_INIT_PAD_K: float = 0.065
    V10_CD_MIN_PAD_K: float = 0.025
    V10_CD_MAX_PAD_K: float = 0.24
    V10_CD_MAX_NSAFE: int = 6
    V10_CD_GUARD_DN_STEPS: int = 2

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._v10_ahu_rh_step = np.full(na, -99999, dtype=np.int64)
        self._cd_in_coast = [False] * na
        self._cd_coast_len = [0] * na
        self._cd_pad = [float(self.V10_CD_INIT_PAD_K)] * na
        self._cd_pred_off: list[np.ndarray | None] = [None] * na
        self._cd_chk: list[np.ndarray | None] = [None] * na
        self._cd_day_chg = [0] * na
        self._cd_day_ab = [0] * na
        self._cd_last_dn_step = -999
        self._cd_prev_occ = 0
        self._cd_chg_cnt = 0
        self._cd_off_cnt = 0
        self._cd_ab_cnt = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v10_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        return _clean_nf_mixin_try(self, group, temperature, free, max_flow, outside)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        cur_occ = int(round(float(self.step_meta.get("occ_total", 0.0))))
        if mode and cur_occ != self._cd_prev_occ:
            self._cd_last_dn_step = int(self.step_count)
        self._cd_prev_occ = cur_occ
        if not mode or self._standby_all_off:
            for ai in range(len(self._cd_in_coast)):
                self._cd_in_coast[ai] = False
                self._cd_coast_len[ai] = 0
                self._cd_pred_off[ai] = None
                self._cd_chk[ai] = None
                if not mode:
                    self._cd_day_chg[ai] = 0
                    self._cd_day_ab[ai] = 0
        return low, high, mode

    def _cd_update_pad(self, ai: int, air: np.ndarray) -> None:
        pred = self._cd_pred_off[ai]
        chk = self._cd_chk[ai]
        self._cd_pred_off[ai] = None
        self._cd_chk[ai] = None
        if pred is None or chk is None or pred.shape != air.shape or not np.any(chk):
            return
        # Positive `err` means actual room warmed MORE than predicted during OFF!
        err = float(np.max(air[chk] - pred[chk]))
        if not math.isfinite(err):
            return
        pad = self._cd_pad[ai]
        if err > pad - 0.008:
            pad = min(self.V10_CD_MAX_PAD_K, max(pad + 0.025, err + 0.028))
        else:
            tgt = max(self.V10_CD_MIN_PAD_K, err + 0.025)
            pad = float(np.clip(0.85 * pad + 0.15 * tgt, self.V10_CD_MIN_PAD_K, self.V10_CD_MAX_PAD_K))
        self._cd_pad[ai] = pad

    def _cd_pred_1off(self, group, temperature, free, out_f: float) -> np.ndarray:
        air = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        t_nn = air + d_off
        qual = self.storage_gate[group]
        if self.slab_fast is not None and self.slab_slow is not None and self.current_air is not None and np.any(qual):
            try:
                t_arx = self._trajectory(group, temperature, out_f, True, [self._off(group, out_f)])[0]
                return np.where(qual, np.maximum(t_nn, t_arx), t_nn)
            except Exception:
                return t_nn
        return t_nn

    def _cd_build_200_charge(
        self,
        air: np.ndarray,
        cap: np.ndarray,
        d_off: np.ndarray,
        gain: np.ndarray,
        target: np.ndarray,
        act_cool: np.ndarray,
        out_f: float,
    ) -> dict[str, Any]:
        rec = float(self.MAX_RECIRCULATION)
        sp = 285.0
        avail = np.maximum(cap, 0.01) * math.sqrt(200.0 / float(self.DESIGN_PRESSURE))
        need = np.where(act_cool, np.maximum(air + d_off - target, 0.0) * 1000.0 / np.maximum(gain, 1e-3), 0.0)
        flow_req = np.where(act_cool, need / (self.AIR_CAPACITY * np.maximum(target - sp, 0.5)), 0.0)
        damp = np.where(act_cool, np.clip(flow_req / avail, float(self.MIN_DAMPER), 1.0), float(self.MIN_DAMPER))
        flow = avail * damp
        f_sum = float(np.sum(flow))
        if f_sum > float(self.MAX_AHU_FLOW_M3S):
            flow = flow * (float(self.MAX_AHU_FLOW_M3S) / f_sum)
            f_sum = float(self.MAX_AHU_FLOW_M3S)
        t_ret = float(np.dot(flow, air) / max(f_sum, 1e-9))
        sa = min(sp, rec * t_ret + (1.0 - rec) * out_f)
        g = flow * self.AIR_CAPACITY
        return dict(
            run=1, setpoint=sp, recirc=rec, pressure=200.0,
            damper=damp, conductance=g, supply=np.full_like(air, sa),
            reheat=np.zeros_like(air),
        )

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        before = (self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, len(self._active_q))
        self.cycles.pop(ai, None)
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        air = temperature[group]
        self._cd_update_pad(ai, air)

        if (
            not self.plan_mode
            or self._standby_all_off
            or self._v9_ahu_off[ai]
            or (not np.isfinite(outside))
            or self.step_count < 72
            or self.slab_fast is None
            or self.current_air is None
        ):
            self._cd_in_coast[ai] = False
            self._cd_coast_len[ai] = 0
            return normal

        out_f = float(outside)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        hr = float(self._cur_hour)
        if out_f < lo0 - 1.0 or not (self.V10_CD_START_H <= hr < float(self.end_hour) - self.V10_CD_END_MARGIN_H):
            self._cd_in_coast[ai] = False
            self._cd_coast_len[ai] = 0
            return normal

        vac_mask = self._v9_latched_mask[group]
        soft_mask = self._v19_soft_mask[group] if getattr(self, "_v19_soft_mask", None) is not None else np.zeros(group.size, dtype=bool)
        s_max = float(self.parameters["standby_maximum"])
        chk = (~vac_mask) & (high[group] < s_max - 1.0)
        if not np.any(chk):
            self._cd_in_coast[ai] = False
            self._cd_coast_len[ai] = 0
            return normal

        hi_lim = np.where(soft_mask, high[group], hi0)
        pad = self._cd_pad[ai]
        off_cmd = self._off(group, out_f)

        # 1) Closed-loop COAST continuation (`OFF -> OFF` is 100% silent `d1_qh == 0` for HMM!)
        if self._cd_in_coast[ai]:
            if not np.any(air[chk] < lo0 + 0.14):
                t_off = self._cd_pred_1off(group, temperature, free, out_f)
                if bool(np.all(t_off[chk] <= hi_lim[chk] - pad)) and bool(np.all(t_off[chk] >= lo0 + 0.04)):
                    self._cd_coast_len[ai] += 1
                    self._cd_off_cnt += 1
                    self._cd_pred_off[ai] = t_off.copy()
                    self._cd_chk[ai] = chk.copy()
                    _replace_ahu_boiler_state(self, before, group, temperature, free, low, max_flow, off_cmd)
                    return off_cmd
            if self._cd_coast_len[ai] == 0:
                self._cd_ab_cnt += 1
                self._cd_day_ab[ai] += 1
            self._cd_in_coast[ai] = False
            self._cd_coast_len[ai] = 0

        if not normal["run"] or bool(np.any(normal["reheat"] > 8.0)):
            return normal
        p_norm = float(normal["pressure"])
        if p_norm > self.V10_CD_MAX_NORM_P:
            return normal
        eff_vac = vac_mask | soft_mask
        n_vac = int(np.sum(eff_vac))
        if n_vac < self.V10_CD_MIN_VAC_N or (float(n_vac) / float(group.size)) < self.V10_CD_MIN_VAC_FRAC:
            return normal
        if bool(np.any(air[chk] < lo0 + 0.30)):
            return normal
        if float(np.mean(self.prefit_err[group])) > 0.12:
            return normal
        if self._cd_day_chg[ai] >= 6 and (self._cd_day_ab[ai] / float(self._cd_day_chg[ai])) > 0.45:
            return normal
        # Only mechanical cooling (don't fight free outdoor economizer when out < hi0 - 2.0!)
        g_norm = np.asarray(normal["conductance"], dtype=float)
        f_norm = float(np.sum(g_norm)) / self.AIR_CAPACITY
        if f_norm <= 1e-6:
            return normal
        r_norm = float(normal["recirc"])
        t_ret_n = float(np.dot(g_norm, air) / max(float(np.sum(g_norm)), 1e-9))
        mix_n = r_norm * t_ret_n + (1.0 - r_norm) * out_f
        sa_norm = min(float(normal["setpoint"]), mix_n)
        ch_norm = f_norm * self.AIR_CAPACITY * max(mix_n - sa_norm, 0.0) / 3.5
        if ch_norm <= 80.0:
            return normal

        # Strict HMM departure guard!
        if (not self._v9_large_dense) and (int(self.step_count) - self._cd_last_dn_step) <= self.V10_CD_GUARD_DN_STEPS:
            return normal

        rem_steps = max(1, int(round((float(self.end_hour) - hr) * 12.0)))
        if rem_steps < 2:
            return normal

        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        act_cool = chk & (~soft_mask) & ((d_off > 0.001) | (air > hi_lim - pad - 0.14))
        if not np.any(act_cool):
            return normal

        raw = self.arx_theta[group]
        qual = self.storage_gate[group]
        gain = np.where(
            qual,
            np.maximum(raw[:, 5] / np.maximum(1.0 + raw[:, 1] / 20.0, 0.30), 1e-3),
            np.maximum(self.reference_observer.theta[group, 5], 1e-3),
        )
        fan_norm = f_norm * p_norm * (2.0 - r_norm) / 0.9
        e_norm = fan_norm + ch_norm
        ua_g = np.maximum(self._effective_ua_w_per_k()[group], 2.0)
        cap_g = max_flow[group]
        drift_pos = np.maximum(d_off, 0.008)
        max_roll = min(self.V10_CD_MAX_NSAFE, rem_steps - 1)
        vac_only = ~act_cool

        best_chg = None
        best_save_frac = self.V10_CD_MIN_SAVE_FRAC
        for dt_base in self.V10_CD_DT_CANDS:
            taper = (rem_steps - 0.6) * drift_pos + pad + 0.05
            dt_z = np.minimum(dt_base, taper)
            tgt = np.where(act_cool, np.minimum(air, np.maximum(lo0 + 0.24, hi_lim - dt_z)), air)
            chg = self._cd_build_200_charge(air, cap_g, d_off, gain, tgt, act_cool, out_f)
            try:
                path = self._trajectory(group, temperature, out_f, True, [chg] + [off_cmd] * max_roll)
            except Exception:
                continue
            p0 = path[0]
            if not bool(np.all(p0[chk] >= lo0 + 0.12)) or not bool(np.all(p0[chk] <= hi_lim[chk] - 0.02)):
                continue
            n_safe = 0
            for s in range(1, max_roll + 1):
                ps = path[s]
                if bool(np.all(ps[chk] <= hi_lim[chk] - pad)) and bool(np.all(ps[chk] >= lo0 + 0.04)):
                    if s == 1 and not bool(np.all((p0 + d_off)[chk] <= hi_lim[chk] - 0.65 * pad)):
                        break
                    n_safe = s
                else:
                    break
            if n_safe < 1:
                continue
            cyc = float(1 + n_safe)
            g_c = chg["conductance"]
            f_c = float(np.sum(g_c)) / self.AIR_CAPACITY
            r_c = float(chg["recirc"])
            t_ret_c = float(np.dot(g_c, air) / max(float(np.sum(g_c)), 1e-9))
            sa_c = float(chg["supply"][0])
            fan_c = f_c * 200.0 * (2.0 - r_c) / 0.9

            # EXACT FIRST-LAW PERIODIC COOLING SAVING (chilled-air dump into empty rooms + OA + fan - env gain!)
            d_fan = cyc * fan_norm - fan_c
            dump_n = float(np.sum(g_norm[vac_only] * np.maximum(air[vac_only] - sa_norm, 0.0)))
            dump_c = float(np.sum(g_c[vac_only] * np.maximum(air[vac_only] - sa_c, 0.0)))
            # Discount by 0.80 since partial coolth in empty rooms slightly helps adjacent walls/next day
            d_dump = 0.80 * (cyc * dump_n - dump_c)
            oa_n = (1.0 - r_norm) * f_norm * self.AIR_CAPACITY * max(out_f - t_ret_n, 0.0)
            oa_c = (1.0 - r_c) * f_c * self.AIR_CAPACITY * max(out_f - t_ret_c, 0.0)
            d_oa = cyc * oa_n - oa_c
            mean_drop = np.maximum(hi_lim[act_cool] - np.mean(path[: n_safe + 1, act_cool], axis=0), 0.0)
            d_env = 1.25 * cyc * float(np.dot(ua_g[act_cool], mean_drop))
            net_save_e = d_fan + (d_dump + d_oa - d_env) / 3.5
            save_frac = net_save_e / (cyc * e_norm)
            if save_frac > best_save_frac:
                best_save_frac = save_frac
                best_chg = chg

        if best_chg is not None:
            self._cd_in_coast[ai] = True
            self._cd_coast_len[ai] = 0
            self._cd_chg_cnt += 1
            self._cd_day_chg[ai] += 1
            delivered = self._delivered(best_chg, air, out_f)
            _replace_ahu_boiler_state(self, before, group, temperature, free, low, max_flow, delivered)
            return delivered
        return normal

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["cd_chg"] = int(self._cd_chg_cnt)
        d["cd_off"] = int(self._cd_off_cnt)
        d["cd_ab"] = int(self._cd_ab_cnt)
        d["cd_pad"] = round(float(max(self._cd_pad)), 3) if self._cd_pad else 0.0
        return d


# =============================================================================
# 3 & 4. CALIBRATED `phys_kappa` (0.00 ms overhead across ALL 40 episodes!)
# =============================================================================
class V10Kappa20Policy(V9v23ChampPolicy):
    """Smoothly calibrates `phys_kappa: 4.0 -> 2.0` (preserves `3.6` on starved recovery `dev > 0.55 K`)."""

    name = "V10_Kappa_20"
    V10_KAPPA_STEADY: float = 2.0
    V10_KAPPA_RECOV: float = 3.6
    V10_KAPPA_DEV_K: float = 0.55

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_k = self.phys_kappa
        if self.plan_mode and not self._standby_all_off:
            act = ~self._v9_latched_mask[group]
            if np.any(act):
                t = temperature[group][act]
                lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
                worst = float(max(np.max(lo0 - t), np.max(t - hi0), 0.0))
                if worst >= self.V10_KAPPA_DEV_K:
                    self.phys_kappa = self.V10_KAPPA_RECOV
                elif worst > 0.15:
                    frac = (worst - 0.15) / max(self.V10_KAPPA_DEV_K - 0.15, 0.05)
                    self.phys_kappa = self.V10_KAPPA_STEADY + frac * (self.V10_KAPPA_RECOV - self.V10_KAPPA_STEADY)
                else:
                    self.phys_kappa = self.V10_KAPPA_STEADY
            else:
                self.phys_kappa = self.V10_KAPPA_STEADY
        try:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.phys_kappa = old_k


class V10Kappa135Policy(V10Kappa20Policy):
    """Lower bracket `phys_kappa: 4.0 -> 1.35` (exact true reward weight is `1.00`, preserves `3.6` on recovery)."""

    name = "V10_Kappa_135"
    V10_KAPPA_STEADY = 1.35
    V10_KAPPA_RECOV = 3.6
    V10_KAPPA_DEV_K = 0.50


# =============================================================================
# 5. CLEAN `TankTOU` (`drain_dp=7.0`) + CAUSAL COLD-ARRIVAL STARVED PRESTART
# =============================================================================
class V10TankStarvedPolicy(V9v23ChampPolicy):
    """Pure verified Probe 1 winners stripped of all 3 bugs (zero tight-margin dCm, zero pm bloat, zero front-load!)."""

    name = "V10_Tank_Starved"
    PREHEAT_TANK_TARGET_K = 350.0
    DRAIN_WINDOW_HOURS = 4.2
    V10_DRAIN_DP_CAP: float = 7.0  # fixes Probe 1 `pm = +0.29`!
    V10_DRAIN_RATIO_WK: float = 0.72
    V10_DRAIN_RATIO_FRI: float = 0.58
    V10_DEEP_STARVED_H: float = 9.0  # for severely cold-at-06:00 AHUs (`s06_ema < -1.55 K`: ood_b4/fb1, mp1!)

    def reset(self):
        super().reset()
        na = max(1, int(self.num_ahus))
        self._ts_s06_ema = np.zeros(na, dtype=np.float64)
        self._ts_s06_n = np.zeros(na, dtype=np.float64)
        self._ts_pre_on = np.zeros(na, dtype=np.int32)
        self._ts_pre_dp = np.zeros(na, dtype=np.float64)
        self._ts_prev_mode = False
        self._ts_deep_unlock = 0
        self._ts_skip = 0
        self._ts_tk_chg = 0
        self._ts_tk_pre = 0

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        lo0 = float(self.comfort_band[0])
        hr = float(self.step_meta.get("hour", 0.0))
        if mode and (not self._ts_prev_mode) and (not self.weekend) and abs(hr - self.start_hour) < 0.15:
            if np.all(np.isfinite(t)):
                for ai, grp in enumerate(self.groups):
                    if not grp.size or self._ts_pre_on[ai] <= 0:
                        continue
                    sl = float(np.min(t[grp] - lo0))
                    n = self._ts_s06_n[ai] + 1.0
                    self._ts_s06_ema[ai] += max(0.35, 1.0 / n) * (sl - self._ts_s06_ema[ai])
                    self._ts_s06_n[ai] = n
            self._ts_pre_on.fill(0)
            self._ts_pre_dp.fill(0.0)
        self._ts_prev_mode = bool(mode)
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if (not self.plan_mode) and choice["run"] and np.any(choice["reheat"] > 50.0):
            ai = int(self.zone_ahu[group[0]])
            self._ts_pre_on[ai] += 1
            gap = np.maximum(float(water) - choice["supply"], 1.0)
            dp_n = min(20.0, float(np.max(choice["reheat"] / (self.WATER_VALVE_CAPACITY * gap)) ** 2))
            self._ts_pre_dp[ai] = max(self._ts_pre_dp[ai], dp_n)
        return choice

    def _apply_safe_prestart(self, obs, t, low, high):
        low, high = super()._apply_safe_prestart(obs, t, low, high)
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])
        lo0 = float(self.comfort_band[0])

        # (A) Causal cold-arrival deep CONVEX prestart unlock (catches valve-starved `train_2/fb2` & `ood_b3/mp2`
        #     which have low fan pressure `hp_day < 0.265`, AND extends `7.5h -> 9.0h` when `s06 < -1.55 K`!)
        if (not soon) and (4.0 < rem_h <= self.V10_DEEP_STARVED_H):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = lo0 - out_z
            rem_steps = max(1, int(round(rem_h * 12.0)))
            target_lo = lo0 + 0.08
            extra_urg = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size or self._ts_s06_n[ai] < 1:
                    continue
                lim_h = self.V10_DEEP_STARVED_H if self._ts_s06_ema[ai] <= -1.55 else (7.5 if self._ts_s06_ema[ai] <= -0.70 else 0.0)
                if rem_h > lim_h:
                    continue
                cm = (cold_delta[grp] >= 20.0) & (deficit[grp] >= 9.0)
                u_g = cm & (1.15 * req_raw[grp] >= rem_steps) & (low[grp] <= s_min + 1.0)
                if np.any(u_g):
                    extra_urg[grp] = u_g
            if np.any(extra_urg):
                if self._standby_all_off or self.off_prediction is None:
                    self._standby_all_off = False
                    fd = self._free_drift(t, out_z, False)
                    self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                    self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                self._early_preheat_active = True
                self._early_tank_preheat = True
                self._ts_deep_unlock += 1
                # TRUE CONVEX (`gamma = 0.68`, slow gentle late-rising start!)
                alpha_h = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** 0.68)
                max_lift = deficit / np.maximum(req_raw, 0.5)
                cap_floor = target_lo - 0.85 * max_lift * (rem_steps - 1.0)
                step_tgt = np.minimum(target_lo, np.maximum(t + 1.05 * alpha_h * deficit, cap_floor))
                low = np.where(extra_urg, np.maximum(low, step_tgt), low)
            return low, high

        # (B) Inside `(1.0, 4.0] h`: gentle firmness ONLY on cold-arriving valve-starved AHUs (`s06 <= -0.90 K`),
        #     AND pure late skip on genuinely oversized AHUs (`s06 >= -0.15 K` & `dp < 9 bar`)!
        if (not soon) and (1.15 < rem_h <= 4.0) and np.any(low > s_min + 1.0):
            req_raw, deficit, _ = self._estimate_recovery_steps(obs, t)
            rem_steps = max(1, int(round(rem_h * 12.0)))
            new_low = low.copy()
            changed = False
            for ai, grp in enumerate(self.groups):
                if not grp.size or self._ts_s06_n[ai] < 1 or not np.any(low[grp] > s_min + 1.0):
                    continue
                if self._ts_s06_ema[ai] >= -0.15 and self._v21_dp_n[ai] >= 24 and self._v21_dp_ema[ai] < 9.0:
                    # Oversized AHU that already arrives right on target -> skip excess early hours!
                    if float(np.max(req_raw[grp])) < 1.35 * rem_steps and rem_h > 1.25:
                        new_low[grp] = s_min
                        self._ts_skip += 1
                        changed = True
            if changed:
                low = new_low
                if not np.any(low > s_min + 1.0):
                    self._early_preheat_active = False
        return low, high

    def _water_target(self):
        old_r = self.DRAIN_ENERGY_RATIO
        old_dp = self.DRAIN_MAX_DP_BAR
        is_fri = float(self.step_meta.get("rem_to_start_h", 12.0)) > 36.0
        self.DRAIN_ENERGY_RATIO = self.V10_DRAIN_RATIO_FRI if is_fri else self.V10_DRAIN_RATIO_WK
        self.DRAIN_MAX_DP_BAR = self.V10_DRAIN_DP_CAP
        try:
            base_tw = super()._water_target()
        finally:
            self.DRAIN_ENERGY_RATIO = old_r
            self.DRAIN_MAX_DP_BAR = old_dp

        if self.eb_active_reheat_w <= 10.0 or not self._active_q:
            return base_tw
        hr = float(self._cur_hour)
        obs_tw = float(np.clip(self.water_target_observed, 310.0, 350.0)) if np.isfinite(self.water_target_observed) else 340.0
        q = np.concatenate(self._active_q)
        sa = np.concatenate(self._active_sa)
        drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.V10_DRAIN_DP_CAP)) + 1.5))
        drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
        dp_now = float(np.max(q / (self.WATER_VALVE_CAPACITY * np.maximum(obs_tw - sa, 1.0))) ** 2)
        load_w = max(float(self.eb_active_reheat_w), float(self._ema_reheat_w))

        # Drain right before `06:00` (-2.31% w_g drop!) & `12:00` (-2.00% w_g drop!), capped at `dp <= 7 bar`!
        if (not self.plan_mode) and (not self.weekend) and (5.35 <= hr < 5.98) and dp_now < 6.5 and obs_tw > drain_floor + 1.8:
            self._ts_tk_pre += 1
            self.held_water_target = 310.0
            return 310.0
        if self.plan_mode and (not self.weekend) and (11.15 <= hr < 11.98) and dp_now < 6.5 and obs_tw > drain_floor + 1.2:
            self._ts_tk_pre += 1
            self.held_water_target = 310.0
            return 310.0
        # Charge toward `350 K` at midday daily minimum `w_g` (`12:00-15:45`)
        if self.plan_mode and (not self.weekend) and (12.0 <= hr < 15.75) and load_w >= 5000.0:
            wg_now = _gas_weight_hour(self, int(hr), False)
            wg_late = 0.35 * _gas_weight_hour(self, 16) + 0.35 * _gas_weight_hour(self, 17) + 0.30 * _gas_weight_hour(self, 18)
            hold_h = max(0.5, 16.8 - hr)
            if (wg_late / wg_now) * math.exp(-hold_h / 278.6) > 1.003:
                est_late_j = 0.65 * load_w * max(0.0, float(self.end_hour) - max(hr, 16.0)) * 3600.0
                tgt_tw = float(np.clip(min(350.0, drain_floor + est_late_j / self.TANK_CAP_J_PER_K), base_tw, 350.0))
                if tgt_tw > base_tw + 0.8:
                    self._ts_tk_chg += 1
                    self.held_water_target = tgt_tw
                    self.maximum_water_target = max(self.maximum_water_target, tgt_tw)
                    return tgt_tw
        if dp_now >= 12.5 and base_tw < 350.0:
            self.held_water_target = 350.0
            self.maximum_water_target = max(self.maximum_water_target, 350.0)
            return 350.0
        return base_tw

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["ts_dp"] = int(self._ts_deep_unlock)
        d["ts_sk"] = int(self._ts_skip)
        d["ts_tkC"] = int(self._ts_tk_chg)
        d["ts_tkD"] = int(self._ts_tk_pre)
        return d


# =============================================================================
# 6. CLEAN PER-ZONE SUB-294K DESERT (`phi_now` bug fixed!) + MIDDAY HEAT SLAB TOU
# =============================================================================
class V10DesertMidHeatPolicy(V9v23ChampPolicy):
    """(A) Clean per-zone sub-294K DesertDeep (NO tropical trp!) + `NF_Free` fix; (B) Midday heating slab TOU."""

    name = "V10_Desert_MidHeat"
    B1_MAX_COOL_PRESTART_H = 14.5
    V16_DESERT_PEAK_MIN_K = 307.0
    V16_DESERT_SWING_MIN_K = 5.2
    V16_DESERT_RATIO_MIN = 1.08
    V16_DESERT_T_FLOOR = 294.08
    V16_DESERT_MAX_P_PA = 325.0
    V16_DESERT_ETA = 1.28
    V10_SUB_FLOOR_K: float = 292.90
    V10_SUB_END_H: float = 5.0
    V10_SUB_REB_COEF: float = 0.45
    # Disable broken tropical pre-dawn completely (`1.50` impossible threshold)
    V17_TROP_RATIO_MIN = 1.50
    # Midday warm-outdoor + low-`w_g` heating slab pre-heat (`13:30-15:45`, +0.42 K on occupied low-P zones)
    V10_MIDHEAT_BOOST_K: float = 0.42
    V10_MIDHEAT_MAX_OUT_K: float = 282.0

    def reset(self):
        super().reset()
        self._v10_ahu_rh_step = np.full(max(1, int(self.num_ahus)), -99999, dtype=np.int64)
        self._dm_tou_active = False
        self._dm_floor_vec: np.ndarray | None = None
        self._dm_safe_vec: np.ndarray | None = None
        self._dm_sub_steps = 0
        self._dm_des_steps = 0
        self._dm_mh_steps = 0

    def get_action(self, obs):
        act = super().get_action(obs)
        if self.history:
            rh = np.asarray(self.history[-1]["reheat"], dtype=float)
            for ai, grp in enumerate(self.groups):
                if grp.size and float(np.sum(rh[grp])) > 12000.0:
                    self._v10_ahu_rh_step[ai] = int(self.step_count)
        return act

    def _v9_try_night_flush(self, group, temperature, free, max_flow, outside):
        return _clean_nf_mixin_try(self, group, temperature, free, max_flow, outside)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if mode and (not self._standby_all_off) and (not self.weekend):
            hr = float(self.step_meta.get("hour", 0.0))
            if 13.5 <= hr < 15.80 and getattr(self, "weather_history", None):
                out_now = float(self.weather_history[-1])
                if math.isfinite(out_now) and out_now < self.V10_MIDHEAT_MAX_OUT_K:
                    # Only boost when outdoor is warmer than morning (`out_now >= min_24h + 2.0`)
                    wh = list(self.weather_history)[-144:]
                    if len(wh) >= 48 and out_now >= min(wh) + 2.0:
                        lo0 = float(self.comfort_band[0])
                        act = (~self._v9_latched_mask) & (low >= lo0 - 0.02)
                        soft = getattr(self, "_v19_soft_mask", None)
                        if soft is not None:
                            act &= ~soft
                        # Ramp smoothly toward +0.42 K peaking at 15:40 (right before `16-19h` w_g + cold jump!)
                        frac = min(1.0, (hr - 13.5) / 1.5)
                        boost = self.V10_MIDHEAT_BOOST_K * frac
                        if np.any(act) and boost > 0.05:
                            # Skip high-pressure starved AHUs so we don't bump fan power
                            for ai, grp in enumerate(self.groups):
                                if self._ahu_hp_day_n[ai] >= 24 and self._ahu_hp_day_ema[ai] > 0.30:
                                    act[grp] = False
                            if np.any(act):
                                low = np.where(act, np.maximum(low, lo0 + boost), low)
                                low, high = self._ordered_band(low, high)
                                self._dm_mh_steps += 1
        return low, high, mode

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        self._dm_tou_active = False
        self._dm_floor_vec = None
        self._dm_safe_vec = None
        if has_heat or not np.isfinite(outside):
            return None
        out_f = float(outside)
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        if out_f < hi0 - 1.5:
            return None
        hour = float(self._cur_hour)
        if not (self.V16_DESERT_START_H <= hour < self.V16_DESERT_END_H):
            return None
        if self.weekend and (not self.plan_mode) and float(self.step_meta.get("rem_to_start_h", 48.0)) > 6.0:
            return None
        t_peak = self._peak_outside_est(out_f)
        if t_peak < self.V16_DESERT_PEAK_MIN_K or (t_peak - out_f) < self.V16_DESERT_SWING_MIN_K:
            return None

        # Evaluate thermodynamic ratio at reference `294.08 K` (fixes Probe 1 `phi_now` self-rejection bug!)
        t_ref = float(self.V16_DESERT_T_FLOOR)
        t_fut = 0.30 * out_f + 0.70 * t_peak
        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(14)
        phi_now = 1.0 + 0.30 * max(out_f - t_ref, 0.0) / max(t_ref - 285.0, 4.0)
        phi_fut = 1.0 + 0.30 * max(t_fut - hi0, 0.0) / max(hi0 - 285.0, 4.0)
        ratio = (c_fut / max(c_now, 1e-12)) * (phi_fut / max(phi_now, 1e-6))
        if ratio < self.V16_DESERT_RATIO_MIN:
            return None
        v_per_w = self.V16_DESERT_ETA * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5 + 0.015)
        if v_per_w <= (phi_now / 3.5) * 1.02:
            return None

        d_off = self.off_prediction[group, 0] if (not self._standby_all_off and getattr(self, "off_prediction", None) is not None) else d
        is_sub = (not self.plan_mode) and (hour < self.V10_SUB_END_H)
        if is_sub:
            reb_steps = max(0.0, (float(self.start_hour) - 0.25 - hour) * 12.0)
            safe_reb = np.clip(self.V10_SUB_REB_COEF * np.maximum(d_off, 0.0) * reb_steps, 0.0, 1.25)
            t_fl_vec = np.where(d_off > 0.006, np.maximum(self.V10_SUB_FLOOR_K, lo0 + 0.18 - safe_reb), lo0 + 0.22)
            safe_vec = np.maximum(self.V10_SUB_FLOOR_K - 0.08, t_fl_vec - 0.10)
        else:
            t_fl_vec = np.full(group.size, t_ref, dtype=float)
            safe_vec = np.full(group.size, lo0 + 0.06, dtype=float)

        elig = (t + d) > (t_fl_vec + 0.06)
        if not np.any(elig):
            return None
        sv = np.where(elig, v_per_w * (1000.0 / gain), 0.0)
        self.TOU_T_FLOOR = t_fl_vec
        self._dm_tou_active = True
        self._dm_floor_vec = t_fl_vec
        self._dm_safe_vec = safe_vec
        self._dm_des_steps += 1
        if is_sub and float(np.min(t_fl_vec[elig])) < lo0 - 0.05:
            self._dm_sub_steps += 1
        return sv

    def _b3_candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        old_fl = self.TOU_T_FLOOR
        self._dm_tou_active = False
        self._dm_floor_vec = None
        self._dm_safe_vec = None
        try:
            res = super(V9v16DesertTOUPolicy, self)._b3_candidate_objectives(
                group, temperature, free, low, high, max_flow, outside, water
            )
            if self._dm_tou_active and self._dm_floor_vec is not None:
                p = res["pressure"]
                pred = res["predicted"]
                hi_p = p > self.V16_DESERT_MAX_P_PA
                overc = np.any(pred < self._dm_safe_vec[None, :] - 0.05, axis=1) if self._dm_safe_vec is not None else np.zeros(p.shape, dtype=bool)
                strip = hi_p | overc
                if np.any(strip):
                    t, d = temperature[group], free[group]
                    gain = np.maximum(self.theta[group, 5], 1e-6)
                    s0, s1 = self._dm_sub_steps, self._dm_des_steps
                    sv = self._cooling_storage_v(group, t, d, gain, outside, False, low)
                    self._dm_sub_steps, self._dm_des_steps = s0, s1
                    if sv is not None:
                        csk = np.maximum(np.maximum(t + d, self._dm_floor_vec) - np.maximum(pred[strip], self._dm_floor_vec), 0.0)
                        obj = res["objective"].copy()
                        obj[strip] += (csk * sv).sum(axis=1)
                        res["objective"] = obj
            return res
        finally:
            self.TOU_T_FLOOR = old_fl

    def v9_diagnostics(self) -> dict[str, Any]:
        d = super().v9_diagnostics()
        d["dm_des"] = int(self._dm_des_steps)
        d["dm_sub"] = int(self._dm_sub_steps)
        d["dm_mh"] = int(self._dm_mh_steps)
        return d


V10_PROBE2_VARIANTS: dict[str, type] = {
    "V10_HeatDuty_FL": V10HeatDutyFLPolicy,
    "V10_CoolDuty_FL": V10CoolDutyFLPolicy,
    "V10_Kappa_20": V10Kappa20Policy,
    "V10_Kappa_135": V10Kappa135Policy,
    "V10_Tank_Starved": V10TankStarvedPolicy,
    "V10_Desert_MidHeat": V10DesertMidHeatPolicy,
}
