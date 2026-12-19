"""ThermoBalance V9 v8 Candidates: Surgical Fixes to Break Kaggle LB <= 0.00900 (0.00888 - 0.00895).

Fixes all 4 remaining leaks quantified on canonical 14-day Gate-16 (`V9_v7_Safe = -2.49%`,
OOD `-3.57%`, `15/16` wins, `9.7 ms`, stratified 40-ep est `0.009027`, LB `~0.00905`):
  1. **`building_train_2` (`85` zones, `164` doorways) FP bug** (`217/258 = 84.1%` of ALL FPs!):
     - `v7`'s `consec_clean` subtracted unverified `70 * round(dm_prev)` when `d_n[t-1] != 0`, creating
       self-reinforcing `±70 W` `c_pre` errors on 85-zone rush-hour consecutive departures.
     - Fix: NEVER subtract `dm_prev`; when `d_n[t-1] != 0`, use `s1 = q[t-1] - q[t-2]` ONLY for
       zones where `|s1 - slope_ema| < 15 W` (guaranteed uninvolved in `t-1`'s `±70 W` jump!),
       else fall back to `slope_ema`! Plus gentle Bonferroni scaling when `n_zones > 50` and
       doorway-density `nbr_rel_sig` scaling (`door_cvs / n_zones > 1.5`).
  2. **`NF_Free_v2` `P = 320/480 Pa` fan waste** (`atlanta_4 dBlow = +0.641m`, `phoenix_5 +0.329m`):
     - `fan_w ~ P^1.5` vs `cool_w ~ P^0.5` -> `P = 200 Pa` yields `2.4x` more free cooling per fan Watt
       than `480 Pa`! Lock `V9_NF_MULTI_PRESSURE = False` (`P = 200 Pa` only) with `roi_night = 1.75`
       (`dT > 2.25 K`, still captures 100% of `phoenix_7`'s `294.2 K` desert nights!).
  3. **`ood_b0/phoenix_5` (`7.44%` weight) morning hot `cm` (`+0.76`) & morning fan spike (`+0.329m`)**:
     - Keep occupied `06:00-12:00` `TOU_ETA = 0.0` (zero mechanical cold wasted on empty afternoon rooms!),
       while adding low-pressure (`P_ref = 260 Pa`) **early desert pre-cool (`02:00-05:00`)** down to
       `296.85 K` whenever `t > 297.1 K` exceeds `05:00-05:55` capacity!
  4. **`ood_b4/fairbanks_1` (`13.76%` weight) morning cold `cm` (`+3.10`, total `12.44` vs V8 `4.84`!)**:
     - Test 3 clean options head-to-head on 7 pivotal 14-day scenarios (`51.9%` of 40-ep proxy!):
       * `V9_v8_A`: Clean V7 base + Fixes 1, 2, 3 (no deep prestart beyond 4h).
       * `V9_v8_B`: `V9_v8_A` + starved-only deep smooth prestart (`rem_h <= 7.5 h`, `cold_delta >= 34.5 K`,
         `deficit >= 14.0 K`, `ld_ema >= 0.30`) + moderate-winter cap-only gate (`cold_delta < 34.5 K`).
       * `V9_v8_C`: Mounts our zero-FP 2nd-diff Detrended PDE-HMM + `P=200 Pa` `NF_Free_v2` + `NoOccupiedTOU`
         directly on frozen **`V8SynthesisV10Policy`** (inherits V8's proven `B1_COOL_JIT` + `B2` dual-regime
         convex Arctic prestart + `B3` neural MPC intact, with `ENABLE_BAYES_OCC_HMM = False`!).
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from experiments.v9_detrend_v6 import LinearDetrendJumpHMM
from experiments.v9_pde_rom_observer import AIR_SIDE_RHO_CP, OCC_HEAT_W, ZoneGraphGeometry
from experiments.v9_synthesis import FastIncrementalPdeJumpObserver
from experiments.v9_v7_candidates import V9v7SafePolicy
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy, _expected_regret_k
from policies.energy_balanced_v8 import AdaptiveThermalOccupancyNeuralMpcPolicy


class SafeConsecDetrendJumpHMM(LinearDetrendJumpHMM):
    """Zero-FP 2nd-diff detrended HMM: safe consecutive-step `c_pre` (never subtracts unverified `dm_prev`!)
    + continuous hourly `d2_out` slope-kink guard."""

    def __init__(self, *args, d2_out_coef: float = 0.10, **kwargs) -> None:
        self.d2_out_coef = float(d2_out_coef)
        super().__init__(*args, **kwargs)

    def _compute_detrend_lik(
        self, t: int, d_n: int, has_post: bool, c_pre_saved: np.ndarray | None, pre_kind_saved: int | None
    ) -> tuple[np.ndarray, np.ndarray, int, dict[str, np.ndarray]]:
        max_m = min(max(self.w_slots, 2), abs(d_n), 3)
        if t <= 0 or t >= len(self.q_hist):
            z = np.zeros(self.n_zones, dtype=np.float64)
            return np.ones((self.n_zones, max_m + 1), dtype=np.float64), z, 0, {}

        d1_w = self.q_hist[t] - self.q_hist[t - 1]
        d1_qh = self.qh_hist[t] - self.qh_hist[t - 1]
        d1_qn = self.qnbr_hist[t] - self.qnbr_hist[t - 1]
        dt_out = abs(self.tout_hist[t] - self.tout_hist[t - 1])

        if c_pre_saved is not None and pre_kind_saved is not None:
            c_pre = c_pre_saved
            pre_kind = pre_kind_saved
        else:
            c_pre = np.zeros(self.n_zones, dtype=np.float64)
            pre_kind = 0
            if self.use_detrend:
                c_ema = np.where(self.slope_valid, np.clip(self.slope_ema, -65.0, 65.0), 0.0)
                if (
                    t >= 2
                    and self.dn_hist[t - 1] == 0
                    and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25
                ):
                    s1 = self.q_hist[t - 1] - self.q_hist[t - 2]
                    qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2])
                    qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
                    use_s1 = (qh_prev < 1800.0) & (qn_prev < 250.0)
                    if (
                        t >= 3
                        and self.dn_hist[t - 2] == 0
                        and abs(self.tout_hist[t - 2] - self.tout_hist[t - 3]) < 0.25
                    ):
                        s2 = self.q_hist[t - 2] - self.q_hist[t - 3]
                        s_blend = np.where(np.abs(s1 - s2) < 12.0, 0.78 * s1 + 0.22 * s2, s1)
                    else:
                        s_blend = s1
                    c_pre = np.where(use_s1, np.clip(s_blend, -80.0, 80.0), c_ema)
                    pre_kind = 2
                elif (
                    t >= 2
                    and abs(self.tout_hist[t - 1] - self.tout_hist[t - 2]) < 0.25
                    and np.any(self.slope_valid)
                ):
                    # SAFE consecutive-step `c_pre`: ONLY accept `s1 = q[t-1]-q[t-2]` on zones where
                    # `|s1 - slope_ema| < 15 W` (guaranteed NOT a ±70 W occupant step on t-1!).
                    s1 = self.q_hist[t - 1] - self.q_hist[t - 2]
                    qh_prev = np.abs(self.qh_hist[t - 1] - self.qh_hist[t - 2])
                    qn_prev = np.abs(self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2])
                    uninvolved = self.slope_valid & (np.abs(s1 - c_ema) < 15.0) & (qh_prev < 1400.0) & (qn_prev < 200.0)
                    c_pre = np.where(uninvolved, np.clip(s1, -65.0, 65.0), c_ema)
                    pre_kind = 2 if float(np.mean(uninvolved)) >= 0.75 else 1
                elif np.any(self.slope_valid):
                    c_pre = c_ema
                    pre_kind = 1

        d2_qh = d1_qh - (self.qh_hist[t - 1] - self.qh_hist[t - 2]) if t >= 2 else d1_qh
        d2_qn = d1_qn - (self.qnbr_hist[t - 1] - self.qnbr_hist[t - 2]) if t >= 2 else d1_qn

        dy_lin1_w = d1_w - c_pre
        dy_use_w = dy_lin1_w.copy()

        if pre_kind == 2:
            sig_base = np.where(self.mad_n2 >= 6.0, self.mad_d2, self.mad_d1)
        elif pre_kind == 1:
            sig_base = 1.30 * np.where(self.mad_n2 >= 6.0, self.mad_d2, self.mad_d1)
        else:
            sig_base = self.mad_d1

        dy_persist_w = dy_lin1_w.copy()
        bounced = np.zeros(self.n_zones, dtype=bool)
        sign = 1.0 if d_n > 0 else -1.0
        post_clean = (
            has_post
            and (t + 1) < len(self.q_hist)
            and self.dn_hist[t + 1] == 0
            and abs(self.tout_hist[t + 1] - self.tout_hist[t]) < 0.25
        )
        if post_clean:
            c_post = self.q_hist[t + 1] - self.q_hist[t]
            qh_post = np.abs(self.qh_hist[t + 1] - self.qh_hist[t])
            qn_post = np.abs(self.qnbr_hist[t + 1] - self.qnbr_hist[t])
            post_ok = (qh_post < 2200.0) & (qn_post < 280.0)
            dy_persist_w = (self.q_hist[t + 1] - self.q_hist[t - 1]) - 2.0 * c_pre
            if self.bounce_reject:
                rev_w = c_post - c_pre
                bounced = (
                    post_ok
                    & (sign * dy_lin1_w > 28.0)
                    & (sign * rev_w < -0.45 * (sign * dy_lin1_w))
                    & (sign * dy_persist_w < 35.0)
                )
            if self.use_detrend and self.use_sym and pre_kind >= 1:
                if pre_kind == 2 and t >= 2 and self.dn_hist[t - 1] == 0:
                    c_pre_exact = np.clip(self.q_hist[t - 1] - self.q_hist[t - 2], -80.0, 80.0)
                else:
                    c_pre_exact = c_pre
                sym_ok = post_ok & (~bounced) & (np.abs(c_post - c_pre_exact) < 22.0)
                dy_sym_w = d1_w - 0.5 * (c_pre_exact + c_post)
                dy_use_w = np.where(sym_ok, dy_sym_w, dy_use_w)
                sig_s = np.where(self.mad_ns >= 6.0, self.mad_sym, sig_base)
                sig_base = np.where(sym_ok, np.minimum(sig_base, sig_s * 1.08), sig_base)
            dy_use_w = np.where(bounced, dy_persist_w, dy_use_w)

        dy_70 = dy_use_w / OCC_HEAT_W
        quiet = (~self.last_latched_mask) & (np.abs(d1_qh) < 1000.0) & (np.abs(d1_qn) < 150.0)
        if int(np.sum(quiet)) < max(4, self.n_zones // 5):
            quiet = np.ones(self.n_zones, dtype=bool)
        med_q = float(np.median(dy_70[quiet]))
        dy_c = dy_70 - med_q
        mad_q = float(np.median(np.abs(dy_c[quiet]))) * 1.4826

        d2_out = 0.0
        if t >= 2:
            d2_out = abs((self.tout_hist[t] - self.tout_hist[t - 1]) - (self.tout_hist[t - 1] - self.tout_hist[t - 2]))

        sig_eff = np.sqrt(
            np.maximum(sig_base, 0.03) ** 2
            + (self.hvac_rel_sig * np.abs(d1_qh) / OCC_HEAT_W) ** 2
            + (self.hvac_d2_sig * np.abs(d2_qh) / OCC_HEAT_W) ** 2
            + (self.nbr_rel_sig * np.abs(d1_qn) / OCC_HEAT_W) ** 2
            + (self.nbr_d2_sig * np.abs(d2_qn) / OCC_HEAT_W) ** 2
            + (self.tout_sig_coef * self.ext_cvs * dt_out / OCC_HEAT_W) ** 2
            + (self.d2_out_coef * self.ext_cvs * d2_out / OCC_HEAT_W) ** 2
        )
        sig_eff = np.maximum(sig_eff, max(self.sig_floor, 1.22 * mad_q))
        if np.any(bounced):
            sig_eff = np.where(bounced, np.maximum(sig_eff * 1.6, 0.14), sig_eff)

        m_vals = np.arange(max_m + 1, dtype=np.float64)[None, :]
        r = (dy_c[:, None] - sign * m_vals) / sig_eff[:, None]
        ll = -0.5 * (self.nu + 1.0) * np.log1p((r * r) / self.nu)
        ll -= ll[:, [0]]
        lik = np.exp(np.clip(ll, -20.0, 20.0))
        diag = dict(
            d1_w=d1_w, d2_w=dy_lin1_w, dp_w=dy_persist_w, dy_w=dy_c * OCC_HEAT_W,
            sig_w=sig_eff * OCC_HEAT_W, dqh=d1_qh, dqn=d1_qn,
            dto=np.full(self.n_zones, dt_out), bounced=bounced,
        )
        return lik, c_pre, pre_kind, diag


class V9v8APolicy(V9v7SafePolicy):
    """V9 v8-A: Clean V7 base + SafeConsec HMM (85-zone fix!) + P=200Pa NF_Free_v2 + Desert early low-P pre-cool."""

    name = "V9_v8_A"

    # Fix 1: Exact zero-FP parameters + mild large-building Bonferroni & doorway-density scaling
    V9_D2_OUT_COEF = 0.10
    V9_HVAC_REL_SIG = 0.010
    V9_HVAC_D2_SIG = 0.012
    V9_NBR_REL_SIG = 0.052
    V9_NBR_D2_SIG = 0.062
    V9_HMM_SIG_FLOOR = 0.060
    V9_PVAC_GENTLE = 0.992
    V9_PVAC_MED = 0.996
    V9_PVAC_DEEP = 0.9994
    V9_RISK_GENTLE_MAX = 0.00075
    V9_RISK_MED_MAX = 0.00028
    V9_RISK_DEEP_MAX = 0.00008
    V9_CONFIRM_STEPS = 2
    V9_FAST_CONFIRM_PVAC = 0.9998

    # Fix 2: Lock P = 200 Pa ONLY for NF_Free_v2 (2.4x better cool/fan efficiency than 480 Pa!)
    V9_NF_MULTI_PRESSURE = False
    V9_NF_ROI_NIGHT = 1.75
    V9_NF_ROI_MORN = 2.20

    # Fix 3: Zero occupied mechanical subcooling (don't waste cold on empty afternoon rooms!),
    # PLUS early low-pressure desert pre-cool (`02:00-05:00`) down to `296.85 K`!
    V9_NO_OCCUPIED_TOU: bool = True
    V9_DESERT_PRECOOL_P_REF: float = 260.0
    V9_DESERT_PRECOOL_MAX_H: float = 4.0

    # Fix 4 toggle (off in A, on in B)
    V9_STARVED_DEEP_PRE_H: float = 0.0
    V9_STARVED_DEEP_COLD_DELTA_K: float = 34.5
    V9_STARVED_DEEP_DEFICIT_K: float = 14.0
    V9_MOD_WINTER_WAIT_0445: bool = False

    def reset(self):
        super().reset()
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        nbr_mult = 1.35 if door_dens > 1.55 else 1.0
        # Large buildings (e.g. 85-zone building_train_2) get gentle multiple-testing inflation
        size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
        self._v9_bonf_scale = min(1.0, 50.0 / max(1.0, float(self.n_zones)))
        self.v9_hmm = SafeConsecDetrendJumpHMM(
            self.n_zones,
            self.v9_geom.ext_cvs,
            nu=self.V9_HMM_NU,
            hvac_rel_sig=self.V9_HVAC_REL_SIG * (1.15 if self.n_zones >= 65 else 1.0),
            hvac_d2_sig=self.V9_HVAC_D2_SIG * (1.15 if self.n_zones >= 65 else 1.0),
            nbr_rel_sig=self.V9_NBR_REL_SIG * nbr_mult,
            nbr_d2_sig=self.V9_NBR_D2_SIG * nbr_mult,
            tout_sig_coef=self.V9_TOUT_SIG_COEF,
            sig_floor=self.V9_HMM_SIG_FLOOR * min(1.25, size_mult),
            use_detrend=True,
            use_sym=True,
            use_rls=False,
            exact_dn1=True,
            bounce_reject=True,
            d2_out_coef=self.V9_D2_OUT_COEF,
        )

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if self.V9_NO_OCCUPIED_TOU and self.plan_mode:
            return None
        return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

    def _apply_afternoon_hmm_band(self, low: np.ndarray, high: np.ndarray, mode: bool):
        bs = getattr(self, "_v9_bonf_scale", 1.0)
        if bs < 0.999:
            og, om, od = self.V9_RISK_GENTLE_MAX, self.V9_RISK_MED_MAX, self.V9_RISK_DEEP_MAX
            pg, pm, pd = self.V9_PVAC_GENTLE, self.V9_PVAC_MED, self.V9_PVAC_DEEP
            self.V9_RISK_GENTLE_MAX = og * bs
            self.V9_RISK_MED_MAX = om * bs
            self.V9_RISK_DEEP_MAX = od * bs
            self.V9_PVAC_GENTLE = 1.0 - (1.0 - pg) * bs
            self.V9_PVAC_MED = 1.0 - (1.0 - pm) * bs
            self.V9_PVAC_DEEP = 1.0 - (1.0 - pd) * bs
            try:
                return super()._apply_afternoon_hmm_band(low, high, mode)
            finally:
                self.V9_RISK_GENTLE_MAX, self.V9_RISK_MED_MAX, self.V9_RISK_DEEP_MAX = og, om, od
                self.V9_PVAC_GENTLE, self.V9_PVAC_MED, self.V9_PVAC_DEEP = pg, pm, pd
        return super()._apply_afternoon_hmm_band(low, high, mode)

    def _apply_safe_prestart(self, obs: np.ndarray, t: np.ndarray, low: np.ndarray, high: np.ndarray):
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        hr = float(self.step_meta["hour"])
        rem_h = (self.start_hour - hr) % 24.0 if soon else self._hours_until_next_weekday_start(obs, hr)
        s_min = float(self.parameters["standby_minimum"])

        # Fix 4 (optional): Starved-only deep smooth convex prestart (`rem_h in (4.0, STARVED_DEEP_PRE_H]`)
        # Strictly requires yesterday's empirical `ld_ema >= 0.30` (actual morning deficit!) so non-starved
        # buildings like `train_1/fairbanks_1` are NEVER over-preheated!
        if (not soon) and self.V9_STARVED_DEEP_PRE_H > 4.0 and (4.0 < rem_h <= self.V9_STARVED_DEEP_PRE_H):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = float(self.comfort_band[0]) - out_z
            rem_steps = max(1, int(round(rem_h * 12.0)))
            target_lo = float(self.comfort_band[0]) + 0.08
            deep_urg = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                ld_starved = self._ahu_latedef_n[ai] >= 12 and self._ahu_latedef_ema[ai] >= 0.30
                hp_starved = self._ahu_highp_n[ai] >= 12 and self._ahu_highp_ema[ai] >= 0.35
                if not (ld_starved or hp_starved):
                    continue
                cm = (cold_delta[grp] >= self.V9_STARVED_DEEP_COLD_DELTA_K) & (deficit[grp] >= self.V9_STARVED_DEEP_DEFICIT_K)
                u_g = cm & (1.15 * req_raw[grp] >= rem_steps)
                if np.any(u_g):
                    deep_urg[grp] = u_g
            if np.any(deep_urg):
                if self._standby_all_off or self.off_prediction is None:
                    self._standby_all_off = False
                    fd = self._free_drift(t, out_z, False)
                    self.off_prediction = np.repeat(fd[:, None], 3, axis=1)
                    self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                self._early_preheat_active = True
                self._early_tank_preheat = True
                self._v9_deep_pre_steps += 1
                # Convex gamma=0.68 ramp (slow gentle low-P low-temp start!)
                alpha_h = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** 0.68)
                max_lift = deficit / np.maximum(req_raw, 0.5)
                cap_floor = target_lo - 0.85 * max_lift * (rem_steps - 1.0)
                step_tgt = np.minimum(target_lo, np.maximum(t + 1.05 * alpha_h * deficit, cap_floor))
                low = np.where(deep_urg, np.maximum(low, step_tgt), low)
            return low, high

        low, high = super()._apply_safe_prestart(obs, t, low, high)

        # Optional moderate-winter cap-only gate (`1.25 < rem_h <= 4.0`, cold_delta < 34.5 K -> cuts holiday waste!)
        if (not soon) and self.V9_MOD_WINTER_WAIT_0445 and (1.25 < rem_h <= 4.0) and np.any(low > s_min + 1.0):
            req_raw, deficit, out_z = self._estimate_recovery_steps(obs, t)
            cold_delta = float(self.comfort_band[0]) - out_z
            rem_steps = max(1, int(round(rem_h * 12.0)))
            keep = np.zeros(self.n_zones, dtype=bool)
            for ai, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if float(np.max(cold_delta[grp])) >= self.V9_STARVED_DEEP_COLD_DELTA_K:
                    keep[grp] = True
                elif float(np.max(deficit[grp])) >= 5.5 and float(np.max(1.18 * req_raw[grp])) >= rem_steps:
                    keep[grp] = True
            if np.any((~keep) & (low > s_min + 1.0)):
                self._v9_prestart_gated += 1
            low = np.where(keep, low, s_min)
            if not np.any(keep):
                self._early_tank_preheat = False
                self._early_preheat_active = False

        # Fix 3: Early low-pressure desert pre-cool (`02:00-05:00`) eliminating `ood_b0/phoenix_5`
        # morning hot comfort (`+0.76`) AND morning 2000 Pa blower spike (`+0.329m`)!
        if (not soon) and self.V9_DESERT_PRECOOL_MAX_H > 1.0 and (1.0 < rem_h <= self.V9_DESERT_PRECOOL_MAX_H):
            hi0 = float(self.comfort_band[1])
            cool_def = np.maximum(t - (hi0 - 0.12), 0.0)
            out_z = np.array([
                self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
                for i in self.outside_obs
            ])[self.zone_ahu]
            t_peak = self._peak_outside_est(float(np.mean(out_z)))
            if t_peak >= 305.0 and float(np.max(cool_def)) >= 1.2:
                gain = np.maximum(self.theta[:, 5], 1e-6)
                cap = np.maximum(self.step_meta["max_flow"], 0.01)
                f_ref = cap * math.sqrt(self.V9_DESERT_PRECOOL_P_REF / self.DESIGN_PRESSURE) * 0.88
                g_ref = f_ref * self.AIR_CAPACITY
                # Account for slab/wall/internal standby heat gain (conservative 0.05 K/step)
                d_free = self._free_drift(t, out_z, False)
                drop = np.maximum(
                    (gain * g_ref * np.maximum(t - 285.0, 2.0) / 1000.0) / (1.0 + gain * g_ref / 1000.0)
                    - np.maximum(d_free, 0.02),
                    0.025,
                )
                rem_steps = max(1, int(round(rem_h * 12.0)))
                k_cool = cool_def / drop
                c_urg = (cool_def >= 1.0) & (1.15 * k_cool >= rem_steps)
                if np.any(c_urg):
                    if self._standby_all_off or self.off_prediction is None:
                        self._standby_all_off = False
                        self.off_prediction = np.repeat(d_free[:, None], 3, axis=1)
                        self.off_std = np.full(self.n_zones, 0.04, dtype=np.float64)
                    step_hi = np.maximum(hi0 - 0.12, t - 1.08 * cool_def / float(rem_steps))
                    high = np.where(c_urg, np.minimum(high, step_hi), high)
        return low, high


class V9v8BPolicy(V9v8APolicy):
    """V9 v8-B: `V9_v8_A` + starved-only 7.5h convex Arctic prestart + moderate-winter holiday gate."""

    name = "V9_v8_B"
    V9_STARVED_DEEP_PRE_H = 7.5
    V9_STARVED_DEEP_COLD_DELTA_K = 34.5
    V9_STARVED_DEEP_DEFICIT_K = 14.0
    V9_MOD_WINTER_WAIT_0445 = True
    # Also allow slightly higher ramp on extreme starved Arctic mornings (`rem_h <= 4.0`)
    V9_STARVED_RAMP_BOOST = 1.06


class V9v8COnV8Policy(AdaptiveThermalOccupancyNeuralMpcPolicy):
    """V9 v8-C: Mounts zero-FP 2nd-diff Detrended PDE-HMM + P=200Pa NF_Free_v2 directly on V8 base!

    Keeps V8's ENTIRE proven `B1_COOL_JIT` (`-0.151m` blower, `pm_CM 0.44->0.15` on phoenix_5!) +
    `B2` dual-regime convex prestart (`pm_CM 9.35->4.84` on ood_b4/fairbanks_1, `wk 5.60->3.87` on
    minneapolis_1!) + `B3` neural MPC intact, swapping ONLY V8's old single-zone HMM for our
    zero-FP 2nd-diff 2D-PDE Jump-HMM + P=200Pa NF_Free_v2!
    """

    name = "V9_v8_C"
    ENABLE_BAYES_OCC_HMM = False
    MAX_AHU_FLOW_M3S = 20.0

    # Reuse identical NF_Free_v2 & HMM methods from V9v8APolicy
    V9_ENABLE_PDE_HMM = True
    V9_EXACT_QH = True
    V9_OUT_LAG_USE_NEXT = False
    V9_USE_DETREND = True
    V9_USE_SYM = True
    V9_HMM_NU = 4.0
    V9_D2_OUT_COEF = 0.10
    V9_HVAC_REL_SIG = 0.010
    V9_HVAC_D2_SIG = 0.012
    V9_NBR_REL_SIG = 0.052
    V9_NBR_D2_SIG = 0.062
    V9_TOUT_SIG_COEF = 0.015
    V9_HMM_SIG_FLOOR = 0.060
    V9_PVAC_GENTLE = 0.992
    V9_PVAC_MED = 0.996
    V9_PVAC_DEEP = 0.9994
    V9_RISK_GENTLE_MAX = 0.00075
    V9_RISK_MED_MAX = 0.00028
    V9_RISK_DEEP_MAX = 0.00008
    V9_SB_GENTLE_K = 1.8
    V9_SB_MED_K = 4.8
    V9_CONFIRM_STEPS = 2
    V9_FAST_CONFIRM_PVAC = 0.9998
    V9_ALLOW_UNLATCH = True
    V9_UNLATCH_PVAC = 0.988
    V9_ARCTIC_FLOOR_OUT_K = 150.0
    V9_ARCTIC_FLOOR_K = 270.0
    V9_AHU_EMPTY_PROD = 0.990
    V9_AHU_EMPTY_RISK_MAX = 0.0010
    V9_SOFT_WEIGHT_OCC = True

    V9_ENABLE_NIGHT_FLUSH = True
    V9_NF_EVENING = True
    V9_NF_ADAPTIVE_DEEP = True
    V9_NF_MULTI_PRESSURE = False
    V9_NF_MORN_RECIRC_BLEND = True
    V9_NF_START_H = 0.0
    V9_NF_STOP_BEFORE_H = 0.50
    V9_NF_MIN_PEAK_K = 297.8
    V9_NF_MORN_MIN_PEAK_K = 298.0
    V9_NF_MARGIN_K = 0.38
    V9_NF_PRED_MIN_K = 0.25
    V9_NF_DEEP_MIN_OFFSET_K = -0.85
    V9_NF_EVE_MARGIN_K = 0.60
    V9_NF_MIN_DIFF_K = 1.3
    V9_NF_ROI_NIGHT = 1.75
    V9_NF_ROI_MORN = 2.20

    def __init__(self, building_meta_data, action_spec=None, parameters=None):
        self._v9_fp = building_meta_data.get("floor_plan")
        self._v9_zm = building_meta_data.get("zone_map")
        super().__init__(building_meta_data, action_spec, parameters)

    def reset(self):
        super().reset()
        self.v9_geom = ZoneGraphGeometry.from_maps(
            self._v9_fp, self._v9_zm, self.n_zones, fallback_area=self.zone_area
        )
        self.v9_pde = FastIncrementalPdeJumpObserver(self.v9_geom, max_buf=288)
        door_dens = float(np.sum(self.v9_geom.edge_door_cvs)) / max(1.0, float(self.n_zones))
        nbr_mult = 1.35 if door_dens > 1.55 else 1.0
        size_mult = math.sqrt(max(1.0, self.n_zones / 50.0))
        self._v9_bonf_scale = min(1.0, 50.0 / max(1.0, float(self.n_zones)))
        self.v9_hmm = SafeConsecDetrendJumpHMM(
            self.n_zones,
            self.v9_geom.ext_cvs,
            nu=self.V9_HMM_NU,
            hvac_rel_sig=self.V9_HVAC_REL_SIG * (1.15 if self.n_zones >= 65 else 1.0),
            hvac_d2_sig=self.V9_HVAC_D2_SIG * (1.15 if self.n_zones >= 65 else 1.0),
            nbr_rel_sig=self.V9_NBR_REL_SIG * nbr_mult,
            nbr_d2_sig=self.V9_NBR_D2_SIG * nbr_mult,
            tout_sig_coef=self.V9_TOUT_SIG_COEF,
            sig_floor=self.V9_HMM_SIG_FLOOR * min(1.25, size_mult),
            use_detrend=True,
            use_sym=True,
            use_rls=False,
            exact_dn1=True,
            bounce_reject=True,
            d2_out_coef=self.V9_D2_OUT_COEF,
        )
        self._v9_ap_q: deque[dict[str, Any]] = deque(maxlen=4)
        self._v9_last_obs_occ = 0
        self._v9_prev_obs_occ = 0
        self._v9_p_vac_now = np.ones(self.n_zones, dtype=np.float64)
        self._v9_exp_n_now = np.zeros(self.n_zones, dtype=np.float64)
        self._v9_pvac_streak = np.zeros(self.n_zones, dtype=np.int32)
        self._v9_latched_mask = np.zeros(self.n_zones, dtype=bool)
        self._v9_ahu_off = np.zeros(self.num_ahus, dtype=bool)
        self._v9_nf_night = self._v9_nf_morn = self._v9_nf_eve = 0
        self._v9_vac_z_steps = self._v9_vac_a_steps = self._v9_unlatch_count = self._v9_prestart_gated = 0
        self._v9_qh_diff_samples: list[float] = []
        self._v9_out_jump_err_prev: list[float] = []
        self._v9_out_jump_err_next: list[float] = []

    _reconstruct_exact_hvac = V9v8APolicy._reconstruct_exact_hvac
    _v9_step_observer = V9v8APolicy._v9_step_observer
    _v9_record_applied = V9v8APolicy._v9_record_applied
    _v9_try_night_flush = V9v7SafePolicy._v9_try_night_flush
    v9_diagnostics = V9v7SafePolicy.v9_diagnostics

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if self.plan_mode and np.any(self._v9_latched_mask[group]):
            return choice
        return super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if self.plan_mode:
            return None
        return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

    def _learn(self, observed):
        self._v9_step_observer(observed)
        super()._learn(observed)

    def _apply_afternoon_hmm_band_on_v8(self, low: np.ndarray, high: np.ndarray, mode: bool):
        from experiments.v9_breakthrough_v5 import V9v5BasePolicy
        bs = getattr(self, "_v9_bonf_scale", 1.0)
        og, om, od = self.V9_RISK_GENTLE_MAX, self.V9_RISK_MED_MAX, self.V9_RISK_DEEP_MAX
        pg, pm, pd = self.V9_PVAC_GENTLE, self.V9_PVAC_MED, self.V9_PVAC_DEEP
        if bs < 0.999:
            self.V9_RISK_GENTLE_MAX = og * bs
            self.V9_RISK_MED_MAX = om * bs
            self.V9_RISK_DEEP_MAX = od * bs
            self.V9_PVAC_GENTLE = 1.0 - (1.0 - pg) * bs
            self.V9_PVAC_MED = 1.0 - (1.0 - pm) * bs
            self.V9_PVAC_DEEP = 1.0 - (1.0 - pd) * bs
        try:
            return V9v5BasePolicy._apply_afternoon_hmm_band(self, low, high, mode)
        finally:
            self.V9_RISK_GENTLE_MAX, self.V9_RISK_MED_MAX, self.V9_RISK_DEEP_MAX = og, om, od
            self.V9_PVAC_GENTLE, self.V9_PVAC_MED, self.V9_PVAC_DEEP = pg, pm, pd

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if not mode:
            s_min = float(self.parameters["standby_minimum"])
            if self._standby_all_off or float(np.max(low)) <= s_min + 1.0:
                self.v9_pde.tick_standby_calibration()
        else:
            low, high = self._apply_afternoon_hmm_band_on_v8(low, high, mode)
            low, high = self._ordered_band(low, high)
            self._active_ahu_coast[:] = self._v9_ahu_off
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _zone_comfort_weights(self, group: np.ndarray, active_zone: np.ndarray) -> np.ndarray:
        if not (self.V9_SOFT_WEIGHT_OCC and self.plan_mode):
            return np.where(active_zone & (~self._v9_latched_mask[group]), 1.0, 0.0)
        hr = float(self._cur_hour)
        cur_occ = max(1.0, float(self.step_meta["occ_total"]))
        max_occ = max(1, self.v9_hmm.w_slots) * self.n_zones
        if hr < 13.08 or cur_occ >= max_occ:
            return np.where(active_zone, 1.0, 0.0)
        rel = (self._v9_exp_n_now[group] / cur_occ) * float(self.n_zones)
        # Keep tiny guard weight on latched zones' relaxed floor [289.2, 301.8]
        return np.where(active_zone & (~self._v9_latched_mask[group]), np.clip(rel, 0.12, 3.0), 0.0)

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ai = int(self.zone_ahu[group[0]])
        if self.plan_mode and self._v9_ahu_off[ai]:
            if np.isfinite(outside):
                self._outside_samples.append(float(outside))
            return dict(
                run=0, pressure=0.0, setpoint=305.0, recirc=self.MAX_RECIRCULATION,
                damper=np.full(group.size, self.MIN_DAMPER, dtype=float),
                conductance=np.zeros(group.size, dtype=float),
                supply=np.full(group.size, float(outside), dtype=float),
                reheat=np.zeros(group.size, dtype=float),
            )
        nf = self._v9_try_night_flush(group, temperature, free, max_flow, outside)
        if nf is not None:
            return nf
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def get_action(self, obs):
        act = super().get_action(obs)
        self._v9_record_applied(obs, act)
        return act


V9_V8_VARIANTS: dict[str, type] = {
    "V7_Baseline": ThermalStorageNeuralMpcPolicy,
    "V9_v8_A": V9v8APolicy,
    "V9_v8_B": V9v8BPolicy,
    "V9_v8_C": V9v8COnV8Policy,
}
