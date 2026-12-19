"""Fast 3-VM 9-Day (2,592-Step) Colab White-Box Oracle & Clean V8 Probe.

Zero local simulation: executes 100% on Google Colab and stops all VMs in `finally:`.
Measures on 6 high-weight Train + OOD scenarios over 9 full days (covering Week 1 + full 60h
weekend + Monday & Tuesday recovery):
  1. `V7_Baseline`            : Frozen V7 reference (`ThermalStorageNeuralMpcPolicy`).
  2. `V8_CleanAnalytical`     : Fixes the two task-763 calibration issues:
       - Air+fast-skin JIT prestart capacitance (`13 kJ/m2K` shallow -> `34 kJ/m2K` deep freeze)
         so mild/weekday prestarts delay to 04:45-05:35 AM while deep -38C giant-zone freezes
         still extend >4h per AHU.
       - `P = 200 Pa`-ONLY TOU cooling storage credit (keeps Phoenix low-pressure night/morning
         COP+tariff arbitrage while preventing `ood_b0/phoenix_5` `P = 2000 Pa` fan surges!).
       - Stochastic-convection-safe `0.013 K` steady margin + `B3` cached 2-probe neural MPC +
         `p_2nd` outlier pressure shedding + `B5` exact EOD & tank drain.
  3. `Oracle_AfternoonVacancy`: `V8_CleanAnalytical` + true per-zone permanent afternoon vacancy
       (`hour >= 13.05`, `occ_z == 0` => standby `[200, 340]`, shutting off empty zones & AHUs).
  4. `Oracle_FullDayZoneOcc`  : `V8_CleanAnalytical` + full-day (`06:00-18:55`) true per-zone
       occupancy (`06:00-12:55` empty awaiting-arrival zones held in `[292.8, 298.2]` readiness
       with 0.12 comfort weight; `13:05-18:55` departed zones in `[200, 340]` standby; occupied
       zones weighted by `occ_z / mean_occ`).
  5. `Oracle_Exact1StepPDE`   : `V8_CleanAnalytical` + exact white-box 1-step `sim._solver` PDE
       candidate scoring (`Q^T y + R q_air`), measuring the exact ceiling of 1-step dynamics models.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import tempfile
import time
import uuid
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v8_breakthrough_candidates import V8BreakthroughPolicy
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy, _deviation, _expected_regret_k

PROBE_SCENARIOS = [
    "ood_b4/fairbanks_1",
    "ood_b0/minneapolis_1",
    "ood_b0/phoenix_5",
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_4/singapore_3",
]
PROBE_STEPS = 2592  # 9.0 days: Sun 06:00 -> Week 1 -> 60h Weekend -> Mon + Tue of Week 2!


class V8CleanAnalyticalPolicy(V8BreakthroughPolicy):
    """Refined V8 analytical controller fixing c_zone air-skin timescale, P=200-only TOU, and convection margin."""

    name = "energy_balanced_v8_clean"

    ENABLE_B1_COOL_JIT = True
    ENABLE_B2_HEAT_JIT = True
    ENABLE_B3_DIRECT_NEURAL_MPC = True
    ENABLE_B4_NEURAL_MARGIN_OUTLIER_P = True
    ENABLE_B5_EXACT_EOD_TANK_DRAIN = True
    ENABLE_OCC_AUTODECODE = True

    # P=200 Pa ONLY desert TOU cooling storage (never raises static pressure above 205 Pa!)
    ENABLE_P200_DESERT_TOU = True

    # Calibrated air + fast-wall-skin JIT capacitances (room air reaches setpoint ahead of 4h deep slab!)
    B1_COOL_EFF_PRESSURE_PA = 340.0
    B1_COOL_SAFETY_MULT = 1.08
    B1_COOL_ARRIVAL_BUFFER_K = 0.06

    B2_HEAT_EFF_PRESSURE_PA = 320.0
    B2_HEAT_CAP_PRESSURE_PA = 1650.0
    B2_HEAT_SAFETY_MULT = 1.06
    B2_HEAT_ARRIVAL_BUFFER_K = 0.05
    B2_DEEP_MIN_DEFICIT_K = 14.0
    B2_DEEP_MIN_COLD_DELTA_K = 32.0
    B2_MAX_DEEP_PRESTART_H = 8.5

    # Stochastic-convection-safe steady margin (StochasticConvectionSimulator p=0.1 adds ~0.02 K noise)
    B4_STEADY_START_HOURS = 1.0
    B4_STEADY_BASE_MARGIN_K = 0.013
    B4_STEADY_ERR_GAIN = 0.42
    B4_STEADY_MAX_MARGIN_K = 0.18
    B4_MIN_SIGMA_K = 0.013

    B3_H2_MIN_OVER_K = 0.032
    B3_H2_MIN_OBJ_GAIN_W = 18.0

    # Optional white-box hooks (None in real causal policy; populated ONLY in Colab oracle variants)
    wb_zone_occ: np.ndarray | None = None
    wb_mode: str = ""  # "", "afternoon_vac", "fullday_occ", "exact_pde"
    wb_pde_uncoupled_z: np.ndarray | None = None
    wb_pde_R: np.ndarray | None = None

    def _first_law_heat_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo_goal = float(self.comfort_band[0]) + self.B2_HEAT_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, lo_goal)
        deficit = np.maximum(lo_goal - t_clean, 0.0)
        if not np.any(deficit > 0.05):
            z = np.zeros(self.n_zones, dtype=float)
            return z, z, deficit

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(lo_goal - slab_ref, deficit)

        # Air + fast wall skin capacitance: 12 kJ/m2K for normal weekday overnight drops -> 34 kJ/m2K for 20K+ deep freeze
        depth = np.clip(0.6 * (deficit - 4.0) / 16.0 + 0.4 * (slab_gap - 4.0) / 16.0, 0.0, 1.0)
        c_zone_j_per_k = (12000.0 + 22000.0 * depth) * area + 8500.0 * ua

        t_mid = 0.5 * (t_clean + lo_goal)
        grp_mid = self._group_temperature(t_mid)
        sa_mid = self.MAX_RECIRCULATION * grp_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
        obs_tw = (
            float(np.clip(self.water_target_observed, 295.0, 350.0))
            if np.isfinite(self.water_target_observed)
            else 335.0
        )
        tw_eff = min(self.PREHEAT_TANK_TARGET_K, max(obs_tw, 315.0) + 1.8 * min(max(self._rem_prestart_steps, 1), 20))
        q_water_max = (
            self.WATER_VALVE_CAPACITY
            * math.sqrt(18.0)
            * np.maximum(tw_eff - sa_mid, 0.0)
        )
        max_useful_flow = q_water_max / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0)
        )
        # Include 5 W/m2K slab sink at midpoint temperature minus standby internal gain (2 W/m2)
        q_slab_sink = 3.2 * area * np.maximum(t_mid - slab_ref, 0.0)
        q_env_loss = np.maximum(0.0, ua * np.maximum(t_mid - outside_z, 0.0) + q_slab_sink - 2.0 * area)

        def _steps_at_p(p_pa: float) -> np.ndarray:
            flow = np.minimum(max_flow * math.sqrt(p_pa / self.DESIGN_PRESSURE), max_useful_flow)
            q_hvac = flow * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
            q_net = np.maximum(q_hvac - q_env_loss, 0.25 * q_hvac)
            return (c_zone_j_per_k * deficit) / (300.0 * np.maximum(q_net, 150.0))

        k_eff = _steps_at_p(self.B2_HEAT_EFF_PRESSURE_PA)
        k_cap = _steps_at_p(self.B2_HEAT_CAP_PRESSURE_PA)
        return k_eff, k_cap, deficit

    def _first_law_cool_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, hi_goal)
        excess = np.maximum(t_clean - hi_goal, 0.0)
        if not np.any(excess > 0.04):
            return np.zeros(self.n_zones, dtype=float), excess

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(slab_ref - hi_goal, excess)
        depth = np.clip(0.6 * (excess - 1.5) / 8.0 + 0.4 * (slab_gap - 1.5) / 8.0, 0.0, 1.0)
        c_zone_j_per_k = (12000.0 + 18000.0 * depth) * area + 8000.0 * ua

        t_mid = 0.5 * (t_clean + hi_goal)
        flow_eff = max_flow * math.sqrt(self.B1_COOL_EFF_PRESSURE_PA / self.DESIGN_PRESSURE)
        q_cool = flow_eff * self.AIR_CAPACITY * np.maximum(t_mid - 285.0, 2.5)
        q_slab_gain = 3.0 * area * np.maximum(slab_ref - t_mid, 0.0)
        q_env_gain = np.maximum(0.0, ua * np.maximum(outside_z - t_mid, 0.0) + q_slab_gain + 2.0 * area)
        q_net = np.maximum(q_cool - q_env_gain, 0.28 * q_cool)
        k_eff = (c_zone_j_per_k * excess) / (300.0 * np.maximum(q_net, 150.0))
        return k_eff, excess

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        """Allow desert TOU credit ONLY during daytime or >=04:30 AM, and NEVER to raise pressure >200 Pa."""
        if not self.ENABLE_P200_DESERT_TOU or has_heat or self.forecast is None or not np.isfinite(outside):
            return None
        t_peak = self._peak_outside_est(float(outside))
        if t_peak < self.PEAK_COOL_THRESH_K:
            return None
        if not self.plan_mode and self._cur_hour < 4.5 - 1e-4:
            return None
        return ThermalStorageNeuralMpcPolicy._cooling_storage_v(self, group, t, d, gain, outside, has_heat, low)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])

        # White-box per-zone occupancy oracle modes (Colab probe diagnostic ONLY)
        if mode and not self._standby_all_off and self.wb_zone_occ is not None and self.wb_mode in ("afternoon_vac", "fullday_occ"):
            occ_z = self.wb_zone_occ
            hour = self.step_meta["hour"]
            if np.sum(occ_z) <= 0.0:
                self._standby_all_off = True
                low[:] = standby_min
                high[:] = standby_max
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
                return low, high, mode

            if hour >= 13.05:
                # Permanent afternoon vacancy: no arrivals possible after 12:59!
                vac = occ_z <= 0.0
                if np.any(vac):
                    low = np.where(vac, standby_min, low)
                    high = np.where(vac, standby_max, high)
                    low, high = self._ordered_band(low, high)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
            elif self.wb_mode == "fullday_occ" and hour < 12.25:
                # Morning awaiting-arrival zones: hold gentle readiness band [292.6, 298.4] so arrival recovers in 1-2 steps
                vac = occ_z <= 0.0
                if np.any(vac):
                    low = np.where(vac, np.minimum(low, float(self.comfort_band[0]) - 1.4), low)
                    high = np.where(vac, np.maximum(high, float(self.comfort_band[1]) + 1.4), high)
                    low, high = self._ordered_band(low, high)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()

        return low, high, mode

    def _zone_comfort_weights(self, group: np.ndarray, active_zone: np.ndarray) -> np.ndarray:
        z_weights = active_zone.astype(float)
        if self.wb_zone_occ is not None and self.wb_mode in ("afternoon_vac", "fullday_occ"):
            tot_occ = max(float(np.sum(self.wb_zone_occ)), 1e-9)
            occ_grp = self.wb_zone_occ[group]
            w_exact = (occ_grp / tot_occ) * self.n_zones
            if self.wb_mode == "fullday_occ" and self.step_meta["hour"] < 12.25:
                z_weights = np.where(occ_grp > 0, w_exact, 0.15)
            else:
                z_weights = np.where(active_zone, w_exact, 0.0)
        return z_weights

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        # Also allow per-AHU standby shutoff DURING occupied hours if all zones on this AHU are permanently vacant!
        if self.plan_mode and not self._standby_all_off:
            standby_min = float(self.parameters["standby_minimum"])
            standby_max = float(self.parameters["standby_maximum"])
            if np.all(low[group] <= standby_min + 1.0) and np.all(high[group] >= standby_max - 1.0):
                return self._off(group, outside)
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t = temperature[group]
        lo, hi = low[group], high[group]
        cap = np.maximum(max_flow[group], 0.01)
        d_ref = free[group]
        g_ref = np.maximum(self.theta[group, 5], 1e-6)
        d, gain = self._group_neural_linearization(group, t, d_ref, g_ref, cap)

        inside = float(np.average(t, weights=self.zone_area[group]))
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo - t - d) * 1000.0 / gain
        heat_flow = np.maximum(heat, 0.0) / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5)
        )
        has_heat = bool(np.any(heat_flow > 0.0))
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

        # CRITICAL FIX: Size static pressure (`needed_p`) ONLY against actual `hi` (297 K), NEVER against `TOU_T_FLOOR` (294.2 K)!
        cooling_req = np.maximum(t + d - hi, 0.0) * 1000.0 / gain
        if storage_v is not None:
            hi_tou = np.minimum(hi, np.maximum(self.TOU_T_FLOOR, t + d - self.TOU_MAX_STEP_DROP))
            cooling_tou = np.maximum(t + d - hi_tou, 0.0) * 1000.0 / gain
        else:
            hi_tou = hi
            cooling_tou = cooling_req
        has_cool = bool(np.any(cooling_tou > 0.0))

        def _needed_for(sa, cool_arr, hi_arr):
            if has_cool:
                cool_gap = hi_arr - sa
                cf = np.where(
                    cool_gap > 0.10, cool_arr / (self.AIR_CAPACITY * np.maximum(cool_gap, 0.10)), 0.0
                )
            else:
                cf = None
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
                hf = np.minimum(
                    heat_flow, wh / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
                )
            else:
                hf = None
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            if cf is not None:
                return cf
            if hf is not None:
                return hf
            return np.zeros((sa.shape[0], group.size), dtype=float)

        def _second_max_pressure(need_arr: np.ndarray) -> np.ndarray:
            if group.size < 2:
                return np.full(need_arr.shape[0], 200.0, dtype=float)
            ratios = need_arr / cap
            part = np.partition(ratios, group.size - 2, axis=1)[:, group.size - 2]
            return np.clip(self.DESIGN_PRESSURE * (part ** 2), 200.0, 2000.0)

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        # Static pressure sized strictly from real boundary requirement `cooling_req`, NOT `TOU_T_FLOOR`!
        needed_p0 = _needed_for(sa0, cooling_req, hi)
        needed_d0 = _needed_for(sa0, cooling_tou, hi_tou)
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(needed_p0 / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd0 = _second_max_pressure(needed_p0)

        mid = np.flatnonzero(full0 > 320.0)
        small = np.flatnonzero(full0 > 215.0)
        shed = np.flatnonzero(full0 > 400.0)
        hi_mid = np.flatnonzero(full0 > 270.0)
        deep_shed = np.flatnonzero(full0 > 550.0)
        out_sh = np.flatnonzero((full0 > p2nd0 + 45.0) & (full0 > 245.0))
        idx = np.r_[np.arange(len(sp)), mid, small, shed, hi_mid, deep_shed, out_sh]
        p_mode = np.r_[
            np.zeros(len(sp), dtype=int),
            np.ones(len(mid), dtype=int),
            np.full(len(small), 2),
            np.full(len(shed), 3),
            np.full(len(hi_mid), 4),
            np.full(len(deep_shed), 5),
            np.full(len(out_sh), 6),
        ]

        def _apply_pmode(m_arr, f_arr, p2_arr):
            return np.where(
                m_arr == 1,
                np.maximum(200.0, 0.55 * f_arr),
                np.where(
                    m_arr == 2,
                    200.0,
                    np.where(
                        m_arr == 3,
                        np.maximum(200.0, 0.35 * f_arr),
                        np.where(
                            m_arr == 4,
                            np.maximum(200.0, 0.75 * f_arr),
                            np.where(
                                m_arr == 5,
                                np.maximum(200.0, 0.22 * f_arr),
                                np.where(m_arr == 6, np.maximum(200.0, p2_arr * 1.03), f_arr),
                            ),
                        ),
                    ),
                ),
            )

        sp, rec, needed_d, full, p2nd = sp[idx], rec[idx], needed_d0[idx], full0[idx], p2nd0[idx]
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        # Only open dampers for TOU precooling on low-pressure (p <= 210 Pa) candidates!
        needed_p = needed_p0[idx]
        need_eff = np.where((p <= 210.0)[:, None], needed_d, needed_p)
        damp = np.clip(need_eff / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed_p = _needed_for(sa, cooling_req, hi)
        needed_d = _needed_for(sa, cooling_tou, hi_tou)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed_p / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd = _second_max_pressure(needed_p)
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        need_eff = np.where((p <= 210.0)[:, None], needed_d, needed_p)
        damp = np.clip(need_eff / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        mixed = rec * (np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow * self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 0.5)
        q = np.minimum(
            np.maximum(heat + g * (lo - sa), 0.0),
            np.minimum(
                g * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0),
            ),
        )
        throttle = np.flatnonzero(np.max(q / kv, axis=1) > math.sqrt(10.0))
        if throttle.size:
            idx_t = np.r_[np.arange(len(p)), throttle]
            q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.0) * kv[throttle])))
            sp, rec, mixed, sa, p, damp, g, kv, p_mode = (
                v[idx_t] for v in (sp, rec, mixed, sa, p, damp, g, kv, p_mode)
            )

        predicted = (t + d + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
        flow_sum = g.sum(axis=1) / self.AIR_CAPACITY
        fan = flow_sum * p * (2.0 - rec) / 0.9
        chiller = flow_sum * self.AIR_CAPACITY * np.maximum(mixed - sa[:, 0], 0.0) / 3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        q_sum = q.sum(axis=1)
        power = fan + chiller + gr * q_sum
        vsdp = q / kv
        power += vsdp.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vsdp.max(axis=1) ** 2, 20.0) / 0.98

        # Credit TOU cooling storage ONLY on low-pressure (p <= 210 Pa) candidates!
        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.TOU_T_FLOOR
            t_free = t + d
            cool_stored_k = np.maximum(np.maximum(t_free, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = np.where(p <= 210.0, (cool_stored_k * storage_v).sum(axis=1), 0.0)
        else:
            credit_on = None

        defight_pen = None
        if np.isfinite(outside) and outside < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * outside
            if mixed_070 <= float(np.min(hi)) - 2.2:
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (chiller > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and not np.all(fighting):
                    self.v8_b1_defight_steps += 1
                    extra_cold_w = flow_sum * self.AIR_CAPACITY * np.maximum(mixed_070 - sa[:, 0], 0.0)
                    defight_pen = np.where(fighting, 0.85 * gr * extra_cold_w, 0.0)

        standby_min = float(self.parameters["standby_minimum"])
        active_zone = low[group] > standby_min + 1.0
        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and bool(np.any(active_zone))
        )
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)

        # Zone weights (1.0 in standard causal policy; overridden by `_zone_comfort_weights` in Bayes/Oracle policies)
        z_weights = self._zone_comfort_weights(group, active_zone) if occupied_band else active_zone.astype(float)

        if occupied_band:
            c_lo = np.where(
                active_zone,
                np.minimum(low[group], self.comfort_band[0]) + np.maximum(low[group] - self._base_band_low[group], 0.0),
                standby_min,
            )
            c_hi = np.where(
                active_zone,
                np.maximum(high[group], self.comfort_band[1]) - np.maximum(self._base_band_high[group] - high[group], 0.0),
                float(self.parameters["standby_maximum"]),
            )
            min_sig = self.B4_MIN_SIGMA_K
            base_sigma = min_sig + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], min_sig, 0.25)
            kappa = self._eod_kappa()
            shadow = kappa * s1_unit
            obj = power + shadow * (_expected_regret_k(predicted, c_lo, c_hi, scale) * z_weights).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            off_pred_1 = t + self.off_prediction[group, 0]
            if self.wb_mode == "exact_pde" and self.wb_pde_uncoupled_z is not None:
                off_pred_1 = self.wb_pde_uncoupled_z[group]
            off_objective = float(
                shadow * (_expected_regret_k(off_pred_1, c_lo, c_hi, scale_off) * z_weights).sum()
            )
        else:
            if (
                not self.plan_mode
                and not self.is_arrival_step
                and self._rem_prestart_steps >= 3
                and not np.any(self._zone_prestart_urgent[group])
            ):
                urg_mult = 1.85 + 2.65 * max(0.0, (8.0 - min(self._rem_prestart_steps, 8)) / 5.0)
                shadow = urg_mult * s1_unit
            else:
                shadow = float(self.parameters["comfort_cost"])
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            off = _deviation(t + self.off_prediction[group, 0], lo, hi)
            off_objective = float(shadow * (off + 2.0 * off ** 2).sum())

        # --- Exact PDE 1-step white-box evaluation OR B3 Neural Top-K Re-Scoring ---
        if (
            self.wb_mode == "exact_pde"
            and self.wb_pde_uncoupled_z is not None
            and self.wb_pde_R is not None
            and len(obj) > 1
        ):
            # Exact Woodbury subblock on this AHU group: (I + diag(g) R_gg) q_air = g (sa - y_g - R_gg q_rh)
            y_g = self.wb_pde_uncoupled_z[group]
            r_gg = self.wb_pde_R[np.ix_(group, group)]
            eye_g = np.eye(group.size, dtype=float)
            pred_pde = np.empty_like(predicted)
            for ci in range(len(obj)):
                g_c = g[ci]
                q_c = q[ci]
                sa_c = sa[ci]
                y_rh = y_g + r_gg @ q_c
                q_air = np.linalg.solve(eye_g + g_c[:, None] * r_gg, g_c * (sa_c - y_rh))
                pred_pde[ci] = y_rh + r_gg @ q_air
            predicted = pred_pde
            if occupied_band:
                # Zero sensor uncertainty scale since PDE prediction is exact (only ~0.012 K convection shuffle remains)
                sc_pde = np.full(group.size, 0.008, dtype=float)
                obj = power + shadow * (_expected_regret_k(pred_pde, c_lo, c_hi, sc_pde) * z_weights).sum(axis=1)
            else:
                v_p = _deviation(pred_pde, lo, hi)
                obj = power + shadow * (v_p + 2.0 * v_p ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
        elif (
            self.ENABLE_B3_DIRECT_NEURAL_MPC
            and not self._in_plain_choice
            and self.history
            and self.off_x is not None
            and self.step_count >= 8
            and (occupied_band or self.is_arrival_step)
            and len(obj) > 1
        ):
            n_cand = len(obj)
            k_top = min(6, n_cand)
            picks = [np.argpartition(obj, k_top - 1)[:k_top]]
            n_orig = min(self.ORIGINAL_POINT_COUNT, n_cand)
            picks.append(np.array([int(np.argmin(obj[:n_orig]))], dtype=int))
            low_p = np.flatnonzero(p <= 205.0)
            if low_p.size:
                kp = min(4, low_p.size)
                picks.append(low_p[np.argpartition(obj[low_p], kp - 1)[:kp]])
            mod_p = np.flatnonzero((p > 205.0) & (p <= 450.0))
            if mod_p.size:
                km = min(3, mod_p.size)
                picks.append(mod_p[np.argpartition(obj[mod_p], km - 1)[:km]])
            k_idx = np.unique(np.concatenate(picks))

            prev_off = self.history[-1]["conductance"][group] == 0
            sa_k = np.broadcast_to(sa[k_idx], (k_idx.size, group.size))
            pred_nn = self._condition(
                self.off_x[group],
                t,
                self.ref_drift[group],
                self.arx_drift[group],
                self.ref_gain[group],
                self.arx_gain[group],
                g[k_idx],
                sa_k,
                q[k_idx],
                prev_off,
            )
            if np.all(np.isfinite(pred_nn)):
                self.v8_b3_neural_rescored_groups += 1
                predicted = predicted.copy()
                predicted[k_idx] = pred_nn
                if occupied_band:
                    obj_nn = power[k_idx] + shadow * (
                        _expected_regret_k(pred_nn, c_lo, c_hi, scale) * z_weights
                    ).sum(axis=1)
                else:
                    v_nn = _deviation(pred_nn, lo, hi)
                    obj_nn = power[k_idx] + shadow * (v_nn + 2.0 * v_nn ** 2).sum(axis=1)
                if credit_on is not None:
                    obj_nn = obj_nn - credit_on[k_idx]
                if defight_pen is not None:
                    obj_nn = obj_nn + defight_pen[k_idx]

                floor_unscored = float(np.max(obj_nn)) + 1e5
                obj_new = np.maximum(obj, floor_unscored)
                obj_new[k_idx] = obj_nn
                obj = obj_new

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


REMOTE_WORKER = r'''
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, math, multiprocessing, os, random, sys, time
from pathlib import Path
import pandas as pd

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"

WORK = Path("/content/work")
sys.path.insert(0, str(WORK))

import numpy as np
from experiments import diag_v3_worker as diag
from experiments import v8_whitebox_oracle_probe as wb
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy

diag.remote_setup()


def compute_uncoupled_zone_temps_and_R(sim, policy):
    """Compute exact 1-step zero-HVAC zone temperatures `Q^T y` and response matrix `R` without mutating `sim`."""
    b = sim.building
    solver = sim._solver
    ts = sim.current_timestamp
    ambient = sim._weather_controller.get_current_temp(ts)
    h_conv = sim._weather_controller.get_air_convection_coefficient(ts)
    room_dict = b.room_dict

    # Save input_q and mass_temp so zero mutation leaks into sim.step!
    orig_input_q = b.input_q.copy()
    orig_mass = None if solver._mass_temp is None else solver._mass_temp.copy()
    try:
        b.input_q.fill(0.0)
        if sim._internal_gain_w_per_m2 > 0.0:
            frac = 1.0 if sim.hvac.is_comfort_mode(ts) else sim._internal_gain_standby_fraction
            w_cv = sim._internal_gain_w_per_m2 * ((b.cv_size_cm / 100.0) ** 2) * frac
            for zname, coords in room_dict.items():
                if zname not in ("exterior_space", "interior_wall"):
                    b.apply_thermal_power_zone(zname, w_cv * len(coords))
        if sim._occupancy is not None and sim._occupant_sensible_heat_w > 0.0:
            t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
            for zname, coords in room_dict.items():
                if zname not in ("exterior_space", "interior_wall"):
                    occ = sim._occupancy.average_zone_occupancy(zname, ts, t_end)
                    rows, cols = np.transpose(coords)
                    cur_q = float(b.input_q[rows, cols].sum())
                    b.apply_thermal_power_zone(zname, cur_q + occ * sim._occupant_sensible_heat_w)

        n_vav = len(sim._coupled_vavs)
        zero_g = np.zeros(n_vav, dtype=float)
        zero_sa = np.full(n_vav, ambient, dtype=float)
        field_y = solver.solve(
            b.temp, b.input_q, ambient, h_conv, sim._time_step_sec,
            air_side_conductance=zero_g, supply_temperature=zero_sa,
        )
        vav_to_idx = {vid: idx for idx, vid in enumerate(sim._coupled_vavs)}
        order = [vav_to_idx[zid] for zid in policy.zone_ids]
        y_vav = sim._air_side_sensed.T @ field_y.reshape(-1)
        y_pol = y_vav[order]
        R_pol = solver._sensed_response[np.ix_(order, order)]
        return y_pol, R_pol
    finally:
        b.input_q[:] = orig_input_q
        if orig_mass is not None and solver._mass_temp is not None:
            solver._mass_temp[:] = orig_mass


def get_true_zone_occ(sim, policy) -> np.ndarray:
    ts = sim.current_timestamp
    t_end = ts + pd.Timedelta(sim._time_step_sec, unit="s")
    out = np.zeros(policy.n_zones, dtype=float)
    if sim._occupancy is None:
        return out
    for i, zid in enumerate(policy.zone_ids):
        rname = sim.hvac.get_zones_for_vav(zid)[0]
        out[i] = float(sim._occupancy.average_zone_occupancy(rname, ts, t_end))
    return out


def run_task(variant: str, scenario: str, steps: int, out_dir_str: str) -> str:
    from smart_buildings import evaluate as ev

    out_dir = Path(out_dir_str)
    fname = f"{variant}__{scenario.replace('/', '__')}.json"
    dest = out_dir / fname
    if dest.exists():
        return fname

    folder = diag.pair_directory(scenario) if scenario.startswith("ood_") else (diag.TRAIN / scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    cls = ThermalStorageNeuralMpcPolicy if variant == "V7_Baseline" else wb.V8CleanAnalyticalPolicy
    policy = ev.initialize_policy(cls, meta, spec)
    if variant == "Oracle_AfternoonVacancy":
        policy.wb_mode = "afternoon_vac"
    elif variant == "Oracle_FullDayZoneOcc":
        policy.wb_mode = "fullday_occ"
    elif variant == "Oracle_Exact1StepPDE":
        policy.wb_mode = "exact_pde"

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []

    for i in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        if variant in ("Oracle_AfternoonVacancy", "Oracle_FullDayZoneOcc"):
            policy.wb_zone_occ = get_true_zone_occ(sim, policy)
        elif variant == "Oracle_Exact1StepPDE":
            # Observe exact current zone temp (0 delay) + exact 1-step PDE operator
            z_map = before
            obs = obs.copy()
            for zi, zid in enumerate(policy.zone_ids):
                rname = sim.hvac.get_zones_for_vav(zid)[0]
                idx_obs = policy.zone_obs[zi]
                norm = policy.obs_norm.get("zone_air_temperature_sensor", {})
                if norm and not (150.0 < float(obs[idx_obs]) < 450.0):
                    mean = float(norm.get("sample_mean", 295.0))
                    std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 25.0))))
                    obs[idx_obs] = (z_map[rname] - mean) / max(std, 1e-9)
                else:
                    obs[idx_obs] = z_map[rname]
            policy.parameters["observation_delay"] = 0
            y_pol, R_pol = compute_uncoupled_zone_temps_and_R(sim, policy)
            policy.wb_pde_uncoupled_z = y_pol
            policy.wb_pde_R = R_pol

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        plant.start()
        obs, reward, done, truncated, _ = env.step(ev.validate_action(raw, spec))
        info, rr = env.get_reward_info_and_response()
        c = -0.6 * float(rr.normalized_productivity_regret)
        en = 0.2 * float(rr.normalized_energy_cost)
        cb = 0.2 * float(rr.normalized_carbon_emission)
        tot = -float(reward)

        n_on = plant.record(fn, info, before, outside, en + cb)
        graded = sim.hvac.schedule._localize_or_convert_timezone(sim.current_timestamp)
        comfort.record(
            local, graded, sim.hvac.is_comfort_mode(sim.current_timestamp),
            info, reward, c, en + cb, n_on, before,
        )
        comfort.daily[local.date()][diag.bucket(minute)].update(energy_loss=en, carbon_loss=cb)

        total_loss += tot
        comfort_loss += c
        energy_loss += en
        carbon_loss += cb

    subsystems, control = plant.result(steps)
    control["ahu_on_frac_all"] = control["on_ahu_steps"] / max(1, steps * len(plant.ahus))
    comfort_res, buckets, _, _, _ = comfort.result(steps)
    arr_ms = np.asarray(step_ms, dtype=float)

    payload = dict(
        variant=variant,
        scenario=scenario,
        steps=steps,
        score=dict(
            total_score=total_loss / steps,
            comfort_score=comfort_loss / steps,
            energy_score=energy_loss / steps,
            carbon_score=carbon_loss / steps,
        ),
        comfort=comfort_res,
        subsystems=subsystems,
        control=control,
        time_of_day=buckets,
        policy_mean_ms=float(np.mean(arr_ms)),
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(dest)
    return fname


def main():
    plan_path = Path(sys.argv[1])
    plan = json.loads(plan_path.read_text())
    out_dir = plan_path.parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = plan["tasks"]
    steps = int(plan["steps"])

    for sc in sorted({sc for _, sc in tasks if sc.startswith("ood_")}):
        diag.pair_directory(sc)

    workers = min(len(tasks), max(1, (os.cpu_count() or 4)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_task, v, s, steps, str(out_dir)): (v, s) for v, s in tasks}
        for fut in as_completed(futs):
            v, s = futs[fut]
            fname = fut.result()
            d = json.loads((out_dir / fname).read_text())
            print(f"DONE {v} {s} tot={d['score']['total_score']:.6f} comf={d['score']['comfort_score']:.6f}", flush=True)
    print("SHARD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
'''


def episode_fname(variant: str, scenario: str) -> str:
    return f"{variant}__{scenario.replace('/', '__')}.json"


def run_shard(session: str, tasks: list[tuple[str, str]], steps: int, ep_dir: Path) -> None:
    from experiments.v8_colab_utils import bootstrap_session, cli, read_json, retry
    retry(lambda: bootstrap_session(session, timeout=160))
    remote_stage = "/content/work/v8_wb"
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "v8_wb_bundle.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
            zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
            zf.write(ROOT / "experiments/v8_breakthrough_candidates.py", "experiments/v8_breakthrough_candidates.py")
            zf.write(ROOT / "experiments/v8_whitebox_oracle_probe.py", "experiments/v8_whitebox_oracle_probe.py")
            zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
            zf.writestr("v8_wb/worker.py", REMOTE_WORKER)
            zf.writestr("v8_wb/plan.json", json.dumps({"tasks": tasks, "steps": steps}))
        retry(lambda: cli("upload", "-s", session, zpath, "/content/v8_wb_bundle.zip"))

    launch = f"""
import os, subprocess, sys, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v8_wb_bundle.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
stage = p / 'v8_wb'
(stage / 'out').mkdir(parents=True, exist_ok=True)
for old in ('exit.code', 'exit.tmp'):
    if (stage / old).exists():
        (stage / old).unlink()
cmd = f"{{sys.executable}} -Bu {remote_stage}/worker.py {remote_stage}/plan.json; echo $? > {remote_stage}/exit.tmp && mv {remote_stage}/exit.tmp {remote_stage}/exit.code"
with (stage / 'worker.log').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', cmd], cwd=p, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1'),
                            start_new_session=True)
print('LAUNCHED', proc.pid)
"""
    ack = retry(lambda: cli("exec", "-s", session, "--timeout", "45", code=launch, timeout=70))
    if "LAUNCHED" not in ack:
        raise RuntimeError(f"{session}: launch failed: {ack}")
    print(f"[{session}] {ack.strip()} ({len(tasks)} tasks)", flush=True)

    pending = {episode_fname(v, s) for v, s in tasks}
    deadline = time.monotonic() + 2 * 3600
    while time.monotonic() < deadline:
        out_names = set(retry(lambda: cli("ls", "-s", session, f"{remote_stage}/out")).splitlines())
        for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
            local_dest = ep_dir / fname
            tmp_dest = ep_dir / (fname + ".part")
            retry(lambda f=fname, td=tmp_dest: cli("download", "-s", session, f"{remote_stage}/out/{f}", td))
            data = read_json(tmp_dest)
            tmp_dest.replace(local_dest)
            pending.remove(fname)
            print(
                f"[{session}] saved {fname} tot={data['score']['total_score']:.6f} "
                f"comf={data['score']['comfort_score']:.6f} rem={len(pending)}",
                flush=True,
            )
        stage_names = set(retry(lambda: cli("ls", "-s", session, remote_stage)).splitlines())
        if "exit.code" in stage_names:
            rc = retry(
                lambda: cli(
                    "exec", "-s", session, "--timeout", "25",
                    code=f"from pathlib import Path; print(Path('{remote_stage}/exit.code').read_text().strip())",
                    timeout=50,
                )
            ).strip()
            out_names = set(retry(lambda: cli("ls", "-s", session, f"{remote_stage}/out")).splitlines())
            for fname in sorted(pending & {n for n in out_names if n.endswith(".json")}):
                local_dest = ep_dir / fname
                tmp_dest = ep_dir / (fname + ".part")
                retry(lambda f=fname, td=tmp_dest: cli("download", "-s", session, f"{remote_stage}/out/{f}", td))
                tmp_dest.replace(local_dest)
                pending.remove(fname)
            if rc != "0" or pending:
                log_tail = retry(
                    lambda: cli(
                        "exec", "-s", session, "--timeout", "30",
                        code=f"from pathlib import Path; print(Path('{remote_stage}/worker.log').read_text()[-4000:])",
                        timeout=55,
                    )
                )
                raise RuntimeError(f"{session}: worker rc={rc}, pending={len(pending)}:\n{log_tail}")
            break
        time.sleep(12)
    else:
        raise TimeoutError(f"{session}: timed out")


def main():
    from experiments.v8_colab_utils import account, cli, mock_verify_policy, read_json, stop_session
    mock_verify_policy(V8CleanAnalyticalPolicy)
    print("[local-mock] V8CleanAnalyticalPolicy verified (0 simulator).", flush=True)

    variants = [
        "V7_Baseline",
        "V8_CleanAnalytical",
        "Oracle_AfternoonVacancy",
        "Oracle_FullDayZoneOcc",
        "Oracle_Exact1StepPDE",
    ]
    stage_dir = ROOT / "results/v8_whitebox_probe"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    all_tasks = [
        (v, sc)
        for sc in PROBE_SCENARIOS
        for v in variants
        if not (ep_dir / episode_fname(v, sc)).exists()
    ]
    print(f"[whitebox-probe] Pending tasks: {len(all_tasks)} (steps={PROBE_STEPS})", flush=True)

    if all_tasks:
        before = account()
        print("[before]", before, flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        t0 = time.monotonic()
        try:
            for i in range(min(3, len(all_tasks))):
                sname = f"sbv8wb_{run_tag}_{i+1}"
                attempted.append(sname)
                print(cli("new", "-s", sname, "--high-mem", timeout=180), flush=True)
                active.append(sname)

            shards = [all_tasks[i :: len(active)] for i in range(len(active))]
            errors = []
            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futs = {
                    pool.submit(run_shard, sname, shard, PROBE_STEPS, ep_dir): sname
                    for sname, shard in zip(active, shards)
                    if shard
                }
                for fut in as_completed(futs):
                    sname = futs[fut]
                    try:
                        fut.result()
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{sname}: {exc}")
                    finally:
                        try:
                            stop_session(sname)
                        except Exception:
                            pass
            if errors:
                raise RuntimeError("Shard errors:\n" + "\n".join(errors))
            print(f"[whitebox-probe] Completed {len(all_tasks)} tasks in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception:
                    pass
            after = account()
            print("[after]", after, flush=True)

    # Summarize
    table = {}
    for v in variants:
        tr, od, al, cf = [], [], [], []
        per_sc = {}
        for sc in PROBE_SCENARIOS:
            p = ep_dir / episode_fname(v, sc)
            if not p.exists():
                continue
            d = read_json(p)
            val = float(d["score"]["total_score"])
            per_sc[sc] = val
            al.append(val)
            (od if sc.startswith("ood_") else tr).append(val)
            cf.append(float(d["score"]["comfort_score"]))
        kp = 0.676 * fmean(tr) + 0.324 * fmean(od)
        table[v] = dict(proxy=kp, train=fmean(tr), ood=fmean(od), comf=fmean(cf), per_scenario=per_sc)

    b_kp = table["V7_Baseline"]["proxy"]
    print("\n================ 9-DAY WHITE-BOX & CLEAN V8 SUMMARY ================", flush=True)
    for v in variants:
        r = table[v]
        print(
            f"{v:26s} | proxy={r['proxy']:.6f} ({100*(r['proxy']-b_kp)/b_kp:+.2f}%) | "
            f"train={r['train']:.6f} | ood={r['ood']:.6f} | comf={r['comf']:.5f}",
            flush=True,
        )
    for sc in PROBE_SCENARIOS:
        bv = table["V7_Baseline"]["per_scenario"][sc]
        row_s = " | ".join(
            f"{v.replace('Oracle_', 'Orc_').replace('V8_', '')}={100*(table[v]['per_scenario'][sc]-bv)/bv:+.2f}%"
            for v in variants[1:]
        )
        print(f"  {sc:30s} V7={bv:.6f} | {row_s}", flush=True)
    (stage_dir / "summary.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
