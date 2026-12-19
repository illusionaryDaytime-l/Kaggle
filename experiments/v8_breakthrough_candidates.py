"""V8 First-Law & Direct Neural-Ensemble MPC Breakthrough Candidates.

Designed from 40-episode 30-day diagnostics and exact simulator PDEs:
- B1 (Zero-TOU + First-Law JIT Cooling Prestart + Sub-285K Free Economizer + De-Fighting):
  Eliminates counterproductive 03:00-12:00 `TOU_T_FLOOR=294.2 K` overcooling everywhere (including
  desert scenarios), delays unoccupied chiller prestart until each AHU's exact physical pull-down
  window (while allowing up to 6.5h low-pressure pull-down on giant DEFAULT_RANGES zones), and
  unlocks sub-285 K 0-chiller economizer cooling.
- B2 (Per-AHU First-Law Slab-Coupled JIT Heating Prestart + Deep-Freeze Sunday Extension):
  Replaces V5/V7's 02:00 AM heuristic `advisor_pre_v3` + latched `AHU_STARVED` + `shadow=65,000 W/K`
  with exact areal-capacitance (`air + wall + slab`) energy-balance recovery timing per zone/AHU:
    * Normal/weekday nights delay AHU & boiler startup from 02:00 AM to exact JIT step (~04:30-05:30 AM)
      and run at low static pressure (`P = 200-350 Pa`) with calibrated prestart shadow pricing.
    * Deep-frozen giant/starved zones (`deficit >= 9.5 K`, `cold_delta >= 25 K`) can start up to
      10.0h early (Sunday evening) ONLY on the specific starved AHU, keeping non-starved AHUs 100% OFF.
- B3 (Direct Batched 2-Probe Neural-Ensemble MPC + Top-K Exact Neural Re-Scoring + Power-Aware H2):
  Linearizes `(d_nn, gain_nn)` per AHU group in 1 batched 3-member neural call so all ~160 candidates
  are generated with 0.0020 K-MAE neural-consistent drift & gain, then re-scores top-14 diverse
  candidates directly with `self._condition(...)` and applies symmetric two-way neural refinement.
- B4 (Neural-Calibrated Steady Band Margin + Second-Max Outlier-Zone Pressure Shedding):
  Replaces V1's 0.04 K `reference_prefit_error` margin with 0.004 K-base neural uncertainty margin
  from `elapsed >= 0.75h`, and adds `p_2nd` (second-most-demanding zone static pressure) + fine
  low-pressure tiers `[200, 0.22*full, 0.35*full, 0.55*full, 0.75*full, p_2nd, full]` so 1 giant
  zone never forces an AHU to 2000 Pa unless the neural objective justifies the multi-zone fan toll.
- B5 (Exact Finite-Horizon EOD Bellman Decay + Multi-Step Neural Trajectory Coast + Friday Tank Drain):
  Replaces infinite-horizon `phys_kappa=4.0` with exact finite-horizon geometric Bellman retention
  `kappa(K_rem) = phys_kappa * (1 - 0.75**K_rem)` (`-> 1.00` on 18:50), verifies exact `[OFF]*K_rem`
  vs `[choice]*K_rem` multi-step neural rollouts in the final 35 minutes, and drains stored boiler
  tank heat before weekday closing and 60h Friday weekends.
"""
from __future__ import annotations

import math
import numpy as np

from policies.energy_balanced_v7 import (
    ThermalStorageNeuralMpcPolicy,
    _deviation,
    _expected_regret_k,
    features38,
    heating_target_increment,
    observer_frame,
    zone_features,
)


class V8BreakthroughPolicy(ThermalStorageNeuralMpcPolicy):
    """Modular V8 policy supporting orthogonal ablation of B1..B5 (all False => bit-exact V7)."""

    name = "energy_balanced_v8"

    ENABLE_B1_COOL_JIT = False
    ENABLE_B2_HEAT_JIT = False
    ENABLE_B3_DIRECT_NEURAL_MPC = False
    ENABLE_B4_NEURAL_MARGIN_OUTLIER_P = False
    ENABLE_B5_EXACT_EOD_TANK_DRAIN = False
    ENABLE_OCC_AUTODECODE = False

    # B1 cooling prestart parameters
    B1_MAX_COOL_PRESTART_H = 6.5
    B1_COOL_ARRIVAL_BUFFER_K = 0.06
    B1_COOL_EFF_PRESSURE_PA = 360.0
    B1_COOL_SAFETY_MULT = 1.15

    # B2 heating prestart parameters
    B2_MAX_DEEP_PRESTART_H = 10.0
    B2_NORMAL_PRESTART_H = 4.0
    B2_HEAT_ARRIVAL_BUFFER_K = 0.05
    B2_HEAT_EFF_PRESSURE_PA = 300.0
    B2_HEAT_CAP_PRESSURE_PA = 1600.0
    B2_HEAT_SAFETY_MULT = 1.12
    B2_DEEP_MIN_DEFICIT_K = 9.0
    B2_DEEP_MIN_COLD_DELTA_K = 24.0

    # B3 direct neural MPC parameters
    B3_TOPK_NEURAL = 14
    B3_PROBE_FLOW_FRAC = 0.22
    B3_PROBE_POWER_KW = 3.5
    B3_H2_RELAX_PASSES = 2
    B3_H2_MIN_OVER_K = 0.022
    B3_H2_MAX_RELAX_K = 0.45
    B3_H2_MIN_OBJ_GAIN_W = 10.0

    # B4 steady margin & pressure grid parameters
    B4_STEADY_START_HOURS = 0.75
    B4_STEADY_BASE_MARGIN_K = 0.004
    B4_STEADY_ERR_GAIN = 0.26
    B4_STEADY_MAX_MARGIN_K = 0.14

    # B5 EOD & tank drain parameters
    B5_RETENTION_RHO = 0.75
    B5_EOD_TRAJ_STEPS = 7
    B5_EOD_MAX_DEV_K = 0.80
    B5_EOD_MIN_SAVING_WSTEPS = 25.0

    def reset(self):
        super().reset()
        self.off_x = None
        self.off_prediction = np.zeros((self.n_zones, 3), dtype=float)
        self.off_std = np.full(self.n_zones, 0.02, dtype=float)
        self._occ_norm_c = 0.0
        self._cur_dow = 0
        self._rem_prestart_steps = 999
        self._zone_prestart_urgent = np.zeros(self.n_zones, dtype=bool)
        self._in_steady_calm = False
        self._in_plain_choice = False
        self._nn_lin_step = -1
        self._nn_lin_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        # Diagnostics
        self.v8_b1_cool_jit_active_steps = 0
        self.v8_b1_cool_jit_suppressed_steps = 0
        self.v8_b1_sub285_econ_steps = 0
        self.v8_b1_defight_steps = 0
        self.v8_b2_heat_jit_active_steps = 0
        self.v8_b2_heat_jit_suppressed_steps = 0
        self.v8_b2_deep_sunday_steps = 0
        self.v8_b2_ahu_standby_skips = 0
        self.v8_b3_neural_rescored_groups = 0
        self.v8_b3_veto_spikes = 0
        self.v8_b3_relax_choices = 0
        self.v8_b4_p2nd_choices = 0
        self.v8_b5_eod_coast_steps = 0
        self.v8_b5_tank_drain_steps = 0

    def _decode_occupants(self, raw_occ: float) -> float:
        if not math.isfinite(raw_occ):
            return 0.0
        if -0.9999 < raw_occ < -1e-4:
            c_imp = round(-raw_occ / max(1.0 + raw_occ, 1e-6))
            if c_imp > self._occ_norm_c:
                self._occ_norm_c = float(c_imp)
        if self._occ_norm_c > 0.0:
            val = raw_occ * (self._occ_norm_c + 1.0) + self._occ_norm_c
            return max(0.0, float(round(val)) if abs(val - round(val)) < 0.05 else float(val))
        return max(0.0, float(raw_occ))

    def get_action(self, obs):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        sine = self.field_index.get("dow_sin_000")
        cosine = self.field_index.get("dow_cos_000")
        if sine is not None and cosine is not None and np.isfinite(obs_arr[[sine, cosine]]).all():
            self._cur_dow = (
                int(round((math.atan2(obs_arr[sine], obs_arr[cosine]) % (2.0 * math.pi)) * 7.0 / (2.0 * math.pi)))
                % 7
            )
        if self.ENABLE_OCC_AUTODECODE and self.occupancy_index is not None:
            dec = self._decode_occupants(float(obs_arr[self.occupancy_index]))
            if dec != float(obs_arr[self.occupancy_index]):
                obs_arr = obs_arr.copy()
                obs_arr[self.occupancy_index] = dec
        return super().get_action(obs_arr)

    def _ensure_neural_off_features(self, obs: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Populate `self.off_x` and `self.off_prediction` if parent skipped due to `_standby_all_off`."""
        outside = np.array(
            [self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs]
        )[self.zone_ahu]
        if self.off_x is not None and not self._standby_all_off:
            return outside
        m = self.step_meta
        zero = np.zeros_like(t)
        cmd = dict(
            outside=outside,
            conductance=zero,
            reheat=zero,
            supply=outside,
            slow=self.slow_temperature,
            slab_fast=self.slab_fast,
            slab_slow=self.slab_slow,
        )
        frame = observer_frame(
            self,
            t,
            cmd,
            self.history[-1] if self.history else None,
            t - self.arx_observed if self.arx_observed is not None else zero,
            m,
        )
        self.off_x = features38(
            zone_features(frame, self.forecast),
            m["water_k"],
            m["occ_total"] / max(1.0, self.max_obs_occ),
        )
        prediction = self.net.dynamics(self.off_x, self.zone_ahu)
        self.off_prediction, self.off_std = prediction[:, :3], prediction[:, 3]
        self.ref_drift = frame["ref_free_drift"]
        self.arx_drift = frame["arx_pred"] - t
        self.ref_gain = self.reference_observer.theta[:, 5]
        self.arx_gain = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
        return outside

    def _effective_ua_w_per_k(self) -> np.ndarray:
        """Online-adapted envelope conductance UA (W/K) bounded around geometry prior."""
        ref_th = self.reference_observer.theta
        g_ref = np.maximum(ref_th[:, 5], 0.02)
        ua_rls = np.abs(ref_th[:, 1]) * 1000.0 / (20.0 * g_ref)
        ua_geo = np.maximum(self.zone_ua, 2.0)
        valid = np.isfinite(ua_rls) & (self.step_count >= 36)
        return np.where(valid, np.clip(0.5 * ua_geo + 0.5 * ua_rls, 0.45 * ua_geo, 2.25 * ua_geo), ua_geo)

    def _first_law_heat_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """First-law areal-capacitance (`air + partition + slab`) heating recovery step estimates."""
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

        # Active interior capacitance J/K: 28 kJ/m2K shallow -> 70 kJ/m2K deep weekend freeze
        depth = np.clip(0.55 * deficit / 11.0 + 0.45 * slab_gap / 11.0, 0.0, 1.15)
        c_zone_j_per_k = (28000.0 + 38000.0 * depth) * area + 18000.0 * ua

        t_mid = 0.5 * (t_clean + lo_goal)
        grp_mid = self._group_temperature(t_mid)
        sa_mid = self.MAX_RECIRCULATION * grp_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
        obs_tw = (
            float(np.clip(self.water_target_observed, 295.0, 350.0))
            if np.isfinite(self.water_target_observed)
            else 335.0
        )
        # Account for 0.5 K/min (2.5 K/step) boiler warmup rate if tank cooled over weekend
        tw_eff = min(self.PREHEAT_TANK_TARGET_K, max(obs_tw, 312.0) + 1.5 * min(max(self._rem_prestart_steps, 1), 24))
        q_water_max = (
            self.WATER_VALVE_CAPACITY
            * math.sqrt(18.0)
            * np.maximum(tw_eff - sa_mid, 0.0)
        )
        max_useful_flow = q_water_max / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0)
        )
        q_env_loss = np.maximum(0.0, ua * np.maximum(t_mid - outside_z, 0.0) - 2.0 * area)

        def _steps_at_pressure(p_pa: float) -> np.ndarray:
            flow = np.minimum(
                max_flow * math.sqrt(p_pa / self.DESIGN_PRESSURE),
                max_useful_flow,
            )
            q_hvac = flow * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
            q_net = np.maximum(q_hvac - q_env_loss, 0.22 * q_hvac)
            return (c_zone_j_per_k * deficit) / (300.0 * np.maximum(q_net, 150.0))

        k_eff = _steps_at_pressure(self.B2_HEAT_EFF_PRESSURE_PA)
        k_cap = _steps_at_pressure(self.B2_HEAT_CAP_PRESSURE_PA)

        # Blend cautiously with online ARX recovery estimate when ARX has observed heating
        valid_arx = self.storage_gate & np.isfinite(self.arx_theta).all(axis=1) & (self.step_count >= 96)
        if np.any(valid_arx):
            arx = np.where(valid_arx[:, None], self.arx_theta, 0.0)
            mult = np.maximum(1.0 + arx[:, 1] / 20.0, 0.25)
            arx_g = arx[:, 5] / mult
            arx_a = np.clip(arx[:, 2], 0.0, 0.90)
            arx_b = np.clip(arx[:, 3], -0.95 * arx[:, 5], 0.0) / mult
            arx_dc = np.maximum((arx_g + arx_b) / np.maximum(1.0 - arx_a, 0.15), 0.004)
            flow_e = np.minimum(
                max_flow * math.sqrt(self.B2_HEAT_EFF_PRESSURE_PA / self.DESIGN_PRESSURE),
                max_useful_flow,
            )
            q_e = flow_e * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
            drift_mid = np.minimum(self._free_drift(t_mid, outside_z, False), 0.0)
            lift_arx = np.maximum(arx_dc * (q_e / 1000.0) + drift_mid, 0.03)
            k_arx_eff = deficit / lift_arx
            # Never underestimate giant-zone slab inertia when deficit is deep (>8 K)
            w_arx = np.where(deficit >= 8.0, 0.25, 0.45)
            k_eff = np.where(valid_arx, (1.0 - w_arx) * k_eff + w_arx * k_arx_eff, k_eff)

        return k_eff, k_cap, deficit

    def _first_law_cool_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """First-law areal-capacitance cooling pull-down step estimate at efficient pressure."""
        hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, hi_goal)
        excess = np.maximum(t_clean - hi_goal, 0.0)
        if not np.any(excess > 0.04):
            return np.zeros(self.n_zones, dtype=float), excess

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(slab_ref - hi_goal, excess)
        depth = np.clip(0.55 * excess / 8.0 + 0.45 * slab_gap / 8.0, 0.0, 1.10)
        c_zone_j_per_k = (26000.0 + 34000.0 * depth) * area + 16000.0 * ua

        t_mid = 0.5 * (t_clean + hi_goal)
        flow_eff = max_flow * math.sqrt(self.B1_COOL_EFF_PRESSURE_PA / self.DESIGN_PRESSURE)
        q_cool = flow_eff * self.AIR_CAPACITY * np.maximum(t_mid - 285.0, 2.5)
        q_env_gain = np.maximum(0.0, ua * np.maximum(outside_z - t_mid, 0.0) + 2.0 * area)
        q_net = np.maximum(q_cool - q_env_gain, 0.25 * q_cool)
        k_eff = (c_zone_j_per_k * excess) / (300.0 * np.maximum(q_net, 150.0))
        return k_eff, excess

    def _band(self, obs, t):
        before_steady = self.steady_margin_steps
        low, high, mode = super()._band(obs, t)
        self._rem_prestart_steps = 999
        self._zone_prestart_urgent[:] = False

        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])
        active_day = bool(mode and not self._standby_all_off and float(np.min(low)) > standby_min + 1.0)
        self._in_steady_calm = bool(self.steady_margin_steps > before_steady and active_day)

        # --- B4: Neural-calibrated steady margin starting at elapsed >= 0.75h ---
        if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P and active_day and self.step_count >= 18:
            elapsed = (self.step_meta["hour"] - self.start_hour) % 24.0
            in_band_now = bool(
                np.all((t >= self.comfort_band[0] - 0.15) & (t <= self.comfort_band[1] + 0.15))
            )
            if elapsed >= self.STEADY_START_HOURS or (elapsed >= self.B4_STEADY_START_HOURS and in_band_now):
                self._in_steady_calm = True
                nn_err = self.prefit_err + 1.25 * self.prefit_std
                err = np.where(
                    np.isfinite(nn_err) & (nn_err < 0.08),
                    nn_err,
                    np.minimum(self.model_error, 0.5 * self.model_error + 0.5 * nn_err),
                )
                margin = np.clip(
                    self.B4_STEADY_BASE_MARGIN_K + self.B4_STEADY_ERR_GAIN * np.clip(err, 0.0, 0.5),
                    self.B4_STEADY_BASE_MARGIN_K,
                    self.B4_STEADY_MAX_MARGIN_K,
                )
                lo_m, hi_m = self._ordered_band(self.comfort_band[0] + margin, self.comfort_band[1] - margin)
                recovery = max(1.0, float(self.parameters["recovery_steps"]))
                low = np.minimum(lo_m, t + np.maximum(lo_m - t, 0.0) / recovery)
                high = np.maximum(hi_m, t - np.maximum(t - hi_m, 0.0) / recovery)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()

        # --- B5: Smooth EOD band margin taper over last 50 minutes (18:05-18:50) ---
        if self.ENABLE_B5_EXACT_EOD_TANK_DRAIN and active_day:
            rem_end_h = self.step_meta["rem_to_end_h"]
            if self.END_SHUTOFF_TOLERANCE_H < rem_end_h <= 0.85:
                frac = np.clip((rem_end_h - self.END_SHUTOFF_TOLERANCE_H) / 0.77, 0.0, 1.0)
                cur_m_lo = np.maximum(low - self.comfort_band[0], 0.0)
                cur_m_hi = np.maximum(self.comfort_band[1] - high, 0.0)
                low, high = self._ordered_band(
                    self.comfort_band[0] + frac * cur_m_lo,
                    self.comfort_band[1] - frac * cur_m_hi,
                )
                self._base_band_low, self._base_band_high = low.copy(), high.copy()

        # --- B1 & B2: First-Law Per-Zone / Per-AHU JIT Prestart (Unoccupied) ---
        if not mode and (self.ENABLE_B1_COOL_JIT or self.ENABLE_B2_HEAT_JIT):
            hour = self.step_meta["hour"]
            soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
            rem_h = (
                (self.start_hour - hour) % 24.0
                if soon
                else self._hours_until_next_weekday_start(obs, hour)
            )
            rem_steps = max(1, int(round(rem_h * 12.0))) if rem_h < 200.0 else 9999
            self._rem_prestart_steps = rem_steps

            # Keep exact 05:55 arrival step (`rem_steps == 1`) protected!
            if rem_steps >= 2:
                outside_z = np.array(
                    [self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs]
                )[self.zone_ahu]
                max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)

                if self.ENABLE_B1_COOL_JIT:
                    old_cool_active = bool(np.any(high < standby_max - 1.0))
                    high = np.full(self.n_zones, standby_max, dtype=float)
                    if 0.0 < rem_h <= self.B1_MAX_COOL_PRESTART_H:
                        k_cool, excess = self._first_law_cool_steps(t, outside_z, max_flow)
                        trig_steps = np.ceil(self.B1_COOL_SAFETY_MULT * k_cool) + 1.0
                        active_c = (excess > 0.05) & (rem_steps <= trig_steps)
                        if np.any(active_c):
                            self.v8_b1_cool_jit_active_steps += 1
                            hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
                            step_hi = np.maximum(hi_goal, t - 1.10 * excess / rem_steps)
                            high = np.where(active_c, step_hi, high)
                            self._zone_prestart_urgent |= active_c & (k_cool >= 0.90 * rem_steps)
                        elif old_cool_active:
                            self.v8_b1_cool_jit_suppressed_steps += 1

                if self.ENABLE_B2_HEAT_JIT:
                    old_heat_active = bool(np.any(low > standby_min + 1.0))
                    low = np.full(self.n_zones, standby_min, dtype=float)
                    self._early_tank_preheat = False
                    self._early_preheat_active = False

                    if 0.0 < rem_h <= self.B2_MAX_DEEP_PRESTART_H:
                        k_eff, k_cap, deficit = self._first_law_heat_steps(t, outside_z, max_flow)
                        cold_delta = float(self.comfort_band[0]) - outside_z
                        lo_goal = float(self.comfort_band[0]) + self.B2_HEAT_ARRIVAL_BUFFER_K

                        if rem_h <= self.B2_NORMAL_PRESTART_H + 1e-4:
                            trig_steps = np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff) + 1.0
                            active_h = (deficit > 0.10) & (rem_steps <= trig_steps)
                        else:
                            # > 4.0h deep-freeze Sunday night extension: ONLY genuinely starved zones!
                            active_h = (
                                (cold_delta >= self.B2_DEEP_MIN_COLD_DELTA_K)
                                & (deficit >= self.B2_DEEP_MIN_DEFICIT_K)
                                & (np.ceil(1.14 * k_cap) >= rem_steps)
                            )
                            if np.any(active_h):
                                self.v8_b2_deep_sunday_steps += 1

                        # Exact dynamic boiler tank warmup lead (`0.5 K/min = 2.5 K/step` from observed water temp!)
                        obs_tw = (
                            float(np.clip(self.water_target_observed, 290.0, 350.0))
                            if np.isfinite(self.water_target_observed)
                            else 335.0
                        )
                        tank_warmup_steps = min(22.0, max(3.0, math.ceil((self.PREHEAT_TANK_TARGET_K - obs_tw) / 2.4)))
                        ahu_start_est = np.where(
                            (cold_delta >= self.B2_DEEP_MIN_COLD_DELTA_K) & (deficit >= self.B2_DEEP_MIN_DEFICIT_K),
                            np.maximum(np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff), np.ceil(1.14 * k_cap)),
                            np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff),
                        )
                        tank_need = (
                            (cold_delta >= 18.0)
                            & (deficit >= 4.0)
                            & (rem_steps <= ahu_start_est + tank_warmup_steps)
                            & (
                                rem_h <= self.B2_NORMAL_PRESTART_H + tank_warmup_steps / 12.0
                                or np.any(
                                    (cold_delta >= self.B2_DEEP_MIN_COLD_DELTA_K)
                                    & (deficit >= self.B2_DEEP_MIN_DEFICIT_K)
                                )
                            )
                        )
                        if np.any(tank_need):
                            self._early_tank_preheat = True

                        if np.any(active_h):
                            self.v8_b2_heat_jit_active_steps += 1
                            self._early_preheat_active = bool(np.any(cold_delta[active_h] >= 18.0))
                            step_lo = np.minimum(lo_goal, t + 1.08 * deficit / rem_steps)
                            low = np.where(active_h, step_lo, low)
                            self._zone_prestart_urgent |= active_h & (k_cap >= 0.85 * rem_steps)
                        elif old_heat_active:
                            self.v8_b2_heat_jit_suppressed_steps += 1

                low, high = self._ordered_band(low, high)
                # Preserve legacy TOU prestart window ONLY when B1 is disabled (orthogonal B2 ablation)
                tou_legacy_pre = (
                    not self.ENABLE_B1_COOL_JIT
                    and not self.weekend
                    and 3.0 - 1e-4 <= hour < self.start_hour
                    and self._peak_outside_est(float(np.mean(outside_z))) >= self.PEAK_COOL_THRESH_K
                )
                any_prestart = bool(
                    tou_legacy_pre
                    or np.any(low > standby_min + 1.0)
                    or np.any(high < standby_max - 1.0)
                    or np.any((t < low + 8.0) | (t > high - 8.0))
                )
                if not any_prestart:
                    self._standby_all_off = True
                else:
                    if self._standby_all_off or self.off_x is None:
                        self._ensure_neural_off_features(obs, t)
                    self._standby_all_off = False
                self._base_band_low, self._base_band_high = low.copy(), high.copy()

        return low, high, mode

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if self.ENABLE_B1_COOL_JIT:
            return None
        return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        if not self.ENABLE_B1_COOL_JIT:
            return sp, rec
        # Unlock free sub-285 K 0-chiller outside-air economizer on pure cooling AHUs
        inside = float(np.average(temperature[group], weights=self.zone_area[group]))
        if (
            np.isfinite(inside)
            and np.isfinite(outside)
            and outside < min(inside - 1.5, 285.5)
            and float(np.max(high[group])) < float(self.parameters["standby_maximum"]) - 1.0
            and np.all(temperature[group] > float(self.comfort_band[0]) + 0.75)
        ):
            ratios = self._recirc_grid
            mixed = ratios * inside + (1.0 - ratios) * outside
            sub285 = (ratios >= 0.0) & (ratios < self.MAX_RECIRCULATION) & (mixed >= 278.0) & (mixed < 285.0)
            if np.any(sub285):
                r_add = ratios[sub285]
                present_305 = rec[sp >= 305.0 - 1e-12]
                if present_305.size:
                    r_add = r_add[~np.any(np.abs(r_add[:, None] - present_305[None, :]) < 1e-12, axis=1)]
                if r_add.size:
                    self.v8_b1_sub285_econ_steps += 1
                    sp = np.concatenate((sp, np.full(r_add.size, 305.0)))
                    rec = np.concatenate((rec, r_add))
        return sp, rec

    def _eod_kappa(self) -> float:
        if not self.ENABLE_B5_EXACT_EOD_TANK_DRAIN or not self.plan_mode:
            return float(self.phys_kappa)
        rem_end_h = self.step_meta["rem_to_end_h"]
        if rem_end_h > 1.25:
            return float(self.phys_kappa)
        # At 18:50 (`rem_end_h = 2/12`), `k_rem = 1` -> `kappa = 4.0 * (1 - 0.75) = 1.00`!
        k_rem = max(1, int(round(rem_end_h * 12.0)) - 1)
        return float(self.phys_kappa * (1.0 - (self.B5_RETENTION_RHO ** k_rem)))

    def _group_neural_linearization(
        self, group: np.ndarray, t_grp: np.ndarray, d_ref: np.ndarray, g_ref: np.ndarray, cap_grp: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched 2-probe neural linearization `(d_nn, gain_nn)` for one AHU group (`(2, group.size, 38)`)."""
        if (
            not self.ENABLE_B3_DIRECT_NEURAL_MPC
            or not self.history
            or self.off_x is None
            or self.step_count < 8
        ):
            return d_ref, g_ref

        if self._nn_lin_step != self.step_count:
            self._nn_lin_step = self.step_count
            self._nn_lin_cache.clear()
        ahu_i = int(self.zone_ahu[group[0]])
        cached = self._nn_lin_cache.get(ahu_i)
        if cached is not None:
            return cached

        err_nn = self.prefit_err[group] + self.prefit_std[group]
        w_nn = np.where(
            np.isfinite(err_nn),
            np.clip((0.060 - err_nn) / 0.040, 0.0, 1.0),
            0.0,
        )
        if not np.any(w_nn > 0.02):
            return d_ref, g_ref

        prev_off = self.history[-1]["conductance"][group] == 0
        g0_w = self.B3_PROBE_FLOW_FRAC * cap_grp * self.AIR_CAPACITY
        mid_c = 0.5 * (float(self.comfort_band[0]) + float(self.comfort_band[1]))
        want_heat = (t_grp + self.off_prediction[group, 0]) < mid_c
        pw1_kw = np.where(want_heat, self.B3_PROBE_POWER_KW, -self.B3_PROBE_POWER_KW)

        g_stack = np.vstack((g0_w, g0_w))
        sa_stack = np.vstack(
            (
                t_grp,
                np.where(want_heat, t_grp, t_grp - (self.B3_PROBE_POWER_KW * 1000.0) / np.maximum(g0_w, 50.0)),
            )
        )
        q_stack = np.vstack((np.zeros(group.size, dtype=float), np.where(want_heat, self.B3_PROBE_POWER_KW * 1000.0, 0.0)))

        pred2 = self._condition(
            self.off_x[group],
            t_grp,
            self.ref_drift[group],
            self.arx_drift[group],
            self.ref_gain[group],
            self.arx_gain[group],
            g_stack,
            sa_stack,
            q_stack,
            prev_off,
        )
        if not np.all(np.isfinite(pred2)):
            return d_ref, g_ref

        dt0 = pred2[0] - t_grp
        dt1 = pred2[1] - t_grp
        g0_kw = g0_w / 1000.0
        s1_raw = (dt1 - dt0) / pw1_kw
        ref_s1 = g_ref / (1.0 + g_ref * g0_kw)
        s1 = np.clip(s1_raw, 0.18 * ref_s1, 2.40 * ref_s1)
        gain_nn = np.clip(s1 / np.maximum(1.0 - s1 * g0_kw, 0.18), 0.012, 2.50)
        d_nn = dt0 * (1.0 + gain_nn * g0_kw)

        d_blend = (1.0 - w_nn) * d_ref + w_nn * d_nn
        g_blend = np.maximum((1.0 - w_nn) * g_ref + w_nn * gain_nn, 1e-6)
        self._nn_lin_cache[ahu_i] = (d_blend, g_blend)
        return d_blend, g_blend

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        if not (
            self.ENABLE_B1_COOL_JIT
            or self.ENABLE_B2_HEAT_JIT
            or self.ENABLE_B3_DIRECT_NEURAL_MPC
            or self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P
            or self.ENABLE_B5_EXACT_EOD_TANK_DRAIN
        ):
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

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
        if storage_v is not None:
            hi_gen = np.minimum(hi, np.maximum(self.TOU_T_FLOOR, t + d - self.TOU_MAX_STEP_DROP))
            cooling = np.maximum(t + d - hi_gen, 0.0) * 1000.0 / gain
        else:
            hi_gen = hi
            cooling = np.maximum(t + d - hi, 0.0) * 1000.0 / gain
        has_cool = bool(np.any(cooling > 0.0))

        def _needed(sa):
            if has_cool:
                cool_gap = hi_gen - sa
                cf = np.where(
                    cool_gap > 0.10, cooling / (self.AIR_CAPACITY * np.maximum(cool_gap, 0.10)), 0.0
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
        needed0 = _needed(sa0)
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(needed0 / cap, axis=1) ** 2, 200.0, 2000.0)

        if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P:
            p2nd0 = _second_max_pressure(needed0)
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
        else:
            p2nd0 = full0
            mid = np.flatnonzero(full0 > 350.0)
            small = np.flatnonzero(full0 > 250.0)
            shed = np.flatnonzero(full0 > 450.0)
            idx = np.r_[np.arange(len(sp)), mid, small, shed]
            p_mode = np.r_[
                np.zeros(len(sp), dtype=int),
                np.ones(len(mid), dtype=int),
                np.full(len(small), 2),
                np.full(len(shed), 3),
            ]

        def _apply_pmode(m_arr, f_arr, p2_arr):
            p_out = np.where(
                m_arr == 1,
                np.maximum(200.0, 0.55 * f_arr),
                np.where(m_arr == 2, 200.0, np.where(m_arr == 3, np.maximum(200.0, 0.35 * f_arr), f_arr)),
            )
            if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P:
                p_out = np.where(
                    m_arr == 4,
                    np.maximum(200.0, 0.75 * f_arr),
                    np.where(
                        m_arr == 5,
                        np.maximum(200.0, 0.22 * f_arr),
                        np.where(m_arr == 6, np.maximum(200.0, p2_arr * 1.03), p_out),
                    ),
                )
            return p_out

        sp, rec, needed, full, p2nd = sp[idx], rec[idx], needed0[idx], full0[idx], p2nd0[idx]
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed = _needed(sa)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd = _second_max_pressure(needed) if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P else full
        p = _apply_pmode(p_mode, full, p2nd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed / available, self.MIN_DAMPER, 1.0)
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

        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.TOU_T_FLOOR
            t_free = t + d
            cool_stored_k = np.maximum(np.maximum(t_free, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = (cool_stored_k * storage_v).sum(axis=1)
        else:
            credit_on = None

        # B1: Penalize economizer + simultaneous reheat fighting
        defight_pen = None
        if self.ENABLE_B1_COOL_JIT and np.isfinite(outside) and outside < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * outside
            if mixed_070 <= float(np.min(hi)) - 2.2:
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (chiller > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and not np.all(fighting):
                    self.v8_b1_defight_steps += 1
                    extra_cold_w = flow_sum * self.AIR_CAPACITY * np.maximum(mixed_070 - sa[:, 0], 0.0)
                    defight_pen = np.where(fighting, 0.85 * gr * extra_cold_w, 0.0)

        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0
        )
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)

        if occupied_band:
            c_lo = self.comfort_band[0] + np.maximum(low[group] - self._base_band_low[group], 0.0)
            c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - high[group], 0.0)
            min_sig = 0.007 if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P else 0.015
            base_sigma = min_sig + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], min_sig, 0.25)
            kappa = self._eod_kappa()
            shadow = kappa * s1_unit
            obj = power + shadow * _expected_regret_k(predicted, c_lo, c_hi, scale).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            off_objective = float(
                shadow * _expected_regret_k(t + self.off_prediction[group, 0], c_lo, c_hi, scale_off).sum()
            )
        else:
            # B1/B2: Replace fake 65,000 W/K unoccupied prestart shadow price with calibrated low-pressure pricing
            if (
                (self.ENABLE_B1_COOL_JIT or self.ENABLE_B2_HEAT_JIT)
                and not self.plan_mode
                and not self.is_arrival_step
                and self._rem_prestart_steps >= 3
                and not np.any(self._zone_prestart_urgent[group])
            ):
                # Smoothly ramp shadow from 1.75*S1 early in prestart to 4.5*S1 at rem_steps=3
                urg_mult = 1.75 + 2.75 * max(0.0, (8.0 - min(self._rem_prestart_steps, 8)) / 5.0)
                shadow = urg_mult * s1_unit
            else:
                shadow = float(self.parameters["comfort_cost"])
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            lo_off, hi_off = lo, hi
            if self.plan_mode and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H:
                reserve = 0.02 * (self.model_error[group] > 0.02)
                lo_off = np.minimum(lo, self.comfort_band[0] + reserve)
                hi_off = np.maximum(hi, self.comfort_band[1] - reserve)
            off = _deviation(t + self.off_prediction[group, 0], lo_off, hi_off)
            off_objective = float(shadow * (off + 2.0 * off ** 2).sum())

        # --- B3: Direct Batched Top-K Neural-Ensemble Re-Scoring ---
        if (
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
            # Preserve index < ORIGINAL_POINT_COUNT diagnostic reference cleanly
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
                    obj_nn = power[k_idx] + shadow * _expected_regret_k(pred_nn, c_lo, c_hi, scale).sum(axis=1)
                else:
                    v_nn = _deviation(pred_nn, lo, hi)
                    obj_nn = power[k_idx] + shadow * (v_nn + 2.0 * v_nn ** 2).sum(axis=1)
                if credit_on is not None:
                    obj_nn = obj_nn - credit_on[k_idx]
                if defight_pen is not None:
                    obj_nn = obj_nn + defight_pen[k_idx]

                # Ensure non-rescored candidates cannot spuriously undercut neural-verified candidates
                floor_unscored = float(np.max(obj_nn)) + 1e5
                obj_new = np.maximum(obj, floor_unscored)
                obj_new[k_idx] = obj_nn
                obj = obj_new

        if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P and len(obj):
            best_i = int(np.argmin(obj))
            if p_mode[best_i] == 6 and off_objective > obj[best_i]:
                self.v8_b4_p2nd_choices += 1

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

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        prev = self._in_plain_choice
        self._in_plain_choice = True
        try:
            return super()._plain_choice(group, temperature, drift, low, high, max_flow, outside, water)
        finally:
            self._in_plain_choice = prev

    def _neural_choice_obj(self, group, t_grp, choice, outside, water, c_lo, c_hi, scale, shadow):
        if not choice["run"]:
            pred = t_grp + self.off_prediction[group, 0]
            pwr = 0.0
        else:
            deliv = self._delivered(choice, t_grp, outside)
            pred = self._next(group, t_grp, deliv["conductance"], deliv["supply"], deliv["reheat"])
            pwr = self._energy_w(deliv, t_grp, outside, water)
        reg = float(shadow * _expected_regret_k(pred, c_lo, c_hi, scale).sum())
        return pwr + reg, pred, pwr

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        """B3: Symmetric power-aware neural refinement (veto shadow=inf spikes + relax over-conditioning)."""
        if not self.ENABLE_B3_DIRECT_NEURAL_MPC:
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        if self.plan_mode and float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0:
            return choice
        has_reheat = bool(np.any(np.asarray(choice["reheat"], dtype=float) > 50.0))
        if heating != has_reheat:
            return choice

        steady_occ = bool(
            self.plan_mode
            and not self.is_arrival_step
            and self.off_x is not None
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
        )
        if not steady_occ:
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )

        t_grp = temperature[group]
        c_lo = self.comfort_band[0] + np.maximum(low[group] - self._base_band_low[group], 0.0)
        c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - high[group], 0.0)
        min_sig = 0.007 if self.ENABLE_B4_NEURAL_MARGIN_OUTLIER_P else 0.015
        base_sigma = min_sig + 0.5 * self.prefit_err[group]
        scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
        shadow = self._eod_kappa() * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))

        cur_obj, cur_pred, cur_pwr = self._neural_choice_obj(
            group, t_grp, choice, outside, water, c_lo, c_hi, scale, shadow
        )
        if not np.all(np.isfinite(cur_pred)):
            return choice

        tight = super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )
        if tight is not choice:
            t_obj, t_pred, _ = self._neural_choice_obj(
                group, t_grp, tight, outside, water, c_lo, c_hi, scale, shadow
            )
            if np.all(np.isfinite(t_pred)) and t_obj <= cur_obj + 5.0:
                return tight
            self.v8_b3_veto_spikes += 1

        if cur_pwr <= 100.0:
            return choice
        neural_ok = (
            (self.step_count >= 12)
            & np.isfinite(self.prefit_err[group])
            & np.isfinite(self.prefit_std[group])
            & ((self.prefit_err[group] + self.prefit_std[group]) < 0.045)
        )
        if not np.any(neural_ok):
            return choice

        if not heating:
            gain_g = np.maximum(self.theta[group, 5], 1e-6)
            if self._cooling_storage_v(group, t_grp, free[group], gain_g, outside, False, low) is not None:
                return choice

        lo_c, hi_c = float(self.comfort_band[0]), float(self.comfort_band[1])
        if heating:
            excess = cur_pred - (lo_c + 0.008)
            active_z = (np.asarray(choice["reheat"]) > 20.0) | (float(choice["pressure"]) > 205.0)
        else:
            excess = (hi_c - 0.008) - cur_pred
            active_z = np.ones(group.size, dtype=bool)

        over = neural_ok & active_z & (excess > self.B3_H2_MIN_OVER_K)
        if not np.any(over):
            return choice

        arx_resp = self.arx_theta[group, 5] / np.maximum(1.0 + self.arx_theta[group, 1] / 20.0, 0.25)
        storage_resp = np.where(
            self.storage_gate[group] & np.isfinite(arx_resp) & (arx_resp > 0.01),
            arx_resp,
            np.maximum(self.theta[group, 5], 0.01),
        )

        best_c, best_obj = choice, cur_obj
        cum_relax = np.zeros(group.size, dtype=float)
        for _ in range(self.B3_H2_RELAX_PASSES):
            inc = heating_target_increment(
                np.maximum(excess, 0.0), self.theta[group, 5], storage_resp, best_c["conductance"]
            )
            new_relax = np.where(over, np.clip(cum_relax + 0.75 * inc, 0.0, self.B3_H2_MAX_RELAX_K), 0.0)
            if np.allclose(new_relax, cum_relax, atol=1e-4):
                break
            cum_relax = new_relax
            if heating:
                req_lo = low.copy()
                req_lo[group] = low[group] - cum_relax
                cand = self._plain_choice(group, temperature, free, req_lo, high, max_flow, outside, water)
            else:
                req_hi = high.copy()
                req_hi[group] = high[group] + cum_relax
                cand = self._plain_choice(group, temperature, free, low, req_hi, max_flow, outside, water)

            c_obj, c_pred, _ = self._neural_choice_obj(
                group, t_grp, cand, outside, water, c_lo, c_hi, scale, shadow
            )
            if not np.all(np.isfinite(c_pred)):
                break
            if np.any(c_pred < lo_c - 0.08) or np.any(c_pred > hi_c + 0.08):
                break
            if c_obj < best_obj - self.B3_H2_MIN_OBJ_GAIN_W:
                best_c, best_obj = cand, c_obj
                excess = (c_pred - (lo_c + 0.008)) if heating else ((hi_c - 0.008) - c_pred)
                over = neural_ok & (excess > self.B3_H2_MIN_OVER_K)
                if not cand["run"] or not np.any(over):
                    break
            else:
                break

        if best_c is not choice:
            self.v8_b3_relax_choices += 1
        return best_c

    def _pulse(self, group, t, low, cap, out, water, normal):
        """B5: Exact multi-step terminal EOD `[OFF]*K_rem` vs `[normal]*K_rem` neural trajectory verification."""
        if not self.ENABLE_B5_EXACT_EOD_TANK_DRAIN or not normal["run"]:
            return normal
        if (
            not self.plan_mode
            or self.is_arrival_step
            or self.off_x is None
            or self.step_count < 12
            or self._cur_hour >= self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            or float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0
        ):
            return normal

        rem_end_h = self.step_meta["rem_to_end_h"]
        k_rem = max(1, int(round(rem_end_h * 12.0)) - 1)
        if k_rem > self.B5_EOD_TRAJ_STEPS:
            return normal

        err_grp = self.prefit_err[group] + self.off_std[group]
        if not np.all(np.isfinite(err_grp)) or float(np.mean(err_grp)) > 0.075:
            return normal

        t_grp = t[group]
        p_norm = self._energy_w(self._delivered(normal, t_grp, out), t_grp, out, water)
        if p_norm <= 60.0:
            return normal

        off_cmd = self._off(group, out)
        path_off = self._trajectory(group, t, out, True, [off_cmd] * k_rem)
        if not np.all(np.isfinite(path_off)):
            return normal

        lo_c, hi_c = float(self.comfort_band[0]), float(self.comfort_band[1])
        max_dev_off = float(np.max(_deviation(path_off, lo_c, hi_c)))
        if max_dev_off > self.B5_EOD_MAX_DEV_K:
            return normal

        path_on = self._trajectory(group, t, out, True, [normal] * k_rem)
        if not np.all(np.isfinite(path_on)):
            return normal

        base_sigma = 0.010 + 0.5 * self.prefit_err[group]
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)
        j_off = 0.0
        j_on = 0.0
        states_on = [t_grp, *path_on[:-1]]
        for step_idx in range(k_rem):
            grow = math.sqrt(1.0 + 0.35 * step_idx)
            sc_off = 0.5513288954217921 * np.clip((base_sigma + 1.5 * self.off_std[group]) * grow, 0.010, 0.30)
            sc_on = 0.5513288954217921 * np.clip((base_sigma + 1.5 * self.prefit_std[group]) * grow, 0.010, 0.30)
            j_off += float(s1_unit * _expected_regret_k(path_off[step_idx], lo_c, hi_c, sc_off).sum())
            e_step = self._energy_w(self._delivered(normal, states_on[step_idx], out), states_on[step_idx], out, water)
            # Discount future ON steps mildly (0.85) in case future steps could throttle down
            e_disc = e_step if step_idx == 0 else 0.85 * e_step
            j_on += e_disc + float(s1_unit * _expected_regret_k(path_on[step_idx], lo_c, hi_c, sc_on).sum())

        if j_off + self.B5_EOD_MIN_SAVING_WSTEPS < j_on:
            self.v8_b5_eod_coast_steps += 1
            return off_cmd
        return normal

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        # B1/B2 Per-AHU Standby Fast-Skip: keep non-active AHUs 100% OFF even when a sibling AHU prestarts!
        if (self.ENABLE_B1_COOL_JIT or self.ENABLE_B2_HEAT_JIT) and not self.plan_mode and not self._standby_all_off:
            standby_min = float(self.parameters["standby_minimum"])
            standby_max = float(self.parameters["standby_maximum"])
            t_grp = temperature[group]
            tou_legacy_pre = (
                not self.ENABLE_B1_COOL_JIT
                and not self.weekend
                and 3.0 - 1e-4 <= self._cur_hour < self.start_hour
                and np.isfinite(outside)
                and self._peak_outside_est(float(outside)) >= self.PEAK_COOL_THRESH_K
            )
            if (
                not tou_legacy_pre
                and np.all(low[group] <= standby_min + 1.0)
                and np.all(high[group] >= standby_max - 1.0)
                and np.all((t_grp >= low[group] + 8.0) & (t_grp <= high[group] - 8.0))
            ):
                if np.isfinite(outside):
                    self._outside_samples.append(float(outside))
                self.v8_b2_ahu_standby_skips += 1
                return self._off(group, outside)
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def _water_target(self):
        if (
            self.ENABLE_B5_EXACT_EOD_TANK_DRAIN
            and self.eb_active_reheat_w > 10.0
            and self._active_q
        ):
            rem_h_day = (self.end_hour - self._cur_hour) % 24.0 if self.plan_mode else 13.0
            is_friday = self._cur_dow == 4
            drain_win = 5.5 if is_friday else 4.25
            if self.plan_mode and rem_h_day <= drain_win:
                tot_q = float(self.eb_active_reheat_w)
                est_ema = self._ema_reheat_w if self._ema_reheat_w > 1.0 else tot_q
                load_w = 0.75 * tot_q + 0.25 * min(tot_q, est_ema)
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                obs_tw = (
                    float(np.clip(self.water_target_observed, 310.0, 350.0))
                    if np.isfinite(self.water_target_observed)
                    else 340.0
                )
                rem_sec = max(0.0, rem_h_day * 3600.0 - 300.0)
                e_rem_j = load_w * rem_sec
                max_dp = 15.0 if is_friday else self.DRAIN_MAX_DP_BAR
                drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(max_dp)) + 1.8))
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                e_avail_j = self.TANK_CAP_J_PER_K * max(0.0, obs_tw - drain_floor)
                ratio_req = 0.76 if is_friday else 0.85
                if obs_tw > drain_floor + 0.8 and e_avail_j >= ratio_req * e_rem_j:
                    self.eb_active_boiler_steps += 1
                    self._ema_reheat_w = (
                        tot_q if self._ema_reheat_w <= 1.0 else 0.85 * self._ema_reheat_w + 0.15 * tot_q
                    )
                    self.tank_drain_steps += 1
                    self.v8_b5_tank_drain_steps += 1
                    self.held_water_target = 310.0
                    return 310.0
        return super()._water_target()

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_b1_cool_jit_active_steps": self.v8_b1_cool_jit_active_steps,
            "v8_b1_cool_jit_suppressed_steps": self.v8_b1_cool_jit_suppressed_steps,
            "v8_b1_sub285_econ_steps": self.v8_b1_sub285_econ_steps,
            "v8_b1_defight_steps": self.v8_b1_defight_steps,
            "v8_b2_heat_jit_active_steps": self.v8_b2_heat_jit_active_steps,
            "v8_b2_heat_jit_suppressed_steps": self.v8_b2_heat_jit_suppressed_steps,
            "v8_b2_deep_sunday_steps": self.v8_b2_deep_sunday_steps,
            "v8_b2_ahu_standby_skips": self.v8_b2_ahu_standby_skips,
            "v8_b3_neural_rescored_groups": self.v8_b3_neural_rescored_groups,
            "v8_b3_veto_spikes": self.v8_b3_veto_spikes,
            "v8_b3_relax_choices": self.v8_b3_relax_choices,
            "v8_b4_p2nd_choices": self.v8_b4_p2nd_choices,
            "v8_b5_eod_coast_steps": self.v8_b5_eod_coast_steps,
            "v8_b5_tank_drain_steps": self.v8_b5_tank_drain_steps,
        }


class V7_Baseline(V8BreakthroughPolicy):
    name = "energy_balanced_v7_ref"


class V8_B1_CoolJIT_NoTOU(V8BreakthroughPolicy):
    name = "energy_balanced_v8_b1"
    ENABLE_B1_COOL_JIT = True
    ENABLE_OCC_AUTODECODE = True


class V8_B2_HeatJIT_DeepCold(V8BreakthroughPolicy):
    name = "energy_balanced_v8_b2"
    ENABLE_B2_HEAT_JIT = True
    ENABLE_OCC_AUTODECODE = True


class V8_B34_DirectNeuralMPC_Press(V8BreakthroughPolicy):
    name = "energy_balanced_v8_b34"
    ENABLE_B3_DIRECT_NEURAL_MPC = True
    ENABLE_B4_NEURAL_MARGIN_OUTLIER_P = True
    ENABLE_OCC_AUTODECODE = True


class V8_B5_ExactEOD_TankDrain(V8BreakthroughPolicy):
    name = "energy_balanced_v8_b5"
    ENABLE_B5_EXACT_EOD_TANK_DRAIN = True
    ENABLE_OCC_AUTODECODE = True


class V8_Full_Combo(V8BreakthroughPolicy):
    name = "energy_balanced_v8_combo"
    ENABLE_B1_COOL_JIT = True
    ENABLE_B2_HEAT_JIT = True
    ENABLE_B3_DIRECT_NEURAL_MPC = True
    ENABLE_B4_NEURAL_MARGIN_OUTLIER_P = True
    ENABLE_B5_EXACT_EOD_TANK_DRAIN = True
    ENABLE_OCC_AUTODECODE = True


BREAKTHROUGH_CANDIDATES = {
    "V7_Baseline": V7_Baseline,
    "V8_B1_CoolJIT_NoTOU": V8_B1_CoolJIT_NoTOU,
    "V8_B2_HeatJIT_DeepCold": V8_B2_HeatJIT_DeepCold,
    "V8_B34_DirectNeuralMPC_Press": V8_B34_DirectNeuralMPC_Press,
    "V8_B5_ExactEOD_TankDrain": V8_B5_ExactEOD_TankDrain,
    "V8_Full_Combo": V8_Full_Combo,
}
