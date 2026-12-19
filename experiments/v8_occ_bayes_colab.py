"""Fast 1-Wave (24-Task, 3-VM) 9-Day Colab Test of Causal Bayesian Per-Zone Occupancy + Clean V8 v2 + Fixed Oracles.

Zero local simulation: executes 100% on Google Colab and stops all VMs in `finally:`.
Reuses the 6 cached 9-day `V7_Baseline` episodes in `results/v8_whitebox_probe/episodes/` so all 24
new tasks execute in a SINGLE parallel wave (`8 tasks / 8-vCPU VM`, ~7-9 min wall time).

Variants evaluated across 6 high-weight Train + OOD scenarios (`2,592` steps = 9 days incl. 60h weekend + Mon/Tue):
  1. `V7_Baseline`                 : Cached 9-day V7 reference.
  2. `V8_CleanAnalytical_v2`       : 100% causal analytical + neural MPC controller (fixes MLK holiday >4h leak
       by keeping `B2_MAX_DEEP_PRESTART_H = 4.0`, `P=200 Pa`-only desert TOU, air+skin JIT prestart,
       `0.013 K` convection-safe margin, `B3` 2-probe neural MPC, `p_2nd` outlier shedding, `B5` EOD/drain).
  3. `V8_CausalBayesOcc`           : 100% causal, zero-leakage controller adding delay-aligned `CausalZoneOccupancyFilter`
       (1-step-delayed thermal innovation smoothing on `I_{k-1}` + exact Markov transition `I_{k-1} -> I_k`
       with `sum_z n_z = num_occupants` projection) + risk-asymmetric Bayesian comfort weighting & afternoon
       vacant-AHU shutoff. Logs exact causal filter correlation/precision against true simulator occupancy!
  4. `Oracle_BugFixed_AfternoonVac`: Bug-fixed afternoon vacancy upper bound (`hour >= 13.10` ONLY, NO 06:00
       shutoff, neighbor-safe `[290.5, 300.5]` mixed-AHU setback + full AHU OFF when entire AHU is empty).
  5. `Oracle_BugFixed_FullDayOcc`  : Bug-fixed full-day per-zone occupancy upper bound (NO 06:00 shutoff;
       `06:25-12:25` unarrived zones held in `[293.2, 297.8]` readiness or AHU coast when entire AHU is unarrived;
       `hour >= 13.10` permanent afternoon vacancy + exact `M * n_z / N_tot` comfort weights all day).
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

from experiments.v8_whitebox_oracle_probe import PROBE_SCENARIOS, PROBE_STEPS, V8CleanAnalyticalPolicy
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy, _deviation, _expected_regret_k, heating_target_increment


def _project_probabilities_to_sum(logits: np.ndarray, target_slot_sum: float) -> np.ndarray:
    """Find scalar shift `mu` via vectorized bisection so `sum(sigmoid(logits + mu)) == target_slot_sum`."""
    n = logits.size
    if target_slot_sum <= 1e-6:
        return np.zeros(n, dtype=float)
    if target_slot_sum >= n - 1e-6:
        return np.ones(n, dtype=float)
    lo_m = -25.0 - float(np.max(logits))
    hi_m = 25.0 - float(np.min(logits))
    for _ in range(22):
        mid = 0.5 * (lo_m + hi_m)
        u = np.clip(logits + mid, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-u))
        if float(np.sum(p)) < target_slot_sum:
            lo_m = mid
        else:
            hi_m = mid
    u = np.clip(logits + 0.5 * (lo_m + hi_m), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-u))


class V8CleanAnalyticalV2Policy(V8CleanAnalyticalPolicy):
    """Fixes >4h holiday prestart leak (`B2_MAX_DEEP_PRESTART_H = 4.0`) + multi-zone active `_refine_arx_choice`."""

    name = "energy_balanced_v8_clean_v2"

    # Keep prestart strictly inside <= 4.0h so unmarked Monday holidays never burn 8h of overnight gas!
    B2_MAX_DEEP_PRESTART_H = 4.0
    B2_HEAT_SAFETY_MULT = 1.12
    B1_COOL_SAFETY_MULT = 1.10

    # Neighbor-safe afternoon vacant-zone setback bounds when sibling zones on the same AHU are still occupied
    VAC_MIXED_SETBACK_LO_K = 290.5
    VAC_MIXED_SETBACK_HI_K = 300.5

    ENABLE_CAUSAL_BAYES_OCC = False
    BAYES_GAMMA_TRUST = 0.78
    BAYES_VAC_PROB_THRESH = 0.08  # Require >= 92% posterior confidence that zone has 0 occupants!
    BAYES_AHU_VAC_SUM_THRESH = 0.14  # Require expected total occupants on AHU < 0.14 to shut entire AHU off early!

    def reset(self):
        super().reset()
        self._occ_slots_per_zone = 1
        self._occ_slot_p = np.zeros(self.n_zones, dtype=float)
        self._occ_slot_p_prev = np.zeros(self.n_zones, dtype=float)
        self._occ_prev_mode = False
        self._occ_b0_k = np.zeros(self.n_zones, dtype=float)
        self._occ_b0_init = np.zeros(self.n_zones, dtype=bool)
        self._occ_peak13_p = np.ones(self.n_zones, dtype=float)
        self._occ_hist_totals: list[float] = []
        self._last_obs_occ_total = 0.0
        self._prev_obs_occ_total = 0.0

        # Diagnostics
        self.v8_vac_zone_steps = 0
        self.v8_vac_ahu_off_steps = 0

    def _first_law_heat_steps(self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray):
        """Slightly higher deep-slab allowance (15 -> 38 kJ/m2K) so post-setback mornings recover cleanly."""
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
        depth = np.clip(0.55 * (deficit - 3.0) / 14.0 + 0.45 * (slab_gap - 3.0) / 14.0, 0.0, 1.05)
        c_zone_j_per_k = (15000.0 + 24000.0 * depth) * area + 10000.0 * ua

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
        q_slab_sink = 3.5 * area * np.maximum(t_mid - slab_ref, 0.0)
        q_env_loss = np.maximum(0.0, ua * np.maximum(t_mid - outside_z, 0.0) + q_slab_sink - 2.0 * area)

        def _steps_at_p(p_pa: float) -> np.ndarray:
            flow = np.minimum(max_flow * math.sqrt(p_pa / self.DESIGN_PRESSURE), max_useful_flow)
            q_hvac = flow * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
            q_net = np.maximum(q_hvac - q_env_loss, 0.24 * q_hvac)
            return (c_zone_j_per_k * deficit) / (300.0 * np.maximum(q_net, 150.0))

        return _steps_at_p(self.B2_HEAT_EFF_PRESSURE_PA), _steps_at_p(self.B2_HEAT_CAP_PRESSURE_PA), deficit

    def _update_causal_occupancy_filter(self, observed: np.ndarray) -> None:
        """Delay-aligned Causal Bayesian HMM:
        Step A updates belief on `I_{k-1} = [t_{k-2}, t_{k-1})` using newly arrived `observed = T(t_{k-1})`
        (1-step VAV sensor lag) constrained to `self._last_obs_occ_total = N_{k-1}`.
        Step B transitions `I_{k-1} -> I_k` using exact current `num_occupants = N_k` (`0`-step lag).
        """
        if not self.ENABLE_CAUSAL_BAYES_OCC:
            return
        cur_tot = max(0.0, float(self.step_meta["occ_total"]))
        mode_now = bool(self.step_meta["mode_now"] > 0.5)
        hour = float(self.step_meta["hour"])

        if cur_tot > 0.0:
            w_implied = int(math.ceil((cur_tot - 1e-6) / max(1, self.n_zones)))
            if w_implied > self._occ_slots_per_zone:
                self._occ_slots_per_zone = w_implied
                # Rescale slot probabilities when transitioning W=1 -> W=2
                self._occ_slot_p *= 0.5
                self._occ_slot_p_prev *= 0.5
        w_slots = float(self._occ_slots_per_zone)
        max_bldg_occ = w_slots * self.n_zones
        prev_obs_tot = self._last_obs_occ_total

        # --- Step A: Kelvin-Space Neyman-Pearson Matched Filter on `I_{k-1}` ---
        p_prev_bel = self._occ_slot_p_prev.copy()
        if len(self.history) >= 2 and self.previous_observed is not None:
            applied = self.history[-2]
            if bool(applied["mode"]):
                old = self.previous_observed
                ref = self.reference_observer
                r_th = ref.theta
                # Blend reference & ARX gain for accurate per-zone sensitivity `mu_k` (K per occupant)
                arx_g = np.where(
                    self.storage_gate & np.isfinite(self.arx_theta[:, 5]),
                    self.arx_theta[:, 5] / np.maximum(1.0 + self.arx_theta[:, 1] / 20.0, 0.25),
                    r_th[:, 5],
                )
                g_eff = np.clip(0.5 * r_th[:, 5] + 0.5 * arx_g, 0.015, 1.50)
                g_cond = applied["conductance"] / 1000.0
                denom = 1.0 + g_eff * g_cond
                pwr_hvac_kw = g_cond * (applied["supply"] - old) + applied["reheat"] / 1000.0
                x_feat = ref._features(old, applied["outside"], applied["mode"], applied["slow"])
                d_struct = np.einsum("ij,ij->i", r_th[:, :5], x_feat)

                dt_obs = np.clip(observed - old, -5.0, 5.0)
                # Unmodeled temperature innovation in Kelvin (zero-residual so +70W/person never washes out!)
                r_raw_k = dt_obs - (d_struct + g_eff * pwr_hvac_kw) / denom
                # Exact Kelvin shift per single occupant (+0.070 kW)
                mu_1_k = (0.070 * g_eff) / denom
                mu_slot_k = w_slots * mu_1_k

                if np.all(np.isfinite(r_raw_k)):
                    if prev_obs_tot <= 1e-6:
                        est_occ_prev = np.zeros(self.n_zones, dtype=float)
                    elif prev_obs_tot >= max_bldg_occ - 1e-6:
                        est_occ_prev = np.full(self.n_zones, w_slots, dtype=float)
                    else:
                        est_occ_prev = w_slots * p_prev_bel

                    b0_sample_k = r_raw_k - est_occ_prev * mu_1_k
                    exact_known = (prev_obs_tot <= 1e-6) or (prev_obs_tot >= max_bldg_occ - 1e-6)
                    if not np.all(self._occ_b0_init):
                        self._occ_b0_k = np.where(self._occ_b0_init, self._occ_b0_k, b0_sample_k)
                        self._occ_b0_init[:] = True
                    elif exact_known:
                        self._occ_b0_k = 0.78 * self._occ_b0_k + 0.22 * b0_sample_k
                    elif 9.25 <= hour <= 13.05:
                        self._occ_b0_k = 0.94 * self._occ_b0_k + 0.06 * b0_sample_k

                    if 0.0 < prev_obs_tot < max_bldg_occ - 1e-6:
                        anom_k = r_raw_k - self._occ_b0_k
                        # Remove building-wide common-mode weather drift while keeping per-zone occupancy signal
                        resid_curr = anom_k - est_occ_prev * mu_1_k
                        common_k = float(np.median(resid_curr))
                        r_occ_k = anom_k - common_k

                        # Real-time robust MAD noise floor in Kelvin across zones (min 0.0055 K for convection shuffle)
                        mad_k = float(np.median(np.abs(resid_curr - common_k)))
                        sigma_k = max(0.0055, min(0.035, 1.4826 * mad_k + 0.003))

                        p_c = np.clip(p_prev_bel, 1e-4, 1.0 - 1e-4)
                        logits_prev = np.log(p_c / (1.0 - p_c))
                        # Tempered (0.55x) Neyman-Pearson matched-filter log-likelihood ratio in Kelvin
                        llr_level = np.clip(
                            0.55 * (mu_slot_k / (sigma_k ** 2)) * (r_occ_k - 0.5 * mu_slot_k),
                            -2.2,
                            2.2,
                        )
                        logits_prev = logits_prev + llr_level

                        # Pre-adaptation neural innovation jump on exact transition steps (`N_{k-1} != N_{k-2}`)
                        d_occ = prev_obs_tot - self._prev_obs_occ_total
                        if self.neural_prefit is not None and abs(d_occ) >= 0.5:
                            e_nn = np.clip(observed - self.neural_prefit, -0.5, 0.5)
                            e_nn_c = e_nn - float(np.median(e_nn))
                            sig_nn = max(0.0045, min(0.025, 1.4826 * float(np.median(np.abs(e_nn_c))) + 0.002))
                            llr_jump = np.clip(0.85 * (mu_1_k / (sig_nn ** 2)) * e_nn_c, -3.0, 3.0)
                            logits_prev = logits_prev + llr_jump

                        p_prev_bel = _project_probabilities_to_sum(logits_prev, prev_obs_tot / w_slots)

        # --- Step B: Exact Markov Transition `I_{k-1} -> I_k` with `cur_tot` (`N_k`) ---
        if not mode_now or cur_tot <= 0.0:
            self._occ_slot_p.fill(0.0)
            self._occ_slot_p_prev.fill(0.0)
            if not mode_now:
                self._occ_peak13_p.fill(1.0)
            self._prev_obs_occ_total = prev_obs_tot
            self._last_obs_occ_total = cur_tot
            self._occ_prev_mode = mode_now
            return

        if cur_tot >= max_bldg_occ - 1e-6:
            self._occ_slot_p.fill(1.0)
            self._occ_slot_p_prev.fill(1.0)
            if hour < 13.05:
                self._occ_peak13_p.fill(1.0)
            self._prev_obs_occ_total = prev_obs_tot
            self._last_obs_occ_total = cur_tot
            self._occ_prev_mode = mode_now
            return

        prev_sum = float(np.sum(p_prev_bel) * w_slots)
        if prev_sum <= 1e-6:
            p_prior = np.full(self.n_zones, cur_tot / max_bldg_occ, dtype=float)
        elif cur_tot > prev_sum + 1e-6 and hour < 13.05:
            away_slots = max(max_bldg_occ - prev_sum, 1e-6)
            alpha = min(1.0, (cur_tot - prev_sum) / away_slots)
            p_prior = p_prev_bel + (1.0 - p_prev_bel) * alpha
        elif cur_tot < prev_sum - 1e-6:
            beta = min(1.0, (prev_sum - cur_tot) / max(prev_sum, 1e-6))
            p_prior = p_prev_bel * (1.0 - beta)
        else:
            p_prior = p_prev_bel

        p_prior = np.clip(p_prior, 1e-4, 1.0 - 1e-4)
        p_post = _project_probabilities_to_sum(np.log(p_prior / (1.0 - p_prior)), cur_tot / w_slots)

        if hour < 13.05:
            self._occ_peak13_p = np.maximum(0.15, p_post.copy())
        else:
            capped = np.minimum(p_post, np.minimum(1.0, self._occ_peak13_p + 0.06))
            if float(np.sum(capped)) * w_slots >= cur_tot - 1e-3:
                c_clip = np.clip(capped, 1e-4, 1.0 - 1e-4)
                p_post = _project_probabilities_to_sum(np.log(c_clip / (1.0 - c_clip)), cur_tot / w_slots)
            self._occ_peak13_p = np.maximum(p_post, 0.97 * self._occ_peak13_p)

        self._occ_slot_p = p_post
        self._occ_slot_p_prev = p_post.copy()
        self._prev_obs_occ_total = prev_obs_tot
        self._last_obs_occ_total = cur_tot
        self._occ_prev_mode = mode_now

    def _learn(self, observed):
        # Run filter BEFORE `super()._learn` so `neural_prefit` and `reference_observer` are unadapted on `I_{k-1}`!
        if self.ENABLE_CAUSAL_BAYES_OCC:
            self._update_causal_occupancy_filter(observed)
        super()._learn(observed)

    def _band(self, obs, t):
        # Bypass V8CleanAnalyticalPolicy's old buggy `wb_zone_occ` block by calling `V8BreakthroughPolicy._band`!
        low, high, mode = super(V8CleanAnalyticalPolicy, self)._band(obs, t)
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])

        if not mode or self._standby_all_off or float(np.min(low)) <= standby_min + 1.0:
            return low, high, mode

        hour = float(self.step_meta["hour"])

        # --- Path A: Bug-fixed White-Box Afternoon / Full-Day Occupancy Oracles (NEVER shut off at 06:00 AM!) ---
        if self.wb_mode in ("afternoon_vac_fixed", "fullday_occ_fixed") and self.wb_zone_occ is not None:
            occ_z = self.wb_zone_occ
            tot_occ = float(np.sum(occ_z))
            if hour >= 13.10:
                if tot_occ <= 0.0:
                    self._standby_all_off = True
                    low[:] = standby_min
                    high[:] = standby_max
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
                    return low, high, mode

                low = low.copy()
                high = high.copy()
                for grp in self.groups:
                    if not grp.size:
                        continue
                    vac_g = occ_z[grp] <= 0.0
                    if np.all(vac_g):
                        # Entire AHU is permanently empty for rest of today -> full AHU shutoff!
                        low[grp] = standby_min
                        high[grp] = standby_max
                        self.v8_vac_ahu_off_steps += 1
                    elif np.any(vac_g):
                        # Mixed AHU: neighbor-safe setback prevents partition chill & cold return air!
                        low[grp] = np.where(vac_g, np.minimum(low[grp], self.VAC_MIXED_SETBACK_LO_K), low[grp])
                        high[grp] = np.where(vac_g, np.maximum(high[grp], self.VAC_MIXED_SETBACK_HI_K), high[grp])
                        self.v8_vac_zone_steps += int(np.sum(vac_g))
                low, high = self._ordered_band(low, high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
                return low, high, mode
            elif self.wb_mode == "fullday_occ_fixed" and 6.40 <= hour < 12.40 and tot_occ > 0.0:
                # Morning awaiting-arrival zones: hold 1-step-recoverable [293.1, 297.9] readiness band
                vac = occ_z <= 0.0
                if np.any(vac):
                    low = np.where(vac, np.minimum(low, float(self.comfort_band[0]) - 0.9), low)
                    high = np.where(vac, np.maximum(high, float(self.comfort_band[1]) + 0.9), high)
                    low, high = self._ordered_band(low, high)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
                    self.v8_vac_zone_steps += int(np.sum(vac))
                    return low, high, mode

        # --- Path B: 100% Causal Bayesian Per-Zone Occupancy Afternoon Relaxation (`hour >= 13.25`) ---
        if self.ENABLE_CAUSAL_BAYES_OCC and hour >= 13.25 and self._last_obs_occ_total > 0.0:
            w_slots = float(self._occ_slots_per_zone)
            p_present_zone = 1.0 - ((1.0 - self._occ_slot_p) ** w_slots)
            exp_n_zone = w_slots * self._occ_slot_p

            low = low.copy()
            high = high.copy()
            changed_any = False
            for grp in self.groups:
                if not grp.size:
                    continue
                # Full AHU early shutoff ONLY when total expected occupants on this AHU < 0.14!
                if float(np.sum(exp_n_zone[grp])) <= self.BAYES_AHU_VAC_SUM_THRESH and np.all(
                    p_present_zone[grp] <= self.BAYES_VAC_PROB_THRESH
                ):
                    low[grp] = standby_min
                    high[grp] = standby_max
                    self.v8_vac_ahu_off_steps += 1
                    changed_any = True
                else:
                    conf_vac = p_present_zone[grp] <= self.BAYES_VAC_PROB_THRESH
                    if np.any(conf_vac):
                        # Gentle 2.2 K setback on >92%-confident vacant zones on mixed AHUs
                        low[grp] = np.where(conf_vac, np.minimum(low[grp], float(self.comfort_band[0]) - 2.2), low[grp])
                        high[grp] = np.where(conf_vac, np.maximum(high[grp], float(self.comfort_band[1]) + 2.2), high[grp])
                        self.v8_vac_zone_steps += int(np.sum(conf_vac))
                        changed_any = True
            if changed_any:
                low, high = self._ordered_band(low, high)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()

        return low, high, mode

    def _zone_comfort_weights(self, group: np.ndarray, active_zone: np.ndarray) -> np.ndarray:
        """Return per-zone comfort weights (mean ~1.0) for `_candidate_objectives` and `_refine_arx_choice`."""
        standby_w = active_zone.astype(float)
        if not self.plan_mode:
            return standby_w
        hour = float(self.step_meta["hour"])
        if self.wb_mode in ("afternoon_vac_fixed", "fullday_occ_fixed") and self.wb_zone_occ is not None:
            tot_occ = float(np.sum(self.wb_zone_occ))
            if tot_occ <= 0.0:
                return standby_w
            if self.wb_mode == "afternoon_vac_fixed" and hour < 13.10:
                return standby_w
            w_ex = (self.wb_zone_occ[group] / tot_occ) * self.n_zones
            vac_w = 0.08 if (self.wb_mode == "fullday_occ_fixed" and hour < 12.40) else 0.02
            return np.where(self.wb_zone_occ[group] > 0.0, w_ex, vac_w * standby_w)
        if self.ENABLE_CAUSAL_BAYES_OCC and self._last_obs_occ_total > 0.0 and self.step_count >= 24:
            w_slots = float(self._occ_slots_per_zone)
            exp_n = w_slots * self._occ_slot_p[group]
            w_post = (exp_n / max(self._last_obs_occ_total, 1e-6)) * self.n_zones
            gamma = self.BAYES_GAMMA_TRUST if hour >= 13.0 else 0.45
            return standby_w * ((1.0 - gamma) * 1.0 + gamma * w_post)
        return standby_w

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        """Fix Bug B: keep neural refinement active on mixed AHUs where SOME zones are relaxed/standby!"""
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        standby_min = float(self.parameters["standby_minimum"])
        active_zone = low[group] > standby_min + 1.0
        if self.plan_mode and not np.any(active_zone):
            return choice
        if np.all(active_zone) and not (
            self.ENABLE_CAUSAL_BAYES_OCC or self.wb_mode in ("afternoon_vac_fixed", "fullday_occ_fixed")
        ):
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )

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
            return choice

        t_grp = temperature[group]
        z_weights = self._zone_comfort_weights(group, active_zone)
        c_lo = np.where(active_zone, np.minimum(low[group], self.comfort_band[0]), standby_min)
        c_hi = np.where(active_zone, np.maximum(high[group], self.comfort_band[1]), float(self.parameters["standby_maximum"]))
        min_sig = self.B4_MIN_SIGMA_K
        base_sigma = min_sig + 0.5 * self.prefit_err[group]
        scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], min_sig, 0.25)
        shadow = self._eod_kappa() * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))

        def _weighted_obj(ch):
            if not ch["run"]:
                pr = t_grp + self.off_prediction[group, 0]
                pw = 0.0
            else:
                dl = self._delivered(ch, t_grp, outside)
                pr = self._next(group, t_grp, dl["conductance"], dl["supply"], dl["reheat"])
                pw = self._energy_w(dl, t_grp, outside, water)
            rg = float(shadow * (_expected_regret_k(pr, c_lo, c_hi, scale) * z_weights).sum())
            return pw + rg, pr, pw

        cur_obj, cur_pred, cur_pwr = _weighted_obj(choice)
        if not np.all(np.isfinite(cur_pred)):
            return choice

        # Tightening pass on active occupied zones if neural model predicts shortfall below `c_lo` / above `c_hi`
        occ_focus = active_zone & (z_weights >= 0.35)
        if np.any(occ_focus):
            direction = 1.0 if heating else -1.0
            bound = (c_lo + 0.012) if heating else (c_hi - 0.012)
            gap = np.where(occ_focus, np.maximum(direction * (bound - cur_pred), 0.0), 0.0)
            if np.any(gap > self.MIN_GUARD_DISAGREEMENT_K):
                arx_resp = self.arx_theta[group, 5] / np.maximum(1.0 + self.arx_theta[group, 1] / 20.0, 0.25)
                st_resp = np.where(self.storage_gate[group] & np.isfinite(arx_resp) & (arx_resp > 0.01), arx_resp, np.maximum(self.theta[group, 5], 0.01))
                inc = np.clip(heating_target_increment(gap, self.theta[group, 5], st_resp, choice["conductance"]), 0.0, 0.28)
                req = (low if heating else high).copy()
                req[group] = (low[group] if heating else high[group]) + direction * np.where(occ_focus, inc, 0.0)
                tight = self._plain_choice(
                    group, temperature, free, req if heating else low, high if heating else req, max_flow, outside, water
                )
                t_obj, t_pred, _ = _weighted_obj(tight)
                if np.all(np.isfinite(t_pred)) and t_obj <= cur_obj + 5.0:
                    return tight
                self.v8_b3_veto_spikes += 1

        return choice

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_vac_zone_steps": self.v8_vac_zone_steps,
            "v8_vac_ahu_off_steps": self.v8_vac_ahu_off_steps,
            "v8_occ_slots_per_zone": self._occ_slots_per_zone,
        }


class V8CausalBayesOccPolicy(V8CleanAnalyticalV2Policy):
    name = "energy_balanced_v8_bayes_occ"
    ENABLE_CAUSAL_BAYES_OCC = True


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
from experiments import v8_occ_bayes_colab as ob
from policies.energy_balanced_v7 import ThermalStorageNeuralMpcPolicy

diag.remote_setup()


def compute_uncoupled_zone_temps_and_R(sim, policy):
    b = sim.building
    solver = sim._solver
    ts = sim.current_timestamp
    ambient = sim._weather_controller.get_current_temp(ts)
    h_conv = sim._weather_controller.get_air_convection_coefficient(ts)
    room_dict = b.room_dict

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
        # Exact 4 positional arguments before keyword `air_side_conductance`!
        field_y = solver.solve(
            b.temp, b.input_q, ambient, h_conv,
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

    # IMPORTANT: OOD directories were already generated sequentially in `main()`, do NOT call `pair_directory` concurrently!
    folder = (diag.OOD / scenario) if scenario.startswith("ood_") else (diag.TRAIN / scenario)
    random.seed(0)
    np.random.seed(0)
    env = ev.load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = ev.create_building_meta_data(env, folder)

    if variant == "V7_Baseline":
        cls = ThermalStorageNeuralMpcPolicy
    elif variant == "V8_CausalBayesOcc":
        cls = ob.V8CausalBayesOccPolicy
    else:
        cls = ob.V8CleanAnalyticalV2Policy

    policy = ev.initialize_policy(cls, meta, spec)
    if variant == "Oracle_BugFixed_AfternoonVac":
        policy.wb_mode = "afternoon_vac_fixed"
    elif variant == "Oracle_BugFixed_FullDayOcc":
        policy.wb_mode = "fullday_occ_fixed"
    elif variant == "Oracle_Exact1StepPDE_Fixed":
        policy.wb_mode = "exact_pde"

    obs, _ = env.reset()
    sim, fn = env.building.simulator, env.reward_function
    plant = diag.Plant(sim)
    comfort = diag.Comfort(sim.hvac.schedule.comfort_temp_window)

    total_loss = comfort_loss = energy_loss = carbon_loss = 0.0
    step_ms = []
    # Filter accuracy telemetry for V8_CausalBayesOcc (post-action evaluation only, never fed into policy!)
    occ_corr_sum = 0.0
    occ_corr_n = 0
    mor_corr_sum = 0.0
    mor_corr_n = 0
    vac_pred_true = 0
    vac_pred_total = 0

    for i in range(steps):
        ts = sim.current_timestamp
        local = sim.hvac.schedule._localize_or_convert_timezone(ts)
        minute = local.hour * 60 + local.minute
        before = sim.building.get_zone_average_temps()
        outside = sim._weather_controller.get_current_temp(ts)

        true_occ = (
            get_true_zone_occ(sim, policy)
            if variant in ("Oracle_BugFixed_AfternoonVac", "Oracle_BugFixed_FullDayOcc", "V8_CausalBayesOcc")
            else None
        )
        if variant in ("Oracle_BugFixed_AfternoonVac", "Oracle_BugFixed_FullDayOcc"):
            policy.wb_zone_occ = true_occ
        elif variant == "Oracle_Exact1StepPDE_Fixed":
            obs = obs.copy()
            for zi, zid in enumerate(policy.zone_ids):
                rname = sim.hvac.get_zones_for_vav(zid)[0]
                idx_obs = policy.zone_obs[zi]
                norm = policy.obs_norm.get("zone_air_temperature_sensor", {})
                if norm and not (150.0 < float(obs[idx_obs]) < 450.0):
                    mean = float(norm.get("sample_mean", 295.0))
                    std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 25.0))))
                    obs[idx_obs] = (before[rname] - mean) / max(std, 1e-9)
                else:
                    obs[idx_obs] = before[rname]
            policy.parameters["observation_delay"] = 0
            y_pol, R_pol = compute_uncoupled_zone_temps_and_R(sim, policy)
            policy.wb_pde_uncoupled_z = y_pol
            policy.wb_pde_R = R_pol

        t0 = time.perf_counter()
        raw = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        # Measure causal occupancy filter quality AFTER get_action (strictly read-only telemetry!)
        if variant == "V8_CausalBayesOcc" and true_occ is not None and 385 <= minute < 1135:
            t_sum = float(np.sum(true_occ))
            if 1.0 <= t_sum <= (policy._occ_slots_per_zone * policy.n_zones - 1.0):
                est_n = policy._occ_slots_per_zone * policy._occ_slot_p
                if np.std(true_occ) > 1e-6 and np.std(est_n) > 1e-6:
                    corr_val = float(np.corrcoef(true_occ, est_n)[0, 1])
                    if minute >= 780:
                        occ_corr_sum += corr_val
                        occ_corr_n += 1
                    else:
                        mor_corr_sum += corr_val
                        mor_corr_n += 1
                if minute >= 780:
                    p_pres = 1.0 - ((1.0 - policy._occ_slot_p) ** policy._occ_slots_per_zone)
                    pred_vac = p_pres <= policy.BAYES_VAC_PROB_THRESH
                    if np.any(pred_vac):
                        vac_pred_total += int(np.sum(pred_vac))
                        vac_pred_true += int(np.sum(pred_vac & (true_occ <= 0.0)))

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
    pdiag = policy.experiment_diagnostics()
    if variant == "V8_CausalBayesOcc":
        pdiag["mor_occ_corr_mean"] = mor_corr_sum / max(1, mor_corr_n)
        pdiag["aft_occ_corr_mean"] = occ_corr_sum / max(1, occ_corr_n)
        pdiag["aft_vac_precision"] = vac_pred_true / max(1, vac_pred_total)
        pdiag["aft_vac_predictions"] = vac_pred_total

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
        policy_diagnostics=pdiag,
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

    # Pre-generate all OOD scenario directories sequentially ONCE before multiprocessing!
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
    remote_stage = "/content/work/v8_ob"
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "v8_ob_bundle.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(ROOT / "policies/energy_balanced_v7.py", "policies/energy_balanced_v7.py")
            zf.write(ROOT / "experiments/diag_v3_worker.py", "experiments/diag_v3_worker.py")
            zf.write(ROOT / "experiments/v8_breakthrough_candidates.py", "experiments/v8_breakthrough_candidates.py")
            zf.write(ROOT / "experiments/v8_whitebox_oracle_probe.py", "experiments/v8_whitebox_oracle_probe.py")
            zf.write(ROOT / "experiments/v8_occ_bayes_colab.py", "experiments/v8_occ_bayes_colab.py")
            zf.write(ROOT / "results/v3_diagnostic/ood10_spec.json", "results/v3_diagnostic/ood10_spec.json")
            zf.writestr("v8_ob/worker.py", REMOTE_WORKER)
            zf.writestr("v8_ob/plan.json", json.dumps({"tasks": tasks, "steps": steps}))
        retry(lambda: cli("upload", "-s", session, zpath, "/content/v8_ob_bundle.zip"))

    launch = f"""
import os, subprocess, sys, zipfile
from pathlib import Path
p = Path('/content/work')
with zipfile.ZipFile('/content/v8_ob_bundle.zip') as z:
    z.extractall(p)
spec = p / 'ood10_spec.json'
if not spec.exists():
    spec.symlink_to(p / 'results/v3_diagnostic/ood10_spec.json')
stage = p / 'v8_ob'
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
    mock_verify_policy(V8CleanAnalyticalV2Policy)
    mock_verify_policy(V8CausalBayesOccPolicy)
    print("[local-mock] V8CleanAnalyticalV2Policy & V8CausalBayesOccPolicy verified (0 simulator).", flush=True)

    variants = [
        "V7_Baseline",
        "V8_CleanAnalytical_v2",
        "V8_CausalBayesOcc",
        "Oracle_BugFixed_AfternoonVac",
        "Oracle_BugFixed_FullDayOcc",
    ]
    stage_dir = ROOT / "results/v8_occ_bayes"
    ep_dir = stage_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Seed already-verified 9-day V7_Baseline episodes from results/v8_whitebox_probe/episodes/
    wb_ep = ROOT / "results/v8_whitebox_probe/episodes"
    for sc in PROBE_SCENARIOS:
        fn = episode_fname("V7_Baseline", sc)
        src = wb_ep / fn
        dst = ep_dir / fn
        if src.exists() and not dst.exists():
            dst.write_text(src.read_text())

    all_tasks = [
        (v, sc)
        for sc in PROBE_SCENARIOS
        for v in variants
        if not (ep_dir / episode_fname(v, sc)).exists()
    ]
    print(f"[occ-bayes-probe] Pending tasks: {len(all_tasks)} (steps={PROBE_STEPS})", flush=True)

    if all_tasks:
        before = account()
        print("[before]", before, flush=True)
        run_tag = uuid.uuid4().hex[:5]
        attempted, active = [], []
        t0 = time.monotonic()
        try:
            for i in range(min(3, len(all_tasks))):
                sname = f"sbv8ob_{run_tag}_{i+1}"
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
            print(f"[occ-bayes-probe] Completed {len(all_tasks)} tasks in {time.monotonic()-t0:.1f}s", flush=True)
        finally:
            for sname in attempted:
                try:
                    stop_session(sname)
                except Exception:
                    pass
            after = account()
            print("[after]", after, flush=True)

    table = {}
    for v in variants:
        tr, od, cf = [], [], []
        per_sc = {}
        for sc in PROBE_SCENARIOS:
            p = ep_dir / episode_fname(v, sc)
            if not p.exists():
                continue
            d = read_json(p)
            val = float(d["score"]["total_score"])
            per_sc[sc] = val
            (od if sc.startswith("ood_") else tr).append(val)
            cf.append(float(d["score"]["comfort_score"]))
        kp = 0.676 * fmean(tr) + 0.324 * fmean(od)
        table[v] = dict(proxy=kp, train=fmean(tr), ood=fmean(od), comf=fmean(cf), per_scenario=per_sc)

    b_kp = table["V7_Baseline"]["proxy"]
    print("\n================ 9-DAY CAUSAL BAYES OCC & ORACLE SUMMARY ================", flush=True)
    for v in variants:
        r = table[v]
        print(
            f"{v:30s} | proxy={r['proxy']:.6f} ({100*(r['proxy']-b_kp)/b_kp:+.2f}%) | "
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
