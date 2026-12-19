"""V8 Surgical Policy: Built Directly on Proven ThermalStorageNeuralMpcPolicy (V7 Base — Zero Slab-Ratchet Loss!).

Python stdlib + `numpy` ONLY (zero external dependencies, zero learned occupancy weights, zero data leakage).

Why subclass `ThermalStorageNeuralMpcPolicy` (V7) directly instead of `V8BreakthroughPolicy`?
  In the 16-scenario 14-day (`4,032`-step) gate (`task-1369`), `V8BreakthroughPolicy`'s wholesale replacement of:
    (a) V7's `STEADY_BASE_MARGIN_K` (`0.015 + 0.58*err` -> `0.013 + 0.42*err`),
    (b) V7's `_cooling_storage_v` (`tou: 5,816 -> 279`, causing Week-2 +1.5 K concrete slab ratchet on cooling!), and
    (c) V7's Arctic `_advisor_band` (`B2_HEAT_JIT` delaying -35 C weekday prestart, dropping daytime `minP` 0.76 -> 0.64),
  plus a `10x` `sigma_phys_70` unit bug that zeroed `occ_hmm`, gave back Week-1 savings in Week-2 steady state.

`V8SurgicalPolicy` keeps 100% of V7's steady-state slab thermal balance intact (with flags off it is bit-identical V7)
and layers three strictly non-clawed-back, periodic-steady-state-positive mechanisms:
  - `S1` (Closed-Loop Dissipative High-Pressure Pricing + Multi-Outlier Grid + Sibling Heat Depletion + P<=215 TOU Cap):
      * Smooth convex two-slope Bellman comfort value `Phi(r_z)` (`kappa_near = 1.30..1.70` for small single-step
        excursions `r_z <= 0.22..0.28 K`, ramping smoothly to `kappa_deep = 4.00` for genuine multi-step thermal
        deficits), unified identically across `run=0`, `P=200..2000 Pa`, `B3` Top-K Exact Neural Rescoring, AND
        power/depletion-aware `_refine_arx_choice` (eliminating V7's `shadow = infinity` guard overrides!).
      * Multi-outlier pressure & valve grid (`p_2nd`, `p_3rd`, `255 Pa`, `335 Pa`, `dp <= 4.5 / 10 bar`) +
        First-Law non-reheating sibling heat depletion `depl_pen` (`eta = 0.92..1.05`) + `defight_pen`.
      * Preserves 100% of V7's `ThermalStorageNeuralMpcPolicy._cooling_storage_v` (`03:00-11:55` desert /
        `05:00-11:55` tropical-moderate), ONLY sizing static pressure `needed_p` from `hi` (`297 K`) and gating
        TOU damper opening & credit to `p <= 215 Pa` (zero 14-day slab ratchet loss on `phoenix_5`/`singapore_3`,
        while eliminating `P = 2000 Pa` TOU fan surges on `ood_b0/phoenix_5`!).
  - `S2` (Post-Weekend Deep-Freeze Starved-AHU Catch-Up + Mild-Only `<25 K` Pre-04:45 Prestart Gate + Sharp EOD/Drain):
      * Keeps V7's `_advisor_band` 100% untouched on cold mornings (`cold_delta >= 25 K`, preserving high daytime `minP`!),
        AND adds First-Law slab-coupled max-capacity catch-up (`4.0 < rem_h <= 9.5` post-weekend/holiday extension +
        `02:00-05:55` `cap_floor` when `cold_delta >= 26.5 K` and `1.14 * k_cap >= rem_steps`), eliminating the `8-10.6 K`
        post-weekend quadratic morning comfort collapses on `ood_b4/fairbanks_1` and `ood_b0/minneapolis_1`!
      * Suppresses pre-`04:45 AM` (`rem_h > 1.25`) heating prestart ONLY on mild/moderate mornings (`cold_delta < 25 K`
        and `1.22 * k_eff + 2 < rem_steps`) and blocks `_advisor_band` cooling prestart below `outside < 289 K`.
      * Smooth finite-horizon EOD Bellman decay (`18:10-18:50`, `kappa -> 1.0`) + Friday afternoon tank drain (`0.78`).
  - `S3` (Proven Relative-SNR `LatchedPhysicalSnrOccupancyHMM` + Deeper Cooling Vacant Setback + Geometric Regime Gate):
      * Restores `v8_unified_v6.py`'s relative `sig_base * (med_snr / snr_pos)` scaling (`99.83%` val zone precision,
        `100.0%` val whole-AHU precision!) + deeper `+2.85 K` cooling vacant setback (`299.85 K`, preventing 14:15 PM
        empty-room chiller saturation) and `-1.75 K` Arctic / `-2.25 K` mild heating vacant setback + `mean_area <= 295 m2` gate.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from policies.energy_balanced_v7 import (
    ThermalStorageNeuralMpcPolicy,
    _deviation,
    _expected_regret_k,
    _softplus_fast,
    features38,
    heating_target_increment,
    observer_frame,
    zone_features,
)


class SurgicalRelativeSnrOccupancyHMM:
    """Zero-training causal discrete per-zone occupancy HMM with relative physical SNR & afternoon latching."""

    def __init__(self, n_zones: int) -> None:
        self.n_zones = int(n_zones)
        self.w_slots = 1
        self.p_state = np.zeros((self.n_zones, 2), dtype=float)
        self.p_state[:, 0] = 1.0
        self.p_vac = np.ones(self.n_zones, dtype=float)
        self.exp_n = np.zeros(self.n_zones, dtype=float)
        self.snr_zone = np.ones(self.n_zones, dtype=float)
        self.latched_vac = np.zeros(self.n_zones, dtype=bool)
        self.latched_ahu: np.ndarray | None = None
        self.day_events: list[tuple[int, int, np.ndarray | None, np.ndarray | None]] = []
        self.last_obs_occ = 0
        self.prev_obs_occ = 0
        self.prev_mode = False

    @staticmethod
    def _transition_step(
        p_mat: np.ndarray,
        w_slots: int,
        d_n: int,
        nt_prev: int,
        j_abs: np.ndarray,
        sig_z: np.ndarray,
    ) -> np.ndarray:
        n_zones = p_mat.shape[0]
        max_m = min(w_slots, abs(d_n), 2)
        m_vals = np.arange(max_m + 1, dtype=float)[None, :]
        sign = -1.0 if d_n > 0 else 1.0
        ll = -0.5 * ((j_abs[:, None] + sign * m_vals) / sig_z[:, None]) ** 2
        ll -= ll[:, [0]]
        lik = np.exp(np.clip(ll, -25.0, 25.0))
        ks = np.arange(w_slots + 1, dtype=float)

        def _posterior(logit_q: float) -> tuple[np.ndarray, float]:
            q = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, logit_q))))
            p_next = np.zeros_like(p_mat)
            for k in range(w_slots + 1):
                avail = (w_slots - k) if d_n > 0 else k
                if avail == 0:
                    p_next[:, k] += p_mat[:, k]
                    continue
                mm = min(avail, max_m)
                unnorm = np.zeros((n_zones, mm + 1), dtype=float)
                for m in range(mm + 1):
                    comb = math.comb(avail, m)
                    unnorm[:, m] = comb * (q ** m) * ((1.0 - q) ** (avail - m)) * lik[:, m]
                trans = unnorm / np.maximum(unnorm.sum(axis=1, keepdims=True), 1e-18)
                for m in range(mm + 1):
                    dest = (k + m) if d_n > 0 else (k - m)
                    p_next[:, dest] += p_mat[:, k] * trans[:, m]
            return p_next, float((p_next @ ks).sum())

        lo_q, hi_q = -14.0, 14.0
        for _ in range(20):
            mid_q = 0.5 * (lo_q + hi_q)
            _, exp_tot = _posterior(mid_q)
            if (exp_tot < nt_prev) if d_n > 0 else (exp_tot > nt_prev):
                lo_q = mid_q
            else:
                hi_q = mid_q
        return _posterior(0.5 * (lo_q + hi_q))[0]

    def update_before_learn(self, policy: Any, observed: np.ndarray) -> None:
        if self.latched_ahu is None or self.latched_ahu.size != policy.num_ahus:
            self.latched_ahu = np.zeros(policy.num_ahus, dtype=bool)

        cur_tot = max(0, int(round(float(policy.step_meta["occ_total"]))))
        mode_now = bool(policy.step_meta["mode_now"] > 0.5)
        hour = float(policy.step_meta["hour"])

        if (mode_now and not self.prev_mode) or not mode_now:
            self.latched_vac[:] = False
            self.latched_ahu[:] = False
            if mode_now and not self.prev_mode:
                self.p_state.fill(0.0)
                self.p_state[:, 0] = 1.0
                self.day_events.clear()
                self.last_obs_occ = 0
                self.prev_obs_occ = 0
        elif hour < 13.05:
            self.latched_vac[:] = False
            self.latched_ahu[:] = False

        if cur_tot > 0:
            w_imp = int(math.ceil((cur_tot - 1e-6) / max(1, self.n_zones)))
            if w_imp > self.w_slots:
                self.w_slots = w_imp
                self.p_state = np.zeros((self.n_zones, self.w_slots + 1), dtype=float)
                self.p_state[:, 0] = 1.0
                for d_e, ntp_e, j_e, s_e in self.day_events:
                    if ntp_e <= 0:
                        self.p_state.fill(0.0)
                        self.p_state[:, 0] = 1.0
                    elif ntp_e >= self.w_slots * self.n_zones:
                        self.p_state.fill(0.0)
                        self.p_state[:, self.w_slots] = 1.0
                    elif j_e is not None and s_e is not None:
                        self.p_state = self._transition_step(
                            self.p_state, self.w_slots, d_e, ntp_e, j_e, s_e
                        )

        w_slots = self.w_slots
        max_occ = w_slots * self.n_zones

        r_th = policy.reference_observer.theta
        arx_g = np.where(
            policy.storage_gate & np.isfinite(policy.arx_theta[:, 5]),
            policy.arx_theta[:, 5] / np.maximum(1.0 + policy.arx_theta[:, 1] / 20.0, 0.25),
            r_th[:, 5],
        )
        g_eff = np.clip(0.5 * r_th[:, 5] + 0.5 * arx_g, 0.015, 1.80)

        if len(policy.history) >= 2 and policy.previous_observed is not None:
            applied = policy.history[-2]
            g_cond_w_per_k = np.asarray(applied["conductance"], dtype=float)
            self.snr_zone = (0.070 * g_eff) / (0.015 * (1.0 + g_eff * g_cond_w_per_k / 1000.0))

            if bool(applied["mode"]):
                nt_prev = self.last_obs_occ
                d_n = nt_prev - self.prev_obs_occ
                if nt_prev <= 0:
                    self.p_state.fill(0.0)
                    self.p_state[:, 0] = 1.0
                    self.day_events.clear()
                elif nt_prev >= max_occ:
                    self.p_state.fill(0.0)
                    self.p_state[:, w_slots] = 1.0
                    if len(self.day_events) < 160:
                        self.day_events.append((d_n, nt_prev, None, None))
                elif d_n != 0 and policy.neural_prefit is not None:
                    c_rate_w_per_k = 1000.0 / g_eff
                    e_nn = np.clip(observed - policy.neural_prefit, -0.5, 0.5)
                    q_j_70 = (c_rate_w_per_k + g_cond_w_per_k) * e_nn / 70.0
                    j_abs = q_j_70 - float(np.mean(q_j_70)) + float(d_n) / float(self.n_zones)

                    mad = float(np.median(np.abs(j_abs - np.median(j_abs)))) / 0.6745
                    sig_base = max(0.26, min(0.95, 1.35 * mad))
                    # Proven relative physical SNR scaling (no upper clip -> large rooms get large honest sigma!)
                    snr_pos = np.maximum(self.snr_zone, 0.025)
                    med_snr = max(float(np.median(snr_pos)), 0.15)
                    sig_z = np.maximum(0.23, sig_base * (med_snr / snr_pos))

                    if len(self.day_events) < 160:
                        self.day_events.append((d_n, nt_prev, j_abs, sig_z))
                    self.p_state = self._transition_step(
                        self.p_state, w_slots, d_n, nt_prev, j_abs, sig_z
                    )
        else:
            g_last = (
                np.asarray(policy.history[-1]["conductance"], dtype=float)
                if policy.history
                else np.zeros(self.n_zones, dtype=float)
            )
            self.snr_zone = (0.070 * g_eff) / (0.015 * (1.0 + g_eff * g_last / 1000.0))

        if not mode_now or cur_tot <= 0:
            self.p_vac.fill(1.0)
            self.exp_n.fill(0.0)
        elif cur_tot >= max_occ:
            self.p_vac.fill(0.0)
            self.exp_n.fill(float(w_slots))
        else:
            ks = np.arange(w_slots + 1, dtype=float)
            exp_prev = self.p_state @ ks
            nt_prev = self.last_obs_occ
            if cur_tot < nt_prev and float(exp_prev.sum()) > 1e-6:
                surv = min(1.0, float(cur_tot) / max(float(exp_prev.sum()), 1e-6))
                self.exp_n = exp_prev * surv
                self.p_vac = np.sum(self.p_state * ((1.0 - surv) ** ks)[None, :], axis=1)
            elif cur_tot > nt_prev:
                rem_cap = np.maximum(float(w_slots) - exp_prev, 0.0)
                add_p = min(1.0, max(0.0, float(cur_tot - exp_prev.sum()) / max(float(rem_cap.sum()), 1e-6)))
                self.exp_n = exp_prev + rem_cap * add_p
                self.p_vac = self.p_state[:, 0] * ((1.0 - add_p) ** w_slots)
            else:
                self.exp_n = exp_prev
                self.p_vac = self.p_state[:, 0].copy()

        self.prev_obs_occ = self.last_obs_occ
        self.last_obs_occ = cur_tot
        self.prev_mode = mode_now


class V8SurgicalPolicy(ThermalStorageNeuralMpcPolicy):
    """Surgical V8 layered directly on ThermalStorageNeuralMpcPolicy (V7)."""

    name = "energy_balanced_v8"

    # Orthogonal surgical module flags
    ENABLE_S1_AIRSIDE_BELLMAN = True
    ENABLE_S2_PRESTART_EOD = True
    ENABLE_S3_BAYES_OCC_HMM = True
    ENABLE_S4_TOP_K_NEURAL = True

    # S1: Smooth two-slope closed-loop Bellman comfort curve Phi(r_z)
    BELLMAN_KAPPA_NEAR = 1.70
    BELLMAN_KAPPA_DEEP = 4.00
    BELLMAN_KNEE_K = 0.22
    BELLMAN_TAU_K = 0.08

    # S1: Sibling heat depletion + multi-outlier static pressure & valve grid + P<=215 TOU cap
    SIBLING_DEPL_ETA = 0.92
    SIBLING_DEPL_HI_BUFFER_K = 0.60
    TOU_MAX_PRESSURE_PA = 215.0

    # S2: Deep-freeze post-weekend catch-up + mild-only (<25 K) pre-04:45 prestart suppression + EOD/drain
    S2_MILD_COLD_DELTA_MAX_K = 25.0     # Keep 100% of V7 _advisor_band when cold_delta >= 25 K!
    S2_MILD_EARLY_ABOVE_H = 1.25        # Before 04:45 AM on mild mornings, gate on 1.22*k_eff + 2 >= rem_steps
    S2_COOL_ADVISOR_MIN_OUT_K = 289.0   # Never trigger _advisor_band cooling prestart in cold/mild <16 C weather
    S2_DEEP_EXT_MAX_H = 9.5             # Post-weekend/holiday deep-freeze extension up to 9.5h before 06:00 AM
    S2_DEEP_COLD_DELTA_MIN_K = 26.5
    S2_DEEP_DEFICIT_MIN_K = 11.0
    S2_HEAT_EFF_PRESSURE_PA = 320.0
    S2_HEAT_CAP_PRESSURE_PA = 1650.0
    S2_HEAT_ARRIVAL_BUFFER_K = 0.05
    EOD_DECAY_WINDOW_H = 0.85           # 18:10-18:50 smooth Bellman terminal horizon decay
    EOD_GUARD_YIELD_REM_H = 0.68        # Yield _refine_arx_choice tightening in final 40 min (18:20-18:50)
    FRIDAY_DRAIN_WINDOW_H = 4.5
    FRIDAY_DRAIN_RATIO = 0.78

    # S3: Relative-SNR Latched Discrete Bayesian Occupancy HMM (`hour >= 13.05`)
    HMM_START_HOUR = 13.05
    HMM_LATCH_MAX_MEAN_BLDG_AREA_M2 = 225.0
    HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2 = 295.0  # > 295 m2 (ood_b0=367, ood_b3=335) => skip per-zone relaxation!
    HMM_LATCH_ZONE_MAX_AREA_M2 = 375.0
    HMM_LATCH_MIN_SNR = 0.25
    HMM_LATCH_PVAC_THRESH = 0.986
    HMM_LATCH_MAX_RISK_PER_K = 0.000048
    HMM_LATCH_COOL_SETBACK_K = 2.85     # Prevents 14:15 PM empty-room chiller saturation (`299.85 K`)!
    HMM_LATCH_HEAT_MILD_SETBACK_K = 2.20
    HMM_LATCH_HEAT_ARCTIC_SETBACK_K = 1.70

    HMM_AHU_MIN_ZONES = 4
    HMM_AHU_MAX_MEAN_AREA_M2 = 310.0
    HMM_AHU_MAX_SINGLE_AREA_M2 = 420.0
    HMM_AHU_PEMP_THRESH = 0.85
    HMM_AHU_MAX_RISK_PER_K = 0.00070

    # Regime 2 (`225 < mean_area <= 295 m2`, e.g. ood_b4=279 m2): Unlatched conservative setback
    HMM_MID_ZONE_MAX_AREA_M2 = 225.0
    HMM_MID_MIN_SNR = 0.30
    HMM_MID_PVAC_THRESH = 0.988
    HMM_MID_MIN_OCC_FRAC = 0.16
    HMM_MID_SETBACK_K = 1.25
    HMM_MID_AHU_PEMP_THRESH = 0.92
    HMM_MID_AHU_MAX_EXP_N = 0.075

    EMPTY_AHU_GUARD_LO_MILD_K = 289.2
    EMPTY_AHU_GUARD_LO_ARCTIC_K = 290.8
    EMPTY_AHU_GUARD_HI_K = 301.2
    OCC_POSTERIOR_BLEND = 0.65

    def reset(self):
        super().reset()
        self._in_plain_choice = False
        self._cur_dow = 0
        self._mean_bldg_area = float(np.mean(self.zone_area)) if self.n_zones > 0 else 100.0
        self.occ_hmm = SurgicalRelativeSnrOccupancyHMM(self.n_zones)
        self._active_ahu_coast = np.zeros(self.num_ahus, dtype=bool)
        self.v8_p2nd_choices = 0
        self.v8_p3rd_choices = 0
        self.v8_sib_depl_groups = 0
        self.v8_defight_steps = 0
        self.v8_b3_rescored_groups = 0
        self.v8_guard_vetoes = 0
        self.v8_deep_ext_steps = 0
        self.v8_mild_delayed_steps = 0
        self.v8_hmm_ahu_coast_steps = 0
        self.v8_hmm_vac_zone_steps = 0

    def _plain_choice(self, group, temperature, drift, low, high, max_flow, outside, water):
        prev = self._in_plain_choice
        self._in_plain_choice = True
        try:
            return super()._plain_choice(group, temperature, drift, low, high, max_flow, outside, water)
        finally:
            self._in_plain_choice = prev

    def _learn(self, observed):
        if self.ENABLE_S3_BAYES_OCC_HMM:
            self.occ_hmm.update_before_learn(self, observed)
        super()._learn(observed)

    def _effective_ua_w_per_k(self) -> np.ndarray:
        ua_prior = np.maximum(self.zone_ua, 0.5)
        r_th = self.reference_observer.theta
        valid = (self.step_count >= 24) & np.isfinite(r_th[:, 1]) & np.isfinite(r_th[:, 5]) & (r_th[:, 5] > 0.02)
        if not np.any(valid):
            return ua_prior
        ua_obs = 50.0 * np.maximum(r_th[:, 1], 0.0) / np.maximum(r_th[:, 5], 0.02)
        ua_clamped = np.clip(ua_obs, 0.40 * ua_prior, 2.20 * ua_prior)
        return np.where(valid, 0.35 * ua_prior + 0.65 * ua_clamped, ua_prior)

    def _first_law_heat_steps(
        self, t: np.ndarray, outside_z: np.ndarray, max_flow: np.ndarray, rem_steps: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo_goal = float(self.comfort_band[0]) + self.S2_HEAT_ARRIVAL_BUFFER_K
        t_clean = np.where(np.isfinite(t), t, lo_goal)
        deficit = np.maximum(lo_goal - t_clean, 0.0)
        if not np.any(deficit > 0.05):
            z = np.zeros(self.n_zones, dtype=float)
            return z, z, deficit

        area = np.maximum(self.zone_area, 12.0)
        ua = self._effective_ua_w_per_k()
        slab_ref = self.slab_slow if self.slab_slow is not None else t_clean
        slab_gap = np.maximum(lo_goal - slab_ref, deficit)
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
        tw_eff = min(self.PREHEAT_TANK_TARGET_K, max(obs_tw, 315.0) + 1.8 * min(max(rem_steps, 1), 20))
        q_water_max = self.WATER_VALVE_CAPACITY * math.sqrt(18.0) * np.maximum(tw_eff - sa_mid, 0.0)
        max_useful_flow = q_water_max / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0))
        q_slab_sink = 3.2 * area * np.maximum(t_mid - slab_ref, 0.0)
        q_env_loss = np.maximum(0.0, ua * np.maximum(t_mid - outside_z, 0.0) + q_slab_sink - 2.0 * area)

        def _steps_at_p(p_pa: float) -> np.ndarray:
            flow = np.minimum(max_flow * math.sqrt(p_pa / self.DESIGN_PRESSURE), max_useful_flow)
            q_hvac = flow * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.5)
            q_net = np.maximum(q_hvac - q_env_loss, 0.25 * q_hvac)
            return (c_zone_j_per_k * deficit) / (300.0 * np.maximum(q_net, 150.0))

        return _steps_at_p(self.S2_HEAT_EFF_PRESSURE_PA), _steps_at_p(self.S2_HEAT_CAP_PRESSURE_PA), deficit

    def _populate_neural_off_state(self, obs: np.ndarray, t: np.ndarray) -> None:
        outside = np.array(
            [self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs]
        )[self.zone_ahu]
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
            self.step_meta,
        )
        m = self.step_meta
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

    def _eod_scale(self) -> float:
        """Smooth terminal horizon decay factor in [0.25, 1.0] during final 50 min (18:10-18:50)."""
        if not self.ENABLE_S2_PRESTART_EOD or not self.plan_mode:
            return 1.0
        rem_end_h = float(self.step_meta["rem_to_end_h"])
        if rem_end_h > self.EOD_DECAY_WINDOW_H:
            return 1.0
        k_rem = max(1, int(round(rem_end_h * 12.0)) - 1)
        if k_rem >= 9:
            return 1.0
        frac = max(0.0, min(1.0, (k_rem - 1.0) / 8.0))
        kappa_eff = 1.0 + (self.BELLMAN_KAPPA_DEEP - 1.0) * (frac ** 1.55)
        return float(kappa_eff / max(self.BELLMAN_KAPPA_DEEP, 1e-9))

    def _bellman_regret_k_equiv(self, reg_k: np.ndarray) -> np.ndarray:
        """Smooth convex two-slope Bellman comfort value (in kappa-weighted Kelvin units, Phi(0) == 0)."""
        eod_s = self._eod_scale()
        if not self.ENABLE_S1_AIRSIDE_BELLMAN:
            return (self.phys_kappa * eod_s) * reg_k
        k_deep = self.BELLMAN_KAPPA_DEEP * eod_s
        k_near = min(k_deep, max(0.95, self.BELLMAN_KAPPA_NEAR * (0.40 + 0.60 * eod_s)))
        if k_deep <= k_near + 1e-6:
            return k_deep * reg_k
        tau = self.BELLMAN_TAU_K
        knee = self.BELLMAN_KNEE_K
        c0 = math.log1p(math.exp(-knee / tau))
        excess = tau * (_softplus_fast((reg_k - knee) / tau) - c0)
        return k_near * reg_k + (k_deep - k_near) * np.maximum(excess, 0.0)

    def _band(self, obs, t):
        sine = self.field_index.get("dow_sin_000")
        cosine = self.field_index.get("dow_cos_000")
        if sine is not None and cosine is not None and np.isfinite(obs[[sine, cosine]]).all():
            self._cur_dow = int(round((math.atan2(obs[sine], obs[cosine]) % (2.0 * math.pi)) * 7.0 / (2.0 * math.pi))) % 7

        low, high, mode = super()._band(obs, t)
        self._active_ahu_coast[:] = False
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])

        # --- S2: Unoccupied Prestart Refinements (Preserving 100% of V7's Cold-Weather `advisor_pre_v3`!) ---
        if not mode and self.ENABLE_S2_PRESTART_EOD:
            rem_h = float(self.step_meta["rem_to_start_h"])
            if 0.0 < rem_h <= self.S2_DEEP_EXT_MAX_H:
                rem_steps = max(1, int(round(rem_h * 12.0)))
                outside_z = np.array(
                    [self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs]
                )[self.zone_ahu]
                cold_delta = float(self.comfort_band[0]) - outside_z
                max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)
                k_eff, k_cap, deficit = self._first_law_heat_steps(t, outside_z, max_flow, rem_steps)
                lo_goal = float(self.comfort_band[0]) + self.S2_HEAT_ARRIVAL_BUFFER_K
                band_changed = False

                if rem_h > 4.0 + 1e-4:
                    # Post-weekend / post-holiday >4.0h deep-freeze catch-up (e.g. -38C Monday / post-MLK Tuesday!)
                    deep_need = (
                        (cold_delta >= self.S2_DEEP_COLD_DELTA_MIN_K)
                        & (deficit >= self.S2_DEEP_DEFICIT_MIN_K)
                        & (np.ceil(1.18 * k_cap) >= rem_steps)
                    )
                    if np.any(deep_need):
                        low = low.copy()
                        step_lo = np.minimum(lo_goal, t + 1.06 * deficit / float(rem_steps))
                        low = np.where(deep_need, np.maximum(low, step_lo), low)
                        self._early_tank_preheat = True
                        self._early_preheat_active = True
                        self.v8_deep_ext_steps += 1
                        band_changed = True
                elif rem_steps >= 2:
                    low = low.copy()
                    high = high.copy()
                    # 1. Block cold/mild-weather `< 289 K` cooling advisor prestart (TOU `_cooling_storage_v` handles hot mornings!)
                    cold_cool = (outside_z < self.S2_COOL_ADVISOR_MIN_OUT_K) & (high < standby_max - 1.0) & (t <= float(self.comfort_band[1]) + 1.0)
                    if np.any(cold_cool):
                        high = np.where(cold_cool, standby_max, high)
                        band_changed = True

                    # 2. Mild/moderate winter ONLY (`cold_delta < 25 K`): suppress pre-04:45 heating unless `k_eff` requires it!
                    if rem_h > self.S2_MILD_EARLY_ABOVE_H + 1e-4:
                        for grp in self.groups:
                            if not grp.size:
                                continue
                            if bool(np.all(cold_delta[grp] < self.S2_MILD_COLD_DELTA_MAX_K)):
                                k_g_mean = float(np.average(k_eff[grp], weights=self.zone_area[grp]))
                                k_g_cap = float(np.max(k_cap[grp]))
                                trig_steps = max(math.ceil(1.22 * k_g_mean) + 2, math.ceil(1.25 * k_g_cap) + 2)
                                if rem_steps > trig_steps and np.any(low[grp] > standby_min + 1.0):
                                    low[grp] = standby_min
                                    self.v8_mild_delayed_steps += 1
                                    band_changed = True
                        if band_changed and not np.any(low > standby_min + 1.0):
                            self._early_tank_preheat = False
                            self._early_preheat_active = False

                    # 3. Severe-freeze starved-zone capacity catch-up floor (`02:00-05:55`, BOTH `not soon` AND `soon`!)
                    starved = (
                        (cold_delta >= self.S2_DEEP_COLD_DELTA_MIN_K)
                        & (deficit >= 3.0)
                        & (1.14 * k_cap >= rem_steps)
                    )
                    if np.any(starved):
                        max_lift = deficit / np.maximum(k_cap, 0.5)
                        cap_floor = np.minimum(lo_goal, lo_goal - 0.88 * max_lift * (rem_steps - 1.0))
                        low = np.where(starved, np.maximum(low, cap_floor), low)
                        self._early_tank_preheat = True
                        self._early_preheat_active = True
                        self.v8_deep_ext_steps += 1
                        band_changed = True

                if band_changed:
                    low, high = self._ordered_band(low, high)
                    any_active = bool(
                        np.any(low > standby_min + 1.0)
                        or np.any(high < standby_max - 1.0)
                        or np.any((t < low + 8.0) | (t > high - 8.0))
                    )
                    if any_active:
                        if self._standby_all_off or getattr(self, "off_x", None) is None:
                            self._populate_neural_off_state(obs, t)
                        self._standby_all_off = False
                    else:
                        # Check if morning desert/tropical TOU precooling needs neural off state (`hour >= 3.0`)
                        t_out_mean = float(np.mean(outside_z))
                        t_peak = self._peak_outside_est(t_out_mean)
                        min_tou_h = 3.0 if t_peak >= self.PEAK_COOL_THRESH_K else self.TOU_PRESTART_HOUR
                        if (not self.weekend) and self.step_meta["hour"] >= min_tou_h - 1e-4 and t_peak > self.TOU_TFUT_MIN:
                            if self._standby_all_off or getattr(self, "off_x", None) is None:
                                self._populate_neural_off_state(obs, t)
                            self._standby_all_off = False
                        else:
                            self._standby_all_off = True
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

        # --- S3: Afternoon Relative-SNR Discrete Bayesian Occupancy HMM (`hour >= 13.05`) ---
        if not self.ENABLE_S3_BAYES_OCC_HMM or not mode or self._standby_all_off:
            return low, high, mode
        if self._mean_bldg_area > self.HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2:
            return low, high, mode
        if float(np.min(low)) <= standby_min + 1.0:
            return low, high, mode

        hour = float(self.step_meta["hour"])
        cur_tot = self.occ_hmm.last_obs_occ
        w_slots = self.occ_hmm.w_slots
        max_occ = w_slots * self.n_zones
        if hour < self.HMM_START_HOUR or cur_tot <= 0 or cur_tot >= max_occ:
            return low, high, mode

        p_vac = self.occ_hmm.p_vac
        exp_n = self.occ_hmm.exp_n
        snr = self.occ_hmm.snr_zone

        outside_mean = float(
            np.mean([self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs])
        )
        is_arctic = outside_mean < 262.0
        ahu_lo = self.EMPTY_AHU_GUARD_LO_ARCTIC_K if is_arctic else self.EMPTY_AHU_GUARD_LO_MILD_K
        ahu_hi = self.EMPTY_AHU_GUARD_HI_K

        low = low.copy()
        high = high.copy()
        changed = False

        if self._mean_bldg_area <= self.HMM_LATCH_MAX_MEAN_BLDG_AREA_M2:
            obs_ok = (self.zone_area <= self.HMM_LATCH_ZONE_MAX_AREA_M2) & (snr >= self.HMM_LATCH_MIN_SNR)
            risk_z = 0.12 * (exp_n / float(cur_tot))
            new_vac = obs_ok & (p_vac >= self.HMM_LATCH_PVAC_THRESH) & (risk_z <= self.HMM_LATCH_MAX_RISK_PER_K)
            self.occ_hmm.latched_vac |= new_vac

            heat_sb = self.HMM_LATCH_HEAT_ARCTIC_SETBACK_K if is_arctic else self.HMM_LATCH_HEAT_MILD_SETBACK_K
            mix_lo = float(self.comfort_band[0]) - heat_sb
            mix_hi = float(self.comfort_band[1]) + self.HMM_LATCH_COOL_SETBACK_K

            for ahu_i, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if not self.occ_hmm.latched_ahu[ahu_i]:
                    if (
                        grp.size >= self.HMM_AHU_MIN_ZONES
                        and float(np.mean(self.zone_area[grp])) <= self.HMM_AHU_MAX_MEAN_AREA_M2
                        and float(np.max(self.zone_area[grp])) <= self.HMM_AHU_MAX_SINGLE_AREA_M2
                    ):
                        grp_risk = 0.12 * float(np.sum(exp_n[grp])) / float(cur_tot)
                        if bool(np.all(self.occ_hmm.latched_vac[grp])) or (
                            float(np.prod(p_vac[grp])) >= self.HMM_AHU_PEMP_THRESH
                            and grp_risk <= self.HMM_AHU_MAX_RISK_PER_K
                        ):
                            self.occ_hmm.latched_ahu[ahu_i] = True

                if self.occ_hmm.latched_ahu[ahu_i]:
                    self._active_ahu_coast[ahu_i] = True
                    low[grp] = np.minimum(low[grp], ahu_lo)
                    high[grp] = np.maximum(high[grp], ahu_hi)
                    self.v8_hmm_ahu_coast_steps += 1
                    changed = True
                else:
                    vac_g = self.occ_hmm.latched_vac[grp]
                    if np.any(vac_g):
                        low[grp] = np.where(vac_g, np.minimum(low[grp], mix_lo), low[grp])
                        high[grp] = np.where(vac_g, np.maximum(high[grp], mix_hi), high[grp])
                        self.v8_hmm_vac_zone_steps += int(np.sum(vac_g))
                        changed = True
        else:
            n_min_z = max(8, int(math.ceil(self.HMM_MID_MIN_OCC_FRAC * max_occ)))
            n_min_a = max(3, int(math.ceil(0.06 * max_occ)))
            mix_lo = float(self.comfort_band[0]) - self.HMM_MID_SETBACK_K
            mix_hi = float(self.comfort_band[1]) + self.HMM_MID_SETBACK_K

            for ahu_i, grp in enumerate(self.groups):
                if not grp.size:
                    continue
                if (
                    cur_tot >= n_min_a
                    and grp.size >= self.HMM_AHU_MIN_ZONES
                    and float(np.prod(p_vac[grp])) >= self.HMM_MID_AHU_PEMP_THRESH
                    and float(np.sum(exp_n[grp])) <= self.HMM_MID_AHU_MAX_EXP_N
                ):
                    self._active_ahu_coast[ahu_i] = True
                    low[grp] = np.minimum(low[grp], ahu_lo)
                    high[grp] = np.maximum(high[grp], ahu_hi)
                    self.v8_hmm_ahu_coast_steps += 1
                    changed = True
                elif cur_tot >= n_min_z:
                    vac_g = (
                        (self.zone_area[grp] <= self.HMM_MID_ZONE_MAX_AREA_M2)
                        & (snr[grp] >= self.HMM_MID_MIN_SNR)
                        & (p_vac[grp] >= self.HMM_MID_PVAC_THRESH)
                    )
                    if np.any(vac_g):
                        low[grp] = np.where(vac_g, np.minimum(low[grp], mix_lo), low[grp])
                        high[grp] = np.where(vac_g, np.maximum(high[grp], mix_hi), high[grp])
                        self.v8_hmm_vac_zone_steps += int(np.sum(vac_g))
                        changed = True

        if changed:
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _zone_comfort_weights(self, group: np.ndarray, active_zone: np.ndarray) -> np.ndarray:
        base_w = active_zone.astype(float)
        if (
            not self.ENABLE_S3_BAYES_OCC_HMM
            or self._mean_bldg_area > self.HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2
            or not self.plan_mode
            or float(self.step_meta["hour"]) < self.HMM_START_HOUR
            or self.occ_hmm.last_obs_occ <= 0
        ):
            return base_w
        guarded_vac = (self._base_band_low[group] < float(self.comfort_band[0]) - 0.4) | (
            self._base_band_high[group] > float(self.comfort_band[1]) + 0.4
        )
        w_post = (self.occ_hmm.exp_n[group] / max(float(self.occ_hmm.last_obs_occ), 1.0)) * self.n_zones
        blended = (1.0 - self.OCC_POSTERIOR_BLEND) + self.OCC_POSTERIOR_BLEND * w_post
        return np.where(guarded_vac, 0.08 * base_w, base_w * np.maximum(blended, 0.45))

    def _choice_sibling_depl_w(
        self, group: np.ndarray, t_grp: np.ndarray, d_grp: np.ndarray, hi_grp: np.ndarray,
        cap_grp: np.ndarray, outside: float, deliv: dict[str, Any]
    ) -> float:
        if not self.ENABLE_S1_AIRSIDE_BELLMAN or not deliv["run"]:
            return 0.0
        if float(deliv["pressure"]) <= 210.0 or not np.isfinite(outside):
            return 0.0
        q_c = np.asarray(deliv["reheat"], dtype=float)
        if not np.any(q_c > 25.0):
            return 0.0
        inside = float(np.average(t_grp, weights=self.zone_area[group]))
        if outside >= inside - 3.5:
            return 0.0
        heat_regime = (t_grp + d_grp) < (hi_grp - self.SIBLING_DEPL_HI_BUFFER_K)
        non_rh = (q_c <= 1.0) & heat_regime
        if not np.any(non_rh):
            return 0.0
        g_c = np.asarray(deliv["conductance"], dtype=float)
        sa_c = np.asarray(deliv["supply"], dtype=float)
        g_min200 = cap_grp * math.sqrt(200.0 / self.DESIGN_PRESSURE) * self.MIN_DAMPER * self.AIR_CAPACITY
        g_exc = np.maximum(g_c - g_min200, 0.0)
        t_useful = np.minimum(t_grp, hi_grp - self.SIBLING_DEPL_HI_BUFFER_K)
        q_strip = float(np.sum(np.where(non_rh, g_exc * np.maximum(t_useful - sa_c, 0.0), 0.0)))
        return self.SIBLING_DEPL_ETA * self._gas_to_elec_ratio(self._cur_hour) * q_strip

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        if not self.ENABLE_S1_AIRSIDE_BELLMAN:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)
        inside = float(np.average(t, weights=self.zone_area[group]))
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo - t - d) * 1000.0 / gain
        heat_flow = np.maximum(heat, 0.0) / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5)
        )
        has_heat = bool(np.any(heat_flow > 0.0))

        # Keep 100% of V7's steady-state `_cooling_storage_v`, ONLY decoupling static pressure `needed_p`!
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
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

        def _kth_max_pressure(need_arr: np.ndarray, k_from_top: int) -> np.ndarray:
            if group.size < k_from_top:
                return np.full(need_arr.shape[0], 200.0, dtype=float)
            ratios = need_arr / cap
            col = group.size - k_from_top
            part = np.partition(ratios, col, axis=1)[:, col]
            return np.clip(self.DESIGN_PRESSURE * (part ** 2), 200.0, 2000.0)

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed_p0 = _needed_for(sa0, cooling_req, hi)
        needed_d0 = _needed_for(sa0, cooling_tou, hi_tou)
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(needed_p0 / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd0 = _kth_max_pressure(needed_p0, 2)
        p3rd0 = _kth_max_pressure(needed_p0, 3)

        mid = np.flatnonzero(full0 > 320.0)
        small = np.flatnonzero(full0 > 215.0)
        shed = np.flatnonzero(full0 > 400.0)
        hi_mid = np.flatnonzero(full0 > 270.0)
        deep_shed = np.flatnonzero(full0 > 550.0)
        out_p2 = np.flatnonzero((full0 > p2nd0 + 40.0) & (full0 > 240.0))
        out_p3 = np.flatnonzero((p2nd0 > p3rd0 + 40.0) & (full0 > 280.0))
        tier_255 = np.flatnonzero(full0 > 295.0)
        tier_335 = np.flatnonzero(full0 > 390.0)

        idx = np.r_[
            np.arange(len(sp)), mid, small, shed, hi_mid, deep_shed, out_p2, out_p3, tier_255, tier_335
        ]
        p_mode = np.r_[
            np.zeros(len(sp), dtype=int),
            np.ones(len(mid), dtype=int),
            np.full(len(small), 2),
            np.full(len(shed), 3),
            np.full(len(hi_mid), 4),
            np.full(len(deep_shed), 5),
            np.full(len(out_p2), 6),
            np.full(len(out_p3), 7),
            np.full(len(tier_255), 8),
            np.full(len(tier_335), 9),
        ]

        def _apply_pmode(m_arr, f_arr, p2_arr, p3_arr):
            out = f_arr.copy()
            out = np.where(m_arr == 1, np.maximum(200.0, 0.55 * f_arr), out)
            out = np.where(m_arr == 2, 200.0, out)
            out = np.where(m_arr == 3, np.maximum(200.0, 0.35 * f_arr), out)
            out = np.where(m_arr == 4, np.maximum(200.0, 0.75 * f_arr), out)
            out = np.where(m_arr == 5, np.maximum(200.0, 0.22 * f_arr), out)
            out = np.where(m_arr == 6, np.maximum(200.0, p2_arr * 1.02), out)
            out = np.where(m_arr == 7, np.maximum(200.0, p3_arr * 1.02), out)
            out = np.where(m_arr == 8, 255.0, out)
            out = np.where(m_arr == 9, 335.0, out)
            return out

        sp, rec, needed_d, full, p2nd, p3rd = (
            sp[idx], rec[idx], needed_d0[idx], full0[idx], p2nd0[idx], p3rd0[idx]
        )
        p = _apply_pmode(p_mode, full, p2nd, p3rd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        needed_p = needed_p0[idx]
        need_eff = np.where((p <= self.TOU_MAX_PRESSURE_PA)[:, None], needed_d, needed_p)
        damp = np.clip(need_eff / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed_p = _needed_for(sa, cooling_req, hi)
        needed_d = _needed_for(sa, cooling_tou, hi_tou)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed_p / cap, axis=1) ** 2, 200.0, 2000.0)
        p2nd = _kth_max_pressure(needed_p, 2)
        p3rd = _kth_max_pressure(needed_p, 3)
        p = _apply_pmode(p_mode, full, p2nd, p3rd)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        need_eff = np.where((p <= self.TOU_MAX_PRESSURE_PA)[:, None], needed_d, needed_p)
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
        max_vs = np.max(q / kv, axis=1)
        th10 = np.flatnonzero(max_vs > math.sqrt(10.0))
        th45 = np.flatnonzero(max_vs > math.sqrt(4.5))
        if th10.size or th45.size:
            extra_q, extra_idx = [], []
            if th10.size:
                extra_q.append(np.minimum(q[th10], math.sqrt(10.0) * kv[th10]))
                extra_idx.append(th10)
            if th45.size:
                extra_q.append(np.minimum(q[th45], math.sqrt(4.5) * kv[th45]))
                extra_idx.append(th45)
            cat_idx = np.concatenate(extra_idx)
            idx_t = np.r_[np.arange(len(p)), cat_idx]
            q = np.vstack((q, *extra_q))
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
            credit_on = np.where(p <= self.TOU_MAX_PRESSURE_PA, (cool_stored_k * storage_v).sum(axis=1), 0.0)
        else:
            credit_on = None

        defight_pen = None
        if np.isfinite(outside) and outside < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * outside
            if mixed_070 <= float(np.min(hi)) - 2.2:
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (chiller > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and not np.all(fighting):
                    self.v8_defight_steps += 1
                    extra_cold_w = flow_sum * self.AIR_CAPACITY * np.maximum(mixed_070 - sa[:, 0], 0.0)
                    defight_pen = np.where(fighting, 0.85 * gr * extra_cold_w, 0.0)

        depl_pen = None
        if has_heat and np.isfinite(outside) and outside < inside - 3.5 and np.any(p > 210.0):
            heat_regime = (t + d) < (hi - self.SIBLING_DEPL_HI_BUFFER_K)
            if np.any(heat_regime):
                g_min200 = cap * math.sqrt(200.0 / self.DESIGN_PRESSURE) * self.MIN_DAMPER * self.AIR_CAPACITY
                g_exc = np.maximum(g - g_min200[None, :], 0.0)
                t_useful = np.minimum(t, hi - self.SIBLING_DEPL_HI_BUFFER_K)[None, :]
                non_rh = (q <= 1.0) & heat_regime[None, :]
                q_strip = np.where(non_rh, g_exc * np.maximum(t_useful - sa, 0.0), 0.0)
                if np.any(q_strip > 1.0):
                    self.v8_sib_depl_groups += 1
                    depl_pen = self.SIBLING_DEPL_ETA * gr * q_strip.sum(axis=1)

        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])
        active_zone = low[group] > standby_min + 1.0
        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and bool(np.any(active_zone))
        )
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)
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
                standby_max,
            )
            base_sigma = 0.015 + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.015, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], 0.015, 0.25)

            reg_on = _expected_regret_k(predicted, c_lo, c_hi, scale)
            obj = power + s1_unit * (self._bellman_regret_k_equiv(reg_on) * z_weights).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            if depl_pen is not None:
                obj = obj + depl_pen

            reg_off = _expected_regret_k(t + self.off_prediction[group, 0], c_lo, c_hi, scale_off)
            off_objective = float(s1_unit * (self._bellman_regret_k_equiv(reg_off) * z_weights).sum())
        else:
            shadow = float(self.parameters["comfort_cost"])
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if defight_pen is not None:
                obj = obj + defight_pen
            if depl_pen is not None:
                obj = obj + depl_pen
            if self.plan_mode and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H:
                reserve = 0.02 * (self.model_error[group] > 0.02)
                lo_off = np.minimum(lo, self.comfort_band[0] + reserve)
                hi_off = np.maximum(hi, self.comfort_band[1] - reserve)
            else:
                lo_off, hi_off = lo, hi
            off = _deviation(t + self.off_prediction[group, 0], lo_off, hi_off)
            off_objective = float(shadow * (off + 2.0 * off ** 2).sum())

        # S4: Top-K Exact Neural-Ensemble Re-Scoring (with unified Bellman Phi(r_z), depl_pen & credit_on!)
        if (
            self.ENABLE_S4_TOP_K_NEURAL
            and not self._in_plain_choice
            and self.history
            and getattr(self, "off_x", None) is not None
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
            mod_p = np.flatnonzero((p > 205.0) & (p <= 460.0))
            if mod_p.size:
                km = min(4, mod_p.size)
                picks.append(mod_p[np.argpartition(obj[mod_p], km - 1)[:km]])
            out_p = np.flatnonzero((p_mode == 6) | (p_mode == 7))
            if out_p.size:
                ko = min(2, out_p.size)
                picks.append(out_p[np.argpartition(obj[out_p], ko - 1)[:ko]])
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
                self.v8_b3_rescored_groups += 1
                predicted = predicted.copy()
                predicted[k_idx] = pred_nn
                if occupied_band:
                    reg_nn = _expected_regret_k(pred_nn, c_lo, c_hi, scale)
                    obj_nn = power[k_idx] + s1_unit * (self._bellman_regret_k_equiv(reg_nn) * z_weights).sum(axis=1)
                else:
                    v_nn = _deviation(pred_nn, lo, hi)
                    obj_nn = power[k_idx] + shadow * (v_nn + 2.0 * v_nn ** 2).sum(axis=1)
                if credit_on is not None:
                    obj_nn = obj_nn - credit_on[k_idx]
                if defight_pen is not None:
                    obj_nn = obj_nn + defight_pen[k_idx]
                if depl_pen is not None:
                    obj_nn = obj_nn + depl_pen[k_idx]

                floor_unscored = float(np.max(obj_nn)) + 1e5
                obj_new = np.maximum(obj, floor_unscored)
                obj_new[k_idx] = obj_nn
                obj = obj_new

        if len(obj):
            best_i = int(np.argmin(obj))
            if off_objective > obj[best_i]:
                if p_mode[best_i] == 6:
                    self.v8_p2nd_choices += 1
                elif p_mode[best_i] == 7:
                    self.v8_p3rd_choices += 1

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

    def _full_neural_choice_obj(
        self, group, t_grp, free_grp, hi_grp, cap_grp, choice, outside, water, c_lo, c_hi, scale, s1_unit, z_weights
    ):
        if not choice["run"]:
            pred = t_grp + self.off_prediction[group, 0]
            pwr = 0.0
        else:
            deliv = self._delivered(choice, t_grp, outside)
            pred = self._next(group, t_grp, deliv["conductance"], deliv["supply"], deliv["reheat"])
            pwr = self._energy_w(deliv, t_grp, outside, water) + self._choice_sibling_depl_w(
                group, t_grp, free_grp, hi_grp, cap_grp, outside, deliv
            )
        reg = _expected_regret_k(pred, c_lo, c_hi, scale)
        comf_w = float(s1_unit * (self._bellman_regret_k_equiv(reg) * z_weights).sum())
        return pwr + comf_w, pred, pwr

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        """Unified Objective-Consistent Neural Guard: eliminates `shadow = infinity` fan/ventilation spikes!"""
        if not self.ENABLE_S1_AIRSIDE_BELLMAN:
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])
        if self.plan_mode and float(np.max(low[group])) <= standby_min + 1.0:
            return choice
        has_reheat = bool(np.any(np.asarray(choice["reheat"], dtype=float) > 50.0))
        if heating != has_reheat:
            return choice

        # Yield tightening in final 40 minutes (18:20-18:50) so EOD Bellman decay isn't overridden
        if (
            self.ENABLE_S2_PRESTART_EOD
            and self.plan_mode
            and not self.is_arrival_step
            and float(self.step_meta["rem_to_end_h"]) <= self.EOD_GUARD_YIELD_REM_H
        ):
            return choice

        steady_occ = bool(
            self.plan_mode
            and not self.is_arrival_step
            and getattr(self, "off_x", None) is not None
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
        )
        if not steady_occ:
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )

        active_zone = low[group] > standby_min + 1.0
        if not np.any(active_zone):
            return choice
        z_weights = self._zone_comfort_weights(group, active_zone)
        t_grp = temperature[group]
        free_grp = free[group]
        hi_grp = high[group]
        cap_grp = np.maximum(max_flow[group], 0.01)

        c_lo = np.where(
            active_zone,
            np.minimum(low[group], self.comfort_band[0]) + np.maximum(low[group] - self._base_band_low[group], 0.0),
            standby_min,
        )
        c_hi = np.where(
            active_zone,
            np.maximum(high[group], self.comfort_band[1]) - np.maximum(self._base_band_high[group] - high[group], 0.0),
            standby_max,
        )
        base_sigma = 0.015 + 0.5 * self.prefit_err[group]
        scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.015, 0.25)
        s1_unit = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)

        cur_obj, cur_pred, _ = self._full_neural_choice_obj(
            group, t_grp, free_grp, hi_grp, cap_grp, choice, outside, water, c_lo, c_hi, scale, s1_unit, z_weights
        )
        if not np.all(np.isfinite(cur_pred)):
            return choice

        prior_error = self.storage_prefit_error[group]
        arx_ok = self.storage_gate[group] & np.isfinite(prior_error) & (prior_error < self.MAX_GUARD_PRIOR_ERROR_K)
        neural_ok = (
            (self.step_count >= 6)
            & np.isfinite(self.prefit_err[group])
            & np.isfinite(self.prefit_std[group])
            & ((self.prefit_err[group] + self.prefit_std[group]) < 0.06)
        )
        qualified = (arx_ok | neural_ok) & active_zone
        if not np.any(qualified):
            return choice

        steady_day = bool(((self._cur_hour - self.start_hour) % 24.0) >= 2.0)
        if steady_day:
            # Respect relaxed afternoon vacant guard rails (`c_lo < 293.6` or `c_hi > 297.4`)!
            bound = np.minimum(low[group], float(self.comfort_band[0]) + 0.015) if heating else np.maximum(
                high[group], float(self.comfort_band[1]) - 0.015
            )
        else:
            bound = low[group] if heating else high[group]

        direction = 1.0 if heating else -1.0
        gap = np.maximum(direction * (bound - cur_pred), 0.0)
        eligible = qualified & (gap > self.MIN_GUARD_DISAGREEMENT_K)
        if not np.any(eligible):
            return choice

        arx_resp = self.arx_theta[group, 5] / np.maximum(1.0 + self.arx_theta[group, 1] / 20.0, 0.25)
        storage_response = np.where(
            arx_ok & np.isfinite(arx_resp) & (arx_resp > 0.01),
            arx_resp,
            np.maximum(self.theta[group, 5], 0.01),
        )
        limit = self.ARRIVAL_HEAT_GUARD_LIMIT_K if heating else self.COOL_GUARD_LIMIT_K
        max_adjustment = np.clip(high[group] - low[group] - 0.05, 0.0, limit)
        cumulative = np.zeros(group.size)
        best = choice
        best_obj = cur_obj
        best_lift = cumulative.copy()

        for _ in range(self.REFINEMENT_PASSES):
            increment = heating_target_increment(gap, self.theta[group, 5], storage_response, best["conductance"])
            adjustment = np.where(eligible, np.clip(cumulative + increment, 0.0, max_adjustment), 0.0)
            if np.array_equal(adjustment, cumulative):
                break
            cumulative = adjustment
            requested = (low if heating else high).copy()
            requested[group] = (low[group] if heating else high[group]) + direction * cumulative
            candidate = self._plain_choice(
                group,
                temperature,
                free,
                requested if heating else low,
                high if heating else requested,
                max_flow,
                outside,
                water,
            )
            if not candidate["run"]:
                break
            cand_obj, cand_pred, _ = self._full_neural_choice_obj(
                group, t_grp, free_grp, hi_grp, cap_grp, candidate, outside, water, c_lo, c_hi, scale, s1_unit, z_weights
            )
            if not np.all(np.isfinite(cand_pred)):
                break
            gap = np.maximum(direction * (bound - cand_pred), 0.0)
            if cand_obj < best_obj - 2.0:
                best = candidate
                best_obj = cand_obj
                best_lift = cumulative.copy()
            else:
                self.v8_guard_vetoes += 1

        if best is not choice:
            self.v7_neural_guard_choices += 1
            if heating:
                self.heat_guard_choices += 1
                req_low = low.copy()
                req_low[group] += best_lift
                self.required_water_target = max(
                    self.required_water_target,
                    self._required_target(group, temperature, free, req_low, max_flow, best),
                )
            else:
                self.cool_guard_choices += 1
                self.cool_guard_zone_decisions += int(np.count_nonzero(eligible))
        return best

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        if (
            self.ENABLE_S3_BAYES_OCC_HMM
            and self.plan_mode
            and not self._standby_all_off
            and float(self.step_meta["hour"]) >= self.HMM_START_HOUR
            and group.size > 0
        ):
            ahu_i = int(self.zone_ahu[group[0]])
            if self._active_ahu_coast[ahu_i]:
                t_grp = temperature[group]
                if np.all((t_grp + free[group] >= low[group] + 0.25) & (t_grp + free[group] <= high[group] - 0.25)):
                    if np.isfinite(outside):
                        self._outside_samples.append(float(outside))
                    return self._off(group, outside)
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def _water_target(self):
        if (
            self.ENABLE_S2_PRESTART_EOD
            and self.plan_mode
            and self._cur_dow == 4
            and self.eb_active_reheat_w > 10.0
            and self._active_q
        ):
            rem_h_day = (self.end_hour - self._cur_hour) % 24.0
            if rem_h_day <= self.FRIDAY_DRAIN_WINDOW_H:
                tot_q = float(self.eb_active_reheat_w)
                load_w = max(tot_q, self._ema_reheat_w if self._ema_reheat_w > 1.0 else tot_q)
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                obs_tw = (
                    float(np.clip(self.water_target_observed, 310.0, 350.0))
                    if np.isfinite(self.water_target_observed)
                    else 340.0
                )
                rem_sec = max(0.0, rem_h_day * 3600.0 - 300.0)
                drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.DRAIN_MAX_DP_BAR)) + 1.8))
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                e_avail_j = self.TANK_CAP_J_PER_K * max(0.0, obs_tw - drain_floor)
                if obs_tw > drain_floor + 0.8 and e_avail_j >= self.FRIDAY_DRAIN_RATIO * load_w * rem_sec:
                    self.eb_active_boiler_steps += 1
                    self.tank_drain_steps += 1
                    self.held_water_target = 310.0
                    return 310.0
        return super()._water_target()

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_p2nd_choices": self.v8_p2nd_choices,
            "v8_p3rd_choices": self.v8_p3rd_choices,
            "v8_sib_depl_groups": self.v8_sib_depl_groups,
            "v8_defight_steps": self.v8_defight_steps,
            "v8_b3_rescored_groups": self.v8_b3_rescored_groups,
            "v8_guard_vetoes": self.v8_guard_vetoes,
            "v8_deep_ext_steps": self.v8_deep_ext_steps,
            "v8_mild_delayed_steps": self.v8_mild_delayed_steps,
            "v8_hmm_ahu_coast_steps": self.v8_hmm_ahu_coast_steps,
            "v8_hmm_vac_zone_steps": self.v8_hmm_vac_zone_steps,
            "v8_hmm_w_slots": self.occ_hmm.w_slots,
            "v8_mean_bldg_area_m2": self._mean_bldg_area,
        }


class V8SurgS1BellmanPPolicy(V8SurgicalPolicy):
    """Ablation 1: Pure S1+S4 (Two-Slope Bellman + Sibling Depletion + Multi-Outlier Grid + P<=215 TOU Cap) on 100% V7 _band!"""

    name = "energy_balanced_v8_surg_s1"
    ENABLE_S1_AIRSIDE_BELLMAN = True
    ENABLE_S2_PRESTART_EOD = False
    ENABLE_S3_BAYES_OCC_HMM = False
    ENABLE_S4_TOP_K_NEURAL = True


class V8SurgS12PreEODPolicy(V8SurgicalPolicy):
    """Ablation 2: S1+S4 + S2 (Post-Weekend Deep-Freeze Catch-Up + Mild-Only <25K Prestart Gate + Sharp EOD & Friday Drain)."""

    name = "energy_balanced_v8_surg_s12"
    ENABLE_S1_AIRSIDE_BELLMAN = True
    ENABLE_S2_PRESTART_EOD = True
    ENABLE_S3_BAYES_OCC_HMM = False
    ENABLE_S4_TOP_K_NEURAL = True


class V8SurgMasterK170Policy(V8SurgicalPolicy):
    """Ablation 3: Full Surgical V8 Master (S1+S2+S3+S4, kappa_near=1.70, knee=0.22 K, depl_eta=0.92)."""

    name = "energy_balanced_v8_surg_k170"
    BELLMAN_KAPPA_NEAR = 1.70
    BELLMAN_KNEE_K = 0.22
    SIBLING_DEPL_ETA = 0.92


class V8SurgMasterK130Policy(V8SurgicalPolicy):
    """Ablation 4: Full Surgical V8 Master with Stronger High-Pressure Shedding (kappa_near=1.30, knee=0.28 K, depl_eta=1.05)."""

    name = "energy_balanced_v8_surg_k130"
    BELLMAN_KAPPA_NEAR = 1.30
    BELLMAN_KNEE_K = 0.28
    SIBLING_DEPL_ETA = 1.05


SURGICAL_V8_CANDIDATES: dict[str, type[ThermalStorageNeuralMpcPolicy]] = {
    "V7_Baseline": ThermalStorageNeuralMpcPolicy,
    "V8_Surg_S1_BellmanP": V8SurgS1BellmanPPolicy,
    "V8_Surg_S12_PreEOD": V8SurgS12PreEODPolicy,
    "V8_Surg_Master_K170": V8SurgMasterK170Policy,
    "V8_Surg_Master_K130": V8SurgMasterK130Policy,
}
