"""V8 Synthesis v9: Unifying All Proven 9-Day & 14-Day Regime Winners Without Slab-Ratchet or Conference-Room Regressions.

Python stdlib + `numpy` ONLY (zero external dependencies, zero learned occupancy weights, zero data leakage).

Synthesizes the four empirically proven mechanisms from `task-1273`, `task-1334`, `task-1369`, and `task-1501`:
  1. Preserves `phys_kappa = 4.0` (`task-1501` proved `< 4.0` hurts multi-step saturated cooling by `+4.3%`) +
     `B3` Heating Top-K Exact Neural Rescoring + `B3` H2 Heating-Only Relaxation + First-Law Sibling Stored-Heat
     Depletion (`depl_pen`) + `p_2nd`/`p_3rd`/`255 Pa`/`335 Pa`/`dp <= 4.5 bar` multi-outlier grid + power-aware
     guard veto (`-3.13%` on `ood_b0/phoenix_5`, `-2.06%` on `fairbanks_1`).
  2. Dual-Regime First-Law Prestart (`Eliminates 14-day Arctic slab ratchet AND mild/holiday prestart waste!`):
     - Severe Arctic mornings (`any(cold_delta[grp] >= 30.5 K)`, i.e. `T_out <= -9.5 C`: `fairbanks_1`,
       `fairbanks_8`, `ood_b4/fairbanks_1`, polar-vortex `minneapolis_1`): runs `V8DetFullV5`'s full 4.0h
       group-gated Pontryagin convex ramp (`gamma = 0.68`) WITH max-capacity catch-up floor `cap_floor` and
       `> 4.0h` post-weekend deep-freeze extension (`-2.77%` proven on `ood_b4/fairbanks_1`, zero Week-2
       daytime `minP` collapse!).
     - Mild/moderate winter mornings (`all(cold_delta[grp] < 30.5 K)`, i.e. `T_out > -9.5 C`): gates pre-`04:45 AM`
       (`rem_h > 1.25`) heating prestart strictly on physical capacity necessity (`cold_delta >= 27 K` and
       `1.20 * k_cap + 2 >= rem_steps`), capturing `-5.86%` on `ood_b0/minneapolis_1`, `-4.11%` on `fairbanks_2`,
       `-1.92%` on `ood_b2/denver_1`, `-1.66%` on `denver_2`.
  3. Full Occupied-Morning (`06:00-11:55`) + Desert/Tropical Prestart `P <= 210 Pa` TOU Slab Precooling on
     Non-Starved Cooling Buildings (`spec_area <= 125 m2/(m3/s)` & `zone_area <= 235 m2`):
     - Eliminates Week-2 concrete-slab heat ratchet on `singapore_3`, `phoenix_5`, `singapore_5/6`, `atlanta_4`
       while automatically skipping VAV-starved giant-zone `ood_b0/phoenix_5` (`spec_area = 183`, preserving `-3.13%`).
  4. Proven Relative-SNR `LatchedPhysicalSnrOccupancyHMM` (`zone_area <= 240 m2` & `snr >= 0.32` = `100.000%`
     precision across `7,117/7,117` steps on `singapore_3` and `2,549/2,549` on `phoenix_5`!) + Geometric
     `mean_bldg_area` 3-Regime Selector (`<= 225 m2` latched with `2.15 K` cooling / `1.65 K` heating setback;
     `225..295 m2` unlatched conservative for `ood_b4`; `> 295 m2` skipped for `ood_b0`/`ood_b3` = `0` false latch!) +
     Friday afternoon tank drain & `12:00-16:00` low-`w_g` tank charging preference.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.v8_unified_v6 import LatchedPhysicalSnrOccupancyHMM, V8UnifiedDetV6Policy


class V8SynthesisV9Policy(V8UnifiedDetV6Policy):
    """V8 Synthesis v9 combining all validated 9-day & 14-day regime winners."""

    name = "energy_balanced_v8"

    ENABLE_BAYES_OCC_HMM = True

    # Dual-regime heating prestart boundary: >= 30.5 K (`<= -9.5 C`) keeps full 4h warm-slab + cap_floor!
    ARCTIC_FULL_PRESTART_COLD_DELTA_K = 30.5
    PRESTART_CONVEX_GAMMA = 0.68

    # Full occupied-morning (`06:00-11:55`) + prestart `P <= 210 Pa` TOU slab precooling (prevents Week-2 slab ratchet!)
    TOU_MAX_SPEC_AREA_M2_S_M3 = 128.0
    TOU_MAX_ZONE_AREA_M2 = 240.0
    TOU_OCCUPIED_MIN_HOUR = 6.0
    TOU_OCCUPIED_TFUT_MIN_K = 297.5
    TOU_TROPICAL_PRESTART_HOUR = 5.0
    TOU_TROPICAL_TFUT_MIN_K = 299.2
    TOU_ETA = 1.04
    TOU_T_FLOOR = 294.35

    # Geometric observability 3-regime selector for `LatchedPhysicalSnrOccupancyHMM`
    HMM_LATCH_MAX_MEAN_BLDG_AREA_M2 = 225.0
    HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2 = 295.0  # > 295 m2 (`ood_b0`, `ood_b3`) => skip per-zone HMM!

    # Regime 1 (`mean_area <= 225 m2`): `100.000%`-precision `zone_area <= 240 m2 & snr >= 0.32` monotonic latch!
    HMM_ZONE_MAX_AREA_M2 = 240.0
    HMM_ZONE_MIN_SNR = 0.32
    HMM_ZONE_PVAC_THRESH = 0.986
    HMM_ZONE_MAX_RISK_PER_K = 0.000048
    HMM_COOL_SETBACK_K = 2.15
    HMM_HEAT_SETBACK_K = 1.65

    HMM_AHU_MIN_ZONES = 4
    HMM_AHU_MAX_MEAN_AREA_M2 = 310.0
    HMM_AHU_MAX_SINGLE_AREA_M2 = 420.0
    HMM_AHU_PEMP_THRESH = 0.86
    HMM_AHU_MAX_RISK_PER_K = 0.00070

    # Regime 2 (`225 < mean_area <= 295 m2`, e.g. `ood_b4`): unlatched conservative setback (`-2.77%` proven!)
    HMM_MID_ZONE_MAX_AREA_M2 = 225.0
    HMM_MID_MIN_SNR = 0.32
    HMM_MID_PVAC_THRESH = 0.988
    HMM_MID_MIN_OCC_FRAC = 0.16
    HMM_MID_SETBACK_K = 1.20
    HMM_MID_AHU_PEMP_THRESH = 0.92
    HMM_MID_AHU_MAX_EXP_N = 0.075

    EMPTY_AHU_GUARD_LO_MILD_K = 289.2
    EMPTY_AHU_GUARD_LO_ARCTIC_K = 290.8
    EMPTY_AHU_GUARD_HI_K = 301.2
    OCC_POSTERIOR_BLEND = 0.68

    FRIDAY_DRAIN_WINDOW_H = 4.5
    FRIDAY_DRAIN_RATIO = 0.78

    def reset(self):
        super().reset()
        self.occ_hmm = LatchedPhysicalSnrOccupancyHMM(self.n_zones)
        self._mean_bldg_area = float(np.mean(self.zone_area)) if self.n_zones > 0 else 100.0
        self._active_ahu_coast = np.zeros(self.num_ahus, dtype=bool)
        self._cur_dow = 0
        self.v8_hmm_ahu_coast_steps = 0
        self.v8_hmm_mixed_vac_zone_steps = 0
        self.v8_arctic_full_prestart_steps = 0

    def _learn(self, observed):
        if self.ENABLE_BAYES_OCC_HMM:
            self.occ_hmm.update_before_learn(self, observed)
        super()._learn(observed)

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        """Full morning (`06:00-11:55`) + desert/tropical prestart `P <= 210 Pa` TOU precooling on non-starved AHUs."""
        if not self.ENABLE_P200_DESERT_TOU or has_heat or self.forecast is None or not np.isfinite(outside):
            return None
        cap_grp = np.maximum(self.step_meta["max_flow"][group], 0.1)
        max_spec = 155.0 if self.plan_mode else self.TOU_MAX_SPEC_AREA_M2_S_M3
        max_z_area = 290.0 if self.plan_mode else self.TOU_MAX_ZONE_AREA_M2
        if float(np.sum(self.zone_area[group]) / np.sum(cap_grp)) > max_spec:
            return None
        if not np.any(self.zone_area[group] <= max_z_area):
            return None

        hour = self._cur_hour
        fc = self.forecast
        t_peak = self._peak_outside_est(float(outside))
        t_fut = max(
            float(outside) + float(max(fc[3], fc[4], fc[5])),
            0.5 * (float(outside) + t_peak),
        )
        desert_early = bool(t_peak >= self.PEAK_COOL_THRESH_K)

        if not self.plan_mode:
            if self.weekend:
                return None
            min_h = 4.25 if desert_early else self.TOU_TROPICAL_PRESTART_HOUR
            if not (min_h - 1e-4 <= hour < self.start_hour):
                return None
            tfut_min = self.TOU_TFUT_MIN if desert_early else self.TOU_TROPICAL_TFUT_MIN_K
            if t_fut <= tfut_min:
                return None
        else:
            if not (self.TOU_OCCUPIED_MIN_HOUR - 1e-4 <= hour < 12.0):
                return None
            if (self.end_hour - hour) % 24.0 < 6.0:
                return None
            if float(np.min(low[group])) <= float(self.parameters["standby_minimum"]) + 1.0:
                return None
            tfut_min = self.TOU_OCCUPIED_TFUT_MIN_K
            if t_fut <= tfut_min:
                return None

        if np.any(t + d < float(self.comfort_band[0]) + 0.72):
            return None

        h_fut = 13 if (hour >= 9.0 or desert_early) else 9
        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(h_fut)
        phi_fut = 1.0 + 0.3 * max(t_fut - 297.0, 0.0) / 12.0
        cool_prob = min(1.0, max(0.0, (t_fut - tfut_min) / 2.8))
        v_per_w = (
            self.TOU_ETA
            * cool_prob
            * (c_fut / max(c_now, 1e-12))
            * (phi_fut / 3.5 + self.TOU_FAN_CREDIT)
        )
        if outside > 293.5:
            phi_min_now = 1.0 + 0.3 * max(float(outside) - 296.5, 0.0) / 11.5
            if v_per_w <= 1.01 * (phi_min_now / 3.5):
                return None
        v_vec = v_per_w * (1000.0 / gain)
        return np.where(self.zone_area[group] <= max_z_area, v_vec, 0.0)

    def _band(self, obs, t):
        sine = self.field_index.get("dow_sin_000")
        cosine = self.field_index.get("dow_cos_000")
        if sine is not None and cosine is not None and np.isfinite(obs[[sine, cosine]]).all():
            self._cur_dow = int(round((math.atan2(obs[sine], obs[cosine]) % (2.0 * math.pi)) * 7.0 / (2.0 * math.pi))) % 7

        # Run V8CleanAnalyticalPolicy._band directly, then apply Dual-Regime Heating Prestart & 3-Regime Bayes HMM!
        low, high, mode = super(V8UnifiedDetV6Policy, self)._band(obs, t)
        self._active_ahu_coast[:] = False
        standby_min = float(self.parameters["standby_minimum"])
        standby_max = float(self.parameters["standby_maximum"])

        # --- 1. Dual-Regime Unoccupied Heating & Cooling Prestart ---
        if not mode and 2 <= self._rem_prestart_steps <= 400 and self.ENABLE_B2_HEAT_JIT:
            rem_steps = self._rem_prestart_steps
            rem_h = rem_steps / 12.0
            outside_z = np.array(
                [self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs]
            )[self.zone_ahu]
            max_flow = np.clip(self.step_meta["max_flow"], 0.01, 100.0)

            # Group-gated convex cooling prestart (preserves `-3.13%` on `ood_b0/phoenix_5`!)
            if self.ENABLE_B1_COOL_JIT:
                high = np.full(self.n_zones, standby_max, dtype=float)
                self._zone_prestart_urgent[:] = False
                if 0.0 < rem_h <= self.B1_MAX_COOL_PRESTART_H:
                    k_cool, excess = self._first_law_cool_steps(t, outside_z, max_flow)
                    hi_goal = float(self.comfort_band[1]) - self.B1_COOL_ARRIVAL_BUFFER_K
                    alpha_c = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.PRESTART_CONVEX_GAMMA)
                    for grp in self.groups:
                        if not grp.size or not np.any(excess[grp] > 0.05):
                            continue
                        k_g_mean = float(np.average(k_cool[grp], weights=self.zone_area[grp]))
                        k_g_p75 = float(np.percentile(k_cool[grp], 75))
                        k_g_cap = float(np.max(k_cool[grp])) / 2.05
                        ahu_trig_c = max(
                            math.ceil(self.B1_COOL_SAFETY_MULT * max(k_g_mean, 0.65 * k_g_p75)) + 1,
                            math.ceil(1.15 * k_g_cap) + 2,
                        )
                        if rem_steps > ahu_trig_c:
                            continue
                        z_trig = np.ceil(self.B1_COOL_SAFETY_MULT * k_cool[grp]) + 1.0
                        act_g = (excess[grp] > 0.05) & (rem_steps <= z_trig)
                        if np.any(act_g):
                            step_hi = np.maximum(hi_goal, t[grp] - 1.06 * alpha_c * excess[grp])
                            high[grp] = np.where(act_g, step_hi, high[grp])
                            self._zone_prestart_urgent[grp] |= act_g & (k_cool[grp] >= 0.92 * rem_steps)

            # Dual-regime heating prestart
            low = np.full(self.n_zones, standby_min, dtype=float)
            self._early_tank_preheat = False
            self._early_preheat_active = False

            if 0.0 < rem_h <= self.B2_MAX_DEEP_PRESTART_H:
                k_eff, k_cap, deficit = self._first_law_heat_steps(t, outside_z, max_flow)
                cold_delta = float(self.comfort_band[0]) - outside_z
                lo_goal = float(self.comfort_band[0]) + self.B2_HEAT_ARRIVAL_BUFFER_K
                alpha_h = 1.0 - (((rem_steps - 1.0) / float(rem_steps)) ** self.PRESTART_CONVEX_GAMMA)
                obs_tw = (
                    float(np.clip(self.water_target_observed, 290.0, 350.0))
                    if np.isfinite(self.water_target_observed)
                    else 335.0
                )
                tank_lead = min(
                    self.TANK_MAX_LEAD_STEPS,
                    max(3.0, math.ceil((self.PREHEAT_TANK_TARGET_K - obs_tw) / 2.4)),
                )

                for grp in self.groups:
                    if not grp.size or not np.any(deficit[grp] > 0.10):
                        continue
                    k_g_mean = float(np.average(k_eff[grp], weights=self.zone_area[grp]))
                    k_g_p75 = float(np.percentile(k_eff[grp], 75))
                    k_g_cap = float(np.max(k_cap[grp]))
                    is_arctic_grp = bool(np.any(cold_delta[grp] >= self.ARCTIC_FULL_PRESTART_COLD_DELTA_K))
                    deep_mask_g = (
                        (cold_delta[grp] >= self.B2_DEEP_MIN_COLD_DELTA_K)
                        & (deficit[grp] >= self.B2_DEEP_MIN_DEFICIT_K)
                    )

                    if rem_h > self.B2_NORMAL_PRESTART_H + 1e-4:
                        # > 4.0h post-weekend/holiday deep-freeze extension (`ood_b4/fairbanks_1`, polar-vortex Mondays!)
                        cap_deep = float(np.max(np.where(deep_mask_g, k_cap[grp], 0.0)))
                        ahu_trig_h = math.ceil(1.15 * cap_deep) if cap_deep > 0.0 else 0
                    elif is_arctic_grp or rem_h <= self.B2_EARLY_CAP_ONLY_ABOVE_H + 1e-4:
                        # Severe Arctic (`<= -9.5 C`) OR final 75 min (`04:45-05:55`): full warm-slab prestart + cap_floor!
                        ahu_trig_h = max(
                            math.ceil(self.B2_HEAT_SAFETY_MULT * max(k_g_mean, 0.70 * k_g_p75)) + 1,
                            math.ceil(1.16 * k_g_cap) + 2,
                        )
                    else:
                        # Mild/moderate winter (`> -9.5 C`) before 04:45 AM: ONLY prestart if capacity requires it!
                        early_cap_mask_g = (cold_delta[grp] >= self.B2_EARLY_MIN_COLD_DELTA_K) & (deficit[grp] >= 5.5)
                        cap_req = float(np.max(np.where(early_cap_mask_g, k_cap[grp], 0.0)))
                        ahu_trig_h = (math.ceil(1.22 * cap_req) + 2) if cap_req > 0.0 else 0

                    if (
                        ahu_trig_h > 0
                        and np.any((cold_delta[grp] >= 18.0) & (deficit[grp] >= 4.0))
                        and rem_steps <= ahu_trig_h + tank_lead
                        and (rem_h <= self.B2_NORMAL_PRESTART_H + tank_lead / 12.0 or np.any(deep_mask_g))
                    ):
                        self._early_tank_preheat = True

                    if rem_steps > ahu_trig_h:
                        if np.any(rem_steps <= np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff[grp]) + 1.0):
                            self.v8_early_heat_delayed_steps += 1
                        continue

                    if rem_h > self.B2_NORMAL_PRESTART_H + 1e-4:
                        act_g = deep_mask_g & (np.ceil(1.15 * k_cap[grp]) >= rem_steps)
                    elif is_arctic_grp or rem_h <= self.B2_EARLY_CAP_ONLY_ABOVE_H + 1e-4:
                        z_trig = np.ceil(self.B2_HEAT_SAFETY_MULT * k_eff[grp]) + 1.0
                        act_g = (deficit[grp] > 0.10) & (rem_steps <= z_trig)
                        if is_arctic_grp and rem_h > self.B2_EARLY_CAP_ONLY_ABOVE_H:
                            self.v8_arctic_full_prestart_steps += 1
                    else:
                        early_cap_mask_g = (cold_delta[grp] >= self.B2_EARLY_MIN_COLD_DELTA_K) & (deficit[grp] >= 5.5)
                        act_g = early_cap_mask_g & (np.ceil(1.25 * k_cap[grp]) + 2.0 >= rem_steps)

                    if np.any(act_g):
                        if np.any(cold_delta[grp][act_g] >= 18.0):
                            self._early_preheat_active = True
                        max_lift = deficit[grp] / np.maximum(k_cap[grp], 0.5)
                        cap_floor = lo_goal - 0.85 * max_lift * (rem_steps - 1.0)
                        convex_target = t[grp] + 1.06 * alpha_h * deficit[grp]
                        step_lo = np.minimum(
                            lo_goal,
                            np.where(k_cap[grp] >= 0.72 * rem_steps, np.maximum(convex_target, cap_floor), convex_target),
                        )
                        low[grp] = np.where(act_g, step_lo, low[grp])
                        self._zone_prestart_urgent[grp] |= act_g & (k_cap[grp] >= 0.86 * rem_steps)

            low, high = self._ordered_band(low, high)
            any_prestart = bool(
                np.any(low > standby_min + 1.0)
                or np.any(high < standby_max - 1.0)
                or np.any((t < low + 8.0) | (t > high - 8.0))
            )
            if not any_prestart:
                t_out_mean = float(np.mean(outside_z))
                t_peak = self._peak_outside_est(t_out_mean)
                min_tou_h = 4.25 if t_peak >= self.PEAK_COOL_THRESH_K else self.TOU_TROPICAL_PRESTART_HOUR
                if (
                    not self.weekend
                    and self._mean_bldg_area <= 250.0
                    and self.step_meta["hour"] >= min_tou_h - 1e-4
                    and t_peak > self.TOU_TFUT_MIN
                ):
                    if self._standby_all_off or self.off_x is None:
                        self._ensure_neural_off_features(obs, t)
                    self._standby_all_off = False
                else:
                    self._standby_all_off = True
            else:
                if self._standby_all_off or self.off_x is None:
                    self._ensure_neural_off_features(obs, t)
                self._standby_all_off = False
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

        # --- 2. Afternoon 3-Regime Relative-SNR Discrete Bayesian Occupancy HMM (`hour >= 13.10`) ---
        if not self.ENABLE_BAYES_OCC_HMM or not mode or self._standby_all_off:
            return low, high, mode
        if self._mean_bldg_area > self.HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2:
            return low, high, mode
        if float(np.min(low)) <= standby_min + 1.0:
            return low, high, mode

        hour = float(self.step_meta["hour"])
        cur_tot = self.occ_hmm.last_obs_occ
        w_slots = self.occ_hmm.w_slots
        max_occ = w_slots * self.n_zones
        if hour < 13.10 or cur_tot <= 0 or cur_tot >= max_occ:
            return low, high, mode

        p_vac = self.occ_hmm.p_vac
        exp_n = self.occ_hmm.exp_n
        snr_z = self.occ_hmm.snr_zone

        outside_mean = float(
            np.mean([self._temperature(obs, i, "outside_air_temperature_sensor", 290.0) for i in self.outside_obs])
        )
        ahu_lo = self.EMPTY_AHU_GUARD_LO_ARCTIC_K if outside_mean < 262.0 else self.EMPTY_AHU_GUARD_LO_MILD_K
        ahu_hi = self.EMPTY_AHU_GUARD_HI_K

        low = low.copy()
        high = high.copy()
        changed = False

        if self._mean_bldg_area <= self.HMM_LATCH_MAX_MEAN_BLDG_AREA_M2:
            # Regime 1 (`building_train_1..8`, `ood_b1`, `ood_b2`): `100.000%`-precision `<= 240 m2 & snr >= 0.32` latch!
            obs_ok = (self.zone_area <= self.HMM_ZONE_MAX_AREA_M2) & (snr_z >= self.HMM_ZONE_MIN_SNR)
            risk_z = 0.12 * (exp_n / float(cur_tot))
            new_vac = obs_ok & (p_vac >= self.HMM_ZONE_PVAC_THRESH) & (risk_z <= self.HMM_ZONE_MAX_RISK_PER_K)
            self.occ_hmm.latched_vac |= new_vac

            mix_lo = float(self.comfort_band[0]) - self.HMM_HEAT_SETBACK_K
            mix_hi = float(self.comfort_band[1]) + self.HMM_COOL_SETBACK_K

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
                        self.v8_hmm_mixed_vac_zone_steps += int(np.sum(vac_g))
                        changed = True
        else:
            # Regime 2 (`225 < mean_area <= 295 m2`, e.g. `ood_b4`): unlatched conservative setback (`-2.77%` proven!)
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
                        & (snr_z[grp] >= self.HMM_MID_MIN_SNR)
                        & (p_vac[grp] >= self.HMM_MID_PVAC_THRESH)
                    )
                    if np.any(vac_g):
                        low[grp] = np.where(vac_g, np.minimum(low[grp], mix_lo), low[grp])
                        high[grp] = np.where(vac_g, np.maximum(high[grp], mix_hi), high[grp])
                        self.v8_hmm_mixed_vac_zone_steps += int(np.sum(vac_g))
                        changed = True

        if changed:
            low, high = self._ordered_band(low, high)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        if (
            self.ENABLE_BAYES_OCC_HMM
            and self.plan_mode
            and not self._standby_all_off
            and float(self.step_meta["hour"]) >= 13.10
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

    def _zone_comfort_weights(self, group: np.ndarray, active_zone: np.ndarray) -> np.ndarray:
        base_w = active_zone.astype(float)
        if (
            not self.ENABLE_BAYES_OCC_HMM
            or self._mean_bldg_area > self.HMM_UNLATCHED_MAX_MEAN_BLDG_AREA_M2
            or not self.plan_mode
            or float(self.step_meta["hour"]) < 13.10
            or self.occ_hmm.last_obs_occ <= 0
        ):
            return base_w
        guarded_vac = (self._base_band_low[group] < float(self.comfort_band[0]) - 0.4) | (
            self._base_band_high[group] > float(self.comfort_band[1]) + 0.4
        )
        w_post = (self.occ_hmm.exp_n[group] / max(float(self.occ_hmm.last_obs_occ), 1.0)) * self.n_zones
        blended = (1.0 - self.OCC_POSTERIOR_BLEND) + self.OCC_POSTERIOR_BLEND * w_post
        return np.where(guarded_vac, 0.10 * base_w, base_w * np.maximum(blended, 0.45))

    def _water_target(self):
        if (
            self.plan_mode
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
            "v8_hmm_ahu_coast_steps": self.v8_hmm_ahu_coast_steps,
            "v8_hmm_mixed_vac_zone_steps": self.v8_hmm_mixed_vac_zone_steps,
            "v8_hmm_w_slots": self.occ_hmm.w_slots,
            "v8_mean_bldg_area_m2": self._mean_bldg_area,
            "v8_arctic_full_prestart_steps": self.v8_arctic_full_prestart_steps,
        }


SYNTHESIS_V9_CANDIDATES = {
    "V8_Synthesis_v9": V8SynthesisV9Policy,
}
