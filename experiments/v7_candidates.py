"""Task 014 V7 candidate modules built on top of Fast V6 (NeuralEnsembleMpcPolicy).

Every candidate enforces strict runtime discipline (<= V3 on 85-zone buildings)
and zero leakage (no building/weather IDs, purely causal episode-local state).
"""
from __future__ import annotations

import math
import numpy as np

from policies import energy_balanced_v6 as v6
from policies.energy_balanced_v6 import (
    NeuralEnsembleMpcPolicy,
    _deviation,
    _expected_regret_k,
)


def _dynamics_group_stats(runtime, x):
    """Batched 3-member neural ensemble returning (mean_delta, std_delta) for (K, Z, 38)."""
    shape = x.shape[:-1]
    flat = np.ascontiguousarray(x.reshape(-1, 38), dtype=np.float32)
    n = flat.shape[0]
    standardized = np.minimum(
        np.maximum((flat - runtime._mean) / runtime._std, np.float32(-12.0)),
        np.float32(12.0),
    )
    h = np.ascontiguousarray(
        np.dot(standardized, runtime.input_weights).reshape(n, 3, 72).transpose(1, 0, 2),
        dtype=np.float32,
    )
    h += runtime._in_b
    h -= h.mean(-1, keepdims=True)
    h /= np.sqrt((h * h).mean(-1, keepdims=True) + np.float32(1e-5))
    h = runtime.silu(h * runtime._norm_w + runtime._norm_b)
    r = np.empty((3, n, 72), dtype=np.float32)
    np.dot(h[0], runtime._res_w0, out=r[0])
    np.dot(h[1], runtime._res_w1, out=r[1])
    np.dot(h[2], runtime._res_w2, out=r[2])
    r += runtime._res_b
    h = runtime.silu(h + r)
    p = np.empty((3, n, 36), dtype=np.float32)
    np.dot(h[0], runtime._proj_w0, out=p[0])
    np.dot(h[1], runtime._proj_w1, out=p[1])
    np.dot(h[2], runtime._proj_w2, out=p[2])
    p += runtime._proj_b
    p = runtime.silu(p).reshape(3, *shape, 36)
    pooled = np.broadcast_to(p.mean(-2, keepdims=True), p.shape)
    joined = np.empty((3, n, 72), dtype=np.float32)
    joined[:, :, :36] = p.reshape(3, n, 36)
    joined[:, :, 36:] = pooled.reshape(3, n, 36)
    h0 = np.empty((3, n, runtime._h0_dim), dtype=np.float32)
    np.dot(joined[0], runtime._h0_w0, out=h0[0])
    np.dot(joined[1], runtime._h0_w1, out=h0[1])
    np.dot(joined[2], runtime._h0_w2, out=h0[2])
    h0 += runtime._h0_b
    h0 = runtime.silu(h0)
    y = np.empty((3, n, runtime._h2_dim), dtype=np.float32)
    np.dot(h0[0], runtime._h2_w0, out=y[0])
    np.dot(h0[1], runtime._h2_w1, out=y[1])
    np.dot(h0[2], runtime._h2_w2, out=y[2])
    y += runtime._h2_b
    delta = (
        flat[:, 0]
        + runtime.sigmoid(y[..., 0] + np.float32(4.0) * flat[:, 3] - np.float32(2.0))
        * (flat[:, 1] - flat[:, 0])
        + np.float32(0.5) * np.tanh(y[..., 1])
    )
    return delta.mean(0).reshape(shape), delta.std(0).reshape(shape)


class V7BasePolicy(NeuralEnsembleMpcPolicy):
    """Modular V7 policy with feature flags for clean ablation against Fast V6."""

    name = "V6_Base"
    use_neural_drift = False
    use_bayes_targets = False
    sigma_floor = 0.015
    use_bellman_horizon = False
    kappa_morning = 4.0
    kappa_steady = 4.0
    horizon_decay_steps = 6
    use_cap_prestart = False
    use_hot_cap_prestart = False
    use_neural_top_k = False
    top_k_count = 4
    use_high_p_tier = False
    # Stage 2 levers
    use_tou_storage = False
    tou_eta = 0.85
    tou_t_floor = 294.5
    tou_max_step_drop = 0.25
    tou_prestart_hour = 5.0
    use_prestart_cool_gate = False
    prestart_cool_tick = 52
    prestart_cool_hot_k = 3.0
    use_smart_cold_prestart = False
    smart_cold_delta_k = 30.0
    smart_cold_min_def_k = 3.5
    smart_cold_max_hours = 4.0
    smart_cold_tank_k = 350.0
    use_unlocked_neural_guard = False
    use_gradual_tank_drain = False
    tank_drain_hours = 2.0
    use_simrh_topk = False
    # Stage 3 levers
    neural_guard_all_day = False
    use_peak_cool_gate = False
    peak_cool_thresh_k = 306.5
    peak_cool_mild_tick = 60
    tou_v2 = False
    tou_fan_credit = 0.025
    tou_tfut_min = 297.0
    tou_desert_early = False
    use_ahu_starved_cold = False
    ahu_starved_group_frac = 0.40
    ahu_starved_highp_thresh = 0.18
    ahu_starved_latedef_thresh = 0.30

    def reset(self):
        super().reset()
        self.v7_top_k_calls = 0
        self.v7_top_k_changes = 0
        self.v7_hot_early_steps = 0
        self.v7_eod_coast_steps = 0
        self.v7_tou_storage_steps = 0
        self.v7_neural_guard_choices = 0
        self.v7_gradual_drain_steps = 0
        self._obs_morning_shortfall = np.zeros(self.n_zones, dtype=float)
        self._cur_day_morning_shortfall = np.zeros(self.n_zones, dtype=float)
        self._prev_was_morning = False
        self._ahu_highp_ema = np.zeros(self.num_ahus, dtype=float)
        self._ahu_highp_n = np.zeros(self.num_ahus, dtype=float)
        self._ahu_latedef_ema = np.zeros(self.num_ahus, dtype=float)
        self._ahu_latedef_n = np.zeros(self.num_ahus, dtype=float)

    def _peak_outside_est(self, outside_val: float) -> float:
        peak = float(outside_val)
        if getattr(self, "weather_history", None):
            wh = np.asarray(self.weather_history, dtype=float)
            fin = wh[np.isfinite(wh)]
            if fin.size:
                peak = max(peak, float(np.max(fin)))
        fc = getattr(self, "forecast", None)
        if fc is not None and len(fc) >= 6:
            fmax = float(max(fc[3], fc[4], fc[5]))
            if math.isfinite(fmax):
                peak = max(peak, float(outside_val) + fmax)
        return peak

    def _elec_weight_at(self, hour_int: int, weekend: bool | None = None) -> float:
        h = int(hour_int) % 24
        wk = self.weekend if weekend is None else weekend
        ce = 0.16 if wk else self._ELEC_PRICE_USD_KWH[h]
        ke = self._ELEC_CARBON_KG_KWH[h]
        return (0.2 / self.num_ahus) * (
            ce / (ce * self._E_SCALE_PER_AHU + self._GAS_PRICE_USD_KWH * self._G_SCALE_PER_AHU)
            + ke / (ke * self._E_SCALE_PER_AHU + self._GAS_CARBON_KG_KWH * self._G_SCALE_PER_AHU)
        )

    def _advisor_band(self, t, outside, low, high, mode):
        if not (self.use_prestart_cool_gate or self.use_peak_cool_gate):
            return super()._advisor_band(t, outside, low, high, mode)
        m = self.step_meta
        lo, hi = self.comfort_band
        hour = m["hour"]
        gain, cap = self.ref_gain, m["max_flow"]
        ref = np.clip(self.ref_drift, -5, 5)
        heat = np.maximum(lo - t, 0) / np.maximum(
            gain * 0.45 * cap * 1.2072 * np.maximum(308.15 - t, 1) + ref, 0.04
        )
        cool = np.maximum(t - hi, 0) / np.maximum(
            gain * 0.45 * cap * 1.2072 * np.maximum(t - 285, 1) - ref, 0.04
        )
        off, sigma, coast = self.off_prediction.T
        x = v6.advisor_inputs(
            t, lo, hi, self.slab_fast, self.slab_slow, outside, ref, off, sigma,
            6 * self.ref_drift + coast, np.maximum(heat, cool),
            (np.maximum(self.zone_area, 1), self.zone_ua, cap, gain),
            self.forecast,
            (
                m["hod_sin"], m["hod_cos"], np.clip(m["rem_to_start_h"] / 4, 0, 1),
                np.clip(m["rem_to_end_h"] / 13, 0, 1), 1.0, float(mode), float(self.weekend),
                m["occ_total"] / max(1, self.max_obs_occ), self.morning_zero_steps / 6,
                (m["water_k"] - 330) / 20, self._gas_to_elec_ratio(hour),
            ),
        )
        zl, zh = self.net.prestart(x, self.zone_ahu).T
        tick = round(hour * 12)
        if tick < 60:
            zl = np.where(lo - outside >= 16, np.maximum(0, zl), 0.0)
            if self.use_peak_cool_gate:
                t_peak = self._peak_outside_est(float(np.mean(outside)))
                if t_peak >= self.peak_cool_thresh_k:
                    cool_gate = (tick >= 36) & (t > hi + 0.5) & (outside > hi)
                else:
                    cool_gate = (tick >= self.peak_cool_mild_tick) & (t > hi + 0.5) & (outside > hi)
            else:
                cool_gate = (
                    ((tick >= self.prestart_cool_tick) & (t > hi + 0.5))
                    | ((tick >= 36) & (t > hi + self.prestart_cool_hot_k))
                ) & (outside > hi)
            zh = np.where(cool_gate, np.minimum(0, zh), 0.0)
        elif tick == 71:
            zl, zh = np.clip(zl, -0.03, 0.12), np.clip(zh, -0.12, 0.03)
        else:
            zl, zh = np.clip(zl, -4, 2.5), np.clip(zh, -2.5, 4.0)
        low, high = low + zl, high + zh
        if tick < 71:
            low = np.where((zl > 0) & (t < lo), np.maximum(low, np.minimum(lo + 0.08, t + ref + zl)), low)
            high = np.where((zh < 0) & (t > hi), np.minimum(high, np.maximum(hi - 0.08, t + ref + zh)), high)
        self._early_tank_preheat |= bool(np.any((zl > 0) & (low > t + ref)))
        return self._ordered_band(low, high)

    def _effective_kappa(self):
        if not self.use_bellman_horizon:
            return self.phys_kappa
        elapsed = (self._cur_hour - self.start_hour) % 24.0
        rem_graded = max(1, int(round(((self.end_hour - self._cur_hour) % 24.0) * 12.0)) - 1)
        base = self.kappa_morning if elapsed < 1.0 else self.kappa_steady
        if rem_graded <= self.horizon_decay_steps:
            # Exact Bellman horizon: at 18:50 (rem_graded=1) only 1 graded step remains -> kappa=1.0.
            return min(base, 1.0 + (base - 1.0) * (rem_graded - 1) / float(self.horizon_decay_steps))
        return base

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        # Causally track observed morning underheat (06:00-06:30) for adaptive Arctic prestart.
        hour = self.step_meta["hour"]
        in_early_occ = bool(mode and 0.0 <= ((hour - self.start_hour) % 24.0) < 0.55)
        if in_early_occ:
            sf = np.maximum(float(self.comfort_band[0]) - np.where(np.isfinite(t), t, float(self.comfort_band[0])), 0.0)
            self._cur_day_morning_shortfall = np.maximum(self._cur_day_morning_shortfall, sf)
            self._prev_was_morning = True
        elif self._prev_was_morning:
            self._obs_morning_shortfall = np.maximum(0.75 * self._obs_morning_shortfall, self._cur_day_morning_shortfall)
            self._cur_day_morning_shortfall[:] = 0.0
            self._prev_was_morning = False

        if mode:
            return low, high, mode

        if self.use_smart_cold_prestart:
            soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
            rem_h = (
                (self.start_hour - hour) % 24.0
                if soon
                else self._hours_until_next_weekday_start(obs, hour)
            )
            if not soon and 0.0 < rem_h <= self.smart_cold_max_hours:
                rem_steps = max(1, int(round(rem_h * 12.0)))
                outside_ahu = np.array([
                    self._temperature(obs, idx, "outside_air_temperature_sensor", 290.0)
                    for idx in self.outside_obs
                ])
                outside_z = outside_ahu[self.zone_ahu]
                target_lo = float(self.comfort_band[0]) + 0.08
                temp = np.where(np.isfinite(t), t, target_lo)
                deficit = np.maximum(target_lo - temp, 0.0)
                cold_delta = float(self.comfort_band[0]) - outside_z
                if np.any((deficit >= self.smart_cold_min_def_k) & (cold_delta >= self.COLD_ENV_DELTA_K)):
                    max_flow = self.step_meta["max_flow"]
                    t_mid = 0.5 * (temp + target_lo)
                    grp_mid = self._group_temperature(t_mid)
                    sa_mid = self.MAX_RECIRCULATION * grp_mid + (1.0 - self.MAX_RECIRCULATION) * outside_z
                    q_water_max = (
                        self.WATER_VALVE_CAPACITY * math.sqrt(18.0)
                        * np.maximum(self.smart_cold_tank_k - sa_mid, 0.0)
                    )
                    flow_cap = np.minimum(
                        max_flow,
                        q_water_max / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa_mid, 1.0)),
                    )
                    q_net_max = flow_cap * self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - t_mid, 1.0)
                    gain = self.theta[:, 5]
                    ref_gain = np.where(np.isfinite(gain), np.maximum(gain, 0.02), 0.02)
                    drift_mid = self._free_drift(t_mid, outside_z, False)
                    drift_mid = np.where(np.isfinite(drift_mid), drift_mid, 0.0)
                    lift_ref = np.maximum(0.55 * ref_gain * (q_net_max / 1000.0) + np.minimum(drift_mid, 0.0), 0.04)
                    req_steps_ref = deficit / lift_ref
                    severe = (cold_delta >= self.smart_cold_delta_k) | (self._obs_morning_shortfall >= 1.5)
                    if rem_h > 4.0:
                        # Extended 00:30-02:00 window strictly for extreme Monday/Arctic freezes.
                        deep_cold = (cold_delta >= self.smart_cold_delta_k) & (deficit >= self.MIN_DEFICIT_K)
                    else:
                        cap_deficit = np.minimum(
                            self.MIN_DEFICIT_K,
                            np.maximum(self.smart_cold_min_def_k, 11.0 * lift_ref),
                        )
                        deep_cold = severe & (cold_delta >= self.COLD_ENV_DELTA_K) & (deficit >= cap_deficit)
                    self._early_tank_preheat |= bool(
                        np.any(deep_cold & (req_steps_ref >= max(1, rem_steps - self.TANK_LEAD_STEPS)))
                    )
                    urgent = deep_cold & (req_steps_ref >= rem_steps)
                    if np.any(urgent):
                        self._early_preheat_active = True
                        self._standby_all_off = False
                        step_target = temp + deficit / rem_steps
                        low = np.where(urgent, np.maximum(low, np.minimum(target_lo, step_target + 0.15)), low)
                        # Refresh off_prediction if super()._band took standby fast-path (e.g. rem_h > 4.0)
                        if getattr(self, "off_prediction", None) is None or rem_h > 4.0:
                            zero = np.zeros_like(temp)
                            cmd = dict(
                                outside=outside_z, conductance=zero, reheat=zero, supply=outside_z,
                                slow=self.slow_temperature, slab_fast=self.slab_fast, slab_slow=self.slab_slow,
                            )
                            frame = v6.observer_frame(
                                self, temp, cmd, self.history[-1] if self.history else None,
                                temp - self.arx_observed if self.arx_observed is not None else zero,
                                self.step_meta,
                            )
                            self.off_x = v6.features38(
                                v6.zone_features(frame, self.forecast),
                                self.step_meta["water_k"],
                                self.step_meta["occ_total"] / max(1.0, self.max_obs_occ),
                            )
                            pred = self.net.dynamics(self.off_x, self.zone_ahu)
                            self.off_prediction, self.off_std = pred[:, :3], pred[:, 3]
                            self.ref_drift = frame["ref_free_drift"]
                            self.arx_drift = frame["arx_pred"] - temp
                            self.ref_gain = self.reference_observer.theta[:, 5]
                            self.arx_gain = self.arx_theta[:, 5] / (1.0 + self.arx_theta[:, 1] / 20.0)
                        low, high = self._ordered_band(low, high)
                        self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

        if self.use_ahu_starved_cold and not self._standby_all_off:
            soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
            rem_h = (
                (self.start_hour - hour) % 24.0
                if soon
                else self._hours_until_next_weekday_start(obs, hour)
            )
            if not soon and 0.0 < rem_h <= 4.0:
                rem_steps = max(1, int(round(rem_h * 12.0)))
                req_steps_raw, deficit, outside_z = self._estimate_recovery_steps(obs, t)
                lift_per_step = np.where(
                    req_steps_raw > 1e-6, deficit / np.maximum(req_steps_raw, 1e-6), 1.0
                )
                cold_delta = float(self.comfort_band[0]) - outside_z
                target_lo = float(self.comfort_band[0]) + 0.08
                cap_deficit = np.minimum(self.MIN_DEFICIT_K, np.maximum(2.5, 10.5 * lift_per_step))
                cand_deep = (cold_delta >= self.smart_cold_delta_k) & (deficit >= cap_deficit)
                cand_urg = cand_deep & (req_steps_raw >= rem_steps)
                if np.any(cand_urg):
                    deep_cold = np.zeros(self.n_zones, dtype=bool)
                    urgent = np.zeros(self.n_zones, dtype=bool)
                    for ahu_i in range(self.num_ahus):
                        mask = self.zone_ahu == ahu_i
                        if not np.any(cand_urg[mask]):
                            continue
                        frac_urg = float(np.mean(cand_urg[mask]))
                        starved_hist = (
                            (self._ahu_highp_n[ahu_i] >= 12 and self._ahu_highp_ema[ahu_i] >= self.ahu_starved_highp_thresh)
                            or (self._ahu_latedef_n[ahu_i] >= 12 and self._ahu_latedef_ema[ahu_i] >= self.ahu_starved_latedef_thresh)
                        )
                        if frac_urg >= self.ahu_starved_group_frac or starved_hist:
                            deep_cold[mask] = cand_deep[mask]
                            urgent[mask] = cand_urg[mask]
                    self._early_tank_preheat |= bool(
                        np.any(deep_cold & (req_steps_raw >= max(1, rem_steps - self.TANK_LEAD_STEPS)))
                    )
                    if np.any(urgent):
                        self._early_preheat_active = True
                        step_target = t + deficit / rem_steps
                        low = np.where(
                            urgent, np.maximum(low, np.minimum(target_lo, step_target + 0.15)), low
                        )
                        low, high = self._ordered_band(low, high)
                        self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode

        if not self.use_cap_prestart or self._standby_all_off:
            return low, high, mode

        # Capacity-aware deep-cold & deep-hot prestart refinement (02:00–05:55).
        hour = self.step_meta["hour"]
        soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
        rem_h = (
            (self.start_hour - hour) % 24.0
            if soon
            else self._hours_until_next_weekday_start(obs, hour)
        )
        if not (0.0 < rem_h <= 4.0):
            return low, high, mode

        rem_steps = max(1, int(round(rem_h * 12.0)))
        req_steps_raw, deficit, outside_z = self._estimate_recovery_steps(obs, t)
        lift_per_step = np.where(req_steps_raw > 1e-6, deficit / np.maximum(req_steps_raw, 1e-6), 1.0)
        cold_env = float(self.comfort_band[0]) - outside_z >= self.COLD_ENV_DELTA_K
        target_lo = float(self.comfort_band[0]) + 0.08

        if not soon:
            # Cap pre-05:00 heating at min(7.5 K, what 10.5 steps in 05:00–06:00 can actually recover).
            cap_deficit = np.minimum(self.MIN_DEFICIT_K, np.maximum(2.5, 10.5 * lift_per_step))
            deep_cold = cold_env & (deficit >= cap_deficit)
            self._early_tank_preheat |= bool(
                np.any(deep_cold & (req_steps_raw >= max(1, rem_steps - self.TANK_LEAD_STEPS)))
            )
            urgent = deep_cold & (req_steps_raw >= rem_steps)
            if np.any(urgent):
                self._early_preheat_active = True
                step_target = t + deficit / rem_steps
                low = np.where(urgent, np.maximum(low, np.minimum(target_lo, step_target + 0.15)), low)

        if self.use_hot_cap_prestart and rem_h <= 4.0:
            target_hi = float(self.comfort_band[1]) - 0.08
            hot_deficit = np.maximum(t - target_hi, 0.0)
            hot_env = (outside_z > float(self.comfort_band[1]) + 1.5) & (hot_deficit >= 3.5)
            if np.any(hot_env):
                cap = self.step_meta["max_flow"]
                ref_gain = np.maximum(self.ref_gain, 0.02)
                # Conservative sustained cooling rate at 285 K SAT.
                q_cool_max = cap * self.AIR_CAPACITY * np.maximum(0.5 * (t + target_hi) - 285.0, 1.0)
                drift_c = np.maximum(np.where(np.isfinite(self.ref_drift), self.ref_drift, 0.0), 0.0)
                cool_lift = np.maximum(0.45 * ref_gain * (q_cool_max / 1000.0) - drift_c, 0.04)
                req_cool = hot_deficit / cool_lift
                urgent_hot = hot_env & (req_cool >= 0.90 * rem_steps)
                if np.any(urgent_hot):
                    self.v7_hot_early_steps += 1
                    step_hi = t - hot_deficit / rem_steps
                    high = np.where(
                        urgent_hot, np.minimum(high, np.maximum(target_hi, step_hi - 0.15)), high
                    )

        low, high = self._ordered_band(low, high)
        self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if self.use_ahu_starved_cold and self.plan_mode and not self._standby_all_off:
            if float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0:
                ahu_i = int(self.zone_ahu[group[0]])
                elapsed = (self._cur_hour - self.start_hour) % 24.0
                if 0.0 <= elapsed < 4.0 and choice["run"] and np.any(choice["reheat"] > 50.0):
                    n = self._ahu_highp_n[ahu_i] + 1.0
                    alpha = max(0.02, 1.0 / n)
                    val = 1.0 if float(choice["pressure"]) > 350.0 else 0.0
                    self._ahu_highp_ema[ahu_i] += alpha * (val - self._ahu_highp_ema[ahu_i])
                    self._ahu_highp_n[ahu_i] = n
                if 1.0 <= elapsed < 4.0:
                    n = self._ahu_latedef_n[ahu_i] + 1.0
                    alpha = max(0.02, 1.0 / n)
                    ld = float(np.mean(np.maximum(float(self.comfort_band[0]) - temperature[group], 0.0)))
                    self._ahu_latedef_ema[ahu_i] += alpha * (ld - self._ahu_latedef_ema[ahu_i])
                    self._ahu_latedef_n[ahu_i] = n
        return choice

    def _apply_arx_cool_guard(self, group, temperature, free, low, high, max_flow, outside, water, choice):
        if self.use_unlocked_neural_guard and self.plan_mode and not self.is_arrival_step:
            choice = self._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=True
            )
        return self._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=False
        )

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if not self.use_unlocked_neural_guard:
            return super()._refine_arx_choice(
                group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
            )
        if not choice["run"] or not self.history or self.arx_observed is None:
            return choice
        if self.plan_mode and float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0:
            return choice
        has_reheat = np.any(np.asarray(choice["reheat"], dtype=float) > 50.0)
        if heating != has_reheat:
            return choice
        prior_error = self.storage_prefit_error[group]
        arx_ok = (
            self.storage_gate[group]
            & np.isfinite(prior_error)
            & (prior_error < self.MAX_GUARD_PRIOR_ERROR_K)
        )
        neural_ok = (
            (self.step_count >= 6)
            & np.isfinite(self.prefit_err[group])
            & np.isfinite(self.prefit_std[group])
            & ((self.prefit_err[group] + self.prefit_std[group]) < 0.06)
        )
        qualified = arx_ok | neural_ok
        if not np.any(qualified):
            return choice

        steady_day = bool(
            self.neural_guard_all_day
            and self.plan_mode
            and not self.is_arrival_step
            and ((self._cur_hour - self.start_hour) % 24.0) >= 2.0
        )
        if steady_day:
            bound = np.full(
                group.size,
                float(self.comfort_band[0]) + 0.015 if heating else float(self.comfort_band[1]) - 0.015,
                dtype=float,
            )
            pred_ref = choice.get("predicted")
            if pred_ref is not None:
                if heating and np.all(pred_ref > bound + 0.30):
                    return choice
                if (not heating) and np.all(pred_ref < bound - 0.30):
                    return choice
        else:
            bound = low[group] if heating else high[group]
        direction = 1.0 if heating else -1.0
        predicted = self._storage_choice_prediction(group, temperature, choice, outside)
        gap = np.maximum(direction * (bound - predicted), 0.0)
        eligible = qualified & np.isfinite(predicted) & (gap > self.MIN_GUARD_DISAGREEMENT_K)
        if not np.any(eligible):
            return choice

        best = choice
        best_loss = float(np.sum(gap[eligible]))
        arx_resp = self.arx_theta[group, 5] / np.maximum(1.0 + self.arx_theta[group, 1] / 20.0, 0.25)
        storage_response = np.where(
            arx_ok & np.isfinite(arx_resp) & (arx_resp > 0.01),
            arx_resp,
            np.maximum(self.theta[group, 5], 0.01),
        )
        limit = self.ARRIVAL_HEAT_GUARD_LIMIT_K if heating else self.COOL_GUARD_LIMIT_K
        max_adjustment = np.clip(high[group] - low[group] - 0.05, 0.0, limit)
        cumulative = np.zeros(group.size)
        for _ in range(self.REFINEMENT_PASSES):
            increment = v6.heating_target_increment(
                gap, self.theta[group, 5], storage_response, best["conductance"]
            )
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
            predicted = self._storage_choice_prediction(group, temperature, candidate, outside)
            if not np.isfinite(predicted[eligible]).all():
                break
            gap = np.maximum(direction * (bound - predicted), 0.0)
            loss = float(np.sum(gap[eligible]))
            if not np.isfinite(loss) or loss >= best_loss - 1e-6:
                break
            best, best_loss = candidate, loss

        if best is not choice:
            self.v7_neural_guard_choices += 1
            if heating:
                if self.is_arrival_step:
                    self.arrival_heat_guard_choices += 1
                else:
                    self.heat_guard_choices += 1
                    req_low = low.copy()
                    req_low[group] += cumulative
                    self.required_water_target = max(
                        self.required_water_target,
                        self._required_target(group, temperature, free, req_low, max_flow, best),
                    )
            else:
                self.cool_guard_choices += 1
                self.cool_guard_zone_decisions += int(np.count_nonzero(eligible))
        return best

    def _water_target(self):
        if not (self.use_gradual_tank_drain or self.use_smart_cold_prestart):
            return super()._water_target()
        if self.eb_active_reheat_w <= 10.0 or not self._active_q:
            self.eb_idle_boiler_steps += 1
            if self._early_tank_preheat:
                self.early_tank_preheat_steps += 1
                tw = self.smart_cold_tank_k if self.use_smart_cold_prestart else self.PREHEAT_TANK_TARGET_K
                self.held_water_target = tw
                self.water_reserve_ever_qualified = True
                self.maximum_water_target = max(self.maximum_water_target, tw)
                return tw
            self.held_water_target = None
            return 310.0

        target = super()._water_target()
        if self.use_smart_cold_prestart and (self._early_preheat_active or self._early_tank_preheat):
            target = max(target, self.smart_cold_tank_k)
        if self.use_gradual_tank_drain and self.plan_mode and target > 310.5:
            rem_h_day = (self.end_hour - self._cur_hour) % 24.0
            if 0.0 < rem_h_day <= self.tank_drain_hours:
                q = np.concatenate(self._active_q)
                sa = np.concatenate(self._active_sa)
                dp_lim = 15.0 if rem_h_day <= 1.0 else self.DRAIN_MAX_DP_BAR
                drain_min = float(
                    np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(dp_lim)) + 2.0)
                )
                drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
                obs_tw = (
                    float(np.clip(self.water_target_observed, 310.0, 350.0))
                    if np.isfinite(self.water_target_observed)
                    else 340.0
                )
                if obs_tw > drain_floor + 0.5 and target > drain_floor:
                    target = drain_floor
                    self.v7_gradual_drain_steps += 1
        target = float(np.clip(target, 310.0, 350.0))
        self.held_water_target = target
        self.maximum_water_target = max(self.maximum_water_target, target)
        return target

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        """Exact Bellman marginal value (W_elec / K) of thermal-mass cooling storage."""
        if not self.use_tou_storage or has_heat:
            return None
        hour = self._cur_hour
        fc = self.forecast
        if fc is None or not np.isfinite(outside):
            return None
        if self.tou_v2:
            t_peak = self._peak_outside_est(float(outside))
            desert_early = bool(self.tou_desert_early and t_peak >= self.peak_cool_thresh_k)
            min_hour = 3.0 if desert_early else self.tou_prestart_hour
            if not (min_hour - 1e-4 <= hour < 12.0):
                return None
            if not self.plan_mode:
                if self.weekend:
                    return None
                if (not desert_early) and hour < self.start_hour - 1.0 - 1e-4:
                    if self.step_meta["rem_to_start_h"] > 1.6:
                        return None
            else:
                if (self.end_hour - hour) % 24.0 < 6.0:
                    return None
                if float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0:
                    return None
            if np.any(t + d < float(self.comfort_band[0]) + 0.70):
                return None
            # Future peak hour & ambient temperature.
            h_fut = 13 if (hour >= 9.0 or t_peak >= self.peak_cool_thresh_k) else 9
            t_fut = max(
                float(outside) + float(max(fc[3], fc[4], fc[5])),
                0.5 * (float(outside) + t_peak),
            )
            if t_fut <= self.tou_tfut_min:
                return None
            c_now = self._elec_weight_at(int(hour))
            c_fut = self._elec_weight_at(h_fut)
            phi_fut = 1.0 + 0.3 * max(t_fut - 297.0, 0.0) / 12.0
            cool_prob = min(1.0, max(0.0, (t_fut - self.tou_tfut_min) / 3.0))
            v_per_w = (
                self.tou_eta
                * cool_prob
                * (c_fut / max(c_now, 1e-12))
                * (phi_fut / 3.5 + self.tou_fan_credit)
            )
            if outside > 293.5:
                phi_min_now = 1.0 + 0.3 * max(float(outside) - 296.5, 0.0) / 11.5
                if v_per_w <= phi_min_now / 3.5:
                    return None
            return v_per_w * (1000.0 / gain)

        if not (self.tou_prestart_hour - 1e-4 <= hour < 12.0):
            return None
        if not self.plan_mode:
            # Before 06:00: only allow during scheduled weekday prestart window.
            if self.weekend:
                return None
            if hour < self.start_hour - 1.0 - 1e-4:
                if self.step_meta["rem_to_start_h"] > 1.6:
                    return None
        else:
            if (self.end_hour - hour) % 24.0 < 6.0:
                return None
            if float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0:
                return None
        # Never pre-cool an AHU group that has any cold zone near lower comfort bound.
        if np.any(t + d < float(self.comfort_band[0]) + 0.70):
            return None
        # Future displaced hour & forecasted outside air temperature.
        if hour < 6.0:
            h_fut = 8
            t_fut = float(outside) + float(max(fc[3], fc[4]))
        elif hour < 9.5:
            h_fut = 13
            t_fut = float(outside) + float(max(fc[4], fc[5]))
        else:
            h_fut = 13
            t_fut = float(outside) + float(max(fc[3], fc[4]))
        if t_fut <= 295.0:
            return None
        c_now = self._elec_weight_at(int(hour))
        c_fut = self._elec_weight_at(h_fut)
        phi_fut = 1.0 + 0.3 * max(t_fut - 297.0, 0.0) / 12.0
        cool_prob = min(1.0, max(0.0, (t_fut - 295.0) / 3.0))
        v_per_w = self.tou_eta * cool_prob * (c_fut / max(c_now, 1e-12)) * (phi_fut / 3.5)
        # Quick break-even filter: skip if even at 296.5 K with zero fan cost, chiller cost exceeds v_per_w.
        if outside > 293.5:
            phi_min_now = 1.0 + 0.3 * max(float(outside) - 296.5, 0.0) / 11.5
            if v_per_w <= phi_min_now / 3.5:
                return None
        # Exact capacitance W_thermal / K is 1000 / gain; multiply by v_per_w -> W_elec / K.
        return v_per_w * (1000.0 / gain)

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t = temperature[group]
        if self.use_neural_drift and getattr(self, "off_prediction", None) is not None:
            d_n = self.off_prediction[group, 0]
            d = np.where(np.isfinite(d_n), d_n, free[group])
        else:
            d = free[group]
        lo, hi = low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)
        inside = np.average(t, weights=self.zone_area[group])
        sp, rec = self._operating_points(group, temperature, high, outside)
        gr = self._gas_to_elec_ratio(self._cur_hour)
        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0
        )

        if occupied_band:
            c_lo = self.comfort_band[0] + np.maximum(low[group] - self._base_band_low[group], 0.0)
            c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - high[group], 0.0)
            base_sigma = self.sigma_floor + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(
                base_sigma + 1.5 * self.prefit_std[group], self.sigma_floor, 0.25
            )
            scale_off = 0.5513288954217921 * np.clip(
                base_sigma + 1.5 * self.off_std[group], self.sigma_floor, 0.25
            )
            kappa_eff = self._effective_kappa()
            shadow = kappa_eff * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))

            if self.use_bayes_targets:
                p_heat = np.clip(gr * 1000.0 / np.maximum(shadow * gain, 1e-6), 0.02, 0.55)
                p_cool = np.clip((1000.0 / 3.5) / np.maximum(shadow * gain, 1e-6), 0.02, 0.55)
                lo_opt = c_lo + scale * np.log((1.0 - p_heat) / p_heat)
                hi_opt = c_hi - scale * np.log((1.0 - p_cool) / p_cool)
                recovery = max(1.0, self.parameters["recovery_steps"])
                lo_opt = np.minimum(lo_opt, t + np.maximum(lo_opt - t, 0.0) / recovery)
                hi_opt = np.maximum(hi_opt, t - np.maximum(t - hi_opt, 0.0) / recovery)
                lo_eff = np.clip(lo_opt, c_lo - 0.01, lo)
                hi_eff = np.clip(hi_opt, hi, c_hi + 0.01)
                lo, hi = self._ordered_band(lo_eff, hi_eff)
            elif self.use_bellman_horizon:
                rem_graded = max(1, int(round(((self.end_hour - self._cur_hour) % 24.0) * 12.0)) - 1)
                if rem_graded <= self.horizon_decay_steps:
                    frac = (rem_graded - 1) / float(self.horizon_decay_steps)
                    lo = c_lo + frac * np.maximum(lo - c_lo, 0.0)
                    hi = c_hi - frac * np.maximum(c_hi - hi, 0.0)
                    lo, hi = self._ordered_band(lo, hi)

        heat = (lo - t - d) * 1000.0 / gain
        heat_flow = np.maximum(heat, 0.0) / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo, 0.5)
        )
        has_heat = bool(np.any(heat_flow > 0.0))
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if storage_v is not None:
            hi_gen = np.minimum(hi, np.maximum(self.tou_t_floor, t + d - self.tou_max_step_drop))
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

        mixed0 = rec * inside + (1.0 - rec) * outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed0 = _needed(sa0)
        full0 = np.clip(self.DESIGN_PRESSURE * np.max(needed0 / cap, axis=1) ** 2, 200.0, 2000.0)
        mid = np.flatnonzero(full0 > 350.0)
        small = np.flatnonzero(full0 > 250.0)
        shed = np.flatnonzero(full0 > 450.0)
        if self.use_high_p_tier:
            high_mid = np.flatnonzero(full0 > 600.0)
            idx = np.r_[np.arange(len(sp)), mid, small, shed, high_mid]
            mode = np.r_[
                np.zeros(len(sp), dtype=int),
                np.ones(len(mid), dtype=int),
                np.full(len(small), 2),
                np.full(len(shed), 3),
                np.full(len(high_mid), 4),
            ]
        else:
            idx = np.r_[np.arange(len(sp)), mid, small, shed]
            mode = np.r_[
                np.zeros(len(sp), dtype=int),
                np.ones(len(mid), dtype=int),
                np.full(len(small), 2),
                np.full(len(shed), 3),
            ]
        sp, rec, needed, full = sp[idx], rec[idx], needed0[idx], full0[idx]
        p = np.where(
            mode == 1,
            np.maximum(200.0, 0.55 * full),
            np.where(
                mode == 2,
                200.0,
                np.where(
                    mode == 3,
                    np.maximum(200.0, 0.30 * full),
                    np.where(mode == 4, np.maximum(200.0, 0.78 * full), full),
                ),
            ),
        )
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed = _needed(sa)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed / cap, axis=1) ** 2, 200.0, 2000.0)
        p = np.where(
            mode == 1,
            np.maximum(200.0, 0.55 * full),
            np.where(
                mode == 2,
                200.0,
                np.where(
                    mode == 3,
                    np.maximum(200.0, 0.30 * full),
                    np.where(mode == 4, np.maximum(200.0, 0.78 * full), full),
                ),
            ),
        )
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
            idx = np.r_[np.arange(len(p)), throttle]
            q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.0) * kv[throttle])))
            sp, rec, mixed, sa, p, damp, g, kv = (
                v[idx] for v in (sp, rec, mixed, sa, p, damp, g, kv)
            )
        predicted = (t + d + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
        flow_sum = g.sum(axis=1) / self.AIR_CAPACITY
        fan = flow_sum * p * (2.0 - rec) / 0.9
        chiller = flow_sum * self.AIR_CAPACITY * np.maximum(mixed - sa[:, 0], 0.0) / 3.5
        q_sum = q.sum(axis=1)
        power = fan + chiller + gr * q_sum
        vsdp = q / kv
        power += vsdp.sum(axis=1) * (0.108 / 3600.0) * 100000.0 * np.minimum(vsdp.max(axis=1) ** 2, 20.0) / 0.98

        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.tou_t_floor
            t_free = t + d
            cool_stored_k = np.maximum(
                np.maximum(t_free, t_fl) - np.maximum(predicted, t_fl), 0.0
            )
            credit_on = (cool_stored_k * storage_v).sum(axis=1)
        else:
            credit_on = None

        if occupied_band:
            obj = power + shadow * _expected_regret_k(predicted, c_lo, c_hi, scale).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            off_objective = float(
                shadow * _expected_regret_k(t + self.off_prediction[group, 0], c_lo, c_hi, scale_off).sum()
            )
            if self.use_neural_top_k or self.use_simrh_topk:
                best = int(np.argmin(obj))
                elapsed = (self._cur_hour - self.start_hour) % 24.0
                simrh_cand = (chiller[best] > 10.0) and (q_sum[best] > 10.0)
                borderline_off = abs(off_objective - obj[best]) <= 0.35 * max(power[best], 100.0)
                in_morning = (not self.use_simrh_topk) and (elapsed < 1.25)
                if (obj[best] < off_objective or borderline_off) and (in_morning or simrh_cand or borderline_off):
                    order = np.argsort(obj)
                    picked = []
                    seen = set()
                    for idx_c in order:
                        sig = (round(float(sp[idx_c]), 1), round(float(rec[idx_c]), 2), round(float(p[idx_c]), -1))
                        if sig not in seen:
                            seen.add(sig)
                            picked.append(int(idx_c))
                            if len(picked) >= self.top_k_count:
                                break
                    if self.use_simrh_topk and simrh_cand:
                        no_chill = np.flatnonzero(chiller <= 1.0)
                        if no_chill.size:
                            best_nc = int(no_chill[int(np.argmin(obj[no_chill]))])
                            if best_nc not in picked:
                                if len(picked) >= self.top_k_count:
                                    picked[-1] = best_nc
                                else:
                                    picked.append(best_nc)
                    if picked:
                        self.v7_top_k_calls += 1
                        pi = np.asarray(picked, dtype=int)
                        g_k = g[pi] / 1000.0
                        q_k = q[pi] / 1000.0
                        sa_k = sa[pi]
                        pw_k = g_k * (sa_k - t) + q_k
                        rg_g, ag_g = self.ref_gain[group], self.arx_gain[group]
                        rd_k = (self.ref_drift[group] + rg_g * pw_k) / (1.0 + rg_g * g_k)
                        ad_k = (self.arx_drift[group] + ag_g * pw_k) / (1.0 + ag_g * g_k)
                        prev_off = (
                            self.history[-1]["conductance"][group] == 0
                            if self.history
                            else np.ones(group.size)
                        )
                        xk = np.broadcast_to(self.off_x[group], (len(picked), group.size, 38)).copy()
                        xk[..., 0], xk[..., 1], xk[..., 2] = rd_k, ad_k, ad_k - rd_k
                        off_mask = g_k == 0
                        xk[..., 14], xk[..., 15], xk[..., 16] = pw_k / 10.0, g_k / 5.0, q_k / 10.0
                        xk[..., 17] = off_mask
                        xk[..., 18] = off_mask * (1.0 - prev_off)
                        xk[..., 19] = (~off_mask) * prev_off
                        mean_d, std_d = _dynamics_group_stats(self.net, xk)
                        pred_k = t + mean_d
                        scale_k = 0.5513288954217921 * np.clip(
                            base_sigma + 1.5 * std_d, self.sigma_floor, 0.25
                        )
                        obj_k = power[pi] + shadow * _expected_regret_k(pred_k, c_lo, c_hi, scale_k).sum(axis=1)
                        if credit_on is not None:
                            obj_k = obj_k - credit_on[pi]
                        new_best_local = int(np.argmin(obj_k))
                        if pi[new_best_local] != best:
                            self.v7_top_k_changes += 1
                        obj = np.full_like(obj, float(np.max(obj_k)) + 1e6)
                        obj[pi] = obj_k
                        predicted[pi] = pred_k
        else:
            shadow = self.parameters["comfort_cost"]
            viol = _deviation(predicted, lo, hi)
            obj = power + shadow * (viol + 2.0 * viol ** 2).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            if self.plan_mode and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H:
                reserve = 0.02 * (self.model_error[group] > 0.02)
                lo = np.minimum(lo, self.comfort_band[0] + reserve)
                hi = np.maximum(hi, self.comfort_band[1] - reserve)
            off = _deviation(t + self.off_prediction[group, 0], lo, hi)
            off_objective = shadow * (off + 2.0 * off ** 2).sum()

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

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v7_top_k_calls": self.v7_top_k_calls,
            "v7_top_k_changes": self.v7_top_k_changes,
            "v7_hot_early_steps": self.v7_hot_early_steps,
            "v7_tou_storage_steps": self.v7_tou_storage_steps,
            "v7_neural_guard_choices": self.v7_neural_guard_choices,
            "v7_gradual_drain_steps": self.v7_gradual_drain_steps,
        }


class V7_M1_NeuralDrift(V7BasePolicy):
    name = "V7_M1_NeuralDrift"
    use_neural_drift = True


class V7_M2_BayesTargets(V7BasePolicy):
    name = "V7_M2_BayesTargets"
    use_bayes_targets = True
    sigma_floor = 0.005


class V7_M3_BellmanHorizon(V7BasePolicy):
    name = "V7_M3_BellmanHorizon"
    use_bellman_horizon = True
    kappa_morning = 5.0
    kappa_steady = 3.5
    horizon_decay_steps = 6


class V7_M4_CapPrestart(V7BasePolicy):
    name = "V7_M4_CapPrestart"
    use_cap_prestart = True
    use_hot_cap_prestart = True


class V7_M5_NeuralTop4(V7BasePolicy):
    name = "V7_M5_NeuralTop4"
    use_neural_top_k = True
    top_k_count = 4


class V7_M6_ComboPhysics(V7BasePolicy):
    name = "V7_M6_ComboPhysics"
    use_neural_drift = True
    use_bayes_targets = True
    sigma_floor = 0.005
    use_bellman_horizon = True
    kappa_morning = 5.0
    kappa_steady = 3.5
    horizon_decay_steps = 6
    use_cap_prestart = True
    use_hot_cap_prestart = True
    use_high_p_tier = True


class V7_M7_ComboPlusTop4(V7_M6_ComboPhysics):
    name = "V7_M7_ComboPlusTop4"
    use_neural_top_k = True
    top_k_count = 4


# --- Stage 2 Candidates (first-principles physics + thermal-mass TOU storage + unlocked neural guard) ---


class V7_S2_TOU_Bellman_085(V7BasePolicy):
    name = "V7_S2_TOU_Bellman_085"
    use_tou_storage = True
    tou_eta = 0.85
    tou_t_floor = 294.5
    tou_max_step_drop = 0.25
    tou_prestart_hour = 5.0


class V7_S2_TOU_Bellman_093(V7BasePolicy):
    name = "V7_S2_TOU_Bellman_093"
    use_tou_storage = True
    tou_eta = 0.93
    tou_t_floor = 294.3
    tou_max_step_drop = 0.35
    tou_prestart_hour = 4.5


class V7_S2_Prestart_CoolGate(V7BasePolicy):
    name = "V7_S2_Prestart_CoolGate"
    use_prestart_cool_gate = True
    prestart_cool_tick = 52
    prestart_cool_hot_k = 3.0


class V7_S2_ColdPrestart_A(V7BasePolicy):
    name = "V7_S2_ColdPrestart_A"
    use_smart_cold_prestart = True
    smart_cold_delta_k = 30.0
    smart_cold_min_def_k = 3.5
    smart_cold_max_hours = 4.0
    smart_cold_tank_k = 350.0


class V7_S2_ColdPrestart_B(V7BasePolicy):
    name = "V7_S2_ColdPrestart_B"
    use_smart_cold_prestart = True
    smart_cold_delta_k = 30.0
    smart_cold_min_def_k = 3.5
    smart_cold_max_hours = 5.5
    smart_cold_tank_k = 350.0


class V7_S2_NeuralGuard(V7BasePolicy):
    name = "V7_S2_NeuralGuard"
    ENABLE_HEAT_GUARD = False
    use_unlocked_neural_guard = True


class V7_S2_TankDrain_TopK(V7BasePolicy):
    name = "V7_S2_TankDrain_TopK"
    use_gradual_tank_drain = True
    tank_drain_hours = 2.0
    use_simrh_topk = True
    top_k_count = 4


class V7_S2_Combo_V7(V7BasePolicy):
    name = "V7_S2_Combo_V7"
    ENABLE_HEAT_GUARD = False
    use_tou_storage = True
    tou_eta = 0.85
    tou_t_floor = 294.5
    tou_max_step_drop = 0.25
    tou_prestart_hour = 5.0
    use_prestart_cool_gate = True
    prestart_cool_tick = 52
    prestart_cool_hot_k = 3.0
    use_smart_cold_prestart = True
    smart_cold_delta_k = 30.0
    smart_cold_min_def_k = 3.5
    smart_cold_max_hours = 4.0
    smart_cold_tank_k = 350.0
    use_unlocked_neural_guard = True
    use_gradual_tank_drain = True
    tank_drain_hours = 2.0
    use_simrh_topk = True
    top_k_count = 4


# --- Stage 3 Candidates (Refined Peak CoolGate + Bellman TOU v2 + All-Day NeuralGuard + AHU-Starved Arctic) ---


class V7_S3_NeuralGuard_AllDay(V7BasePolicy):
    name = "V7_S3_NeuralGuard_AllDay"
    ENABLE_HEAT_GUARD = False
    COOL_GUARD_FIRST_HOURS = 13.0
    use_unlocked_neural_guard = True
    neural_guard_all_day = True


class V7_S3_CoolGate_Peak(V7BasePolicy):
    name = "V7_S3_CoolGate_Peak"
    use_peak_cool_gate = True
    peak_cool_thresh_k = 306.5
    peak_cool_mild_tick = 60


class V7_S3_TOU_Bellman_100(V7BasePolicy):
    name = "V7_S3_TOU_Bellman_100"
    use_tou_storage = True
    tou_v2 = True
    tou_eta = 1.00
    tou_fan_credit = 0.025
    tou_tfut_min = 297.0
    tou_t_floor = 294.3
    tou_max_step_drop = 0.35
    tou_prestart_hour = 5.0
    tou_desert_early = False


class V7_S3_TOU_Bellman_108(V7BasePolicy):
    name = "V7_S3_TOU_Bellman_108"
    use_tou_storage = True
    tou_v2 = True
    tou_eta = 1.08
    tou_fan_credit = 0.025
    tou_tfut_min = 297.0
    tou_t_floor = 294.2
    tou_max_step_drop = 0.45
    tou_prestart_hour = 5.0
    tou_desert_early = True


class V7_S3_ColdStarved_G40(V7BasePolicy):
    name = "V7_S3_ColdStarved_G40"
    use_ahu_starved_cold = True
    smart_cold_delta_k = 30.0
    ahu_starved_group_frac = 0.40
    ahu_starved_highp_thresh = 0.18
    ahu_starved_latedef_thresh = 0.30


class V7_S3_ColdStarved_G50(V7BasePolicy):
    name = "V7_S3_ColdStarved_G50"
    use_ahu_starved_cold = True
    smart_cold_delta_k = 30.0
    ahu_starved_group_frac = 0.50
    ahu_starved_highp_thresh = 0.22
    ahu_starved_latedef_thresh = 0.40


class V7_S3_Combo_Core(V7BasePolicy):
    name = "V7_S3_Combo_Core"
    ENABLE_HEAT_GUARD = False
    use_unlocked_neural_guard = True
    use_peak_cool_gate = True
    peak_cool_thresh_k = 306.5
    peak_cool_mild_tick = 60
    use_tou_storage = True
    tou_v2 = True
    tou_eta = 1.00
    tou_fan_credit = 0.025
    tou_tfut_min = 297.0
    tou_t_floor = 294.3
    tou_max_step_drop = 0.35
    tou_prestart_hour = 5.0
    tou_desert_early = False


class V7_S3_Combo_Full(V7BasePolicy):
    name = "V7_S3_Combo_Full"
    ENABLE_HEAT_GUARD = False
    COOL_GUARD_FIRST_HOURS = 13.0
    use_unlocked_neural_guard = True
    neural_guard_all_day = True
    use_peak_cool_gate = True
    peak_cool_thresh_k = 306.5
    peak_cool_mild_tick = 60
    use_tou_storage = True
    tou_v2 = True
    tou_eta = 1.08
    tou_fan_credit = 0.025
    tou_tfut_min = 297.0
    tou_t_floor = 294.2
    tou_max_step_drop = 0.45
    tou_prestart_hour = 5.0
    tou_desert_early = True
    use_ahu_starved_cold = True
    smart_cold_delta_k = 30.0
    ahu_starved_group_frac = 0.50
    ahu_starved_highp_thresh = 0.22
    ahu_starved_latedef_thresh = 0.40


class V7_S4_Combo_T52_G50(V7_S3_Combo_Full):
    name = "V7_S4_Combo_T52_G50"
    peak_cool_mild_tick = 52


class V7_S4_Combo_T52_G65(V7_S3_Combo_Full):
    name = "V7_S4_Combo_T52_G65"
    peak_cool_mild_tick = 52
    ahu_starved_group_frac = 0.65
    ahu_starved_highp_thresh = 0.16
    ahu_starved_latedef_thresh = 0.25


VARIANTS = {
    cls.name: cls
    for cls in (
        V7BasePolicy,
        V7_M1_NeuralDrift,
        V7_M2_BayesTargets,
        V7_M3_BellmanHorizon,
        V7_M4_CapPrestart,
        V7_M5_NeuralTop4,
        V7_M6_ComboPhysics,
        V7_M7_ComboPlusTop4,
        V7_S2_TOU_Bellman_085,
        V7_S2_TOU_Bellman_093,
        V7_S2_Prestart_CoolGate,
        V7_S2_ColdPrestart_A,
        V7_S2_ColdPrestart_B,
        V7_S2_NeuralGuard,
        V7_S2_TankDrain_TopK,
        V7_S2_Combo_V7,
        V7_S3_NeuralGuard_AllDay,
        V7_S3_CoolGate_Peak,
        V7_S3_TOU_Bellman_100,
        V7_S3_TOU_Bellman_108,
        V7_S3_ColdStarved_G40,
        V7_S3_ColdStarved_G50,
        V7_S3_Combo_Core,
        V7_S3_Combo_Full,
        V7_S4_Combo_T52_G50,
        V7_S4_Combo_T52_G65,
    )
}
