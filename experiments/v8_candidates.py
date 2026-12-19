"""Modular V8 Stage 3 candidate policies built on ThermalStorageNeuralMpcPolicy (V7).

Stage 3 physical & control breakthroughs:
- H1 (Reward-Consistent Multi-Zone Duty-Cycling):
  Opens dampers at P=200 Pa during 2-3 step CHARGE so high-loss perimeter zones actually charge
  alongside free-cooled core zones, breaks the 1-outlier-zone coast veto via true reward pricing
  (`cost_off_w <= 0.38 * P_ref`, `max_dev <= 0.28 K`), and audits realized (energy + comfort) cycle savings.
- H2 (Two-Way Power-Aware Neural MPC Refinement):
  Converts V7's one-way neural safety ratchet (`_refine_arx_choice`) into a symmetric two-way
  energy+comfort optimizer over the 0.0025 K-MAE 3-member neural ensemble (both preventing wasteful
  power spikes on tiny 0.03 K gaps AND relaxing over-conditioning when linear RLS drift is pessimistic).
- H3 (Reward-Calibrated Steady Boundary + Finer Low-Pressure Shedding + Afternoon Tank Drain):
  Calibrates triple-stacked steady-state margins, adds 0.75/0.42/0.22 static-pressure shedding tiers
  for outlier giant OOD zones, and fixes morning-biased EMA reheat blocking afternoon/Friday tank drain.
- H4 (Desert-Safe Bellman De-Fight + Unlocked Terminal Bellman EOD Shutoff 18:15-18:50):
  Preserves desert TOU while eliminating non-desert overcooling, economizer-reheat fighting, and late-EOD waste.
"""
from __future__ import annotations

import math
import numpy as np

from policies.energy_balanced_v7 import (
    FlowSlabMpcPolicy,
    ThermalStorageNeuralMpcPolicy,
    _deviation,
    _expected_regret_k,
    heating_target_increment,
)


class V8Stage3Policy(ThermalStorageNeuralMpcPolicy):
    """Configurable Stage 3 V8 controller."""

    name = "energy_balanced_v8_s3"

    # Module toggles (all False => bit-exact V7)
    ENABLE_H1_REWARD_DUTY_CYCLE = False
    ENABLE_H2_BIDIR_NEURAL_MPC = False
    ENABLE_H3_CALIB_MARGIN_PRESS = False
    ENABLE_H4_DEFIGHT_EOD = False
    ENABLE_OCC_AUTODECODE = False

    # H1 parameters
    H1_MAX_PRESSURE_PA = 215.0
    H1_HEAT_UTIL_MAX = 0.46
    H1_HEAT_VENT_SHARE_MIN = 0.45
    H1_COOL_UTIL_MAX = 0.40
    H1_SNAP_BUF_K = 0.14
    H1_BOOST_BASE_K = 0.35
    H1_BOOST_MAX_K = 1.35
    H1_CORE_TRIGGER_K = 295.70
    H1_CORE_TARGET_K = 295.25
    H1_COAST_KAPPA = 1.35
    H1_COAST_MAX_DEV_K = 0.25
    H1_COAST_MAX_RATIO = 0.38
    H1_MAX_CHARGE_STEPS = 5
    H1_COOLDOWN_STEPS = 48
    H1_MIN_CYCLE_SAVING = 0.06

    # H2 parameters
    H2_RELAX_PASSES = 2
    H2_MIN_OVER_K = 0.025
    H2_MAX_RELAX_K = 0.45
    H2_MIN_OBJ_GAIN_W = 12.0

    # H3 parameters
    H3_STEADY_BASE_MARGIN_K = 0.004
    H3_STEADY_ERR_GAIN = 0.28
    H3_STEADY_KAPPA = 2.4

    # H4 EOD parameters
    H4_EOD_MAX_REM_STEPS = 8
    H4_EOD_KAPPA = 1.25
    H4_EOD_MAX_COMF_RATIO = 0.55

    def reset(self):
        super().reset()
        self._dc_state = np.zeros(self.num_ahus, dtype=int)
        self._dc_charge_steps = np.zeros(self.num_ahus, dtype=int)
        self._dc_coast_steps = np.zeros(self.num_ahus, dtype=int)
        self._dc_cooldown = np.zeros(self.num_ahus, dtype=int)
        self._dc_ref_power = np.zeros(self.num_ahus, dtype=float)
        self._dc_cycle_loss = np.zeros(self.num_ahus, dtype=float)
        self._dc_cycle_len = np.zeros(self.num_ahus, dtype=int)
        self._dc_kind = [""] * self.num_ahus

        self._occ_norm_c = 0.0
        self._cur_dow = 0
        self._cur_free_drift = None
        self._in_steady_calm = False

        # Diagnostics
        self.v8_dc_charge_steps = 0
        self.v8_dc_coast_steps = 0
        self.v8_dc_cycles_ok = 0
        self.v8_dc_cycles_cooled = 0
        self.v8_h2_relax_choices = 0
        self.v8_h2_veto_spikes = 0
        self.v8_eod_off_ahu_steps = 0
        self.v8_defight_pruned = 0
        self.v8_passive_cool_steps = 0
        self.v8_friday_drain_steps = 0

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
        self._dc_cooldown = np.maximum(self._dc_cooldown - 1, 0)
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        sine = self.field_index.get("dow_sin_000")
        cosine = self.field_index.get("dow_cos_000")
        if sine is not None and cosine is not None and np.isfinite(obs_arr[[sine, cosine]]).all():
            self._cur_dow = int(round((math.atan2(obs_arr[sine], obs_arr[cosine]) % (2.0 * math.pi)) * 7.0 / (2.0 * math.pi))) % 7
        if self.ENABLE_OCC_AUTODECODE and self.occupancy_index is not None:
            dec = self._decode_occupants(float(obs_arr[self.occupancy_index]))
            if dec != float(obs_arr[self.occupancy_index]):
                obs_arr = obs_arr.copy()
                obs_arr[self.occupancy_index] = dec
        return super().get_action(obs_arr)

    def _effective_kappa(self, t_grp: np.ndarray) -> float:
        if (
            self.ENABLE_H3_CALIB_MARGIN_PRESS
            and self._in_steady_calm
            and np.all((t_grp >= self.comfort_band[0] - 0.25) & (t_grp <= self.comfort_band[1] + 0.25))
        ):
            return self.H3_STEADY_KAPPA
        return self.phys_kappa

    def _band(self, obs, t):
        before_steady = self.steady_margin_steps
        low, high, mode = super()._band(obs, t)
        self._in_steady_calm = bool(self.steady_margin_steps > before_steady and mode and not self._standby_all_off)

        # H3: Calibrate triple-stacked steady-state boundary margin once neural observer is accurate
        if (
            self.ENABLE_H3_CALIB_MARGIN_PRESS
            and self._in_steady_calm
            and self.step_count >= 18
            and float(np.min(low)) > self.parameters["standby_minimum"] + 1.0
        ):
            err = np.minimum(
                self.model_error,
                0.5 * self.model_error + 0.5 * (self.prefit_err + 1.5 * self.prefit_std),
            )
            margin = np.clip(
                self.H3_STEADY_BASE_MARGIN_K + self.H3_STEADY_ERR_GAIN * np.clip(err, 0.0, 0.5),
                self.H3_STEADY_BASE_MARGIN_K,
                0.18,
            )
            lo_m, hi_m = self._ordered_band(self.comfort_band[0] + margin, self.comfort_band[1] - margin)
            recovery = max(1.0, float(self.parameters["recovery_steps"]))
            low = np.minimum(lo_m, t + np.maximum(lo_m - t, 0.0) / recovery)
            high = np.maximum(hi_m, t - np.maximum(t - hi_m, 0.0) / recovery)
            self._base_band_low, self._base_band_high = low.copy(), high.copy()

        # H4: Smooth last-45-min steady margin taper (18:10-18:50)
        if (
            self.ENABLE_H4_DEFIGHT_EOD
            and mode
            and not self._standby_all_off
            and float(np.min(low)) > self.parameters["standby_minimum"] + 1.0
        ):
            rem_end_h = self.step_meta["rem_to_end_h"]
            if self.END_SHUTOFF_TOLERANCE_H < rem_end_h <= 0.75:
                frac = np.clip((rem_end_h - self.END_SHUTOFF_TOLERANCE_H) / 0.67, 0.0, 1.0)
                cur_m_lo = np.maximum(low - self.comfort_band[0], 0.0)
                cur_m_hi = np.maximum(self.comfort_band[1] - high, 0.0)
                low, high = self._ordered_band(
                    self.comfort_band[0] + frac * cur_m_lo,
                    self.comfort_band[1] - frac * cur_m_hi,
                )
                self._base_band_low, self._base_band_high = low.copy(), high.copy()

        return low, high, mode

    def _water_target(self):
        """H3: Improve afternoon & Friday pre-weekend hot-water tank drain without starving coils."""
        if not self.ENABLE_H3_CALIB_MARGIN_PRESS:
            return super()._water_target()
        if self.eb_active_reheat_w <= 10.0 or not self._active_q:
            return super()._water_target()

        rem_h_day = (self.end_hour - self._cur_hour) % 24.0 if self.plan_mode else 13.0
        is_friday = self._cur_dow == 4
        drain_win = 5.5 if is_friday else self.DRAIN_WINDOW_HOURS
        if self.plan_mode and rem_h_day <= drain_win:
            tot_q = float(self.eb_active_reheat_w)
            # Do not let cold-morning EMA peak overestimate milder afternoon reheat load!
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
            ratio_req = 0.78 if is_friday else 0.85
            if obs_tw > drain_floor + 0.8 and e_avail_j >= ratio_req * e_rem_j:
                self.eb_active_boiler_steps += 1
                self._ema_reheat_w = tot_q if self._ema_reheat_w <= 1.0 else 0.85 * self._ema_reheat_w + 0.15 * tot_q
                self.tank_drain_steps += 1
                self.v8_friday_drain_steps += 1
                self.held_water_target = 310.0
                return 310.0
        return super()._water_target()

    def _cooling_storage_v(self, group, t, d, gain, outside, has_heat, low):
        if not self.ENABLE_H4_DEFIGHT_EOD:
            return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if has_heat or self.forecast is None or not np.isfinite(outside):
            return None
        t_peak = self._peak_outside_est(float(outside))
        if t_peak >= self.PEAK_COOL_THRESH_K:
            return super()._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        return None

    def _passive_cooling_v(self, group, t, d, gain, outside, has_heat, has_cool, low):
        if not self.ENABLE_H4_DEFIGHT_EOD or has_heat or not has_cool or not self.plan_mode:
            return None
        if not np.isfinite(outside) or float(outside) < 295.0:
            return None
        if float(np.min(low[group])) <= self.parameters["standby_minimum"] + 1.0:
            return None
        rem_h = self.step_meta["rem_to_end_h"]
        if rem_h <= 1.25:
            return None
        eta = 0.85 * min(1.0, (rem_h - 1.0) / 3.0)
        if eta <= 0.10:
            return None
        h_fut = min(17, int(self._cur_hour) + 2)
        c_now = self._elec_weight_at(int(self._cur_hour))
        c_fut = self._elec_weight_at(h_fut)
        return (eta * (c_fut / max(c_now, 1e-12)) / 3.5) * (1000.0 / gain)

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        if not (self.ENABLE_H3_CALIB_MARGIN_PRESS or self.ENABLE_H4_DEFIGHT_EOD):
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)

        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)
        inside = np.average(t, weights=self.zone_area[group])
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
        passive_v = (
            self._passive_cooling_v(group, t, d, gain, outside, has_heat, has_cool, low)
            if storage_v is None
            else None
        )

        def _needed(sa):
            cf = (
                np.where(hi_gen - sa > 0.10, cooling / (self.AIR_CAPACITY * np.maximum(hi_gen - sa, 0.10)), 0.0)
                if has_cool
                else None
            )
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
                hf = np.minimum(heat_flow, wh / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)))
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

        if self.ENABLE_H3_CALIB_MARGIN_PRESS:
            mid = np.flatnonzero(full0 > 320.0)
            small = np.flatnonzero(full0 > 215.0)
            shed = np.flatnonzero(full0 > 420.0)
            hi_mid = np.flatnonzero(full0 > 260.0)
            lo_mid = np.flatnonzero(full0 > 300.0)
            deep_shed = np.flatnonzero(full0 > 600.0)
            idx = np.r_[np.arange(len(sp)), mid, small, shed, hi_mid, lo_mid, deep_shed]
            mode = np.r_[
                np.zeros(len(sp), dtype=int),
                np.ones(len(mid), dtype=int),
                np.full(len(small), 2),
                np.full(len(shed), 3),
                np.full(len(hi_mid), 4),
                np.full(len(lo_mid), 5),
                np.full(len(deep_shed), 6),
            ]
        else:
            mid = np.flatnonzero(full0 > 350.0)
            small = np.flatnonzero(full0 > 250.0)
            shed = np.flatnonzero(full0 > 450.0)
            idx = np.r_[np.arange(len(sp)), mid, small, shed]
            mode = np.r_[
                np.zeros(len(sp), dtype=int),
                np.ones(len(mid), dtype=int),
                np.full(len(small), 2),
                np.full(len(shed), 3),
            ]

        def _p_mode(m_arr, f_arr):
            p_out = np.where(
                m_arr == 1,
                np.maximum(200.0, 0.55 * f_arr),
                np.where(m_arr == 2, 200.0, np.where(m_arr == 3, np.maximum(200.0, 0.30 * f_arr), f_arr)),
            )
            if self.ENABLE_H3_CALIB_MARGIN_PRESS:
                p_out = np.where(
                    m_arr == 4,
                    np.maximum(200.0, 0.75 * f_arr),
                    np.where(
                        m_arr == 5,
                        np.maximum(200.0, 0.42 * f_arr),
                        np.where(m_arr == 6, np.maximum(200.0, 0.20 * f_arr), p_out),
                    ),
                )
            return p_out

        sp, rec, needed, full = sp[idx], rec[idx], needed0[idx], full0[idx]
        p = _p_mode(mode, full)
        available = cap * np.sqrt(p[:, None] / self.DESIGN_PRESSURE)
        damp = np.clip(needed / available, self.MIN_DAMPER, 1.0)
        flow = available * damp
        ret = np.dot(flow, t) / np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec * ret + (1.0 - rec) * outside
        sa = np.minimum(mixed, sp)[:, None]
        needed = _needed(sa)
        full = np.clip(self.DESIGN_PRESSURE * np.max(needed / cap, axis=1) ** 2, 200.0, 2000.0)
        p = _p_mode(mode, full)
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
            sp, rec, mixed, sa, p, damp, g, kv = (
                v[idx_t] for v in (sp, rec, mixed, sa, p, damp, g, kv)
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

        credit_on = None
        if storage_v is not None:
            self.v7_tou_storage_steps += 1
            t_fl = self.TOU_T_FLOOR
            cool_stored_k = np.maximum(np.maximum(t + d, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = (cool_stored_k * storage_v).sum(axis=1)
        elif passive_v is not None:
            self.v8_passive_cool_steps += 1
            t_fl = 294.6
            t_cap = np.minimum(t + d, hi)
            cool_stored_k = np.maximum(np.maximum(t_cap, t_fl) - np.maximum(predicted, t_fl), 0.0)
            credit_on = (cool_stored_k * passive_v).sum(axis=1)

        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0
        )
        if occupied_band:
            c_lo = self.comfort_band[0] + np.maximum(low[group] - self._base_band_low[group], 0.0)
            c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - high[group], 0.0)
            base_sigma = (0.008 if self.ENABLE_H3_CALIB_MARGIN_PRESS else 0.015) + 0.5 * self.prefit_err[group]
            scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.008, 0.25)
            scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], 0.008, 0.25)
            kappa = self._effective_kappa(t)
            shadow = kappa * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))
            obj = power + shadow * _expected_regret_k(predicted, c_lo, c_hi, scale).sum(axis=1)
            if credit_on is not None:
                obj = obj - credit_on
            off_objective = float(
                shadow * _expected_regret_k(t + self.off_prediction[group, 0], c_lo, c_hi, scale_off).sum()
            )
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

        if self.ENABLE_H4_DEFIGHT_EOD and np.isfinite(outside) and outside < inside - 1.5:
            mixed_070 = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * outside
            if mixed_070 <= float(np.min(hi)) - 2.2:
                fighting = ((rec < self.MAX_RECIRCULATION - 0.005) | (chiller > 25.0)) & (q_sum > 100.0)
                if np.any(fighting) and not np.all(fighting):
                    self.v8_defight_pruned += 1
                    extra_cold_w = flow_sum * self.AIR_CAPACITY * np.maximum(mixed_070 - sa[:, 0], 0.0)
                    obj = np.where(fighting, obj + 0.85 * gr * extra_cold_w, obj)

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
        """H2: Symmetric two-way power-aware neural refinement over 0.0025 K-MAE ensemble."""
        if not self.ENABLE_H2_BIDIR_NEURAL_MPC:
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

        t_grp = temperature[group]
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

        c_lo = self.comfort_band[0] + np.maximum(low[group] - self._base_band_low[group], 0.0)
        c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group] - high[group], 0.0)
        base_sigma = (0.008 if self.ENABLE_H3_CALIB_MARGIN_PRESS else 0.015) + 0.5 * self.prefit_err[group]
        scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.008, 0.25)
        kappa = self._effective_kappa(t_grp)
        shadow = kappa * (0.12 / max(self.n_zones * self._electric_weight(), 1e-12))

        cur_obj, cur_pred, cur_pwr = self._neural_choice_obj(
            group, t_grp, choice, outside, water, c_lo, c_hi, scale, shadow
        )
        if not np.all(np.isfinite(cur_pred)):
            return choice

        # 1) Run standard V7 tightening candidate first, but ONLY accept in calm steady state if neural objective improves!
        tight = super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )
        if tight is not choice:
            # Always keep urgent deep-violation tightening (> 0.35 K excursion)
            max_excur = float(np.max(_deviation(cur_pred, float(self.comfort_band[0]), float(self.comfort_band[1]))))
            if max_excur >= 0.35:
                return tight
            t_obj, t_pred, _ = self._neural_choice_obj(
                group, t_grp, tight, outside, water, c_lo, c_hi, scale, shadow
            )
            if np.all(np.isfinite(t_pred)) and t_obj <= cur_obj + 5.0:
                return tight
            # Veto wasteful static-pressure / reheat spike that cost more Watts than neural comfort gained!
            self.v8_h2_veto_spikes += 1

        # 2) Relaxation pass: when linear RLS was pessimistic and neural model shows excess thermal cushion!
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

        # Preserve intentional morning TOU precooling
        if not heating:
            gain_g = np.maximum(self.theta[group, 5], 1e-6)
            if self._cooling_storage_v(group, t_grp, free[group], gain_g, outside, False, low) is not None:
                return choice

        lo_c, hi_c = float(self.comfort_band[0]), float(self.comfort_band[1])
        if heating:
            excess = cur_pred - (lo_c + 0.012)
            active_z = (np.asarray(choice["reheat"]) > 20.0) | (float(choice["pressure"]) > 205.0)
        else:
            excess = (hi_c - 0.012) - cur_pred
            active_z = np.ones(group.size, dtype=bool)

        over = neural_ok & active_z & (excess > self.H2_MIN_OVER_K)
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
        for _ in range(self.H2_RELAX_PASSES):
            inc = heating_target_increment(np.maximum(excess, 0.0), self.theta[group, 5], storage_resp, best_c["conductance"])
            new_relax = np.where(over, np.clip(cum_relax + 0.75 * inc, 0.0, self.H2_MAX_RELAX_K), 0.0)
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
            # Hard comfort safety guard on relaxation
            if np.any(c_pred < lo_c - 0.08) or np.any(c_pred > hi_c + 0.08):
                break
            if c_obj < best_obj - self.H2_MIN_OBJ_GAIN_W:
                best_c, best_obj = cand, c_obj
                excess = (c_pred - (lo_c + 0.012)) if heating else ((hi_c - 0.012) - c_pred)
                over = neural_ok & (excess > self.H2_MIN_OVER_K)
                if not cand["run"] or not np.any(over):
                    break
            else:
                break

        if best_c is not choice:
            self.v8_h2_relax_choices += 1
        return best_c

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        self._cur_free_drift = free
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def _build_h1_heat_charge(self, group, t_grp, d_grp, cap_grp, outside, water, lo_c, hi_c, taper, snap_buf):
        """P=200 Pa charge opening dampers on slow perimeter zones AND warm core zones simultaneously."""
        pressure = 200.0
        recirc = self.MAX_RECIRCULATION
        sp = 305.0
        avail = cap_grp * math.sqrt(pressure / self.DESIGN_PRESSURE)
        gain = np.maximum(self.theta[group, 5], 1e-6)
        off1 = self.off_prediction[group, 0]

        req_above_lo = snap_buf + np.maximum(-off1, 0.05) + self.H1_BOOST_BASE_K * taper
        boost = np.clip(req_above_lo, snap_buf + 0.25, self.H1_BOOST_MAX_K)
        lo_chg = np.minimum(hi_c - 0.70, lo_c + boost)
        max_core_off1 = float(np.max(np.maximum(off1, 0.04)))
        hi_core = max(lo_c + 1.15, min(hi_c - snap_buf - max_core_off1 - 0.30, self.H1_CORE_TARGET_K))

        damp = np.full(group.size, self.MIN_DAMPER, dtype=float)
        g_min = avail * self.MIN_DAMPER * self.AIR_CAPACITY
        ret = float(np.average(t_grp, weights=g_min))
        sa = min(sp, recirc * ret + (1.0 - recirc) * outside)

        for _ in range(2):
            # 1) Free-cool ALL warm core zones (> H1_CORE_TRIGGER_K) regardless of off1 sign!
            warm_core = (t_grp + d_grp) > self.H1_CORE_TRIGGER_K
            if np.any(warm_core) and sa < hi_core - 0.8:
                cool_w = np.maximum(t_grp + d_grp - hi_core, 0.0) * 1000.0 / gain
                flow_core = (cool_w / 2.0) / (self.AIR_CAPACITY * np.maximum(hi_core - sa, 1.0))
                damp = np.where(warm_core, np.clip(flow_core / avail, self.MIN_DAMPER, 0.90), damp)

            # 2) Size dampers at P=200 Pa (up to 0.90, zero pressure boost!) on ANY perimeter zone
            #    that needs more flow than d=0.10 to reach lo_chg within ~2.2 steps!
            need_h = ~warm_core & (t_grp < lo_chg - 0.05)
            if np.any(need_h):
                step_goal = t_grp + np.maximum(lo_chg - t_grp, 0.0) / 2.2
                q_net_goal = np.maximum(step_goal - t_grp - d_grp, 0.0) * 1000.0 / gain
                flow_h = q_net_goal / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - step_goal, 1.5))
                damp = np.where(need_h, np.clip(flow_h / avail, self.MIN_DAMPER, 0.90), damp)

            g = avail * damp * self.AIR_CAPACITY
            ret = float(np.average(t_grp, weights=g))
            sa = min(sp, recirc * ret + (1.0 - recirc) * outside)

        kv = self.WATER_VALVE_CAPACITY * max(water - sa, 0.5)
        q_lim = np.minimum(g * max(self.MAX_DISCHARGE_K - sa, 0.0), math.sqrt(15.0) * kv)
        heat_chg = (lo_chg - t_grp - d_grp) * 1000.0 / gain
        q = np.clip(heat_chg + g * (lo_chg - sa), 0.0, q_lim)
        q = np.where((t_grp + d_grp) > self.H1_CORE_TRIGGER_K, 0.0, q)

        return dict(
            run=1,
            setpoint=sp,
            recirc=recirc,
            pressure=pressure,
            damper=damp,
            conductance=g,
            supply=np.full(group.size, sa, dtype=float),
            reheat=q,
        )

    def _build_h1_cool_charge(self, group, t_grp, d_grp, cap_grp, outside, lo_c, hi_c, taper, snap_buf):
        pressure = 200.0
        recirc = 0.0 if (np.isfinite(outside) and outside < float(np.min(t_grp)) - 1.0) else self.MAX_RECIRCULATION
        sp = 285.0
        avail = cap_grp * math.sqrt(pressure / self.DESIGN_PRESSURE)
        gain = np.maximum(self.theta[group, 5], 1e-6)
        off1 = self.off_prediction[group, 0]

        req_below_hi = snap_buf + np.maximum(off1, 0.05) + self.H1_BOOST_BASE_K * taper
        drop = np.clip(req_below_hi, snap_buf + 0.25, self.H1_BOOST_MAX_K)
        hi_chg = np.maximum(lo_c + 0.75, hi_c - drop)

        damp = np.full(group.size, self.MIN_DAMPER, dtype=float)
        g = avail * damp * self.AIR_CAPACITY
        ret = float(np.average(t_grp, weights=g))
        sa = min(sp, recirc * ret + (1.0 - recirc) * outside)

        step_goal = t_grp - np.maximum(t_grp - hi_chg, 0.0) / 2.0
        cooling_chg = np.maximum(t_grp + d_grp - step_goal, 0.0) * 1000.0 / gain
        flow_c = cooling_chg / (self.AIR_CAPACITY * np.maximum(step_goal - sa, 1.0))
        damp = np.clip(flow_c / avail, self.MIN_DAMPER, 0.75)
        g = avail * damp * self.AIR_CAPACITY
        ret = float(np.average(t_grp, weights=g))
        sa = min(sp, recirc * ret + (1.0 - recirc) * outside)

        return dict(
            run=1,
            setpoint=sp,
            recirc=recirc,
            pressure=pressure,
            damper=damp,
            conductance=g,
            supply=np.full(group.size, sa, dtype=float),
            reheat=np.zeros(group.size, dtype=float),
        )

    def _finish_h1_audit(self, ahu_i: int) -> None:
        if self._dc_cycle_len[ahu_i] >= 2 and self._dc_ref_power[ahu_i] > 50.0:
            avg_loss = self._dc_cycle_loss[ahu_i] / float(self._dc_cycle_len[ahu_i])
            if (
                self._dc_coast_steps[ahu_i] >= 2
                and avg_loss <= (1.0 - self.H1_MIN_CYCLE_SAVING) * self._dc_ref_power[ahu_i]
            ):
                self.v8_dc_cycles_ok += 1
            else:
                self.v8_dc_cycles_cooled += 1
                self._dc_cooldown[ahu_i] = self.H1_COOLDOWN_STEPS
        self._dc_state[ahu_i] = 0
        self._dc_charge_steps[ahu_i] = 0
        self._dc_coast_steps[ahu_i] = 0
        self._dc_cycle_loss[ahu_i] = 0.0
        self._dc_cycle_len[ahu_i] = 0

    def _pulse(self, group, t, low, cap, out, water, normal):
        if not (self.ENABLE_H1_REWARD_DUTY_CYCLE or self.ENABLE_H4_DEFIGHT_EOD):
            return normal

        ahu_i = int(self.zone_ahu[group[0]])
        occupied_active = (
            self.plan_mode
            and not self.is_arrival_step
            and self.step_count >= 12
            and self.off_x is not None
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.min(low[group])) > self.parameters["standby_minimum"] + 1.0
            and float(self.comfort_band[1] - self.comfort_band[0]) >= 2.2
        )
        if not occupied_active:
            self._dc_state[ahu_i] = 0
            self._dc_charge_steps[ahu_i] = 0
            self._dc_coast_steps[ahu_i] = 0
            return normal

        err_grp = self.prefit_err[group] + self.off_std[group]
        if not np.all(np.isfinite(err_grp)) or float(np.mean(err_grp)) > 0.065:
            self._dc_state[ahu_i] = 0
            return normal

        t_grp = t[group]
        d_grp = self._cur_free_drift[group] if self._cur_free_drift is not None else self.ref_drift[group]
        lo_c, hi_c = float(self.comfort_band[0]), float(self.comfort_band[1])
        off_cmd = self._off(group, out)
        rem_end_h = self.step_meta["rem_to_end_h"]
        rem_steps = max(1, int(round(rem_end_h * 12.0)))
        p_norm = self._energy_w(self._delivered(normal, t_grp, out), t_grp, out, water) if normal["run"] else 0.0

        base_sigma = 0.010 + 0.5 * self.prefit_err[group]
        scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.off_std[group], 0.010, 0.25)
        w_per_k_1step = 0.12 / max(self.n_zones * self._electric_weight(), 1e-12)

        # ---- H4: Terminal Bellman EOD Shutoff (18:15 - 18:50, rem_steps in 2..8) ----
        if self.ENABLE_H4_DEFIGHT_EOD and normal["run"] and 2 <= rem_steps <= self.H4_EOD_MAX_REM_STEPS and p_norm > 60.0:
            n_occ = rem_steps - 1
            if n_occ == 1:
                path_eod = (t_grp + self.off_prediction[group, 0])[None, :]
            else:
                path_eod = self._trajectory(group, t, out, True, [off_cmd] * n_occ)
            max_dev = float(np.max(_deviation(path_eod, lo_c, hi_c)))
            dev_cap = 0.75 if n_occ == 1 else (0.50 if n_occ == 2 else 0.35)
            if max_dev <= dev_cap:
                eod_comf_w = float(
                    self.H4_EOD_KAPPA * w_per_k_1step * _expected_regret_k(path_eod, lo_c, hi_c, scale_off[None, :]).sum()
                )
                if eod_comf_w <= self.H4_EOD_MAX_COMF_RATIO * (n_occ * p_norm):
                    self.v8_eod_off_ahu_steps += 1
                    return off_cmd

        if not self.ENABLE_H1_REWARD_DUTY_CYCLE:
            return normal

        # True reward-weighted 1-step OFF comfort expectation (breaks the 1-outlier-zone veto!)
        t_off1 = t_grp + self.off_prediction[group, 0]
        off1_max_dev = float(np.max(_deviation(t_off1, lo_c, hi_c)))
        off1_comf_w = float(self.H1_COAST_KAPPA * w_per_k_1step * _expected_regret_k(t_off1, lo_c, hi_c, scale_off).sum())
        ref_pwr = self._dc_ref_power[ahu_i] if self._dc_ref_power[ahu_i] > 50.0 else p_norm

        # ---- State 2: Active COAST (continue holding OFF while comfort cost << saved energy!) ----
        if self._dc_state[ahu_i] == 2:
            if off1_max_dev <= self.H1_COAST_MAX_DEV_K and off1_comf_w <= self.H1_COAST_MAX_RATIO * max(ref_pwr, 80.0):
                self._dc_coast_steps[ahu_i] += 1
                self._dc_cycle_len[ahu_i] += 1
                self._dc_cycle_loss[ahu_i] += off1_comf_w / self.H1_COAST_KAPPA
                self.v8_dc_coast_steps += 1
                return off_cmd
            self._finish_h1_audit(ahu_i)

        if self._dc_cooldown[ahu_i] > 0 or not normal["run"]:
            if not normal["run"]:
                self._dc_state[ahu_i] = 0
            return normal

        taper = min(1.0, max(0.30, (rem_steps - 1) / 10.0))
        snap_buf = max(0.05, self.H1_SNAP_BUF_K * taper)
        # Transition CHARGE -> COAST when majority of zones have buffer AND total OFF comfort cost <= 22% of ref_pwr!
        frac_buffered = float(np.mean((t_off1 >= lo_c + snap_buf) & (t_off1 <= hi_c - snap_buf)))
        ready_to_coast = bool(
            frac_buffered >= 0.75
            and off1_max_dev <= 0.14
            and off1_comf_w <= 0.22 * max(ref_pwr, 80.0)
        )

        if self._dc_state[ahu_i] == 1:
            if ready_to_coast:
                self._dc_state[ahu_i] = 2
                self._dc_coast_steps[ahu_i] = 1
                self._dc_cycle_len[ahu_i] += 1
                self._dc_cycle_loss[ahu_i] += off1_comf_w / self.H1_COAST_KAPPA
                self.v8_dc_coast_steps += 1
                return off_cmd
            if self._dc_charge_steps[ahu_i] >= self.H1_MAX_CHARGE_STEPS or normal["pressure"] > self.H1_MAX_PRESSURE_PA + 30.0:
                if off1_max_dev <= self.H1_COAST_MAX_DEV_K and off1_comf_w <= 0.30 * max(ref_pwr, 80.0):
                    self._dc_state[ahu_i] = 2
                    self._dc_coast_steps[ahu_i] = 1
                    self._dc_cycle_len[ahu_i] += 1
                    self._dc_cycle_loss[ahu_i] += off1_comf_w / self.H1_COAST_KAPPA
                    self.v8_dc_coast_steps += 1
                    return off_cmd
                self._finish_h1_audit(ahu_i)
                self._dc_cooldown[ahu_i] = self.H1_COOLDOWN_STEPS
                return normal

        if rem_steps <= 3 or normal["pressure"] > self.H1_MAX_PRESSURE_PA:
            if self._dc_state[ahu_i] == 1:
                self._finish_h1_audit(ahu_i)
            return normal

        if np.any(t_grp < lo_c - 0.05) or np.any(t_grp > hi_c + 0.05):
            if self._dc_state[ahu_i] == 1:
                self._finish_h1_audit(ahu_i)
            return normal

        if self._dc_state[ahu_i] == 0 and ready_to_coast:
            self._dc_ref_power[ahu_i] = p_norm
            self._dc_cycle_loss[ahu_i] = off1_comf_w / self.H1_COAST_KAPPA
            self._dc_cycle_len[ahu_i] = 1
            self._dc_coast_steps[ahu_i] = 1
            self._dc_state[ahu_i] = 2
            self.v8_dc_coast_steps += 1
            return off_cmd

        cap_grp = np.maximum(cap[group], 0.01)
        g_norm = normal["conductance"]
        g_sum = float(np.sum(g_norm))
        t_ret = float(np.dot(g_norm, t_grp) / max(g_sum, 1e-9))
        t_mix = normal["recirc"] * t_ret + (1.0 - normal["recirc"]) * out
        t_sa = min(t_mix, float(normal["setpoint"]))
        q_rh_sum = float(np.sum(normal["reheat"]))
        chiller_th = g_sum * max(t_mix - t_sa, 0.0)
        g_min_200 = 0.10 * cap_grp * math.sqrt(200.0 / self.DESIGN_PRESSURE) * self.AIR_CAPACITY

        kind = self._dc_kind[ahu_i] if self._dc_state[ahu_i] == 1 else None
        if kind is None:
            if q_rh_sum > 50.0 and chiller_th <= 25.0 and np.isfinite(out) and out < t_ret - 2.5:
                q_vent = (1.0 - normal["recirc"]) * g_sum * max(t_ret - out, 0.0)
                q_net = max(0.0, q_rh_sum - q_vent)
                max_q_net_200 = float(np.sum(g_min_200 * np.maximum(self.MAX_DISCHARGE_K - t_grp, 0.5)))
                util = q_net / max(max_q_net_200, 1.0)
                if util <= self.H1_HEAT_UTIL_MAX and q_vent >= self.H1_HEAT_VENT_SHARE_MIN * q_rh_sum:
                    kind = "heat"
            elif q_rh_sum <= 10.0 and p_norm > 80.0:
                q_cool_use = float(np.sum(g_norm * np.maximum(t_grp - t_sa, 0.0)))
                max_q_cool_200 = float(np.sum(g_min_200 * np.maximum(t_grp - 285.0, 0.5)))
                util_c = q_cool_use / max(max_q_cool_200, 1.0)
                mostly_mindamp = float(np.mean(np.asarray(normal["damper"]) <= 0.115)) >= 0.65
                if util_c <= self.H1_COOL_UTIL_MAX and (
                    float(normal["setpoint"]) >= 286.5 or chiller_th <= 25.0 or mostly_mindamp
                ):
                    kind = "cool"

        if kind is None:
            return normal

        if kind == "heat":
            chg = self._build_h1_heat_charge(group, t_grp, d_grp, cap_grp, out, water, lo_c, hi_c, taper, snap_buf)
        else:
            chg = self._build_h1_cool_charge(group, t_grp, d_grp, cap_grp, out, lo_c, hi_c, taper, snap_buf)
        chg = self._delivered(chg, t_grp, out)

        pred1 = self._next(group, t_grp, chg["conductance"], chg["supply"], chg["reheat"])
        lo_ok = np.all(pred1 >= np.minimum(lo_c + 0.005, t_grp))
        hi_ok = np.all(pred1 <= np.maximum(hi_c - 0.005, t_grp))
        if not (np.all(np.isfinite(pred1)) and lo_ok and hi_ok and np.all((pred1 >= lo_c - 0.03) & (pred1 <= hi_c + 0.03))):
            if self._dc_state[ahu_i] == 1:
                self._finish_h1_audit(ahu_i)
            self._dc_cooldown[ahu_i] = 18
            return normal

        p_chg = self._energy_w(chg, t_grp, out, water)
        chg_comf_w = float(w_per_k_1step * _expected_regret_k(pred1, lo_c, hi_c, scale_off).sum())
        if self._dc_state[ahu_i] == 0:
            self._dc_state[ahu_i] = 1
            self._dc_kind[ahu_i] = kind
            self._dc_ref_power[ahu_i] = p_norm
            self._dc_charge_steps[ahu_i] = 0
            self._dc_coast_steps[ahu_i] = 0
            self._dc_cycle_loss[ahu_i] = 0.0
            self._dc_cycle_len[ahu_i] = 0

        self._dc_charge_steps[ahu_i] += 1
        self._dc_cycle_len[ahu_i] += 1
        self._dc_cycle_loss[ahu_i] += p_chg + chg_comf_w
        self.v8_dc_charge_steps += 1
        return chg

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "v8_dc_charge_steps": self.v8_dc_charge_steps,
            "v8_dc_coast_steps": self.v8_dc_coast_steps,
            "v8_dc_cycles_ok": self.v8_dc_cycles_ok,
            "v8_dc_cycles_cooled": self.v8_dc_cycles_cooled,
            "v8_h2_relax_choices": self.v8_h2_relax_choices,
            "v8_h2_veto_spikes": self.v8_h2_veto_spikes,
            "v8_eod_off_ahu_steps": self.v8_eod_off_ahu_steps,
            "v8_defight_pruned": self.v8_defight_pruned,
            "v8_passive_cool_steps": self.v8_passive_cool_steps,
            "v8_friday_drain_steps": self.v8_friday_drain_steps,
        }


class V7_Baseline(V8Stage3Policy):
    name = "v7_baseline"


class V8_S3_H1_RewardDutyCycle(V8Stage3Policy):
    name = "v8_s3_h1_reward_dc"
    ENABLE_H1_REWARD_DUTY_CYCLE = True


class V8_S3_H2_BidirNeuralMpc(V8Stage3Policy):
    name = "v8_s3_h2_bidir_neural"
    ENABLE_H2_BIDIR_NEURAL_MPC = True


class V8_S3_H3_CalibMarginPress(V8Stage3Policy):
    name = "v8_s3_h3_calib_margin_press"
    ENABLE_H3_CALIB_MARGIN_PRESS = True


class V8_S3_H4_DeFightEODv3(V8Stage3Policy):
    name = "v8_s3_h4_defight_eod"
    ENABLE_H4_DEFIGHT_EOD = True


class V8_S3_Combo(V8Stage3Policy):
    name = "v8_s3_combo"
    ENABLE_H1_REWARD_DUTY_CYCLE = True
    ENABLE_H2_BIDIR_NEURAL_MPC = True
    ENABLE_H3_CALIB_MARGIN_PRESS = True
    ENABLE_H4_DEFIGHT_EOD = True
    ENABLE_OCC_AUTODECODE = True


CANDIDATES = {
    cls.__name__: cls
    for cls in (
        V7_Baseline,
        V8_S3_H1_RewardDutyCycle,
        V8_S3_H2_BidirNeuralMpc,
        V8_S3_H3_CalibMarginPress,
        V8_S3_H4_DeFightEODv3,
        V8_S3_Combo,
    )
}
