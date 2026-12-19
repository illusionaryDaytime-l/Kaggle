"""Phase-1 V9 (v2) Physics Ceiling & Breakthrough Lever Probe Policies.

Cleanly subclasses frozen `policies.energy_balanced_v7.ThermalStorageNeuralMpcPolicy`.
Fixes both v1 probe bugs and implements the EXACT first-law + implicit-solver lag
cycle-average waste minimizer for `(K_on, K_off)` AHU Pulse-and-Glide:

  Heating waste/step = (fan + gr * sum(g * (T_end - T_sa))) / (K_on + K_off)
                     + gr * sum(UA * 0.5 * (T_end - c_lo))
  Cooling waste/step = (fan + sum(g * max(T_mix - T_end, 0)) / 3.5) / (K_on + K_off)
                     + sum(UA * 0.5 * (c_hi - T_end)) / 3.5

Notice `sum(g * (T_end - T_sa))` and `sum(g * (T_mix - T_end))` AUTOMATICALLY capture
both the 30% outdoor ventilation loss AND the simulator's backward-Euler 0.7 * g * (T(t+1)-T(t))
recirculation-lag dissipation term discovered in `simulator_flexible_floor_plan.py:317,483`!

Variants:
  1. V7_Ref             : Frozen V7 baseline
  2. P1_OptPulse_1x     : Exact-waste `(1, K_off)` drift-proportional AHU Pulse-and-Glide
  3. P2_OptPulse_Multi  : Exact-waste `(K_on, K_off)` incl. `(2,1),(3,1)` multi-step pulses
  4. P3_Kappa1          : Exact marginal reward pricing (`phys_kappa = 1.0`, piecewise lin+quad)
  5. P4_Pulse_Kappa1    : `P2_OptPulse_Multi` + `phys_kappa = 1.0` + AHU-OFF outlier sacrifice
  6. P5_NightFlush_Soon : Pre-dawn free economizer night flush + wait-until-`05:00` prestart
  7. P6_Oracle_Occ_Hol  : Pure Occupancy + Holiday oracle (NO pulse; morning soft setback)
  8. P7_Oracle_All      : Full white-box ceiling (`P6` + `P4` + `NightFlush`)
"""
from __future__ import annotations

import math
import numpy as np

from policies.energy_balanced_v7 import (
    ThermalStorageNeuralMpcPolicy,
    _expected_regret_k,
)


def _exact_shortfall_k(pred: np.ndarray, lo: np.ndarray, hi: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Exact smooth piecewise-linear (<=5 K) + quadratic (>5 K) shortfall in Kelvin units."""
    lin = _expected_regret_k(pred, lo, hi, scale)
    dev = np.maximum(np.maximum(lo - pred, pred - hi), 0.0)
    excess = np.maximum(dev - 5.0, 0.0)
    return lin + (excess * excess) / 5.0


class _V9ProbeBase(ThermalStorageNeuralMpcPolicy):
    USE_PULSE: bool = False
    PULSE_CYCLES: tuple[tuple[int, int], ...] = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 6))
    PULSE_REBOUND: float = 1.22
    PULSE_PAD_K: float = 0.04
    PULSE_MIN_SAVE_FRAC: float = 0.03  # require >=3% predicted waste reduction over continuous ON

    USE_EXACT_KAPPA: bool = False
    EXACT_KAPPA: float = 1.0
    USE_OFF_SACRIFICE: bool = False
    OFF_SAC_MAX_DEV_K: float = 4.2

    USE_NIGHT_FLUSH: bool = False
    NIGHT_FLUSH_TARGET_K: float = 294.25
    NIGHT_FLUSH_MIN_DIFF_K: float = 1.2

    WAIT_FOR_SOON_PRESTART: bool = False
    USE_ORACLE_OCC: bool = False
    ORACLE_MORNING_SETBACK_K: float = 1.2  # morning empty rooms held at [292.8, 298.2] for fast snap
    USE_ORACLE_HOLIDAY: bool = False

    MAX_AHU_FLOW_M3S: float = 8.67

    def reset(self):
        super().reset()
        self._pulse_mode = np.zeros(self.num_ahus, dtype=int)      # 0=idle, +1=heat, -1=cool
        self._pulse_rem_on = np.zeros(self.num_ahus, dtype=int)    # remaining charge steps
        self._pulse_k_off = np.zeros(self.num_ahus, dtype=int)     # planned coast steps
        self._pulse_tgt = np.full(self.n_zones, np.nan, dtype=float)
        self._pulse_need_hot_water = False

        self._oracle_occ_raw: np.ndarray | None = None
        self._oracle_occ_weights: np.ndarray | None = None
        self._oracle_is_holiday: bool = False

        self._diag_occ_ahu_calls = 0
        self._diag_pulse_off = 0
        self._diag_pulse_on_heat = 0
        self._diag_pulse_on_cool = 0
        self._diag_pulse_cont = 0
        self._diag_kappa_off_sac = 0
        self._diag_kappa_obj_calls = 0
        self._diag_night_flush = 0
        self._diag_hol_skip = 0

    def set_oracle_step(self, occ_next: np.ndarray | None = None, is_holiday: bool = False) -> None:
        if occ_next is not None:
            arr = np.asarray(occ_next, dtype=float).reshape(-1)
            self._oracle_occ_raw = arr
            tot = float(np.sum(arr))
            self._oracle_occ_weights = (arr / tot) if tot > 1e-9 else np.zeros_like(arr)
        else:
            self._oracle_occ_raw = None
            self._oracle_occ_weights = None
        self._oracle_is_holiday = bool(is_holiday)

    def _zone_weights(self, group: np.ndarray) -> np.ndarray:
        if self.USE_ORACLE_OCC and self._oracle_occ_weights is not None:
            return self._oracle_occ_weights[group]
        return np.full(group.size, 1.0 / max(1, self.n_zones), dtype=float)

    def _zone_comfort_bounds(self, group: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (c_lo, c_hi, active_mask) for a group during occupied hours."""
        lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
        c_lo = np.full(group.size, lo0, dtype=float)
        c_hi = np.full(group.size, hi0, dtype=float)
        if not (self.USE_ORACLE_OCC and self._oracle_occ_raw is not None):
            return c_lo, c_hi, np.ones(group.size, dtype=bool)
        occ_g = self._oracle_occ_raw[group]
        is_occ = occ_g > 0.0
        # Afternoon (>= 13:00): empty zones can NEVER gain occupants again today -> full free coast!
        if self._cur_hour >= 13.0:
            c_lo = np.where(is_occ, lo0, 270.0)
            c_hi = np.where(is_occ, hi0, 320.0)
            return c_lo, c_hi, is_occ
        # Morning (06:00-12:55): empty zones may receive an occupant -> soft setback buffer
        sb = self.ORACLE_MORNING_SETBACK_K
        c_lo = np.where(is_occ, lo0, lo0 - sb)
        c_hi = np.where(is_occ, hi0, hi0 + sb)
        return c_lo, c_hi, np.ones(group.size, dtype=bool)

    def _off_choice(self, group: np.ndarray, outside: float) -> dict:
        if np.isfinite(outside):
            self._outside_samples.append(float(outside))
        return dict(
            run=0, pressure=0.0, setpoint=305.0, recirc=self.MAX_RECIRCULATION,
            damper=np.full(group.size, self.MIN_DAMPER, dtype=float),
            conductance=np.zeros(group.size, dtype=float),
            supply=np.full(group.size, float(outside), dtype=float),
            reheat=np.zeros(group.size, dtype=float),
        )

    def _water_target(self):
        base = super()._water_target()
        if self.USE_PULSE and self._pulse_need_hot_water:
            obs_w = float(getattr(self, "water_target_observed", 340.0))
            if not math.isfinite(obs_w) or obs_w < 342.0:
                return max(float(base), 346.0)
        return base

    def get_action(self, obs):
        self._pulse_need_hot_water = False
        return super().get_action(obs)

    def _band(self, obs, t):
        low, high, mode = super()._band(obs, t)
        if not mode:
            if self.USE_ORACLE_HOLIDAY and self._oracle_is_holiday:
                self._diag_hol_skip += 1
                self._early_tank_preheat = False
                self._early_preheat_active = False
                low = np.full(self.n_zones, 270.0, dtype=float)
                high = np.full(self.n_zones, 320.0, dtype=float)
                self._base_band_low, self._base_band_high = low.copy(), high.copy()
                return low, high, False
            if self.WAIT_FOR_SOON_PRESTART:
                soon = self.comfort_soon_index is not None and bool(obs[self.comfort_soon_index] > 0.5)
                if not soon:
                    self._early_tank_preheat = False
                    self._early_preheat_active = False
                    low = np.full(self.n_zones, 270.0, dtype=float)
                    high = np.full(self.n_zones, 320.0, dtype=float)
                    self._base_band_low, self._base_band_high = low.copy(), high.copy()
                    return low, high, False
        elif self.USE_ORACLE_OCC and self._oracle_occ_raw is not None:
            # Relax V7's own band for unoccupied zones so fallback & no-pulse oracle both benefit cleanly!
            hr = float(self.step_meta["hour"])
            lo0, hi0 = float(self.comfort_band[0]), float(self.comfort_band[1])
            occ = self._oracle_occ_raw
            if hr >= 13.0:
                low = np.where(occ > 0.0, low, 270.0)
                high = np.where(occ > 0.0, high, 320.0)
            else:
                sb = self.ORACLE_MORNING_SETBACK_K
                low = np.where(occ > 0.0, low, np.minimum(low, lo0 - sb))
                high = np.where(occ > 0.0, high, np.maximum(high, hi0 + sb))
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        res = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        if not (self.USE_EXACT_KAPPA or self.USE_ORACLE_OCC):
            return res

        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.max(low[group])) > self.parameters["standby_minimum"] + 1.0
        )
        if not occupied_band:
            return res

        self._diag_kappa_obj_calls += 1
        t = temperature[group]
        c_lo, c_hi, _ = self._zone_comfort_bounds(group)
        # Keep any deliberate upward/downward pre-margin from V7 on occupied zones
        c_lo = np.where(c_lo > 280.0, c_lo + np.maximum(low[group] - self._base_band_low[group], 0.0), c_lo)
        c_hi = np.where(c_hi < 310.0, c_hi - np.maximum(self._base_band_high[group] - high[group], 0.0), c_hi)

        base_sigma = 0.015 + 0.5 * self.prefit_err[group]
        off_sig = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.03)
        scale = 0.5513288954217921 * np.clip(base_sigma + 1.5 * self.prefit_std[group], 0.015, 0.25)
        scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * off_sig, 0.015, 0.25)

        w_z = self._zone_weights(group)
        # In morning oracle mode, give empty zones a small soft-guard weight so they hold 292.8 K!
        if self.USE_ORACLE_OCC and self._oracle_occ_raw is not None and self._cur_hour < 13.0:
            is_empty = self._oracle_occ_raw[group] <= 0.0
            w_z = np.where(is_empty, 0.35 / max(1, self.n_zones), w_z)

        kappa = self.EXACT_KAPPA if self.USE_EXACT_KAPPA else float(self.phys_kappa)
        scale_w = kappa * (0.12 / max(self._electric_weight(), 1e-12)) * w_z

        pred = res["predicted"]
        reg_on = _exact_shortfall_k(pred, c_lo[None, :], c_hi[None, :], scale[None, :])
        obj = res["power"] + reg_on @ scale_w

        # Preserve V7 TOU cooling storage credit if applicable
        gain = np.maximum(self.theta[group, 5], 1e-6)
        d = free[group]
        has_heat = bool(np.any(low[group] - t - d > 0.0))
        storage_v = self._cooling_storage_v(group, t, d, gain, outside, has_heat, low)
        if storage_v is not None:
            t_fl = self.TOU_T_FLOOR
            cool_stored_k = np.maximum(np.maximum(t + d, t_fl) - np.maximum(pred, t_fl), 0.0)
            obj = obj - (cool_stored_k * storage_v).sum(axis=1)

        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else d
        reg_off = _exact_shortfall_k(t + d_off, c_lo, c_hi, scale_off)
        off_obj = float(reg_off @ scale_w)

        res["objective"] = obj
        res["off_objective"] = off_obj
        return res

    def _refine_arx_choice(self, group, temperature, free, low, high, max_flow, outside, water, choice, *, heating):
        if self.USE_EXACT_KAPPA or self.USE_ORACLE_OCC:
            return choice
        return super()._refine_arx_choice(
            group, temperature, free, low, high, max_flow, outside, water, choice, heating=heating
        )

    def _eval_heat_step(self, group, t, d_off, gain, cap, z_goal, c_lo, c_hi, outside, water, active):
        """Evaluate 1 step at P=200 Pa, rec=0.7, T_dis<=308.15 K driving active zones to z_goal."""
        p = self.MIN_PRESSURE
        rec = self.MAX_RECIRCULATION
        sp = 305.0
        avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)
        inside = float(np.average(t, weights=self.zone_area[group]))
        damp = np.full(group.size, self.MIN_DAMPER, dtype=float)
        for _ in range(2):
            flow = avail * damp
            f_sum = float(np.sum(flow))
            if f_sum > self.MAX_AHU_FLOW_M3S:
                flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum)
                f_sum = self.MAX_AHU_FLOW_M3S
            ret = float(np.dot(flow, t) / max(f_sum, 1e-9)) if f_sum > 1e-9 else inside
            mixed = rec * ret + (1.0 - rec) * outside
            sa = min(mixed, sp)
            max_w_q = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * max(water - sa, 0.0)
            max_h_flow = max_w_q / (self.AIR_CAPACITY * max(self.MAX_DISCHARGE_K - sa, 0.1))
            req_q = np.where(active, np.maximum(z_goal - t - d_off, 0.0) * 1000.0 / gain, 0.0)
            req_flow = req_q / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - z_goal, 0.5))
            req_flow = np.minimum(req_flow, max_h_flow)
            damp = np.clip(req_flow / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)

        flow = avail * damp
        f_sum = float(np.sum(flow))
        if f_sum > self.MAX_AHU_FLOW_M3S:
            flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum)
            f_sum = self.MAX_AHU_FLOW_M3S
        ret = float(np.dot(flow, t) / max(f_sum, 1e-9))
        mixed = rec * ret + (1.0 - rec) * outside
        sa = min(mixed, sp)
        g = flow * self.AIR_CAPACITY
        max_coil_q = np.minimum(
            g * max(self.MAX_DISCHARGE_K - sa, 0.0),
            self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * max(water - sa, 0.0),
        )
        goal_eff = np.where(active, z_goal, 250.0)
        q_exact = (goal_eff - t - d_off) * 1000.0 / gain + g * (goal_eff - sa)
        q = np.clip(q_exact, 0.0, max_coil_q)
        pred = (t + d_off + gain * (g * sa + q) / 1000.0) / (1.0 + gain * g / 1000.0)
        fan = f_sum * p * (2.0 - rec) / 0.9
        gr = self._gas_to_elec_ratio(self._cur_hour)
        # Exact dissipation = fan + gr * sum(g * (T_end - T_sa))
        # (automatically includes 0.3*(T_ret - T_out) ventilation + 0.7*(T_end - T_start) implicit lag!)
        waste_on = fan + gr * float(np.sum(g * np.maximum(pred - sa, 0.0)))
        ch = dict(
            run=1, pressure=float(p), setpoint=float(sp), recirc=float(rec),
            damper=damp, conductance=g, supply=np.full(group.size, float(sa), dtype=float),
            reheat=q,
        )
        return ch, pred, waste_on

    def _eval_cool_step(self, group, t, d_off, gain, cap, z_goal, c_lo, c_hi, outside, active):
        """Evaluate 1 step at P=200 Pa, min-SAT (285 K or free economizer) cooling active zones to z_goal."""
        p = self.MIN_PRESSURE
        avail = cap * math.sqrt(p / self.DESIGN_PRESSURE)
        inside = float(np.average(t, weights=self.zone_area[group]))
        if outside <= inside - 3.5:
            rec, sp = 0.0, 305.0
        else:
            rec, sp = self.MAX_RECIRCULATION, 285.0

        damp = np.full(group.size, self.MIN_DAMPER, dtype=float)
        for _ in range(2):
            flow = avail * damp
            f_sum = float(np.sum(flow))
            if f_sum > self.MAX_AHU_FLOW_M3S:
                flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum)
                f_sum = self.MAX_AHU_FLOW_M3S
            ret = float(np.dot(flow, t) / max(f_sum, 1e-9)) if f_sum > 1e-9 else inside
            mixed = rec * ret + (1.0 - rec) * outside
            sa = min(mixed, sp)
            if sp > 285.0 and sa >= float(np.min(z_goal[active])) - 0.6:
                rec = self.MAX_RECIRCULATION if outside > inside else 0.0
                sp = 285.0
                mixed = rec * ret + (1.0 - rec) * outside
                sa = min(mixed, sp)
            req_q = np.where(active, np.maximum(t + d_off - z_goal, 0.0) * 1000.0 / gain, 0.0)
            req_flow = req_q / (self.AIR_CAPACITY * np.maximum(z_goal - sa, 0.5))
            damp = np.clip(req_flow / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)

        flow = avail * damp
        f_sum = float(np.sum(flow))
        if f_sum > self.MAX_AHU_FLOW_M3S:
            flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum)
            f_sum = self.MAX_AHU_FLOW_M3S
        ret = float(np.dot(flow, t) / max(f_sum, 1e-9))
        mixed = rec * ret + (1.0 - rec) * outside
        sa = min(mixed, sp)
        g = flow * self.AIR_CAPACITY
        q = np.zeros(group.size, dtype=float)
        pred = (t + d_off + gain * (g * sa) / 1000.0) / (1.0 + gain * g / 1000.0)
        fan = f_sum * p * (2.0 - rec) / 0.9
        if sa < mixed - 1e-6:
            # Exact chiller dissipation = sum(g * (mixed - T_end)) / COP
            # (includes 0.3*(T_out - T_ret) ventilation + 0.7*(T_start - T_end) implicit lag!)
            waste_on = fan + float(np.sum(g * np.maximum(mixed - pred, 0.0))) / 3.5
        else:
            waste_on = fan  # free economizer!
        ch = dict(
            run=1, pressure=float(p), setpoint=float(sp), recirc=float(rec),
            damper=damp, conductance=g, supply=np.full(group.size, float(sa), dtype=float),
            reheat=q,
        )
        return ch, pred, waste_on

    def _register_and_return(self, group, temperature, free, low, max_flow, outside, ch):
        if np.isfinite(outside):
            self._outside_samples.append(float(outside))
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, low, max_flow, ch),
        )
        return ch

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        ahu_i = int(self.zone_ahu[group[0]])

        # --- L3: Pre-dawn free economizer night-flush (00:00-05:55 on upcoming weekdays) ---
        if (
            self.USE_NIGHT_FLUSH
            and not self.plan_mode
            and not self.weekend
            and not (self.USE_ORACLE_HOLIDAY and self._oracle_is_holiday)
            and 0.0 <= self._cur_hour < self.start_hour - 1e-3
        ):
            t_peak = self._peak_outside_est(float(outside))
            t = temperature[group]
            t_mean = float(np.mean(t))
            if (
                t_peak >= 299.5
                and float(outside) <= t_mean - self.NIGHT_FLUSH_MIN_DIFF_K
                and t_mean > self.NIGHT_FLUSH_TARGET_K + 0.15
                and float(np.min(t)) > self.comfort_band[0] + 0.15
            ):
                p = self.MIN_PRESSURE
                avail = np.maximum(max_flow[group], 0.01) * math.sqrt(p / self.DESIGN_PRESSURE)
                gain = np.maximum(self.theta[group, 5], 1e-6)
                d_off = (
                    self.off_prediction[group, 0]
                    if getattr(self, "off_prediction", None) is not None
                    else free[group]
                )
                warm = (t + d_off) > (self.NIGHT_FLUSH_TARGET_K + 0.10)
                if np.any(warm):
                    sa = float(outside)
                    req_q = np.where(warm, np.maximum(t + d_off - self.NIGHT_FLUSH_TARGET_K, 0.0) * 1000.0 / gain, 0.0)
                    req_f = req_q / (self.AIR_CAPACITY * np.maximum(self.NIGHT_FLUSH_TARGET_K - sa, 0.5))
                    damp = np.clip(req_f / np.maximum(avail, 1e-6), self.MIN_DAMPER, 1.0)
                    flow = avail * damp
                    f_sum = float(np.sum(flow))
                    if f_sum > self.MAX_AHU_FLOW_M3S:
                        flow = flow * (self.MAX_AHU_FLOW_M3S / f_sum)
                        f_sum = self.MAX_AHU_FLOW_M3S
                    g = flow * self.AIR_CAPACITY
                    pred = (t + d_off + gain * g * sa / 1000.0) / (1.0 + gain * g / 1000.0)
                    if float(np.min(pred)) >= self.comfort_band[0] - 0.10:
                        cool_w = float(np.sum(g * np.maximum(t - sa, 0.0)))
                        fan_w = f_sum * p * 2.0 / 0.9
                        if cool_w / 3.5 > 2.2 * fan_w:
                            self._diag_night_flush += 1
                            ch = dict(
                                run=1, pressure=float(p), setpoint=305.0, recirc=0.0,
                                damper=damp, conductance=g,
                                supply=np.full(group.size, sa, dtype=float),
                                reheat=np.zeros(group.size, dtype=float),
                            )
                            return self._register_and_return(group, temperature, free, low, max_flow, outside, ch)

        if not self.USE_PULSE or self._standby_all_off:
            self._pulse_mode[ahu_i] = 0
            self._pulse_rem_on[ahu_i] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        occupied_band = (
            self.plan_mode
            and self._cur_hour < self.end_hour - self.END_SHUTOFF_TOLERANCE_H
            and float(np.max(low[group])) > self.parameters["standby_minimum"] + 1.0
        )
        if not occupied_band:
            self._pulse_mode[ahu_i] = 0
            self._pulse_rem_on[ahu_i] = 0
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        self._diag_occ_ahu_calls += 1
        t = temperature[group]
        d_off = self.off_prediction[group, 0] if getattr(self, "off_prediction", None) is not None else free[group]
        off_sig = self.off_std[group] if getattr(self, "off_std", None) is not None else np.full(group.size, 0.03)
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], 0.01)
        ua = self.zone_ua[group]
        c_lo, c_hi, active = self._zone_comfort_bounds(group)

        if not np.any(active):
            self._pulse_mode[ahu_i] = 0
            self._pulse_rem_on[ahu_i] = 0
            self._diag_pulse_off += 1
            return self._off_choice(group, outside)

        t_off = t + d_off
        pad = self.PULSE_PAD_K + 0.5 * np.clip(off_sig, 0.0, 0.10)
        rem_steps = max(0, int(round((self.end_hour - self._cur_hour) * 12.0)) - 2)
        inside = float(np.average(t, weights=self.zone_area[group]))

        need_h = np.where(active, np.maximum(c_lo + pad - t_off, 0.0), 0.0)
        need_c = np.where(active, np.maximum(t_off - (c_hi - pad), 0.0), 0.0)
        any_h = bool(np.any(need_h > 0.0))
        any_c = bool(np.any(need_c > 0.0))

        if float(outside) < inside - 4.0 and float(np.min(t_off[active] - c_lo[active])) < 1.2:
            self._pulse_need_hot_water = True

        # Continue an in-progress multi-step charge (`K_on >= 2`) if still valid
        pm = int(self._pulse_mode[ahu_i])
        rem_on = int(self._pulse_rem_on[ahu_i])
        if pm != 0 and rem_on > 0 and rem_steps >= 2:
            final_tgt = self._pulse_tgt[group]
            if np.all(np.isfinite(final_tgt)):
                if pm == 1 and not any_c and float(outside) < inside - 1.0:
                    step_goal = np.maximum(c_lo + pad, t + (final_tgt - t) / rem_on)
                    ch, pred, _ = self._eval_heat_step(
                        group, t, d_off, gain, cap, step_goal, c_lo, c_hi, float(outside), float(water), active
                    )
                    if bool(np.all(pred[active] >= c_lo[active] - 0.03)) and bool(np.all(pred[active] <= c_hi[active] - 0.03)):
                        self._pulse_need_hot_water = True
                        self._pulse_rem_on[ahu_i] = rem_on - 1
                        if self._pulse_rem_on[ahu_i] <= 0:
                            self._pulse_mode[ahu_i] = 0
                        self._diag_pulse_on_heat += 1
                        return self._register_and_return(group, temperature, free, low, max_flow, outside, ch)
                elif pm == -1 and not any_h:
                    step_goal = np.minimum(c_hi - pad, t - (t - final_tgt) / rem_on)
                    ch, pred, _ = self._eval_cool_step(
                        group, t, d_off, gain, cap, step_goal, c_lo, c_hi, float(outside), active
                    )
                    if bool(np.all(pred[active] <= c_hi[active] + 0.03)) and bool(np.all(pred[active] >= c_lo[active] + 0.03)):
                        self._pulse_rem_on[ahu_i] = rem_on - 1
                        if self._pulse_rem_on[ahu_i] <= 0:
                            self._pulse_mode[ahu_i] = 0
                        self._diag_pulse_on_cool += 1
                        return self._register_and_return(group, temperature, free, low, max_flow, outside, ch)
            self._pulse_mode[ahu_i] = 0
            self._pulse_rem_on[ahu_i] = 0

        # If ALL active zones safely coast through this step -> TURN AHU OFF!
        if not any_h and not any_c:
            self._pulse_mode[ahu_i] = 0
            self._pulse_rem_on[ahu_i] = 0
            self._diag_pulse_off += 1
            return self._off_choice(group, outside)

        # Optional L2: Exact AHU-OFF outlier sacrifice check
        if self.USE_OFF_SACRIFICE and (any_h != any_c):
            w_z = self._zone_weights(group)
            max_dev = float(np.max(np.where(active, np.maximum(c_lo - t_off, t_off - c_hi), 0.0)))
            if max_dev < self.OFF_SAC_MAX_DEV_K:
                base_sigma = 0.015 + 0.5 * self.prefit_err[group]
                scale_off = 0.5513288954217921 * np.clip(base_sigma + 1.5 * off_sig, 0.015, 0.25)
                kappa = self.EXACT_KAPPA if self.USE_EXACT_KAPPA else 1.0
                scale_w = kappa * (0.12 / max(self._electric_weight(), 1e-12)) * w_z
                comf_off_w = float(_exact_shortfall_k(t_off, c_lo, c_hi, scale_off) @ scale_w)
                f_min = float(np.sum(cap * math.sqrt(self.MIN_PRESSURE / self.DESIGN_PRESSURE) * self.MIN_DAMPER))
                fan_min = f_min * self.MIN_PRESSURE * (2.0 - self.MAX_RECIRCULATION) / 0.9
                if any_h:
                    gr = self._gas_to_elec_ratio(self._cur_hour)
                    toll_w = fan_min + gr * (1.0 - self.MAX_RECIRCULATION) * f_min * self.AIR_CAPACITY * max(inside - float(outside), 0.0)
                else:
                    toll_w = fan_min + (1.0 - self.MAX_RECIRCULATION) * f_min * self.AIR_CAPACITY * max(float(outside) - inside, 0.0) / 3.5
                if comf_off_w < toll_w:
                    self._pulse_mode[ahu_i] = 0
                    self._pulse_rem_on[ahu_i] = 0
                    self._diag_pulse_off += 1
                    self._diag_kappa_off_sac += 1
                    return self._off_choice(group, outside)

        # Mixed heating + cooling or near end of day -> continuous V7
        if (any_h and any_c) or rem_steps < 2:
            self._diag_pulse_cont += 1
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        # --- Exact-waste `(K_on, K_off)` cycle search ---
        if any_h and float(outside) < inside - 1.0:
            gr = self._gas_to_elec_ratio(self._cur_hour)
            # Baseline continuous ON (K_on=1, K_off=0)
            goal0 = np.minimum(c_lo + pad, c_hi - 0.15)
            _, pred0, w0 = self._eval_heat_step(
                group, t, d_off, gain, cap, goal0, c_lo, c_hi, float(outside), float(water), active
            )
            if bool(np.all(pred0[active] >= c_lo[active] - 0.02)):
                cool_rate = np.maximum(-d_off, 0.0)
                best_w = w0 * (1.0 - self.PULSE_MIN_SAVE_FRAC)
                best_plan = None
                for k_on, k_off in self.PULSE_CYCLES:
                    if k_on + k_off > rem_steps + 1:
                        continue
                    # Per-zone drift-proportional target at end of k_on charge steps!
                    buf = self.PULSE_REBOUND * k_off * cool_rate + 0.025 * k_off
                    final_tgt = c_lo + pad + buf
                    # Do not overshoot upper comfort band on any active zone
                    if bool(np.any(final_tgt[active] > c_hi[active] - 0.10)):
                        continue
                    # Also do not charge zones that are warming unless below c_lo + pad
                    step_goal = np.maximum(goal0, t + (final_tgt - t) / k_on)
                    # Check already-warm zones don't drift past c_hi
                    ch_k, pred_k, w_on = self._eval_heat_step(
                        group, t, d_off, gain, cap, step_goal, c_lo, c_hi, float(outside), float(water), active
                    )
                    # Strictly verify every active zone actually achieves this step's share of charge!
                    if not bool(np.all(pred_k[active] >= step_goal[active] - 0.025)):
                        continue
                    if not bool(np.all(pred_k[active] <= c_hi[active] - 0.05)):
                        continue
                    # Cycle-average dissipation (k_on steps ON, k_off steps OFF) + extra steady-state envelope loss
                    extra_env = gr * float(np.sum(ua[active] * 0.5 * np.maximum(final_tgt[active] - c_lo[active], 0.0)))
                    w_cyc = (k_on * w_on) / (k_on + k_off) + extra_env
                    if w_cyc < best_w:
                        best_w = w_cyc
                        best_plan = (k_on, k_off, final_tgt, ch_k)
                if best_plan is not None:
                    k_on, k_off, final_tgt, ch_k = best_plan
                    self._pulse_need_hot_water = True
                    if k_on > 1:
                        self._pulse_mode[ahu_i] = 1
                        self._pulse_rem_on[ahu_i] = k_on - 1
                        self._pulse_k_off[ahu_i] = k_off
                        self._pulse_tgt[group] = final_tgt
                    else:
                        self._pulse_mode[ahu_i] = 0
                        self._pulse_rem_on[ahu_i] = 0
                    self._diag_pulse_on_heat += 1
                    return self._register_and_return(group, temperature, free, low, max_flow, outside, ch_k)

        elif any_c:
            goal0 = np.maximum(c_hi - pad, c_lo + 0.15)
            _, pred0, w0 = self._eval_cool_step(
                group, t, d_off, gain, cap, goal0, c_lo, c_hi, float(outside), active
            )
            if bool(np.all(pred0[active] <= c_hi[active] + 0.02)):
                warm_rate = np.maximum(d_off, 0.0)
                best_w = w0 * (1.0 - self.PULSE_MIN_SAVE_FRAC)
                best_plan = None
                for k_on, k_off in self.PULSE_CYCLES:
                    if k_on + k_off > rem_steps + 1:
                        continue
                    buf = self.PULSE_REBOUND * k_off * warm_rate + 0.025 * k_off
                    final_tgt = c_hi - pad - buf
                    if bool(np.any(final_tgt[active] < c_lo[active] + 0.10)):
                        continue
                    step_goal = np.minimum(goal0, t - (t - final_tgt) / k_on)
                    ch_k, pred_k, w_on = self._eval_cool_step(
                        group, t, d_off, gain, cap, step_goal, c_lo, c_hi, float(outside), active
                    )
                    if not bool(np.all(pred_k[active] <= step_goal[active] + 0.025)):
                        continue
                    if not bool(np.all(pred_k[active] >= c_lo[active] + 0.05)):
                        continue
                    extra_env = float(np.sum(ua[active] * 0.5 * np.maximum(c_hi[active] - final_tgt[active], 0.0))) / 3.5
                    w_cyc = (k_on * w_on) / (k_on + k_off) + extra_env
                    if w_cyc < best_w:
                        best_w = w_cyc
                        best_plan = (k_on, k_off, final_tgt, ch_k)
                if best_plan is not None:
                    k_on, k_off, final_tgt, ch_k = best_plan
                    if k_on > 1:
                        self._pulse_mode[ahu_i] = -1
                        self._pulse_rem_on[ahu_i] = k_on - 1
                        self._pulse_k_off[ahu_i] = k_off
                        self._pulse_tgt[group] = final_tgt
                    else:
                        self._pulse_mode[ahu_i] = 0
                        self._pulse_rem_on[ahu_i] = 0
                    self._diag_pulse_on_cool += 1
                    return self._register_and_return(group, temperature, free, low, max_flow, outside, ch_k)

        self._diag_pulse_cont += 1
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

    def probe_diagnostics(self) -> dict[str, int]:
        return {
            "occ_ahu_calls": int(self._diag_occ_ahu_calls),
            "pulse_off": int(self._diag_pulse_off),
            "pulse_on_heat": int(self._diag_pulse_on_heat),
            "pulse_on_cool": int(self._diag_pulse_on_cool),
            "pulse_cont": int(self._diag_pulse_cont),
            "kappa_off_sac": int(self._diag_kappa_off_sac),
            "kappa_obj_calls": int(self._diag_kappa_obj_calls),
            "night_flush": int(self._diag_night_flush),
            "hol_skip": int(self._diag_hol_skip),
        }


class P1_OptPulse_1x(_V9ProbeBase):
    name = "P1_OptPulse_1x"
    USE_PULSE = True
    PULSE_CYCLES = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 8))


class P2_OptPulse_Multi(_V9ProbeBase):
    name = "P2_OptPulse_Multi"
    USE_PULSE = True
    PULSE_CYCLES = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 8), (2, 1), (2, 2), (3, 1))


class P3_Kappa1(_V9ProbeBase):
    name = "P3_Kappa1"
    USE_EXACT_KAPPA = True
    EXACT_KAPPA = 1.0


class P4_Pulse_Kappa1(_V9ProbeBase):
    name = "P4_Pulse_Kappa1"
    USE_PULSE = True
    PULSE_CYCLES = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 8), (2, 1), (2, 2), (3, 1))
    USE_EXACT_KAPPA = True
    EXACT_KAPPA = 1.0
    USE_OFF_SACRIFICE = True


class P5_NightFlush_Soon(_V9ProbeBase):
    name = "P5_NightFlush_Soon"
    USE_NIGHT_FLUSH = True
    WAIT_FOR_SOON_PRESTART = True


class P6_Oracle_Occ_Hol(_V9ProbeBase):
    name = "P6_Oracle_Occ_Hol"
    USE_ORACLE_OCC = True
    USE_ORACLE_HOLIDAY = True
    ORACLE_MORNING_SETBACK_K = 1.2


class P7_Oracle_All(_V9ProbeBase):
    name = "P7_Oracle_All"
    USE_PULSE = True
    PULSE_CYCLES = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 8), (2, 1), (2, 2), (3, 1))
    USE_EXACT_KAPPA = True
    EXACT_KAPPA = 1.0
    USE_OFF_SACRIFICE = True
    USE_NIGHT_FLUSH = True
    USE_ORACLE_OCC = True
    USE_ORACLE_HOLIDAY = True
    ORACLE_MORNING_SETBACK_K = 1.2


PROBE_VARIANTS = {
    "V7_Ref": ThermalStorageNeuralMpcPolicy,
    "P1_OptPulse_1x": P1_OptPulse_1x,
    "P2_OptPulse_Multi": P2_OptPulse_Multi,
    "P3_Kappa1": P3_Kappa1,
    "P4_Pulse_Kappa1": P4_Pulse_Kappa1,
    "P5_NightFlush_Soon": P5_NightFlush_Soon,
    "P6_Oracle_Occ_Hol": P6_Oracle_Occ_Hol,
    "P7_Oracle_All": P7_Oracle_All,
}
