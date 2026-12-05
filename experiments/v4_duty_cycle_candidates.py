"""Episode-local synchronous deadband policies built on the frozen C1 search."""
from __future__ import annotations

import math
import numpy as np

from experiments.v4_refined_candidates import RefinedPolicy, deviation
from policies.energy_balanced_v3 import storage_temperature_step


class DutyCycleBasePolicy(RefinedPolicy):
    modules = frozenset({'M4a', 'R1a', 'R2b'})
    enable_heat_duty = False
    enable_cool_duty = False
    delta_heat_k = 1.6
    delta_cool_k = 1.6
    pulse_p_cap = 220.
    pulse_dp_cap = 13.
    off_base_margin_k = .04
    off_err_gain = 1.25
    off_snap_guard_k = .25
    hysteresis_min_buffer_k = 0.
    cool_min_outside_delta_k = -999.
    adaptive_amplitude = False

    @property
    def enable_duty_cycle(self):
        return self.enable_heat_duty or self.enable_cool_duty

    def reset(self):
        super().reset()
        self.charge_streak = {}
        self.charge_dir = {}
        self._avg_reheat_w = 0.
        self._force_ahu_on: bool = False
        self.activity.update(dict.fromkeys(('duty_off_steps', 'duty_off_zone_steps',
                                            'duty_heat_pulse_steps', 'duty_cool_pulse_steps'), 0))

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], .01)
        inside = np.average(t, weights=self.zone_area[group])
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo-t-d)*1000./gain
        cooling = np.maximum(t+d-hi, 0.)*1000./gain
        heat_flow = np.maximum(heat, 0.)/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-lo, .5))

        def allocate(sp, rec, ret, pressure_mode):
            mixed = rec*ret + (1.-rec)*outside
            sa = np.minimum(mixed, sp)[:, None]
            water_heat = self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)
            needed = np.maximum(cooling/(self.AIR_CAPACITY*np.maximum(hi-sa, .05)),
                                np.minimum(heat_flow, water_heat/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-sa, .1))))
            full = np.clip(self.DESIGN_PRESSURE*np.max(needed/cap, axis=1)**2, 200., 2000.)
            p = np.where(pressure_mode == 1, np.maximum(200., .55*full),
                         np.where(pressure_mode == 2, 200., full))
            available = cap*np.sqrt(p[:, None]/self.DESIGN_PRESSURE)
            damper = np.clip(needed/available, self.MIN_DAMPER, 1.)
            return mixed, sa, full, p, damper, available*damper

        mode = np.zeros(len(sp), dtype=int)
        _, _, full, _, _, flow = allocate(sp, rec, inside, mode)
        mid, small = np.flatnonzero(full > 350.), np.flatnonzero(full > 250.)
        idx = np.r_[np.arange(len(sp)), mid, small]
        mode = np.r_[mode, np.ones(len(mid), dtype=int), np.full(len(small), 2)]
        sp, rec = sp[idx], rec[idx]
        _, _, _, _, _, flow = allocate(sp, rec, inside, mode)
        ret = np.einsum('ij,j->i', flow, t) / np.maximum(flow.sum(axis=1), 1e-9)
        mixed, sa, _, p, damp, flow = allocate(sp, rec, ret, mode)
        # Price the supply actually delivered after the second allocation.
        mixed = rec*(np.einsum('ij,j->i', flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.-rec)*outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow*self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY*np.maximum(water-sa, .5)
        q = np.minimum(np.maximum(heat+g*(lo-sa), 0.), np.minimum(
            g*np.maximum(self.MAX_DISCHARGE_K-sa, 0.), self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)))
        throttle = np.flatnonzero(np.max(q/kv, axis=1) > math.sqrt(10.))
        if throttle.size:
            idx = np.r_[np.arange(len(p)), throttle]
            mode = mode[idx]
            q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.)*kv[throttle])))
            sp, rec, mixed, sa, p, damp, g, kv = (v[idx] for v in (sp, rec, mixed, sa, p, damp, g, kv))
        predicted = (t+d+gain*(g*sa+q)/1000.)/(1.+gain*g/1000.)
        flow_sum = g.sum(axis=1)/self.AIR_CAPACITY
        fan = flow_sum*p*(2.-rec)/.9
        chiller = flow_sum*self.AIR_CAPACITY*np.maximum(mixed-sa[:, 0], 0.)/3.5
        gr = self._gas_to_elec_ratio(self._cur_hour)
        power = fan + chiller + gr*q.sum(axis=1)
        vsdp = q/kv
        power += vsdp.sum(axis=1)*(.108/3600.)*100000.*np.minimum(vsdp.max(axis=1)**2, 20.)/.98
        shadow = self.parameters['comfort_cost']
        viol = deviation(predicted, lo, hi)
        obj = power + shadow*(viol+2.*viol**2).sum(axis=1)
        obj[(mode > 0) & (chiller > 10.) & (q.sum(axis=1) > 10.)] += 1e9
        if self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H:
            reserve = .02*(self.model_error[group] > .02)
            # Preserve intentional vacancy/standby bounds and true scheduled prestart.
            lo = np.minimum(lo, self.comfort_band[0]+reserve)
            hi = np.maximum(hi, self.comfort_band[1]-reserve)
        off = deviation(t+d, lo, hi)
        return dict(objective=obj, off_objective=math.inf if self._force_ahu_on else shadow*(off+2.*off**2).sum(), setpoint=sp,
                    recirc=rec, pressure=p, dampers=damp, supply=sa[:, 0], mixed=mixed,
                    conductance=g, reheat=q, predicted=predicted)

    def _water_target(self):
        tot_q = float(self.eb_active_reheat_w)
        if self.plan_mode:
            self._avg_reheat_w = (tot_q if self._avg_reheat_w <= 1. and tot_q > 10.
                                  else .92*self._avg_reheat_w + .08*tot_q)
        if not self.enable_duty_cycle or tot_q <= 10. or not self._active_q:
            return super()._water_target()
        self.eb_active_boiler_steps += 1
        self._ema_reheat_w = (tot_q if self._ema_reheat_w <= 1.0
                              else 0.85 * self._ema_reheat_w + 0.15 * tot_q)
        q = np.concatenate(self._active_q)
        sa = np.concatenate(self._active_sa)
        tout = float(np.mean(self._outside_samples)) if self._outside_samples else 280.0
        gr = self._gas_to_elec_ratio(self._cur_hour)
        min_tw = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.MIN_ACTIVE_DP_BAR)) + 2.0))
        min_tw_clipped = float(np.clip(min_tw, 310.0, 350.0)) if np.isfinite(min_tw) else 340.0
        obs_tw = (float(np.clip(self.water_target_observed, 310.0, 350.0))
                  if np.isfinite(self.water_target_observed) else 340.0)
        rem_h_day = (self.end_hour - self._cur_hour) % 24.0 if self.plan_mode else 13.0
        load_w = max(tot_q, self._ema_reheat_w)

        # Leave enough tank energy and valve headroom for the remaining occupied steps.
        if self.plan_mode and rem_h_day <= self.DRAIN_WINDOW_HOURS:
            rem_sec = max(0.0, rem_h_day * 3600.0 - 300.0)
            e_rem_j = max(self._avg_reheat_w, .25 * tot_q) * rem_sec
            drain_min = float(np.max(sa + q / (self.WATER_VALVE_CAPACITY * math.sqrt(self.DRAIN_MAX_DP_BAR)) + 2.0))
            drain_floor = float(np.clip(drain_min, 310.0, 350.0)) if np.isfinite(drain_min) else 340.0
            e_avail_j = self.TANK_CAP_J_PER_K * max(0.0, obs_tw - drain_floor)
            if obs_tw > drain_floor + 1.0 and (
                e_avail_j >= self.DRAIN_ENERGY_RATIO * e_rem_j or (rem_h_day <= 1.0 and tout > 260.0)
            ):
                self.tank_drain_steps += 1
                self.held_water_target = 310.0
                return 310.0

        grid = np.linspace(min_tw_clipped, 350.0, 21)
        gap = np.maximum(grid[:, None] - sa[None, :], 0.5)
        vsdp = q[None, :] / (self.WATER_VALVE_CAPACITY * gap)
        dp = np.max(vsdp, axis=1) ** 2
        flow_m3s = np.sum(vsdp, axis=1) * (0.108 / 3600.0)
        p_pump = flow_m3s * 100000.0 * dp / 0.98
        q_loss = self.TANK_DISSIPATION_W_PER_K * np.maximum(grid - tout, 0.0)

        # Charge only the share of added tank energy unlikely to serve today's load.
        est_day_heat_j = load_w * min(rem_h_day, 6.0) * 3600.0
        extra_charge_j = self.TANK_CAP_J_PER_K * np.maximum(grid - obs_tw, 0.0)
        stranded_frac = np.clip((extra_charge_j - 0.5 * est_day_heat_j)
                                / np.maximum(extra_charge_j, 1.0), 0.0, 1.0)
        charge_pen = gr * (stranded_frac * extra_charge_j) / 1800.0
        sat_pen = 400.0 * np.maximum(dp - self.DRAIN_MAX_DP_BAR, 0.0)
        cost = p_pump + gr * q_loss + charge_pen + sat_pen
        best_tw = float(grid[int(np.argmin(cost))])
        if self._early_preheat_active or self._early_tank_preheat:
            best_tw = max(best_tw, self.PREHEAT_TANK_TARGET_K)
        target = float(np.clip(best_tw, 310.0, 350.0))
        self.held_water_target = target
        self.water_reserve_ever_qualified = True
        self.maximum_water_target = max(self.maximum_water_target, target)
        return target

    def _coasting_bounds(self, group, t, d, outside):
        ref_off = t + d
        arx_off = ref_off
        prev = self.history[-1] if self.history else None
        if prev is not None and self.arx_observed is not None:
            zeros = np.zeros(group.size)
            out = np.full(group.size, outside)
            arx_off = storage_temperature_step(
                t, t-self.arx_observed[group], prev['conductance'][group], prev['supply'][group],
                prev['reheat'][group], zeros, out, zeros, out, True,
                self.arx_theta[group], self.arx_residual[group])
        ok = self.storage_gate[group] & np.isfinite(arx_off)
        lower = np.where(ok, np.minimum(ref_off, arx_off), ref_off)
        upper = np.where(ok, np.maximum(ref_off, arx_off), ref_off)
        ref_err = self.reference_prefit_error[group]
        err = np.where(ok, np.maximum(self.storage_prefit_error[group], .5*ref_err), ref_err)
        err = np.clip(np.where(np.isfinite(err), err, .15), 0., .5)
        was_on = prev is not None and np.any(prev['conductance'][group] > 1e-6)
        guard = np.where(was_on & ~ok, self.off_snap_guard_k, 0.)
        margin = np.clip(self.off_base_margin_k + self.off_err_gain*err + guard, .02, .50)
        return lower, upper, self.comfort_band[0]+margin, self.comfort_band[1]-margin, ok

    def _amplitude(self, group, inside, outside, cap, heating):
        if not self.adaptive_amplitude:
            return self.delta_heat_k if heating else self.delta_cool_k
        flow = float(np.sum(self.MIN_DAMPER*cap*math.sqrt(self.MIN_PRESSURE/self.DESIGN_PRESSURE)))
        outdoor_g = (1.-self.MAX_RECIRCULATION)*flow*self.AIR_CAPACITY
        fan = flow*self.MIN_PRESSURE*(2.-self.MAX_RECIRCULATION)/.9
        theta = self.reference_observer.theta[group]
        ua = np.sum(np.clip((theta[:, 1]/20.)/np.maximum(theta[:, 5]/1000., 1e-4), 1., 5000.))
        if heating:
            gr = self._gas_to_elec_ratio(self._cur_hour)
            ratio = (gr*outdoor_g*max(inside-outside, 0.) + fan)/max(gr*ua, 50.)
        else:
            ratio = (outdoor_g*max(outside-inside, 0.)/3.5 + fan)/max(ua/3.5, 30.)
        return float(np.clip(.55+.65*ratio, .70, 2.40))

    def _charge_bounds(self, group, t, d, low, high, cap, outside, water, bounds, remaining, direction):
        off_low, off_high, _, _, ok = bounds
        lower, upper = self.comfort_band
        ref_gain = np.maximum(self.theta[group, 5], .01)
        arx_gain = self.arx_theta[group, 5]/np.maximum(1.+self.arx_theta[group, 1]/20., .25)
        gain = np.where(ok & np.isfinite(arx_gain) & (arx_gain > .01),
                        np.minimum(ref_gain, arx_gain), ref_gain)
        inside = float(np.average(t, weights=self.zone_area[group]))
        heating = direction == 'heat'
        delta = self._amplitude(group, inside, outside, cap, heating)
        g_cap = cap*math.sqrt(self.pulse_p_cap/self.DESIGN_PRESSURE)*self.AIR_CAPACITY
        if heating:
            supply = self.MAX_RECIRCULATION*inside + (1.-self.MAX_RECIRCULATION)*outside
            lift = self.MAX_DISCHARGE_K-supply
            q_water = self.WATER_VALVE_CAPACITY*math.sqrt(self.pulse_dp_cap)*max(water-supply, 0.)
            q_cap = np.minimum(q_water, g_cap*max(lift, 0.))
            g = np.maximum(self.MIN_DAMPER*g_cap, np.minimum(g_cap, q_water/max(lift, .1)))
            t_cap = (t+d+gain*(g*supply+q_cap)/1000.)/(1.+gain*g/1000.)
            drift = np.maximum(-np.minimum(d, off_low-t), .02)
            eod_cap = lower + remaining*drift*1.4 + .25
            target = np.minimum(np.minimum(t_cap, eod_cap), min(upper-.30, lower+delta))
            mask = (d <= .02) & (off_high < upper-.35)
            low = low.copy()
            low[group] = np.where(mask, np.maximum(low[group], np.minimum(target, high[group]-.10)), low[group])
        else:
            supply = 285. if outside > upper-3. else max(285., outside)
            t_cap = (t+d+gain*g_cap*supply/1000.)/(1.+gain*g_cap/1000.)
            drift = np.maximum(np.maximum(d, off_high-t), .02)
            eod_cap = upper - (remaining*drift*1.4 + .25)
            target = np.maximum(np.maximum(t_cap, eod_cap), max(lower+.35, upper-delta))
            mask = (d >= -.02) & (off_low > lower+.35)
            high = high.copy()
            high[group] = np.where(mask, np.minimum(high[group], np.maximum(target, low[group]+.10)), high[group])
        return low, high

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        parent = super()._choose_ahu
        key = int(group[0])
        t, d = temperature[group], free[group]
        eligible = (self.enable_duty_cycle and self.plan_mode
                    and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H
                    and np.all(low[group] > self.parameters['standby_minimum']+1.)
                    and np.isfinite(t).all() and np.isfinite(d).all())
        self._force_ahu_on = False
        if eligible:
            bounds = self._coasting_bounds(group, t, d, outside)
            off_low, off_high, L_off, H_off, _ = bounds
            # Bypass the whole wake/coast override when the isolated direction is inapplicable.
            if not self.enable_cool_duty:
                eligible = outside < self.comfort_band[0]+1. and np.all(off_high <= H_off-.10)
            elif not self.enable_heat_duty:
                recent_reheat = any(np.any(step['reheat'][group] > 10.) for step in self.history)
                eligible = np.all(off_low >= L_off+.10) and (outside >= self.comfort_band[0]-5. or not recent_reheat)
        if not eligible:
            self.charge_streak[key], self.charge_dir[key] = 0, None
            return parent(group, temperature, free, low, high, max_flow, outside, water)

        remaining = max(1, int(round(((self.end_hour-self._cur_hour) % 24.)*12.))-1)
        need_heat, need_cool = np.any(off_low < L_off), np.any(off_high > H_off)
        latch = None
        if self.hysteresis_min_buffer_k > 0. and self.charge_streak.get(key) == 1 and remaining >= 3:
            last = self.charge_dir.get(key)
            if (last == 'heat' and np.min(off_low-L_off) < self.hysteresis_min_buffer_k
                    and np.all(off_high < self.comfort_band[1]-.5)):
                latch = 'heat'
            elif (last == 'cool' and np.min(H_off-off_high) < self.hysteresis_min_buffer_k
                  and np.all(off_low > self.comfort_band[0]+.5)):
                latch = 'cool'
        if not (latch or need_heat or need_cool):
            self.charge_streak[key], self.charge_dir[key] = 0, None
            self._outside_samples.append(float(outside))
            self.activity['duty_off_steps'] += 1
            self.activity['duty_off_zone_steps'] += group.size
            return self._off(group, outside)

        direction = None
        if remaining >= 2:
            if (self.enable_heat_duty and (need_heat or latch == 'heat') and not need_cool
                    and outside < self.comfort_band[0]+1.):
                direction = 'heat'
            elif (self.enable_cool_duty and (need_cool or latch == 'cool') and not need_heat
                  and outside >= self.comfort_band[1]+self.cool_min_outside_delta_k):
                direction = 'cool'
        if direction:
            low, high = self._charge_bounds(group, t, d, low, high, max_flow[group], outside,
                                            water, bounds, remaining, direction)
        self._force_ahu_on = bool(direction or need_heat or need_cool)
        try:
            choice = parent(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self._force_ahu_on = False
        if direction:
            self.charge_streak[key] = 1 + (self.charge_streak.get(key, 0) if self.charge_dir.get(key) == direction else 0)
            self.activity[f'duty_{direction}_pulse_steps'] += 1
        else:
            self.charge_streak[key] = 0
        self.charge_dir[key] = direction
        return choice


class D0_BaseClean(DutyCycleBasePolicy):
    pass


class D1_DutyHeatOnly_Med(DutyCycleBasePolicy):
    enable_heat_duty = True


class D2_DutyCoolOnly_Med(DutyCycleBasePolicy):
    enable_cool_duty = True


class D3_DutyBoth_Mod(D1_DutyHeatOnly_Med):
    enable_cool_duty = True
    delta_heat_k = delta_cool_k = 1.4


class D4_DutyBoth_Wide(D3_DutyBoth_Mod):
    delta_heat_k = delta_cool_k = 2.3
    pulse_p_cap = 250.
    pulse_dp_cap = 14.


class D5_DutyBoth_WideHighP(D4_DutyBoth_Wide):
    pulse_p_cap = 450.
    pulse_dp_cap = 16.
    hysteresis_min_buffer_k = .35


class D6_DutyBoth_TightChiller(D4_DutyBoth_Wide):
    delta_heat_k = delta_cool_k = 2.4
    pulse_p_cap = 300.
    off_base_margin_k = .02
    off_err_gain = .95
    cool_min_outside_delta_k = -4.


class D7_DutyBoth_AdaptiveOpt(D3_DutyBoth_Mod):
    adaptive_amplitude = True
    pulse_p_cap = 280.
    pulse_dp_cap = 14.
    off_base_margin_k = .03
    off_err_gain = 1.10


VARIANTS = {cls.__name__: cls for cls in (D0_BaseClean, D1_DutyHeatOnly_Med, D2_DutyCoolOnly_Med,
            D3_DutyBoth_Mod, D4_DutyBoth_Wide, D5_DutyBoth_WideHighP, D6_DutyBoth_TightChiller,
            D7_DutyBoth_AdaptiveOpt)}
