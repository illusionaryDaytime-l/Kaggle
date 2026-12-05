"""Paired refinements of the V3 controller. All fitted state is episode-local."""
from __future__ import annotations

from collections import Counter, deque
import math

import numpy as np

from policies.energy_balanced_v3 import (
    ArcticWaterBalancedPolicy, EnergyBalancedAdaptivePolicy, storage_temperature_step,
)
from experiments.v4_ablation_candidates import ThermalMpcOptimalPolicy, deviation, regret, wall_neighbors


class RefinedPolicy(ArcticWaterBalancedPolicy):
    modules = frozenset()
    pulse_saving = 0.02
    storage_credit = 0.45
    prior_w = 0.05
    _electric_weight = ThermalMpcOptimalPolicy._electric_weight
    _one_step = ThermalMpcOptimalPolicy._one_step
    _energy_w = ThermalMpcOptimalPolicy._energy_w
    _off = ThermalMpcOptimalPolicy._off

    def reset(self):
        super().reset()
        self.activity = Counter()
        self.exact_flow = bool(self.modules & {'R1a', 'R1b'})
        self.weekend = False
        if 'R2a' in self.modules:
            self.neighbor_weights = wall_neighbors(self.metadata.get('zone_map'), self.zone_ids,
                                                   self.groups, self.zone_area)
            self.reference_observer._group_temperature = self._group_temperature
        if 'R2b' in self.modules:
            self.slab_fast = self.slab_slow = None
            self.slab_alpha = np.full(self.n_zones, 0.5)
            self.slab_cross = np.zeros(self.n_zones)
            self.slab_square = np.zeros(self.n_zones)
        if 'R5' in self.modules:
            self.cycles = {}
            self.activity.update(dict.fromkeys(('pulse_starts', 'pulse_charge', 'pulse_coast',
                                                'pulse_aborts', 'pulse_eligible'), 0))
        if 'R6' in self.modules:
            self.weather_history = deque(maxlen=288)
            self.cooling_steps = 0
            self.activity['free_economizer_choices'] = 0

    def _group_temperature(self, temperature):
        if 'R2a' in self.modules:
            return np.einsum('ij,j->i', self.neighbor_weights, temperature)
        return super()._group_temperature(temperature)

    def _learn(self, observed):
        if 'R2b' in self.modules:
            if self.slab_fast is None:
                self.slab_fast, self.slab_slow = observed.copy(), observed.copy()
            if len(self.history) >= 2 and self.previous_observed is not None:
                applied = self.history[-2]
                old, ref = self.previous_observed, self.reference_observer
                x = ref._features(old, applied['outside'], applied['mode'], applied['slab_slow'])
                base = (ref.theta[:, :5] * x).sum(axis=1) + ref.residual
                slope = ref.theta[:, 2] * (applied['slab_fast'] - applied['slab_slow']) / 5.
                off = (applied['conductance'] == 0) & (abs(slope) > 1e-5)
                target = np.clip(observed - old - base, -2., 2.)
                self.slab_cross[off] = .995*self.slab_cross[off] + slope[off]*target[off]
                self.slab_square[off] = .995*self.slab_square[off] + slope[off]**2
                # Persistent ridge prior centered at 0.5, including after long OFF histories.
                self.slab_alpha = np.clip((self.slab_cross + .5*self.prior_w) /
                                          (self.slab_square + self.prior_w), 0., 1.)
                self.activity['slab_fit_zone_steps'] += int(off.sum())
            self.slow_temperature = self.slab_slow + self.slab_alpha*(self.slab_fast-self.slab_slow)
        super()._learn(observed)

    def get_action(self, obs):
        if 'R6' in self.modules:
            self.free_cooling_day = (any(t >= 298.5 for t, _ in self.weather_history)
                                     or self.cooling_steps >= 24)
            self.used_cooling = False
        action = super().get_action(obs)
        if 'R6' in self.modules:
            outside = np.mean([self._temperature(obs, i, 'outside_air_temperature_sensor', 290.)
                               for i in self.outside_obs])
            if len(self.weather_history) == self.weather_history.maxlen:
                self.cooling_steps -= self.weather_history[0][1]
            self.weather_history.append((float(outside), int(self.used_cooling)))
            self.cooling_steps += int(self.used_cooling)
        if 'R2b' in self.modules:
            self.history[-1].update(slab_fast=self.slab_fast.copy(), slab_slow=self.slab_slow.copy())
            self.slab_fast += (self.current_air-self.slab_fast)/12.
            self.slab_slow += (self.current_air-self.slab_slow)/60.
            self.slow_temperature = self.slab_slow + self.slab_alpha*(self.slab_fast-self.slab_slow)
        return action

    def _gas_to_elec_ratio(self, hour):
        if self.weekend:
            ke = self._ELEC_CARBON_KG_KWH[int(hour) % 24]
            ep = .16*self._E_SCALE_PER_AHU + self._GAS_PRICE_USD_KWH*self._G_SCALE_PER_AHU
            ec = ke*self._E_SCALE_PER_AHU + self._GAS_CARBON_KG_KWH*self._G_SCALE_PER_AHU
            return (self._GAS_PRICE_USD_KWH/ep + self._GAS_CARBON_KG_KWH/ec) / (.16/ep + ke/ec)
        return super()._gas_to_elec_ratio(hour)

    def _band(self, obs, temperature):
        self.current_air = temperature
        if self.exact_flow:
            sine, cosine = (self.field_index.get('dow_' + k + '_000') for k in ('sin', 'cos'))
            if sine is not None and cosine is not None and np.isfinite(obs[[sine, cosine]]).all():
                self.weekend = round(math.atan2(obs[sine], obs[cosine])*7/(2*math.pi)) % 7 >= 5

        if 'R7' not in self.modules or not 2. <= self._cur_hour < 5.:
            return super()._band(obs, temperature)
        rem_h = self._hours_until_next_weekday_start(obs, self._cur_hour)
        if not 1. < rem_h <= self.EARLY_MAX_HOURS or (
                self.comfort_soon_index is not None and obs[self.comfort_soon_index] > .5):
            return super()._band(obs, temperature)

        low, high, mode = EnergyBalancedAdaptivePolicy._band(self, obs, temperature)
        if mode:
            return low, high, mode
        rem_steps = max(1, round(rem_h*12))
        req_raw, deficit, outside = self._estimate_recovery_steps(obs, temperature)
        req_steps = self.RECOVERY_SAFETY*req_raw
        target = self.comfort_band[0] + .08
        mid = .5*(temperature+target)
        drift_mid = self._free_drift(mid, outside, False)
        gap = self.comfort_band[0]-outside
        cold = (gap >= 24.) | ((gap >= 18.) & (drift_mid <= -.14))
        lift = np.divide(deficit, req_raw, out=np.full_like(deficit, np.inf), where=req_raw > 0)
        starved = (req_steps >= 1.10*rem_steps) & (lift < .55)
        threshold = self.MIN_DEFICIT_K - np.where(starved, 3.*np.clip(2.-rem_h, 0., 1.), 0.)
        deep = cold & (deficit >= threshold)
        urgent = deep & (req_steps >= rem_steps)
        self._early_tank_preheat = bool(np.any(deep & (req_steps >= max(1, rem_steps-self.TANK_LEAD_STEPS))))
        if urgent.any():
            self._early_preheat_active = True
            self.early_prestart_steps += 1
            self.activity['early_prestart_steps'] += 1
            self.activity['extra_prestart_zone_steps'] += int(np.sum(urgent & (
                (gap < 24.) | (deficit < self.MIN_DEFICIT_K))))
            low = np.where(urgent, np.minimum(target, temperature + deficit/rem_steps + .15), low)
        low, high = self._ordered_band(low, high)
        return low, high, mode

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        if self.exact_flow:
            inside = np.average(temperature[group], weights=self.zone_area[group])
            if outside < inside:
                ratios = np.unique(np.clip((np.unique(sp)-outside)/(inside-outside), 0., .7))
                sp, rec = np.r_[sp, np.full(len(ratios), 305.)], np.r_[rec, ratios]
        return sp, rec

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        if 'M4a' not in self.modules:
            return super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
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
        ret = (np.einsum('ij,j->i', flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) if self.exact_flow else inside
        mixed, sa, _, p, damp, flow = allocate(sp, rec, ret, mode)
        if self.exact_flow:
            # The second allocation fixes actual flow. Price and log the SAT delivered by it.
            mixed = rec*(np.einsum('ij,j->i', flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.-rec)*outside
            sa = np.minimum(mixed, sp)[:, None]
        g = flow*self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY*np.maximum(water-sa, .5)
        q = np.minimum(np.maximum(heat+g*(lo-sa), 0.), np.minimum(
            g*np.maximum(self.MAX_DISCHARGE_K-sa, 0.), self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)))
        throttle = np.flatnonzero(np.max(q/kv, axis=1) > math.sqrt(10.))
        if throttle.size:
            idx = np.r_[np.arange(len(p)), throttle]
            q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.)*kv[throttle])))
            sp, rec, mixed, sa, p, damp, g, kv = (v[idx] for v in (sp, rec, mixed, sa, p, damp, g, kv))
        predicted = (t+d+gain*(g*sa+q)/1000.)/(1.+gain*g/1000.)
        flow_sum = g.sum(axis=1)/self.AIR_CAPACITY
        fan = flow_sum*p*(2.-rec)/.9
        chiller = flow_sum*self.AIR_CAPACITY*np.maximum(mixed-sa[:, 0], 0.)/3.5
        gr = self._gas_to_elec_ratio(self._cur_hour) if self.exact_flow else self.parameters['gas_cost_ratio']
        power = fan + chiller + gr*q.sum(axis=1)
        vsdp = q/kv
        power += vsdp.sum(axis=1)*(.108/3600.)*100000.*np.minimum(vsdp.max(axis=1)**2, 20.)/.98
        shadow = self.parameters['comfort_cost']
        if 'R1b' in self.modules:
            shadow = self._one_step()*10.
        elif not self.exact_flow:
            shadow = self._one_step()*6.  # R5 retains its archived M4a parent.
        viol = deviation(predicted, lo, hi)
        obj = power + shadow*(viol+2.*viol**2).sum(axis=1)
        if self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H:
            reserve = .02*(self.model_error[group] > .02)
            # Preserve intentional vacancy/standby bounds and true scheduled prestart.
            lo = np.minimum(lo, self.comfort_band[0]+reserve)
            hi = np.maximum(hi, self.comfort_band[1]-reserve)
        off = deviation(t+d, lo, hi)
        return dict(objective=obj, off_objective=shadow*(off+2.*off**2).sum(), setpoint=sp,
                    recirc=rec, pressure=p, dampers=damp, supply=sa[:, 0], mixed=mixed,
                    conductance=g, reheat=q, predicted=predicted)

    def _trajectory(self, group, t0, outside, mode, commands, *, all_arx=False):
        """Roll air, previous input, air increment and both slab states without updating the observer."""
        g = group
        air = self.current_air.copy()
        air[g] = t0[g] if np.shape(t0) == (self.n_zones,) else t0
        delta = air[g]-self.arx_observed[g] if self.arx_observed is not None else np.zeros(len(g))
        last = self.history[-1] if self.history else None
        previous = ({k: last[k][g] for k in ('conductance', 'supply', 'reheat')}
                    if last else self._off(g, np.mean(outside)))
        dual_slab = 'R2b' in self.modules
        fast = self.slab_fast.copy() if dual_slab else self.slow_temperature.copy()
        slow = self.slab_slow.copy() if dual_slab else self.slow_temperature.copy()
        qualified = self.storage_gate[g] | all_arx
        ref = self.reference_observer
        outside_all = np.full(self.n_zones, np.mean(outside))
        outside_all[g] = outside
        result = []
        for command in commands:
            t = air[g]
            command = self._delivered(command, t, outside)
            arx = storage_temperature_step(t, delta, previous['conductance'], previous['supply'],
                                           previous['reheat'], command['conductance'], command['supply'],
                                           command['reheat'], outside, mode, self.arx_theta[g], self.arx_residual[g])
            if not np.all(qualified):
                slab = slow+self.slab_alpha*(fast-slow) if dual_slab else slow
                x = ref._features(air, outside_all, mode, slab)
                drift = np.clip((ref.theta[g, :5]*x[g]).sum(axis=1)+ref.residual[g], -5., 5.)
                gain = np.maximum(ref.theta[g, 5], .001)/1000.
                arx = np.where(qualified, arx,
                               (t+drift+gain*(command['conductance']*command['supply']+command['reheat']))
                               /(1.+gain*command['conductance']))
            if dual_slab:
                fast += (air-fast)/12.
                slow += (air-slow)/60.
            else:
                slow += (air-slow)/48.
            delta = arx-t
            air[g] = arx
            previous = command
            result.append(arx)
        return np.asarray(result)

    @staticmethod
    def _delivered(choice, air, outside):
        if not choice['run']:
            return choice
        ret = np.average(air, weights=choice['conductance'])
        mixed = choice['recirc']*ret + (1.-choice['recirc'])*np.mean(outside)
        return dict(choice, supply=np.full_like(air, min(choice['setpoint'], mixed)))

    def _charge(self, t, cap, drift, gain, target, active, out, water, pressure, kind):
        recirc = 0. if kind == 'free' else self.MAX_RECIRCULATION
        sp = 285. if kind == 'cool' else 305.
        available = cap*math.sqrt(pressure/self.DESIGN_PRESSURE)
        need = (target-t-drift)*1000./np.maximum(gain, .001)
        supply = min(sp, recirc*np.mean(t)+(1.-recirc)*out)
        for _ in range(2):
            if kind == 'heat':
                flow = np.maximum(need, 0.)/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-target, .1))
            else:
                flow = np.maximum(-need, 0.)/(self.AIR_CAPACITY*np.maximum(target-supply, .1))
            damp = np.where(active, np.clip(flow/available, self.MIN_DAMPER, 1.), self.MIN_DAMPER)
            g = available*damp*self.AIR_CAPACITY
            supply = min(sp, recirc*np.average(t, weights=g)+(1.-recirc)*out)
        q = np.zeros_like(t)
        if kind == 'heat':
            limit = np.minimum(self.WATER_VALVE_CAPACITY*math.sqrt(20.)*max(water-supply, 0.),
                               g*max(self.MAX_DISCHARGE_K-supply, 0.))
            q = np.where(active, np.clip(need+g*(target-supply), 0., limit), 0.)
        return dict(run=1, setpoint=sp, recirc=recirc, pressure=pressure, damper=damp,
                    conductance=g, supply=np.full_like(t, supply), reheat=q)

    def _pulse_safe(self, path, charges, kind):
        lo, hi = self.comfort_band
        if not np.all((path >= lo+.02) & (path <= hi-.02)):
            return False
        return (np.all(path[:charges] >= lo+.25) if kind == 'cool'
                else np.all(path[:charges] <= hi-.25))

    def _cycle_cost(self, path, commands, initial, outside, water):
        energy = sum(self._energy_w(self._delivered(cmd, air, outside), air, outside, water)
                     for cmd, air in zip(commands, [initial, *path[:-1]]) if cmd['run'])
        loss = regret(deviation(path, *self.comfort_band)).sum()*.6/self.n_zones/self._electric_weight()
        return (energy+loss)/len(path)

    def _pulse(self, group, t, low, cap, out, water, normal):
        key = int(self.zone_ahu[group[0]])
        eligible = (self.plan_mode and self.start_hour+1. <= self._cur_hour < self.end_hour-1.
                    and np.all(low[group] > self.parameters['standby_minimum']+1.)
                    and np.mean(self.storage_gate[group]) >= .4)
        pending = self.cycles.pop(key, None)
        if not eligible:
            self.activity['pulse_aborts'] += int(pending is not None)
            return normal
        off = self._off(group, out)
        air = t[group]
        if pending:
            charge, n, kind = pending
            commands = ([charge] if charge is not None else []) + [off]*n
            path = self._trajectory(group, t, out, True, commands, all_arx=False)
            if self._pulse_safe(path, int(charge is not None), kind):
                if charge is not None:
                    self.cycles[key] = (None, n, kind)
                    self.activity['pulse_charge'] += 1
                    return self._delivered(charge, air, out)
                if n > 1:
                    self.cycles[key] = (None, n-1, kind)
                self.activity['pulse_coast'] += 1
                return off
            self.activity['pulse_aborts'] += 1
            return normal
        if not normal['run'] or normal['pressure'] > 240. or normal['damper'].mean() >= .30:
            return normal
        self.activity['pulse_eligible'] += 1
        drift = self._trajectory(group, t, out, True, [off], all_arx=False)[0]-air
        lo, hi = self.comfort_band
        heating = np.any(normal['reheat'] > 10.)
        if not heating and np.any(drift > .01):
            kind, active = 'cool', drift > 0.
        elif heating and np.all(air < hi-.5) and np.any(drift < -.01):
            kind, active = 'heat', drift < 0.
        else:
            return normal
        raw = self.arx_theta[group]
        gain = np.where(self.storage_gate[group], raw[:, 5]/(1.+raw[:, 1]/20.),
                        self.reference_observer.theta[group, 5])
        best_choice, best_cost = normal, math.inf
        continuous = [normal]*5
        base_path = self._trajectory(group, t, out, True, continuous, all_arx=False)
        base = {h: self._cycle_cost(base_path[:h], continuous[:h], air, out, water) for h in (2, 3, 4, 5)}
        for n in (1, 2, 3):
            desired = (n+1)*np.maximum(abs(drift), .02)
            rebound = np.where(self.storage_gate[group], np.maximum(
                0., -(raw[:, 2]+raw[:, 3]/np.maximum(raw[:, 5], .001))*desired), 0.)
            target = (np.maximum(lo+.25, hi-.05-desired-rebound) if kind == 'cool'
                      else np.minimum(hi-.25, lo+.05+desired+rebound))
            for k in (1, 2):
                for pressure in (200., 260.):
                    charge = self._charge(air, cap[group], drift, gain, air+(target-air)/k,
                                          active, out, water, pressure, kind)
                    commands = [charge]*k + [off]*n
                    path = self._trajectory(group, t, out, True, commands, all_arx=False)
                    if not self._pulse_safe(path, k, kind):
                        continue
                    cost = self._cycle_cost(path, commands, air, out, water)
                    if cost < (1.-self.pulse_saving)*base[k+n] and cost < best_cost:
                        best_choice, best_cost = charge, cost
                        self.cycles[key] = (charge if k == 2 else None, n, kind)
        if best_choice is not normal:
            self.activity['pulse_starts'] += 1
            self.activity['pulse_charge'] += 1
        return best_choice

    def _precool(self, g, t, drift, cap, out, water, normal):
        air = t[g]
        inside = np.average(air, weights=self.zone_area[g])
        floor = self.comfort_band[0]+.85
        active = air >= floor+.15
        if out > min(295.5, inside-1.5) or np.any(normal['reheat'] > 1.) or not active.any():
            return normal

        def value(choice, prediction):
            exported = np.maximum(choice['conductance']*(prediction-choice['supply'])-choice['reheat'], 0.)
            return self._energy_w(choice, air, out, water)-self.storage_credit*exported.sum()/3.5

        off = self._off(g, out)
        pred = self._trajectory(g, t, out, self.plan_mode, [normal])[0]
        best, cost = normal, value(normal, pred)
        for p in (200., 275.):
            choice = self._charge(air, cap[g], drift[g], self.theta[g, 5], np.full_like(air, 295.),
                                  active, out, water, p, 'free')
            first, coast = self._trajectory(g, t, out, self.plan_mode, [choice, off], all_arx=False)
            if (np.all(first >= floor) and np.all(coast >= self.comfort_band[0]+.55)
                    and np.all(choice['damper'][~active] == self.MIN_DAMPER)):
                score = value(choice, first)
                if score < cost:
                    best, cost = choice, score
        if best is not normal:
            self.activity['free_economizer_choices'] += 1
        return best

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        before = self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, len(self._active_q)
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        choice = normal
        if 'R5' in self.modules:
            choice = self._pulse(group, temperature, low, max_flow, outside, water, normal)
        if ('R6' in self.modules and choice is normal and self.free_cooling_day and (self.plan_mode or self.plan_soon)
                and 5.5 <= self._cur_hour <= 11. and np.any(low[group] > self.parameters['standby_minimum']+1)):
            choice = self._precool(group, temperature, free, max_flow, outside, water, normal)
        if choice is not normal:
            # V3 sized water for its provisional choice. Replace just this AHU's contribution.
            self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, size = before
            del self._active_q[size:]
            del self._active_sa[size:]
            q, sa = choice['reheat'], choice['supply']
            active = q > 10.
            self.eb_active_reheat_w += float(q.sum())
            if active.any():
                self._active_q.append(q[active])
                self._active_sa.append(sa[active])
                self.eb_req_water_k = max(self.eb_req_water_k, float(np.max(sa[active]+q[active]/(
                    self.WATER_VALVE_CAPACITY*math.sqrt(self.BOILER_TARGET_DP_BAR))+self.BOILER_HEADROOM_K)))
            self.required_water_target = max(self.required_water_target, self._required_target(
                group, temperature, free, low, max_flow, choice))
        if 'R6' in self.modules and choice['run']:
            ret = np.average(temperature[group], weights=choice['conductance'])
            mixed = choice['recirc']*ret + (1.-choice['recirc'])*outside
            self.used_cooling |= mixed > choice['setpoint']+.01
        return choice


class R1a_FlowEcon_V3Comf(RefinedPolicy):
    modules = frozenset({'M4a', 'R1a'})


class R1b_FlowEcon_ScaledComf(RefinedPolicy):
    modules = frozenset({'M4a', 'R1b'})


class R2a_WallGraphOnly(RefinedPolicy):
    modules = frozenset({'R2a'})


class R2b_DualSlabOnly(RefinedPolicy):
    modules = frozenset({'R2b'})


class R5_ActivePulseCoast(RefinedPolicy):
    modules = frozenset({'M4a', 'R5'})


class R6_SafeFreeEconPrecool(RefinedPolicy):
    modules = frozenset({'R6'})


class R7_TargetedColdPrestart(RefinedPolicy):
    modules = frozenset({'R7'})


class V4_C1_Safe(R1a_FlowEcon_V3Comf):
    """Membership selected from Stage 1 by the runner."""


class V4_C2_WithPrestart(V4_C1_Safe):
    modules = V4_C1_Safe.modules | {'R7'}


class V4_C3_FullBest(V4_C1_Safe):
    modules = V4_C1_Safe.modules | {'R2a', 'R6', 'R7'}


ISOLATED = {cls.__name__: cls for cls in (R1a_FlowEcon_V3Comf, R1b_FlowEcon_ScaledComf, R2a_WallGraphOnly,
            R2b_DualSlabOnly, R5_ActivePulseCoast, R6_SafeFreeEconPrecool, R7_TargetedColdPrestart)}
COMBINATIONS = {cls.__name__: cls for cls in (V4_C1_Safe, V4_C2_WithPrestart, V4_C3_FullBest)}


def candidate_class(name, combinations):
    if name in ISOLATED:
        return ISOLATED[name]
    modules = frozenset.union(*(ISOLATED[m].modules for m in combinations[name]))
    if len(modules & {'R1a', 'R1b'}) != 1:
        raise ValueError(f'{name} requires one comfort pricing rule')
    return type(name, (COMBINATIONS[name],), {'modules': modules})
