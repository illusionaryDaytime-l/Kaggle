"""Episode-local V4 ablations. Each switch changes only its named intervention."""
from __future__ import annotations

from collections import Counter, deque
import math
import re

import numpy as np

from policies.energy_balanced_v3 import (
    ArcticWaterBalancedPolicy, EnergyBalancedAdaptivePolicy, storage_temperature_step,
)


def deviation(t, low, high):
    return np.maximum(low - t, 0.) + np.maximum(t - high, 0.)


def regret(dev):
    return np.where(dev <= 5., dev / 5., 1. + ((dev - 5.) / 5.) ** 2)


def wall_neighbors(zone_map, zone_ids, groups, area):
    """Label 4-connected interior runs in row-major order; count wall crossings."""
    n = len(area)
    weights = np.zeros((n, n))
    grid = np.asarray(zone_map)
    if grid.ndim == 2 and grid.size <= 5_000_000:
        labels = np.full(grid.shape, -1, dtype=np.int32)
        parents = []

        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        for y, row in enumerate(grid):
            edges = np.flatnonzero(np.diff(np.r_[False, row == 0, False]))
            for left, right in edges.reshape(-1, 2):
                above = np.unique(labels[y - 1, left:right]) if y else []
                roots = [root(i) for i in above if i >= 0]
                label = min(roots) if roots else len(parents)
                if not roots:
                    parents.append(label)
                for i in roots:
                    parents[i] = label
                labels[y, left:right] = label
        roots = [root(i) for i in range(len(parents))]
        components = sorted(set(roots))
        numbers = [re.search(r'(\d+)$', str(z)) for z in zone_ids]
        if len(components) == n and all(numbers):
            order = np.argsort([int(m.group(1)) for m in numbers])
            mapping = dict(zip(components, order))
            inside = labels >= 0
            labels[inside] = np.asarray([mapping[i] for i in roots])[labels[inside]]
            for room, wall in ((labels, grid), (labels.T, grid.T)):
                for width in (1, 2):
                    left, right = room[:, :-width-1], room[:, width+1:]
                    between = wall[:, 1:-width] == 1
                    if width == 2:
                        between &= wall[:, 2:-1] == 1
                    valid = between & (left >= 0) & (right >= 0) & (left != right)
                    np.add.at(weights, (left[valid], right[valid]), 1)
                    np.add.at(weights, (right[valid], left[valid]), 1)
    for group in groups:
        empty = group[weights[group].sum(axis=1) == 0]
        weights[np.ix_(empty, group)] = area[group]
    empty = np.flatnonzero(weights.sum(axis=1) == 0)
    weights[empty, empty] = 1.
    return weights / weights.sum(axis=1, keepdims=True)


class ThermalMpcOptimalPolicy(ArcticWaterBalancedPolicy):
    """Shared hooks for paired experiments, with opt-in interventions."""
    modules = frozenset()
    continuation = 6.
    pulse_saving = .08
    preheat_cost_margin = 1.15
    storage_credit = .55
    coast_saving = .10
    slab_forgetting = .995

    def reset(self):
        super().reset()
        self.activity = Counter()
        self.vacancy_weight = 1.
        self.end_steps = 0
        self.weekend = False
        self.slab_fast = self.slab_slow = None
        self.slab_alpha = np.full(self.n_zones, .5)  # fitted fast-node mixture
        self.slab_cross = np.full(self.n_zones, .01)
        self.slab_square = np.full(self.n_zones, .02)
        if 'M2' in self.modules:
            if not hasattr(self, 'neighbor_weights'):
                self.neighbor_weights = wall_neighbors(self.metadata.get('zone_map'), self.zone_ids,
                                                       self.groups, self.zone_area)
            self.reference_observer._group_temperature = self._group_temperature
        self.weather_history = deque(maxlen=288)
        self.prev_day_max_tout = -math.inf
        self.prev_day_cooling_steps = 0
        self.free_cooling_day = self.used_cooling = False
        self.cycles = {}

    @property
    def VACANCY_MIN_EMPTY_STEPS(self):
        if 'M1' in self.modules and max(self.n_zones, self.max_obs_occ) >= 60:
            return math.inf
        return 2

    def _group_temperature(self, temperature):
        if 'M2' in self.modules and hasattr(self, 'neighbor_weights'):
            return np.einsum('ij,j->i', self.neighbor_weights, temperature)
        return super()._group_temperature(temperature)

    def _learn(self, observed):
        if 'M2' in self.modules:
            if self.slab_fast is None:
                self.slab_fast = observed.copy()
                self.slab_slow = observed.copy()
            if len(self.history) >= 2 and self.previous_observed is not None:
                applied = self.history[-2]  # delayed sensor pair, as in V3 RLS
                ref = self.reference_observer
                old = self.previous_observed
                x = ref._features(old, applied['outside'], applied['mode'], applied['slab_slow'])
                base = (ref.theta[:, :5] * x).sum(axis=1) + ref.residual
                slope = ref.theta[:, 2] * (applied['slab_fast'] - applied['slab_slow']) / 5.
                off = (applied['conductance'] == 0) & (abs(slope) > 1e-5)
                target = np.clip(observed - old - base, -2., 2.)
                self.slab_cross[off] = self.slab_forgetting*self.slab_cross[off] + slope[off]*target[off]
                self.slab_square[off] = self.slab_forgetting*self.slab_square[off] + slope[off]**2
                self.slab_alpha = np.clip(self.slab_cross / self.slab_square, 0., 1.)
                self.activity['slab_fit_zone_steps'] += int(off.sum())
            self.slow_temperature = self.slab_slow + self.slab_alpha * (self.slab_fast - self.slab_slow)
        super()._learn(observed)

    def get_action(self, obs):
        if 'M5' in self.modules:
            out = np.mean([self._temperature(obs, i, 'outside_air_temperature_sensor', 290.)
                           for i in self.outside_obs])
            self.prev_day_max_tout = max((v for v, _ in self.weather_history), default=-math.inf)
            self.prev_day_cooling_steps = sum(c for _, c in self.weather_history)
            rising = (6 <= len(self.weather_history) < 288 and out >= 292.
                      and out - self.weather_history[-6][0] >= .5)
            self.free_cooling_day = self.prev_day_max_tout >= 298.5 or self.prev_day_cooling_steps >= 24 or rising
            self.used_cooling = False
        action = super().get_action(obs)
        if 'M2' in self.modules:
            self.history[-1].update(slab_fast=self.slab_fast.copy(), slab_slow=self.slab_slow.copy())
            self.slab_fast += (self.current_air - self.slab_fast) / 12.
            self.slab_slow += (self.current_air - self.slab_slow) / 60.
            self.slow_temperature = self.slab_slow + self.slab_alpha * (self.slab_fast - self.slab_slow)
        if 'M5' in self.modules:
            self.weather_history.append((float(out), int(self.used_cooling)))
        return action

    def _electric_weight(self):
        h = int(self._cur_hour) % 24
        ce = .16 if self.weekend else self._ELEC_PRICE_USD_KWH[h]
        ke = self._ELEC_CARBON_KG_KWH[h]
        return .2 / self.num_ahus * (
            ce / (ce*self._E_SCALE_PER_AHU + self._GAS_PRICE_USD_KWH*self._G_SCALE_PER_AHU)
            + ke / (ke*self._E_SCALE_PER_AHU + self._GAS_CARBON_KG_KWH*self._G_SCALE_PER_AHU))

    def _gas_to_elec_ratio(self, hour):
        if not self.weekend:
            return super()._gas_to_elec_ratio(hour)
        ke = self._ELEC_CARBON_KG_KWH[int(hour) % 24]
        ep = .16*self._E_SCALE_PER_AHU + self._GAS_PRICE_USD_KWH*self._G_SCALE_PER_AHU
        ec = ke*self._E_SCALE_PER_AHU + self._GAS_CARBON_KG_KWH*self._G_SCALE_PER_AHU
        return (self._GAS_PRICE_USD_KWH/ep + self._GAS_CARBON_KG_KWH/ec) / (.16/ep + ke/ec)

    def _one_step(self):
        return .6 / (5.*self.n_zones * max(self._electric_weight(), 1e-12))

    def _band(self, obs, temperature):
        self.current_air = temperature
        if 'M1' in self.modules:
            sine, cosine = (self.field_index.get('dow_' + k + '_000') for k in ('sin', 'cos'))
            if sine is not None and cosine is not None and np.isfinite(obs[[sine, cosine]]).all():
                self.weekend = round(math.atan2(obs[sine], obs[cosine])*7/(2*math.pi)) % 7 >= 5
        # Start M3 from the original ramp/arrival guard before V3's capped override.
        if 'M3' in self.modules:
            low, high, mode = EnergyBalancedAdaptivePolicy._band(self, obs, temperature)
            if not mode:
                low, high = self._prestart(obs, temperature, low, high)
        else:
            low, high, mode = super()._band(obs, temperature)
        self.vacancy_weight = 1.
        if ('M1' in self.modules and mode and self.occupancy_index is not None
                and obs[self.occupancy_index] == 0 and 0 <= self._cur_hour-self.start_hour < .5):
            k = max(0, self.morning_zero_steps - 1)
            n = max(self.max_obs_occ, self.n_zones)
            if k:
                likelihood = .9615 * (35./36.) ** (k*n)
                posterior = likelihood / (likelihood + .0385)
                if n >= 60 and posterior < .08:
                    low, high, _ = self._standby_band(mode)
                    self.activity['bayes_standby_steps'] += 1
                self.vacancy_weight = max(.15, posterior * (1.-(35./36.)**n))
        remaining = int(round((self.end_hour-self._cur_hour)*12))
        self.end_steps = remaining-1 if 'M6' in self.modules and mode and 2 <= remaining <= 18 else 0
        if 0 < self.end_steps <= 6:
            frac = self.end_steps / 6.
            low -= (1.-frac)*np.maximum(low-self.comfort_band[0], 0.)
            high += (1.-frac)*np.maximum(self.comfort_band[1]-high, 0.)
        low, high = self._ordered_band(low, high)
        return low, high, mode

    def _prestart(self, obs, t, low, high):
        soon = self.plan_soon
        rem = ((self.start_hour-self._cur_hour) % 24 if soon else
               self._hours_until_next_weekday_start(obs, self._cur_hour))
        if not 0 < rem <= 5.5:
            return low, high
        m = max(1, round(rem*12))
        if m == 1 and soon:
            return low, high
        lo, hi = self.comfort_band[0]+.1, self.comfort_band[1]-.1
        outside = np.array([self._temperature(obs, i, 'outside_air_temperature_sensor', 290.)
                            for i in self.outside_obs])[self.zone_ahu]
        cap = np.full(self.n_zones, 2.)
        valid = self.zone_flow_obs >= 0
        f = obs[self.zone_flow_obs[valid]]
        cap[valid] = np.clip(np.where(np.isfinite(f) & (f > 0), f, 2.), .01, 100.)
        theta = self.arx_theta
        scale = np.maximum(1.+theta[:, 1]/20., .25)
        ref = np.maximum(self.theta[:, 5], .02)
        dc = (theta[:, 5]+theta[:, 3]) / (scale*np.maximum(1.-theta[:, 2], .10))
        gain = np.where(self.storage_gate & np.isfinite(dc), np.clip(dc, .05*ref, 2.5*ref), .45*ref)
        mid = .5*(t+np.clip(t, lo, hi))
        drift = self._free_drift(mid, outside, False)
        mix = .7*self._group_temperature(mid)+.3*outside
        hot_flow = np.minimum(cap*(.6 if soon else 1.), self.WATER_VALVE_CAPACITY*math.sqrt(18.)
                              *np.maximum(self.PREHEAT_TANK_TARGET_K-mix, 0.)
                              /(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-mix, 1.)))
        lift = np.maximum(.04, gain*hot_flow*self.AIR_CAPACITY*(self.MAX_DISCHARGE_K-mid)/1000.+drift)
        cool = np.maximum(.04, gain*.5*cap*self.AIR_CAPACITY*(mid-287.)/1000.-drift)
        deficit = np.maximum(lo-t, 0.)
        req_h, req_c = deficit/lift, np.maximum(t-hi, 0.)/cool
        if soon:
            buffer = np.where(self.slab_alpha < .4, 3, 2) if 'M2' in self.modules else np.where(
                theta[:, 2] > .75, 3, 2)
            wait = (m > 2) & (m > np.maximum(req_h, req_c) + buffer)
            if 'M2' in self.modules and np.any(wait):
                for group in self.groups:
                    if len(group) and wait[group].any():
                        coast = self._predict_multistep_off(group, t, outside[group], False, 2)[-1]
                        wait[group] &= m-2 > np.maximum(np.maximum(lo-coast, 0.)/lift[group],
                                                        np.maximum(coast-hi, 0.)/cool[group])
            self.activity['deferred_zone_steps'] += int(wait.sum())
            goal_lo = np.minimum(lo, t + deficit/m + .1)
            goal_hi = np.maximum(hi, t - np.maximum(t-hi, 0.)/m - .1)
            return (np.where(wait, self.parameters['standby_minimum'], np.maximum(low, goal_lo)),
                    np.where(wait, self.parameters['standby_maximum'], np.minimum(high, goal_hi)))
        short = np.maximum(deficit - m*lift, 0.)
        duration = np.minimum(24, np.ceil(short/np.maximum(lift, .05))).astype(int)
        if not duration.any():
            return low, high
        steps = np.arange(duration.max())[:, None]
        gap = np.maximum(short-steps*lift, 0.)
        saved = .6/self.n_zones * ((regret(gap)-regret(np.maximum(gap-lift, 0.)))
                                  * (steps < duration)).sum(axis=0)
        extra_wsteps = self.zone_ua*lift*m + .3*hot_flow*self.AIR_CAPACITY*np.maximum(t-outside, 0.)
        cost = self._electric_weight()*self._gas_to_elec_ratio(self._cur_hour)*extra_wsteps
        urgent = (1.05*req_h >= m) & (saved > self.preheat_cost_margin*cost)
        if urgent.any():
            self._early_preheat_active = self._early_tank_preheat = True
            self.early_prestart_steps += 1
            low = np.where(urgent, np.maximum(low, np.minimum(lo, t+deficit/m+.15)), low)
        return low, high

    def _operating_points(self, group, temperature, high, outside):
        sp, rec = super()._operating_points(group, temperature, high, outside)
        if 'M1' in self.modules:
            inside = np.average(temperature[group], weights=self.zone_area[group])
            if outside < inside:
                targets = np.unique(sp)
                ratios = np.unique(np.clip((targets-outside)/max(inside-outside, 1e-6), 0., self.MAX_RECIRCULATION))
                sp, rec = np.r_[sp, np.full(len(ratios), 305.)], np.r_[rec, ratios]
        return sp, rec

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        exact, multi = 'M1' in self.modules, 'M4a' in self.modules
        if not (exact or multi or self.end_steps):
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
        if multi:
            mid, small = np.flatnonzero(full > 350.), np.flatnonzero(full > 250.)
            idx = np.r_[np.arange(len(sp)), mid, small]
            mode = np.r_[mode, np.ones(len(mid), dtype=int), np.full(len(small), 2)]
            sp, rec = sp[idx], rec[idx]
            _, _, _, _, _, flow = allocate(sp, rec, inside, mode)
        ret = (np.einsum('ij,j->i', flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) if exact else inside
        mixed, sa, _, p, damp, flow = allocate(sp, rec, ret, mode)
        if exact:
            # The second allocation fixes actual flow. Price and log the SAT delivered by it.
            mixed = rec*(np.einsum('ij,j->i', flow, t) / np.maximum(flow.sum(axis=1), 1e-9)) + (1.-rec)*outside
            sa = np.minimum(mixed, sp)[:, None]
        g = flow*self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY*np.maximum(water-sa, .5)
        q = np.minimum(np.maximum(heat+g*(lo-sa), 0.), np.minimum(
            g*np.maximum(self.MAX_DISCHARGE_K-sa, 0.), self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)))
        if multi:
            throttle = np.flatnonzero(np.max(q/kv, axis=1) > math.sqrt(10.))
            if throttle.size:
                idx = np.r_[np.arange(len(p)), throttle]
                q = np.vstack((q, np.minimum(q[throttle], math.sqrt(10.)*kv[throttle])))
                sp, rec, mixed, sa, p, damp, g, kv = (v[idx] for v in (sp, rec, mixed, sa, p, damp, g, kv))
        predicted = (t+d+gain*(g*sa+q)/1000.)/(1.+gain*g/1000.)
        flow_sum = g.sum(axis=1)/self.AIR_CAPACITY
        fan = flow_sum*p*(2.-rec)/.9
        chiller = flow_sum*self.AIR_CAPACITY*np.maximum(mixed-sa[:, 0], 0.)/3.5
        gr = self._gas_to_elec_ratio(self._cur_hour) if exact else self.parameters['gas_cost_ratio']
        power = fan + chiller + gr*q.sum(axis=1)
        if exact or multi:
            vsdp = q/kv
            power += vsdp.sum(axis=1)*(.108/3600.)*100000.*np.minimum(vsdp.max(axis=1)**2, 20.)/.98
        shadow = self.parameters['comfort_cost']
        if exact or multi or self.end_steps:
            multiplier = min(self.continuation, (1.-.9**self.end_steps)/.1) if self.end_steps else self.continuation
            shadow = self._one_step()*multiplier*self.vacancy_weight
        viol = deviation(predicted, lo, hi)
        obj = power + shadow*(viol+2.*viol**2).sum(axis=1)
        if multi and self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H:
            reserve = .02*(self.model_error[group] > .02)
            # Preserve intentional vacancy/standby bounds and true scheduled prestart.
            lo = np.minimum(lo, self.comfort_band[0]+reserve)
            hi = np.maximum(hi, self.comfort_band[1]-reserve)
        off = deviation(t+d, lo, hi)
        return dict(objective=obj, off_objective=shadow*(off+2.*off**2).sum(), setpoint=sp,
                    recirc=rec, pressure=p, dampers=damp, supply=sa[:, 0], mixed=mixed,
                    conductance=g, reheat=q, predicted=predicted)

    def _off(self, group, outside):
        return dict(run=0, setpoint=305., pressure=0., recirc=self.MAX_RECIRCULATION,
                    conductance=np.zeros(len(group)), damper=np.full(len(group), self.MIN_DAMPER),
                    supply=np.full(len(group), outside), reheat=np.zeros(len(group)))

    def _trajectory(self, group, t0, outside, mode, commands, *, all_arx=False):
        """Roll air, previous input, air increment and both slab states without updating the observer."""
        g = group
        air = self.current_air.copy()
        air[g] = t0[g] if np.shape(t0) == (self.n_zones,) else t0
        delta = air[g]-self.arx_observed[g] if self.arx_observed is not None else np.zeros(len(g))
        last = self.history[-1] if self.history else None
        previous = ({k: last[k][g] for k in ('conductance', 'supply', 'reheat')}
                    if last else self._off(g, np.mean(outside)))
        graph = 'M2' in self.modules
        fast = self.slab_fast.copy() if graph else self.slow_temperature.copy()
        slow = self.slab_slow.copy() if graph else self.slow_temperature.copy()
        qualified = self.storage_gate[g] | all_arx
        ref = self.reference_observer
        outside_all = np.full(self.n_zones, np.mean(outside))
        outside_all[g] = outside
        result = []
        for command in commands:
            t = air[g]
            arx = storage_temperature_step(t, delta, previous['conductance'], previous['supply'],
                                           previous['reheat'], command['conductance'], command['supply'],
                                           command['reheat'], outside, mode, self.arx_theta[g], self.arx_residual[g])
            if not np.all(qualified):
                slab = slow+self.slab_alpha*(fast-slow) if graph else slow
                x = ref._features(air, outside_all, mode, slab)
                drift = np.clip((ref.theta[g, :5]*x[g]).sum(axis=1)+ref.residual[g], -5., 5.)
                gain = np.maximum(ref.theta[g, 5], .001)/1000.
                arx = np.where(qualified, arx,
                               (t+drift+gain*(command['conductance']*command['supply']+command['reheat']))
                               /(1.+gain*command['conductance']))
            if graph:
                fast += (air-fast)/12.
                slow += (air-slow)/60.
            else:
                slow += (air-slow)/48.
            delta = arx-t
            air[g] = arx
            previous = command
            result.append(arx)
        return np.asarray(result)

    def _predict_multistep_off(self, group, T0, outside, mode, horizon):
        off = self._off(group, float(np.mean(outside)))
        return self._trajectory(group, T0, outside, mode, [off]*int(horizon))

    def _energy_w(self, choice, t, outside, water):
        if not choice['run']:
            return 0.
        g, q = choice['conductance'], choice['reheat']
        r, p = choice['recirc'], choice['pressure']
        mixed = r*np.average(t, weights=g)+(1.-r)*outside
        vs = q/(self.WATER_VALVE_CAPACITY*np.maximum(water-choice['supply'], .5))
        return (g.sum()/self.AIR_CAPACITY*p*(2.-r)/.9
                + g.sum()*max(mixed-choice['setpoint'], 0.)/3.5
                + vs.sum()*(.108/3600.)*100000.*min(vs.max()**2, 20.)/.98
                + q.sum()*self._gas_to_elec_ratio(self._cur_hour))

    def _forced_choice(self, t, cap, drift, gain, target, outside, water, pressure, kind):
        rec = 0. if kind == 'free' else self.MAX_RECIRCULATION
        sp = 285. if kind == 'cool' else 305.
        available = cap*math.sqrt(pressure/self.DESIGN_PRESSURE)
        need = (target-t-drift)*1000./np.maximum(gain, .001)
        sa = min(sp, rec*np.mean(t)+(1-rec)*outside)
        for _ in range(2):
            if kind == 'heat':
                needed = np.maximum(need, 0.) / (self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-target, .1))
            else:
                needed = np.maximum(-need, 0.) / (self.AIR_CAPACITY*np.maximum(target-sa, .1))
            damper = np.clip(needed/available, self.MIN_DAMPER, 1.)
            if kind == 'free':
                damper = np.where(t <= self.comfort_band[0]+.4, self.MIN_DAMPER, damper)
            g = available*damper*self.AIR_CAPACITY
            sa = min(sp, rec*np.average(t, weights=g)+(1-rec)*outside)
        q = np.zeros_like(t)
        if kind == 'heat':
            q = np.clip(need+g*(target-sa), 0., np.minimum(
                self.WATER_VALVE_CAPACITY*math.sqrt(20.)*max(water-sa, 0.),
                g*max(self.MAX_DISCHARGE_K-sa, 0.)))
        return dict(run=1, setpoint=sp, recirc=rec, pressure=pressure, damper=damper,
                    conductance=g, supply=np.full_like(t, sa), reheat=q)

    def _precool(self, g, t, free, low, cap, out, water, normal):
        inside = np.average(t[g], weights=self.zone_area[g])
        floor = self.comfort_band[0]+.2
        if (out > min(294.5, inside-2.) or np.any(normal['reheat'] > 1.)
                or np.any(t[g]+free[g] < low[g]) or not np.any(t[g] > floor+.2)):
            return normal
        def value(choice, prediction):
            # Incremental heat exported across the zone boundary, common 300 s interval.
            removed = np.maximum(choice['conductance']*(prediction-choice['supply'])-choice['reheat'], 0.)
            return self._energy_w(choice, t[g], out, water) - self.storage_credit*removed.sum()/3.5
        base = self._trajectory(g, t, out, self.plan_mode, [normal])[0]
        best, cost = normal, value(normal, base)
        for p in (200., 275., 350.):
            candidate = self._forced_choice(t[g], cap[g], free[g], self.theta[g, 5],
                                            np.full(len(g), floor+.2), out, water, p, 'free')
            pred = self._trajectory(g, t, out, self.plan_mode, [candidate])[0]
            score = value(candidate, pred)
            if np.all(pred >= floor) and score < cost:
                best, cost = candidate, score
        if best is not normal:
            self.activity['free_economizer_choices'] += 1
        return best

    def _pulse(self, group, t, free, low, high, cap, out, water, normal):
        key = int(self.zone_ahu[group[0]])
        off = self._off(group, out)
        lo, hi = self.comfort_band
        qualified = np.all(self.storage_gate[group] & (self.storage_prefit_error[group] < .04))
        service = self.plan_mode and self.start_hour+1 <= self._cur_hour < self.end_hour-1.5
        if not (qualified and service and np.all(low[group] > self.parameters['standby_minimum']+1)):
            self.cycles.pop(key, None)
            return normal
        stored = self.cycles.get(key)
        if stored:
            charge, coast = stored
            if charge is not None:
                # Recompute delivered SAT for the observed return during the second charge.
                charge = charge.copy()
                r = charge['recirc']
                mixed = r*np.average(t[group], weights=charge['conductance'])+(1.-r)*out
                charge['supply'] = np.full(len(group), min(charge['setpoint'], mixed))
            command = charge if charge is not None else off
            path = self._trajectory(group, t, out, True, ([charge] if charge is not None else [])+[off]*coast)
            if np.all((path >= lo-.02) & (path <= hi+.02)):
                if charge is None:
                    coast -= 1
                if coast:
                    self.cycles[key] = None, coast
                else:
                    self.cycles.pop(key)
                self.activity['pulse_charge' if charge else 'pulse_coast'] += 1
                return command
            self.cycles.pop(key)
            self.activity['pulse_aborts'] += 1
            return normal
        if (not normal['run'] or normal['pressure'] > 280. or normal['damper'].mean() >= .35
                or (np.any(t[group]+free[group] < low[group]) and np.any(t[group]+free[group] > high[group]))):
            return normal
        drift = self._predict_multistep_off(group, t, out, True, 1)[0]-t[group]
        if np.all(drift > 0.) and not np.any(normal['reheat'] > 10.):
            kind = 'cool'
        elif np.all(drift < 0.) and np.any(normal['reheat'] > 10.):
            kind = 'heat'
        else:
            return normal
        raw = self.arx_theta[group]
        gain = raw[:, 5]/(1.+raw[:, 1]/20.)
        best_cost = (1.-self.pulse_saving)*self._energy_w(normal, t[group], out, water)
        best = normal
        for n in (2, 4, 6):
            desired = (n+1)*np.maximum(abs(drift), .02)
            # First OFF increment after removing the charging input, including both ARX lags.
            rebound = np.maximum(0., -(raw[:, 2]+raw[:, 3]/np.maximum(raw[:, 5], .001))*desired)
            target = (np.maximum(lo+.3, hi-.05-desired-rebound) if kind == 'cool'
                      else np.minimum(hi-.3, lo+.05+desired+rebound))
            for k in (1, 2):
                intermediate = t[group]+(target-t[group])/k
                charge = self._forced_choice(t[group], cap[group], drift, gain, intermediate, out, water, 300., kind)
                commands = [charge]*k+[off]*n
                path = self._trajectory(group, t, out, True, commands, all_arx=True)
                if not np.all((path >= lo-.02) & (path <= hi+.02)):
                    continue
                incident = [t[group], *path[:k-1]]
                power = sum(self._energy_w(charge, air, out, water) for air in incident)
                loss = regret(deviation(path, lo, hi)).sum()*.6/self.n_zones/self._electric_weight()
                cost = (power+loss)/(k+n)
                if cost < best_cost:
                    best, best_cost = charge, cost
                    self.cycles[key] = (charge if k == 2 else None), n
        if best is not normal:
            self.activity['pulse_starts'] += 1
            self.activity['pulse_charge'] += 1
        return best

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        before = self.eb_active_reheat_w, self.eb_req_water_k, self.required_water_target, len(self._active_q)
        normal = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        choice = normal
        if 'M4b' in self.modules:
            choice = self._pulse(group, temperature, free, low, high, max_flow, outside, water, normal)
        if ('M5' in self.modules and choice is normal and self.free_cooling_day and (self.plan_mode or self.plan_soon)
                and self.start_hour-.5 <= self._cur_hour <= self.start_hour+5.5
                and np.any(low[group] > self.parameters['standby_minimum']+1)):
            choice = self._precool(group, temperature, free, low, max_flow, outside, water, choice)
        if self.end_steps and self.end_steps <= 6 and normal['run'] and self.history:
            off = self._off(group, outside)
            path = self._trajectory(group, temperature, outside, True, [off]*self.end_steps, all_arx=True)
            cost = regret(deviation(path, *self.comfort_band)).sum()*.6/self.n_zones
            keep = self.end_steps*self._electric_weight()*self._energy_w(normal, temperature[group], outside, water)
            if np.isfinite(cost) and cost < (1.-self.coast_saving)*keep:
                choice = off
                self.activity['eod_coast'] += 1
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
        if 'M5' in self.modules and choice['run']:
            ret = np.average(temperature[group], weights=choice['conductance'])
            mixed = choice['recirc']*ret + (1.-choice['recirc'])*outside
            self.used_cooling |= mixed > choice['setpoint']+.01
        return choice


B0_V3 = ArcticWaterBalancedPolicy


class M1_ExactFlowEcon(ThermalMpcOptimalPolicy):
    modules = frozenset(['M1'])


class M2_GraphTwoNode(ThermalMpcOptimalPolicy):
    modules = frozenset(['M2'])


class M3_UnifiedPrestart(ThermalMpcOptimalPolicy):
    modules = frozenset(['M3'])


class M4a_MultiP_EconOff(ThermalMpcOptimalPolicy):
    modules = frozenset(['M4a'])


class M4b_PulseCoast(M4a_MultiP_EconOff):
    modules = frozenset(['M4a', 'M4b'])


class M5_FreeEconPrecool(ThermalMpcOptimalPolicy):
    modules = frozenset(['M5'])


class M6_EodHorizonMpc(ThermalMpcOptimalPolicy):
    modules = frozenset(['M6'])


class C1_CleanCombo(ThermalMpcOptimalPolicy):
    modules = frozenset(['M1', 'M2', 'M3', 'M4a', 'M5', 'M6'])


class C2_FullBestCombo(C1_CleanCombo):
    modules = C1_CleanCombo.modules | {'M4b'}


ISOLATED = {cls.__name__: cls for cls in (M1_ExactFlowEcon, M2_GraphTwoNode, M3_UnifiedPrestart,
            M4a_MultiP_EconOff, M4b_PulseCoast, M5_FreeEconPrecool, M6_EodHorizonMpc)}
VARIANTS = {'B0_V3': B0_V3, **ISOLATED, 'C1_CleanCombo': C1_CleanCombo, 'C2_FullBestCombo': C2_FullBestCombo}


def candidate_class(name, combinations=None):
    cls = VARIANTS[name]
    if not combinations or name not in combinations:
        return cls
    members = combinations[name]
    modules = frozenset().union(*(ISOLATED[m].modules for m in members))
    return type(name, (cls,), {'modules': modules, **combo_settings(name, combinations)})


def combo_settings(name, combinations):
    """Predeclared conservative interaction test if the two memberships coincide."""
    if name != 'C2_FullBestCombo' or combinations.get(name) != combinations.get('C1_CleanCombo'):
        return {}
    knobs = {'M1': ('continuation', 5.), 'M4a': ('continuation', 5.), 'M6': ('coast_saving', .15),
             'M3': ('preheat_cost_margin', 1.25), 'M5': ('storage_credit', .45),
             'M2': ('slab_forgetting', .99)}
    for member, (key, value) in knobs.items():
        if any(n.split('_')[0] == member for n in combinations[name]):
            return {key: value}
    return {}
