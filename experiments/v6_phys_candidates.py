"""Physics and boiler ablations against the frozen Task 011 C2 controller."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib

import numpy as np

from experiments.v6_candidates import V6_C2_EnsembleCalibMargin, WEIGHTS
from experiments.v6_models import features38
from policies.energy_balanced_v5 import (
    FlowSlabMpcPolicy, NeuralHybridMpcPolicy, _deviation, advisor_inputs, observer_frame, zone_features,
)

FILE_SHA = "229fa5dac3fd282da39a4eceda6876ee7854f60abc447813b6f8055f3a80e9be"
PAYLOAD_SHA = "b0d14ff2bd1041445c8d28e01dcafac086eddab7c868932a2a78158c184ec97a"


def verified_weights():
    raw = WEIGHTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILE_SHA:
        raise ValueError("Frozen V6 export changed")
    model = json.loads(raw)
    payload = zlib.decompress(base64.b64decode(model["payload"], validate=True))
    if model["sha256"] != PAYLOAD_SHA or hashlib.sha256(payload).hexdigest() != PAYLOAD_SHA:
        raise ValueError("Frozen V6 payload changed")
    return model


def _expected_regret_k(temp, c_lo, c_hi, scale):
    linear = scale * (np.logaddexp(0., (c_lo - temp) / scale) +
                      np.logaddexp(0., (temp - c_hi) / scale))
    return linear + np.maximum(_deviation(temp, c_lo, c_hi) - 5., 0.) ** 2 / 5.


class V6_D1_HolidayCoolFix(V6_C2_EnsembleCalibMargin):
    name = "V6_D1_HolidayCoolFix"
    boiler_only = False

    def __init__(self, building_meta_data, action_spec, parameters=None):
        super().__init__(building_meta_data, action_spec, parameters, weights=verified_weights())

    def _band(self, obs, t):
        # C2 calls the V5 advisor directly. Gate that call before it mutates tank state.
        before = self.steady_margin_steps
        low, high, mode = FlowSlabMpcPolicy._band(self, obs, t)
        m = self.step_meta
        if self.steady_margin_steps > before:
            weight = self.settings["calib_margin_weight"]
            err = np.minimum(self.model_error, (1-weight)*self.model_error + weight*(self.prefit_err+2*self.prefit_std))
            margin = np.clip(self.STEADY_BASE_MARGIN_K + self.STEADY_ERR_GAIN*np.clip(err, 0., .5),
                             self.STEADY_BASE_MARGIN_K, self.STEADY_MAX_MARGIN_K)
            lo, hi = self._ordered_band(self.comfort_band[0]+margin, self.comfort_band[1]-margin)
            recovery = max(1., self.parameters["recovery_steps"])
            low = np.minimum(lo, t+np.maximum(lo-t, 0.)/recovery)
            high = np.maximum(hi, t-np.maximum(t-hi, 0.)/recovery)
        outside = np.array([self._temperature(obs, i, "outside_air_temperature_sensor", 290.)
                            for i in self.outside_obs])[self.zone_ahu]
        zero = np.zeros_like(t)
        cmd = dict(outside=outside, conductance=zero, reheat=zero, supply=outside, slow=self.slow_temperature,
                   slab_fast=self.slab_fast, slab_slow=self.slab_slow)
        frame = observer_frame(self, t, cmd, self.history[-1] if self.history else None,
                               t-self.arx_observed if self.arx_observed is not None else zero, m)
        self.off_x = features38(zone_features(frame, self.forecast), m["water_k"], m["occ_total"]/max(1., self.max_obs_occ))
        prediction = self.net.dynamics(self.off_x, self.zone_ahu)
        self.off_prediction, self.off_std = prediction[:, :3], prediction[:, 3]
        self.ref_drift = frame["ref_free_drift"]
        self.arx_drift = frame["arx_pred"] - t
        self.ref_gain = self.reference_observer.theta[:, 5]
        self.arx_gain = self.arx_theta[:, 5]/(1+self.arx_theta[:, 1]/20)
        hour = m["hour"]
        soon = bool(obs[self.comfort_soon_index] > .5) if self.comfort_soon_index is not None else not self.weekend
        pre = (2. <= hour < self.start_hour and 0. < m["rem_to_start_h"] <= 4.
               and (hour < self.start_hour - 1. - 1e-4 or soon))
        if pre:
            low, high = self._advisor_band(t, outside, low, high, mode)
        if self.boiler_only:
            self._day_water_ctx = (t.copy(), outside.copy()) if mode and 72 <= round(hour*12) <= 226 else None
        self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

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
            cool_gap = hi - sa
            cool_flow = np.where(cool_gap > .10, cooling/(self.AIR_CAPACITY*np.maximum(cool_gap, .10)), 0.)
            needed = np.maximum(cool_flow,
                                np.minimum(heat_flow, water_heat/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-sa, .1))))
            full = np.clip(self.DESIGN_PRESSURE*np.max(needed/cap, axis=1)**2, 200., 2000.)
            p = np.where(pressure_mode == 1, np.maximum(200., .55*full),
                         np.where(pressure_mode == 2, 200., np.where(pressure_mode == 3, np.maximum(200., .30*full), full)))
            available = cap*np.sqrt(p[:, None]/self.DESIGN_PRESSURE)
            damper = np.clip(needed/available, self.MIN_DAMPER, 1.)
            return mixed, sa, full, p, damper, available*damper

        mode = np.zeros(len(sp), dtype=int)
        _, _, full, _, _, flow = allocate(sp, rec, inside, mode)
        mid, small = np.flatnonzero(full > 350.), np.flatnonzero(full > 250.)
        shed = np.flatnonzero(full > 450.)
        idx = np.r_[np.arange(len(sp)), mid, small, shed]
        mode = np.r_[mode, np.ones(len(mid), dtype=int), np.full(len(small), 2), np.full(len(shed), 3)]
        sp, rec = sp[idx], rec[idx]
        _, _, _, _, _, flow = allocate(sp, rec, inside, mode)
        ret = (np.einsum('ij,j->i', flow, t) / np.maximum(flow.sum(axis=1), 1e-9))
        mixed, sa, _, p, damp, flow = allocate(sp, rec, ret, mode)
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
        gr = self._gas_to_elec_ratio(self._cur_hour)
        power = fan + chiller + gr*q.sum(axis=1)
        vsdp = q/kv
        power += vsdp.sum(axis=1)*(.108/3600.)*100000.*np.minimum(vsdp.max(axis=1)**2, 20.)/.98
        shadow = self.parameters['comfort_cost']
        viol = _deviation(predicted, lo, hi)
        obj = power + shadow*(viol+2.*viol**2).sum(axis=1)
        if self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H:
            reserve = .02*(self.model_error[group] > .02)
            # Preserve intentional vacancy/standby bounds and true scheduled prestart.
            lo = np.minimum(lo, self.comfort_band[0]+reserve)
            hi = np.maximum(hi, self.comfort_band[1]-reserve)
        off = _deviation(t+self.off_prediction[group, 0], lo, hi)
        return dict(power=power, objective=obj, off_objective=shadow*(off+2.*off**2).sum(), setpoint=sp,
                    recirc=rec, pressure=p, dampers=damp, supply=sa[:, 0], mixed=mixed,
                    conductance=g, reheat=q, predicted=predicted)


class V6_D2_BoilerOnly(V6_D1_HolidayCoolFix):
    name = "V6_D2_BoilerOnly"
    boiler_only = True

    def _water_target(self):
        target = super()._water_target()
        if self._day_water_ctx is None or not self._active_q or self.eb_active_reheat_w <= 10. or target <= 310.:
            return target
        t, outside = self._day_water_ctx
        lo, hi = self.comfort_band
        m = self.step_meta
        gain, cap = self.ref_gain, m["max_flow"]
        ref = np.clip(self.ref_drift, -5., 5.)
        heat = np.maximum(lo-t, 0.)/np.maximum(gain*.45*cap*1.2072*np.maximum(308.15-t, 1.)+ref, .04)
        cool = np.maximum(t-hi, 0.)/np.maximum(gain*.45*cap*1.2072*np.maximum(t-285., 1.)-ref, .04)
        off, sigma, coast = self.off_prediction.T
        x = advisor_inputs(t, lo, hi, self.slab_fast, self.slab_slow, outside, ref, off, sigma, 6*self.ref_drift+coast,
                           np.maximum(heat, cool), (np.maximum(self.zone_area, 1.), self.zone_ua, cap, gain),
                           self.forecast, (m["hod_sin"], m["hod_cos"], np.clip(m["rem_to_start_h"]/4, 0, 1),
                           np.clip(m["rem_to_end_h"]/13, 0, 1), 0., 1., float(self.weekend),
                           m["occ_total"]/max(1, self.max_obs_occ), self.morning_zero_steps/6,
                           (m["water_k"]-330)/20, self._gas_to_elec_ratio(m["hour"])))
        _, _, boiler = self.net.advice(np.column_stack((x, self.off_std)), self.zone_ahu, "day")
        shift, logit = .5*boiler[0], boiler[1]
        q, sa = np.concatenate(self._active_q), np.concatenate(self._active_sa)
        floor = np.clip(np.max(sa+q/(self.WATER_VALVE_CAPACITY*math.sqrt(self.DRAIN_MAX_DP_BAR))+2), 310, 350)
        available = self.TANK_CAP_J_PER_K*max(0., self.water_target_observed-floor)
        rem = m["rem_to_end_h"]
        remaining = max(self.eb_active_reheat_w, self._ema_reheat_w)*max(0., rem*3600-300)
        warming = self.forecast[3]
        gap = np.mean(self.current_air)-np.mean(self._outside_samples)
        factor = np.clip((gap-warming)/max(gap, 2.), .55, 1.)
        if ((rem <= 5 and warming > 1 and self.water_target_observed > floor+1
             and available >= self.DRAIN_ENERGY_RATIO*remaining*factor)
            or (rem <= 6 and warming > 0 and logit > math.log(.7/.3) and available >= self.DRAIN_ENERGY_RATIO*remaining)):
            self.tank_drain_steps += 1
            target = 310.
        else:
            floor = np.clip(np.max(sa+q/(self.WATER_VALVE_CAPACITY*math.sqrt(self.MIN_ACTIVE_DP_BAR))+2), 310, 350)
            target = float(np.clip(target+shift, floor, 350))
        self.held_water_target = target
        return target


class V6_D3_PhysShadow_k4(V6_D1_HolidayCoolFix):
    name = "V6_D3_PhysShadow_k4"
    phys_kappa = 4.
    neural_top4 = False

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        data = super()._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        occupied_band = (self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H
                         and float(np.min(low[group])) > self.parameters["standby_minimum"]+1.)
        if not occupied_band:
            return data
        t = temperature[group]
        c_lo = self.comfort_band[0] + np.maximum(low[group]-self._base_band_low[group], 0.)
        c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group]-high[group], 0.)
        base_sigma = .015 + .5*self.prefit_err[group]
        scale = .5513288954217921*np.clip(base_sigma+1.5*self.prefit_std[group], .015, .25)
        scale_off = .5513288954217921*np.clip(base_sigma+1.5*self.off_std[group], .015, .25)
        shadow = self.phys_kappa * (.12/max(self.n_zones*self._electric_weight(), 1e-12))
        obj = data["power"] + shadow*_expected_regret_k(data["predicted"], c_lo, c_hi, scale).sum(axis=1)
        data["objective"] = obj
        data["off_objective"] = float(shadow*_expected_regret_k(t+self.off_prediction[group, 0], c_lo, c_hi, scale_off).sum())
        if self.neural_top4:
            winner = obj.argmin()
            on = obj[winner] < data["off_objective"]
            coil = data["reheat"][winner].sum()
            chiller = data["conductance"][winner].sum()*max(0., data["mixed"][winner]-data["supply"][winner])/3.5
            if self.step_meta["hour"] < 9. or (on and (min(chiller, coil) > 10. or data["pressure"][winner] > 350.)):
                top = np.argsort(obj, kind="stable")[:4]
                pred = self._next(group, t, data["conductance"][top], data["supply"][top, None], data["reheat"][top])
                adjusted = data["power"][top] + shadow*_expected_regret_k(pred, c_lo, c_hi, scale).sum(axis=1)
                obj[:] = np.nextafter(adjusted.max(), np.inf)
                obj[top], data["predicted"][top] = adjusted, pred
        return data


class V6_D4_PhysShadow_k2p5(V6_D3_PhysShadow_k4):
    name = "V6_D4_PhysShadow_k2p5"
    phys_kappa = 2.5


class V6_D5_PhysShadow_k1p5(V6_D3_PhysShadow_k4):
    name = "V6_D5_PhysShadow_k1p5"
    phys_kappa = 1.5


class V6_D6_PhysShadow_k2p5_Boiler(V6_D4_PhysShadow_k2p5, V6_D2_BoilerOnly):
    name = "V6_D6_PhysShadow_k2p5_Boiler"


class V6_D7_PhysShadow_k2p5_NeuralTop4(V6_D6_PhysShadow_k2p5_Boiler):
    name = "V6_D7_PhysShadow_k2p5_NeuralTop4"
    neural_top4 = True


C2 = V6_C2_EnsembleCalibMargin.name
D_VARIANTS = {cls.name: cls for cls in (
    V6_D1_HolidayCoolFix, V6_D2_BoilerOnly, V6_D3_PhysShadow_k4, V6_D4_PhysShadow_k2p5,
    V6_D5_PhysShadow_k1p5, V6_D6_PhysShadow_k2p5_Boiler, V6_D7_PhysShadow_k2p5_NeuralTop4,
)}
VARIANTS = {"V5_Ref": NeuralHybridMpcPolicy, C2: V6_C2_EnsembleCalibMargin, **D_VARIANTS}
