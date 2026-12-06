"""Colab-only V6 runtime candidates, kept separate until the score gate passes."""
from __future__ import annotations

import ctypes
import glob
import importlib
import json
import math
import os
import sys


def _limit_blas_threads_to_1():
    """Cap BLAS in-process, including NumPy runtimes loaded before this module."""
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(key, "1")

    libraries = []
    try:
        libraries.append(ctypes.CDLL(None))
    except Exception:
        pass
    paths = set()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/maps", encoding="utf-8") as maps:
                for row in maps:
                    path = row.rsplit(None, 1)[-1]
                    lower = path.lower()
                    if path.startswith("/") and any(tag in lower for tag in ("openblas", "mkl")):
                        paths.add(path)
        except Exception:
            pass
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        package = os.path.dirname(getattr(numpy, "__file__", ""))
        for folder in (os.path.join(os.path.dirname(package), "numpy.libs"),
                       os.path.join(package, ".libs")):
            for path in glob.glob(os.path.join(folder, "*.so*")):
                if any(tag in path.lower() for tag in ("openblas", "mkl")):
                    paths.add(path)
    for path in paths:
        try:
            libraries.append(ctypes.CDLL(path))
        except Exception:
            pass
    symbols = ("openblas_set_num_threads", "scipy_openblas_set_num_threads",
               "openblas_set_num_threads64_", "scipy_openblas_set_num_threads64_",
               "MKL_Set_Num_Threads", "mkl_set_num_threads")
    for library in libraries:
        for symbol in symbols:
            try:
                setter = getattr(library, symbol)
                setter.argtypes = [ctypes.c_int]
                setter.restype = None
                setter(1)
            except Exception:
                pass
    try:
        importlib.import_module("threadpoolctl").threadpool_limits(limits=1)
    except Exception:
        pass


_limit_blas_threads_to_1()

import numpy as np

from policies import energy_balanced_v6 as standalone
from policies import energy_balanced_v5 as v5
from policies import energy_balanced_v3 as v3
from experiments import v6_orig_snapshot as original


def _softplus_fast(u):
    out = np.maximum(u, 0.0)
    mid = np.abs(u) < 18.0
    if np.any(mid):
        out[mid] += np.log1p(np.exp(-np.abs(u[mid])))
    return out


def _expected_regret_k_fast(temp, c_lo, c_hi, scale):
    linear = scale * (_softplus_fast((c_lo - temp) / scale)
                      + _softplus_fast((temp - c_hi) / scale))
    return linear + np.maximum(standalone._deviation(temp, c_lo, c_hi) - 5.0, 0.0) ** 2 / 5.0


class V6FastNeuralRuntime(standalone.V6NeuralRuntime):
    """Unrolled three-member matmuls with reusable contiguous member weights."""
    def __init__(self, weights):
        super().__init__(weights)
        for key, value in tuple(self.ens.items()):
            if key.endswith(".weight"):
                self.ens[key] = np.ascontiguousarray(value, dtype=np.float32)
            elif key.endswith(".bias"):
                self.ens[key] = np.ascontiguousarray(value, dtype=np.float32)

    def _predict(self, x, idx=None):
        weights = self.ens
        shape = x.shape[:-1]
        flat = np.ascontiguousarray(x.reshape(-1, 38), dtype=np.float32)
        n = flat.shape[0]

        def layer(h, key):
            w = weights[key + ".weight"]
            b = weights[key + ".bias"]
            y = np.empty((3, n, b.shape[-1]), dtype=np.float32)
            np.dot(h[0], w[0], out=y[0])
            np.dot(h[1], w[1], out=y[1])
            np.dot(h[2], w[2], out=y[2])
            y += b
            return y

        standardized = np.clip((flat - self.w["mean"]) / self.w["std"], -12.0, 12.0)
        w_in = weights["input.weight"]
        h = np.empty((3, n, 72), dtype=np.float32)
        np.dot(standardized, w_in[0], out=h[0])
        np.dot(standardized, w_in[1], out=h[1])
        np.dot(standardized, w_in[2], out=h[2])
        h += weights["input.bias"]
        h -= h.mean(-1, keepdims=True)
        h /= np.sqrt((h * h).mean(-1, keepdims=True) + 1e-5)
        h = self.silu(h * weights["norm.weight"] + weights["norm.bias"])
        h = self.silu(h + layer(h, "residual"))
        h = self.silu(layer(h, "project")).reshape(3, *shape, 36)
        if idx is None:
            pooled = np.broadcast_to(h.mean(-2, keepdims=True), h.shape)
        else:
            inv, order, starts, counts = self.topology(idx)
            pooled = (np.add.reduceat(h[:, order], starts, axis=1) / counts)[:, inv]
        joined = np.ascontiguousarray(np.concatenate((h, pooled), axis=-1).reshape(3, n, 72), dtype=np.float32)
        y = layer(self.silu(layer(joined, "head.0")), "head.2")
        delta = (flat[:, 0] + self.sigmoid(y[..., 0] + 4.0 * flat[:, 3] - 2.0)
                 * (flat[:, 1] - flat[:, 0]) + 0.5 * np.tanh(y[..., 1]))
        if idx is None:
            return delta.mean(0).reshape(shape)
        return np.stack((delta.mean(0), 0.003 + 0.45 * self.sigmoid(y[..., 2] - 3.0).mean(0),
                         2.0 * np.tanh(y[..., 3]).mean(0), delta.std(0)), axis=-1)


class V6FastCandidate(standalone.NeuralEnsembleMpcPolicy):
    name = "V6_fast_exact"
    SAT_STEP_K = .5

    def __init__(self, building_meta_data, action_spec, parameters=None):
        super().__init__(building_meta_data, action_spec, parameters)
        self.net = V6FastNeuralRuntime(json.loads(standalone.EMBEDDED_WEIGHTS_JSON))

    def reset(self):
        super().reset()
        self._standby_all_off = False

    def _band(self, obs, t):
        before = self.steady_margin_steps
        low, high, mode = standalone.FlowSlabMpcPolicy._band(self, obs, t)
        m = self.step_meta
        if self.steady_margin_steps > before:
            weight = self.calib_margin_weight
            err = np.minimum(self.model_error, (1-weight)*self.model_error + weight*(self.prefit_err+2*self.prefit_std))
            margin = np.clip(self.STEADY_BASE_MARGIN_K + self.STEADY_ERR_GAIN*np.clip(err, 0., .5),
                             self.STEADY_BASE_MARGIN_K, self.STEADY_MAX_MARGIN_K)
            lo, hi = self._ordered_band(self.comfort_band[0]+margin, self.comfort_band[1]-margin)
            recovery = max(1., self.parameters["recovery_steps"])
            low = np.minimum(lo, t+np.maximum(lo-t, 0.)/recovery)
            high = np.maximum(hi, t-np.maximum(t-hi, 0.)/recovery)
        hour = m["hour"]
        soon = bool(obs[self.comfort_soon_index] > .5) if self.comfort_soon_index is not None else not self.weekend
        pre = (2. <= hour < self.start_hour and 0. < m["rem_to_start_h"] <= 4.
               and (hour < self.start_hour - 1. - 1e-4 or soon))
        standby_band = ((not mode and not pre)
                        or (mode and float(np.max(low)) <= self.parameters["standby_minimum"] + 1.0))
        self._standby_all_off = bool(standby_band and np.all((t >= low + 8.0) & (t <= high - 8.0)))
        if self._standby_all_off:
            self._base_band_low, self._base_band_high = low.copy(), high.copy()
            return low, high, mode
        outside = np.array([self._temperature(obs, i, "outside_air_temperature_sensor", 290.)
                            for i in self.outside_obs])[self.zone_ahu]
        zero = np.zeros_like(t)
        cmd = dict(outside=outside, conductance=zero, reheat=zero, supply=outside, slow=self.slow_temperature,
                   slab_fast=self.slab_fast, slab_slow=self.slab_slow)
        frame = standalone.observer_frame(self, t, cmd, self.history[-1] if self.history else None,
                                          t-self.arx_observed if self.arx_observed is not None else zero, m)
        self.off_x = standalone.features38(standalone.zone_features(frame, self.forecast), m["water_k"],
                                           m["occ_total"]/max(1., self.max_obs_occ))
        prediction = self.net.dynamics(self.off_x, self.zone_ahu)
        self.off_prediction, self.off_std = prediction[:, :3], prediction[:, 3]
        self.ref_drift = frame["ref_free_drift"]
        self.arx_drift = frame["arx_pred"] - t
        self.ref_gain = self.reference_observer.theta[:, 5]
        self.arx_gain = self.arx_theta[:, 5]/(1+self.arx_theta[:, 1]/20)
        if pre:
            low, high = self._advisor_band(t, outside, low, high, mode)
        self._base_band_low, self._base_band_high = low.copy(), high.copy()
        return low, high, mode

    def _operating_points(self, group, temperature, high, outside):
        inside = float(np.average(temperature[group], weights=self.zone_area[group]))
        base = np.arange(285.0, 305.01, self.SAT_STEP_K)
        dyn = float(np.clip(np.min(high[group]) - 1.5, 285.0, 305.0))
        targets = base if np.any(np.abs(base - dyn) < 1e-12) else np.append(base, dyn)
        if not (np.isfinite(inside) and np.isfinite(outside) and outside < inside - 0.5):
            return targets, np.full(targets.size, self.MAX_RECIRCULATION)
        denom = max(inside - outside, 1e-6)
        econ = np.clip((targets - outside) / denom, 0.0, self.MAX_RECIRCULATION)
        keep_econ = econ < self.MAX_RECIRCULATION - 1e-12
        sp_main = np.concatenate((targets, targets[keep_econ]))
        rec_main = np.concatenate((np.full(targets.size, self.MAX_RECIRCULATION), econ[keep_econ]))
        orig_supply = np.minimum(rec_main * inside + (1.0 - rec_main) * outside, sp_main)
        ratios = np.asarray(self.RECIRCULATION_GRID, dtype=float)
        mixed = ratios * inside + (1.0 - ratios) * outside
        feasible = ((ratios >= 0.0) & (ratios < self.MAX_RECIRCULATION)
                    & (mixed >= float(np.min(orig_supply)))
                    & (mixed <= float(np.max(orig_supply))) & (mixed <= 305.0))
        extra_r = np.unique(np.concatenate((ratios[feasible], econ)))
        # Exclude any (305.0, r) already present in (sp_main, rec_main)
        present_305 = rec_main[sp_main >= 305.0 - 1e-12]
        if present_305.size and extra_r.size:
            extra_r = extra_r[~np.any(np.abs(extra_r[:, None] - present_305[None, :]) < 1e-12, axis=1)]
        if not extra_r.size:
            return sp_main, rec_main
        return (np.concatenate((sp_main, np.full(extra_r.size, 305.0))),
                np.concatenate((rec_main, extra_r)))

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        gain = np.maximum(self.theta[group, 5], 1e-6)
        cap = np.maximum(max_flow[group], .01)
        inside = np.average(t, weights=self.zone_area[group])
        sp, rec = self._operating_points(group, temperature, high, outside)
        heat = (lo-t-d)*1000./gain
        cooling = np.maximum(t+d-hi, 0.)*1000./gain
        heat_flow = np.maximum(heat, 0.)/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-lo, .5))
        has_cool = bool(np.any(cooling > 0.0))
        has_heat = bool(np.any(heat_flow > 0.0))

        def _needed(sa):
            if has_cool:
                cool_gap = hi - sa
                cf = np.where(cool_gap > .10, cooling/(self.AIR_CAPACITY*np.maximum(cool_gap, .10)), 0.)
            else:
                cf = None
            if has_heat:
                wh = self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)
                hf = np.minimum(heat_flow, wh/(self.AIR_CAPACITY*np.maximum(self.MAX_DISCHARGE_K-sa, .1)))
            else:
                hf = None
            if cf is not None and hf is not None:
                return np.maximum(cf, hf)
            if cf is not None:
                return cf
            if hf is not None:
                return hf
            return np.zeros((sa.shape[0], group.size), dtype=float)

        mixed0 = rec*inside + (1.-rec)*outside
        sa0 = np.minimum(mixed0, sp)[:, None]
        needed0 = _needed(sa0)
        full0 = np.clip(self.DESIGN_PRESSURE*np.max(needed0/cap, axis=1)**2, 200., 2000.)
        mid, small, shed = np.flatnonzero(full0 > 350.), np.flatnonzero(full0 > 250.), np.flatnonzero(full0 > 450.)
        idx = np.r_[np.arange(len(sp)), mid, small, shed]
        mode = np.r_[np.zeros(len(sp), dtype=int), np.ones(len(mid), dtype=int),
                     np.full(len(small), 2), np.full(len(shed), 3)]
        sp, rec, needed = sp[idx], rec[idx], needed0[idx]
        full = full0[idx]
        p = np.where(mode == 1, np.maximum(200., .55*full),
                     np.where(mode == 2, 200., np.where(mode == 3, np.maximum(200., .30*full), full)))
        available = cap*np.sqrt(p[:, None]/self.DESIGN_PRESSURE)
        damp = np.clip(needed/available, self.MIN_DAMPER, 1.)
        flow = available*damp
        ret = (flow @ t)/np.maximum(flow.sum(axis=1), 1e-9)

        mixed = rec*ret + (1.-rec)*outside
        sa = np.minimum(mixed, sp)[:, None]
        needed = _needed(sa)
        full = np.clip(self.DESIGN_PRESSURE*np.max(needed/cap, axis=1)**2, 200., 2000.)
        p = np.where(mode == 1, np.maximum(200., .55*full),
                     np.where(mode == 2, 200., np.where(mode == 3, np.maximum(200., .30*full), full)))
        available = cap*np.sqrt(p[:, None]/self.DESIGN_PRESSURE)
        damp = np.clip(needed/available, self.MIN_DAMPER, 1.)
        flow = available*damp
        ret = (flow @ t)/np.maximum(flow.sum(axis=1), 1e-9)
        mixed = rec*ret + (1.-rec)*outside
        sa = np.minimum(mixed, sp)[:, None]
        g = flow*self.AIR_CAPACITY
        kv = self.WATER_VALVE_CAPACITY*np.maximum(water-sa, .5)
        q = np.minimum(np.maximum(heat+g*(lo-sa), 0.), np.minimum(
            g*np.maximum(self.MAX_DISCHARGE_K-sa, 0.),
            self.WATER_VALVE_CAPACITY*math.sqrt(20.)*np.maximum(water-sa, 0.)))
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
        occupied_band = (self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H
                         and float(np.min(low[group])) > self.parameters["standby_minimum"]+1.)
        if occupied_band:
            c_lo = self.comfort_band[0] + np.maximum(low[group]-self._base_band_low[group], 0.)
            c_hi = self.comfort_band[1] - np.maximum(self._base_band_high[group]-high[group], 0.)
            base_sigma = .015 + .5*self.prefit_err[group]
            scale = .5513288954217921*np.clip(base_sigma+1.5*self.prefit_std[group], .015, .25)
            scale_off = .5513288954217921*np.clip(base_sigma+1.5*self.off_std[group], .015, .25)
            shadow = self.phys_kappa * (.12/max(self.n_zones*self._electric_weight(), 1e-12))
            obj = power + shadow*_expected_regret_k_fast(predicted, c_lo, c_hi, scale).sum(axis=1)
            off_objective = float(shadow*_expected_regret_k_fast(
                t + self.off_prediction[group, 0], c_lo, c_hi, scale_off).sum())
        else:
            shadow = self.parameters["comfort_cost"]
            viol = standalone._deviation(predicted, lo, hi)
            obj = power + shadow*(viol+2.*viol**2).sum(axis=1)
            if self.plan_mode and self._cur_hour < self.end_hour-self.END_SHUTOFF_TOLERANCE_H:
                reserve = .02*(self.model_error[group] > .02)
                lo = np.minimum(lo, self.comfort_band[0]+reserve)
                hi = np.maximum(hi, self.comfort_band[1]-reserve)
            off = standalone._deviation(t + self.off_prediction[group, 0], lo, hi)
            off_objective = shadow*(off+2.*off**2).sum()
        return dict(power=power, objective=obj, off_objective=off_objective, setpoint=sp,
                    recirc=rec, pressure=p, dampers=damp, supply=sa[:, 0], mixed=mixed,
                    conductance=g, reheat=q, predicted=predicted)

    def _pulse(self, group, t, low, cap, out, water, normal):
        return normal

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        if self._standby_all_off:
            if np.isfinite(outside):
                self._outside_samples.append(float(outside))
            return dict(run=0, pressure=0.0, setpoint=305.0, recirc=0.7,
                        damper=np.full(group.size, self.MIN_DAMPER),
                        conductance=np.zeros(group.size),
                        supply=np.full(group.size, outside), reheat=np.zeros(group.size))
        return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)


class V6Fast1K(V6FastCandidate):
    name = "V6_fast_1K"
    SAT_STEP_K = 1.0


class V6OrigPulseOff(original.NeuralEnsembleMpcPolicy):
    name = "V6_orig_pulse_off"

    def _pulse(self, group, t, low, cap, out, water, normal):
        return normal


V3 = v3.ArcticWaterBalancedPolicy
V5 = v5.NeuralHybridMpcPolicy
V6Orig = original.NeuralEnsembleMpcPolicy
VARIANTS = {cls.name: cls for cls in (V3, V5, V6Orig, V6OrigPulseOff, V6FastCandidate, V6Fast1K)}
