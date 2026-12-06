"""Paired V6 policies. All learned quantities are evaluated with episode-local NumPy state."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from policies.energy_balanced_v5 import (FlowSlabMpcPolicy, NeuralHybridMpcPolicy, _deviation,
                                        advisor_inputs, observer_frame, zone_features)
from experiments.v6_models import V6NeuralRuntime, features38, pressure_fraction

OUT = Path(__file__).resolve().parents[1]/'results/v6_gpu_train'
WEIGHTS = OUT/'v6_weights.json'
NOMINAL = dict(prestart_scale=1.,day_scale=1.,calib_margin_weight=.5,topk_trigger_mode='selective')


class V6_C1_EnsembleOnly(NeuralHybridMpcPolicy):
    name = 'V6_C1_EnsembleOnly'
    calibrate = pre_v3 = top_k = daytime = tuned = False

    def __init__(self,building_meta_data,action_spec,parameters=None,*,weights=None,config=None):
        self.settings = dict(NOMINAL)
        if self.tuned and config is None:
            config = json.loads((OUT/'calibration.json').read_text())['best']
        self.settings.update(config or {})
        super().__init__(building_meta_data,action_spec,parameters)
        legacy = self.net
        self.net = V6NeuralRuntime(weights if weights is not None else json.loads(WEIGHTS.read_text()))
        self.net.advisor = legacy.advisor

    def reset(self):
        super().reset()
        self.prefit_err = self.model_error.copy()
        self.prefit_std = np.zeros(self.n_zones)
        self.adjustments = None
        self.ahu_position = np.searchsorted(np.unique(self.zone_ahu),self.zone_ahu)

    def get_action(self,obs):
        action = super().get_action(obs)
        self.prior_meta['occ_ratio'] = self.prior_meta['occ_total']/max(1,self.max_obs_occ)
        return action

    def _learn(self,observed):
        if self.calibrate and self.neural_prefit is not None:
            self.prefit_err = .94*self.prefit_err+.06*np.minimum(abs(observed-self.neural_prefit),2.)
        super()._learn(observed)

    def _free_drift(self,t,outside,mode):
        if not (self.arx_observer_mode and self.history and self.prior_meta is not None):
            return FlowSlabMpcPolicy._free_drift(self,t,outside,mode)
        last = self.history[-1]
        before = self.history[-2] if len(self.history)>1 else None
        frame = observer_frame(self,t,last,before,self.arx_current_delta,self.prior_meta)
        x = features38(zone_features(frame,self.prior_forecast),self.prior_meta['water_k'],self.prior_meta['occ_ratio'])
        pred = self.net.dynamics(x,self.zone_ahu)
        delta,self.prefit_std = pred[:,0],pred[:,3]
        self.neural_prefit = t+delta
        gain = self.theta[:,5]/1000
        return delta*(1+gain*last['conductance'])-gain*(last['conductance']*(last['supply']-t)+last['reheat'])

    def _band(self,obs,t):
        before = self.steady_margin_steps
        low,high,mode = FlowSlabMpcPolicy._band(self,obs,t)
        m = self.step_meta
        if self.calibrate and self.steady_margin_steps>before:
            weight = self.settings['calib_margin_weight']
            err = np.minimum(self.model_error,(1-weight)*self.model_error+weight*(self.prefit_err+2*self.prefit_std))
            margin = np.clip(self.STEADY_BASE_MARGIN_K+self.STEADY_ERR_GAIN*np.clip(err,0,.5),
                             self.STEADY_BASE_MARGIN_K,self.STEADY_MAX_MARGIN_K)
            lo,hi = self._ordered_band(self.comfort_band[0]+margin,self.comfort_band[1]-margin)
            recovery = max(1.,self.parameters['recovery_steps'])
            low = np.minimum(lo,t+np.maximum(lo-t,0.)/recovery)
            high = np.maximum(hi,t-np.maximum(t-hi,0.)/recovery)
        outside = np.array([self._temperature(obs,i,'outside_air_temperature_sensor',290.) for i in self.outside_obs])[self.zone_ahu]
        zero = np.zeros_like(t)
        cmd = dict(outside=outside,conductance=zero,reheat=zero,supply=outside,slow=self.slow_temperature,
                   slab_fast=self.slab_fast,slab_slow=self.slab_slow)
        frame = observer_frame(self,t,cmd,self.history[-1] if self.history else None,
                               t-self.arx_observed if self.arx_observed is not None else zero,m)
        self.off_x = features38(zone_features(frame,self.forecast),m['water_k'],m['occ_total']/max(1.,self.max_obs_occ))
        prediction = self.net.dynamics(self.off_x,self.zone_ahu)
        self.off_prediction,self.off_std = prediction[:,:3],prediction[:,3]
        self.ref_drift = frame['ref_free_drift']
        self.arx_drift = frame['arx_pred']-t
        self.ref_gain = self.reference_observer.theta[:,5]
        self.arx_gain = self.arx_theta[:,5]/(1+self.arx_theta[:,1]/20)
        hour = m['hour']
        pre = 2<=hour<6 and 0<m['rem_to_start_h']<=4
        self.adjustments = None
        if pre and not self.pre_v3:
            low,high = super()._advisor_band(t,outside,low,high,mode)
        elif pre or (self.daytime and self.settings['day_scale'] and mode and 72<=round(hour*12)<=226):
            low,high = self._advised(t,outside,low,high,mode,pre)
        return low,high,mode

    def _advised(self,t,outside,low,high,mode,pre):
        m = self.step_meta
        lo,hi = self.comfort_band
        gain,cap = self.ref_gain,m['max_flow']
        ref = np.clip(self.ref_drift,-5,5)
        heat = np.maximum(lo-t,0)/np.maximum(gain*.45*cap*1.2072*np.maximum(308.15-t,1)+ref,.04)
        cool = np.maximum(t-hi,0)/np.maximum(gain*.45*cap*1.2072*np.maximum(t-285,1)-ref,.04)
        off,sigma,coast = self.off_prediction.T
        x = advisor_inputs(t,lo,hi,self.slab_fast,self.slab_slow,outside,ref,off,sigma,6*self.ref_drift+coast,
            np.maximum(heat,cool),(np.maximum(self.zone_area,1),self.zone_ua,cap,gain),self.forecast,
            (m['hod_sin'],m['hod_cos'],np.clip(m['rem_to_start_h']/4,0,1),np.clip(m['rem_to_end_h']/13,0,1),
             float(pre),float(mode),float(self.weekend),m['occ_total']/max(1,self.max_obs_occ),self.morning_zero_steps/6,
             (m['water_k']-330)/20,self._gas_to_elec_ratio(m['hour'])))
        x = np.column_stack((x,self.off_std))
        if pre:
            zl,zh = self.net.advice(x,self.zone_ahu,'pre').T
            scale = self.settings['prestart_scale']
            tick = round(m['hour']*12)
            zl,zh = scale*zl,scale*zh
            if tick<60:
                zl = np.where(lo-outside>=14,np.maximum(0,zl),0.)
                zh = np.where((tick>=36)&(t>hi+1.2)&(outside>hi+2.),np.minimum(0,zh),0.)
            elif tick==71:
                zl,zh = np.clip(zl,-.03,.12),np.clip(zh,-.12,.03)
            else:
                zl,zh = np.clip(zl,-4,2.5),np.clip(zh,-2.5,4.)
            low,high = low+zl,high+zh
            if tick<71:
                low = np.where((zl>0)&(t<lo),np.maximum(low,np.minimum(lo+.08,t+ref+zl)),low)
                high = np.where((zh<0)&(t>hi),np.minimum(high,np.maximum(hi-.08,t+ref+zh)),high)
            self._early_tank_preheat |= bool(np.any((zl>0)&(low>t+ref)))
        else:
            margins,shadow,boiler = self.net.advice(x,self.zone_ahu,'day')
            _,order,starts,_ = self.net.topology(self.zone_ahu)
            mixed = ((np.minimum.reduceat((t+ref-lo)[order],starts)<.35)
                     & (np.maximum.reduceat((t+ref-hi)[order],starts)>-.35))
            frac = pressure_fraction(t,ref,lo,hi,gain,cap,np.maximum)
            pressure = 2000*np.maximum.reduceat(frac[order],starts)**2
            scale = self.settings['day_scale']
            self.adjustments = (scale*np.where(mixed|(pressure>350),shadow,0.),scale*boiler)
            low,high = low+scale*margins[:,0],high-scale*margins[:,1]
        return self._ordered_band(low,high)

    def _condition(self,x,t,ref,arx,rg,ag,g,sa,q,prev_off):
        g,q = np.asarray(g)/1000.,np.asarray(q)/1000.
        pw = g*(sa-t)+q
        rd,ad = (ref+rg*pw)/(1+rg*g),(arx+ag*pw)/(1+ag*g)
        x = np.broadcast_to(x,(*pw.shape,38)).copy()
        x[...,0],x[...,1],x[...,2] = rd,ad,ad-rd
        off = g==0
        x[...,14],x[...,15],x[...,16] = pw/10,g/5,q/10
        x[...,17],x[...,18],x[...,19] = off,off*(1.-prev_off),(~off)*prev_off
        return t+self.net.dynamics_group(x)

    def _candidate_objectives(self,group,temperature,free,low,high,max_flow,outside,water):
        original = self.parameters['comfort_cost']
        shadow = original if self.adjustments is None else original*math.exp(self.adjustments[0][self.ahu_position[group[0]]])
        self.parameters['comfort_cost'] = shadow
        try:
            data = super()._candidate_objectives(group,temperature,free,low,high,max_flow,outside,water)
        finally:
            self.parameters['comfort_cost'] = original
        if not self.top_k:
            return data
        obj = data['objective']
        winner = obj.argmin()
        on = obj[winner]<data['off_objective']
        coil = data['reheat'][winner].sum()
        chiller = data['conductance'][winner].sum()*max(0.,data['mixed'][winner]-data['supply'][winner])/3.5
        selective = self.settings['topk_trigger_mode']=='selective'
        if not (self.step_meta['hour']<(9 if selective else 8) or
                (on and (min(chiller,coil)>10 or (selective and data['pressure'][winner]>250)))):
            return data
        top = np.argsort(obj,kind='stable')[:6]
        pred = self._next(group,temperature[group],data['conductance'][top],data['supply'][top,None],data['reheat'][top])
        old = _deviation(data['predicted'][top],low[group],high[group])
        new = _deviation(pred,low[group],high[group])
        adjusted = obj[top]+shadow*((new+2*new**2)-(old+2*old**2)).sum(-1)
        obj[:] = np.nextafter(adjusted.max(),np.inf)
        obj[top],data['predicted'][top] = adjusted,pred
        return data

    def _water_target(self):
        target = super()._water_target()
        if self.adjustments is None or not self._active_q or self.eb_active_reheat_w<=10 or target<=310:
            return target
        q,sa = np.concatenate(self._active_q),np.concatenate(self._active_sa)
        floor = np.clip(np.max(sa+q/(self.WATER_VALVE_CAPACITY*math.sqrt(self.DRAIN_MAX_DP_BAR))+2),310,350)
        available = self.TANK_CAP_J_PER_K*max(0.,self.water_target_observed-floor)
        rem = self.step_meta['rem_to_end_h']
        remaining = max(self.eb_active_reheat_w,self._ema_reheat_w)*max(0.,rem*3600-300)
        warming = self.forecast[3]
        gap = np.mean(self.current_air)-np.mean(self._outside_samples)
        factor = np.clip((gap-warming)/max(gap,2.),.55,1.)
        shift,logit = self.adjustments[1]
        if ((rem<=5 and warming>1 and self.water_target_observed>floor+1 and available>=self.DRAIN_ENERGY_RATIO*remaining*factor)
                or (rem<=6 and warming>0 and logit>math.log(.7/.3) and available>=self.DRAIN_ENERGY_RATIO*remaining)):
            self.tank_drain_steps += 1
            target = 310.
        else:
            floor = np.clip(np.max(sa+q/(self.WATER_VALVE_CAPACITY*math.sqrt(self.MIN_ACTIVE_DP_BAR))+2),310,350)
            target = float(np.clip(target+shift,floor,350))
        self.held_water_target = target
        return target


class V6_C2_EnsembleCalibMargin(V6_C1_EnsembleOnly):
    name = 'V6_C2_EnsembleCalibMargin'
    calibrate = True


class V6_C3_EnsemblePreV3(V6_C1_EnsembleOnly):
    name = 'V6_C3_EnsemblePreV3'
    pre_v3 = True


class V6_C4_SelectiveTopK(V6_C3_EnsemblePreV3):
    name = 'V6_C4_SelectiveTopK'
    top_k = True


class V6_C5_SelectiveDayV3(V6_C3_EnsemblePreV3):
    name = 'V6_C5_SelectiveDayV3'
    daytime = True


class V6_C6_FullCombo(V6_C4_SelectiveTopK):
    name = 'V6_C6_FullCombo'
    calibrate = daytime = True


class V6_C7_ClosedLoopTuned(V6_C6_FullCombo):
    name = 'V6_C7_ClosedLoopTuned'
    tuned = True


class V6_C8_CleanSafe(V6_C4_SelectiveTopK):
    name = 'V6_C8_CleanSafe'
    calibrate = True


VARIANTS = {'V5_Ref':NeuralHybridMpcPolicy, **{cls.name:cls for cls in (
    V6_C1_EnsembleOnly,V6_C2_EnsembleCalibMargin,V6_C3_EnsemblePreV3,V6_C4_SelectiveTopK,
    V6_C5_SelectiveDayV3,V6_C6_FullCombo,V6_C7_ClosedLoopTuned,V6_C8_CleanSafe)}}
