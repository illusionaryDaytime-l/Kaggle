"""Pure NumPy Task 009 policies. V4 owns the inverse solve and the actuator pipeline."""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from experiments.v5_models import (HORIZONS, V5NeuralRuntime, advisor_inputs, observer_frame,
                                  schedule_meta, weather_features, zone_features)
from policies.energy_balanced_v4 import FlowSlabMpcPolicy, _deviation

WEIGHTS = Path(__file__).resolve().parents[1]/'results/v5_gpu_train/v5_weights_v2.json'


class NeuralRuntime(V5NeuralRuntime):
    def linear(self,x,p):
        bias = self.w[p+'.bias']
        y = np.dot(x.reshape(-1,x.shape[-1]),self.w[p+'.weight'].T)
        return y.reshape(*x.shape[:-1],len(bias)) + bias

    def dynamics_group(self,x):
        """Independent candidates × all terminals of one AHU × 36 features."""
        h = self.encoder(np.clip((x-self.w['mean'])/self.w['std'],-12,12),'zone')
        pooled = np.broadcast_to(h.mean(axis=-2,keepdims=True),h.shape)
        y = self.head(np.concatenate((h,pooled),axis=-1),'zone.head')
        return x[...,0]+self.sigmoid(y[...,0]+4*x[...,3]-2)*(x[...,1]-x[...,0])+.5*np.tanh(y[...,1])


class V5_B1_NeuralDelayOnly(FlowSlabMpcPolicy):
    name = 'V5_B1_NeuralDelayOnly'

    def __init__(self,building_meta_data,action_spec,parameters=None,*,weights=None):
        self.net = NeuralRuntime(weights if weights is not None else json.loads(WEIGHTS.read_text()))
        super().__init__(building_meta_data,action_spec,parameters)

    def reset(self):
        super().reset()
        self.ahu_area = np.maximum(np.bincount(self.zone_ahu,weights=self.zone_area,minlength=self.num_ahus),1e-9)
        self.reference_observer._group_temperature = self._group_temperature
        self.weather_history = deque(maxlen=289)
        self.prior_meta = self.neural_prefit = None

    def _group_temperature(self,t):
        totals = np.bincount(self.zone_ahu,weights=t*self.zone_area,minlength=self.num_ahus)
        return (totals/self.ahu_area)[self.zone_ahu]

    def get_action(self,obs):
        obs = np.asarray(obs).reshape(-1)
        self.step_meta = schedule_meta(self,obs)
        self.weather_history.append(self._temperature(obs,self.outside_obs[0],'outside_air_temperature_sensor',290.))
        self.forecast = self.net.weather(weather_features(self.weather_history,self.step_meta['hour']))
        action = super().get_action(obs)
        self.prior_meta,self.prior_forecast = self.step_meta,self.forecast
        return action

    def _free_drift(self,t,outside,mode):
        if self.arx_observer_mode and self.history and self.prior_meta is not None:
            last = self.history[-1]
            before = self.history[-2] if len(self.history)>1 else None
            frame = observer_frame(self,t,last,before,self.arx_current_delta,self.prior_meta)
            delta = self.net.dynamics(zone_features(frame,self.prior_forecast),self.zone_ahu)[:,0]
            self.neural_prefit = t+delta
            gain = self.theta[:,5]/1000
            return delta*(1+gain*last['conductance'])-gain*(last['conductance']*(last['supply']-t)+last['reheat'])
        return super()._free_drift(t,outside,mode)


class V5_B2_NeuralDelayGuard(V5_B1_NeuralDelayOnly):
    name = 'V5_B2_NeuralDelayGuard'
    top_k = calibrate = weather_plant = prestart = daytime = False
    blend = 1.

    def reset(self):
        super().reset()
        self.neural_prefit_error = self.model_error.copy()
        self.adjustments = None
        self.ahu_position = np.searchsorted(np.unique(self.zone_ahu),self.zone_ahu)

    def _learn(self,observed):
        if self.calibrate and self.neural_prefit is not None:
            err = np.minimum(abs(observed-self.neural_prefit),2.)
            self.neural_prefit_error = .94*self.neural_prefit_error+.06*err
        super()._learn(observed)

    def _band(self,obs,t):
        steady_before = self.steady_margin_steps
        low,high,mode = super()._band(obs,t)
        m = self.step_meta
        self.adjustments = None
        if self.calibrate and self.steady_margin_steps>steady_before:
            err = np.minimum(self.model_error,.5*(self.model_error+self.neural_prefit_error))
            margin = np.clip(self.STEADY_BASE_MARGIN_K+self.STEADY_ERR_GAIN*np.clip(err,0,.5),
                             self.STEADY_BASE_MARGIN_K,self.STEADY_MAX_MARGIN_K)
            lo,hi = self._ordered_band(self.comfort_band[0]+margin,self.comfort_band[1]-margin)
            recovery = max(1.,self.parameters['recovery_steps'])
            low = np.minimum(lo,t+np.maximum(lo-t,0.)/recovery)
            high = np.maximum(hi,t-np.maximum(t-hi,0.)/recovery)
        outside = np.array([self._temperature(obs,i,'outside_air_temperature_sensor',290.)
                            for i in self.outside_obs])[self.zone_ahu]
        zero = np.zeros_like(t)
        cmd = dict(outside=outside,conductance=zero,reheat=zero,supply=outside,slow=self.slow_temperature,
                   slab_fast=self.slab_fast,slab_slow=self.slab_slow)
        frame = observer_frame(self,t,cmd,self.history[-1] if self.history else None,
                              t-self.arx_observed if self.arx_observed is not None else zero,m)
        self.off_x = zone_features(frame,self.forecast)
        self.off_prediction = self.net.dynamics(self.off_x,self.zone_ahu)
        self.ref_drift = frame['ref_free_drift']
        self.arx_drift = frame['arx_pred']-t
        self.ref_gain = self.reference_observer.theta[:,5]
        self.arx_gain = self.arx_theta[:,5]/(1+self.arx_theta[:,1]/20)
        hour,rem = m['hour'], m['rem_to_start_h']
        pre = 2<=hour<6 and 0<rem<=4
        if self.weather_plant and pre and 3<=hour<5:
            target = self.comfort_band[1]-.08
            deficit = np.maximum(t-target,0.)
            effective = outside+self._forecast_offset(rem)
            midpoint = .5*(t+target)
            gain = self._sustained_gain()
            drift = self.reference_observer._free_drift(midpoint,effective,False)
            capacity = 1.2072*m['max_flow']*np.maximum(midpoint-285.,.05)
            needed = deficit/np.maximum(gain*capacity-np.maximum(drift,0.),.04)
            urgent = (effective-self.comfort_band[1]>=12)&(deficit>=3.5)&(needed>=rem*12)
            high = np.where(urgent,np.minimum(high,np.maximum(target,t-deficit/(rem*12)-.15)),high)
        day = mode and 6<=hour<=18+50/60+1e-5
        if (pre and self.prestart) or (day and self.daytime):
            low,high = self._advisor_band(t,outside,low,high,mode,pre)
        return low,high,mode

    def _advisor_band(self,t,outside,low,high,mode,pre):
        m = self.step_meta
        lo,hi = self.comfort_band
        hour = m['hour']
        gain,cap = self.ref_gain,m['max_flow']
        ref = np.clip(self.ref_drift,-5,5)
        heat = np.maximum(lo-t,0)/np.maximum(gain*.45*cap*1.2072*np.maximum(308.15-t,1)+ref,.04)
        cool = np.maximum(t-hi,0)/np.maximum(gain*.45*cap*1.2072*np.maximum(t-285,1)-ref,.04)
        off,sigma,coast = self.off_prediction.T
        x = advisor_inputs(t,lo,hi,self.slab_fast,self.slab_slow,outside,ref,off,sigma,
            6*self.ref_drift+coast,np.maximum(heat,cool),(np.maximum(self.zone_area,1),self.zone_ua,cap,gain),
            self.forecast,(m['hod_sin'],m['hod_cos'],np.clip(m['rem_to_start_h']/4,0,1),
                           np.clip(m['rem_to_end_h']/13,0,1),float(pre),float(mode),float(self.weekend),
                           m['occ_total']/max(1,self.max_obs_occ),self.morning_zero_steps/6,
                           (m['water_k']-330)/20,self._gas_to_elec_ratio(hour)))
        zones,ahu,boiler = self.net.advisor(x,self.zone_ahu)
        if pre:
            zl,zh = zones[:,:2].T
            tick = round(hour*12)
            if tick<60:
                zl = np.where(lo-outside>=16,np.maximum(0,zl),0.)
                zh = np.where((tick>=36)&(t>hi+.5)&(outside>hi),np.minimum(0,zh),0.)
            elif tick==71:
                zl,zh = np.clip(zl,-.03,.12),np.clip(zh,-.12,.03)
            else:
                zl,zh = np.clip(zl,-4,2.5),np.clip(zh,-2.5,4.)
            zl,zh = self.blend*zl,self.blend*zh
            low,high = low+zl,high+zh
            if tick<71:
                low = np.where((zl>0)&(t<lo),np.maximum(low,np.minimum(lo+.08,t+ref+zl)),low)
                high = np.where((zh<0)&(t>hi),np.minimum(high,np.maximum(hi-.08,t+ref+zh)),high)
            self._early_tank_preheat |= bool(np.any((zl>0)&(low>t+ref)))
        else:
            ml,mh = self.blend*np.clip(zones[:,2:],-.04,.18).T
            low,high = low+ml,high-mh
            self.adjustments = (self.blend*np.clip(ahu,-2.2,.4),
                                self.blend*float(np.clip(boiler[0],-12.,6.)),self.blend*float(boiler[1]))
        return self._ordered_band(low,high)

    def _forecast_offset(self,rem):
        return .5*np.interp(6*rem,(0,*HORIZONS),np.r_[0.,self.forecast])

    def _estimate_recovery_steps(self,obs,t):
        if not self.weather_plant:
            return super()._estimate_recovery_steps(obs,t)
        rem = self.step_meta['rem_to_start_h']
        effective = np.asarray(obs,dtype=float).copy()
        for i in self.outside_obs:
            if i is not None:
                effective[i] = self._temperature(obs,i,'outside_air_temperature_sensor',290.)+self._forecast_offset(rem)
        req,deficit,outside = super()._estimate_recovery_steps(effective,t)
        if self.step_meta['hour']<5:
            base,_,current = super()._estimate_recovery_steps(obs,t)
            protected = (self.comfort_band[0]-current>=24)&(deficit>=7.5)&(base>=max(1,round(rem*12)-4))
            req = np.where(protected,np.maximum(req,base),req)
            outside = np.where(protected,np.minimum(outside,current),outside)
        return req,deficit,outside

    def _sustained_gain(self):
        a = self.arx_theta
        dc = (a[:,5]+np.clip(a[:,3],-.95*a[:,5],0))/((1+a[:,1]/20)*np.maximum(1-np.clip(a[:,2],0,.9),.15))
        return np.where(self.storage_gate,np.clip(dc,.15*self.ref_gain,self.ref_gain),.45*self.ref_gain)

    def _water_target(self):
        target = super()._water_target()
        if not self._active_q or self.eb_active_reheat_w<=10 or not self.plan_mode or target<=310:
            return target
        rem = self.step_meta['rem_to_end_h']
        warming = self.forecast[3]
        weather_drain = self.weather_plant and rem<=5 and warming>1.
        if not weather_drain and self.adjustments is None:
            return target
        q,sa = np.concatenate(self._active_q),np.concatenate(self._active_sa)
        drain_floor = np.clip(np.max(sa+q/(self.WATER_VALVE_CAPACITY*math.sqrt(self.DRAIN_MAX_DP_BAR))+2),310,350)
        available = self.TANK_CAP_J_PER_K*max(0.,self.water_target_observed-drain_floor)
        remaining = max(self.eb_active_reheat_w,self._ema_reheat_w)*max(0.,rem*3600-300)
        if weather_drain:
            gap = np.mean(self.current_air)-np.mean(self._outside_samples)
            factor = np.clip((gap-warming)/max(gap,2.),.55,1.)
            if self.water_target_observed>drain_floor+1 and available>=self.DRAIN_ENERGY_RATIO*remaining*factor:
                self.tank_drain_steps += 1
                self.held_water_target = 310.
                return 310.
        if self.adjustments is not None:
            _,shift,logit = self.adjustments
            if rem<=6 and warming>0 and logit>math.log(.7/.3) and available>=self.DRAIN_ENERGY_RATIO*remaining:
                target = 310.
            else:
                floor = np.clip(np.max(sa+q/(self.WATER_VALVE_CAPACITY*math.sqrt(self.MIN_ACTIVE_DP_BAR))+2),310,350)
                target = float(np.clip(target+shift,floor,350))
            self.held_water_target = target
        return target

    def _condition(self,x,t,ref,arx,rg,ag,g,sa,q,prev_off):
        """Update just the command-dependent columns for one or many candidates."""
        g,q = np.asarray(g)/1000.,np.asarray(q)/1000.
        pw = g*(sa-t)+q
        rd,ad = (ref+rg*pw)/(1+rg*g),(arx+ag*pw)/(1+ag*g)
        shape = (*pw.shape,36)
        x = np.broadcast_to(x,shape).copy()
        x[...,0],x[...,1],x[...,2] = rd,ad,ad-rd
        off = g==0
        x[...,14],x[...,15],x[...,16] = pw/10,g/5,q/10
        x[...,17],x[...,18],x[...,19] = off,off*(1.-prev_off),(~off)*prev_off
        return t+self.net.dynamics_group(x)

    def _next(self,group,t,g,sa,q):
        previous = self.history[-1]['conductance'][group]==0 if self.history else np.ones(len(group))
        return self._condition(self.off_x[group],t,self.ref_drift[group],self.arx_drift[group],
                               self.ref_gain[group],self.arx_gain[group],g,sa,q,previous)

    def _storage_choice_prediction(self,group,temperature,choice,outside):
        return self._next(group,temperature[group],choice['conductance'],choice['supply'],choice['reheat'])

    def _candidate_objectives(self,group,temperature,free,low,high,max_flow,outside,water):
        original = self.parameters['comfort_cost']
        shadow = original
        if self.adjustments is not None:
            shadow *= math.exp(self.adjustments[0][self.ahu_position[group[0]]])
        self.parameters['comfort_cost'] = shadow
        try:
            data = super()._candidate_objectives(group,temperature,free,low,high,max_flow,outside,water)
        finally:
            self.parameters['comfort_cost'] = original
        t,lo,hi = temperature[group],low[group],high[group]
        off_lo,off_hi = lo,hi
        if self.plan_mode and self._cur_hour<self.end_hour-self.END_SHUTOFF_TOLERANCE_H:
            reserve = .02*(self.model_error[group]>.02)
            off_lo = np.minimum(lo,self.comfort_band[0]+reserve)
            off_hi = np.maximum(hi,self.comfort_band[1]-reserve)
        off = _deviation(t+self.off_prediction[group,0],off_lo,off_hi)
        data['off_objective'] = shadow*(off+2*off**2).sum()
        if self.top_k:
            objective = data['objective']
            top = np.argsort(objective,kind='stable')[:6]
            predicted = self._next(group,t,data['conductance'][top],data['supply'][top,None],data['reheat'][top])
            linear = _deviation(data['predicted'][top],lo,hi)
            neural = _deviation(predicted,lo,hi)
            power = objective[top]-shadow*(linear+2*linear**2).sum(axis=1)
            # The inherited selector and its water/guard hooks consume this same array.
            reranked = power+shadow*(neural+2*neural**2).sum(axis=1)
            objective[:] = np.nextafter(reranked.max(),np.inf)
            objective[top] = reranked
            data['predicted'][top] = predicted
        return data

    def _trajectory(self,group,t0,outside,mode,commands):
        t = t0[group] if t0.shape==(self.n_zones,) else t0
        x = self.off_x[group].copy()
        r,a = self.reference_observer.theta[group],self.arx_theta[group]
        fast,slow,alpha = self.slab_fast[group],self.slab_slow[group],self.slab_alpha[group]
        rg,ag = self.ref_gain[group],self.arx_gain[group]
        ref,arx = self.ref_drift[group],self.arx_drift[group]
        area = self.zone_area[group]
        prev_off = self.history[-1]['conductance'][group]==0 if self.history else np.ones(len(t))
        result = []
        for step,choice in enumerate(commands):
            if step:
                group_t = np.average(t,weights=area)
                ambient = np.clip((outside-t)/20,-5,5)
                slab = slow+alpha*(fast-slow)
                ref = (r[:,0]+r[:,1]*ambient+r[:,2]*np.clip((slab-t)/5,-5,5)
                       +r[:,3]*np.clip((group_t-t)/5,-5,5)+r[:,4]*mode+self.reference_observer.residual[group])
                previous_power = (g*(sa-t)+q)/1000
                arx = (a[:,0]+a[:,1]*ambient+a[:,2]*np.clip(delta,-8,8)+a[:,3]*np.clip(previous_power,-100,100)
                       +a[:,4]*mode+self.arx_residual[group])/(1+a[:,1]/20)
                x[:,6],x[:,7],x[:,8],x[:,9],x[:,10] = (t-295)/5,ambient,(fast-t)/5,(slow-t)/5,(group_t-t)/5
                x[:,12],x[:,13] = delta,previous_power/10
                angle = (self.step_meta['hour']+step/12)*math.pi/12
                x[:,32],x[:,33] = math.sin(angle),math.cos(angle)
            delivered = self._delivered(choice,t,outside)
            g,sa,q = (delivered[k] for k in ('conductance','supply','reheat'))
            tn = self._condition(x,t,ref,arx,rg,ag,g,sa,q,prev_off)
            result.append(tn)
            fast,slow = fast+(t-fast)/12,slow+(t-slow)/60
            prev_off,delta,t = g==0,tn-t,tn
        return np.asarray(result)


class V5_B3_NeuralTopKRerank(V5_B2_NeuralDelayGuard):
    name = 'V5_B3_NeuralTopKRerank'
    top_k = True


class V5_B4_NeuralCalibMargin(V5_B2_NeuralDelayGuard):
    name = 'V5_B4_NeuralCalibMargin'
    calibrate = True


class V5_B5_WeatherPlant(V5_B2_NeuralDelayGuard):
    name = 'V5_B5_WeatherPlant'
    weather_plant = True


class V5_B6_AdvisorDayV2(V5_B2_NeuralDelayGuard):
    name = 'V5_B6_AdvisorDayV2'
    daytime = True


class V5_B7_AdvisorPreV2(V5_B2_NeuralDelayGuard):
    name = 'V5_B7_AdvisorPreV2'
    prestart = True


class V5_B8_FullCleanV2(V5_B2_NeuralDelayGuard):
    name = 'V5_B8_FullCleanV2'
    weather_plant = calibrate = daytime = prestart = True


class V5_B9_FullTopKBlend05(V5_B8_FullCleanV2):
    name = 'V5_B9_FullTopKBlend05'
    top_k = True
    blend = .5


VARIANTS = {cls.name:cls for cls in (V5_B1_NeuralDelayOnly,V5_B2_NeuralDelayGuard,V5_B3_NeuralTopKRerank,
    V5_B4_NeuralCalibMargin,V5_B5_WeatherPlant,V5_B6_AdvisorDayV2,V5_B7_AdvisorPreV2,
    V5_B8_FullCleanV2,V5_B9_FullTopKBlend05)}
