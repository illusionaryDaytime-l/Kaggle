"""Causal deployment and paired V5 policy switches. No torch dependency."""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from experiments.v5_models import V5NeuralRuntime,advisor_inputs,observer_frame,schedule_meta,weather_features,zone_features
from policies.energy_balanced_v4 import FlowSlabMpcPolicy

WEIGHTS = Path(__file__).resolve().parents[1]/'results/v5_gpu_train/v5_weights.json'


class V5_A1_WeatherDyn(FlowSlabMpcPolicy):
    name = 'V5_A1_WeatherDyn'
    prestart = False
    daytime = False
    blend = 1.

    def __init__(self,building_meta_data,action_spec,parameters=None,*,weights=None):
        self.net = V5NeuralRuntime(weights if weights is not None else json.loads(WEIGHTS.read_text()))
        super().__init__(building_meta_data,action_spec,parameters)

    def reset(self):
        super().reset()
        self.ahu_area = np.maximum(np.bincount(self.zone_ahu,weights=self.zone_area,minlength=self.num_ahus),1e-9)
        # Both RLS observers use the same immutable geometry and area weights.
        self.reference_observer._group_temperature = self._group_temperature
        self.weather_history = deque(maxlen=289)
        self.forecast = np.zeros(6,dtype='f4')
        self.prior_meta = None
        self.neural_free = None
        self.neural_air = None
        self.neural_prefit = None
        self.adjustments = None

    def _group_temperature(self,temperature):
        totals = np.bincount(self.zone_ahu,weights=temperature*self.zone_area,minlength=self.num_ahus)
        return (totals/self.ahu_area)[self.zone_ahu]

    def get_action(self,obs):
        obs = np.asarray(obs).reshape(-1)
        self.step_meta = schedule_meta(self,obs)
        outside = self._temperature(obs,self.outside_obs[0],'outside_air_temperature_sensor',290.)
        self.weather_history.append(outside)
        self.forecast = self.net.weather(weather_features(self.weather_history,self.step_meta['hour']))
        self.neural_air = None
        self.adjustments = None
        action = super().get_action(obs)
        self.prior_meta = self.step_meta
        self.prior_forecast = self.forecast
        return action

    def _free_drift(self,t,outside,mode):
        if self.neural_air is t:
            return self.neural_free
        if self.arx_observer_mode and self.history and self.prior_meta is not None and self.neural_air is None:
            last = self.history[-1]
            before = self.history[-2] if len(self.history)>1 else None
            frame = observer_frame(self,t,last,before,self.arx_current_delta,self.prior_meta)
            d = self.net.dynamics(zone_features(frame,self.prior_forecast),self.zone_ahu)[:,0]
            self.neural_prefit = t+d
            # Invert TransferPolicy's implicit actuator solve for this drift only.
            gain = self.theta[:,5]/1000
            return d*(1+gain*last['conductance'])-gain*(last['conductance']*(last['supply']-t)+last['reheat'])
        return super()._free_drift(t,outside,mode)

    def _band(self,obs,t):
        m = self.step_meta
        outside = np.full_like(t,self.weather_history[-1])
        zeros = np.zeros_like(t)
        cmd = dict(outside=outside,conductance=zeros,reheat=zeros,supply=outside,slab_fast=self.slab_fast,
                   slab_slow=self.slab_slow,slow=self.slow_temperature)
        previous = self.history[-1] if self.history else None
        delta = t-self.arx_observed if self.arx_observed is not None else zeros
        frame = observer_frame(self,t,cmd,previous,delta,m)
        pred = self.net.dynamics(zone_features(frame,self.forecast),self.zone_ahu)
        self.neural_air,self.neural_free = t,pred[:,0]
        low,high,mode = super()._band(obs,t)
        self.model_error = .5*(self.model_error+pred[:,1])
        hour = m['hour']
        pre = self.prestart and 2<=hour<6 and m['rem_to_start_h']<=4
        day = self.daytime and mode and hour<=18+50/60+1e-5
        if not (pre or day):
            return low,high,mode
        lo,hi = self.comfort_band
        gain = self.reference_observer.theta[:,5]
        cap = m['max_flow']
        heat = np.maximum(lo-t,0)/np.maximum(gain*.45*cap*1.2072*np.maximum(308.15-t,1)+pred[:,0],.04)
        cool = np.maximum(t-hi,0)/np.maximum(gain*.45*cap*1.2072*np.maximum(t-285,1)-pred[:,0],.04)
        inputs = advisor_inputs(t,lo,hi,self.slab_fast,self.slab_slow,outside,frame['ref_free_drift'],
                pred[:,0],pred[:,1],6*frame['ref_free_drift']+pred[:,2],np.maximum(heat,cool),
                (np.maximum(self.zone_area,1),self.zone_ua,cap,gain),self.forecast,
                (m['hod_sin'],m['hod_cos'],np.clip(m['rem_to_start_h']/4,0,1),
                 np.clip(m['rem_to_end_h']/13,0,1),float(2<=hour<6),float(mode),
                 float(self.weekend),m['occ_total']/max(1,self.max_obs_occ),self.morning_zero_steps/6,
                 (m['water_k']-330)/20,self._gas_to_elec_ratio(hour)))
        zones,ahu,boiler = (self.blend*y for y in self.net.advisor(inputs,self.zone_ahu))
        if pre:
            zl,zh = zones[:,0],zones[:,1]
            if round(hour*12)==71:
                zl,zh = np.clip(zl,-.05,.15),np.clip(zh,-.15,.05)
            low,high = low+zl,high+zh
            if round(hour*12)<71:
                low = np.where((zl>0)&(t<lo),np.maximum(low,np.minimum(lo+.08,t+pred[:,0]+zl)),low)
                high = np.where((zh<0)&(t>hi),np.minimum(high,np.maximum(hi-.08,t+pred[:,0]+zh)),high)
            self._early_tank_preheat |= bool(np.any((zl>0)&(low>t+pred[:,0])))
        if day:
            low,high = low+zones[:,2],high-zones[:,3]
            self.adjustments = (ahu,boiler)
        low,high = self._ordered_band(low,high)
        return low,high,mode

    def _candidate_objectives(self,group,*args):
        if self.adjustments is None:
            return super()._candidate_objectives(group,*args)
        shadow = self.parameters['comfort_cost']
        try:
            # The runtime pools only populated AHUs.
            k = np.searchsorted(np.unique(self.zone_ahu),self.zone_ahu[group[0]])
            self.parameters['comfort_cost'] = shadow*math.exp(self.adjustments[0][k])
            return super()._candidate_objectives(group,*args)
        finally:
            self.parameters['comfort_cost'] = shadow

    def _water_target(self):
        v4 = super()._water_target()
        if self.adjustments is None or not self._active_q or self.eb_active_reheat_w<=10:
            return v4
        q = np.concatenate(self._active_q)
        sa = np.concatenate(self._active_sa)
        rem = self.step_meta['rem_to_end_h']
        shift,logit = self.adjustments[1]
        floor = np.clip(np.max(sa+q/(self.WATER_VALVE_CAPACITY*math.sqrt(self.MIN_ACTIVE_DP_BAR))+2),310,350)
        drain_floor = np.clip(np.max(sa+q/(self.WATER_VALVE_CAPACITY*math.sqrt(self.DRAIN_MAX_DP_BAR))+2),310,350)
        available = self.TANK_CAP_J_PER_K*max(0.,self.water_target_observed-drain_floor)
        remaining = max(self.eb_active_reheat_w,self._ema_reheat_w)*max(0.,rem*3600-300)
        if (rem<=6 and self.forecast[3]>0 and logit>math.log(.7/.3)
                and available>=self.DRAIN_ENERGY_RATIO*remaining):
            self.held_water_target = 310.
        elif v4>310:
            self.held_water_target = float(np.clip(v4+shift,floor,350))
        return float(self.held_water_target if self.held_water_target is not None else v4)


class V5_A2_Prestart(V5_A1_WeatherDyn):
    name = 'V5_A2_Prestart'
    prestart = True


class V5_A3_Daytime(V5_A1_WeatherDyn):
    name = 'V5_A3_Daytime'
    daytime = True


class V5_A4_Full(V5_A2_Prestart):
    name = 'V5_A4_Full'
    daytime = True


class V5_A5_FullBlend05(V5_A4_Full):
    name = 'V5_A5_FullBlend05'
    blend = .5


VARIANTS = {'V4_Ref':FlowSlabMpcPolicy,**{cls.name:cls for cls in
    (V5_A1_WeatherDyn,V5_A2_Prestart,V5_A3_Daytime,V5_A4_Full,V5_A5_FullBlend05)}}
