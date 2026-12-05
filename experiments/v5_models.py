"""Shared causal features and NumPy deployment. Torch is loaded only on demand."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib

import numpy as np

HORIZONS = (3, 6, 12, 24, 48, 72)
LAGS = (3, 6, 12, 24, 36, 72, 144, 216, 288)
ZONE_DIM = 36
ADVISOR_DIM = 32


def weather_features(history, hour):
    series = np.asarray(history, dtype=np.float32)
    now = series[-1]
    angle = hour * math.pi / 12
    result = [(now - 290.) / 15]
    result.extend((now - series[max(0, len(series)-1-lag)]) / 10 for lag in LAGS)
    for window in (series[-36:], series[-288:]):
        result.extend((value - now) / 10 for value in (window.min(), window.max(), window.mean()))
    result.extend((series[-36:].std()/5, series[-288:].std()/10, math.sin(angle),
                   math.cos(angle), math.sin(2*angle), math.cos(2*angle)))
    return np.array(result, dtype=np.float32)


def zone_features(s, forecast):
    """Accept either a single topology or batches of snapshots of that topology."""
    t, r, a = s['T_old'], s['ref_theta'], s['arx_theta']
    ref, arx = s['ref_pred']-t, s['arx_pred']-t
    area = np.maximum(s['zone_area'], 1)
    off = s['conductance_kw_k'] == 0
    prev_off = s['prev_off']
    fields = (ref, arx, arx-ref, s['storage_gate'], s['ref_err'], s['arx_err'],
              (t-295)/5, (s['T_out']-t)/20, (s['slab_fast']-t)/5, (s['slab_slow']-t)/5,
              (s['T_group']-t)/5, s['slab_alpha'], s['delta_prev'], s['prev_power_kw']/10,
              s['curr_power_kw']/10, s['conductance_kw_k']/5, s['reheat_kw']/10, off,
              off*(1-prev_off), (1-off)*prev_off, np.log(area/50), s['zone_ua']/area,
              s['max_flow']/area, r[...,1], r[...,2], r[...,4], r[...,5], a[...,2],
              a[...,3], a[...,5], s['mode_now'], s['mode_next'], s['hod_sin'], s['hod_cos'],
              forecast[...,2,None]/5, forecast[...,3,None]/5)
    return np.stack(np.broadcast_arrays(*fields), axis=-1).astype(np.float32)


def observer_frame(p, t, command, previous, delta, meta):
    ref = p.reference_observer
    g = command['conductance']/1000
    q = command['reheat']/1000
    sa, outside = command['supply'], command['outside']
    previous_power = (previous['conductance']*(previous['supply']-t)+previous['reheat'])/1000 if previous else np.zeros_like(t)
    r, a = ref.theta, p.arx_theta
    group = p._group_temperature(t)
    slow = command['slow']
    ref_free = (r[:,0]+r[:,1]*np.clip((outside-t)/20,-5,5)+r[:,2]*np.clip((slow-t)/5,-5,5)
                +r[:,3]*np.clip((group-t)/5,-5,5)+r[:,4]*meta['mode_now']+ref.residual)
    mult = 1+a[:,1]/20
    arx_free = (a[:,0]+a[:,1]*np.clip((outside-t)/20,-5,5)+a[:,2]*np.clip(delta,-8,8)
                +a[:,3]*np.clip(previous_power,-100,100)+a[:,4]*meta['mode_now']+p.arx_residual)/mult
    power = g*(sa-t)+q
    return dict(meta, T_old=t, ref_pred=t+(ref_free+r[:,5]*power)/(1+r[:,5]*g),
                arx_pred=t+(arx_free+a[:,5]/mult*power)/(1+a[:,5]/mult*g),
                ref_free_drift=ref_free, storage_gate=p.storage_gate, ref_err=p.reference_prefit_error,
                arx_err=p.storage_prefit_error, slab_fast=command['slab_fast'], slab_slow=command['slab_slow'],
                slab_alpha=p.slab_alpha, T_group=group, T_out=outside, delta_prev=delta,
                prev_power_kw=previous_power, curr_power_kw=power, conductance_kw_k=g, reheat_kw=q,
                supply_k=sa, prev_off=(previous['conductance']==0 if previous else np.ones_like(t)),
                zone_area=p.zone_area, zone_ua=p.zone_ua, ref_theta=r, arx_theta=a,
                ref_residual=ref.residual, arx_residual=p.arx_residual)


def schedule_meta(p, obs):
    hour = p._hour(obs)
    now = bool(obs[p.comfort_now_index]>.5)
    soon = bool(obs[p.comfort_soon_index]>.5)
    tick = round(hour*12)
    mode_next = soon if tick == round(p.start_hour*12)-1 else now and tick != round(p.end_hour*12)-1
    angle = hour*math.pi/12
    caps = np.full(p.n_zones, 2.)
    mask = p.zone_flow_obs >= 0
    flows = obs[p.zone_flow_obs[mask]]
    caps[mask] = np.clip(np.where(np.isfinite(flows)&(flows>0),flows,2),.01,100)
    return dict(hour=hour, mode_now=float(now), mode_next=float(mode_next), hod_sin=math.sin(angle),
                hod_cos=math.cos(angle), rem_to_start_h=p._hours_until_next_weekday_start(obs,hour),
                rem_to_end_h=(p.end_hour-hour)%24, occ_total=float(obs[p.occupancy_index]),
                max_flow=caps, water_k=p._temperature(obs,p.water_sensor,'supply_water_temperature_sensor',340.))


def stack_fields(fields, torch=None):
    if torch is None:
        return np.stack(np.broadcast_arrays(*fields),axis=-1).astype('f4')
    return torch.stack(torch.broadcast_tensors(*fields),dim=-1)


def advisor_inputs(t, lo, hi, fast, slow, out, ref, drift, sigma, coast, recovery, geom,
                   forecast, schedule, torch=None):
    area, ua, cap, gain = geom
    log = np.log if torch is None else torch.log
    return stack_fields(((t-295)/5,(lo-t)/5,(t-hi)/5,(fast-t)/5,(slow-t)/5,(out-t)/20,
                         ref,drift,sigma,coast,recovery/24,log(area/50),ua/area,cap/area,gain,
                         *(forecast[...,j]/10 for j in range(6)),*schedule),torch)


def bound(x, low, high, torch=None):
    # Maps zero exactly to zero with finite, nonzero derivative at the origin.
    v = np.tanh(x) if torch is None else torch.tanh(x)
    return 2*(-low)*high*v / ((high-low)-(high+low)*v)


def encode_weights(models,mean,std):
    arrays = {prefix+'.'+key:t.detach().cpu().numpy().astype('<f2') for prefix,model in models.items()
              for key,t in model.state_dict().items()}
    arrays.update(mean=np.asarray(mean,dtype='<f4'),std=np.asarray(std,dtype='<f4'))
    raw = bytearray()
    schema = {}
    for key,value in sorted(arrays.items()):
        schema[key] = [list(value.shape),value.dtype.str,len(raw)]
        raw.extend(value.tobytes())
    header = json.dumps(schema,sort_keys=True,separators=(',',':')).encode()
    payload = len(header).to_bytes(4,'little')+header+raw
    return dict(version=1,sha256=hashlib.sha256(payload).hexdigest(),
                payload=base64.b64encode(zlib.compress(payload,9)).decode())


class V5NeuralRuntime:
    """Inference accepts dense zones plus their AHU assignments in any order."""
    def __init__(self,weights):
        raw = zlib.decompress(base64.b64decode(weights['payload'],validate=True))
        if weights['version']!=1 or hashlib.sha256(raw).hexdigest()!=weights['sha256']:
            raise ValueError('Invalid V5 weights')
        end = 4+int.from_bytes(raw[:4],'little')
        self.w = {k:np.frombuffer(raw,dtype=d,count=math.prod(s),offset=end+off).reshape(s).astype('f4')
                  for k,(s,d,off) in json.loads(raw[4:end]).items()}

    @staticmethod
    def sigmoid(x):
        return 1/(1+np.exp(-np.clip(x,-60,60)))

    def silu(self,x):
        return x*self.sigmoid(x)

    def linear(self,x,p):
        return np.einsum('...i,ji->...j',x,self.w[p+'.weight'],optimize=False)+self.w[p+'.bias']

    def weather(self,x):
        h = self.silu(self.linear(x,'weather.input'))
        for i in range(2):
            h = h+self.silu(self.linear(h,f'weather.blocks.{i}'))
        return self.linear(h,'weather.head')

    def encoder(self,x,p):
        h = self.linear(x,p+'.enc.0')
        h = h-h.mean(axis=-1,keepdims=True)
        h = h/np.sqrt((h*h).mean(axis=-1,keepdims=True)+1e-5)
        h = self.silu(h*self.w[p+'.enc.1.weight']+self.w[p+'.enc.1.bias'])
        return self.silu(self.linear(h,p+'.enc.3'))

    def head(self,x,p):
        return self.linear(self.silu(self.linear(x,p+'.0')),p+'.2')

    def topology(self,idx):
        if getattr(self,'_idx',None) is None or not np.array_equal(self._idx,idx):
            self._idx = np.array(idx,copy=True)
            groups,inv = np.unique(idx,return_inverse=True)
            self._inv = inv
            self._order = np.argsort(inv,kind='stable')
            counts = np.bincount(inv)
            self._starts = np.r_[0,np.cumsum(counts)[:-1]]
            self._counts = counts[:,None].astype('f4')
        return self._inv,self._order,self._starts,self._counts

    def dynamics(self,x,idx):
        h = self.encoder(np.clip((x-self.w['mean'])/self.w['std'],-12,12),'zone')
        inv,order,starts,counts = self.topology(idx)
        mean = np.add.reduceat(h[order],starts,axis=0)/counts
        y = self.head(np.concatenate((h,mean[inv]),axis=-1),'zone.head')
        w = self.sigmoid(y[:,0]+4*x[:,3]-2)
        return np.stack((x[:,0]+w*(x[:,1]-x[:,0])+.5*np.tanh(y[:,1]),
                         .003+.45*self.sigmoid(y[:,2]-3),2*np.tanh(y[:,3])),axis=-1)

    def advisor(self,x,idx):
        h = self.encoder(x,'advisor')
        inv,order,starts,counts = self.topology(idx)
        sorted_h = h[order]
        pool = np.concatenate((np.add.reduceat(sorted_h,starts,axis=0)/counts,
                               np.maximum.reduceat(sorted_h,starts,axis=0)),axis=-1)
        z = self.head(np.concatenate((h,pool[inv]),axis=-1),'advisor.zone_head')
        a = self.head(pool,'advisor.ahu_head')[:,0]
        b = self.head(pool.mean(axis=0),'advisor.boiler_head')
        return (bound(z,np.array([-8,-4,-.04,-.04],dtype='f4'),np.array([4,8,.25,.25],dtype='f4')),
                bound(a,-2.2,.5),np.array([bound(b[0],-15,8),b[1]],dtype='f4'))


def _torch_models():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class WeatherForecastNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(22,64)
            self.blocks = nn.ModuleList([nn.Linear(64,64) for _ in range(2)])
            self.head = nn.Linear(64,6)

        def forward(self,x):
            h = F.silu(self.input(x))
            for block in self.blocks:
                h = h+F.silu(block(h))
            return self.head(h)

    def encoder(n):
        return nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())

    def head(n,h,m):
        net = nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,m))
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        return net

    def pool(h,mask):
        return (h*mask[...,None]).sum(-2)/mask.sum(-1,keepdim=True).clamp_min(1)

    class ZoneResidualNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = encoder(ZONE_DIM)
            self.head = head(64,48,4)

        def forward(self,x,mask,mean,std):
            h = self.enc(((x-mean)/std).clamp(-12,12))
            m = pool(h,mask).unsqueeze(-2).expand_as(h)
            y = self.head(torch.cat((h,m),-1))
            w = torch.sigmoid(y[...,0]+4*x[...,3]-2)
            return torch.stack((x[...,0]+w*(x[...,1]-x[...,0])+.5*y[...,1].tanh(),
                                .003+.45*torch.sigmoid(y[...,2]-3),2*y[...,3].tanh()),-1)

    class NeuralMpcAdvisor(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = encoder(ADVISOR_DIM)
            self.zone_head = head(96,48,4)
            self.ahu_head = head(64,32,1)
            self.boiler_head = head(64,32,2)

        def forward(self,x,mask):
            h = self.enc(x)
            live = mask.any(-1)
            maximum = h.masked_fill(~mask[...,None],-1e4).amax(-2)*live[...,None]
            p = torch.cat((pool(h,mask),maximum),-1)
            z = self.zone_head(torch.cat((h,p.unsqueeze(-2).expand(*h.shape[:-1],64)),-1))
            a = self.ahu_head(p)[...,0]
            b = self.boiler_head(pool(p,live))
            return (bound(z,z.new_tensor([-8,-4,-.04,-.04]),z.new_tensor([4,8,.25,.25]),torch),
                    bound(a,-2.2,.5,torch),torch.stack((bound(b[...,0],-15,8,torch),b[...,1]),-1))

    return WeatherForecastNet,ZoneResidualNet,NeuralMpcAdvisor


def __getattr__(name):
    names = ('WeatherForecastNet','ZoneResidualNet','NeuralMpcAdvisor')
    if name in names:
        globals().update(zip(names,_torch_models()))
        return globals()[name]
    raise AttributeError(name)


class DiffHvacRollout:
    """Batched closed-loop surrogate. Axes are building, AHU, terminal.

    Static observer coefficients come only from the window initial condition.
    The only time-indexed inputs are weather, clock, calendar, tariff and occupancy.
    """
    def __init__(self,zone,advisor,mean,std):
        self.zone,self.advisor,self.mean,self.std = zone,advisor,mean,std

    def __call__(self,s,weather,temperature=150.,baseline=False):
        import torch
        mask = s['mask']
        live = mask.any(-1)
        ahus = live.sum(-1)
        nzone = mask.sum((-1,-2))
        area,ua,cap = s['zone_area'].clamp_min(1),s['zone_ua'],s['max_flow'].clamp_min(.01)
        r,a = s['ref_theta'],s['arx_theta']
        gain = r[...,5].clamp_min(.01)
        alpha,gate = s['slab_alpha'],s['storage_gate']
        er,ea = s['ref_err'],s['arx_err']
        ones = torch.ones_like(area)
        zero = torch.zeros_like(area)
        t,fast,slow = s['T_old'],s['slab_fast'],s['slab_slow']
        prev,delta,prev_off = s['prev_power_kw'],s['delta_prev'],s['prev_off']
        water = s['water_k']
        ema_load = water*0
        lo,hi = s['comfort_band'][:,0,None,None],s['comfort_band'][:,1,None,None]
        sp = t.new_tensor([285.,291.,298.,305.]).repeat_interleave(4)[None,None,:,None]
        rec = t.new_tensor([0.,.25,.5,.7]).repeat(4)[None,None,:,None]
        arx_gain = a[...,5]/(1+a[...,1]/20)
        geom = (area,ua,cap,gain)
        static_x = (torch.log(area/50),ua/area,cap/area,r[...,1],r[...,2],r[...,4],gain,
                    a[...,2],a[...,3],a[...,5])
        group_area = (area*mask).sum(-1,keepdim=True).clamp_min(1)
        total = t.new_zeros(len(t))
        penalty = total.clone()
        for j in range(s['hour'].shape[0]):
            def timed(key):
                return s[key][j,:,None,None]
            out,mode,nxt = timed('T_out'),timed('mode_now'),timed('mode_next')
            hour = timed('hour')
            forecast = weather[j,:,None,None,:]
            sin,cos = timed('hod_sin'),timed('hod_cos')
            pre = (hour>=2)&(hour<6)&(timed('rem_to_start_h')<=4)
            day = (mode>0)&(hour<19-1/12-.001)
            group = (t*area*mask).sum(-1,keepdim=True)/group_area
            slab = slow+alpha*(fast-slow)
            ambient = ((out-t)/20).clamp(-5,5)
            ref = (r[...,0]+r[...,1]*ambient+r[...,2]*((slab-t)/5).clamp(-5,5)
                   +r[...,3]*((group-t)/5).clamp(-5,5)+r[...,4]*mode+s['ref_residual'])
            arx = (a[...,0]+a[...,1]*ambient+a[...,2]*delta.clamp(-8,8)
                   +a[...,3]*prev.clamp(-100,100)+a[...,4]*mode+s['arx_residual'])/(1+a[...,1]/20)

            def advance(g,q,sa):
                pw = g*(sa-t)+q
                rd = (ref+gain*pw)/(1+gain*g)
                ad = (arx+arx_gain*pw)/(1+arx_gain*g)
                off = (g==0).float()
                x = stack_fields((rd,ad,ad-rd,gate,er,ea,(t-295)/5,ambient,(fast-t)/5,
                                  (slow-t)/5,(group-t)/5,alpha,delta,prev/10,pw/10,g/5,q/10,
                                  off,off*(1-prev_off),(1-off)*prev_off,*static_x,mode,nxt,sin,cos,
                                  forecast[...,2]/5,forecast[...,3]/5),torch)
                return self.zone(x,mask,self.mean,self.std)

            free,sigma,coast = advance(zero,zero,out).unbind(-1)
            recovery = torch.maximum((lo-t).relu()/(gain*.45*cap*1.2072*(308.15-t).clamp_min(1)+free).clamp_min(.04),
                                     (t-hi).relu()/(gain*.45*cap*1.2072*(t-285).clamp_min(1)-free).clamp_min(.04))
            gr = timed('gr')
            if baseline:
                z = zero[...,None].expand(*t.shape,4)
                shadow = zero[...,0]
                boiler = total.new_zeros(len(t),2)
            else:
                inp = advisor_inputs(t,lo,hi,fast,slow,out,ref,free,sigma,6*ref+coast,recovery,geom,
                    forecast,(sin,cos,(timed('rem_to_start_h')/4).clamp(0,1),(timed('rem_to_end_h')/13).clamp(0,1),
                              pre.float(),mode,timed('is_weekend'),timed('occ_ratio'),timed('morning_zero_steps')/6,
                              (water[:,None,None]-330)/20,gr),torch)
                z,shadow,boiler = self.advisor(inp,mask)
            penalty = penalty+((z.square()*mask[...,None]).sum((1,2,3))/nzone
                               +(shadow.square()*live).sum(1)/ahus+boiler.square().sum(1))
            arrival = (hour-71/12).abs()<.001
            margin = (.015+.58*er).clamp(.015,.25)
            control = (day & ~((timed('occ_total')==0)&(timed('morning_zero_steps')>=3)))
            progress = (hour-5).clamp(0,1)
            ramp = pre & (hour>=5)
            # Same scheduled targets as frozen V4 on its compact surrogate grid.
            low = torch.where(control,lo+margin,torch.where(ramp,lo-5*(1-torch.where((t<lo)&(slab<lo)&(er<.08),3*progress.square()-2*progress.pow(3),progress))+.08,200.))
            high = torch.where(control,hi-margin,torch.where(ramp,hi+1*(1-progress)-.08,340.))
            deficit = (lo+.08-t).relu()
            rem_steps = (timed('rem_to_start_h')*12).clamp_min(1)
            cold = (lo-out>=24)&(deficit>=7.5)
            early_heat = pre&~ramp&cold&(recovery>=rem_steps)
            early_tank = pre&~ramp&cold&(recovery>=rem_steps-4)
            low = torch.where(early_heat,torch.minimum(lo+.08,t+deficit/rem_steps+.15),low)
            low = torch.where(pre&arrival,lo+.06,low)
            high = torch.where(pre&arrival,hi-.06,high)
            zl,zh,ml,mh = z.unbind(-1)
            zl = torch.where(arrival,zl.clamp(-.05,.15),zl)
            zh = torch.where(arrival,zh.clamp(-.15,.05),zh)
            low = low+pre*zl+day*ml
            high = high+pre*zh-day*mh
            low = torch.where(pre&~arrival&(zl>0)&(t<lo),torch.maximum(low,torch.minimum(lo+.08,t+free+zl)),low)
            high = torch.where(pre&~arrival&(zh<0)&(t>hi),torch.minimum(high,torch.maximum(hi-.08,t+free+zh)),high)
            mid = (low+high)/2
            low,high = torch.minimum(low,mid-.02),torch.maximum(high,mid+.02)

            def cand(x):
                return x.unsqueeze(-2)
            c,t0,low0,high0,free0,gain0 = map(cand,(cap,t,low,high,free,gain))
            tw = water[:,None,None,None]
            heat = (low0-t0-free0)*1000/gain0
            cool = (t0+free0-high0).relu()*1000/gain0
            heat_flow = heat.relu()/(1207.2*(308.15-low0).clamp_min(.5))
            def allocate(ret):
                mixed = rec*ret+(1-rec)*cand(out)
                sa = torch.minimum(mixed,sp)
                need = torch.maximum(cool/(1207.2*(high0-sa).clamp_min(.05)),
                    torch.minimum(heat_flow,125.4*math.sqrt(20)*(tw-sa).relu()/(1207.2*(308.15-sa).clamp_min(.1))))
                pressure = (2000*((need/c)*cand(mask)).amax(-1,keepdim=True).square()).clamp(200,2000)
                available = c*(pressure/2000).sqrt()
                return (need/available).clamp(.1,1)*available*cand(mask),pressure
            flow,_ = allocate(cand(group))
            def ret(flow):
                return (flow*t0).sum(-1,keepdim=True)/flow.sum(-1,keepdim=True).clamp_min(1e-9)
            flow,pressure = allocate(ret(flow))
            mixed = rec*ret(flow)+(1-rec)*cand(out)
            sa = torch.minimum(mixed,sp)
            g = 1.2072*flow
            q = torch.minimum((heat+1000*g*(low0-sa)).relu(),
                  torch.minimum(1000*g*(308.15-sa).relu(),125.4*math.sqrt(20)*(tw-sa).relu()))*cand(mask)
            fan = flow.sum(-1)*pressure[...,0]*(2-rec[...,0])/.9
            chiller = flow.sum(-1)*1207.2*(mixed-sa).relu()[...,0]/3.5
            valve = q/(125.4*(tw-sa).clamp_min(.5))
            pump = valve.sum(-1)*(.108/3600)*1e5*valve.amax(-1).square().clamp_max(20)/.98
            pred = t0+(free0+gain0*(g*(sa-t0)+q/1000))/(1+gain0*g)
            def violation(temp,l,h):
                d = (l-temp).relu()+(temp-h).relu()
                return ((d+2*d.square())*cand(mask)).sum(-1)
            weight = 65000*torch.exp(shadow*day[...,0])
            obj = fan+chiller+pump+gr*q.sum(-1)+weight[...,None]*violation(pred,low0,high0)
            off = weight[...,None]*violation(t0+free0,low0,high0)
            prob = torch.softmax(-torch.cat((obj,off),-1)/temperature,-1)[...,:-1]
            g_mix = (prob[...,None]*g).sum(-2)
            q_mix = (prob[...,None]*q).sum(-2)
            sa_mix = (prob[...,None]*g*sa).sum(-2)/g_mix.clamp_min(1e-9)
            next_delta = advance(g_mix,q_mix/1000,sa_mix)[...,0].clamp(-8,8)
            tn = t+next_delta
            qsum = q_mix.sum((-1,-2))
            # One common pressure sized to the most demanding terminal in the building.
            vsdp = q_mix/(125.4*(water[:,None,None]-sa_mix).clamp_min(.5))
            pump_b = vsdp.sum((-1,-2))*.108/3600*1e5*vsdp.amax((-1,-2)).square().clamp_max(20)/.98
            power = (prob*(fan+chiller)).sum((-1,-2))+pump_b
            floor = torch.where(q_mix>10,sa_mix+q_mix/(125.4*4)+2,310.).amax((-1,-2)).clamp(310,350)
            rem = timed('rem_to_end_h')[:,0,0]
            ema_load = torch.where(qsum>10,torch.where(ema_load>1,.85*ema_load+.15*qsum,qsum),ema_load)
            load = torch.maximum(qsum,ema_load)
            grid = floor[:,None]+(350-floor[:,None])*torch.linspace(0,1,21,device=t.device)
            frac = q_mix[:,None]/(125.4*(grid[:,:,None,None]-sa_mix[:,None]).clamp_min(.5))
            dp = frac.amax((-1,-2)).square()
            pump_grid = frac.sum((-1,-2))*(.108/3600)*1e5*dp/.98
            extra = 6.27e6*(grid-water[:,None]).relu()
            stranded = ((extra-.5*load[:,None]*rem[:,None].clamp_max(6)*3600)/extra.clamp_min(1)).clamp(0,1)
            costs = pump_grid+gr[:,0,:]*(6.25*(grid-out[:,0,:]).relu()+stranded*extra/1800)+400*(dp-13).relu()
            selected = grid.gather(1,costs.argmin(1,keepdim=True)).squeeze(1)
            preheat = (early_tank | (pre&(zl>0)&(low>t+free)&mask)).any((-1,-2))
            target = torch.where(qsum>10,selected,310.)
            drain_floor = torch.where(q_mix>10,sa_mix+q_mix/(125.4*math.sqrt(13))+2,310.).amax((-1,-2)).clamp(310,350)
            sufficient = 6.27e6*(water-drain_floor).relu()>=.90*load*(rem*3600-300).clamp_min(0)
            v4_drain = ((mode[:,0,0]>0)&(rem<=4)&(water>drain_floor+1)&
                        (sufficient|((rem<=1)&(out[:,0,0]>260))))
            target = torch.where(v4_drain,310.,target)
            target = torch.where((target>310)&day[:,0,0],torch.maximum(floor,(target+boiler[:,0]).clamp_max(350)),target)
            target = torch.where(preheat,target.clamp_min(348),target)
            eligible = day[:,0,0]&(rem<=6)&(forecast[:,0,0,3]>0)&sufficient
            drain = torch.sigmoid(8*(boiler[:,1]-.8473))
            if baseline:
                drain = torch.zeros_like(drain)
            else:
                # Straight-through hard threshold; the untrained logit is inactive.
                drain = (drain>.5).float()+drain-drain.detach()
            target = target+eligible*drain*(310-target)
            draw = qsum+6.25*(water-out[:,0,0]).relu()
            gas = torch.minimum((6.27e6*(target-water)/300+draw).relu(),draw+6.27e6*.5/60)
            water = water+300*(gas-draw)/6.27e6
            loss = (timed('grade_lo')-tn).relu()+(tn-timed('grade_hi')).relu()
            people = s['people'][j]
            comfort = (torch.where(loss<=5,loss/5,1+((loss-5)/5).square())*people).sum((-1,-2))/people.sum((-1,-2)).clamp_min(1)
            ce,ke = timed('grade_ce')[:,0,0],timed('grade_ke')[:,0,0]
            cg,kg = timed('grade_cg')[:,0,0],53.12/293.07107
            total = total+.6*(timed('occ_frac')[:,0,0]>0)*comfort + .2/ahus*(
                (ce*power+cg*gas)/(ce*80000+cg*205000)+(ke*power+kg*gas)/(ke*80000+kg*205000))
            fast,slow = fast+(t-fast)/12,slow+(t-slow)/60
            prev,delta,prev_off,t = g_mix*(sa_mix-tn)+q_mix/1000,next_delta,(g_mix==0).float(),tn
        steps = len(weather)
        return total.mean()/steps,penalty.mean()/steps
