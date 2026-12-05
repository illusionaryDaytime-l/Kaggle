"""V6 numeric models. Deployment imports NumPy alone. Training resolves torch classes lazily."""
from __future__ import annotations

import math

import numpy as np

from experiments.v5_models import (DiffHvacRollout, V5NeuralRuntime, advisor_inputs, bound,
                                   encode_weights, stack_fields)


def features38(x, water, occupancy):
    return np.concatenate((x, *(np.broadcast_to(v, x.shape[:-1])[..., None]
                                for v in ((water-330)/20, occupancy))), axis=-1).astype('f4',copy=False)


def pressure_fraction(t, ref, lo, hi, gain, cap, maximum):
    """Required ideal flow at design SAT divided by the terminal's design flow."""
    heat = maximum(lo-t-ref, 0) / maximum(308.15-lo, .5)
    cool = maximum(t+ref-hi, 0) / maximum(hi-285., .05)
    return maximum(heat, cool) / maximum(1.2072*gain*cap, 1e-6)


class V6NeuralRuntime(V5NeuralRuntime):
    def __init__(self, weights):
        super().__init__(weights)
        self.ens = {}
        for k in self.w:
            if k.startswith('zone_ens.members.0.'):
                suffix = k.split('.', 3)[-1]
                array = np.stack([self.w[f'zone_ens.members.{i}.{suffix}'] for i in range(3)])
                self.ens[suffix] = (array.transpose(0,2,1).copy() if array.ndim == 3 else array[:,None,:])

        self.input_weights = self.ens['input.weight'].transpose(1,0,2).reshape(38,-1).copy()

    def linear(self, x, p):
        bias = self.w[p+'.bias']
        y = np.dot(x.reshape(-1,x.shape[-1]),self.w[p+'.weight'].T)
        return y.reshape(*x.shape[:-1],len(bias))+bias

    def _predict(self, x, idx=None):
        # Axes are member, flattened candidate/terminal, channel until pooling.
        w = self.ens
        shape = x.shape[:-1]
        flat = x.reshape(-1,38)
        def layer(h, key):
            # Independent GEMMs keep NumPy 2.0 / Accelerate's batched-matmul
            # exception flags from reporting spurious divide-by-zero on finite data.
            y = np.stack([np.dot(a,b) for a,b in zip(h,w[key+'.weight'])])
            return y+w[key+'.bias']
        standardized = np.clip((flat-self.w['mean'])/self.w['std'], -12,12)
        h = np.dot(standardized,self.input_weights).reshape(-1,3,72).transpose(1,0,2)+w['input.bias']
        h -= h.mean(-1, keepdims=True)
        h /= np.sqrt((h*h).mean(-1,keepdims=True)+1e-5)
        h = self.silu(h*w['norm.weight']+w['norm.bias'])
        h = self.silu(h+layer(h, 'residual'))
        h = self.silu(layer(h, 'project')).reshape(3,*shape,36)
        if idx is None:
            pooled = np.broadcast_to(h.mean(-2, keepdims=True), h.shape)
        else:
            inv, order, starts, counts = self.topology(idx)
            pooled = (np.add.reduceat(h[:,order], starts, axis=1)/counts)[:,inv]
        joined = np.concatenate((h,pooled), axis=-1).reshape(3,-1,72)
        y = layer(self.silu(layer(joined,'head.0')), 'head.2')
        delta = flat[:,0]+self.sigmoid(y[...,0]+4*flat[:,3]-2)*(flat[:,1]-flat[:,0])+.5*np.tanh(y[...,1])
        if idx is None:
            return delta.mean(0).reshape(shape)
        return np.stack((delta.mean(0), .003+.45*self.sigmoid(y[...,2]-3).mean(0),
                         2*np.tanh(y[...,3]).mean(0), delta.std(0)),axis=-1)

    def dynamics(self,x,idx):
        return self._predict(x,idx)

    def dynamics_group(self,x):
        return self._predict(x)

    def advice(self, x, idx, head):
        prefix = 'advisor_'+head+'_v3'
        h = self.encoder(x,prefix)
        inv,order,starts,counts = self.topology(idx)
        p = np.concatenate((np.add.reduceat(h[order],starts)/counts,np.maximum.reduceat(h[order],starts)),axis=-1)
        z = self.head(np.concatenate((h,p[inv]),axis=-1),prefix+'.zone_head')
        if head=='pre':
            return bound(z,np.array([-8,-4],'f4'),np.array([4,8],'f4'))
        a = self.head(p,prefix+'.ahu_head')[...,0]
        b = self.head(p.mean(0),prefix+'.boiler_head')
        return bound(z,-.03,.10),bound(a,-1.8,.2),np.array([bound(b[0],-10,5),b[1]],'f4')


def _torch_models():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from experiments.v5_models import WeatherForecastNet

    def head(n,h,out):
        seq = nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,out))
        nn.init.zeros_(seq[-1].weight)
        nn.init.zeros_(seq[-1].bias)
        return seq

    def pool(x,mask):
        return (x*mask[...,None]).sum(-2)/mask.sum(-1,keepdim=True).clamp_min(1)

    class ZoneMember(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(38,72)
            self.norm = nn.LayerNorm(72)
            self.residual = nn.Linear(72,72)
            self.project = nn.Linear(72,36)
            self.head = head(72,48,4)

        def forward(self,x,mask,mean,std):
            h = F.silu(self.norm(self.input(((x-mean)/std).clamp(-12,12))))
            h = F.silu(self.project(F.silu(h+self.residual(h))))
            y = self.head(torch.cat((h,pool(h,mask).unsqueeze(-2).expand_as(h)),-1))
            w = torch.sigmoid(y[...,0]+4*x[...,3]-2)
            return torch.stack((x[...,0]+w*(x[...,1]-x[...,0])+.5*y[...,1].tanh(),
                                .003+.45*(y[...,2]-3).sigmoid(),2*y[...,3].tanh()),-1)

    class ZoneResidualEnsembleV6(nn.Module):
        def __init__(self):
            super().__init__()
            self.members = nn.ModuleList([ZoneMember() for _ in range(3)])

        def forward(self,x,mask,mean,std):
            p = torch.stack([m(x,mask,mean,std) for m in self.members])
            # vector_norm has a defined zero subgradient when every member agrees.
            d = p[...,0]
            epistemic = torch.linalg.vector_norm(d-d.mean(0),dim=0)/math.sqrt(3)
            return torch.cat((p.mean(0),epistemic.unsqueeze(-1)),-1)

    class NeuralMpcAdvisorV6(nn.Module):
        def __init__(self,kind):
            super().__init__()
            self.kind = kind
            self.enc = nn.Sequential(nn.Linear(33,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
            self.zone_head = head(96,48,2)
            if kind=='day':
                self.ahu_head = head(64,32,1)
                self.boiler_head = head(64,32,2)

        def forward(self,x,mask):
            h = self.enc(x)
            live = mask.any(-1)
            p = torch.cat((pool(h,mask),h.masked_fill(~mask[...,None],-1e4).amax(-2)*live[...,None]),-1)
            z = self.zone_head(torch.cat((h,p.unsqueeze(-2).expand(*h.shape[:-1],64)),-1))
            zero = torch.zeros_like(z)
            if self.kind=='pre':
                z = bound(z,z.new_tensor([-8,-4]),z.new_tensor([4,8]),torch)
                return torch.cat((z,zero),-1),torch.zeros_like(p[...,0]),torch.zeros_like(p[...,0,:2])
            b = self.boiler_head(pool(p,live))
            return (torch.cat((zero,bound(z,-.03,.10,torch)),-1),
                    bound(self.ahu_head(p)[...,0],-1.8,.2,torch),
                    torch.stack((bound(b[...,0],-10,5,torch),b[...,1]),-1))

    return WeatherForecastNet,ZoneResidualEnsembleV6,NeuralMpcAdvisorV6


def __getattr__(name):
    names = ('WeatherForecastNet','ZoneResidualEnsembleV6','NeuralMpcAdvisorV6')
    if name in names:
        globals().update(zip(names,_torch_models()))
        return globals()[name]
    raise AttributeError(name)


class DiffHvacRolloutV3(DiffHvacRollout):
    """Batched closed-loop surrogate. Axes are building, AHU, terminal.

    Static observer coefficients come only from the window initial condition.
    The only time-indexed inputs are weather, clock, calendar, tariff and occupancy.
    """
    def __call__(self,s,weather,temperature=150.,baseline=False,legacy=False):
        import torch
        mask = s['mask']
        live = mask.any(-1)
        ahus = live.sum(-1)
        nzone = mask.sum((-1,-2))
        area,ua,cap = s['zone_area'].clamp_min(1),s['zone_ua'],s['max_flow'].clamp_min(.01)
        r,a = s['ref_theta'],s['arx_theta']
        gain = r[...,5].clamp_min(1e-6)
        alpha,gate = s['slab_alpha'],s['storage_gate']
        er,ea = s['ref_err'],s['arx_err']
        zero = torch.zeros_like(area)
        t,fast,slow = s['T_old'],s['slab_fast'],s['slab_slow']
        prev,delta,prev_off = s['prev_power_kw'],s['delta_prev'],s['prev_off']
        water = s['water_k']
        ema_load = water*0
        lo,hi = s['comfort_band'][:,0,None,None],s['comfort_band'][:,1,None,None]
        sp = t.new_tensor([285.,288.,291.,295.,300.,305.]).repeat_interleave(5)[None,None,:,None]
        rec = t.new_tensor([0.,.2,.4,.55,.7]).repeat(6)[None,None,:,None]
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
                                  forecast[...,2]/5,forecast[...,3]/5,(water[:,None,None]-330)/20,timed('occ_ratio')),torch)
                return self.zone(x,mask,self.mean,self.std)

            ref_free = ref.clamp(-5,5)
            off_free,sigma,coast,epistemic = advance(zero,zero,out).unbind(-1)
            recovery = torch.maximum((lo-t).relu()/(gain*.45*cap*1.2072*(308.15-t).clamp_min(1)+ref_free).clamp_min(.04),
                                     (t-hi).relu()/(gain*.45*cap*1.2072*(t-285).clamp_min(1)-ref_free).clamp_min(.04))
            gr = timed('gr')
            if baseline:
                z = zero[...,None].expand(*t.shape,4)
                shadow = zero[...,0]
                boiler = total.new_zeros(len(t),2)
            else:
                inp = advisor_inputs(t,lo,hi,fast,slow,out,ref_free,off_free,sigma,6*ref+coast,recovery,geom,
                    forecast,(sin,cos,(timed('rem_to_start_h')/4).clamp(0,1),(timed('rem_to_end_h')/13).clamp(0,1),
                              pre.float(),mode,timed('is_weekend'),timed('occ_ratio'),timed('morning_zero_steps')/6,
                              (water[:,None,None]-330)/20,gr),torch)
                if legacy:
                    z,shadow,boiler = self.advisor(inp,mask)
                    z = torch.cat((z[...,:2],torch.zeros_like(z[...,2:])),dim=-1)
                    shadow,boiler = torch.zeros_like(shadow),torch.zeros_like(boiler)
                else:
                    z,shadow,boiler = self.advisor(torch.cat((inp,epistemic[...,None]),-1),mask)
            mixed = (((t+ref_free-lo).masked_fill(~mask,1e4).amin(-1)<.35)
                     & ((t+ref_free-hi).masked_fill(~mask,-1e4).amax(-1)>-.35))
            fraction = pressure_fraction(t,ref_free,lo,hi,gain,cap,lambda v,w: v.clamp_min(w) if isinstance(w,(int,float)) else torch.maximum(v,w))
            pressure_gate = 2000*(fraction*mask).amax(-1).square()>350
            shadow = torch.where(mixed|pressure_gate,shadow.clamp(-1.8,.2),0.)
            boiler = torch.stack((boiler[:,0].clamp(-10.,5.),boiler[:,1]),-1)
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
            midpoint = (t+lo+.08)/2
            group_mid = (midpoint*area*mask).sum(-1,keepdim=True)/group_area
            sa_mid = .7*group_mid+.3*out
            flow_cap = torch.minimum(cap,125.4*math.sqrt(18)*(348-sa_mid).relu()
                                     /(1207.2*(308.15-sa_mid).clamp_min(1)))
            sustained = ((arx_gain+a[...,3].clamp(min=-.95*a[...,5],max=zero)/(1+a[...,1]/20))
                         /(1-a[...,2].clamp(0,.9)).clamp_min(.15)).clamp(min=.15*gain,max=gain)
            sustained = torch.where(gate.bool(),sustained,.45*gain)
            mid_ref = (r[...,0]+r[...,1]*((out-midpoint)/20).clamp(-5,5)
                       +r[...,2]*((slab-midpoint)/5).clamp(-5,5)
                       +r[...,3]*((group_mid-midpoint)/5).clamp(-5,5)+s['ref_residual']).clamp(-5,0)
            required = deficit/(sustained*flow_cap*1.2072*(308.15-midpoint).clamp_min(1)+mid_ref).clamp_min(.04)
            early_heat = pre&~ramp&cold&(required>=rem_steps)
            early_tank = pre&~ramp&cold&(required>=rem_steps-4)
            low = torch.where(early_heat,torch.minimum(lo+.08,t+deficit/rem_steps+.15),low)
            urgent = ramp&~arrival&(lo-out>=24)&(deficit>=3.5)&(required>=.85*rem_steps)
            low = torch.where(urgent,torch.maximum(low,torch.minimum(lo+.08,t+deficit/rem_steps+.20)),low)
            low = torch.where(pre&arrival,lo+.06,low)
            high = torch.where(pre&arrival,hi-.06,high)
            zl,zh,ml,mh = z.unbind(-1)
            early = pre & ~ramp
            zl = torch.where(early,torch.where(lo-out>=(16 if legacy else 14),zl.relu(),0.),zl.clamp(-4.,2.5))
            zh = torch.where(early,torch.where((hour>=3)&(t>hi+(.5 if legacy else 1.2))&(out>hi+(0 if legacy else 2.)),-(-zh).relu(),0.),zh.clamp(-2.5,4.))
            zl = torch.where(arrival,zl.clamp(-.03,.12),zl)
            zh = torch.where(arrival,zh.clamp(-.12,.03),zh)
            low = low+pre*zl+day*ml.clamp(-.03,.10)
            high = high+pre*zh-day*mh.clamp(-.03,.10)
            low = torch.where(pre&~arrival&(zl>0)&(t<lo),torch.maximum(low,torch.minimum(lo+.08,t+ref_free+zl)),low)
            high = torch.where(pre&~arrival&(zh<0)&(t>hi),torch.minimum(high,torch.maximum(hi-.08,t+ref_free+zh)),high)
            mid = (low+high)/2
            low,high = torch.minimum(low,mid-.02),torch.maximum(high,mid+.02)

            def cand(x):
                return x.unsqueeze(-2)
            c,t0,low0,high0,ref0,gain0 = map(cand,(cap,t,low,high,ref_free,gain))
            tw = water[:,None,None,None]
            heat = (low0-t0-ref0)*1000/gain0
            cool = (t0+ref0-high0).relu()*1000/gain0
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
            pred = t0+(ref0+gain0*(g*(sa-t0)+q/1000))/(1+gain0*g)
            def violation(temp,l,h):
                d = (l-temp).relu()+(temp-h).relu()
                return ((d+2*d.square())*cand(mask)).sum(-1)
            weight = 65000*torch.exp(shadow*day[...,0])
            obj = fan+chiller+pump+gr*q.sum(-1)+weight[...,None]*violation(pred,low0,high0)
            reserve = .02*(er>.02)
            low_off = torch.where(day,torch.minimum(low,lo+reserve),low)
            high_off = torch.where(day,torch.maximum(high,hi-reserve),high)
            off = weight[...,None]*violation(t0+cand(off_free),cand(low_off),cand(high_off))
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
            preheat = ((early_tank | urgent | (pre&(zl>0)&(low>t+ref_free))) & mask).any((-1,-2))
            target = torch.where(qsum>10,selected,310.)
            drain_floor = torch.where(q_mix>10,sa_mix+q_mix/(125.4*math.sqrt(13))+2,310.).amax((-1,-2)).clamp(310,350)
            sufficient = 6.27e6*(water-drain_floor).relu()>=.90*load*(rem*3600-300).clamp_min(0)
            v4_drain = ((mode[:,0,0]>0)&(rem<=4)&(water>drain_floor+1)&
                        (sufficient|((rem<=1)&(out[:,0,0]>260))))
            if not baseline and not legacy and self.advisor.kind=='day':
                gap = (t*mask).sum((-1,-2))/nzone-out[:,0,0]
                warming = forecast[:,0,0,3]
                factor = ((gap-warming)/gap.clamp_min(2.)).clamp(.55,1.)
                stock = 6.27e6*(water-drain_floor).relu()
                v4_drain |= day[:,0,0]&(rem<=5)&(warming>1)&(water>drain_floor+1)&(stock>=.9*load*(rem*3600-300).clamp_min(0)*factor)
            target = torch.where(v4_drain,310.,target)
            target = torch.where((target>310)&day[:,0,0],torch.maximum(floor,(target+boiler[:,0]).clamp_max(350)),target)
            target = torch.where(preheat,target.clamp_min(348),target)
            eligible = day[:,0,0]&(rem<=6)&(forecast[:,0,0,3]>0)&sufficient
            drain = torch.sigmoid(8*(boiler[:,1]-.8473))
            if baseline or legacy or self.advisor.kind=='pre':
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


