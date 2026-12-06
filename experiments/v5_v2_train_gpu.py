"""Fit only the V2 advisor on isolated Task 008 trajectories."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v5_corpus_worker as corpus
from experiments.v5_models import (DiffHvacRollout, NeuralMpcAdvisor, WeatherForecastNet,
    ZoneResidualNet, V5NeuralRuntime, advisor_inputs, encode_weights, stack_fields)
from experiments.v5_train_gpu import STATE, SERIES, project_for_export, write

LENGTH = {'morning':120, 'daytime':156}
TRAIN = ROOT/'results/v5_gpu_train'
SOURCE = TRAIN/'v5_weights.json'


def prepare(folder):
    """Pack only causal window initial conditions, exogenous series and reward labels."""
    corpus.audit()
    manifest = json.loads((TRAIN/'training_checkpoints/inputs.json').read_text())
    for name, digest in manifest.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Task 008 provenance mismatch for {name}')
    folder.mkdir(parents=True, exist_ok=True)
    specs = json.loads((TRAIN/'corpus/buildings.json').read_text())
    gas_prices = (9.02,8.35,7.77,7.26,6.69,6.86,6.77,6.76,6.99,7.19,7.96,8.98)
    for key in corpus.EPISODES:
        building, strip = key.split('/')
        path = TRAIN/'corpus'/(key.replace('/','__')+'.npz')
        with np.load(path) as data, np.load(path.with_name('labels_'+path.name)) as labels:
            seed = int(data['seed'])
            assert seed not in corpus.BANNED_SEEDS and (building not in specs or seed == specs[building]['seed'])
            assert data['split'].item() == corpus.split(key) and data['key'].item()==key and int(data['steps'])==2880
            ticks = np.rint(data['hour']*12).astype(int)
            assert np.all(np.diff(ticks)%288 == 1)
            pack = {}
            for kind, length in LENGTH.items():
                first = 24 if kind=='morning' else 72
                starts = np.flatnonzero((ticks==first)&(np.arange(len(ticks))+length<=len(ticks)))
                assert np.all(ticks[starts+length-1]==first+length-1)
                pack[kind] = starts
            initial = np.union1d(pack['morning'], pack['daytime'])
            pack.update({k:data[k][initial] for k in (*STATE,'water_k')})
            start_text = (corpus.KIT/'smart_buildings/weather'/(strip+'.yaml')).read_text()
            start = datetime.fromisoformat(re.search(r'^start_timestamp: (.+)$',start_text,re.M)[1])
            for k in SERIES:
                if k=='grade_cg':
                    pack[k] = np.array([gas_prices[(start+timedelta(minutes=5*(i+1))).month-1]/293.07107
                                        for i in range(len(ticks))],dtype='f4')
                elif k in data:
                    pack[k] = data[k]
                else:
                    pack[k] = labels[k]
            np.testing.assert_allclose(pack['people'].sum(-1),pack['occ_frac']*len(data['ahu_idx']),rtol=0,atol=1e-4)
            pack.update(initial=initial, weather_x=data['weather_x'], ahu_idx=data['ahu_idx'],
                        comfort_band=data['comfort_band'], seed=seed, key=key, sha256=manifest[str(path.relative_to(ROOT))])
            np.savez_compressed(folder/path.name, **pack)


def load_models(weights,device):
    net = V5NeuralRuntime(weights)
    models = dict(weather=WeatherForecastNet(),zone=ZoneResidualNet(),advisor=NeuralMpcAdvisor())
    for name,model in models.items():
        model.to(device)
        model.load_state_dict({k:torch.from_numpy(net.w[name+'.'+k]) for k in model.state_dict()})
        model.eval()
        model.requires_grad_(False)
    return models, *(torch.as_tensor(net.w[k],device=device) for k in ('mean','std'))


def batch(rows,kind,device):
    length = LENGTH[kind]
    n_ahu = max(len(e['groups']) for e,i in rows)
    width = max(len(g) for e,i in rows for g in e['groups'])
    packed = {}
    for e,start in rows:
        initial = int(e['initial'].searchsorted(start))
        assert e['initial'][initial]==start and start+length<=len(e['hour'])
        idx = np.zeros((n_ahu,width),int)
        mask = np.zeros_like(idx,bool)
        for k,g in enumerate(e['groups']):
            idx[k,:len(g)] = g
            mask[k,:len(g)] = True
        fields = {k:e[k][initial][idx] for k in STATE}
        for k in SERIES:
            a = e[k][start:start+length]
            fields[k] = a[:,idx]*mask if k=='people' else a.reshape(length,-1)[:,0]
        fields.update(water_k=e['water_k'][initial],comfort_band=e['comfort_band'],mask=mask,
                      forecast=e['forecast'][start:start+length])
        for k,value in fields.items():
            packed.setdefault(k,[]).append(value)
    tensors = {k:torch.as_tensor(np.stack(v,axis=int(k in SERIES or k=='forecast')),device=device,
                                 dtype=torch.bool if k=='mask' else torch.float32) for k,v in packed.items()}
    return tensors,tensors.pop('forecast')

class DiffHvacRolloutV2(DiffHvacRollout):
    """Batched closed-loop surrogate. Axes are building, AHU, terminal.

    Static observer coefficients come only from the window initial condition.
    The only time-indexed inputs are weather, clock, calendar, tariff and occupancy.
    """
    def __call__(self,s,weather,temperature=150.,baseline=False):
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

            ref_free = ref.clamp(-5,5)
            off_free,sigma,coast = advance(zero,zero,out).unbind(-1)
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
                z,shadow,boiler = self.advisor(inp,mask)
            shadow = shadow.clamp(-2.2,.4)
            boiler = torch.stack((boiler[:,0].clamp(-12.,6.),boiler[:,1]),-1)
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
            zl = torch.where(early,torch.where(lo-out>=16,zl.relu(),0.),zl.clamp(-4.,2.5))
            zh = torch.where(early,torch.where((hour>=3)&(t>hi+.5)&(out>hi),-(-zh).relu(),0.),zh.clamp(-2.5,4.))
            zl = torch.where(arrival,zl.clamp(-.03,.12),zl)
            zh = torch.where(arrival,zh.clamp(-.12,.03),zh)
            low = low+pre*zl+day*ml.clamp(-.04,.18)
            high = high+pre*zh-day*mh.clamp(-.04,.18)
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


@torch.no_grad()
def parity(weights,device='cpu',probe=None):
    """Test exported parameters in fp32, including unequal AHUs and supplied real weather."""
    models,mean,std = load_models(weights,device)
    net = V5NeuralRuntime(weights)
    rng = np.random.default_rng(703)
    errors = {}
    def compare(name,expected,value):
        error = np.max(abs(expected.detach().cpu().numpy()-value))
        errors[name] = max(float(error), errors.get(name,0.))
    def tensor(x):
        return torch.as_tensor(x,device=device)
    wx = rng.normal(size=(256,22)).astype('f4') if probe is None else probe
    compare('weather',models['weather'](tensor(wx)),net.weather(wx))
    for sizes in ((1,), (5,1,12), (17,12,11)):
        ids = np.repeat(np.arange(len(sizes)),sizes)
        x = (net.w['mean']+net.w['std']*rng.normal(size=(len(ids),36))).astype('f4')
        ax = rng.normal(size=(len(ids),32)).astype('f4')
        p = net.dynamics(x,ids)
        nz,na,nb = net.advisor(ax,ids)
        packed = np.zeros((1,len(sizes),max(sizes),32),'f4')
        mask = np.zeros(packed.shape[:-1],bool)
        for i,size in enumerate(sizes):
            group = ids==i
            xx = tensor(x[group])[None]
            compare('zone',models['zone'](xx,torch.ones_like(xx[...,0],dtype=torch.bool),mean,std)[0],p[group])
            mask[0,i,:size] = True
            packed[0,i,:size] = ax[group]
        z,a,b = models['advisor'](tensor(packed),tensor(mask))
        for i,size in enumerate(sizes):
            compare('zone_head',z[0,i,:size],nz[ids==i])
        compare('ahu_head',a[0],na)
        compare('boiler_head',b[0],nb)
    if max(errors.values())>=5e-4:
        raise ValueError(errors)
    return errors


def episodes(folder,weather,device):
    result = {}
    for key in corpus.EPISODES:
        with np.load(folder/(key.replace('/','__')+'.npz')) as f:
            e = dict(f)
        assert e['key'].item()==key and int(e['seed']) not in corpus.BANNED_SEEDS
        idx = e['ahu_idx']
        e['groups'] = [np.flatnonzero(idx==k) for k in np.unique(idx)]
        with torch.no_grad():
            e['forecast'] = weather(torch.as_tensor(e['weather_x'],device=device)).cpu().numpy()
        result[key] = e
    return result


@torch.no_grad()
def diagnostics(data,native,old,new,device):
    rows = []
    for row in native:
        args = batch([(data[row['key']],row['start'])],row['kind'],device)
        actual = row['actual_v4']
        rec = dict(row)
        for name,model in [('task008',old),('v2',new)]:
            predicted = model(*args,temperature=80.,baseline=True)[0].item()
            rec[name] = predicted
            rec[name+'_absolute_gap'] = abs(predicted-actual)
        rows.append(rec)
    gaps = {k:float(np.mean([r[k+'_absolute_gap'] for r in rows])) for k in ('task008','v2')}
    return dict(rows=rows,mean_absolute_gap=gaps,relative_gap_reduction=1-gaps['v2']/gaps['task008'])


def run(folder,native_path,out,diagnostic_only=False):
    device = 'cpu' if diagnostic_only else 'cuda'
    if device=='cuda' and (not torch.cuda.is_available() or not any(k in torch.cuda.get_device_name() for k in ('T4','L4'))):
        raise RuntimeError('Advisor training requires an authorized T4 or L4')
    torch.set_num_threads(1)
    torch.manual_seed(703)
    torch.set_default_dtype(torch.float32)
    source = json.loads(SOURCE.read_text())
    models,mean,std = load_models(source,device)
    data = episodes(folder,models['weather'],device)
    net = NeuralMpcAdvisor().to(device)
    models['advisor'] = net
    rollout = DiffHvacRolloutV2(models['zone'],net,mean,std)
    native = json.loads(native_path.read_text())
    diag = diagnostics(data,native,DiffHvacRollout(models['zone'],net,mean,std),rollout,device)
    print('Native V4 diagnostic',diag,flush=True)
    if diagnostic_only:
        return
    training = [e for k,e in data.items() if corpus.split(k)=='train']
    validation = {kind:[(e,i) for k,e in data.items() if corpus.split(k)=='val' for i in e[kind]]
                  for kind in LENGTH}
    val_batches = {k:[(batch(rows[i:i+24],k,device),len(rows[i:i+24])) for i in range(0,len(rows),24)]
                   for k,rows in validation.items()}

    @torch.no_grad()
    def validate(baseline=False):
        scores = {}
        for k,batches in val_batches.items():
            scores[k] = sum(rollout(*args,temperature=80.,baseline=baseline)[0].item()*n for args,n in batches)/len(validation[k])
        weights = {k:len(v)*LENGTH[k] for k,v in validation.items()}
        scores['combined'] = sum(scores[k]*w for k,w in weights.items())/sum(weights.values())
        return scores

    baseline,zero = validate(True),validate()
    for k in zero:
        if abs(zero[k]-baseline[k])>=1e-10:
            raise ValueError(f'Nonzero epoch 0 effect for {k}: {zero}, {baseline}')
    epochs = 20
    opt = torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    curve = [dict(epoch=0,validation=zero)]
    best_epoch,state = 0,copy.deepcopy(net.state_dict())
    rng = np.random.default_rng(701)
    print('Epoch zero',zero,flush=True)
    start = time.monotonic()
    for epoch in range(1,epochs+1):
        temp = 150.-90.*(epoch-1)/(epochs-1)
        train_losses = []
        net.train()
        for kind in LENGTH:
            rows = [(e,e[kind][(epoch-1+b)%len(e[kind])]) for b,e in enumerate(training)]
            rng.shuffle(rows)
            for i in range(0,len(rows),9):
                regret,penalty = rollout(*batch(rows[i:i+9],kind,device),temperature=temp)
                opt.zero_grad(set_to_none=True)
                loss = regret+3e-5*penalty
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                train_losses.append(float(loss.detach()))
        project_for_export(net)
        net.eval()
        scores = validate()
        curve.append(dict(epoch=epoch,temperature_w=temp,train_loss=float(np.mean(train_losses)),validation=scores))
        if scores['combined']<curve[best_epoch]['validation']['combined']:
            best_epoch,state = epoch,copy.deepcopy(net.state_dict())
        scheduler.step()
        print(epoch,scores,'best',best_epoch,flush=True)
    net.load_state_dict(state)
    weights = encode_weights(models,mean.cpu().numpy(),std.cpu().numpy())
    original,updated = (V5NeuralRuntime(w).w for w in (source,weights))
    for k in original:
        if not k.startswith('advisor.'):
            np.testing.assert_array_equal(updated[k],original[k])
    errors = parity(weights,device,next(iter(data.values()))['weather_x'][::4])
    size = len(json.dumps(weights,indent=2).encode())
    if size>=100000:
        raise ValueError('Weight file exceeds 100 KB')
    metrics = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),seed=703,
                   optimizer='AdamW',learning_rate=.001,weight_decay=.0001,trust_region=3e-5,clip_norm=1.,
                   optimizer_and_validation_seconds=time.monotonic()-start,epochs=epochs,
                   source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),export_payload_sha256=weights['sha256'],
                   input_episodes=[dict(key=k,seed=int(e['seed']),split=corpus.split(k),sha256=e['sha256'].item(),
                                        windows={kind:len(e[kind]) for kind in LENGTH}) for k,e in data.items()],
                   lengths=LENGTH,baseline=baseline,epoch_zero=zero,best_epoch=best_epoch,
                   best=curve[best_epoch]['validation'],curve=curve,native_diagnostics=diag,
                   parity_max_absolute_error=errors,weight_json_bytes=size)
    write(out/'advisor_v2_metrics.json',metrics)
    write(out/'v5_weights_v2.json',weights)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','diagnose','train','parity'))
    parser.add_argument('path',type=Path)
    parser.add_argument('--native',type=Path)
    parser.add_argument('--out',type=Path,default=TRAIN)
    args = parser.parse_args()
    if args.stage=='prepare':
        prepare(args.path)
    elif args.stage=='parity':
        print(json.dumps(parity(json.loads(args.path.read_text()))))
    else:
        run(args.path,args.native,args.out,diagnostic_only=args.stage=='diagnose')
