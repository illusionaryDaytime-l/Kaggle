"""Train on the allowlisted 46-episode mixture. Only validation-building windows select weights."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v6_dagger_worker as corpus
from experiments.v5_models import V5NeuralRuntime, zone_features
from experiments.v5_train_gpu import STATE, SERIES, fit, project_for_export, write
from experiments.v5_v2_train_gpu import load_models
from experiments.v6_models import (DiffHvacRolloutV3, NeuralMpcAdvisorV6, V6NeuralRuntime,
    ZoneResidualEnsembleV6, encode_weights, features38)

SOURCE = ROOT/'results/v5_gpu_train/v5_weights_v2.json'
LENGTH = {'pre':120, 'day':18}
SEEDS = (801,802,803)


def read_episode(key, on_policy, specs, weather, device):
    folder = corpus.DAGGER if on_policy else corpus.LEGACY
    path = folder/corpus.filename(key)
    digest = sha256(path.read_bytes()).hexdigest()
    with np.load(path,allow_pickle=False) as z:
        d = dict(z)
    if not on_policy:
        labels = path.with_name('labels_'+path.name)
        with np.load(labels,allow_pickle=False) as z:
            d.update(dict(z))
    seed = corpus.approved_seed(key,specs)
    if (d['key'].item(), d['split'].item(), int(d['seed']), int(d['steps'])) != (key,corpus.split(key),seed,2880):
        raise ValueError(f'Invalid archive metadata in {path}')
    if on_policy and d['policy_sha256'].item()!=sha256((ROOT/'policies/energy_balanced_v5.py').read_bytes()).hexdigest():
        raise ValueError('Unexpected collector policy')
    t = d['T_old']
    n = len(t)
    ticks = np.rint(d['hour']*12).astype(int)
    if n!=2878 or not np.all(np.diff(ticks)%288==1):
        raise ValueError(f'Incomplete episode {key}')
    np.testing.assert_array_equal(d['T_next_true'][:-1],t[1:])
    np.testing.assert_array_equal(d['T_true_6'][:-5],d['T_next_true'][5:])
    np.testing.assert_allclose(d['people'].sum(-1),d['occ_frac']*t.shape[1],atol=1e-4,rtol=0)
    with torch.no_grad():
        forecast = weather(torch.tensor(d['weather_x'],device=device)).cpu().numpy()
    fields = {k:(v[:,None] if v.ndim==1 and len(v)==n else v) for k,v in d.items()}
    x = features38(zone_features(fields,forecast),fields['water_k'],fields['occ_ratio'])
    if on_policy:
        np.testing.assert_allclose(x,d['zone_x'],rtol=0,atol=5e-5)
    off = d['conductance_kw_k']==0
    mask6 = np.zeros_like(off)
    mask6[:-5] = np.lib.stride_tricks.sliding_window_view(off,6,axis=0).all(-1)
    y = np.stack(np.broadcast_arrays(d['T_next_true']-t,np.nan_to_num(d['T_true_6']-t-6*d['ref_free_drift']),
                        mask6,((ticks>=60)&(ticks<84))[:,None],off*(1-d['prev_off']),float(1+on_policy)),axis=-1).astype('f4')
    idx = d['ahu_idx']
    # Rotate the first daytime reset across the 12 spare ticks each day.
    # This covers late service through 18:50 while keeping windows disjoint.
    day_number = (ticks[0]+np.arange(n))//288
    first_day_tick = 72+(day_number*5+seed)%12
    starts = {'pre':np.flatnonzero((ticks==24)&(np.arange(n)+120<=n)),
              'day':np.flatnonzero((ticks>=first_day_tick)&(ticks+18<=227)&((ticks-first_day_tick)%18==0)&(np.arange(n)+18<=n))}
    if not on_policy:
        starts['day'] = np.array([],int)
    initial = np.unique(np.concatenate(list(starts.values())))
    strip = key.split('/')[1]
    config = (corpus.old.KIT/'smart_buildings/weather'/f'{strip}.yaml').read_text()
    start = datetime.fromisoformat(re.search(r'^start_timestamp: (.+)$',config,re.M)[1])
    prices = (9.02,8.35,7.77,7.26,6.69,6.86,6.77,6.76,6.99,7.19,7.96,8.98)
    d['grade_cg'] = np.array([prices[(start+timedelta(minutes=5*(j+1))).month-1]/293.07107 for j in range(n)],'f4')
    e = {k:d[k][initial] for k in (*STATE,'water_k')}
    e.update({k:d[k] for k in SERIES}, **starts, key=key,initial=initial,comfort_band=d['comfort_band'],
             groups=[np.flatnonzero(idx==j) for j in np.unique(idx)],x=x,y=y, forecast=forecast,
             val=corpus.split(key)=='val',on_policy=on_policy,native_loss=d.get('native_loss'))
    audit = dict(key=key,source='V5' if on_policy else 'V4',split=corpus.split(key),seed=seed,sha256=digest,
                 steps=2880,snapshots=n,windows={k:len(v) for k,v in starts.items()})
    return e,audit


def assemble(episodes, val, width, device):
    arrays = [[],[],[]]
    for e in episodes:
        if e['val']!=val:
            continue
        for g in e['groups']:
            for blocks,key in zip(arrays,('x','y')):
                blocks.append(np.pad(e[key][:,g],((0,0),(0,width-len(g)),(0,0))))
            arrays[2].append(np.broadcast_to(np.arange(width)<len(g),(len(e['x']),width)))
    return tuple(torch.as_tensor(np.concatenate(a),device=device) for a in arrays)


@torch.no_grad()
def validation(net, val, mean, std, legacy=None):
    sums = torch.zeros((3,5),device=mean.device,dtype=torch.float64)
    for x,y,m in zip(*(v.split(1024) for v in val)):
        pred = net(x,m,mean,std)[...,0]
        single = legacy[0](x[...,:36],m,*legacy[1:])[...,0] if legacy else pred
        err = (torch.stack((x[...,0],x[...,1],single,pred),-1)-y[...,:1]).abs()
        for i,mask in enumerate((m,m&(y[...,3]>0),m&(y[...,4]>0))):
            sums[i,:4] += (err*mask[...,None]).sum((0,1),dtype=torch.float64)
            sums[i,4] += mask.sum()
    ans = {s:dict(zip(('dual_slab','arx','v5_single' if legacy else 'member','prediction'),
                     (v[:4]/v[4]).tolist()),zone_samples=int(v[4])) for s,v in zip(('overall','morning','on_to_off'),sums)}
    return np.mean([a['prediction'] for a in ans.values()]), ans


def fit_member(model, train, val, mean, std):
    x,y,m = train
    def epoch(opt):
        total = torch.zeros((),device=x.device)
        for ix in torch.randperm(len(x),device=x.device).split(1024):
            xx,yy,mask = x[ix],y[ix],m[ix]
            delta,sigma,coast = model(xx,mask,mean,std).unbind(-1)
            weight = mask*(1+2*yy[...,3])*(1+3*yy[...,4])*yy[...,5]
            regression = F.smooth_l1_loss(delta,yy[...,0],beta=.05,reduction='none')
            nll = (delta-yy[...,0]).abs()/sigma+(2*sigma).log()
            coast_loss = F.smooth_l1_loss(coast,yy[...,1],beta=.05,reduction='none')
            coast_weight = weight*yy[...,2]
            loss = (weight*(regression+.05*nll)).sum()/weight.sum()+.1*(coast_weight*coast_loss).sum()/coast_weight.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(ix)
        return float(total/len(x))
    return fit(model,30,.0015,epoch,lambda:validation(model,val,mean,std),7)


def batch(rows,kind,device):
    length = LENGTH[kind]
    ahus = max(len(e['groups']) for e,_ in rows)
    width = max(len(g) for e,_ in rows for g in e['groups'])
    fields = {}
    for e,start in rows:
        i = np.searchsorted(e['initial'],start)
        if e['initial'][i]!=start:
            raise ValueError('Missing initial condition')
        idx = np.zeros((ahus,width),int)
        mask = np.zeros_like(idx,bool)
        for j,g in enumerate(e['groups']):
            idx[j,:len(g)],mask[j,:len(g)] = g,True
        d = {k:e[k][i][idx] for k in STATE}
        for k in SERIES:
            a = e[k][start:start+length]
            d[k] = a[:,idx]*mask if k=='people' else a.reshape(length,-1)[:,0]
        d.update(mask=mask,comfort_band=e['comfort_band'],water_k=e['water_k'][i],forecast=e['forecast'][start:start+length])
        for k,value in d.items():
            fields.setdefault(k,[]).append(value)
    tensors = {k:torch.tensor(np.stack(v,axis=int(k in SERIES or k=='forecast')),device=device,
                              dtype=torch.bool if k=='mask' else torch.float32) for k,v in fields.items()}
    return tensors,tensors.pop('forecast')


def warm_pre(net,old):
    weights = old.state_dict()
    with torch.no_grad():
        for k,p in net.named_parameters():
            if k=='enc.0.weight':
                p.zero_()
                p[:,:32].copy_(weights[k])
            elif k.startswith('zone_head.2'):
                p.copy_(weights[k][:2])
            else:
                p.copy_(weights[k])


def train_head(kind,episodes,ensemble,mean,std,old):
    device = mean.device
    torch.manual_seed(804 if kind=='pre' else 805)
    net = NeuralMpcAdvisorV6(kind).to(device)
    if kind=='pre':
        warm_pre(net,old)
    rollout = DiffHvacRolloutV3(ensemble,net,mean,std)
    train = [(e,int(i)) for e in episodes if not e['val'] for i in e[kind]]
    held = [(e,int(i)) for e in episodes if e['val'] for i in e[kind]]
    if kind=='day' and (len(train)<600 or len(held)<120):
        raise ValueError('Insufficient non-overlapping day windows')
    rng = np.random.default_rng(804 if kind=='pre' else 805)
    rng.shuffle(train)
    batches = [(batch(held[i:i+32],kind,device),len(held[i:i+32])) for i in range(0,len(held),32)]
    @torch.no_grad()
    def score():
        return sum(float(rollout(*args,temperature=50.)[0])*n for args,n in batches)/len(held)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,25)
    curve = [dict(epoch=0,validation=score())]
    best_epoch,state = 0,copy.deepcopy(net.state_dict())
    # Cycle through every training window at least once before early stopping.
    samples = 38 if kind=='pre' else 100
    cursor = 0
    for epoch in range(1,26):
        temp = 150.-100.*(epoch-1)/24.
        losses = []
        for j in range(0,samples,8):
            count = min(samples-j,8)
            rows = [train[(cursor+k)%len(train)] for k in range(count)]
            cursor += count
            regret,penalty = rollout(*batch(rows,kind,device),temperature=temp)
            opt.zero_grad(set_to_none=True)
            loss = regret+3e-5*penalty
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        project_for_export(net)
        metric = score()
        if not np.isfinite(metric+sum(losses)):
            raise ValueError(f'Nonfinite {kind} objective')
        curve.append(dict(epoch=epoch,train=float(np.mean(losses)),validation=metric,temperature_w=temp))
        if metric<curve[best_epoch]['validation']:
            best_epoch,state = epoch,copy.deepcopy(net.state_dict())
        sched.step()
        print(kind,epoch,metric,'best',best_epoch,flush=True)
        if cursor>=len(train) and epoch-best_epoch>=8:
            break
    net.load_state_dict(state)
    return net,dict(curve=curve,best_epoch=best_epoch,train_windows=len(train),validation_windows=len(held),
                    steps=LENGTH[kind],unique_train_windows_seen=min(cursor,len(train)))


@torch.no_grad()
def native_checks(episodes,ensemble,old,mean,std):
    rollout = DiffHvacRolloutV3(ensemble,old,mean,std)
    result = []
    for e in episodes:
        if not e['on_policy'] or not (e['val'] or e['key'] in corpus.OFFICIAL):
            continue
        for kind,n in LENGTH.items():
            # Fixed first occupied windows, spanning the day for each diagnostic building.
            starts = [int(i) for i in e[kind] if e['occ_frac'][i:i+n].sum()>0]
            selected = starts[:1 if kind=='pre' else 8]
            for i in selected:
                surrogate = float(rollout(*batch([(e,i)],kind,mean.device),temperature=50.,legacy=True)[0])
                actual = float(e['native_loss'][i:i+n].mean())
                result.append(dict(key=e['key'],split=corpus.split(e['key']),head=kind,start=i,steps=n,
                                   native_v5=actual,surrogate_v5=surrogate,gap=surrogate-actual))
    return result


@torch.no_grad()
def parity(weights,ensemble,heads,weather,e,mean,std):
    net = V6NeuralRuntime(weights)
    device = mean.device
    rng = np.random.default_rng(801)
    ids = np.repeat([1,4,9],[4,7,9])
    rng.shuffle(ids)
    x = e['x'][::120,:1,:].repeat(len(ids),axis=1)
    x += rng.normal(0,.05,size=x.shape).astype('f4')*std.cpu().numpy()
    def tensor(v):
        return torch.as_tensor(v,device=device)
    groups = [np.flatnonzero(ids==i) for i in np.unique(ids)]
    def pack(v):
        a = np.zeros((len(groups),max(map(len,groups)),v.shape[-1]),'f4')
        mask = np.zeros(a.shape[:-1],bool)
        for j,g in enumerate(groups):
            a[j,:len(g)] = v[g]
            mask[j,:len(g)] = True
        return tensor(a),tensor(mask)
    err = {}
    def compare(k,a,b):
        err[k] = max(err.get(k,0),float(abs(a.detach().cpu().numpy()-b).max()))
    wx = rng.normal(size=(30,22)).astype('f4')
    compare('weather',weather(tensor(wx)),net.weather(wx))
    for frame in x:
        xx,mask = pack(frame)
        pred = ensemble(xx,mask,mean,std)
        out = net.dynamics(frame,ids)
        for i,g in enumerate(groups):
            compare('ensemble',pred[i,:len(g)],out[g])
            compare('action_conditioned',pred[i,:len(g),0],net.dynamics_group(frame[g]))
    for kind,head in heads.items():
        ax = rng.normal(size=(len(ids),33)).astype('f4')
        xx,mask = pack(ax)
        z,a,b = head(xx[None],mask[None])
        result = net.advice(ax,ids,kind)
        if kind=='day':
            result,ahu,boiler = result
            compare('ahu',a[0],ahu)
            compare('boiler',b[0],boiler)
        for j,g in enumerate(groups):
            compare(kind,z[0,j,:len(g),:2] if kind=='pre' else z[0,j,:len(g),2:],result[g])
    if max(err.values())>=5e-4:
        raise ValueError(f'Parity failed {err}')
    return err


def run(out):
    if not torch.cuda.is_available() or not any(k in torch.cuda.get_device_name() for k in ('T4','L4')):
        raise RuntimeError('GPU training requires Colab L4 or T4')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    source = json.loads(SOURCE.read_text())
    old,old_mean,old_std = load_models(source,'cuda')
    specs = corpus.audit()
    episodes,manifest = [],[]
    for flag,keys in [(False,corpus.old.EPISODES),(True,corpus.EPISODES)]:
        for key in keys:
            e,m = read_episode(key,flag,specs,old['weather'],'cuda')
            episodes.append(e)
            manifest.append(m)
    if sum(e['val'] for e in episodes)!=8 or len(episodes)!=46:
        raise ValueError('Invalid corpus split')
    width = max(len(g) for e in episodes for g in e['groups'])
    train,val = (assemble(episodes,flag,width,'cuda') for flag in (False,True))
    xx = train[0][train[2]]
    mean,std = xx.mean(0),xx.std(0).clamp_min(.001)
    del xx
    ens = ZoneResidualEnsembleV6().cuda()
    metrics = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),episodes=manifest,
                   excluded_seeds=sorted(corpus.old.BANNED_SEEDS),excluded_strips=sorted(corpus.old.FORBIDDEN),
                   allowed_strips=sorted(corpus.old.ALLOWED),source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                   ensemble_members={},heads={})
    def checkpoint(name,model,training):
        path = out/(name+'.pt')
        if path.exists():
            saved = torch.load(path,map_location='cuda',weights_only=False)
            model.load_state_dict(saved['state'])
            return saved['metrics']
        metrics = training()
        temp = path.with_suffix('.part')
        torch.save(dict(state=model.state_dict(),metrics=metrics),temp)
        temp.replace(path)
        return metrics

    for index,seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        member = type(ens.members[index])().cuda()
        ens.members[index] = member
        metrics['ensemble_members'][str(seed)] = checkpoint(f'zone_{seed}',member,lambda:fit_member(member,train,val,mean,std))
    ens.requires_grad_(False).eval()
    metrics['validation_mae_k'] = validation(ens,val,mean,std,(old['zone'],old_mean,old_std))[1]
    metrics['parameter_count'] = sum(p.numel() for p in ens.parameters())
    del train,val
    heads = {}
    for kind in LENGTH:
        heads[kind] = NeuralMpcAdvisorV6(kind).cuda()
        def training():
            trained,history = train_head(kind,episodes,ens,mean,std,old['advisor'])
            heads[kind].load_state_dict(trained.state_dict())
            return history
        metrics['heads'][kind] = checkpoint('advisor_'+kind,heads[kind],training)
    metrics['native_checks'] = native_checks(episodes,ens,old['advisor'],mean,std)
    weights = encode_weights(dict(weather=old['weather'],zone_ens=ens,advisor_pre_v3=heads['pre'],advisor_day_v3=heads['day']),
                             mean.cpu().numpy(),std.cpu().numpy())
    actual,original = V6NeuralRuntime(weights),V5NeuralRuntime(source)
    for k in original.w:
        if k.startswith('weather.'):
            np.testing.assert_array_equal(actual.w[k],original.w[k])
    metrics['parity'] = parity(weights,ens,heads,old['weather'],episodes[-1],mean,std)
    size = len(json.dumps(weights,indent=2).encode())
    if size>=300000:
        raise ValueError(f'Oversized weights {size}')
    metrics.update(weight_json_bytes=size,payload_sha256=weights['sha256'])
    write(out/'v6_weights.json',weights)
    metrics['file_sha256'] = sha256((out/'v6_weights.json').read_bytes()).hexdigest()
    write(out/'training_metrics.json',metrics)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    run(parser.parse_args().out)
