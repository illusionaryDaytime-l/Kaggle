"""GPU-only training and held-out scoring of the three V5 networks."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v5_corpus_worker as corpus
from experiments.v5_models import (WeatherForecastNet,ZoneResidualNet,NeuralMpcAdvisor,DiffHvacRollout,
                                   V5NeuralRuntime,zone_features,encode_weights,HORIZONS,ADVISOR_DIM)


def write(path,value):
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(value,allow_nan=False,indent=2))
    temp.replace(path)


def to_gpu(a):
    return torch.as_tensor(a,device='cuda')


@torch.no_grad()
def project_for_export(net):
    """Evaluate and select representable parameters with all arithmetic in fp32."""
    for param in net.parameters():
        param.copy_(param.half().float())


def fit(net,epochs,lr,train,evaluate,patience):
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    curve = []
    best = float('inf')
    for epoch in range(1,epochs+1):
        net.train()
        loss = train(opt)
        project_for_export(net)
        net.eval()
        with torch.no_grad():
            score,metrics = evaluate()
        if not np.isfinite(loss+score):
            raise ValueError('Nonfinite training loss')
        curve.append(dict(epoch=epoch,train_loss=loss,val_loss=score,validation=metrics))
        if score<best:
            best,best_epoch,state = score,epoch,copy.deepcopy(net.state_dict())
        sched.step()
        print(type(net).__name__,epoch,loss,score,flush=True)
        if epoch-best_epoch>=patience:
            break
    net.load_state_dict(state)
    return dict(curve=curve,best_epoch=best_epoch,validation=curve[best_epoch-1]['validation'])


def train_weather(data):
    def read(names):
        xs,ys = [],[]
        for strip in sorted(names):
            with np.load(data/f'weather_{strip}.npz') as f:
                assert f['strip'].item()==strip and f['x'].shape==(8568,22)
                xs.append(f['x'])
                ys.append(f['y'])
        return to_gpu(np.concatenate(xs)),to_gpu(np.concatenate(ys))
    x,y = read(corpus.TRAIN)
    vx,vy = read(corpus.VAL)
    net = WeatherForecastNet().cuda()
    def train(opt):
        ls = torch.zeros((),device='cuda')
        for idx in torch.randperm(len(x),device='cuda').split(2048):
            loss = F.smooth_l1_loss(net(x[idx]),y[idx],beta=.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ls += loss.detach()*len(idx)
        return (ls/len(x)).item()
    def evaluate():
        pred = net(vx)
        return F.smooth_l1_loss(pred,vy,beta=.5).item(),dict(
            mae=(pred-vy).abs().mean(0).tolist(),persistence=vy.abs().mean(0).tolist())
    metrics = fit(net,30,.002,train,evaluate,8)
    metrics.update(horizons_steps=HORIZONS,train_strips=sorted(corpus.TRAIN),val_strips=sorted(corpus.VAL))
    return net,metrics,vx[:1024]


STATE = ('zone_area','zone_ua','max_flow','slab_alpha','storage_gate','ref_theta','arx_theta',
         'ref_residual','arx_residual','ref_err','arx_err','T_old','slab_fast','slab_slow',
         'prev_power_kw','delta_prev','prev_off')
SERIES = ('hour','T_out','mode_now','mode_next','hod_sin','hod_cos','rem_to_start_h','rem_to_end_h',
          'is_weekend','occ_total','occ_frac','occ_ratio','morning_zero_steps','ce','ke','gr',
          'people','grade_lo','grade_hi','grade_ce','grade_ke','grade_cg')


def episode_data(data,weather):
    specs = json.loads((data/'buildings.json').read_text())
    assert set(specs)=={f'proc_b{i}' for i in range(10)}
    seeds = [v['seed'] for v in specs.values()]
    assert len(set(seeds))==10 and min(seeds)>=701 and not set(seeds)&corpus.BANNED_SEEDS
    assert max(v['cvs'] for v in specs.values())<=450000
    episodes,manifest = [],[]
    for key in corpus.EPISODES:
        path = data/(key.replace('/','__')+'.npz')
        with np.load(path,allow_pickle=False) as f:
            d = dict(f)
        if 'people' not in d:
            with np.load(data/('labels_'+path.name),allow_pickle=False) as labels:
                d.update(dict(labels))
        np.testing.assert_allclose(d['people'].sum(-1),d['occ_frac']*len(d['ahu_idx']),atol=1e-4,rtol=0)
        # The native gas tariff varies by the month of the graded interval.
        # Only the exogenous loss coefficients see the strip start metadata.
        import yaml
        from datetime import datetime,timedelta
        strip = key.split('/')[1]
        start = datetime.fromisoformat(str(yaml.safe_load((corpus.KIT/'smart_buildings/weather'/
                                          (strip+'.yaml')).read_text())['start_timestamp']))
        prices = (9.02,8.35,7.77,7.26,6.69,6.86,6.77,6.76,6.99,7.19,7.96,8.98)
        d['grade_cg'] = np.array([prices[(start+timedelta(minutes=5*(j+1))).month-1]/293.07107
                                  for j in range(len(d['hour']))],dtype='f4')
        val = corpus.split(key)=='val'
        assert d['key'].item()==key and d['split'].item()==corpus.split(key) and int(d['steps'])==2880
        seed = int(d['seed'])
        assert seed not in corpus.BANNED_SEEDS
        building = key.split('/')[0]
        if building in specs:
            assert seed==specs[building]['seed']
        idx = d['ahu_idx']
        groups = [np.where(idx==k)[0] for k in np.unique(idx)]
        with torch.no_grad():
            fore = weather(to_gpu(d['weather_x'])).cpu().numpy()
        # Use (..., 1) for scalar step features so broadcasts never mix time and zone.
        dynamic = zone_features({k:v[:,None] if v.ndim==1 and len(v)==len(fore) else v for k,v in d.items()},fore)
        t = d['T_old']
        target = d['T_next_true']-t
        off = d['conductance_kw_k']==0
        coast_target = d['T_true_6']-t-6*d['ref_free_drift']
        coast_mask = np.zeros_like(off)
        coast_mask[:-5] = np.lib.stride_tricks.sliding_window_view(off,6,axis=0).all(-1)
        aux = np.stack((target,d['ref_pred']-t,d['arx_pred']-t,np.nan_to_num(coast_target),
                        coast_mask,np.broadcast_to(((d['hour']>=5)&(d['hour']<7))[:,None],t.shape),
                        off*(1-d['prev_off'])),axis=-1).astype('f4')
        starts = {kind:d[kind+'_starts'] for kind in ('morning','daytime')}
        manifest.append(dict(key=key,seed=seed,split=corpus.split(key),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        steps=int(d['steps']),samples=len(t),exploration_steps=int(d['explored'].sum()),
                        windows={k:len(v) for k,v in starts.items()}))
        keep = set(STATE+SERIES+('weather_x','water_k','comfort_band'))
        episodes.append(dict(val=val,groups=groups,x=dynamic,y=aux,starts=starts,
                             d={k:d[k] for k in keep},forecast=fore))
    return episodes,dict(buildings=specs,episodes=manifest,forbidden_weather=sorted(corpus.FORBIDDEN),
                         excluded_seeds=sorted(corpus.BANNED_SEEDS))


def train_zone(episodes):
    width = max(len(g) for e in episodes for g in e['groups'])
    def assemble(val):
        xs,ys,ms = [],[],[]
        for e in episodes:
            if e['val']!=val:
                continue
            for g in e['groups']:
                for key,acc in [('x',xs),('y',ys)]:
                    arr = e[key][:,g]
                    acc.append(np.pad(arr,((0,0),(0,width-len(g)),(0,0))))
                ms.append(np.broadcast_to(np.arange(width)<len(g),(len(arr),width)))
        return tuple(to_gpu(np.concatenate(a)) for a in (xs,ys,ms))
    x,y,m = assemble(False)
    vx,vy,vm = assemble(True)
    xx = x[m]
    mean,std = xx.mean(0),xx.std(0).clamp_min(.001)
    del xx
    net = ZoneResidualNet().cuda()
    def objective(p,y,m):
        delta,sigma,coast = p.unbind(-1)
        err = delta-y[...,0]
        one = F.smooth_l1_loss(delta,y[...,0],beta=.05,reduction='none')
        nll = err.abs()/sigma+(2*sigma).log()
        weights = (1+2*y[...,5])*(1+3*y[...,6])
        active = y[...,4]*m
        drift = F.smooth_l1_loss(coast,y[...,3],beta=.05,reduction='none')
        return ((weights*one+.05*nll)*m).sum()/m.sum()+.1*(drift*active).sum()/active.sum().clamp_min(1)
    def train(opt):
        avg = torch.zeros((),device='cuda')
        for ix in torch.randperm(len(x),device='cuda').split(512):
            loss = objective(net(x[ix],m[ix],mean,std),y[ix],m[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            avg += loss.detach()*len(ix)
        return (avg/len(x)).item()
    def evaluate():
        sums = torch.zeros((3,4),device='cuda')
        for xx,yy,mask in zip(vx.split(512),vy.split(512),vm.split(512)):
            pred = net(xx,mask,mean,std)
            errors = torch.stack((yy[...,1],yy[...,2],pred[...,0]),-1)-yy[...,:1]
            for i,sl in enumerate([mask,mask&(yy[...,5]>0),mask&(yy[...,6]>0)]):
                sums[i,:3] += (errors.abs()*sl[...,None]).sum((0,1))
                sums[i,3] += sl.sum()
        records = {k:dict(zip(('dual_slab','arx','neural'),(row[:3]/row[3]).tolist()),zone_samples=int(row[3]))
                   for k,row in zip(('overall','morning','on_to_off'),sums)}
        return sum(v['neural'] for v in records.values())/3,records
    metrics = fit(net,35,.0015,train,evaluate,8)
    for e in episodes:
        e.pop('y')
    return net,mean,std,metrics


def window_batch(windows,kind):
    length = 78 if kind=='morning' else 156
    ks = max(len(e['groups']) for e,i in windows)
    width = max(len(g) for e,i in windows for g in e['groups'])
    arrays = {}
    masks = []
    forecasts = []
    for e,i in windows:
        d = e['d']
        idx = np.zeros((ks,width),dtype=int)
        mask = np.zeros_like(idx,dtype=bool)
        for k,g in enumerate(e['groups']):
            idx[k,:len(g)] = g
            mask[k,:len(g)] = True
        masks.append(mask)
        for key in STATE:
            arrays.setdefault(key,[]).append(d[key][i][idx])
        for key in SERIES:
            a = d[key][i:i+length]
            if key=='people':
                a = a[:,idx]*mask
            elif a.ndim==2:
                a = a[:,0]
            arrays.setdefault(key,[]).append(a)
        arrays.setdefault('comfort_band',[]).append(d['comfort_band'])
        arrays.setdefault('water_k',[]).append(d['water_k'][i])
        forecasts.append(e['forecast'][i:i+length])
    batch = {key:to_gpu(np.stack(v,axis=1 if key in SERIES else 0).astype('f4')) for key,v in arrays.items()}
    batch['mask'] = to_gpu(np.stack(masks))
    return batch,to_gpu(np.stack(forecasts,axis=1))


def train_advisor(episodes,zone,mean,std):
    torch.manual_seed(703)
    net = NeuralMpcAdvisor().cuda()
    zone.requires_grad_(False)
    rollout = DiffHvacRollout(zone,net,mean,std)
    rng = np.random.default_rng(701)
    windows = {(val,kind):[(e,int(i)) for e in episodes if e['val']==val for i in e['starts'][kind]]
               for val in (True,False) for kind in ('morning','daytime')}
    # Fixed train diagnostic samples span every training building. All validation windows score each epoch.
    diagnostic = {k:[(e,int(e['starts'][k][len(e['starts'][k])//2])) for e in episodes if not e['val']]
                  for k in ('morning','daytime')}
    @torch.no_grad()
    def evaluate(val,baseline=False):
        total,count = 0.,0
        for kind in ('morning','daytime'):
            rows = windows[val,kind] if val else diagnostic[kind]
            for j in range(0,len(rows),32):
                sub = rows[j:j+32]
                regret,_ = rollout(*window_batch(sub,kind),temperature=80.,baseline=baseline)
                steps = 78 if kind=='morning' else 156
                total += float(regret)*len(sub)*steps
                count += len(sub)*steps
        return total/count
    project_for_export(net)
    zero = [evaluate(False),evaluate(True)]
    baseline = [evaluate(False,True),evaluate(True,True)]
    np.testing.assert_allclose(zero,baseline,rtol=0,atol=2e-7)
    curve = [dict(epoch=0,train_regret=zero[0],val_regret=zero[1])]
    print('advisor baseline',zero,flush=True)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4)
    epochs = 16
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    best_epoch,best_state = 0,copy.deepcopy(net.state_dict())
    for epoch in range(1,epochs+1):
        temp = 80+240*(1-epoch/epochs)
        # Each epoch covers a rotating slice of each building; pairs stay intact.
        for kind in ('morning','daytime'):
            rows = [(e,int(e['starts'][kind][(epoch-1+j)%len(e['starts'][kind])]))
                    for e in episodes if not e['val'] for j in (0,4)]
            rng.shuffle(rows)
            for j in range(0,len(rows),12):
                batch = window_batch(rows[j:j+12],kind)
                loss,penalty = rollout(*batch,temperature=temp)
                opt.zero_grad(set_to_none=True)
                (loss+1e-5*penalty).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        project_for_export(net)
        scores = [evaluate(False),evaluate(True)]
        curve.append(dict(epoch=epoch,train_regret=scores[0],val_regret=scores[1]))
        print('advisor',epoch,scores,flush=True)
        if scores[1]<curve[best_epoch]['val_regret']:
            best_epoch,best_state = epoch,copy.deepcopy(net.state_dict())
        sched.step()
        if epoch-best_epoch>=5:
            break
    net.load_state_dict(best_state)
    best = curve[best_epoch]
    return net,dict(curve=curve,best_epoch=best_epoch,baseline=baseline,
                    improves_both=best['train_regret']<zero[0] and best['val_regret']<zero[1])


def verify(models,runtime,episodes,wx,mean,std):
    rng = np.random.default_rng(711)
    diff = {}
    def record(name,a,b):
        error = float(np.max(np.abs(a-b.detach().cpu().numpy())))
        diff[name] = max(diff.get(name,0.),error)
    x = torch.cat((wx,torch.randn(512,22,device='cuda').clamp(-2,2)))
    record('weather',runtime.weather(x.cpu().numpy()),models['weather'](x))
    for e in [ep for ep in episodes if ep['val']]:
        groups = e['groups']
        idx = np.zeros(e['x'].shape[1],dtype=int)
        for k,g in enumerate(groups):
            idx[g] = k
        for j in (0,72,143,310):
            zx = e['x'][j].copy()
            ax = rng.normal(size=(len(idx),ADVISOR_DIM)).astype('f4')
            if j==0:
                zx = (mean.cpu().numpy()+std.cpu().numpy()*rng.normal(size=zx.shape)).astype('f4')
            rz = runtime.dynamics(zx,idx)
            for k,g in enumerate(groups):
                tx = to_gpu(zx[g])[None]
                actual = models['zone'](tx,torch.ones(tx.shape[:-1],device='cuda',dtype=torch.bool),mean,std)
                record('zone',rz[g],actual[0])
            # Window frame assembled through the actual advisor feature path, with
            # a pre-hook also serving as a parity probe on real rollout states.
            def compare(ax):
                width = max(map(len,groups))
                packed = np.zeros((1,len(groups),width,ADVISOR_DIM),dtype='f4')
                mask = np.zeros(packed.shape[:-1],bool)
                for k,g in enumerate(groups):
                    packed[0,k,:len(g)] = ax[g]
                    mask[0,k,:len(g)] = True
                z,a,b = models['advisor'](to_gpu(packed),to_gpu(mask))
                nz,na,nb = runtime.advisor(ax,idx)
                for k,g in enumerate(groups):
                    record('advisor_zone',nz[g],z[0,k,:len(g)])
                record('advisor_ahu',na,a[0])
                record('advisor_boiler',nb,b[0])
            compare(ax)
        b,f = window_batch([(e,int(e['starts']['morning'][0]))],'morning')
        captured = []
        hook = models['advisor'].register_forward_pre_hook(lambda m,args:captured.append(args[0].detach().cpu().numpy()))
        try:
            DiffHvacRollout(models['zone'],models['advisor'],mean,std)(
                {k:v[:1] if k in SERIES else v for k,v in b.items()},f[:1])
        finally:
            hook.remove()
        for k,g in enumerate(groups):
            ax[g] = captured[0][0,k,:len(g)]
        compare(ax)
    return diff


def save_stage(out,stage,**items):
    path = out/(stage+'_stage.pt')
    temp = path.with_suffix('.part')
    torch.save(items,temp)
    temp.replace(path)


def run(data,out):
    corpus.audit()
    if not torch.cuda.is_available():
        raise RuntimeError('V5 training requires a CUDA GPU')
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(701)
    np.random.seed(701)
    metrics = dict(gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,seed=701)
    print(metrics,flush=True)
    def checkpoint(stage):
        path = out/(stage+'_stage.pt')
        return torch.load(path,weights_only=True,map_location='cuda') if path.exists() else None
    cached = checkpoint('weather')
    if cached:
        weather = WeatherForecastNet().cuda()
        weather.load_state_dict(cached['weights'])
        wx,metrics['weather'] = cached['wx'],cached['metrics']
    else:
        weather,metrics['weather'],wx = train_weather(data)
        save_stage(out,'weather',weights=weather.state_dict(),wx=wx,metrics=metrics['weather'])
    write(out/'training_progress.json',metrics)
    episodes,metrics['dataset'] = episode_data(data,weather)
    cached = checkpoint('zone')
    if cached:
        zone = ZoneResidualNet().cuda()
        zone.load_state_dict(cached['weights'])
        mean,std,metrics['zone'] = cached['mean'],cached['std'],cached['metrics']
    else:
        zone,mean,std,metrics['zone'] = train_zone(episodes)
        save_stage(out,'zone',weights=zone.state_dict(),mean=mean,std=std,metrics=metrics['zone'])
    write(out/'training_progress.json',metrics)
    advisor,metrics['advisor'] = train_advisor(episodes,zone,mean,std)
    save_stage(out,'advisor',weights=advisor.state_dict(),metrics=metrics['advisor'])
    models = dict(weather=weather,zone=zone,advisor=advisor)
    metrics['parameters'] = {k:sum(p.numel() for p in m.parameters()) for k,m in models.items()}
    weights = encode_weights(models,mean.cpu().numpy(),std.cpu().numpy())
    runtime = V5NeuralRuntime(weights)
    with torch.no_grad():
        errors = verify(models,runtime,episodes,wx,mean,std)
    metrics.update(parity_max_absolute_error=errors,weight_sha256=weights['sha256'],
                   weight_json_bytes=len(json.dumps(weights,indent=2).encode()))
    write(out/'training_metrics.json',metrics)
    if max(errors.values())>=.002 or metrics['weight_json_bytes']>=250000:
        raise ValueError(f'Export gate: {errors}')
    if not metrics['advisor']['improves_both']:
        raise ValueError('Advisor did not improve both train and validation rollout regret')
    write(out/'v5_weights.json',weights)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('corpus',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    run(args.corpus,args.out)
