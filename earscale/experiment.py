import copy
import numpy as np
import torch
from .model import Decoder, train, unit
from .data import pack, require, montage


def design(x):
    return x.unfold(1,9,1).flatten(2)


def solve(a,b):
    h = a.T@a
    return np.linalg.solve(h+.1*np.eye(len(h))*h.trace()/len(h),a.T@b)


def audio_features(q):
    return torch.cat((q.mean(1),q.std(1)),dim=-1)


def baselines(cal, c):
    from cca_pilot import fit
    x,q,y = cal
    a = design(x).flatten(0,1).double().numpy()
    b = q[torch.arange(len(y)),:,y].flatten(0,1).double().numpy()
    u,v,s = fit(a,b)
    w = torch.Tensor(s[:2])
    u,v = torch.Tensor(u[:,:2]),torch.Tensor(v[:,:2])
    lin = torch.Tensor(solve(a-a.mean(0),b[:,0]-b[:,0].mean()))
    diff = audio_features(q).diff(dim=1).squeeze(1).double().numpy()
    read = torch.Tensor(solve(diff,2*y.numpy()-1))
    def ridge(x,q):
        return (unit(design(x)@lin).unsqueeze(-1)*unit(q[:,:,:,0])).sum(1)
    def cca(x,q):
        return ((unit(design(x)@u).unsqueeze(2)*unit(q@v)).sum(1)@w)
    return [('ridge',9*c,ridge),('cca2',18*c+22,cca),
            ('audio_only',20,lambda x,q: audio_features(q)@read)]


@torch.no_grad()
def assess(fn, trial, audio=False):
    x,q,y,ok = trial
    z = fn(x,q)
    require(torch.isfinite(z).all() and torch.allclose(z.flip(1),fn(x,q.flip(2)),atol=1e-5),
            'Nonfinite scores or speaker swap failure')
    def stats(scores):
        d = (scores[:,1]-scores[:,0])*(2*y-1)
        require(torch.isfinite(d).all(),'Nonfinite margin')
        if not audio:
            d = d.masked_fill(~ok,0.)
        return float((d>0).double().mean()*100),int((d==0).sum())
    acc,ties = stats(z)
    shifted = [stats(fn(x,q.roll(j,0)))[0] for j in (13,31,53)]
    return dict(strict_pct=acc,ties=ties,half_pct=acc+50*ties/len(y),
                shifted_strict_pct=np.mean(shifted),usable=int(ok.sum()),scheduled=len(y))


def experiment(trials,key,roles,c,budgets,args,groups):
    src = pack(trials,roles['pretrain'])
    cal = pack(trials,roles['calibration'])
    val = trials[key]
    ns,nc = len(src[2]),len(cal[2])
    meta = dict(subject=key[0],validation=key[1],channels=c,montage=';'.join(montage(c)),
                source_windows=ns,cal_windows=nc,source_trials=len(roles['pretrain']),
                source_groups=len({g for k in roles['pretrain'] for g in groups[k]}),
                seed=args.seed)
    rows = []
    for name,p,fn in baselines(cal,c):
        rows.append(dict(**meta,model=name,budget=0,params=p,**assess(fn,val,name=='audio_only')))
    for budget in budgets:
        seed = int(args.seed+key[0]*100+key[1])
        torch.manual_seed(seed)
        pop = Decoder(c,budget)
        scratch = copy.deepcopy(pop)
        def record(net,mode):
            p = sum(a.numel() for a in net.parameters())
            upd = sum(a.numel() for a in net.parameters() if a.requires_grad)
            result = assess(lambda x,q:net(x,q)[0],val)
            rows.append(dict(**meta,model=mode,budget=budget,params=p,width=net.k,
                        kernel_macs=net.macs,source_params=0 if mode=='scratch' else p,
                        target_params=0 if mode=='population' else upd,
                        source_ratio=0 if mode=='scratch' else p/ns,
                        target_ratio=0 if mode=='population' else upd/nc,**result))
        train(scratch,cal,args.epochs,.001,seed)
        record(scratch,'scratch')
        train(pop,src,args.epochs,.001,seed)
        record(pop,'population')
        pop.restrict()
        train(pop,cal,args.cal_epochs,.0003,seed+1)
        record(pop,'calibrated')
    return rows
