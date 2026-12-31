import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from .data import load,manifest,require,SPLIT,IDS
from .model import Decoder,train
from .experiment import experiment,assess


def smoke():
    torch.manual_seed(11)
    for c in IDS:
        for b in (64,128,256,512):
            net = Decoder(c,b)
            x,q = torch.randn(6,48,c),torch.randn(6,40,2,10)
            z,_ = net(x,q)
            require(torch.allclose(z.flip(1),net(x,q.flip(2))[0],atol=1e-5),'Swap')
            require(torch.allclose(z.softmax(1).sum(1),torch.ones(6)),'Probabilities')
    x = torch.randn(512,48,4)
    q = torch.randn(512,40,2,10)
    y = torch.randint(0,2,(512,))
    q[torch.arange(512),:,y,0] = x[:,3:43,0]
    net = Decoder(4,128)
    train(net,(x[:384],q[:384],y[:384]),18,.01,22)
    m = assess(lambda a,b:net(a,b)[0],(x[384:],q[384:],y[384:],torch.ones(128,dtype=torch.bool)))
    require(m['strict_pct']>85 and m['shifted_strict_pct']<70,str(m))
    net.restrict()
    frozen = net.audio.detach().clone()
    train(net,(x,q,y),1,.001,1)
    require(torch.equal(net.audio,frozen),'Frozen weight changed')
    print('PASS 16 shapes, swap, probabilities, synthetic lag +3, shift, freeze',m)


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = pd.concat([pd.read_csv(p) for p in sorted(root.glob('fold_*.csv'))])
    keys = ['subject','validation','channels']
    for name in ['ridge','cca2']:
        ref = df[df.model==name][keys+['strict_pct']].rename(columns={'strict_pct':'ref'})
        df = df.merge(ref,on=keys,validate='many_to_one')
        df['vs_'+name+'_pp'] = df.strict_pct-df.pop('ref')
    df.to_csv(root/'folds.csv',index=False)
    by = ['channels','model','budget']
    metrics = ['strict_pct','half_pct','shifted_strict_pct','vs_ridge_pp','vs_cca2_pp',
               'usable','params','kernel_macs','source_ratio','target_ratio','target_params']
    people = df.groupby(by+['subject'])[metrics].mean().reset_index()
    people.to_csv(root/'participants.csv',index=False)
    summary = people.groupby(by)[metrics].mean().reset_index()
    summary.to_csv(root/'summary.csv',index=False)
    print(summary[by+metrics[:5]].round(2).to_string(index=False))
    cs = sorted(df.channels.unique())
    fig, axes = plt.subplots(1,len(cs),figsize=(4.3*len(cs),4),sharey=True,squeeze=False)
    for c,ax in zip(cs,axes[0]):
        d = summary[summary.channels==c]
        for m in ['scratch','population','calibrated']:
            a = d[d.model==m].sort_values('kernel_macs')
            ax.plot(a.kernel_macs/1000,a.strict_pct,'o-',label=m)
        for m,color in [('ridge','black'),('cca2','purple')]:
            ax.axhline(d[d.model==m].strict_pct.iloc[0],color=color,ls='--',label=m)
        ax.axhline(50,color='gray',ls=':')
        ax.set(title=f'{c} electrodes',xlabel='Core kMACs / decision')
    axes[0,0].set_ylabel('2 s development accuracy (%)')
    axes[0,-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root/'curve.png',dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['smoke','check','pilot','sweep'])
    p.add_argument('--channels',nargs='+',type=int,choices=list(IDS))
    p.add_argument('--budgets',nargs='+',type=int,choices=[64,128,256,512])
    p.add_argument('--subjects',nargs='+',type=int,choices=range(1,7))
    p.add_argument('--trials',nargs='+',type=int,choices=range(2,7))
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--cal-epochs',type=int,default=3)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--resume',type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.mode=='smoke':
        return smoke()
    groups,folds = manifest()
    pilot = a.mode=='pilot'
    a.channels = a.channels or ([4] if pilot else list(IDS))
    a.budgets = a.budgets or ([128] if pilot else [64,128,256,512])
    a.subjects = a.subjects or ([3] if pilot else list(range(1,7)))
    a.trials = a.trials or ([2] if pilot else list(range(2,7)))
    require(a.epochs>0 and a.cal_epochs>0,'Choose positive epochs')
    for v in (a.channels,a.budgets,a.subjects,a.trials):
        require(len(set(v))==len(v),'Duplicate argument')
    root = a.resume or Path('results/earscale')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    cfg = {k:v for k,v in vars(a).items() if k!='resume'}
    files = [SPLIT,Path('cca_pilot.py'),*sorted(Path('earscale').glob('*.py')),
             *sorted(Path('src').glob('*.py'))]
    cfg['hashes'] = {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    config = root/'config.json'
    if a.resume:
        require(json.loads(config.read_text())==cfg,'Different settings or code. Start a fresh run.')
    else:
        root.mkdir(parents=True)
        config.write_text(json.dumps(cfg,indent=2))
    print('Output',root,flush=True)
    print('PASS 30 split definitions')
    start = time.monotonic()
    for c in a.channels:
        tr,audit = load(c,groups)
        audit.to_csv(root/f'quality_{c}.csv',index=False)
        print(c,'channels | usable per trial',audit.usable.min(),'to',audit.usable.max(),
              '| speech groups verified',flush=True)
        if a.mode=='check':
            continue
        for key,roles in sorted(folds.items()):
            if key[0] not in a.subjects or key[1] not in a.trials:
                continue
            path = root/f'fold_{c}_{key[0]}_{key[1]}.csv'
            if path.exists():
                continue
            rows = experiment(tr,key,roles,c,a.budgets,a,groups)
            tmp = path.with_suffix('.tmp')
            pd.DataFrame(rows).to_csv(tmp,index=False)
            tmp.replace(path)
            print(path.name,'done',round(time.monotonic()-start,1),'s elapsed',flush=True)
    if a.mode!='check':
        report(root)
    print('Share',shutil.make_archive(str(root),'zip',root))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
