"""Use the EarABC projection, signed scores, cross-fitted readouts and shifts."""
import numpy as np
import pandas as pd
from earabc.data import TRIALS,SECONDS,availability,require
from earabc.models import oof, SHIFTS, logistic
from .montage import label,trial


def score(records,ids,ref,s,v,train,method):
    require(set(train)==set(TRIALS)-{v},'Unexpected training trials')
    ts = {i:trial(records[i],ids,ref) for i in TRIALS}
    t = ts[v]
    count = len(ids)
    kx = t.x.shape[1]//9
    meta = dict(subject=s,validation=v,channels=count,reference=ref,method=method,
                layout=label(ids),training=';'.join(map(str,train)),features=kx,
                inputs=count+int(ref=='fp1cr'),left=sum(i<9 for i in ids),
                scope={'fp1cr':'forehead diagnostic','stored':'unknown acquisition support'}.get(ref,'ear only'))
    batches = {}
    if sum(ts[i].valid.any() for i in train)>=3:
        batches = {w:(inn,out) for w,inn,out in oof(ts,train,v,SECONDS)}
    for sec in SECONDS:
        ok,gaps = availability(t,sec)
        n = len(ok)
        status = 'ok'
        if sec not in batches:
            status = 'insufficient training trials'
        else:
            inn,out = batches[sec]
            if len(np.unique(inn['trial']))<2:
                status = 'insufficient inner trials'
            else:
                signed = inn['d']*(2*inn['y']-1)[:,None]
                rho = inn['rho'][:,:2]
                z = (signed[:,1:3]*rho).sum(1)/rho.sum(1)
                weights = [('ridge',slice(0,1),np.ones(1),max(0.,logistic(signed[:,:1])[0])),
                           ('canonical2',slice(1,3),out['rho'][:2]/out['rho'][:2].sum(),
                            max(0.,logistic(z[:,None])[0])),
                           ('logit3',slice(1,4),logistic(signed[:,1:4]),1.)]
        if status!='ok':
            weights = [(m,None,None,0.) for m in ('ridge','canonical2','logit3')]
        for m,cols,w,scale in weights:
            if cols is None:
                a,b = np.zeros(n),np.zeros((len(SHIFTS),n))
            else:
                sign = 2*t.label-1
                a = (out['d'][:,cols]@w)*sign
                b = (out['shift'][:,:,cols]@w)*sign
            require(np.isfinite(a).all() and np.isfinite(b).all(),'Nonfinite scores')
            bits = 1-np.logaddexp(0,-a*scale)/np.log(2)
            k = dict(ridge=0,canonical2=2,logit3=3)[m]
            row = dict(**meta,seconds=sec,model=m,scheduled=n,usable=int(ok.sum()),
                partial_or_full=int((gaps>0).sum()),ties=int((a==0).sum()),
                strict_pct=100*(a>0).mean(),half_pct=100*((a>0).mean()+.5*(a==0).mean()),
                coverage_pct=100*(a!=0).mean(),shifted_pct=100*(b>0).mean(),bits=bits.mean(),
                status=status if (a!=0).any() or status!='ok' else 'no nonzero decisions',
                coefficients=k*(9*kx+6) if k else 9*kx,
                filter_macs_s=20*(k*(9*kx+10) if k else 9*kx))
            yield (sec,m),row,a,ok


def compare(result,base):
    _,row,a,ok = result
    _,_,b,refok = base
    delta = (a>0).astype(float)-(b>0)
    valid = ok&refok
    row.update(delta_pp=100*delta.mean(),fixed=int((delta>0).sum()),lost=int((delta<0).sum()),
               common_n=int(valid.sum()),common_pp=100*delta[valid].mean() if valid.any() else np.nan,
               delta_bits=row['bits']-base[1]['bits'],half_delta_pp=row['half_pct']-base[1]['half_pct'])
    return row


def report(root):
    df = pd.concat([pd.read_csv(f) for f in sorted(root.glob('cell_*.csv'))],ignore_index=True)
    df.to_csv(root/'folds.csv',index=False)
    group = ['channels','reference','method','model','seconds']
    stats = ['strict_pct','half_pct','coverage_pct','shifted_pct','bits','delta_pp',
             'half_delta_pp','common_pp','delta_bits','coefficients','filter_macs_s','inputs']
    # Multiple random paths within one fold must not overweight that participant.
    person = df.groupby(group+['subject'])[stats].mean().reset_index()
    person.to_csv(root/'participants.csv',index=False)
    summary = person.groupby(group)[stats].mean()
    summary['improved'] = person.assign(win=person.delta_pp>1e-10).groupby(group).win.sum()
    summary['subjects'] = person.groupby(group).size()
    summary['common_folds'] = df.assign(paired=df.common_n>0).groupby(group).paired.sum()
    summary['rows'] = df.groupby(group).size()
    summary = summary.reset_index()
    summary.to_csv(root/'summary.csv',index=False)
    short = summary[(summary.seconds==2)&(summary.model=='ridge')]
    short.to_csv(root/'start_here_2s.csv',index=False)
    print(short[['channels','reference','method','strict_pct','delta_pp','common_pp',
                 'half_delta_pp','shifted_pct','improved','subjects']].round(3).to_string(index=False))
    if (df.status!='ok').any():
        print('REVIEW: see flagged.csv for unavailable or degenerate decisions')
    df[df.status!='ok'].to_csv(root/'flagged.csv',index=False)
    if (root/'layouts.csv').exists():
        sel = pd.read_csv(root/'layouts.csv')
        sel = sel[sel.method=='selected'].copy()
        sel['electrode'] = sel.layout.str.split(';')
        sel.explode('electrode').groupby(['channels','electrode']).size().rename('folds').reset_index().to_csv(
            root/'frequency.csv',index=False)
    plot(summary,root)


def plot(df,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,4.4))
    for ax,sec in zip(axes,[2,20]):
        for (method,ref),g in df[(df.model=='ridge')&(df.seconds==sec)].groupby(['method','reference']):
            name = ref if root.name=='d1' else method
            ax.plot(g.channels,g.strict_pct,'o--' if ref in ('stored','fp1cr') else 'o-',label=name)
        ax.axhline(50,color='gray',ls=':')
        ax.set(xticks=[2,4,6,8],xlabel='Around-ear contacts',title=f'{sec} s decisions')
    axes[0].set_ylabel('Strict accuracy (%)')
    axes[1].legend(fontsize=8)
    fig.suptitle('Ridge development results')
    fig.tight_layout()
    fig.savefig(root/'curves.png',dpi=150)
    plt.close(fig)
