"""Offline replay of existing D5 development scores."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
from .filters import PLANS,GAIN,filter_scores,smoke

KEY=['subject','validation','channels']
GROUP=['channels','arm','method','span_s']
CUTS=(45,95,145,195,245)
WARM=29


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with ZipFile(path) as z:
        w,s,f=[pd.read_csv(z.open(name+'.csv')) for name in ('windows_2s','speech','folds')]
    w=w.sort_values(KEY+['window'])
    idx=pd.MultiIndex.from_product([range(1,7),range(2,7),[2,4,6,8]],names=KEY)
    need(w.groupby(KEY).size().index.equals(idx) and len(w)==120*298 and
         np.array_equal(w.window,np.tile(np.arange(298),120)) and
         (w.start_s==2+2*w.window).all() and (w.groupby(KEY).size()==298).all(),'Incomplete D5 run or nonuniform clock')
    need(len(s)==60 and set(s.column)=={0,1} and s.attended.isin([0,1]).all(),'Bad speech metadata')
    y=s.pivot(index=['subject','trial'],columns='column',values='attended')
    need(len(y)==30 and not y.isna().any().any() and (y.sum(axis=1)==1).all(),'Need one target per trial')
    sign=2*y[1].reindex(idx.droplevel(2)).to_numpy(dtype=float)-1
    need(np.isfinite(sign).all(),'Missing speaker label')
    a,b,c=[w[k+'_signed'].to_numpy(dtype=float).reshape(120,298) for k in ('env','onset','combined')]
    need(np.isfinite([a,b,c]).all() and np.allclose(c,(a+b)/2,atol=1e-12,rtol=0),'Bad fusion')
    valid=w.usable.to_numpy().reshape(120,298)
    need(valid.dtype==bool and np.all(a[~valid]==0) and np.all(b[~valid]==0),'Bad availability mask')
    scores={}
    for arm,d in zip(['D5A','D5B','D5C'],[a,b,c]):
        ref=f[(f.arm==arm)&(f.seconds==2)].set_index(KEY).reindex(idx)
        need(np.allclose((d>0).mean(1)*100,ref.strict_pct,atol=1e-7,rtol=0)
             and np.array_equal(valid.sum(1),ref.usable),'D5 accuracy or mask mismatch')
        if arm!='D5B':
            # Reverse ground-truth signing for replay only. Never pass sign to filter_scores.
            scores[arm]=d*sign[:,None]
    print('PASS 35,760 windows and 360 D5 fold accuracies')
    return idx.to_frame(index=False),scores,sign,valid


def event_time(z):
    # Detection completes after two consecutive decisions in the new direction.
    pair=(z[:,:-1]<0)&(z[:,1:]<0)
    return np.where(pair.any(1),2*(pair.argmax(1)+2),np.inf)


def replay(meta,x,sign,valid,arm):
    # Each reversal starts with 60 s of real preceding evidence, reset at segment start.
    # Both copies have identical inputs through the last pre-event decision.
    control=np.concatenate([x[:,k-30:k+30] for k in CUTS])
    flip=control.copy()
    flip[:,30:]*=-1
    target=np.tile(sign,len(CUTS))[:,None]
    events=pd.concat([meta.assign(cut_window=k) for k in CUTS],ignore_index=True)
    steady,sims=[],[]
    for method,n in PLANS:
        tag=dict(method=method,span_s=2*n,arm=arm)
        y=filter_scores(x,method,n)
        signed=y*sign[:,None]
        correct=signed>0
        common=correct[:,WARM:]
        raw=(x*sign[:,None])[:,WARM:]>0
        stable=y[:,WARM:]
        steady.append(meta.assign(**tag,accuracy_pct=100*common.mean(1),
            delta_raw_pp=100*(common.mean(1)-raw.mean(1)),
            full_pct=100*correct.mean(1),own_warm_pct=100*correct[:,n-1:].mean(1),
            usable_pct=100*(common&valid[:,WARM:]).sum(1)/valid[:,WARM:].sum(1),
            ties=(stable==0).sum(1),flips_min=(stable[:,1:]*stable[:,:-1]<0).mean(1)*30))
        out=filter_scores(np.concatenate([control,flip]),method,n)
        no,yes=[v*target for v in np.split(out,2)]
        need(np.allclose(no[:,:30],yes[:,:30]),'Future affected earlier decisions')
        eligible=(no[:,28:30]>0).all(1)
        hit=event_time(yes[:,30:])
        false=event_time(no[:,30:])
        sims.append(events.assign(**tag,eligible=eligible,
            detection_s=np.where(eligible & np.isfinite(hit),hit,np.nan),
            false_s=np.where(eligible & np.isfinite(false),false,np.nan),
            hit30=(hit<=30)&eligible,false30=(false<=30)&eligible,
            hit60=(hit<=60)&eligible,false60=(false<=60)&eligible,
            final_correct=(yes[:,-1]<0)&eligible))
    return pd.concat(steady),pd.concat(sims)


def report(root,df,events):
    def save(d,name):
        d.to_csv(root/(name+'.csv'),index=False,float_format='%.9g')
    save(df,'folds')
    save(events,'simulated_events')
    stats=['accuracy_pct','delta_raw_pp','full_pct','own_warm_pct','usable_pct','ties','flips_min']
    p=df.groupby(GROUP+['subject'])[stats].mean().reset_index()
    save(p,'participants')
    table=p.groupby(GROUP)[stats].mean().reset_index()
    save(table,'steady')
    counts=['eligible','hit30','false30','hit60','false60','final_correct']
    sim=events.groupby(GROUP)[counts].sum()
    sim['scheduled']=events.groupby(GROUP).size()
    sim['median_detected_s']=events.groupby(GROUP).detection_s.median()
    for col in counts[1:]:
        sim[col+'_pct']=100*sim[col]/sim.eligible.replace(0,np.nan)
    sim['hit_minus_false30_pp']=sim.hit30_pct-sim.false30_pct
    sim=sim.reset_index()
    save(sim,'simulation')
    joined=table.merge(sim,on=GROUP,validate='1:1')
    save(joined,'start_here')
    print(joined.query("channels==6 and arm=='D5C'")[['method','span_s','accuracy_pct','eligible','hit30_pct','false30_pct']].round(2).to_string(index=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    for ax,c in zip(axes.flat,[2,4,6,8]):
        for arm,color in [('D5A','#146085'),('D5C','#bd4b21')]:
            d=table.query("channels==@c and arm==@arm and method in ['raw','A']").sort_values('span_s')
            ax.plot(d.span_s,d.accuracy_pct,'o-',label=arm,color=color)
        ax.set(title=f'{c} electrodes',xticks=[2,10,20,30,60])
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle('Rolling average on matched decisions • six development participants')
    fig.supxlabel('History (seconds), updated every 2 s')
    fig.supylabel('Accuracy (%)')
    fig.tight_layout()
    fig.savefig(root/'rolling.png',dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['smoke','check','run'])
    p.add_argument('--d5',type=Path,default=Path('results/eard5/feature01_run.zip'))
    p.add_argument('--run',default='history01')
    args=p.parse_args()
    smoke()
    if args.mode=='smoke':
        return
    meta,scores,sign,valid=read(args.d5)
    if args.mode=='check':
        return
    need(args.run.replace('_','').isalnum(),'Use a simple run name')
    root=Path('results/eard6')/args.run
    dst=root.with_suffix('.zip')
    need(not dst.exists() and not root.exists(),'Run already exists. Use --run history02')
    pairs=[replay(meta,x,sign,valid,arm) for arm,x in scores.items()]
    df,events=[pd.concat(items,ignore_index=True) for items in zip(*pairs)]
    need(len(df)==5040 and len(events)==25200,'Incomplete replay')
    root.mkdir(parents=True)
    report(root,df,events)
    config=dict(d5_sha256=hashlib.sha256(args.d5.read_bytes()).hexdigest(),
                code_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')},
                plans=PLANS,cut_windows=CUTS,warmup_windows=WARM,gain=GAIN,numpy=np.__version__,pandas=pd.__version__)
    (root/'config.json').write_text(json.dumps(config,indent=2))
    with ZipFile(dst,'w',ZIP_DEFLATED) as z:
        for f in root.iterdir():
            z.write(f,f.name)
        z.write(Path(__file__).with_name('README.md'),'README.md')
    print('Results',dst.resolve())


if __name__=='__main__':
    main()
