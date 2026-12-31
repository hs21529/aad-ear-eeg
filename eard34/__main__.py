import argparse
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from earabc.data import SUBJECTS,TRIALS,SECONDS,manifest,check_speech,require
from eard.montage import EAR,SIZES,load,Record,FIXED
from eard.evaluate import score
from .decoder import Block,fit,tune,evaluate,fields,BASE,LAGS,ALPHAS

KEY = ['subject','validation','channels']


def archive(path,folds):
    with ZipFile(path) as z:
        config = json.loads(z.read('complete.json'))
        require(config['mode']=='d2' and not config['pilot'],'Need full D2 archive')
        layouts = pd.read_csv(z.open('layouts.csv')).query("method=='selected'").set_index(KEY)
        old = pd.read_csv(z.open('folds.csv')).query("method=='selected' and model=='ridge'").set_index(KEY+['seconds'])
    require(layouts.index.is_unique and len(layouts)==120 and old.index.is_unique and len(old)==720,
            'D2 must have 120 selected layouts and 720 ridge rows')
    for (s,v),tr in folds.items():
        prev = set()
        for c in SIZES:
            row = layouts.loc[(s,v,c)]
            names = set(row.layout.split(';'))
            require(row.reference=='car' and row.training==';'.join(map(str,tr)) and
                    len(names)==c and prev<names<=set(EAR),'D2 layout or training mismatch')
            prev = names
            for sec in SECONDS:
                o = old.loc[(s,v,c,sec)]
                require(o.layout==row.layout and o.training==row.training and o.reference=='car',
                        'D2 fold metadata mismatch')
    print('PASS 120 D2 layouts and 720 baseline records')
    return layouts,old,config['data_digest']


def smoke():
    rng = np.random.default_rng(42)
    data = {}
    for i in TRIALS:
        q = rng.normal(size=(12000,2))
        x = rng.normal(size=(12000,19))
        x[11:,1] += 4*q[:-11,i%2]
        x[100:210] = np.nan
        data[i] = Record(x,q,i%2,None)
    ids = FIXED[4]
    training = {i:data[i] for i in TRIALS if i!=2}
    grid,choices = tune(training,ids)
    require(len(grid)==30 and choices['joint'][0]==(0,12),'Synthetic lag recovery failed')
    ref = {sec:row for (sec,m),row,_,_ in score(data,ids,'car',1,2,tuple(training),'selected') if m=='ridge'}
    for row in evaluate(training,data[2],ids,choices):
        if row['arm']=='D2':
            check(row,ref[row['seconds']])
    b = Block(data[2],ids,BASE[0])
    p = b.x@fit([Block(r,ids,BASE[0]) for r in training.values()],[.1])
    a = b.margins(p,2)
    b.q = b.q[:,::-1]
    require(np.allclose(a,-b.margins(p,2)),'Swap failure')
    print('PASS synthetic +550 ms, candidate swap, gaps and D2 parity at all six durations')


def check(row,old):
    for col in ['strict_pct','shifted_pct','half_pct','scheduled','usable','ties']:
        require(abs(row[col]-old[col])<1e-7,f"D2 mismatch in {col} at {row}")


def report(root):
    df = pd.concat([pd.read_csv(f) for f in sorted(root.glob('cell_*.csv'))])
    grid = pd.concat([pd.read_csv(f) for f in sorted(root.glob('grid_*.csv'))])
    df.to_csv(root/'folds.csv',index=False)
    grid.to_csv(root/'inner_grid.csv',index=False)
    df[df.ties>0].to_csv(root/'ties.csv',index=False)
    keys = ['channels','seconds','arm']
    cols = ['strict_pct','delta_pp','common_pp','shifted_pct','half_pct','coefficients','filter_macs_s','end_ms']
    people = df.groupby(keys+['subject'])[cols].mean().reset_index()
    people.to_csv(root/'participants.csv',index=False)
    summary = people.groupby(keys)[cols].mean()
    summary['improved'] = people.assign(win=people.delta_pp>1e-9).groupby(keys).win.sum()
    summary['subjects'] = people.groupby(keys).size()
    summary = summary.reset_index()
    summary.to_csv(root/'summary.csv',index=False)
    short = summary.query('seconds==2')
    short.to_csv(root/'start_here_2s.csv',index=False)
    print(short[['channels','arm','strict_pct','delta_pp','common_pp','shifted_pct','improved','subjects']].round(3).to_string(index=False))
    df.query('seconds==2').groupby(['channels','arm','start_ms','end_ms','alpha']).size().rename('folds').to_csv(root/'choices.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for arm,g in short.groupby('arm'):
        for ax,col in zip(axes,['strict_pct','delta_pp']):
            ax.plot(g.channels,g[col],'o-',label=arm)
            ax.set(xticks=SIZES,xlabel='Selected electrodes')
    axes[0].set_ylabel('2 s accuracy (%)')
    axes[1].set_ylabel('Change from D2 (percentage points)')
    axes[0].legend()
    fig.suptitle('Development set, equal weight per participant')
    fig.tight_layout()
    fig.savefig(root/'curves.png',dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['smoke','pilot','run'])
    p.add_argument('--d2',type=Path,default=Path('results/eard/ref01/ref01_d2.zip'))
    p.add_argument('--run',default='lag01')
    args = p.parse_args()
    if args.mode=='smoke':
        return smoke()
    require(args.run.replace('_','').isalnum(),'Use letters, numbers or underscores')
    groups,folds,split = manifest()
    layouts,old,digest = archive(args.d2,folds)
    root = Path('results/eard34')/(args.run+'_'+args.mode)
    target = root.with_suffix('.zip')
    if target.exists():
        print('Already complete:',target.resolve())
        return
    speech,quality,data = {},[],{}
    sha = hashlib.sha256()
    for s in SUBJECTS:
        data[s] = load(s,groups,speech,quality)
        for r in data[s].values():
            for a in (r.ear,r.audio,r.fp):
                if a is not None:
                    sha.update(a.tobytes())
            sha.update(bytes([r.label]))
    require(sha.hexdigest()==digest,'Data differ from D2. Check dataset and loader.')
    root.mkdir(parents=True,exist_ok=True)
    files = [args.d2,split]+[f for d in ('earabc','eard','eard34','src') for f in Path(d).glob('*.py')]
    config = dict(mode=args.mode,data_digest=digest,hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                  numpy=np.__version__,pandas=pd.__version__,lags_samples=LAGS,alphas=ALPHAS)
    path = root/'config.json'
    text = json.dumps(config,indent=2,sort_keys=True)
    require(not path.exists() or path.read_text()==text,'Changed inputs. Choose a fresh --run name.')
    path.write_text(text)
    check_speech(speech,root)
    cells = [(3,2)] if args.mode=='pilot' else sorted(folds)
    start = time.monotonic()
    for i,(s,v) in enumerate(cells,1):
        cell = root/f'cell_{s}_{v}.csv'
        if cell.exists():
            continue
        rows,grids = [],[]
        training = {t:data[s][t] for t in folds[s,v]}
        for c in SIZES:
            layout = layouts.loc[(s,v,c)]
            ids = tuple(EAR.index(n) for n in layout.layout.split(';'))
            meta = dict(subject=s,validation=v,channels=c,layout=layout.layout,training=layout.training)
            grid,choices = tune(training,ids)
            for k,(hits,margin) in grid.items():
                grids.append(dict(**meta,**fields(k,c),inner_hits=hits,inner_pct=100*hits/1192,margin=margin))
            for row in evaluate(training,data[s][v],ids,choices):
                if row['arm']=='D2':
                    check(row,old.loc[(s,v,c,row['seconds'])])
                rows.append(dict(**meta,**row))
        pd.DataFrame(grids).to_csv(root/f'grid_{s}_{v}.csv',index=False)
        pd.DataFrame(rows).to_csv(cell.with_suffix('.tmp'),index=False)
        cell.with_suffix('.tmp').replace(cell)
        print(f'{i}/{len(cells)} S{s} T{v} matched D2, {time.monotonic()-start:.1f} s elapsed',flush=True)
    report(root)
    with ZipFile(target.with_suffix('.tmp'),'w',ZIP_DEFLATED) as z:
        for f in root.iterdir():
            if f.suffix in ('.csv','.png','.json') and not f.name.startswith(('grid_','cell_')):
                z.write(f,f.name)
    target.with_suffix('.tmp').replace(target)
    print('Results',target.resolve())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
