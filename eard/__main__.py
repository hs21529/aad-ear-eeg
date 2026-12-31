"""Offline Phase D experiments, executed beside the existing earabc package."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from earabc.data import SUBJECTS, TRIALS, SECONDS, manifest, check_speech, require
from .montage import FIXED, SIZES, Record, label, load, transform, trial
from .search import select,random_paths
from .evaluate import score,compare,report


def check():
    rng = np.random.default_rng(215)
    records = {}
    for j in TRIALS:
        e = rng.normal(size=(12000,2))
        x = rng.normal(size=(12000,19))
        x[3:,6] += e[:-3,j%2]
        records[j] = Record(x,e,j%2,rng.normal(size=12000))
    r = records[2]
    x,good,_ = transform(r,FIXED[2],'car')
    require(good.all() and np.allclose(x[:,0],-x[:,1]),'CAR pair')
    require(np.allclose(x,transform(r,FIXED[2],'other')[0]),'Pair equivalence')
    offset = rng.normal(size=(12000,1))
    b = Record(r.ear+offset,r.audio,r.label,r.fp+offset[:,0])
    for ref in ('car','other','same','bipolar','fp1cr'):
        a = transform(r,FIXED[8],ref)[0]
        require(np.allclose(a,transform(b,FIXED[8],ref)[0]),'Common offset mismatch')
        if ref=='same':
            require(np.allclose(a[:,:4].sum(1),0),'Within-ear mean')
    r.ear[:48] = np.nan
    require(not transform(r,FIXED[4],'car')[1][:48].any(),'Absent EEG')
    from .search import inner_score
    from earabc.models import oof
    train = {i:records[i] for i in TRIALS if i!=2}
    for c in SIZES:
        ids = FIXED[c]
        inn = list(oof({i:trial(a,ids,'car') for i,a in records.items()},tuple(train),2,(2,)))[0][1]
        require(inner_score(train,ids)[0]==int(((inn['y']*2-1)*inn['d'][:,0]>0).sum()),'Search vs reference')
    print('PASS referencing, 2-contact equivalence, missing EEG and nested ridge scoring at all sizes')


def legacy():
    path = Path('results/earabc/curve01/c/folds.csv')
    if path.is_file():
        df = pd.read_csv(path)
    else:
        path = path.parents[1]/'curve01_c.zip'
        if not path.exists():
            print('No curve01 archive or CSV found. Repository CAR checks still run.')
            return None
        with ZipFile(path) as z:
            df = pd.read_csv(z.open('folds.csv'))
    idx = ['subject','validation','channels','seconds','model']
    require(not df.duplicated(idx).any(),'Duplicate curve01 rows')
    print('Comparing against',path)
    return df.set_index(idx).strict_pct


def run_cell(s,v,tr,records,mode,fp,num,previous):
    rows,layouts,history = [],[],[]
    if mode=='d2':
        chosen,history = select({j:records[j] for j in tr})
        paths = [chosen]+list(random_paths(s,v,num))
    for c in SIZES:
        plan = [('fixed','car',FIXED[c])]
        if mode=='d1':
            refs = ['stored']
            if c>=4:
                refs += ['other','same']
            if c>=6:
                refs += ['bipolar']
            if fp:
                refs += ['fp1cr']
            plan += [('fixed',r,FIXED[c]) for r in refs]
        else:
            plan += [('selected' if i==0 else 'random','car',p[c]) for i,p in enumerate(paths)]
        base = {}
        for j,(method,ref,ids) in enumerate(plan):
            entry = dict(subject=s,validation=v,training=';'.join(map(str,tr)),channels=c,layout=label(ids),method=method,
                         reference=ref,random_draw=max(0,j-1) if method=='random' else 0)
            if method=='selected':
                entry['inner_pct'] = next(r['inner_pct'] for r in history if r['selected'] and r['size']==c)
            layouts.append(entry)
            for result in score(records,ids,ref,s,v,tr,method):
                key,row,_,_ = result
                if j==0:
                    base[key] = result
                    if previous is not None:
                        old = previous.loc[(s,v,c,*key)]
                        require(abs(old-row['strict_pct'])<1e-7,
                                f'curve01 mismatch at S{s} T{v} C{c} {key}. Check montage, data and earabc version.')
                row = compare(result,base[key])
                row['random_draw'] = entry['random_draw']
                rows.append(row)
        require(len(base)==len(SECONDS)*3,'Missing baseline results')
    return rows,layouts,history


def save(rows,path):
    tmp = path.with_suffix('.partial')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['smoke','audit','d1','d2'])
    p.add_argument('--run',default='ref01')
    p.add_argument('--pilot',action='store_true',help='S3 T2 development fold only')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--random',type=int,default=3,choices=range(1,11),metavar='1..10')
    args = p.parse_args()
    if args.mode=='smoke':
        check()
        return
    require(args.run.replace('_','').replace('-','').isalnum(),'Choose a simple run name')
    require(not args.pilot or args.mode in ('d1','d2'),'Use --pilot with d1 or d2')
    groups,folds,split = manifest()
    root = Path('results/eard')/args.run/args.mode
    config_path = root/'config.json'
    if (root/'complete.json').exists():
        print('Already finished. Use a fresh --run name to repeat.',root)
        return
    require(args.resume or not root.exists(),f'{root} exists. Add --resume or choose a new --run.')
    root.mkdir(parents=True,exist_ok=True)
    paths = [split]+[f for folder in ['eard','earabc','src'] for f in Path(folder).glob('*.py')]
    config = dict(mode=args.mode,pilot=args.pilot,n_random=args.random,python=sys.version,
                  numpy=np.__version__,pandas=pd.__version__,
                  hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
    print('Output',root,flush=True)
    subjects = [3] if args.pilot else SUBJECTS
    vals = [2] if args.pilot else TRIALS
    data,speech,quality = {},{},[]
    sha = hashlib.sha256()
    for s in subjects:
        data[s] = load(s,groups,speech,quality)
        for r in data[s].values():
            for a in (r.ear,r.audio,r.fp):
                if a is not None:
                    sha.update(a.tobytes())
            sha.update(bytes([r.label]))
    config['data_digest'] = sha.hexdigest()
    if config_path.exists():
        require(config==json.loads(config_path.read_text()),'Changed data, options or code. Use a new run name.')
    config_path.write_text(json.dumps(config,indent=2))
    q = pd.DataFrame(quality)
    q.to_csv(root/'audit.csv',index=False)
    if not args.pilot:
        check_speech(speech,root)
    fp = bool(q.fp_label.all() and (q.fp_sd>0).any())
    print('PASS repository CAR and label checks. Fp1-cr signal detected:',fp)
    print('Trials with missing or flat forehead reference:',int((~(q.fp_sd>0)).sum()))
    if not fp:
        print('Skipping Fp1-cr. No scalp substitution.')
    if (q.car19_ratio<1e-6).any():
        print('REVIEW possible prior CAR. Stored and Fp1-cr are diagnostics only.')
    if args.mode!='audit':
        previous = legacy()
        start = time.monotonic()
        for s in subjects:
            for v in vals:
                name = f'{s}_{v}.csv'
                cell = root/('cell_'+name)
                if cell.exists():
                    continue
                print(f'Fitting S{s} T{v}...',flush=True)
                rows,layouts,history = run_cell(s,v,folds[s,v],data[s],args.mode,fp,args.random,previous)
                if history:
                    save([dict(subject=s,validation=v,**r) for r in history],root/('search_'+name))
                save(layouts,root/('layout_'+name))
                save(rows,cell)
                print(f'Complete S{s} T{v}, {time.monotonic()-start:.1f} s elapsed',flush=True)
        for key in ['layout','search']:
            files = sorted(root.glob(key+'_*.csv'))
            if files:
                df = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
                df.to_csv(root/(key+'s.csv' if key=='layout' else 'search.csv'),index=False)
        require(len(list(root.glob('cell_*.csv')))==len(subjects)*len(vals),'Incomplete folds')
        config['curve01_matched'] = previous is not None
        report(root)
    target = root.parent/(args.run+'_'+args.mode+'.zip')
    with ZipFile(target.with_suffix('.partial'),'w',ZIP_DEFLATED) as z:
        for f in root.iterdir():
            if f.is_file() and not f.name.startswith(('cell_','layout_','search_')) and f.suffix in ('.csv','.json','.png'):
                z.write(f,f.name)
        z.writestr('complete.json',json.dumps(config,indent=2))
    target.with_suffix('.partial').replace(target)
    (root/'complete.json').write_text(json.dumps(config,indent=2))
    print('Results',target.resolve())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
