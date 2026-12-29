"""CPU development screen. Run from the repo root with python -m cnn_lab --help."""
import argparse
import hashlib
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from cnn import model as m

BUDGETS = dict(tiny=1, low=2, medium=4, high=8)


def network(c, budget, width, pools):
    f = BUDGETS[budget]
    net = m.build_model(c, f, 2, 2*f)
    if len(net) != 16 or not isinstance(net[11], nn.AvgPool2d) or not isinstance(net[14], nn.Linear):
        raise ValueError("Check cnn/model.py layer order before changing pooling.")
    if pools == 1:
        net[11] = nn.Identity()
    features = 2*f*(width // (2**pools))
    if net[14].in_features != features:
        net[14] = nn.Linear(features, 1, bias=False)
    return net


def window(x, width):
    return m.windows(x)[..., :width]


def train(trials, spec, seed, epochs, rate):
    width, pools, budget = spec
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x = torch.cat([t[0] for t in trials])
    y = torch.tensor(np.concatenate([e[:, col] for _, e, col in trials]), dtype=torch.float32)
    net = network(x.shape[2], budget, width, pools)
    opt = torch.optim.NAdam(net.parameters(), lr=rate)
    weights = [p for p in net.parameters() if p.ndim > 1]
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(y), generator=gen).split(256):
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = m.negative_pearson(net(x[idx]), y[idx])
            loss = loss + 1e-8 * sum(p.square().sum() for p in weights)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            opt.step()
    return net.eval()


def synthetic(i, signal, length=4000):
    rng = np.random.default_rng(2026+i)
    def smooth(cols):
        x = rng.normal(size=(length+4, cols))
        return sum(x[j:j+length] for j in range(5))/np.sqrt(5)
    e = smooth(2)
    col = i % 2
    x = smooth(4)
    x[4:] += signal * e[:-4, col, None] * np.array([1., -1., .5, -.5])
    x -= x.mean(axis=1, keepdims=True)
    return window(x/np.linalg.norm(x), 20), e, col


def checks(bench):
    x = np.arange(120).reshape(30, 4)
    for w in (9,20):
        z = window(x,w)
        np.testing.assert_array_equal(z[2,0], x[2:2+w].T)
        assert z[-1,0,:,1:].abs().sum() == 0
        for pools, budget in itertools.product((1,2), BUDGETS):
            assert network(4,budget,w,pools)(z[:3]).shape == (3,)
    print("Window alignment, padding and all model shapes passed.")
    for strength in ([4] if bench else [4, .5, 0]):
        train_set = [synthetic(i,strength) for i in range(4)]
        val = synthetic(4,strength)
        for threads in ([1,2,4] if bench else [torch.get_num_threads()]):
            torch.set_num_threads(threads)
            if bench:
                train(train_set,(20,2,'low'),2026,1,.001)
            start = time.perf_counter()
            net = train(train_set,(20,2,'low'),2026,3 if bench else 15,.001)
            elapsed = time.perf_counter()-start
            p = m.predict(net,val[0])
            e, col = val[1:]
            corr = np.corrcoef(p,e[:,col])[0,1]
            margins = []
            for j in range(0,len(e),40):
                r = np.corrcoef(p[j:j+40],e[j:j+40].T)[0,1:]
                margins.append(r[col]-r[1-col])
            assert np.isfinite(corr) and np.isfinite(margins).all()
            print(f"strength={strength} threads={threads} seconds={elapsed:.2f} r={corr:.3f} 2s={np.mean(np.array(margins)>0):.1%}",flush=True)


            if strength == 0:
                # Same independent EEG predictions, 100 fresh pairs of unrelated envelopes.
                rng = np.random.default_rng(756)
                noise = rng.normal(size=(100, len(p)+4, 2))
                pairs = sum(noise[:,k:k+len(p)] for k in range(5)).reshape(100,-1,40,2)
                pairs -= pairs.mean(axis=2, keepdims=True)
                q = p.reshape(-1,40)
                q = q-q.mean(axis=1,keepdims=True)
                dots = np.einsum("bt,nbtc->nbc",q,pairs)/np.linalg.norm(pairs,axis=2)
                wins = (dots[:,:,0] > dots[:,:,1]).mean(axis=1)
                print(f"Null rescoring, 100 independent envelope pairs: mean={wins.mean():.2%}")


def candidates(names, base):
    # Keep original channel order for Part C. Alternatives follow dataset order.
    left = [x for x in names if x.startswith('cEL')]
    right = [x for x in names if x.startswith('cER')]
    assert len(left)==9 and len(right)==10 and len(base)==4
    rng = np.random.default_rng(2026)
    seen = {frozenset(base)}
    yield 'selected', list(base)
    swaps = [tuple(x for x in base if x!=a)+(b,) for a in base for b in names if b not in base]
    balanced = [a+b for a in itertools.combinations(left,2) for b in itertools.combinations(right,2)]
    for label, pool, count in [('swap',swaps,3), ('bilateral',balanced,2),
                               ('random',list(itertools.combinations(names,4)),2)]:
        k = 0
        for idx in rng.permutation(len(pool)):
            s = frozenset(pool[idx])
            if s in seen:
                continue
            seen.add(s)
            k += 1
            yield label+str(k), [x for x in names if x in s]
            if k==count:
                break


def real(a):
    from cnn.pilot import montage, score
    from src.dataset_utils import RESULTS_DIR, AROUND_EAR_NAMES, load_subject
    from src.linear_aad import prepare_trial, reconstruct_fold
    from src.evaluation_utils import evaluate_reconstruction
    import src.linear_aad, src.evaluation_utils, src.montage_preprocessing, cnn.pilot
    data = load_subject(a.subject)
    assert int(data['fs'])==20 and len(data['eegTrials'])==6
    dev = [i for i in range(1,7) if i!=a.outer]
    base = montage(a.subject,a.outer,a.channels)
    options = [('selected',base)]
    if a.mode=='placement':
        if a.channels!=4:
            raise ValueError("Placement screen uses four channels")
        options = list(candidates(list(AROUND_EAR_NAMES),base))
    specs = [(a.width,a.pools,a.budget)]
    if a.mode=='temporal':
        specs = [(20,2,'low'),(20,1,'low'),(9,2,'low'),(9,1,'low')]
    if a.mode=='capacity':
        specs = [(a.width,a.pools,b) for b in BUDGETS]
    root = Path(RESULTS_DIR)/'cnn'/'lab_v1'
    root.mkdir(parents=True,exist_ok=True)
    code = hashlib.sha256()
    for path in [__file__,m.__file__,cnn.pilot.__file__,src.linear_aad.__file__,
                 src.evaluation_utils.__file__,src.montage_preprocessing.__file__]:
        code.update(Path(path).read_bytes())
    code.update(str((torch.__version__,a.subject,a.outer,a.threads)).encode())
    rows = []
    for tag,names in options:
        trials = [prepare_trial(data,i-1,selected_channel_names=names,lag_start_ms=0,lag_end_ms=400) for i in dev]
        raw = []
        digest = code.copy()
        digest.update(str(names).encode())
        for X,e,col,lags in trials:
            np.testing.assert_array_equal(lags,np.arange(9))
            x = X[:,::9].copy()  # channel-major, zero lag
            assert x.shape==(12000,len(names)) and e.shape==(12000,2)
            assert np.isfinite(x).all() and np.isfinite(e).all() and col in (0,1)
            for ar in (X,e,np.array([col])):
                digest.update(ar.tobytes())
            raw.append((x,e,col))
        for spec in [None]+([] if a.mode=='linear' else specs):
            label = 'linear' if spec is None else '%dsamp_%dpool_%s'%spec
            if spec:
                ts = [(window(x,spec[0]),e,c) for x,e,c in raw]
            for j,v in enumerate(dev):
                seed = a.seed+100*a.subject+10*a.outer+v
                key = digest.copy()
                key.update(str((v,spec,(seed,a.epochs,a.rate) if spec else None)).encode())
                path = root/(key.hexdigest()[:24]+'.csv')
                if not path.exists():
                    start = time.perf_counter()
                    if spec:
                        training = [t for k,t in enumerate(ts) if k!=j]
                        net = train(training,spec,seed,a.epochs,a.rate)
                        r,acc = score(net,ts[j])
                        tr = np.mean([score(net,t)[0] for t in training])
                        params = sum(p.numel() for p in net.parameters())
                    else:
                        p,e,c = reconstruct_fold(trials,j)
                        r = np.corrcoef(p,e[:,c])[0,1]
                        acc = evaluate_reconstruction(p,e,attended_column=c,fs=20,
                              decision_window_seconds=2,legacy_behavior=False)['accuracy']
                        tr,params = np.nan,len(names)*9
                    assert np.isfinite(r) and 0<=acc<=1
                    row = dict(subject=a.subject,outer=a.outer,validation=v,channels=';'.join(names),
                               model=label,seed=seed if spec else None,epochs=a.epochs if spec else None,
                               rate=a.rate if spec else None,params=params,train_r=tr,val_r=r,acc2=acc,
                               seconds=time.perf_counter()-start)
                    tmp = path.with_suffix('.tmp')
                    pd.DataFrame([row]).to_csv(tmp,index=False)
                    tmp.replace(path)
                row = pd.read_csv(path).iloc[0].to_dict()
                row['candidate'] = tag
                rows.append(row)
                print(tag,label,v,round(row['val_r'],4),f"{row['acc2']:.2%}",flush=True)
    df = pd.DataFrame(rows)
    out = root/(a.mode+'_'+time.strftime('%Y%m%d_%H%M%S')+'.csv')
    df.to_csv(out,index=False)
    summary = df.groupby(['candidate','model'])[['acc2','val_r','train_r','params']].mean()
    print(summary.to_string(),out,sep='\n')
    if a.mode=='placement':
        table = summary.acc2.unstack()
        print('Descriptive Spearman rank correlation:',table.corr(method='spearman').iloc[0,1])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['linear','synthetic','bench','placement','temporal','capacity','single'])
    parser.add_argument('--channels',type=int,choices=[2,4,6,8,19],default=4)
    parser.add_argument('--subject',type=int,choices=range(1,16),default=1)
    parser.add_argument('--outer',type=int,choices=range(1,7),default=1)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--rate',type=float,default=.001)
    parser.add_argument('--width',type=int,choices=[9,20],default=20)
    parser.add_argument('--pools',type=int,choices=[1,2],default=2)
    parser.add_argument('--budget',choices=list(BUDGETS),default='low')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.mode in ('bench','synthetic'):
        checks(args.mode=='bench')
    else:
        real(args)
