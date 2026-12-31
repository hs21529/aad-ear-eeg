"""Offline development only. Run beside dual_stream.py and cca_pilot.py.
No edits to existing results. Trial 1 is reserved. Uses preselected greedy
montages for exploration only. Fixed bilateral indices are controls, not
verified anatomical positions. Never tune or claim test accuracy from these CSVs.
"""
import argparse
from pathlib import Path
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from dual_stream import DualStream, tensor, SHIFTS
from cca_pilot import KEEP, W, features, fit, score

# Same training loop as the pilot, returning individual decision margins.
def train_fold(tr, valid, rank, epochs, seed):
    torch.manual_seed(seed)
    x = np.vstack([t[0] for t in tr])
    y = np.vstack([q[:, c] for _, q, c in tr])
    a, b, s = fit(x, y)
    # Global per-view scales preserve CCA correlations, including missing zeros.
    sx, sy = np.sqrt(np.mean(x**2)), np.sqrt(np.mean(y**2))
    if min(sx, sy) <= 0 or not np.isfinite([sx, sy]).all():
        raise ValueError('Empty or nonfinite training data')
    a, b, s = a[:, :rank], b[:, :rank], s[:rank]
    a = a * sx / np.maximum((x @ a).std(0), 1e-12)
    b = b * sy / np.maximum((y @ b).std(0), 1e-12)
    net = DualStream(a, b, s)
    def pack(t):
        X, Q, c = t
        if len(X) % W or len(X) != len(Q):
            raise ValueError('Misaligned trial')
        return (tensor(X / sx).reshape(-1, W, X.shape[-1]),
                tensor(Q / sy).reshape(-1, W, 2, Q.shape[-1]),
                torch.full((len(X)//W,), 1.0 if c == 0 else -1.0))
    X, Q, labels = [torch.cat(parts) for parts in zip(*(pack(t) for t in tr))]
    vx, vq, sign = pack(valid)
    with torch.no_grad():
        initial = net(vx, vq) * sign
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
    def loss(d):
        return F.softplus(-d).mean()   # binary cross entropy, attended first
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(32):
            optimizer.zero_grad()
            objective = loss(net(X[idx], Q[idx]) * labels[idx])
            if not torch.isfinite(objective):
                raise ValueError('Nonfinite objective')
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
    with torch.no_grad():
        out = net(vx, vq)
        if not torch.isfinite(out).all() or not torch.allclose(
                out, -net(vx, vq.flip(2)), atol=1e-5):
            raise RuntimeError('Nonfinite score or candidate swap failed')
        margin = out * sign
        shifted = torch.stack([net(vx, vq.roll(k, dims=0))*sign for k in SHIFTS])
        return initial.numpy(), margin.numpy(), shifted.numpy()


def flat(x):
    return (np.ptp(x.reshape(-1, W, x.shape[-1]), axis=1) == 0).all(1)


def metrics(z):
    z = np.asarray(z)
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite score')
    active = z != 0
    return dict(strict_pct=100*(z > 0).mean(), ties=int((~active).sum()),
                coverage_pct=100*active.mean(),
                decided_pct=100*(z[active] > 0).mean() if active.any() else np.nan,
                half_credit_pct=100*((z > 0).mean()+0.5*(~active).mean()))


def evaluate(data, subject, names, mode, kind, epochs, folds, speech):
    from src.linear_aad import prepare_trial, reconstruct_fold
    count = len(names)
    if len(set(names)) != count or int(data['fs']) != 20 or len(data['eegTrials']) != 6:
        raise ValueError('Check montage, sampling rate and trial count')
    cols = [list(data['channels']).index(n) for n in names]
    trials, batch, logs = [], [], []
    for i in range(1, 6):
        x,e,c,lags = prepare_trial(data, i, selected_channel_names=names,
                                    lag_start_ms=0, lag_end_ms=400)
        x,e = np.asarray(x,float),np.asarray(e,float)
        if (x.shape != (12000,9*count) or e.shape != (12000,2) or
            not np.array_equal(lags,np.arange(9)) or c not in (0,1) or
            not np.isfinite(x).all() or not np.isfinite(e).all()):
            raise ValueError(f'Unexpected prepared data S{subject} trial {i+1}')
        for a in (0,1):
            speech[subject,i+1,a,int(a==c)] = e[:,a].copy()
        q = features(e,kind)
        x,e = x[KEEP],e[KEEP]
        trials.append((x,e,int(c),lags))
        batch.append((x,q,int(c)))
        raw = np.asarray(data['eegTrials'][i])[:,cols]
        usable = np.isfinite(raw).sum(1)
        # All 40 EEG samples plus the extra 8 used by the lagged design.
        spans = np.lib.stride_tricks.sliding_window_view(usable, W+8)[W:12000-W:W]
        log = pd.DataFrame(dict(start_s=np.arange(1,299)*2,
            under_two_samples=(spans<2).sum(1),
            all_missing_samples=(spans==0).sum(1),
            zero_eeg=(x.reshape(-1,W,x.shape[1])==0).all((1,2)),
            flat_eeg=flat(x), flat_env_a=flat(e[:,:1]),flat_env_b=flat(e[:,1:]),
            flat_features_a=flat(q[:,0]),flat_features_b=flat(q[:,1])))
        log['missing_channels']=';'.join(n for n,col in zip(names,raw.T)
                                          if not np.isfinite(col).any())
        logs.append(log)
    for j in folds:
        x,e,c,_ = trials[j]
        p = np.asarray(reconstruct_fold(trials,j)[0]).reshape(-1,1)
        if len(p)!=len(e):
            raise ValueError('Linear prediction length mismatch')
        linear = score(p,e[:,c:c+1],np.ones(1))-score(p,e[:,1-c:2-c],np.ones(1))
        seed = 2026+100*subject+j
        cca, neural, shifted = train_fold(batch[:j]+batch[j+1:],batch[j],2,epochs,seed)
        log = logs[j].copy()
        meta = dict(subject=subject,validation=j+2,channels=count,mode=mode,
                    montage=';'.join(names),feature=kind,epochs=epochs,seed=seed)
        log = log.assign(**meta,flat_linear_prediction=flat(p))
        rows = []
        for label,z in [('linear_envelope',linear),('cca2',cca),('dual',neural)]:
            log[label+'_margin']=z
            rows.append(dict(**meta,model=label,**metrics(z),
                             ties_flat_eeg=int(((z==0)&log.flat_eeg).sum()),
                             ties_under_two_entire_span=int(((z==0)&(log.under_two_samples==48)).sum()),
                             ties_flat_audio=int(((z==0)&(log.flat_features_a|log.flat_features_b)).sum()),
                             shifted_strict_pct=metrics(shifted)['strict_pct'] if label=='dual' else np.nan))
        yield log, rows


def overlap(speech):
    keys = list(speech)
    r = np.corrcoef(np.stack(list(speech.values())))
    rows=[]
    for i,k in enumerate(keys):
        for j in range(i):
            if keys[j][0]!=k[0] and np.isfinite(r[i,j]) and r[i,j]>=.95:
                rows.append((*keys[j],*k,r[i,j]))
    return pd.DataFrame(rows,columns='s1 trial1 col1 attended1 s2 trial2 col2 attended2 correlation'.split())


def run(mode,root,subjects):
    from cnn.pilot import montage
    from src.dataset_utils import load_subject
    logs, rows, speech = [], [], {}
    for s in subjects:
        data = load_subject(s)
        for count in ([4] if mode=='check' else [4,8]):
            if mode=='fixed':
                ids = [2,7] if count==4 else [2,4,7,9]
                names = [f'cE{ear}{idx}' for ear in 'LR' for idx in ids]
            else:
                names = list(montage(s,1,count))
            if len(names)!=count:
                raise ValueError('Wrong channel count')
            print('Subject',s,names,'| trial 1 reserved',flush=True)
            for log, result in evaluate(data,s,names,mode,'both',3,
                                         [3] if mode=='check' else range(5),speech):
                logs.append(log)
                rows.extend(result)
                print('Trial',result[-1]['validation'],'dual ties',result[-1]['ties'],
                      'with flat EEG',result[-1]['ties_flat_eeg'],flush=True)
    df = pd.DataFrame(rows)
    windows = pd.concat(logs,ignore_index=True)
    keys = ['subject','validation','start_s']
    if windows.duplicated(keys+['channels']).any():
        raise ValueError('Duplicate decisions')
    summary = df.groupby(['channels','model'])[['strict_pct','coverage_pct','half_credit_pct']].mean()
    repeated = overlap(speech)
    path = root / (mode+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
    path.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(path,'x',compression=ZIP_DEFLATED) as out:
        for name,table in [('folds',df),('windows',windows),('summary',summary.reset_index()),
                           ('possible_repeated_audio',repeated)]:
            out.writestr(name+'.csv',table.to_csv(index=False))
    print(summary.round(3).to_string())
    if len(subjects)>1:
        print('Possible repeated audio pairs (zero-lag only):',len(repeated))
    print('Saved',path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['check','greedy','fixed'])
    args=parser.parse_args()
    from src.dataset_utils import RESULTS_DIR
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.mode,Path(RESULTS_DIR)/'sparse_audit',
            [5] if args.mode=='check' else range(1,7))
