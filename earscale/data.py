from pathlib import Path
import numpy as np
import pandas as pd
import torch

KEYS = {(s,t) for s in range(1,7) for t in range(2,7)}
IDS = {2:[7],4:[2,7],6:[2,4,7],8:[2,4,7,9]}
SPLIT = Path('splits/dev_speech_splits.csv')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def manifest():
    df = pd.read_csv(SPLIT)
    require(len(df)==900 and not df.isna().any().any(), 'Expected 900 complete split rows')
    groups, folds = {}, {}
    for key, part in df.groupby(['target_subject','validation_trial']):
        roles = {}
        for r in part.itertuples():
            p = r.subject,r.trial
            g = (r.column0_group,r.column1_group)
            require(p not in roles and g[0]!=g[1] and groups.setdefault(p,g)==g,
                    f'Duplicate recording or inconsistent groups {p}')
            roles[p] = r.role
        require(set(roles)==KEYS and key in KEYS, 'Unexpected participants or trials')
        for p,role in roles.items():
            overlap = bool(set(groups[p]) & set(groups[key]))
            if p == key:
                expected = 'validation'
            elif p[0]==key[0]:
                require(not overlap, 'Calibration leakage')
                expected = 'calibration'
            else:
                expected = 'exclude' if overlap else 'pretrain'
            require(role==expected, f'Invalid role {key} {p} {role}')
        folds[key] = {r:sorted(p for p in roles if roles[p]==r)
                      for r in ('pretrain','calibration','validation','exclude')}
    require(set(folds)==KEYS,'Missing development fold')
    return groups,folds


def montage(c):
    return [f'cE{ear}{j}' for ear in 'LR' for j in IDS[c]]


def load(c, groups):
    from src.dataset_utils import load_subject
    from src.linear_aad import prepare_trial
    from cca_pilot import features
    trials, audit, speech, labels = {}, [], [], []
    names = montage(c)
    for s in range(1,7):
        d = load_subject(s)
        require(int(d['fs'])==20 and len(d['eegTrials'])==6,'Expected six 20-Hz trials')
        cols = [list(d['channels']).index(n) for n in names]
        for t in range(2,7):
            x,e,y,lags = prepare_trial(d,t-1,selected_channel_names=names,
                                       lag_start_ms=0,lag_end_ms=0)
            x,e = np.asarray(x,float),np.asarray(e,float)
            require(x.shape==(12000,c) and e.shape==(12000,2) and y in (0,1)
                    and np.array_equal(lags,[0]) and np.isfinite(x).all()
                    and np.isfinite(e).all(), f'Check prepare_trial S{s} T{t}')
            speech.extend(e.T.copy())
            labels.extend(groups[s,t])
            raw = np.asarray(d['eegTrials'][t-1])[:,cols]
            starts = np.arange(40,11960,40)[:,None]+np.arange(48)
            missing = np.isfinite(raw).sum(1)[starts]<2
            X = x[starts]*np.sqrt(12000*c)
            Q = features(e,'both').reshape(298,40,2,10)
            # Same scale for both candidates, local to each decision.
            Q = Q / np.maximum(np.sqrt((Q**2).mean((1,2,3),keepdims=True)),1e-12)
            ok = (X.std(1).max(1)>1e-8) & (Q[:,:,:,0].std(1).min(1)>1e-8)
            ok &= ~missing.all(1)
            audit.append(dict(subject=s,trial=t,channels=c,montage=';'.join(names),
                         usable=int(ok.sum()),scheduled=298,partial_or_full=int(missing.any(1).sum()),
                         absent=';'.join(n for n,a in zip(names,raw.T) if not np.isfinite(a).any())))
            trials[s,t] = (torch.Tensor(X),torch.Tensor(Q),torch.full((298,),int(y)),
                           torch.from_numpy(ok))
    r = np.corrcoef(speech)
    require(np.isfinite(r).all() and np.array_equal(r>=.95,np.equal.outer(labels,labels)),
            'Speech groups differ from the CSV. Check trial numbering and envelope order.')
    return trials,pd.DataFrame(audit)


def pack(trials, keys):
    parts = [trials[k] for k in keys]
    x,q,y,ok = [torch.cat(b) for b in zip(*parts)]
    require(ok.any().item(), 'No usable training windows')
    return x[ok],q[ok],y[ok]
