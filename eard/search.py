"""Strictly nested sensor search. Only four training recordings enter select()."""
from itertools import combinations
import numpy as np
from earabc.data import require, N, TRIM
from earabc.models import pool, difference
from .montage import EAR, transform, label


def fast_record(r,ids):
    x,good,_ = transform(r,ids,'car')
    a = np.lib.stride_tricks.sliding_window_view(x,9,axis=0)[TRIM:TRIM+N]
    a = np.ascontiguousarray(a.reshape(N,-1))
    q = r.audio[TRIM:TRIM+N,:,None]
    ok = (a.reshape(-1,40,a.shape[1]).std(1).max(1)>1e-8)
    ok &= (q.reshape(-1,40,2).std(1).min(1)>1e-8)
    ok &= np.lib.stride_tricks.sliding_window_view(good,48)[TRIM:TRIM+N:40].any(1)
    mask = np.repeat(ok,40)
    z = a[mask] if not ok.all() else a
    b = q[mask,r.label]
    stats = (len(z),z.sum(0),b.sum(0),z.T@z,z.T@b,b.T@b)
    return stats,a,q,ok,2*r.label-1


def inner_score(training,ids):
    batches = [fast_record(r,ids) for r in training.values()]
    correct = usable = 0
    margin = 0.
    for j,(_,a,q,ok,sign) in enumerate(batches):
        parts = [t[0] for i,t in enumerate(batches) if i!=j]
        if not any(t[0] for t in parts) or not ok.any():
            continue
        w = pool(parts,only_ridge=True)
        z = difference((a@w)[:,None],q,2).ravel()*sign
        z[~ok] = 0.
        correct += int((z>0).sum())
        usable += int(ok.sum())
        margin += float(z.sum())
    return correct,margin/(4*298),usable


def select(training,max_c=8):
    require(len(training)==4 and max_c in (2,4,6,8),'Expected four training trials')
    history,chosen = [],{}
    best = ()
    for c in range(2,max_c+1):
        candidates = combinations(range(19),2) if c==2 else (
            tuple(sorted(best+(i,))) for i in range(19) if i not in best)
        step = []
        for ids in candidates:
            hits,margin,usable = inner_score(training,ids)
            row = dict(size=c,layout=label(ids),inner_correct=hits,inner_pct=100*hits/1192,
                       mean_margin=margin,inner_usable=usable,selected=False)
            step.append((hits,margin,ids,row))
        require(len(step)==(171 if c==2 else 20-c),'Incomplete candidate enumeration')
        # Highest hit count, then signed margin, then earlier indices.
        winner = min(step,key=lambda t:(-t[0],-t[1],t[2]))
        require(winner[0]>0,'No viable montage in training')
        best = winner[2]
        winner[3]['selected'] = True
        history.extend(r[3] for r in step)
        if c%2==0:
            chosen[c] = best
    return chosen,history


def random_paths(s,v,n):
    rng = np.random.default_rng(2026+100*s+v)
    for _ in range(n):
        ids = rng.permutation(len(EAR))
        yield {c:tuple(sorted(ids[:c])) for c in (2,4,6,8)}
