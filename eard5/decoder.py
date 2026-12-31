"""Fixed ridge readouts. Only calibration labels enter fit()."""
import numpy as np
from earabc.data import FS, N, TRIM, SECONDS, availability, require
from earabc.models import moments, pool, difference, SHIFTS, PENALTY
from eard.montage import trial

ARMS = ('D5A','D5B','D5C')


def prepare(record, ids):
    t = trial(record,ids,'car')
    # Compute separately per recording, before trimming or windowing.
    e = record.audio
    rise = np.maximum(e[1:]-e[:-1],0)[TRIM-1:TRIM-1+N]
    t.q = np.stack([t.q[:,:,0],rise],axis=-1)
    return t


def fit(training,ids):
    require(len(training)==4 and PENALTY==.1 and FS==20,'Expected D2 calibration settings')
    stats = [moments(prepare(r,ids)) for r in training.values()]
    require(sum(p[0]>0 for p in stats)>=3,'Insufficient usable training trials')
    # Two independent ridge regressions with the identical D2 design and mask.
    w = []
    for k in range(2):
        parts = [(n,x,y[k:k+1],xx,xy[:,k:k+1],yy[k:k+1,k:k+1])
                 for n,x,y,xx,xy,yy in stats]
        w.append(pool(parts,only_ridge=True))
    return np.column_stack(w)


def margins(pred,q,sec,ok):
    d = difference(pred,q,sec)
    d[~ok] = 0.
    require(np.isfinite(d).all(),'Nonfinite margin')
    return np.column_stack([d,d.mean(1)])


def evaluate(training,test,ids):
    w = fit(training,ids)
    t = prepare(test,ids)
    pred = t.x@w
    rows = []
    for sec in SECONDS:
        ok,gaps = availability(t,sec)
        sign = 2*t.label-1
        m = sign*margins(pred,t.q,sec,ok)
        shifted = np.mean([sign*margins(pred,np.roll(t.q,j*FS,axis=0),sec,ok)>0
                           for j in SHIFTS],axis=(0,1))
        if sec==2:
            windows = dict(window=np.arange(len(ok)),start_s=TRIM/FS+sec*np.arange(len(ok)),
                           usable=ok,gap_samples=gaps,env_signed=m[:,0],
                           onset_signed=m[:,1],combined_signed=m[:,2])
        for i,name in enumerate(ARMS):
            z = m[:,i]
            d = (z>0).astype(int)-(m[:,0]>0)
            cost = len(w)*(2 if i==2 else 1)
            rows.append(dict(arm=name,seconds=sec,scheduled=len(z),usable=int(ok.sum()),
                ties=int((z==0).sum()),strict_pct=100*(z>0).mean(),
                half_pct=100*((z>0).mean()+.5*(z==0).mean()),shifted_pct=100*shifted[i],
                delta_pp=100*d.mean(),common_pp=100*d[ok].mean() if ok.any() else np.nan,
                gained=int((d>0).sum()),lost=int((d<0).sum()),coefficients=cost,
                filter_macs_s=FS*cost,mean_margin=z.mean()))
    return rows,windows
