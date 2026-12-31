"""Conditional tuning on a fixed D2 layout. EEG at t+lag predicts speech at t."""
import numpy as np
from earabc.data import FS, TRIM, N, SECONDS, require
from earabc.models import SHIFTS, unit
from eard.montage import transform

LAGS = ((0,8),(0,4),(0,6),(1,6),(2,8),(0,12))
ALPHAS = (.1,.001,.01,1.,10.)
BASE = ((0,8),.1)


class Block:
    def __init__(self,r,ids,lag):
        lo,hi = lag
        x,good,_ = transform(r,ids,'car')
        idx = np.arange(TRIM,TRIM+N)
        self.x = np.stack([x[idx+j] for j in range(lo,hi+1)],2).reshape(N,-1)
        self.q = r.audio[idx]
        self.sign = 2*r.label-1
        self.bad = np.r_[0,np.cumsum(~good[TRIM:])]
        self.lag = lag
        self.ok = self.mask(2)
        valid = np.repeat(self.ok,40)
        a,b = self.x[valid],self.q[valid,r.label]
        self.stats = (len(a),a.sum(0),b.sum(),a.T@a,a.T@b)

    def mask(self,sec):
        w = sec*FS
        n = N//w
        lo,hi = self.lag
        start = np.arange(n)*w
        gaps = self.bad[start+w+hi]-self.bad[start+lo]
        x = self.x[:n*w].reshape(n,w,-1)
        q = self.q[:n*w].reshape(n,w,2)
        return (gaps<w+hi-lo)&(x.std(1).max(1)>1e-8)&(q.std(1).min(1)>1e-8)

    def margins(self,pred,sec,shift=0):
        q = unit(np.roll(self.q,shift*FS,axis=0),sec)
        m = (unit(pred,sec)*(q[:,:,1:2]-q[:,:,:1])).sum(1)*self.sign
        m[~(self.ok if sec==2 else self.mask(sec))] = 0
        require(np.isfinite(m).all(),'Nonfinite margin')
        return m


def fit(blocks,alphas):
    n,x,y,xx,xy = map(sum,zip(*(b.stats for b in blocks)))
    require(n>0,'Empty training set')
    h = xx-np.outer(x,x)/n
    scale = h.trace()/len(x)
    require(scale>0,'Flat EEG in training')
    return np.column_stack([np.linalg.solve(h+a*scale*np.eye(len(x)),xy-x*y/n) for a in alphas])


def tune(training,ids):
    require(len(training)==4,'Expected four calibration trials')
    grid = {}
    for lag in LAGS:
        blocks = [Block(r,ids,lag) for r in training.values()]
        scores = []
        for j,b in enumerate(blocks):
            w = fit(blocks[:j]+blocks[j+1:],ALPHAS)
            scores.append(b.margins(b.x@w,2))
        m = np.vstack(scores)
        for k,a in enumerate(ALPHAS):
            grid[lag,a] = (int((m[:,k]>0).sum()),float(m[:,k].mean()))
    # Exact hit ties prefer the D2 setting, then lower cost and less change.
    def best(keys):
        return min(keys,key=lambda k:(-grid[k][0],k!=BASE,k[0][1]-k[0][0],
                                       abs(np.log10(k[1])+1),k))
    return grid,dict(D2=BASE,D3=best(k for k in grid if k[1]==.1),
                     D4=best(k for k in grid if k[0]==BASE[0]),joint=best(grid))


def fields(key,c):
    (lo,hi),a = key
    p = (hi-lo+1)*c
    return dict(start_ms=50*lo,end_ms=50*hi,alpha=a,coefficients=p,filter_macs_s=FS*p)


def evaluate(training,test,ids,choices):
    cache = {}
    for key in dict.fromkeys(choices.values()):
        lag,a = key
        w = fit([Block(r,ids,lag) for r in training.values()],[a])
        b = Block(test,ids,lag)
        pred = b.x@w
        for sec in SECONDS:
            m = b.margins(pred,sec).ravel()
            shifted = np.mean([np.mean(b.margins(pred,sec,j)>0) for j in SHIFTS])
            cache[key,sec] = (m,b.mask(sec),100*shifted)
    for sec in SECONDS:
        base,valid,_ = cache[BASE,sec]
        for arm,key in choices.items():
            m,ok,shift = cache[key,sec]
            d = (m>0).astype(float)-(base>0)
            common = ok&valid
            yield dict(arm=arm,seconds=sec,**fields(key,len(ids)),scheduled=len(m),
                       usable=int(ok.sum()),ties=int((m==0).sum()),strict_pct=100*(m>0).mean(),
                       half_pct=100*((m>0).mean()+.5*(m==0).mean()),shifted_pct=shift,
                       delta_pp=100*d.mean(),common_n=int(common.sum()),
                       common_pp=100*d[common].mean() if common.any() else np.nan,
                       gained=int((d>0).sum()),lost=int((d<0).sum()))
