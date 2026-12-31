"""No scores or labels from the evaluation trial enter either fitting stage."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from .data import FS,N,availability,require

PENALTY = .1
SHRINK = .5
SHIFTS = (26,62,106,158,206)  # seconds, on the trimmed 596 s time axis


def regularize(h):
    scale = h.trace()/len(h)
    require(np.isfinite(scale) and scale>0, "Degenerate training covariance")
    return h+PENALTY*scale*np.eye(len(h))


def whiten(h):
    lam, v = np.linalg.eigh(regularize(h))
    return (v/np.sqrt(lam)) @ v.T


@dataclass
class Fit:
    ridge: np.ndarray
    u: np.ndarray
    v: np.ndarray
    rho: np.ndarray


def moments(t, label=None):
    a = t.x[t.valid]
    b = t.q[t.valid,t.label if label is None else label]
    return (len(a),a.sum(0),b.sum(0),a.T@a,a.T@b,b.T@b)


def pool(parts, only_ridge=False):
    n,x,y,xx,xy,yy = [sum(z) for z in zip(*parts)]
    require(n>0, "No usable training data")
    xx = xx-np.outer(x,x)/n
    xy = xy-np.outer(x,y)/n
    yy = yy-np.outer(y,y)/n
    lin = np.linalg.solve(regularize(xx),xy[:,0])
    if only_ridge:
        return lin
    a,b = whiten(xx),whiten(yy)
    u,rho,vt = np.linalg.svd(a@xy@b,full_matrices=False)
    require(rho[3]>1e-12,"Insufficient cross-covariance rank for K=4")
    return Fit(lin,a@u[:,:4],b@vt[:4].T,rho[:4])


def unit(z,sec):
    w = sec*FS
    a = z[:N//w*w].reshape(-1,w,*z.shape[1:])
    a = a-a.mean(1,keepdims=True)
    norm = np.linalg.norm(a,axis=1,keepdims=True)
    return np.divide(a,norm,out=np.zeros_like(a),where=norm>1e-12)


def difference(x,q,sec):
    # Each candidate uses identical filters. Compute candidate 1 minus candidate 0.
    a,b = unit(x,sec),unit(q,sec)
    return (a*(b[:,:,1]-b[:,:,0])).sum(1)


def project(f,t):
    eeg = t.x@np.column_stack([f.ridge,f.u])
    audio = np.concatenate([t.q[:,:,:1],t.q@f.v],axis=2)
    return eeg,audio


def margins(projected,sec,shift=0):
    x,q = projected
    return difference(x,np.roll(q,shift*FS,axis=0) if shift else q,sec)


def block(t,f,sec,z,shifts=False):
    ok,gaps = availability(t,sec)
    d = margins(z,sec)
    require(np.isfinite(d).all(),"Nonfinite margin")
    d[~ok] = 0
    out = dict(d=d,ok=ok,gaps=gaps,rho=f.rho,y=np.full(len(d),t.label))
    if shifts:
        ctrl = np.stack([margins(z,sec,j) for j in SHIFTS])
        ctrl[:,~ok] = 0
        out["shift"] = ctrl
    return out


def logistic(signed):
    # Signed margins are y*d, y in {-1,+1}. Equivalent to a mirrored
    # two-class dataset with no intercept. Scale by training RMS only.
    rms = np.maximum(np.sqrt(np.mean(signed**2,axis=0)),1e-8)
    x = signed/rms
    def objective(w):
        z = x@w
        loss = np.logaddexp(0,-z).mean()+PENALTY*(w@w)/2
        grad = -x.T@np.exp(-np.logaddexp(0,z))/len(z)+PENALTY*w
        return loss,grad
    fit = minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
    require(fit.success, f"Readout did not converge: {fit.message}")
    return fit.x/rms


def lda(signed):
    # Mirrored class means +mu and -mu, equal priors, shared covariance.
    mu = signed.mean(0)
    z = signed-mu
    cov = (z.T@z)/len(z)
    scale = max(cov.trace()/len(mu),1e-10)
    h = (1-SHRINK)*cov+SHRINK*scale*np.eye(len(mu))
    return 2*np.linalg.solve(h,mu)


def readouts(inner,outer,phase):
    target = (2*inner["y"]-1)[:,None]
    signed = target*inner["d"]
    require(len(signed)>0,"No usable out-of-fold decisions")
    def fixed(name,k,h,train,w):
        # Accuracy uses the raw sign. A scalar positive temperature for
        # probability estimates is fitted on the inner predictions alone.
        slope = max(0.,float(logistic(train[:,None])[0]))
        return name,k,h,w,slope
    yield fixed("ridge",0,"ridge",signed[:,0],np.array([1.]))
    for k in range(1,5):
        a = signed[:,1:k+1]
        r = inner["rho"][:,:k]
        v = outer["rho"][:k]
        yield fixed(f"equal{k}",k,"equal",a.mean(1),np.ones(k)/k)
        if k>1:
            yield fixed(f"canonical{k}",k,"canonical",
                        (a*r).sum(1)/r.sum(1),v/v.sum())
        if phase=="c":
            yield f"lda{k}",k,"lda",lda(a),1.
            yield f"logit{k}",k,"logit",logistic(a),1.


def oof(trials,train,valid,seconds):
    # 4 inner fits of 3 trials, followed by one fit of all 4.
    require(len(set(train))==4 and valid not in train,"Trial leakage")
    parts = {j:moments(trials[j]) for j in train}
    inners = {w:[] for w in seconds}
    for j in train:
        fit = pool([parts[i] for i in train if i!=j])
        z = project(fit,trials[j])
        for w in seconds:
            b = block(trials[j],fit,w,z)
            use = b["ok"]
            inners[w].append(dict(d=b["d"][use],y=b["y"][use],
                rho=np.tile(b["rho"],(use.sum(),1)),trial=np.full(use.sum(),j)))
    fit = pool(list(parts.values()))
    z = project(fit,trials[valid])
    for w in seconds:
        inner = {key:np.concatenate([b[key] for b in inners[w]]) for key in inners[w][0]}
        outer = block(trials[valid],fit,w,z,True)
        yield w,inner,outer
