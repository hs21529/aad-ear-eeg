"""All inputs are candidate 1 minus candidate 0, shape (records, steps)."""
import numpy as np

SPANS = (3,5,10,15,30)
GAIN = 0.25
PLANS = [('raw',1)]+[(method,n) for method in ('A','B','C','D') for n in SPANS]


def rolling(x,n):
    # Sum directly so a window of missing evidence is exactly zero.
    z = np.pad(x,((0,0),(n-1,0)))
    return np.lib.stride_tricks.sliding_window_view(z,n,axis=1).sum(-1)


def filter_scores(x,method,n):
    if method=='raw':
        return x.copy()
    if method=='A':
        return rolling(x,n)/np.minimum(np.arange(x.shape[1])+1,n)
    if method=='C':
        mass = rolling(abs(x),n)
        return np.divide(rolling(abs(x)*x,n),mass,out=np.zeros_like(x),where=mass>0)
    out = np.empty_like(x)
    state = np.zeros(len(x))
    alpha = 2/(n+1)
    h = 1/(n+1)
    for i,obs in enumerate(x.T):
        if method=='B':
            state = (1-alpha)*state + alpha*obs
        elif method=='D':
            # Symmetric two-state Markov prediction in log odds.
            # exp(GAIN*obs) is a proxy likelihood ratio, not calibrated.
            prior = np.logaddexp(np.log1p(-h)+state,np.log(h))-np.logaddexp(np.log(h)+state,np.log1p(-h))
            state = prior + GAIN*obs
        else:
            raise ValueError(method)
        out[:,i] = state
    return out


def smoke():
    x = np.random.default_rng(4).normal(size=(7,90))
    for method,n in PLANS:
        f = lambda a: filter_scores(a,method,n)
        y = f(x)
        assert np.allclose(f(-x),-y) and np.allclose(f(x[:,:40]),y[:,:40])
        assert np.allclose(f(x[:1]),y[:1]) and not np.any(f(x*0))
        s = np.ones((1,90))
        s[:,45:] = -1
        assert f(s)[0,44]>0 and f(s)[0,-1]<0
    assert np.allclose(filter_scores(np.array([[1.,2.,6.,4.]]),'A',3),[[1,1.5,3,4]])
    print('PASS candidate swap, causal updates, resets, zero input, step reversal and rolling mean')
