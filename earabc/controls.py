"""Phase A. Controls are diagnostics, never a correction to reported accuracy."""
from itertools import combinations
import numpy as np
import pandas as pd
from .data import TRIALS, FS, N, require, availability, design
from .models import (moments,pool,regularize,SHIFTS,project,margins,difference,
                     oof,readouts)


def pct(m):
    return 100*np.mean(m>0)


def audio_features(t,mode):
    # Reconstruct EarScale's past/current envelope + half-wave difference features.
    e = t.q[:,:,0]
    ext = np.vstack([t.prior,e])
    onset = np.maximum(np.diff(ext,axis=0,prepend=ext[:1]),0)
    q = np.concatenate([t.q,np.stack([onset[5-j:5-j+N] for j in range(5)],axis=-1)],-1)
    if mode=="envelope":
        q = q[:,:,:5]
    q = q.reshape(-1,40,2,q.shape[-1])
    q = q/np.maximum(np.sqrt(np.mean(q**2,axis=(1,2,3),keepdims=True)),1e-12)
    a = np.concatenate([q.mean(1),q.std(1,ddof=1)],axis=-1)
    return a[:,1]-a[:,0]


def audio_fit(a,train,labels,trials):
    parts = [a[j][trials[j].valid[::40]] for j in train]
    x = np.vstack(parts)
    y = np.concatenate([np.full(len(z),2*labels[j]-1) for j,z in zip(train,parts)])
    return np.linalg.solve(regularize(x.T@x),x.T@y)


def assignments(trials):
    # Preserve how often each column is attended, never shuffle time samples.
    for ones in combinations(TRIALS,sum(t.label for t in trials.values())):
        yield {j:int(j in ones) for j in TRIALS}


def run_controls(trials,s,c,folds,diagnostics,perms,mismatch):
    audio = {m:{j:audio_features(t,m) for j,t in trials.items()} for m in ("both","envelope")}
    labels = {j:t.label for j,t in trials.items()}
    require(len(set(labels.values()))==2,f"Only one target column in S{s}. Inspect labels.")
    parts = {(j,y):moments(t,y) for j,t in trials.items() for y in (0,1)}
    def fit(train,lab,lin=False):
        return pool([parts[j,lab[j]] for j in train],lin)
    for j,t in trials.items():
        train = folds[s,j]
        meta = dict(subject=s,layout=str(c),validation=j,attended_col=t.label)
        if c==4:
            for lab in assignments(trials):
                w = fit(train,lab,True)
                d = difference((t.x@w)[:,None],t.q[:,:,:1],2).ravel()
                d[~t.valid[::40]] = 0
                sign = 2*lab[j]-1
                row = dict(**meta,pattern="".join(str(lab[i]) for i in TRIALS),
                           observed=(lab==labels),ridge_pct=pct(d*sign))
                for mode,a in audio.items():
                    v = audio_fit(a,train,lab,trials)
                    pred = a[j]@v
                    row[mode+"_pct"] = pct(pred*sign)
                    row[mode+"_mean_signed"] = (pred*sign).mean()
                    if labels==lab:
                        require(np.allclose((-a[j])@v,-pred),"Audio swap failed")
                        require(pct(np.roll(pred,13)*sign)==pct(pred*sign),"Audio shift failed")
                perms.append(row)
        f = fit(train,labels)
        z = project(f,t)
        x,q = z
        d = margins(z,2)
        require(np.allclose(d,-difference(x,q[:,::-1],2)) and
                np.allclose(difference(x,np.repeat(q[:,0:1],2,axis=1),2),0)
                and np.allclose(difference(np.zeros_like(x),q,2),0),
                "Swap, identical candidates or zero EEG control failed")
        for sec in (2,5,10,20,30,60):
            ok,_ = availability(t,sec)
            zall = np.stack([margins(z,sec,jj) for jj in (0,)+SHIFTS])*(2*t.label-1)
            zall[:,~ok] = 0.
            for model,a in [("ridge",zall[:,:,0]),("canonical2",zall[:,:,1:3]@f.rho[:2])]:
                diagnostics.append(dict(**meta,seconds=sec,model=model,
                     strict_pct=pct(a[0]),half_pct=pct(a[0])+50*np.mean(a[0]==0),
                     shifted_pct=pct(a[1:]),matched_minus_shift_pp=pct(a[0])-pct(a[1:]),
                     usable=ok.sum(),scheduled=len(ok),
                     **{f"shift_{h}s_pct":pct(u) for h,u in zip(SHIFTS,a[1:])}))
        # Both trial recordings are unseen by this new three-trial fit.
        for other in train:
            m = fit([i for i in train if i!=other],labels)
            x,q = project(m,t)
            xx,_ = project(m,trials[other])
            keep = t.valid[::40] & trials[other].valid[::40]
            if not keep.any():
                continue
            paired = np.stack([difference(a,q,2)[keep] for a in (x,xx)])*(2*t.label-1)
            for name,d in [("ridge",paired[:,:,0]),("canonical2",paired[:,:,1:3]@m.rho[:2])]:
                mismatch.append(dict(**meta,other=other,model=name,n=keep.sum(),
                          matched_pct=pct(d[0]),mismatched_pct=pct(d[1]),gap_pp=pct(d[0])-pct(d[1])))


def control_report(root,diag,perms,mismatch):
    d = pd.DataFrame(diag)
    d.to_csv(root/"controls.csv",index=False)
    avg = d.groupby(["layout","seconds","model"])[
        ["strict_pct","half_pct","shifted_pct","matched_minus_shift_pp"]].mean().reset_index()
    avg.to_csv(root/"control_summary.csv",index=False)
    print(avg[avg.seconds.isin([2,60])].round(2).to_string(index=False))
    m = pd.DataFrame(mismatch)
    require(len(m)>0,"No matched usable windows")
    m.to_csv(root/"mismatch.csv",index=False)
    print(m.groupby(["layout","model"])[["matched_pct","mismatched_pct","gap_pp"]].mean().round(2))
    p = pd.DataFrame(perms)
    p.to_csv(root/"trial_assignments.csv",index=False)
    observed = p[p.observed].copy()
    observed.to_csv(root/"audio_by_trial.csv",index=False)
    by = p.groupby(["subject","pattern","observed"])[["both_pct","envelope_pct","ridge_pct"]].mean().reset_index()
    stats = []
    for s,g in by.groupby("subject"):
        for name in ["both_pct","envelope_pct","ridge_pct"]:
            a = g.loc[g.observed,name].iloc[0]
            stats.append(dict(subject=s,model=name,observed_pct=a,reference_avg=g[name].mean(),
                              reference_min=g[name].min(),reference_max=g[name].max(),
                              assignments=len(g),at_or_below=(g[name]<=a).sum()))
    hist = pd.DataFrame(stats)
    hist.to_csv(root/"assignment_reference.csv",index=False)
    print("Whole-trial label reassignment diagnostic, including observed assignment")
    print(hist.groupby("model")[["observed_pct","reference_avg"]].mean().round(2))
    print(f"Audio-only below 50% in {(observed.both_pct<50).sum()}/{len(observed)} folds.")
    if abs(observed.both_pct.mean()-50)>10:
        print("REVIEW audio-only anomaly. Check speech.csv and assignment_reference.csv. Do not flip labels.")
    if not (avg.layout=="scalp").any():
        print("Scalp control skipped.")
    elif (avg[(avg.layout=="scalp") & (avg.seconds==60)].matched_minus_shift_pp<=0).any():
        print("REVIEW scalp control before interpreting B/C.")


def smoke():
    rng = np.random.default_rng(2026)
    trials = {}
    for j in TRIALS:
        y = int(j<=3)
        e = rng.normal(size=(12000,2))
        x = rng.normal(size=(12000,4))
        x[3:,0] = e[:-3,y]+.1*x[3:,0]
        t = design(x,e,y,np.ones(12000,bool))
        require(t.x[0,3]==x[43,0] and t.q[0,1,4]==e[36,1] and
                t.x[-1,8]==x[-33,0] and len(t.x)==N,"Trial boundary")
        trials[j] = t
    tr = (3,4,5,6)
    f = pool([moments(trials[j]) for j in tr])
    require(np.argmax(abs(f.ridge))==3,"Known +3 lag failed")
    z = project(f,trials[2])
    d = margins(z,2)
    require(pct(d[:,0])>99 and 40<pct(margins(z,2,62)[:,0])<60,"Synthetic recovery or shift")
    require(np.allclose(d,-difference(z[0],z[1][:,::-1],2)) and
            np.allclose(difference(z[0],np.repeat(z[1][:,:1],2,axis=1),2),0)
            and np.allclose(difference(0*z[0],z[1],2),0),"Ties or swap failed")
    for sec,inner,outer in oof(trials,tr,2,(2,60)):
        require(set(inner["trial"])==set(tr) and len(outer["y"])==596//sec,"Cross-fit or windows")
        for name,k,h,w,slope in readouts(inner,outer,"c"):
            score = (outer["d"][:,1:k+1] if k else outer["d"][:,:1])@w
            require(np.isfinite(score*slope).all() and pct(score)>90,f"Readout {name}")
    trials[2].good[:48] = False
    require(not availability(trials[2],2)[0][0],"Missing EEG guard")
    print("PASS synthetic +3 lag, shifts, swap, ties, boundaries, missing EEG and cross-fitted readouts")
