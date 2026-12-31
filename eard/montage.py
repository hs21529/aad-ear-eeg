"""Ear-SAAD development inputs and samplewise reference transformations."""
from dataclasses import dataclass
import numpy as np
from earabc.data import TRIALS, names, require, design, subject_data

EAR = tuple([f'cEL{i}' for i in range(1,10)]+[f'cER{i}' for i in range(1,11)])
REF = 'Fp1-cr'
SIZES = (2,4,6,8)
FIXED = {c:tuple(EAR.index(n) for n in names(c)) for c in SIZES}


@dataclass
class Record:
    ear: np.ndarray
    audio: np.ndarray
    label: int
    fp: object


def label(ids):
    return ';'.join(EAR[i] for i in ids)


def mean(x):
    count = np.isfinite(x).sum(1,keepdims=True)
    return np.divide(np.nansum(x,axis=1,keepdims=True),count,
                     out=np.full(count.shape,np.nan),where=count>0)


def transform(record,ids,ref):
    """Return unit-RMS channels, validity and physical contact count excluding ground."""
    x = record.ear[:,ids]
    n = len(ids)
    count = np.isfinite(x).sum(1)
    if ref=='car':
        out = x-mean(x)
        good = count>=2
    elif ref=='stored':
        out = x
        good = count>=1
    elif ref=='fp1cr':
        require(record.fp is not None,"No Fp1-cr label")
        out = x-record.fp[:,None]
        good = (count>=1)&np.isfinite(record.fp)
    else:
        left = np.array(ids)<9
        a,b = x[:,left],x[:,~left]
        require(min(a.shape[1],b.shape[1])>=1,'Need both ears')
        if ref=='other':
            out = np.column_stack([a-mean(b),b-mean(a)])
            good = np.isfinite(a).any(1)&np.isfinite(b).any(1)
        elif ref in ('same','bipolar'):
            require(min(a.shape[1],b.shape[1])>=2,'Need two contacts per ear')
            if ref=='same':
                out = np.column_stack([a-mean(a),b-mean(b)])
                good = (np.isfinite(a).sum(1)>=2)|(np.isfinite(b).sum(1)>=2)
            else:
                out = np.column_stack([np.diff(a,axis=1),np.diff(b,axis=1)])
                good = np.isfinite(out).any(1)
        else:
            raise ValueError(ref)
    out = np.nan_to_num(out,nan=0.)
    out[~good] = 0.
    norm = np.sqrt(np.sum(out**2))
    if norm>0:
        out = (out/norm)*np.sqrt(out.size)
    require(np.isfinite(out).all(),'Nonfinite reference output')
    return out,good,n+int(ref=='fp1cr')


def trial(record,ids,ref):
    x,good,_ = transform(record,ids,ref)
    return design(x,record.audio,record.label,good)


def load(s,groups,speech,quality):
    from src.linear_aad import prepare_trial
    d = subject_data(s)
    ch = list(map(str,d['channels']))
    require(len(ch)==len(set(ch)) and set(EAR)<=set(ch),
            f'Check unique ear labels S{s}: {ch}')
    records = {}
    for v in TRIALS:
        i = v-1
        raw = np.asarray(d['eegTrials'][i],float)
        require(raw.shape==(12000,len(ch)) and not np.isinf(raw).any(),f'Bad EEG S{s} T{v}')
        x = raw[:,[ch.index(n) for n in EAR]]
        fp = raw[:,ch.index(REF)] if REF in ch else None
        if fp is not None and (not np.isfinite(fp).any() or np.nanstd(fp)==0):
            fp = np.full(len(x),np.nan)
        e = np.asarray(d['envelopes'][i],float)
        y = int(d['attSpeaker'][i])-1
        require(e.shape==(12000,2) and np.isfinite(e).all() and y in (0,1),'Bad envelopes or labels')
        r = Record(x,e,y,fp)
        records[v] = r
        for j in range(2):
            speech[s,v,j] = (e[:,j].copy(),groups[s,v][j],int(y==j))
        # Independent comparison against the existing repository baseline.
        for c in SIZES:
            baseline,a,col,lags = prepare_trial(d,i,selected_channel_names=names(c),
                                                lag_start_ms=0,lag_end_ms=0)
            xx,_,_ = transform(r,FIXED[c],'car')
            require(np.array_equal(lags,[0]) and col==y and np.allclose(e,a)
                    and np.allclose(xx/np.sqrt(xx.size),baseline,rtol=1e-5,atol=1e-7),
                    f'CAR, lag or label mismatch at S{s} T{v} C{c}')
        good = np.isfinite(x).all(1)
        scale = np.abs(x[good]).mean() if good.any() else 0.
        quality.append(dict(subject=s,trial=v,attended_col=y,ear_labels=label(range(19)),
             missing_by_channel=';'.join(map(str,(~np.isfinite(x)).sum(0))),
             absent=label(np.where(~np.isfinite(x).any(0))[0]),
             complete_samples=good.sum(),car19_ratio=np.abs(x[good].mean(1)).mean()/scale if scale else np.nan,
             fp_label=REF in ch,fp_valid_samples=0 if fp is None else np.isfinite(fp).sum(),
             fp_sd=np.nanstd(fp) if fp is not None and np.isfinite(fp).any() else np.nan,
             scalp_Fp1='Fp1' in ch,scalp_FC5='FC5' in ch,scalp_Cz='Cz' in ch))
    return records
