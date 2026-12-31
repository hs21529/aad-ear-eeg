"""Strictly development-only Ear-SAAD input adapter. Indices are 1-based on disk."""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd

SPLIT = Path("splits/dev_speech_splits.csv")
SUBJECTS = tuple(range(1, 7))
TRIALS = tuple(range(2, 7))
KEYS = {(s, t) for s in SUBJECTS for t in TRIALS}
LAYOUTS = {2:[7], 4:[2,7], 6:[2,4,7], 8:[2,4,7,9]}
SCALP = "O1 Pz P3 P7 CP1 CP5 M1 Cz C3 T7 FC1 FC5 F3 F7 Fp1 O2 P4 P8 CP2 CP6 M2 C4 T8 FC2 FC6 Fz F4 F8 Fp2".split()
FS, TRIM, N = 20, 40, 11920
SECONDS = (2, 5, 10, 20, 30, 60)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def manifest(path=SPLIT):
    if not path.is_file():
        path = Path(__file__).with_name("dev_speech_splits.csv")
    df = pd.read_csv(path)
    require(len(df)==900 and not df.isna().any().any(), "Expected 900 split rows")
    groups, folds = {}, {}
    for key, part in df.groupby(["target_subject","validation_trial"]):
        roles = {}
        for r in part.itertuples():
            p = (r.subject,r.trial)
            g = (r.column0_group,r.column1_group)
            require(p not in roles and g[0]!=g[1] and groups.setdefault(p,g)==g,
                    f"Duplicate recording or inconsistent speech groups {p}")
            roles[p] = r.role
        require(set(roles)==KEYS and key in KEYS,"Wrong subjects or trials in split file")
        for p, role in roles.items():
            overlap = bool(set(groups[p]) & set(groups[key]))
            if p==key:
                want = "validation"
            elif p[0]==key[0]:
                require(not overlap,"Validation speech overlaps calibration")
                want = "calibration"
            else:
                want = "exclude" if overlap else "pretrain"
            require(role==want,f"Wrong role at {key} {p}")
        folds[key] = tuple(sorted(t for (s,t),r in roles.items() if r=="calibration"))
    require(set(folds)==KEYS,"Missing folds")
    return groups, folds, path


def names(c):
    return SCALP if c=="scalp" else [f"cE{e}{i}" for e in "LR" for i in LAYOUTS[c]]


@dataclass
class Trial:
    x: np.ndarray      # N x (channels * 9) current through future EEG
    q: np.ndarray      # N x 2 x 5 current through past audio
    label: int
    valid: np.ndarray  # samples covered by usable 2 s blocks, fitting only
    good: np.ndarray   # raw EEG samples with 2+ channels, includes 8 context samples
    prior: np.ndarray  # one additional envelope sample for legacy onset diagnostic


def design(x, e, label, good):
    require(x.ndim==2 and len(x)==12000 and e.shape==(12000,2) and label in (0,1)
            and np.isfinite(x).all() and np.isfinite(e).all(),"Invalid prepared trial")
    # Construct all lagged rows inside the recording. No roll/wrap or zero padding.
    idx = np.arange(TRIM, TRIM+N)
    a = np.stack([x[idx+j] for j in range(9)],axis=2).reshape(N,-1)
    q = np.stack([e[idx-j] for j in range(5)],axis=-1)
    t = Trial(a,q,int(label),None,good[TRIM:TRIM+N+8],e[TRIM-5:TRIM])
    t.valid = np.repeat(availability(t,2)[0],40)
    return t


def availability(t, sec):
    w = sec*FS
    n = N//w
    start = np.arange(n)*w
    bad = np.r_[0,np.cumsum(~t.good)]
    gaps = bad[start+w+8]-bad[start]
    x = t.x[:n*w].reshape(n,w,-1)
    q = t.q[:n*w,:,0].reshape(n,w,2)
    ok = (gaps<w+8) & (x.std(1).max(1)>1e-8) & (q.std(1).min(1)>1e-8)
    return ok, gaps


def subject_data(s):
    from src.dataset_utils import load_subject
    require(s in SUBJECTS, "Development subjects 1-6 only")
    d = load_subject(s)
    require(int(d["fs"])==FS and len(d["eegTrials"])==6,"Expected 6 trials at 20 Hz")
    return d


def prepare(d,s,c,groups,audit,speech):
    from src.linear_aad import prepare_trial
    layout = names(c)
    channels = list(map(str,d["channels"]))
    missing = set(layout)-set(channels)
    require(not missing, f"Missing channel labels {missing}. Check src.dataset_utils and earabc/data.py")
    cols = [channels.index(ch) for ch in layout]
    trials = {}
    for v in TRIALS:
        i = v-1
        x,e,y,lags = prepare_trial(d,i,selected_channel_names=layout,lag_start_ms=0,lag_end_ms=0)
        x,e = np.asarray(x,float),np.asarray(e,float)
        raw = np.asarray(d["eegTrials"][i])[:,cols]
        require(x.shape==(12000,len(layout)) and np.array_equal(lags,[0])
                and np.allclose(e,d["envelopes"][i]) and y==int(d["attSpeaker"][i])-1,
                f"Unexpected sample order, envelope or label S{s} trial {v}")
        require(np.allclose(x.sum(1),0,atol=1e-6),"Expected common average reference")
        good = np.isfinite(raw).sum(1)>=2
        t = design(x*np.sqrt(x.size),e,y,good)
        ok,gaps = availability(t,2)
        for col in range(2):
            k = (s,v,col)
            g = groups[s,v][col]
            if k in speech:
                require(np.array_equal(speech[k][0],e[:,col]) and speech[k][2]==(col==y),
                        "Speech changed between layouts")
            else:
                speech[k] = (e[:,col].copy(),g,int(col==y))
        audit.append(dict(subject=s,trial=v,layout=str(c),channels=len(layout),
                     montage=";".join(layout),attended_col=int(y),group0=groups[s,v][0],
                     group1=groups[s,v][1],absent=";".join(n for n,a in zip(layout,raw.T)
                     if not np.isfinite(a).any()),scheduled=len(ok),usable=int(ok.sum()),
                     under_two_any=int((gaps>0).sum()),under_two_full=int((gaps==48).sum()),
                     missing_samples=";".join(map(str,(~np.isfinite(raw)).sum(0)))))
        trials[v] = t
    return trials


def check_speech(speech, root):
    a,g,y = zip(*speech.values())
    cor = np.corrcoef(np.stack(a))
    require(len(a)==60 and np.isfinite(cor).all() and
            np.array_equal(cor>=.95,np.equal.outer(g,g)),
            "Speech fingerprint check failed. Verify envelope order, subject IDs and split file.")
    table = pd.DataFrame(list(speech),columns=["subject","trial","column"])
    table["group"],table["attended"] = g,y
    table["sd"] = [z.std() for z in a]
    table["positive_diff_mean"] = [np.maximum(np.diff(z),0).mean() for z in a]
    table.to_csv(root/"speech.csv",index=False)
    conf = table.groupby("group").attended.agg(["size","mean","nunique"])
    conf.to_csv(root/"speech_groups.csv")
    repeated = conf[conf["size"]>1]
    print(f"Speech groups verified. {int((repeated['nunique']==1).sum())}/{len(repeated)} repeated groups have constant attention status.")
