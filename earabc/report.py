"""Compare the same decisions within each participant, then average participants."""
import numpy as np
import pandas as pd
from .models import readouts
from .data import require,FS

KEY = ["channels","seconds"]
MEASURES = ["strict_pct","half_pct","bits","shifted_pct","coverage_pct","params","mac_per_sec",
            "cal_windows","usable_pct","params_per_cal_window"]


def comparisons(names):
    pairs = [("ridge","equal1","first_pair")]
    for head in ("equal","canonical","lda","logit"):
        for k in range(1,5):
            name = head+str(k)
            if name not in names:
                continue
            if k>1:
                prev = "equal1" if k==2 and head=="canonical" else head+str(k-1)
                pairs.append((prev,name,"add_component"))
            if head=="canonical":
                pairs.append(("equal"+str(k),name,"canonical_weights"))
            if head in ("lda","logit"):
                prev = "equal1" if k==1 else "canonical"+str(k)
                pairs.append((prev,name,"learn_"+head))
            if head=="logit":
                pairs.append(("lda"+str(k),name,"logit_vs_lda"))
            pairs.append(("ridge",name,"vs_ridge"))
    return pairs


def evaluate(meta,inner,outer,phase,rows,contrasts,decisions):
    c = meta["channels"]
    sec = meta["seconds"]
    y = outer["y"]
    sign = 2*y-1
    n = len(y)
    wide = pd.DataFrame(dict(**meta,start_s=2+sec*np.arange(n),attended_col=y,
                             usable=outer["ok"],under_two_samples=outer["gaps"]))
    results = {}
    for name,k,head,w,scale in readouts(inner,outer,phase):
        cols = slice(1,k+1) if k else slice(0,1)
        d = outer["d"][:,cols]@w  # raw score 1 minus 0, no access to validation labels
        signed = d*sign
        shifted = (outer["shift"][:,:,cols]@w)*sign
        logits = d*scale
        bits = 1.-np.logaddexp(0,-logits*sign)/np.log(2)
        require(np.isfinite(bits).all() and np.isfinite(shifted).all(),"Invalid predictions")
        wide[name+"_score"] = d
        wide[name+"_p1"] = np.exp(-np.logaddexp(0,-logits))
        hit = signed>0
        half = hit+.5*(signed==0)
        results[name] = (hit,half,bits)
        # Projection and optional readout coefficients, plus calibration separately.
        params = k*(9*c+5)+(0 if head=="equal" else k) if k else 9*c
        mac = FS*(k*(9*c+10) if k else 9*c)
        rows.append(dict(**meta,model=name,head=head,k=k,scheduled=n,cal_windows=len(inner["y"]),
                         usable_pct=100*outer["ok"].mean(),strict_pct=100*hit.mean(),
                         half_pct=100*half.mean(),coverage_pct=100*(signed!=0).mean(),
                         bits=bits.mean(),shifted_pct=100*(shifted>0).mean(),
                         params=params,mac_per_sec=mac,params_per_cal_window=params/len(inner["y"]),
                         weights=";".join(map(str,w)),probability_scale=scale,
                         canonical_strengths=";".join(map(str,outer["rho"]))))
    for base,new,change in comparisons(results):
        a,ah,ab = results[base]
        b,bh,bb = results[new]
        contrasts.append(dict(**meta,change=change,base=base,new=new,
                         delta_pp=100*(b.mean()-a.mean()),half_delta_pp=100*(bh-ah).mean(),
                         delta_bits=(bb-ab).mean(),fixed=int((~a & b).sum()),
                         lost=int((a & ~b).sum()),scheduled=n))
    decisions.append(wide)


def plot(root,summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    channels = sorted(summary.channels.unique())
    fig, axes = plt.subplots(2,len(channels),figsize=(max(6,4.4*len(channels)),7),
                              squeeze=False,sharey="row")
    for i,c in enumerate(channels):
        top,bot = axes[:,i]
        data = summary[summary.channels==c]
        short = data[data.seconds==2]
        top.axhline(short[short.model=="ridge"].strict_pct.iloc[0],ls="--",color="black",label="ridge")
        top.axhline(50,color="grey",ls=":")
        for head in ("equal","canonical","lda","logit"):
            line = short[short["head"]==head]
            if line.empty:
                continue
            if head=="canonical":
                line = pd.concat([short[short.model=="equal1"],line])
            line = line.sort_values("k")
            top.plot(line.k,line.strict_pct,"o-",label=head)
        top.set(title=f"{c} electrodes, 2 s",xlabel="Canonical pairs",xticks=[1,2,3,4])
        bot.axhline(50,color="grey",ls=":")
        for name in ("ridge","canonical2","lda2","logit2"):
            line = data[data.model==name].sort_values("seconds")
            if len(line):
                bot.plot(line.seconds,line.strict_pct,"o-",label=name)
        bot.set(xlabel="Direct decision window (s)",xscale="log")
        ticks = sorted(data.seconds.unique())
        bot.set_xticks(ticks,labels=[str(t) for t in ticks])
        bot.minorticks_off()
    for ax in axes[:,0]:
        ax.set_ylabel("Strict accuracy (%)")
        ax.legend(fontsize=8)
    fig.suptitle("Development means by participant")
    fig.tight_layout()
    fig.savefig(root/"curves.png",dpi=160)
    plt.close(fig)


def report(root,rows,contrasts,decisions):
    folds = pd.DataFrame(rows)
    pair = pd.DataFrame(contrasts)
    wide = pd.concat(decisions,ignore_index=True)
    require(not wide.duplicated(KEY+["subject","validation","start_s"]).any(),"Duplicate decisions")
    wide.to_csv(root/"decisions.csv.gz",index=False,float_format="%.10g")
    folds.to_csv(root/"folds.csv",index=False)
    pair.to_csv(root/"paired_folds.csv",index=False)
    ids = KEY+["model","head","k"]
    people = folds.groupby(ids+["subject"])[MEASURES].mean().reset_index()
    people.to_csv(root/"participants.csv",index=False)
    avg = people.groupby(ids)[MEASURES].mean().reset_index()
    avg.to_csv(root/"summary.csv",index=False)
    keys = KEY+["change","base","new"]
    sub = pair.groupby(keys+["subject"]).agg(delta_pp=("delta_pp","mean"),
        half_delta_pp=("half_delta_pp","mean"),delta_bits=("delta_bits","mean"),
        fixed=("fixed","sum"),lost=("lost","sum"),scheduled=("scheduled","sum")).reset_index()
    sub.to_csv(root/"paired_participants.csv",index=False)
    rng = np.random.default_rng(2026)
    out = []
    for key,g in sub.groupby(keys):
        d = g.delta_pp.to_numpy()
        bits = g.delta_bits.to_numpy()
        idx = rng.integers(len(g),size=(5000,len(g)))
        lo,hi = np.percentile(d[idx].mean(1),[2.5,97.5]) if len(g)>1 else (np.nan,np.nan)
        out.append(dict(**dict(zip(keys,key)),delta_pp=d.mean(),half_delta_pp=g.half_delta_pp.mean(),
            delta_bits=bits.mean(),participants=len(d),improved=int((d>1e-9).sum()),
            worse=int((d< -1e-9).sum()),bits_improved=int((bits>1e-12).sum()),
            fixed=g.fixed.sum(),lost=g.lost.sum(),scheduled=g.scheduled.sum(),
            bootstrap_low_pp=lo,bootstrap_high_pp=hi))
    changes = pd.DataFrame(out)
    changes.to_csv(root/"increments.csv",index=False)
    # Keep identical usable times when comparing adjacent montages as a sensitivity analysis.
    channels = sorted(wide.channels.unique())
    if len(channels)>1:
        cross = []
        for a,b in zip(channels,channels[1:]):
            ix = ["subject","validation","seconds","start_s","attended_col"]
            u,v = [wide[wide.channels==c].set_index(ix).sort_index() for c in (a,b)]
            require(u.index.equals(v.index),"Different window IDs across montages")
            use = (u.usable & v.usable).to_numpy()
            sign = 2*u.index.get_level_values("attended_col").to_numpy()-1
            for col in [k for k in u if k.endswith("_score")]:
                delta = 100*((v[col].to_numpy()*sign>0).astype(float)-(u[col].to_numpy()*sign>0))
                z = pd.DataFrame(dict(channels_from=a,channels_to=b,model=col[:-6],
                        subject=u.index.get_level_values("subject"),seconds=u.index.get_level_values("seconds"),
                        delta_pp=delta,common_usable_pp=np.where(use,delta,np.nan),common_fraction=use))
                cross.append(z.groupby(["channels_from","channels_to","model","seconds","subject"]).mean().reset_index())
        pd.concat(cross).to_csv(root/"channel_changes.csv",index=False)
    plot(root,avg)
    priority(root)


def priority(root):
    """Small prespecified path through the larger comparison grid."""
    df = pd.read_csv(root/"increments.csv")
    mean = pd.read_csv(root/"summary.csv")
    path = [("ridge","equal1"),("equal1","equal2"),("equal2","canonical2"),
            ("canonical2","lda2"),("canonical2","logit2"),("lda2","logit2"),
            ("canonical2","canonical3"),("canonical3","canonical4"),
            ("lda2","lda3"),("lda3","lda4"),("ridge","lda2")]
    lines = []
    for c in sorted(df.channels.unique()):
        m = mean[(mean.seconds==2)&(mean.channels==c)].set_index("model")
        for old,new in path:
            row = df[(df.seconds==2)&(df.channels==c)&(df.base==old)&(df.new==new)]
            if row.empty:
                continue
            r = row.iloc[0]
            lines.append(dict(channels=c,base=old,new=new,base_pct=m.loc[old,"strict_pct"],
                new_pct=m.loc[new,"strict_pct"],delta_pp=r.delta_pp,delta_bits=r.delta_bits,
                improved=r.improved,participants=r.participants,fixed=r.fixed,lost=r.lost,
                half_delta_pp=r.half_delta_pp,extra_params=m.loc[new,"params"]-m.loc[old,"params"],
                extra_filter_macs_s=m.loc[new,"mac_per_sec"]-m.loc[old,"mac_per_sec"]))
    z = pd.DataFrame(lines)
    z.to_csv(root/"start_here_2s.csv",index=False)
    print("2 s paired changes. Positive values favor the new decoder.")
    print(z.iloc[:,:11].round(5).to_string(index=False))
